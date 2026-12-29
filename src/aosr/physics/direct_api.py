"""第三階段固定薄層直解的唯一公開入口（#2208 第 2.2 塊）：固定模型、求值輸入、求值結果。

三份資料、一個物件：

- :class:`FixedModel`（``FixedModel.v1``）　網格與自由度序、材料無關的稀疏矩陣、每個係數的固定矩陣、聲源負載 ``L`` 與
  座位取樣 ``R``。不可變；摘要只看內容，換行程、存檔再讀回都一樣。:func:`save_fixed_model`／:func:`load_fixed_model`
  是快取共用的格式（一個目錄：``arrays.npz`` 加 ``manifest.json``，不收物件陣列）。
- :class:`SweepInput`（``SweepInput.v1``）　模型識別、有序頻率 F、聲源 S、座位 R、係數鍵 K、複數係數 [F, K]、要不要導數、
  只算哪幾個係數的導數（不給就是全部）、用哪一套求解。
- :class:`SweepResult`（``SweepResult.v1``）　聲壓 [F, S, R]、選用的 ``∂p/∂c`` [F, S, R, 算過的係數] 與「哪幾個係數算過」[K]、
  逐頻逐具名右側的殘差 [F, Q]、修正步數與沒到修正目標的頻點。
- :class:`DirectSolver`　開模型回一個不透明識別，矩陣與分解資源都留在裡面，由它釋放。

**識別什麼時候失效。** 關掉模型、關掉整個物件，或求解途中出任何事（殘差超界、裝置壞掉、被中斷），那個模型的資源就放掉、
識別作廢，要重開才有新的。交來的輸入不合約定時還沒碰到分解器，只拒那一題，模型照開。一個物件同一時間只給一條執行緒用。

正式 04 的顯卡分解器跟搜尋是同一支，也從這裡拿（:func:`formal_gpu_factor`）；04 用自己的網格與掃頻，不走上面那個物件。

收進來的陣列一律另存一份不可寫的副本，交出去的也是：呼叫方之後改自己的陣列，改不到這裡的快照或結果。
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import uuid
import zipfile
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, eye_array
from skfem import Basis, BilinearForm, ElementTetP2, FacetBasis, asm
from skfem.models.poisson import mass

from aosr.geometry.patch_keys import NamedPoints, SlabRoomInput
from aosr.geometry.room_shell import Vec3
from aosr.geometry.room_shell_mesh import covered_layer
from aosr.geometry.slab_room_mesh import SlabRoomTopology
from aosr.physics import gpu_factor
from aosr.physics.fem_adjoint import DirectContractError as DirectContractError
from aosr.physics.fem_adjoint import BasisBlock, coefficient_sensitivity, gradient_differences, pressure_differences
from aosr.physics.fem_helmholtz import P2_PRODUCT_INTEGRATION_ORDER, POINT_SOURCE_STRENGTH
from aosr.physics.fem_sheets import with_sheets
from aosr.physics.fem_shell import assemble_shell_operators, facets_of, field_probe
from aosr.physics.fem_slabs import BackendSettings as BackendSettings
from aosr.physics.fem_slabs import BackendUnavailable as BackendUnavailable
from aosr.physics.fem_slabs import CoefficientKind as CoefficientKind
from aosr.physics.fem_slabs import ColumnSweep, ReusedSystem, SlabSystem, SolvedColumns, require_supported
from aosr.physics.fem_slabs import DirectSolveError as DirectSolveError
from aosr.physics.fem_slabs import SolverBackend as SolverBackend
from aosr.physics.fem_sweep import FactorFactory
from aosr.physics.gpu_resident_sweep import ResidentSweep, Wanted, _given_back, oversized

FIXED_MODEL_VERSION = "FixedModel.v1"
SWEEP_INPUT_VERSION = "SweepInput.v1"
SWEEP_RESULT_VERSION = "SweepResult.v1"
FREQUENCY_UNIT = "Hz"
ARRAYS_NAME = "arrays.npz"
MANIFEST_NAME = "manifest.json"

# 每個陣列的型別與軸數；全部小端序（檔案裡就是這幾個位元組）。
_ARRAYS: dict[str, tuple[str, int]] = {
    "mesh_points": ("<f8", 2), "mesh_cells": ("<i8", 2), "dof_points": ("<f8", 2),
    "indptr": ("<i4", 1), "indices": ("<i4", 1), "stiffness": ("<f8", 1), "mass": ("<f8", 1),
    "basis_offsets": ("<i8", 1), "basis_slots": ("<i4", 1), "basis_values": ("<f8", 1),
    "loads": ("<c16", 2), "samples": ("<f8", 2),
}


def formal_gpu_factor() -> FactorFactory:
    """真的顯卡分解器：正式 04 登記給自己的掃頻，搜尋寫進 :class:`BackendSettings`。選用依賴要到真的分解才載入。"""
    return gpu_factor.nvmath_factor


def try_gpu_factor() -> None:
    """顯卡搜尋開始前拿一小題真的分解一次；驅動或分解器用不了就在這裡丟錯，不等切完網格。"""
    gpu_factor.trial_solve()


def check_formal_workers(device: Literal["cpu", "gpu"], workers: int) -> None:
    """正式 04 的裝置與行程數合不合單張顯卡的規定，不合就報錯。"""
    gpu_factor.checked_device_workers(device, workers)


class FixedModelError(DirectContractError):
    """固定模型的內容或檔案不能用：版本、鍵序、形狀、截斷、非有限、摘要對不上。"""


class UnknownModelError(DirectContractError):
    """模型識別不是這個物件開的，或已經關閉、已經因為求解失敗釋放。"""


# ---- 共用：凍結、鍵、摘要 ----

def _frozen[Scalar: np.generic](array: NDArray[Scalar]) -> NDArray[Scalar]:
    """另存一份、底下是 ``bytes`` 的陣列：連可寫旗標都翻不回來。"""
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _sealed(prefix: str, content: Mapping[str, object]) -> str:
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return f"{prefix}:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _array_digest(array: NDArray[np.generic]) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


def _checked_keys(keys: Sequence[str], what: str, *, empty: bool = False) -> tuple[str, ...]:
    result = tuple(keys)
    if any(not isinstance(key, str) or not key or key != key.strip() for key in result):
        raise DirectContractError(f"{what}的鍵要是頭尾沒有空白的非空字串：{result}")
    if len(set(result)) != len(result) or not (result or empty):
        raise DirectContractError(f"{what}的鍵不能重複、也不能是空的：{result}")
    return result


def sweep_axis_digest(*, frequencies_hz: Sequence[float], sources: Sequence[str], receivers: Sequence[str],
                      coefficient_keys: Sequence[str], coefficient_units: Sequence[str]) -> str:
    """整組軸（頻率、聲源、座位、係數，含次序與單位）的摘要；收件端可以用自己的軸重算一次來核。"""
    return _sealed("sweep-axis-v1", {
        "frequencies_hz": [float(value) for value in frequencies_hz], "sources": list(sources),
        "receivers": list(receivers), "coefficients": list(coefficient_keys), "units": list(coefficient_units)})


# ---- FixedModel.v1 ----

@dataclass(frozen=True, eq=False)
class BasisMatrix:
    """一個係數的固定實矩陣，照整個模型的自由度編號。"""

    key: str
    kind: CoefficientKind
    matrix: csr_matrix[np.float64]


@dataclass(frozen=True, eq=False, kw_only=True)
class FixedModel:
    """一間房固定下來、不隨材料變的全部數值；只有這一份就能重建求解。

    矩陣是正規的 CSR：每列欄號遞增、不重複、對角格都在、位置對稱。``basis_*`` 把全部固定矩陣疊成一張表：第 k 個係數佔
    ``basis_offsets[k]:basis_offsets[k+1]``，``basis_slots`` 是它在非零格裡排第幾格。``dof_points`` 照矩陣列的次序給每個
    自由度的位置（公尺），同一點分裂成兩份的自由度就有兩列。聲速與密度由上層讀產品設定交進來。
    """

    input_digest: str
    source_keys: tuple[str, ...]
    receiver_keys: tuple[str, ...]
    coefficient_keys: tuple[str, ...]
    coefficient_kinds: tuple[CoefficientKind, ...]
    sound_speed_m_s: float
    density_kg_m3: float
    mesh_points: NDArray[np.float64]
    mesh_cells: NDArray[np.int64]
    dof_points: NDArray[np.float64]
    indptr: NDArray[np.int32]
    indices: NDArray[np.int32]
    stiffness: NDArray[np.float64]
    mass: NDArray[np.float64]
    basis_offsets: NDArray[np.int64]
    basis_slots: NDArray[np.int32]
    basis_values: NDArray[np.float64]
    loads: NDArray[np.complex128]
    samples: NDArray[np.float64]
    version: str = FIXED_MODEL_VERSION
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        if self.version != FIXED_MODEL_VERSION:
            raise FixedModelError(f"固定模型的版本不合：收到 {self.version!r}，這裡只認 {FIXED_MODEL_VERSION}")
        for name, (dtype, axes) in _ARRAYS.items():
            array = getattr(self, name)
            if not isinstance(array, np.ndarray) or array.dtype.str != dtype or array.ndim != axes:
                raise FixedModelError(f"{name} 的型別或軸數不合，要 {dtype}、{axes} 軸")
            if array.dtype.kind in "fc" and not np.all(np.isfinite(array)):
                raise FixedModelError(f"{name} 有非有限數")
            object.__setattr__(self, name, _frozen(array))
        self._check_axes()
        self._check_structure()
        self._check_bases()
        object.__setattr__(self, "digest", _sealed("fixed-model-v1", self.manifest()))

    @property
    def size(self) -> int:
        """自由度數。"""
        return len(self.indptr) - 1

    @property
    def coefficient_units(self) -> tuple[str, ...]:
        return tuple(kind.unit for kind in self.coefficient_kinds)

    def _check_axes(self) -> None:
        try:
            for name, empty in (("source_keys", False), ("receiver_keys", False), ("coefficient_keys", True)):
                object.__setattr__(self, name, _checked_keys(getattr(self, name), name, empty=empty))
            _checked_keys((self.input_digest,), "input_digest")
        except DirectContractError as exc:
            raise FixedModelError(str(exc)) from exc
        kinds = tuple(self.coefficient_kinds)
        if len(kinds) != len(self.coefficient_keys) or any(not isinstance(kind, CoefficientKind) for kind in kinds):
            raise FixedModelError(f"係數種類要跟係數鍵一樣多、而且是認得的種類：{kinds}")
        object.__setattr__(self, "coefficient_kinds", kinds)
        for name in ("sound_speed_m_s", "density_kg_m3"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise FixedModelError(f"{name} 要是有限正數，收到 {value}")
            object.__setattr__(self, name, value)

    def _check_structure(self) -> None:
        size, entries = self.size, len(self.indices)
        shapes: dict[str, tuple[int, ...]] = {
            "mesh_points": (len(self.mesh_points), 3), "mesh_cells": (len(self.mesh_cells), 4), "dof_points": (size, 3),
            "stiffness": (entries,), "mass": (entries,), "loads": (len(self.source_keys), size),
            "samples": (len(self.receiver_keys), size)}
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise FixedModelError(f"{name} 的形狀不合：要 {shape}，收到 {getattr(self, name).shape}")
        if size < 1 or not len(self.mesh_cells) or self.mesh_cells.min() < 0 or self.mesh_cells.max() >= len(self.mesh_points):
            raise FixedModelError("網格是空的，或四面體的節點編號超出範圍")
        if self.indptr[0] != 0 or self.indptr[-1] != entries or np.any(np.diff(self.indptr) < 1):
            raise FixedModelError("行指標的形狀不合：要從 0 開始、每列至少一格、結尾等於非零格數")
        if self.indices.min() < 0 or self.indices.max() >= size:
            raise FixedModelError("列索引超出範圍")
        rows = np.repeat(np.arange(size, dtype=np.int64), np.diff(self.indptr))
        if np.any((np.diff(self.indices) <= 0) & (np.diff(rows) == 0)):
            raise FixedModelError("列索引換過次序或重複：每一列要嚴格遞增")
        flipped = np.sort(self.indices.astype(np.int64) * size + rows)
        if not np.array_equal(flipped, rows * size + self.indices) or int(np.sum(rows == self.indices)) != size:
            raise FixedModelError("矩陣的非零位置要對稱，而且每一列的對角格都要在")
        for name in ("loads", "samples"):
            if not np.all(np.any(getattr(self, name) != 0, axis=1)):
                raise FixedModelError(f"{name} 有一列全是零：那個點沒有接到任何自由度")

    def _check_bases(self) -> None:
        offsets, slots = self.basis_offsets, self.basis_slots
        if len(offsets) != len(self.coefficient_keys) + 1 or offsets[0] != 0 or offsets[-1] != len(slots):
            raise FixedModelError("基底分段的形狀不合：要比係數多一格、從 0 開始、結尾等於總格數")
        if len(self.basis_values) != len(slots) or np.any(np.diff(offsets) < 1):
            raise FixedModelError("基底的形狀不合：每個係數至少要碰到一格，數值與位置要一樣多")
        if len(slots) and (slots.min() < 0 or slots.max() >= len(self.indices)):
            raise FixedModelError("基底的位置超出非零格")
        owner = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        if np.any((np.diff(slots) <= 0) & (np.diff(owner) == 0)):
            raise FixedModelError("基底的位置換過次序或重複：每個係數裡要嚴格遞增")

    def manifest(self) -> dict[str, object]:
        """清單：版本、輸入摘要、軸、每個固定矩陣的鍵與形狀、每個陣列的型別形狀與摘要。模型摘要就是它的雜湊。"""
        spans = np.diff(self.basis_offsets).tolist()
        return {
            "version": self.version, "input_digest": self.input_digest, "byte_order": "little",
            "sound_speed_m_s": self.sound_speed_m_s, "density_kg_m3": self.density_kg_m3,
            "axes": {"sources": list(self.source_keys), "receivers": list(self.receiver_keys)},
            "bases": [{"key": key, "kind": kind.value, "unit": kind.unit, "shape": [self.size, self.size], "entries": count}
                      for key, kind, count in zip(self.coefficient_keys, self.coefficient_kinds, spans, strict=True)],
            "arrays": {name: {"dtype": dtype, "shape": list(getattr(self, name).shape),
                              "sha256": _array_digest(getattr(self, name))} for name, (dtype, _) in _ARRAYS.items()}}


def _pattern(matrix: csr_matrix[np.float64]) -> csr_matrix[np.float64]:
    """只留位置、數值全是一：聯集時明存的零也佔位，兩格相消也不會把位置弄丟。"""
    return csr_matrix((np.ones(matrix.nnz), matrix.indices, matrix.indptr), shape=matrix.shape)


def build_fixed_model(*, input_digest: str, mesh_points: NDArray[np.float64], mesh_cells: NDArray[np.int64],
                      dof_points: NDArray[np.float64], stiffness: csr_matrix[np.float64], mass: csr_matrix[np.float64],
                      bases: Sequence[BasisMatrix], loads: Mapping[str, NDArray[np.complex128]],
                      samples: Mapping[str, NDArray[np.float64]], sound_speed_m_s: float,
                      density_kg_m3: float) -> FixedModel:
    """由組好的矩陣排出共用的非零位置（全部矩陣的聯集加對角）。鍵的次序就是呼叫端給的次序。"""
    if not loads or not samples:
        raise FixedModelError("聲源與座位都不能是空的")
    matrices = []
    for matrix in (stiffness, mass, *(basis.matrix for basis in bases)):
        if matrix.shape != stiffness.shape or matrix.shape[0] != matrix.shape[1]:
            raise FixedModelError(f"矩陣的形狀不合：{matrix.shape} 對 {stiffness.shape}，要一樣大的方陣")
        tidy = csr_matrix(matrix, dtype=np.float64, copy=True)
        tidy.sum_duplicates()
        matrices.append(tidy)
    size = stiffness.shape[0]
    union = csr_matrix(eye_array(size, format="csr"))
    for tidy in matrices:
        union = csr_matrix(union + _pattern(tidy))
    union.sort_indices()
    if union.nnz >= np.iinfo(np.int32).max:
        raise FixedModelError(f"系統矩陣非零格數 {union.nnz} 超過分解器 32 位元索引的上限")
    places = np.repeat(np.arange(size, dtype=np.int64), np.diff(union.indptr)) * size + union.indices

    def slots(matrix: csr_matrix[np.float64]) -> NDArray[np.int32]:
        rows = np.repeat(np.arange(size, dtype=np.int64), np.diff(matrix.indptr))
        return np.searchsorted(places, rows * size + matrix.indices).astype(np.int32)

    def spread(matrix: csr_matrix[np.float64]) -> NDArray[np.float64]:
        values = np.zeros(union.nnz, dtype=np.float64)
        values[slots(matrix)] = matrix.data
        return values

    basis = matrices[2:]
    return FixedModel(
        input_digest=input_digest, source_keys=tuple(loads), receiver_keys=tuple(samples),
        coefficient_keys=tuple(item.key for item in bases), coefficient_kinds=tuple(item.kind for item in bases),
        sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3, mesh_points=mesh_points, mesh_cells=mesh_cells,
        dof_points=dof_points, indptr=union.indptr.astype(np.int32), indices=union.indices.astype(np.int32),
        stiffness=spread(matrices[0]), mass=spread(matrices[1]),
        basis_offsets=np.cumsum([0, *(matrix.nnz for matrix in basis)], dtype=np.int64),
        basis_slots=np.concatenate([np.zeros(0, dtype=np.int32), *(slots(matrix) for matrix in basis)]),
        basis_values=np.concatenate([np.zeros(0), *(matrix.data for matrix in basis)]),
        loads=np.stack(list(loads.values())), samples=np.stack(list(samples.values())))


class _Field(Protocol):
    """有限元素那一支交進積分式的場：這裡只看梯度 [軸, 四面體, 積分點]。"""

    @property
    def grad(self) -> NDArray[np.float64]: ...


def _directional(normal: Vec3) -> tuple[BilinearForm, BilinearForm]:
    """沿法向與貼著面的兩份剛度；兩份相加就是一般的 ``∫∇p·∇q``。"""
    def along(field: _Field) -> NDArray[np.float64]:
        return np.asarray(sum(normal[axis] * field.grad[axis] for axis in range(3)))

    def across(u: _Field, v: _Field, w: object) -> NDArray[np.float64]:
        one, two = along(u), along(v)
        return np.asarray(sum((u.grad[axis] - one * normal[axis]) * (v.grad[axis] - two * normal[axis]) for axis in range(3)))

    return BilinearForm(lambda u, v, w: along(u) * along(v)), BilinearForm(across)


class _RoomMatrices:
    """一張分裂好的薄層網格：整間房的 K、M，與每個係數乘的那一份實矩陣。編號照分裂後的未知數。"""

    def __init__(self, topology: SlabRoomTopology) -> None:
        self.topology = topology
        self.operators = with_sheets(assemble_shell_operators(topology.mesh), topology.lined_mesh(), topology.sheets(), topology.places())
        self.mesh, self._element = self.operators.basis.mesh, ElementTetP2()

    @property
    def size(self) -> int:
        return int(self.operators.stiffness.shape[0])

    def _own(self, matrix: csr_matrix[np.float64], domain: int) -> csr_matrix[np.float64]:
        """第 ``domain`` 片（-1 是房間空氣）自己那一側的矩陣換成分裂後的編號；沒有分裂時就是原樣。"""
        split = self.operators.split
        return csr_matrix(matrix) if split is None else split.total([split.widen(csr_matrix(matrix), domain + 1, domain + 1)])

    def dof_points(self) -> NDArray[np.float64]:
        """每個未知數在哪裡；分裂成兩份的同一點有兩列。"""
        points, split = np.ascontiguousarray(self.operators.basis.doflocs.T), self.operators.split
        if split is None:
            return points
        found = np.empty((split.size, 3), dtype=np.float64)
        for numbers in split.numbers:
            found[numbers[numbers >= 0]] = points[numbers >= 0]
        return found

    def walls(self) -> Iterator[BasisMatrix]:
        """每一區自己露在（或貼著）那面牆的部分；整區都被別面的貼材蓋住時只留一格明存的零，係數照收、不起作用。"""
        own = {layer: self.operators.layer_mass[layer] for layer in self.topology.mesh.layer_names if covered_layer(layer)[1] is None}
        for layer, zone in self.topology.layer_keys:
            matrix = own.get(layer)
            if matrix is None or not matrix.nnz:
                matrix = csr_matrix(([0.0], ([0], [0])), shape=(self.size, self.size))
            yield BasisMatrix(f"wall:{zone}", CoefficientKind.ADMITTANCE, matrix)

    def slabs(self) -> Iterator[BasisMatrix]:
        """每一片的法向剛度、切向剛度與質量。"""
        for index, slab in enumerate(self.topology.zone_slabs):
            basis = Basis(self.mesh, self._element, intorder=P2_PRODUCT_INTEGRATION_ORDER,
                          elements=np.flatnonzero(self.topology.tetrahedron_domain == index))
            normal, tangent = _directional(slab.normal)
            for part, kind, form in (("normal", CoefficientKind.STIFFNESS, normal), ("tangent", CoefficientKind.STIFFNESS, tangent),
                                     ("mass", CoefficientKind.MASS, mass)):
                yield BasisMatrix(f"slab:{slab.zone_key}:{slab.slab_idx}:{part}", kind, self._own(asm(form, basis), index))

    def strips(self) -> Iterator[BasisMatrix]:
        """薄層側邊蓋住別面牆的每一條；聲壓取那一片自己的那一側。"""
        strips = self.topology.covered_strips
        if not strips:
            return
        rows = np.concatenate([strip.boundary_rows for strip in strips])
        facets = np.split(facets_of(self.mesh, self.topology.mesh.boundary_triangles[rows]),
                          np.cumsum([len(strip.boundary_rows) for strip in strips])[:-1])
        place = {(slab.zone_key, slab.slab_idx): index for index, slab in enumerate(self.topology.zone_slabs)}
        for strip, own in zip(strips, facets, strict=True):
            basis = FacetBasis(self.mesh, self._element, intorder=P2_PRODUCT_INTEGRATION_ORDER, facets=own)
            yield BasisMatrix(strip.key, CoefficientKind.ADMITTANCE, self._own(asm(mass, basis), place[strip.zone_key, strip.slab_idx]))

    def joints(self) -> Iterator[BasisMatrix]:
        """先分裂的每一道面：兩側聲壓差的那一份；係數是 0 就是不接。"""
        for face in self.topology.split_faces:
            yield BasisMatrix(face.key, CoefficientKind.ADMITTANCE, self.operators.layer_mass[face.key])


def slab_room_model(room: SlabRoomInput, topology: SlabRoomTopology, *, density_kg_m3: float) -> FixedModel:
    """切好的房間組成固定模型：``A＝K−k²M＋Σ(jωρ·c)B＋Σ[(c法−1)S法＋(c切−1)S切−k²(c質−1)S質]`` 裡材料不改的每一份矩陣。

    跟正式 04 同一支組裝（:mod:`aosr.physics.fem_shell`、薄布那一支的分裂），所以沒有貼材的部分逐位相同。鍵就是網格交出來的那幾種
    （``wall:``、``slab:``、``cover:``、``side:``、``between:``、``corner:``、``cut:``），次序是牆面、薄層、蓋住的邊界條、分裂的面；
    材料那一側照同一份鍵交係數（:class:`~aosr.materials.slab_coefficients.SlabLayout`）。哪些面分裂、未知數怎麼排只看網格，不看材料。
    這一段不能住在幾何離散那一支：矩陣組裝在物理層，幾何層不准往上匯入。"""
    if topology.input_digest != room.digest():
        raise FixedModelError("網格不是這一份房間輸入切出來的")
    found = _RoomMatrices(topology)
    operators = found.operators

    def at(points: NamedPoints) -> dict[str, NDArray[np.float64]]:
        rows = field_probe(operators, np.array([point.as_tuple() for _, point in points], dtype=np.float64)).toarray()
        return {name: row for (name, _), row in zip(points, rows, strict=True)}

    return build_fixed_model(
        input_digest=topology.build_digest, mesh_points=topology.mesh.nodes, mesh_cells=topology.mesh.tetrahedra,
        dof_points=found.dof_points(), stiffness=operators.stiffness, mass=operators.mass,
        bases=[*found.walls(), *found.slabs(), *found.strips(), *found.joints()],
        loads={name: (POINT_SOURCE_STRENGTH * row).astype(np.complex128) for name, row in at(room.sources).items()},
        samples=at(room.receivers), sound_speed_m_s=room.mesh.sound_speed_m_s, density_kg_m3=density_kg_m3)


def slab_system(fixed: FixedModel) -> SlabSystem:
    """這個固定模型的逐頻組裝器。"""
    return SlabSystem(indptr=fixed.indptr, indices=fixed.indices, stiffness=fixed.stiffness, mass=fixed.mass,
                      basis_offsets=fixed.basis_offsets, basis_slots=fixed.basis_slots, basis_values=fixed.basis_values,
                      kinds=fixed.coefficient_kinds, sound_speed_m_s=fixed.sound_speed_m_s,
                      density_kg_m3=fixed.density_kg_m3)


def save_fixed_model(model: FixedModel, directory: Path) -> None:
    """寫成一個新目錄；已經有東西就拒，不覆寫。清單最後才寫，寫到一半的目錄讀不進來。"""
    try:
        directory.mkdir()
    except FileExistsError as exc:
        raise FixedModelError(f"{directory.name} 已經存在，不覆寫") from exc
    arrays = {name: getattr(model, name) for name in _ARRAYS}
    with (directory / ARRAYS_NAME).open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)
    document = {"digest": model.digest, "content": model.manifest()}
    (directory / MANIFEST_NAME).write_text(json.dumps(document, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _table(value: object, keys: set[str], what: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise FixedModelError(f"{what}的欄位不合，要剛好是 {sorted(keys)}")
    return value


def _texts(value: object, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise FixedModelError(f"{what}要是一串文字")
    return tuple(value)


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FixedModelError(f"{what}要是數字，收到 {value!r}")
    return float(value)


def _stored_arrays(path: Path) -> dict[str, NDArray[np.generic]]:
    """整包陣列檔；讀得開、但不是這一種容器（例如單獨一個陣列的檔）也拒。"""
    stored = np.load(path, allow_pickle=False)
    if not isinstance(stored, np.lib.npyio.NpzFile):
        raise FixedModelError("陣列檔不是一整包陣列")
    with stored:
        if set(stored.files) != set(_ARRAYS):
            raise FixedModelError(f"陣列檔的欄位不合，要剛好是 {sorted(_ARRAYS)}")
        return {name: stored[name] for name in _ARRAYS}


def load_fixed_model(directory: Path) -> FixedModel:
    """讀回並整份重驗：內容自己的檢核、每個陣列的摘要、模型摘要，任何一項不合就拒，不修補。"""
    try:
        document = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
        arrays = _stored_arrays(directory / ARRAYS_NAME)
    except FixedModelError:
        raise
    except (OSError, ValueError, EOFError, KeyError, RecursionError, zipfile.BadZipFile, zlib.error) as exc:
        raise FixedModelError(f"固定模型的檔案讀不完整（{type(exc).__name__}: {exc}）") from exc
    outer = _table(document, {"digest", "content"}, "清單")
    content = _table(outer["content"], {"version", "input_digest", "byte_order", "sound_speed_m_s", "density_kg_m3",
                                        "axes", "bases", "arrays"}, "清單內容")
    axes = _table(content["axes"], {"sources", "receivers"}, "軸")
    bases = content["bases"]
    if not isinstance(bases, list):
        raise FixedModelError("基底清單要是一串")
    rows = [_table(basis, {"key", "kind", "unit", "shape", "entries"}, "基底") for basis in bases]
    try:
        kinds = tuple(CoefficientKind(str(row["kind"])) for row in rows)
    except ValueError as exc:
        raise FixedModelError(f"基底種類不認得（{exc}）") from exc
    # 型別由 FixedModel 逐個陣列核；這裡只是告訴型別檢查器哪一格是哪一種。
    floats, longs = cast(Mapping[str, NDArray[np.float64]], arrays), cast(Mapping[str, NDArray[np.int64]], arrays)
    shorts = cast(Mapping[str, NDArray[np.int32]], arrays)
    model = FixedModel(
        version=str(content["version"]), input_digest=str(content["input_digest"]),
        source_keys=_texts(axes["sources"], "聲源鍵"), receiver_keys=_texts(axes["receivers"], "座位鍵"),
        coefficient_keys=_texts([row["key"] for row in rows], "係數鍵"), coefficient_kinds=kinds,
        sound_speed_m_s=_number(content["sound_speed_m_s"], "聲速"),
        density_kg_m3=_number(content["density_kg_m3"], "密度"),
        mesh_points=floats["mesh_points"], mesh_cells=longs["mesh_cells"], dof_points=floats["dof_points"],
        indptr=shorts["indptr"], indices=shorts["indices"], stiffness=floats["stiffness"], mass=floats["mass"],
        basis_offsets=longs["basis_offsets"], basis_slots=shorts["basis_slots"], basis_values=floats["basis_values"],
        loads=cast(Mapping[str, NDArray[np.complex128]], arrays)["loads"], samples=floats["samples"])
    if model.manifest() != content or model.digest != outer["digest"]:
        raise FixedModelError("固定模型的摘要對不上：內容被改過、換過次序或只存了一半")
    return model


# ---- SweepInput.v1／SweepResult.v1 ----

@dataclass(frozen=True, eq=False, kw_only=True)
class SweepInput:
    """一次求值的完整輸入。軸要跟模型的一模一樣（鍵與次序），單位要明寫；係數已經是複數雙精度，不替呼叫端升精度。

    ``active_coefficients`` 是逐係數的布林 [係數]：只算這幾個的導數，結果放在 ``SweepResult.active_derivatives``（全部都挑也一樣）；
    不給就全部都算，放在 ``dp_dc``。"""

    model_id: str
    frequencies_hz: tuple[float, ...]
    frequency_unit: str
    sources: tuple[str, ...]
    receivers: tuple[str, ...]
    coefficient_keys: tuple[str, ...]
    coefficient_units: tuple[str, ...]
    coefficients: NDArray[np.complex128]
    need_derivative: bool
    backend: BackendSettings
    active_coefficients: NDArray[np.bool_] | None = None
    version: str = SWEEP_INPUT_VERSION

    def __post_init__(self) -> None:
        if self.version != SWEEP_INPUT_VERSION:
            raise DirectContractError(f"求值輸入的版本不合：收到 {self.version!r}，這裡只認 {SWEEP_INPUT_VERSION}")
        if self.frequency_unit != FREQUENCY_UNIT:
            raise DirectContractError(f"頻率單位要是 {FREQUENCY_UNIT}，收到 {self.frequency_unit!r}")
        frequencies = tuple(float(value) for value in self.frequencies_hz)
        if not frequencies or any(not math.isfinite(value) or value <= 0.0 for value in frequencies):
            raise DirectContractError("頻率不能是空的，而且全部要是有限正數")
        if any(high <= low for low, high in zip(frequencies, frequencies[1:], strict=False)):
            raise DirectContractError("頻率要由低到高、不重複")
        object.__setattr__(self, "frequencies_hz", frequencies)
        for name, empty in (("sources", False), ("receivers", False), ("coefficient_keys", True)):
            object.__setattr__(self, name, _checked_keys(getattr(self, name), name, empty=empty))
        object.__setattr__(self, "coefficient_units", tuple(self.coefficient_units))
        values, shape = self.coefficients, (len(frequencies), len(self.coefficient_keys))
        if not isinstance(values, np.ndarray) or values.dtype != np.complex128 or values.shape != shape:
            raise DirectContractError(f"係數要是 [頻率, 係數] ＝ {shape} 的複數雙精度陣列")
        if not np.all(np.isfinite(values)):
            raise DirectContractError("係數有非有限數")
        object.__setattr__(self, "coefficients", _frozen(values))
        if not isinstance(self.need_derivative, bool) or not isinstance(self.backend, BackendSettings):
            raise DirectContractError("要不要導數是布林，求解設定要用 BackendSettings")
        active = self.active_coefficients
        if active is None:
            return
        if not self.need_derivative:
            raise DirectContractError("沒有要導數，不能指定只算哪幾個係數")
        if not isinstance(active, np.ndarray) or active.dtype != np.bool_ or active.shape != shape[1:]:
            raise DirectContractError(f"只算哪幾個係數要是 [係數] ＝ {shape[1:]} 的布林陣列")
        object.__setattr__(self, "active_coefficients", _frozen(active))


@dataclass(frozen=True, eq=False, kw_only=True)
class ActiveDerivatives:
    """只算了一部分係數的導數：``values`` [頻率, 聲源, 座位, 算過的係數]，第幾欄是哪一個係數由 ``mask`` [係數] 決定，沒算的沒有格子。

    跟整排的 ``dp_dc`` 是兩種東西，所以不放在同一格：縮短的那一排照舊寫法取欄，取到的是別人的導數。拿欄要報名字（:meth:`columns`），
    問到沒算的就報錯，不補零。"""

    coefficient_keys: tuple[str, ...]
    mask: NDArray[np.bool_]
    values: NDArray[np.complex128]

    def __post_init__(self) -> None:
        object.__setattr__(self, "coefficient_keys", _checked_keys(self.coefficient_keys, "子集導數的係數", empty=True))
        mask, values = self.mask, self.values
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (len(self.coefficient_keys),):
            raise DirectContractError(f"算了哪幾個係數要是 [係數] ＝ {(len(self.coefficient_keys),)} 的布林陣列")
        if not isinstance(values, np.ndarray) or values.dtype != np.complex128 or values.ndim != 4 or values.shape[3] != int(np.sum(mask)):
            raise DirectContractError(f"子集導數要是 [頻率, 聲源, 座位, 算過的 {int(np.sum(mask))} 個係數] 的複數雙精度陣列")
        object.__setattr__(self, "mask", _frozen(mask))
        object.__setattr__(self, "values", _frozen(values))

    @property
    def indices(self) -> NDArray[np.int64]:
        """每一欄在 ``coefficient_keys`` 裡是第幾個，由小到大。"""
        return _frozen(np.flatnonzero(self.mask).astype(np.int64))

    @property
    def keys(self) -> tuple[str, ...]:
        """每一欄的係數名字。"""
        return tuple(self.coefficient_keys[index] for index in self.indices.tolist())

    def columns(self, keys: Sequence[str]) -> NDArray[np.complex128]:
        """照名字拿欄，次序照問的；有一個沒算過（或根本不認得）就報錯，點名是哪一個。"""
        asked, place = _checked_keys(keys, "要拿的係數", empty=True), {key: index for index, key in enumerate(self.keys)}
        if missing := [key for key in asked if key not in place]:
            raise DirectContractError(f"有 {len(missing)} 個係數這一次沒算聲壓導數，拿不到，也不當成零：{missing[:8]}")
        return np.take(self.values, np.array([place[key] for key in asked], dtype=np.int64), axis=3)


@dataclass(frozen=True, eq=False, kw_only=True)
class SweepResult:
    """一次求值的完整結果，陣列全部不可寫。

    頻率、聲源、座位三份名單說了算：``pressure`` 與導數的前三軸都要剛好照它們的長度，一起少一塊也建不出來。

    ``dp_dc`` 只有兩種：``None``，或每一個係數一欄的 ``[頻率, 聲源, 座位, 係數]``，建不出縮短的。只算一部分的（``SweepInput`` 有給
    ``active_coefficients``）``dp_dc`` 是 ``None``，導數在 ``active_derivatives``；裝置對照（:func:`compare_sweeps`、
    :func:`compare_along_sizes`）不收這一種。

    ``residual[f, q]`` 是第 f 頻第 q 個右側的 ``‖b−Au‖₂/‖b‖₂``，右側的名字在 ``residual_names``：先聲源，要導數時再接座位
    （伴隨那幾欄）。``refinement_target`` 是 ``None`` 代表這一套求解沒有修正目標，那時 ``short_of_target_hz`` 空著是
    「不適用」，不是「全部到了」。
    """

    model_id: str
    model_digest: str
    axis_digest: str
    coefficient_digest: str
    backend: SolverBackend
    frequencies_hz: tuple[float, ...]
    sources: tuple[str, ...]
    receivers: tuple[str, ...]
    coefficient_keys: tuple[str, ...]
    pressure: NDArray[np.complex128]
    dp_dc: NDArray[np.complex128] | None
    residual: NDArray[np.float64]
    residual_names: tuple[str, ...]
    refinement_steps: tuple[int, ...]
    refinement_target: float | None
    short_of_target_hz: tuple[float, ...]
    active_derivatives: ActiveDerivatives | None = None
    version: str = SWEEP_RESULT_VERSION

    def __post_init__(self) -> None:
        whole, part = self.dp_dc, self.active_derivatives
        axes = len(self.frequencies_hz), len(self.sources), len(self.receivers)
        if self.pressure.shape != axes:
            raise DirectContractError(f"聲壓要照三份名單 [頻率, 聲源, 座位] ＝ {axes}，收到 {self.pressure.shape}")
        shape = *axes, len(self.coefficient_keys)
        if whole is not None and whole.shape != shape:
            raise DirectContractError(f"dp_dc 要每一個係數一欄，形狀是 {shape}，收到 {whole.shape}；只算一部分的放 active_derivatives")
        if part is None:
            return
        if whole is not None:
            raise DirectContractError("整排的 dp_dc 與只算一部分的 active_derivatives 不能一起帶")
        if part.coefficient_keys != self.coefficient_keys:
            raise DirectContractError("子集導數的係數名字或次序跟這一份結果的不同")
        if part.values.shape != (*axes, len(part.keys)):
            raise DirectContractError(f"子集導數要是 [頻率, 聲源, 座位, 算過的係數] ＝ {(*axes, len(part.keys))}，收到 {part.values.shape}")

    @property
    def worst_residual(self) -> float:
        """全部頻點、全部右側裡最大的那一個。"""
        return float(np.max(self.residual))


@dataclass(frozen=True, eq=False)
class SweepDifference:
    """兩把尺量到的值：聲壓逐頻、梯度逐頻逐係數（兩邊都沒算導數時是 ``None``）。界線住登記簿，由呼叫端取最大來比。"""

    pressure: NDArray[np.float64]
    gradient: NDArray[np.float64] | None


def _require_same_question(candidate: SweepResult, reference: SweepResult) -> None:
    """模型、軸、係數都要是同一題，參考一定是處理器雙精度，不然比出來的不是裝置差。"""
    if reference.backend is not SolverBackend.CPU_PYDISO:
        raise DirectContractError(f"參考那一邊要是處理器雙精度，收到 {reference.backend.value}")
    for name, what in (("model_digest", "固定模型"), ("axis_digest", "軸"), ("coefficient_digest", "係數"), ("coefficient_keys", "係數名字")):
        if getattr(candidate, name) != getattr(reference, name):
            raise DirectContractError(f"兩邊的{what}不同，不能比")
    if candidate.active_derivatives is not None or reference.active_derivatives is not None:  # 先看這個：兩邊的 dp_dc 都是空的，不擋就只比了聲壓
        raise DirectContractError("有一邊只算了一部分係數的導數，不能比：裝置對照要逐個係數都算過")
    if (candidate.dp_dc is None) != (reference.dp_dc is None):
        raise DirectContractError("一邊有導數、一邊沒有，不能比")


def compare_sweeps(candidate: SweepResult, reference: SweepResult) -> SweepDifference:
    """顯卡那一份對處理器那一份；梯度逐個係數比。"""
    _require_same_question(candidate, reference)
    gradient = None
    if candidate.dp_dc is not None and reference.dp_dc is not None:
        gradient = gradient_differences(candidate.dp_dc, reference.dp_dc)
    return SweepDifference(pressure_differences(candidate.pressure, reference.pressure), gradient)


def compare_along_sizes(candidate: SweepResult, reference: SweepResult, dc_dsize: NDArray[np.complex128]) -> NDArray[np.float64]:
    """伴隨梯度改沿著尺寸比，回 [頻, 尺寸]：兩邊各自的 ``dp_dc`` 乘同一份材料導數 ``dc_dsize`` [頻, 係數, 尺寸]，照乘不取共軛。

    量法跟逐個係數那一把是同一支，零參考照樣只收恰零。對哪個尺寸都沒有份的係數（那幾列全零）錯了，這裡看不到。
    """
    _require_same_question(candidate, reference)
    ours, theirs = candidate.dp_dc, reference.dp_dc
    if ours is None or theirs is None:
        raise DirectContractError("沒有伴隨導數，不能沿著尺寸比")
    if ours.shape != theirs.shape:  # 只剩一個係數的那一邊會被攤成每個係數都一樣
        raise DirectContractError(f"兩邊伴隨導數的形狀不同：{ours.shape} 對 {theirs.shape}，不能比")
    if dc_dsize.ndim != 3 or dc_dsize.shape[:2] != (theirs.shape[0], theirs.shape[-1]):
        raise DirectContractError(f"材料導數的形狀 {dc_dsize.shape} 對不上，前兩格要是 [頻, 係數] ＝ {(theirs.shape[0], theirs.shape[-1])}")
    return gradient_differences(np.einsum("fsrk,fkp->fsrp", ours, dc_dsize), np.einsum("fsrk,fkp->fsrp", theirs, dc_dsize))


# ---- 求解 ----

_LOG = logging.getLogger(__name__)

# 匯入時就綁住：指名用這一支的，才走全程留在顯存的那一條；別的分解器只收得下主機的矩陣，照走原路。
_CUDSS = gpu_factor.nvmath_factor


class _OpenModel:
    """開著的模型：組裝器、右側與這一套求解的分解資源。右側另存可寫的一份，分解器的介面不收唯讀陣列。

    指名正式 cuDSS 的走 :class:`~aosr.physics.gpu_resident_sweep.ResidentSweep`，矩陣在顯存裡組、伴隨也在顯存裡縮約；其餘的在處理器
    組，逐頻的矩陣整場重用同一張，跟分解資源一起放掉。"""

    def __init__(self, fixed: FixedModel) -> None:
        self.fixed = fixed
        self._system = slab_system(fixed)
        self._loads = [row.copy() for row in fixed.loads]
        self._sampling = fixed.samples.astype(np.complex128)  # 取樣每頻都要乘複數的解；先換一次，不讓每一頻各換一份
        # 取樣碰得到哪幾個自由度也在這裡就定下來，之後一律從這一份看：交進來的陣列唯讀，形狀卻還改得動。
        self._sampled = _frozen(np.flatnonzero(self._sampling.any(axis=0)))
        self._matrix: ReusedSystem | None = None
        self._sweep: ColumnSweep | ResidentSweep | None = None

    def close(self) -> None:
        sweep, self._sweep, self._matrix = self._sweep, None, None
        if sweep is not None:
            sweep.close()

    def _sweep_for(self, settings: BackendSettings) -> ColumnSweep | ResidentSweep:
        """同一套設定沿用同一份分解；換了設定就先放掉舊的。"""
        if self._sweep is None or self._sweep.settings != settings:
            self.close()
            self._sweep = ResidentSweep(self._system, settings) if settings.factor_factory is _CUDSS else ColumnSweep(settings)
        return self._sweep

    def _solved(self, sweep: ColumnSweep | ResidentSweep, columns: Sequence[NDArray[np.complex128]], names: Sequence[str],
                coefficients: NDArray[np.complex128], frequency: float) -> SolvedColumns:
        if isinstance(sweep, ResidentSweep):
            return sweep.solve(coefficients, frequency)
        if self._matrix is None:
            self._matrix = ReusedSystem(self._system)
        return sweep.solve(self._matrix.at(coefficients, frequency), columns, names=names, frequency_hz=frequency)

    def _on_card(self, blocks: Sequence[BasisBlock]) -> Wanted | None:
        """伴隨留在顯存縮約要的那幾樣；回 None 就照舊把解拉回主機、用延長精度縮約，答案過同一把尺，只是慢。

        退回去的有兩種：這一組一個自由度都沒碰到（沒有東西可縮），或位置表排不下（太大，或自由度的號碼超過 32 位元），後面這種留一句警告。"""
        if not any(len(block.nodes) for block in blocks):
            return None
        too_big = oversized(blocks, self._sampled)
        if too_big is not None:
            _LOG.warning("伴隨縮約不上顯卡，退回處理器延長精度那一支（較慢）：%s", too_big)
            return None
        return Wanted(tuple(blocks), len(self.fixed.source_keys), self._sampled)

    def run(self, request: SweepInput) -> SweepResult:
        fixed, sweep = self.fixed, self._sweep_for(request.backend)
        frequencies, count = request.frequencies_hz, len(fixed.source_keys)
        shape = len(frequencies), count, len(fixed.receiver_keys)
        names, columns = tuple(f"source:{key}" for key in fixed.source_keys), list(self._loads)
        active, wanted, blocks = request.active_coefficients, np.zeros(0, dtype=np.int64), []
        slope: NDArray[np.complex128] | None = None  # 最後一軸是真的要算的那幾個係數
        if request.need_derivative:
            names += tuple(f"receiver:{key}" for key in fixed.receiver_keys)
            columns += list(self._sampling)
            whole = self._system.blocks()
            wanted = np.arange(len(whole)) if active is None else np.flatnonzero(active)
            blocks = [whole[index] for index in wanted.tolist()]
            slope = np.empty((*shape, len(blocks)), dtype=np.complex128)
        on_card = None
        if isinstance(sweep, ResidentSweep):
            sweep.load(columns, names=names)
            on_card = None if slope is None else self._on_card(blocks)
        # 在卡上縮約的那條只拉回取樣碰得到的那幾列，其餘留零：取樣矩陣在那裡也是零，乘出來跟拉回整份解逐位相同。
        forward = np.zeros((self._system.size, count) if on_card is not None else (0, 0), dtype=np.complex128)
        pressure, residual = np.empty(shape, dtype=np.complex128), np.empty((len(frequencies), len(names)))
        steps = []
        for index, frequency in enumerate(frequencies):
            if isinstance(sweep, ResidentSweep) and on_card is not None and slope is not None:
                solved, products = sweep.solve_gradient(request.coefficients[index], frequency, on_card)
                forward[on_card.sampled] = solved.solutions
                slope[index] = -self._system.scales(frequency)[wanted] * products
            else:
                solved = self._solved(sweep, columns, names, request.coefficients[index], frequency)
                forward = solved.solutions[:, :count]
                if slope is not None:
                    slope[index] = coefficient_sensitivity(forward, solved.solutions[:, count:], blocks, self._system.scales(frequency)[wanted])
            pressure[index] = (self._sampling @ forward).T
            residual[index] = solved.residuals
            steps.append(solved.refinement_steps)
            if not np.all(np.isfinite(pressure[index])) or (slope is not None and not np.all(np.isfinite(slope[index]))):
                raise DirectSolveError(f"直解出現非有限數：{frequency} Hz 的聲壓或導數")
        part = None if slope is None or active is None else ActiveDerivatives(coefficient_keys=fixed.coefficient_keys, mask=active, values=slope)
        target = request.backend.refinement_target
        short = () if target is None else tuple(
            frequency for frequency, row in zip(frequencies, residual, strict=True) if np.max(row) > target)
        return SweepResult(
            model_id=request.model_id, model_digest=fixed.digest, axis_digest=sweep_axis_digest(
                frequencies_hz=frequencies, sources=fixed.source_keys, receivers=fixed.receiver_keys,
                coefficient_keys=fixed.coefficient_keys, coefficient_units=fixed.coefficient_units),
            coefficient_digest=f"coefficients-v1:{_array_digest(request.coefficients)}", backend=request.backend.backend,
            frequencies_hz=frequencies, sources=fixed.source_keys, receivers=fixed.receiver_keys,
            coefficient_keys=fixed.coefficient_keys, pressure=_frozen(pressure),
            dp_dc=_frozen(slope) if slope is not None and part is None else None, active_derivatives=part,
            residual=_frozen(residual), residual_names=names,
            refinement_steps=tuple(steps), refinement_target=target, short_of_target_hz=short)


class DirectSolver:
    """開模型、求值、釋放。上層只拿得到識別字串與不可寫的結果，拿不到矩陣、分解器或檔案位置。"""

    def __init__(self) -> None:
        self._models: dict[str, _OpenModel] = {}
        self._retired: set[str] = set()
        self._closed = False

    def __enter__(self) -> DirectSolver:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def open_model(self, fixed: FixedModel) -> str:
        """回一個不透明識別；同一份固定模型開兩次就是兩個識別。這一步還不分解，第一次求值才做。"""
        if self._closed:
            raise DirectSolveError("求解物件已關閉")
        model_id = f"direct-model:{uuid.uuid4().hex}"
        self._models[model_id] = _OpenModel(fixed)
        return model_id

    def solve(self, request: SweepInput) -> SweepResult:
        """照輸入的頻率次序逐頻解。求解途中出任何事就放掉這個模型、識別作廢，往外丟的仍是那一件事；輸入不合約定則只拒這一題。"""
        model = self._models.get(request.model_id)
        if model is None:
            raise UnknownModelError("模型識別不是這裡開的，或已經關閉")
        fixed = model.fixed
        for name, asked, held in (
                ("聲源", request.sources, fixed.source_keys), ("座位", request.receivers, fixed.receiver_keys),
                ("係數", request.coefficient_keys, fixed.coefficient_keys),
                ("係數單位", request.coefficient_units, fixed.coefficient_units)):
            if asked != held:
                raise DirectContractError(f"{name}跟模型的不同（鍵與次序都要一樣）：收到 {asked}，模型是 {held}")
        require_supported(request.backend.backend)
        with _given_back(partial(self.close_model, request.model_id)):
            return model.run(request)

    def close_model(self, model_id: str) -> None:
        """放掉一個模型的全部資源；已經放掉的可以再叫一次，不是這裡開的就報錯。"""
        model = self._models.pop(model_id, None)
        if model is None:
            if model_id not in self._retired:
                raise UnknownModelError("模型識別不是這裡開的")
            return
        self._retired.add(model_id)
        model.close()

    def close(self) -> None:
        """放掉全部模型；一個放不掉不會擋住其他的。"""
        self._closed = True
        failure: Exception | None = None
        for model_id in tuple(self._models):
            try:
                self.close_model(model_id)
            except Exception as exc:  # 先把其他的也放掉，再報第一個
                failure = failure or exc
        if failure is not None:
            raise failure
