"""一間房的完整模型算子與它的指紋（#2208 K1，從 ``fem_reduced`` 抽出來）：完整算子、固定圖層、算子摘要、兩種網格雜湊。

不碰降階：替身的投影、小矩陣與完整解的求解器都留在原檔，這裡只收「還沒解」的那一份。指紋的位元組框架逐位照舊。
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.geometry.patch_keys import PatchKey, PatchKeys, boundary_patches, wall_patch_keys
from aosr.geometry.room_shell_mesh import ShellMesh
from aosr.geometry.shoebox import Point
from aosr.geometry.shoebox_mesh import ShoeboxMesh
from aosr.physics.fem_helmholtz import Impedance, P2Operators

_MESH_FIELDS = ("nodes", "tetrahedra", "boundary_triangles", "boundary_wall_indices")
_SHELL_MESH_FIELDS = ("nodes", "tetrahedra", "boundary_triangles", "boundary_layers")


@dataclass(frozen=True)
class ShellLayers:
    """非長方形房間（#1403 第四刀 e1）的房間殼網格：每個圖層的邊界質量、設計面片各是哪一個圖層、固定圖層的逐頻阻抗。

    設計面片（外框牆整面或分區，與斜牆分區，#2026 第二棒）一個對一個圖層；整面斜牆不是設計面片，照固定材質疊進系統。
    固定圖層的阻抗照頻率值查（匯出時照要算的頻率軸列好），查不到就停，不猜。
    """

    layer_mass: Mapping[str, csr_matrix[np.float64]]
    patch_layers: Mapping[PatchKey, str]
    fixed_impedances: Mapping[str, Mapping[float, Impedance | None]]

    def __post_init__(self) -> None:
        design = list(self.patch_layers.values())
        if len(set(design)) != len(design):
            raise ValueError("兩個設計面片不能對到同一個圖層")
        if set(design) & set(self.fixed_impedances):
            raise ValueError("固定圖層不能同時是設計面片")
        if set(design) | set(self.fixed_impedances) != set(self.layer_mass):
            raise ValueError("網格的每個圖層都要是設計面片或固定圖層，恰好一次")

    def fixed_layers(self) -> tuple[str, ...]:
        return tuple(sorted(self.fixed_impedances))

    def fixed_at(self, frequency_hz: float) -> tuple[Impedance | None, ...]:
        """固定圖層照 :meth:`fixed_layers` 的順序，在這個頻率的阻抗（None＝硬牆）。"""
        try:
            return tuple(self.fixed_impedances[name][float(frequency_hz)] for name in self.fixed_layers())
        except KeyError:
            raise ValueError(f"固定圖層沒有 {frequency_hz!r} Hz 的阻抗（匯出時沒列這個頻率）") from None


@dataclass(frozen=True)
class FullOperators:
    """一間房的完整模型：P2 算子、每支喇叭的點源右側、每個座位的取值列、網格雜湊與物理身分。"""

    p2: P2Operators
    source_points: Mapping[str, Point]
    receiver_points: Mapping[str, Point]
    sources: Mapping[str, NDArray[np.complex128]]
    receivers: Mapping[str, NDArray[np.float64]]
    density_kg_m3: float
    sound_speed_m_s: float
    mesh_hash: str
    physics_identity: str
    patch_keys: PatchKeys = boundary_patches()
    shell: ShellLayers | None = None

    @property
    def stiffness(self) -> csr_matrix[np.float64]:
        return self.p2.stiffness

    @property
    def mass(self) -> csr_matrix[np.float64]:
        return self.p2.mass

    @property
    def boundary(self) -> tuple[csr_matrix[np.float64], ...]:
        """面片邊界質量，順序由方案的 ``patch_keys`` 指定；房間殼照面片對到的圖層取。"""
        if self.shell is not None:
            # 分區整塊落在平面外面（或窄到被捨掉）就沒有圖層：那一片的 B 是零。
            empty = csr_matrix(self.p2.stiffness.shape, dtype=np.float64)
            return tuple(self.shell.layer_mass[self.shell.patch_layers[key]] if key in self.shell.patch_layers else empty
                         for key in self.patch_keys)
        return tuple(self.p2.zone_boundary_mass[wall][zone] if zone else self.p2.boundary_mass[wall]
                     for wall, zone in wall_patch_keys(self.patch_keys))

    @property
    def fixed_boundary(self) -> tuple[csr_matrix[np.float64], ...]:
        """固定圖層（斜牆）的邊界質量，照 :meth:`ShellLayers.fixed_layers` 的順序；長方體沒有。"""
        return () if self.shell is None else tuple(self.shell.layer_mass[name] for name in self.shell.fixed_layers())

    def fixed_coefficients(self, frequency_hz: float) -> NDArray[np.complex128]:
        """固定圖層在這個頻率的 ``jωρ/Z``（硬牆為 0）；長方體是空的。"""
        if self.shell is None:
            return np.zeros(0, dtype=np.complex128)
        return fixed_coefficients(frequency_hz, self.shell.fixed_at(frequency_hz), density_kg_m3=self.density_kg_m3)


def fixed_coefficients(frequency_hz: float, impedances: Sequence[Impedance | None], *,
                       density_kg_m3: float) -> NDArray[np.complex128]:
    """固定圖層的 ``jωρ/Z``，算式跟 :func:`system_coefficients` 同一個（硬牆為 0）。"""
    omega = 2.0 * math.pi * frequency_hz
    return np.asarray([0j if value is None else 1j * omega * density_kg_m3 / value for value in impedances],
                      dtype=np.complex128)


def operators_digest(operators: FullOperators) -> str:
    """完整模型輸出的 SHA-256；CSR 正規化，不收物理身分、不改輸入。

    物理層不能拿報告層的 ``feed_segment``，此處使用相同的名稱、零位元組、八位元組長度框架。
    浮點陣列先核雙精度，索引統一 int64；所有位元組固定小端與 C 順序。
    """
    digest = hashlib.sha256()

    def feed(label: str, content: bytes) -> None:
        digest.update(label.encode() + b"\0" + len(content).to_bytes(8, "big") + content)

    def array(label: str, values: NDArray[np.generic], dtype: np.dtype[np.generic]) -> None:
        if values.dtype != dtype:
            raise ValueError(f"完整模型 {label} 必須是 {dtype}，收到 {values.dtype}")
        feed(label + ".shape", np.asarray(values.shape, dtype="<i8").tobytes())
        feed(label + ".data", np.ascontiguousarray(values, dtype=dtype.newbyteorder("<")).tobytes())

    for label, matrix in (("K", operators.stiffness), ("M", operators.mass),
                           *((f"B.{index}", item) for index, item in enumerate(operators.boundary))):
        normalized = matrix.copy()
        normalized.sum_duplicates()
        normalized.sort_indices()
        normalized.eliminate_zeros()
        feed(label + ".shape", np.asarray(normalized.shape, dtype="<i8").tobytes())
        feed(label + ".indptr", np.asarray(normalized.indptr, dtype="<i8").tobytes())
        feed(label + ".indices", np.asarray(normalized.indices, dtype="<i8").tobytes())
        array(label, normalized.data, np.dtype(np.float64))
    for label, values, dtype in (("sources", operators.sources, np.dtype(np.complex128)),
                                  ("receivers", operators.receivers, np.dtype(np.float64))):
        feed(label + ".names", json.dumps(sorted(values), ensure_ascii=False).encode())
        for name in sorted(values):
            array(label + "." + name, values[name], dtype)
    feed("patch_keys", json.dumps([[wall.wall_name(), zone] for wall, zone in operators.patch_keys]).encode())
    if operators.shell is not None:  # 長方體不多收這幾格，原指紋逐位不變
        shell = operators.shell
        # 整塊被裁掉的分區沒有圖層（B 是零），記成 null。
        feed("shell.patch_layers", json.dumps([shell.patch_layers.get(key) for key in operators.patch_keys]).encode())
        feed("shell.fixed", json.dumps(_fixed_document(shell)).encode())
        for name, matrix in zip(shell.fixed_layers(), operators.fixed_boundary, strict=True):
            normalized = matrix.copy()
            normalized.sum_duplicates()
            normalized.sort_indices()
            normalized.eliminate_zeros()
            feed(f"F.{name}.indptr", np.asarray(normalized.indptr, dtype="<i8").tobytes())
            feed(f"F.{name}.indices", np.asarray(normalized.indices, dtype="<i8").tobytes())
            array(f"F.{name}", normalized.data, np.dtype(np.float64))
    feed("density", float(operators.density_kg_m3).hex().encode())
    feed("sound_speed", float(operators.sound_speed_m_s).hex().encode())
    feed("mesh_hash", operators.mesh_hash.encode())
    return digest.hexdigest()


def _fixed_document(shell: ShellLayers) -> dict[str, list[list[object]]]:
    """固定圖層逐頻阻抗的正規寫法：頻率與實虛部都用 hex，頻率由低到高。"""
    return {name: [[frequency.hex(), None if value is None else [complex(value).real.hex(), complex(value).imag.hex()]]
                   for frequency, value in sorted(shell.fixed_impedances[name].items())]
            for name in shell.fixed_layers()}


def mesh_hash(mesh: ShoeboxMesh) -> str:
    """串名稱、dtype、形狀與 C 順序位元組做 SHA-256；只有分區網格附加區代號。

    整面（None 或全空字串）仍只量原有四欄，保持原雜湊逐位不變。
    """
    digest = hashlib.sha256()
    fields: tuple[str, ...] = _MESH_FIELDS
    if mesh.boundary_zone_ids is not None and np.any(mesh.boundary_zone_ids != ""):
        fields = (*fields, "boundary_zone_ids")
    for name in fields:
        array = np.ascontiguousarray(getattr(mesh, name))
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def shell_mesh_hash(mesh: ShellMesh) -> str:
    """房間殼網格：四個陣列（名稱、dtype、形狀、C 順序位元組）加圖層名，SHA-256。"""
    digest = hashlib.sha256()
    for name in _SHELL_MESH_FIELDS:
        array = np.ascontiguousarray(getattr(mesh, name))
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    digest.update(json.dumps(list(mesh.layer_names), ensure_ascii=False).encode())
    return digest.hexdigest()
