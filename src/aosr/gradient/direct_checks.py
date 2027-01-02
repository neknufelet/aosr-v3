"""直解開跑前的六項檢查：取得固定模型、逐項核過、留一份讀得懂的證據（#2208 B3）。

方案怎麼翻成房間輸入、起點的係數從哪裡來在 :mod:`aosr.gradient.direct_start`；這裡只收備好的一包（:class:`StartJob`）。

:func:`run_start_checks` 照便宜到貴做完六項，任何一項不過就丟 :class:`StartRefused`，後面的不做、也不換裝置重試：

1. 網格品質、體積、每一片的面積跟房間殼相符；2. 喇叭與座位都在每一片最深貼材之外；3. 每一種可達材料的端點與修正後 ``Z′``
不生能量；4. 起點同 8 頻，顯卡與處理器各自真解，聲壓與每個能連續調的尺寸的伴隨梯度過兩把尺；5. 顯卡自己算的**全頻**複數雙精度聲壓原封不動交給
顯卡單精度鏈與處理器雙精度，兩邊先回報收到什麼、逐位相同才比六類搜尋目標；6. 頻率軸跟評分要的逐點相同。

明選處理器的工作第 4、5 項寫「裝置對照不適用」，另外在處理器上真解 8 頻驗收解殘差；那一份證據不能拿去當顯卡已驗。

這支檔也是第 5 項的處理器參考行程（``python -m aosr.gradient.direct_checks``）：從標準輸入收整包輸入，回收到的指紋與分數。
證據（:class:`StartCheck`）由工作那一層寫進 ``project.json`` 的 ``start_check``，接續時用 :func:`require_start_check` 重核。
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Final, Literal, NamedTuple, Self, cast

import jax
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, model_validator

from aosr import runtime
from aosr.config.construction_environment import construction_environment
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.geometry.patch_keys import FREQUENCY_UNIT, SlabPatch, SlabRoomInput, surface_id
from aosr.geometry.room_shell_mesh import LINED_MESH_MIN_QUALITY, tetrahedron_quality
from aosr.geometry.slab_room_mesh import SlabMeshRules, slab_build_digest
from aosr.gradient.direct_cache import HeldModel, ManagedRoot, cache_key, hold_fixed_model
from aosr.gradient.direct_objective import SWEEP_VERSION, DirectInputError, DirectObjective, FourRoutes, MaterialState
from aosr.gradient.gpu import (
    SIZE_WAYS, Device, DirectSweepComparison, GradientOf, PrecisionComparison, PrecisionReading, direct_sweep_comparison, raw_coefficients,
    require_direct_rulers, require_precision, six_category_precision_comparison, size_key,
)
from aosr.gradient.impedance_angles import PatchRoutes
from aosr.gradient.direct_reach import MaterialReach, ReachRefused, passive_reading
from aosr.gradient.surface_design import SurfaceDesign
from aosr.physics.direct_api import (
    BackendSettings, DirectSolver, FixedModel, SolverBackend, SweepInput, SweepResult, compare_along_sizes, compare_sweeps,
)
from aosr.scoring.six_category_jax import SixCategoryConstants

NOT_APPLICABLE: Final = "裝置對照不適用（明選 CPU）"
SAMPLE_COUNT: Final = 8
CHECK_NAMES: Final = {1: "網格品質、體積與面片", 2: "喇叭與座位在最大占位之外", 3: "可達材料不生能量",
                      4: "同 8 頻聲壓與伴隨梯度，顯卡對處理器", 5: "同一份全頻聲壓的六類搜尋目標，顯卡單精度對處理器雙精度",
                      6: "頻率軸完整覆蓋計分範圍"}
_DEVICE_CHECKS: Final = (4, 5)
_DEVICE_WORDS: Final = {"gpu": "顯卡", "cpu": "處理器"}
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
type Vector = NDArray[np.float64]


# ---- 開跑快照 ----

class SizeSlopes(NamedTuple):
    """起點每一個能連續調的尺寸：給人看的名字，與係數對它往大、往小兩側的導數 [頻, 係數, 尺寸]。兩種裝置乘同一份。"""

    names: tuple[str, ...]
    larger: NDArray[np.complex128]
    smaller: NDArray[np.complex128]


@dataclass(frozen=True, eq=False, kw_only=True)
class StartJob:
    """一場搜尋起點的全部輸入。``coefficients`` 拿開好的固定模型算起點的複數係數 [頻, 係數]，係數有哪幾格要切完網格才知道；
    ``slopes`` 給同一個起點、指定那幾個頻點的材料導數。``settings`` 是（設定名, 指紋），兩邊裝置要收到同一份。"""

    device: Device
    room: SlabRoomInput
    rules: SlabMeshRules
    reach: MaterialReach
    density_kg_m3: float
    program_fingerprint: str
    settings: tuple[tuple[str, str], ...]
    constants: SixCategoryConstants
    designs: tuple[SurfaceDesign, ...]
    theta: tuple[float, ...]
    coefficients: Callable[[FixedModel], NDArray[np.complex128]]
    slopes: Callable[[FixedModel, Sequence[int]], SizeSlopes]
    scattering: NDArray[np.float64]
    constant_material: NDArray[np.bool_]
    cpu: BackendSettings
    gpu: BackendSettings | None
    # 搜尋那一側接著要用的兩樣（#2286）：起點會動的係數（給了，第 5 項的全頻求解就連伴隨一起解，第 0 步沿用），與共用的評分編譯。
    moving: Callable[[FixedModel], NDArray[np.bool_]] | None = None
    scorer: Callable[[FixedModel], RoomScorer] | None = None

    def __post_init__(self) -> None:
        if self.cpu.backend is not SolverBackend.CPU_PYDISO:
            raise ValueError("處理器那一套求解設定不是處理器的")
        if self.device == "gpu" and (self.gpu is None or self.gpu.backend is not SolverBackend.GPU_CUDSS):
            raise ValueError("顯卡工作要給顯卡的求解設定；不改用處理器")
        if self.device == "cpu" and self.gpu is not None:
            raise ValueError("明選 CPU 的工作不收顯卡的求解設定")
        if len(self.theta) != sum(len(design.variables) for design in self.designs) or not all(map(math.isfinite, self.theta)):
            raise ValueError("起點的參數數目跟材料設計不合，或有非有限數")


# ---- 證據 ----

class CheckRecord(BaseModel):
    """一項前檢：狀態、一句白話與讀數。"""

    model_config = _FROZEN
    number: int
    name: str
    status: Literal["passed", "failed", "not_applicable", "not_run"]
    detail: str
    values: dict[str, JsonValue]


class StartCheck(BaseModel):
    """六項前檢的完整證據。處理器工作的第 4、5 項只能是不適用，顯卡工作不准有不適用。``room_digest`` 是房間輸入加切法設定的摘要。"""

    model_config = _FROZEN
    version: Literal["StartCheck.v1"] = "StartCheck.v1"
    device: Device
    room_digest: str
    program_fingerprint: str
    theta_hex: tuple[str, ...]
    model_digest: str | None
    cache: str | None
    checks: tuple[CheckRecord, ...]
    cpu_verification: dict[str, JsonValue] | None

    @model_validator(mode="after")
    def _honest(self) -> Self:
        if [(item.number, item.name) for item in self.checks] != list(CHECK_NAMES.items()):
            raise ValueError("前檢證據要照順序剛好六項")
        for item in self.checks:
            waived = self.device == "cpu" and item.number in _DEVICE_CHECKS
            if waived and item.status not in ("not_applicable", "not_run"):
                raise ValueError(f"明選 CPU 的工作，第 {item.number} 項不能寫成比過裝置")
            if (item.status == "not_applicable") != (waived and item.detail == NOT_APPLICABLE and item.status != "not_run"):
                raise ValueError(f"第 {item.number} 項不能寫不適用；只有明選 CPU 的第 4、5 項可以")
        if self.device == "gpu" and self.cpu_verification is not None:
            raise ValueError("顯卡工作的證據不收處理器驗證那一格")
        return self

    @property
    def gpu_verified(self) -> bool:
        return self.device == "gpu" and all(item.status == "passed" for item in self.checks)

    @property
    def accepted(self) -> bool:
        """准不准開跑：顯卡六項全過；處理器四項全過、兩項不適用，而且處理器驗證做過。"""
        if self.device == "gpu":
            return self.gpu_verified
        return self.cpu_verification is not None and all(
            item.status == ("not_applicable" if item.number in _DEVICE_CHECKS else "passed") for item in self.checks)


class StartRefused(ValueError):
    """有一項不過，拒絕開跑；``check`` 是到那一步為止的證據，``number`` 是哪一項，``surfaces`` 是落在哪幾片（跟區無關是空的）。"""

    def __init__(self, message: str, check: StartCheck, number: int, surfaces: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.check, self.number, self.surfaces = check, number, surfaces


def require_start_check(check: StartCheck, *, room_digest: str, model_digest: str, device: Device, asked: GradientQuestion | None) -> None:
    """接續前重核：同一間房、同一份模型、同一種裝置，全部過了；顯卡那兩項拿存下的讀數照現在的登記尺再判一次。

    ``asked`` 是重建的起點在第 4 項該怎麼比，顯卡工作一定要給：讀數自己說得通還不夠，要是同一題。明選處理器的沒有這一題。"""
    if check.device != device:
        raise ValueError(f"開跑前檢是{_DEVICE_WORDS[check.device]}工作的，裝置跟現在這一場的{_DEVICE_WORDS[device]}不同；要重新前檢")
    if (check.room_digest, check.model_digest) != (room_digest, model_digest):
        raise ValueError("開跑前檢是別的房間輸入或別的固定模型；要重新前檢")
    if not check.accepted:
        raise ValueError("開跑前檢沒有全過，不能開跑或接續")
    if device == "gpu":
        comparison = DirectSweepComparison.model_validate(check.checks[3].values["comparison"])
        _require_same_question(comparison, asked)
        require_direct_rulers(comparison)
        require_precision(PrecisionComparison.model_validate(check.checks[4].values["comparison"]))


# ---- 幾何小工具 ----

class CheckFailed(ValueError):
    """一項前檢沒過，知道落在哪幾片。"""

    def __init__(self, text: str, surfaces: tuple[str, ...]) -> None:
        super().__init__(text)
        self.surfaces = surfaces


def _rows(corners: Sequence[tuple[float, float, float]]) -> Vector:
    return np.asarray(corners, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class _Face:
    """房間殼一個圖層：名字（面片代號；整面斜牆是圖層名）、它的三角形 [n, 3, 3] 與朝房內的單位法向。"""

    name: str
    triangles: Vector
    normal: Vector
    patch: SlabPatch | None

    def heights(self, points: Vector) -> Vector:
        """每一點離這面多遠（往房內為正）。"""
        return np.asarray((points - self.triangles[0, 0]) @ self.normal, dtype=np.float64)

    def covers(self, points: Vector, slack_m: float) -> NDArray[np.bool_]:
        """每一點沿法向落下來在不在這一面裡（邊緣放 ``slack_m``）。"""
        inside = np.zeros(len(points), dtype=np.bool_)
        for a, b, c in self.triangles:
            edges = ((a, b), (b, c), (c, a))
            inward = [np.cross(self.normal, (end - start) / np.linalg.norm(end - start)) for start, end in edges]
            inside |= np.all([(points - start) @ side >= -slack_m for (start, _), side in zip(edges, inward, strict=True)], axis=0)
        return inside

    def area(self) -> float:
        return float(_areas(self.triangles).sum())


def _areas(triangles: Vector) -> Vector:
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return np.asarray(np.linalg.norm(cross, axis=1) / 2.0, dtype=np.float64)


def _faces(room: SlabRoomInput) -> tuple[_Face, ...]:
    patches = {patch.layer: patch for patch in room.patches if patch.layer is not None}
    layers: dict[str, list[Vector]] = {}
    for triangle in room.shell.shell:
        layers.setdefault(triangle.layer, []).append(_rows((triangle.a, triangle.b, triangle.c)))
    found = []
    for layer, rows in layers.items():
        triangles, patch = np.stack(rows), patches.get(layer)
        cross = np.cross(triangles[0, 1] - triangles[0, 0], triangles[0, 2] - triangles[0, 0])
        found.append(_Face(layer if patch is None else surface_id(patch.key), triangles, cross / np.linalg.norm(cross), patch))
    return tuple(found)


def _place_words(room: SlabRoomInput, faces: Sequence[_Face], point: Vector) -> str:
    """這個位置在哪一片的貼材範圍裡；都不在就說最靠近哪一片。"""
    at, slack = point[None, :], room.mesh.weld_m
    heights = {face.name: float(face.heights(at)[0]) for face in faces if face.covers(at, slack)[0]}
    lined = [face.name for face in faces if face.patch is not None and face.name in heights
             and heights[face.name] <= face.patch.depth_limit_m]
    where = "、".join(lined) + " 的貼材範圍" if lined else f"最靠近 {min(heights, key=heights.__getitem__)}" if heights else "房間外"
    return f"{where}，座標約 ({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) m"


type Values = dict[str, JsonValue]


# ---- 第 1、2、3、6 項 ----

def mesh_reading(room: SlabRoomInput, fixed: FixedModel) -> Values:
    """第 1 項：最扁的四面體、總體積，與每一片外表面的面積，全部拿房間殼當獨立參照。"""
    points, cells, faces, weld = fixed.mesh_points, fixed.mesh_cells, _faces(room), room.mesh.weld_m
    centred = np.asarray(points - points.mean(axis=0), dtype=np.float64)
    quality = tetrahedron_quality(centred, cells)
    worst = int(np.argmin(quality))
    if not quality[worst] >= LINED_MESH_MIN_QUALITY:
        raise ValueError(f"網格品質不夠：最扁的四面體 {quality[worst]:.3g}，下限 {LINED_MESH_MIN_QUALITY:g}，在"
                         f"{_place_words(room, faces, np.asarray(points[cells[worst]].mean(axis=0), dtype=np.float64))}")
    corners = centred[cells]
    volume = float(np.linalg.det(corners[:, 1:] - corners[:, :1]).sum()) / 6.0
    shell = np.concatenate([face.triangles for face in faces]) - points.mean(axis=0)
    expected = -float(np.einsum("ij,ij->i", shell[:, 0], np.cross(shell[:, 1], shell[:, 2])).sum()) / 6.0
    if abs(volume - expected) > len(cells) * weld**3 + 1e-9 * expected:
        raise ValueError(f"網格的體積 {volume:.6f} m³ 對不上房間殼的 {expected:.6f} m³")
    sides = np.sort(np.concatenate([np.delete(cells, k, axis=1) for k in range(4)]), axis=1)
    unique, counts = np.unique(sides, axis=0, return_counts=True)
    outer = np.asarray(points[unique[counts == 1]], dtype=np.float64)
    sizes, middles, owned = _areas(outer), np.asarray(outer.mean(axis=1), dtype=np.float64), np.zeros(len(outer), dtype=np.bool_)
    for face in faces:
        flat = np.all(np.abs(face.heights(outer.reshape(-1, 3)).reshape(-1, 3)) <= weld, axis=1)
        mine = flat & face.covers(middles, weld) & ~owned  # 重心可能正好落在殼的對角線上，邊緣放一個焊接距離
        owned |= mine
        found, wanted = float(sizes[mine].sum()), face.area()
        if abs(found - wanted) > (len(outer) + 1) * weld**2 + 1e-9 * wanted:
            raise ValueError(f"{face.name} 的網格面積 {found:.6f} m² 對不上房間殼的 {wanted:.6f} m²")
    if not owned.all():
        raise ValueError(f"網格有外表面不在任何一片上：在{_place_words(room, faces, middles[int(np.argmin(owned))])}")
    return {"cell_count": len(cells), "worst_quality": float(quality[worst]), "minimum_quality": LINED_MESH_MIN_QUALITY,
            "volume_m3": volume, "surface_count": len(faces)}


def placement_reading(room: SlabRoomInput, reach: MaterialReach) -> Values:
    """第 2 項：每支喇叭、每個座位都在每一片最深貼材之外。深度取可達材料量出來的，房間輸入宣告得比它淺就停。"""
    weld, faces = room.mesh.weld_m, _faces(room)
    missing = sorted({surface_id(patch.key) for patch in room.patches} - set(reach.max_depth_m))
    if missing:
        raise ValueError(f"這幾片沒有核過可達材料：{'、'.join(missing)}")
    named = [*(("喇叭", name, point) for name, point in room.sources), *(("座位", name, point) for name, point in room.receivers)]
    places = _rows([point.as_tuple() for _, _, point in named])
    depths: dict[str, JsonValue] = {}
    blocked: dict[str, str] = {}
    for face in faces:
        deepest = reach.max_depth_m.get(face.name, 0.0)
        limit = 0.0 if face.patch is None else face.patch.depth_limit_m
        if face.patch is not None and deepest > limit + weld:
            raise ValueError(f"{face.name} 走得到 {deepest:g} m 深的材料，房間輸入的深度上限卻只有 {limit:g} m")
        depths[face.name] = limit = max(limit, deepest)
        if limit <= 0.0:
            continue
        heights = face.heights(places)
        inside = np.flatnonzero((heights <= limit + weld) & face.covers(places, weld))
        if inside.size:
            what, name, _ = named[int(inside[0])]
            blocked[face.name] = f"{what} {name} 在 {face.name} 的最大占位裡：離牆 {heights[int(inside[0])]:.3f} m，這一片最深到 {limit:g} m"
    if blocked:
        raise CheckFailed("；".join(blocked.values()), tuple(blocked))
    return {"point_count": len(named), "max_depth_m": depths}


def _material_values(job: StartJob) -> Values:
    if job.reach.frequencies_hz != job.room.frequencies_hz:
        raise ValueError("可達材料核的頻率軸跟這一場的不同")
    found = passive_reading(job.reach, density_kg_m3=job.density_kg_m3, sound_speed_m_s=job.room.mesh.sound_speed_m_s)
    return dict(found._asdict())


def axis_reading(room: SlabRoomInput, constants: SixCategoryConstants) -> Values:
    """第 6 項：頻點、次序、單位跟六類評分要的有限元素軸逐點相同，喇叭與座位也是同一組。"""
    wanted, given = tuple(float(value) for value in constants.fem_frequencies_hz), room.frequencies_hz
    if room.frequency_unit != FREQUENCY_UNIT:
        raise ValueError(f"頻率單位要是 {FREQUENCY_UNIT}，收到 {room.frequency_unit!r}")
    if given != wanted:
        missing, extra = [f for f in wanted if f not in set(given)], [f for f in given if f not in set(wanted)]
        shown = [f"{words} {len(rows)} 點（{'、'.join(repr(f) for f in rows[:4])} Hz）"
                 for words, rows in (("少了", missing), ("多了", extra)) if rows]
        raise ValueError(f"頻率軸沒有剛好蓋住計分範圍：{'；'.join(shown) or '頻點的次序不同'}")
    speakers = tuple(str(name) for name in constants.source_ids)
    if tuple(name for name, _ in room.sources) != speakers:
        raise ValueError(f"喇叭的鍵或次序跟評分的不同：{[name for name, _ in room.sources]} 對 {list(speakers)}")
    if constants.direct_distances_m.shape != (len(speakers), len(room.receivers)):
        raise ValueError(f"座位有 {len(room.receivers)} 個，評分常數是 {constants.direct_distances_m.shape[-1]} 個")
    return {"frequency_count": len(given), "first_hz": given[0], "last_hz": given[-1], "unit": room.frequency_unit}


# ---- 第 4 項：同 8 頻各自真解 ----

class GradientQuestion(NamedTuple):
    """第 4 項的梯度這一場該怎麼比：比尺寸還是逐個係數、哪幾個頻點、讀數裡只准出現哪些名字。

    開跑時照它比；接續時由重建的起點再推一次，存下的讀數要是同一題。兩邊都只走 :func:`gradient_question`。"""

    gradient_of: GradientOf
    frequencies_hz: tuple[float, ...]
    keys: tuple[str, ...]


def _both_sides(slopes: SizeSlopes, frequencies: int, coefficients: int) -> NDArray[np.complex128]:
    """往大、往小兩側接成一排 [頻, 係數, 尺寸 × 2]。接之前逐側核形狀：形狀錯的零會被當成沒有斜率，兩側的欄數也可能湊起來才對。"""
    wanted = frequencies, coefficients, len(slopes.names)
    for way, side in zip(SIZE_WAYS, (slopes.larger, slopes.smaller), strict=True):
        if side.shape != wanted:
            raise ValueError(f"{way}那一側材料導數的形狀 {side.shape} 對不上，要是 [頻, 係數, 尺寸] ＝ {wanted}")
    return np.concatenate([slopes.larger, slopes.smaller], axis=2)


def gradient_question(slopes: SizeSlopes, *, frequencies_hz: Sequence[float], coefficient_keys: Sequence[str]) -> GradientQuestion:
    """起點的材料導數 → 這一場該怎麼比。沒有能調的尺寸、或兩側導數全是零，就逐個係數比。"""
    if np.any(_both_sides(slopes, len(frequencies_hz), len(coefficient_keys))):
        return GradientQuestion("sizes", tuple(frequencies_hz), tuple(size_key(name, way) for way in SIZE_WAYS for name in slopes.names))
    return GradientQuestion("coefficients", tuple(frequencies_hz), tuple(coefficient_keys))


_GRADIENT_WORDS: Final = {"sizes": "能連續調的尺寸", "coefficients": "逐個材料係數"}


def _require_same_question(comparison: DirectSweepComparison, asked: GradientQuestion | None) -> None:
    """存下的讀數要是這個起點該比的那一題：同一種、同 8 頻、名字都在裡面。"""
    if asked is None:
        raise ValueError("顯卡工作接續時要交出這個起點第 4 項該比什麼，沒交就不收")
    if comparison.gradient_of != asked.gradient_of:
        raise ValueError(f"開跑前檢第 4 項的梯度比的是{_GRADIENT_WORDS[comparison.gradient_of]}，"
                         f"這個起點該比的是{_GRADIENT_WORDS[asked.gradient_of]}；要重新前檢")
    if comparison.frequencies_hz != asked.frequencies_hz:
        raise ValueError("開跑前檢第 4 項的頻率不是這一場該抽的那幾個；要重新前檢")
    if strange := set(comparison.gradient_keys) - set(asked.keys):
        raise ValueError(f"開跑前檢第 4 項的梯度讀數有 {len(strange)} 個名字不屬於這個起點；要重新前檢")


def sample_frequencies(axis: Sequence[float]) -> tuple[int, ...]:
    """起點對照用的頻點在軸上的位置：頭尾都要、中間照位置平均分；軸比 8 點短就全部。"""
    count = min(SAMPLE_COUNT, len(axis))
    return tuple(sorted({round(step * (len(axis) - 1) / max(1, count - 1)) for step in range(count)}))


@dataclass(frozen=True, eq=False)
class _Opened:
    """開好的模型、起點的係數，與這一場用的求解物件。"""

    job: StartJob
    fixed: FixedModel
    coefficients: NDArray[np.complex128]
    solver: DirectSolver
    model_id: str

    def solve(self, rows: Sequence[int], backend: BackendSettings, *, need: bool, active: NDArray[np.bool_] | None = None) -> SweepResult:
        room, fixed = self.job.room, self.fixed
        return self.solver.solve(SweepInput(
            model_id=self.model_id, frequencies_hz=tuple(room.frequencies_hz[row] for row in rows), frequency_unit=room.frequency_unit,
            sources=fixed.source_keys, receivers=fixed.receiver_keys, coefficient_keys=fixed.coefficient_keys,
            coefficient_units=fixed.coefficient_units, coefficients=self.coefficients[list(rows)], need_derivative=need, backend=backend,
            active_coefficients=active))


def _solve_values(opened: _Opened, gpu: BackendSettings, values: Values) -> str:
    """聲壓逐頻比；伴隨梯度只比實際可調的尺寸，尺不變（Florian 2026-12-28 核准）。回這一項過了的那句話。
    兩邊都算齊全部係數，不走搜尋那條「只算會動的」：少算一個，下面固定係數的格數與最大誤差就列不全。

    以下三項是實作細則，不在核准原話裡，見 ``docs/decisions/stage-three-direct-adjoint-rulers.md``：往大往小各比一次；沒有能調的尺寸、
    或兩側導數全是零時退回逐個係數比，不當成過了；動不到可調尺寸的固定係數不進比對也不擋，但格數、最大的原始誤差與位置照列。"""
    rows = sample_frequencies(opened.job.room.frequencies_hz)
    values["frequencies_hz"] = [opened.job.room.frequencies_hz[row] for row in rows]
    slopes = opened.job.slopes(opened.fixed, rows)
    reference = opened.solve(rows, opened.job.cpu, need=True)
    candidate = opened.solve(rows, gpu, need=True)
    values.update(cpu_worst_residual=reference.worst_residual, gpu_worst_residual=candidate.worst_residual,
                  refinement_steps=max(candidate.refinement_steps))
    found, hz = compare_sweeps(candidate, reference), reference.frequencies_hz
    asked = gradient_question(slopes, frequencies_hz=hz, coefficient_keys=reference.coefficient_keys)
    if asked.gradient_of == "sizes":
        both = _both_sides(slopes, len(hz), len(reference.coefficient_keys))
        moves = np.any(both, axis=(0, 1))
        values["sizes_without_slope"] = [name for name, moving in zip(asked.keys, moves.tolist(), strict=True) if not moving]
        gradient, fixed = compare_along_sizes(candidate, reference, both), ~np.any(both, axis=(0, 2))
        groups = {name: raw_coefficients(frequencies_hz=hz, coefficient_keys=reference.coefficient_keys, chosen=chosen,
                                         gradient=cast(Vector, found.gradient))
                  for name, chosen in (("fixed_coefficients", fixed), ("coefficients_inside_sizes", ~fixed))}
        values.update({name: group.model_dump(mode="json") for name, group in groups.items()})
        comparison = direct_sweep_comparison(
            frequencies_hz=hz, gradient_keys=asked.keys, pressure=found.pressure, gradient=gradient, gradient_of="sizes")
        compared = int(np.sum(np.any(moves.reshape(2, -1), axis=0)))
        passed = f"同 8 頻的聲壓，與 {compared} 個能連續調的尺寸往大往小的伴隨梯度，都在登記尺內"
        if compared < len(slopes.names):
            passed += f"；另 {len(slopes.names) - compared} 個在起點沒有斜率，沒得比"
        if (left := groups["fixed_coefficients"]).cells:
            passed += (f"；另有 {left.cells} 格是動不到任何可調尺寸的固定係數，不進比對、只列不擋，超過上限的 {left.over_limit} 格"
                       + ("" if left.largest is None else f"，最大原始誤差 {left.largest:.3g}（{left.frequency_hz:g} Hz）"))
    else:
        comparison = direct_sweep_comparison(frequencies_hz=hz, gradient_keys=asked.keys, pressure=found.pressure,
                                             gradient=found.gradient, gradient_of="coefficients")
        passed = "同 8 頻的聲壓與伴隨梯度都在登記尺內；起點沒有能連續調的尺寸，梯度改逐個材料係數比"
    values.update(comparison=comparison.model_dump(mode="json"), largest_pressure=max(comparison.pressure),
                  largest_gradient=max(comparison.gradient))
    require_direct_rulers(comparison)
    return passed


# ---- 第 5 項：同一份全頻聲壓，兩種裝置各評一次 ----

class RoomScorer:
    """一間房這一場評分要編譯的東西：逐片的四路阻抗（:class:`~aosr.gradient.impedance_angles.PatchRoutes`）與六類評分。

    開跑前第 5 項、往下走、重調與換樣板共用同一份（#2286），不各編各的；處理器參考是另一個行程，那一份共用不到。"""

    def __init__(self, constants: SixCategoryConstants, *, receivers: Sequence[str], air: PhysicsConstants, ranges: PorousModelRanges,
                 single_precision: bool) -> None:
        self._made_for = constants, tuple(receivers), air, ranges, single_precision
        self.routes = PatchRoutes(constants, air=air, ranges=ranges, single_precision=single_precision)
        self.objective = DirectObjective(constants, receivers=receivers)

    def require(self, constants: SixCategoryConstants, *, receivers: Sequence[str], air: PhysicsConstants, ranges: PorousModelRanges,
                single_precision: bool) -> None:
        """要評的那一包跟建這一份時的不是同一份常數、座位、空氣或精度就停：共用編譯不能變成評到別的東西。"""
        mine, *others = self._made_for
        if mine is not constants or others != [tuple(receivers), air, ranges, single_precision]:
            raise DirectInputError("共用的評分是替另一份常數、座位、空氣或精度編的")


@dataclass(frozen=True, eq=False, kw_only=True)
class SharedScoreInput:
    """交給兩邊評分的同一包東西。欄位名照求解結果的，所以評分的轉接點直接收得下；聲壓是複數雙精度 [頻, 喇叭, 座位]。"""

    model_digest: str
    axis_digest: str
    coefficient_digest: str
    frequencies_hz: tuple[float, ...]
    sources: tuple[str, ...]
    receivers: tuple[str, ...]
    coefficient_keys: tuple[str, ...]
    pressure: NDArray[np.complex128]
    theta: tuple[float, ...]
    settings: tuple[tuple[str, str], ...]
    designs: tuple[SurfaceDesign, ...]
    constants: SixCategoryConstants
    scattering: NDArray[np.float64]
    constant_material: NDArray[np.bool_]
    density_kg_m3: float
    sound_speed_m_s: float
    version: str = SWEEP_VERSION
    model_id: str = "shared"
    dp_dc: NDArray[np.complex128] | None = field(default=None)
    scorer: RoomScorer | None = field(default=None)  # 這個行程裡共用的編譯；不是輸入，不進指紋、不交給別的行程


def shared_score_input(job: StartJob, sweep: SweepResult) -> SharedScoreInput:
    return SharedScoreInput(
        model_digest=sweep.model_digest, axis_digest=sweep.axis_digest, coefficient_digest=sweep.coefficient_digest,
        frequencies_hz=sweep.frequencies_hz, sources=sweep.sources, receivers=sweep.receivers, coefficient_keys=sweep.coefficient_keys,
        pressure=sweep.pressure, theta=job.theta, settings=job.settings, designs=job.designs, constants=job.constants,
        scattering=np.asarray(job.scattering), constant_material=np.asarray(job.constant_material), density_kg_m3=job.density_kg_m3,
        sound_speed_m_s=job.room.mesh.sound_speed_m_s, version=sweep.version)


# 收到的每一格 → 不同時怎麼說。
_RECEIVED_WORDS: Final = {
    "frequencies": "頻率鍵", "sources": "喇叭鍵", "receivers": "座位鍵", "pressure": "聲壓", "digests": "模型、軸或係數的摘要",
    "theta": "參數", "settings": "設定", "designs": "材料設計", "constants": "六類常數", "materials": "散射或實測遮罩", "air": "空氣條件"}


class ReceivedFingerprints(BaseModel):
    """這一邊真正收到的東西，每一格各自的 SHA-256；數字照位元組，不經十進位。"""

    model_config = _FROZEN
    frequencies: str
    sources: str
    receivers: str
    pressure: str
    digests: str
    theta: str
    settings: str
    designs: str
    constants: str
    materials: str
    air: str


_DESIGNS: Final[TypeAdapter[tuple[SurfaceDesign, ...]]] = TypeAdapter(tuple[SurfaceDesign, ...])


def _sha(*parts: str | bytes | NDArray[np.generic]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        array = isinstance(part, np.ndarray)
        head = f"{part.dtype.str}{part.shape}" if isinstance(part, np.ndarray) else ""
        body = np.ascontiguousarray(part).tobytes() if array else part.encode("utf-8") if isinstance(part, str) else cast(bytes, part)
        digest.update(f"{head}:{len(body)}:".encode())
        digest.update(body)
    return digest.hexdigest()


def _hex(values: Sequence[float]) -> str:
    return " ".join(float(value).hex() for value in values)


def received_fingerprints(shared: SharedScoreInput) -> ReceivedFingerprints:
    constants = [part for name, value in zip(shared.constants._fields, shared.constants, strict=True) for part in (name, np.asarray(value))]
    return ReceivedFingerprints(
        frequencies=_sha(_hex(shared.frequencies_hz)), sources=_sha(json.dumps(shared.sources)), receivers=_sha(json.dumps(shared.receivers)),
        pressure=_sha(shared.pressure), digests=_sha(shared.model_digest, shared.axis_digest, shared.coefficient_digest, shared.version,
                                                    json.dumps(shared.coefficient_keys)),
        theta=_sha(_hex(shared.theta)), settings=_sha(json.dumps(shared.settings)), designs=_sha(_DESIGNS.dump_json(shared.designs)),
        constants=_sha(*constants), materials=_sha(shared.scattering, shared.constant_material),
        air=_sha(_hex((shared.density_kg_m3, shared.sound_speed_m_s))))


class ScoreReading(BaseModel):
    """一邊的回報：在哪種裝置、用哪種精度、真正收到什麼、算出什麼。"""

    model_config = _FROZEN
    device: Device
    precision: Literal["single", "double"]
    received: ReceivedFingerprints
    score: PrecisionReading


type Scorer = Callable[[SharedScoreInput], ScoreReading]


def score_shared_input(shared: SharedScoreInput, *, single_precision: bool) -> ScoreReading:
    """在這個行程的裝置上評一次：材料四路阻抗照指定精度，聲壓不降精度，六類評分一律雙精度。"""
    air, ranges = construction_environment(density_kg_m3=shared.density_kg_m3, sound_speed_m_s=shared.sound_speed_m_s)
    scorer = shared.scorer or RoomScorer(shared.constants, receivers=shared.receivers, air=air, ranges=ranges, single_precision=single_precision)
    scorer.require(shared.constants, receivers=shared.receivers, air=air, ranges=ranges, single_precision=single_precision)
    evaluate = scorer.routes.of(shared.designs)
    with jax.default_matmul_precision("highest"):
        routes, _ = evaluate(np.asarray(shared.theta, dtype=np.float64), need=False)
        material = MaterialState(tuple(design.surface_id for design in shared.designs), FourRoutes(*routes), shared.scattering,
                                 shared.constant_material)
        found = scorer.objective.evaluate(shared, material, need_derivative=False)
    if not found.estimable:
        raise ValueError("起點的六類搜尋目標估不出來，不能比裝置")
    score = PrecisionReading.model_validate({"objective_total": found.objective_total, "product_total": found.product_total,
                                             "categories": tuple(float(value) for value in found.aux.categories[:6])})
    return ScoreReading(device="cpu" if jax.devices()[0].platform == "cpu" else "gpu",
                        precision="single" if single_precision else "double", received=received_fingerprints(shared), score=score)


def score_on_gpu(shared: SharedScoreInput) -> ScoreReading:
    """在這個行程看得到的顯卡上跑單精度鏈；看不到顯卡就停，不改用處理器。"""
    if jax.devices()[0].platform == "cpu":
        raise RuntimeError("這個行程看不到顯卡，第 5 項不能拿處理器代算；拒絕開跑")
    return score_shared_input(shared, single_precision=True)


def _packed(shared: SharedScoreInput) -> bytes:
    """一包不壓縮的陣列加一段文字；浮點一律走位元組或 hex。"""
    text = json.dumps({
        "digests": [shared.model_digest, shared.axis_digest, shared.coefficient_digest], "sources": shared.sources, "receivers": shared.receivers,
        "coefficient_keys": shared.coefficient_keys, "settings": shared.settings, "version": shared.version,
        "designs": _DESIGNS.dump_python(shared.designs, mode="json")}, ensure_ascii=False)
    arrays = {f"constants.{name}": np.asarray(value) for name, value in zip(shared.constants._fields, shared.constants, strict=True)}
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, text=np.frombuffer(text.encode("utf-8"), dtype=np.uint8), pressure=shared.pressure,
             frequencies=np.asarray(shared.frequencies_hz), theta=np.asarray(shared.theta), scattering=shared.scattering,
             constant_material=shared.constant_material, air=np.asarray([shared.density_kg_m3, shared.sound_speed_m_s]), **arrays)
    return buffer.getvalue()


def _unpacked(data: bytes) -> SharedScoreInput:
    with np.load(io.BytesIO(data), allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    text = json.loads(arrays["text"].tobytes().decode("utf-8"))
    model, axis, coefficient = text["digests"]
    density, speed = arrays["air"].tolist()
    return SharedScoreInput(
        model_digest=model, axis_digest=axis, coefficient_digest=coefficient, frequencies_hz=tuple(arrays["frequencies"].tolist()),
        sources=tuple(text["sources"]), receivers=tuple(text["receivers"]), coefficient_keys=tuple(text["coefficient_keys"]),
        pressure=arrays["pressure"], theta=tuple(arrays["theta"].tolist()), settings=tuple((name, value) for name, value in text["settings"]),
        designs=_DESIGNS.validate_json(json.dumps(text["designs"])),
        constants=SixCategoryConstants(**{name: arrays[f"constants.{name}"] for name in SixCategoryConstants._fields}),
        scattering=arrays["scattering"], constant_material=arrays["constant_material"], density_kg_m3=density, sound_speed_m_s=speed,
        version=text["version"])


def score_on_cpu(shared: SharedScoreInput) -> ScoreReading:
    """獨立的處理器行程用雙精度評同一包輸入；不動這個行程的裝置設定。"""
    env = runtime.child_process_env(threads=1)
    runtime.configure_jax(platforms="cpu", enable_x64=True, env=env)
    result = subprocess.run([sys.executable, "-m", "aosr.gradient.direct_checks"], input=_packed(shared), capture_output=True, env=env, check=False)
    if result.returncode != 0:
        lines = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise RuntimeError(f"處理器參考行程失敗（離開碼 {result.returncode}）：{lines[-1] if lines else '沒有訊息'}")
    return ScoreReading.model_validate_json(result.stdout)


def _require_same_input(sent: ReceivedFingerprints, reading: ScoreReading, device: Device, precision: str) -> None:
    words = _DEVICE_WORDS[device]
    if (reading.device, reading.precision) != (device, precision):
        raise ValueError(f"{words}那一邊的分數其實是{_DEVICE_WORDS[reading.device]}、{reading.precision} 精度算的，不能拿來比")
    wrong = [text for name, text in _RECEIVED_WORDS.items() if getattr(reading.received, name) != getattr(sent, name)]
    if wrong:
        raise ValueError(f"{words}那一邊收到的跟送出去的不是逐位相同：{'、'.join(wrong)}")


class StartSweep(NamedTuple):
    """第 5 項在搜尋那個裝置上解好的起點：送進去的係數 [頻, 係數] 與全頻結果（連會動的那幾個係數的伴隨導數）。"""

    coefficients: NDArray[np.complex128]
    sweep: SweepResult


def _score_values(opened: _Opened, gpu: BackendSettings, scorers: tuple[Scorer, Scorer], values: Values) -> StartSweep | None:
    """回起點那一次全頻求解給搜尋第 0 步沿用；這一場沒講哪幾個係數會動就只解聲壓，沒有東西可沿用。"""
    axis, job = opened.job.room.frequencies_hz, opened.job
    active = None if job.moving is None else job.moving(opened.fixed)
    sweep = opened.solve(range(len(axis)), gpu, need=active is not None, active=active)
    shared = replace(shared_score_input(job, sweep), scorer=None if job.scorer is None else job.scorer(opened.fixed))
    values["frequency_count"] = len(shared.frequencies_hz)
    if shared.frequencies_hz != axis or _sha(shared.pressure) != _sha(sweep.pressure):
        raise ValueError(f"第 5 項只收顯卡自己算的全頻聲壓：要 {len(axis)} 個頻點逐位相同，收到 {len(shared.frequencies_hz)} 個；"
                         "抽樣的 8 頻不能代替")
    sent = received_fingerprints(shared)
    values["received"] = sent.model_dump(mode="json")
    on_gpu, on_cpu = scorers
    single, double = on_gpu(shared), on_cpu(shared)
    _require_same_input(sent, single, "gpu", "single")
    _require_same_input(sent, double, "cpu", "double")
    comparison = six_category_precision_comparison(
        cpu_double=double.score.objective_total, gpu_single=single.score.objective_total, theta=shared.theta,
        cpu_product=double.score.product_total, gpu_product=single.score.product_total, cpu_categories=double.score.categories,
        gpu_categories=single.score.categories)
    values.update(comparison=comparison.model_dump(mode="json"), absolute_difference=comparison.absolute_difference)
    require_precision(comparison)
    return None if active is None else StartSweep(opened.coefficients, sweep)


# ---- 串起來 ----

@dataclass(frozen=True, eq=False)
class StartReport:
    """通過的結果：證據、握著的固定模型、求解物件裡開好的那個模型，與搜尋第 0 步可以沿用的起點求解（明選處理器的沒有）。
    用完要 ``held.close()``。"""

    check: StartCheck
    held: HeldModel
    model_id: str
    start: StartSweep | None = None


class _Recorder:
    """逐項記；一項出事就連同到那一步為止的證據丟出去。"""

    def __init__(self, job: StartJob, on_step: Callable[[int], None]) -> None:
        self.job, self._on_step, self._begun = job, on_step, 0
        self.records = {number: CheckRecord(number=number, name=name, status="not_run", detail="前面有一項沒過，這一項沒有做", values={})
                        for number, name in CHECK_NAMES.items()}
        self.held: HeldModel | None = None
        self.cpu_verification: Values | None = None
        self.start: StartSweep | None = None

    def check(self) -> StartCheck:
        return StartCheck(
            device=self.job.device, room_digest=slab_build_digest(self.job.room, self.job.rules), program_fingerprint=self.job.program_fingerprint,
            theta_hex=tuple(float(value).hex() for value in self.job.theta), model_digest=None if self.held is None else self.held.model.digest,
            cache=None if self.held is None else self.held.reason, checks=tuple(self.records.values()), cpu_verification=self.cpu_verification)

    def begin(self) -> None:
        """報「正在做第幾件」；照做的次序數，不是項目的編號。"""
        self._begun += 1
        self._on_step(self._begun)

    def note(self, number: int, status: Literal["passed", "failed", "not_applicable"], detail: str, values: Values) -> None:
        self.records[number] = CheckRecord(number=number, name=CHECK_NAMES[number], status=status, detail=detail, values=values)

    def step(self, number: int, action: Callable[[Values], object], passed: str = "") -> None:
        """``action`` 把讀數寫進交給它的那一格，過了的說明要看讀數才講得出來的由它回；丟出來的任何錯都是這一項不過，不重試、不換裝置。"""
        self.begin()
        values: Values = {}
        try:
            said = action(values)
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            self.note(number, "failed", detail, values)
            surfaces = exc.surfaces if isinstance(exc, CheckFailed | ReachRefused) else ()
            raise StartRefused(f"開跑前第 {number} 項「{CHECK_NAMES[number]}」不過：{detail}", self.check(), number, surfaces) from exc
        self.note(number, "passed", said if isinstance(said, str) else passed, values)


def _cpu_values(opened: _Opened) -> Values:
    """明選處理器：真解同樣那 8 頻（含伴隨），收解殘差由求解器自己擋；這不是裝置對照。"""
    rows = sample_frequencies(opened.job.room.frequencies_hz)
    found = opened.solve(rows, opened.job.cpu, need=True)
    return {"frequencies_hz": list(found.frequencies_hz), "worst_residual": found.worst_residual, "refinement_steps": max(found.refinement_steps),
            "maximum_residual": opened.job.cpu.max_relative_residual}


def _device_steps(recorder: _Recorder, opened: _Opened, scorers: tuple[Scorer, Scorer]) -> None:
    gpu = opened.job.gpu
    if gpu is None:
        for number in _DEVICE_CHECKS:
            recorder.begin()
            recorder.note(number, "not_applicable", NOT_APPLICABLE, {})
        try:
            recorder.cpu_verification = _cpu_values(opened)
        except Exception as exc:
            raise StartRefused(f"明選 CPU 的正確性驗證不過：{exc}", recorder.check(), 4) from exc
        return
    recorder.step(4, lambda values: _solve_values(opened, gpu, values))

    def scored(values: Values) -> None:
        recorder.start = _score_values(opened, gpu, scorers, values)

    recorder.step(5, scored, "同一份全頻聲壓的六類搜尋目標在登記尺內")


def run_start_checks(job: StartJob, *, build: Callable[[], FixedModel], root: ManagedRoot | None, solver: DirectSolver,
                     gpu_score: Scorer = score_on_gpu, cpu_score: Scorer = score_on_cpu,
                     lease: Callable[[], AbstractContextManager[None]] = nullcontext,
                     on_step: Callable[[int], None] = lambda done: None) -> StartReport:
    """做完六項才回；``build`` 在快取沒有這一題時才叫。``solver`` 由呼叫端持有，通過後同一個開好的模型接著搜尋。

    ``lease`` 只包住真的上裝置的那兩項（顯卡工作交整張卡的外鎖），切網格時不佔著卡。``on_step`` 在每一項開始時收到「第幾件」。
    沒過時丟 :class:`StartRefused`，這裡開的模型與快取的使用登記都已經放掉。"""
    recorder = _Recorder(job, on_step)
    recorder.step(6, lambda values: values.update(axis_reading(job.room, job.constants)), "頻點、次序與單位跟計分的逐點相同")
    recorder.step(2, lambda values: values.update(placement_reading(job.room, job.reach)), "喇叭與座位都在每一片最深貼材之外")
    recorder.step(3, lambda values: values.update(_material_values(job)), "全部可達端點的阻抗與修正後阻抗實部都不是負的")
    key, opened = cache_key(job.room, job.rules, density_kg_m3=job.density_kg_m3, program_fingerprint=job.program_fingerprint), None

    def measure(values: Values) -> None:
        recorder.held = hold_fixed_model(key, build, root)
        values.update(mesh_reading(job.room, recorder.held.model))

    try:
        recorder.step(1, measure, "最扁的四面體、體積與每一片面積都合")
        held = cast(HeldModel, recorder.held)
        opened = _Opened(job, held.model, job.coefficients(held.model), solver, solver.open_model(held.model))
        with lease():
            _device_steps(recorder, opened, (gpu_score, cpu_score))
        return StartReport(recorder.check(), held, opened.model_id, recorder.start)
    except BaseException:
        if opened is not None:
            solver.close_model(opened.model_id)
        if recorder.held is not None:
            recorder.held.close()
        raise


def main() -> None:
    """第 5 項的處理器參考行程：標準輸入收一包，標準輸出回一份 JSON。"""
    if runtime.jax_settings() != ("cpu", True):
        raise RuntimeError("處理器參考行程必須是 CPU 雙精度")
    sys.stdout.write(score_shared_input(_unpacked(sys.stdin.buffer.read()), single_precision=False).model_dump_json() + "\n")


if __name__ == "__main__":
    main()
