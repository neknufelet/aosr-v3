"""有限元素替身方程式（投影式降階）：完整模型快照 → 實數 SVD 基底 → 投影小矩陣（#561）。

決策紙 ``docs/decisions/fem-reduced-model-holdout-score-ruler.md``。公式照 #610 實驗：
``A(ω) = K − k²M + Σ_w (jωρ/Z_w) B_w``，``k² = (ω/c)²``；K、M、各面片 B 跟頻率與材料無關，
所以投影一次 ``Vᵀ K V``、``Vᵀ M V``、``Vᵀ B_w V``、``Vᵀ b``、``c V`` 之後，每個頻點只解 r×r 的小系統。
完整解的矩陣逐位等於產品的 :func:`~aosr.physics.fem_helmholtz.assemble_helmholtz_system`（長方體走固定非零位置的
:mod:`aosr.physics.fem_full_pattern`，#1612）、解法是 pydiso，
每個（材料、頻點）重新分解；殘差超過設定的上限就報錯，不收那個快照、不退回別的解法。
快照拆成 [Re, Im] 兩欄做未加權的實數 SVD（V 是實數，投影保持複數對稱）。
這一支只用 numpy／scipy／pydiso，不碰 JAX；:func:`reduced_pressure` 是純陣列函式，之後可換 ``jax.numpy``。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import svd
from scipy.sparse import csr_matrix

from aosr import runtime
from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.fem_reduced import ReducedModelSettings
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.paths import config_path
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry.plan_walls import CORNERS, PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.plan_zones import ZoneBox, plan_wall_of, zone_of, zoned_room_shell
from aosr.geometry.room_shell_mesh import ShellMesh, generate_room_shell_mesh
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.geometry.shoebox_mesh import ShoeboxMesh, WallPartitions, generate_shoebox_mesh
from aosr.physics.fem_helmholtz import (
    Impedance, P2Operators, assemble_p2_operators, checked_impedance_rows, point_source_load,
)
from aosr.physics.fem_helmholtz import _check_impedance as check_impedance
from aosr.physics.fem_helmholtz import _checked_impedances as checked_wall_impedances
from aosr.physics.fem_full_pattern import ShoeboxPattern, shoebox_coefficients
from aosr.physics.fem_shell import ShellOperators, _Pattern, assemble_shell_operators
# 殘差式子住 fem_sweep（#1639 顯卡修正共用）；這裡照舊拿得到。
from aosr.physics.fem_sweep import relative_residual as relative_residual

if TYPE_CHECKING:
    from pydiso.mkl_solver import MKLPardisoSolver

from aosr.physics.fem_reduced_boundary import (
    BoundaryImpedances, CornerWall, FrequencyBoundaryImpedances, PatchKey, PatchKeys, checked_patch_keys, checked_patch_rows,
    patch_values, wall_patch_keys,
)
from aosr.physics.fem_reduced_boundary import (
    FrequencyPatchImpedances as FrequencyPatchImpedances, ImpedanceRows as ImpedanceRows,
    boundary_patches as boundary_patches,
)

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


@dataclass(frozen=True)
class ReducedMatrices:
    """投影後的小矩陣：K_r、M_r（r×r）、B_r（面片數×r×r）、f_r（喇叭×r）、c_r（座位×r）。

    ``fixed_boundary`` 是非長方形房間固定圖層（斜牆）的 B_r（固定圖層數×r×r）；沒有斜牆（含長方體）是 None。
    """

    stiffness: NDArray[np.float64]
    mass: NDArray[np.float64]
    boundary: NDArray[np.float64]
    sources: NDArray[np.complex128]
    receivers: NDArray[np.float64]
    fixed_boundary: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class GreedyRound:
    """一輪殘差貪婪：當時的快照數與基底大小、抽了幾個候選、抽到的殘差。

    ``proposed`` 是殘差最大、準備完整解的點數；``solved`` 是之後實際完整解的點數——這輪殘差已在停止值內
    就是 0，解次上限只剩幾次就只解那幾次。``singular`` 是這一輪有沒有候選點的降階系統奇異（替身在那一點解不出來，
    3c 8 補）：有的話那幾點排在最前面先補。舊的建模帳沒有這一格，讀回一律當成沒有（預設 False）；存檔時也只在
    為真時才寫，沒遇到奇異的建模 manifest 跟舊版同形。
    """

    round: int
    snapshots: int
    rank: int
    candidates: int
    max_residual: float
    median_residual: float
    proposed: int
    solved: int
    singular: bool = False


@dataclass(frozen=True)
class BuildLedger:
    """建模帳：完整解（分解）次數、輪數與每輪殘差、停止原因、最後基底大小、各段秒數、當次設定。"""

    full_solves: int
    snapshots: int
    rank: int
    rounds: tuple[GreedyRound, ...]
    stop_reason: str
    seconds: Mapping[str, float]
    settings: ReducedModelSettings


PointHex = tuple[str, str, str]


def recorded_points(points: Mapping[str, Point], names: Sequence[str]) -> dict[str, PointHex] | None:
    """建模時記下的座標：照 ``names`` 的順序、每點三個 ``float.hex()``；座標的名字跟點源或取值列對不上就不記（None）。"""
    if set(points) != set(names):
        return None
    return {name: (float(points[name].x).hex(), float(points[name].y).hex(), float(points[name].z).hex()) for name in names}


@dataclass(frozen=True)
class ReducedModel:
    """替身本體與它的出身：頻率軸、空氣、喇叭與座位順序、網格雜湊、物理身分、輸入雜湊、建模帳。

    ``source_points``／``receiver_points`` 是建模那份完整模型的喇叭與座位座標（3c 2）：替身的點源與取值列就是那幾個點，
    驗證與收據拿它核這一次的座標是不是建模那一份。舊檔、手組的替身沒有（None）。"""

    matrices: ReducedMatrices
    source_names: tuple[str, ...]
    receiver_names: tuple[str, ...]
    frequencies_hz: tuple[float, ...]
    density_kg_m3: float
    sound_speed_m_s: float
    mesh_hash: str
    physics_identity: str
    input_hash: str
    ledger: BuildLedger
    patch_keys: PatchKeys = boundary_patches()
    fixed_layers: tuple[str, ...] = ()
    fixed_impedances: tuple[tuple[Impedance | None, ...], ...] = ()
    source_points: Mapping[str, PointHex] | None = None
    receiver_points: Mapping[str, PointHex] | None = None
    training_group_digests: tuple[str, ...] | None = None

    def build_points(self) -> tuple[Mapping[str, PointHex], Mapping[str, PointHex]] | None:
        """建模那份的喇叭與座位座標；沒記，或名字跟這份替身的喇叭、座位不同（換過座位名的衍生替身）就是 None、不核。"""
        sources, receivers = self.source_points, self.receiver_points
        if (sources is None or receivers is None or set(sources) != set(self.source_names)
                or set(receivers) != set(self.receiver_names)):
            return None
        return sources, receivers

    def fixed_coefficients(self, index: int) -> NDArray[np.complex128]:
        """第 ``index`` 個頻點固定圖層的 ``jωρ/Z``；長方體是空的。"""
        return fixed_coefficients(self.frequencies_hz[index], [row[index] for row in self.fixed_impedances],
                                  density_kg_m3=self.density_kg_m3)

    def fixed_coefficients_at(self, frequency_hz: float) -> NDArray[np.complex128] | None:
        """照頻率值取固定圖層係數，交給 :func:`evaluate_reduced`；沒有斜牆回 None，頻率不在替身軸上就停。"""
        if not self.fixed_layers:
            return None
        if frequency_hz not in self.frequencies_hz:
            raise ValueError(f"{frequency_hz!r} Hz 不在替身的頻率軸上")
        return self.fixed_coefficients(self.frequencies_hz.index(frequency_hz))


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


def _probe_row(operators: P2Operators, point: Point) -> NDArray[np.float64]:
    """跟產品取點同一個 ``basis.probes`` 呼叫，攤成 (N,) 實數列。"""
    coordinates = np.asarray(point.as_tuple(), dtype=np.float64).reshape((3, 1))
    return np.asarray(operators.basis.probes(coordinates).toarray().ravel(), dtype=np.float64)


def export_room_operators(
    room: Room, sources: Mapping[str, Point], receivers: Mapping[str, Point], *,
    density_kg_m3: float, sound_speed_m_s: float, physics_identity: str, max_frequency_hz: float,
    partitions: WallPartitions | None = None,
) -> FullOperators:
    """用產品的網格（每波長格數與種子取 ``fem_lane``）與 P2 組裝，交出完整模型的全部算子。"""
    if not sources or not receivers:
        raise ValueError("喇叭與座位都不能是空的")
    mesh = generate_shoebox_mesh(
        room, max_frequency_hz=max_frequency_hz, elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH,
        sound_speed_m_s=sound_speed_m_s, random_seed=FEM_MESH_RANDOM_SEED, partitions=partitions)
    p2 = assemble_p2_operators(mesh)
    return FullOperators(
        p2=p2, source_points=dict(sources), receiver_points=dict(receivers),
        sources={name: point_source_load(p2, point) for name, point in sources.items()},
        receivers={name: _probe_row(p2, point) for name, point in receivers.items()},
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
        mesh_hash=mesh_hash(mesh), physics_identity=physics_identity,
        patch_keys=boundary_patches(None if partitions is None else
                                    {wall: tuple(item[0] for item in zones) for wall, zones in partitions.items()}))


def export_plan_operators(
    plan: PlanWalls, frame: PlanFrame, limits: PlanLimits, sources: Mapping[str, Point], receivers: Mapping[str, Point],
    *, patch_keys: PatchKeys, zones: Mapping[str, Sequence[ZoneBox]] | None,
    fixed_impedances: Mapping[str, Mapping[float, Impedance | None]], density_kg_m3: float, sound_speed_m_s: float,
    physics_identity: str, max_frequency_hz: float, corner_zones: Mapping[str, Sequence[ZoneBox]] | None = None,
) -> FullOperators:
    """非長方形房間（#1403 第四刀 e1）：房間殼網格的完整模型，網格跟第二階段那一路（``fem_batch``）同一張。

    設計面片照外框牆（與它的分區）對到平面牆的圖層：外框牆整面對那一面平面牆，分區對那一面平面牆的子圖層；
    斜牆（角名圖層）是固定圖層，``fixed_impedances`` 要給齊網格裡每一面斜牆、要算的每一個頻率，每一列過第二階段
    同一道逐頻阻抗閘門（有限、實部 ≥ 0、非零，整列硬牆或整列有值）。網格上限只收第二階段那一個
    （``FEM_GEOMETRIC_CROSSOVER_CAP_HZ``）：粗一點的網格算出來的數跟第二階段差好幾個百分點，不給選。
    面片清單裡沒有圖層的，只准是 ``zones`` 宣告過、整塊裁到平面外的分區。
    斜牆分區（#2026，``corner_zones`` 角名對斜牆座標的分區）：網格照它切，每一區一個子圖層（「角名.區代號」）。
    面片清單裡有那一區的斜牆鍵（``(CornerWall(角名), 區代號)``，#2026 第二棒）就是設計面片；沒有就是固定圖層，
    ``fixed_impedances`` 照子圖層名給。斜牆鍵一定要有網格裡的那一區（斜牆分區不會整塊裁掉）。
    """
    if not sources or not receivers:
        raise ValueError("喇叭與座位都不能是空的")
    if max_frequency_hz != FEM_GEOMETRIC_CROSSOVER_CAP_HZ:
        raise ValueError(f"非長方形房間的網格只切第二階段那一張（上限 {FEM_GEOMETRIC_CROSSOVER_CAP_HZ} Hz），"
                         f"收到 {max_frequency_hz!r} Hz")
    fixed = checked_fixed_impedances(fixed_impedances)
    weld_m = load_room_shell_import_settings(config_path("room_shell_import.toml")).weld_m
    room = (zoned_room_shell(plan, frame.room.Lz, limits, frame, zones or {}, snap_m=weld_m, corner_zones=corner_zones)
            if zones or corner_zones else plan.room_shell(frame.room.Lz, limits, frame=frame))
    mesh = generate_room_shell_mesh(
        room, weld_m=weld_m, max_frequency_hz=max_frequency_hz, elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH,
        sound_speed_m_s=sound_speed_m_s, random_seed=FEM_MESH_RANDOM_SEED)
    shell = assemble_shell_operators(mesh)
    patch_layers: dict[PatchKey, str] = {}
    for name in mesh.layer_names:
        wall = plan_wall_of(name)
        if wall in CORNERS:
            zone = zone_of(name)
            if zone is not None and wall not in (corner_zones or {}):
                raise ValueError(f"斜牆 {wall} 沒有宣告分區，網格裡卻有分區圖層：{name}")
            if zone is not None and (CornerWall(wall), zone) in patch_keys:
                patch_layers[(CornerWall(wall), zone)] = name
            continue
        key = (Wall.from_name(frame.box_wall(wall)), zone_of(name) or "")
        if key not in patch_keys:
            raise ValueError(f"圖層 {name} 對到的面片 {key[0].wall_name()} {key[1]!r} 不在面片清單裡")
        patch_layers[key] = name
    declared = {(Wall.from_name(wall), cell.id) for wall, cells in (zones or {}).items() for cell in cells}
    stray = [key for key in patch_keys if key not in patch_layers and key not in declared]
    if stray:
        raise ValueError("面片清單有網格裡沒有、也不是宣告過被裁掉的分區："
                         + "、".join(f"{wall.wall_name()} {zone!r}" for wall, zone in stray))
    layers = ShellLayers(layer_mass=shell.layer_mass, patch_layers=patch_layers, fixed_impedances=fixed)
    p2 = _plan_p2(shell, layers)
    return FullOperators(
        p2=p2, source_points=dict(sources), receiver_points=dict(receivers),
        sources={name: point_source_load(p2, point) for name, point in sources.items()},
        receivers={name: _probe_row(p2, point) for name, point in receivers.items()},
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, mesh_hash=shell_mesh_hash(mesh),
        physics_identity=physics_identity, patch_keys=checked_patch_keys(patch_keys), shell=layers)


def checked_fixed_impedances(fixed_impedances: Mapping[str, Mapping[float, Impedance | None]],
                             ) -> dict[str, dict[float, Impedance | None]]:
    """固定圖層的逐頻阻抗：頻率鍵一律轉成 float（整數鍵查得到卻算不了指紋），每一列借第二階段的逐頻閘門驗。"""
    checked: dict[str, dict[float, Impedance | None]] = {}
    for name, row in sorted(fixed_impedances.items()):
        values = {float(frequency): value for frequency, value in row.items()}
        if len(values) != len(row):
            raise ValueError(f"斜牆 {name} 的頻率鍵轉成浮點數後重複")
        axis = sorted(values)
        try:
            checked_impedance_rows(dict.fromkeys(Wall.all(), tuple(values[f] for f in axis)), axis)
        except ValueError as exc:
            raise ValueError(f"斜牆 {name} 的固定阻抗不合格：{exc}") from exc
        checked[name] = {frequency: values[frequency] for frequency in axis}
    return checked


def _plan_p2(shell: ShellOperators, layers: ShellLayers) -> P2Operators:
    """房間殼的 P2 算子包成長方體那一路的樣子（點源與取值只用基底）；每面外框牆的邊界質量是它各圖層的和。"""
    empty = csr_matrix(shell.stiffness.shape, dtype=np.float64)
    walls: dict[Wall, csr_matrix[np.float64]] = {wall: empty for wall in Wall.all()}
    zoned: dict[Wall, dict[str, csr_matrix[np.float64]]] = {}
    for (wall, zone), name in layers.patch_layers.items():
        if isinstance(wall, CornerWall):
            continue  # 斜牆分區不屬於任何一面外框牆（同固定圖層的斜牆）
        walls[wall] = walls[wall] + shell.layer_mass[name]
        if zone:
            zoned.setdefault(wall, {})[zone] = shell.layer_mass[name]
    return P2Operators(basis=shell.basis, stiffness=shell.stiffness, mass=shell.mass, boundary_mass=walls,
                       zone_boundary_mass=zoned)


def system_coefficients(
    frequency_hz: float, wall_impedances: BoundaryImpedances, *,
    density_kg_m3: float, sound_speed_m_s: float, patch_keys: PatchKeys = boundary_patches(),
) -> tuple[float, NDArray[np.complex128]]:
    """回 ``k² = (2πf/c)²`` 與面片序的各個 ``jωρ/Z``（剛性為 0）；算式與產品組裝同序。"""
    omega = 2.0 * math.pi * frequency_hz
    wave_number = omega / sound_speed_m_s
    values = patch_values(wall_impedances, patch_keys)
    coefficients = [0j if (value := values[key]) is None else 1j * omega * density_kg_m3 / value
                    for key in patch_keys]
    return wave_number**2, np.asarray(coefficients, dtype=np.complex128)


def boundary_sum(coefficients: NDArray[np.complex128], boundary: NDArray[np.float64]) -> NDArray[np.complex128]:
    """``Σ c_w B_w``：實部、虛部各乘一次實數邊界矩陣（同 :mod:`aosr.physics.fem_reduced_jax`）。

    複數係數直接交給 ``np.tensordot`` 會先把整份邊界矩陣（面片 × 秩²）升成複數副本：109 房秩 2811 時每次多配 1.6 GB，
    機器記憶體零碎時每次都卡在核心整理記憶體（#1612 實測固定材料核對每組 100 s 變 600 s）。分開乘數學一樣，只差捨入。
    """
    coefficients = np.asarray(coefficients)
    out = np.empty(boundary.shape[1:], dtype=np.complex128)
    out.real = np.tensordot(coefficients.real, boundary, axes=1)
    out.imag = np.tensordot(coefficients.imag, boundary, axes=1)
    return out


def reduced_pressure(
    stiffness: NDArray[np.float64], mass: NDArray[np.float64], boundary: NDArray[np.float64],
    sources: NDArray[np.complex128], receivers: NDArray[np.float64],
    k_squared: float, wall_coefficients: NDArray[np.complex128],
    fixed_boundary: NDArray[np.float64] | None = None, fixed_coefficients: NDArray[np.complex128] | None = None,
) -> NDArray[np.complex128]:
    """純陣列：``(K_r − k²M_r + Σ c_w B_r,w + Σ c_f B_r,f) q = f_r``，回 (喇叭, 座位) 複數聲壓；沒有 IO 與全域狀態。

    固定圖層（非長方形房間的斜牆）兩格要一起給或一起不給；長方體不給。邊界那一項用 :func:`boundary_sum`。
    """
    system = stiffness - k_squared * mass + boundary_sum(wall_coefficients, boundary)
    if (fixed_boundary is None) != (fixed_coefficients is None):
        raise ValueError("固定圖層的 B 與係數要一起給")
    if fixed_boundary is not None and fixed_coefficients is not None:
        if fixed_coefficients.shape != fixed_boundary.shape[:1]:
            raise ValueError(f"固定圖層係數要每一面斜牆一個：{fixed_boundary.shape[0]} 面，收到形狀 {fixed_coefficients.shape}")
        system = system + boundary_sum(fixed_coefficients, fixed_boundary)
    coordinates = np.linalg.solve(system, sources.T)
    return np.asarray((receivers @ coordinates).T, dtype=np.complex128)


def evaluate_reduced(
    model: ReducedMatrices, k_squared: float, wall_coefficients: NDArray[np.complex128],
    fixed_coefficients: NDArray[np.complex128] | None = None,
) -> NDArray[np.complex128]:
    """一個頻點的替身聲壓 (喇叭, 座位)；``wall_coefficients`` 順序與面片邊界矩陣相同。

    有固定圖層的替身（非長方形房間）要給 ``fixed_coefficients``（:meth:`ReducedModel.fixed_coefficients`），沒有的不准給。
    """
    if (model.fixed_boundary is None) != (fixed_coefficients is None):
        raise ValueError("有固定圖層的替身要給固定圖層係數，沒有的不准給")
    return reduced_pressure(model.stiffness, model.mass, model.boundary, model.sources,
                            model.receivers, k_squared, wall_coefficients, model.fixed_boundary, fixed_coefficients)


class FullSolver:
    """同一個 pydiso 物件錨定第一個矩陣的非零位置，之後每個（材料、頻點）都 ``refactor`` 再逐支喇叭解。"""

    def __init__(self, operators: FullOperators, *, max_relative_residual: float) -> None:
        self._operators = operators
        self._limit = max_relative_residual
        self._anchor: csr_matrix[np.complex128] | None = None
        self._solver: MKLPardisoSolver | None = None
        self._pattern: _Pattern | None = None
        self._shoebox_patterns: dict[tuple[PatchKey, ...], ShoeboxPattern] = {}
        self.solves = 0

    def system(self, frequency_hz: float, walls: BoundaryImpedances) -> csr_matrix[np.complex128]:
        operators = self._operators
        values = patch_values(walls, operators.patch_keys)
        if operators.shell is not None:
            return self._shell_system(frequency_hz, values, operators.shell)
        return self._shoebox_system(frequency_hz, values)

    def _shoebox_system(self, frequency_hz: float,
                        values: Mapping[PatchKey, Impedance | None]) -> csr_matrix[np.complex128]:
        """長方體（含分區）：非零位置只排一次、每次只填數值（#1612），數值與加法順序逐位照
        :func:`assemble_helmholtz_system`／:func:`assemble_zoned_helmholtz_system`——先整面牆照 ``Wall.all()``，
        再分區照面片清單裡牆第一次出現的順序、同一面牆的分區照清單順序。剛性（None）的整面牆不加那一項。"""
        p2 = self._operators.p2
        whole = {wall: values[(wall, "")] if (wall, "") in values else None for wall in Wall.all()}
        zones: dict[Wall, dict[str, Impedance]] = {}
        for (wall, zone), value in zip(wall_patch_keys(tuple(values)), values.values(), strict=True):
            if zone:
                if value is None:
                    raise ValueError("分區一定要有材料阻抗")
                zones.setdefault(wall, {})[zone] = value
        zoned_walls = set(zones)
        if any(whole[wall] is not None for wall in zoned_walls) or set(values) != (
                {(wall, "") for wall in Wall.all() if wall not in zoned_walls}
                | {(wall, zone) for wall, named in zones.items() for zone in named}):
            raise ValueError("整面與分區阻抗必須恰好覆蓋各自的牆面")
        for wall, named in zones.items():  # 跟原本一樣先核分區、再核整面牆（兩處都錯時報的是同一句）
            for value in named.values():
                check_impedance(value, wall, frequency_hz)
        checked_wall_impedances(whole, frequency_hz)
        keys: list[tuple[Wall, str]] = [(wall, "") for wall in Wall.all() if whole[wall] is not None]
        keys += [(wall, zone) for wall, named in zones.items() for zone in named]
        pattern = self._shoebox_patterns.get(tuple(keys))
        if pattern is None:
            pattern = ShoeboxPattern(p2.stiffness, p2.mass, [
                p2.zone_boundary_mass[wall][zone] if zone else p2.boundary_mass[wall] for wall, zone in keys])
            self._shoebox_patterns[tuple(keys)] = pattern
        impedances = [whole[wall] if not zone else zones[wall][zone] for wall, zone in keys]
        k_squared, coefficients = shoebox_coefficients(
            frequency_hz, [value for value in impedances if value is not None],
            density_kg_m3=self._operators.density_kg_m3, sound_speed_m_s=self._operators.sound_speed_m_s)
        return pattern.system(k_squared, coefficients)

    def _shell_system(self, frequency_hz: float, values: Mapping[PatchKey, Impedance | None],
                      shell: ShellLayers) -> csr_matrix[np.complex128]:
        """房間殼：設計面片的阻抗給它對到的圖層、固定圖層照表，跟第二階段那一路同一個逐圖層組裝。"""
        if any(zone and value is None for (_, zone), value in values.items()):
            raise ValueError("分區一定要有材料阻抗")
        operators = self._operators
        if self._pattern is None:
            self._pattern = _Pattern(operators.stiffness, operators.mass, shell.layer_mass)
        layers: dict[str, complex | None] = {name: values[key] for key, name in shell.patch_layers.items()}
        layers.update(zip(shell.fixed_layers(), shell.fixed_at(frequency_hz), strict=True))
        return self._pattern.system(layers, frequency_hz, operators.density_kg_m3, operators.sound_speed_m_s)

    def _refactored(self, system: csr_matrix[np.complex128]) -> MKLPardisoSolver:
        if self._solver is None or self._anchor is None:
            runtime.preload_mkl()
            runtime.set_pardiso_threads()
            from pydiso.mkl_solver import MKLPardisoSolver as solver_type

            self._anchor = system
            self._solver = solver_type(system, matrix_type="complex_symmetric", factor=False)
        if not (np.array_equal(system.indptr, self._anchor.indptr)
                and np.array_equal(system.indices, self._anchor.indices)):
            raise ValueError("有限元素矩陣非零位置與錨定矩陣不同")
        self._solver.refactor(system)
        self.solves += 1
        return self._solver

    def solve(self, frequency_hz: float, walls: BoundaryImpedances) -> NDArray[np.complex128]:
        """回 (喇叭, N) 完整解；任何一支的相對殘差超過上限或不是有限數就報錯。"""
        system = self.system(frequency_hz, walls)
        solver = self._refactored(system)
        rows = []
        for name, load in self._operators.sources.items():
            solution = np.asarray(solver.solve(load), dtype=np.complex128)
            residual = relative_residual(system, solution, load)
            if not math.isfinite(residual) or residual > self._limit:
                raise RuntimeError(f"完整解殘差失常：{frequency_hz} Hz、喇叭 {name}、相對殘差 {residual}")
            rows.append(solution)
        return np.asarray(rows, dtype=np.complex128)


def snapshot_basis(snapshots: Sequence[NDArray[np.complex128]], cutoff: float) -> NDArray[np.float64]:
    """每個複數快照拆 [Re, Im] 兩欄，未加權、不逐欄正規化，SVD 後丟掉小於 ``s₀·cutoff`` 的方向。"""
    stacked = np.asarray(snapshots).T
    columns = np.empty((stacked.shape[0], 2 * stacked.shape[1]), dtype=np.float64, order="F")
    columns[:, 0::2] = stacked.real
    columns[:, 1::2] = stacked.imag
    left, singular, _ = svd(columns, full_matrices=False, check_finite=True, lapack_driver="gesdd")
    rank = int(np.sum(singular > singular[0] * cutoff))
    return np.ascontiguousarray(left[:, :rank])


def project(operators: FullOperators, basis: NDArray[np.float64]) -> ReducedMatrices:
    """``Vᵀ A V`` 用普通轉置；面片只投影其非零列、行的聯集支撐。"""
    def squeeze(matrix: csr_matrix[np.float64]) -> NDArray[np.float64]:
        return np.asarray(basis.T @ np.asarray(matrix @ basis, dtype=np.float64), dtype=np.float64)

    def boundary_squeeze(matrix: csr_matrix[np.float64]) -> NDArray[np.float64]:
        indices = np.union1d(*matrix.nonzero())
        local_basis = basis[indices]
        local_matrix = matrix[indices][:, indices]
        return np.asarray(local_basis.T @ (local_matrix @ local_basis), dtype=np.float64)

    rank = basis.shape[1]
    fixed = (None if not operators.fixed_boundary else
             np.asarray([boundary_squeeze(matrix) for matrix in operators.fixed_boundary], dtype=np.float64)
             .reshape((len(operators.fixed_boundary), rank, rank)))
    return ReducedMatrices(
        stiffness=squeeze(operators.stiffness), mass=squeeze(operators.mass),
        boundary=np.asarray([boundary_squeeze(matrix) if matrix.nnz else np.zeros((rank, rank))
                             for matrix in operators.boundary], dtype=np.float64),
        sources=np.asarray([basis.T @ load for load in operators.sources.values()], dtype=np.complex128),
        receivers=np.asarray([row @ basis for row in operators.receivers.values()], dtype=np.float64),
        fixed_boundary=fixed)


def checked_axis(frequencies_hz: Sequence[float]) -> tuple[float, ...]:
    """頻率軸非空、有限正數、嚴格遞增。"""
    axis = tuple(float(value) for value in frequencies_hz)
    if not axis or any(not math.isfinite(value) or value <= 0.0 for value in axis):
        raise ValueError("頻率軸必須非空且全為有限正數")
    if any(left >= right for left, right in zip(axis, axis[1:])):
        raise ValueError("頻率軸必須嚴格遞增")
    return axis


def impedance_rows(sets: Sequence[FrequencyBoundaryImpedances], axis: tuple[float, ...], *,
                   patch_keys: PatchKeys = boundary_patches()) -> tuple[ImpedanceRows, ...]:
    """每組每面片逐頻阻抗都過產品閘門，剛性只限整面面片。"""
    if not sets:
        raise ValueError("材料組不能是空的")
    return tuple(checked_patch_rows(values, axis, patch_keys) for values in sets)


def walls_at(rows: ImpedanceRows, index: int) -> dict[PatchKey, Impedance | None]:
    return {key: row[index] for key, row in rows.items()}


def _hex_rows(rows: ImpedanceRows, keys: PatchKeys) -> list[object]:
    return [None if row[0] is None else
            [[complex(value).real.hex(), complex(value).imag.hex()] for value in row if value is not None]
            for row in (rows[key] for key in keys)]


def group_digest(rows: ImpedanceRows, keys: PatchKeys) -> str:
    """單組逐頻阻抗的逐位身分：沿用 input_hash 的單組 hex 列與正規 JSON。"""
    text = json.dumps(_hex_rows(rows, keys), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def input_hash(operators: FullOperators, axis: tuple[float, ...], training: tuple[ImpedanceRows, ...],
               settings: ReducedModelSettings) -> str:
    """頻率軸、訓練材料、設定、空氣、網格雜湊、物理身分、喇叭與座位座標的正規 JSON 做 SHA-256。"""
    def points(items: Mapping[str, Point]) -> dict[str, list[str]]:
        return {name: [float(value).hex() for value in point.as_tuple()] for name, point in items.items()}

    document = {
        "frequencies_hex": [value.hex() for value in axis],
        "training": [_hex_rows(rows, operators.patch_keys) for rows in training],
        "settings": settings.model_dump(mode="json"),
        "density_hex": float(operators.density_kg_m3).hex(),
        "speed_hex": float(operators.sound_speed_m_s).hex(),
        "mesh_hash": operators.mesh_hash, "physics_identity": operators.physics_identity,
        "sources": points(operators.source_points), "receivers": points(operators.receiver_points),
    }
    if operators.patch_keys != boundary_patches():
        document["patches"] = [[wall.wall_name(), zone] for wall, zone in operators.patch_keys]
    if operators.shell is not None:  # 長方體不多收，原雜湊逐位不變
        rows = list(zip(*(operators.shell.fixed_at(f) for f in axis), strict=True))
        document["fixed"] = {name: [None if value is None else [complex(value).real.hex(), complex(value).imag.hex()]
                                    for value in row] for name, row in zip(operators.shell.fixed_layers(), rows, strict=True)}
    text = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def fixed_fields(operators: FullOperators, axis: tuple[float, ...],
                 ) -> tuple[tuple[str, ...], tuple[tuple[Impedance | None, ...], ...]]:
    """替身要記的固定圖層：名字與它們在替身頻率軸上的阻抗列；長方體兩格都是空的（替身欄位的預設）。"""
    if operators.shell is None or not operators.shell.fixed_layers():
        return (), ()
    shell = operators.shell
    return shell.fixed_layers(), tuple(zip(*(shell.fixed_at(f) for f in axis), strict=True))


def even_indices(count: int, size: int) -> tuple[int, ...]:
    """在 0..size−1 上平均挑 ``count`` 個（四捨五入、去重、遞增）。"""
    picked = np.rint(np.linspace(0, size - 1, min(count, size))).astype(np.int64)
    return tuple(int(value) for value in np.unique(picked))


def elapsed_since(start: float) -> float:
    return time.perf_counter() - start
