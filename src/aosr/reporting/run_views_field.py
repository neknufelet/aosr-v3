"""結果頁低頻聲壓場：在**同一次**有限元素求解裡，順手把每個頻點的解在幾片取樣面上取值。

為什麼不另外算一遍：一份方案的有限元素是這一跑最貴的一段，另算一遍等於整跑變慢一倍（#461 不准悄悄膨脹）。
沒有貼材的房間為什麼不改 ``fem_helmholtz``／``fem_batch``：那兩支在物理身分與有限元素身分的閉包裡，動一個字所有已存結果、
分片與代理模型都要重算。所以這裡照 :func:`aosr.physics.fem_sweep_systems.solve_frequency_responses_many` 的
同一套順序（錨定第零頻、每頻固定位置組矩陣並分解一次、各聲源各解一次，經 :func:`aosr.physics.fem_sweep.open_sweep`）自己走一遍，座位能量用
:func:`aosr.physics.fem_batch.solve_fem_energies_many` 同一條純量公式，交回主管線走「注入有限元素能量」那條
既有的路；考卷逐位核兩邊的能量相同。牆上貼了佔體積的材料時（#2168）網格與矩陣都不一樣，直接用主管線同一支
:func:`aosr.physics.fem_batch.solve_lined_box_energies_many`，由它在同一次求解裡把取樣點的聲壓交出來。

取樣面四種：耳朵高度（主位高度）的水平片、沿聆聽軸（兩支喇叭中點到主位那條線）穿過主位的直立片、六面牆。
點離牆往房內縮 :data:`INSET_M`，網格邊界上的點才找得到所在元素。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse import vstack as sparse_vstack

from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ, FEM_LANE_FREQUENCIES_HZ
from aosr.geometry.gmsh_signals import keep_signal_handlers
from aosr.geometry.shoebox import Point, Room
from aosr.geometry.shoebox_mesh import generate_shoebox_mesh
from aosr.physics.fem_batch import FemEnergyValues, FieldTap, solve_lined_box_energies_many
from aosr.physics.fem_helmholtz import (
    P2Operators, _point_operator, assemble_p2_operators, checked_impedance_rows, checked_zone_impedance_rows,
    point_source_load,
)
from aosr.physics.fem_shell import PROBE_BATCH_POINTS
from aosr.physics.fem_sweep import open_sweep
from aosr.physics.fem_sweep_systems import FrequencySystems
from aosr.physics.report_io import ReportInput, solver_inputs
from aosr.reporting.fem_slices import FemInputs, fem_inputs
from aosr.reporting.scheme import Scheme

# 兩片切面的點距與六面牆的點距（公尺）；每一邊最多 MAX_SIDE_POINTS 點，大房間點距跟著放大。
SLICE_SPACING_M = 0.15
SURFACE_SPACING_M = 0.25
MAX_SIDE_POINTS = 64
# 網格邊界上的點往房內縮 0.1 毫米：差這一點聲壓看不出來，但點一定落在某個四面體裡。
INSET_M = 1e-4
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FieldPlane:
    """一片矩形取樣面：第 (i, j) 點是 ``origin + u·i/(nu−1) + v·j/(nv−1)``，i 沿 u、j 沿 v，存檔時 j 為列、i 為行。"""

    name: str
    origin: tuple[float, float, float]
    u: tuple[float, float, float]
    v: tuple[float, float, float]
    nu: int
    nv: int

    def points(self, room: Room) -> FloatArray:
        """(nv·nu, 3) 的點座標，列優先（j 外、i 內），夾進房內 :data:`INSET_M`。"""
        i = np.linspace(0.0, 1.0, self.nu)
        j = np.linspace(0.0, 1.0, self.nv)
        grid = (np.asarray(self.origin)[None, None, :] + j[:, None, None] * np.asarray(self.v)[None, None, :]
                + i[None, :, None] * np.asarray(self.u)[None, None, :])
        high = np.asarray((room.Lx, room.Ly, room.Lz)) - INSET_M
        clipped: FloatArray = np.clip(grid.reshape(-1, 3), INSET_M, high)
        return clipped


def _count(length: float, spacing: float) -> int:
    return int(min(MAX_SIDE_POINTS, max(2, math.ceil(length / spacing) + 1)))


def _plane(name: str, origin: tuple[float, float, float], u: tuple[float, float, float],
           v: tuple[float, float, float], spacing: float) -> FieldPlane:
    return FieldPlane(name, origin, u, v, _count(math.hypot(*u), spacing), _count(math.hypot(*v), spacing))


def _axis_segment(room: Room, seat: Point, direction: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
    """過主位、沿水平方向 ``direction`` 的直線被房間（地板投影的長方形）切下來那一段的兩端。"""
    dx, dy = direction
    low, high = -math.inf, math.inf
    for start, step, size in ((seat.x, dx, room.Lx), (seat.y, dy, room.Ly)):
        if abs(step) < 1e-12:
            continue
        a, b = (0.0 - start) / step, (size - start) / step
        low, high = max(low, min(a, b)), min(high, max(a, b))
    return (seat.x + low * dx, seat.y + low * dy), (seat.x + high * dx, seat.y + high * dy)


def listening_direction(speakers: Sequence[Point], seat: Point) -> tuple[float, float]:
    """聆聽軸的水平方向：兩支喇叭中點指向主位；主位剛好在中點上方時改用喇叭連線的垂直方向。"""
    mx = sum(point.x for point in speakers) / len(speakers)
    my = sum(point.y for point in speakers) / len(speakers)
    dx, dy = seat.x - mx, seat.y - my
    if math.hypot(dx, dy) < 1e-6 and len(speakers) >= 2:
        dx, dy = -(speakers[1].y - speakers[0].y), speakers[1].x - speakers[0].x
    length = math.hypot(dx, dy)
    return (1.0, 0.0) if length < 1e-12 else (dx / length, dy / length)


def field_planes(room: Room, speakers: Sequence[Point], seat: Point) -> tuple[FieldPlane, ...]:
    """耳高水平片、聆聽軸直立片、六面牆；名字就是存檔與網頁用的代號。"""
    x, y, z = room.Lx, room.Ly, room.Lz
    (ax, ay), (bx, by) = _axis_segment(room, seat, listening_direction(speakers, seat))
    return (
        _plane("ear_height", (0.0, 0.0, seat.z), (x, 0.0, 0.0), (0.0, y, 0.0), SLICE_SPACING_M),
        _plane("listening_axis", (ax, ay, 0.0), (bx - ax, by - ay, 0.0), (0.0, 0.0, z), SLICE_SPACING_M),
        _plane("floor", (0.0, 0.0, 0.0), (x, 0.0, 0.0), (0.0, y, 0.0), SURFACE_SPACING_M),
        _plane("ceiling", (0.0, 0.0, z), (x, 0.0, 0.0), (0.0, y, 0.0), SURFACE_SPACING_M),
        _plane("x0", (0.0, 0.0, 0.0), (0.0, y, 0.0), (0.0, 0.0, z), SURFACE_SPACING_M),
        _plane("xL", (x, 0.0, 0.0), (0.0, y, 0.0), (0.0, 0.0, z), SURFACE_SPACING_M),
        _plane("y0", (0.0, 0.0, 0.0), (x, 0.0, 0.0), (0.0, 0.0, z), SURFACE_SPACING_M),
        _plane("yL", (0.0, y, 0.0), (x, 0.0, 0.0), (0.0, 0.0, z), SURFACE_SPACING_M),
    )


def display_indices(frequencies_hz: Sequence[float]) -> tuple[int, ...]:
    """這一跑有限元素軸上要存場的頻點：離每八度 24 點那條軸（:data:`FEM_LANE_FREQUENCIES_HZ`）每一點最近的那一點。

    搜尋軸本身就是那條軸，全收；每八度 48 點收一半；驗證軸（每 1 Hz）收最近的那幾點。
    """
    values = np.asarray(frequencies_hz, dtype=np.float64)
    picked = {int(np.argmin(np.abs(np.log(values / target)))) for target in FEM_LANE_FREQUENCIES_HZ}
    return tuple(sorted(picked))


@dataclass(frozen=True)
class FieldSolve:
    """注入主管線用的座位能量，加上每支喇叭在取樣點的 |p|²（形狀：頻點 × 點）。被貼材封死、那裡沒有空氣的取樣點剛好是 0
    （:class:`~aosr.physics.fem_batch.FieldTap`），存檔時落在最暗那一級。"""

    energies: dict[tuple[str, str], tuple[float, ...]]
    planes: tuple[FieldPlane, ...]
    frequencies_hz: tuple[float, ...]
    energy_by_speaker: dict[str, FloatArray]


def _probe_matrix(operators: P2Operators, points: FloatArray) -> csr_matrix[np.float64]:
    """取樣點分批找元素、疊成一張 (點數 × 自由度) 的取值矩陣。

    一次全丟給 ``basis.probes``，找元素的暫存陣列跟「點數 × 元素數」一起長：6 × 4 × 3 m 的房間約四千點，
    單一暫存就要 1.7 GiB，比主求解還吃記憶體。每點各自找元素；落在兩個元素交界上的點，分批時可能分到相鄰那一個，
    取值只差浮點捨入（量過最大 4.4e-16），座位能量不經這張矩陣、不受影響。
    """
    blocks = [csr_matrix(operators.basis.probes(np.ascontiguousarray(points[start:start + PROBE_BATCH_POINTS].T)))
              for start in range(0, len(points), PROBE_BATCH_POINTS)]
    return csr_matrix(sparse_vstack(blocks, format="csr"))


def solve_fem_with_field(inputs: FemInputs, planes: tuple[FieldPlane, ...]) -> FieldSolve:
    """跟 ``solve_fem_energies_many`` 同一張網格、同一串分解與解；座位能量逐位相同，另取每片面上的場。"""
    sources, receivers = inputs.sources, inputs.receivers
    if not sources or not receivers:
        raise ValueError("聲源與座位都不能是空的")
    if inputs.linings:
        return _solve_lined_with_field(inputs, planes)
    with keep_signal_handlers():
        mesh = generate_shoebox_mesh(
            inputs.room, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
            elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH, sound_speed_m_s=inputs.sound_speed_m_s,
            random_seed=FEM_MESH_RANDOM_SEED, partitions=inputs.partitions or None)
    operators = assemble_p2_operators(mesh)
    frequencies = inputs.frequencies_hz
    rows = checked_impedance_rows(inputs.wall_impedances, frequencies)
    zones = checked_zone_impedance_rows(inputs.zone_impedances or {}, frequencies)
    loads = {name: point_source_load(operators, point) for name, point in sources.items()}
    probes = {name: _point_operator(operators, point) for name, point in receivers.items()}
    field_probe = _probe_matrix(operators, np.concatenate([plane.points(inputs.room) for plane in planes]))
    keep = set(display_indices(frequencies))
    pressures: dict[tuple[str, str], list[complex]] = {(s, r): [] for s in sources for r in receivers}
    fields: dict[str, list[FloatArray]] = {name: [] for name in sources}
    systems = FrequencySystems(operators, frequencies, rows, zones,
                               density_kg_m3=inputs.density_kg_m3, sound_speed_m_s=inputs.sound_speed_m_s)
    anchor = systems(0)
    # 裝置照這個行程的設定（#1639）；處理器那一路跟改之前同一串呼叫，座位能量仍跟分片那一路逐位相同。
    sweep = open_sweep(anchor)
    try:
        for index in range(len(frequencies)):
            system = anchor if index == 0 else systems(index)
            if not (np.array_equal(system.indptr, anchor.indptr) and np.array_equal(system.indices, anchor.indices)):
                raise ValueError("有限元素矩陣非零位置與錨定矩陣不同")
            solutions = sweep.solve(system, list(loads.values()), float(frequencies[index]))
            for source, solution in zip(loads, solutions, strict=True):
                for receiver, probe in probes.items():
                    pressures[source, receiver].append(complex((probe @ solution)[0]))
                if index in keep:
                    fields[source].append(np.abs(field_probe @ solution) ** 2)
    finally:
        sweep.close()
    return FieldSolve(
        energies={pair: FemEnergyValues(
            (float(abs(value) ** 2) for value in values), values)
            for pair, values in pressures.items()},
        planes=planes, frequencies_hz=tuple(frequencies[index] for index in sorted(keep)),
        energy_by_speaker={name: np.asarray(rows_, dtype=np.float64) for name, rows_ in fields.items()})


def _solve_lined_with_field(inputs: FemInputs, planes: tuple[FieldPlane, ...]) -> FieldSolve:
    """貼了材料的長方形房間（#2168）：座位能量就是分片與報表那一支的回傳值。棉與空腔裡的取樣點照實取那裡的聲壓；
    落在挖掉的貼材裡的（牆面那幾片常常整片都是）取它前表面外 :data:`INSET_M` 的聲壓；前面沒有空氣的是 0。"""
    frequencies = inputs.frequencies_hz
    keep = display_indices(frequencies)
    fields: dict[str, list[FloatArray]] = {name: [] for name in inputs.sources}

    def record(_index: int, source: str, pressures: NDArray[np.complex128]) -> None:
        fields[source].append(np.abs(pressures) ** 2)

    with keep_signal_handlers():
        energies = solve_lined_box_energies_many(
            room=inputs.room, candidates={"case": (inputs.sources, inputs.receivers)}, wall_impedances=inputs.wall_impedances,
            frequencies_hz=frequencies, density_kg_m3=inputs.density_kg_m3, sound_speed_m_s=inputs.sound_speed_m_s,
            partitions=inputs.partitions or None, zone_impedances=inputs.zone_impedances or None, linings=inputs.linings,
            field=FieldTap(np.concatenate([plane.points(inputs.room) for plane in planes]), frozenset(keep), record, INSET_M))
    return FieldSolve(energies=energies["case"], planes=planes, frequencies_hz=tuple(frequencies[index] for index in keep),
                      energy_by_speaker={name: np.asarray(rows, dtype=np.float64) for name, rows in fields.items()})


def solve_scheme_fem_with_field(scheme: Scheme, documents: Mapping[tuple[str, str], tuple[object, ReportInput]]) -> FieldSolve:
    """已過 ``checked_inputs`` 的方案與逐對輸入：取值照 :func:`aosr.reporting.fem_slices.fem_inputs`（主管線同一份）。"""
    solved = solver_inputs(next(iter(documents.values()))[1])
    inputs = fem_inputs(scheme, solved, materials_by_wall=solved.materials_by_wall)
    seat = Point(*scheme.receiver_set.primary.position_m)
    return solve_fem_with_field(inputs, field_planes(inputs.room, tuple(inputs.sources.values()), seat))


def plane_slices(planes: Sequence[FieldPlane]) -> Mapping[str, slice]:
    """每片面在串接後那一欄點裡的範圍。"""
    out: dict[str, slice] = {}
    start = 0
    for plane in planes:
        out[plane.name] = slice(start, start + plane.nu * plane.nv)
        start += plane.nu * plane.nv
    return out
