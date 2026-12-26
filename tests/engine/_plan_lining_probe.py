"""#2167 貼材體積的量測子行程（構造求值要雙精度，由父行程注入環境）：逐題算出數字，考卷只比數字。

用法：``python -m tests.engine._plan_lining_probe 輸出檔 題名…``，輸出檔是 ``{題名: 量到的數或 {"error": 訊息}}``；不給題名就全跑。

每一題都走新舊程式都有的入口（報表那一路 :func:`solve_plan_reports`、分片那一路 :func:`fem_slices.solve_slice`），
在求解器交回聲壓的那一刻攔下來；所以改動前的主線跑這一支會得到不一樣的數，不是匯入失敗。房間、材料都是考卷自己編的。

``box_`` 開頭的題（#2168）是長方形房那一路：同一間零切角房、同一份參考答案，只把 :func:`solve` 換成 :func:`solve_box`。
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.room_shell import LayerTriangle, RoomShell
from aosr.geometry.room_shell_mesh import (
    LinedRoomMesh, generate_lined_room_mesh, generate_room_shell_mesh, lining_interfaces,
)
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, ConstantImpedance, FabricLayer, Layer, MeasuredImpedance, MeasuredImpedancePoint,
    MountedOnWall, PerforatedLayer, PorousLayer, SurfaceMaterial,
)
from aosr.physics import fem_batch, three_lane_report as box_report, three_lane_report_batch, three_lane_report_plan as plan_report
from aosr.physics.fem_shell import assemble_shell_operators, solve_shell_responses
from aosr.physics.plan_linings import LiningLayer, PlanLining, plan_linings
from aosr.physics.report_plan import CornerName, PlanCornerMaterial
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone, WholeWallZone, mesh_partitions
from aosr.physics.report_source import SourceModelKind, SourceModelSpec
from aosr.physics.wall_surfaces import (
    WallSurfaceResponse, lining_volume_rows, wall_normal_impedances, zoned_wall_normal_impedances,
)
from aosr.runtime import child_process_env, configure_calculation_jax, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins

RHO, SPEED = 1.2, 343.0
LIMITS = PlanLimits(0.3, 1e-9)
OMNI = SourceModelSpec(kind=SourceModelKind.OMNIDIRECTIONAL)
HARD = ConstantImpedance(impedance_pa_s_m=8000.0)
RIGID = ConstantImpedance(impedance_pa_s_m=1e10)  # 平面房不收剛性牆，用大到看不出差別的阻抗代替
Pressures = NDArray[np.complex128]


class _Solved(Exception):
    """求解器交回聲壓了；後面的反射與晚期跟這幾題無關，不跑。"""

    def __init__(self, pressures: Pressures) -> None:
        super().__init__("solved")
        self.pressures = pressures


def _porous(thickness_m: float, sigma: float = 12000.0) -> PorousLayer:
    return PorousLayer(thickness_m=thickness_m, flow_resistivity_pa_s_m2=sigma, material_class="fibrous")


def _materials(base: SurfaceMaterial, **walls: SurfaceMaterial) -> dict[Wall, SurfaceMaterial]:
    return {wall: walls.get(wall.wall_name(), base) for wall in Wall.all()}


def solve(room: plan_report.PlanRoom, materials: Mapping[Wall, SurfaceMaterial], frequencies_hz: Sequence[float],
          sources: Mapping[str, Point], receivers: Mapping[str, Point],
          corners: Mapping[str, SurfaceMaterial] | None = None) -> Pressures:
    """報表那一路真的送給求解器的東西，真解 ``frequencies_hz`` 這幾頻；回 (喇叭×座位, 頻點) 的複數聲壓。"""
    axis = tuple(float(value) for value in frequencies_hz)
    real_axis = low_frequency_axis_frequencies
    real_solver = cast(Callable[..., dict[str, dict[tuple[str, str], fem_batch.FemEnergyValues]]],
                       fem_batch.solve_plan_fem_energies_many)

    def capture(**kwargs: object) -> object:
        solved = real_solver(**kwargs)["case"]
        raise _Solved(np.array([solved[s, r].pressures for s in sources for r in receivers]))

    corner_materials = {cast(CornerName, name): PlanCornerMaterial(material=item) for name, item in (corners or {}).items()}
    plan_report._solve_room.cache_clear()
    with (patch.object(plan_report, "low_frequency_axis_frequencies", lambda axis_name: (axis, real_axis(axis_name)[1])),
          patch.object(plan_report, "solve_plan_fem_energies_many", capture)):
        try:
            plan_report.solve_plan_reports(
                room=room, source_model=OMNI, sources=dict(sources), receivers=dict(receivers), sound_speed_m_s=SPEED,
                density_kg_m3=RHO, materials_by_wall=dict(materials), scattering_by_wall=None, capability=None,
                reflection_order_k=1, low_frequency_axis=LowFrequencyAxis.SEARCH,
                corner_materials=corner_materials or None)
        except _Solved as done:
            return done.pressures
    raise AssertionError("報表那一路沒有叫有限元素求解器")


def _box(length_m: float, width_m: float, height_m: float) -> plan_report.PlanRoom:
    room = Room(length_m, width_m, height_m)
    return plan_report.PlanRoom(PlanWalls.rectangle(length_m, width_m), PlanFrame("x0", room), LIMITS)


def _relative(actual: Pressures, expected: Pressures) -> float:
    """整組最大的差 ÷ 整組最大的聲壓：接近抵銷的低聲壓點不放大網格的離散誤差。"""
    return float(np.abs(actual - expected).max() / np.abs(expected).max())


def _compared(actual: Pressures, expected: Pressures) -> dict[str, float]:
    """整組相對差，加上逐點的複壓相對差與音量差（dB）：整組那一把會把單一頻點、單一座位近兩成的偏差藏在最大聲壓後面。

    逐點只看參考聲壓不低於整組最大值一成的點；更低的是接近抵銷的谷，兩張不同網格本來就差得多，仍由整組那一把管。
    """
    loud = np.abs(expected) >= 0.1 * np.abs(expected).max()
    ratio = actual[loud] / expected[loud]
    return {"relative": _relative(actual, expected), "pointwise": float(np.abs(ratio - 1.0).max()),
            "level_db": float(np.abs(20.0 * np.log10(np.abs(ratio))).max())}


class _Meshed(Exception):
    """網格切好、喇叭座位也放行了；只看幾何的題不必真解。"""


def lined_mesh(run: Callable[[], object]) -> tuple[LinedRoomMesh, dict[str, object]]:
    """跑 ``run``（任何會走到平面房求解器的入口），回真的切出來的貼材網格與各圖層套的阻抗；到求解那一刻就停。"""
    meshes: list[LinedRoomMesh] = []
    rows: dict[str, object] = {}

    def mesher(*args: object, **kwargs: object) -> LinedRoomMesh:
        meshes.append(cast(Callable[..., LinedRoomMesh], generate_lined_room_mesh)(*args, **kwargs))
        return meshes[-1]

    def stop(*_args: object, **kwargs: object) -> object:
        rows.update(cast(Mapping[str, object], kwargs["layer_impedances"]))
        raise _Meshed

    with patch.object(fem_batch, "generate_lined_room_mesh", mesher), patch.object(fem_batch, "solve_shell_responses_many", stop):
        try:
            run()
        except _Meshed:
            return meshes[-1], rows
    raise AssertionError("沒有走到平面房的求解器")


def domain_volumes(mesh: LinedRoomMesh) -> dict[str, float]:
    """每塊貼材的每一層在網格裡實際佔的體積，鍵是「圖層 第幾層」。"""
    corners = mesh.mesh.nodes[mesh.mesh.tetrahedra]
    volumes = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    return {f"{domain.layer} {domain.index}": float(volumes[mesh.tetrahedron_domain == index].sum())
            for index, domain in enumerate(mesh.domains)}


# ---- ① 主反證與 ④ 原牆不佔體積 -----------------------------------------------------------------------------------

BOX = (1.7, 1.3, 1.0)
BOX_SOURCES = {"s": Point(1.3, 0.4, 0.3)}
BOX_RECEIVERS = {"a": Point(0.5, 0.9, 0.7), "b": Point(0.8, 0.35, 0.75)}
BOX_AXIS = tuple(np.linspace(50.0, 290.0, 7))
# 原牆本身是一層板、一層空腔、一層棉、剛背：多層構造，只該是牆面阻抗，不佔房間體積。
LAYERED_WALL = Assembly(layers=(BoardLayer(surface_mass_kg_m2=9.0, resistance_pa_s_m=300.0), AirLayer(thickness_m=0.08),
                                _porous(0.05)), backing="rigid")


def _air_lining(wall: ConstantImpedance | Assembly) -> dict[str, float]:
    """三面相鄰的牆貼 10 公分純空氣，跟沒貼的原牆比。"""
    room = _box(*BOX)
    lined = MountedOnWall(layers=(AirLayer(thickness_m=0.06), AirLayer(thickness_m=0.04)), wall=wall)
    bare = solve(room, _materials(HARD, x0=wall, y0=wall, ceiling=wall), BOX_AXIS, BOX_SOURCES, BOX_RECEIVERS)
    covered = solve(room, _materials(HARD, x0=lined, y0=lined, ceiling=lined), BOX_AXIS, BOX_SOURCES, BOX_RECEIVERS)
    return {"relative": _relative(covered, bare)}


def air_equals_bare_wall() -> dict[str, float]:
    return _air_lining(HARD)


def layered_wall_takes_no_room() -> dict[str, float]:
    return _air_lining(LAYERED_WALL)


# ---- ② 整面貼滿的解析盒 -------------------------------------------------------------------------------------------


def _komatsu(sigma: float, frequency: float) -> tuple[complex, complex]:
    """小松 2008 的複數波數與特性阻抗，照論文式子另寫一份，不叫產品那一支。"""
    y = 2.0 - math.log10(frequency / sigma)
    return (2 * math.pi * frequency / SPEED * complex(1 + 0.0004 * y ** 6.2, -0.0069 * y ** 4.1),
            RHO * SPEED * complex(1 + 0.00027 * y ** 6.2, -0.0047 * y ** 4.1))


def _stack(layers: Sequence[Layer]) -> list[tuple[str, float, float]]:
    """構造（房間側 → 牆體側）換成解析盒吃的一疊（由牆往房間）：棉（流阻, 厚）、空腔（0, 厚）、布（面流阻, 面密度）。"""
    found = []
    for layer in reversed(layers):
        if isinstance(layer, PorousLayer):
            found.append(("porous", float(layer.flow_resistivity_pa_s_m2), float(layer.thickness_m)))
        elif isinstance(layer, FabricLayer):
            found.append(("fabric", float(layer.flow_resistance_pa_s_m), float(layer.surface_mass_kg_m2)))
        else:
            assert isinstance(layer, AirLayer)
            found.append(("air", 0.0, float(layer.thickness_m)))
    return found


def layered_box(size: tuple[float, float, float], stack: Sequence[tuple[str, float, float]], wall_z: float,
                frequencies_hz: Sequence[float], source: Point, receiver: Point) -> Pressures:
    """x=0 那一面整面貼 ``stack``（見 :func:`_stack`）、其餘剛硬的長方盒，點音源的精確解。布是零厚度的壓力跳躍：
    兩側質點速度相同、壓力差是速度乘「面流阻與 jω×面密度並聯」。

    沿牆兩軸是剛硬盒的餘弦模態；每一個模態自己有切向波數 kt，貼材的導納照 kt 一層一層傳遞，垂直與掠射都在裡面。
    """
    length, width, height = size
    depth = sum(thickness for kind, _, thickness in stack if kind != "fabric")
    result = []
    for frequency in frequencies_hz:
        k0, omega = 2 * math.pi * frequency / SPEED, 2 * math.pi * frequency
        total = 0j
        for m in range(60):
            for n in range(60):
                ky, kz = m * math.pi / width, n * math.pi / height
                kt2 = ky * ky + kz * kz
                if kt2 > 60.0 ** 2:
                    continue
                admittance: complex = 1.0 / wall_z
                for kind, resistance, thickness in stack:
                    if kind == "fabric":
                        sheet = 1.0 / (1.0 / resistance + 1.0 / (1j * omega * thickness))
                        admittance = admittance / (1.0 + admittance * sheet)
                        continue
                    kc, zc = (complex(k0), complex(RHO * SPEED)) if kind == "air" else _komatsu(resistance, frequency)
                    kn = np.sqrt(kc * kc - kt2 + 0j)
                    series = kc * zc  # 那一層的 ω·ρ有效
                    tangent = np.tan(kn * thickness)
                    admittance = ((admittance + 1j * kn / series * tangent) / (1 + 1j * admittance * series / kn * tangent))
                kx = np.sqrt(k0 * k0 - kt2 + 0j)
                near, far = sorted((source.x, receiver.x))
                slope = 1j * omega * RHO * admittance
                toward = np.cos(kx * (near - depth)) + slope / kx * np.sin(kx * (near - depth))
                away = np.cos(kx * (length - far))
                wronskian = slope * np.cos(kx * (length - depth)) - kx * np.sin(kx * (length - depth))
                weight = (1 if m == 0 else 2) * (1 if n == 0 else 2) / (width * height)
                total += weight * (4 * math.pi) * toward * away / wronskian * (
                    math.cos(ky * source.y) * math.cos(ky * receiver.y) * math.cos(kz * source.z) * math.cos(kz * receiver.z))
        result.append(total)
    return np.array(result)


ANALYTIC_BOX = (1.9, 1.5, 1.1)
ANALYTIC_SOURCE, ANALYTIC_RECEIVER = Point(1.55, 0.3, 0.2), Point(0.75, 1.2, 0.9)


def _peaks(frequencies_hz: Sequence[float], values: Pressures) -> list[float]:
    """聲壓大小的局部最高點，用相鄰三點的拋物線讀出頻率。"""
    level = 20 * np.log10(np.abs(values))
    found = []
    for i in range(1, len(level) - 1):
        if level[i] > level[i - 1] and level[i] >= level[i + 1]:
            shift = 0.5 * (level[i - 1] - level[i + 1]) / (level[i - 1] - 2 * level[i] + level[i + 1])
            found.append(float(frequencies_hz[i] + shift * (frequencies_hz[i + 1] - frequencies_hz[i])))
    return found


def _analytic_pair(layers: tuple[Layer, ...], axis: Sequence[float], split_m: float | None = None,
                   wall: ConstantImpedance = HARD) -> tuple[Pressures, Pressures]:
    """x0（原牆是 ``wall``）整面貼 ``layers`` 的盒子：（產品, 解析）。``split_m`` 給了就把 x0 切成左右兩區、兩區貼同一種，答案不該變。"""
    lined, room = MountedOnWall(layers=layers, wall=wall), _box(*ANALYTIC_BOX)
    if split_m is not None:
        room = dataclasses.replace(room, zones=(("x0", _strips(split_m, ANALYTIC_BOX[1], ANALYTIC_BOX[2], lined, lined)),))
    actual = solve(room, _materials(RIGID, x0=lined), axis, {"s": ANALYTIC_SOURCE}, {"r": ANALYTIC_RECEIVER})[0]
    return actual, layered_box(ANALYTIC_BOX, _stack(layers), wall.impedance_pa_s_m, axis, ANALYTIC_SOURCE, ANALYTIC_RECEIVER)


def _strips(split_m: float, end_m: float, height_m: float, first: SurfaceMaterial,
            second: SurfaceMaterial) -> tuple[RectangleZone, RectangleZone]:
    """一面牆沿第一個座標切成兩區，第二個座標整段。"""
    return (RectangleZone(area="rectangle", id="a", u_m=(0.0, split_m), v_m=(0.0, height_m), material=first),
            RectangleZone(area="rectangle", id="b", u_m=(split_m, end_m), v_m=(0.0, height_m), material=second))


def _against_exact(layers: tuple[Layer, ...], axis: Sequence[float], split_m: float | None = None,
                   wall: ConstantImpedance = HARD) -> dict[str, object]:
    actual, exact = _analytic_pair(layers, axis, split_m, wall)
    return {**_compared(actual, exact), "peaks": _peaks(axis, actual), "exact_peaks": _peaks(axis, exact)}


# 沿 x 的第一個模態約 90 Hz（垂直打貼材）；沿 y 約 114 Hz、沿 z 約 156 Hz（掠過貼材）。
ANALYTIC_AXIS = tuple(np.arange(75.0, 186.0, 5.0))


def full_wall_absorber_matches_exact() -> dict[str, object]:
    return _against_exact((_porous(0.10),), ANALYTIC_AXIS)


def absorber_over_cavity_matches_exact() -> dict[str, object]:
    return _against_exact((_porous(0.05), AirLayer(thickness_m=0.10)), ANALYTIC_AXIS)


# ---- 布是壓力跳躍面，後面的棉與空腔照舊是體積 ---------------------------------------------------------------------

PET_A = FabricLayer(surface_mass_kg_m2=0.065, flow_resistance_pa_s_m=196.0)
PET_B = FabricLayer(surface_mass_kg_m2=0.120, flow_resistance_pa_s_m=462.0)
SHEER = FabricLayer(surface_mass_kg_m2=1e-8, flow_resistance_pa_s_m=1e-8)  # 近乎不存在的布：答案要回到裸棉
FABRIC_AXIS = tuple(np.arange(80.0, 181.0, 10.0))


def sheer_fabric_equals_bare_absorber() -> dict[str, object]:
    """透明到近乎不存在的布蓋在「5 公分棉＋10 公分空腔」上：對沒有布的解析解。布不該換掉整塊貼材的算法。"""
    actual, _ = _analytic_pair((SHEER, _porous(0.05), AirLayer(thickness_m=0.10)), FABRIC_AXIS)
    bare = layered_box(ANALYTIC_BOX, _stack((_porous(0.05), AirLayer(thickness_m=0.10))), HARD.impedance_pa_s_m, FABRIC_AXIS,
                       ANALYTIC_SOURCE, ANALYTIC_RECEIVER)
    return dict(_compared(actual, bare))


def fabric_over_absorber_and_cavity_matches_exact() -> dict[str, object]:
    """PET 甲布＋5 公分棉＋10 公分空腔，牆切成左右兩區貼同一種：接縫不該多出或少掉什麼。"""
    return _against_exact((PET_A, _porous(0.05), AirLayer(thickness_m=0.10)), FABRIC_AXIS, split_m=0.65)


def fabric_over_absorber_matches_exact() -> dict[str, object]:
    return _against_exact((PET_B, _porous(0.10)), FABRIC_AXIS)


def fabric_over_cavity_matches_exact() -> dict[str, object]:
    return _against_exact((PET_B, AirLayer(thickness_m=0.10)), FABRIC_AXIS)


def fabric_inside_and_behind_matches_exact() -> dict[str, object]:
    """布夾在棉與空腔中間，另一片直接貼著原牆。原牆取軟的：牆很硬時漏掉貼牆那片只差 0.3%，看不出來；這裡差 4.6%。"""
    return _against_exact((_porous(0.05), PET_B, AirLayer(thickness_m=0.10), PET_B), FABRIC_AXIS,
                          wall=ConstantImpedance(impedance_pa_s_m=1000.0))


SLANTED = (1.65, 1.39, 1.12)
SLANTED_SOURCES = {"s": Point(1.32, 0.74, 0.49)}
SLANTED_RECEIVERS = {"a": Point(0.39, 0.58, 0.58), "b": Point(0.61, 1.18, 0.31)}


FAINT = FabricLayer(surface_mass_kg_m2=1e-13, flow_resistance_pa_s_m=1e-13)
EXTREME_AXIS = (90.0, 110.0, 150.0, 180.0)


def fabrics_from_nothing_to_solid_match_exact() -> dict[str, object]:
    """棉＋空腔外面蓋一層布，面密度與面流阻從 1e-13（近乎不存在）、兩種 PET 到 1e12（近乎實牆），逐一對解析解。

    布越透明，跳躍項的係數越大；兩側聲壓各當一個未知數時，要的那一點共同聲壓會被它吃掉有效位數，解出來錯八成卻不報錯。
    """
    fabrics = {f"{value:g}": FabricLayer(surface_mass_kg_m2=value, flow_resistance_pa_s_m=value)
               for value in (1e-13, 1e-12, 1e-8, 1e12)} | {"PET_A": PET_A, "PET_B": PET_B}
    return {name: _compared(*_analytic_pair((fabric, _porous(0.05), AirLayer(thickness_m=0.10)), EXTREME_AXIS))
            for name, fabric in fabrics.items()}


def faint_fabric_among_other_fabrics_changes_nothing() -> dict[str, object]:
    """極透明的布放在好幾塊介質相接的地方，要跟同一張網格沒有那片布一樣。

    ``corner``：前牆較厚的棉包 PET 乙、佔走牆角；左牆的棉中間夾一片極透明的布，側邊頂在 PET 乙上。那條線上有三份聲壓，
    兩份之間是極透明的布、各自跟第三份隔著 PET。``slanted``：極透明的布只蓋斜牆的一段，側邊裸露。
    """
    front = MountedOnWall(layers=(PET_B, _porous(0.12)), wall=HARD)

    def corner(*middle: Layer) -> Pressures:
        side = MountedOnWall(layers=(_porous(0.03), *middle, _porous(0.02, 9000.0)), wall=HARD)
        return solve(_box(*BOX), _materials(HARD, x0=front, y0=side), EXTREME_AXIS, BOX_SOURCES, BOX_RECEIVERS)

    def slanted(*outside: Layer) -> Pressures:
        patch_on = MountedOnWall(layers=(*outside, _porous(0.05), AirLayer(thickness_m=0.05)), wall=HARD)
        return solve(_slanted_room(0.31, patch_on), _materials(HARD), EXTREME_AXIS, SLANTED_SOURCES, SLANTED_RECEIVERS)

    return {"corner": _compared(corner(FAINT), corner()), "slanted": _compared(slanted(FAINT), slanted())}


def _patch_room(width_m: float, patch_on: SurfaceMaterial) -> plan_report.PlanRoom:
    """2.0×1.5×1.2 m、右牆後端內推 2 公分；左牆從前牆起 ``width_m`` 寬的一條貼 ``patch_on``，其餘原牆。"""
    plan = PlanWalls(2.0, 1.5, SideWall(0.0, 0.0), SideWall(0.0, 0.02), (CornerCut(0.0, 0.0),) * 4)
    return plan_report.PlanRoom(plan, PlanFrame("x0", Room(2.0, 1.5, 1.2)), LIMITS,
                                zones=(("y0", _strips(width_m, 2.0, 1.2, patch_on, HARD)),))


def fabric_patches_under_a_thicker_lining() -> dict[str, object]:
    """前牆貼 12 公分（圓孔板構造、或包 PET 乙的棉），左牆靠角落一條貼 5 公分包 PET 甲的棉：較厚的佔走牆角。

    8、12 公分寬的整條被蓋住，布跟著棉一起消失，答案要跟同一條裸棉一樣；20 公分寬的露出 8 公分，布只剩那 0.096 m²。
    """
    points = {"s": Point(1.6, 1.1, 0.4)}, {"r": Point(0.9, 0.7, 0.8)}
    bare, wrapped = (MountedOnWall(layers=(*outside, _porous(0.05)), wall=HARD) for outside in ((), (PET_A,)))
    found: dict[str, object] = {}
    for name, front in (("panel", MountedOnWall(layers=PERFORATED, wall=HARD)),
                        ("cotton", MountedOnWall(layers=(PET_B, _porous(0.12)), wall=HARD))):
        materials = _materials(HARD, x0=front)
        for width in (0.08, 0.12, 0.20):
            meshes: list[LinedRoomMesh] = []

            def kept(*args: object, into: list[LinedRoomMesh] = meshes, **kwargs: object) -> LinedRoomMesh:
                into.append(cast(Callable[..., LinedRoomMesh], generate_lined_room_mesh)(*args, **kwargs))
                return into[-1]

            with patch.object(fem_batch, "generate_lined_room_mesh", kept):
                covered = solve(_patch_room(width, wrapped), materials, (60.0, 170.0), *points)
            triangles = lining_interfaces(meshes[-1], {"left.a": (0.05,)})["left.a", 0].triangles
            corners = meshes[-1].mesh.nodes[triangles]
            area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2.0
            without = solve(_patch_room(width, bare), materials, (60.0, 170.0), *points)
            found[f"{name} {width:g}"] = {"fabric_m2": float(area), "change": _relative(covered, without)}
    return found


def _slanted_room(patch_m: float | None = None, lined: SurfaceMaterial | None = None) -> plan_report.PlanRoom:
    """1.65×1.39×1.12 m、前左角切掉 0.36×0.48 m：斜牆長 0.6 m、法線 (0.8, 0.6)。``patch_m`` 給了就只貼靠前牆那一段。"""
    length, width, height = SLANTED
    none = CornerCut(0.0, 0.0)
    plan = PlanWalls(length, width, SideWall(0.0, 0.0), SideWall(0.0, 0.0),
                     (CornerCut(along_end_m=0.48, along_side_m=0.36), none, none, none))
    room = plan_report.PlanRoom(plan, PlanFrame("x0", Room(length, width, height)), LIMITS)
    if patch_m is None or lined is None:
        return room
    return dataclasses.replace(room, zones=(("front_left", _strips(patch_m, 0.6, height, lined, HARD)),))


def sheer_fabric_on_a_slanted_patch_equals_bare_absorber() -> dict[str, object]:
    """斜牆只貼一段「棉＋空腔」：蓋上近乎不存在的布跟沒蓋一樣（布的邊懸在房間空氣裡）。"""
    axis = (50.0, 110.0, 168.0, 202.0, 248.0, 290.0)
    bare, covered = (solve(_slanted_room(0.31, MountedOnWall(layers=(*sheet, _porous(0.05), AirLayer(thickness_m=0.10)), wall=HARD)),
                           _materials(HARD), axis, SLANTED_SOURCES, SLANTED_RECEIVERS) for sheet in ((), (SHEER,)))
    return dict(_compared(covered, bare))


# ---- 空腔移動的方向 ----------------------------------------------------------------------------------------------


def cavity_step_moves_the_energy_the_same_way() -> dict[str, object]:
    """5 公分裸棉後面的空腔以 10 公分為中心各增減 10、5 公釐：每一頻聲壓能量的增減方向跟解析解一樣。
    再小的步距（1 公釐以下）兩張重切網格的離散誤差可能蓋過真的變化，不在這裡考。"""
    found: dict[str, object] = {}
    for step in (0.010, 0.005):
        pairs = [_analytic_pair((_porous(0.05), AirLayer(thickness_m=0.10 + sign * step)), FABRIC_AXIS) for sign in (-1, 1)]
        actual, exact = (np.abs(pairs[1][k]) ** 2 - np.abs(pairs[0][k]) ** 2 for k in (0, 1))
        found[f"{step * 1000:g}"] = [bool(value) for value in actual * exact > 0.0]
    return found


# ---- ③ 空腔後面是真的空氣 ----------------------------------------------------------------------------------------


def cavity_equals_longer_room() -> dict[str, float]:
    """x0 那面貼 20 公分空腔、後面是剛牆；空腔沒有隔板，就是同一間房多出來的 20 公分空氣，跟沒貼的房間比。"""
    room = _box(*BOX)
    lined = MountedOnWall(layers=(AirLayer(thickness_m=0.20),), wall=RIGID)
    longer = solve(room, _materials(HARD, x0=RIGID), BOX_AXIS, BOX_SOURCES, BOX_RECEIVERS)
    cavity = solve(room, _materials(HARD, x0=lined), BOX_AXIS, BOX_SOURCES, BOX_RECEIVERS)
    return {"relative": _relative(cavity, longer)}


# ---- ⑤ 沒有體積模型的構造（活塞）------------------------------------------------------------------------------------

PERFORATED = (PerforatedLayer(thickness_m=0.012, open_area=0.12, hole_diameter_m=0.006), _porous(0.05),
              AirLayer(thickness_m=0.058))


def piston_equals_smaller_room() -> dict[str, float]:
    """x0、y0 兩面各整面貼 12 公分圓孔板構造（角落重疊），跟把房間兩個方向各縮 12 公分、前表面直接套同一個阻抗比。
    角落那條先佔的一塊側邊貼著另一面牆，不進聲；那一片若還套牆的阻抗就會多吸一份。"""
    length, width, height = BOX
    depth = 0.12
    lined = MountedOnWall(layers=PERFORATED, wall=HARD)
    materials = _materials(HARD, x0=lined, y0=lined)
    full = solve(_box(*BOX), materials, BOX_AXIS, BOX_SOURCES, BOX_RECEIVERS)

    def moved(points: Mapping[str, Point]) -> dict[str, Point]:
        return {name: Point(point.x - depth, point.y - depth, point.z) for name, point in points.items()}

    real = fem_batch.solve_plan_fem_energies_many
    # 縮短的房間用同一個前表面阻抗、不要再長出體積：把貼材那一格拿掉（舊程式本來就沒有這一格）。
    with patch.object(fem_batch, "solve_plan_fem_energies_many",
                      lambda **kwargs: real(**{name: value for name, value in kwargs.items() if name != "linings"})):
        shrunk = solve(_box(length - depth, width - depth, height), materials, BOX_AXIS, moved(BOX_SOURCES),
                       moved(BOX_RECEIVERS))
    return _compared(full, shrunk)


def piston_beside_absorber_equals_smaller_room() -> dict[str, float]:
    """x0 貼 12 公分圓孔板構造、y0 貼「5 公分棉＋3 公分空腔」：較厚的圓孔板佔走牆角，棉頂在它的側邊上（硬的）。
    跟手工把房間縮 12 公分、只剩 y0 那塊棉比。"""
    length, width, height = BOX
    piston = MountedOnWall(layers=PERFORATED, wall=HARD)
    materials = _materials(HARD, x0=piston, y0=MountedOnWall(layers=(_porous(0.05), AirLayer(thickness_m=0.03)), wall=HARD))
    full = solve(_box(*BOX), materials, BOX_AXIS, BOX_SOURCES, BOX_RECEIVERS)
    real = fem_batch.solve_plan_fem_energies_many

    def without_piston(**kwargs: object) -> object:
        linings = dict(cast(Mapping[str, object], kwargs.pop("linings")))
        linings.pop("x0")
        return cast(Callable[..., object], real)(**kwargs, linings=linings)

    def moved(points: Mapping[str, Point]) -> dict[str, Point]:
        return {name: Point(point.x - 0.12, point.y, point.z) for name, point in points.items()}

    with patch.object(fem_batch, "solve_plan_fem_energies_many", without_piston):
        shrunk = solve(_box(length - 0.12, width, height), materials, BOX_AXIS, moved(BOX_SOURCES), moved(BOX_RECEIVERS))
    return _compared(full, shrunk)


# ---- ⑥ 斜牆照自己的法線 ------------------------------------------------------------------------------------------


def _triangulated(polygon: Sequence[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """逆時針簡單多邊形切耳：凹的平面不能從一個頂點扇形展開。"""
    def turn(a: int, b: int, c: int) -> float:
        (ax, ay), (bx, by), (cx, cy) = polygon[a], polygon[b], polygon[c]
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    left, found = list(range(len(polygon))), []
    while len(left) > 3:
        for i, ear in enumerate(left):
            a, c = left[i - 1], left[(i + 1) % len(left)]
            if turn(a, ear, c) > 1e-9 and not any(
                    min(turn(a, ear, p), turn(ear, c, p), turn(c, a, p)) >= -1e-9 for p in left if p not in (a, ear, c)):
                found.append((a, ear, c))
                left.remove(ear)
                break
        else:
            raise AssertionError("切耳失敗")
    return [*found, (left[0], left[1], left[2])]


def _prism(polygon: Sequence[tuple[float, float]], layers: Sequence[str], height_m: float) -> RoomShell:
    """逆時針平面往上拉成的直牆房間殼；``layers`` 是每一段牆（第 i 點到下一點）的圖層名，地板天花叫 wall。"""
    low, high = [(x, y, 0.0) for x, y in polygon], [(x, y, height_m) for x, y in polygon]
    shell = [LayerTriangle("wall", low[a], low[b], low[c]) for a, b, c in _triangulated(polygon)]
    shell += [LayerTriangle("wall", high[c], high[b], high[a]) for a, b, c in _triangulated(polygon)]
    for i, layer in enumerate(layers):
        j = (i + 1) % len(polygon)
        shell += [LayerTriangle(layer, low[i], high[i], high[j]), LayerTriangle(layer, low[i], high[j], low[j])]
    return RoomShell("m", tuple(shell), (), (), ())


def slanted_piston_equals_carved_room() -> dict[str, float]:
    """前左角切 45° 斜牆、斜牆自己貼 10 公分圓孔板構造，跟手工把那一塊挖掉的房間比。

    挖掉的那一塊沿斜牆自己的法線長 10 公分；前表面套構造的阻抗、兩側是硬的。法線用錯（例如照外框的牆），
    活塞就不是沿斜牆進退，兩邊對不上。
    """
    length, width, height = 1.8, 1.5, 1.0
    depth, cut = 0.10, 0.6
    lined = MountedOnWall(layers=(PerforatedLayer(thickness_m=0.012, open_area=0.12, hole_diameter_m=0.006),
                                  AirLayer(thickness_m=0.088)), wall=HARD)
    none = CornerCut(0.0, 0.0)
    plan = plan_report.PlanRoom(PlanWalls(length, width, SideWall(0.0, 0.0), SideWall(0.0, 0.0),
                                          (CornerCut(cut, cut), none, none, none)),
                                PlanFrame("x0", Room(length, width, height)), LIMITS)
    sources, receivers = {"s": Point(1.5, 1.1, 0.3)}, {"a": Point(1.2, 0.4, 0.7), "b": Point(0.4, 1.2, 0.4)}
    full = solve(plan, _materials(HARD), BOX_AXIS, sources, receivers, corners={"front_left": lined})

    shift = depth / math.sqrt(2.0)
    polygon = ((0.0, cut), (shift, cut + shift), (cut + shift, shift), (cut, 0.0), (length, 0.0), (length, width),
               (0.0, width))
    shell = _prism(polygon, ("side", "front", "side", "wall", "wall", "wall", "wall"), height)
    mesh = generate_room_shell_mesh(shell, weld_m=1e-4, max_frequency_hz=300.0, elements_per_wavelength=6,
                                    sound_speed_m_s=SPEED, random_seed=1)
    face = wall_normal_impedances({wall: lined for wall in Wall.all()}, BOX_AXIS, density_kg_m3=RHO,
                                  sound_speed_m_s=SPEED)[Wall.X0]
    carved = solve_shell_responses(
        assemble_shell_operators(mesh), layer_impedances={"wall": HARD.impedance_pa_s_m, "front": face, "side": None},
        source=sources["s"].as_tuple(), receivers=[point.as_tuple() for point in receivers.values()],
        frequencies_hz=BOX_AXIS, density_kg_m3=RHO, sound_speed_m_s=SPEED)
    return _compared(full, np.asarray(carved).T)


# 局部貼片的側邊漏聲在高頻才大：最後三點是整張低頻軸最上面兩點與 298 Hz。
CARVED_AXIS = (50.0, 202.0, 285.0875898049086, 293.44129382549477, 298.0)
SLANTED_PANEL = MountedOnWall(layers=(PerforatedLayer(thickness_m=0.012, open_area=0.11, hole_diameter_m=0.006),
                                      AirLayer(thickness_m=0.138)), wall=HARD)


def _against_carved(room: plan_report.PlanRoom, materials: Mapping[Wall, SurfaceMaterial], polygon: Sequence[tuple[float, float]],
                    layers: Sequence[str], elements_per_wavelength: int,
                    corners: Mapping[str, SurfaceMaterial] | None = None) -> dict[str, float]:
    """產品對手工把 15 公分圓孔板構造挖掉的房間（另畫的平面、另切的網格）：front 套構造的整塊阻抗、side 是硬的。

    兩邊都用比正式（每波長 6 格）細的網格：這種小房間 290 Hz 附近，6 格的網格連完全挖空的房間自己對收斂解都差一成多，
    蓋過要考的「側邊漏不漏聲」。
    """
    mesh = generate_room_shell_mesh(_prism(polygon, layers, SLANTED[2]), weld_m=1e-4, max_frequency_hz=300.0,
                                    elements_per_wavelength=elements_per_wavelength, sound_speed_m_s=SPEED, random_seed=1)
    face = wall_normal_impedances({wall: SLANTED_PANEL for wall in Wall.all()}, CARVED_AXIS, density_kg_m3=RHO,
                                  sound_speed_m_s=SPEED)[Wall.X0]
    carved = solve_shell_responses(
        assemble_shell_operators(mesh), layer_impedances={"wall": HARD.impedance_pa_s_m, "front": face, "side": None},
        source=SLANTED_SOURCES["s"].as_tuple(), receivers=[point.as_tuple() for point in SLANTED_RECEIVERS.values()],
        frequencies_hz=CARVED_AXIS, density_kg_m3=RHO, sound_speed_m_s=SPEED)
    with patch.object(fem_batch, "FEM_ELEMENTS_PER_WAVELENGTH", elements_per_wavelength):
        full = solve(room, materials, CARVED_AXIS, SLANTED_SOURCES, SLANTED_RECEIVERS, corners=corners)
    return _compared(full, np.asarray(carved).T)


def slanted_patch_equals_carved_room() -> dict[str, float]:
    """斜牆只有靠前牆那 0.31 m 貼圓孔板構造，兩側都露在房間空氣裡：側邊是硬的，兩側的聲壓不必相同。"""
    length, width, _ = SLANTED
    polygon = ((0.0, 0.48), (0.12, 0.57), (0.306, 0.322), (0.186, 0.232), (0.36, 0.0), (length, 0.0), (length, width), (0.0, width))
    return _against_carved(_slanted_room(0.31, SLANTED_PANEL), _materials(HARD), polygon,
                           ("side", "front", "side", *("wall",) * 5), 12)


def meeting_pistons_equal_carved_room() -> dict[str, object]:
    """前牆與斜牆都整面貼 15 公分圓孔板構造，前表面相交在 (0.15, 0.53)：聲壓對手工挖掉的房間，
    另交兩面真正套到阻抗的面積，與每一片前表面三角形離兩面交線（沿牆 0.05 m 處）最近的位置。"""
    room, materials = _slanted_room(), _materials(HARD, x0=SLANTED_PANEL)
    corners = {"front_left": SLANTED_PANEL}
    length, width, _ = SLANTED
    polygon = ((0.15, 0.53), (0.48, 0.09), (0.36, 0.0), (length, 0.0), (length, width), (0.15, width))
    found: dict[str, object] = dict(_against_carved(room, materials, polygon, ("front", "side", *("wall",) * 3, "front"), 10, corners))
    mesh = lined_mesh(lambda: solve(room, materials, CARVED_AXIS, SLANTED_SOURCES, SLANTED_RECEIVERS, corners=corners))[0].mesh
    for name, along in (("front", (0.0, 1.0, 0.0)), ("front_left", (0.6, -0.8, 0.0))):
        shown = mesh.boundary_layers == mesh.layer_names.index(name)
        offset = (mesh.nodes[mesh.boundary_triangles[shown]] - np.array([0.0, 0.48, 0.0])) @ np.array(along)
        found[name] = {"area_m2": mesh.layer_area_m2(name), "nearest_m": float(offset.min())}
    return found


# ---- 地板天花的分區邊、剛好 1 公分的縫 -----------------------------------------------------------------------------


def _floor_room(slope_m: float, wall: str, first: SurfaceMaterial, second: SurfaceMaterial) -> plan_report.PlanRoom:
    """2.0×1.5×1.2 m、兩面側牆後端各內推 ``slope_m``；地板或天花照離前牆 1 公尺切成兩區。"""
    none = CornerCut(0.0, 0.0)
    plan = PlanWalls(2.0, 1.5, SideWall(0.0, slope_m), SideWall(0.0, slope_m), (none,) * 4)
    return plan_report.PlanRoom(plan, PlanFrame("x0", Room(2.0, 1.5, 1.2)), LIMITS,
                                zones=((wall, _strips(1.0, 2.0, 1.5, first, second)),))


def floor_and_ceiling_zones_stay_inside_their_own_edges() -> dict[str, object]:
    """斜牆房地板、天花的一區貼材料：分區的邊兩端剛好碰到兩面不同的側牆，體積照樣只到分區的邊。回每一塊的（切出來, 手算）。"""
    cotton, thin = MountedOnWall(layers=(_porous(0.10),), wall=HARD), MountedOnWall(layers=(_porous(0.05),), wall=HARD)
    points = {"s": Point(1.6, 0.75, 0.6)}, {"r": Point(0.5, 0.75, 0.6)}
    found: dict[str, object] = {}
    for slope in (0.02, 0.2):
        near, far = 1.5 - slope / 2.0, 1.5 - 1.5 * slope  # 兩區各 1 公尺深，平均寬度
        for wall, second, expected in (("floor", HARD, {"a 0": 0.10 * near}), ("ceiling", thin, {"a 0": 0.10 * near, "b 0": 0.05 * far})):
            room = _floor_room(slope, wall, cotton, second)
            volumes = domain_volumes(lined_mesh(functools.partial(solve, room, _materials(HARD), (100.0,), *points))[0])
            found.update({f"{wall} {slope:g} {name}": [volumes[f"{wall}.{name}"], value] for name, value in expected.items()})
    return found


def scheme_points_near_linings() -> dict[str, str]:
    """整份方案走前置驗證與分片那一路，喇叭、座位各試一次（回錯誤訊息，放行是空字串）：
    ``floor`` 是地板分區外 1 公分的空白處，``gap`` 是剛好 1 公分的牆角縫裡、網格上落在棉裡的一點；``mirror_left``、
    ``mirror_right`` 是左右對稱的房間、兩側各一條剛好 1 公分的縫，兩個互為鏡像的點。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.reporting import fem_slices
    from aosr.reporting.scheme import Scheme
    from aosr.reporting.validation import checked_scheme_inputs
    from tests.engine._corner_zoning_cases import cell, constant, plan_document, scheme
    from tests.engine._directivity import DIRECTIVITY

    capabilities = load_capabilities(config_path("capabilities.toml"))
    cotton = MountedOnWall(layers=(_porous(0.10),), wall=HARD).model_dump(mode="json")
    found = {}
    for case, insets, point in (("floor", (0.02, 0.02), (1.01, 0.75, 0.05)), ("gap", (0.2, 0.0), (1.928, 0.197, 0.51)),
                                ("mirror_left", (0.2, 0.2), (1.928, 0.197, 0.51)),
                                ("mirror_right", (0.2, 0.2), (1.928, 1.303, 0.51))):
        for kind in ("speaker", "seat"):
            document = scheme("points", plan_document(), zoned_walls=True).model_dump(mode="json")
            plan = plan_document()
            for side, inset in zip(("left", "right"), insets, strict=True):
                cast(dict[str, float], plan[side])["back_inset_m"] = inset
            walls: dict[str, object] = {name: [{"area": "whole_wall", "material": constant(8000.0)}]
                                        for name in document["scene"]["surface_zones_by_wall"]}
            if case != "floor":
                walls["xL"] = [{"area": "whole_wall", "material": cotton}]
            else:
                walls["floor"] = [cell("mat", (0.0, 1.0), (0.0, 1.5), 8000.0) | {"material": cotton},
                                  cell("clear", (1.0, 2.0), (0.0, 1.5), 8000.0)]
            document["scene"].update(plan=plan, room_m={"Lx": 2.0, "Ly": 1.5, "Lz": 1.2}, surface_zones_by_wall=walls)
            if kind == "speaker":
                document["speakers"]["left"] = dict(zip("xyz", point, strict=True))
            else:
                document["receiver_set"]["points"][-1]["position_m"] = point
            item, _ = checked_scheme_inputs(Scheme.model_validate(document), capabilities=capabilities, directivity=DIRECTIVITY)
            try:
                lined_mesh(functools.partial(fem_slices.solve_slice, [item], capabilities=capabilities, directivity=DIRECTIVITY,
                                             slices=94, slice_index=56, physics_identity="phys-v1:" + "0" * 64))
                found[f"{case} {kind}"] = ""
            except ValueError as exc:
                found[f"{case} {kind}"] = str(exc)
    return found


# ---- ⑥ 喇叭與座位落在貼材裡、分片鑰匙 ------------------------------------------------------------------------------


def points_inside_lining_are_refused() -> dict[str, str]:
    """前牆貼 20 公分棉：座位、喇叭各放一次在棉裡（x 0.15），另放一次在棉外 1 公分。回每一次的錯誤訊息，沒擋是空字串。

    擋的地方有兩道，各自單獨驗：``before_meshing`` 讓切網格一叫就壞，還是要先拒收；``mesh_*`` 把切之前那道關掉，只剩
    切好的網格來核（棉在網格裡；圓孔板挖掉了，那一點不在任何四面體裡）。"""
    room, lined = _box(*BOX), MountedOnWall(layers=(_porous(0.20),), wall=HARD)
    middle = Point(1.3, 0.4, 0.3)

    def refusal(source: Point, receiver: Point, material: MountedOnWall = lined) -> str:
        try:
            solve(room, _materials(HARD, x0=material), (45.0,), {"main": source}, {"seat": receiver})
        except ValueError as exc:
            return str(exc)
        return ""

    inside, outside = Point(0.15, 0.9, 0.7), Point(0.21, 0.9, 0.7)
    found = {"seat": refusal(middle, inside), "speaker": refusal(inside, middle), "outside": refusal(middle, outside)}
    with patch.object(fem_batch, "generate_lined_room_mesh", side_effect=ValueError("切了網格")):
        found["before_meshing"] = refusal(middle, inside)
    deep, panel = Point(0.06, 0.9, 0.7), MountedOnWall(layers=PERFORATED, wall=HARD)
    with patch.object(fem_batch, "points_in_linings", return_value=[]):
        found.update(mesh_seat=refusal(middle, inside), mesh_speaker=refusal(inside, middle), mesh_outside=refusal(middle, outside),
                     mesh_carved_seat=refusal(middle, deep, panel), mesh_carved_speaker=refusal(deep, middle, panel))
    return found


def slice_key_tells_linings_apart() -> dict[str, object]:
    """分片那一路（求解器換成記錄員）：斜牆貼 5 公分、10 公分棉各一把鑰匙；另有「棉貼在原牆外」與「棉就是原牆的
    一部分」兩份方案，前表面阻抗同一條、只有前者佔房間體積。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.reporting import _fem_slices_core, fem_slices
    from tests.engine._corner_zoning_cases import FOUR_CUTS, plan_document, scheme
    from tests.engine._directivity import DIRECTIVITY

    capabilities, identity = load_capabilities(config_path("capabilities.toml")), "phys-v1:" + "0" * 64
    seen: list[dict[str, object]] = []

    def record(**kwargs: object) -> object:
        seen.append(kwargs)
        ((name, (sources, receivers)),) = cast(fem_batch.Candidates, kwargs["candidates"]).items()
        count = len(cast(Sequence[int], kwargs["frequency_indices"]))
        return {name: {(s, r): (1.0,) * count for s in sources for r in receivers}}

    def shard(material: SurfaceMaterial | None) -> fem_slices.FemShard:
        corners = None if material is None else {"front_left": {"material": material.model_dump(mode="json")}}
        item = scheme("lining", plan_document(cuts=FOUR_CUTS, corner_materials=corners))
        with patch.object(_fem_slices_core, "solve_plan_fem_energies_many", record):
            return fem_slices.solve_slice([item], capabilities=capabilities, directivity=DIRECTIVITY, slices=1,
                                          slice_index=0, physics_identity=identity)

    cavity = AirLayer(thickness_m=0.05)
    on_wall = MountedOnWall(layers=(_porous(0.05),), wall=Assembly(layers=(cavity,), backing="rigid"))
    in_wall = Assembly(layers=(_porous(0.05), cavity), backing="rigid")
    bare, thin, thick, outside, inside = (shard(item).fem_key for item in (
        None, MountedOnWall(layers=(_porous(0.05),), wall=HARD), MountedOnWall(layers=(_porous(0.10),), wall=HARD),
        on_wall, in_wall))

    def surface(key: fem_slices.FemKey) -> list[complex]:
        return [complex(float.fromhex(real), float.fromhex(imag)) for real, imag in dict(key.corner_impedance_hex)["front_left"] or ()]

    ends = [[layer["end_hex"] for layer in item["layers"]]
            for key in (thin, thick) for item in key.model_dump(mode="json").get("lining_hex", ())]
    return {
        "bare_has_no_lining": "linings" not in seen[0] and "lining_hex" not in bare.model_dump_json(),
        "solver_gets_linings": ["linings" in item for item in seen], "ends": [[float.fromhex(v) for v in e] for e in ends],
        "round_trip": all(type(key).model_validate_json(key.model_dump_json()) == key for key in (bare, thin, thick)),
        "thickness_differs": thin != thick, "same_surface_impedance": bool(np.allclose(
            surface(outside), surface(inside), rtol=1e-9)), "on_wall_differs_from_in_wall": outside != inside}


def slice_key_carries_every_lining_number() -> dict[str, object]:
    """斜牆貼「布＋棉＋空腔」的方案：鑰匙讀回來的貼材跟真的送給求解器的逐項逐位相同（含布的那一列）；
    前表面阻抗不動，只改裡面任何一個數（棉的剛度、壓縮、布的阻抗、布的位置、原牆、背後），鑰匙都要變。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.reporting import _fem_slices_core, fem_slices
    from tests.engine._corner_zoning_cases import FOUR_CUTS, plan_document, scheme
    from tests.engine._directivity import DIRECTIVITY

    lined = MountedOnWall(layers=(PET_A, _porous(0.05), AirLayer(thickness_m=0.10)), wall=HARD)
    item = scheme("lining", plan_document(cuts=FOUR_CUTS, corner_materials={"front_left": {"material": lined.model_dump(mode="json")}}))
    _, inputs = fem_slices._checked_fem_inputs(item, capabilities=load_capabilities(config_path("capabilities.toml")),
                                                    directivity=DIRECTIVITY)
    key = _fem_slices_core.FemKey.from_inputs(inputs)
    own = inputs.linings["front_left"]
    back = _fem_slices_core.FemKey.model_validate_json(key.model_dump_json()).linings()["front_left"]
    cotton = next((index for index, layer in enumerate(own.layers) if layer.kind == "fluid"), None)
    found: dict[str, object] = {"kinds": [layer.kind for layer in own.layers], "same_numbers": back == own}
    if cotton is None:
        return found

    def nudged(row: tuple[complex, ...]) -> tuple[complex, ...]:
        return (*row[:40], row[40] * (1.0 + 1e-12), *row[41:])

    part, (sheet,) = own.layers[cotton], own.sheets

    def inside(layer: LiningLayer) -> PlanLining:
        return dataclasses.replace(own, layers=(*own.layers[:cotton], layer, *own.layers[cotton + 1:]))

    changes = {
        "stiffness": inside(dataclasses.replace(part, stiffness=nudged(part.stiffness))),
        "mass": inside(dataclasses.replace(part, mass=nudged(part.mass))),
        "sheet": dataclasses.replace(own, sheets=(dataclasses.replace(sheet, impedance=nudged(sheet.impedance)),)),
        "sheet_place": dataclasses.replace(own, sheets=(dataclasses.replace(sheet, depth_m=own.layers[0].end_m),)),
        "wall": dataclasses.replace(own, wall=nudged(own.wall)), "face": dataclasses.replace(own, face=nudged(own.face))}
    found["unchanged_keys"] = [name for name, lining in changes.items() if _fem_slices_core.FemKey.from_inputs(
        dataclasses.replace(inputs, linings={"front_left": lining})) == key]
    return found


# ---- ⑦ 多孔模型算出負耗散 ------------------------------------------------------------------------------------------


def _model_layer(model: str, sigma: float) -> PorousLayer:
    extra = {"wilson_2015": {"porosity": 0.95, "tortuosity": 1.0}, "mechel_1976": {"porosity": 0.95}}.get(model, {})
    return PorousLayer.model_validate({"thickness_m": 0.10, "flow_resistivity_pa_s_m2": sigma, "material_class": "fibrous",
                                       "model": model, **extra})


def porous_models_that_create_energy_are_refused() -> dict[str, str]:
    """體積係數的虛部是耗散：走正式的係數入口與整間平面房，回每一次的錯誤訊息，放行是空字串。

    ``miki 72900`` 是審查的原例（三木模型、流阻 72,900，20–31 Hz 會憑空生出能量），疊在一層正常的棉後面，看點名的層對不對；
    ``above`` 是同一種棉只問 40 Hz 以上，那裡是正常的。``normal``、``tangential``、``mass`` 各把一個係數的虛部換成錯的那一邊
    （現有模型只會在壓縮那一項出錯，另外兩項要靠這個才考得到）。``surface`` 是同一種棉只算整塊的表面阻抗，照舊算得出來。"""
    from aosr.materials.volume_coefficients import VolumeCoefficients, fluid_coefficients

    def refusal(run: Callable[[], object]) -> str:
        try:
            run()
        except ValueError as exc:
            return str(exc)
        return ""

    def rows(*layers: Layer, axis: tuple[float, ...] = (20.0, 25.0, 31.0, 40.0, 100.0, 300.0)) -> Callable[[], object]:
        return lambda: lining_volume_rows(MountedOnWall(layers=layers, wall=HARD), axis, density_kg_m3=RHO, sound_speed_m_s=SPEED)

    miki = _model_layer("miki", 72900.0)
    lined = MountedOnWall(layers=(miki,), wall=HARD)
    found = {
        "miki 72900": refusal(rows(_porous(0.05), miki)), "above": refusal(rows(miki, axis=(40.0, 100.0, 300.0))),
        "miki 12000": refusal(rows(_model_layer("miki", 12000.0))), "air": refusal(rows(AirLayer(thickness_m=0.10))),
        "room": refusal(lambda: solve(_box(*BOX), _materials(HARD, x0=lined), (20.0, 45.0), {"main": Point(1.3, 0.4, 0.3)},
                                      {"seat": Point(0.8, 0.9, 0.7)})),
        "surface": refusal(lambda: wall_normal_impedances(_materials(HARD, x0=lined), (20.0, 25.0, 31.0), density_kg_m3=RHO,
                                                          sound_speed_m_s=SPEED)),
        **{f"{model} 72900": refusal(rows(_model_layer(model, 72900.0))) for model in ("komatsu", "wilson_2015", "mechel_1976")}}
    for name in ("normal", "tangential", "mass"):
        def flipped(*args: object, field: str = name, **kwargs: object) -> VolumeCoefficients:
            row = cast(Callable[..., VolumeCoefficients], fluid_coefficients)(*args, **kwargs)
            return row._replace(**{field: getattr(row, field).conj()})

        with patch("aosr.materials.construction.fluid_coefficients", flipped):
            found[name] = refusal(rows(_porous(0.05)))
    return found


# ---- 長方形房（#2168）：同一套題，換長方形房那一路的入口 --------------------------------------------------------------


def _box_zones(room: plan_report.PlanRoom, materials: Mapping[Wall, SurfaceMaterial]) -> dict[str, tuple[SurfaceZone, ...]] | None:
    """平面房那種「只列分了區的牆」換成長方形房場景的寫法（六面都列）；沒有分區回 None。"""
    if not room.zones:
        return None
    found: dict[str, tuple[SurfaceZone, ...]] = {
        wall.wall_name(): (WholeWallZone(area="whole_wall", material=material),) for wall, material in materials.items()}
    found.update(room.zones)
    return found


def solve_box(room: plan_report.PlanRoom, materials: Mapping[Wall, SurfaceMaterial], frequencies_hz: Sequence[float],
              sources: Mapping[str, Point], receivers: Mapping[str, Point],
              corners: Mapping[str, SurfaceMaterial] | None = None, *, one_by_one: bool = False) -> Pressures:
    """:func:`solve` 的長方形房版本：零切角的那間房不帶平面，走長方形房報表真的送給求解器的東西。
    晚期混響那一族跟這幾題無關、很慢，用空的代替。``one_by_one`` 是一次一對的入口（命令列單份報表）。"""
    outline = room.frame.room
    assert not corners and room.plan == PlanWalls.rectangle(*room.frame.depth_width())
    axis = tuple(float(value) for value in frequencies_hz)
    real_axis = low_frequency_axis_frequencies
    solved: dict[tuple[str, str], tuple[complex, ...]] = {}
    real_pair = box_report._solve_fem_energy

    def batch(**kwargs: object) -> object:
        ((_, rows),) = cast(Callable[..., dict[str, dict[tuple[str, str], fem_batch.FemEnergyValues]]],
                            fem_batch.solve_fem_energies_many)(**kwargs).items()
        raise _Solved(np.array([rows[s, r].pressures for s in sources for r in receivers]))

    def pair(**kwargs: object) -> object:
        found = cast(Callable[..., fem_batch.FemEnergyValues], real_pair)(**kwargs)
        [key] = [(s, r) for s, p in sources.items() for r, q in receivers.items() if (p, q) == (kwargs["source"], kwargs["receiver"])]
        solved[key] = found.pressures
        if len(solved) == len(sources) * len(receivers):
            raise _Solved(np.array([solved[s, r] for s in sources for r in receivers]))
        return found

    def wrong_entrance(**_kwargs: object) -> object:
        raise AssertionError("一次一對的考題走進了整批的入口：這間房有分區")

    def no_late_family(**_kwargs: object) -> object:
        return WallSurfaceResponse((), {}, {}), {}, 100.0, None, None

    common = dict(room=outline, source_model=OMNI, sound_speed_m_s=SPEED, density_kg_m3=RHO, impedance_by_wall=None,
                  materials_by_wall=dict(materials), low_frequency_axis=LowFrequencyAxis.SEARCH, reflection_order_k=1,
                  surface_zones_by_wall=_box_zones(room, materials))
    with (patch.object(three_lane_report_batch, "low_frequency_axis_frequencies", lambda name: (axis, real_axis(name)[1])),
          patch.object(three_lane_report_batch, "_prepare_late_family", no_late_family),
          patch.object(three_lane_report_batch, "solve_fem_energies_many", wrong_entrance if one_by_one else batch)):
        try:
            if one_by_one:
                with patch.object(box_report, "_solve_fem_energy", pair):
                    three_lane_report_batch.solve_reports(sources=dict(sources), receivers=dict(receivers), batch_fem=False,
                                                          scattering_by_wall=None, capability=None, **common)  # type: ignore[arg-type]
            else:
                with patch.object(box_report, "solve_fem_energies_many", batch):
                    box_report.solve_three_lane_reports(sources=dict(sources), receivers=dict(receivers), **common)  # type: ignore[arg-type]
        except _Solved as done:
            return done.pressures
    raise AssertionError("報表那一路沒有叫有限元素求解器")


def _on_box(case: Callable[[], object]) -> Callable[[], object]:
    """同一題改走長方形房那一路；參考答案（解析解、延長或縮短的房間、訊息）不變。"""
    def run() -> object:
        with patch.object(sys.modules[__name__], "solve", solve_box):
            return case()
    return run


MIXED_AXIS = (60.0, 110.0, 180.0, 240.0)


def _mixed_box(front_wall: str = "x0") -> tuple[plan_report.PlanRoom, dict[Wall, SurfaceMaterial]]:
    """1.7×1.3×1.0 m，每一種貼材都有：x0 整面包布棉加空腔、y0 整面圓孔板構造（挖掉）、天花左右兩區只有一區貼棉，其餘原牆。"""
    room = Room(*BOX)
    frame = PlanFrame(front_wall, room)
    lined = MountedOnWall(layers=(PET_A, _porous(0.05), AirLayer(thickness_m=0.04)), wall=HARD)
    zones = _strips(0.9, BOX[0], BOX[1], HARD, MountedOnWall(layers=(_porous(0.06, 9000.0),), wall=LAYERED_WALL))
    return (plan_report.PlanRoom(PlanWalls.rectangle(*frame.depth_width()), frame, LIMITS, zones=(("ceiling", zones),)),
            _materials(HARD, x0=lined, y0=MountedOnWall(layers=PERFORATED, wall=HARD)))


def box_equals_zero_cut_plan() -> dict[str, object]:
    """同一間貼滿各種材料的房：長方形房那一路對零切角平面房那一路（前牆 x0、yL 各一次），整批與一次一對兩個入口。
    有分區的房一律走整批，一次一對那一題把天花的分區拿掉。"""
    room, materials = _mixed_box()
    whole = dataclasses.replace(room, zones=())
    points = BOX_SOURCES, {"a": Point(0.5, 0.9, 0.6), "b": Point(0.8, 0.35, 0.65)}
    box = solve_box(room, materials, MIXED_AXIS, *points)
    many, single = (solve_box(whole, materials, MIXED_AXIS[1:3], *points, one_by_one=flag) for flag in (False, True))
    turned = _mixed_box("yL")
    return {"batch": _compared(box, solve(room, materials, MIXED_AXIS, *points)), "one_by_one": _compared(single, many),
            "other_front_wall": _compared(box, solve(*turned, MIXED_AXIS, *points))}


def box_is_reciprocal() -> dict[str, object]:
    """布的壓力跳躍、棉與挖掉的板都在時，喇叭與座位對調聲壓不變：系統矩陣是複對稱的。"""
    room, materials = _mixed_box()
    one, other = {"p": Point(1.3, 0.4, 0.3)}, {"p": Point(0.5, 0.9, 0.6)}
    return dict(_compared(solve_box(room, materials, MIXED_AXIS, one, other), solve_box(room, materials, MIXED_AXIS, other, one)))


def box_mesh_volumes() -> dict[str, object]:
    """量長方形房真的切出來的網格。x0 靠 y0 那 0.7 m 貼一塊、y0 靠 x0 那 0.5 m 貼 6 公分棉（牆角讓給較厚的那塊）。x0 那塊：
    ``carved`` 是 12 公分圓孔板構造、``bonded`` 是黏住薄板的背襯（複合板共振器），都整塊挖掉、露出硬側邊；``layered`` 是原牆
    自己的多層構造、``measured`` 是實測表原牆，都不佔體積。回（切出來, 手算），``hard`` 是硬側邊面積與它套的阻抗。"""
    length, width, height = BOX
    cotton = MountedOnWall(layers=(_porous(0.06),), wall=HARD)
    table = MeasuredImpedance(points=tuple(MeasuredImpedancePoint(frequency_hz=f, real_pa_s_m=4000.0, imag_pa_s_m=-900.0)
                                           for f in (20.0, 400.0)),
                              base_assembly=LAYERED_WALL, source_and_conditions="考卷假表：垂直入射、樣品 180 mm")
    bonded = (BoardLayer(surface_mass_kg_m2=7.8, resistance_pa_s_m=0.0, thickness_m=0.001),
              _porous(0.10).model_copy(update={"frame_compression_modulus_pa": 4e5, "frame_loss_factor": 0.1}))
    fronts: dict[str, tuple[SurfaceMaterial, float]] = {
        "carved": (MountedOnWall(layers=PERFORATED, wall=HARD), 0.12), "bonded": (MountedOnWall(layers=bonded, wall=HARD), 0.101),
        "layered": (LAYERED_WALL, 0.0), "measured": (table, 0.0)}
    found: dict[str, object] = {}
    for name, (front, depth) in fronts.items():
        room = dataclasses.replace(_box(*BOX), zones=(("x0", _strips(0.7, width, height, front, HARD)),
                                                      ("y0", _strips(0.5, length, height, cotton, HARD))))
        mesh, rows = lined_mesh(functools.partial(solve_box, room, _materials(HARD), (100.0,), BOX_SOURCES, BOX_RECEIVERS))
        sides = "@" in mesh.mesh.layer_names
        found[name] = {"room": [mesh.mesh.volume_m3(), (length * width - depth * 0.7) * height],
                       "cotton": [domain_volumes(mesh)["left.a 0"], (0.5 - depth) * 0.06 * height],
                       "front": [mesh.mesh.layer_area_m2("front.a"), (0.7 if depth else 0.7 - 0.06) * height],
                       "hard": [mesh.mesh.layer_area_m2("@") if sides else 0.0, depth * height],
                       "hard_impedance": rows["@"] if sides else None}
    # 平面描法的產品界線不收短於 0.5 m 的牆，長方形房沒有這條限制，貼了材料也不該多出來。
    mesh, _ = lined_mesh(functools.partial(solve_box, _box(1.7, 0.45, 1.0), _materials(HARD, x0=cotton), (100.0,),
                                           {"s": Point(1.3, 0.2, 0.3)}, {"a": Point(0.5, 0.3, 0.7)}))
    found["narrow"] = {"cotton": [domain_volumes(mesh)["front 0"], 0.06 * 0.45 * 1.0]}
    return found


def box_without_volume_is_untouched() -> dict[str, object]:
    """沒有東西佔體積的長方形房（固定阻抗、多層原牆、只有布的貼材、各自分區）：跟原本那張網格、原本那支組裝逐位相同。"""
    from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
    from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
    from aosr.geometry.shoebox_mesh import generate_shoebox_mesh
    from aosr.physics import fem_helmholtz

    fabric = MountedOnWall(layers=(PET_A,), wall=HARD)
    plain = _box(*BOX)
    cases = {"plain": (plain, _materials(HARD)), "layered": (plain, _materials(HARD, x0=LAYERED_WALL)),
             "fabric": (plain, _materials(HARD, y0=fabric)),
             "zones": (dataclasses.replace(plain, zones=(("x0", _strips(0.5, BOX[1], BOX[2], fabric, LAYERED_WALL)),)), _materials(HARD))}
    found: dict[str, object] = {}
    for name, (room, materials) in cases.items():
        axis, zones = (60.0, 170.0), _box_zones(room, materials)
        walls, cells = ((wall_normal_impedances(materials, axis, density_kg_m3=RHO, sound_speed_m_s=SPEED), {}) if zones is None
                        else zoned_wall_normal_impedances(room.frame.room, zones, axis, density_kg_m3=RHO, sound_speed_m_s=SPEED))
        operators = fem_helmholtz.assemble_p2_operators(generate_shoebox_mesh(
            room.frame.room, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ, elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH,
            sound_speed_m_s=SPEED, random_seed=FEM_MESH_RANDOM_SEED, partitions=mesh_partitions(room.frame.room, zones or {}) or None))
        expected = fem_helmholtz.solve_frequency_responses_many(
            operators, right_hand_sides={s: fem_helmholtz.point_source_load(operators, p) for s, p in BOX_SOURCES.items()},
            receivers=BOX_RECEIVERS, frequencies_hz=axis, wall_impedances=walls, zone_impedances=cells, density_kg_m3=RHO,
            sound_speed_m_s=SPEED)
        same = np.array([expected[s, r] for s in BOX_SOURCES for r in BOX_RECEIVERS])
        found[name] = solve_box(room, materials, axis, BOX_SOURCES, BOX_RECEIVERS).tobytes() == same.tobytes()
    return found


def _box_scheme(wall: str, material: SurfaceMaterial, **points: tuple[float, float, float]) -> object:
    """整份方案（3×2×1.5 m、不帶平面），``wall`` 整面換成 ``material``；``points`` 可換掉喇叭 left 或座位 main 的位置。"""
    from aosr.reporting.scheme import Scheme
    from tests.engine._zoned_report_cases import small_scheme

    document = small_scheme(zoned=True).model_dump(mode="json")
    walls = {name: [{"area": "whole_wall", "material": HARD.model_dump(mode="json")}] for name in document["scene"]["surface_zones_by_wall"]}
    walls[wall] = [{"area": "whole_wall", "material": material.model_dump(mode="json")}]
    document["scene"]["surface_zones_by_wall"] = walls
    if "speaker" in points:
        document["speakers"]["left"] = dict(zip("xyz", points["speaker"], strict=True))
    if "seat" in points:
        [main] = [point for point in document["receiver_set"]["points"] if point["receiver_id"] == "main"]
        main["position_m"] = points["seat"]
    return Scheme.model_validate(document)


def box_scheme_refusals() -> dict[str, str]:
    """整份方案走前置驗證與分片那一路，回錯誤訊息（放行是空字串）：棉裡的喇叭與座位、棉外 1 公分的座位、三木高流阻、同流阻的小松；
    ``injected`` 是低頻能量由外面給（第三階段終點那一種）的三木方案，只用表面阻抗，不該被體積的檢查擋。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.reporting import fem_slices, physics_stage
    from aosr.reporting.scheme import Scheme
    from aosr.reporting.validation import checked_scheme_inputs
    from tests.engine._directivity import DIRECTIVITY

    capabilities = load_capabilities(config_path("capabilities.toml"))
    cotton = MountedOnWall(layers=(_porous(0.20),), wall=HARD)
    miki, komatsu = (MountedOnWall(layers=(_model_layer(model, 72900.0),), wall=HARD) for model in ("miki", "komatsu"))
    cases = {"speaker": _box_scheme("floor", cotton, speaker=(0.6, 0.6, 0.15)), "seat": _box_scheme("floor", cotton, seat=(2.0, 1.0, 0.15)),
             "outside": _box_scheme("floor", cotton, seat=(2.0, 1.0, 0.21)), "miki": _box_scheme("floor", miki),
             "komatsu": _box_scheme("floor", komatsu)}
    found = {}
    for name, item in cases.items():
        checked, _ = checked_scheme_inputs(cast(Scheme, item), capabilities=capabilities, directivity=DIRECTIVITY)
        try:
            lined_mesh(functools.partial(fem_slices.solve_slice, [checked], capabilities=capabilities, directivity=DIRECTIVITY,
                                         slices=94, slice_index=56, physics_identity="phys-v1:" + "0" * 64))
            found[name] = ""
        except ValueError as exc:
            found[name] = str(exc)
    checked, documents = checked_scheme_inputs(cast(Scheme, cases["miki"]), capabilities=capabilities, directivity=DIRECTIVITY)

    def reached(*_args: object, **_kwargs: object) -> object:
        raise _Solved(np.zeros(0, dtype=np.complex128))

    try:
        with patch.object(physics_stage, "_solve_box", reached):
            physics_stage.solve_checked_physics(checked, documents, capabilities=capabilities, directivity=DIRECTIVITY, fem_energies={})
    except _Solved:
        found["injected"] = ""
    except ValueError as exc:
        found["injected"] = str(exc)
    # 報表那一層收到現成能量時同一個規矩；走過貼材那一段、到算幾何路之前就停。
    axis, _ = low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH)
    room, sources, receivers = Room(*BOX), {"s": BOX_SOURCES["s"]}, {"a": BOX_RECEIVERS["a"]}
    try:
        with (patch.object(three_lane_report_batch, "_prepare_late_family", lambda **_: (WallSurfaceResponse((), {}, {}), {}, 100.0, None, None)),
              patch.object(three_lane_report_batch, "_dense_early", reached)):
            box_report.solve_three_lane_reports(
                room=room, sources=sources, receivers=receivers, source_model=OMNI, sound_speed_m_s=SPEED, density_kg_m3=RHO,
                impedance_by_wall=None, materials_by_wall=_materials(HARD, z0=miki), low_frequency_axis=LowFrequencyAxis.SEARCH,
                reflection_order_k=1, fem_energies={("s", "a"): (1.0,) * len(axis)})
    except _Solved:
        found["injected report"] = ""
    except ValueError as exc:
        found["injected report"] = str(exc)
    return found


def box_edges_on_both_sides() -> dict[str, object]:
    """左右對稱的房間，前牆中間一區貼 10 公分棉、兩側各留剛好 1 公分的牆：互為鏡像的點左右同一個答案，也跟零切角平面房一樣
    （直角房的分區邊不是牆角，那 1 公分照實是空氣）。``strip`` 在 1 公分縫裡、``edge`` 剛好在棉的側邊上、``inside`` 在棉裡。"""
    cotton = MountedOnWall(layers=(_porous(0.10),), wall=HARD)
    room = dataclasses.replace(_box(2.0, 1.5, 1.2), zones=(("x0", tuple(
        RectangleZone(area="rectangle", id=name, u_m=u, v_m=(0.0, 1.2), material=material)
        for name, u, material in (("l", (0.0, 0.01), HARD), ("mid", (0.01, 1.49), cotton), ("r", (1.49, 1.5), HARD)))),))
    found: dict[str, object] = {}
    for name, y in (("strip", 0.005), ("edge", 0.01), ("inside", 0.02)):
        for kind in ("speaker", "seat"):
            answers = []
            for route in (solve_box, solve):
                for point in (Point(0.05, y, 0.6), Point(0.05, 1.5 - y, 0.6)):
                    ends = {"main": Point(1.6, 0.7, 0.6)}, {"main": point}
                    sources, receivers = ends if kind == "seat" else (ends[1], ends[0])
                    try:
                        mesh, _ = lined_mesh(functools.partial(route, room, _materials(HARD), (100.0,), sources, receivers))
                        answers.append(f"{domain_volumes(mesh)['front.mid 0']:.9f}")
                    except ValueError as exc:
                        answers.append(str(exc))
            found[f"{name} {kind}"] = answers
    return found


def box_slice_key_and_entries() -> dict[str, object]:
    """整份方案：地板貼「布＋棉＋空腔」。分片鑰匙帶著貼材、讀得回來、厚度不同就不同把；沒貼材的方案鑰匙與送出的引數都沒有這一格。
    分片、報表、結果頁聲壓場三個入口同一頻的座位聲壓要逐位相同。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.physics.report_io import solver_inputs
    from aosr.reporting import _fem_slices_core as core, fem_slices, run_views_field
    from aosr.reporting.scheme import Scheme
    from aosr.reporting.validation import checked_scheme_inputs
    from tests.engine._directivity import DIRECTIVITY

    capabilities, identity = load_capabilities(config_path("capabilities.toml")), "phys-v1:" + "0" * 64
    thin, thick = (MountedOnWall(layers=(PET_A, _porous(depth), AirLayer(thickness_m=0.05)), wall=HARD) for depth in (0.05, 0.06))
    items = {name: checked_scheme_inputs(cast(Scheme, _box_scheme("floor", material)), capabilities=capabilities, directivity=DIRECTIVITY)
             for name, material in (("bare", HARD), ("thin", thin), ("thick", thick))}
    # 只要有一面分區，方案的「六面各一種」就是空的，整面那幾面的材料只寫在分區那一格（:func:`solver_inputs`）。
    mixed = cast(Scheme, _box_scheme("floor", thin)).model_dump(mode="json")
    depth, width = mixed["scene"]["room_m"]["Lx"], mixed["scene"]["room_m"]["Ly"]
    mixed["scene"]["surface_zones_by_wall"]["ceiling"] = [
        {"area": "rectangle", "id": name, "u_m": u, "v_m": [0.0, width], "material": material.model_dump(mode="json")}
        for name, u, material in (("l", [0.0, 1.0], HARD), ("r", [1.0, depth], thick))]
    items["mixed"] = checked_scheme_inputs(Scheme.model_validate(mixed), capabilities=capabilities, directivity=DIRECTIVITY)
    keys = {name: core.FemKey.from_inputs(fem_slices._checked_fem_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)[1])
            for name, (item, _) in items.items()}
    sent: list[bool] = []
    real_solver = fem_batch.solve_fem_energies_many

    def record(**kwargs: object) -> object:
        sent.append("linings" in kwargs)
        return cast(Callable[..., object], real_solver)(**kwargs)

    real_axis, short = low_frequency_axis_frequencies, 40

    def one(name: LowFrequencyAxis) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return (real_axis(name)[0][short],), real_axis(name)[1]

    checked, documents = items["thin"]
    with patch.object(core, "solve_fem_energies_many", record), patch.object(core, "low_frequency_axis_frequencies", one):
        shard = fem_slices.solve_slice([checked], capabilities=capabilities, directivity=DIRECTIVITY, slices=1, slice_index=0,
                                       physics_identity=identity)
        fem_slices.solve_slice([items["bare"][0]], capabilities=capabilities, directivity=DIRECTIVITY, slices=1, slice_index=0,
                               physics_identity=identity)
        field = run_views_field.solve_scheme_fem_with_field(checked, documents)
        stage_inputs = fem_slices.fem_inputs(checked, solver_inputs(next(iter(documents.values()))[1]),
                                             materials_by_wall={Wall.from_name(n): z[0].material for n, z in (
                                                 checked.scene.surface_zones_by_wall or {}).items()})
    sliced = {(row.speaker_id, row.receiver_id): complex(float.fromhex((row.pressure_real_hex or ("",))[0]), float.fromhex((row.pressure_imag_hex or ("",))[0]))
              for row in shard.candidates[checked.scheme_id].energies}
    room = stage_inputs.room
    report = solve_box(plan_report.PlanRoom(PlanWalls.rectangle(room.Lx, room.Ly), PlanFrame("x0", room), LIMITS),
                       _materials(HARD, floor=thin), stage_inputs.frequencies_hz, stage_inputs.sources, stage_inputs.receivers)
    pairs = [(s, r) for s in stage_inputs.sources for r in stage_inputs.receivers]
    return {"addresses": {name: [item.address for item in getattr(key, "lining_hex", ())] for name, key in keys.items()},
            "bare_key_has_no_lining": "lining_hex" not in keys["bare"].model_dump_json(),
            "round_trip": all(core.FemKey.model_validate_json(key.model_dump_json()) == key for key in keys.values()),
            "thickness_differs": keys["thin"].model_dump_json() != keys["thick"].model_dump_json(),
            "solver_gets_linings": sent,
            "field_equals_slice": all(cast(fem_batch.FemEnergyValues, field.energies[pair]).pressures == (sliced[pair],) for pair in pairs),
            "report_against_slice": _relative(report[:, 0], np.array([sliced[pair] for pair in pairs]))}


def box_field_planes_see_the_lining() -> dict[str, object]:
    """結果頁聲壓場在貼了材料的長方形房：``seat`` 是取樣面第一點剛好放在座位上，要等於座位的能量；``cavity`` 是前牆貼 10 公分
    空腔、前面蓋近乎不存在的布，空腔裡的取樣點要跟沒貼的房間同一點一樣（布兩側各一份聲壓，取錯邊就不是）；``carved`` 是圓孔板
    挖掉之後，牆面那一片取的是前表面的聲壓。``solid`` 換成近乎實牆的布：布前 1.5 公分的取樣點等於放在那裡的座位，布後
    5 公釐的幾乎沒有聲音（回布後最大對布前最大）。"""
    from aosr.reporting.fem_slices import FemInputs
    from aosr.reporting.run_views_field import INSET_M, FieldPlane, solve_fem_with_field

    outline, axis = Room(*BOX), (60.0, 110.0, 180.0)
    seat = BOX_RECEIVERS["a"]

    def inputs(front: SurfaceMaterial, receivers: Mapping[str, Point]) -> FemInputs:
        materials = _materials(HARD, x0=front)
        linings = plan_linings(
            walls={wall.wall_name(): material for wall, material in materials.items()}, zones={}, corner_materials={}, corner_zones={},
            frequencies_hz=axis, density_kg_m3=RHO, sound_speed_m_s=SPEED)
        return FemInputs(room=outline, wall_impedances=wall_normal_impedances(materials, axis, density_kg_m3=RHO, sound_speed_m_s=SPEED),
                         density_kg_m3=RHO, sound_speed_m_s=SPEED, frequencies_hz=axis, sources=BOX_SOURCES, receivers=receivers, linings=linings)

    def flat(name: str, x: float) -> FieldPlane:
        """平行前牆、離前牆 ``x`` 的一小片，第一點跟座位同高同寬。"""
        return FieldPlane(name, (x, seat.y, seat.z), (0.0, -0.6, 0.0), (0.0, 0.0, -0.5), 4, 3)

    behind = {f"{y:.3f} {z:.3f}": Point(0.04, float(y), float(z)) for z in np.linspace(seat.z, seat.z - 0.5, 3)
              for y in np.linspace(seat.y, seat.y - 0.6, 4)}
    front = {name: Point(0.115, point.y, point.z) for name, point in behind.items()}
    blocking = FabricLayer(surface_mass_kg_m2=1e12, flow_resistance_pa_s_m=1e12)
    with patch("aosr.reporting.run_views_field.display_indices", lambda frequencies: tuple(range(len(frequencies)))):
        cavity = solve_fem_with_field(inputs(MountedOnWall(layers=(SHEER, AirLayer(thickness_m=0.10)), wall=HARD), {"a": seat}),
                                      (flat("seat", seat.x), flat("cavity", 0.04)))
        bare = solve_fem_with_field(inputs(HARD, behind), (flat("seat", seat.x),))
        carved = solve_fem_with_field(inputs(MountedOnWall(layers=PERFORATED, wall=HARD), {"a": seat}),
                                      (flat("wall", 0.0), flat("face", 0.12 + INSET_M)))
        solid = solve_fem_with_field(inputs(MountedOnWall(layers=(blocking, AirLayer(thickness_m=0.10)), wall=HARD), front),
                                     (flat("front", 0.115), flat("behind", 0.095)))
    count = len(behind)
    inside, expected = cavity.energy_by_speaker["s"][:, count:], np.array([bare.energies["s", name] for name in behind]).T
    wall = carved.energy_by_speaker["s"]
    sheet, seats = solid.energy_by_speaker["s"], np.array([solid.energies["s", name] for name in front]).T
    return {"seat": float(np.abs(cavity.energy_by_speaker["s"][:, 0] / np.array(cavity.energies["s", "a"]) - 1.0).max()),
            "cavity": float(np.abs(np.sqrt(inside) - np.sqrt(expected)).max() / np.sqrt(expected).max()),
            "carved": float(np.abs(wall[:, :count] / wall[:, count:] - 1.0).max()),
            "solid_front": float(np.abs(sheet[:, :count] / seats - 1.0).max()),
            "solid_behind": float(np.sqrt(sheet[:, count:].max() / sheet[:, :count].max()))}


CASES: dict[str, Callable[[], object]] = {item.__name__: item for item in (
    air_equals_bare_wall, layered_wall_takes_no_room, full_wall_absorber_matches_exact, absorber_over_cavity_matches_exact,
    cavity_equals_longer_room, piston_equals_smaller_room, slanted_piston_equals_carved_room,
    points_inside_lining_are_refused, slice_key_tells_linings_apart, sheer_fabric_equals_bare_absorber,
    fabric_over_absorber_and_cavity_matches_exact, fabric_over_absorber_matches_exact, fabric_over_cavity_matches_exact,
    fabric_inside_and_behind_matches_exact, sheer_fabric_on_a_slanted_patch_equals_bare_absorber,
    cavity_step_moves_the_energy_the_same_way, piston_beside_absorber_equals_smaller_room, slanted_patch_equals_carved_room,
    meeting_pistons_equal_carved_room, floor_and_ceiling_zones_stay_inside_their_own_edges, scheme_points_near_linings,
    slice_key_carries_every_lining_number, fabrics_from_nothing_to_solid_match_exact,
    faint_fabric_among_other_fabrics_changes_nothing, fabric_patches_under_a_thicker_lining,
    porous_models_that_create_energy_are_refused, box_equals_zero_cut_plan, box_is_reciprocal, box_mesh_volumes,
    box_without_volume_is_untouched, box_scheme_refusals, box_edges_on_both_sides, box_slice_key_and_entries,
    box_field_planes_see_the_lining)} | {f"box_{item.__name__}": _on_box(item) for item in (
    air_equals_bare_wall, layered_wall_takes_no_room, full_wall_absorber_matches_exact, absorber_over_cavity_matches_exact,
    cavity_equals_longer_room, cavity_step_moves_the_energy_the_same_way, piston_equals_smaller_room,
    piston_beside_absorber_equals_smaller_room, fabric_over_absorber_and_cavity_matches_exact,
    fabric_inside_and_behind_matches_exact, fabrics_from_nothing_to_solid_match_exact, points_inside_lining_are_refused)}


# 逐點的上限（只看不低於整組最大值一成的點）：複壓相對差與音量差 dB。
POINTWISE_LIMIT, LEVEL_LIMIT_DB = 0.05, 0.5


def assert_pointwise(found: Mapping[str, object]) -> None:
    assert cast(float, found["pointwise"]) < POINTWISE_LIMIT, found
    assert cast(float, found["level_db"]) < LEVEL_LIMIT_DB, found


def measure(directory: Path, *names: str) -> dict[str, dict[str, object]]:
    """父行程用：開一支子行程量這幾題（子行程帶三格處理器釘選、只用處理器、雙精度）。"""
    env = dict(forward_cpu_pins(child_process_env(threads=1)))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(directory)
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    output = directory / "lining.json"
    process = subprocess.run([sys.executable, "-m", "tests.engine._plan_lining_probe", str(output), *names], cwd=directory, env=env,
                             capture_output=True, text=True, timeout=300)
    assert process.returncode == 0, process.stdout + process.stderr
    return cast(dict[str, dict[str, object]], json.loads(output.read_text(encoding="utf-8")))


def main(output: Path, names: Sequence[str]) -> None:
    configure_calculation_jax()
    found: dict[str, object] = {}
    for name in names or tuple(CASES):
        try:
            found[name] = CASES[name]()
        except (ValueError, RuntimeError, TypeError, AssertionError) as exc:
            found[name] = {"error": f"{type(exc).__name__}: {exc}"}
    output.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
