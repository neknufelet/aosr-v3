"""#2167 貼材體積的量測子行程（構造求值要雙精度，由父行程注入環境）：逐題算出數字，考卷只比數字。

用法：``python -m tests.engine._plan_lining_probe 輸出檔 題名…``，輸出檔是 ``{題名: 量到的數或 {"error": 訊息}}``；不給題名就全跑。

每一題都走新舊程式都有的入口（報表那一路 :func:`solve_plan_reports`、分片那一路 :func:`fem_slices.solve_slice`），
在求解器交回聲壓的那一刻攔下來；所以改動前的主線跑這一支會得到不一樣的數，不是匯入失敗。房間、材料都是考卷自己編的。
"""
from __future__ import annotations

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
from aosr.geometry.room_shell_mesh import generate_room_shell_mesh
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, ConstantImpedance, MountedOnWall, PerforatedLayer, PorousLayer, SurfaceMaterial,
)
from aosr.physics import fem_batch, three_lane_report_plan as plan_report
from aosr.physics.fem_shell import assemble_shell_operators, solve_shell_responses
from aosr.physics.report_plan import CornerName, PlanCornerMaterial
from aosr.physics.report_source import SourceModelKind, SourceModelSpec
from aosr.physics.wall_surfaces import wall_normal_impedances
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


def layered_box(size: tuple[float, float, float], stack: Sequence[tuple[float | None, float]], wall_z: float,
                frequencies_hz: Sequence[float], source: Point, receiver: Point) -> Pressures:
    """x=0 那一面整面貼 ``stack``（由牆往房間；流阻是 None 的是空腔）、其餘剛硬的長方盒，點音源的精確解。

    沿牆兩軸是剛硬盒的餘弦模態；每一個模態自己有切向波數 kt，貼材的導納照 kt 一層一層傳遞，垂直與掠射都在裡面。
    """
    length, width, height = size
    depth = sum(thickness for _, thickness in stack)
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
                for sigma, thickness in stack:
                    kc, zc = (complex(k0), complex(RHO * SPEED)) if sigma is None else _komatsu(sigma, frequency)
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


def _against_exact(layers: tuple[PorousLayer | AirLayer, ...], axis: Sequence[float]) -> dict[str, object]:
    stack = [(layer.flow_resistivity_pa_s_m2 if isinstance(layer, PorousLayer) else None, layer.thickness_m)
             for layer in reversed(layers)]
    lined = MountedOnWall(layers=layers, wall=HARD)
    actual = solve(_box(*ANALYTIC_BOX), _materials(RIGID, x0=lined), axis, {"s": ANALYTIC_SOURCE},
                   {"r": ANALYTIC_RECEIVER})[0]
    exact = layered_box(ANALYTIC_BOX, stack, HARD.impedance_pa_s_m, axis, ANALYTIC_SOURCE, ANALYTIC_RECEIVER)
    return {"relative": _relative(actual, exact), "peaks": _peaks(axis, actual), "exact_peaks": _peaks(axis, exact)}


# 沿 x 的第一個模態約 90 Hz（垂直打貼材）；沿 y 約 114 Hz、沿 z 約 156 Hz（掠過貼材）。
ANALYTIC_AXIS = tuple(np.arange(75.0, 186.0, 5.0))


def full_wall_absorber_matches_exact() -> dict[str, object]:
    return _against_exact((_porous(0.10),), ANALYTIC_AXIS)


def absorber_over_cavity_matches_exact() -> dict[str, object]:
    return _against_exact((_porous(0.05), AirLayer(thickness_m=0.10)), ANALYTIC_AXIS)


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
    return {"relative": _relative(full, shrunk)}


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
    return {"relative": _relative(full, np.asarray(carved).T)}


# ---- ⑥ 喇叭與座位落在貼材裡、分片鑰匙 ------------------------------------------------------------------------------


def points_inside_lining_are_refused() -> dict[str, str]:
    """前牆貼 20 公分棉：座位、喇叭各放一次在棉裡（x 0.15），另放一次在棉外 1 公分。回每一次的錯誤訊息，沒擋是空字串。"""
    room, lined = _box(*BOX), MountedOnWall(layers=(_porous(0.20),), wall=HARD)
    middle = Point(1.3, 0.4, 0.3)

    def refusal(source: Point, receiver: Point) -> str:
        try:
            solve(room, _materials(HARD, x0=lined), (45.0,), {"main": source}, {"seat": receiver})
        except ValueError as exc:
            return str(exc)
        return ""

    inside, outside = Point(0.15, 0.9, 0.7), Point(0.21, 0.9, 0.7)
    return {"seat": refusal(middle, inside), "speaker": refusal(inside, middle), "outside": refusal(middle, outside)}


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


CASES: dict[str, Callable[[], object]] = {item.__name__: item for item in (
    air_equals_bare_wall, layered_wall_takes_no_room, full_wall_absorber_matches_exact, absorber_over_cavity_matches_exact,
    cavity_equals_longer_room, piston_equals_smaller_room, slanted_piston_equals_carved_room,
    points_inside_lining_are_refused, slice_key_tells_linings_apart)}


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
        except (ValueError, RuntimeError, TypeError) as exc:
            found[name] = {"error": f"{type(exc).__name__}: {exc}"}
    output.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
