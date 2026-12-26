"""#2168 長方形房貼材體積的量測子行程：同一間零切角房、同一份參考答案，只把 ``_plan_lining_probe`` 的 :func:`solve` 換成
:func:`solve_box`，走長方形房報表、分片與結果頁自己的入口；改動前的主線跑這一支會得到不一樣的數，不是匯入失敗。

用法：``python -m tests.engine._box_lining_probe 輸出檔 題名…``，輸出格式跟 ``_plan_lining_probe`` 一樣。房間、材料都是考卷自己編的。
"""
from __future__ import annotations

import base64
import dataclasses
import functools
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.geometry.plan_walls import PlanFrame, PlanWalls
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import (
    AirLayer, BoardLayer, FabricLayer, MeasuredImpedance, MeasuredImpedancePoint,
    MountedOnWall, SurfaceMaterial,
)
from aosr.physics import fem_batch, three_lane_report as box_report, three_lane_report_batch, three_lane_report_plan as plan_report
from aosr.physics.plan_linings import plan_linings
from aosr.physics.report_io import ReportInput
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone, WholeWallZone, mesh_partitions
from aosr.physics.wall_surfaces import (
    WallSurfaceResponse, wall_normal_impedances, zoned_wall_normal_impedances,
)
from aosr.reporting.fem_slices import FemInputs
from aosr.reporting.run_views_field import FieldSolve
from aosr.reporting.scheme import Scheme
from tests.engine import _plan_lining_probe
from tests.engine._plan_lining_probe import (
    BOX, BOX_RECEIVERS, BOX_SOURCES, HARD, LAYERED_WALL, LIMITS, OMNI, PERFORATED, PET_A, Pressures, RHO, SHEER, SPEED,
    _Solved, _box, _compared, _materials, _model_layer, _porous, _relative, _strips, absorber_over_cavity_matches_exact,
    air_equals_bare_wall, cavity_equals_longer_room, cavity_step_moves_the_energy_the_same_way, domain_volumes,
    fabric_inside_and_behind_matches_exact, fabric_over_absorber_and_cavity_matches_exact,
    fabrics_from_nothing_to_solid_match_exact, full_wall_absorber_matches_exact, layered_wall_takes_no_room, lined_mesh,
    piston_beside_absorber_equals_smaller_room, piston_equals_smaller_room, points_inside_lining_are_refused, solve,
)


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
                    cast(Callable[..., object], three_lane_report_batch.solve_reports)(
                        sources=dict(sources), receivers=dict(receivers), batch_fem=False, scattering_by_wall=None, capability=None, **common)
            else:
                with patch.object(box_report, "solve_fem_energies_many", batch):
                    cast(Callable[..., object], box_report.solve_three_lane_reports)(
                        sources=dict(sources), receivers=dict(receivers), **common)
        except _Solved as done:
            return done.pressures
    raise AssertionError("報表那一路沒有叫有限元素求解器")


def _on_box(case: Callable[[], object]) -> Callable[[], object]:
    """同一題改走長方形房那一路；參考答案（解析解、延長或縮短的房間、訊息）不變。"""
    def run() -> object:
        with patch.object(_plan_lining_probe, "solve", solve_box):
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
                impedance_by_wall=None, materials_by_wall=_materials(HARD, floor=miki), low_frequency_axis=LowFrequencyAxis.SEARCH,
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


def _cut_room_field(inputs: FemInputs, axis: int, cut_m: float, points: NDArray[np.float64]) -> FieldSolve:
    """獨立答案：``axis`` 那一軸前面 ``cut_m`` 整段塞滿的房間，就是切短 ``cut_m``、切口換成硬牆的房間。沒有貼材，走長方形房原本
    那張網格、原本那支組裝；取樣點是 ``points`` 平移過去的同一組。"""
    from aosr.reporting.run_views_field import INSET_M, FieldPlane, solve_fem_with_field

    class Moved(FieldPlane):
        def points(self, room: Room) -> NDArray[np.float64]:
            high = np.array((room.Lx, room.Ly, room.Lz)) - INSET_M
            return np.asarray(np.clip(points - shift, INSET_M, high), dtype=np.float64)

    shift = np.eye(3)[axis] * cut_m
    sizes = np.array((inputs.room.Lx, inputs.room.Ly, inputs.room.Lz)) - shift
    face = Wall.from_name(("x0", "y0")[axis])
    smaller = dataclasses.replace(
        inputs, room=Room(*(float(size) for size in sizes)), wall_impedances={**inputs.wall_impedances, face: None},
        sources={name: Point(*(np.array(point.as_tuple()) - shift)) for name, point in inputs.sources.items()},
        receivers={name: Point(*(np.array(point.as_tuple()) - shift)) for name, point in inputs.receivers.items()})
    plane = Moved("moved", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), len(points), 1)
    return solve_fem_with_field(smaller, (plane,))


def _field_report(run: Callable[[], FieldSolve], bare: FemInputs, axis: int, cut_m: float, answer: FieldSolve | None) -> dict[str, object]:
    """整張聲壓場：``axis`` 那一軸 ``cut_m`` 以內兩側貼了挖掉的板。``answer`` 是那一段整段塞滿時的獨立答案；沒給就是還留著縫，
    那一段每一點都要有聲壓。剛好在切口上的取樣點貼著空氣，算有聲壓的那一邊。"""
    from aosr.reporting.run_views import FIELD_LEVELS, NEAR_SOURCE_M, _field

    try:
        solved = run()
    except ValueError as exc:
        return {"error": str(exc)}
    points = np.concatenate([plane.points(bare.room) for plane in solved.planes])
    sealed = points[:, axis] < cut_m - 1e-9 if answer is not None else np.zeros(len(points), dtype=bool)
    energy = np.array([solved.energy_by_speaker[name] for name in bare.sources])
    stored = _field(solved, bare.room, bare.sources)
    levels = np.array([np.concatenate([np.frombuffer(base64.b64decode(stored.speakers[name].planes[plane.name]), dtype=np.uint8).reshape(
        len(solved.frequencies_hz), -1) for plane in solved.planes], axis=1) for name in bare.sources])
    found: dict[str, object] = {
        "points": len(points), "sealed": int(sealed.sum()), "pairs": len(solved.energies),
        "all_finite": bool(np.isfinite(energy).all()) and bool(np.isfinite([row.max_db for row in stored.speakers.values()]).all()),
        "silent_exactly_where_sealed": bool(((energy == 0.0) == sealed).all()),
        "sealed_is_darkest": bool((levels[:, :, sealed] == FIELD_LEVELS).all())}
    if answer is not None:
        far = ~sealed & np.all([np.linalg.norm(points - np.array(point.as_tuple()), axis=1) > NEAR_SOURCE_M
                                for point in bare.sources.values()], axis=0)
        actual, exact = (np.sqrt(np.array([item.energy_by_speaker[name] for name in bare.sources])[:, :, far]) for item in (solved, answer))
        seats, exact_seats = (np.sqrt(np.array([item.energies[s, r] for s in bare.sources for r in bare.receivers])) for item in (solved, answer))
        found |= {"compared": int(far.sum()), "field": float(np.abs(actual - exact).max() / exact.max()),
                  "seats": float(np.abs(seats - exact_seats).max() / exact_seats.max())}
    return found


def box_scheme_field_with_sealed_panels() -> dict[str, object]:
    """整份方案走 ``solve_scheme_fem_with_field``：3×2×1.5 m，地板與天花（或只有地板）在 x 0～0.3 公尺貼圓孔板構造。``touching`` 兩塊
    各 0.75 公尺剛好相碰、``overlapping`` 各 0.8 公尺、``to_the_wall`` 一塊 1.5 公尺剛好頂到對面、``past_the_wall`` 一塊 1.6 公尺；
    ``gap`` 各 0.745 公尺留 1 公分縫。頻率軸換成一頻。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.physics.report_io import solver_inputs
    from aosr.reporting import _fem_slices_core as core, run_views_field
    from aosr.reporting.scheme import Scheme
    from aosr.reporting.validation import checked_scheme_inputs
    from tests.engine._directivity import DIRECTIVITY

    capabilities, real_axis, cut_m = load_capabilities(config_path("capabilities.toml")), low_frequency_axis_frequencies, 0.3

    def one(name: LowFrequencyAxis) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return (real_axis(name)[0][40],), real_axis(name)[1]

    def checked(panel: SurfaceMaterial, *walls: str) -> tuple[Scheme, dict[tuple[str, str], tuple[object, ReportInput]]]:
        document = cast(Scheme, _box_scheme("floor", panel)).model_dump(mode="json")
        length, width = document["scene"]["room_m"]["Lx"], document["scene"]["room_m"]["Ly"]
        for wall in walls:
            document["scene"]["surface_zones_by_wall"][wall] = [
                {"area": "rectangle", "id": name, "u_m": u, "v_m": [0.0, width], "material": material.model_dump(mode="json")}
                for name, u, material in (("a", [0.0, cut_m], panel), ("b", [cut_m, length], HARD))]
        scheme, documents = checked_scheme_inputs(Scheme.model_validate(document), capabilities=capabilities, directivity=DIRECTIVITY)
        return scheme, cast(dict[tuple[str, str], tuple[object, ReportInput]], documents)

    def panel(depth_m: float) -> MountedOnWall:
        return MountedOnWall(layers=(PERFORATED[0], PERFORATED[1], AirLayer(thickness_m=depth_m - 0.062)), wall=HARD)

    with patch.object(core, "low_frequency_axis_frequencies", one):
        scheme, documents = checked(HARD)
        solved = solver_inputs(next(iter(documents.values()))[1])
        bare = core.fem_inputs(scheme, solved, materials_by_wall=_materials(HARD))
        seat = Point(*scheme.receiver_set.primary.position_m)
        points = np.concatenate([plane.points(bare.room) for plane in run_views_field.field_planes(bare.room, tuple(bare.sources.values()), seat)])
        answer = _cut_room_field(bare, 0, cut_m, points)
        both = ("floor", "ceiling")
        return {name: _field_report(functools.partial(run_views_field.solve_scheme_fem_with_field, *checked(panel(depth_m), *walls)), bare, 0, cut_m,
                                    None if name == "gap" else answer)
                for name, depth_m, walls in (("touching", 0.75, both), ("overlapping", 0.80, both), ("to_the_wall", 1.5, both[:1]),
                                             ("past_the_wall", 1.6, both[:1]), ("gap", 0.745, both))}


def _bare_and_lined(outline: Room, materials: Mapping[Wall, SurfaceMaterial], strips: Mapping[str, tuple[RectangleZone, ...]],
                    axis: tuple[float, ...], source: Point, receiver: Point) -> tuple[FemInputs, FemInputs]:
    """同一間房的有限元素輸入兩份：六面原牆，與照 ``materials``（整面）、``strips``（分區）貼了材料的。"""
    bare = FemInputs(room=outline, wall_impedances=wall_normal_impedances(_materials(HARD), axis, density_kg_m3=RHO, sound_speed_m_s=SPEED),
                     density_kg_m3=RHO, sound_speed_m_s=SPEED, frequencies_hz=axis, sources={"s": source}, receivers={"a": receiver})
    room = dataclasses.replace(_box(outline.Lx, outline.Ly, outline.Lz), zones=tuple(strips.items()))
    linings = plan_linings(walls={wall.wall_name(): material for wall, material in materials.items() if wall.wall_name() not in strips},
                           zones=room.zone_map(), corner_materials={}, corner_zones={}, frequencies_hz=axis, density_kg_m3=RHO, sound_speed_m_s=SPEED)
    if not strips:
        rows = wall_normal_impedances(materials, axis, density_kg_m3=RHO, sound_speed_m_s=SPEED)
        return bare, dataclasses.replace(bare, wall_impedances=rows, linings=linings)
    zones = cast(dict[str, tuple[SurfaceZone, ...]], _box_zones(room, materials))
    impedances, zone_impedances = zoned_wall_normal_impedances(outline, zones, axis, density_kg_m3=RHO, sound_speed_m_s=SPEED)
    return bare, dataclasses.replace(bare, wall_impedances=impedances, zone_impedances=zone_impedances,
                                     partitions=mesh_partitions(outline, zones), linings=linings)


def box_narrow_room_field_with_sealed_panels() -> dict[str, object]:
    """方案收的房間每一軸至少 1 公尺，更窄的直接走結果頁聲壓場那一支：寬 1.3、高 1.0 公尺，x0、xL（或只有 x0）在 y 0～0.65 公尺貼
    12 公分圓孔板構造。名字是房間長度，單位公分；25 公分那間留 1 公分縫。"""
    from aosr.reporting.run_views_field import field_planes, solve_fem_with_field

    axis, width, height, cut_m = (60.0, 180.0), 1.3, 1.0, 0.65
    panel = MountedOnWall(layers=PERFORATED, wall=HARD)
    found: dict[str, object] = {}
    for length, walls in ((0.24, ("x0", "xL")), (0.22, ("x0", "xL")), (0.12, ("x0",)), (0.11, ("x0",)), (0.25, ("x0", "xL"))):
        outline = Room(length, width, height)
        bare, lined = _bare_and_lined(outline, _materials(HARD), {wall: _strips(cut_m, width, height, panel, HARD) for wall in walls}, axis,
                                      Point(length / 2.0, 1.1, 0.3), Point(length / 2.0, 0.85, 0.7))
        planes = field_planes(outline, tuple(bare.sources.values()), bare.receivers["a"])
        with patch("aosr.reporting.run_views_field.display_indices", lambda frequencies: tuple(range(len(frequencies)))):
            answer = None if length == 0.25 else _cut_room_field(bare, 1, cut_m, np.concatenate([plane.points(outline) for plane in planes]))
            found[f"{100.0 * length:.0f}"] = _field_report(functools.partial(solve_fem_with_field, lined, planes), bare, 1, cut_m, answer)
    return found


def box_field_points_outside_or_all_sealed() -> dict[str, object]:
    """3×2×1.5 m 的房，取樣點直接交給 ``solve_lined_box_energies_many``，回每一點每頻的聲壓是不是剛好 0，報錯就回訊息。``floor`` 整面地板
    貼 12 公分圓孔板；``past`` 只在 x 0～0.3 公尺貼一塊 1.6 公尺的，超過對面；``touching`` 地板與天花在那一段各 0.75 公尺相碰。
    ``plane`` 是整片落在相碰那一段的 2×2 取樣面，走結果頁那一支再存檔。"""
    from aosr.reporting.run_views import _field
    from aosr.reporting.run_views_field import INSET_M, FieldPlane, solve_fem_with_field

    outline, axis = Room(3.0, 2.0, 1.5), (60.0, 180.0)

    def lined(depth_m: float, *walls: str) -> FemInputs:
        panel = MountedOnWall(layers=(PERFORATED[0], PERFORATED[1], AirLayer(thickness_m=depth_m - 0.062)), wall=HARD)
        return _bare_and_lined(outline, _materials(HARD) if walls else _materials(HARD, floor=panel),
                               {wall: _strips(0.3, outline.Lx, outline.Ly, panel, HARD) for wall in walls}, axis,
                               Point(1.5, 1.2, 0.6), Point(1.9, 0.8, 0.9))[1]

    def tapped(inputs: FemInputs, *points: tuple[float, float, float]) -> object:
        rows: list[NDArray[np.complex128]] = []

        def solved(field: fem_batch.FieldTap | None) -> object:
            return fem_batch.solve_lined_box_energies_many(
                room=inputs.room, candidates={"case": (inputs.sources, inputs.receivers)}, wall_impedances=inputs.wall_impedances,
                frequencies_hz=axis, density_kg_m3=RHO, sound_speed_m_s=SPEED, partitions=inputs.partitions or None,
                zone_impedances=inputs.zone_impedances or None, linings=inputs.linings, field=field)

        try:
            energies = solved(fem_batch.FieldTap(np.array(points), frozenset((0, 1)), lambda _i, _s, row: rows.append(row), INSET_M))
        except ValueError as exc:
            return str(exc)
        assert bool(np.isfinite(rows).all()) and energies == solved(None)
        return (np.array(rows) == 0j).tolist()

    floor, past, touching = lined(0.12), lined(1.6, "floor"), lined(0.75, "floor", "ceiling")
    air, buried = (1.0, 1.0, 0.7), (0.1, 1.0, 0.4)
    found: dict[str, object] = {
        "floor, 1 cm past y0": tapped(floor, air, (1.0, -0.01, 0.04)), "floor, 1 cm past x0": tapped(floor, air, (-0.01, 1.0, 0.04)),
        "floor, 3 cm past y0": tapped(floor, air, (1.0, -0.03, 0.04)), "floor, inside": tapped(floor, air, (1.0, 0.01, 0.04), (1.0, 0.0, 0.04)),
        "past, above the ceiling": tapped(past, air, (0.1, 1.0, 1.55)), "past, inside": tapped(past, air, (0.1, 1.0, 1.45)),
        "touching, air sealed and outside": tapped(touching, air, buried, (0.1, -0.01, 0.4)),
        "touching, air and sealed": tapped(touching, air, buried, (0.1, 0.0, 0.4)), "touching, all sealed": tapped(touching, buried, (0.2, 1.0, 1.1))}
    plane = FieldPlane("inside", (0.05, 0.1, 0.1), (0.15, 0.0, 0.0), (0.0, 1.0, 0.0), 2, 2)
    try:
        with patch("aosr.reporting.run_views_field.display_indices", lambda frequencies: tuple(range(len(frequencies)))):
            solved = solve_fem_with_field(touching, (plane,))
        stored = _field(solved, outline, touching.sources).speakers["s"]
        found["plane"] = {"energy": solved.energy_by_speaker["s"].tolist(), "stored": list(base64.b64decode(stored.planes["inside"])),
                          "seat": min(solved.energies["s", "a"]) > 0.0}
    except ValueError as exc:
        found["plane"] = str(exc)
    return found


def box_critical_width_mirrors() -> dict[str, object]:
    """x0 牆上一條窄帶貼 12 公分圓孔板或 6 公分棉，窄帶與喇叭一起左右鏡像；寬剛好 0.2 毫米（兩倍焊接距離）的，差值相減只差捨入，
    落在界線哪一邊看它在牆上的位置。``middle`` 在 2 公尺寬的牆中間、``end`` 在 5 公尺寬的牆端；``wider`` 是 0.3 毫米的對照。
    ``ceiling`` 是天花上的同一種窄帶（另一支併線）、``v`` 是高度方向的窄帶。喇叭在窄帶裡，每格依序是原本與鏡像，``middle``
    再加零切角平面房那兩個；放行就寫下網格裡貼材的體積。``far`` 的喇叭在房間中間；``bare strip`` 反過來，窄帶是原牆、兩旁貼棉。
    ``beside a narrower one`` 的貼材 0.15 毫米寬、緊鄰一條 0.1 毫米的原牆窄帶：界線由小到大併，原本那一側剩下貼材、鏡像那一側剩下原牆。"""
    panel, cotton = (MountedOnWall(layers=layers, wall=HARD) for layers in (PERFORATED, (_porous(0.06),)))

    def cells(low: float, high: float, end: float, other: float, material: SurfaceMaterial, along: str) -> tuple[RectangleZone, ...]:
        beside = cotton if material == HARD else HARD
        below, above = (0.0 if high - low > 0.00018 or side != (low > end / 2.0) else 0.0001 for side in (False, True))
        cuts = [cut for cut in (("a", 0.0, low - below, beside), ("n", low - below, low, HARD), ("b", low, high, material),
                                ("m", high, high + above, HARD), ("c", high + above, end, beside)) if cut[1] < cut[2]]
        return tuple(RectangleZone.model_validate({"area": "rectangle", "id": name, along: (start, stop), "v_m" if along == "u_m" else "u_m": (0.0, other),
                                                   "material": item.model_dump(mode="json")}) for name, start, stop, item in cuts)

    def answers(size: tuple[float, float, float], wall: str, pair: Sequence[tuple[float, float]], end: float, other: float,
                material: SurfaceMaterial, speaker: Callable[[float], Point], along: str = "u_m",
                routes: Sequence[Callable[..., object]] = (solve_box,)) -> list[str]:
        texts = []
        for route in routes:
            for low, high in pair:
                room = dataclasses.replace(_box(*size), zones=((wall, cells(low, high, end, other, material, along)),))
                try:
                    mesh, _ = lined_mesh(functools.partial(route, room, _materials(HARD), (100.0,), {"main": speaker((low + high) / 2.0)},
                                                           {"main": Point(1.6, 0.7, 0.6)}))
                    texts.append(json.dumps(domain_volumes(mesh), sort_keys=True))
                except IndexError:  # 走到求解了，但沒切過貼材的網格
                    texts.append("放行，貼材不見了")
                except ValueError as exc:
                    texts.append(str(exc))
        return texts

    small, wide = (3.0, 2.0, 1.5), (3.0, 5.0, 1.5)
    middle, end = ((0.2005, 0.2007), (1.7993, 1.7995)), ((0.0, 0.0002), (4.9998, 5.0))
    return {
        "middle": answers(small, "x0", middle, 2.0, 1.5, panel, lambda y: Point(0.08, y, 0.6), routes=(solve_box, solve)),
        "middle far": answers(small, "x0", middle, 2.0, 1.5, panel, lambda _y: Point(1.5, 1.0, 0.6)),
        "bare strip": answers(small, "x0", middle, 2.0, 1.5, HARD, lambda _y: Point(1.5, 1.0, 0.6)),
        "beside a narrower one": answers(small, "x0", ((0.2005, 0.20065), (1.79935, 1.7995)), 2.0, 1.5, panel, lambda y: Point(0.08, y, 0.6)),
        "end perforated": answers(wide, "x0", end, 5.0, 1.5, panel, lambda y: Point(0.08, y, 0.6)),
        "end cotton": answers(wide, "x0", end, 5.0, 1.5, cotton, lambda y: Point(0.03, y, 0.6)),
        "ceiling": answers(small, "ceiling", ((0.2005, 0.2007), (2.7993, 2.7995)), 3.0, 2.0, panel, lambda x: Point(x, 1.0, 1.42)),
        "v": answers(small, "x0", ((0.2005, 0.2007), (1.2993, 1.2995)), 1.5, 2.0, panel, lambda z: Point(0.08, 1.0, z), "v_m"),
        "wider": answers(small, "x0", ((0.2005, 0.2008), (1.7992, 1.7995)), 2.0, 1.5, panel, lambda y: Point(0.08, y, 0.6))}


def box_narrow_end_strip_is_mirrored() -> dict[str, dict[str, float]]:
    """5 公尺寬的 x0 牆，端邊一條 0.3 毫米寬的圓孔板或棉（比兩倍焊接距離寬，照貼）：整間房左右鏡像，聲壓同一組。"""
    found, width, height = {}, 5.0, 1.5
    for name, layers in (("perforated", PERFORATED), ("cotton", (_porous(0.06),))):
        strip, answers = MountedOnWall(layers=layers, wall=HARD), []
        for cuts, side in (((("b", 0.0, 0.0003, strip), ("c", 0.0003, width, HARD)), 1.0),
                           ((("a", 0.0, width - 0.0003, HARD), ("b", width - 0.0003, width, strip)), -1.0)):
            room = dataclasses.replace(_box(3.0, width, height), zones=(("x0", tuple(
                RectangleZone(area="rectangle", id=zone, u_m=(low, high), v_m=(0.0, height), material=material) for zone, low, high, material in cuts)),))
            sources, receivers = ({key: Point(x, 2.5 + side * (y - 2.5), 0.6) for key, x, y in rows} for rows in (
                (("s", 1.1, 0.4),), (("a", 0.2, 0.05), ("b", 1.6, 0.9))))
            answers.append(solve_box(room, _materials(HARD), (60.0, 110.0), sources, receivers))
        found[name] = _compared(answers[0], answers[1])
    return found


CASES: dict[str, Callable[[], object]] = {item.__name__: item for item in (
    box_equals_zero_cut_plan, box_is_reciprocal, box_mesh_volumes,
    box_without_volume_is_untouched, box_scheme_refusals, box_edges_on_both_sides, box_slice_key_and_entries,
    box_field_planes_see_the_lining, box_scheme_field_with_sealed_panels, box_narrow_room_field_with_sealed_panels,
    box_field_points_outside_or_all_sealed, box_critical_width_mirrors, box_narrow_end_strip_is_mirrored)} | {f"box_{item.__name__}": _on_box(item) for item in (
    air_equals_bare_wall, layered_wall_takes_no_room, full_wall_absorber_matches_exact, absorber_over_cavity_matches_exact,
    cavity_equals_longer_room, cavity_step_moves_the_energy_the_same_way, piston_equals_smaller_room,
    piston_beside_absorber_equals_smaller_room, fabric_over_absorber_and_cavity_matches_exact,
    fabric_inside_and_behind_matches_exact, fabrics_from_nothing_to_solid_match_exact, points_inside_lining_are_refused)}


def measure(directory: Path, *names: str) -> dict[str, dict[str, object]]:
    """父行程用：開一支子行程量這幾題。"""
    return _plan_lining_probe.measure(directory, *names, probe="_box_lining_probe")


if __name__ == "__main__":
    _plan_lining_probe.main(Path(sys.argv[1]), sys.argv[2:], CASES)
