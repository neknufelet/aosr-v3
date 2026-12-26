"""#2168 長方形房貼材體積的量測子行程：同一間零切角房、同一份參考答案，只把 ``_plan_lining_probe`` 的 :func:`solve` 換成
:func:`solve_box`，走長方形房報表、分片與結果頁自己的入口；改動前的主線跑這一支會得到不一樣的數，不是匯入失敗。

用法：``python -m tests.engine._box_lining_probe 輸出檔 題名…``，輸出格式跟 ``_plan_lining_probe`` 一樣。房間、材料都是考卷自己編的。
"""
from __future__ import annotations

import dataclasses
import functools
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np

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
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone, WholeWallZone, mesh_partitions
from aosr.physics.wall_surfaces import (
    WallSurfaceResponse, wall_normal_impedances, zoned_wall_normal_impedances,
)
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


CASES: dict[str, Callable[[], object]] = {item.__name__: item for item in (
    box_equals_zero_cut_plan, box_is_reciprocal, box_mesh_volumes,
    box_without_volume_is_untouched, box_scheme_refusals, box_edges_on_both_sides, box_slice_key_and_entries,
    box_field_planes_see_the_lining)} | {f"box_{item.__name__}": _on_box(item) for item in (
    air_equals_bare_wall, layered_wall_takes_no_room, full_wall_absorber_matches_exact, absorber_over_cavity_matches_exact,
    cavity_equals_longer_room, cavity_step_moves_the_energy_the_same_way, piston_equals_smaller_room,
    piston_beside_absorber_equals_smaller_room, fabric_over_absorber_and_cavity_matches_exact,
    fabric_inside_and_behind_matches_exact, fabrics_from_nothing_to_solid_match_exact, points_inside_lining_are_refused)}


def measure(directory: Path, *names: str) -> dict[str, dict[str, object]]:
    """父行程用：開一支子行程量這幾題。"""
    return _plan_lining_probe.measure(directory, *names, probe="_box_lining_probe")


if __name__ == "__main__":
    _plan_lining_probe.main(Path(sys.argv[1]), sys.argv[2:], CASES)
