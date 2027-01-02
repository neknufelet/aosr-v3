"""非長方形房間的家具與天雲（票 #1403 第四刀 b）：跟長方體那一路同一套家具算法，只把牆面路徑換成房間殼的。

有限元素一律注入同一份能量（家具不進有限元素）。最重的一題拿「沒推沒切的平面加家具（含一個斜的天雲）」跟長方體加家具
逐項比：直達、反射、干涉、路徑表（含家具列與被擋的牆面序列）都要對得上；晚期因為分格不同只守量級。
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace

import numpy as np
import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.shoebox import Point, Wall
from aosr.physics import report_io
from aosr.physics.furniture_scene import furniture_adjusted_absorption, furniture_lane_inputs
from aosr.physics.plan_furniture import blocked_rows, furniture_adjusted_layers
from aosr.physics.plan_report_paths import plan_path_table
from aosr.geometry.report_furniture import AbsoluteFurniture
from aosr.physics.report_path_table import PathTableData, build_path_table
from aosr.geometry.report_source import SourceModelKind
from aosr.physics.shell_paths import shell_path_table
from aosr.physics.reflection_window import build_reflection_window
from aosr.physics.report_path_output import PathRow
from aosr.geometry.report_plan import RoomPlan
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces, report_wall_name
from aosr.reporting.result import SchemeResult
from aosr.scoring.scheme import Scheme
from aosr.reporting.validation import SchemeValidationError, checked_scheme_inputs
from aosr.scoring.contract import EvaluationState, QualityCategory, ReflectionsAndEchoPayload
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _relative, _run, _with_plan

# 主位後面一張沙發（主位面向 x0，沙發中心在 (5.3, 2.05)）（擋掉貼地、貼後牆的幾條低路徑），聽音區上方一片前後傾的天雲（擋掉幾條天花路徑、自己反射）。
SOFA = {"furniture_id": "sofa", "kind": "sofa", "material": "fabric", "width_m": 1.6, "depth_m": 0.6, "height_m": 0.8,
        "placement": {"forward_m": -0.95, "left_m": 0.0, "bottom_height_m": 0.0, "yaw_deg": 0}}
CLOUD = {"furniture_id": "cloud", "kind": "ceiling_cloud", "material": "wood", "width_m": 1.6, "depth_m": 2.4,
         "height_m": 0.05, "placement": {"bottom_center_m": [2.4, 2.0, 2.5], "yaw_deg": 90, "tilt_deg": 5.0}}


def _furnished(item: Scheme, *furniture: dict[str, object]) -> Scheme:
    document = item.model_dump(mode="json")
    document["furniture"] = list(furniture)
    return Scheme.model_validate(document)


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


@pytest.fixture(scope="module")
def box_and_flat(capabilities: CapabilityTable) -> Iterator[tuple[SchemeResult, SchemeResult]]:
    """長方體加家具、沒推沒切的平面加同一組家具（六面阻抗、散射都不同的控制方案）。"""
    base = _furnished(_scheme("wall-1"), SOFA, CLOUD)
    yield _run(base, capabilities), _run(_with_plan(base, _plan()), capabilities)


def test_flat_plan_with_furniture_matches_the_box_lane(box_and_flat: tuple[SchemeResult, SchemeResult]) -> None:
    """直達、反射、干涉逐帶相對差 1e-10 以內；晚期與 T20 是分格不同，只准差在 2% 以內。"""
    box, flat = box_and_flat
    for pair_box, pair_flat in zip(box.pairs, flat.pairs, strict=True):
        for a, b in zip(pair_box.report.bands, pair_flat.report.bands, strict=True):
            for name in ("direct_energy", "reflected_energy", "interference_energy"):
                assert _relative(getattr(a, name), getattr(b, name)) < 1e-10, name
            assert _relative(a.late_energy, b.late_energy) < 0.02
            assert a.t20_s is not None and b.t20_s is not None
            assert _relative(a.t20_s, b.t20_s) < 0.02
        # 頻帶表的直達、反射、干涉取自密軸；細軸逐點表另比一次，兩條軸的家具聲壓都要對得上。
        points_box, points_flat = pair_box.report.points, pair_flat.report.points
        assert points_box is not None and points_flat is not None and len(points_box) == len(points_flat)
        for point_box, point_flat in zip(points_box, points_flat, strict=True):
            assert point_box.frequency_hz == point_flat.frequency_hz
            for name in ("direct_energy", "reflected_energy", "interference_energy"):
                assert _relative(getattr(point_box, name), getattr(point_flat, name)) < 1e-10, (
                    name, point_box.frequency_hz)
        assert pair_box.report.top.eyring_t60_by_band_s.keys() == pair_flat.report.top.eyring_t60_by_band_s.keys()
        for band, value in pair_box.report.top.eyring_t60_by_band_s.items():
            assert _relative(value, pair_flat.report.top.eyring_t60_by_band_s[band]) < 1e-12


def test_flat_plan_with_furniture_path_table_matches(box_and_flat: tuple[SchemeResult, SchemeResult]) -> None:
    """路徑表每一列（含家具列）一樣、被擋的牆面序列一樣、表頭的家具資料一樣；真的有被擋的列與家具列。"""
    box, flat = box_and_flat
    for pair_box, pair_flat in zip(box.pairs, flat.pairs, strict=True):
        table_box, table_flat = pair_box.report.path_table, pair_flat.report.path_table
        assert table_box is not None and table_flat is not None
        assert table_flat.furniture_ids == table_box.furniture_ids == ("cloud", "sofa")
        assert table_flat.furniture_model == table_box.furniture_model
        assert table_flat.furniture_materials == table_box.furniture_materials
        assert table_box.blocked_wall_paths and table_flat.blocked_wall_paths is not None
        assert sorted(table_box.blocked_wall_paths) == sorted(table_flat.blocked_wall_paths)

        def key(row: object) -> tuple[object, ...]:
            return (getattr(row, "order"), getattr(row, "wall_sequence"), getattr(row, "furniture_id"),
                    getattr(row, "furniture_face"))

        # 兩張表各自排好（同鍵的重複列照數值排）再一對一比：多一列、少一列、重複列裡哪一列數值錯都會紅。
        def ordered(rows: Sequence[PathRow]) -> list[PathRow]:
            return sorted(rows, key=lambda row: (repr(key(row)), row.distance_m, row.relative_direct_energy))

        assert Counter(map(key, table_box.rows)) == Counter(map(key, table_flat.rows))
        assert "cloud" in {row.furniture_id for row in table_flat.rows}
        for row, other in zip(ordered(table_box.rows), ordered(table_flat.rows), strict=True):
            assert key(row) == key(other)
            assert math.isclose(row.distance_m, other.distance_m, rel_tol=1e-12)
            assert np.allclose(row.direction_vector, other.direction_vector, rtol=0.0, atol=1e-12)
            assert np.allclose(row.relative_direct_energy, other.relative_direct_energy, rtol=1e-10, atol=0.0)
        # 家具列接在最後（同長方體）。
        orders = [row.furniture_id is not None for row in table_flat.rows]
        assert orders == sorted(orders)


def test_late_epsilon_matches_the_box() -> None:
    """晚期一族：同一個 ε 乘各面剩下的反射率；零切角平面的各圖層面積跟長方體六面一樣，結果逐面一樣。"""
    item = _scheme("wall-1")
    room = PlanRoom.of(_plan(), item.scene.room_m)
    frequencies = (125.0, 500.0, 2000.0)
    by_wall = {wall: (0.05 + 0.01 * index, 0.1 + 0.02 * index, 0.2 + 0.03 * index)
               for index, wall in enumerate(Wall.all())}
    area = (1.2, 2.5, 3.1)
    box = furniture_adjusted_absorption(item.scene.room_m, frequencies, by_wall, area)
    by_layer = {layer: by_wall[Wall.from_name(room.frame.box_wall(layer))] for layer in room.layer_areas_m2()}
    layers = furniture_adjusted_layers(room.layer_areas_m2(), frequencies, by_layer, area)
    assert layers.keys() == by_layer.keys()
    for layer, row in layers.items():
        assert np.allclose(row, box[Wall.from_name(room.frame.box_wall(layer))], rtol=1e-12, atol=0.0), layer
    with pytest.raises(ValueError, match="家具吸音量無法分配"):
        furniture_adjusted_layers(room.layer_areas_m2(), frequencies, by_layer, (1e6, 1e6, 1e6))


def test_cut_room_with_furniture_runs_and_decays_faster(capabilities: CapabilityTable) -> None:
    """後兩角各切 0.8 m 加家具：整套跑得完，反射那一類算得出來（有家具，覆蓋寫 approximate），每一組每一帶 T20 都比沒家具短。"""
    base = _with_plan(_scheme("wall-1"), _plan(back_left=BACK_CUT, back_right=BACK_CUT))
    plain, furnished = _run(base, capabilities), _run(_furnished(base, SOFA, CLOUD), capabilities)
    assert [(item.category, item.state) for item in plain.candidate.evaluations] == [
        (item.category, item.state) for item in furnished.candidate.evaluations]
    reflections = next(item for item in furnished.candidate.evaluations
                       if item.category is QualityCategory.REFLECTIONS_AND_ECHO)
    assert reflections.state is EvaluationState.MEASURED
    assert isinstance(reflections.payload, ReflectionsAndEchoPayload)
    assert {channel.coverage for channel in reflections.payload.channels} == {"approximate"}
    for pair_plain, pair_furnished in zip(plain.pairs, furnished.pairs, strict=True):
        table, empty = pair_furnished.report.path_table, pair_plain.report.path_table
        assert table is not None and empty is not None and table.furniture_ids == ("cloud", "sofa")
        assert {"back_left", "back_right"} & {wall for row in table.rows for wall in row.wall_sequence}
        # 牆面列跟空房那張表一條不多一條不少（#702 不刪列），只會變弱；中心線被擋的那幾條真的弱了，也真的有天雲列。
        blocked = Counter(table.blocked_wall_paths or ())
        walls = Counter((row.order, row.wall_sequence) for row in table.rows if row.furniture_id is None)
        assert blocked and walls == Counter((row.order, row.wall_sequence) for row in empty.rows)
        assert {(len(sequence), sequence) for sequence in blocked} <= walls.keys()

        def by_distance(rows: Sequence[PathRow]) -> list[PathRow]:
            return sorted((row for row in rows if row.furniture_id is None),
                          key=lambda row: (row.order, row.wall_sequence, row.distance_m))

        weaker: Counter[tuple[str, ...]] = Counter()
        for row, plain_row in zip(by_distance(table.rows), by_distance(empty.rows), strict=True):
            assert (row.wall_sequence, row.distance_m) == (plain_row.wall_sequence, plain_row.distance_m)
            ratio = np.asarray(row.relative_direct_energy) / np.asarray(plain_row.relative_direct_energy)
            assert np.all(ratio <= 1.0)
            high = ratio[np.asarray(table.frequencies_hz) > 2000.0]
            weaker[row.wall_sequence] += int(float(np.mean(high)) < 0.7)
        assert all(weaker[sequence] >= count for sequence, count in blocked.items())
        assert "cloud" in {row.furniture_id for row in table.rows}
        for a, b in zip(pair_plain.report.bands, pair_furnished.report.bands, strict=True):
            assert a.t20_s is not None and b.t20_s is not None and b.t20_s < a.t20_s


def test_furniture_in_a_cut_corner_is_refused(capabilities: CapabilityTable) -> None:
    """家具的角伸進切掉的角：外框裡收得下，平面裡收不下，門口擋。"""
    corner = {"furniture_id": "stool", "kind": "sofa", "material": "fabric", "width_m": 0.4, "depth_m": 0.4,
              "height_m": 0.5, "placement": {"forward_m": -1.6, "left_m": -1.6, "bottom_height_m": 0.0, "yaw_deg": 0}}
    base = _furnished(_scheme("wall-1"), corner)
    checked_scheme_inputs(base, capabilities=capabilities, directivity=DIRECTIVITY)
    checked_scheme_inputs(_with_plan(base, _plan()), capabilities=capabilities, directivity=DIRECTIVITY)
    cut = _with_plan(base, _plan(back_left=BACK_CUT, back_right=BACK_CUT))
    with pytest.raises(SchemeValidationError, match="超出平面"):
        checked_scheme_inputs(cut, capabilities=capabilities, directivity=DIRECTIVITY)


def _inputs(*furniture: dict[str, object], plan: RoomPlan | None) -> report_io.ReportInput:
    """喇叭 left 對主位的報表輸入（家具照方案換成絕對位置）。"""
    item = _furnished(_scheme("wall-1"), *furniture) if furniture else _scheme("wall-1")
    _, documents = checked_scheme_inputs(item if plan is None else _with_plan(item, plan),
                                         capabilities=load_capabilities(config_path("capabilities.toml")),
                                         directivity=DIRECTIVITY)
    return documents[("left", "main")][1]


def test_blocked_direct_path_is_refused(capabilities: CapabilityTable) -> None:
    """直達被家具擋住：方案門口照實擋；直接叫房間殼的路徑表也照實拒收，說出是哪一件。"""
    wall = {"furniture_id": "screen", "kind": "sofa", "material": "fabric", "width_m": 1.0, "depth_m": 0.3,
            "height_m": 2.0, "placement": {"forward_m": 1.4, "left_m": 0.3, "bottom_height_m": 0.0, "yaw_deg": 0}}
    item = _with_plan(_furnished(_scheme("wall-1"), wall), _plan(back_left=BACK_CUT, back_right=BACK_CUT))
    with pytest.raises(SchemeValidationError, match="直達路徑被家具 screen 擋住"):
        checked_scheme_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
    inputs = _inputs(plan=_plan(back_left=BACK_CUT, back_right=BACK_CUT))
    solved = report_io.solver_inputs(inputs)
    absolute = _inputs(SOFA, plan=None).furniture
    assert absolute is not None
    blocking = (absolute[0].model_copy(update={"furniture_id": "screen", "width_m": 1.0, "depth_m": 0.3,
                                                "height_m": 2.0, "bottom_center_m": (2.95, 1.75, 0.0), "yaw_deg": 90.0}),)
    room = solved.room
    lane = furniture_lane_inputs(blocking, (room.Lx, room.Ly, room.Lz), (125.0,), solved.density_kg_m3 * solved.sound_speed_m_s,
                                 contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    assert inputs.plan is not None
    with pytest.raises(ValueError, match="被家具擋住.*screen"):
        plan_path_table(plan=inputs.plan, room_m=room, source=solved.source, receiver=solved.receiver,
                        sound_speed_m_s=solved.sound_speed_m_s, density_kg_m3=solved.density_kg_m3,
                        materials_by_wall=solved.materials_by_wall, frequencies_hz=(125.0,),
                        scattering_coefficient=(0.1,), reflection_order_k=2, source_model=solved.source_model,
                        furniture=lane)


def test_window_with_furniture_is_approximate_like_the_box() -> None:
    """時間窗：有家具時 coverage 是 approximate、furniture_ids 對得上；零切角平面跟長方體補到同一階、補算列逐列一樣
    （被家具擋的那幾列兩邊都在、一樣弱）。"""
    contact_rel = furniture_contact_rel(default_precision_contracts_path())
    frequencies, scattering = (125.0, 1000.0), (0.1, 0.2)
    windows = []
    for plan in (None, _plan()):
        inputs = _inputs(SOFA, CLOUD, plan=plan)
        windows.append(build_reflection_window(inputs, frequencies_hz=frequencies, scattering_coefficient=scattering,
                                               window_s=0.02, contact_rel=contact_rel,
                                               materials_by_wall=report_io.solver_inputs(inputs).materials_by_wall))
    box, flat = windows
    assert flat.coverage == box.coverage == "approximate"
    assert flat.furniture_ids == box.furniture_ids and set(flat.furniture_ids or ()) == {"sofa", "cloud"}
    assert flat.computed_order_k == box.computed_order_k
    # 窗外證明：長方體那一路是第 K′+1 階最早那一條，平面那一路是鏡像距離下界（不會更晚），兩邊都在窗外。
    assert box.next_uncomputed_earliest_relative_s is not None and flat.next_uncomputed_earliest_relative_s is not None
    assert 0.02 < flat.next_uncomputed_earliest_relative_s <= box.next_uncomputed_earliest_relative_s + 1e-12
    assert sorted((row.order, row.wall_sequence) for row in box.rows) == sorted(
        (row.order, row.wall_sequence) for row in flat.rows)
    by_key = {(row.order, row.wall_sequence): row for row in flat.rows}
    for row in box.rows:
        other = by_key[(row.order, row.wall_sequence)]
        assert np.allclose(row.relative_direct_energy, other.relative_direct_energy, rtol=1e-10, atol=0.0)


def _two_tables(inputs: report_io.ReportInput, plan: RoomPlan, furniture: tuple[AbsoluteFurniture, ...], *,
                source: Point, receiver: Point, order: int) -> tuple[PathTableData, PathTableData]:
    """同一份輸入、同一組絕對家具：（長方體那一路的路徑表, 房間殼那一路的路徑表）。"""
    solved = report_io.solver_inputs(inputs)
    room, frequencies = solved.room, (125.0, 1000.0, 4000.0)
    rho_c = solved.density_kg_m3 * solved.sound_speed_m_s
    lane = furniture_lane_inputs(furniture, (room.Lx, room.Ly, room.Lz), frequencies, rho_c,
                                 contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    scattering = (0.1, 0.2, 0.3)
    box = build_path_table(room=room, source=source, receiver=receiver, sound_speed_m_s=solved.sound_speed_m_s,
                           rho_c_pa_s_per_m=rho_c, density_kg_m3=solved.density_kg_m3,
                           materials_by_wall=solved.materials_by_wall, frequencies_hz=frequencies,
                           scattering_coefficient=scattering, reflection_order_k=order,
                           source_model=solved.source_model, furniture=lane)
    flat = plan_path_table(plan=plan, room_m=room, source=source, receiver=receiver,
                           sound_speed_m_s=solved.sound_speed_m_s, density_kg_m3=solved.density_kg_m3,
                           materials_by_wall=solved.materials_by_wall, frequencies_hz=frequencies,
                           scattering_coefficient=scattering, reflection_order_k=order,
                           source_model=solved.source_model, furniture=lane)
    return box, flat


def test_corner_hit_blocked_sequence_names_walls_like_the_box() -> None:
    """反射點剛好在牆角（同一點連撞兩面）而且被家具擋住：被擋的牆面序列跟長方體一樣照牆的固定排列（審查反例）。"""
    inputs = _inputs(plan=None)
    stool = _inputs(SOFA, plan=None).furniture
    assert stool is not None
    item = (stool[0].model_copy(update={"furniture_id": "stool", "width_m": 0.4, "depth_m": 0.4, "height_m": 1.5,
                                        "bottom_center_m": (0.5, 0.5, 0.0), "yaw_deg": 0.0}),)
    box, flat = _two_tables(inputs, _plan(), item, source=Point(1.0, 1.0, 1.0), receiver=Point(3.0, 3.0, 1.0), order=2)
    assert box.blocked_wall_paths == (("x0", "y0"),)
    assert flat.blocked_wall_paths == box.blocked_wall_paths
    assert Counter((row.order, row.wall_sequence) for row in box.rows) == Counter(
        (row.order, row.wall_sequence) for row in flat.rows)


def test_near_corner_hits_keep_the_mirror_order() -> None:
    """靠近牆角但不是同一點的兩次反射照鏡射先後列（長方體也是）；斜牆一樣（複查反例）。"""
    inputs = _inputs(plan=None)
    box, flat = _two_tables(inputs, _plan(), (), source=Point(1.0, 1.0, 1.0), receiver=Point(3.000001, 3.0, 1.0),
                            order=2)
    sequences = Counter((row.order, row.wall_sequence) for row in box.rows)
    assert sequences[(2, ("y0", "x0"))] == 1 and sequences == Counter((row.order, row.wall_sequence) for row in flat.rows)
    cut = _plan(front_left={"along_end_m": 1.0, "along_side_m": 1.0})
    solved = report_io.solver_inputs(inputs)
    source, receiver = (1.0, 1.0, 1.0), (1.5, 1.5, 2.000001)
    table = shell_path_table(plan_faces(PlanRoom.of(cut, solved.room)), source, receiver, max_order=2,
                             tol_m=SHELL_GEOMETRY_TOL_M)
    mirror = Counter((int(table.order[index]), tuple(report_wall_name(PlanRoom.of(cut, solved.room), table.layers[int(layer)])
                                                     for layer in table.bounce_layer[index, :int(table.order[index])][::-1]))
                     for index in range(table.path_count))
    _, flat_cut = _two_tables(inputs, cut, (), source=Point(*source), receiver=Point(*receiver), order=2)
    assert mirror[(2, ("front_left", "floor"))] >= 1
    assert Counter((row.order, row.wall_sequence) for row in flat_cut.rows) == mirror


def test_furniture_rows_use_the_directional_direct_energy(capabilities: CapabilityTable) -> None:
    """喇叭有指向性時，家具列的分母是乘過指向性的直達能量：兩路的天雲列逐頻一樣（全向的對照分不出來，審查反例）。"""
    item = _furnished(_scheme("wall-1"), SOFA, CLOUD).model_copy(update={"source_model": "product_default"})
    pairs = []
    for plan in (None, _plan()):
        _, documents = checked_scheme_inputs(item if plan is None else _with_plan(item, plan),
                                             capabilities=capabilities, directivity=DIRECTIVITY)
        pairs.append(documents[("left", "front")][1])
    solved = report_io.solver_inputs(pairs[0])
    assert solved.source_model.kind is not SourceModelKind.OMNIDIRECTIONAL and pairs[0].furniture is not None
    box, flat = _two_tables(pairs[0], _plan(), pairs[0].furniture, source=solved.source, receiver=solved.receiver,
                            order=2)
    rows_box = [row for row in box.rows if row.furniture_id is not None]
    rows_flat = [row for row in flat.rows if row.furniture_id is not None]
    assert rows_box and len(rows_box) == len(rows_flat)
    for a, b in zip(rows_box, rows_flat, strict=True):
        assert (a.furniture_id, a.furniture_face) == (b.furniture_id, b.furniture_face)
        assert np.allclose(a.relative_direct_energy, b.relative_direct_energy, rtol=1e-10, atol=0.0)
        assert a.departure_off_axis_deg is not None and b.departure_off_axis_deg == a.departure_off_axis_deg


def test_blocked_rows_refuses_repeated_furniture_ids() -> None:
    """同一批家具代號重複照擋（同長方體那一路的 occluded_room_paths）。"""
    inputs = _inputs(plan=None)
    solved = report_io.solver_inputs(inputs)
    absolute = _inputs(SOFA, plan=None).furniture
    assert absolute is not None
    room = solved.room
    lane = furniture_lane_inputs(absolute, (room.Lx, room.Ly, room.Lz), (125.0,), 1.2 * 343.0,
                                 contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    assert lane is not None
    doubled = replace(lane, furniture=lane.furniture * 2)
    table = shell_path_table(plan_faces(PlanRoom.of(_plan(), room)), solved.source.as_tuple(),
                             solved.receiver.as_tuple(), max_order=1, tol_m=SHELL_GEOMETRY_TOL_M)
    with pytest.raises(ValueError, match="家具 id 不准重複"):
        blocked_rows(table, doubled)
