"""非長方形房間的家具與天雲（票 #1403 第四刀 b）：跟長方體那一路同一套家具算法，只把牆面路徑換成房間殼的。

有限元素一律注入同一份能量（家具不進有限元素）。最重的一題拿「沒推沒切的平面加家具（含一個斜的天雲）」跟長方體加家具
逐項比：直達、反射、干涉、路徑表（含家具列與被擋的牆面序列）都要對得上；晚期因為分格不同只守量級。
"""
from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.shoebox import Wall
from aosr.physics import report_io
from aosr.physics.furniture_scene import furniture_adjusted_absorption, furniture_lane_inputs
from aosr.physics.plan_furniture import furniture_adjusted_layers
from aosr.physics.plan_report_paths import plan_path_table
from aosr.physics.reflection_window import build_reflection_window
from aosr.physics.report_plan import RoomPlan
from aosr.physics.three_lane_report_plan import PlanRoom
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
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

        rows_box = {key(row): row for row in table_box.rows}
        rows_flat = {key(row): row for row in table_flat.rows}
        assert set(rows_box) == set(rows_flat)
        assert "cloud" in {row.furniture_id for row in table_flat.rows}
        for name, row in rows_box.items():
            other = rows_flat[name]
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
        table = pair_furnished.report.path_table
        assert table is not None and table.furniture_ids == ("cloud", "sofa")
        assert {"back_left", "back_right"} & {wall for row in table.rows for wall in row.wall_sequence}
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
    （被家具擋掉的那幾列兩邊一起少）。"""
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
