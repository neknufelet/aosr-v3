"""第二階段的非長方形房間（票 #1403 第四刀 a）：帶平面的單一方案整套跑得完（報表、路徑表、時間窗、篩檢、六類評分）。

有限元素一律注入同一份能量，這裡驗的是幾何路、晚期與輸出層，不是網格。最重的一題拿「沒推沒切的平面」跟長方體
那一路逐項比：鏡像法、路徑表、時間窗、篩檢都要對得上，晚期因為分格不同只差在百分之一的量級。
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import date

import numpy as np
import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.physics import report_io
from aosr.physics.shell_paths import shell_path_table, shell_window_paths
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces
from aosr.reporting import pipeline
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.validation import SchemeValidationError, checked_inputs, checked_scheme_inputs
from aosr.scoring.contract import EvaluationState, QualityCategory, ReflectionsAndEchoPayload
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_scheme_pipeline import _scheme

NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
BACK_CUT = {"along_end_m": 0.8, "along_side_m": 0.8}


def _plan(**update: object) -> RoomPlan:
    document: dict[str, object] = {
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT}
    document.update(update)
    return RoomPlan.model_validate(document)


def _with_plan(item: Scheme, plan: RoomPlan) -> Scheme:
    document = item.model_dump(mode="json")
    document["scene"]["plan"] = plan.model_dump(mode="json")
    return Scheme.model_validate(document)


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _run(item: Scheme, capabilities: CapabilityTable) -> SchemeResult:
    axis = item.scene.low_frequency_axis or LowFrequencyAxis.SEARCH
    count = len(low_frequency_axis_frequencies(axis)[0])
    energies = {(speaker, point.receiver_id): (1e-3,) * count
                for speaker in item.speakers for point in item.receiver_set.points}
    return pipeline.run_scheme(
        item, capabilities=capabilities, directivity=DIRECTIVITY, quality_targets_path=config_path("quality_targets.toml"),
        engine_commit="0" * 40, program_fingerprint="calc-v1:" + "0" * 64, physics_identity="phys-v1:" + "0" * 64,
        run_date=date(2026, 11, 30), fem_energies=energies)


@pytest.fixture(scope="module")
def box_and_flat(capabilities: CapabilityTable) -> Iterator[tuple[SchemeResult, SchemeResult]]:
    """長方體與「沒推沒切的平面」（六面阻抗、散射都不同的控制方案）。"""
    base = _scheme("wall-1")
    yield _run(base, capabilities), _run(_with_plan(base, _plan()), capabilities)


def _relative(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def test_flat_plan_matches_the_box_lane(box_and_flat: tuple[SchemeResult, SchemeResult]) -> None:
    """直達、反射、干涉逐帶相對差 1e-10 以內；晚期與 T20 是分格不同，只准差在 2% 以內。

    長方體每面 6×6 格、房間殼每格約 1 m，兩邊都不是收斂值，所以晚期這一格只守量級。
    """
    box, flat = box_and_flat
    for pair_box, pair_flat in zip(box.pairs, flat.pairs, strict=True):
        for a, b in zip(pair_box.report.bands, pair_flat.report.bands, strict=True):
            for name in ("direct_energy", "reflected_energy", "interference_energy"):
                assert _relative(getattr(a, name), getattr(b, name)) < 1e-10, name
            assert _relative(a.late_energy, b.late_energy) < 0.02
            assert a.t20_s is not None and b.t20_s is not None
            assert _relative(a.t20_s, b.t20_s) < 0.02
        assert pair_box.report.top.eyring_t60_by_band_s == pair_flat.report.top.eyring_t60_by_band_s
        assert math.isclose(pair_box.report.top.room_volume_m3, pair_flat.report.top.room_volume_m3, rel_tol=1e-12)


def test_flat_plan_path_table_window_and_screen_match(box_and_flat: tuple[SchemeResult, SchemeResult]) -> None:
    """路徑表每一列（階數、牆名序列、距離、逐頻能量）、時間窗的覆蓋與補算列、平行牆三對都對得上。"""
    box, flat = box_and_flat
    for pair_box, pair_flat in zip(box.pairs, flat.pairs, strict=True):
        table_box, table_flat = pair_box.report.path_table, pair_flat.report.path_table
        assert table_box is not None and table_flat is not None
        rows_box = {(row.order, row.wall_sequence): row for row in table_box.rows}
        rows_flat = {(row.order, row.wall_sequence): row for row in table_flat.rows}
        assert set(rows_box) == set(rows_flat)
        for key, row in rows_box.items():
            other = rows_flat[key]
            assert math.isclose(row.distance_m, other.distance_m, rel_tol=1e-12)
            assert np.allclose(row.direction_vector, other.direction_vector, rtol=0.0, atol=1e-12)
            assert np.allclose(row.relative_direct_energy, other.relative_direct_energy, rtol=1e-10, atol=0.0)
        screen_box, screen_flat = pair_box.screen, pair_flat.screen
        assert [row.pair for row in screen_flat.pairs] == ["x", "y", "z"] and not screen_flat.non_parallel_pairs
        for a, b in zip(screen_box.pairs, screen_flat.pairs, strict=True):
            assert a.faces == b.faces and math.isclose(a.distance_m, b.distance_m, rel_tol=1e-12)
            assert a.round_trip_retained_energy == b.round_trip_retained_energy
        assert screen_box.next_order_earliest_delay_s is not None and screen_flat.next_order_earliest_delay_s is not None
        assert math.isclose(screen_box.next_order_earliest_delay_s, screen_flat.next_order_earliest_delay_s, rel_tol=1e-12)


def test_flat_plan_scores_like_the_box(box_and_flat: tuple[SchemeResult, SchemeResult]) -> None:
    """六類評分每一類的狀態一樣（這份控制方案的低頻那一類兩邊都因座位排法算不了）；場景指紋分得出有沒有平面。"""
    box, flat = box_and_flat
    states = [(item.category, item.state) for item in box.candidate.evaluations]
    assert states == [(item.category, item.state) for item in flat.candidate.evaluations]
    assert box.candidate.scene_fingerprint != flat.candidate.scene_fingerprint


def test_cut_and_skewed_rooms_run_every_category(capabilities: CapabilityTable) -> None:
    """後兩角各切 0.8 m：體積少兩個三角柱，路徑表出現斜牆的名字。側牆前端各推 0.3 m：左右兩面不平行，
    篩檢只剩前後與地板天花，反射那一類照樣算得出來。"""
    base = _scheme("wall-1")
    cut = _run(_with_plan(base, _plan(back_left=BACK_CUT, back_right=BACK_CUT)), capabilities)
    room = base.scene.room_m
    assert math.isclose(cut.pairs[0].report.top.room_volume_m3,
                        (room.Lx * room.Ly - 2 * 0.5 * 0.8 * 0.8) * room.Lz, rel_tol=1e-12)
    table = cut.pairs[0].report.path_table
    assert table is not None
    walls = {wall for row in table.rows for wall in row.wall_sequence}
    assert {"back_left", "back_right"} <= walls and walls <= {"x0", "xL", "y0", "yL", "floor", "ceiling",
                                                             "back_left", "back_right"}
    skew = _run(_with_plan(base, _plan(left={"front_inset_m": 0.3, "back_inset_m": 0.0},
                                       right={"front_inset_m": 0.3, "back_inset_m": 0.0})), capabilities)
    screen = skew.pairs[0].screen
    assert [row.pair for row in screen.pairs] == ["x", "z"] and screen.non_parallel_pairs == ("y",)
    for result in (cut, skew):
        reflections = next(item for item in result.candidate.evaluations
                           if item.category is QualityCategory.REFLECTIONS_AND_ECHO)
        assert reflections.state is EvaluationState.MEASURED
        assert isinstance(reflections.payload, ReflectionsAndEchoPayload)
        assert {channel.coverage for channel in reflections.payload.channels} == {"complete"}


def test_window_bound_holds_against_the_full_path_table() -> None:
    """時間窗的剪枝下界：比補到的階數高一、二階的每一條有效路徑，總長都不短於下界，而且都在上限外。"""
    room = PlanRoom.of(_plan(back_left=BACK_CUT, back_right={"along_end_m": 1.2, "along_side_m": 0.6},
                             left={"front_inset_m": 0.2, "back_inset_m": 0.5}), _scheme("wall-1").scene.room_m)
    faces = plan_faces(room)
    source, receiver = (1.15, 0.95, 1.2), (4.35, 2.05, 1.05)
    limit = math.dist(source, receiver) + 3.0
    found = shell_window_paths(faces, source, receiver, from_order=1, max_length_m=limit, max_order=8,
                               tol_m=SHELL_GEOMETRY_TOL_M)
    assert found.bound_m is not None and found.bound_m > limit
    full = shell_path_table(faces, source, receiver, max_order=found.reached_order + 2, tol_m=SHELL_GEOMETRY_TOL_M)
    inside = full.dist_m[(full.order > 1) & (full.order <= found.reached_order)]  # 補算列只收 from_order 以上
    assert np.array_equal(np.sort(found.table.dist_m[1:]), np.sort(inside[inside <= limit]))
    higher = full.dist_m[full.order > found.reached_order]
    assert higher.size and higher.min() >= found.bound_m


def test_plan_report_inputs_carry_the_plan(capabilities: CapabilityTable) -> None:
    """平面跟著報表輸入走：指紋分得出兩種平面；長方體的報表輸入不多一個鍵。"""
    base = _scheme("wall-1")
    _, box_documents = checked_scheme_inputs(base, capabilities=capabilities, directivity=DIRECTIVITY)
    assert all("plan" not in document for document, _ in box_documents.values())
    fingerprints = set()
    for plan in (_plan(), _plan(back_left=BACK_CUT, back_right=BACK_CUT)):
        _, documents = checked_scheme_inputs(_with_plan(base, plan), capabilities=capabilities, directivity=DIRECTIVITY)
        document, inputs = next(iter(documents.values()))
        assert document["plan"] == plan.model_dump(mode="json") and inputs.plan == plan
        fingerprints.add(report_io.scene_fingerprint(inputs))
    assert len(fingerprints) == 2


def test_other_entries_still_refuse_a_plan_room(capabilities: CapabilityTable) -> None:
    """搜尋、模態、材料梯度、結果頁走的預設門口照舊擋非長方形；單一方案入口放行。"""
    item = _with_plan(_scheme("wall-1"), _plan())
    with pytest.raises(SchemeValidationError, match="非長方形"):
        checked_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
    checked_scheme_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)


def test_plan_capability_rows_are_experimental(capabilities: CapabilityTable) -> None:
    """能力表 three_lane_report 那一節有 plan 的列：構造、固定、實測三種 experimental，複數與逐頻 unsupported。"""
    rows = {item.materials: item.status for item in capabilities.for_entry("three_lane_report").capability
            if item.room == "plan"}
    assert rows == {"real_frequency_independent_impedance": "experimental", "assembly_by_wall": "experimental",
                    "measured_impedance_by_wall": "experimental", "complex_impedance_by_wall": "unsupported",
                    "frequency_dependent_impedance": "unsupported"}
