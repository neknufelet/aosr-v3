"""第一階段的非長方形房間（票 #1403 第二刀 a）：方案帶平面、低頻有限元素改走平面描出的房間殼。

最重的一題拿「沒推沒切的平面」跟長方體那一路在同一頻比：兩張網格不同（同一組大小與種子，
但一張是長方體專用、一張是房間殼），所以不會逐位相同，只能差在網格誤差的量級。
"""
from __future__ import annotations

import math

import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.reporting import fem_slices
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.validation import SchemeValidationError, checked_inputs
from tests.engine._directivity import DIRECTIVITY
from tests.engine._stage_one_cases import scheme
from aosr.reporting.validation import furniture_gate

PHYSICS = "phys-v1:" + "0" * 64
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}


def _plan(**update: object) -> RoomPlan:
    document: dict[str, object] = {
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT}
    document.update(update)
    return RoomPlan.model_validate(document)


def _with_plan(plan: RoomPlan) -> Scheme:
    item = scheme()
    document = item.model_dump(mode="json")
    document["scene"]["plan"] = plan.model_dump(mode="json")
    return Scheme.model_validate(document)


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def test_scheme_without_plan_dumps_exactly_as_before() -> None:
    """舊方案沒有平面：存檔不多一個欄位，方案身分不變。"""
    assert "plan" not in scheme().model_dump(mode="json")["scene"]


def test_other_lanes_refuse_a_plan_room(capabilities: CapabilityTable) -> None:
    """反射、晚期、模態解析解這幾路只會算長方形：預設的門口擋下，不把外框當房間算。"""
    with pytest.raises(SchemeValidationError, match="非長方形"):
        checked_inputs(_with_plan(_plan()), capabilities=capabilities, directivity=DIRECTIVITY)
    checked_inputs(_with_plan(_plan()), capabilities=capabilities, directivity=DIRECTIVITY, allow_plan=True)


def test_points_in_a_cut_corner_are_refused(capabilities: CapabilityTable) -> None:
    """左喇叭在 (1.15, 0.95)：前左角沿前牆、沿側牆各切 2.5 m，那一點落在切掉的三角形裡。"""
    item = _with_plan(_plan(front_left={"along_end_m": 2.5, "along_side_m": 2.5}))
    with pytest.raises(SchemeValidationError, match="speakers.left"):
        checked_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY, allow_plan=True)


def test_too_short_wall_is_refused_when_the_scheme_is_read() -> None:
    """外框寬 4.1 m：前面兩角沿前牆各切 1.9 m，前牆剩 0.3 m，比最短牆長 0.5 m 短。"""
    cut = {"along_end_m": 1.9, "along_side_m": 1.0}
    with pytest.raises(ValueError, match="front 剩 0.300 m"):
        _with_plan(_plan(front_left=cut, front_right=cut))


def test_plan_goes_into_the_fem_key() -> None:
    """平面不同、鑰匙就不同：換了房型的分片不准被拿去合併。"""
    rectangle = fem_slices.plan_hex(_plan())
    trapezoid = fem_slices.plan_hex(_plan(left={"front_inset_m": 0.4, "back_inset_m": 0.0}))
    assert rectangle[0] == "x0" and len(rectangle) == 13
    assert rectangle != trapezoid
    room = scheme().scene.room_m
    assert fem_slices.plan_from_hex(trapezoid, room) == _plan(left={"front_inset_m": 0.4, "back_inset_m": 0.0})


def test_unpushed_plan_matches_the_box_lane(capabilities: CapabilityTable) -> None:
    """沒推沒切的平面跟長方體那一路，第 6 個頻點（約 23 Hz）每一對能量相差不到 0.1%。

    2026-11-30 在雲端容器實量：兩路差約 1e-5（相對），網格誤差的量級；0.1% 留給不同機器的浮點差。
    """
    box_scheme = scheme()
    plan_scheme = _with_plan(_plan())
    n = len(fem_slices._checked_fem_inputs(box_scheme, capabilities=capabilities,
                                           furniture_gate=furniture_gate, directivity=DIRECTIVITY)[1].frequencies_hz)
    shards = [fem_slices.solve_slice([item], capabilities=capabilities, furniture_gate=furniture_gate, directivity=DIRECTIVITY, slices=n,
                                     slice_index=5, physics_identity=PHYSICS) for item in (box_scheme, plan_scheme)]
    box, plan = (next(iter(shard.candidates.values())) for shard in shards)
    assert shards[0].fem_key != shards[1].fem_key
    expected = {(p.speaker_id, p.receiver_id): float.fromhex(p.energy_hex[0]) for p in box.energies}
    actual = {(p.speaker_id, p.receiver_id): float.fromhex(p.energy_hex[0]) for p in plan.energies}
    assert set(actual) == set(expected)
    for pair, value in expected.items():
        assert math.isclose(actual[pair], value, rel_tol=1e-3), pair


def test_fem_inputs_keep_the_old_positional_order(capabilities: CapabilityTable) -> None:
    """平面是新加的一格，排在最後：舊的九個位置引數（最後兩個是分區與分區阻抗）意思不變。"""
    built = fem_slices._checked_fem_inputs(scheme(), capabilities=capabilities, furniture_gate=furniture_gate, directivity=DIRECTIVITY)[1]
    old = fem_slices.FemInputs(built.room, built.wall_impedances, built.density_kg_m3, built.sound_speed_m_s,
                               built.frequencies_hz, built.sources, built.receivers, {}, {})
    assert old.plan is None and old.zone_impedances == {}
    fem_slices.FemKey.from_inputs(old)


def test_seat_on_a_plan_wall_is_solved(capabilities: CapabilityTable) -> None:
    """兩面側牆前後各推 0.25 m，前面座位貼在後牆 x=6.3 上：搜尋與門口都收，有限元素也要算得出有限的正能量。"""
    from aosr.search.layout import LayoutParams, place, to_scheme
    from tests.engine._search_room_loop_cases import layout_for

    plan = _with_plan(_plan(left={"front_inset_m": 0.25, "back_inset_m": 0.25},
                            right={"front_inset_m": 0.25, "back_inset_m": 0.25}))
    chosen = layout_for(room_range={"plan": {"side_back_inset_m": {"low": 0.0, "high": 1.0}}},
                        listening_distance_m={"low": 0.5, "high": 6.0})
    placed = place(plan, chosen, LayoutParams(1.2, 1.2, 5.0))
    item = to_scheme(plan, placed, "boundary")
    on_wall = {point.receiver_id for point in item.receiver_set.points if point.position_m[0] == pytest.approx(6.3)}
    assert on_wall
    n = len(fem_slices._checked_fem_inputs(item, capabilities=capabilities,
                                           furniture_gate=furniture_gate, directivity=DIRECTIVITY)[1].frequencies_hz)
    shard = fem_slices.solve_slice([item], capabilities=capabilities, furniture_gate=furniture_gate, directivity=DIRECTIVITY, slices=n,
                                   slice_index=5, physics_identity=PHYSICS)
    energies = next(iter(shard.candidates.values())).energies
    assert {p.receiver_id for p in energies} >= on_wall
    assert all(math.isfinite(float.fromhex(p.energy_hex[0])) and float.fromhex(p.energy_hex[0]) > 0.0
               for p in energies)
