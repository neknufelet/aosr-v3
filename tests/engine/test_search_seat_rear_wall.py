"""座位離後牆至少（#1414，Florian 2026-11-30 選 A：主位離後牆最少 1.0 m，可改）；期待值全部手算。

量的是主位正後方第一面碰到的牆：長方形是外框那一面，切角、斜牆房間是真的在主位後面的那一面。
設定沒有這一格＝沒有限制：舊搜尋的指紋與逐題結果釘在改動前的程式跑出來的值。
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point, Room
from aosr.geometry.report_plan import RoomPlan
from aosr.scoring.scheme import Scheme
from aosr.reporting.validation import SchemeValidationError
from aosr.search import ledger
from aosr.search.constraints import check, to_illegal
from aosr.search.labels import COUNT_REASONS
from aosr.search.layout import LayoutParams, Placement, place, project_in
from aosr.search.layout_settings import LayoutSettings
from aosr.search.settings import SearchSettings
from aosr.search.placement_stability_geometry import check_shift, generate_shifts
from tests.engine import _placement_stability_cases as stability, _search_stage_one_cases as one, _stage_one_cases as stage
from tests.engine._search_room_loop_cases import layout_for
from tests.engine._search_run_cases import ENGINE, RUN_DATE, FakeCompute, Killed, make_store, rows, run
from tests.engine._search_store_cases import settings_document
from tests.engine._seat_locked_cases import LOCKED
from tests.engine.test_search_placement_stability_geometry import CAPABILITIES, CONTACT_REL, DIRECTIVITY
from tests.engine.test_search_layout import project, settings  # 共用暫存方案與型別設定 fixture（測試輸入）。
from tests.engine.test_search_room_plan import plan_document

KEY = "seat_rear_wall_min_m"
REASON = "seat_too_close_to_rear_wall"
DEEP = {"low": 0.5, "high": 4.8}  # 離喇叭放寬到 4.8 m，搜的時候才真的會碰到後牆那條
# 改動前（origin/main c79183bf2）的程式跑同一份沒有這一格的設定：設定指紋，與逐題的
# 離前牆、間距、離喇叭（公尺）、不合法原因、分數（不合法是違反量）。
OLD_FINGERPRINT = "211ef3f9969fd541d729c9ea08ef09efc65ae2ec3acbfd40f430190fe3b5c203"
OLD_ROWS: tuple[tuple[float, float, float, str | None, float], ...] = (
    (1.000000000, 1.200000000, 1.039230485, None, 0.428314286),
    (1.210423632, 1.572784050, 2.006908440, None, 0.450546568),
    (1.203545570, 1.135482199, 2.114735283, None, 0.446764021),
    (0.362873087, 1.492080154, 0.757746170, None, 0.425375082),
    (1.251762838, 0.534774035, 2.995802994, None, 0.464852931),
    (1.029069022, 0.750642177, 0.727075909, None, 0.421469716),
    (0.408239675, 0.748300707, 1.064945165, None, 0.420017895),
    (0.558209628, 1.880905433, 2.948637484, None, 0.473433617),
    (1.731306870, 1.843166344, 1.819440148, None, 0.459239526),
    (0.429881934, 0.686008652, 1.965500379, None, 0.433307276),
    (1.735617988, 0.502256060, 1.171128867, None, 0.433895155),
    (0.797361324, 0.686483473, 2.404144165, None, 0.445149055),
    (0.802898040, 0.675918365, 1.005907628, None, 0.421281091),
    (0.261622852, 0.602647886, 0.539191235, 'cabinet_outside_room', 0.017590485),
    (1.133477286, 0.875583051, 0.615413310, None, 0.422865036),
    (0.612135767, 0.684838815, 0.761662976, None, 0.417833510),
    (0.476840089, 0.956064735, 1.471029692, None, 0.427241109),
)


def _with(settings: LayoutSettings, minimum: float | None, **fields: object) -> LayoutSettings:
    return LayoutSettings.model_validate(settings.model_dump() | {KEY: minimum} | fields)


def _amounts(violations: object) -> dict[str, float]:
    assert isinstance(violations, tuple)
    return {item.reason.value: item.amount_m for item in violations}


@pytest.mark.parametrize("wall,depth", [("x0", 6.0), ("xL", 6.0), ("y0", 4.0), ("yL", 4.0)])
def test_099_is_illegal_and_100_is_legal_from_every_front_wall(
    project: Scheme, settings: LayoutSettings, wall: str, depth: float,
) -> None:
    """參考房 6×4×3；離前牆 0.8 m，主位離後牆 0.99 m 差 0.01、1.0 m 剛好合法（1.0 是 Florian 定的）。"""
    chosen = _with(settings, 1.0, front_wall=wall, axis_offset_m=0.0)

    def found(rear: float) -> object:
        return check(project, chosen, place(project, chosen, LayoutParams(0.8, 1.0, depth - 0.8 - rear)))

    assert _amounts(found(0.99)) == {REASON: pytest.approx(0.01, rel=1e-9)}
    assert found(1.0) == ()
    violations = found(0.99)
    assert isinstance(violations, tuple)
    illegal = to_illegal(violations)
    assert illegal.reason == REASON and illegal.violation == pytest.approx(0.01, rel=1e-9)


def test_the_exact_boundary_survives_decimal_rounding(project: Scheme, settings: LayoutSettings) -> None:
    """房長 8.2、主位在 7.2：浮點相減是 0.9999999999999991，人看是剛好 1 m，不准擋。"""
    room = project.scene.room_m
    longer = project_in(project, Room(8.2, room.Ly, room.Lz))
    assert 8.2 - 7.2 < 1.0
    at = Placement(Point(1.0, 1.5, 1.2), Point(1.0, 2.5, 1.2), Point(7.2, 2.0, 1.2),
                   (("main", Point(7.2, 2.0, 1.2)),), (-1.0, 0.0))
    assert check(longer, _with(settings, 1.0), at) == ()


def test_only_the_primary_seat_is_measured_and_unset_means_no_limit(project: Scheme, settings: LayoutSettings) -> None:
    main, behind = Point(5.0, 2.0, 1.2), Point(5.9, 2.0, 1.2)
    placed = Placement(Point(1.0, 1.5, 1.2), Point(1.0, 2.5, 1.2), main, (("main", main), ("behind", behind)), (-1.0, 0.0))
    assert check(project, _with(settings, 1.0), placed) == ()  # 後面那一點離後牆 0.1 m，只管主位
    close = replace(placed, primary=behind, receivers=(("main", behind),))
    assert check(project, _with(settings, None), close) == ()


def _shaped(document: dict[str, object], minimum: float) -> tuple[Scheme, LayoutSettings]:
    """6.3×4.1×2.9、前牆 x0，主位那一條線往左偏 1.2 m（y=0.85），正後方才會是切角或斜的側牆。"""
    item = stage.scheme()
    shaped = project_in(item, item.scene.room_m, RoomPlan.model_validate(document), replace_plan=True)
    return shaped, layout_for(room_range={"plan": {"side_back_inset_m": {"low": 0.0, "high": 1.5}}}, axis_offset_m=-1.2,
                              listening_distance_m={"low": 0.5, "high": 6.0}, **{KEY: minimum})


@pytest.mark.parametrize("document,wall_behind", [
    # 後兩角沿兩邊各切 1.2 m：斜牆 y = x − 5.1，y=0.85 那裡牆在 x=5.95（外框後牆在 6.3）。
    (plan_document(back={"along_end_m": 1.2, "along_side_m": 1.2}), 5.95),
    # 側牆後端各往內推 1.2 m：左側牆從 (0, 0) 到 (6.3, 1.2)，y=0.85 那裡牆在 x=0.85×6.3÷1.2=4.4625。
    (plan_document(side=(0.0, 1.2)), 4.4625),
])
def test_cut_corner_and_slanted_wall_are_measured_to_the_wall_really_behind(
    document: dict[str, object], wall_behind: float,
) -> None:
    shaped, chosen = _shaped(document, 1.0)

    def found(rear: float) -> dict[str, float]:
        return _amounts(check(shaped, chosen, place(shaped, chosen, LayoutParams(1.0, 1.0, wall_behind - 1.0 - rear)),
                              shell_clearance=False))

    assert found(0.99)[REASON] == pytest.approx(0.01, rel=1e-6)
    assert REASON not in found(1.0)
    # 主位已經在那面牆外面 0.2 m：違反量照實是 1.2 m，仍是有限正數。
    assert found(-0.2)[REASON] == pytest.approx(1.2, rel=1e-9)


def test_a_shorter_stage_one_room_is_rejected_with_the_same_distances() -> None:
    """同一組距離（主位離前牆 4.0 m）：房長 5.0 剛好，縮到 4.9 就差 0.1 m。"""
    item = stage.scheme()
    chosen = layout_for(**{KEY: 1.0})
    params = LayoutParams(1.0, 1.0, 3.0)

    def found(length: float) -> dict[str, float]:
        shorter = project_in(item, Room(length, 4.1, 2.9), None, replace_plan=True)
        return _amounts(check(shorter, chosen, place(shorter, chosen, params), shell_clearance=False))

    assert found(5.0) == {}
    assert found(4.9) == {REASON: pytest.approx(0.1, rel=1e-9)}


@pytest.mark.parametrize("length", [4.9, 6.0])
def test_shortest_and_longest_stage_one_rooms_each_measure_from_their_own_rear_wall(length: float) -> None:
    """長度範圍 4.9～6.0 m：最短、最長兩間各自的後牆往前 0.99 m 差 0.01、1.0 m 剛好合法，同一個數字量的不是同一面牆。"""
    item = stage.scheme()
    chosen = layout_for(room_range={"Lx": {"low": 4.9, "high": 6.0}}, listening_distance_m={"low": 0.5, "high": 6.0}, **{KEY: 1.0})
    room = project_in(item, Room(length, 4.1, 2.9), None, replace_plan=True)

    def found(rear: float) -> dict[str, float]:
        return _amounts(check(room, chosen, place(room, chosen, LayoutParams(1.0, 1.0, length - 1.0 - rear)), shell_clearance=False))

    assert found(0.99) == {REASON: pytest.approx(0.01, rel=1e-9)}
    assert found(1.0) == {}


@pytest.mark.parametrize("minimum", [1.0, 2.4])
def test_stage_one_search_follows_the_number_that_was_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, minimum: float,
) -> None:
    """房長 5～8 m 一起搜：不足的題記原因與公尺、不求解；算了的題全部離後牆夠遠。"""
    chosen = layout_for(room_range={"Lx": {"low": 5.0, "high": 8.0}}, listening_distance_m=DEEP, **{KEY: minimum})
    store = one.make_store(tmp_path, budget=24, layout=chosen)
    compute = one.FakeCompute(store, monkeypatch)
    status = one.run(store, compute)
    assert status.state == "budget_exhausted"
    _assert_rows_follow(ledger.read_for(store).rows, minimum, None, set(compute.calls))


@pytest.mark.parametrize("minimum", [1.0, 2.4])
def test_stage_two_search_follows_the_number_that_was_set(tmp_path: Path, minimum: float) -> None:
    store, registry = make_store(tmp_path, budget=24, layout_changes={"listening_distance_m": DEEP, KEY: minimum})
    compute = FakeCompute(store)
    run(store, registry, compute)
    _assert_rows_follow(rows(store), minimum, 6.0, {number for number in compute.calls if number is not None})


def _assert_rows_follow(found: tuple[ledger.LedgerRow, ...], minimum: float, length: float | None, solved: set[int]) -> None:
    short, enough = 0, 0
    for row in found:
        rear = (row.params_m["room_Lx"] if length is None else length) \
            - row.params_m["front_distance"] - row.params_m["listening_distance"]
        if rear < minimum:
            short += 1
            assert row.outcome == "illegal" and row.reason is not None and REASON in row.reason.split("+")
            assert row.violation_m is not None and row.violation_m >= minimum - rear - 1e-9
            assert row.trial_number not in solved
        else:
            enough += 1
            assert REASON not in (row.reason or "")
    assert short and enough, (short, enough)


def test_old_settings_keep_their_identity_and_never_gain_a_limit(tmp_path: Path) -> None:
    old = SearchSettings.model_validate(settings_document())
    assert old.fingerprint == OLD_FINGERPRINT
    saved = json.loads(old.model_dump_json())["layout"]
    assert KEY not in saved and KEY not in cast(dict[str, object], old.canonical()["layout"])
    limited = SearchSettings.model_validate(settings_document() | {"layout": saved | {KEY: 1.0}})
    assert limited.fingerprint != OLD_FINGERPRINT
    assert json.loads(limited.model_dump_json())["layout"][KEY] == 1.0
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            SearchSettings.model_validate(settings_document() | {"layout": saved | {KEY: bad}})


def test_an_interrupted_old_search_resumes_to_the_old_rows(tmp_path: Path) -> None:
    """沒有這一格的資料夾砍在一半、讀回、接完：設定檔沒多一格，逐題結果跟改動前的程式整場跑完一樣。"""
    from aosr.search.run import resume_search
    from aosr.search.store import SearchStore

    store, registry = make_store(tmp_path)
    with pytest.raises(Killed):
        run(store, registry, FakeCompute(store, fail_after=6, kill=True, persist_baseline=True))
    reopened = SearchStore.open(store.path)
    assert reopened.settings.fingerprint == store.settings.fingerprint
    assert getattr(reopened.settings.layout, KEY) is None
    resume_search(reopened, compute=FakeCompute(reopened), probe=lambda: reopened.identity,
                  registry_path=registry, run_date=RUN_DATE, engine_version=ENGINE)
    found = rows(reopened)
    assert len(found) == len(OLD_ROWS)
    for row, (front, spacing, listening, reason, value) in zip(found, OLD_ROWS, strict=True):
        assert tuple(row.params_m.values()) == pytest.approx((front, spacing, listening), abs=1e-8)
        assert row.reason == reason
        assert (row.score if row.score is not None else row.violation_m) == pytest.approx(value, abs=1e-8)


def test_report_names_the_limit_only_when_it_was_set(tmp_path: Path) -> None:
    from aosr.search.report import RestrictionsReport, _restrictions_text

    base = {"wall_gap_m": 0.0, "keep_out": (), "speaker_areas": None, "listening_range_m": None, "base_angle_deg": None}
    assert "座位離後牆至少：1.0 公尺" in _restrictions_text(RestrictionsReport.model_validate(base | {KEY: 1.0})).splitlines()
    assert "後牆" not in _restrictions_text(RestrictionsReport.model_validate(base))
    assert KEY not in json.loads(RestrictionsReport.model_validate(base).model_dump_json())
    assert COUNT_REASONS[REASON] == "座位離後牆太近"


def test_a_room_too_short_for_every_candidate_is_refused_before_the_folder(tmp_path: Path) -> None:
    """參考房長 6 m：離前牆至少 0.25＋離喇叭至少 0.5，後面最多剩 5.25 m；剛好 5.25 收，5.3 不收。"""
    make_store(tmp_path / "fits", layout_changes={KEY: 5.25})
    with pytest.raises(SchemeValidationError) as caught:
        make_store(tmp_path / "short", layout_changes={KEY: 5.3})
    problem, = caught.value.problems
    assert problem.path == f"settings.layout.{KEY}"
    assert problem.message == ("房間太短，座位放不下：喇叭離前牆至少 0.25 公尺、座位離喇叭至少 0.5 公尺、座位離後牆至少 5.3 公尺，"
                               "加起來要 6.05 公尺，前後只有 6 公尺")
    assert not (tmp_path / "short" / "searches").exists()


def test_stage_one_uses_the_longest_room_it_may_search(tmp_path: Path) -> None:
    """外框最長 8 m：後面最多剩 7.25 m。"""
    one.make_store(tmp_path / "fits", layout=layout_for(**{KEY: 7.25}))
    with pytest.raises(SchemeValidationError, match="前後只有 8 公尺"):
        one.make_store(tmp_path / "short", layout=layout_for(**{KEY: 7.3}))
    assert not (tmp_path / "short" / "searches").exists()


def test_a_locked_seat_that_is_too_close_says_so_and_stays_put(tmp_path: Path) -> None:
    """鎖定的主位在 x=3.2、房長 6：離後牆 2.8 m。2.8 收、每一題主位不動；2.9 差 0.1 m，講清楚、不建資料夾。"""
    store, registry = make_store(tmp_path / "fits", budget=6, layout_changes=LOCKED | {KEY: 2.8})
    run(store, registry, FakeCompute(store))
    assert any(row.outcome == "scored" for row in rows(store))
    assert all(REASON not in (row.reason or "") for row in rows(store))
    with pytest.raises(SchemeValidationError) as caught:
        make_store(tmp_path / "close", layout_changes=LOCKED | {KEY: 2.9})
    problem, = caught.value.problems
    assert problem.path == f"settings.layout.{KEY}"
    assert problem.message == "座位鎖定，現在離後牆 2.8 公尺，少於要求的 2.9 公尺（差 0.1 公尺）；座位不會自動搬"
    assert not (tmp_path / "close" / "searches").exists()


def test_a_locked_seat_short_by_a_hair_still_says_how_much(tmp_path: Path) -> None:
    """差 0.4 公釐：寫到公釐會變成「2.8 少於 2.8（差 0）」，要多寫到看得出差別。"""
    with pytest.raises(SchemeValidationError) as caught:
        make_store(tmp_path, layout_changes=LOCKED | {KEY: 2.8004})
    problem, = caught.value.problems
    assert problem.message == "座位鎖定，現在離後牆 2.8 公尺，少於要求的 2.8004 公尺（差 0.0004 公尺）；座位不會自動搬"


def test_a_shifted_seat_past_the_limit_is_out_of_spec_not_unplaceable() -> None:
    """擺位穩定性把座位往後挪 2 公分：下限設成剛好是現在離後牆那一段，往後那一點就差 0.02 m。
    那是超出規格照算，不是擺不出來；記的原因與差額都要在，往前那一點沒有這一條。"""
    base = stability.scheme(furniture=False)  # 房間長 8、面西（後牆 xL），主位 x=3：離後牆 5 m
    original = stability.settings(base)
    rear = base.scene.room_m.Lx - base.receiver_set.primary.position_m[0]
    limited = original.model_copy(update={"layout": original.layout.model_copy(update={KEY: rear})})
    shifts = {shift.name: shift for shift in generate_shifts(base, limited, base)}

    def marked(name: str) -> dict[str, float]:
        verdict = check_shift(base, shifts[name], contact_rel=CONTACT_REL, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
        assert (verdict.outcome, verdict.violations) == ("ready", ())
        return {violation.reason.value: violation.amount_m for violation in verdict.out_of_spec}

    assert marked("seat_backward") == {REASON: pytest.approx(0.02)}
    assert marked("seat_forward") == {}
