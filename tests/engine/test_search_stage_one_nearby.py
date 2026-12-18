"""決賽附近 3 組擺位（#1991）：怎麼挑、一間只求解一次、存檔核對、續跑與停止，以及絕不影響入選。

房間、門窗、材料全是編的，求解用造數替身；三項分數由考卷從存檔自己算，不拿受測的中間值。新模組一律在題目裡才匯入，
舊程式上每一題各自紅。
"""
from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point
from aosr.reporting import fem_slices
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import StageOneResult, load_stage_one_result
from aosr.reporting.stage_one_walls import uniform_absorption_shell_scheme
from aosr.scoring.low_frequency_three_axis import score_three_axis
from aosr.search import ledger
from aosr.search.layout_settings import LayoutSettings
from aosr.search.run import CandidateJob, ComputeFailed, IdentityChanged, UserStopped
from aosr.search.stage_one_refine_record import RefinedSeat, StageOneRefineStatus
from aosr.search.stage_one_report import build_stage_one_report, render_stage_one_text
from aosr.search.stage_one_shortlist import stage_one_shortlist
from aosr.search.stage_one_trial import real_walls_scheme
from aosr.search.stage_one_worker import StageOneCompute, StageOneComputed
from aosr.search.store import SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as stage
from tests.engine._directivity import DIRECTIVITY
from tests.engine._fem_cli_cases import fake_slices
from tests.engine._search_store_cases import settings_document
from tests.engine._stage_one_refine_cases import doored_project, legacy_refined, pool, snapshot
from tests.engine.test_search_stage_one_pareto import make_store
from tests.engine.test_search_stage_one_real_walls_ruler import swap_ruler
from tests.engine.test_search_stage_one_refine import refine
from aosr.reporting.validation import furniture_gate

if TYPE_CHECKING:
    from aosr.search.stage_one_nearby_plan import NearbyPlan
    from aosr.search.stage_one_nearby_record import NearbyPlacements

ROWS = [(3, 1., 5., .5), (4, 2., 5., .5), (6, 3., 5., .5)]
OPEN = ("front_distance", "spacing", "listening_distance")
NOTICE = "只提醒、不計分、不淘汰"


def layout(**changes: object) -> LayoutSettings:
    document = settings_document()["layout"]
    assert isinstance(document, dict)
    return LayoutSettings.model_validate(document | changes)


def placed(tmp_path: Path, chosen: LayoutSettings, *, front: float, spacing: float, listening: float | None,
           project: Scheme | None = None) -> SearchStore:
    """帳本裡只有試算 0、照指定的公尺數擺好；附近擺位只讀帳本、專案快照與候選方案檔。"""
    from aosr.search.stage_one_trial import prepare_trial
    store = make_store(tmp_path, stage.scheme() if project is None else project, layout=chosen, top_n=1)
    wanted = {"front_distance": (chosen.front_distance_m, front), "spacing": (chosen.spacing_m, spacing)}
    if listening is not None:
        assert chosen.listening_distance_m is not None
        wanted["listening_distance"] = (chosen.listening_distance_m, listening)
    unit = {name: (value - span.low) / (span.high - span.low) for name, (span, value) in wanted.items()}
    prepared = prepare_trial(store, 0, unit)
    assert prepared.real_walls is not None, prepared.illegal
    ledger.create_for(store).append(ledger.LedgerRow(batch_index=0, trial_number=0, params_m=prepared.meters,
        unit_params_hex={name: value.hex() for name, value in unit.items()}, outcome="scored", score=None, scores=(1., 1., 1.),
        reason=None, violation_m=None, seconds=.25, result_file=store.candidate_path(0).relative_to(store.path).as_posix()))
    path = SearchStore.scheme_path_for(store.candidate_path(0))
    path.parent.mkdir(exist_ok=True)
    path.write_text(uniform_absorption_shell_scheme(prepared.real_walls).model_dump_json())
    return store


def plan_of(store: SearchStore, number: int = 0) -> NearbyPlan:
    from aosr.search.stage_one_nearby_plan import nearby_plan
    return nearby_plan(store, number)


def shape(scheme: Scheme) -> tuple[float, float, float]:
    """前牆是 x0 的房：喇叭離前牆、喇叭間距、主位離喇叭連線，從座標自己量。"""
    left, right = scheme.speakers["left"], scheme.speakers["right"]
    assert left.x == right.x
    return left.x, math.dist((left.x, left.y), (right.x, right.y)), scheme.receiver_set.primary.position_m[0] - left.x


def seats(scheme: Scheme) -> list[tuple[str, tuple[float, float, float]]]:
    return [(point.receiver_id, point.position_m) for point in scheme.receiver_set.points]


def nearby(status: StageOneRefineStatus, number: int) -> NearbyPlacements:
    found = next(seat for seat in status.results if seat.trial_number == number).nearby_placements
    assert found is not None
    return found


def ranks(status: StageOneRefineStatus) -> list[tuple[object, ...]]:
    return [(seat.trial_number, seat.state, seat.refine_rank, seat.pareto_layer, seat.pareto_front, seat.axes)
            for seat in status.results]


# ---- 怎麼挑 ----

def test_three_named_neighbours_each_move_one_distance(tmp_path: Path) -> None:
    store = placed(tmp_path, layout(), front=1., spacing=1.4, listening=2.)
    plan = plan_of(store)
    assert [item.name for item in plan.placements] == list(OPEN) and not plan.seat_locked
    assert plan.base.scene.low_frequency_axis == LowFrequencyAxis.VERIFICATION
    assert (plan.base.speakers, plan.base.receiver_set) == (real_walls_scheme(store, 0).speakers, real_walls_scheme(store, 0).receiver_set)
    base = shape(plan.base)
    assert base == pytest.approx((1., 1.4, 2.))
    places = {json.dumps([seats(plan.base), plan.base.model_dump(mode="json")["speakers"]])}
    for index, item in enumerate(plan.placements):
        assert item.scheme is not None and item.step_m is not None and .15 <= abs(item.step_m) <= .25
        assert item.scheme.scene == plan.base.scene and not item.outside_search
        expected = list(base)
        expected[index] += item.step_m
        assert shape(item.scheme) == pytest.approx(expected)
        assert f"{item.step_m:+.2f} m" in item.offset_text and item.label
        places.add(json.dumps([seats(item.scheme), item.scheme.model_dump(mode="json")["speakers"]]))
    assert len(places) == 4
    assert plan_of(store) == plan


def test_locked_seat_never_moves_and_still_has_three(tmp_path: Path) -> None:
    store = placed(tmp_path, layout(seat_locked=True, listening_distance_m=None, ear_height_m=1.05), front=.6, spacing=1.2, listening=None)
    plan = plan_of(store)
    assert plan.seat_locked and [item.name for item in plan.placements] == ["front_distance", "spacing", "front_and_spacing"]
    base = shape(plan.base)
    moved = set()
    for item in plan.placements:
        assert item.scheme is not None and item.step_m is not None
        assert seats(item.scheme) == seats(plan.base)  # 一個位元都不准動
        now = shape(item.scheme)
        moved.add((round(now[0] - base[0], 6), round(now[1] - base[1], 6)))
    step = {item.name: item.step_m for item in plan.placements}
    assert moved == {(step["front_distance"], 0.), (0., step["spacing"]), (step["front_and_spacing"], step["front_and_spacing"])}


def test_blocked_direction_turns_around(tmp_path: Path) -> None:
    """主位離後牆至少 1 m：往後 0.2、0.15 都不行，往前可以；間距不受影響。"""
    room = stage.scheme().scene.room_m
    store = placed(tmp_path, layout(seat_rear_wall_min_m=1., listening_distance_m={"low": .5, "high": 4.5}),
                   front=1., spacing=1.4, listening=room.Lx - 1. - 1.05)
    chosen = {item.name: item for item in plan_of(store).placements}
    assert chosen["spacing"].step_m == .20 and not chosen["spacing"].attempts
    for name in ("front_distance", "listening_distance"):
        assert chosen[name].step_m == -.20
        assert [(attempt.step_m, attempt.codes) for attempt in chosen[name].attempts] == [(.20, ("seat_too_close_to_rear_wall",))]


def test_step_outside_the_search_range_comes_last_and_is_flagged(tmp_path: Path) -> None:
    narrow = layout(front_distance_m={"low": .95, "high": 1.05}, spacing_m={"low": 1.25, "high": 1.5})
    chosen = {item.name: item for item in plan_of(placed(tmp_path, narrow, front=1., spacing=1.45, listening=2.)).placements}
    assert chosen["front_distance"].outside_search and chosen["front_distance"].step_m == .20
    assert not chosen["spacing"].outside_search and chosen["spacing"].step_m == -.20


def test_direction_with_no_legal_step_is_reported_not_forced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """型號只准原本的聆聽距離上下 0.1 m：座位前後四步都出界，那一組記成擺不了、每一步都有原因；另外兩組照算。"""
    from aosr.search.stage_one_nearby import run_nearby
    base = math.hypot(2., .7)
    store = placed(tmp_path, layout(listening_range_m={"low": base - .1, "high": base + .1}), front=1., spacing=1.4, listening=2.)
    item = {item.name: item for item in plan_of(store).placements}["listening_distance"]
    assert item.scheme is None and item.step_m is None and [attempt.step_m for attempt in item.attempts] == [.2, -.2, .15, -.15]
    assert item.codes == ("listening_distance_out_of_range",) and item.reason.count("型號適用聆聽距離超出範圍") == 4
    fake = search.FakeCompute(store, monkeypatch)
    shell = _shell(store, monkeypatch)
    found = run_nearby(store, 0, fake, shell=shell, real=None, previous=None)
    point = found.points[2]
    assert (point.state, point.offset_m, point.result_file, point.axes) == ("illegal", None, None, None)
    assert point.reason == item.reason and point.reason_codes == item.codes
    assert found.state == "partial" and found.summary is not None and found.summary.assessed_count == 2
    assert fake.nearby_calls == [(0, ("front_distance", "spacing"))]


def _shell(store: SearchStore, monkeypatch: pytest.MonkeyPatch) -> StageOneResult:
    from aosr.search.refine_run import _job
    store.refine_dir.mkdir(exist_ok=True)
    return next(iter(search.FakeCompute(store, monkeypatch)((_job(store, 0),), 1))).result


# ---- 一間房只求解一次 ----

def test_three_neighbours_share_one_room_solve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """既有分片入口收得下這三組（房間、牆、頻率軸同一把鑰匙），一片只叫一次求解器、三組一起。"""
    store = placed(tmp_path, layout(), front=1., spacing=1.4, listening=2., project=doored_project())
    schemes = [item.scheme for item in plan_of(store).placements if item.scheme is not None]
    calls: list[set[str]] = []
    solver: Callable[..., dict[str, dict[tuple[str, str], tuple[float, ...]]]] = fake_slices

    def counting(*, candidates: Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]],
                 **kwargs: object) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
        calls.append(set(candidates))
        kwargs = {name: value for name, value in kwargs.items() if name not in ("partitions", "zone_impedances")}
        return solver(candidates=candidates, **kwargs)

    monkeypatch.setattr(fem_slices, "solve_fem_energies_many", counting)
    shard = fem_slices.solve_slice(schemes, capabilities=load_capabilities(config_path("capabilities.toml")),
        furniture_gate=furniture_gate, directivity=DIRECTIVITY, slices=2, slice_index=0, physics_identity="phys-v1:" + "0" * 64)
    assert len(schemes) == 3 and calls == [{scheme.scheme_id for scheme in schemes}] and len(shard.candidates) == 3


CHILD = '''
import json, sys, uuid
from pathlib import Path
phase, args = sys.argv[1], sys.argv[2:]
out = Path(args[args.index('--out') + 1])
root = Path(args[args.index('--capabilities') + 1])
(root / f'{phase}-{uuid.uuid4().hex}.json').write_text(json.dumps(args))
if phase == 'fem-slice':
    out.write_text('{}')
else:
    out.write_bytes((root / 'ready' / out.name).read_bytes())
'''


def test_child_processes_get_all_three_in_every_room_solve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """走正式的子行程計算器：每一支房間求解的命令都帶滿三組方案檔，沒有一支只算一組。"""
    from aosr.search.stage_one_nearby import run_nearby
    store = placed(tmp_path, layout(), front=1., spacing=1.4, listening=2.)
    shell, fake = _shell(store, monkeypatch), search.FakeCompute(store, monkeypatch)
    log, script = tmp_path / "log", tmp_path / "child.py"
    (log / "ready").mkdir(parents=True)
    script.write_text(CHILD)
    worker = StageOneCompute(capabilities_path=log, engine_commit="test", search_id=store.search_id, fem_root=tmp_path / "parts",
        identity=store.identity, runner=(sys.executable, str(script), "stage-one"), slice_runner=(sys.executable, str(script), "fem-slice"))
    batches: list[int] = []

    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        batches.append(len(jobs))
        for done in fake(jobs, workers):  # 先備好每一組的答案，子行程照抄
            (log / "ready" / done.job.result_path.name).write_bytes(done.job.result_path.read_bytes())
            done.job.result_path.unlink()
        for item in worker(jobs, 2):
            assert isinstance(item, StageOneComputed)
            yield item

    found = run_nearby(store, 0, compute, shell=shell, real=None, previous=None)
    assert found.state == "done" and batches == [3]
    slices = [json.loads(path.read_text()) for path in log.glob("fem-slice-*.json")]
    expected = {str(SearchStore.scheme_path_for(store.path / str(point.result_file))) for point in found.points}
    assert len(expected) == 3 and len({args[args.index("--slice") + 1] for args in slices}) == len(slices) > 0
    assert all(set(args[:args.index("--slice")]) == expected for args in slices)


def test_every_finalist_is_one_batch_after_its_real_walls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=2)
    fake = search.FakeCompute(store, monkeypatch)
    status = refine(store, fake)
    finalists = [seat.trial_number for seat in status.selection.candidates if "top_n" in seat.roles]
    assert len(finalists) == 2 and fake.nearby_calls == [(number, OPEN) for number in finalists]
    assert fake.real_calls == finalists and status.state == "done"
    assert all((seat.nearby_placements is None) == (seat.trial_number not in finalists) for seat in status.results)


# ---- 數字 ----

def test_numbers_come_from_the_ruler_and_the_real_wall_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=1, project=doored_project())
    status = refine(store, search.FakeCompute(store, monkeypatch))
    found, real = nearby(status, 3), next(seat for seat in status.results if seat.trial_number == 3).real_walls
    assert real is not None and real.axes is not None and found.baseline is not None and found.baseline.values() == real.axes
    assert (found.state, found.notice, len(found.points)) == ("done", NOTICE, 3)
    changes = []
    for point in found.points:
        result = load_stage_one_result(store.path / str(point.result_file))
        assert result.low_frequency_axis == LowFrequencyAxis.VERIFICATION and result.scheme.scene.surface_zones_by_wall is not None
        assert result.three_axis_evaluation is not None and result.three_axis_settings is not None
        again = score_three_axis(result.three_axis_evaluation, result.three_axis_settings)
        expected = (again.axis_low, again.axis_mid, again.axis_seat)
        assert (point.axis_low, point.axis_mid, point.axis_seat) == expected
        assert result.three_axis_settings.fingerprint == found.ruler_fingerprint
        assert None not in expected and point.change is not None
        changes.append([float(value or 0.) - base for value, base in zip(expected, real.axes, strict=True)])
        assert list(point.change.values()) == changes[-1]
    assert len({tuple(change) for change in changes}) == 3  # 三組真的不同
    assert found.summary is not None and found.summary.assessed_count == 3 and found.summary.worst_change is not None
    assert list(found.summary.worst_change.values()) == [max(column) for column in zip(*changes, strict=True)]
    saved = json.loads((store.path / found.record_file).read_bytes())
    assert saved == found.model_dump(mode="json") and found.record_file.split("/") == ["verification", "refined-nearby-trial-000003.json"]


@pytest.mark.parametrize("field,value", [("state", "partial"), ("summary", None), ("notice", "計分"), ("extra", 1), ("seconds", 9.)])
def test_record_that_disagrees_with_its_points_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str,
                                                          value: object) -> None:
    from aosr.search.stage_one_nearby_record import NearbyPlacements
    store = pool(tmp_path, monkeypatch, ROWS, top_n=1)
    document = nearby(refine(store, search.FakeCompute(store, monkeypatch)), 3).model_dump(mode="json")
    assert NearbyPlacements.model_validate(document).model_dump(mode="json") == document
    with pytest.raises(ValueError):
        NearbyPlacements.model_validate(document | {field: value})


# ---- 不影響入選、失敗照實說 ----

@pytest.mark.parametrize("trouble", ["error", "unavailable", "other-ruler"])
def test_bad_neighbours_never_touch_the_finalists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trouble: str) -> None:
    control_store = pool(tmp_path / "control", monkeypatch, ROWS, top_n=2)
    control = refine(control_store, search.FakeCompute(control_store, monkeypatch))
    store = pool(tmp_path / "bad", monkeypatch, ROWS, top_n=2)
    bad = [(3, name) for name in OPEN]
    status = refine(store, search.FakeCompute(store, monkeypatch,
        nearby_error={(3, "front_distance"): ComputeFailed("造出來的失敗")} if trouble == "error" else None,
        nearby_unavailable=frozenset(bad) if trouble == "unavailable" else frozenset(),
        nearby_other_ruler=frozenset(bad[:1]) if trouble == "other-ruler" else frozenset()))
    assert status.state == "done" and ranks(status) == ranks(control)
    assert status.comparison_identity == control.comparison_identity and status.comparison_trial == control.comparison_trial
    found = nearby(status, 3)
    reasons = [point.reason for point in found.points]
    if trouble == "error":
        assert found.state == "failed" and all("造出來的失敗" in reason for reason in reasons)
        assert "附近擺位有 1 間沒算成，不影響入選" in status.message
    elif trouble == "unavailable":
        assert found.state == "failed" and all(reason.startswith("不可估：") for reason in reasons)
        assert {point.state for point in found.points} == {"unassessed"}
    else:
        assert found.state == "partial" and "設定指紋" in reasons[0] and reasons[1:] == ["", ""]
    assert nearby(status, 4).state == "done"


def test_missing_baseline_keeps_the_axes_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=1)
    found = nearby(refine(store, search.FakeCompute(store, monkeypatch, real_unavailable=frozenset({3}))), 3)
    assert found.state == "done" and found.baseline is None and "原擺位" in found.baseline_reason
    assert all(point.axes is not None and point.change is None for point in found.points)
    assert found.summary is not None and found.summary.worst is not None and found.summary.worst_change is None


# ---- 沿用、停止、續跑 ----

def test_finished_neighbours_are_reused_and_only_the_missing_one_is_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=2)
    done = refine(store, search.FakeCompute(store, monkeypatch))
    (store.path / str(nearby(done, 4).points[1].result_file)).unlink()
    again = search.FakeCompute(store, monkeypatch)
    status = refine(store, again)
    assert again.calls == again.real_calls == [] and again.nearby_calls == [(4, ("spacing",))]
    assert status == done


def test_other_ruler_file_is_refused_on_display_and_recomputed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=1)
    done = refine(store, search.FakeCompute(store, monkeypatch))
    swap_ruler(store.path / str(nearby(done, 3).points[0].result_file))
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None
    shown = next(row for row in shortlist.rows if row.trial_number == 3).nearby_placements
    assert shown is not None and shown.state == "failed" and "設定指紋" in shown.reason and not shown.points
    again = search.FakeCompute(store, monkeypatch)
    assert nearby(refine(store, again), 3) == nearby(done, 3) and again.nearby_calls == [(3, ("front_distance",))]


@pytest.mark.parametrize("damage", ["missing", "broken", "swapped", "moved"])
def test_damaged_record_is_not_shown_with_old_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=2)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    path = store.path / nearby(status, 3).record_file
    if damage == "missing":
        path.unlink()
    elif damage == "broken":
        path.write_text("{")
    elif damage == "swapped":
        path.write_bytes((store.path / nearby(status, 4).record_file).read_bytes())
    else:  # 別的擺位的結果檔放錯位置
        first, second = (store.path / str(point.result_file) for point in nearby(status, 3).points[:2])
        first.write_bytes(second.read_bytes())
    before = snapshot(store)
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None and snapshot(store) == before
    rows = {row.trial_number: row for row in shortlist.rows}
    shown, other = rows[3].nearby_placements, rows[4].nearby_placements
    assert shown is not None and shown.state == "failed" and "讀不回" in shown.reason and shown.points == ()
    assert other is not None and other.state == "done" and rows[3].refine_rank is not None


def test_stop_marker_between_finalists_stops_and_resumes_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=2)
    fake = search.FakeCompute(store, monkeypatch)

    def marking(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        yield from fake(jobs, workers)
        if fake.nearby_calls:
            store.refine_stop_path.touch()

    stopped = refine(store, marking)
    assert stopped.state == "interrupted" and fake.nearby_calls == [(3, OPEN)]
    assert nearby(stopped, 3).state == "done" and nearby(stopped, 4).state == "pending"
    again = search.FakeCompute(store, monkeypatch)
    status = refine(store, again)
    assert again.calls == again.real_calls == [] and again.nearby_calls == [(4, OPEN)]
    assert status.state == "done" and nearby(status, 3) == nearby(stopped, 3) and nearby(status, 4).state == "done"


@pytest.mark.parametrize("error", [UserStopped(), IdentityChanged("程式換過")])
def test_stop_and_changed_program_interrupt_inside_a_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """第二組算到一半停：第一組已經存好，續跑只補後兩組，仍是一次。"""
    store = pool(tmp_path, monkeypatch, ROWS, top_n=1)
    stopped = refine(store, search.FakeCompute(store, monkeypatch, nearby_error={(3, "spacing"): error}))
    assert stopped.state == "interrupted" and nearby(stopped, 3).state == "pending"
    again = search.FakeCompute(store, monkeypatch)
    assert nearby(refine(store, again), 3).state == "done" and again.nearby_calls == [(3, OPEN[1:])]


# ---- 以前的資料夾、報告與 01 清單 ----

def test_folder_refined_before_this_feature_reads_and_only_adds_attachments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=1)
    refine(store, search.FakeCompute(store, monkeypatch))
    path = store.path / "stage_one_refine.json"
    document = json.loads(path.read_bytes())
    for seat in document["results"]:
        assert ("nearby_placements" in seat) == ("early_reflections" in seat) == (seat["trial_number"] == 3)
        for name in ("nearby_placements", "early_reflections"):
            seat.pop(name, None)
    path.write_text(json.dumps(document))
    for extra in (*store.refine_dir.glob("refined-nearby-*"), *store.refine_dir.glob("refined-early-reflections-*")):
        extra.unlink()
    before = snapshot(store)
    old = StageOneRefineStatus.model_validate_json(path.read_bytes())
    assert json.loads(old.model_dump_json()) == document
    text = render_stage_one_text(build_stage_one_report(store))
    assert "附近 3 組擺位" not in text and "早反射" not in text and snapshot(store) == before
    again = search.FakeCompute(store, monkeypatch)
    status = refine(store, again)
    assert again.calls == again.real_calls == [] and again.nearby_calls == [(3, OPEN)] and nearby(status, 3).state == "done"


def test_old_single_score_folder_has_no_attachments_and_is_not_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.room_search import room_rows
    legacy = [(8, 1., 5., .5), (2, 2., 8., .6)]
    store = pool(tmp_path, monkeypatch, legacy, legacy=True)
    legacy_refined(store, monkeypatch, legacy)
    before = snapshot(store)
    rooms = room_rows(store.path)["rooms"]
    assert isinstance(rooms, list) and rooms
    assert all(room["nearby_placements"] is None and room["early_reflections"] is None for room in rooms)
    text = render_stage_one_text(build_stage_one_report(store))
    assert "附近 3 組擺位" not in text and "早反射" not in text and snapshot(store) == before
    fake = search.FakeCompute(store, monkeypatch)
    with pytest.raises(ValueError, match="只能讀"):
        refine(store, fake)
    assert snapshot(store) == before and fake.nearby_calls == []


def test_report_and_room_list_carry_both_reminders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui.room_search import room_rows
    store = pool(tmp_path, monkeypatch, ROWS, top_n=2)
    status = refine(store, search.FakeCompute(store, monkeypatch, nearby_unavailable=frozenset({(4, "spacing")})))
    text = render_stage_one_text(build_stage_one_report(store))
    summary = nearby(status, 3).summary
    assert summary is not None and summary.worst_change is not None
    worst = "／".join(f"{value:+.6f}" for value in summary.worst_change.values())
    for number, count in ((3, 3), (4, 2)):  # 細算那一段與入選清單各一行
        line = f"試算 {number}：附近 3 組擺位（{NOTICE}）：可估 {count}/3"
        assert text.count(line) == 2
        assert text.count(f"試算 {number}：早反射（{NOTICE}）：落在門窗上的一次反射 0 條") == 2
    assert text.count(f"可估 3/3；比原擺位最多變差（超低頻／中低頻／座位穩定度，負的是變好）{worst}") == 2
    assert "沒有數字的：喇叭間距：不可估" in text and "附近擺位另外花 1.500000 秒（2 間" in text
    rooms = room_rows(store.path)["rooms"]
    assert isinstance(rooms, list)
    seats_by = {seat.trial_number: seat for seat in status.results}
    for room in rooms:
        seat: RefinedSeat = seats_by[room["trial"]]
        assert seat.nearby_placements is not None and seat.early_reflections is not None
        assert room["nearby_placements"] == seat.nearby_placements.model_dump(mode="json")
        assert room["early_reflections"] == seat.early_reflections.model_dump(mode="json")
        assert room["nearby_placements"]["notice"] == room["early_reflections"]["notice"] == NOTICE


# ---- 連到外面的資料夾與檔案（#1993 第 1 輪）----

def _files(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def test_linked_refine_folder_gets_no_attachment_written_through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """細算資料夾整個換成連結：兩份附件都不讀、不算、不寫到外面；名次照舊，細算照常完成。"""
    from aosr.search.stage_one_nearby import nearby_record_path, run_nearby
    from aosr.search.stage_one_reflections import reflections_path, run_reflections
    store = pool(tmp_path, monkeypatch, ROWS, top_n=2)
    done = refine(store, search.FakeCompute(store, monkeypatch))
    outside = tmp_path / "outside"
    store.refine_dir.rename(outside)
    store.refine_dir.symlink_to(outside)
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None
    for row in shortlist.rows[:2]:
        assert row.nearby_placements is not None and row.nearby_placements.state == "failed"
        assert row.early_reflections is not None and row.early_reflections.state == "failed"
    for path in (nearby_record_path(store, 3), reflections_path(store, 3), *(store.path / str(point.result_file)
                 for point in nearby(done, 3).points)):
        path.unlink()
    before, fake = _files(outside), search.FakeCompute(store, monkeypatch)
    status = refine(store, fake)
    assert _files(outside) == before and fake.nearby_calls == []
    assert status.state == "done" and ranks(status) == ranks(done)
    for seat in status.results[:2]:
        assert seat.nearby_placements is not None and seat.nearby_placements.state == "failed"
        assert seat.early_reflections is not None and seat.early_reflections.state == "failed"
        for reason in (seat.nearby_placements.reason, seat.early_reflections.reason):
            assert "連結" in reason and str(tmp_path) not in reason
    shell = load_stage_one_result(store.refine_result_path(3))
    assert run_nearby(store, 3, fake, shell=shell, real=None, previous=None).state == "failed"
    assert run_reflections(store, 3).state == "failed" and _files(outside) == before


@pytest.mark.parametrize("name", ["refined-nearby-trial-000003.json", "refined-nearby-trial-000003-spacing.json",
                                  "refined-nearby-trial-000003-spacing-scheme.json", "refined-nearby-trial-000003-spacing.stderr"])
def test_linked_attachment_file_is_neither_read_nor_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    store = pool(tmp_path, monkeypatch, ROWS, top_n=2)
    done = refine(store, search.FakeCompute(store, monkeypatch))
    path, outside = store.refine_dir / name, tmp_path / "outside.json"
    outside.write_bytes(path.read_bytes() if path.exists() else b"outside")
    path.unlink(missing_ok=True)
    path.symlink_to(outside)
    (store.path / str(nearby(done, 3).points[1].result_file)).unlink()  # 缺一組，續跑會想重算
    if name.endswith("-spacing.json"):
        path.symlink_to(outside)
    before, fake = outside.read_bytes(), search.FakeCompute(store, monkeypatch)
    status = refine(store, fake)
    assert outside.read_bytes() == before and path.is_symlink() and fake.nearby_calls == []
    assert nearby(status, 3).state == "failed" and "連結" in nearby(status, 3).reason and nearby(status, 4) == nearby(done, 4)
    assert ranks(status) == ranks(done)


def test_search_folder_reached_through_a_link_still_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """使用者自己把整個搜尋資料夾放在連結後面再指過來：只管資料夾裡面有沒有往外連，不拒收。"""
    real = pool(tmp_path, monkeypatch, ROWS, top_n=1)
    (tmp_path / "entry").mkdir()
    (tmp_path / "entry" / real.search_id).symlink_to(real.path)
    store = SearchStore.open(tmp_path / "entry" / real.search_id)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    assert nearby(status, 3).state == "done"
    reflections = status.results[0].early_reflections
    assert reflections is not None and reflections.state == "done"


@pytest.mark.parametrize("lead", ["讀不到 ", "讀不到", "讀不到:"])
def test_reasons_never_carry_a_path_of_this_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lead: str) -> None:
    """路徑前面是空白、緊貼中文或冒號都要清掉。"""
    store = pool(tmp_path, monkeypatch, ROWS, top_n=1)
    broken = ComputeFailed(f"{lead}{store.refine_dir / 'x.json'}")
    status = refine(store, search.FakeCompute(store, monkeypatch, nearby_error={(3, "spacing"): broken}))
    text = nearby(status, 3).model_dump_json()
    assert "這一批沒算完" in text and str(tmp_path) not in text
    (store.path / nearby(status, 3).record_file).unlink()
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None and shortlist.rows[0].nearby_placements is not None
    assert "讀不回" in shortlist.rows[0].nearby_placements.reason and str(tmp_path) not in shortlist.rows[0].nearby_placements.reason
