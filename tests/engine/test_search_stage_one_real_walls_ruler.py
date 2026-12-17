"""#1989 第 1 輪審查 F2：真牆對照要跟那一席的空殼驗證結果用同一把三項尺；讀取、沿用、新算三處都查。

只有三項尺的設定指紋不同、數字一模一樣的檔也不准並列；查到異尺只動那一席的真牆欄，席次、名次、前緣一律不變。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.reporting.stage_one_result import load_stage_one_result, save_stage_one_result
from aosr.search.stage_one_real_walls import RealWallsCheck
from aosr.search.stage_one_refine_record import StageOneRefineStatus
from aosr.search.stage_one_report import build_stage_one_report, render_stage_one_text
from aosr.search.stage_one_shortlist import ShortlistRow, stage_one_shortlist
from aosr.search.store import SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine.test_search_stage_one_pareto import refined_store
from tests.engine.test_search_stage_one_refine import refine

RULER = "三項低頻尺"


def ranks(status: StageOneRefineStatus) -> list[tuple[object, ...]]:
    return [(seat.trial_number, seat.state, seat.axes, seat.refine_rank, seat.pareto_layer, seat.pareto_front) for seat in status.results]


def first(status: StageOneRefineStatus) -> int:
    return next(seat.trial_number for seat in status.results if seat.refine_rank == 1)


def real(status: StageOneRefineStatus, number: int) -> RealWallsCheck:
    check = next(seat.real_walls for seat in status.results if seat.trial_number == number)
    assert check is not None
    return check


def swap_ruler(path: Path) -> None:
    """只換設定指紋、分數照同一份量測重建：三項數字逐位不變，檔本身讀得回。"""
    before = load_stage_one_result(path)
    save_stage_one_result(search.other_ruler_result(before), path)
    after = load_stage_one_result(path)
    assert after.three_axis is not None and before.three_axis is not None
    assert after.three_axis.axis_low == before.three_axis.axis_low
    assert after.three_axis.settings_fingerprint != before.three_axis.settings_fingerprint


def shown(store: SearchStore, number: int) -> ShortlistRow:
    shortlist = stage_one_shortlist(store)
    assert shortlist is not None
    return next(row for row in shortlist.rows if row.trial_number == number)


def same_ruler(store: SearchStore, number: int, path: Path) -> bool:
    ours, shell = (load_stage_one_result(item).three_axis_settings for item in (path, store.refine_result_path(number)))
    assert ours is not None and shell is not None
    return ours.fingerprint == shell.fingerprint


@pytest.mark.parametrize("state", ["scored", "unassessed"])
def test_other_ruler_file_is_not_shown_next_to_the_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    control_store = refined_store(tmp_path / "control", monkeypatch)
    target = first(refine(control_store, search.FakeCompute(control_store, monkeypatch)))
    store = refined_store(tmp_path / "case", monkeypatch)
    status = refine(store, search.FakeCompute(store, monkeypatch,
        real_unavailable=frozenset({target}) if state == "unassessed" else frozenset()))
    assert real(status, target).state == state
    before = shown(store, target)
    swap_ruler(store.path / real(status, target).result_file)
    row = shown(store, target)
    assert row.real_walls is not None and row.real_walls.state == "failed" and row.real_walls.axes is None
    assert RULER in row.real_walls.reason
    # 空殼那一份照舊：席次、名次、三項、第幾層都沒有動。
    assert (row.is_top_n, row.state, row.search_rank, row.refine_rank, row.values) == (
        before.is_top_n, before.state, before.search_rank, before.refine_rank, before.values)
    assert row.is_top_n and row.refine_rank == 1 and row.values is not None and row.values.pareto_layer == 1
    # 網頁清單、命令列清單、細算報告三處讀同一道核對。
    lines = [line for line in render_stage_one_text(build_stage_one_report(store)).splitlines() if f"試算 {target}｜" in line]
    assert sum(RULER in line for line in lines) == 2


def test_refine_again_recomputes_the_other_ruler_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = refined_store(tmp_path, monkeypatch)
    done = refine(store, search.FakeCompute(store, monkeypatch))
    target = first(done)
    path = store.path / real(done, target).result_file
    swap_ruler(path)
    again = search.FakeCompute(store, monkeypatch)
    status = refine(store, again)
    assert again.calls == [] and again.real_calls == [target]  # 只重算那一間
    assert same_ruler(store, target, path) and real(status, target).state == "scored"
    assert ranks(status) == ranks(done)
    check = shown(store, target).real_walls
    assert check is not None and check.state == "scored"


def test_newly_computed_other_ruler_marks_only_that_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """新算出來還是異尺：那一欄寫明原因，不重試、不中斷整場，下次重跑也不會被當成可以沿用。"""
    control_store = refined_store(tmp_path / "control", monkeypatch)
    control = refine(control_store, search.FakeCompute(control_store, monkeypatch))
    target = first(control)
    store = refined_store(tmp_path / "case", monkeypatch)
    status = refine(store, search.FakeCompute(store, monkeypatch, real_other_ruler=frozenset({target})))
    assert status.state == "done" and ranks(status) == ranks(control)
    check = real(status, target)
    assert check.state == "failed" and check.axes is None and RULER in check.reason
    others = [seat.real_walls for seat in status.results if seat.real_walls is not None and seat.trial_number != target]
    assert len(others) == 4 and all(item.state == "scored" for item in others)
    again = search.FakeCompute(store, monkeypatch)
    repaired = refine(store, again)
    assert again.real_calls == [target] and real(repaired, target).state == "scored" and ranks(repaired) == ranks(control)


def test_different_walls_are_not_a_ruler_difference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """對照組：真牆跟空殼的牆面假設本來就不同，不准因此判成不可比。"""
    store = refined_store(tmp_path, monkeypatch)
    status = refine(store, search.FakeCompute(store, monkeypatch))
    top = [seat for seat in status.results if seat.real_walls is not None]
    assert len(top) == 5
    for seat in top:
        path = store.path / real(status, seat.trial_number).result_file
        assert load_stage_one_result(path).scheme.scene.surface_zones_by_wall is not None
        assert same_ruler(store, seat.trial_number, path)
        check = shown(store, seat.trial_number).real_walls
        assert check is not None and check.state == "scored"
