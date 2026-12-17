"""#1989 第 1 輪審查 F1：改成三項並排以前的第一階段資料夾，有沒有計分列都只能讀；同情境的新資料夾照常接著算。

舊制只看帳本表頭認：表頭由考卷照當時的寫法手寫。空帳本、整場不合法、整場超時、整場不可估都沒有一列帶分數，
從列本身看不出是哪一制。房間、門窗、材料全是編的；求解用造數替身。
"""
from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.search import ledger
from aosr.search.run import CandidateJob, SearchStatus
from aosr.search.stage_one_report import build_stage_one_report, render_stage_one_text
from aosr.search.stage_one_worker import StageOneComputed, StageOneComputeFunction, StageOneTimedOut
from aosr.search.store import SearchIdentity, SearchStore
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as stage
from tests.engine._search_room_loop_cases import layout_for
from tests.engine._stage_one_refine_cases import doored_project, snapshot
from tests.engine.test_search_stage_one_pareto import make_store
from tests.engine.test_search_stage_one_refine import refine
from tests.engine.test_search_stage_one_time_limit_flow import TimingOutCompute

OUTCOMES: dict[str, set[str]] = {"empty": set(), "illegal": {"illegal"}, "timed_out": {"timed_out"}, "unassessed": {"excluded"}}
KINDS = list(OUTCOMES)
ALL = frozenset(range(50))
REFUSED = "單一合分"
HALF_MARKED = "沒有完整標明三項並排"
# 表頭首行的改法：前三種掛著第三版的版號、「幾項並排」那一格卻不是 3；沒有第四版；最後一種是舊制多帶了那一格。
MARKS: dict[str, tuple[dict[str, object], str]] = {
    "missing": ({}, HALF_MARKED), "two": ({"n_objectives": 2}, HALF_MARKED), "null": ({"n_objectives": None}, HALF_MARKED),
    "v4": ({"n_objectives": 3, "ledger_version": "aosr.search_ledger.v4"}, HALF_MARKED),
    "v2marked": ({"n_objectives": 3, "ledger_version": "aosr.search_ledger.v2"}, REFUSED)}


def _entry(store: SearchStore, compute: StageOneComputeFunction, *, resume: bool, batches: int | None = None) -> SearchStatus:
    """``batches`` 給了就在第幾批之後被砍：狀態停在進行中，帳本剛好留著那幾批。"""
    from aosr.search.stage_one_run import resume_stage_one_search, start_stage_one_search
    asked = 0

    def probe() -> SearchIdentity:
        nonlocal asked
        if asked == batches:
            raise search.Killed()
        asked += 1
        return store.identity
    entry = resume_stage_one_search if resume else start_stage_one_search
    return entry(store, compute=compute, probe=probe, registry_path=config_path("quality_targets.toml"),
        run_date=stage.run_kwargs()["run_date"], engine_version=store.identity.program_fingerprint)


def _compute(store: SearchStore, monkeypatch: pytest.MonkeyPatch, kind: str) -> StageOneComputeFunction:
    if kind == "timed_out":
        return TimingOutCompute(store, monkeypatch, slow=ALL)
    return search.FakeCompute(store, monkeypatch, unavailable=ALL if kind == "unassessed" else frozenset())


def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, *, finished: bool, old: bool) -> SearchStore:
    """沒有一列帶分數的第一階段資料夾；``old`` 只把第一行換成舊制表頭，其餘位元組跟新制那一份相同。"""
    # 整場不合法：門比搜得到的每一種層高都高。
    store = (make_store(tmp_path, doored_project(door_height=2.6), layout=layout_for(room_range={"Lz": {"low": 2.2, "high": 2.5}}), top_n=2)
             if kind == "illegal" else make_store(tmp_path, stage.scheme(), top_n=2))
    if kind == "empty" and finished:
        ledger.create_for(store)
        store.status_path.write_text(SearchStatus(state="budget_exhausted").model_dump_json(), encoding="utf-8")
    elif finished:
        assert _entry(store, _compute(store, monkeypatch, kind), resume=False).state == "budget_exhausted"
    else:
        with pytest.raises(search.Killed):
            _entry(store, _compute(store, monkeypatch, kind), resume=False, batches=0 if kind == "empty" else 2)
    rows = ledger.read_for(store).rows
    assert {row.outcome for row in rows} == OUTCOMES[kind] and len(rows) == (0 if kind == "empty" else 9 if finished else 6)
    if old:
        search.make_old_ledger(store)
    return store


def _outer(store: SearchStore, compute: StageOneComputeFunction) -> SearchStatus:
    from aosr.search.stage_one_outer import auto_stage_one_search
    return auto_stage_one_search(store, compute=compute, refine_compute=compute, probe=lambda: store.identity,
        registry_path=config_path("quality_targets.toml"), run_date=stage.run_kwargs()["run_date"],
        engine_version=store.identity.program_fingerprint)


def _command(store: SearchStore, command: str, cache: Path) -> int:
    """命令列真入口；求解與入選後檢查的子行程都不准開。"""
    from aosr.search import cli
    extra = [] if command == "resume" else ["--modal-cache-dir", str(cache)]
    return cli.main([command, str(store.path), "--engine-commit", "test", *extra],
                    compute_factory=lambda *a: forbidden, modal_runner=("must-not-run",))


def forbidden(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed | StageOneTimedOut]:
    pytest.fail("舊資料夾不准送算")
    yield


# ---- 舊制：拒收，一個位元組都不動 ----

@pytest.mark.parametrize("kind", KINDS)
def test_old_unranked_folder_is_not_resumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    store = folder(tmp_path, monkeypatch, kind, finished=False, old=True)
    before = snapshot(store)
    with pytest.raises(ValueError, match=REFUSED):
        _entry(store, _compute(store, monkeypatch, kind), resume=True)
    assert snapshot(store) == before


@pytest.mark.parametrize("kind", KINDS)
def test_old_unranked_folder_is_not_refined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    store = folder(tmp_path, monkeypatch, kind, finished=True, old=True)
    before = snapshot(store)
    with pytest.raises(ValueError, match=REFUSED):
        refine(store, search.FakeCompute(store, monkeypatch))
    assert snapshot(store) == before


@pytest.mark.parametrize("finished", [False, True], ids=["searching", "searched"])
@pytest.mark.parametrize("kind", KINDS)
def test_old_unranked_folder_is_not_carried_on_by_the_outer_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
                                                                finished: bool) -> None:
    """自動外圈先接搜尋、再接細算：兩邊都撞同一道拒收，也不另寫結論。"""
    store = folder(tmp_path, monkeypatch, kind, finished=finished, old=True)
    before = snapshot(store)
    with pytest.raises(ValueError, match=REFUSED):
        _outer(store, _compute(store, monkeypatch, kind))
    assert snapshot(store) == before


@pytest.mark.parametrize("command", ["resume", "refine", "auto"])
@pytest.mark.parametrize("kind", [*KINDS, "scored"])
def test_command_line_refuses_old_folder_without_touching_the_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str], kind: str, command: str) -> None:
    """命令列的共用錯誤出口會把「進行中」改寫成「失敗」；舊制拒收不准走那一條。"""
    from aosr.search import cli
    store = folder(tmp_path, monkeypatch, "empty" if kind == "scored" else kind, finished=command == "refine", old=True)
    if kind == "scored":  # 有合分的舊資料夾走同一道
        row = {"batch_index": 0, "trial_number": 0,
            "unit_params_hex": dict.fromkeys(("front_distance", "spacing", "listening_distance"), (.5).hex()),
            "params_m": {"front_distance": .5, "spacing": 1., "listening_distance": 2.}, "outcome": "scored", "score": 1.5,
            "reason": None, "violation_m": None, "seconds": .25, "result_file": f"candidates/trial-{0:06d}.json"}
        with store.ledger_path.open("ab") as handle:
            handle.write((json.dumps(row) + "\n").encode())
        assert [item.score for item in ledger.read_for(store).rows] == [1.5]
    monkeypatch.setattr(cli, "_identity", lambda *a: store.identity)
    before = snapshot(store)
    code = _command(store, command, tmp_path / "cache")
    assert code == 1 and REFUSED in capsys.readouterr().err
    assert snapshot(store) == before


@pytest.mark.parametrize("damage", ["row", "snapshot", "three-scores"])
def test_old_header_is_enough_to_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    """表頭是舊制就拒收，不必先讀得通後面：壞列、表頭對不上快照、沒標記卻寫著三項，都不准先把狀態改成中斷。"""
    store = folder(tmp_path, monkeypatch, "unassessed", finished=False, old=True)
    lines = store.ledger_path.read_bytes().splitlines(keepends=True)
    if damage == "row":
        lines[2] = b"{broken\n"
    elif damage == "snapshot":
        lines[0] = (json.dumps(json.loads(lines[0]) | {"settings_fingerprint": "0" * 64}) + "\n").encode()
    else:
        lines[1] = (json.dumps(json.loads(lines[1]) | {"outcome": "scored", "reason": None, "scores": [1., 2., 3.]}) + "\n").encode()
    store.ledger_path.write_bytes(b"".join(lines))
    before = snapshot(store)
    with pytest.raises(ValueError, match=REFUSED):
        _entry(store, _compute(store, monkeypatch, "unassessed"), resume=True)
    assert snapshot(store) == before


@pytest.mark.parametrize("mark", MARKS)
@pytest.mark.parametrize("entry", ["resume", "refine", "outer", "cli-resume", "cli-refine", "cli-auto"])
def test_half_marked_folder_is_refused_before_any_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str], mark: str, entry: str) -> None:
    """版號與「幾項並排」兩格沒有同時對上就不是新制：每個入口都先拒收，不准把進行中改寫成中斷再報。"""
    from aosr.search import cli
    store = folder(tmp_path, monkeypatch, "empty", finished=entry.endswith("refine"), old=False)
    document = json.loads(store.ledger_path.read_bytes())
    assert document.pop("n_objectives") == 3
    change, refused = MARKS[mark]
    store.ledger_path.write_text(json.dumps(document | change) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_identity", lambda *a: store.identity)
    before = snapshot(store)
    if entry.startswith("cli-"):
        assert _command(store, entry.removeprefix("cli-"), tmp_path / "cache") == 1
        assert refused in capsys.readouterr().err
    else:
        with pytest.raises(ValueError, match=refused):
            if entry == "refine":
                refine(store, forbidden)
            elif entry == "outer":
                _outer(store, forbidden)
            else:
                _entry(store, forbidden, resume=True)
    assert snapshot(store) == before


@pytest.mark.parametrize("command", [False, True], ids=["outer", "cli-auto"])
@pytest.mark.parametrize("state", ["no-refine", "refined", "search-stop-marker", "refine-stop-marker"])
def test_old_folder_is_refused_before_the_outer_loop_concludes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str], state: str, command: bool) -> None:
    """外圈看到「已經停了」就直接寫結論、不必續跑或細算；舊制要擋在那之前，已細算完成的也不准走到入選後檢查。"""
    from aosr.search import cli, stage_one_post_check
    if state == "no-refine":
        store = make_store(tmp_path, stage.scheme())
        assert _entry(store, _compute(store, monkeypatch, "unassessed"), resume=False).state == "budget_exhausted"
    else:
        store = folder(tmp_path, monkeypatch, "unassessed", finished=state == "refined", old=False)
    if state == "refined":
        assert refine(store, search.FakeCompute(store, monkeypatch)).state == "done"
    elif state != "no-refine":
        (store.stop_path if state == "search-stop-marker" else store.refine_stop_path).touch()
    search.make_old_ledger(store)
    monkeypatch.setattr(cli, "_identity", lambda *a: store.identity)
    checked: list[object] = []
    monkeypatch.setattr(stage_one_post_check, "run_stage_one_post_check", lambda *a, **k: checked.append(a))
    before = snapshot(store)
    if command:
        code = _command(store, "auto", tmp_path / "cache")
        assert not checked, "舊資料夾走進了入選後檢查"
        assert code == 1 and REFUSED in capsys.readouterr().err
    else:
        with pytest.raises(ValueError, match=REFUSED):
            _outer(store, forbidden)
    assert snapshot(store) == before


def test_marked_folder_with_a_broken_row_is_still_interrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只提早核首行那兩格：新制資料夾後面的列壞了，照舊由接續那一道標成中斷。"""
    store = folder(tmp_path, monkeypatch, "unassessed", finished=False, old=False)
    lines = store.ledger_path.read_bytes().splitlines(keepends=True)
    store.ledger_path.write_bytes(b"".join([*lines[:2], b"{broken\n", *lines[3:]]))
    status = _entry(store, forbidden, resume=True)
    assert status.state == "interrupted" and "corrupt ledger line 3" in status.message
    assert SearchStatus.model_validate_json(store.status_path.read_bytes()).state == "interrupted"


# ---- 舊制：照樣讀得回，而且認得出是舊的 ----

@pytest.mark.parametrize("kind", KINDS)
def test_report_knows_an_old_folder_without_a_single_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """舊資料夾用使用者原本的牆、印合分；不准因為沒有計分列就標成三項並排、牆寫成空殼。"""
    from aosr.reporting.stage_one_result import wall_assumption_text
    store = folder(tmp_path, monkeypatch, kind, finished=True, old=True)
    before = snapshot(store)
    report = build_stage_one_report(store)
    text = render_stage_one_text(report)
    assert report.single_score and report.wall_text == wall_assumption_text(store.project)
    heading = next(line for line in text.splitlines() if line.startswith("名次｜試算編號｜"))
    assert heading.endswith("合分") and "帕累托" not in heading
    assert snapshot(store) == before


# ---- 新制：同樣沒有一題有分數，照常接著算 ----

def test_new_folder_header_says_three_objectives(tmp_path: Path) -> None:
    """新表頭＝舊表頭換版號、一律記量名、多記「幾項並排」；其他每一格照舊。"""
    for name, layout in (("fixed", None), ("rooms", layout_for())):
        store = make_store(tmp_path / name, stage.scheme(), layout=layout)
        ledger.create_for(store)
        found = json.loads(store.ledger_path.read_bytes())
        assert found.pop("n_objectives") == 3 and found.pop("ledger_version") == "aosr.search_ledger.v3"
        assert found.pop("meter_quantities")[:3] == ["front_distance", "spacing", "listening_distance"]
        old = json.loads(search.old_header_line(store))
        assert found == {key: value for key, value in old.items() if key not in ("ledger_version", "meter_quantities")}


@pytest.mark.parametrize("change", [{"n_objectives": 2}, {"n_objectives": None}, {"ledger_version": "aosr.search_ledger.v2"}])
def test_half_marked_header_is_refused(tmp_path: Path, change: dict[str, object]) -> None:
    store = make_store(tmp_path, stage.scheme())
    ledger.create_for(store)
    document = json.loads(store.ledger_path.read_bytes())
    assert document["n_objectives"] == 3
    store.ledger_path.write_text(json.dumps(document | change) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ledger.read_for(store)


@pytest.mark.parametrize("kind", KINDS)
def test_new_unranked_folder_resumes_and_refines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    store = folder(tmp_path, monkeypatch, kind, finished=False, old=False)
    status = _entry(store, _compute(store, monkeypatch, kind), resume=True)
    assert status.state == "budget_exhausted" and status.asked == 9
    rows = ledger.read_for(store).rows
    assert sorted(row.trial_number for row in rows) == list(range(9))
    done = refine(store, search.FakeCompute(store, monkeypatch))
    assert done.state == "done" and done.selection.actual_top_n == (2 if kind == "empty" else 0)
    assert not build_stage_one_report(store).single_score
