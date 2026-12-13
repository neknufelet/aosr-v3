"""02 搜擺位的進度與紀錄（#1872、#1868、#1832），使用已存結果，不開真正的計算。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.gui.search_exec import Chain
from aosr.gui.search_jobs import SearchJobs
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.result import SchemeResult, save_result
from aosr.search import ledger
from aosr.search.outer import conclude
from aosr.search.outer_status import OuterConclusion
from aosr.search.run import RefineStatus, SearchStatus, State
from aosr.search.settings import SearchSettings
from aosr.search.store import SearchStore, candidate_name
from tests.engine._gui_best_cases import best_result as best_result, search_origin
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve, _tick
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, _body, _finish, _folder, _jobs

BANNED = re.compile(r"json|ledger|讀不到|外圈|服務不見|停止訊號|到這一跑|行程|帳本|狀態檔|離開碼|指紋|物理改過|評分：|跟現在相同|命令列|\.3dm|\.dae|[A-Za-z]{2,}")
ALLOWED = {"AOSR", "Florian", "Hz", "dB", "mm", "m²", "RFZ"}


def _plain(page: Page) -> None:
    # 方案名稱來自測試資料，禁字檢查針對介面顯示的產品文字。
    assert set(BANNED.findall(page.locator("body").inner_text())) <= ALLOWED | {NAME}


def _image(page: Page, name: str) -> None:
    if target := os.environ.get("AOSR_02_SHOTS"):
        page.set_viewport_size({"width": 1440, "height": 900})
        page.screenshot(path=Path(target) / f"02-{name}.png")


def _start(data: Path, launcher: FakeLauncher, result: SchemeResult, *, streak: int, phase: str) -> str:
    jobs = _jobs(data, launcher)
    job_id = cast(str, jobs.start(NAME, _body() | {"budget": 150})["job_id"])
    fingerprint = calculation_fingerprint(capabilities_path=jobs.capabilities)
    store = SearchStore.open(_folder(jobs, job_id, program_fingerprint=fingerprint))
    state: State = "budget_exhausted" if phase == "done" else "running"
    done = {"live": 86, "done": 150, "interrupted": 63}[phase]
    best = done - streak - 1
    book = ledger.create_for(store)
    for trial in range(done):
        params = {"front_distance": 0.92 + (trial % 5) / 10, "spacing": 2.30, "listening_distance": 2.35}
        # 分數先下降，再留一段較差的嘗試。只有畫面要顯示的第一名需要真的曲線。
        score = 0.412 + (best - trial) / 200 if trial <= best else 0.46 + (trial % 9) / 100
        book.append(ledger.LedgerRow(
            batch_index=trial // 10, trial_number=trial, unit_params_hex={key: (0.5).hex() for key in params},
            params_m=params, outcome="scored", score=score, reason=None, violation_m=None,
            seconds=1.0, result_file=candidate_name(trial),
        ))
    save_result(result.model_copy(update={"origin": search_origin(store.search_id, best)}), store.candidate_path(best))
    if phase != "interrupted":
        save_result(result.model_copy(update={"origin": search_origin(store.search_id, "baseline")}), store.baseline_path)
    status = SearchStatus(state=state, asked=done, computed=done, best_trial=best, best_score=0.412, streak=streak,
                          search_seconds={1: 1440.0}, timed_from_start=True)
    store.status_path.write_text(status.model_dump_json(), encoding="utf-8")
    if phase != "live":
        launcher.active.clear()
    if phase == "done":
        conclude(store, status, "feedback_blocked_by_budget")
        _finish(jobs, job_id, 0, start=0, auto=0)
    return job_id


@pytest.mark.parametrize(("phase", "streak", "heading", "verdict", "shot"), [
    ("live", 29, "搜擺位中", "還在變好", "search"),
    ("live", 30, "搜擺位中", "看起來收斂了", "search-settled"),
    ("done", 30, "跑完了", "收斂了", "search-done"),
    ("interrupted", 29, "跑到一半停了", "停的時候還在變好", "search-stopped"),
])
def test_progress_precedes_the_best_placement_and_curve(
    browser: Browser, tmp_path: Path, best_result: SchemeResult, phase: str, streak: int,
    heading: str, verdict: str, shot: str,
) -> None:
    launcher = FakeLauncher()
    _start(tmp_path, launcher, best_result, streak=streak, phase=phase)
    with _serve(tmp_path, launcher) as base, _open(browser, f"{base}/search-start?scheme={NAME}", viewport_width=1440) as watched:
        page = watched.page
        progress = page.get_by_role("region", name="搜尋進度與收斂")
        expect(progress).to_contain_text(heading)
        expect(progress).to_contain_text(verdict)
        expect(progress).to_contain_text(f"連續 {streak} 題沒變好")
        expect(progress.get_by_role("progressbar")).to_have_attribute("max", "150")
        if streak == 29:
            expect(progress).not_to_contain_text("看起來收斂了")
        if phase == "live":
            expect(progress.get_by_role("button", name="停止", exact=True)).to_be_visible()
        room = page.get_by_role("img", name=re.compile("房間 3D"))
        curve = page.get_by_role("img", name=re.compile("頻率曲線"))
        for picture in (room, curve):
            expect(picture).to_be_visible()
        expected_speakers = best_result.scheme.model_dump(mode="json")["speakers"]
        assert page.evaluate("window.room3dScheme()?.speakers") == expected_speakers
        labels = page.evaluate("""() => {
            const ctx = document.getElementById("room-3d").getContext("2d"), original = ctx.fillText, labels = [];
            ctx.fillText = (label, ...args) => { labels.push(label); original.call(ctx, label, ...args); };
            try { window.drawRoom3d(); }
            finally { ctx.fillText = original; }
            return labels;
        }""")
        assert {"左", "右"} <= set(labels)
        assert all(not BANNED.search(label) for label in labels)
        expect(progress.get_by_role("img", name=re.compile("收斂"))).to_be_visible()
        top_box, room_box, curve_box = (item.bounding_box() for item in (progress, room, curve))
        assert top_box and room_box and curve_box
        assert top_box["y"] + top_box["height"] <= min(room_box["y"], curve_box["y"])
        assert room_box["x"] + room_box["width"] <= curve_box["x"]
        assert abs(room_box["y"] - curve_box["y"]) <= 4
        assert not watched.page_errors
        _plain(page)
        _image(page, shot)


def test_history_rows_open_the_right_run_and_resume_the_same_folder(
    browser: Browser, tmp_path: Path, best_result: SchemeResult,
) -> None:
    launcher = FakeLauncher()
    first = _start(tmp_path, launcher, best_result, streak=30, phase="done")
    second = _start(tmp_path, launcher, best_result, streak=29, phase="interrupted")
    second_folder = tmp_path / "searches" / (tmp_path / "search-jobs" / second / "search.id").read_text(encoding="utf-8").strip()
    with _serve(tmp_path, launcher) as base, _open(browser, f"{base}/search-start?scheme={NAME}", viewport_width=1440) as watched:
        page = watched.page
        page.get_by_role("link", name="搜過的紀錄").click()
        expect(page.get_by_role("heading", name="搜過的紀錄")).to_be_visible()
        rows = page.get_by_role("row").filter(has=page.get_by_role("link", name="看結果"))
        expect(rows).to_have_count(2)
        stopped, done = rows.nth(0), rows.nth(1)
        expect(stopped).to_contain_text("跑到一半停了")
        expect(done).to_contain_text("跑完了")
        expect(done.get_by_role("link", name="重新開一次")).to_be_visible()
        expect(done.get_by_role("button", name="接著跑")).to_have_count(0)
        expect(stopped.locator("details")).not_to_have_attribute("open", "")
        _plain(page)
        _image(page, "runs")
        done.get_by_role("link", name="看結果").click()
        expect(page).to_have_url(re.compile(first))
        expect(page.get_by_role("region", name="搜尋進度與收斂")).to_contain_text("跑完了")
        page.go_back()
        with page.expect_response(lambda response: response.request.method == "POST" and response.url.endswith(f"/{second}/resume")) as sent:
            page.get_by_role("button", name="接著跑").click()
        assert sent.value.ok, sent.value.text()
        expect(page.get_by_role("region", name="搜尋進度與收斂")).to_contain_text("搜擺位中")
        _, argv, _, _ = launcher.launched[-1]
        chain = Chain.model_validate_json(Path(argv[3]).read_text(encoding="utf-8"))
        assert len(chain.steps) == 1 and chain.steps[0].name == "auto"
        assert chain.steps[0].argv[-1] == chain.folder
        assert chain.folder == str(second_folder)


@pytest.mark.parametrize(("state", "reason", "resumable"), [
    ("failed", "這次計算遇到問題", False),
    ("stopped", "你按了停止", False),
    ("interrupted", "計算意外中斷了", True),
    ("interrupted_without_snapshot", "計算意外中斷了", False),
])
def test_resume_action_matches_the_run_state_and_eligibility(
    browser: Browser, tmp_path: Path, best_result: SchemeResult, state: str, reason: str, resumable: bool,
) -> None:
    launcher = FakeLauncher()
    phase = "live" if state == "stopped" else "interrupted"
    job_id = _start(tmp_path, launcher, best_result, streak=29, phase=phase)
    jobs = _jobs(tmp_path, launcher)
    folder = jobs.folder(jobs._job(job_id))
    assert folder is not None
    if state == "failed":
        _finish(jobs, job_id, 0, start=0, auto=1)
    elif state == "stopped":
        jobs.stop(job_id)
        launcher.active.clear()
    elif state == "interrupted_without_snapshot":
        SearchStore.open(folder).stop_path.touch()
    expected_state = state.removesuffix("_without_snapshot")
    with _serve(tmp_path, launcher) as base, _open(browser, f"{base}/search-start/runs") as watched:
        page = watched.page
        view = page.request.get(f"{base}/api/search-jobs/{job_id}").json()
        assert view["state"] == expected_state
        assert view["actions"]["resume"] is resumable
        row = page.get_by_role("row").filter(has_text=reason)
        expect(row).to_be_visible()
        history_button = row.get_by_role("button", name="接著跑").is_visible()
        row.get_by_role("link", name="看結果").click()
        progress = page.get_by_role("region", name="搜尋進度與收斂")
        expect(progress).to_contain_text(reason)
        result_button = progress.get_by_role("button", name="接著跑").is_visible()
        assert (history_button, result_button) == (resumable, resumable)


def _independent_store(jobs: SearchJobs, job_id: str) -> SearchStore:
    folder = jobs.folder(jobs._job(job_id))
    assert folder is not None
    linked = SearchStore.open(folder)
    settings = SearchSettings.model_validate(linked.settings.model_dump(mode="json") | {
        "refine": {"budget": 4, "convergence_run": 2},
    })
    return SearchStore.create(jobs.searches, project=linked.project, settings=settings,
                              identity=linked.identity, versions={"python": "t", "optuna": "t", "numpy": "t"})


@pytest.mark.parametrize(("refine", "conclusion", "expected"), [
    (RefineStatus(state="failed"), None, "失敗了"),
    (RefineStatus(state="interrupted"), "refine_interrupted", "計算意外中斷了"),
    (RefineStatus(state="stopped", stop_reason="user_stopped"), None, "你按了停止"),
    (RefineStatus(state="running"), "complete", "計算意外中斷了"),
    (RefineStatus(state="stopped", stop_reason="stable", best=0), "complete", "跑完了"),
])
def test_saved_run_title_uses_the_current_round_outcome(
    browser: Browser, tmp_path: Path, best_result: SchemeResult, refine: RefineStatus,
    conclusion: OuterConclusion | None, expected: str,
) -> None:
    launcher = FakeLauncher()
    job_id = _start(tmp_path, launcher, best_result, streak=30, phase="done")
    store = _independent_store(_jobs(tmp_path, launcher), job_id)
    status = SearchStatus(state="budget_exhausted", asked=150, refine=refine)
    if conclusion == "complete" and refine.state == "running":
        old_status = SearchStatus(state="converged", refine=RefineStatus(state="stopped", stop_reason="stable"))
        status = status.model_copy(update={"outer": conclude(store, old_status, conclusion).outer})
    elif conclusion:
        status = conclude(store, status, conclusion)
    store.status_path.write_text(status.model_dump_json(), encoding="utf-8")
    with _serve(tmp_path, launcher) as base, _open(browser, f"{base}/search-start?scheme={NAME}&saved={store.search_id}") as watched:
        expect(watched.page.get_by_role("region", name="搜尋進度與收斂")).to_contain_text(expected)


def test_history_isolates_a_job_missing_a_required_field(
    browser: Browser, tmp_path: Path, best_result: SchemeResult,
) -> None:
    launcher = FakeLauncher()
    good = _start(tmp_path, launcher, best_result, streak=30, phase="done")
    bad = _start(tmp_path, launcher, best_result, streak=29, phase="interrupted")
    path = tmp_path / "search-jobs" / bad / "job.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["stage_one"]
    path.write_text(json.dumps(document), encoding="utf-8")
    with _serve(tmp_path, launcher) as base, _open(browser, f"{base}/search-start/runs") as watched:
        page = watched.page
        for api in ("placement-runs", "search-jobs"):
            response = page.request.get(f"{base}/api/{api}")
            assert response.status == 200, response.text()
        expect(page.locator("tbody tr")).to_have_count(2)
        broken = page.get_by_role("row").filter(has_text="暫時無法顯示")
        expect(broken).to_be_visible()
        expect(broken.get_by_role("button", name="接著跑")).to_have_count(0)
        page.get_by_role("row").filter(has_text="跑完了").get_by_role("link", name="看結果").click()
        expect(page).to_have_url(re.compile(good))
        expect(page.get_by_role("img", name=re.compile("頻率曲線"))).to_be_visible()
        assert not watched.failed_responses


@pytest.mark.parametrize("missing", ["candidate", "pairs"])
def test_a_saved_candidate_missing_required_data_does_not_break_another_run(
    browser: Browser, tmp_path: Path, best_result: SchemeResult, missing: str,
) -> None:
    launcher = FakeLauncher()
    good = _start(tmp_path, launcher, best_result, streak=30, phase="done")
    jobs = _jobs(tmp_path, launcher)
    store = _independent_store(jobs, good)
    folder = jobs.folder(jobs._job(good))
    assert folder is not None
    original = SearchStore.open(folder)
    status = SearchStatus.model_validate_json(original.status_path.read_bytes())
    trial = status.best_trial
    assert trial is not None
    store.status_path.write_text(status.model_dump_json(), encoding="utf-8")
    store.ledger_path.write_bytes(original.ledger_path.read_bytes())
    document = best_result.model_copy(update={"origin": search_origin(store.search_id, trial)}).model_dump(mode="json")
    del document[missing]
    store.candidate_path(trial).parent.mkdir(exist_ok=True)
    store.candidate_path(trial).write_text(json.dumps(document), encoding="utf-8")
    with _serve(tmp_path, launcher) as base, _open(browser, f"{base}/search-start/runs") as watched:
        page = watched.page
        good_link = page.locator(f'a[href*="run={good}"]')
        bad_link = page.locator(f'a[href*="saved={store.search_id}"]')
        expect(good_link).to_be_visible()
        expect(bad_link).to_be_visible()
        with page.expect_response(re.compile(rf"/placements/search-{trial}$")) as loaded:
            bad_link.click()
        assert loaded.value.status == 200
        expect(page.locator("#pr-room-empty")).to_be_visible()
        expect(page.locator("#pr-room-empty")).to_contain_text("暫時無法顯示")
        page.go_back()
        good_link.click()
        expect(page.get_by_role("img", name=re.compile("頻率曲線"))).to_be_visible()
        assert not watched.failed_responses


def test_missing_placement_curve_is_a_quiet_message_with_details_closed(
    browser: Browser, tmp_path: Path, best_result: SchemeResult,
) -> None:
    launcher = FakeLauncher()
    _start(tmp_path, launcher, best_result, streak=29, phase="live")
    with _serve(tmp_path, launcher) as base, _open(browser, f"{base}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.get_by_role("img", name=re.compile("頻率曲線"))).to_be_visible()
        for path in tmp_path.glob("searches/*/candidates/*"):
            path.unlink()
        _tick(page)
        message = page.get_by_text("這一次沒有存下頻率曲線")
        expect(message).to_be_visible()
        assert message.evaluate("node => getComputedStyle(node).color") == page.locator("#pr-reason").evaluate(
            "node => getComputedStyle(node).color"
        )
        expect(page.locator("#run-log")).not_to_have_attribute("open", "")
        _plain(page)
