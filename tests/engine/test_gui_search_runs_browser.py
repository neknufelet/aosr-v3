"""02 搜擺位的進度與紀錄（#1872、#1868、#1832），使用已存結果，不開真正的計算。"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.gui.search_exec import Chain
from aosr.reporting.result import SchemeResult, save_result
from aosr.search import ledger
from aosr.search.outer import conclude
from aosr.search.run import SearchStatus, State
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
    store = SearchStore.open(_folder(jobs, job_id))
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
