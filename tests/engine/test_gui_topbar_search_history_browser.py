"""頂列共用搜尋清單，用假的搜尋和方案驗證四頁與操作。"""
from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve, _shot
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_nav_running_browser import JOB, NAME, _answer, _data, _job, _listing


def _check_every_step(page: Page, base: str) -> None:
    position = None
    for path in (f"/?scheme={NAME}", f"/?step=03&scheme={NAME}", f"/?step=04&scheme={NAME}",
                 f"/search-start?scheme={NAME}"):
        page.goto(base + path)
        button = page.get_by_role("button", name="搜過的搜尋")
        expect(button).to_contain_text("・1 筆在跑")
        expect(page.locator("#top-running")).to_have_count(0)
        box = button.bounding_box()
        assert box is not None
        point = (box["x"], box["y"])
        assert position is None or position == point
        position = point
        button.click()
        expect(page.locator("#search-history-panel .history-row:visible")).to_have_count(3)
        expect(page.locator("#search-history-panel .history-name:visible")).to_have_text([NAME, "finished", "paused"])
        page.keyboard.press("Escape")
        expect(button).to_have_attribute("aria-expanded", "false")
        expect(button).to_be_focused()


def test_search_history_on_every_step(browser: Browser, tmp_path: Path) -> None:
    running = _job() | {"created_at": 1796994900, "search_url": "/searches/running"}
    done = _job("done", scheme="finished") | {
        "job_id": "done", "created_at": 1796968920, "refine_best": 0, "actions": {"select": True},
        "search_url": "/searches/done",
    }
    stopped = _job("interrupted", scheme="paused") | {
        "job_id": "paused", "created_at": 1796913600, "actions": {"resume": True},
    }
    failed = _job("failed", scheme="failed", stage_one=True) | {
        "job_id": "failed", "created_at": 7, "state_text": "ledger.jsonl state 外圈",
    }
    no_result = _job("done", scheme="no-result") | {"job_id": "no-result", "created_at": 6}
    old = stopped | {"job_id": "old", "scheme_id": "older-room", "created_at": 5, "resume_snapshot_problem": "old"}
    with (_serve(_data(tmp_path), FakeLauncher()) as base,
          _open(browser, "about:blank", fake_clock=True, timezone_id="Asia/Taipei") as watched):
        page = watched.page
        replies = {"/api/search-jobs": _listing(failed, stopped, done, no_result, running, old),
                   "/api/gradient/jobs": _listing(),
                   f"/api/search-jobs/{JOB}/placements": {"trials": [], "rows": []},
                   f"/api/search-jobs/{JOB}/stop": {},
                   "/api/search-jobs/paused/resume": {}}
        _answer(page, base, replies)
        _check_every_step(page, base)
        button = page.get_by_role("button", name="搜過的搜尋")
        _shot(page, "search-history-closed")
        panel = page.locator("#search-history-panel")
        button.click()
        _shot(page, "search-history-open")
        expect(panel.get_by_role("link", name="看進度")).to_have_attribute("href", "/searches/running")
        expect(panel.get_by_role("link", name="看結果")).to_have_attribute("href", "/searches/done")
        expect(panel.locator(".history-meta").first).to_contain_text("開始 · 搜擺位")
        with page.expect_request(f"{base}/api/search-jobs/{JOB}/stop") as stop:
            panel.get_by_role("button", name="停止", exact=True).click()
        assert stop.value.method == "POST"
        expect(panel.get_by_role("status")).to_have_text("已送出停止要求。")
        with page.expect_request(f"{base}/api/search-jobs/paused/resume") as resume:
            panel.get_by_role("button", name="接著跑").click()
        assert resume.value.method == "POST"
        expect(panel.get_by_role("status")).to_have_text("已送出接續要求。")
        expect(panel.locator(".history-status:visible")).to_have_text(["還在跑", "跑完了", "跑到一半停了"])
        panel.get_by_text("更早的 3 筆").click()
        expect(panel.locator(".history-status:visible")).to_have_text(
            ["還在跑", "跑完了", "跑到一半停了", "失敗了", "跑完了", "跑到一半停了"])
        expect(panel.get_by_text("這筆是舊版程式存的，現在的版本接不下去。")).to_be_visible()
        expect(panel.get_by_role("button", name="接著跑")).to_have_count(1)
        expect(panel.get_by_role("link", name="看結果")).to_have_count(1)
        for word in ("ledger", "jsonl", "state", "外圈", "重新開一次"):
            expect(panel).not_to_contain_text(word)
        page.locator(".app-top .sp").click()
        expect(panel).to_be_hidden()
        button.click()
        button.click()
        expect(panel).to_be_hidden()
        second = _job("starting", scheme="other-room", stage_one=True) | {"job_id": "second"}
        replies["/api/search-jobs"] = _listing(done, stopped, failed, running, second)
        page.clock.run_for(5100)
        expect(button).to_contain_text("・2 筆在跑")
        replies["/api/search-jobs"] = _listing(done, stopped, failed)
        page.clock.run_for(5100)
        expect(button).not_to_contain_text("筆在跑")
        assert watched.page_errors == []
