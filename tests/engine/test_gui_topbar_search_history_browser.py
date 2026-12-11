"""頂列共用搜尋清單，驗證四頁、操作與伺服器讀出的舊搜尋狀態。"""
import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from aosr.search.run import SearchStatus
from aosr.search.settings import SearchSettings
from aosr.search.store import SETTINGS_FILE
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve, _shot
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_nav_running_browser import JOB, NAME, _answer, _data, _job, _listing
from tests.engine.test_gui_search_jobs import NAME as SEARCH_SCHEME, _body, _folder, _jobs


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


def test_search_history_explains_interrupted_legacy_search(browser: Browser, tmp_path: Path) -> None:
    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)
    job_id = cast(str, jobs.start(SEARCH_SCHEME, _body())["job_id"])
    folder = _folder(jobs, job_id, SearchStatus(state="interrupted"))
    launcher.active.clear()

    path = folder / SETTINGS_FILE
    snapshot = json.loads(path.read_bytes())
    legacy = SearchSettings.model_validate(
        snapshot["settings"] | {"stage": "stage_one_fem_only", "refine": {"convergence_run": 3, "budget": 12}},
        context={"read_only_snapshot": True},
    )
    path.write_text(json.dumps({"settings": legacy.model_dump(mode="json"), "fingerprint": legacy.fingerprint}),
                    encoding="utf-8")

    with _serve(tmp_path, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        with page.expect_response(f"{base}/api/search-jobs") as response:
            page.goto(f"{base}/?scheme={SEARCH_SCHEME}")
        assert response.value.ok
        (job,) = response.value.json()["jobs"]
        assert job["job_id"] == job_id
        assert job["state"] == "interrupted"
        assert job["actions"]["resume"] is False
        page.get_by_role("button", name="搜過的搜尋").click()
        row = page.locator(f'#search-history-panel .history-row[data-job="{job_id}"]')
        expect(row.get_by_text("這筆是舊版程式存的，現在的版本接不下去。")).to_be_visible()
        expect(row.get_by_role("button", name="接著跑")).to_have_count(0)
        assert job["resume_snapshot_problem"] == "old"
        assert watched.page_errors == []


def test_search_history_explains_failed_legacy_and_unreadable_interrupted_search(
    browser: Browser, tmp_path: Path,
) -> None:
    from aosr.gui.gradient_exec import StepExit, write_exit

    launcher = FakeLauncher()
    jobs = _jobs(tmp_path, launcher)

    failed_job_id = cast(str, jobs.start(SEARCH_SCHEME, _body())["job_id"])
    failed_folder = _folder(jobs, failed_job_id, SearchStatus(state="interrupted"))
    launcher.active.clear()
    steps_dir = jobs.root / failed_job_id / "steps"
    write_exit(steps_dir / "0.start.exit.json", StepExit(exit_code=0, finished_at=1.0))
    write_exit(steps_dir / "0.auto.exit.json", StepExit(exit_code=1, finished_at=2.0))
    write_exit(steps_dir / "0.exit.json", StepExit(exit_code=1, finished_at=2.0))
    failed_settings_path = failed_folder / SETTINGS_FILE
    failed_snapshot = json.loads(failed_settings_path.read_bytes())
    legacy = SearchSettings.model_validate(
        failed_snapshot["settings"] | {"stage": "stage_one_fem_only", "refine": {"convergence_run": 3, "budget": 12}},
        context={"read_only_snapshot": True},
    )
    failed_settings_path.write_text(
        json.dumps({"settings": legacy.model_dump(mode="json"), "fingerprint": legacy.fingerprint}),
        encoding="utf-8",
    )

    unreadable_job_id = cast(str, jobs.start(SEARCH_SCHEME, _body())["job_id"])
    unreadable_folder = _folder(jobs, unreadable_job_id, SearchStatus(state="interrupted"))
    launcher.active.clear()
    (unreadable_folder / SETTINGS_FILE).write_text("{broken", encoding="utf-8")

    with _serve(tmp_path, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        with page.expect_response(f"{base}/api/search-jobs") as response:
            page.goto(f"{base}/?scheme={SEARCH_SCHEME}")
        assert response.value.ok
        by_id = {item["job_id"]: item for item in response.value.json()["jobs"]}
        assert by_id[failed_job_id]["state"] == "failed"
        assert by_id[failed_job_id]["actions"]["resume"] is False
        assert by_id[failed_job_id]["resume_snapshot_problem"] == "old"
        assert by_id[unreadable_job_id]["state"] == "interrupted"
        assert by_id[unreadable_job_id]["actions"]["resume"] is False
        assert by_id[unreadable_job_id]["resume_snapshot_problem"] == "unreadable"

        page.get_by_role("button", name="搜過的搜尋").click()
        failed_row = page.locator(f'#search-history-panel .history-row[data-job="{failed_job_id}"]')
        expect(failed_row.get_by_text("這筆是舊版程式存的，現在的版本接不下去。")).to_be_visible()
        expect(failed_row.get_by_role("button", name="接著跑")).to_have_count(0)
        unreadable_row = page.locator(f'#search-history-panel .history-row[data-job="{unreadable_job_id}"]')
        expect(unreadable_row.get_by_text("讀不到這次搜尋先前的資料，現在接不下去。")).to_be_visible()
        expect(unreadable_row.get_by_role("button", name="接著跑")).to_have_count(0)
        assert watched.page_errors == []
