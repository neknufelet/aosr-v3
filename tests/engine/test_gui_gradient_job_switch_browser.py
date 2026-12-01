"""Astra 補審 #1284 第 1 條（12-01）：第三階段搜尋頁看著甲那一跑，點乙、乙讀不到；修前標題還是甲、「接續」還能按，
按下去送的卻是乙的接續。現在換看別跑先把上一跑的標題、進度與動作鈕收掉，讀到這一跑才照它的 actions 打開；
畫面上的那一跑不是要送的那一跑就不送。開服務那一層是假的（同 test_gui_gradient_browser）。"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Browser, Request, Route, expect

from aosr.gui.gradient_plan import GradientRequest
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _data, _serve
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _finish, _folder, _jobs


def _failed_job(data_dir: Path, launcher: FakeLauncher) -> str:
    """開一跑、搜尋失敗收尾：可以接續的那種。"""
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())
    _folder(data_dir, view)
    _finish(data_dir, launcher, view, 1)
    return str(view["job_id"])


def test_a_job_that_cannot_be_read_does_not_inherit_the_last_jobs_resume(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    first, second = _failed_job(data_dir, launcher), _failed_job(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?job={first}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-resume")).to_be_visible()
        expect(page.locator("#job-title")).to_contain_text(first[:8])
        page.route(f"**/api/gradient/jobs/{second}", lambda route: route.fulfill(
            status=500, content_type="application/json", body='{"error": "壞掉了"}'))
        resumes: list[str] = []

        def sent(request: Request) -> None:
            if request.method == "POST" and urlsplit(request.url).path.endswith("/resume"):
                resumes.append(urlsplit(request.url).path)

        page.on("request", sent)
        page.locator(f'#job-list tr[data-job="{second}"]').get_by_role("button").click()
        expect(page.locator("#job-state")).to_contain_text("讀不到這一跑")
        expect(page.locator("#job-resume")).to_be_hidden()
        expect(page.locator("#job-title")).not_to_contain_text(first[:8])
        # 就算鈕被別的路叫到（鍵盤、舊畫面），畫面上不是這一跑也不送。
        page.evaluate("() => document.getElementById('job-resume').click()")
        expect(page.locator("#job-message")).to_contain_text("還沒讀到")
        page.evaluate("() => fetch('/api/schemes').then((reply) => reply.json())")
        assert resumes == []
        assert len(launcher.launched) == 2


def test_switching_to_a_readable_job_shows_its_own_buttons(browser: Browser, tmp_path: Path) -> None:
    """同一條的另一半：乙讀得到就照乙的 actions 打開，接續送的是乙。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    first, second = _failed_job(data_dir, launcher), _failed_job(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?job={first}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-resume")).to_be_visible()
        held: list[Route] = []
        page.route(f"**/api/gradient/jobs/{second}", lambda route: held.append(route), times=1)
        with page.expect_request(lambda request: urlsplit(request.url).path == f"/api/gradient/jobs/{second}"):
            page.locator(f'#job-list tr[data-job="{second}"]').get_by_role("button").click()
        # 乙還在路上：甲的鈕不留著讓人按。
        expect(page.locator("#job-resume")).to_be_hidden()
        held[0].continue_()
        expect(page.locator("#job-title")).to_contain_text(second[:8])
        expect(page.locator("#job-resume")).to_be_visible()
        with page.expect_request(lambda request: request.method == "POST") as posted:
            page.locator("#job-resume").click()
        assert urlsplit(posted.value.url).path == f"/api/gradient/jobs/{second}/resume"
        expect(page.locator("#job-message")).to_have_text("接續了。")
