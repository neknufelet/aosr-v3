"""#2081 留言的三個畫面提醒，真瀏覽器各一題：接續被擋講對卡、要先建替身時不叫人換卡、查服務失敗一次後選的卡還在。

開服務那一層與卡數是假的，不碰顯卡；方案是考卷自編的房間。
"""
from __future__ import annotations

import re
from pathlib import Path

from playwright.sync_api import Browser, expect

from aosr.config.paths import config_path
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_page_steps import open_another, pick_record
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _data, _shot, _tick
from tests.engine.test_gui_gradient_gpu_cards_browser import _serve
from tests.engine.test_gui_gradient_jobs import NAME, _finish, _folder

ELSEWHERE = f"aosr-gradient-{'a' * 32}-0-gpu0"  # 別的資料夾在 0 號卡上開的搜尋


class FlakyLauncher(FakeLauncher):
    """``broken`` 時查不到服務清單。"""

    broken = False

    def active_units(self) -> set[str]:
        if self.broken:
            raise LaunchFailed("服務管理沒有回應")
        return super().active_units()


def _jobs(data_dir: Path, launcher: FakeLauncher) -> GradientJobs:
    import threading

    return GradientJobs(data_dir, launcher=launcher, engine_commit="a" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), gpu_cards=lambda: 2)


def test_a_blocked_resume_names_the_card_it_needs(browser: Browser, tmp_path: Path) -> None:
    """抓舊的一跑在 0 號卡、下拉選 1 號卡時按接續，畫面說成 1 號卡忙（其實是原來那張忙）。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    old = jobs.start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _folder(data_dir, old)
    _finish(data_dir, launcher, old, EXIT_STOPPED)
    launcher.active.add(ELSEWHERE)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={old['job_id']}") as watched:
        page = watched.page
        expect(page.locator("#plan-block")).to_be_visible()
        open_another(page)
        page.select_option("#gpu-index", "1")
        pick_record(page, str(old["job_id"]))
        expect(page.locator("#job-resume")).to_be_disabled()  # 別的在跑時按不下去；別的分頁剛開跑、這一頁還不知道時照樣送得出去
        page.evaluate("id => jobAction('resume', id)", str(old["job_id"]))
        expect(page.locator("#job-message")).to_contain_text("正在算，等它做完或先停掉")
        expect(page.locator("#job-message")).to_have_text(re.compile(r"^(卡 1 |0 號卡)同時只跑一件"))
        assert len(launcher.launched) == 1
        _shot(page, "resume-names-its-card")
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


def test_a_scheme_that_must_build_first_waits_for_the_whole_machine(browser: Browser, tmp_path: Path) -> None:
    """抓要先建替身的方案，0 號卡忙時叫人「改用」空著的 1 號卡（可以按、送出去卻被擋）。要直接講得等整台空著。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    launcher.active.add(ELSEWHERE)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#plan-block")).to_be_visible()
        expect(page.locator("#busy-line")).to_contain_text("等整台空著")
        expect(page.locator("#busy-free-card")).to_have_count(0)
        page.locator("#run-options summary").click()
        page.select_option("#gpu-index", "1")
        expect(page.locator("#start")).to_be_hidden()
        expect(page.locator("#two-runs-line")).to_be_hidden()
        _shot(page, "must-build-first")
        launcher.active.clear()
        _tick(page)
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#busy-line")).to_be_hidden()
        _clean(page, watched.console_errors + watched.page_errors)


def test_the_chosen_card_survives_one_failed_poll(browser: Browser, tmp_path: Path) -> None:
    """抓查服務清單失敗一次，恢復後選的 1 號卡變回預設、「開始」一直灰。失敗的那段時間不准開。"""
    data_dir, launcher = _data(tmp_path), FlakyLauncher()
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#plan-block")).to_be_visible()
        page.locator("#run-options summary").click()
        page.select_option("#gpu-index", "1")
        page.clock.run_for(400)
        expect(page.locator("#start")).to_be_enabled()
        launcher.broken = True
        _tick(page)
        expect(page.locator("#busy-line")).to_contain_text("查不到整台機器現在忙不忙")
        expect(page.locator("#start")).to_be_disabled()
        launcher.broken = False
        _tick(page)
        expect(page.locator("#busy-line")).to_be_hidden()
        expect(page.locator("#gpu-index")).to_have_value("1")
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#job-list tbody tr")).to_have_count(1)
        assert [unit[-5:] for unit, _, _, _ in launcher.launched] == ["-gpu1"]
        _clean(page, watched.console_errors + watched.page_errors)
