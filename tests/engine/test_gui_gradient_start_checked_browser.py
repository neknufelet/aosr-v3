"""第三階段頁：預覽之後別的分頁改了搜尋區，按開始被拒、頁面照新內容重新預覽（Astra 往前補審第十一批 #1108 r1-2）。

資料是考卷自己的小方案（``test_gui_gradient_browser`` 的 ``_data``），開服務那一層是假的。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, expect

from aosr.gui.zone_design import write_design
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _axis_scheme, _clean, _data, _serve
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _design


def test_start_after_another_tab_changed_the_search_zones_is_refused_and_the_preview_redrawn(
        browser: Browser, tmp_path: Path) -> None:
    """修前：預覽寫「程式挑 2 區」，另一分頁把其中一區改成保留原牆，按開始照開、搜的是 1 區。修後：伺服器不開，
    頁面說明原因並重新預覽，畫面改成「程式挑 1 區」；再按一次才開，開的就是畫面上的那一份。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 2 區")
        expect(page.locator("#start")).to_be_enabled()
        write_design(data_dir, _design({"x0": {"r0_c0": "search", "r1_c1": "keep_original"},
                                        "ceiling": {"r0_c1": "keep_original"}}), _axis_scheme())
        page.locator("#start").click()
        expect(page.locator("#start-message")).to_contain_text("預覽之後改過了")
        assert launcher.launched == []
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        expect(page.locator("#start")).to_be_enabled()
        # 重新預覽畫好之後，拒收的原因還在（不能只看到按鈕又亮了、範圍默默變了）。
        expect(page.locator("#start-message")).to_contain_text("預覽之後改過了")
        page.locator("#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑前核對中")
        assert len(launcher.launched) == 1
        # 被拒的那一次開跑在主控台留一行 409，是這一題要的；其他錯照樣算。
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "status of 409" not in error])
