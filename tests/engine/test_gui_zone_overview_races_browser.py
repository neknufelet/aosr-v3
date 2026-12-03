"""真瀏覽器考「這間房貼什麼」那一頁的晚到回覆（#1468 分區 P3）：使用者已經往下做了，前面那一下的回覆才回來，
不准把畫面推回去。

資料全是考卷自己編的：左右對稱考卷那間假房間（``_zone_symmetry_room``，5.0 × 4.0 × 2.7 m，前牆 x0）。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_symmetry_browser import ALL_CUTS, _design, _open_page, _prepare, _settled

_HOLD = "**/api/zone-limits"
_SELECTED = "#zone-map [data-selected=true]"


def test_cancel_pressed_while_a_click_waits_for_the_pairing_stays_cancelled_when_the_reply_lands(
        tmp_path: Path, browser: Browser) -> None:
    """#1272-c（Astra 補審 #1272 第 6 條）：選著前牆一對（點 b、a 跟著選），限制檢查重問、回覆還在路上；這時再點右邊那一區
    （要等配對回來才知道它的對面是誰，先等著），接著按面板「取消」。回覆回來之後選取還是空的：取消比那一下晚按，
    不准被那一下推翻（修前那一下回來看到選取是空的，又把那一對選回來）。"""
    _prepare(tmp_path, ALL_CUTS, _design({"x0": ["b", "a"], "y0": ["s"], "yL": ["s"]}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        page.locator("#zone-map [data-wall='x0'][data-zone='b'] .zv-fill").click()
        expect(page.locator(_SELECTED)).to_have_count(2)
        held: list[Route] = []
        page.route(_HOLD, lambda route: held.append(route))
        with page.expect_request(_HOLD):
            page.evaluate("() => { refreshZoneLimits(); }")
        page.locator("#zone-map [data-wall='y0'][data-zone='s'] .zv-fill").click()
        page.locator("#zone-panel-cancel").click()
        expect(page.locator(_SELECTED)).to_have_count(0)
        with page.expect_response(_HOLD):
            held[0].continue_()
        _release(held)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
        page.unroute(_HOLD)
        _settled(page)
        expect(page.locator("#zone-symmetry")).to_have_attribute("data-state", "paired")
        expect(page.locator(_SELECTED)).to_have_count(0)
        expect(page.locator("#zone-panel")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []
