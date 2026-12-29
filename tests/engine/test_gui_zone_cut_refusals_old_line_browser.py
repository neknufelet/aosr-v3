"""切區拒收裡看頁底「要不要先準備資料」那一行的那一題（#2208：那一行隨舊替身流程停掛）：從 test_gui_zone_cut_refusals_browser.py 原封不動搬來，整支跑在考卷專用的舊程式樹。"""
from __future__ import annotations

from typing import cast

from playwright.sync_api import Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_cut_flow_room import (
    START,
    Shared,
    opened,
    title,
)
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_cut_refusals_browser import folder as folder
from tests.engine.test_gui_zone_cut_refusals_browser import shared as shared


def test_a_late_line_about_preparing_data_waits_until_the_cut_is_over(shared: Shared) -> None:
    """切區前問的「開始前要不要先建計算資料」晚到：切區中頁底只寫「切完或取消後即可繼續」，離開才補上那一行。"""
    page, where, held = shared[1].page, "**/api/gradient/surrogate-reason", cast(list[Route], [])
    page.goto("about:blank")  # 前一題的頁面可能正要問：先離開，扣住的那一筆才確定是這一頁問的
    page.route(where, lambda route: held.append(route))
    try:
        with page.expect_request(where):
            opened(shared, "late")
        page.locator("#zone-tab-cut").click()
        title(page, START)
        with page.expect_response(where):
            held[0].fulfill(json={"state": "new", "line": "考卷自編：開始前要先建計算資料", "known": [], "unsure": [], "next": "建"})
        page.evaluate("() => new Promise(done => setTimeout(done))")  # 回覆收下、輪到畫的那一下過去
        expect(page.locator("#zone-surrogate")).to_have_count(0)
        page.locator("#zone-tab-cut").click()
        expect(page.locator("#zone-result #zone-surrogate")).to_contain_text("考卷自編：開始前要先建計算資料")
    finally:
        _release(held)
        page.unroute(where)
