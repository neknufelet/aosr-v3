"""02 喇叭和座位頁：存好之後重讀方案失敗、再按「讀這份方案」又失敗時，排在路上的天雲改動不准被默默丟掉。

審查順帶讀到的（12-02，IA02 那一題反覆紅的審查）：重讀失敗讓頁面以為「沒有方案」，再讀一次也失敗就把天雲那一份清掉，
排著還沒輪到的改動輪到時看見「沒有天雲」就直接跳過，磁碟上沒存、畫面上也沒講。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME
from tests.engine.test_gui_search_start_ia02_browser import ROOM, _data


def test_an_edit_waiting_behind_a_save_survives_two_failed_rereads(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.click("#cloud-on")
        expect(page.locator("#cloud-message")).to_have_text("已存")
        page.wait_for_load_state("networkidle")
        # 從這裡起，頁面讀「這份方案的搜尋資料」一律失敗。
        page.route(f"**/api/search-jobs/schemes/{NAME}", lambda route: route.fulfill(status=500, json={"error": "考卷：重讀失敗"}))
        page.fill("#cloud-thick", "8")
        page.locator("#cloud-thick").dispatch_event("change")
        expect(page.locator("#scheme-message")).to_contain_text("考卷：重讀失敗")
        page.wait_for_function("window.pendingSaves() === null")
        held: list[Route] = []
        page.route(f"**/api/schemes/{NAME}", lambda route: held.append(route)
                   if route.request.method == "PUT" and not held else route.continue_())
        page.fill("#cloud-thick", "9")
        page.locator("#cloud-thick").dispatch_event("change")
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(25)
        assert held, "改了厚度沒有送出存檔"
        page.fill("#cloud-gap", "25")  # 排在上一筆存檔後面
        page.locator("#cloud-gap").dispatch_event("change")
        page.click("#source-chip")  # 人看到重讀失敗，打開頂列的方案框再按一次「讀這份」；又失敗
        page.click("#load-scheme")
        expect(page.locator("#scheme-message")).to_contain_text("考卷：重讀失敗")
        held[0].continue_()
        page.wait_for_function("window.pendingSaves() === null")
        cloud = next(item for item in json.loads(path.read_text(encoding="utf-8"))["furniture"] if item["kind"] == "ceiling_cloud")
        assert abs(cloud["height_m"] - 0.09) < 1e-9, cloud
        assert abs(cloud["placement"]["bottom_center_m"][2] - (ROOM["Lz"] - 0.25)) < 1e-9, cloud
        assert watched.page_errors == []
