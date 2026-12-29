"""#2208：最佳化材料頁畫面上零內部代號，而且只讀這一頁專用的那一種格式——真的在瀏覽器裡按。

回覆本身乾不乾淨在 ``test_gui_gradient_page_words``。這裡重做深審的反例：看過預覽之後別處先開了一個，按下去那一句原本印出整串服務名。
"""
from __future__ import annotations

import re
from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine import _direct_page_case as case
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_gradient_direct_browser import GO, _material_page

ELSEWHERE = f"aosr-gradient-{'1' * 32}-0"
SOON = 20_000  # 清單 5 秒問一次
_WATCH = """() => { const real = window.fetch; window.asked = []; window.fetch = (url, options) => {
  asked.push([String(url), new Headers(options?.headers).get("X-AOSR-View"), new Error().stack]); return real(url, options); }; }"""


def _no_codes(page: Page) -> None:
    """整頁看得到的字：沒有服務名、沒有工作代號。"""
    said = page.locator("body").inner_text()
    assert not re.search(r"aosr-|[0-9a-f]{12}", said), said


def test_a_start_beaten_by_another_names_no_service(browser: Browser, tmp_path: Path) -> None:
    """按下去的那一刻別處剛好先開：不開跑，講整台有別的在跑、等它做完；接著頁底也講是別處的，一個代號都沒有。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()

    def beaten(route: Route) -> None:
        launcher.active.add(ELSEWHERE)
        route.continue_()
    with _material_page(browser, data_dir, launcher, refused=1, cards=2) as seen:
        page = seen.page
        expect(page.locator(GO)).to_be_enabled()
        page.route("**/start?checked=*", beaten)
        page.locator(GO).click()
        expect(page.locator("#start-message")).to_have_text("已經有一跑在算，整台機器同時只跑一跑，等它做完或先停掉")
        _no_codes(page)
        expect(page.locator("#busy-line")).to_have_text("別處正在最佳化材料", timeout=SOON)
        expect(page.locator("#plan-foot .finish-say small")).to_have_text("別處正在最佳化材料，做完才能開始。")
        expect(page.locator(GO)).to_be_disabled()
        _no_codes(page)
        assert launcher.launched == [] and seen.refused[0][0] == 409


def test_every_request_of_this_page_asks_for_its_own_shape(browser: Browser, tmp_path: Path) -> None:
    """清單、單筆、細節、停止：這一頁自己的兩支腳本送出去的每一個都帶標頭。共用外殼（右上角的房間選單）照舊問共用格式。"""
    data_dir, launcher = case.one_room(tmp_path), FakeLauncher()
    _, job_id = case.opened(data_dir, launcher)
    with _material_page(browser, data_dir, launcher) as seen:
        page = seen.page
        expect(page.locator("#plan-foot .finish-stop")).to_be_visible()
        page.evaluate(_WATCH)
        page.locator("#plan-runs").click()
        expect(page.locator("#job-block")).to_be_visible()
        page.locator("#plan-foot .finish-stop").click()
        page.wait_for_function("() => asked.some(([url]) => url.endsWith('/stop'))", timeout=SOON)
        page.wait_for_function("() => asked.filter(([url, , from]) => url === '/api/gradient/jobs' && from.includes('gradient.js')).length > 1", timeout=SOON)
        mine = {(url, header) for url, header, stack in page.evaluate("asked")
                if url.startswith("/api/gradient/") and re.search(r"/gradient(_pair)?\.js", stack)}
        one = f"/api/gradient/jobs/{job_id}"
        assert {url for url, _ in mine} >= {"/api/gradient/jobs", one, f"{one}/stop", f"/api/gradient/runs/{job_id}/detail"}
        assert {header for _, header in mine} == {"1"}, mine
        _no_codes(page)
