"""結果頁等計算、跟計算的那一段輪詢（審查 4a 19、4a 20、另一家 新-03）：真伺服器、真瀏覽器，結果 API 由考卷攔下來改。

一般計算還在跑時，結果頁每隔幾秒再讀一次結果 API；這裡考三種會讓頁面提早不再讀、或停在錯的字上的情況。
房間是考卷共用的那一份結果（test_gui_browser 的 result），不是真資料。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from aosr.gui.labels import RESULT_RUN_LABELS
from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_load_result_memo as gui_load_result_memo
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result

WAITING = {"error": RUN_ID, "run_status": "running", "run_notice": RESULT_RUN_LABELS["running"][2],
           "waiting_text": "還在算，算完這一頁會自己出來"}
# 結果頁原本的等候上限是一小時；快轉要比它多一點。
PAST_AN_HOUR_MS = 60 * 60 * 1000 + 1


def test_result_page_keeps_waiting_past_an_hour_while_the_run_is_still_running(
        tmp_path: Path, browser: Browser) -> None:
    """審查 4a 19：結果頁開著等超過一小時，伺服器每一次都還說「還在算」（計算真的還在跑）：
    頁面要照樣說還在算、照樣再讀，不准改成「結果讀取失敗 404」然後不再讀。"""
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    asked: list[str] = []

    def still_running(route: Route) -> None:
        asked.append(route.request.url)
        route.fulfill(status=404, content_type="application/json", body=json.dumps(WAITING))

    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        try:
            page.clock.install()
            page.route(f"{base}/api/results/{RUN_ID}", still_running)
            page.goto(f"{base}/results/{RUN_ID}")
            expect(in_step(page, "#run-notice")).to_have_text(WAITING["waiting_text"])
            # 快轉兩次、每次都等到那一次輪詢的回覆真的回來：修前第一次快轉後那一次就判讀取失敗、不再排下一次，第二次等不到。
            for _ in range(2):
                with page.expect_response(f"{base}/api/results/{RUN_ID}", timeout=10_000):
                    page.clock.run_for(PAST_AN_HOUR_MS)
            expect(page.locator("#rejection")).to_be_hidden()
            expect(in_step(page, "#run-notice")).to_have_text(WAITING["waiting_text"])
            assert len(asked) >= 3
        finally:
            page.close()


def test_result_page_follows_a_written_result_until_the_run_ends(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 4a 20：結果檔已經寫出來、工作狀態卻還是「計算中」（伺服器照樣回 200，帶「還在計算中」那一句）：
    頁面畫完之後要繼續查到計算結束；結束了那一句要收掉，畫的是最後那一份。修前畫一次就不再問，那一句一直掛著。"""
    _save(tmp_path, result)
    asked: list[str] = []

    def first_still_running(route: Route) -> None:
        asked.append(route.request.url)
        if len(asked) > 1:
            route.continue_()
            return
        body = route.fetch().json() | {"run_status": "running", "run_notice": WAITING["run_notice"]}
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        try:
            page.route(f"{base}/api/results/{RUN_ID}", first_still_running)
            page.goto(f"{base}/results/{RUN_ID}")
            expect(in_step(page, "#run-notice")).to_have_text(WAITING["run_notice"])
            expect(page.locator("#content")).to_be_visible()
            expect(in_step(page, "#run-notice")).to_be_hidden(timeout=15_000)
            expect(page.locator("#content")).to_be_visible()
            assert page.locator("#rejection").is_hidden()
            assert len(asked) >= 2
        finally:
            page.close()


def test_result_page_keeps_waiting_through_one_dropped_poll(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """另一家審查 新-03：等計算的途中有一次輪詢斷線（網路瞬斷、休眠喚醒）：頁面不准跳「結果讀取失敗」然後永遠不再讀；
    下一次讀得到、結果也寫出來了，就照常畫出結果。"""
    _save(tmp_path, result)
    asked: list[str] = []

    def drop_second(route: Route) -> None:
        asked.append(route.request.url)
        if len(asked) == 1:
            route.fulfill(status=404, content_type="application/json", body=json.dumps(WAITING))
        elif len(asked) == 2:
            route.abort()
        else:
            route.continue_()

    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        try:
            page.route(f"{base}/api/results/{RUN_ID}", drop_second)
            page.goto(f"{base}/results/{RUN_ID}")
            expect(in_step(page, "#run-notice")).to_have_text(WAITING["waiting_text"])
            expect(page.locator("#content")).to_be_visible(timeout=20_000)
            assert page.locator("#rejection").is_hidden()
            assert len(asked) >= 3
        finally:
            page.close()
