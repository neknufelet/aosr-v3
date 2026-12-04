"""結果頁等計算、跟計算的那一段輪詢（審查 4a 19、4a 20、另一家 新-03）：真伺服器、真瀏覽器，結果 API 由考卷攔下來改。

一般計算還在跑時，結果頁每隔幾秒再讀一次結果 API；這裡考四種情況（計算行程不在、等滿一小時上限、結果檔寫出來但還在算、
一次斷線）：頁面不准停在錯的字上，也不准提早不再讀或一直等。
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
# 伺服器判出計算行程已經不在、結果檔也沒寫出來時回的那一份（不帶計算代號；審查 4a 19，協調方 12-04 改法）。
GONE_TEXT = "計算行程已經不在（伺服器或電腦重開過），結果檔沒有寫出來"
GONE = {"error": GONE_TEXT, "run_unknown": True}
UNKNOWN_TITLE = "這次計算的狀態不明"
# 結果頁的等候上限是一小時（#1385 加的，留著）；快轉要比它多一點。
PAST_AN_HOUR_MS = 60 * 60 * 1000 + 1
# 結果頁等計算時每 3 秒再讀一次；快轉這麼久還沒再讀，就是停了。
SEVERAL_POLLS_MS = 10_000


def test_result_page_stops_waiting_and_says_state_unknown_when_the_run_is_gone(
        tmp_path: Path, browser: Browser) -> None:
    """審查 4a 19（協調方 12-04 改法：一小時上限留著，在那之前先認出計算行程已經不在）：
    頁面先在等；下一次伺服器說計算行程已經不在、結果檔沒寫出來：頁面不准再等、不准印「結果讀取失敗」，
    要說這次計算的狀態不明、講原因，給一個回 01 打開這個方案再算一次的連結（方案名從現成的計算紀錄拿）。"""
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    asked: list[str] = []

    def then_gone(route: Route) -> None:
        asked.append(route.request.url)
        body = WAITING if len(asked) == 1 else GONE
        route.fulfill(status=404, content_type="application/json", body=json.dumps(body))

    def run_record(route: Route) -> None:
        route.fulfill(status=200, content_type="application/json",
                      body=json.dumps({"run_id": RUN_ID, "scheme_id": "客廳 A", "status": "failed"}))

    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        try:
            page.clock.install()
            page.route(f"{base}/api/results/{RUN_ID}", then_gone)
            page.route(f"{base}/api/runs/{RUN_ID}", run_record)
            page.goto(f"{base}/results/{RUN_ID}")
            expect(in_step(page, "#run-notice")).to_have_text(WAITING["waiting_text"])
            with page.expect_response(f"{base}/api/results/{RUN_ID}", timeout=10_000):
                page.clock.run_for(SEVERAL_POLLS_MS)
            expect(page.locator("#rejection-title")).to_have_text(UNKNOWN_TITLE)
            expect(page.locator("#reject-reason")).to_have_text(GONE_TEXT)
            restart = page.locator("#reject-restart")
            expect(restart).to_be_visible()
            expect(restart).to_have_attribute("href", "/?scheme=%E5%AE%A2%E5%BB%B3%20A")
            expect(in_step(page, "#run-notice")).to_be_hidden()
            page.clock.run_for(SEVERAL_POLLS_MS)
            assert len(asked) == 2
        finally:
            page.close()


def test_result_page_says_state_unknown_after_an_hour_instead_of_read_failure(
        tmp_path: Path, browser: Browser) -> None:
    """審查 4a 19：伺服器一直說還在算（它查不動計算行程、只能沿用紀錄原文時就是這樣），頁面等滿一小時上限就不再等；
    這時不准印「結果讀取失敗 404」（原題的症狀），要說這次計算的狀態不明，給回 01 看這次計算的連結（那裡看得到它、停得掉）。"""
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
            with page.expect_response(f"{base}/api/results/{RUN_ID}", timeout=10_000):
                page.clock.run_for(PAST_AN_HOUR_MS)
            expect(page.locator("#rejection-title")).to_have_text(UNKNOWN_TITLE)
            expect(page.locator("#reject-restart")).to_be_visible()
            expect(in_step(page, "#run-notice")).to_be_hidden()
            seen = len(asked)
            page.clock.run_for(SEVERAL_POLLS_MS)
            assert len(asked) == seen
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
