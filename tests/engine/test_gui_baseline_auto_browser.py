"""原牆自動算（KKT 12-01，#1478）：結果頁自己開原牆那一段在瀏覽器裡怎麼走、各種開不了時第一層原牆那一行講什麼。

真算的那一條在 test_gui_zone_result_browser；這裡分區附表、開算與原牆那一份的回覆都由考卷自己編（page.route），
只考頁面：同一筆只送一次、帶著它看到的那一筆（seen）；自己開的那一跑沒算成、伺服器說還能再開時再送一次；
伺服器要重開（409 帶 server_notice）、次數到了、算好卻讀不到，第一層都照講原因，不停在「原牆計算中」（astra #4–#6）。
結果本身是整面牆那一份（不是分區），只為了讓頁面畫得出第一層。
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _open, _save, _serve, browser as browser, result as result

FIRST, SECOND, THIRD = "1" * 32, "2" * 32, "3" * 32
NOTICE = "網頁伺服器的程式更新了，重新開一次網頁伺服器"


def _zones(state: str, **extra: object) -> dict[str, object]:
    return {"zoned": True, "rows": [], "notes": [], "state": state, "state_text": "", "can_start": False,
            "auto_start": False, "running": False, "baseline_run_id": None, "baseline_result_url": None,
            "improvement": None, "build": None} | extra


def _routes(page: Page, views: Sequence[dict[str, object] | tuple[int, dict[str, object]]], starts: list[tuple[int, dict[str, object]]],
            sent: list[object], extra: Callable[[Page], None] | None = None) -> None:
    """附表依序回 ``views``（最後一份一直回；寫成 (狀態碼, 內文) 的那一份照那個狀態碼回）；開算依序回 ``starts``，
    送來的 seen 記在 ``sent``。"""
    queue = list(views)

    def zones(route: Route) -> None:
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        status, body = reply if isinstance(reply, tuple) else (200, reply)
        route.fulfill(status=status, content_type="application/json", body=json.dumps(body))

    def start(route: Route) -> None:
        sent.append(json.loads(route.request.post_data or "{}").get("seen", "（沒帶）"))
        status, body = starts.pop(0)
        route.fulfill(status=status, content_type="application/json", body=json.dumps(body))

    page.route(f"**/api/results/{RUN_ID}/zones", zones)
    page.route(f"**/api/results/{RUN_ID}/zones/baseline", start)
    if extra is not None:
        extra(page)


def test_a_restarting_server_is_said_once_on_the_first_layer_not_left_as_computing(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """還沒有原牆：頁面自己送一次（seen 是 null）；伺服器回 409 要重開，第一層原牆那一行寫那一句，不寫「原牆計算中」。"""
    _save(tmp_path, result)
    sent: list[object] = []
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        _routes(page, [_zones("none", can_start=True, auto_start=True)],
                [(409, {"server_notice": NOTICE, "error": NOTICE})], sent)
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.locator("#baseline-say")).to_have_text(NOTICE, timeout=60_000)
        expect(page.locator("#zone-start-state")).to_have_text(NOTICE)
        assert sent == [None]
        assert watched.page_errors == []


def test_a_run_the_page_started_that_fails_is_started_once_more_then_the_reason_is_said(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """上一次沒算成、伺服器說還能自己開：送一次（帶那一筆）；開了的那一跑在算時寫「原牆計算中」、輪詢到它沒算成，
    伺服器又說還能開就再送一次（帶新的那一筆）；到次數了照伺服器那一句講，不再送。"""
    _save(tmp_path, result)
    sent: list[object] = []
    gave_up = "原牆基準上一次沒算完（failed）。"
    views = [_zones("failed", can_start=True, auto_start=True, baseline_run_id=FIRST),
             _zones("running", running=True, baseline_run_id=SECOND),
             _zones("failed", can_start=True, auto_start=True, baseline_run_id=SECOND),
             _zones("failed", can_start=True, auto_start=False, baseline_run_id=THIRD, state_text=gave_up)]

    def runs(page: Page) -> None:
        page.route(f"**/api/runs/{SECOND}", lambda route: route.fulfill(
            status=200, content_type="application/json", body=json.dumps({"status": "failed"})))

    with _serve(tmp_path) as base, _open(browser, f"{base}/", fake_clock=True) as watched:
        page = watched.page
        _routes(page, views, [(200, {"run_id": SECOND}), (200, {"run_id": THIRD})], sent, runs)
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.locator("#baseline-say")).to_have_text("原牆計算中", timeout=60_000)
        page.clock.run_for(6_000)  # 輪詢那一跑：沒算成
        expect(page.locator("#baseline-say")).to_have_text(gave_up, timeout=30_000)
        assert sent == [FIRST, SECOND]
        assert watched.page_errors == []


def test_a_finished_baseline_that_cannot_be_read_says_so_instead_of_computing(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """原牆算好了，但那一份讀不到（503）：第一層寫讀不到、要重新整理，格子裡不寫原牆；不送開算。"""
    _save(tmp_path, result)
    sent: list[object] = []

    def unreadable(page: Page) -> None:
        page.route(f"**/api/results/{FIRST}", lambda route: route.fulfill(status=503, body="{}"))

    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        _routes(page, [_zones("done", baseline_run_id=FIRST, baseline_result_url=f"/results/{FIRST}")], [], sent, unreadable)
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.locator("#baseline-say")).to_have_text(
            "原牆算好了，但數字讀不到（網頁伺服器回應 503）；重新整理這一頁再試", timeout=60_000)
        expect(page.locator("#result-figures .rs-before")).to_have_count(0)
        assert sent == []
        assert watched.page_errors == []


def test_someone_else_started_it_but_the_table_then_cannot_be_read_says_why(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """自己送開算，伺服器回一般的 409（別人剛開了）就重讀附表；附表那一次讀不到（500），第一層照講那一句，
    不停在「原牆計算中」（astra 複查 #5 殘留）。"""
    _save(tmp_path, result)
    sent: list[object] = []
    broken = "分區附表讀不出來：考卷故意的"
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        page = watched.page
        _routes(page, [_zones("none", can_start=True, auto_start=True), (500, {"error": broken})],
                [(409, {"error": "原牆基準已經在算了", "state": "running"})], sent)
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.locator("#baseline-say")).to_have_text(broken, timeout=60_000)
        expect(page.locator("#zone-state")).to_have_text(broken)
        assert sent == [None]
        assert watched.page_errors == []
