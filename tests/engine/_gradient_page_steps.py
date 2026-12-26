"""最佳化材料頁考卷共用的幾步（#2110 起同一間已經有一次時，頁底是那一次的下一步，要另開才回到開始前；紀錄收在「最佳化過的紀錄」裡）。"""
from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timezone
from itertools import groupby
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import Page, Route, expect

from aosr.gui.zone_result_routes import ZoneResultView


def open_records(page: Page) -> None:
    """打開「最佳化過的紀錄」、列出全部房間：清單只在這裡看得到，預設只列這一間。"""
    if page.locator("#plan-runs").get_attribute("aria-pressed") == "false":
        page.locator("#plan-runs").click()
    if page.locator("#runs-all").get_attribute("aria-pressed") == "false":
        page.locator("#runs-all").click()


def pick_record(page: Page, job_id: str) -> None:
    """從「最佳化過的紀錄」點那一筆；別間的也找得到。"""
    open_records(page)
    page.locator(f'#job-list tr[data-job="{job_id}"] button').click()


def back_to_map(page: Page) -> None:
    """從紀錄回到圖那一邊。"""
    if page.locator("#plan-runs").get_attribute("aria-pressed") == "true":
        page.locator("#plan-runs").click()


def open_another(page: Page) -> None:
    """按右欄底下「另開一次最佳化材料…」再確認：回到開始前，還沒有開跑。"""
    back_to_map(page)
    page.locator("#again").click()
    page.locator("#again-yes").click()
    expect(page.locator("#start-block")).to_be_visible()


def open_options(page: Page) -> None:
    """展開「進階設定」：哪一間、起始材料、步數這些收在裡面。"""
    back_to_map(page)
    if page.locator("#run-options").get_attribute("open") is None:
        page.locator("#run-options > summary").click()


def open_zone(page: Page) -> None:
    """在圖上點一區：右欄才有那一區的卡（還沒點時右欄列的是這次要最佳化的那幾區）。"""
    page.locator(".zm-zone.search").first.click()


def _latest_read_has_its_state(page: Page, job_id: str) -> None:
    """等頁面最近送出的那一趟重讀收到狀態、記下來了，才准送下一趟。一趟重讀同時問狀態與進度明細，考卷只扣明細：
    這一趟的狀態比下一趟晚回的話，頁面不等明細就把它作廢、馬上追加第三趟；第三趟的狀態一到，下一趟也跟著作廢，
    而第三趟的明細正被考卷扣著，畫面就停在舊的樣子（雲端紅過一次）。"""
    page.wait_for_function("id => lastReads.get(id)?.at === readSeq", arg=job_id)


def yes_answered_while_another_read_is_on_its_way(page: Page, job_id: str) -> None:
    """按「停止」，等這一次停止的回覆回來才往下看（#2182：回覆慢的時候背景輪詢先把狀態換掉、順手清掉「送出中…」，那時還沒有
    那一句）。回覆到了頁面會重讀一次；這裡再讓一趟比較晚的重讀插進來、最後才送達，那一句不准因此不見。
    伺服器回了才開始扣進度明細：等回覆那段時間的輪詢照常走，不管等多久順序都一樣。"""
    held: list[Route] = []
    holding = list[bool]()
    stop, detail = f"**/api/gradient/jobs/{job_id}/stop*", f"**/api/gradient/runs/{job_id}/detail"

    def answer(route: Route) -> None:
        reply = route.fetch()
        holding.append(True)
        route.fulfill(response=reply)

    def hold(route: Route) -> None:
        if holding:
            held.append(route)
        else:
            route.continue_()

    def another_read_held(count: int) -> None:
        deadline = time.monotonic() + 30
        while len(held) < count:
            assert time.monotonic() < deadline, f"等不到第 {count} 趟重讀"
            page.wait_for_timeout(20)

    page.route(stop, answer)
    page.route(detail, hold)
    with page.expect_response(lambda reply: urlsplit(reply.url).path == f"/api/gradient/jobs/{job_id}/stop") as got:
        page.locator("#stop-yes").click()
    assert got.value.status == 409 and got.value.json()["error"] == "這一步已算完，沒有停"
    another_read_held(1)
    _latest_read_has_its_state(page, job_id)
    with page.expect_response(lambda reply: urlsplit(reply.url).path == f"/api/gradient/jobs/{job_id}"):
        page.evaluate("() => { refreshJob(); }")
    another_read_held(2)
    holding.clear()
    for route in held[:-1]:
        route.continue_()
    expect(page.locator("#job-message")).to_have_text("這一步已算完，沒有停")
    with page.expect_response(lambda reply: urlsplit(reply.url).path == f"/api/gradient/runs/{job_id}/detail"):
        held[-1].continue_()
    page.unroute(stop, answer)
    page.unroute(detail, hold)


def first_refusal_held_in_its_reread(page: Page, job_id: str, act: Callable[[], None]) -> None:
    """按「停止」被回「這一步已算完，沒有停」，頁面重讀一次、被一趟比較晚的搶先，又追加一趟：扣住追加的那一趟，做 ``act``
    （按下一個動作、或換看別的紀錄），才把它放回來。之後第一次那一句不准再出現（#2182 審查）。
    停住頁面的時鐘，背景輪詢不會自己插進來，扣到的每一趟是誰送的都數得出來。"""
    held: list[Route] = []
    detail = f"**/api/gradient/runs/{job_id}/detail"

    def hold(route: Route) -> None:
        if len(held) < 3:
            held.append(route)
        else:
            route.continue_()

    def another(count: int) -> Route:
        deadline = time.monotonic() + 30
        while len(held) < count:
            assert time.monotonic() < deadline, f"等不到第 {count} 趟重讀"
            page.wait_for_timeout(20)
        return held[count - 1]

    page.clock.pause_at(datetime.fromtimestamp(float(page.evaluate("Date.now()")) / 1000 + 1, timezone.utc))
    page.wait_for_function("() => !polling")
    page.route(detail, hold)
    with page.expect_response(lambda reply: urlsplit(reply.url).path == f"/api/gradient/jobs/{job_id}/stop") as got:
        page.locator("#stop-yes").click()
    assert got.value.status == 409 and got.value.json()["error"] == "這一步已算完，沒有停"
    first = another(1)
    _latest_read_has_its_state(page, job_id)
    page.evaluate("() => { refreshJob(); }")
    another(2).continue_()
    expect(page.locator("#job-state")).to_contain_text("計算完整數據中")
    first.continue_()
    late = another(3)
    act()
    with page.expect_response(lambda reply: urlsplit(reply.url).path == f"/api/gradient/runs/{job_id}/detail"):
        late.continue_()
    page.unroute(detail, hold)


def says_what_the_result_page_says(page: Page, job_id: str, run_id: str) -> None:
    """放進 04 而且算好之後，這一頁印的就是結果頁第一句那一句、同一支入口給的，這裡不另外比（#2166）：
    原牆還在算先講在算、不推薦，只輪詢原牆那一筆的狀態；算好才重讀一次換成差多少，頁底跟著講。"""
    baseline, asked = "b" * 32, list[str]()
    waits: dict[str, object] = {"text": "原牆還在算，先不推薦", "recommend": None, "waiting": True}
    loses: dict[str, object] = {"text": "總分比原牆差 0.63，推薦維持原牆", "recommend": "original", "waiting": False}
    views = [ZoneResultView(zoned=True, state="running", running=True, baseline_run_id=baseline).model_dump(mode="json") | {"verdict": waits},
             ZoneResultView(zoned=True, state="done", baseline_run_id=baseline).model_dump(mode="json") | {"verdict": loses}]
    ready = list[bool]()
    detail = f"/api/gradient/runs/{job_id}/detail"
    body = page.request.get(urljoin(page.url, detail)).json()
    body["adopted"] |= {"run_status": "done", "run_error": None}

    def zones(route: Route) -> None:
        asked.append("zones")
        route.fulfill(json=views.pop(0))

    def original(route: Route) -> None:
        asked.append("original")
        route.fulfill(json={"status": "done" if ready else "running"})

    page.route(f"**{detail}", lambda route: route.fulfill(json=body))
    page.route(f"**/api/results/{run_id}/zones", zones)
    page.route(f"**/api/runs/{baseline}", original)
    page.clock.run_for(5000)
    verdict, foot = page.locator("#job-verdict"), page.locator("#plan-foot small")
    expect(verdict).to_have_text("原牆還在算，先不推薦。")
    expect(foot).to_have_text("原牆還在算，先不推薦。結果在 04。")
    ready.append(True)
    page.clock.run_for(5000)
    expect(verdict).to_have_text("總分比原牆差 0.63，推薦維持原牆。")
    expect(foot).to_have_text("總分比原牆差 0.63，推薦維持原牆。結果在 04。")
    expect(page.locator("#result-link")).to_be_visible()  # 輸了照樣進得了 04
    page.clock.run_for(5000)
    expect(verdict).to_have_text("總分比原牆差 0.63，推薦維持原牆。")
    assert [name for name, _ in groupby(asked)] == ["zones", "original", "zones"]  # 算好的那一句只讀一次，不跟著輪詢重評
