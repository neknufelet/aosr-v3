"""最佳化材料頁考卷共用的幾步（#2110 起同一間已經有一次時，頁底是那一次的下一步，要另開才回到開始前；紀錄收在「最佳化過的紀錄」裡）。"""
from __future__ import annotations

import time
from urllib.parse import urlsplit

from playwright.sync_api import Page, Route, expect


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
