"""畫面考卷共用的底座：無頭瀏覽器夾具、開一頁並記下它吐的錯（從 test_gui_browser 搬出來，#2234）。

新考卷從這裡拿，不從 ``test_gui_browser`` 拿：考卷檔不准再多借別支考卷檔（tests/test_no_new_test_imports.py 守）。
這一支不匯入任何考卷檔。攔截從頭開到尾那一條由 tests/test_browser_keeps_interception.py 守，它認的就是這裡的 ``_open``。
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, ConsoleMessage, Error, Page, Response, sync_playwright

from tests.engine._result_more import PLAN_VIEW_PLAN, RESULT_MORE_OPEN
from tests.engine._zone_view import FLAT_ZONE_VIEW


@dataclass
class Watched:
    """一頁加上它開著期間瀏覽器吐出來的錯誤。"""

    page: Page
    console_errors: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    response: Response | None = None
    # 伺服器回 4xx／5xx 的每一個回覆（「狀態碼 路徑」）：瀏覽器主控台的「Failed to load resource」一條對一個。
    failed_responses: list[str] = field(default_factory=list)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        launched = playwright.chromium.launch()
        try:
            yield launched
        finally:
            launched.close()


NEVER_MATCHES = "**/__aosr_keep_intercepting__"  # 見 _open：讓攔截一直開著的那一條 route


@contextmanager
def _open(browser: Browser, url: str, device_scale_factor: float = 1,
          viewport_width: int = 1400, *, response_path: str | None = None,
          fake_clock: bool = False, timezone_id: str | None = None,
          wait_until: Literal["load", "domcontentloaded", "networkidle"] = "networkidle") -> Iterator[Watched]:
    """``fake_clock``：導覽前裝上瀏覽器假時鐘（``page.clock``，時間照常走，另可用 ``run_for`` 快轉），
    輪詢考卷用它跳過真等的 5 秒；要在頁面腳本起計時器之前裝，所以只能在這裡、``goto`` 之前。
    ``timezone_id``：釘住瀏覽器的時區（例如 ``Asia/Taipei``），考畫面上的本機時間時不吃跑考卷那台機器的時區。"""
    effective_wait: Literal["load", "domcontentloaded", "networkidle"] = "load" if url == "about:blank" else wait_until
    context = browser.new_context(viewport={"width": viewport_width, "height": 1100},
                                  device_scale_factor=device_scale_factor, timezone_id=timezone_id)
    page = context.new_page()
    page.add_init_script(RESULT_MORE_OPEN)  # 結果頁明細先記成打開（_result_more.py）
    page.add_init_script(PLAN_VIEW_PLAN)  # 01 先看平面圖（同一份）
    if fake_clock:
        page.clock.install()
    page.add_init_script(FLAT_ZONE_VIEW)  # 分區頁先記成攤平（_zone_view.py）
    # 攔截從頭開到尾：考卷最後一條 route 拿掉（unroute、times=1 用完）時，Playwright 會叫瀏覽器整個關掉攔截（Fetch.disable），
    # 雲端那一版瀏覽器（Chromium 153）在那一刻剛發出的請求會永遠卡住；#1510、#1491 兩題雲端逾時 30 秒都是這個
    # （重現與前後對照的次數記在修這一條的合併請求）。這一條什麼都對不到，對不到的請求由 Playwright 自己放行、不回 Python，
    # 只是讓攔截一直開著。守門：tests/test_browser_keeps_interception.py。自己開頁的考卷沒有這一條，不准拿掉 route。
    page.route(NEVER_MATCHES, lambda route: route.continue_())
    watched = Watched(page)

    def on_console(message: ConsoleMessage) -> None:
        if message.type == "error":
            watched.console_errors.append(message.text)

    def on_page_error(error: Error) -> None:
        watched.page_errors.append(str(error))

    def on_response(response: Response) -> None:
        if response.status >= 400:
            watched.failed_responses.append(f"{response.status} {urlsplit(response.url).path}")

    page.on("console", on_console)
    page.on("pageerror", on_page_error)
    page.on("response", on_response)
    try:
        if response_path is None:
            page.goto(url, wait_until=effective_wait)
        else:
            # 導覽前掛等待，完整路徑必須相等；A／B 對調或匯出路徑都不能充當預期資料。
            with page.expect_response(lambda response: urlsplit(response.url).path == response_path) as event:
                page.goto(url, wait_until=effective_wait)
            watched.response = event.value
        yield watched
    finally:
        context.close()
