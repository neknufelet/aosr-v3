"""畫面考卷共用的底座：無頭瀏覽器夾具、起本機網頁伺服器、開一頁並核它沒吐錯（從 test_gui_browser 搬出來，#2234）。

新考卷從這裡拿，不從 ``test_gui_browser`` 拿：考卷檔不准再多借別支考卷檔（tests/test_no_new_test_imports.py 守）。
這一支不匯入任何考卷檔。攔截從頭開到尾那一條由 tests/test_browser_keeps_interception.py 守，它認的就是這裡的 ``_open``。
"""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import pytest
import uvicorn
from playwright.sync_api import Browser, ConsoleMessage, Error, Page, Response, sync_playwright

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gpu_status import GpuCheck
from aosr.gui.gradient_jobs import Launcher
from aosr.reporting.modal_diagnosis_model import ModalDiagnosis, ModalDiagnosisState
from tests.engine._construction_gui_server import _stop_calculations
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._modal_cases import runner as modal_test_runner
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


@contextmanager
def _serve(data_dir: Path, runner: tuple[str, ...] | None = None, *,
           modal_runner: tuple[str, ...] | None = None, launcher: Launcher | None = None,
           gpu_check: GpuCheck | None = None) -> Iterator[str]:
    """在迴圈位址挑一個空的埠起真的伺服器（跟 python -m aosr.gui 同一個 uvicorn），用完就關。
    ``launcher``：開重計算服務、查整台機器忙不忙的那一層；沒給就是假的（``FakeLauncher``，沒有服務在跑），
    不問跑考卷那台機器的 systemctl——老闆的機器上有搜尋在跑時，考卷才不會讀到「機器忙」。要真的那一層就明給。"""
    modal_runner = modal_runner or modal_test_runner(data_dir, ModalDiagnosis(state=ModalDiagnosisState.NOT_COMPUTED))
    app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, runner=runner, modal_runner=modal_runner,
                                 gradient_launcher=FakeLauncher() if launcher is None else launcher,
                                 gpu_check=gpu_check))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    port: int | None = None
    thread.start()
    try:  # 執行緒一起來就進保護區：等不到伺服器、拿不到埠，也要叫它收
        deadline = time.monotonic() + 30
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("本機網頁沒有起來")
            time.sleep(0.05)
        port = int(server.servers[0].sockets[0].getsockname()[1])
        assert port >= 18000
        yield f"http://127.0.0.1:{port}"
    finally:
        try:
            # 假計算可能還在等放行。趁伺服器仍能確認行程身分時停止並等它回收。
            if port is not None and runner is not None and str(data_dir / "copy-result.py") in runner:
                _stop_calculations(data_dir, f"http://127.0.0.1:{port}")
        finally:
            server.should_exit = True
            thread.join(timeout=30)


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
    try:  # context 一開就進保護區：後面哪一步出錯都要關掉它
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


def _assert_quiet(watched: Watched) -> None:
    # pytest 只替考卷檔把 assert 兩邊的值印出來，這裡不是考卷檔，紅的時候要看的錯自己帶上。
    assert watched.console_errors == [], watched.console_errors
    assert watched.page_errors == [], watched.page_errors
