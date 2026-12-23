"""畫面考卷：用真的無頭瀏覽器開本機網頁，驗事先想得到的那幾種壞法。

程式驗得出來的只有事先想得到的：每一頁打得開、瀏覽器沒報錯、圖上真的有線、點了有反應、
畫面上沒有沒格式化的數字或 JS 的空值字樣。事先想不到的（字擠在一起、難看）靠人截圖親眼看，不在這裡。
瀏覽器（無頭 Chromium：Chrome 的核心、不開視窗）缺席就紅、不跳過：雲端 verify 在考卷前那一步先裝好，
本機第一次要先跑 `uv run playwright install --only-shell chromium`。
"""
from __future__ import annotations

import json
import re
import sys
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
from playwright.sync_api import Browser, ConsoleMessage, Error, Page, Response, Route, expect, sync_playwright

from aosr.gui.app import GuiSettings, create_app, repo_root
from aosr.gui.gpu_status import GpuCheck
from aosr.gui.gradient_jobs import Launcher
from aosr.reporting.result import SchemeResult, save_result
from tests.engine._construction_gui_server import _stop_calculations
from tests.engine._copy_result_runner import _copy_runner as _copy_runner
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._input_page_steps import (autosave, check_result, close_results, open_example_scheme, open_results, open_scheme, press_save_as, put_room_directly, recheck, reveal, set_room)
from tests.engine._gui_cache import gui_load_result_memo, gui_startup_identity_memo
from tests.engine._zone_view import FLAT_ZONE_VIEW
from tests.engine.test_scheme_pipeline import shared_control_result
from tests.engine._modal_cases import runner as modal_test_runner
from aosr.reporting.modal_diagnosis_model import ModalDiagnosis, ModalDiagnosisState
from tests.engine._input_step import in_step
from tests.engine._result_more import PLAN_VIEW_PLAN, RESULT_MORE_OPEN

RUN_ID = "c" * 32
# 畫布上「有顏色」的點：紅綠藍三色最大減最小超過 60。軸線、格線、字是灰黑色，差值接近 0；
# results.js 的曲線顏色前幾色差值都在 60 以上。uPlot（畫圖的函式庫）沒給線條顏色就一條線都不畫，
# 那時候這個數是 0——第二步截圖抓到的就是這種。
LINES_DRAWN_JS = """() => {
  const canvas = document.querySelector("#chart canvas");
  if (!canvas) return false;
  const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
  for (let i = 0; i < data.length; i += 4) {
    const high = Math.max(data[i], data[i + 1], data[i + 2]);
    const low = Math.min(data[i], data[i + 1], data[i + 2]);
    if (data[i + 3] > 0 && high - low > 60) return true;
  }
  return false;
}"""
# 伺服器給的數字都已格式化成固定位數；最細的是超出量，極小時最多印到 12 位（result_view._excess）。
# JS 直接印一個浮點原值通常是 15～17 位有效數字，所以十三位以上小數就是有一格繞過伺服器
# （第二步截圖抓過十幾位小數的表）。
LONG_DECIMAL = re.compile(r"\d\.\d{13,}")
# 結果頁圖例一條線的標籤是「喇叭顯示名 → 座位顯示名」，取出座位顯示名。
LEGEND_RECEIVER = re.compile(r" → (.+)$")
# JS 讀到不存在的欄位、或把物件直接印出來時會出現的字樣；Python 的字典樣子表示伺服器轉印了原物件。
# 頁面自己會接住載入時的例外、把訊息寫進畫面（結果頁寫進拒收區塊、輸入頁寫進訊息列），
# 那種錯瀏覽器不會記成 JS 例外，所以成功的頁面另外要查拒收區塊藏著、該有字的格子有字。
RAW_VALUES = re.compile(r"undefined|NaN|\[object Object\]|\bnull\b|\bNone\b|\{'")
# 一顆按鈕（或做成按鈕樣子的連結）看起來的樣子：底色、字色、圓角、內距、字級、底線、高度。
BUTTON_LOOK_JS = """(node) => {
  const own = getComputedStyle(node);
  return [own.backgroundColor, own.color, own.borderRadius, own.padding, own.fontSize,
          own.textDecorationLine, Math.round(node.getBoundingClientRect().height)];
}"""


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
def result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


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
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("本機網頁沒有起來")
        time.sleep(0.05)
    port = int(server.servers[0].sockets[0].getsockname()[1])
    assert port >= 18000
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        try:
            # 假計算可能還在等放行。趁伺服器仍能確認行程身分時停止並等它回收。
            if runner is not None and str(data_dir / "copy-result.py") in runner:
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


def _save(data_dir: Path, result: SchemeResult) -> None:
    # 伺服器起來時才建子資料夾；結果檔要在打開頁面前就在，所以這裡先建。
    (data_dir / "results").mkdir(parents=True, exist_ok=True)
    save_result(result, data_dir / "results" / f"{RUN_ID}.json")


def _open_raw_folds(page: Page) -> None:
    """結果頁的原始資料（逐筆警戒、逐條反射路徑，#1350）一開始收著：先核兩個都收著，再展開，後面照舊讀裡面的字。"""
    folds = page.locator("details.raw")
    assert folds.evaluate_all("nodes => nodes.map((node) => [node.id, node.open])") == [
        ["alerts-fold", False], ["reflections-fold", False]]
    for summary in folds.locator(":scope > summary").all():
        summary.click()
    assert folds.evaluate_all("nodes => nodes.every((node) => node.open)")


def _wait_for_lines(page: Page) -> None:
    # 等到畫布上真的出現曲線顏色；等不到就逾時紅（uPlot 在下一個微任務才畫，不能點完立刻讀）。
    page.wait_for_function(LINES_DRAWN_JS, timeout=10_000)


def _legend_labels(page: Page) -> list[str]:
    # 結果頁圖例不跟游標（live: false）：uPlot 不畫 x 軸那一格，也不在線名後面掛「--」，每一格都是一條曲線。
    return [text.strip() for text in page.locator("#chart .u-legend .u-series").all_inner_texts()]


def _assert_text_is_formatted(page: Page) -> None:
    text = page.locator("body").inner_text()
    assert not LONG_DECIMAL.findall(text), LONG_DECIMAL.findall(text)
    assert not RAW_VALUES.findall(text), RAW_VALUES.findall(text)


def _assert_quiet(watched: Watched) -> None:
    assert watched.console_errors == []
    assert watched.page_errors == []


def _assert_quiet_but_plan_refused(watched: Watched) -> None:
    """頁面沒丟錯；主控台每一條錯都對得上這一頁收到的一次平面圖檢查拒收（``/api/plan`` 回 422：表單有格子空著，
    #1265 單元 6 起改定一格就自動檢查，清空一格再離開必然有這一次）。別的請求出錯、或主控台多一條對不上的錯，照樣紅。"""
    # 同一次拒收的兩個事件（主控台那一條、回應那一筆）分頭送到考卷這邊，背景自動存檔那一次正好在收尾回來時會先到一個：
    # 讓事件佇列跑一下（最多約 3 秒）等兩邊條數對齊、而且連續 10 次（約 0.2 秒）都對齊才比，比的還是同一條等式
    # （#1495 florian-coder 一跑 3 對 2）。不在剛好對上的那一下就收：多出來的一條錯被另一次拒收的回應先抵掉，會蓋過去（審查 #1495 第 2 條）。
    steady = 0
    for _ in range(150):
        steady = steady + 1 if len(watched.console_errors) == len(watched.failed_responses) else 0
        if steady >= 10:
            break
        watched.page.wait_for_timeout(20)
    assert watched.page_errors == []
    assert all(item == "422 /api/plan" for item in watched.failed_responses), watched.failed_responses
    assert len(watched.console_errors) == len(watched.failed_responses), (watched.console_errors, watched.failed_responses)
    assert all("422" in text for text in watched.console_errors), watched.console_errors


def test_editing_after_calculation_marks_result_stale(tmp_path: Path, browser: Browser,
                                                      result: SchemeResult) -> None:
    with _serve(tmp_path, _copy_runner(tmp_path, result)) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        in_step(page, "#calculate").click()
        in_step(page, "#result-link").wait_for(state="visible")
        first = in_step(page, "#result-link").get_attribute("href")
        assert first is not None
        # 算完的訊息講白話：不印結果檔的路徑、也不印 32 位計算代號，看結果交給旁邊的「查看結果頁」連結。
        finished = page.locator("#messages").inner_text()
        assert "算完了" in finished and "算好了 ▸ 看結果" in finished
        assert first.rsplit("/", 1)[1] not in finished and "/" not in finished and ".json" not in finished
        assert in_step(page, "#result-stale").is_hidden()
        # 訊息叫人「按」查看結果頁，它就要長得像按鈕：有底色、沒有底線（#2089 起 04 清單上的「看」是底線小字，不再跟它比）；字是亮色、13px、直角。
        look = in_step(page, "#result-link").evaluate(BUTTON_LOOK_JS)
        assert look[0] != "rgba(0, 0, 0, 0)" and [look[index] for index in (1, 2, 4, 5)] == ["rgb(228, 229, 231)", "0px", "13px", "none"], look
        reveal(page, "#speaker-left-x").fill("1.7")
        assert in_step(page, "#result-stale").is_visible()
        assert in_step(page, "#result-link").get_attribute("href") == first
        press_save_as(page, "next")
        page.wait_for_function("() => document.querySelector('#save-id').value === 'next'")
        in_step(page, "#calculate").click()
        page.wait_for_function("old => document.querySelector('#result-link').getAttribute('href') !== old", arg=first)
        assert in_step(page, "#result-stale").is_hidden()
        # 開舊方案時結果連結與舊結果標示一起藏：畫面上那份結果不一定是打開的這一份算的。
        in_step(page, "#speaker-left-x").fill("1.8")
        assert in_step(page, "#result-stale").is_visible()
        open_scheme(page, "next")
        page.wait_for_function("() => document.querySelector('#result-link').hidden")
        assert in_step(page, "#result-stale").is_hidden()
        _assert_quiet(watched)


def test_finished_run_is_not_attached_to_a_different_form(tmp_path: Path, browser: Browser,
                                                         result: SchemeResult) -> None:
    # 算完時表單已經不是算的那一份（開算後換開另一份、或開算後改過），連結不准掛在表單旁邊。
    with _serve(tmp_path, _copy_runner(tmp_path, result, wait=True)) as base, \
            _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path, "other")
        open_example_scheme(page, base, tmp_path)
        in_step(page, "#calculate").click()
        page.wait_for_function("() => !document.querySelector('#stop').disabled")
        page.goto(f"{base}/?scheme=other", wait_until="networkidle")
        page.wait_for_function("openedId === 'other' && !inputBusy")
        (tmp_path / "release").touch()
        page.wait_for_function("() => document.querySelector('#messages').textContent.includes('算完了')",
                               timeout=15_000)
        assert in_step(page, "#result-link").is_hidden()
        (tmp_path / "release").unlink()
        in_step(page, "#calculate").click()
        page.wait_for_function("() => !document.querySelector('#stop').disabled")
        reveal(page, "#speaker-left-x").fill("1.7")
        (tmp_path / "release").touch()
        page.wait_for_function("() => document.querySelector('#stop').disabled", timeout=15_000)
        assert "算完了" in page.locator("#messages").inner_text()
        assert in_step(page, "#result-link").is_hidden()
        _assert_quiet(watched)


def test_blocked_save_keeps_the_edited_mark(tmp_path: Path, browser: Browser,
                                            result: SchemeResult) -> None:
    # 正在算的那份改動要保住：自動存檔把改動存成新的一份（11-30 起），原本那筆算完也不能把連結掛在新表單旁邊。
    with _serve(tmp_path, _copy_runner(tmp_path, result, wait=True)) as base, \
            _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        in_step(page, "#calculate").click()
        page.wait_for_function("() => document.querySelector('#run-state').textContent.includes('計算中')")
        set_room(page, "Lx", "5.5")
        page.wait_for_function("openedId === 'example-2' && !formHasEdits()")
        edited = json.loads((tmp_path / "schemes" / "example-2.json").read_text())
        assert edited["scene"]["room_m"]["Lx"] == 5.5
        (tmp_path / "release").touch()
        page.wait_for_function("() => document.querySelector('#messages').textContent.includes('算完了')",
                               timeout=15_000)
        assert in_step(page, "#result-link").is_hidden()
        _assert_quiet(watched)


def test_second_calculation_leaves_no_orphan_polling(tmp_path: Path, browser: Browser,
                                                     result: SchemeResult) -> None:
    # 第一筆還在算就再按一次計算：第一筆的計時器要停掉，不然算完後它每秒還在查、蓋掉訊息。
    with _serve(tmp_path, _copy_runner(tmp_path, result, wait=True)) as base, \
            _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        second = "another-room"
        document = page.evaluate("structuredClone(scheme)")
        document["scheme_id"] = second
        (tmp_path / "schemes" / f"{second}.json").write_text(json.dumps(document))
        first = page.locator("#save-id").input_value()
        in_step(page, "#calculate").click()
        page.wait_for_function("() => document.querySelector('#run-state').textContent.includes('計算中')")
        open_scheme(page, second)
        page.wait_for_function("name => openedId === name", arg=second)
        with page.expect_response(lambda response: response.url == f"{base}/api/runs"
                                  and response.request.method == "POST") as second_run:
            in_step(page, "#calculate").click()
        assert second_run.value.status == 200
        # 第二筆被查過兩次（至少一個輪詢間隔）才放行：太早放行時，按鈕處理函式自己那一次查詢就看到
        # 算完、順手清掉第一筆留下的計時器，「開算前沒停第一筆計時器」的錯會被蓋掉（#586 審查實測 8 次只抓到 1 次）。
        second_id = second_run.value.json()["run_id"]
        for _ in range(2):
            with page.expect_request(lambda request: request.url == f"{base}/api/runs/{second_id}"):
                pass
        # #796：第一筆還在算，換到底下那一列；兩筆都算完後那一列拿掉。
        page.wait_for_function("() => !document.querySelector('#other-runs').hidden")
        assert [text.startswith(f"另一筆：「{first}」") and "計算中" in text for text in in_step(page, "#other-runs li").all_inner_texts()] == [True]
        (tmp_path / "release").touch()
        in_step(page, "#result-link").wait_for(state="visible", timeout=15_000)
        page.wait_for_function("() => document.querySelector('#other-runs').hidden", timeout=10_000)
        polled: list[str] = []
        page.on("request", lambda request: polled.append(request.url) if "/api/runs/" in request.url else None)
        page.wait_for_timeout(2500)
        assert polled == []
        _assert_quiet(watched)


def test_buttons_work_even_if_a_list_fails_to_load(tmp_path: Path, browser: Browser) -> None:
    def broken(route: Route) -> None:
        route.fulfill(status=500, content_type="application/json", body='{"error": "清單壞了"}')

    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        try:
            page.route("**/api/results", broken)
            open_example_scheme(page, base, tmp_path)
            page.evaluate("() => { document.querySelector('#messages').textContent = ''; }")
            recheck(page)
            page.wait_for_function("() => document.querySelector('#messages').textContent === '檢查通過'")
        finally:
            page.close()


def test_label_table_failure_stays_on_screen(tmp_path: Path, browser: Browser) -> None:
    # 名稱表載不到：列名退回代號，旁邊要有一行一直看得到的說明。以前寫在訊息列，
    # 同一次開頁就被「檢查通過」蓋掉，畫面上只剩英文代號配綠字的檢查通過。
    # 那一行只講白話：伺服器的話與瀏覽器的英文原文（「Failed to fetch」、「Unexpected token」）收在摺起來的技術細節。
    def server_error(route: Route) -> None:
        route.fulfill(status=500, content_type="application/json", body='{"error": "名稱表壞了"}')

    def not_json(route: Route) -> None:
        route.fulfill(status=500, content_type="text/html", body="<html>Internal Server Error</html>")

    def unreachable(route: Route) -> None:
        route.abort()

    with _serve(tmp_path) as base:
        for broken, reason in ((server_error, "名稱表壞了"), (not_json, "讀不懂"), (unreachable, "連不上")):
            with _open(browser, "about:blank") as watched:
                page = watched.page
                page.route("**/api/labels", broken)
                open_example_scheme(page, base, tmp_path)
                page.wait_for_function("() => document.querySelector('#messages').textContent === '檢查通過'")
                notice = in_step(page, "#labels-notice")
                shown = notice.inner_text()
                assert notice.is_visible() and "中文名沒載到" in shown, shown
                assert not re.search(r"[A-Za-z]", shown) and reason not in shown, shown
                technical = in_step(page, "#labels-technical")
                assert technical.is_hidden() and reason in (technical.text_content() or "")
                if broken is not server_error:
                    # 瀏覽器的英文原文沒有丟掉，只是收進技術細節。
                    assert "瀏覽器原文：" in (technical.text_content() or "")
                title = reveal(page, "#speaker-left-x").locator("xpath=ancestor::div[@class='row']/strong")
                assert title.inner_text() == "left"
                # 名稱表的說明跟喇叭與座位的列放在同一區（#1265 起是第 1 段），再按一次檢查也還在。
                assert notice.evaluate("node => node.closest('section').querySelector('h2 .step-title').textContent") == "房間和擺位"
                page.locator("#messages").evaluate("node => { node.textContent = ''; }")
                recheck(page)
                page.wait_for_function("() => document.querySelector('#messages').textContent === '檢查通過'")
                assert notice.is_visible() and notice.inner_text() == shown
                notice.locator("summary").click()
                assert technical.is_visible()
                assert all("500" in text or "ERR_FAILED" in text for text in watched.console_errors), \
                    watched.console_errors
                assert watched.page_errors == []


def test_problem_messages_name_the_form_field_in_chinese(tmp_path: Path, browser: Browser) -> None:
    # 檢查回的是方案裡的欄位路徑（英文，例如 receiver_set.points.5.position_m.2）；伺服器把它寫成
    # 表單上那一格的中文名加白話，訊息列照印。座位用順序號找到是哪一個座位、軸用 0／1／2 對 x／y／z。
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        reveal(page, "#plan-legend li").first.wait_for()
        reveal(page, "#use-scattering").check()
        for scatter in in_step(page, "#scattering input").all():
            scatter.fill("0.2")

        def shown_after_check(expected: str | re.Pattern[str]) -> str:
            # 等到寫的是這一次的那一句（只等「不是空的」不夠：上一次還在路上的回覆晚到，會先寫進來）。
            page.locator("#messages").evaluate("node => { node.textContent = ''; }")
            recheck(page)
            expect(page.locator("#messages")).to_have_text(expected)
            return page.locator("#messages").inner_text()

        # 房間尺寸那三格（#1264 第四刀起藏著，畫面上只有範圍）填不出空的：不在這一排。
        for field, name in (("#wall-floor", "地板阻抗"),
                            ("#scatter-ceiling", "天花散射"), ("#speaker-right-y", "右聲道喇叭 y 座標"),
                            ("#receiver-up-z", "主位上方 z 座標"), ("#receiver-main-x", "主位 x 座標")):
            before = page.locator(field).input_value()
            reveal(page, field).fill("")
            assert shown_after_check(f"{name}：空著沒填") == f"{name}：空著沒填", field
            page.locator(field).fill(before)
            assert shown_after_check("檢查通過") == "檢查通過", field
        # 方案區的格子也寫中文名（方案代號是唯讀格，這裡直接清空它來考）。
        page.locator("#save-id").evaluate("node => { node.value = ''; }")
        assert shown_after_check(re.compile("^方案代號：")).startswith("方案代號：")
        page.locator("#save-id").evaluate("(node, name) => { node.value = name; }",
                                          page.request.get(f"{base}/api/example").json()["scheme"]["scheme_id"])
        assert shown_after_check("檢查通過") == "檢查通過"
        labels = page.request.get(f"{base}/api/labels").json()
        example = page.request.get(f"{base}/api/example").json()["scheme"]
        role = next(channel["role"] for channel in example["channel_group"]["channels"]
                    if channel["speaker_id"] == "left")
        # 喇叭跑出房間：檢查點名的是那支喇叭（路徑只寫整份方案），訊息列寫喇叭的中文名，不掛英文的「scheme：」。
        in_step(page, "#speaker-left-x").fill("99")
        out = f"{labels['speakers'][role]}：座標超出房間"
        assert shown_after_check(re.compile("^" + re.escape(out))).startswith(out)
        # 喇叭跟主位同一點：檢查每一對各報一次，訊息列只一行、寫喇叭的中文名。
        primary = page.evaluate("() => scheme.receiver_set.points.find((point) => point.role === 'primary').position_m")
        for axis, value in zip("xyz", primary, strict=True):
            in_step(page, f"#speaker-left-{axis}").fill(str(value))
        same = f"{labels['speakers'][role]}：跟主位放在同一點"
        assert shown_after_check(re.compile("^" + re.escape(same))).split("\n") == [f"{labels['speakers'][role]}：跟主位放在同一點"
                                                    "（產品預設指向讓喇叭對準主位，兩者不能重合）"]
        assert all("422" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_open_saved_scheme_then_save_as_keeps_original(tmp_path: Path, browser: Browser) -> None:
    # 存成新名字之後的改動只進新的那一份（11-30 起自動存檔）；拿已經有的名字存，伺服器回 409、訊息列講撞名。
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        set_room(page, "Lx", "5.5", leave=False)
        press_save_as(page, "A")
        page.wait_for_function("() => document.querySelector('#save-id').value === 'A' && !inputBusy")
        set_room(page, "Lx", "5.7")
        autosave(page)
        assert json.loads((tmp_path / "schemes" / "A.json").read_text())["scene"]["room_m"]["Lx"] == 5.7
        before = (tmp_path / "schemes" / "A.json").read_bytes()
        press_save_as(page, "b")
        page.wait_for_function("() => document.querySelector('#save-id').value === 'b' && !inputBusy")
        set_room(page, "Lx", "5.6")
        autosave(page)
        assert (tmp_path / "schemes" / "A.json").read_bytes() == before
        assert json.loads((tmp_path / "schemes" / "b.json").read_text())["scene"]["room_m"]["Lx"] == 5.6
        press_save_as(page, "A")
        page.wait_for_function("() => document.querySelector('#messages').textContent.includes('已經有叫')")
        assert (tmp_path / "schemes" / "A.json").read_bytes() == before
        # 撞名時伺服器照設計回 409，瀏覽器會記一筆「載入失敗」，那是預期的；JS 自己不准拋錯。
        assert all("409" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


        assert watched.page_errors == []


def test_results_list_links_to_result_page(tmp_path: Path, browser: Browser,
                                          result: SchemeResult) -> None:
    _save(tmp_path, result)
    # #1265 單元 4：選為 A／B 改成勾兩筆（同一筆不能同時當 A 和 B），多放一筆同一份方案的結果才勾得出兩筆。
    save_result(result, tmp_path / "results" / f"{'b' * 32}.json")
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        open_results(page)
        page.locator("#results-list tr").first.wait_for()
        assert result.scheme.scheme_id in page.locator("#results-list tr").first.inner_text()
        _assert_text_is_formatted(page)
        # #1864：清單直接看計算項目，舊版指紋與提交碼都不進這一列。
        row_text = page.locator("#results-list tr").first.inner_text()
        assert "照牆上貼的算一次" in row_text
        assert not re.search(r"跟現在相同|物理改過|指紋|引擎|提交", row_text)
        assert not re.search(r"[0-9a-f]{7}", row_text), f"清單顯示七碼雜湊：{row_text}"
        assert page.locator("#results-list tr").first.locator("[title]").count() == 0
        # 「看」仍是連結（連到結果頁），但外觀跟同一列的「刪掉」一樣：底色、字色、圓角、內距、高度都相同，
        # 看起來是同一組動作（#2089 定稿：兩個都是底線小字，橘色只留給頁底那一顆）。
        row = page.locator("#results-list tr").first
        looks = [row.locator("a").evaluate(BUTTON_LOOK_JS),
                 *row.locator("button").evaluate_all(f"nodes => nodes.map({BUTTON_LOOK_JS})")]
        assert looks[0][5] == "underline" and looks[1:]
        assert all(item == looks[0] for item in looks[1:]), looks
        # 勾好兩筆，頁底那一顆換成「比較這 2 份」；沒勾好之前比較停用。
        assert page.locator("#compare-go").get_attribute("aria-disabled") == "true"
        check_result(page, str(row.get_attribute("data-run-id")))
        check_result(page, str(page.locator("#results-list tr").nth(1).get_attribute("data-run-id")))
        assert page.locator("#compare-go").get_attribute("aria-disabled") == "false"
        go = page.locator("#results-foot .finish-go")
        assert go.inner_text() == "比較這 2 份" and go.get_attribute("href") == page.locator("#compare-go").get_attribute("href")
        # 頁底那一顆的基準（#2089 定稿）：右下角、208×44、直角、橘色，整頁的按鈕只有它是橘的。
        shape = go.evaluate("""node => { const own = getComputedStyle(node), box = node.getBoundingClientRect();
            const orange = [...document.querySelectorAll("#results-panel :is(a, button)")].filter(item => getComputedStyle(item).backgroundColor === own.backgroundColor);
            return [own.backgroundColor, own.borderRadius, own.color, own.fontSize, box.width, box.height, Math.round(document.documentElement.clientWidth - box.right), Math.round(innerHeight - box.bottom), orange.length]; }""")
        assert shape == ["rgb(243, 154, 91)", "0px", "rgb(42, 32, 24)", "15px", 208, 44, 24, 16, 1], shape
        page.locator("#results-list tr a").first.click()
        _wait_for_lines(page)
        _assert_quiet(watched)


def test_failed_run_says_failed_and_hangs_no_result_link(tmp_path: Path, browser: Browser,
                                                          result: SchemeResult) -> None:
    """計算失敗時畫面寫失敗、不掛結果連結；結果檔已經寫出來、只是離開碼不是 0，也一樣。"""
    source = tmp_path / "fixture-result.json"
    save_result(result, source)
    script = tmp_path / "write-then-fail.py"
    script.write_text(f"import shutil,sys\nshutil.copyfile({str(source)!r}, sys.argv[sys.argv.index('--out') + 1])\n"
                      "sys.stderr.write('寫完才出錯\\n')\nsys.exit(3)\n")
    with _serve(tmp_path, (sys.executable, str(script))) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        in_step(page, "#calculate").click()
        page.wait_for_function("() => document.querySelector('#run-state').textContent.includes('失敗')")
        assert in_step(page, "#result-link").is_hidden()
        assert "算完了" not in page.locator("#messages").inner_text()
        assert in_step(page, "#stop").is_disabled()
        assert in_step(page, "#run-log").is_visible()
        # 技術細節預設收起來，收起來時看不到字；讀原文用 text_content。
        assert "寫完才出錯" in (in_step(page, "#run-log-text").text_content() or "")
        _assert_quiet(watched)


def test_reload_recovers_running_job_and_stop(tmp_path: Path, browser: Browser) -> None:
    script = tmp_path / "sleep-runner.py"
    script.write_text("import time\ntime.sleep(60)\n")
    with _serve(tmp_path, (sys.executable, str(script))) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        in_step(page, "#calculate").click()
        page.wait_for_function("() => !document.querySelector('#stop').disabled")
        run_id = page.evaluate("() => runId")
        try:
            page.reload(wait_until="networkidle")
            page.wait_for_function("() => !document.querySelector('#stop').disabled")
            assert "計算中" in in_step(page, "#run-state").inner_text()
            in_step(page, "#stop").click()
            page.wait_for_function("() => document.querySelector('#run-state').textContent.includes('已停止')")
            assert in_step(page, "#stop").is_disabled()
            # 已結束的不接回：重新整理後不再貼上一筆已停止的狀態（開頁那時一筆在算的都沒有）。
            page.reload(wait_until="networkidle")
            assert in_step(page, "#run-state").inner_text() == ""
            assert in_step(page, "#stop").is_disabled()
            _assert_quiet(watched)
        finally:
            if page.request.get(f"{base}/api/runs/{run_id}").json()["status"] == "running":
                page.request.post(f"{base}/api/runs/{run_id}/stop", data="{}",
                                  headers={"Content-Type": "application/json"})


def test_input_page_draws_plan_on_open_and_check_button_answers(tmp_path: Path,
                                                                browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        # 平面圖與側面圖一打開就畫（第二步截圖抓過「要先存檔才畫」）。
        for svg in ("#plan-xy", "#plan-xz"):
            reveal(page, f"{svg} circle").first.wait_for()
            assert page.locator(f"{svg} rect").count() > 0, svg
        # 六面牆的阻抗倍數（幾倍 ρc）是伺服器算好回來填的；載入時出錯會被接住、訊息又被「檢查通過」蓋掉，
        # 只有這幾格空著看得出來。
        page.wait_for_function("""() => {
          const cells = [...document.querySelectorAll("#walls span[id^='multiple-']")];
          return cells.length > 0 && cells.every((cell) => cell.textContent.trim() !== "");
        }""")
        page.locator("#messages").evaluate("(element) => { element.textContent = ''; }")
        recheck(page)
        expect(page.locator("#messages")).to_have_text("檢查通過")
        _assert_text_is_formatted(page)
        _assert_quiet(watched)


def test_zoom_labels_legend_and_marker_detail(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        reveal(page, "#zoom-xy circle").first.wait_for()
        for svg in ("#zoom-xy", "#zoom-xz"):
            boxes = page.locator(f"{svg} text").evaluate_all(
                "nodes => nodes.map(node => { const b = node.getBBox(); return {x:b.x,y:b.y,w:b.width,h:b.height}; })")
            for index, first in enumerate(boxes):
                for second in boxes[index + 1:]:
                    overlap = max(0, min(first["x"] + first["w"], second["x"] + second["w"]) -
                                  max(first["x"], second["x"])) * max(
                                      0, min(first["y"] + first["h"], second["y"] + second["h"]) -
                                      max(first["y"], second["y"]))
                    assert overlap == 0
            collisions = page.locator(svg).evaluate("""svg => {
              const groups = [...svg.querySelectorAll('g[data-keys]')];
              return groups.flatMap(group => {
                const box = group.querySelector('text').getBBox();
                return groups.filter(other => other !== group).filter(other => {
                  const circle = other.querySelector('circle');
                  const x = Number(circle.getAttribute('cx'));
                  const y = Number(circle.getAttribute('cy'));
                  const r = Number(circle.getAttribute('r'));
                  return box.x < x + r && x - r < box.x + box.width &&
                    box.y < y + r && y - r < box.y + box.height;
                }).map(other => [group.dataset.keys, other.dataset.keys]);
              });
            }""")
            assert collisions == [], (svg, collisions)
        scheme = page.request.get(f"{base}/api/example").json()["scheme"]
        expected = {f"speaker:{name}" for name in scheme["speakers"]} | {
            f"receiver:{point['receiver_id']}" for point in scheme["receiver_set"]["points"]}
        shown = set(in_step(page, "#plan-legend li").evaluate_all("nodes => nodes.map(node => node.dataset.id)"))
        assert shown == expected
        plan = page.request.post(f"{base}/api/plan", data=scheme).json()
        for svg, name in (("#zoom-xy", "zoom_plan"), ("#zoom-xz", "zoom_side")):
            drawn = page.locator(f"{svg} g[data-keys]").evaluate_all(
                "nodes => nodes.map(node => [node.dataset.keys.split(' ').sort(), (node.querySelector('text') || {textContent: ''}).textContent])")
            # 瀏覽器傳回來的是清單，伺服器這邊也組成清單再比（組合跟清單不相等）。
            server = [[sorted(item["keys"]), item["caption"]] for item in plan["views"][name]]
            assert sorted(drawn) == sorted(server)
            listening = {point["key"] for point in plan["receivers"]
                         if point["role"] in {"primary", "surrounding"}}
            assert {key for keys, _ in drawn for key in keys} == listening
        # 01 的喇叭與座位按不到（老闆 12-01：在 02 設），明細照樣寫在每一點的滑過說明裡。
        marker = in_step(page, "#zoom-xy g[data-keys]").first
        assert marker.locator("title").text_content() and marker.get_attribute("pointer-events") == "none"
        _assert_quiet(watched)


def test_plan_refresh_clears_stale_detail_and_legend(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        reveal(page, "#zoom-xy g[data-keys]").first.wait_for()
        reveal(page, "#receiver-front-x").fill("3.0")
        recheck(page)
        # 等到畫的是改完 x 的那一次（明細清空不夠：更早一次重畫也會清，之後這一次才落地、又把剛點出來的明細清掉）。
        page.wait_for_function("""() => document.querySelector('#plan-detail').textContent === ''
          && (document.querySelector("#plan-legend li[data-id='receiver:front']")?.textContent ?? '').includes('x 3.00')""")
        put_room_directly(page, "Lx", "")  # 畫面上的範圍填不出空的房間：直接清藏著的那一格
        recheck(page)
        page.wait_for_function("() => document.querySelector('#messages').textContent.includes('空著沒填')")
        page.wait_for_function("() => !document.querySelector('#plan-legend li') && !document.querySelector('#plan-xy circle')")
        assert not in_step(page, "#plan-legend li").all_inner_texts()
        assert in_step(page, "#plan-detail").inner_text() == ""
        for svg in ("#plan-xy", "#plan-xz", "#zoom-xy", "#zoom-xz"):
            assert not page.locator(f"{svg} circle").evaluate_all("nodes => nodes.map(node => node.outerHTML)")
        # 長度清空時伺服器照設計回 422，瀏覽器會記一筆「載入失敗」，那是預期的；JS 自己不准拋錯。
        assert all("422" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_plan_collision_and_other_seat_draw_server_captions(tmp_path: Path,
                                                            browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, f"{base}/") as watched:
        open_example_scheme(page := watched.page, base, tmp_path)
        page.evaluate("""() => {
          scheme.receiver_set.points.push({receiver_id: 'seat2', position_m: [1.5, 1.2, 1.2],
            role: 'other_seat', importance: 0, direction_relative_to_primary: null});
          renderForm();
        }""")
        # 右喇叭搬到「左」那個周圍點上，兩個疊成一格（座標照範例現讀，不寫死）。
        left = page.evaluate("() => scheme.receiver_set.points.find(point => point.receiver_id === 'left').position_m")
        reveal(page, "#speaker-right-x").fill(str(left[0]))
        in_step(page, "#speaker-right-y").fill(str(left[1]))
        recheck(page)
        # 等到畫的是搬完喇叭、加了 seat2 的那一次（只等「圖例有東西」不夠：上一次的圖例早就有內容，負載重時會拿舊圖比對）。
        page.wait_for_function("""() => document.querySelector("#plan-legend li[data-id='receiver:seat2']")
          && (document.querySelector("#plan-xy g[data-keys*='speaker:right']")?.dataset.keys ?? '').includes('receiver:left')""")
        scheme = page.evaluate("() => collect()")
        plan = page.request.post(f"{base}/api/plan", data=scheme).json()
        keys = {item["key"] for item in plan["speakers"] + plan["receivers"]}
        assert set(in_step(page, "#plan-legend li").evaluate_all(
            "nodes => nodes.map(node => node.dataset.id)")) == keys
        for svg, name in (("#plan-xy", "plan"), ("#plan-xz", "side")):
            drawn = page.locator(f"{svg} g[data-keys]").evaluate_all(
                "nodes => nodes.map(node => [node.dataset.keys.split(' ').sort(), (node.querySelector('text') || {textContent: ''}).textContent])")
            server = [[sorted(item["keys"]), item["caption"]] for item in plan["views"][name]
                      if item["drawn"]]
            assert sorted(drawn) == sorted(server)
            assert any("receiver:seat2" in group and caption == "" for group, caption in drawn)
        collision = in_step(page, "#plan-xy g[data-keys*='speaker:right']")
        assert "receiver:left" in (collision.get_attribute("data-keys") or "")
        assert collision.locator("text").text_content() == "R"
        for svg in ("#zoom-xy", "#zoom-xz"):
            assert all("receiver:seat2" not in keys for keys in page.locator(
                f"{svg} g[data-keys]").evaluate_all("nodes => nodes.map(node => node.dataset.keys)"))
        _assert_quiet(watched)


# 重算開始時伺服器回的樣子（jobs.get 那一包的幾格）：真的 32 碼計算代號與參考秒數；頁面不准把代號印出來。
STARTED_RUN_ID = "0123456789abcdef" * 2
STARTED_RUN = ('{"run_id": "' + STARTED_RUN_ID + '", "status": "running", "reference_s": 360, '
               '"display_text": "「wall-1」計算中；已跑 0.0 秒，參考值約 360 秒"}')


def _check_rerun_starts_once(page: Page, button: str, state: str) -> list[str]:
    """按兩次重算：只送出一次、按鈕停用；說明講要等多久、新結果去哪裡看並連到方案輸入頁，不印計算代號。"""
    requested: list[str] = []

    def capture(route: Route) -> None:
        requested.append(route.request.url)
        route.fulfill(status=200, content_type="application/json", body=STARTED_RUN)

    page.route("**/api/results/*/rerun", capture)
    page.locator(button).click()
    page.locator(state).filter(has_text="已開始計算完整數據").wait_for()
    assert page.locator(button).is_disabled()
    # 老闆再按一次（真的滑鼠點，不管按鈕停用沒）：不准再起一份好幾分鐘的計算。
    page.locator(button).click(force=True)
    page.wait_for_timeout(300)
    text = page.locator(state).inner_text()
    assert "參考時間約 6 分鐘" in text and "方案輸入頁" in text and "「結果清單」" in text, text
    link = page.locator(f"{state} a")
    assert link.inner_text() == "前往方案輸入頁" and link.get_attribute("href") == "/"
    assert STARTED_RUN_ID not in page.locator("body").inner_text()
    _assert_text_is_formatted(page)
    return requested


def test_result_page_waits_while_the_run_is_still_computing(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """一般計算還在跑、結果檔還沒寫出來：結果頁只說還在算，不顯示「結果讀取失敗／伺服器回應 404」；
    結果寫出來以後自己畫出來，不用人重新整理（2026-11-29 老闆按了「看結果頁」看到 404）。"""
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    waiting = {"error": RUN_ID, "run_status": "running", "run_notice": "這一筆還在計算中",
               "waiting_text": "還在算，算完這一頁會自己出來"}
    asked: list[str] = []

    def still_running(route: Route) -> None:
        asked.append(route.request.url)
        if (tmp_path / "results" / f"{RUN_ID}.json").is_file():
            route.continue_()
        else:
            route.fulfill(status=404, content_type="application/json", body=json.dumps(waiting))

    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        try:
            page.route(f"{base}/api/results/{RUN_ID}", still_running)
            page.goto(f"{base}/results/{RUN_ID}")
            expect(in_step(page, "#run-notice")).to_have_text(waiting["waiting_text"])
            assert page.locator("#rejection").is_hidden() and page.locator("#content").is_hidden()
            _save(tmp_path, result)
            page.locator("#content").wait_for(state="visible", timeout=15_000)
            assert in_step(page, "#run-notice").is_hidden() and page.locator("#rejection").is_hidden()
            assert len(asked) >= 2
        finally:
            page.close()


def test_result_page_says_offline_and_keeps_trying_when_reloads_fail(tmp_path: Path, browser: Browser) -> None:
    """等的途中讀不到（斷線）：不再掛著「會自己出來」那一句（審查第 3 點），改說連不上、照樣隔幾秒再讀，
    不跳「結果讀取失敗」（另一家審查 新-03：一次瞬斷就永遠停查是錯的；這一題斷線一直不恢復）。"""
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    waiting = {"error": RUN_ID, "run_status": "running", "run_notice": "這一筆還在計算中",
               "waiting_text": "還在算，算完這一頁會自己出來"}
    asked: list[str] = []

    def then_offline(route: Route) -> None:
        asked.append(route.request.url)
        if len(asked) == 1:
            route.fulfill(status=404, content_type="application/json", body=json.dumps(waiting))
        else:
            route.abort()

    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        try:
            page.route(f"{base}/api/results/{RUN_ID}", then_offline)
            page.goto(f"{base}/results/{RUN_ID}")
            expect(in_step(page, "#run-notice")).to_have_text(waiting["waiting_text"])
            expect(in_step(page, "#run-notice")).to_contain_text("連不上", timeout=15_000)
            deadline = time.monotonic() + 15
            while len(asked) < 3:
                assert time.monotonic() < deadline, asked
                page.wait_for_timeout(100)
            assert page.locator("#rejection").is_hidden() and page.locator("#content").is_hidden()
            assert waiting["waiting_text"] not in in_step(page, "#run-notice").inner_text()
        finally:
            page.close()


def test_result_page_shows_fingerprint_rerun_only_when_different(
        tmp_path: Path, browser: Browser, result: SchemeResult,
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aosr.gui.app.calculation_fingerprint", lambda **kwargs:
                        result.program_fingerprint)
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        with _open(browser, f"{base}/results/{RUN_ID}") as watched:
            page = watched.page
            page.locator("#content").wait_for(state="visible")
            status = page.locator("#fingerprint-status")
            assert status.inner_text() == "物理與評分設定都跟現在相同"
            assert "notice" not in (status.get_attribute("class") or "")
            assert page.locator("#fingerprint-rerun").is_hidden()
        changed = result.model_copy(update={"physics_identity": "phys-v1:" + "1" * 64})
        save_result(changed, tmp_path / "results" / (RUN_ID + ".json"))
        with _open(browser, f"{base}/results/{RUN_ID}") as watched:
            page = watched.page
            page.locator("#fingerprint-rerun").wait_for(state="visible")
            # 按鈕字跟舊格式頁那一顆同一句白話（不寫「引擎」）。
            assert page.locator("#fingerprint-rerun").inner_text() == "用現在的程式計算完整數據"
            # 不一樣時那一行本身就是提醒（紅字），講白話；指紋的碼只在技術細節裡。
            status = page.locator("#fingerprint-status")
            assert status.inner_text() == (
                "物理計算的程式或設定改過：畫面上是舊的物理結果配現在的評分，要再計算完整數據（約 6 分鐘）才能跟現在算的結果比較")
            assert "notice" in (status.get_attribute("class") or "")
            # 舊頁首含兩則提醒；#1350 提醒搬到中間最上面，範圍照舊連提醒一起看。
            assert "1" * 12 not in "\n".join(page.locator("#page-head, #server-notice, #run-notice").all_inner_texts())
            requested = _check_rerun_starts_once(page, "#fingerprint-rerun", "#fingerprint-rerun-state")
            assert requested == [f"{base}/api/results/{RUN_ID}/rerun"]
            _assert_quiet(watched)


def test_updated_server_notice_on_home_and_no_rerun_on_results_or_compare(
        tmp_path: Path, browser: Browser, result: SchemeResult,
        monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"current": result.program_fingerprint}
    monkeypatch.setattr("aosr.gui.app.calculation_fingerprint", lambda **kwargs: state["current"])
    _save(tmp_path, result)
    other_id = "b" * 32
    other = result.model_copy(update={"scheme": result.scheme.model_copy(
        update={"scheme_id": "wall-2"})})
    save_result(other, (tmp_path / "results" / other_id).with_suffix(".json"))
    notice = "程式已更新，網頁伺服器要重開才看得了結果（請助理重開）"
    with _serve(tmp_path) as base:
        with _open(browser, base) as watched:
            open_example_scheme(watched.page, base, tmp_path)
            open_results(watched.page)
            watched.page.locator("#results-list tr").first.wait_for(state="visible")
            assert watched.page.locator("#server-notice").is_hidden()
        state["current"] = "calc-v1:" + "1" * 64
        with _open(browser, base) as watched:
            watched.page.locator("#server-notice").wait_for(state="visible")
            assert watched.page.locator("#server-notice").inner_text() == notice
        with _open(browser, f"{base}/results/{RUN_ID}") as watched:
            page = watched.page
            page.locator("#rejection").wait_for(state="visible")
            assert page.locator("#rejection-title").inner_text() == "網頁伺服器要重開"
            assert page.locator("#server-notice").inner_text() == notice
            assert page.locator("#reject-reason").inner_text() == ""
            assert page.locator("#rerun").is_hidden()
            assert page.locator("#fingerprint-rerun").is_hidden()
        with _open(browser, f"{base}/compare/{RUN_ID}/{other_id}") as watched:
            page = watched.page
            page.locator("#rejection").wait_for(state="visible")
            assert page.locator("#rejection-title").inner_text() == "網頁伺服器要重開"
            assert page.locator("#server-notice").inner_text() == notice
            assert page.locator("#reject-reason").inner_text() == ""
            assert not page.locator("#rerun-holder button").all()


def _with_flutter_alerts(monkeypatch: pytest.MonkeyPatch) -> None:
    """考卷資料沒有牆間顫動：用伺服器自己的合併函式做兩對牆的顫動，塞進真的結果頁資料（逐筆的峰谷照舊）。"""
    from aosr.gui.result_view import ResultView, _flutter_groups, build_result_view
    from aosr.scoring.contract import QualityCategory
    from aosr.scoring.review_alert import FlutterReviewAlert

    groups = _flutter_groups(tuple(FlutterReviewAlert(
        category=QualityCategory.REFLECTIONS_AND_ECHO, walls=walls, nominal_center_hz=nominal,
        center_frequency_hz=nominal * 0.992, lower_hz=nominal * 0.89, upper_hz=nominal * 1.12,
        decay_duration_s=0.1072, room_t20_s=0.0687, decay_db=60.0, note="警戒")
        for walls in (("floor", "ceiling"), ("x0", "xL")) for nominal in (400, 500)))

    def build(result: SchemeResult, *, quality_targets_path: Path) -> ResultView:
        return build_result_view(result, quality_targets_path=quality_targets_path).model_copy(
            update={"flutter_groups": groups})

    monkeypatch.setattr("aosr.gui.app.build_result_view", build)


def test_results_page_draws_lines_for_every_speaker(tmp_path: Path, browser: Browser,
                                                     result: SchemeResult,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    _save(tmp_path, result)
    _with_flutter_alerts(monkeypatch)
    with _serve(tmp_path) as base, _open(browser, f"{base}/results/{RUN_ID}") as watched:
        page = watched.page
        _wait_for_lines(page)
        speakers = in_step(page, "#speaker-buttons button")
        assert speakers.all_inner_texts() == ["L", "R"]
        data = page.request.get(f"{base}/api/results/{RUN_ID}").json()
        for hidden, active in ((0, "right"), (1, "left")):
            speakers.nth(hidden).click()
            _wait_for_lines(page)
            # 關掉另一顆後，圖例只留開著的聲道，仍用伺服器的喇叭和位置顯示名。
            name = data["speaker_names"][active]
            labels = _legend_labels(page)
            assert labels and all(label.startswith(f"{name} → ") for label in labels), (name, labels)
            speakers.nth(hidden).click()
        _open_raw_folds(page)
        for section in ("#categories", "#alerts", "#reverb", "#reflections", "#summary"):
            assert page.locator(section).inner_text().strip(), section
        # 警戒標題照印伺服器拼好的字串，網頁不自己拼：先逐筆的峰谷與聆聽區，再按牆對合併的顫動。
        # 兩種都要有（考卷的峰谷是真的、顫動是塞的），順序與「顫動那幾塊才有 flutter 樣式」才量得出來。
        seats, flutter = data["alerts"], data["flutter_groups"]
        assert seats and flutter
        assert page.locator("#alerts h3").all_inner_texts() == [
            item["heading_text"] for item in [*seats, *flutter]]
        assert page.locator("#alerts article.flutter h3").all_inner_texts() == [
            item["heading_text"] for item in flutter]
        page.evaluate("() => { view.reflections[0].reason_codes = []; drawReflections(); }")
        assert "原因：無" in page.locator("#reflections p").first.inner_text()
        assert page.locator("#loading").is_hidden()
        assert page.locator("#rejection").is_hidden(), page.locator("#reject-reason").inner_text()
        _assert_text_is_formatted(page)
        _assert_quiet(watched)


def test_choosing_a_pair_shows_that_pair_and_fills_its_detail(tmp_path: Path, browser: Browser,
                                                             result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, f"{base}/results/{RUN_ID}") as watched:
        page = watched.page
        _wait_for_lines(page)
        data = page.request.get(f"{base}/api/results/{RUN_ID}").json()
        role = data["frequency_responses"][0]["role"]
        names = data["point_names"]
        # 主位對周圍點做成按鈕（按鈕字是伺服器給的顯示名）；周圍點彼此在下拉選單，另一張考卷考。
        choices = [item for item in data["listening_area"]["pair_choices"]
                   if item["role"] == role and item["group"] == "primary_to_surrounding"]
        assert choices, "沒有可點的位置對"
        # 還沒選之前明細是空的，點了才填——證明是點選觸發的，不是一打開就在。
        assert not page.locator("#pair-detail td").all_inner_texts()
        for choice in choices:
            # 每一對點之前先清空明細，上一對留下的表才不會讓「這一次沒反應」看起來也有字。
            page.locator("#pair-detail").evaluate("(element) => element.replaceChildren()")
            chosen = page.get_by_role("button", name=choice["button_text"], exact=True)
            chosen.click()
            page.locator("#pair-detail td").first.wait_for()
            # 按鈕只寫周圍點那一端；明細標題寫整對的名字。
            assert page.locator("#pair-detail h3").inner_text() == choice["text"]
            _wait_for_lines(page)
            shown = {match for label in _legend_labels(page) for match in LEGEND_RECEIVER.findall(label)}
            assert shown == {names[choice["reference_id"]], names[choice["receiver_id"]]}, choice
            assert chosen.get_attribute("aria-pressed") == "true"
            cells = page.locator("#pair-detail td").all_inner_texts()
            assert all(cell.strip() for cell in cells), choice
            _assert_text_is_formatted(page)
        # 「全部位置」回到這支喇叭的全部曲線，明細清掉。
        page.get_by_role("button", name="全部位置", exact=True).click()
        _wait_for_lines(page)
        shown = {match for label in _legend_labels(page) for match in LEGEND_RECEIVER.findall(label)}
        assert shown == {names[item["receiver_id"]] for item in data["frequency_responses"]
                         if item["role"] == role and item["receiver_role"] in {"primary", "surrounding"}}
        assert not page.locator("#pair-detail td").all_inner_texts()
        assert page.locator("#rejection").is_hidden(), page.locator("#reject-reason").inner_text()
        _assert_quiet(watched)


def test_rejected_result_shows_reason_and_rerun_button(tmp_path: Path, browser: Browser,
                                                        result: SchemeResult,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    _save(tmp_path, result)

    def reject(*args: object, **kwargs: object) -> SchemeResult:
        raise ValueError("評估器版本對不上")

    # 伺服器跟考卷同一個行程（另一條執行緒），所以換掉讀回函式就是換掉伺服器看到的那一支。
    monkeypatch.setattr("aosr.gui.app.load_result", reject)
    with _serve(tmp_path) as base, _open(browser, f"{base}/results/{RUN_ID}") as watched:
        page = watched.page
        assert page.locator("#loading").is_hidden()
        page.locator("#rejection").wait_for()
        assert "評估器版本對不上" in page.locator("#reject-reason").inner_text()
        assert page.locator("#rerun").is_visible()
        assert page.locator("#content").is_hidden()
        _assert_text_is_formatted(page)
        # 409 回應本身瀏覽器會記一筆「載入失敗」，那是預期的；JS 自己不准拋錯。
        assert all("409" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []
