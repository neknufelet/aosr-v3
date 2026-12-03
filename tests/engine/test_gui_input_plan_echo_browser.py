"""同一個錯誤只顯示一次（審查 #1459 第 2 條）：平面圖檢查與預覽（/api/input-preview）回報同一條原因時，底列那一行
（check_state.js）已經寫了，訊息列不再顯示第二次——不管哪一個先回，也不管兩邊把幾條原因串起來用的是換行還是「；」。
方案用整面分區的寫法（地板是構造、其餘整面固定阻抗，_surface_zone_cases），牆面阻抗填負值時兩邊都會擋。"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Response, Route, expect

from tests.engine._input_page_steps import no_autosave, reveal
from tests.engine._surface_zone_cases import zone_document
from tests.engine.test_gui_browser import _open, _serve, browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write

ROOM = "room-zoned"
READY = "!inputBusy && !document.querySelector('main').inert"


def _wait(page: Page, done: Callable[[], bool], what: str) -> None:
    for _ in range(200):
        if done():
            return
        page.wait_for_timeout(50)
    raise AssertionError(f"等不到{what}")


def _of(replied: list[Response], kind: str) -> list[Response]:
    return [response for response in replied if response.url.endswith(f"/api/{kind}")]


def _handled(page: Page, kind: str, answers: list[Response]) -> None:
    """``kind`` 那一種請求回來之後頁面照做了（看畫面狀態，不是等網路靜下來）：平面圖 → 底列記成有問題；
    預覽 → 訊息列寫的是它回的那一句（api 丟錯的寫法：error，沒有就把每條問題用換行接起來）。"""
    if kind == "plan":
        page.wait_for_function("document.getElementById('check-state').dataset.kind === 'problem'")
        return
    words = []
    for answer in answers:
        data = cast(dict[str, object], answer.json())
        words.append(cast(str, data.get("error")) or "\n".join(
            cast(str, row["text"]) for row in cast(list[dict[str, object]], data["problems"])))
    page.wait_for_function("words => words.includes(document.getElementById('messages').textContent)", arg=words)


def _negative_first(page: Page, fields: tuple[str, ...], first: str, later: str) -> None:
    """``fields`` 每一格填負的阻抗、離開那一格；``first`` 那一種請求的回覆先到，``later`` 那一種扣到它回來才放。
    放之前等頁面照 ``first`` 的回覆做完；放之後等扣住的每一個都回來、頁面照做完，再跟頁面往返一次才讓考卷斷言
    （之前用 networkidle，首次載入之後它馬上就回，等於沒等）。"""
    held: list[Route] = []
    replied: list[Response] = []
    page.route(f"**/api/{later}", lambda route: held.append(route))
    page.on("response", lambda response: replied.append(response))  # Playwright 掛不上內建方法（list.append），包一層
    for field in fields:
        box = reveal(page, field)
        box.fill("-5")
        box.press("Tab")
    _wait(page, lambda: bool(held and _of(replied, first)), f"扣住的{later}與先回的{first}")
    _handled(page, first, _of(replied, first))
    for route in held:  # 先放行、再解除攔截（#1307，主線 tests/test_browser_release_before_unroute.py）
        route.continue_()
    page.unroute(f"**/api/{later}")
    _wait(page, lambda: len(_of(replied, later)) >= len(held), f"放行的{later}全部回來")
    # 只認最後送出那一個的回覆（送的是填完每一格的那一份）：前面那幾個是過期的，頁面不照它寫。
    last = held[-1].request.post_data
    _handled(page, later, [answer for answer in _of(replied, later) if answer.request.post_data == last])
    page.wait_for_function(f"{READY} && document.getElementById('check-state').dataset.kind === 'problem'")
    page.evaluate("() => new Promise(resolve => setTimeout(resolve))")


def test_one_reason_from_the_preview_first_is_shown_once(tmp_path: Path, browser: Browser) -> None:
    """一條原因、預覽先回：訊息列先寫了預覽那一句，平面圖晚到時要認出是同一句、照樣藏起來。"""
    _write(tmp_path, zone_document(mixed=True) | {"scheme_id": ROOM})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, ROOM)
        no_autosave(page)
        _negative_first(page, ("#wall-x0",), "input-preview", "plan")
        expect(page.locator("#check-plan")).to_be_visible()
        expect(page.locator("#messages")).to_be_hidden()
        assert watched.page_errors == []


def test_two_reasons_joined_differently_are_shown_once(tmp_path: Path, browser: Browser) -> None:
    """兩條原因、平面圖先回：平面圖那一句用換行串、預覽那一句用「；」串，字不一樣但講的是同兩條，預覽晚到也不准再顯示一次。"""
    _write(tmp_path, zone_document(mixed=True) | {"scheme_id": ROOM})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, ROOM)
        no_autosave(page)
        _negative_first(page, ("#wall-x0", "#wall-xL"), "plan", "input-preview")
        expect(page.locator("#check-plan")).to_contain_text("（共 2 條）")
        expect(page.locator("#messages")).to_be_hidden()
        assert watched.page_errors == []
