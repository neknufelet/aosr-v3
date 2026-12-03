"""逐塊審主線第二步「網頁骨架與存檔」的兩條高風險（Astra 2-01、agy A1＋Astra 2-07）真網頁重現。

一、游標還停在剛改好的數字格（沒離開、沒按 Enter）：自動存檔照設計先不存（房間尺寸打到一半不能存），但這時按重新整理
或關分頁，什麼都不問就走了，改好的數字丟掉。修後瀏覽器先問一句；按「留下」時那一次已經在存。
二、跟著主位走的家具（茶几）房間座標格：打 2.05 打到「2.0」時，預覽回來把格子改寫成「2」，再打 5 就成了 25 公尺；
清空一軸再改另一軸，換算直接放棄、存的還是舊位置（畫面上卻是新的數字）。

房間是「開一間新的」參考房（長 6、寬 4、高 3），按「聆聽姿勢」放沙發與茶几；主位 x 3.2、y 2，人面向 −x，茶几中心 x 2.05、y 2。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Dialog, Page, Route, expect

from tests.engine._input_page_steps import open_example_scheme, pick_furniture, reveal, wait_settled
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _assert_quiet, _assert_quiet_but_plan_refused, _open, _serve, browser as browser

NAME = "furnished"


def _listening_room(page: Page, url: str, tmp_path: Path) -> None:
    open_example_scheme(page, url, tmp_path, NAME, new_room=True)
    wait_settled(page)
    with page.expect_response(lambda response: response.url.endswith("/api/input-edit")) as edited:
        in_step(page, "#shortcut-listening").click()
    assert edited.value.ok
    wait_settled(page)
    page.wait_for_function("!formHasEdits() && !autosaving")  # 聆聽姿勢那一下已經自動存好


def _stored_table(tmp_path: Path) -> dict[str, object]:
    document = json.loads((tmp_path / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    return cast(dict[str, object], next(item for item in document["furniture"] if item["furniture_id"] == "table"))


def test_leaving_while_the_cursor_is_still_in_an_edited_box_asks_first(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "table")
        width = reveal(page, "#furniture-table-width_m")
        before = _stored_table(tmp_path)["width_m"]
        width.click()
        width.press("Control+A")
        width.type("1.4")  # 合法的新寬度，游標留在格子裡
        page.wait_for_timeout(2500)  # 自動存檔每秒看一次：游標還在就先不存（設計如此）
        assert _stored_table(tmp_path)["width_m"] == before
        dialogs: list[str] = []

        def stay(dialog: Dialog) -> None:
            dialogs.append(dialog.type)
            dialog.dismiss()
        page.on("dialog", stay)
        # 直接按 Chromium 關頁（同重新整理、關分頁）：Playwright 的 page.close 不跑離頁那一問。
        with page.expect_event("dialog", timeout=10_000):
            page.context.new_cdp_session(page).send("Page.close")
        assert dialogs == ["beforeunload"]
        # 按了「留下」：離頁那一問已經開了一次存檔，改好的寬度存進去了。
        page.wait_for_function("!autosaving && !formHasEdits()")
        assert _stored_table(tmp_path)["width_m"] == 1.4
        _assert_quiet(watched)


def test_typing_a_decimal_in_a_seat_furniture_box_is_not_rewritten_halfway(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "table")
        x = reveal(page, "#furniture-table-x")
        expect(x).to_have_value("2.05")
        x.click()
        x.press("Control+A")
        for key in "2.05":  # 一個字一個字打，每打一個等預覽回來（人打字比預覽慢時就是這樣）
            with page.expect_response(lambda response: response.url.endswith("/api/input-preview")):
                x.press(key)
            page.wait_for_timeout(200)
        expect(x).to_be_focused()
        x.press("Tab")
        wait_settled(page)
        expect(x).to_have_value("2.05")
        placement = cast(dict[str, float], page.evaluate(
            "() => scheme.furniture.find(item => item.furniture_id === 'table').placement"))
        assert abs(placement["forward_m"] - 1.15) < 1e-9
        _assert_quiet(watched)


def test_clearing_one_axis_does_not_keep_the_old_position_behind_a_new_number(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "table")
        stored = cast(dict[str, float], _stored_table(tmp_path)["placement"])
        reveal(page, "#furniture-table-x").fill("")
        y = reveal(page, "#furniture-table-y")
        y.fill("1.7")
        y.press("Tab")
        wait_settled(page)
        expect(y).to_have_value("1.7")
        # 畫面上是 y 1.7、x 空白：不准照舊位置（y 2）算過、存掉；等使用者把 x 填回來。
        page.wait_for_timeout(2500)
        assert cast(dict[str, float], _stored_table(tmp_path)["placement"]) == stored
        assert page.evaluate("formHasEdits()"), "照舊位置存掉了，畫面上的 y 1.7 沒有算數"
        expect(page.locator("#check-state")).to_contain_text("空著沒填")
        reveal(page, "#furniture-table-x").fill("2.05")
        reveal(page, "#furniture-table-x").press("Tab")
        wait_settled(page)
        page.wait_for_function("!autosaving && !formHasEdits()")
        placement = cast(dict[str, float], _stored_table(tmp_path)["placement"])
        assert abs(placement["forward_m"] - 1.15) < 1e-9 and abs(placement["left_m"] - 0.3) < 1e-9
        _assert_quiet_but_plan_refused(watched)  # x 空著那一次的平面圖檢查照「空著沒填」拒收


def test_retyping_one_box_from_empty_keeps_the_other_axis(tmp_path: Path, browser: Browser) -> None:
    """Fable 審修補第 1 條：在 x 那一格 Ctrl+A、退格、再打 2.3（中間有一下是空的）：還在那一格裡，不算清空——
    y 與沙發的格子不准被清掉，打完離開照新的 x 收下。"""
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "table")
        x = reveal(page, "#furniture-table-x")
        x.click()
        x.press("Control+A")
        with page.expect_response(lambda response: response.url.endswith("/api/input-preview")):
            x.press("Backspace")
        page.wait_for_timeout(200)
        for key in "2.3":
            with page.expect_response(lambda response: response.url.endswith("/api/input-preview")):
                x.press(key)
        x.press("Tab")
        wait_settled(page)
        expect(x).to_have_value("2.3")
        expect(page.locator("#furniture-table-y")).to_have_value("2")
        expect(page.locator("#furniture-sofa-x")).to_have_value("3.125")
        page.wait_for_function("!autosaving && !formHasEdits()")
        placement = cast(dict[str, float], _stored_table(tmp_path)["placement"])
        assert abs(placement["forward_m"] - 0.9) < 1e-9 and abs(placement["left_m"]) < 1e-9
        _assert_quiet(watched)


def test_reloading_while_an_edit_is_still_being_saved_asks_first(tmp_path: Path, browser: Browser) -> None:
    """Fable 審修補第 2 條：改定（離開那一格）之後、存檔還在路上就重新整理，也要先問；按「留下」那一次照樣存進去。"""
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _listening_room(page, url, tmp_path)
        pick_furniture(page, "table")
        held: list[Route] = []
        page.route(f"**/api/schemes/{NAME}", lambda route: held.append(route) if route.request.method == "PUT" else route.continue_())
        dialogs: list[str] = []

        def stay(dialog: Dialog) -> None:
            dialogs.append(dialog.type)
            dialog.dismiss()
        page.on("dialog", stay)
        width = reveal(page, "#furniture-table-width_m")
        width.fill("1.3")
        width.press("Tab")
        page.wait_for_function("Boolean(autosaving)")  # 存檔那一次卡在路上
        with page.expect_event("dialog", timeout=10_000):
            page.context.new_cdp_session(page).send("Page.close")
        assert dialogs == ["beforeunload"]
        for route in held:  # 先放行扣著的那一次、再拿掉攔截（#1307：反過來拿掉之後又扣到的永遠回不來）
            route.continue_()
        page.unroute(f"**/api/schemes/{NAME}")
        page.wait_for_function("!autosaving && !formHasEdits()")
        assert _stored_table(tmp_path)["width_m"] == 1.3
        _assert_quiet(watched)
