"""刪掉方案（頂條「刪掉這一間」、結果抽屜那一列的「刪掉」）跟自動存檔、清單重讀、第二次按刪除的先後（#1468 輸入頁那一包）。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Dialog, Page, Route

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import open_results, result_row, set_room
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_archive_browser import _renamed
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result

ROOM = "room-done"
READY = "!inputBusy && !document.querySelector('main').inert"


def _wait_held(page: Page, held: list[Route]) -> None:
    for _ in range(200):
        if held:
            return
        page.wait_for_timeout(50)
    raise AssertionError("等的那一個請求一直沒出來")


def _width(path: Path) -> float:
    return float(json.loads(path.read_text(encoding="utf-8"))["scene"]["room_m"]["Lx"])


def test_drawer_delete_keeps_its_own_row_while_autosave_renames(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1456 第 2 條：算過的那一份改了、背景正把改動存成新的一份（room-done-2）時，從結果抽屜按那一列的「刪掉」。
    抽屜那一列是 room-done 的結果：確認框問的、收進封存區的都是 room-done，剛存好的 room-done-2 留著、照樣開著。"""
    room = _renamed(result, ROOM)
    _saved(tmp_path, room)
    run_id = "d" * 32
    _bundle(tmp_path, room, run_id)
    copy = f"{ROOM}-2"
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{ROOM}' && finishedNames.has('{ROOM}') && {READY}")
        held: list[Route] = []
        page.route(f"**/api/schemes/{copy}", lambda route: held.append(route) if route.request.method == "PUT" else route.continue_())
        width = result.scheme.scene.room_m.Lx + 0.2
        set_room(page, "Lx", str(width))
        _wait_held(page, held)
        asked: list[str] = []

        def answer(dialog: Dialog) -> None:
            asked.append(dialog.message)
            dialog.accept()

        page.on("dialog", answer)
        result_row(page, run_id).get_by_role("button", name="刪掉").click()
        page.wait_for_function("deleting")
        with page.expect_response(lambda reply: reply.url.endswith("/archive") and reply.request.method == "POST"):
            held[0].continue_()
        page.wait_for_function(f"!deleting && {READY}")
        assert len(asked) == 1 and f"「{ROOM}」" in asked[0], asked
        assert page.evaluate("openedId") == copy
        assert not (tmp_path / "schemes" / f"{ROOM}.json").exists()
        assert _width(tmp_path / "schemes" / f"{copy}.json") == width
        open_results(page)
        _assert_quiet(watched)
