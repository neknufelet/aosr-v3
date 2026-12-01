"""Astra 補審 #1456（方案選單收進房間名字，12-01）找到會丟改動、刪錯份的那幾條，真瀏覽器考：刪 A 的預覽還在等時換開 B、
抽屜那一列刪到背景另存出來的 A-2、複製時做法沒存成就放人走、刪好之後清單慢回時停存沒解除、連按兩次刪除、
複製之後按復原帶回原來那一份清掉的區。每一條都先在修之前跑紅過（見各題說明）。
房間、喇叭都是考卷自己編的 109 號房（_surface_zone_cases），不是任何真資料；伺服器是考卷自己起的。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Dialog, Page, Request, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import autosave, open_results, reveal, scheme_open_button
from tests.engine._input_step import in_step
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _open, _serve, browser as browser, result as result
from tests.engine.test_gui_input_clear_undo_browser import _cut_and_clear
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_modes_browser import _write_room109_design

A, B = "room109", "room110"


def _left_x(tmp_path: Path, name: str) -> float:
    saved = cast(dict[str, object], json.loads((tmp_path / "schemes" / f"{name}.json").read_text(encoding="utf-8")))
    return float(cast(dict[str, dict[str, float]], saved["speakers"])["left"]["x"])


def _commit(page: Page, selector: str, value: str) -> None:
    field = reveal(page, selector)
    field.fill(value)
    field.press("Tab")


def _menu(page: Page, item: str) -> None:
    if page.locator("#scheme-menu").is_hidden():
        page.locator("#scheme-menu-button").click()
    page.locator(item).click()


def _wait_held(page: Page, held: list[Route], count: int = 1) -> None:
    for _ in range(400):
        if len(held) >= count:
            return
        page.wait_for_timeout(25)
    raise AssertionError(f"該攔到 {count} 支請求，只攔到 {len(held)} 支")


def _two_rooms(tmp_path: Path) -> None:
    _write_room109_design(tmp_path, {"zones": {}})
    _write(tmp_path, room109_document(B))


def test_opening_another_room_while_deleting_keeps_its_edits(tmp_path: Path, browser: Browser) -> None:
    """第 1 條：刪開著的 A，預覽還在路上時換開 B、改了 B；確認刪 A 之後，修前把 B 當成要刪的那一份——改動標記清掉、
    重新打開別份，B 的改動丟了。現在拿到鎖才看開著的是哪一份：刪 A 不動 B，B 改的照存。"""
    _two_rooms(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.on("dialog", lambda dialog: dialog.accept())
        _open_scheme(page, A)
        held: list[Route] = []
        page.route(f"**/api/schemes/{A}/archive-preview", lambda route: held.append(route))
        _menu(page, "#delete-scheme")
        _wait_held(page, held)
        scheme_open_button(page, B).click()
        page.wait_for_function(f"openedId === '{B}' && !inputBusy")
        moved = round(_left_x(tmp_path, B) + 0.1, 3)
        _commit(page, "#speaker-left-x", str(moved))
        with page.expect_response(f"**/api/schemes/{A}/archive") as archived:
            held[0].continue_()
        assert archived.value.ok
        page.unroute(f"**/api/schemes/{A}/archive-preview")
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        assert page.evaluate("openedId") == B
        expect(reveal(page, "#speaker-left-x")).to_have_value(str(moved))
        autosave(page)
        assert _left_x(tmp_path, B) == moved
        assert not (tmp_path / "schemes" / f"{A}.json").exists()


def test_the_list_row_deletes_the_room_it_names(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第 2 條：A 算過了，改了 A 之後自動存檔把改動另存成 A-2（存檔還在路上）；這時按結果抽屜 A 那一列的「刪掉」，
    修前問的、刪的都是 A-2，A 還留著。現在那一列刪的就是 A。"""
    name = result.scheme.scheme_id
    _saved(tmp_path, result)
    _bundle(tmp_path, result, "c" * 32)
    asked: list[str] = []

    def answer(dialog: Dialog) -> None:
        asked.append(dialog.message)
        dialog.accept()

    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.on("dialog", answer)
        _open_scheme(page, name)
        copy = page.evaluate("nextFreeName(openedId)")  # 自動存檔另存的名字（wall-1 → wall-2）
        held: list[Route] = []
        page.route(f"**/api/schemes/{copy}", lambda route: held.append(route) if route.request.method == "PUT"
                   else route.continue_())
        _commit(page, "#speaker-left-x", str(round(_left_x(tmp_path, name) + 0.1, 3)))
        _wait_held(page, held)
        open_results(page)
        page.locator('#results-list tr[data-run-id="' + "c" * 32 + '"]').get_by_role("button", name="刪掉").click()
        page.wait_for_timeout(300)
        held[0].continue_()
        page.wait_for_function("copy => openedId === copy", arg=copy)
        page.unroute(f"**/api/schemes/{copy}")
        for _ in range(200):
            if asked:
                break
            page.wait_for_timeout(25)
        assert asked and f"刪掉「{name}」" in asked[0], asked
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        expect(page.locator("#save-id")).to_have_value(copy)
        assert not (tmp_path / "schemes" / f"{name}.json").exists()
        assert (tmp_path / "schemes" / f"{copy}.json").exists()


def test_a_copy_whose_zone_settings_failed_still_counts_as_unsaved(tmp_path: Path, browser: Browser) -> None:
    """第 3 條：「複製這一間」方案存好、每一區的做法沒存成（伺服器出錯）；修前畫面只有一句警告、算成都存好了，
    換到別間就放行，副本少了做法。現在算還有沒存的：離開前再送一次做法，存得進去就不問、副本做法齊。"""
    _write_room109_design(tmp_path, {"zones": {}, "left_right_symmetry": "off"})
    _write(tmp_path, room109_document(B))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, A)
        page.route(f"**/api/designs/{A}-2", lambda route: route.fulfill(status=500, json={"error": "磁碟一時寫不進去"})
                   if route.request.method == "PUT" else route.continue_())
        _menu(page, "#copy-scheme")
        page.wait_for_function(f"openedId === '{A}-2' && !inputBusy")
        expect(page.locator("#open-note")).to_contain_text("每一區的做法沒存成")
        assert page.evaluate("formHasEdits()"), "做法沒存成的副本算成都存好了"
        page.unroute(f"**/api/designs/{A}-2")
        scheme_open_button(page, B).click()
        page.wait_for_function(f"openedId === '{B}'")
        expect(page.locator("#leave-edits")).to_be_hidden()
        copied = json.loads((tmp_path / "designs" / f"{A}-2.json").read_text(encoding="utf-8"))
        assert copied["left_right_symmetry"] == "off"


def test_saving_resumes_once_the_room_after_a_delete_is_open(tmp_path: Path, browser: Browser) -> None:
    """第 4 條：刪掉 A、換開 B 之後，結果清單那一支慢慢回（攔著）；修前「停存」要等清單回來才解除，
    這段時間 B 改的連離開前那一次都不存。現在刪好、換開好就恢復。"""
    _two_rooms(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.on("dialog", lambda dialog: dialog.accept())
        _open_scheme(page, A)
        archived: list[Request] = []
        page.on("request", lambda request: archived.append(request) if request.url.endswith(f"/api/schemes/{A}/archive") else None)
        held: list[Route] = []
        page.route("**/api/results", lambda route: held.append(route) if archived else route.continue_())
        _menu(page, "#delete-scheme")
        page.wait_for_function(f"openedId === '{B}' && !inputBusy")
        _wait_held(page, held)
        moved = round(_left_x(tmp_path, B) + 0.1, 3)
        _commit(page, "#speaker-left-x", str(moved))
        page.evaluate("() => { flushAutosave(); }")  # 不等它做完：存好之後它會重讀結果清單，那一支還攔著
        for _ in range(120):
            if _left_x(tmp_path, B) == moved:
                break
            page.wait_for_timeout(50)
        saved = _left_x(tmp_path, B)
        for route in held:  # 先放掉扣著的再 unroute
            route.continue_()
        page.unroute("**/api/results")
        assert saved == moved, "刪好換開之後停存沒解除，B 改的沒存"


def test_pressing_delete_twice_keeps_saving_stopped_until_the_one_delete_ends(tmp_path: Path, browser: Browser) -> None:
    """第 5 條：刪 A 的預覽還沒回時再按一次「刪掉這一間」，第二次的確認先出來、按取消；修前第二次收尾把第一次還要的
    「停存」拿掉，要丟的改動被自動存檔存了進去。現在同一時間只准一個刪除在等：第二下不算，改動不存。"""
    _two_rooms(tmp_path)
    answers: list[str] = []

    def answer(dialog: Dialog) -> None:
        if answers.pop(0) == "dismiss":
            dialog.dismiss()
        else:
            dialog.accept()

    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.on("dialog", answer)
        _open_scheme(page, A)
        before = (tmp_path / "schemes" / f"{A}.json").read_bytes()
        held: list[Route] = []
        page.route(f"**/api/schemes/{A}/archive-preview", lambda route: held.append(route))
        puts: list[str] = []
        page.on("request", lambda request: puts.append(request.url) if request.method == "PUT" else None)
        _menu(page, "#delete-scheme")
        _wait_held(page, held)
        _commit(page, "#speaker-left-x", str(round(_left_x(tmp_path, A) + 0.1, 3)))
        _menu(page, "#delete-scheme")
        page.wait_for_timeout(500)
        if len(held) == 2:  # 修前第二下也去問預覽：先放第二支（確認出來按取消），等自動存檔那一秒
            answers.extend(["dismiss", "accept"])
            held[1].continue_()
            page.wait_for_timeout(1500)
        else:
            answers.append("accept")
        held[0].continue_()
        page.wait_for_function(f"openedId === '{B}' && !inputBusy")
        page.unroute(f"**/api/schemes/{A}/archive-preview")
        assert puts == [], f"要刪的改動被存了：{puts}"
        assert len(held) == 1, "第二下又問了一次預覽"
        archived = sorted((tmp_path / "archive").rglob(f"schemes/{A}.json"))
        assert archived and json.loads(archived[0].read_bytes()) == json.loads(before)


def test_undo_after_a_copy_does_not_bring_back_the_cleared_cut(tmp_path: Path, browser: Browser) -> None:
    """第 6 條：在 A 清掉一面牆的切法，再「複製這一間」（選單那條路：自動存檔那一支 storeSchemeAs(名字, true)）；
    修前副本上還有「復原」，按下去把 A 清掉的區帶進副本。現在複製好就收掉復原。"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, A)
        _cut_and_clear(page)
        _menu(page, "#copy-scheme")
        page.wait_for_function(f"openedId === '{A}-2' && !inputBusy")
        expect(in_step(page, "#elevation-undo-clear")).to_have_count(0)
        expect(in_step(page, "#elevation-clear")).to_have_count(1)


def test_a_long_name_saved_as_a_shortened_copy_deletes_the_copy(tmp_path: Path, browser: Browser,
                                                                result: SchemeResult) -> None:
    """Astra 再審 #1456 第 1 條：200 字的 A 算過了，改了之後自動存檔另存成截短的 A-2（存檔還在路上）；這時按頂條「刪掉這一間」，
    修前靠「去掉尾碼」認同一家，截短的認不出來，問的、刪的都是算過的原件 A，副本留著。現在跟著自動存檔換的那一次走，刪的是副本。"""
    name = "a" * 200
    renamed = result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": name})})
    _saved(tmp_path, renamed)
    _bundle(tmp_path, renamed, "c" * 32)
    asked: list[str] = []

    def answer(dialog: Dialog) -> None:
        asked.append(dialog.message)
        dialog.accept()

    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.on("dialog", answer)
        _open_scheme(page, name)
        copy = cast(str, page.evaluate("nextFreeName(openedId)"))
        assert len(copy) == 200 and copy.endswith("-2")
        held: list[Route] = []
        page.route(f"**/api/schemes/{copy}", lambda route: held.append(route) if route.request.method == "PUT"
                   else route.continue_())
        _commit(page, "#speaker-left-x", str(round(_left_x(tmp_path, name) + 0.1, 3)))
        _wait_held(page, held)
        _menu(page, "#delete-scheme")
        page.wait_for_timeout(300)
        held[0].continue_()
        page.wait_for_function("copy => openedId === copy", arg=copy)
        page.unroute(f"**/api/schemes/{copy}")
        for _ in range(200):
            if asked:
                break
            page.wait_for_timeout(25)
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
        assert asked and f"刪掉「{copy}」" in asked[0], asked
        assert (tmp_path / "schemes" / f"{name}.json").exists(), "刪到算過的原件"
        assert not (tmp_path / "schemes" / f"{copy}.json").exists()
