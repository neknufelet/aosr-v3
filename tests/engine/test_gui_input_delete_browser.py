"""刪掉方案（頂條「刪掉這一間」、結果抽屜那一列的「刪掉」）跟自動存檔、清單重讀、第二次按刪除的先後（#1468 輸入頁那一包）。"""
from __future__ import annotations

import json
import os
from pathlib import Path

from playwright.sync_api import Browser, Dialog, Page, Route

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import fill_new_scheme, open_results, result_row, set_room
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


def _press_delete(page: Page) -> None:
    """頂條選單「刪掉這一間」（_input_page_steps.archive_scheme 那一下，不先打開別份）。"""
    if page.locator("#scheme-menu").is_hidden():
        page.locator("#scheme-menu-button").click()
    page.locator("#delete-scheme").click()


def test_second_delete_press_cannot_restart_autosave_of_the_first(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1456 第 5 條：算過的那一份改了、按「刪掉這一間」，確認框還沒出來（先問幾筆結果那一下扣著）又按一次。
    第二下不准在第一下還沒答完時放開停存：之後自動存檔那一秒走過好幾次，也不准把要丟掉的改動存成新的一份（room-done-2）。
    考卷用假時鐘停住那一秒的計時器，按完兩下才快轉。"""
    room = _renamed(result, ROOM)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, "d" * 32)
    copy = tmp_path / "schemes" / f"{ROOM}-2.json"
    with _serve(tmp_path) as base, _open(browser, base, fake_clock=True) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{ROOM}' && finishedNames.has('{ROOM}') && {READY}")
        page.clock.pause_at(int(page.evaluate("Date.now()")) + 50)
        set_room(page, "Lx", str(result.scheme.scene.room_m.Lx + 0.2))
        assert page.evaluate("autosaveWanted(false)")
        held: list[Route] = []
        page.route("**/archive-preview", lambda route: held.append(route) if not held else route.continue_())
        answers = ["dismiss"]
        asked: list[str] = []

        def answer(dialog: Dialog) -> None:
            asked.append(dialog.message)
            dialog.accept() if answers[-1] == "accept" else dialog.dismiss()

        page.on("dialog", answer)
        _press_delete(page)
        _wait_held(page, held)
        _press_delete(page)
        # 第二下有兩種結局：被擋下（訊息列寫沒有刪掉），或問了確認、這裡按取消。等它走完一種才快轉計時器。
        for _ in range(200):
            if asked or "沒有刪掉" in (page.locator("#messages").text_content() or ""):
                break
            page.wait_for_timeout(50)
        # 第二下那一次確認框按了取消之後，頁面接著跑完那一下（return、finally）：跟頁面往返一次再快轉（之前用 networkidle，
        # 首次載入之後它馬上就回，等於沒等）。時鐘停著，往返不能等計時器，只讀一個值。
        page.evaluate("() => deleting !== undefined")
        page.clock.run_for(3000)
        # 自動存檔那幾秒的計時器在快轉裡跑完了。起了存檔的話 autosaving 在那一下就同步記上那一次（runAutosave 第一個等待點之前），
        # 存檔請求可能還在路上：等那一次做完再看磁碟（之前只看一眼，請求晚到就假綠）。沒起就是 null，確定沒送存檔，不用等。
        page.evaluate("() => autosaving && autosaving.then(() => null, () => null)")
        assert not copy.exists(), "第二下放開了停存，要丟掉的改動被存成新的一份"
        answers.append("accept")
        with page.expect_response(lambda reply: reply.url.endswith("/archive") and reply.request.method == "POST"):
            held[0].continue_()
        page.clock.resume()
        page.wait_for_function(f"!deleting && {READY}")
        assert not copy.exists() and not (tmp_path / "schemes" / f"{ROOM}.json").exists()
        _assert_quiet(watched)


def test_autosave_resumes_once_the_next_scheme_is_open(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1456 第 4 條：刪掉開著的那一份、改開剩下的那一份之後，表單已經解鎖；刪完之後重讀結果清單那一下扣著不回，
    新開的那一份照樣要自動存得進去（停存只管到刪掉、換好表單為止，不等清單重讀）。"""
    other = "room-other"
    for index, name in enumerate((other, ROOM)):
        saved = _saved(tmp_path, _renamed(result, name))
        os.utime(saved, (1_700_000_000 + index, 1_700_000_000 + index))
    held: list[Route] = []
    holding = [True]
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{ROOM}' && {READY}")
        page.route("**/api/results", lambda route: held.append(route) if holding[0] else route.continue_())
        page.on("dialog", lambda dialog: dialog.accept())
        _press_delete(page)
        page.wait_for_function(f"openedId === '{other}' && {READY}")
        _wait_held(page, held)
        width = result.scheme.scene.room_m.Lx + 0.2
        set_room(page, "Lx", str(width))
        page.evaluate("() => { window.flushAutosave(); }")
        saved = tmp_path / "schemes" / f"{other}.json"
        for _ in range(200):
            if _width(saved) == width:
                break
            page.wait_for_timeout(50)
        stored = _width(saved)
        holding[0] = False
        for route in held:
            route.continue_()
        page.wait_for_function(f"!autosaving && !deleting && {READY}")
        assert stored == width
        _assert_quiet(watched)


def test_deleting_the_last_scheme_drops_its_zone_page_edits(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1456 第 8 條：唯一的一份在「這間房貼什麼」關掉左右對稱，自動存檔還沒存就刪掉它，回到空畫面。
    刪掉的那一份沒存的改動跟著丟：從空畫面開範本不准再跳「改的還沒存好」攔住（按取消就開不了新的）。
    考卷用假時鐘停住自動存檔那一秒，刪完才放開。"""
    _saved(tmp_path, _renamed(result, ROOM))
    fresh = "room-fresh"
    with _serve(tmp_path) as base, _open(browser, base, fake_clock=True) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{ROOM}' && {READY}")
        page.clock.pause_at(int(page.evaluate("Date.now()")) + 50)
        page.evaluate("window.zoneSymmetry.set(false)")
        assert page.evaluate("zonePageHasEdits()")
        page.on("dialog", lambda dialog: dialog.accept())
        _press_delete(page)
        page.wait_for_function(f"document.body.dataset.inputStart === 'empty' && !deleting && {READY}")
        page.clock.resume()
        assert not (tmp_path / "schemes" / f"{ROOM}.json").exists()
        assert not page.evaluate("formHasEdits()")
        fill_new_scheme(page, fresh)
        page.locator("#new-scheme-go").click()
        page.wait_for_function("name => openedId === name || document.getElementById('leave-edits').open", arg=fresh)
        assert not page.locator("#leave-edits").is_visible()
        page.wait_for_function(f"openedId === '{fresh}' && {READY}")
        _assert_quiet(watched)


def test_a_step_link_after_deleting_the_last_scheme_does_not_carry_its_name(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """逐塊審主線第五步 5a agy N7：開著唯一的一份，頂列「02」被按過一次但沒離頁（按著 Ctrl 點、或離頁確認按了取消：連結已經
    改寫成帶 ?scheme=那一份），接著刪掉它、回到空畫面，再按「02」——不准帶著已經刪掉的那一份的名字走。
    修前帶著走：取不到名字時不清掉上一次改寫進連結的那一格，而且輸入頁刪光之後仍記著刪掉那一份的代號。"""
    _saved(tmp_path, _renamed(result, ROOM))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{ROOM}' && {READY}")
        link = page.locator(".app-steps a", has_text="喇叭和座位")
        rewritten = link.evaluate("""link => { link.addEventListener('click', event => event.preventDefault(), {once: true});
            link.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true, ctrlKey: true}));
            return link.getAttribute('href'); }""")
        assert rewritten == f"/search-start?scheme={ROOM}"  # 前提：按過一次、連結已改寫，頁面沒離開
        page.on("dialog", lambda dialog: dialog.accept())
        _press_delete(page)
        page.wait_for_function(f"document.body.dataset.inputStart === 'empty' && !deleting && {READY}")
        assert not (tmp_path / "schemes" / f"{ROOM}.json").exists()
        with page.expect_navigation():
            link.evaluate("link => link.click()")
        assert "scheme=" not in page.url, page.url
