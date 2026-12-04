"""頂條選單「複製這一間」（app.js 的 copyScheme）：每一區做法沒存成、清掉切法的復原（#1468 輸入頁那一包）。
考卷從選單點進去，不直接叫頁面程式存新名字那一支（審查 #1456 第 6 條：舊考卷叫的參數跟選單不一樣，繞過了壞掉的入口）。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import close_results
from tests.engine._input_step import in_step
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_archive import _saved
from tests.engine.test_gui_archive_browser import _renamed
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result
from tests.engine.test_gui_input_clear_undo_browser import _cut_and_clear
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write

ROOM = "room-copied"
READY = "!inputBusy && !document.querySelector('main').inert"


# 複製那一次（storeSchemeAs）方案存好、每一區的做法沒存成：#1468 起做法跟方案一起送、伺服器一邊拒收兩邊都不寫，
# 這個樣子只剩「做法讀不到、這次不送」那一種。只讓複製那一次讀不到：它一回來就放開（同一個回合裡、自動存檔插不進來），
# 之後自動存檔照常帶著做法補存。
_DESIGN_FAILS_ONCE = """() => {
    const real = storeSchemeAs;
    zoneDesignBroken = true;
    storeSchemeAs = async (...args) => { try { return await real(...args); } finally { zoneDesignBroken = false; storeSchemeAs = real; } };
}"""


def _press_copy(page: Page) -> None:
    close_results(page)
    if page.locator("#scheme-menu").is_hidden():
        page.locator("#scheme-menu-button").click()
    page.locator("#copy-scheme").click()


def test_copy_whose_zone_design_failed_stays_unsaved_and_retries(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1456 第 3 條：複製這一間時方案存好、每一區的做法沒存成（那一次做法讀不到、沒送）。副本缺做法，不准當成都存好了：
    表單標成還沒存，自動存檔下一次照樣把做法補存上去（之前換房直接放行，副本永遠缺做法）。"""
    _saved(tmp_path, _renamed(result, ROOM))
    designs = tmp_path / "designs"
    designs.mkdir()
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM,
              "zones": {"floor": {"whole_wall": {"mode": "search", "allowed": ["none", "glass_wool_48k"]}}}}
    (designs / f"{ROOM}.json").write_text(json.dumps(design), encoding="utf-8")
    copy = f"{ROOM}-2"
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{ROOM}' && {READY}")
        page.evaluate(_DESIGN_FAILS_ONCE)
        _press_copy(page)
        expect(page.locator("#open-note")).to_contain_text(f"已複製成「{copy}」，但每一區的做法沒存成")
        assert page.evaluate("openedId") == copy
        assert page.evaluate("formHasEdits()")
        stored = designs / f"{copy}.json"
        for _ in range(200):
            if stored.exists():
                break
            page.wait_for_timeout(50)
        assert stored.exists()
        assert json.loads(stored.read_text(encoding="utf-8"))["zones"] == design["zones"]
        page.wait_for_function(f"!formHasEdits() && !autosaving && {READY}")
        watched.console_errors[:] = [text for text in watched.console_errors if "500" not in text]
        _assert_quiet(watched)


def test_copy_from_the_menu_takes_the_clear_undo_away(tmp_path: Path, browser: Browser) -> None:
    """審查 #1456 第 6 條：清掉一面的切法、復原還在時從選單按「複製這一間」。副本上不准有復原：
    按下去會把原來那一份清掉前的區放進副本（原來那一份照樣是清掉的）。"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _cut_and_clear(page)
        _press_copy(page)
        page.wait_for_function(f"openedId === 'room109-2' && {READY}")
        expect(page.locator("#open-note")).to_have_text("已複製成「room109-2」，現在開著它")
        expect(in_step(page, "#elevation-undo-clear")).to_have_count(0)
        expect(in_step(page, "#elevation-clear")).to_have_count(1)
        _assert_quiet(watched)


def test_notes_about_the_failed_zone_design_go_away_once_autosave_stores_it(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1456 第 3 條複查：複製這一間時每一區的做法沒存成（那一次做法讀不到、沒送），「打開」旁邊那一行與訊息列都寫「每一區的做法沒存成」。
    自動存檔在背景把做法補存好之後，這兩處不准還說沒存成。"""
    _saved(tmp_path, _renamed(result, ROOM))
    designs = tmp_path / "designs"
    designs.mkdir()
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM,
              "zones": {"floor": {"whole_wall": {"mode": "search", "allowed": ["none", "glass_wool_48k"]}}}}
    (designs / f"{ROOM}.json").write_text(json.dumps(design), encoding="utf-8")
    copy = f"{ROOM}-2"
    unsaved = "每一區的做法沒存成"
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{ROOM}' && {READY}")
        page.evaluate(_DESIGN_FAILS_ONCE)
        # 自動存檔帶著做法補存那一次（複製那一次沒帶 zone_design）。
        with page.expect_response(lambda reply: reply.url.endswith(f"/api/schemes/{copy}") and reply.request.method == "PUT"
                                  and reply.ok and "zone_design" in (reply.request.post_data_json or {})):
            _press_copy(page)
        page.wait_for_function(f"!formHasEdits() && !autosaving && {READY}")
        assert json.loads((designs / f"{copy}.json").read_text(encoding="utf-8"))["zones"] == design["zones"]
        expect(page.locator("#open-note")).not_to_contain_text(unsaved)
        expect(page.locator("#messages")).not_to_contain_text(unsaved)
        watched.console_errors[:] = [text for text in watched.console_errors if "500" not in text]
        _assert_quiet(watched)
