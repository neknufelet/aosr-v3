"""頂條選單「複製這一間」（app.js 的 copyScheme）：每一區做法沒存成、清掉切法的復原（#1468 輸入頁那一包）。
考卷從選單點進去，不直接叫頁面程式存新名字那一支（審查 #1456 第 6 條：舊考卷叫的參數跟選單不一樣，繞過了壞掉的入口）。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import close_results
from tests.engine.test_gui_archive import _saved
from tests.engine.test_gui_archive_browser import _renamed
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result

ROOM = "room-copied"
READY = "!inputBusy && !document.querySelector('main').inert"


def _press_copy(page: Page) -> None:
    close_results(page)
    if page.locator("#scheme-menu").is_hidden():
        page.locator("#scheme-menu-button").click()
    page.locator("#copy-scheme").click()


def test_copy_whose_zone_design_failed_stays_unsaved_and_retries(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1456 第 3 條：複製這一間時方案存好、每一區的做法沒存成（伺服器回錯一次）。副本缺做法，不准當成都存好了：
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
        page.route(f"**/api/designs/{copy}", lambda route: route.fulfill(
            status=500, content_type="application/json", body=json.dumps({"error": "考卷擋下的這一次做法存檔"}, ensure_ascii=False))
            if route.request.method == "PUT" else route.continue_(), times=1)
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

