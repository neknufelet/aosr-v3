"""換方案之前那一次自動存檔（app.js 的 flushAutosave，home.js 的 canLeaveForm 叫它）：上一次沒存成之後伺服器恢復了，
明確要離開時要再試一次，不只因為「同一份沒再改」就直接跳「改的還沒存好」（審查 #1443 第 6 條）。"""
from __future__ import annotations

import json
import os
from pathlib import Path

from playwright.sync_api import Browser, Request, expect

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import scheme_open_button, set_room
from tests.engine.test_gui_archive import _saved
from tests.engine.test_gui_archive_browser import _renamed
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result

ROOM = "room-retry"
OTHER = "room-next"
READY = "!inputBusy && !document.querySelector('main').inert"


def test_leaving_retries_a_save_the_server_turned_down_once(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """改了一格，自動存檔那一次伺服器回錯（只錯這一次）；不再改任何一格，直接打開別間。離開前要再存一次：存得進去就不問、
    照樣換過去，磁碟上是改過的那一份；寫入請求一共兩次（之前只有一次，接著就問「取消／不存走」）。"""
    for index, name in enumerate((OTHER, ROOM)):
        saved = _saved(tmp_path, _renamed(result, name))
        os.utime(saved, (1_700_000_000 + index, 1_700_000_000 + index))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function(f"openedId === '{ROOM}' && {READY}")
        puts: list[Request] = []
        page.on("request", lambda request: puts.append(request) if request.method == "PUT"
                and request.url.endswith(f"/api/schemes/{ROOM}") else None)
        page.route(f"**/api/schemes/{ROOM}", lambda route: route.fulfill(
            status=500, content_type="application/json", body=json.dumps({"error": "考卷擋下的這一次存檔"}, ensure_ascii=False))
            if route.request.method == "PUT" else route.continue_(), times=1)
        width = result.scheme.scene.room_m.Lx + 0.2
        set_room(page, "Lx", str(width))
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "stuck")
        assert len(puts) == 1
        scheme_open_button(page, OTHER).click()
        page.wait_for_function("name => openedId === name || document.getElementById('leave-edits').open", arg=OTHER)
        assert not page.locator("#leave-edits").is_visible()
        page.wait_for_function(f"openedId === '{OTHER}' && {READY}")
        assert len(puts) == 2
        assert json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))["scene"]["room_m"]["Lx"] == width
        watched.console_errors[:] = [text for text in watched.console_errors if "500" not in text]
        _assert_quiet(watched)
