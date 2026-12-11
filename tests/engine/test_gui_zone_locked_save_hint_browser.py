"""分區頁對「算過、被鎖住」的方案要講清楚：這一頁改的會自動另存新名字，原本算好的那一份留著比較（#1264）。

原本那個年代頁面有「儲存」，標題列叫老闆回去按；伺服器對算過的方案回 409，按幾次都存不進去。11-30 起
頁面改成自動存檔、拿掉「儲存」「另存新名字」兩顆鈕（app.js 的 runAutosave），算過的那一份改動會存成下一個
沒用過的名字，但分區頁沒有把「為什麼會變成新的一份」講出來。這一題守的就是那一句提示：算過的方案要看到
「算過、鎖住當比較基準、另存新名字」，而且分區頁不准再出現會叫人按下去的「儲存」；沒算過的方案照舊存得進去。
"""
from __future__ import annotations

import re
from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import open_zone_page, press_save, wait_settled
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _open, _serve, browser as browser, result as result
from tests.engine.test_gui_zone_elevation_browser import _open_scheme


def _save_buttons(page: Page) -> int:
    return int(page.evaluate("""() => [...document.querySelectorAll('#zone-page button')]
        .filter(button => button.textContent.trim() === '儲存').length"""))


def test_a_computed_scheme_says_changes_are_saved_under_a_new_name(
    tmp_path: Path, browser: Browser, result: SchemeResult,
) -> None:
    """算過的那一份（伺服器鎖住當比較基準）：分區頁要講「另存新名字」與原因，不准叫人在這一頁按「儲存」。"""
    name = result.scheme.scheme_id
    _saved(tmp_path, result)
    _bundle(tmp_path, result, "e" * 32)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, name)
        page.wait_for_function("name => finishedNames.has(name)", arg=name)
        open_zone_page(page)
        hint = page.locator("#zone-page-locked-hint")
        expect(hint).to_be_visible()
        # 原因與去處：算過、鎖住當比較基準、改的另存新名字。
        expect(hint).to_contain_text("算過")
        expect(hint).to_contain_text("鎖住")
        expect(hint).to_contain_text("比較基準")
        expect(hint).to_contain_text("另存新名字")
        # 分區頁沒有會把改動送回去而被 409 拒收的「儲存」鈕，那一句也不叫人去按。
        assert _save_buttons(page) == 0
        expect(hint).not_to_contain_text("按「儲存」")
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_scheme_without_a_result_still_saves_and_has_no_locked_hint(
    tmp_path: Path, browser: Browser, result: SchemeResult,
) -> None:
    """沒算過的方案沒有被鎖：不該出現那一句「另存新名字」的提示，正常存檔照舊成功。"""
    name = result.scheme.scheme_id
    _saved(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, name)
        page.wait_for_function("name => !finishedNames.has(name)", arg=name)
        open_zone_page(page)
        expect(page.locator("#zone-page-locked-hint")).to_have_count(0)
        press_save(page)
        wait_settled(page)
        expect(page.locator("#messages")).to_contain_text(re.compile("已儲存|方案沒有變動"))
        assert watched.page_errors == [] and watched.console_errors == []
