"""#1828：分區總覽等限制檢查時，真滑鼠不能再改畫面。放行後原本那一次照常存檔跳頁。"""
from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_faults_browser import _hold, _wait_held
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _click_zone, _open_overview, _prepare, _settled


@pytest.mark.parametrize(("target", "opened", "symmetry_off"), [
    pytest.param("#zone-face-row-yL", "#zone-face-map", False, id="overview-symmetry-on"),
    pytest.param("#zone-map [data-wall=yL][data-zone=z2] .zv-fill", "#zone-panel", True,
                 id="overview-symmetry-off"),
])
def test_search_press_blocks_other_clicks_while_limits_are_pending(
        tmp_path: Path, browser: Browser, target: str, opened: str, symmetry_off: bool) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        no_autosave(page)
        _settled(page)
        if symmetry_off:
            page.locator("#zone-symmetry-off").click()
            _settled(page)
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-search").check()
        _apply(page)
        page.locator("#zone-list-by-wall").click()
        search = page.locator("#zone-page-search")
        expect(search).to_have_text("讓程式最佳化材料 ›試不同材料，找更好的")
        expect(page.locator(opened)).to_be_hidden()

        saved: list[str] = []
        page.on("request", lambda request: saved.append(request.url) if request.method == "PUT" else None)
        limits = _hold(page, "**/api/zone-limits")
        try:
            page.evaluate("void refreshZoneLimits()")
            _wait_held(page, limits, 1)
            search.click()
            control = page.locator(target)
            control.scroll_into_view_if_needed()
            box = control.bounding_box()
            assert box is not None
            page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            assert not page.locator(opened).is_visible(), f"檢查回來之前仍能點 {target} 打開 {opened}"
            assert saved == []
        finally:
            limits.release()

        page.wait_for_url(f"**/gradient?scheme={SAMPLE}")
        assert saved == [f"{base}/api/schemes/{SAMPLE}"]
        assert watched.page_errors == []
