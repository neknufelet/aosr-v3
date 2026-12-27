"""換背後那一面裡要真的走到舊流程開跑預覽的那一題（#2208）：從 test_gui_zone_backing_browser.py 原封不動搬來，整支跑在考卷專用的舊程式樹。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_zone_backing_browser import (
    VPR,
    ZONE,
    _leave_and_save,
    _open_search_panel,
    _original_wall,
    _shot,
    _vpr_material,
)
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import (
    _apply,
    _prepare,
    _stored,
)


def test_backing_swaps_the_zone_wall_keeps_the_original_and_counts_in_the_depth(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    # 這一題要讀開跑前的預覽，預覽會問整台機器有沒有一跑在算：給假的那一層，不問跑考卷那台機器的 systemctl
    # （沒有使用者服務匯流排的機器上整個預覽回錯；在老闆的機器上會讀到真的在跑的服務）。
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_search_panel(page)
        expect(page.locator("#zone-panel-backing-pick")).to_have_value("")
        _shot(page, "backing-plain.png")
        page.locator("#zone-panel-backing-pick").select_option(VPR)
        expect(page.locator("#zone-panel-backing-strip")).to_be_visible()
        page.locator("#zone-panel-depth").fill("250")
        expect(page.locator("#zone-panel-deepest .zv-extra-name")).to_contain_text("最深（含 VPR")
        expect(page.locator("#zone-panel-front-room")).to_have_text("前面最多 149 mm")
        expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
        expect(page.locator("#zone-panel-list")).to_contain_text("也可以不貼（只有 VPR")
        _shot(page, "backing-vpr.png")
        _apply(page)
        _leave_and_save(page)

        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert saved["mode"] == "search"
        assert saved["backing_entry"] == VPR
        assert saved["backing_wall"] == _original_wall()
        assert saved["max_depth_m"] == 0.25
        assert materials[ZONE[0]][ZONE[1]] == _vpr_material()
        plan = page.request.post(f"{base}/api/gradient/schemes/{SAMPLE}/plan", data={}).json()["plan"]
        assert abs(plan["max_depths"][f"{ZONE[0]}@{ZONE[1]}"] - 0.149) < 1e-12

        page.reload()
        _open_search_panel(page)
        expect(page.locator("#zone-panel-backing-pick")).to_have_value(VPR)
        expect(page.locator("#zone-panel-front-room")).to_have_text("前面最多 149 mm")
        page.locator("#zone-panel-backing-pick").select_option("")
        expect(page.locator("#zone-panel-backing-strip")).to_have_count(0)
        _apply(page)
        _leave_and_save(page)

        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert "backing_entry" not in saved and "backing_wall" not in saved
        assert materials[ZONE[0]][ZONE[1]] == _original_wall()
