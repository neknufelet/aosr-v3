"""分區頁加選一區時，剛才選的材料與背後要照舊、而且每一面都要用得上（逐塊審主線第五步 Astra 高 H2、H5），真瀏覽器。

H2：修前先選牆用的固定成品、再加選地板，清單特地留著那一筆，套用時地板也貼上（伺服器對內建材料的位置只當清單用、不擋）。
修後選中的每一面都要用得上那一筆才准套用，用不上的那一區點名。
H5：修前最佳化材料把背後改成材料庫一筆（例如 VPR）再加選一區，背後那一筆無聲消失，套用時各區照舊。修後帶過去；
新加的區用不上就點名、不准套用。材料庫是區名考卷的合成材料。
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import open_more, pick_fixed_row
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _expect_selected, _open_overview, _prepare

# 牆能用、地板不能用的一筆固定成品；背後那一題從背後下拉列的裡面挑。
_WALL_ONLY = """ids => zoneLibrary.find(entry => entry.kind === 'fixed' && entry.placement.surfaces.includes('yL')
    && !entry.placement.surfaces.includes('floor') && (!ids || ids.includes(entry.id)))?.id"""
_BACKINGS = "options => options.map(option => option.value).filter(value => value && value !== '*')"


def test_a_wall_material_is_not_carried_onto_the_floor(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        wall_only = cast(str, page.evaluate(_WALL_ONLY, None))
        assert wall_only
        # 選好牆的材料再點地板：地板沒加進來、材料沒丟，講先按套用或取消（#2103），牆那一區照樣能套用。
        _click_zone(page, "yL/auto1")
        pick_fixed_row(page, wall_only)
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        _click_zone(page, "floor/auto1")
        expect(page.locator("#zone-panel-hold")).to_have_text("這裡改的還沒套用，先按套用或取消，再選別區。")
        _expect_selected(page, ["yL/auto1"])
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        expect(page.locator(f"#zone-panel-material-{wall_only}")).to_have_attribute("aria-checked", "true")
        # 先把牆和地板一起選好：地板用不上的那一筆列不出來，貼不到地板上。
        page.locator("#zone-panel-cancel").click()
        _click_zone(page, "yL/auto1")
        _click_zone(page, "floor/auto1")
        _expect_selected(page, ["yL/auto1", "floor/auto1"])
        page.locator("#zone-panel-mode-fixed").check()
        page.locator("#zone-panel-picker-search").fill(wall_only)
        expect(page.locator(f"#zone-panel-material-{wall_only}")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_chosen_backing_survives_adding_a_zone(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/auto1")
        _click_zone(page, "yL/auto2")
        page.locator("#zone-panel-mode-search").check()
        listed = cast(list[str], page.locator("#zone-panel-backing-pick option").evaluate_all(_BACKINGS))
        backing = cast(str, page.evaluate(_WALL_ONLY, listed))
        assert backing
        open_more(page)
        page.locator("#zone-panel-backing-pick").select_option(backing)
        # 選好背後再點地板：地板沒加進來、背後沒丟（#2103）。
        _click_zone(page, "floor/auto1")
        expect(page.locator("#zone-panel-hold")).to_have_text("這裡改的還沒套用，先按套用或取消，再選別區。")
        _expect_selected(page, ["yL/auto1", "yL/auto2"])
        expect(page.locator("#zone-panel-backing-pick")).to_have_value(backing)
        # 牆和地板一起選：地板用不上的那一筆不在背後的下拉裡。
        page.locator("#zone-panel-cancel").click()
        _click_zone(page, "yL/auto1")
        _click_zone(page, "floor/auto1")
        page.locator("#zone-panel-mode-search").check()
        assert backing not in cast(list[str], page.locator("#zone-panel-backing-pick option").evaluate_all(_BACKINGS))
        assert watched.page_errors == [] and watched.console_errors == []
