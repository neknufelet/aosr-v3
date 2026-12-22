"""真瀏覽器考「這間房貼什麼」那一頁把使用者明確換過的區算成指定材料（逐塊審主線第五步 Astra M4）：
限制判決說「換過」（picked）、代號留空的組合件，與指定上去的內建木門，都不准被算成初始材質。

資料全是考卷自己編的：區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，後牆 y0、右牆 xL 有門有窗）、
合成材料庫（``_sample_material_library``）、考卷自編的構造（``_construction_cases``）與內建材料。"""
from __future__ import annotations

from typing import cast
from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import check_door_leaf_counts_as_fixed_everywhere, pick_fixed_row
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _click_zone, _open_overview, _prepare, _settled

PANEL = "picked_panel"
DOOR = "door_wood_solid"  # 內建的實心木門：直接取代牆面的那一種，處理器記的是 replaced_entry、不是 picked_entry
_ZONE = "#zone-map [data-wall='y0'][data-zone='auto2']"


def _fixed_zones(page_zones: str | None) -> list[str]:
    return (page_zones or "").split()


def test_a_picked_verdict_without_a_library_id_still_counts_as_a_specified_material(tmp_path: Path, browser: Browser) -> None:
    """M4 第一條：後牆一區指定一筆自編構造（剛背，整塊取代牆面，方案裡那一區是組合件）。之後限制判決回「換過、代號留空」
    （材料庫那一筆刪了，或跟原方案比較時就是這樣回），那一區照樣是使用者指定的材料：圖上畫指定材料、頁底算進「指定材料」。
    修前代號空就退回「看不出是哪一筆的裸構造」那一種，做法鍵變成初始材質。判決是考卷就地改的（只改那一格，其餘照伺服器）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/{PANEL}", data=construction("rigid", id=PANEL, label="自編板")).ok
        _open_overview(page)
        _click_zone(page, "y0/auto2")
        pick_fixed_row(page, PANEL)
        _apply(page)
        zone = page.locator(_ZONE)
        expect(zone).to_have_attribute("data-shown", "fixed")
        assert page.evaluate("zoneLimitsFresh() && zoneLimits.picked_constructions?.y0?.auto2?.state") == "picked"
        assert page.evaluate("scheme.scene.surface_zones_by_wall.y0.find(zone => zone.id === 'auto2').material.kind") == "assembly"
        page.evaluate("""() => { zoneLimits.picked_constructions.y0.auto2 = {state: 'picked', id: null};
            window.renderZoneOverview(); }""")
        expect(zone).to_have_attribute("data-shown", "fixed")
        assert "y0/auto2" in _fixed_zones(page.locator("#zone-result-fixed").get_attribute("data-zones"))
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_built_in_door_picked_onto_a_plain_wall_zone_counts_as_a_specified_material(tmp_path: Path, browser: Browser) -> None:
    """M4 第二條：後牆一塊原本是牆的區，右欄「指定材料」選內建的實心木門、套用。處理器記的是 replaced_entry（直接取代牆面的那一筆），
    不是 picked_entry；那一區照樣是使用者指定的：圖上畫指定材料、頁底算進「指定材料」，不准算成初始材質的「門 2 扇」
    （修前門窗只看 picked_entry，內建木門被歸成門窗）。房間本來那一扇門照舊是門。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        expect(page.locator("#zone-result-opening")).to_contain_text("門 1 扇")
        _click_zone(page, "y0/auto2")
        pick_fixed_row(page, DOOR)
        _apply(page)
        _settled(page)
        setting = cast(dict[str, object], page.evaluate("zoneSetting('y0', 'auto2')"))
        assert setting.get("replaced_entry") == DOOR and setting.get("picked_entry") is None, setting
        expect(page.locator(_ZONE)).to_have_attribute("data-shown", "fixed")
        expect(page.locator("#zone-map [data-wall='xL'][data-zone='door']")).to_have_attribute("data-shown", "opening")
        assert "y0/auto2" in _fixed_zones(page.locator("#zone-result-fixed").get_attribute("data-zones"))
        expect(page.locator("#zone-result-opening")).to_contain_text("門 1 扇")
        check_door_leaf_counts_as_fixed_everywhere(page)
        assert watched.page_errors == [] and watched.console_errors == []
