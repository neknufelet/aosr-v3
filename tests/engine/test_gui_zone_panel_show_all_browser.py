"""分區右欄的材料分組、相符面、選料後的草稿與套用。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine._zone_material_steps import pick_fixed_row, show_fixed_rows
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._surface_zone_cases import room109_document
from tests.engine._zone_panel_steps import open_panel
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_choices_browser import DOOR, FLOOR_CHOICES, FLOOR_WOOD, HIDDEN_ON_WALLS, _sample_library, _values
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_modes_browser import _modes
from tests.engine._input_step import in_step

CEILING = "ceiling_fibrecement8mm_wool30_on_board_gap180"
Zones = dict[str, dict[str, list[dict[str, object]]]]


def _fixed_panel(page: Page, wall: str) -> None:
    """輸入頁點那一面、按那一區（整面）的「改這一區 ▸」，小框選「指定材料」。"""
    in_step(page, f"#elevation-wall-{wall}").click()
    open_panel(page, wall, "whole_wall")
    page.locator("#zone-panel-mode-fixed").check()
    expect(page.locator("#zone-panel-material")).to_be_visible()


def _apply(page: Page) -> None:
    page.locator("#zone-panel-apply").click()
    expect(page.locator("#zone-panel")).to_have_count(0)
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy && !document.getElementById('zone-page').inert")


def test_fixed_picker_groups_rows_and_remembers_folds(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _fixed_panel(page, "x0")
        group = page.locator("#zone-panel-picker > details")
        expect(group).to_have_count(1)
        heading = group.locator(":scope > summary")
        expect(heading).to_contain_text("固定不動")
        assert group.evaluate("element => element.open")
        expect(group.get_by_role("radio")).to_have_count(4)
        expect(group.get_by_role("button", name="再顯示")).to_be_visible()
        show_fixed_rows(page)
        fixed = _values(page, "#zone-panel-material [role=radio]")
        assert "glass_wool_48k_50mm" in fixed and "pet60_vpr_steel1p2mm_foam90_sample" in fixed
        assert not set(HIDDEN_ON_WALLS) & set(fixed)
        total = int(group.locator(".mp-count").inner_text().split("共 ")[1])
        counts = group.locator(".mp-chips button").all_text_contents()
        assert total == group.locator(".zv-material").count() == sum(int(label.rsplit(" ", 1)[1]) for label in counts)
        door = group.locator(f"[value={DOOR}]")
        expect(door).to_be_visible()
        heading.click()
        expect(door).to_be_hidden()
        page.locator("#zone-panel-mode-keep_original").check()
        page.locator("#zone-panel-mode-fixed").check()
        expect(door).to_be_hidden()
        heading.click()
        visible = page.locator("#zone-panel-material [role=radio]:visible")
        first = page.locator(f"#{visible.first.get_attribute('id')}")
        expect(first).to_have_attribute("tabindex", "0")
        visible.last.focus()
        page.keyboard.press("ArrowRight")
        expect(first).to_be_checked()
        expect(first).to_be_focused()

        expect(page.locator("#zone-panel-show-all")).to_have_count(0)
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-page-close").click()
        _fixed_panel(page, "floor")
        show_fixed_rows(page)
        assert _values(page, "#zone-panel-material [role=radio]") == FLOOR_CHOICES
        assert _values(page, "#zone-material-fixed [role=radio]") == FLOOR_CHOICES
        expect(page.locator(f"#zone-material-fixed [value={FLOOR_WOOD}]")).to_be_visible()
        assert watched.page_errors == [] and watched.console_errors == []


def test_search_expands_matching_groups_and_restores_the_users_fold(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _fixed_panel(page, "x0")
        page.locator("#zone-panel-mode-search").check()
        adjustable = page.locator("#zone-material-adjustable")
        products = page.locator("#zone-material-fixed")
        expect(adjustable.locator(":scope > summary")).to_contain_text("可以調整")
        expect(products.locator(":scope > summary")).to_contain_text("固定不動")
        expect(page.locator("#zone-panel-picker > details")).to_have_count(2)
        wool = adjustable.locator("#zone-panel-pick-glass_wool_48k")
        expect(wool).to_be_checked()
        adjustable.locator(":scope > summary").click()
        expect(wool).to_be_hidden()
        page.get_by_role("searchbox", name="找材料").fill("glass_wool_48k")
        expect(wool).to_be_visible()
        page.get_by_role("searchbox", name="找材料").fill("")
        expect(wool).to_be_hidden()
        page.locator("#zone-panel-mode-keep_original").check()
        page.locator("#zone-panel-mode-search").check()
        expect(wool).to_be_hidden()
        adjustable.locator(":scope > summary").click()
        expect(wool).to_be_visible()
        assert watched.page_errors == [] and watched.console_errors == []



def test_picked_door_reopens_with_its_own_backing(tmp_path: Path, browser: Browser) -> None:
    """牆上直接選門，顯示自己的背後；套用、重開後仍保有分區指定的門。"""
    document = room109_document()
    floor = next(entry["material"] for entry in SAMPLE_USER_ENTRIES if entry["id"] == FLOOR_WOOD)
    cast(Zones, document["scene"])["surface_zones_by_wall"]["floor"][0]["material"] = cast(dict[str, object], floor)
    _write(tmp_path, document)
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _fixed_panel(page, "x0")
        page.get_by_role("searchbox", name="找材料").fill(DOOR)
        expect(page.locator(f"#zone-material-fixed [value={DOOR}]")).to_be_visible()
        pick_fixed_row(page, DOOR)
        expect(page.locator("#zone-panel-material [aria-checked=true]")).to_have_attribute("value", DOOR)
        page.locator("#zone-panel-preview > summary").click()
        expect(page.locator("#zone-panel-show h4").first).to_contain_text("背後是空氣")
        _apply(page)
        assert page.evaluate("structuredClone(scheme.scene.surface_zones_by_wall.x0[0].material)") == next(
            entry["material"] for entry in SAMPLE_USER_ENTRIES if entry["id"] == DOOR)
        page.locator("#zone-map [data-wall='x0'][data-zone='whole_wall'] .zv-fill").click()
        expect(page.locator("#zone-panel-away-x0-whole_wall")).to_have_count(0)
        expect(page.locator("#zone-panel-material [aria-checked=true]")).to_have_attribute("value", DOOR)
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-page-close").click()
        _fixed_panel(page, "floor")
        expect(page.locator("#zone-panel-away-floor-whole_wall")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []


def test_picking_what_the_ceiling_already_is_turns_into_keep_original(tmp_path: Path, browser: Browser) -> None:
    """#1175：天花整面本來就是那一筆吊頂，小框直接選同一筆、套用：做法變成「沒圈，用初始材質」、
    回話說「選的跟原本一樣，當成不貼」，那一區放的還是原本那一份（第 E 條：回話跟存下來的對得上）。"""
    built = next(entry["material"] for entry in SAMPLE_USER_ENTRIES if entry["id"] == CEILING)
    document = room109_document()
    cast(Zones, document["scene"])["surface_zones_by_wall"]["ceiling"][0]["material"] = cast(dict[str, object], built)
    _write(tmp_path, document)
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _fixed_panel(page, "ceiling")
        # 天花可直接選整片吊頂。
        show_fixed_rows(page)
        assert CEILING in _values(page, "#zone-panel-material [role=radio]")
        pick_fixed_row(page, CEILING)
        _apply(page)
        expect(page.locator("#zone-page-note")).to_contain_text("選的跟原本一樣，當成不貼")
        expect(page.locator("#zone-page-note")).not_to_contain_text("改成「指定材料")
        assert page.evaluate("structuredClone(scheme.scene.surface_zones_by_wall.ceiling[0].material)") == built
        assert _modes(page, "ceiling") == {"whole_wall": {"mode": "keep_original"}}
        assert watched.page_errors == [] and watched.console_errors == []


def test_an_unreadable_depth_stays_refused_and_says_so_after_show_all_redraws_the_panel(tmp_path: Path, browser: Browser) -> None:
    """#1265 單元 3 之二第二趟追加設計洞：小框「最深」打了讀不出來的字（「--1」，數字格讀成空字串、另標不成數字），再選另一筆材料
    （整個小框重畫、換一個新格子）：新格子保留原字，等使用者改成數字才准套用。"""
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _fixed_panel(page, "x0")
        pick_fixed_row(page, "glass_wool_48k_50mm")
        page.locator("#zone-panel-depth").press_sequentially("--1")
        problem = page.locator("#zone-panel-problem")
        expect(problem).to_contain_text("「最深」要填大於 0 的數字（毫米，最少 1）")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        pick_fixed_row(page, "fabric_pet_a_gap100")
        expect(page.locator("#zone-panel-depth")).to_have_value("--1")
        expect(page.locator("#zone-panel-depth")).to_have_attribute("aria-invalid", "true")
        expect(problem).to_contain_text("「最深」要填大於 0 的數字（毫米，最少 1）")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        page.locator("#zone-panel-depth").fill("120")
        expect(page.locator("#zone-panel-depth")).not_to_have_attribute("aria-invalid", "true")
        expect(problem).to_be_hidden()
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        assert watched.page_errors == [] and watched.console_errors == []


@pytest.mark.parametrize("key", ["Backspace", "Delete"])
def test_an_unreadable_depth_preserved_on_redraw_can_be_cleared_back_to_blank(tmp_path: Path, browser: Browser, key: str) -> None:
    """把重畫後保留的不合法文字刪乾淨，空白照樣可套用成不限。"""
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _fixed_panel(page, "x0")
        pick_fixed_row(page, "glass_wool_48k_50mm")
        depth = page.locator("#zone-panel-depth")
        depth.press_sequentially("--1")
        pick_fixed_row(page, "fabric_pet_a_gap100")
        expect(depth).to_have_value("--1")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        depth.select_text()
        page.keyboard.press(key)
        expect(depth).to_have_value("")
        expect(depth).not_to_have_attribute("aria-invalid", "true")
        expect(page.locator("#zone-panel-problem")).to_be_hidden()
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        _apply(page)
        stored = cast(dict[str, object], page.evaluate("structuredClone(zoneDesign.zones.x0.whole_wall)"))
        assert stored["mode"] == "fixed" and "max_depth_m" not in stored, stored
        assert watched.page_errors == [] and watched.console_errors == []
