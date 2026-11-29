"""「最深」那一格（#1265 單元 3 審查真錯 1、2）：「這間房貼什麼」小框的 `#zone-panel-depth`。
房間預設與每面牆兩格拿掉了（老闆 11-29「等於有三個地方寫厚度？」：深度只在每一區設），這裡只考小框那一格。

- 1000 公分以上：存下來是 10 公尺，重開同一區格子帶出 1000（不帶千分位逗號）。
- 打數字格讀不出來的字（`--1`）：拒收、寫提示句（「最少 0.1」）、不准套用。

方案資料都是考卷自己編的 109 號房（_surface_zone_cases）。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from tests.engine._zone_material_steps import pick_fixed_row

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_modes_browser import _write_room109_design
from tests.engine._input_step import in_step

PANEL_REFUSED = "「最深」要填大於 0 的數字（公分，最少 0.1）；空白＝不限"


def _settled(page: Page) -> None:
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")


def test_a_thousand_centimetres_stays_in_the_box_without_a_comma(tmp_path: Path, browser: Browser) -> None:
    """審查真錯 1：小框「最深」填 1000 公分，存下來的是 10 公尺；重開同一區格子裡是 1000（不是空白、不帶逗號）。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        # 小框「最深」：指定貼一種、填 1000、套用；重開同一區，格子帶出 1000。
        in_step(page, "#zone-goto-x0-whole_wall").click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/whole_wall")
        page.locator("#zone-panel-mode-fixed").check()
        pick_fixed_row(page, "glass_wool_48k_50mm")
        page.locator("#zone-panel-depth").fill("1000")
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-panel")).to_have_count(0)
        _settled(page)
        assert page.evaluate("zoneSetting('x0', 'whole_wall').max_depth_m") == 10
        page.locator("#zone-map [data-wall='x0'][data-zone='whole_wall'] .zv-fill").click()
        expect(page.locator("#zone-panel-depth")).to_have_value("1000")
        _assert_quiet(watched)


def test_a_box_the_browser_cannot_read_is_refused(tmp_path: Path, browser: Browser) -> None:
    """審查真錯 2：小框「最深」打 `--1`（數字格讀不出來，value 是空字串）：不當成空白，寫提示句（「最少 0.1」）、不准套用。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#zone-goto-x0-whole_wall").click()
        page.locator("#zone-panel-mode-fixed").check()
        pick_fixed_row(page, "glass_wool_48k_50mm")
        page.locator("#zone-panel-depth").click()
        page.keyboard.type("--1")
        expect(page.locator("#zone-panel-problem")).to_have_text(PANEL_REFUSED)
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        _assert_quiet(watched)
