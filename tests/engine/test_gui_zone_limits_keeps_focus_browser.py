"""立面圖超限檢查回來時，游標還在立面圖輸入格就先不重畫（#1161，照 #1145 不變式）：
選取、游標位置與後續按鍵都保住，在立面圖各格之間移動也不換掉；離開立面圖輸入格才補畫，游標不在時照常重畫。"""
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine._surface_zone_cases import ROOM_109, room109_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release, _until_held
from tests.engine.test_gui_zone_elevation_browser import _drag, _open_scheme, _write
from tests.engine.test_gui_zone_limits_browser import DEEP, RED, _settled

LY, LZ = ROOM_109["Ly"], ROOM_109["Lz"]


def _hold_red_zone_limits(page: Page) -> list[Route]:
    """在 x0 切出寬 1.2 的 z1、把它的上限改成會超限，並扣住這一次 /api/zone-limits 請求。"""
    _open_scheme(page, "room109")
    in_step(page, "#elevation-wall-x0").click()
    _drag(page, LY, LZ, (0.0, 0.0), (1.2, 1.2))
    _settled(page)
    in_step(page, "#elevation [data-zone-id=z1] rect").click()
    expect(in_step(page, "#elevation-width")).to_have_value("1.2")

    held: list[Route] = []
    page.route("**/api/zone-limits", lambda route: held.append(route))
    with page.expect_request("**/api/zone-limits"):
        page.evaluate("""deep => {
            const design = designForEdit();
            (design.zones.x0 ??= {}).z1 = {mode: 'fixed', picked_entry: deep, max_depth_m: 0.1};
            window.before = zoneLimits;
            refreshZoneLimits();
        }""", DEEP)
    _until_held(page, held, "超限檢查請求應該扣在路上")
    return held


def _release_limits(page: Page, held: list[Route]) -> None:
    """放行扣住的 /api/zone-limits 回覆並等到頁面收下。"""
    with page.expect_response("**/api/zone-limits"):
        held[0].continue_()
    _release(held[1:])
    page.unroute("**/api/zone-limits")
    page.wait_for_function("zoneLimits !== window.before")


def test_late_zone_limits_keeps_clean_box_caret_and_keys(tmp_path: Path, browser: Browser) -> None:
    """游標停在寬度格末尾（乾淨未改字），超限檢查回覆到達時不重畫、不換掉那一格，
    保留游標在末尾與後續輸入；離開立面圖才補畫。"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        held = _hold_red_zone_limits(page)
        width = in_step(page, "#elevation-width")
        width.focus()
        page.keyboard.press("End")
        box = width.element_handle()
        assert box is not None
        _release_limits(page, held)

        assert cast(bool, box.evaluate("node => node.isConnected && node === document.activeElement"))
        assert cast(bool, page.evaluate("zoneLimitsShown < zoneLimitsGeneration"))
        expect(in_step(page, "#elevation [data-zone-id=z1]")).not_to_have_class(RED)
        page.keyboard.type("5")
        expect(width).to_have_value("1.25")

        width.fill("1.2")  # 還回原值讓離開時不觸發切牆，專考離開即補畫
        in_step(page, "#room-min-Lx").focus()
        page.wait_for_function("zoneLimitsShown === zoneLimitsGeneration")
        expect(in_step(page, "#elevation [data-zone-id=z1]")).to_have_class(RED)
        assert watched.page_errors == [] and watched.console_errors == []


def test_late_zone_limits_keeps_selection_across_elevation_boxes(tmp_path: Path, browser: Browser) -> None:
    """延後重畫期間在立面圖各格之間 Tab 或點標籤切換焦點，都不會提前重畫、不換掉那一格，並保留反白選取。"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        held = _hold_red_zone_limits(page)
        in_step(page, "#elevation-width").focus()
        _release_limits(page, held)
        assert cast(bool, page.evaluate("zoneLimitsShown < zoneLimitsGeneration"))

        page.keyboard.press("Tab")
        height = in_step(page, "#elevation-height")
        expect(height).to_be_focused()
        height_box = height.element_handle()
        assert height_box is not None
        assert cast(bool, height_box.evaluate("node => node.isConnected && node === document.activeElement"))
        assert cast(bool, page.evaluate("zoneLimitsShown < zoneLimitsGeneration"))
        page.keyboard.press("Delete")
        expect(height).to_have_value("")
        page.keyboard.type("1.1")
        expect(height).to_have_value("1.1")

        height.fill("1.2")
        in_step(page, "#elevation-left").locator("xpath=..").click(position={"x": 4, "y": 4})
        left = in_step(page, "#elevation-left")
        expect(left).to_be_focused()
        left_box = left.element_handle()
        assert left_box is not None
        assert cast(bool, left_box.evaluate("node => node.isConnected && node === document.activeElement"))
        assert cast(bool, page.evaluate("zoneLimitsShown < zoneLimitsGeneration"))

        in_step(page, "#room-min-Lx").focus()
        page.wait_for_function("zoneLimitsShown === zoneLimitsGeneration")
        expect(in_step(page, "#elevation [data-zone-id=z1]")).to_have_class(RED)
        assert watched.page_errors == [] and watched.console_errors == []


def test_zone_limits_reply_redraws_immediately_when_cursor_is_outside_elevation(tmp_path: Path, browser: Browser) -> None:
    """游標不在立面圖輸入格（停在房間欄位）時，超限檢查回覆到達照常立即重畫。"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        held = _hold_red_zone_limits(page)
        in_step(page, "#room-min-Lx").focus()
        _release_limits(page, held)
        page.wait_for_function("zoneLimitsShown === zoneLimitsGeneration")
        expect(in_step(page, "#elevation [data-zone-id=z1]")).to_have_class(RED)
        assert watched.page_errors == [] and watched.console_errors == []
