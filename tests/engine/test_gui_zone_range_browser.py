"""真瀏覽器考「這間房貼什麼」那一頁改每一區自己的可調範圍（#1199 範圍第 2 支）：小框選了最佳化材料，勾著的可調材料
每一列底下兩對格子（棉厚兩個下拉、空腔兩格），套用只寫選中的區（設計檔 ``ZoneDesign.ranges``，公尺）；改回材料頁的值就不寫；
各區不同時空著、不動就照舊；超出材料頁、收窄後放不下照伺服器的原句擋套用；右欄清單卡照範圍分張、寫出每一組的範圍；
第三階段頁的預覽寫出這一區實際用的範圍；左右對稱那一塊寫出兩區範圍不同那一句；沒動範圍時存檔跟第 1 支逐位相同（控制組）。

資料全是考卷自己編的：區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，前牆 yL 五區）與左右對稱考卷那間假房間
（``_zone_symmetry_room``），材料庫是合成那 12 筆（``_sample_material_library``）；可調的三種玻璃棉是產品內建的那幾筆
（材料頁的範圍：棉厚 5、10、15、20 cm，48K 空腔 0～25 cm、24K 與 96K 沒有空腔）。編的範圍都含 48K 的起跑值（棉 5 cm、空腔 5 cm），
畫面不靠起跑值在不在範圍裡的那一句。截圖存這一題的暫存資料夾（tmp_path），不寫進工作樹。"""
from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.zone_design import DesignSettings, write_design
from aosr.reporting.scheme import Scheme
from tests.engine._zone_material_steps import APART, open_groups
from tests.engine._zone_material_steps import row_options
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME as SYMMETRY, symmetry_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_gradient_browser import _serve as serve_gradient
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_material_pick_browser import _TEXT_STYLES
from tests.engine.test_gui_zone_overview_browser import SAMPLE, SAMPLE_DESIGN, WOOLS
from tests.engine.test_gui_zone_overview_tasks_browser import (
    _apply, _click_zone, _library, _open_overview, _save, _send_to_search, _settled, _stored)
from tests.engine._input_step import in_step

WOOL, THIN = "glass_wool_48k", "glass_wool_24k"
FRONT = ("z1", "z2", "z3", "auto1", "auto2")
SEARCH: dict[str, object] = {"mode": "search", "allowed": WOOLS}
# 兩份編的範圍（公尺）。
NARROW = {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.15]}
SHALLOW = {"porous_m": [0.05, 0.2], "cavity_m": [0.0, 0.1]}
Doc = dict[str, object]


def _design(ranges: dict[str, Doc] | None = None, scheme_id: str = SAMPLE) -> Doc:
    """前牆五區都最佳化材料（三種玻璃棉＋不貼）；``ranges``：區代號 → 那一區的 ranges。"""
    zones = {key: {**SEARCH, **({"ranges": (ranges or {})[key]} if key in (ranges or {}) else {})} for key in FRONT}
    return {"schema_version": "aosr.zone_design.v1", "scheme_id": scheme_id, "zones": {"yL": zones}}


def _prepare(tmp_path: Path, design: Doc | None, scheme: Doc = ZONE_NAMING_SCHEME) -> Path:
    """方案、合成材料庫與設計檔（用產品自己的寫法存，跟網頁存出來的同一種排法，才比得出逐位相同）。回設計檔的路徑。"""
    _write(tmp_path, scheme)
    _library(tmp_path)
    path = tmp_path / "designs" / f"{scheme['scheme_id']}.json"
    if design is not None:
        path.parent.mkdir(exist_ok=True)
        write_design(tmp_path, DesignSettings.model_validate(design), Scheme.model_validate(scheme))
    return path


def _shot(page: Page, tmp_path: Path, name: str) -> None:
    """截圖一律存這一題自己的暫存資料夾（#1468 分區 P3 #1225-d：修前照 AOSR_SHOTS 存，給 ``.`` 就寫進工作樹）。"""
    page.screenshot(path=str(tmp_path / f"{name}.png"), full_page=True)


def _resize_with_panel(page: Page, width: int, height: int) -> None:
    """小框開著時改視窗大小，等分區頁照新大小重畫完。頁面在 resize 之後的下一格畫面整頁重畫（zone_overview.js 的 resize 監聽），
    小框的外框沿用、裡面整個換新：不等的話，接著捲到裡面那一行會抓到正要被換掉的舊的（#2156、#2197）。
    候選清單的判決晚到也會這樣重畫，先等它畫好。"""
    _settled(page)
    old = page.locator("#zone-panel-problem").element_handle()
    page.set_viewport_size({"width": width, "height": height})
    page.wait_for_function("line => !line.isConnected", arg=old)


def _cell(page: Page, choice: str, part: str, end: str) -> str:
    row_options(page, choice)
    toggle = page.locator(f"#zone-panel-range-toggle-{choice}")
    if toggle.get_attribute("aria-expanded") == "false":
        toggle.click()
    return _cell_id(choice, part, end)


def _cell_id(choice: str, part: str, end: str) -> str:
    return f"#zone-panel-range-{choice}-{part}-{end}"


def _close_and_save(page: Page) -> None:
    page.locator("#zone-page-close").click()
    expect(page.locator("#zone-page")).to_be_hidden()
    _save(page, design=True)


def test_a_narrowed_range_is_written_in_metres_into_the_picked_zones_only(tmp_path: Path, browser: Browser) -> None:
    """選前牆兩區、最佳化材料：48K 那一列有棉厚兩個下拉（列材料的產品厚度、帶出材料頁的 5～20 cm）與空腔兩格（0～25 cm），
    24K 沒有空腔、只有棉厚。棉厚改到 10 cm、空腔改到 15 cm 套用、存檔：只有這兩區多一格 ranges，數字是公尺；其餘三區一個字都不多。"""
    _prepare(tmp_path, _design())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        _click_zone(page, "yL/z2")
        page.locator("#zone-panel-mode-search").check()
        expect(page.locator("#zone-panel-range-note")).to_have_text("範圍只改這幾區，不改材料頁材料頁 ▸")
        expect(page.locator("#zone-panel-materials")).to_have_attribute("href", "/materials")
        options = page.locator(_cell(page, WOOL, "porous", "low") + " option")
        assert options.evaluate_all("items => items.map(item => [item.textContent, item.value])") == [
            ["50", "0.05"], ["100", "0.1"], ["150", "0.15"], ["200", "0.2"]]
        for part, end, value in (("porous", "low", "0.05"), ("porous", "high", "0.2"), ("cavity", "low", "0"), ("cavity", "high", "250")):
            expect(page.locator(_cell(page, WOOL, part, end))).to_have_value(value)
        row_options(page, THIN)
        page.locator(f"#zone-panel-range-toggle-{THIN}").click()
        expect(page.locator(f"#zone-panel-range-{THIN}-porous")).to_be_visible()
        expect(page.locator(f"#zone-panel-range-{THIN}-cavity")).to_have_count(0)
        expect(page.locator(f"#zone-panel-range-{WOOL}")).to_contain_text("棉厚從")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("150")
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        _apply(page)
        _close_and_save(page)
        assert watched.page_errors == [] and watched.console_errors == []
    zones, _ = _stored(tmp_path)
    assert zones["yL"] == {"z1": {**SEARCH, "ranges": {WOOL: {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.15]}}},
                           "z2": {**SEARCH, "ranges": {WOOL: {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.15]}}},
                           **{key: SEARCH for key in ("z3", "auto1", "auto2")}}


def test_one_zone_panel_offers_cells_only_under_ticked_tunable_materials(tmp_path: Path, browser: Browser) -> None:
    """只選一區：那一行寫「只改這一區」；拿掉 96K 的勾，96K 那一列就沒有格子（勾回來又有）；固定成品、也可以不貼沒有格子。
    小框裡新加的字不小於 13 px、對比至少 4.5（截一張：一區改範圍的小框）。"""
    _prepare(tmp_path, _design())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        expect(page.locator("#zone-panel-range-note")).to_contain_text("只改這一區，不改材料頁")
        for choice in (WOOL, THIN, "glass_wool_96k"):
            row_options(page, choice)
            page.locator(f"#zone-panel-range-toggle-{choice}").click()
        row_options(page, "glass_wool_96k")
        page.locator("#zone-panel-remove-glass_wool_96k").click()
        expect(page.locator("#zone-panel-range-glass_wool_96k")).to_have_count(0)
        assert page.locator("#zone-panel .zv-mrange").evaluate_all("rows => rows.map(row => row.dataset.choice)") == [WOOL, THIN]
        page.locator("#zone-panel-picker-search").focus()
        page.locator("#zone-panel-pick-glass_wool_96k").click()
        expect(page.locator("#zone-panel-range-toggle-glass_wool_96k")).to_have_attribute("aria-expanded", "false")
        row_options(page, "glass_wool_96k")
        page.locator("#zone-panel-range-toggle-glass_wool_96k").click()
        expect(page.locator("#zone-panel-range-glass_wool_96k")).to_be_visible()
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("150")
        rows = cast(list[dict[str, object]], page.locator("#zone-panel").evaluate(_TEXT_STYLES))
        assert rows and not [row for row in rows if cast(float, row["size"]) < 13 or cast(float, row["contrast"]) < 4.5], [row for row in rows if cast(float, row["size"]) < 13 or cast(float, row["contrast"]) < 4.5]
        page.locator("#zone-panel").scroll_into_view_if_needed()
        _shot(page, tmp_path, "1-one-zone-panel")
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_range_typed_back_to_the_material_page_is_kept_as_typed(tmp_path: Path, browser: Browser) -> None:
    """z1 存著自己的範圍（棉 5～10、空腔 0～15）：小框帶出那一份；親手改回跟材料頁一樣的 20 cm、25 cm，套用、存檔，
    那一區記下 20、25。老闆 12-02 選「記住我填的數字」（Astra 再審 #1473 r1-6）：修前跟材料頁一樣就整格拿掉，
    之後材料頁放寬到 30 cm，這一區也悄悄變 30 cm。"""
    _prepare(tmp_path, _design({"z1": {WOOL: NARROW}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        for part, end, value in (("porous", "low", "0.05"), ("porous", "high", "0.1"), ("cavity", "low", "0"), ("cavity", "high", "150")):
            expect(page.locator(_cell(page, WOOL, part, end))).to_have_value(value)
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.2")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("250")
        _apply(page)
        _close_and_save(page)
        assert watched.page_errors == [] and watched.console_errors == []
    zones, _ = _stored(tmp_path)
    assert zones["yL"]["z1"] == {**SEARCH, "ranges": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.0, 0.25]}}}


def test_zones_with_different_ranges_show_empty_cells_and_keep_their_own_unless_both_ends_are_set(tmp_path: Path, browser: Browser) -> None:
    """z1、z2 的 48K 範圍不同：選這兩區，48K 兩對格子都空著、旁邊寫「各區不同；不動它，各區照目前的」。只改最深套用，兩區各自的範圍
    照舊；棉厚只填一格不准套用（寫為什麼）；兩格都填（5～10）套用，兩區棉厚一起換、空腔各留自己的（截一張：多區各區不同）。"""
    _prepare(tmp_path, _design({"z1": {WOOL: NARROW}, "z2": {WOOL: SHALLOW}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        # 清單一樣、範圍不同的兩列各寫各的範圍（滑到材料名上看得到），不是只差區名；沒改過範圍的那一列沒有。
        ranged = "[data-choice][data-ranged]"
        expect(page.locator(f".zv-search-group[data-zones='yL/z1'] {ranged}")).to_have_attribute("title", re.compile("這一區自己的範圍：棉 50～100 mm、空腔 0～150 mm（材料頁是棉 50～200 mm、空腔 0～250 mm）$"))
        expect(page.locator(f".zv-search-group[data-zones='yL/z2'] {ranged}")).to_have_attribute("title", re.compile("這一區自己的範圍：棉 50～200 mm、空腔 0～100 mm（材料頁是棉 50～200 mm、空腔 0～250 mm）$"))
        expect(page.locator(".zv-search-group[data-zones*='yL/z3'] [data-ranged]")).to_have_count(0)
        _click_zone(page, "yL/z1")
        _click_zone(page, "yL/z2")
        row_options(page, WOOL)
        page.locator(f"#zone-panel-range-toggle-{WOOL}").click()
        for part in ("porous", "cavity"):
            expect(page.locator(f"#zone-panel-range-{WOOL}-{part}-mixed")).to_have_text("各區不同；不動它，各區照目前的")
            for end in ("low", "high"):
                expect(page.locator(_cell(page, WOOL, part, end))).to_have_value("")
        _shot(page, tmp_path, "2-zones-differ")
        page.locator("#zone-panel-depth").fill("280")
        _apply(page)
        zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
        assert zones["yL"]["z1"] == {**SEARCH, "ranges": {WOOL: NARROW}, "max_depth_m": 0.28}
        assert zones["yL"]["z2"] == {**SEARCH, "ranges": {WOOL: SHALLOW}, "max_depth_m": 0.28}
        _click_zone(page, "yL/z1")
        _click_zone(page, "yL/z2")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        expect(page.locator("#zone-panel-problem")).to_contain_text("各區不同，要改就「從」「到」兩格都填")
        page.locator(_cell(page, WOOL, "porous", "low")).select_option("0.05")
        _apply(page)
        zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
        assert zones["yL"]["z1"]["ranges"] == {WOOL: {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.15]}}
        assert zones["yL"]["z2"]["ranges"] == {WOOL: {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.1]}}
        assert all("ranges" not in zones["yL"][key] for key in ("z3", "auto1", "auto2"))
        assert watched.page_errors == [] and watched.console_errors == []


def test_widening_past_the_material_page_or_from_above_to_is_refused_on_the_spot(tmp_path: Path, browser: Browser) -> None:
    """空腔打到 30 cm（材料頁到 25 cm）按套用：伺服器的限制檢查說超出材料頁、只准收窄，那一句原樣寫在小框，套用鈕停用，
    什麼都沒寫；改回 25 又能套用。棉厚從 20 到 10：當場寫「從」要不大於「到」、不能套用（截一張：放大被擋）。"""
    _prepare(tmp_path, _design())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        before = page.evaluate("() => JSON.stringify(zoneDesign)")
        _click_zone(page, "yL/z1")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("300")
        page.locator("#zone-panel-apply").click()
        problem = page.locator("#zone-panel-problem")
        expect(problem).to_contain_text("可調範圍：空腔 0～300 mm 超出材料頁的範圍（0～250 mm）；這裡只准收窄，要放寬請到材料頁改那份材料")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        _shot(page, tmp_path, "3-widening-refused")
        assert page.evaluate("() => JSON.stringify(zoneDesign)") == before
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("250")
        expect(problem).to_be_hidden()
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        page.locator(_cell(page, WOOL, "porous", "low")).select_option("0.2")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
        expect(problem).to_have_text("48K 玻璃棉的棉厚：「從」要不大於「到」")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        assert page.evaluate("() => JSON.stringify(zoneDesign)") == before
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_range_that_no_longer_fits_the_deepest_is_refused_with_the_server_sentence(tmp_path: Path, browser: Browser) -> None:
    """z1 最深 12 cm、48K 空腔從 8 cm 起（最薄棉 5 cm 加 8 cm 放不進 12 cm）：套用前伺服器判紅，照它那一句（收窄後的最淺排法）寫在小框、
    不套用；空腔從 0 起就放得下、套用後寫進去。"""
    design = _design()
    cast(dict[str, dict[str, Doc]], design["zones"])["yL"]["z1"] = {**SEARCH, "max_depth_m": 0.12}
    _prepare(tmp_path, design)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        page.locator(_cell(page, WOOL, "cavity", "low")).fill("80")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("150")
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-panel-problem")).to_contain_text("這是照這一區的可調範圍收窄後的最淺排法（最薄棉加空腔下界），請調小範圍的下限或放寬上限")
        problem = page.locator("#zone-panel-problem")
        expect(problem).to_contain_text("深度上限 120 mm")
        expect(problem).to_contain_text("最淺排法 130 mm")
        expect(problem).not_to_contain_text(" cm")
        _resize_with_panel(page, 1440, 900)
        problem.scroll_into_view_if_needed()
        page.screenshot(path=str(tmp_path / "03-depth-refusal.png"))
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        page.locator(_cell(page, WOOL, "cavity", "low")).fill("0")
        _apply(page)
        zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
        assert zones["yL"]["z1"]["ranges"] == {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.0, 0.15]}}
        assert watched.page_errors == [] and watched.console_errors == []


def test_list_cards_split_by_range_and_read_out_the_range_each_group_uses(tmp_path: Path, browser: Browser) -> None:
    """前牆五區清單一樣、z1 z2 有自己的範圍：清單卡分兩張（三區那張在前、照材料頁寫；兩區那張寫「這幾區自己的範圍」），範圍不算
    另一種做法——另外指定那一列前牆五區還是同一組。在範圍那張卡拿掉 48K，兩區的範圍跟著拿掉、存檔沒有 ranges（截一張：右欄卡）。"""
    _prepare(tmp_path, _design({"z1": {WOOL: NARROW}, "z2": {WOOL: NARROW}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        _settled(page)  # 限制檢查回來會重畫整頁：先等它畫好再讀、再捲（雲端慢機器上撞過「元素已不在頁面上」）
        cards = page.locator("#zone-page .zv-search-group").evaluate_all("cards => cards.map(card => [card.id, card.dataset.zones.split(' ').sort()])")
        assert cards == [["zone-group", ["yL/auto1", "yL/auto2", "yL/z3"]], ["zone-group-2", ["yL/z1", "yL/z2"]]], cards
        # 照材料頁的那一列不另外寫範圍；改過範圍的那一列，滑到材料名上寫這幾區自己的範圍，列上講有幾筆改窄。
        expect(page.locator("#zone-group [data-ranged]")).to_have_count(0)
        ranged = page.locator("#zone-group-2-choices > [data-ranged]")
        expect(ranged).to_have_attribute("data-choice", WOOL)
        expect(ranged).to_have_attribute("title", re.compile("這幾區自己的範圍：棉 50～100 mm、空腔 0～150 mm（材料頁是棉 50～200 mm、空腔 0～250 mm）$"))
        expect(page.locator("#zone-group-2")).to_contain_text("1 筆範圍改窄了")
        # 範圍不算另一種做法：前牆五區都還是另外指定。
        assert set(cast(list[str], page.evaluate(APART))) >= {"yL/auto1", "yL/auto2", "yL/z1", "yL/z2", "yL/z3"}
        page.locator("#zone-group-2").scroll_into_view_if_needed()
        _shot(page, tmp_path, "4-cards-read-ranges")
        page.locator("#zone-group-2-select").click()
        assert sorted((page.locator("#zone-panel").get_attribute("data-zones") or "").split()) == ["yL/z1", "yL/z2"]
        row_options(page, WOOL)
        page.locator(f"#zone-panel-remove-{WOOL}").click()
        _apply(page)
        expect(page.locator("#zone-list [data-ranged]")).to_have_count(0)
        _close_and_save(page)
        assert watched.page_errors == [] and watched.console_errors == []
    zones, _ = _stored(tmp_path)
    assert zones["yL"]["z1"] == zones["yL"]["z2"] == {"mode": "search", "allowed": [THIN, "glass_wool_96k", "none"]}


def test_switching_a_ranged_zone_away_from_the_program_drops_its_range(tmp_path: Path, browser: Browser) -> None:
    """有範圍的一區改成「沒圈，用初始材質」：範圍只給最佳化材料的區，那一格跟著拿掉，存得進去（伺服器不收帶範圍的非搜尋區）。"""
    _prepare(tmp_path, _design({"z1": {WOOL: NARROW}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-keep_original").check()
        _apply(page)
        _close_and_save(page)
        assert watched.page_errors == [] and watched.console_errors == []
    zones, _ = _stored(tmp_path)
    assert zones["yL"]["z1"] == {"mode": "keep_original"}


def test_the_stage_three_preview_shows_the_range_the_zone_uses(tmp_path: Path, browser: Browser) -> None:
    """z3 改範圍（48K 棉 5～10、空腔 0～15；24K 棉 10～20）套用、按「開始挑材料」：第三階段頁房間圖點那一區，右欄那張卡的「範圍」
    一種一行「48K 玻璃棉…：棉 50～100 mm、空腔 0～150 mm」「24K 玻璃棉…：棉 100～200 mm」（不調空腔的不寫空腔）；
    沒寫範圍的區沒有這一行（截一張：第三階段預覽）。"""
    # 範例方案前牆 z1 是貼在原牆上的構造、這份設計卻交給搜尋：引擎建起跑配置時拒收。逐塊審主線第五步 agy 5B-05 起左右對稱
    # 開著時開跑計畫照實拒（修前默默拆掉綁定、開到第三階段頁）；這一題要看的是範圍那一行，不核綁定，對稱關掉。
    _prepare(tmp_path, {**_design(), "left_right_symmetry": "off"})
    with serve_gradient(tmp_path, FakeLauncher()) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("150")
        page.locator(_cell(page, THIN, "porous", "low")).select_option("0.1")
        _apply(page)
        _send_to_search(page)
        # 房間圖點那一區，右欄那張卡的「範圍」一種一行。
        card = page.locator("#zone-card")
        page.locator('.zm-zone[data-zone="yL/z3"]').click()
        expect(card.locator(".range-line")).to_have_count(2)
        expect(card.locator(f".range-line[data-family={WOOL}]")).to_contain_text("：棉 50～100 mm、空腔 0～150 mm")
        expect(card.locator(f".range-line[data-family={THIN}]")).to_contain_text("：棉 100～200 mm")
        assert card.locator(f".range-line[data-family={THIN}]").inner_text().rsplit("：", 1)[1] == "棉 100～200 mm"
        expect(card).not_to_contain_text(" cm")
        page.set_viewport_size({"width": 1440, "height": 900})
        card.scroll_into_view_if_needed()
        page.screenshot(path=str(tmp_path / "03-stage-three-preview.png"))
        page.locator('.zm-zone[data-zone="yL/z1"]').click()
        expect(page.locator('.zm-zone[data-zone="yL/z1"]')).to_have_class(re.compile(r"\bselected\b"))
        expect(card.locator(".range-line")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_mirrored_pair_with_different_ranges_says_why_in_the_symmetry_box(tmp_path: Path, browser: Browser) -> None:
    """左右對稱照「這一區最深」那一套：只選前牆一對裡的一區改範圍，只改那一區，「左右對稱」那一塊寫伺服器那一句
    「兩區可調的範圍不一樣，各自調；兩區設成一樣就配成一對」；另一區也設成一樣，又配成一對。"""
    design: Doc = {"schema_version": "aosr.zone_design.v1", "scheme_id": SYMMETRY, "zones": {"x0": {"b": SEARCH, "a": SEARCH}}}
    _prepare(tmp_path, design, symmetry_document({"x0": FRONT_PAIR}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SYMMETRY)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        expect(page.locator("#zone-symmetry")).to_have_attribute("data-state", "paired")
        expect(page.locator("#zone-symmetry-pairs")).to_contain_text("配成 1 對")
        for zone in ("x0/b", "x0/a"):
            page.locator("#zone-symmetry-off").click()
            _settled(page)
            _click_zone(page, zone)
            page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
            page.locator(_cell(page, WOOL, "cavity", "high")).fill("150")
            _apply(page)
            page.locator("#zone-symmetry-on").click()
            _settled(page)
            expect(page.locator("#zone-symmetry")).to_have_attribute("data-state", "paired")
            if zone == "x0/b":
                expect(page.locator("#zone-symmetry-pairs")).to_contain_text("沒有配成的對")
                expect(page.locator("#zone-symmetry-missed")).to_contain_text("兩區可調的範圍不一樣，各自調；兩區設成一樣就配成一對")
                zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
                assert zones["x0"]["b"]["ranges"] == {WOOL: NARROW} and "ranges" not in zones["x0"]["a"]
        expect(page.locator("#zone-symmetry-pairs")).to_contain_text("配成 1 對")
        expect(page.locator("#zone-symmetry-missed")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []



def test_a_range_on_one_whole_wall_of_a_pair_is_written_on_its_mirror_too(tmp_path: Path, browser: Browser) -> None:
    """左右對稱開著，左右牆整面一對（不是畫的框，點一面不會連對面一起選）：只選左牆改範圍，右牆照寫同一份，兩面照樣配成一對。
    改回跟材料頁一樣的 20 cm、25 cm 也一樣：兩面都記同一份（Astra 再審 #1473 r1-6 修補的副作用：只寫一面，畫面上兩面看起來
    一樣，那一對卻因為「兩區可調的範圍不一樣」拆開各自調）。"""
    design: Doc = {"schema_version": "aosr.zone_design.v1", "scheme_id": SYMMETRY,
                   "zones": {"y0": {"whole_wall": SEARCH}, "yL": {"whole_wall": SEARCH}}}
    _prepare(tmp_path, design, symmetry_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SYMMETRY)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        expect(page.locator("#zone-symmetry-pairs")).to_contain_text("配成 1 對")
        for high, cavity, want in (("0.1", "150", NARROW), ("0.2", "250", {"porous_m": [0.05, 0.2], "cavity_m": [0.0, 0.25]})):
            _click_zone(page, "y0/whole_wall")
            expect(page.locator("#zone-map [data-selected=true]")).to_have_count(1)
            expect(page.locator("#zone-map [data-wall='y0'][data-selected=true]")).to_have_count(1)
            page.locator(_cell(page, WOOL, "porous", "high")).select_option(high)
            page.locator(_cell(page, WOOL, "cavity", "high")).fill(cavity)
            _apply(page)
            zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
            assert zones["y0"]["whole_wall"]["ranges"] == {WOOL: want} == zones["yL"]["whole_wall"]["ranges"]
            expect(page.locator("#zone-symmetry-pairs")).to_contain_text("配成 1 對")
            expect(page.locator("#zone-symmetry-missed")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_pair_split_only_by_ranges_is_mended_and_one_split_by_lists_is_left_alone(tmp_path: Path, browser: Browser) -> None:
    """左右牆整面只差在範圍（左牆記了 48K 與 24K 兩種、右牆沒記）而沒配成：只選左牆改 48K 的範圍，右牆整份跟著寫同一份
    （24K 沒改也一起寫，不然還是拆著，Fable 複審第 2 條）、又配成一對，回話點名右牆也改了。天花與地板不算一對（自己置中）；前後牆讓程式選的材料不一樣（後牆少一種）而沒配成的那一對，
    改前牆的範圍不碰後牆（那是人自己設的不同，Fable 審第 4 條）。"""
    fewer = {"mode": "search", "allowed": [item for item in WOOLS if item != THIN]}
    thin_range = {"porous_m": [0.05, 0.1]}
    design: Doc = {"schema_version": "aosr.zone_design.v1", "scheme_id": SYMMETRY,
                   "zones": {"y0": {"whole_wall": {**SEARCH, "ranges": {WOOL: NARROW, THIN: thin_range}}}, "yL": {"whole_wall": SEARCH}}}
    _prepare(tmp_path, design, symmetry_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SYMMETRY)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        expect(page.locator("#zone-symmetry-missed")).to_contain_text("兩區可調的範圍不一樣")
        _click_zone(page, "y0/whole_wall")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.2")
        _apply(page)
        zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
        assert zones["y0"]["whole_wall"]["ranges"] == {WOOL: {**NARROW, "porous_m": [0.05, 0.2]}, THIN: thin_range} == \
            zones["yL"]["whole_wall"]["ranges"]
        expect(page.locator("#zone-page-note")).to_contain_text("是左右對稱的另一半，範圍跟著寫成同一份")
        expect(page.locator("#zone-symmetry-pairs")).to_contain_text("配成 1 對")
        expect(page.locator("#zone-symmetry-missed")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []
    design["zones"] = {"y0": {"whole_wall": SEARCH}, "yL": {"whole_wall": fewer}}
    _prepare(tmp_path, design, symmetry_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SYMMETRY)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        expect(page.locator("#zone-symmetry-missed")).to_contain_text("兩區讓程式選的材料不一樣")
        _click_zone(page, "y0/whole_wall")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
        _apply(page)
        zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
        assert zones["y0"]["whole_wall"]["ranges"] == {WOOL: {"porous_m": [0.05, 0.1]}} and "ranges" not in zones["yL"]["whole_wall"]
        expect(page.locator("#zone-page-note")).not_to_contain_text("左右對稱的另一半")
        assert watched.page_errors == [] and watched.console_errors == []

# 控制組：沒動範圍的兩條路照第 1 支的前端（14963634 的 src/aosr/gui/static）跑一次存下來的設計檔，逐位釘住。
_CONTROL_PLAIN = (
    b'{"schema_version":"aosr.zone_design.v1","scheme_id":"zone-naming-sample","zones":{"yL":{"z1":{"mode"'
    b':"search","allowed":["glass_wool_48k","glass_wool_96k","none"],"max_depth_m":0.25},"z2":{"mode":"sea'
    b'rch","allowed":["glass_wool_48k","glass_wool_96k","none"],"max_depth_m":0.25},"z3":{"mode":"search",'
    b'"allowed":["glass_wool_48k","glass_wool_24k","none"]},"auto1":{"mode":"search","allowed":["glass_woo'
    b'l_48k","glass_wool_24k","none"]},"auto2":{"mode":"search","allowed":["glass_wool_48k","glass_wool_24'
    b'k","none"]}},"x0":{"whole_wall":{"mode":"search","allowed":["glass_wool_48k","glass_wool_24k","none"'
    b']}}},"original_scheme_id":null}')
_CONTROL_KEPT = (
    b'{"schema_version":"aosr.zone_design.v1","scheme_id":"zone-naming-sample","zones":{"yL":{"z1":{"mode"'
    b':"search","allowed":["glass_wool_48k","glass_wool_24k","glass_wool_96k","none"],"ranges":{"glass_woo'
    b'l_48k":{"porous_m":[0.05,0.1],"cavity_m":[0.0,0.15]}}},"z2":{"mode":"search","allowed":["glass_wool_'
    b'48k","glass_wool_24k","glass_wool_96k","none"]},"z3":{"mode":"search","allowed":["glass_wool_48k","g'
    b'lass_wool_24k","glass_wool_96k","none"],"max_depth_m":0.3},"auto1":{"mode":"search","allowed":["glas'
    b's_wool_48k","glass_wool_24k","glass_wool_96k","none"]},"auto2":{"mode":"search","allowed":["glass_wo'
    b'ol_48k","glass_wool_24k","glass_wool_96k","none"]}}},"original_scheme_id":null}')


# 先改前牆時，左牆沿用前牆①②的清單（#1871），同屬第一張卡。從第一張卡拿掉 96K 就動這三區。
_CONTROL_CARRIED = (
    b'{"schema_version":"aosr.zone_design.v1","scheme_id":"zone-naming-sample","zones":{"yL":{"z1":{"mode"'
    b':"search","allowed":["glass_wool_48k","none"],"max_depth_m":0.25},"z2":{"mode":"search","allowed":'
    b'["glass_wool_48k","none"],"max_depth_m":0.25},"z3":{"mode":"search","allowed":["glass_wool_48k",'
    b'"glass_wool_24k","glass_wool_96k","none"]},"auto1":{"mode":"search","allowed":["glass_wool_48k",'
    b'"glass_wool_24k","glass_wool_96k","none"]},"auto2":{"mode":"search","allowed":["glass_wool_48k",'
    b'"glass_wool_24k","glass_wool_96k","none"]}},"x0":{"whole_wall":{"mode":"search","allowed":'
    b'["glass_wool_48k","none"]}}},"original_scheme_id":null}')


@pytest.mark.parametrize("front_first", [True, False], ids=["front-then-left", "left-then-front"])
def test_control_without_touching_ranges_the_saved_design_is_byte_for_byte_part_one(
    tmp_path: Path, browser: Browser, front_first: bool,
) -> None:
    """先改前牆再改左牆的原流程、以及反過來改的流程，都比對整份設計檔。"""
    path = _prepare(tmp_path, _design())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        for wall in ("front", "left") if front_first else ("left", "front"):
            _control_edit_wall(page, wall)
        open_groups(page)
        page.locator("#zone-group-select").click()
        front = {"yL/z1", "yL/z2"} if front_first else {"yL/z3", "yL/auto1", "yL/auto2"}
        assert set((page.locator("#zone-panel").get_attribute("data-zones") or "").split()) == front | {"x0/whole_wall"}
        row_options(page, "glass_wool_96k")
        page.locator("#zone-panel-remove-glass_wool_96k").click()
        _apply(page)
        _close_and_save(page)
        assert watched.page_errors == [] and watched.console_errors == []
    assert path.read_bytes() == (_CONTROL_CARRIED if front_first else _CONTROL_PLAIN)


def _control_edit_wall(page: Page, wall: str) -> None:
    if wall == "front":
        _click_zone(page, "yL/z1")
        _click_zone(page, "yL/z2")
        page.locator("#zone-panel-mode-search").check()
        row_options(page, THIN)
        page.locator(f"#zone-panel-remove-{THIN}").click()
        page.locator("#zone-panel-depth").fill("250")
    else:
        _click_zone(page, "x0/whole_wall")
        page.locator("#zone-panel-mode-search").check()
    _apply(page)


def test_control_a_range_already_stored_survives_edits_elsewhere_byte_for_byte(tmp_path: Path, browser: Browser) -> None:
    """控制組：z1 存著自己的範圍，只改 z3 的最深（30 cm）就存檔：z1 那一份原封不動，整份逐位等於第 1 支的前端存出來的。"""
    path = _prepare(tmp_path, _design({"z1": {WOOL: NARROW}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-depth").fill("300")
        _apply(page)
        _close_and_save(page)
        assert watched.page_errors == [] and watched.console_errors == []
    assert path.read_bytes() == _CONTROL_KEPT


def test_when_the_range_check_cannot_reach_the_server_nothing_is_applied_and_the_page_is_not_left_locked(tmp_path: Path, browser: Browser) -> None:
    """套用前的限制檢查連不上（請求被中斷）：提示列說範圍沒檢查成、這次沒有套用，設計一個字都沒改；頁面沒被鎖著（還能再按套用），
    連線回來再按一次就套用進去。"""
    _prepare(tmp_path, _design())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        before = page.evaluate("() => JSON.stringify(zoneDesign)")
        _click_zone(page, "yL/z1")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("150")
        page.route("**/api/zone-limits", lambda route: route.abort())
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-page-note")).to_contain_text("範圍沒檢查成，這次沒有套用")
        assert page.evaluate("() => [document.querySelector('main').inert, document.getElementById('zone-page').inert]") == [False, False]
        assert page.evaluate("() => JSON.stringify(zoneDesign)") == before
        page.unroute("**/api/zone-limits")
        _apply(page)
        zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
        assert zones["yL"]["z1"]["ranges"] == {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.0, 0.15]}}
        assert watched.page_errors == []


# ───── 修補 1（審查第 1 輪 S1～S7）：每一處判斷各一題 ─────

def _fake_limits(page: Page, answer: Doc) -> None:
    """套用前那一次限制檢查改回考卷編的回覆（只這一次；之後的照常交伺服器判）。回覆的形狀照 ``zone_limits.py``。
    認的是請求本身：套用前那一次（``rangesPass``）不要候選列；背景重判（改了東西順手問）帶 ``include_candidate_rows``，
    照常交伺服器——不准它剛好先出去、把考卷編的這一份拿走（#1435）。"""
    body = json.dumps(answer, ensure_ascii=False)
    used: list[Route] = []

    def answer_once(route: Route) -> None:
        if used or "include_candidate_rows" in (route.request.post_data_json or {}):
            route.fallback()
            return
        used.append(route)
        route.fulfill(status=200, content_type="application/json", body=body)

    page.route("**/api/zone-limits", answer_once)


def _retype(page: Page, selector: str, text: str) -> None:
    """同一格重打一次（改了任何一格，上一次被擋的那一句才拿掉）。"""
    page.locator(selector).fill("")
    page.locator(selector).fill(text)


def test_the_apply_check_needs_a_checked_answer_with_no_design_red_and_ignores_reds_that_are_not_about_ranges(
        tmp_path: Path, browser: Browser) -> None:
    """套用前的限制檢查（``rangesPass``）三種回覆，每一種都是考卷編的、形狀照伺服器：
    ①不是「查過了」（status room，房間讀不出來）：提示列寫範圍沒檢查成、這次沒有套用，設計一個字都沒改（S1）；
    ②查過了、整份設計層級有一條紅（材料庫讀不進來，範圍根本沒判）：那一句寫在小框、不套用（S2）；
    ③查過了、選中的區有一條紅但不是範圍那幾條（最深放不下）：不擋範圍，照樣套用、寫進去（S7）。"""
    _prepare(tmp_path, _design())
    high = _cell_id(WOOL, "cavity", "high")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        before = page.evaluate("() => JSON.stringify(zoneDesign)")
        _click_zone(page, "yL/z1")
        row_options(page, WOOL)
        page.locator(f"#zone-panel-range-toggle-{WOOL}").click()
        page.locator(high).fill("150")
        _fake_limits(page, {"status": "room", "message": "考卷編的：房間尺寸讀不出來", "zones": {}, "walls": {}, "caps": {},
                            "red": 0, "refusals": []})
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-page-note")).to_have_text("範圍沒檢查成，這次沒有套用：考卷編的：房間尺寸讀不出來")
        expect(page.locator("#zone-panel")).to_be_visible()
        assert page.evaluate("() => JSON.stringify(zoneDesign)") == before

        _fake_limits(page, {"status": "checked", "zones": {}, "walls": {}, "caps": {}, "red": 1, "refusals": [],
                            "design": [{"code": "materials_unreadable", "level": "red", "text": "考卷編的：材料庫讀不進來"}]})
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-panel-problem")).to_have_text("考卷編的：材料庫讀不進來")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        assert page.evaluate("() => JSON.stringify(zoneDesign)") == before

        _retype(page, high, "150")
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        _fake_limits(page, {"status": "checked", "design": [], "walls": {}, "caps": {}, "red": 1, "refusals": [],
                            "zones": {"yL": {"z1": [{"code": "depth_over", "level": "red", "text": "考卷編的：這一區的最深放不下"}]}}})
        # 套用要走完檢查、寫材料（伺服器真的在算）、整頁重畫才關小框：等寫材料那一次回來了再看，不拿 5 秒去賭（#1435）。
        with page.expect_response(lambda response: response.url.endswith("/api/zone-material/batch")):
            page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-panel")).to_have_count(0)
        _settled(page)
        zones = cast(dict[str, dict[str, Doc]], page.evaluate("() => zoneDesign.zones"))
        assert zones["yL"]["z1"] == {**SEARCH, "ranges": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.0, 0.15]}}}
        assert watched.page_errors == [] and watched.console_errors == []


def test_cells_that_are_negative_or_not_numbers_are_refused_on_the_spot(tmp_path: Path, browser: Browser) -> None:
    """空腔打負數（-5）：當場寫「要填 0 以上的數字（毫米）」、不能套用（S3）。各區不同、兩格空著時打「.」（不成數字，
    格子讀起來是空的）：照樣算改了——只打一格寫要兩格都填，兩格都打寫要填數字；不會被當成沒動而放行。"""
    _prepare(tmp_path, _design({"z1": {WOOL: NARROW}, "z2": {WOOL: SHALLOW}}))
    low, high = _cell_id(WOOL, "cavity", "low"), _cell_id(WOOL, "cavity", "high")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        row_options(page, WOOL)
        page.locator(f"#zone-panel-range-toggle-{WOOL}").click()
        page.locator(low).fill("-50")
        expect(page.locator("#zone-panel-problem")).to_have_text("48K 玻璃棉的空腔要填 0 以上的數字（毫米）")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        page.locator("#zone-panel-cancel").click()
        _click_zone(page, "yL/z1")
        _click_zone(page, "yL/z2")
        row_options(page, WOOL)
        page.locator(f"#zone-panel-range-toggle-{WOOL}").click()
        expect(page.locator(low)).to_have_value("")
        page.locator(low).focus()
        page.keyboard.type(".")
        assert page.locator(low).evaluate("cell => cell.validity.badInput")
        expect(page.locator("#zone-panel-problem")).to_have_text("48K 玻璃棉的空腔：各區不同，要改就「從」「到」兩格都填")
        page.locator(high).focus()
        page.keyboard.type(".")
        expect(page.locator("#zone-panel-problem")).to_have_text("48K 玻璃棉的空腔要填 0 以上的數字（毫米）")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_late_limits_answer_redraws_the_page_but_keeps_the_cursor_in_the_range_cell(tmp_path: Path, browser: Browser) -> None:
    """正在空腔格子打字時晚到的限制檢查把整頁重畫（那一格換成新的元件）：焦點回到同一格、打的字還在（S4）。"""
    _prepare(tmp_path, _design())
    high = _cell_id(WOOL, "cavity", "high")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        row_options(page, WOOL)
        page.locator(f"#zone-panel-range-toggle-{WOOL}").click()
        page.locator(high).fill("10")
        page.locator(high).evaluate("cell => { cell.dataset.old = 'yes'; }")
        with page.expect_response("**/api/zone-limits"):
            page.evaluate("() => refreshZoneLimits()")
        _settled(page)
        assert page.locator(high).evaluate("cell => cell.dataset.old === undefined")   # 真的換成重畫後的新元件
        expect(page.locator(high)).to_be_focused()
        expect(page.locator(high)).to_have_value("10")
        assert watched.page_errors == [] and watched.console_errors == []


def test_when_ranges_split_the_rule_group_no_card_claims_the_zones_that_follow_the_rule(tmp_path: Path, browser: Browser) -> None:
    """最佳化材料的 14 區同一份清單：清單上一列。右牆六區有自己的範圍時拆成兩列：哪一列都照自己管的那幾區點名、寫幾區，
    兩列合起來就是原來那 14 區，沒有一列把別列的區也算進去（S5）。"""
    plain, split = tmp_path / "plain", tmp_path / "split"
    plain.mkdir()
    split.mkdir()
    _prepare(plain, SAMPLE_DESIGN)
    ranged = copy.deepcopy(SAMPLE_DESIGN)
    for key in (f"auto{n}" for n in range(1, 7)):
        cast(dict[str, dict[str, Doc]], ranged["zones"])["xL"][key] = {**SEARCH, "ranges": {WOOL: NARROW}}
    _prepare(split, ranged)
    whole: set[str] = set()
    for folder in (plain, split):
        with _serve(folder) as base, _open(browser, base) as watched:
            page = watched.page
            _open_overview(page)
            open_groups(page)
            rows = [cast(list[str], row) for row in page.locator("#zone-slot .zv-search-group .zv-method-row").evaluate_all(
                "rows => rows.map(row => [row.dataset.zones, row.querySelector('.zv-where').textContent, row.querySelector('.zv-row-count').textContent])")]
            assert all(count == f"{len(zones.split())} 區" for zones, _, count in rows), rows
            shared = [set(zones.split()) for zones, _, _ in rows if "y0/auto1" not in zones.split()]  # 清單本來就不一樣的那一區另外一列
            if folder is plain:
                assert len(shared) == 1 and len(shared[0]) == 14, rows
                whole = shared[0]
            else:
                right = {f"xL/auto{n}" for n in range(1, 7)}
                expect(page.locator("#zone-list [data-ranged]")).to_have_count(1)
                assert len(shared) == 2 and right in shared and shared[0] | shared[1] == whole and not shared[0] & shared[1], rows
                assert [where for zones, where, _ in rows if set(zones.split()) == right] == ["B 右牆整面"], rows
            assert watched.page_errors == [] and watched.console_errors == []


def test_narrowing_only_the_wool_thickness_writes_no_cavity(tmp_path: Path, browser: Browser) -> None:
    """只改 48K 的棉厚（5～10 cm）、空腔沒動：那一區只寫 ``porous_m``，沒有 ``cavity_m``（照材料頁）（S6）。"""
    _prepare(tmp_path, _design())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
        _apply(page)
        _close_and_save(page)
        assert watched.page_errors == [] and watched.console_errors == []
    zones, _ = _stored(tmp_path)
    assert zones["yL"]["z3"] == {**SEARCH, "ranges": {WOOL: {"porous_m": [0.05, 0.1]}}}


_HOLD = "**/api/zone-limits"
# 焦點足跡（只記、不改頁面的行為）：游標離開「這間房貼什麼」小框裡的一格時記下去了哪裡，正有焦點的那一格被哪一段程式拆掉時記下
# 那一段的呼叫堆疊。雲端偶發「重畫後焦點沒回到新畫的那一格」（#1473 b279e5c7、#1483 b7b52201 shard-d），本機八十次重現不出來：
# 下次紅的時候失敗訊息直接帶出是哪一條路把焦點拿走、沒放回去。
_FOCUS_TRAIL = """() => {
  if (window.focusTrail) return;
  window.focusTrail = [];
  const note = (what, node, now) => window.focusTrail.push(
      `${what} ${node.id} → ${now?.id || now?.tagName || '（無）'} @ ${new Error().stack.split('\\n').slice(3, 8).map(line => line.trim()).join(' < ')}`);
  document.addEventListener('focusout', event => {
    if (event.target.id?.startsWith('zone-panel-')) note('離開', event.target, event.relatedTarget);
  }, true);
  for (const [owner, names] of [[Element.prototype, ['replaceChildren', 'replaceWith', 'remove']], [Node.prototype, ['removeChild', 'replaceChild']]])
    for (const name of names) {
      const original = owner[name];
      owner[name] = function (...args) {
        const before = document.activeElement;
        const out = original.apply(this, args);
        if (before?.id?.startsWith('zone-panel-') && !before.isConnected) note(`拆掉（${name}）`, before, document.activeElement);
        return out;
      };
    }
}"""


def _late_verdict_redraws(page: Page, box: str, enter: Callable[[], None]) -> None:
    """一次限制判決卡在路上的時候 ``enter``（游標進 ``box`` 那一格、做完該做的），再放行、等判決落地；回來前核過整頁真的重畫了
    （那一格換成新畫的一個）而且焦點還在那一格。焦點不在時，失敗訊息附上焦點足跡（_FOCUS_TRAIL）與那一刻焦點在誰身上。"""
    page.evaluate(_FOCUS_TRAIL)
    held: list[Route] = []
    page.route(_HOLD, lambda route: held.append(route))
    with page.expect_request(_HOLD):
        page.evaluate("() => { refreshZoneLimits(); }")       # 例如前一步套用之後那一次，回覆還在路上
    enter()
    old = page.locator(box).element_handle()
    with page.expect_response(_HOLD):
        held[0].continue_()
    _release(held[1:])  # 攔截一直開著，拿掉 route 不會順手放掉後面又扣到的（test_gui_browser._open）
    page.unroute(_HOLD)
    page.wait_for_function("zoneLimitsShown === zoneLimitsGeneration")
    assert not old.evaluate("node => node.isConnected")
    try:
        expect(page.locator(box)).to_be_focused()
    except AssertionError as error:
        where = page.evaluate("""() => [document.activeElement?.id || document.activeElement?.tagName, document.hasFocus(),
            window.focusTrail.slice(-12)]""")
        raise AssertionError(f"焦點沒回到 {box}：此刻在 {where[0]}（文件有焦點：{where[1]}）；足跡：{where[2]}") from error


def _tab_into(page: Page, box: str) -> None:
    """Tab 進那一格（瀏覽器把整格反白）：先把焦點放到它前面一個停得住的東西，再按 Tab。"""
    page.locator(box).focus()
    page.keyboard.press("Shift+Tab")
    page.keyboard.press("Tab")
    expect(page.locator(box)).to_be_focused()


def _depth_design() -> Doc:
    design = _design()
    cast(dict[str, dict[str, Doc]], design["zones"])["yL"]["z2"] = {**SEARCH, "max_depth_m": 0.125}
    return design


def test_a_verdict_landing_after_entering_the_deepest_box_never_glues_the_typed_number_onto_the_old_one(tmp_path: Path, browser: Browser) -> None:
    """#1231 修補 1：「最深」原本 12.5，Tab 進去（整格反白）、還沒打字，限制判決晚到重畫整頁、焦點放回新畫的那一格：
    那一格要跟進去的時候一樣整格反白，打 20 是換掉舊值。反白沒了就黏成 12.520——合法的數字，伺服器不擋，會套用成錯的深度上限。"""
    _prepare(tmp_path, _depth_design())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        _click_zone(page, "yL/z2")
        expect(page.locator("#zone-panel-depth")).to_have_value("125")
        _late_verdict_redraws(page, "#zone-panel-depth", lambda: _tab_into(page, "#zone-panel-depth"))
        page.keyboard.type("200")
        expect(page.locator("#zone-panel-depth")).to_have_value("200")
        _apply(page)
        assert page.evaluate("zoneDesign.zones.yL.z2.max_depth_m") == 0.2
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_verdict_landing_after_entering_a_cavity_box_never_glues_the_typed_number_onto_the_old_one(tmp_path: Path, browser: Browser) -> None:
    """#1231 修補 1：範圍格同一件事。48K 空腔「到」原本 25，Tab 進去還沒打字，判決晚到重畫：打 15 是換掉舊值，不是黏成 2515。"""
    _prepare(tmp_path, _design())
    box = _cell_id(WOOL, "cavity", "high")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        _click_zone(page, "yL/z2")
        row_options(page, WOOL)
        page.locator(f"#zone-panel-range-toggle-{WOOL}").click()
        expect(page.locator(box)).to_have_value("250")
        _late_verdict_redraws(page, box, lambda: _tab_into(page, box))
        page.keyboard.type("150")
        expect(page.locator(box)).to_have_value("150")
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_verdict_landing_mid_typing_keeps_the_half_typed_number_and_the_next_key_goes_after_it(tmp_path: Path, browser: Browser) -> None:
    """對照（#1231 修補 1）：打到一半判決晚到重畫，打的字留著、接著打的字接在後面，不准整格反白把它換掉。
    「最深」清空後打 2、重畫、再打 0 → 20；空腔「到」同樣打 1、重畫、再打 5 → 15。"""
    _prepare(tmp_path, _depth_design())
    cavity = _cell_id(WOOL, "cavity", "high")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        _click_zone(page, "yL/z2")
        row_options(page, WOOL)
        page.locator(f"#zone-panel-range-toggle-{WOOL}").click()
        for box, first, second, whole in (("#zone-panel-depth", "2", "0", "20"), (cavity, "1", "5", "15")):
            def half(box: str = box, first: str = first) -> None:
                _tab_into(page, box)
                page.keyboard.type(first)          # 整格反白著打：換掉舊值，格子裡只剩這一個字
                expect(page.locator(box)).to_have_value(first)
            _late_verdict_redraws(page, box, half)
            expect(page.locator(box)).to_have_value(first)
            page.keyboard.type(second)
            expect(page.locator(box)).to_have_value(whole)
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_range_typed_equal_to_a_material_page_another_tab_since_widened_is_kept(tmp_path: Path, browser: Browser) -> None:
    """Astra 補審 #1225-1（12-01）：z1 自己收窄到空腔 0～15 cm；小框把空腔改成 25（這一頁打開時材料頁的上限），
    可是另一個分頁剛把材料頁上限放寬到 30。修前拿打開時的 25 判「跟材料頁一樣」、把 z1 的範圍拿掉，搜尋實際照 30 跑。
    現在套用前重讀材料庫：材料頁變了就這一次不套用、明講，再按一次寫下 25（跟材料頁現在的 30 不同）。
    另一個分頁改材料頁用攔回覆演（內建那筆在材料頁改不了，換個名字存的那一筆同一回事）。"""
    _prepare(tmp_path, _design({"z1": {WOOL: NARROW}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.2")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("250")

        def widened(route: Route) -> None:
            answer = route.fetch()
            data = answer.json()
            for row in data["materials"]:
                if row["entry"]["id"] == WOOL:
                    row["entry"]["cavity"]["range_m"] = [0.0, 0.3]
            route.fulfill(response=answer, json=data)

        page.route("**/api/materials", widened)
        page.locator("#zone-panel-apply").click()
        _settled(page)
        expect(page.locator("#zone-panel")).to_have_count(1)
        expect(page.locator("#zone-page")).to_contain_text("材料頁剛改過")
        expect(page.locator(_cell_id(WOOL, "cavity", "high"))).to_have_value("250")
        _apply(page)
        _close_and_save(page)
        assert watched.page_errors == [] and watched.console_errors == []
    zones, _ = _stored(tmp_path)
    assert zones["yL"]["z1"] == {**SEARCH, "ranges": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.0, 0.25]}}}


def test_depth_refusal_footer_calls_the_zone_by_its_visible_name(tmp_path: Path, browser: Browser) -> None:
    design = _design({"z1": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.08, 0.15]}}})
    cast(dict[str, dict[str, Doc]], design["zones"])["yL"]["z1"]["max_depth_m"] = 0.12
    _prepare(tmp_path, design)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        in_step(page, "#elevation-wall-yL").click()
        footer = page.locator("#check-limits")
        expect(footer).to_be_visible()
        reason = re.compile(r"A-1.*深度上限 120 mm.*最淺排法 130 mm.*請調小範圍的下限或放寬上限")
        for attribute in ("title", "aria-label"):
            expect(footer).to_have_attribute(attribute, reason)
            expect(footer).not_to_have_attribute(attribute, re.compile(r"\bz1\b"))
