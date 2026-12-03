"""真瀏覽器考「這間房貼什麼」那一頁跟可調範圍有關的邊界（#1468 分區 P3）：新的區預設帶哪一份清單、範圍格子打負數與反向、
代號撞到 JavaScript 物件內建名字。

資料全是考卷自己編的：區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，前牆 yL 五區、後牆 y0、左牆 x0 整面一區）、
合成材料庫（``_sample_material_library``）；可調的玻璃棉是產品內建那幾筆（48K 棉厚 5、10、20 cm，空腔 0～25 cm）。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, expect
from pydantic import TypeAdapter

from aosr.materials.library import LibraryEntry, dump_user_library

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._zone_material_steps import open_groups, wait_candidates_shown
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine._zone_naming_room import ZONE_NAMING_LIBRARY
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _open_overview, _prepare, _settled
from tests.engine.test_gui_zone_range_browser import _cell, _design, _prepare as _prepare_front

Doc = dict[str, object]
WOOL, THIN = "glass_wool_48k", "glass_wool_24k"


def _ranged(cavity_high_m: float) -> Doc:
    """48K＋不貼、自己收窄過空腔的一區（每一區上限不同，清單卡拆成一區一張）。"""
    return {"mode": "search", "allowed": [WOOL, "none"], "ranges": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.0, cavity_high_m]}}}


def test_a_zone_newly_handed_to_the_program_starts_from_the_list_most_zones_use_before_splitting_by_range(
        tmp_path: Path, browser: Browser) -> None:
    """#1225-a（Astra 補審 #1225 第 2 條）：其他牆面不貼；前牆三區「48K＋不貼」各自收窄了不同的空腔，後牆兩區「24K＋不貼」沒寫範圍。
    清單卡照範圍拆成四張（48K 三張各一區、24K 一張兩區）。左牆整面改成最佳化材料：新的區從最多區用的那一份清單起，
    是 48K 那一份（三區），不是拆開後最大那一張卡的 24K（修前拿卡比，兩區那張贏）。"""
    _prepare(tmp_path, {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE, "left_right_symmetry": "off", "zones": {
        "yL": {"z3": _ranged(0.1), "auto1": _ranged(0.15), "auto2": _ranged(0.2)},
        "y0": dict.fromkeys(("auto2", "auto3"), {"mode": "search", "allowed": [THIN, "none"]})}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        expect(page.locator("#zone-page .zv-search-group")).to_have_count(4)
        _click_zone(page, "x0/whole_wall")
        page.locator("#zone-panel-mode-search").check()
        wait_candidates_shown(page)
        expect(page.locator(f"#zone-panel-row-{WOOL}")).to_have_count(1)
        expect(page.locator(f"#zone-panel-row-{THIN}")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []


def test_cavity_cells_are_judged_on_the_typed_numbers_before_rounding_to_millimetres(tmp_path: Path, browser: Browser) -> None:
    """#1225-b（Astra 補審 #1225 第 3 條，負數與反向那一半）：空腔「從」打 -0.04（公分）：當場寫要填 0 以上的數字、不能套用
    （修前先捨到公釐變成 -0，-0 不算小於 0，放行）。「從」10.04、「到」10.01：當場寫「從」要不大於「到」
    （修前兩格都捨成 10 公分，放行）。"""
    _prepare_front(tmp_path, _design())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        problem = page.locator("#zone-panel-problem")
        page.locator(_cell(page, WOOL, "cavity", "low")).fill("-0.04")
        expect(problem).to_have_text("48K 玻璃棉的空腔要填 0 以上的數字（公分）")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        page.locator(_cell(page, WOOL, "cavity", "low")).fill("10.04")
        expect(problem).to_be_hidden()
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("10.01")
        expect(problem).to_have_text("48K 玻璃棉的空腔：「從」要不大於「到」")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        assert watched.page_errors == [] and watched.console_errors == []


def test_typing_one_cavity_cell_equal_to_the_other_untouched_non_whole_centimetre_cell_can_be_applied(
        tmp_path: Path, browser: Browser) -> None:
    """#1468 分區 P3 M1（#1225-b 修法帶出來的誤擋）：前牆 z1 存的空腔是 0～2.2 cm、z2 是 1.4～25 cm（考卷編的數字）。
    z1 只在「從」打 2.2、z2 只在「到」打 1.4（跟沒動的那一格一樣）：都不跳「從」要不大於「到」、套用鈕亮著，套用後寫進那一區
    （修前打的那一格是公分換公尺沒捨入、沒動的那一格是存的原數，2.2／100 比 0.022 多一個浮點尾數、1.4／100 比 0.014 少一個，被擋）。"""
    narrowed: dict[str, Doc] = {"z1": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.0, 0.022]}},
                "z2": {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0.014, 0.25]}}}
    _prepare_front(tmp_path, _design(narrowed))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        for zone, end, typed, written in (("z1", "low", "2.2", [0.022, 0.022]), ("z2", "high", "1.4", [0.014, 0.014])):
            _click_zone(page, f"yL/{zone}")
            page.locator(_cell(page, WOOL, "cavity", end)).fill(typed)
            expect(page.locator("#zone-panel-problem")).to_be_hidden()
            expect(page.locator("#zone-panel-apply")).to_be_enabled()
            page.locator("#zone-panel-apply").click()
            _settled(page)
            expect(page.locator("#zone-panel")).to_have_count(0)
            assert page.evaluate(f"() => zoneDesign.zones.yL.{zone}.ranges.{WOOL}.cavity_m") == written
        assert watched.page_errors == [] and watched.console_errors == []


# 考卷自編的一筆可調棉，代號剛好是 JavaScript 每個物件都有的內建名字（材料庫收這種代號）。數字是編的。
CONSTRUCTOR: Doc = {
    "id": "constructor", "label": "自編可調棉（代號 constructor）", "provenance": "literature",
    "source": "考卷自己編的數字，不是實測也不是文獻", "links": [], "notes": [], "kind": "optimizable",
    "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 9000.0, "flow_resistivity_source": "catalog",
               "model": "komatsu", "material_class": "fibrous"},
    "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.1], "initial_m": 0.05},
    "cavity": {"adjustable": True, "range_m": [0.0, 0.12], "choices_m": None, "initial_m": 0.035},
    "max_total_depth_m": 0.25, "suggested_total_depth_m": 0.11, "preset_members": [], "template_preset": None}


def test_a_tunable_material_whose_id_is_constructor_gets_its_range_cells_and_the_range_is_written(
        tmp_path: Path, browser: Browser) -> None:
    """#1225-c（Astra 補審 #1225 第 4 條）：可調棉的代號叫 constructor、有兩種棉厚。選清單裡有它的那一區：範圍那一列照常畫出棉厚兩個下拉、
    空腔兩格（修前草稿查 constructor 拿到物件內建的建構函式，畫那一列丟錯、整個小框出不來）；空腔改到 10 cm 套用，寫進那一區。"""
    _prepare(tmp_path, {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE,
                        "zones": {"yL": {"z1": {"mode": "search", "allowed": ["constructor", "none"]}}}})
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    entries = adapter.validate_python([*ZONE_NAMING_LIBRARY, *SAMPLE_USER_ENTRIES, CONSTRUCTOR])
    (tmp_path / "materials.json").write_text(dump_user_library(entries), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        expect(page.locator("#zone-panel-row-constructor")).to_have_count(1)
        low = page.locator(_cell(page, "constructor", "porous", "low"))
        assert low.locator("option").evaluate_all("items => items.map(item => item.value)") == ["0.05", "0.1"]
        page.locator(_cell(page, "constructor", "cavity", "high")).fill("10")
        expect(page.locator("#zone-panel-problem")).to_be_hidden()
        page.locator("#zone-panel-apply").click()
        _settled(page)
        expect(page.locator("#zone-panel")).to_have_count(0)
        assert page.evaluate("() => zoneDesign.zones.yL.z1.ranges.constructor.cavity_m") == [0, 0.1]
        expect(page.locator("#zone-page-broken")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []
