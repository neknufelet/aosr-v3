"""真瀏覽器考「這間房貼什麼」那一頁（#1176 第 C 支）的推法與看到什麼：「其他牆面」那條規則怎麼從各區推，以及打開那一頁
看到什麼（照畫面按、比存檔的那幾題在 ``test_gui_zone_overview_tasks_browser``）。

推法（``zone_rules.js`` 的純函式，在頁面裡餵手造的區）：出現最多次的做法是規則、平手取最先出現的（跨牆照交進來的順序）、
指定材料不同的材料算不同的做法、沒貼東西的指定材料跟不貼算同一個做法、最佳化材料的清單當集合比；清單卡列哪一份、哪幾區「另外選」。

畫面用區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，數字是考卷自己編的；前牆是 yL、後牆 y0、左牆 x0
整面一區、右牆 xL 有門有窗）：一題照存檔原樣打開（沒有設計檔，每一區都是指定材料），一題配一份考卷自己寫的設計檔
（其他牆面最佳化材料、前牆兩塊照舊、後牆一區清單不一樣、左牆不貼、天花一區最佳化材料）。比的是具名的區，不是數量。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._input_page_steps import open_zone_page, wait_settled
from tests.engine._zone_material_steps import open_groups
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_tally_room import CASES, NAME as TALLY_NAME, Case, folded_numbers
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME, write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine._input_step import in_step, show_step

SAMPLE = "zone-naming-sample"
WOOLS = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"]
SHORT = ["glass_wool_48k", "none"]
SEARCH = {"mode": "search", "allowed": WOOLS}
# 考卷自己寫的設計檔：沒列到的區照設計檔的規矩當指定材料（前牆 z1、z2，右牆的門與窗，天花其餘、地板）。
SAMPLE_DESIGN: dict[str, object] = {
    "schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE,
    "zones": {
        "yL": {"z3": SEARCH, "auto1": SEARCH, "auto2": SEARCH},
        "y0": {"z1": SEARCH, "auto2": SEARCH, "auto3": SEARCH, "auto4": SEARCH, "auto1": {"mode": "search", "allowed": SHORT}},
        "xL": {f"auto{n}": SEARCH for n in range(1, 7)},
        "x0": {"whole_wall": {"mode": "keep_original"}},
        "ceiling": {"z1": SEARCH},
    },
}
_RULES = """zones => { const found = inferOtherWalls(zones);
    return {rule: found.rule && {mode: found.rule.mode, zones: found.rule.zones.map(zone => zone.name)},
            special: found.special.map(group => ({mode: group.mode, zones: group.zones.map(zone => zone.name)}))}; }"""
_LIST = """([zones, ruleKey]) => { const list = zoneSearchList(zones, ruleKey);
    return {zones: list.zones.map(zone => zone.name), common: list.common && list.common.zones.map(zone => zone.name),
            different: list.different.map(zone => zone.name)}; }"""
# 圖上每一區畫成哪一種：「牆/區代號」→ search／fixed／still／opening。
_SHOWN = """() => Object.fromEntries([...document.querySelectorAll('#zone-map [data-zone]')].map(zone =>
    [`${zone.dataset.wall}/${zone.dataset.zone}`, zone.dataset.shown]))"""
_GROUPS = """() => [...document.querySelectorAll('#zone-special .zv-group')].map(group =>
    ({zones: group.dataset.zones.split(' '), what: group.querySelector('.zv-what').textContent}))"""
_STATE = "() => JSON.stringify([zoneDesign, scheme])"


def _zone(name: str, mode: str, *, allowed: list[str] | None = None, fixed: str = "") -> dict[str, object]:
    return {"name": name, "mode": mode, "allowed": allowed, "fixed": fixed}


def _rules(page: Page, zones: list[dict[str, object]]) -> dict[str, object]:
    return cast(dict[str, object], page.evaluate(_RULES, zones))


def _open_overview(page: Page) -> None:
    _open_scheme(page, SAMPLE)
    open_zone_page(page)


def _shown(page: Page, kind: str) -> set[str]:
    return {name for name, shown in cast(dict[str, str], page.evaluate(_SHOWN)).items() if shown == kind}


def _dataset_zones(page: Page, selector: str) -> set[str]:
    return set(cast(str, page.locator(selector).get_attribute("data-zones")).split())


def test_the_method_most_wall_zones_share_is_the_rule_and_the_rest_are_listed_apart(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        # 最佳化材料的清單當集合比：順序不同、寫了兩次都算同一種。
        found = _rules(page, [
            _zone("前1", "fixed", fixed="library:a"), _zone("前2", "search", allowed=["x", "y"]), _zone("前3", "keep_original"),
            _zone("後1", "search", allowed=["y", "x"]), _zone("後2", "keep_original"), _zone("左1", "search", allowed=["x", "y", "x"])])
        assert found == {"rule": {"mode": "search", "zones": ["前2", "後1", "左1"]},
                         "special": [{"mode": "fixed", "zones": ["前1"]}, {"mode": "keep_original", "zones": ["前3", "後2"]}]}
        # 清單不一樣就是不一樣的做法（各區清單不同時，少數那幾區算另外指定）。
        found = _rules(page, [_zone("前1", "search", allowed=["x", "y"]), _zone("前2", "search", allowed=["x"]),
                              _zone("後1", "search", allowed=["x", "y"])])
        assert found == {"rule": {"mode": "search", "zones": ["前1", "後1"]}, "special": [{"mode": "search", "zones": ["前2"]}]}
        assert _rules(page, []) == {"rule": None, "special": []}
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_tie_goes_to_the_method_that_appears_first_across_walls(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        keep_first = [_zone("前1", "keep_original"), _zone("前2", "search", allowed=["x"]),
                      _zone("後1", "search", allowed=["x"]), _zone("後2", "keep_original")]
        assert _rules(page, keep_first) == {"rule": {"mode": "keep_original", "zones": ["前1", "後2"]},
                                            "special": [{"mode": "search", "zones": ["前2", "後1"]}]}
        # 同樣四區、前牆兩區對調：先出現的換成最佳化材料，規則跟著換。
        search_first = [keep_first[1], keep_first[0], keep_first[2], keep_first[3]]
        assert _rules(page, search_first) == {"rule": {"mode": "search", "zones": ["前2", "後1"]},
                                              "special": [{"mode": "keep_original", "zones": ["前1", "後2"]}]}
        # 三種各兩區：還是最先出現的那一種。
        three = [_zone("前1", "fixed", fixed="library:a"), _zone("前2", "keep_original"), _zone("後1", "search", allowed=["x"]),
                 _zone("後2", "search", allowed=["x"]), _zone("左1", "keep_original"), _zone("右1", "fixed", fixed="library:a")]
        assert cast(dict[str, dict[str, object]], _rules(page, three))["rule"] == {"mode": "fixed", "zones": ["前1", "右1"]}
        assert watched.page_errors == [] and watched.console_errors == []


def test_fixed_zones_with_different_materials_are_different_methods(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        # 指定材料 a 兩區、指定材料 b 兩區、不貼三區：不分材料的話指定材料有四區會變成規則。
        found = _rules(page, [
            _zone("前1", "fixed", fixed="library:a"), _zone("前2", "fixed", fixed="library:b"), _zone("後1", "keep_original"),
            _zone("後2", "fixed", fixed="library:a"), _zone("左1", "keep_original"), _zone("右1", "fixed", fixed="library:b"),
            _zone("右2", "keep_original")])
        assert found == {"rule": {"mode": "keep_original", "zones": ["後1", "左1", "右2"]},
                         "special": [{"mode": "fixed", "zones": ["前1", "後2"]}, {"mode": "fixed", "zones": ["前2", "右1"]}]}
        # 是哪一種：材料庫認得就是那一筆；認不到，貼上去的比那幾層（鍵的順序、值是 null 的鍵不算），沒貼的比整份。
        wool = {"kind": "porous", "thickness_m": 0.03, "flow_resistivity_pa_s_m2": 9100.0}
        same = {"flow_resistivity_pa_s_m2": 9100.0, "thickness_m": 0.03, "kind": "porous", "note": None}
        thicker = wool | {"thickness_m": 0.06}
        bare = {"kind": "constant_impedance", "impedance_pa_s_m": 51000.0}
        on = {"kind": "mounted_on_wall", "wall": bare}
        identity = "([material, id]) => zoneFixedIdentity(material, id)"
        assert page.evaluate(identity, [on | {"layers": [wool]}, "sample_entry"]) == "library:sample_entry"
        layered = page.evaluate(identity, [on | {"layers": [wool]}, None])
        assert layered == page.evaluate(identity, [on | {"layers": [same]}, None])
        assert layered != page.evaluate(identity, [on | {"layers": [thicker]}, None])
        # 同樣幾層貼在不一樣的原牆上還是同一種；沒貼東西的跟貼了的不同。
        assert layered == page.evaluate(identity, [on | {"layers": [wool], "wall": bare | {"impedance_pa_s_m": 62000.0}}, None])
        assert page.evaluate(identity, [bare, None]) != layered
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_fixed_zone_with_nothing_pasted_counts_as_keep_original(tmp_path: Path, browser: Browser) -> None:
    """設計檔沒列到的區照規矩是指定材料，可是上面什麼都沒貼（材料就是原牆原樣）：跟「沒圈，用初始材質」同一個做法。
    兩區沒貼的指定材料＋一區不貼＝三區，贏過兩區最佳化材料；分開算的話是 2:2:1，規則會變成最先出現的那一種。"""
    _write(tmp_path, ZONE_NAMING_SCHEME)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        identity = "([material, id]) => zoneFixedIdentity(material, id)"
        wall = page.evaluate(identity, [{"kind": "constant_impedance", "impedance_pa_s_m": 51000.0}, None])
        other = page.evaluate(identity, [{"kind": "constant_impedance", "impedance_pa_s_m": 62000.0}, None])
        zones = [_zone("前1", "search", allowed=["x"]), _zone("前2", "fixed", fixed=wall), _zone("後1", "search", allowed=["x"]),
                 _zone("後2", "keep_original"), _zone("左1", "fixed", fixed=other), _zone("右1", "fixed", fixed="library:a")]
        assert _rules(page, zones) == {"rule": {"mode": "keep_original", "zones": ["前2", "後2", "左1"]},
                                       "special": [{"mode": "search", "zones": ["前1", "後1"]}, {"mode": "fixed", "zones": ["右1"]}]}
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_list_card_shows_one_list_and_names_the_zones_that_chose_differently(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        zones = [_zone("前1", "search", allowed=["x"]), _zone("前2", "keep_original"), _zone("後1", "search", allowed=["x", "y"]),
                 _zone("後2", "search", allowed=["y", "x"]), _zone("天花1", "search", allowed=["x", "y"]), _zone("右1", "fixed", fixed="library:a")]
        # 沒有規則可靠：列最多區用的那一份，其餘「另外選」。
        assert page.evaluate(_LIST, [zones, "keep_original"]) == {
            "zones": ["前1", "後1", "後2", "天花1"], "common": ["後1", "後2", "天花1"], "different": ["前1"]}
        # 規則本身是最佳化材料：列規則那一份，就算別份的區比較多。
        assert page.evaluate(_LIST, [zones, "search:x"]) == {
            "zones": ["前1", "後1", "後2", "天花1"], "common": ["前1"], "different": ["後1", "後2", "天花1"]}
        # 兩份一樣多：最先出現的那一份。
        tie = [_zone("前1", "search", allowed=["x"]), _zone("後1", "search", allowed=["y"])]
        assert page.evaluate(_LIST, [tie, "keep_original"]) == {"zones": ["前1", "後1"], "common": ["前1"], "different": ["後1"]}
        assert page.evaluate(_LIST, [[zones[1], zones[5]], "keep_original"]) == {"zones": [], "common": None, "different": []}
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_sample_room_opens_as_saved_with_a_rule_its_exceptions_and_nothing_written(tmp_path: Path, browser: Browser) -> None:
    """沒有設計檔：每一區照規矩都是指定材料。四面牆扣門窗 17 區裡 13 區沒貼東西，算「沒圈，用初始材質」，那就是規則；
    前牆兩塊同一種、前牆一塊、後牆一塊各是另外指定。打開那一頁只看不改：頁面上的方案與做法一個字都不變，也不多出設計檔
    （沒貼的那 13 區不會因為畫面叫它不貼就被寫成不貼）。"""
    _write(tmp_path, ZONE_NAMING_SCHEME)
    write_zone_naming_library(tmp_path)
    scheme_bytes = (tmp_path / "schemes" / f"{SAMPLE}.json").read_bytes()
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        before = page.evaluate(_STATE)
        in_step(page, "#zone-page-open").click()
        open_groups(page)
        expect(page.locator("#zone-map")).to_be_visible()
        expect(page.locator("main")).to_be_hidden()
        expect(page.locator("#zone-page h1")).to_have_text("這間房貼什麼")
        # 規則：沒貼東西的那 13 區，畫面上叫不貼（下拉顯示「沒圈，用初始材質」，沒有材料那一格）。
        expect(page.locator("#zone-rule")).to_have_attribute("data-mode", "keep_original")
        expect(page.locator("#zone-rule-mode")).to_have_value("keep_original")
        expect(page.locator("#zone-rule-mode option:checked")).to_have_text("沒圈，用初始材質")
        expect(page.locator("#zone-rule-material")).to_have_count(0)
        groups = cast(list[dict[str, object]], page.evaluate(_GROUPS))
        assert [group["zones"] for group in groups] == [["yL/z1", "yL/z2"], ["yL/z3"], ["y0/z1"]]
        assert all(cast(str, group["what"]).startswith("指定材料：") for group in groups)
        expect(page.locator("#zone-special h2")).to_have_text("另外指定的 4 區")
        expect(page.locator("#zone-special-reset")).to_have_text("這 4 區改回跟其他牆面一樣")
        expect(page.locator("#zone-special .zv-group").first.locator(".zv-where-line").first).to_have_text("A-1")
        # 圖：貼了東西的六塊是指定材料的顏色，門窗畫斜線，沒有哪一區最佳化材料；地毯算初始材質。
        assert _shown(page, "fixed") == {"yL/z1", "yL/z2", "yL/z3", "y0/z1", "ceiling/z1", "ceiling/z2"}
        assert _shown(page, "opening") == {"xL/door", "xL/window"}
        assert _shown(page, "search") == set()
        assert "floor/rug" in _shown(page, "still") and "x0/whole_wall" in _shown(page, "still")
        expect(page.locator("#zone-map [data-wall=ceiling][data-shown=fixed]")).to_have_count(2)
        expect(page.locator("#zone-map [data-wall=ceiling][data-shown=search]")).to_have_count(0)
        expect(page.locator("#zone-result-still")).to_contain_text("天花 4 區、地板")
        expect(page.locator("#zone-result-search")).to_have_attribute("data-count", "0")
        assert _dataset_zones(page, "#zone-result-fixed") == _shown(page, "fixed")
        expect(page.locator("#zone-result-search")).to_contain_text("最佳化材料 0 區")
        assert page.locator("#zone-result-still, #zone-result-opening").all_text_contents() == [
            "初始材質 21 區：牆面 13 區、天花 4 區、地板", "門窗 2 區：門 1 扇、窗 1 扇"]
        expect(page.locator("#zone-page-search")).to_be_disabled()
        # 區名與尺寸平常收著，點開才有。
        expect(page.locator("#zone-details table")).to_be_hidden()
        page.locator("#zone-details summary").click()
        detail = page.locator("#zone-details tr[data-zone='yL/z3']")
        expect(detail).to_contain_text("A-3")
        expect(detail).to_contain_text("公尺")
        expect(detail).not_to_contain_text("z3")
        page.screenshot(path=str(tmp_path / "overview-as-saved.png"))
        # 只看不改；回到原本那一頁照樣在。
        assert page.evaluate(_STATE) == before
        page.locator("#zone-page-close").click()
        expect(page.locator("main")).to_be_visible()
        expect(page.locator("#zone-page")).to_be_hidden()
        assert page.evaluate(_STATE) == before
        assert watched.page_errors == [] and watched.console_errors == []
    assert not (tmp_path / "designs" / f"{SAMPLE}.json").exists()
    assert (tmp_path / "schemes" / f"{SAMPLE}.json").read_bytes() == scheme_bytes


def _check_group_candidate_explanation(page: Page) -> None:
    page.locator("#zone-group").get_by_role("button", name="選這幾區").click()
    page.locator("#zone-panel-candidate-info > summary").click()
    explanation = page.locator("#zone-panel-search-from")
    expect(explanation).to_be_visible()
    expect(explanation).to_have_text("程式從下面勾的 4 種裡選，每一區各自最佳化。")


def test_a_design_with_a_search_rule_shows_the_list_card_and_the_zones_that_chose_differently(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    write_zone_naming_library(tmp_path)
    (tmp_path / "designs").mkdir()
    design_file = tmp_path / "designs" / f"{SAMPLE}.json"
    design_file.write_text(json.dumps(SAMPLE_DESIGN), encoding="utf-8")
    design_bytes = design_file.read_bytes()
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        # 規則：最佳化材料（13 區同一份清單）。另外指定照最先出現的順序：前牆兩塊指定材料、後牆清單不一樣的那一區、左牆不貼。
        expect(page.locator("#zone-rule")).to_have_attribute("data-mode", "search")
        expect(page.locator("#zone-rule-mode")).to_have_value("search")
        expect(page.locator("#zone-rule-material")).to_have_count(0)
        groups = cast(list[dict[str, object]], page.evaluate(_GROUPS))
        assert [group["zones"] for group in groups] == [["yL/z1", "yL/z2"], ["y0/auto1"], ["x0/whole_wall"]]
        assert [cast(str, group["what"]).split("：")[0] for group in groups] == ["指定材料", "最佳化材料", "沒圈，用初始材質"]
        expect(page.locator("#zone-special h2")).to_have_text("另外指定的 4 區")
        searching = ({f"yL/{key}" for key in ("z3", "auto1", "auto2")} | {f"y0/{key}" for key in ("z1", "auto1", "auto2", "auto3", "auto4")}
                     | {f"xL/auto{n}" for n in range(1, 7)} | {"ceiling/z1"})
        assert _shown(page, "search") == searching
        assert _shown(page, "fixed") == {"yL/z1", "yL/z2", "ceiling/z2"}
        assert _shown(page, "opening") == {"xL/door", "xL/window"}
        assert _dataset_zones(page, "#zone-result-search") == searching
        # 清單卡：清單一樣的區一張（#1199 修補 1）。第一張是規則那一份（14 區），清單不一樣的那一區自己一張。
        expect(page.locator("#zone-page .zv-search-group")).to_have_count(2)
        expect(page.locator("#zone-result-search")).to_have_attribute("data-count", "15")
        expect(page.locator("#zone-group")).to_have_attribute("data-count", "14")
        expect(page.locator("#zone-result-search")).to_contain_text("最佳化材料 15 區")
        expect(page.locator("#zone-group-who")).to_be_visible()
        expect(page.locator("#zone-group-who")).to_have_text("這組有 14 區：沒另外指定的牆區、F-1")
        assert page.locator("#zone-group-choices > [data-choice]").evaluate_all("rows => rows.map(row => row.dataset.choice)") == WOOLS
        expect(page.locator("#zone-group-choices > [data-choice]").last).to_have_text("也可以不貼（初始材質）")
        assert _dataset_zones(page, "#zone-group") == searching - {"y0/auto1"}
        expect(page.locator("#zone-result-search")).to_have_attribute("data-count", "15")
        expect(page.locator("#zone-group-2")).to_have_attribute("data-count", "1")
        expect(page.locator("#zone-group-2-who")).to_have_text("這組有 1 區：C-5")
        assert _dataset_zones(page, "#zone-group-2") == {"y0/auto1"}
        assert page.locator("#zone-group-2-choices > [data-choice]").evaluate_all("rows => rows.map(row => row.dataset.choice)") == SHORT
        # 可調的各自能調多少直接寫在那一列底下（#1199：不再收在「玻璃棉各自能調多厚」後面）。
        expect(page.locator("#zone-group [data-ranged]")).to_have_count(0)
        expect(page.locator("#zone-group-choices > [data-choice=glass_wool_48k] .zv-range")).to_have_text("可調：厚 50～200 mm、空腔 0～250 mm，加起來最深 300 mm")
        expect(page.locator("#zone-group-choices > [data-choice=glass_wool_24k] .zv-range")).to_have_text("可調：厚 50～200 mm、空腔：沒有（直接貼牆）")
        # 96K 那一句、名字拿掉「（可調厚度與空腔）」：舊做法表方塊上那兩條的新家是這張清單卡（adjustWords、shortLabel；
        # #1265 單元 3 之二收尾追加設計洞：第二趟判成丙，src 裡兩支都還在用，補回來）。
        expect(page.locator("#zone-group-choices > [data-choice=glass_wool_96k] .zv-range")).to_have_text("可調：厚 50～200 mm、空腔：沒有（直接貼牆）")
        for wool in ("glass_wool_48k", "glass_wool_24k", "glass_wool_96k"):
            expect(page.locator(f"#zone-group-choices > [data-choice={wool}]")).not_to_contain_text("（可調")
        expect(page.locator("#zone-map [data-wall=ceiling][data-shown=fixed]")).to_have_count(1)
        expect(page.locator("#zone-map [data-wall=ceiling][data-shown=search]")).to_have_count(1)
        expect(page.locator("#zone-result-still")).to_contain_text("天花 4 區、地板")
        expect(page.locator("#zone-result-opening")).to_contain_text("門 1 扇、窗 1 扇")
        expect(page.locator("#zone-page-search")).to_be_enabled()
        page.screenshot(path=str(tmp_path / "overview-search-rule.png"))
        _check_group_candidate_explanation(page)
        assert watched.page_errors == [] and watched.console_errors == []
    assert design_file.read_bytes() == design_bytes


# 03 每一區：「牆/區代號」→［號碼, 分類］；分類照伺服器那一份的字（這一頁內部叫 still 的就是初始材質 keep）。
_PAGE_ZONES = """() => Object.fromEntries(zoneFaceKeys().flatMap(wall => zoneFaceZones(wall)).map(item =>
    [item.id, [item.label.name.split('（')[0], item.shown === 'still' ? 'keep' : item.shown]]))"""
_SIZE_ROWS = """() => [...document.querySelectorAll('#zone-details tr[data-zone]')].map(row =>
    [row.dataset.zone, row.cells[0].textContent.split('（')[0], row.cells[2].textContent, row.cells[1].textContent])"""
# 挑材料頁的圖：「牆/區代號」→［號碼, 分類（class 那一個字）］。
_MAP_ZONES = """() => Object.fromEntries([...document.querySelectorAll('.zm-map .zm-zone')].map(zone =>
    [zone.dataset.zone, [zone.querySelector('.zm-num').textContent, zone.classList[1]]]))"""
_CLASS_WORDS = {"search": "最佳化材料", "fixed": "指定", "keep": "初始材質", "opening": "門窗", "unknown": "待確認"}
# 「每一區的尺寸」最後一欄：「牆/區代號」→ 那一格的字；圖上那一區滑過去的說明。
_ROW_WORDS = """() => Object.fromEntries([...document.querySelectorAll('#zone-details tr[data-zone]')].map(row =>
    [row.dataset.zone, row.cells[2].textContent]))"""
_HOVER = """() => Object.fromEntries([...document.querySelectorAll('#zone-map [data-zone]')].map(zone =>
    [`${zone.dataset.wall}/${zone.dataset.zone}`, zone.querySelector('title').textContent]))"""
_VERDICT_IN = "zoneLimitsFresh() && zoneLimitsShown === zoneLimitsGeneration"
_RECHECK = "() => { refreshZoneLimits(); }"
# 切區那一頁立面圖上的號碼牌：區代號 → 號碼。
_BADGES = """() => Object.fromEntries([...document.querySelectorAll('#elevation-svg .zone-number')].map(badge =>
    [badge.dataset.zoneKey, Number(badge.dataset.number)]))"""


def _answer(case: Case) -> dict[str, list[str]]:
    return {f"{wall}/{key}": [item["label"], item["kind"]] for wall, zones in case.tally.items() for key, item in zones.items()}


def test_the_zone_page_and_the_material_page_show_the_same_34_zones(tmp_path: Path, browser: Browser) -> None:
    """#2088：合成切角房 8 面 34 區。03 圖上、03「每一區的尺寸」、挑材料頁的圖，每一區的號碼與分類都跟手寫的答案一樣
    （兩個斜牆 B-1、F-1 也在）。開頁第一次限制檢查還沒回來、回 503 時不報全房幾區（R1，同一頁接著考，省一次開頁）。"""
    case = CASES["eight-faces"]()
    case.write(tmp_path)
    answer = _answer(case)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _check_no_total_before_the_first_answer(page, base, case)
        assert all("503" in text for text in watched.console_errors), watched.console_errors  # 只有上面故意弄壞的那幾次
        watched.console_errors.clear()
        expect(page.locator("#zone-result-still")).to_have_text(re.compile(r"^初始材質 \d+ 區：.+"))
        assert page.evaluate(_PAGE_ZONES) == answer
        drawn = {name: "keep" if shown == "still" else shown for name, shown in cast(dict[str, str], page.evaluate(_SHOWN)).items()}
        assert drawn == {name: kind for name, (_, kind) in answer.items()}
        rows = cast(list[list[str]], page.evaluate(_SIZE_ROWS))
        assert [row[:3] for row in rows] == [[name, label, _CLASS_WORDS[kind]] for name, (label, kind) in answer.items()]
        assert all("公尺" in row[3] for row in rows)
        total = page.locator("#zone-details-count")
        expect(total).to_have_text("共 34 區：最佳化材料 14｜指定 1｜初始材質 17｜門窗 2")
        # R1：斜牆讀不出來的草稿（同一角又寫整面一種材質、又寫分區），伺服器不給分類：講無法確認與原因，不拿剩下的六面報全房；改好就回來。
        page.evaluate("""() => { const plan = scheme.scene.plan;
            plan.corner_materials = {front_right: {material: plan.corner_zones.front_right[0].material}}; refreshZoneLimits(); }""")
        wait_settled(page)
        _check_unconfirmed(page, case, "無法確認")
        expect(total).to_contain_text("斜牆的切角或分區讀不出來")
        page.evaluate("() => { delete scheme.scene.plan.corner_materials; refreshZoneLimits(); }")
        wait_settled(page)
        expect(total).to_have_text("共 34 區：最佳化材料 14｜指定 1｜初始材質 17｜門窗 2")
        page.goto(f"{base}/gradient?scheme={TALLY_NAME}")
        expect(page.locator(".zm-map")).to_be_visible()
        assert page.evaluate(_MAP_ZONES) == answer
        expect(page.locator(".zm-map .zm-face")).to_have_count(8)
        assert watched.page_errors == [] and watched.console_errors == []


def _check_replaced_openings(page: Page) -> None:
    """R1：原本的窗換成木門還是「窗」、原本的門掛厚窗簾還是「門」：圖上的說明、讀屏的名字、點開那張卡都照開口的身分叫，
    不照現在放的材料猜；實際用什麼料仍寫在卡片的材料那一列。"""
    for zone, face, number, name, material in (("yL/window", "右牆", "B-1", "窗", "門"), ("xL/door", "後牆", "C-1", "門", "窗簾")):
        shape = page.locator(f'.zm-zone[data-zone="{zone}"]')
        expect(shape).to_have_attribute("aria-label", f"{face} {number} {name}，指定")
        assert shape.locator("title").text_content() == f"{face} {number} {name}"
        shape.click()
        expect(page.locator("#zone-card-title")).to_have_text(f"{face} {number}")
        expect(page.locator("#zone-card > .hint")).to_have_text(name)
        expect(page.locator("#zone-card dl")).to_contain_text(material)


def test_the_zone_page_follows_the_servers_class_and_label(tmp_path: Path, browser: Browser) -> None:
    """#2088：會走到不同規則的房，03 每一區都跟手寫的答案一樣；伺服器那一份在的時候號碼與分類都照它（把它改掉一區，
    畫面兩樣一起改）。挑材料頁的圖也是同一份答案。看不出原牆的那一間在下一題；七間全比在 test_gui_zone_tally。"""
    cases = {name: CASES[name]().named(f"tally-{name}") for name in ("four-corners", "swapped-openings", "known-original")}
    for case in cases.values():
        case.write(tmp_path)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for name, case in cases.items():
            _open_direct(page, base, case.name)
            wait_settled(page)
            assert page.evaluate(_PAGE_ZONES) == _answer(case), name
            page.evaluate("() => { zoneLimits.zone_tally.floor = {whole_wall: {label: 'Z-9', kind: 'fixed'}}; renderZoneOverview(); }")
            changed = cast(dict[str, list[str]], page.evaluate(_PAGE_ZONES))
            assert changed["floor/whole_wall"] == ["Z-9", "fixed"], f"{name}：伺服器那一份在的時候要照它"
        for name, case in cases.items():
            page.goto(f"{base}/gradient?scheme={case.name}")
            expect(page.locator(".zm-map")).to_be_visible()
            assert page.evaluate(_MAP_ZONES) == _answer(case), f"{name}：挑材料頁"
            if name == "swapped-openings":
                _check_replaced_openings(page)
        assert watched.page_errors == [] and watched.console_errors == []


def _open_direct(page: Page, base: str, name: str) -> None:
    """用網址直接開那一份、進 03 的圖：從空白頁開始，不必先開一次首頁再從清單點開。判決可以還沒回來。"""
    page.goto(f"{base}/?scheme={name}", wait_until="domcontentloaded")
    page.wait_for_function("name => document.body.dataset.inputReady === 'true' && openedId === name", arg=name)
    show_step(page, "03", zones=True)
    expect(page.locator("#zone-map")).to_be_visible()


def _check_unconfirmed(page: Page, case: Case, word: str) -> None:
    """判決不在手上：摘要與頁底都講明，不報區數；交給程式的照寫，其餘每一列都寫還沒確認，沒有一列寫成初始材質。"""
    expect(page.locator("#zone-details-count")).to_contain_text(word)
    expect(page.locator("#zone-details-count")).not_to_contain_text(re.compile(r"\d"))
    rows = cast(dict[str, str], page.evaluate(_ROW_WORDS))
    searched = {name for name, (_, kind) in _answer(case).items() if kind == "search"}
    assert rows and rows == {name: "最佳化材料" if name in searched else word for name in rows}
    assert _shown(page, "still") == set(), "圖上也不畫成初始材質"
    expect(page.locator("#zone-map .zv-still-word")).to_have_count(0)  # 整面天花那張小圖上另寫的「初始材質」也不寫（R2）
    hover = cast(dict[str, str], page.evaluate(_HOVER))
    assert hover and all(text.endswith(f"：{word}") for name, text in hover.items() if name not in searched), hover
    expect(page.locator(".zv-legend")).to_contain_text(f"初始材質：{word}")
    listed = page.locator("#zone-slot .zv-face-count").all_inner_texts()  # 右欄每一面幾區：交給程式的照寫，其餘不分類
    assert any(word in text for text in listed) and not re.search("沒圈|指定|門窗", "".join(listed)), listed
    expect(page.locator("#zone-result")).to_contain_text({"檢查中": "還在檢查每一區"}.get(word, word))
    expect(page.locator("#zone-result")).not_to_contain_text(re.compile(r"\d+ 區|初始材質"))
    expect(page.locator("#zone-result-search")).to_have_text(re.compile(f"^最佳化材料：{word}(（|$)"))  # 後面可以接原因，不接數字


def _hold_checks(page: Page) -> list[Route]:
    held: list[Route] = []
    page.route("**/api/zone-limits", lambda route: held.append(route))
    return held


def _refuse(route: Route) -> None:
    route.fulfill(status=503, json={"error": "考卷讓它失敗"})


def _check_no_total_before_the_first_answer(page: Page, base: str, case: Case) -> None:
    """開那一份、第一次限制檢查先扣住、再回 503、最後放行重問；回來時判決已經做成，「每一區的尺寸」開著。"""
    held = _hold_checks(page)
    _open_direct(page, base, case.name)
    assert not page.evaluate(_VERDICT_IN)
    page.locator("#zone-details summary").click()
    _check_unconfirmed(page, case, "檢查中")
    page.route("**/api/zone-limits", _refuse)  # 後掛的先接：扣著的放掉時才剛送出的那一次也照樣 503
    for route in held:
        _refuse(route)
    page.wait_for_function(f"{_VERDICT_IN} && zoneLimits.status === 'error'")
    _check_unconfirmed(page, case, "無法確認")
    page.locator("#zone-map [data-wall=ceiling]").first.click()  # 查失敗也照樣選得到、改得了
    expect(page.locator("#zone-panel")).to_be_visible()
    page.locator("#zone-panel-cancel").click()
    page.unroute("**/api/zone-limits")
    page.evaluate(_RECHECK)
    wait_settled(page)


def _check_unknown_walls(page: Page) -> None:
    """判決做成：看不出原牆的 B-1、C-1 講看不出，頁底看不出 2 區、初始材質的牆只有 D-1；天花真的是初始材質，小圖上照舊寫。"""
    hover = cast(dict[str, str], page.evaluate(_HOVER))
    assert all("看不出" in hover[name] for name in ("yL/whole_wall", "xL/whole_wall")), hover
    assert _dataset_zones(page, "#zone-result-unknown") == {"yL/whole_wall", "xL/whole_wall"}
    expect(page.locator("#zone-result-still")).to_have_text("初始材質 3 區：牆面 1 區、天花、地板")
    expect(page.locator("#zone-map .zv-still-word")).to_have_text("初始材質")


def _check_symmetry_change_waits_for_the_answer(page: Page, case: Case) -> None:
    """R2：已經有答案的那一頁只按左右對稱、新的判決還沒回來：看不出原牆的 B-1、C-1 不准在圖、右欄、頁底變成初始材質。
    放行就回到原來的答案；再關掉對稱，還原成存檔的樣子。"""
    _check_unknown_walls(page)
    held = _hold_checks(page)
    with page.expect_request("**/api/zone-limits"):
        page.locator("#zone-symmetry-on").click()
    assert not page.evaluate(_VERDICT_IN)
    _check_unconfirmed(page, case, "檢查中")
    page.route("**/api/zone-limits", lambda route: route.continue_())  # 後掛的先接，放行之後才送出的也照走
    assert held
    for route in held:
        route.continue_()
    wait_settled(page)
    assert page.evaluate(_PAGE_ZONES) == _answer(case)
    _check_unknown_walls(page)
    page.locator("#zone-symmetry-off").click()
    wait_settled(page)


def test_no_total_is_reported_until_the_server_has_answered(tmp_path: Path, browser: Browser) -> None:
    """#2088 R1：開頁第一次限制檢查還在路上、或回 503 時，斜牆還列不出來、原牆也沒判過：畫面寫檢查中／無法確認，不報全房幾區，
    沒判過的不寫成初始材質，可是照樣選得到區、改得了。重問成功就回到完整答案。兩間共用一個伺服器與一頁：看不出原牆的
    （另考改左右對稱之後等判決那一下，R2）、六個數字的切角舊方案；八面 34 區那一間接在 34 區那一題前面。"""
    cases = {"unknown": CASES["unknown-original"]().named("held-unknown"), "folded": folded_numbers(chamfered=True).named("held-folded")}
    for case in cases.values():
        case.write(tmp_path)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for name, case in cases.items():
            _check_no_total_before_the_first_answer(page, base, case)
            answer = _answer(case)
            assert page.evaluate(_PAGE_ZONES) == answer, name
            rows = cast(list[list[str]], page.evaluate(_SIZE_ROWS))
            assert {row[0]: [row[1], row[2].split("：")[0]] for row in rows} == {
                zone: [label, _CLASS_WORDS[kind]] for zone, (label, kind) in answer.items()}, name
            expect(page.locator("#zone-details-count")).to_contain_text(f"共 {len(answer)} 區：")
            expect(page.locator("#zone-result-still")).to_have_text(re.compile(r"^初始材質 \d+ 區：.+"))
            if name == "unknown":
                _check_symmetry_change_waits_for_the_answer(page, case)
            page.goto(f"{base}/gradient?scheme={case.name}")
            expect(page.locator(".zm-map")).to_be_visible()
            assert page.evaluate(_MAP_ZONES) == answer, f"{name}：挑材料頁"
        assert watched.page_errors == []


def _split_ceiling(split: float) -> Case:
    """5.6 × 4.0 公尺的天花分左右兩欄，右欄在 1.0 公尺切開、左欄在 ``split`` 切開；只有左欄後面那一塊（L1）交給程式挑。"""
    case = CASES["whole-walls"]()
    walls = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], case.document["scene"])["surface_zones_by_wall"])
    material = walls["ceiling"][0]["material"]
    walls["ceiling"] = [{"area": "rectangle", "id": f"{side}{index}", "material": material, "u_m": u, "v_m": v}
                        for side, u, cut in (("L", [0.0, 2.8], split), ("R", [2.8, 5.6], 1.0))
                        for index, v in enumerate(([0.0, cut], [cut, 4.0]))]
    return Case(case.document, {"ceiling": {"L1": {"mode": "search"}}}, "")


def test_nearly_level_ceiling_zones_keep_one_label_on_both_pages(tmp_path: Path, browser: Browser) -> None:
    """#2088 R1：左右兩塊的邊差 1 微米（剛好落在同一條邊的容差上）時，03 尺寸表、03 切區那張圖、挑材料頁的圖叫同一個號碼、同一類。
    容差與切法不動：差 0、差 1 微米算同一條邊（左邊先），差 2 微米右邊先。"""
    level = {"ceiling/L0": ["F-1", "keep"], "ceiling/R0": ["F-2", "keep"], "ceiling/L1": ["F-3", "search"], "ceiling/R1": ["F-4", "keep"]}
    apart = level | {"ceiling/R1": ["F-3", "keep"], "ceiling/L1": ["F-4", "search"]}
    cases = [(_split_ceiling(split).named(f"ceiling-{index}"), answer)
             for index, (split, answer) in enumerate([(1.0, level), (1.000001, level), (1.000002, apart)])]
    for case, _ in cases:
        case.write(tmp_path)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for case, answer in cases:
            _open_direct(page, base, case.name)
            wait_settled(page)
            rows = [row for row in cast(list[list[str]], page.evaluate(_SIZE_ROWS)) if row[0].startswith("ceiling/")]
            assert [row[:3] for row in rows] == [[name, label, _CLASS_WORDS[kind]] for name, (label, kind) in
                                                 sorted(answer.items(), key=lambda item: item[1][0])], f"{case.name}：03 尺寸表"
            in_step(page, "#elevation-wall-ceiling").click()
            assert page.evaluate(_BADGES) == {name.split("/")[1]: int(label.split("-")[1]) for name, (label, _) in answer.items()}, (
                f"{case.name}：03 切區那張圖")
            page.goto(f"{base}/gradient?scheme={case.name}")
            expect(page.locator(".zm-map")).to_be_visible()
            drawn = cast(dict[str, list[str]], page.evaluate(_MAP_ZONES))
            assert {name: zone for name, zone in drawn.items() if name.startswith("ceiling/")} == answer, f"{case.name}：挑材料頁"
        assert watched.page_errors == [] and watched.console_errors == []
