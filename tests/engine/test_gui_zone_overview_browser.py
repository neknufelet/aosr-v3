"""真瀏覽器考「這間房貼什麼」那一頁（#1176 第 C 支）的推法與看到什麼：「其他牆面」那條規則怎麼從各區推，以及打開那一頁
看到什麼（照畫面按、比存檔的那幾題在 ``test_gui_zone_overview_tasks_browser``）。

推法（``zone_rules.js`` 的純函式，在頁面裡餵手造的區）：出現最多次的做法是規則、平手取最先出現的（跨牆照交進來的順序）、
指定材料不同的材料算不同的做法、沒貼東西的指定材料跟不貼算同一個做法、最佳化材料的清單當集合比；清單卡列哪一份、哪幾區「另外選」。

畫面用區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，數字是考卷自己編的；前牆是 yL、後牆 y0、左牆 x0
整面一區、右牆 xL 有門有窗）：一題照存檔原樣打開（沒有設計檔，每一區都是指定材料），一題配一份考卷自己寫的設計檔
（其他牆面最佳化材料、前牆兩塊照舊、後牆一區清單不一樣、左牆不貼、天花一區最佳化材料）。比的是具名的區，不是數量。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import open_zone_page
from tests.engine._zone_material_steps import open_groups
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_tally_room import CASES, NAME as TALLY_NAME, Case
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME, write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine._input_step import in_step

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
        expect(page.locator("#zone-result-still")).to_contain_text("天花 4 區、地板、門 1 扇、窗 1 扇")
        expect(page.locator("#zone-result-search")).to_have_attribute("data-count", "0")
        assert _dataset_zones(page, "#zone-result-fixed") == _shown(page, "fixed")
        expect(page.locator("#zone-result-search")).to_contain_text("最佳化材料 0 區")
        expect(page.locator("#zone-result-still")).to_have_text("初始材質：牆面 13 區、天花 4 區、地板、門 1 扇、窗 1 扇")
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
        expect(page.locator("#zone-result-still")).to_contain_text("天花 4 區、地板、門 1 扇、窗 1 扇")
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
_CLASS_WORDS = {"search": "程式挑", "fixed": "指定", "keep": "初始材質", "opening": "門窗"}
# 伺服器那一份拿掉（還沒回來、或查失敗的樣子）：03 退回這一頁自己的規則。
_FORGET_TALLY = "() => { delete zoneLimits.zone_tally; renderZoneOverview(); }"


def _answer(case: Case) -> dict[str, list[str]]:
    return {f"{wall}/{key}": [item["label"], item["kind"]] for wall, zones in case.tally.items() for key, item in zones.items()}


def test_the_zone_page_and_the_material_page_show_the_same_34_zones(tmp_path: Path, browser: Browser) -> None:
    """#2088：合成切角房 8 面 34 區。03 圖上、03「每一區的尺寸」、挑材料頁的圖，每一區的號碼與分類都跟手寫的答案一樣
    （兩個斜牆 B-1、F-1 也在）。"""
    case = CASES["eight-faces"]()
    case.write(tmp_path)
    answer = _answer(case)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, TALLY_NAME)
        open_zone_page(page)
        assert page.evaluate(_PAGE_ZONES) == answer
        drawn = {name: "keep" if shown == "still" else shown for name, shown in cast(dict[str, str], page.evaluate(_SHOWN)).items()}
        assert drawn == {name: kind for name, (_, kind) in answer.items()}
        rows = cast(list[list[str]], page.evaluate(_SIZE_ROWS))
        assert [row[:3] for row in rows] == [[name, label, _CLASS_WORDS[kind]] for name, (label, kind) in answer.items()]
        assert all("公尺" in row[3] for row in rows)
        expect(page.locator("#zone-details-count")).to_have_text("共 34 區：程式挑 14｜指定 1｜初始材質 17｜門窗 2")
        page.goto(f"{base}/gradient?scheme={TALLY_NAME}")
        expect(page.locator(".zm-map")).to_be_visible()
        assert page.evaluate(_MAP_ZONES) == answer
        expect(page.locator(".zm-map .zm-face")).to_have_count(8)
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_zone_page_falls_back_to_its_own_rule_with_the_same_answer(tmp_path: Path, browser: Browser) -> None:
    """#2088：伺服器那一份還沒回來或查失敗時，03 照這一頁自己的規則算，每一區都跟手寫的答案一樣；伺服器那一份在的時候
    照它（把它改掉一區，畫面跟著改）。挑材料頁的圖也是同一份答案。只開會走到不同規則的四間，七間全比在 test_gui_zone_tally。"""
    cases = {name: CASES[name]().named(f"tally-{name}") for name in ("four-corners", "swapped-openings", "unknown-original", "known-original")}
    for case in cases.values():
        case.write(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        for name, case in cases.items():
            _open_scheme(page, case.name)
            open_zone_page(page)
            assert page.evaluate(_PAGE_ZONES) == _answer(case), name
            page.evaluate(_FORGET_TALLY)
            assert page.evaluate(_PAGE_ZONES) == _answer(case), f"{name}：退回自己的規則"
            page.evaluate("() => { zoneLimits.zone_tally = {floor: {whole_wall: {label: 'Z-9', kind: 'fixed'}}}; renderZoneOverview(); }")
            changed = cast(dict[str, list[str]], page.evaluate(_PAGE_ZONES))
            assert changed["floor/whole_wall"][1] == "fixed", f"{name}：伺服器那一份在的時候要照它"
            page.goto(base)
        for name, case in cases.items():
            page.goto(f"{base}/gradient?scheme={case.name}")
            expect(page.locator(".zm-map")).to_be_visible()
            assert page.evaluate(_MAP_ZONES) == _answer(case), f"{name}：挑材料頁"
        assert watched.page_errors == [] and watched.console_errors == []
