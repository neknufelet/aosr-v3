"""用自編材料庫驗證各面的候選、指定材料，以及套用後的分區用語。"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Response, Route, expect
from pydantic import TypeAdapter

from aosr.materials.library import LibraryEntry, dump_user_library
import re

from tests.engine._zone_material_steps import pick_fixed_row, row_options
from tests.engine._input_page_steps import new_from_template, open_zone_page
from tests.engine._zone_panel_steps import (apply_and_return, choose_fixed, choose_mode, edit_candidates, expect_mode, fixed_value,
                                            listed, material_values, mode_words, open_alone, open_panel)
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._surface_zone_cases import room109_document, room109_quarters
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME, write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone
from tests.engine.test_gui_zone_modes_browser import _modes, _save
from tests.engine._input_step import in_step, show_step

HIDDEN_ON_WALLS = ("ceiling_gypsum9mm_gap300",
                   "perforated_gypsum_8_18r_backed_gw30_ceiling", "carpet_on_concrete", "joist_floor_plank_fixed",
                   "demo109_rockwool60k_capped", "demo109_measured_pet35_synthetic_b7")
DOOR = "hall_door_hollow_core"
FLOOR_WOOD = "joist_floor_plank_fixed"
FLOOR_CHOICES = ["carpet_on_concrete", "wood_floor_on_joists", "wood_floor_on_sleepers",
                 "concrete_floor", "hard_surface_average", FLOOR_WOOD]


PLAIN_PRODUCT = "fabric_pet_a_gap100"  # 內建的一筆固定成品：牆面能貼、不是哪一種可調玻璃棉包含的、也不是「鋼板直接貼在棉上」的構造


def _sample_library(tmp_path: Path, *extra: dict[str, object]) -> None:
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    (tmp_path / "materials.json").write_text(dump_user_library(adapter.validate_python([*SAMPLE_USER_ENTRIES, *extra])), encoding="utf-8")


def _values(page: Page, selector: str) -> list[str]:
    return cast(list[str], page.locator(selector).evaluate_all("nodes => nodes.map(node => node.value)"))


# 字色與底色的對比（WCAG 相對亮度）、這一格自己的不透明度。
CONTRAST = """node => {
    const style = getComputedStyle(node);
    const rgb = text => text.match(/[\\d.]+/g).slice(0, 3).map(Number);
    const channel = value => { const c = value / 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
    const luminance = ([r, g, b]) => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
    const [light, dark] = [luminance(rgb(style.color)), luminance(rgb(style.backgroundColor))].sort((a, b) => b - a);
    return {ratio: (light + 0.05) / (dark + 0.05), opacity: Number(style.opacity)};
}"""


def test_menus_list_only_what_this_face_can_take(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        assert mode_words(page, "x0", "whole_wall") == ["最佳化材料", "指定", "初始材質"]
        # 指定材料：牆上能貼的固定成品（含合成的 VPR），門、窗、天花構造、地毯、示範房一筆都沒有；原牆不寫阻抗數字。
        fixed = material_values(page, "x0", "whole_wall")
        assert "glass_wool_48k_50mm" in fixed and "pet60_vpr_steel1p2mm_foam90_sample" in fixed
        assert not set(HIDDEN_ON_WALLS) & set(fixed)
        assert {DOOR, "side_window_glass_12mm_single", "side_window_glass_table_upper"} <= set(fixed)
        expect(in_step(page, "#zone-numbers-x0-whole_wall")).to_contain_text("原牆：固定阻抗")
        choose_mode(page, "x0", "whole_wall", "search")
        assert _chips(page, "x0", "whole_wall") == ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"]
        # 舊表方塊上「可調：…」那幾個字跟著表走：48K、24K 兩句同字在那一頁清單卡（test_gui_zone_overview_browser.py 的
        # test_a_design_with_a_search_rule_shows_the_list_card_and_the_zones_that_chose_differently，乙）；96K 那一句、
        # 「不含（可調厚度與空腔）」沒有題逐字考（丙，回報第 5 節）。
        open_panel(page, "x0", "whole_wall")
        page.locator("#zone-panel-picker-search").focus()
        for choice in HIDDEN_ON_WALLS:
            expect(page.locator(f"#zone-panel-pick-{choice}")).to_have_count(0)
        page.locator("#zone-panel-picker-search").fill("fabric_pet_a_gap100")
        expect(page.locator("#zone-panel-pick-fabric_pet_a_gap100 .zv-description")).to_have_text("照產品原樣，總厚 100 mm")
        page.locator("#zone-panel-picker-search").fill("slotted18_pet45_vpr_steel2p25mm_foam70_sample")
        expect(page.locator("#zone-panel-pick-slotted18_pet45_vpr_steel2p25mm_foam70_sample .zv-description")).to_have_text(
            "照產品原樣，總厚 133 mm（不含薄板）")
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-page-close").click()
        in_step(page, "#elevation-wall-floor").click()
        assert material_values(page, "floor", "whole_wall") == FLOOR_CHOICES
        choose_mode(page, "floor", "whole_wall", "search")
        assert _chips(page, "floor", "whole_wall") == ["none"]
        open_panel(page, "floor", "whole_wall")
        expect(page.locator("#zone-panel-form")).to_contain_text("這裡沒有可調的材料：程式只能從「不貼」開始")
        page.locator("#zone-material-fixed > summary").click()
        more = page.locator("#zone-material-fixed").get_by_role("button", name="再顯示")
        if more.count():
            more.click()
        assert _values(page, "#zone-panel-picker [role=checkbox][aria-checked=false]") == FLOOR_CHOICES
        expect(page.locator("#zone-panel-pick-carpet_on_concrete")).to_be_enabled()
        assert watched.page_errors == [] and watched.console_errors == []


@pytest.mark.parametrize("with_original", [False, True])
def test_input_page_recognizes_the_assigned_door_and_existing_floor(tmp_path: Path, browser: Browser, with_original: bool) -> None:
    """門和木地板採各自的面，右欄能認出已指定的門和原方案內的木地板。"""
    document = room109_document()
    floor = next(entry["material"] for entry in SAMPLE_USER_ENTRIES if entry["id"] == FLOOR_WOOD)
    cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]["floor"][0]["material"] = (
        cast(dict[str, object], floor))
    _write(tmp_path, document)
    walls = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]
    original = walls["x0"][0]["material"]
    if with_original:
        _write(tmp_path, document | {"scheme_id": "before"})
        (tmp_path / "designs").mkdir()
        (tmp_path / "designs" / "room109.json").write_text(json.dumps({"scheme_id": "room109", "original_scheme_id": "before"}))
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        # 回到輸入頁再重開，門仍是這一區已選的材料。
        choose_fixed(page, "x0", "whole_wall", DOOR)
        assert fixed_value(page, "x0", "whole_wall") == DOOR

        door = page.evaluate('zoneList("x0")[0].material')
        choose_mode(page, "x0", "whole_wall", "keep_original",
                    said_part="放回原牆" if with_original else "看不出原牆是什麼；照現在的材料不動")
        current = in_step(page, "#wall-zone-what-x0-whole_wall")
        if with_original:
            expect(current).to_contain_text("原牆")
            assert page.evaluate('zoneList("x0")[0].material') == original
        else:
            expect(current).not_to_contain_text("原牆「")
            expect(current).to_contain_text("木門")
            assert page.evaluate('zoneList("x0")[0].material') == door

        # 地板本身就是木地板那一筆（直接取代整面的固定阻抗，有的房間地板就是這樣）：選單照樣是它，但它就是地板本身，不標紅說不是地板用的。
        in_step(page, "#elevation-wall-floor").click()
        # 待主對話定（回報第 8 節）：舊表下拉停在 FLOOR_WOOD（地板本身就是那一筆）；小框的材料下拉不停在它（那一區沒貼東西，
        # 下拉停在「選要貼哪一種」）。這裡改讀右欄那一句寫出那一筆的名字（認得出是哪一筆），沒有放寬成不考。
        label = cast(str, page.evaluate("id => libraryEntry(id).label", FLOOR_WOOD))
        expect(in_step(page, "#wall-zone-what-floor-whole_wall")).to_contain_text(label)
        # 舊表下拉那一項的「整面就是它，不是貼上去的」跟著表走（丙）；不標紅由小框同名題（#zone-panel-away-floor-whole_wall 沒有）考（乙）。
        assert watched.page_errors == [] and watched.console_errors == []


def _chips(page: Page, wall: str, key: str) -> list[str]:
    """舊做法表那一格的方塊 → 小框的候選列（照畫出來的順序；只看，不套用）。"""
    return listed(page, wall, key)


def test_search_starts_from_a_ready_list_and_panel_edits_carry_to_the_next_face(tmp_path: Path, browser: Browser) -> None:
    """老闆 11-15「每點一個材料每點一個面都還要重新再勾一次 取消一堆」：改成最佳化材料直接帶好一份清單（三種內建玻璃棉＋
    不貼），在小框調成同一份清單；這一頁上一次改過的組合，下一區改成最佳化材料時優先放（這一面用不了的拿掉）；
    地板沒有可調材料，只放「不貼」、不出現玻璃棉的組合。存檔一律寫明確清單。"""
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        choose_fixed(page, "x0", "whole_wall", "glass_wool_48k_50mm")
        choose_mode(page, "x0", "whole_wall", "search")
        three = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"]
        assert _chips(page, "x0", "whole_wall") == [*three[:-1], "none"]
        assert _modes(page, "x0")["whole_wall"] == {"mode": "search", "allowed": three}
        # 舊表方塊上的說明字跟著表走：24K 那一句同字在那一頁清單卡（test_gui_zone_overview_browser.py 同上，乙）；
        # 「不貼」方塊「初始材質，程式可以決定這裡不貼」只有舊表寫（丙）。
        expect(page.locator("[id^=zone-preset]")).to_have_count(0)
        # 原本的「這一筆或不貼」：先讓小框加得進固定 48K，再加不貼，保留存檔的先後。
        edit_candidates(page, "x0", "whole_wall", remove=("glass_wool_48k", "none"), add=("glass_wool_48k_50mm",))
        edit_candidates(page, "x0", "whole_wall", remove=("glass_wool_24k", "glass_wool_96k"), add=("none",))
        assert _modes(page, "x0")["whole_wall"]["allowed"] == ["glass_wool_48k_50mm", "none"]
        # 回到「48K 或不貼」：先留下 48K，再加不貼。
        edit_candidates(page, "x0", "whole_wall", remove=("none",), add=("glass_wool_48k",), only="glass_wool_48k")
        edit_candidates(page, "x0", "whole_wall", add=("none",))
        assert _chips(page, "x0", "whole_wall") == ["glass_wool_48k", "none"]
        # 改成不貼再改回來：這一區已經不是那一筆了，「只讓程式決定：這一筆」那一顆不再出現；清單照上一次的組合。
        choose_mode(page, "x0", "whole_wall", "keep_original")
        choose_mode(page, "x0", "whole_wall", "search")
        expect(page.locator("#zone-preset-x0-whole_wall-this_or_none")).to_have_count(0)
        assert _chips(page, "x0", "whole_wall") == ["glass_wool_48k", "none"]

        # 下一面改成最佳化材料：照這一頁上一次的組合（48K＋不貼）。
        in_step(page, "#elevation-wall-y0").click()
        choose_mode(page, "y0", "whole_wall", "search")
        assert _modes(page, "y0")["whole_wall"]["allowed"] == ["glass_wool_48k", "none"]
        # 地板：玻璃棉不是地板用的，上一次的組合拿掉它只剩「不貼」；玻璃棉的組合不出現。
        in_step(page, "#elevation-wall-floor").click()
        choose_mode(page, "floor", "whole_wall", "search")
        assert _chips(page, "floor", "whole_wall") == ["none"]
        expect(page.locator("#zone-presets-floor-whole_wall button")).to_have_count(0)
        _save(page, "room109")
        stored = json.loads((tmp_path / "designs" / "room109.json").read_text(encoding="utf-8"))["zones"]
        assert {wall: zones["whole_wall"] for wall, zones in stored.items()} == {
            "x0": {"mode": "search", "allowed": ["glass_wool_48k", "none"]},
            "y0": {"mode": "search", "allowed": ["glass_wool_48k", "none"]},
            "floor": {"mode": "search", "allowed": ["none"]}}
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_ready_list_is_always_the_three_wools_even_with_more_tunable_materials(tmp_path: Path, browser: Browser) -> None:
    """起點要可預期（#1176，跟老闆講好「直接帶好三種玻璃棉＋不貼」）：材料庫多了一筆牆上能用的可調材料，改成最佳化材料照樣
    只帶三種玻璃棉＋不貼；那一筆要用就到小框加進來。"""
    _write(tmp_path, room109_document())
    extra = {**next(entry for entry in SAMPLE_USER_ENTRIES if entry["id"] == "demo109_rockwool60k_capped"),
             "id": "own_rock_wool_free", "label": "自填岩棉"}
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    (tmp_path / "materials.json").write_text(dump_user_library(adapter.validate_python([*SAMPLE_USER_ENTRIES, extra])),
                                             encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        choose_mode(page, "x0", "whole_wall", "search")
        three = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"]
        assert _chips(page, "x0", "whole_wall") == [*three[:-1], "none"]  # 也就是沒有 own_rock_wool_free
        edit_candidates(page, "x0", "whole_wall", add=("own_rock_wool_free",))
        assert _modes(page, "x0")["whole_wall"]["allowed"] == [*three, "own_rock_wool_free"]
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_bottom_message_follows_the_list_and_clears_on_another_face(tmp_path: Path, browser: Browser) -> None:
    """套用小框與換面後都不殘留上一份清單的提示。"""
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        # 舊表底下那一行（#zone-note）跟著表拆了：小框的回話寫在那一頁結果列上面那一行（#zone-page-note），回輸入頁前讀；
        # 舊表改做法那一句（「先放了…；要改就按這一列的「改這一區 ▸」」）只有舊表那一路會講，跟著表走（丙）。
        note = page.locator("#zone-page-note")
        in_step(page, "#elevation-wall-x0").click()
        choose_mode(page, "x0", "whole_wall", "search")
        edit_candidates(page, "x0", "whole_wall", remove=("glass_wool_48k",), said="1 區改成「最佳化材料」")
        assert _chips(page, "x0", "whole_wall") == ["glass_wool_24k", "glass_wool_96k", "none"]
        in_step(page, "#elevation-wall-floor").click()
        in_step(page, "#zone-page-open").click()
        expect(page.locator("#zone-map")).to_be_visible()
        expect(note).to_have_text("")  # 換面就拿掉上一份清單的回話
        page.locator("#zone-page-close").click()
        choose_mode(page, "floor", "whole_wall", "search")
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_last_combination_does_not_follow_into_another_scheme(tmp_path: Path, browser: Browser) -> None:
    """「上一次的組合」只在同一份方案裡帶（審查 11-15）：在這一份改成 48K＋不貼，打開另一份方案再改成最佳化材料，
    照樣從三種玻璃棉＋不貼開始（同一份方案裡的別一面才照上一次的組合）；從範本開一份新的也一樣從頭。"""
    _write(tmp_path, room109_document())
    _write(tmp_path, room109_document("room109-b"))
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        three = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"]
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        choose_mode(page, "x0", "whole_wall", "search")
        edit_candidates(page, "x0", "whole_wall", only="glass_wool_48k")
        in_step(page, "#elevation-wall-y0").click()
        choose_mode(page, "y0", "whole_wall", "search")
        assert _chips(page, "y0", "whole_wall") == ["glass_wool_48k", "none"]  # 同一份方案：照上一次的組合
        _open_scheme(page, "room109-b")
        in_step(page, "#elevation-wall-x0").click()
        choose_mode(page, "x0", "whole_wall", "search")
        assert _chips(page, "x0", "whole_wall") == [*three[:-1], "none"]
        # 這一份也改成 48K＋不貼，再從範本開一份新的（#1265 單元 5b 取代載入範本）：一樣從頭。
        edit_candidates(page, "x0", "whole_wall", only="glass_wool_48k")
        new_from_template(page, "fresh-room")
        in_step(page, "#elevation-wall-x0").click()
        choose_mode(page, "x0", "whole_wall", "search")
        assert _chips(page, "x0", "whole_wall") == [*three[:-1], "none"]
        assert watched.page_errors == [] and watched.console_errors == []


def _old_search_design(tmp_path: Path) -> Path:
    design = tmp_path / "designs" / "room109.json"
    design.parent.mkdir(exist_ok=True)
    design.write_text(json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": "room109",
                                  "zones": {"x0": {"whole_wall": {"mode": "search"}}}}), encoding="utf-8")
    return design


def test_an_old_zone_without_a_list_shows_and_saves_what_the_server_means(tmp_path: Path, browser: Browser) -> None:
    """5-06 改的契約：沒寫清單改成照面別濾過的可調材料＋不貼。
    舊的交給搜尋區沒寫清單時，畫面與存檔都用濾過的那份；示範房那一筆不能用在 x0，就不列、不存。"""
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    design = _old_search_design(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        candidates = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"]
        assert _chips(page, "x0", "whole_wall") == [*candidates[:-1], "none"]
        # 5-06：不能用在 x0 的示範房材料不列進候選，也不寫進存檔。
        assert page.evaluate("zoneDesign.zones.x0.whole_wall") == {"mode": "search"}  # 打開不改設計，存檔才寫
        _save(page, "room109")
        assert json.loads(design.read_text(encoding="utf-8"))["zones"]["x0"]["whole_wall"] == {
            "mode": "search", "allowed": candidates}
        assert watched.page_errors == [] and watched.console_errors == []


def test_an_old_zone_without_a_list_stays_without_one_when_the_library_is_unreadable(tmp_path: Path, browser: Browser) -> None:
    """材料庫讀不全（使用者材料庫壞了）：列不出伺服器那份全部可調材料是哪幾種，照講、不猜；存檔照舊不寫清單（不替伺服器縮小範圍）。
    這時候伺服器連換做法都不換（/api/zone-material 照講拒收、選單放回原樣），所以新改成最佳化材料的起點清單輪不到。"""
    _write(tmp_path, room109_document())
    (tmp_path / "materials.json").write_text("{not json", encoding="utf-8")
    design = _old_search_design(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        # 舊表那一格（#zone-allowed-unknown-）→ 右欄那一區那一句（改字：「程式從…裡選」→「從…裡挑」）。
        expect(in_step(page, "#wall-zone-what-x0-whole_wall")).to_contain_text("從全部可調材料與「不貼」裡挑（材料庫沒讀全，列不出是哪幾種）")
        in_step(page, "#elevation-wall-y0").click()
        # 換做法改從小框（舊表那一路打 /api/zone-material，小框打 /api/zone-material/batch）。
        open_alone(page, "y0", "whole_wall")
        page.locator("#zone-panel-mode-search").check()
        with page.expect_response("**/api/zone-material/batch") as response:
            page.locator("#zone-panel-apply").click()
        assert response.value.status == 400
        page.wait_for_function("() => !document.getElementById('zone-page').inert && !inputBusy")
        expect(page.locator("#zone-page-note")).to_contain_text("使用者材料庫讀不進來")
        page.locator("#zone-page-close").click()
        expect_mode(page, "y0", "whole_wall", "fixed")
        _save(page, "room109")
        assert json.loads(design.read_text(encoding="utf-8"))["zones"] == {"x0": {"whole_wall": {"mode": "search"}}}
        # 瀏覽器把那一次 400 記成一條載入失敗；除了它不准有別的錯。
        assert watched.page_errors == [] and [text for text in watched.console_errors if "status of 400" not in text] == []


def _open_only_fixed(page: Page, *walls: str) -> None:
    """載入考卷自編的舊清單。小框會擋下只剩固定成品的草稿，紅框考的是既存資料。"""
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": "room109",
              "zones": {wall: {"whole_wall": {"mode": "search", "allowed": ["carpet_on_concrete" if wall == "floor" else PLAIN_PRODUCT]}}
                        for wall in walls}}
    # 存檔夾裡只有 room109：開頁自己會先打開它。慢機器上 goto 的「網路靜下來」可能落在開頁途中，這時記下的代數
    # 之後會被開頁那一次加上去、按「打開」又因為頁面還忙被擋下，等不到新的一次（#1436）：先等開頁整個做完。
    page.wait_for_function("document.body.dataset.inputReady === 'true' && !inputBusy")
    served: list[bool] = []

    def serve(route: Route) -> None:
        # 只換讀的那一次：打開前先把上一份沒存的自動存一次（PUT 同一個網址），那一筆照送伺服器。
        if route.request.method == "GET" and not served:
            served.append(True)
            route.fulfill(json={"design": design, "problems": []})
        else:
            route.continue_()

    page.route("**/api/designs/room109", serve)
    before = page.evaluate("zoneDesignGeneration")
    _open_scheme(page, "room109")
    page.wait_for_function("before => zoneDesignGeneration > before && !inputBusy && zoneLimitsShown === zoneLimitsGeneration", arg=before)


def test_a_fixed_only_list_points_to_the_panel_for_all_three_repairs(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        for addition in ("none", "glass_wool_48k"):
            _open_only_fixed(page, "x0")
            in_step(page, "#elevation-wall-x0").click()
            # 舊表那一區的紅框（#zone-allowed-problem-）跟著表走；那一頁的紅框與三條修法由 test_gui_zone_picker_browser.py
            # 與 test_gui_zone_material_groups_browser.py 的「只放固定成品」那幾題考（乙）。輸入頁還在的是頁底那顆鈕旁邊點名紅框。
            send = in_step(page, "#zone-to-search-note")
            expect(send).to_contain_text("的紅框（只放了固定成品，程式沒得選）")
            edit_candidates(page, "x0", "whole_wall", add=(addition,))
            assert _modes(page, "x0")["whole_wall"]["allowed"] == [PLAIN_PRODUCT, addition]
            expect(send).not_to_contain_text("紅框")
        _open_only_fixed(page, "x0")
        in_step(page, "#elevation-wall-x0").click()
        open_panel(page, "x0", "whole_wall")
        pick_fixed_row(page, PLAIN_PRODUCT)
        apply_and_return(page)
        expect_mode(page, "x0", "whole_wall", "fixed")
        assert fixed_value(page, "x0", "whole_wall") == PLAIN_PRODUCT
        assert _modes(page, "x0")["whole_wall"] == {"mode": "fixed"}
        _save(page, "room109")
        _open_only_fixed(page, "floor")
        in_step(page, "#elevation-wall-floor").click()
        expect(in_step(page, "#zone-to-search-note")).to_contain_text("的紅框（只放了固定成品，程式沒得選）")
        open_panel(page, "floor", "whole_wall")
        page.locator("#zone-panel-picker-search").focus()
        expect(page.locator("#zone-panel-pick-glass_wool_48k")).to_have_count(0)
        page.locator("#zone-panel-picker-search").press("Escape")
        row_options(page, "none")
        page.locator("#zone-panel-addto-none").click()
        apply_and_return(page)
        assert _modes(page, "floor")["whole_wall"]["allowed"] == ["carpet_on_concrete", "none"]
        assert watched.page_errors == [] and watched.console_errors == []


def test_send_to_search_waits_until_every_red_box_is_handled(tmp_path: Path, browser: Browser) -> None:
    """紅框（只放了固定成品）還在的時候「開始挑材料」按不下去，旁邊點名是哪幾區的紅框（別面的也算）；處理好一區少一區，
    全處理好自己恢復。直接叫送出也照樣擋、不存不跳頁。"""
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_only_fixed(page, "x0")
        front, side = "A-1", "D-1"
        in_step(page, "#elevation-wall-x0").click()
        expect(in_step(page, "#zone-to-search")).to_be_disabled()
        expect(in_step(page, "#zone-to-search-note")).to_have_text(
            f"先處理{front}的紅框（只放了固定成品，程式沒得選），處理好才能前往最佳化材料")
        _open_only_fixed(page, "x0", "y0")
        in_step(page, "#elevation-wall-y0").click()
        note = in_step(page, "#zone-to-search-note")
        expect(note).to_contain_text(f"先處理{front}、{side}的紅框")
        expect(note).to_have_class("limit-red")
        # 停用的按鈕照樣看得清楚（審查 11-15：白字淺底太淡）：字與底的對比至少 4.5:1、不靠透明度變淡；跟紅字留間隔。
        # 找按鈕和量顏色寫在同一段裡：伺服器回應晚到會整塊重畫、換一顆新按鈕，先拿到的那顆量到一半就不在頁面上了（顏色變空字串）。
        look = cast(dict[str, float], page.evaluate(f"({CONTRAST})(document.getElementById('zone-to-search'))"))
        assert look["ratio"] >= 4.5 and look["opacity"] == 1, look
        gap = cast(float, page.evaluate("document.getElementById('zone-to-search-note').getBoundingClientRect().top"
                                        " - document.getElementById('zone-to-search').getBoundingClientRect().bottom"))
        assert gap >= 8, gap
        in_step(page, "#elevation-panel").screenshot(path=str(tmp_path / "send-blocked-by-red-box.png"))
        page.evaluate("sendToSearch()")
        # 舊表底下那一行拆了：送出那一路的回話寫在頁底那顆鈕底下（searchNote → #zone-to-search-note）。
        expect(in_step(page, "#zone-to-search-note")).to_contain_text(f"先處理{front}、{side}的紅框")
        assert page.url.startswith(base) and "/gradient" not in page.url
        assert not (tmp_path / "designs" / "room109.json").exists()

        edit_candidates(page, "y0", "whole_wall", add=("none",))
        expect(note).to_have_text(f"先處理{front}的紅框（只放了固定成品，程式沒得選），處理好才能前往最佳化材料")
        expect(in_step(page, "#zone-to-search")).to_be_disabled()
        in_step(page, "#elevation-wall-x0").click()
        edit_candidates(page, "x0", "whole_wall", add=("none",))
        expect(in_step(page, "#zone-to-search")).to_be_enabled()
        expect(note).to_have_text("交出 2 區最佳化材料；下一頁按下開始才會算")
        assert watched.page_errors == [] and watched.console_errors == []


def test_an_unknown_name_in_the_list_is_not_counted_as_a_fixed_product(tmp_path: Path, browser: Browser) -> None:
    """紅框只在清單每一種都是材料庫認得的固定成品時出現（#1176）：材料庫找不到的代號（使用者材料庫沒讀全時可能是可調材料）
    不當固定成品——不出紅框，照「材料庫找不到」那一行講；拿掉它只剩固定成品才出紅框。
    逐塊審主線第五步 agy 5B-04 起：伺服器（接了整個材料庫）認定找不到的代號在分區檢查標紅，「開始挑材料」先擋（那一區那一句點名它）
    （修前不擋，開跑時伺服器才拒；中間那一區的深度判決整個跳過）。"""
    _write(tmp_path, room109_document())
    design = tmp_path / "designs" / "room109.json"
    design.parent.mkdir(exist_ok=True)
    design.write_text(json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": "room109", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k_50mm", "ghost_material"]}},
        "y0": {"whole_wall": {"mode": "search", "allowed": ["ghost_material"]}}}}), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        for wall in ("x0", "y0"):
            in_step(page, f"#elevation-wall-{wall}").click()
            # 舊表「清單裡有材料庫找不到的：…」那一行跟著表走（丙）；右欄那一區那一句照樣點名它。紅框沒有＝頁底不點名紅框。
            expect(in_step(page, f"#wall-zone-what-{wall}-whole_wall")).to_contain_text("ghost_material")
            expect(in_step(page, "#zone-to-search-note")).not_to_contain_text("紅框")
            expect(in_step(page, "#zone-to-search")).to_be_disabled()
        in_step(page, "#elevation-wall-x0").click()
        open_panel(page, "x0", "whole_wall")
        row_options(page, "ghost_material")
        page.locator("#zone-panel-remove-ghost_material").click()
        expect(page.locator("#zone-panel-problem")).to_contain_text("只放了固定成品，程式沒得選")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        assert watched.page_errors == [] and watched.console_errors == []


def test_picking_what_the_ceiling_already_is_turns_into_keep_original(tmp_path: Path, browser: Browser) -> None:
    """#1175（老闆 11-15 天花選了跟現況同一筆吊頂，存成兩層吊頂疊在一起）：選到跟這一區原牆一模一樣的多層構造，
    網頁把做法改成「沒圈，用初始材質」、說「選的跟原本一樣，當成不貼」，那一區放的還是原本那一份。"""
    ceiling = "ceiling_fibrecement8mm_wool30_on_board_gap180"
    built = next(entry["material"] for entry in SAMPLE_USER_ENTRIES if entry["id"] == ceiling)
    document = room109_document()
    cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]["ceiling"][0]["material"] = (
        cast(dict[str, object], built))
    _write(tmp_path, document)
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-ceiling").click()
        # 整片天花構造平常不列成貼上去的處理（小框同名題蓋得到，乙）；原牆認得出是哪一筆就寫它的名字
        # （舊表下拉第一項「現在：沒貼東西（…）」→ 右欄那一區那一句，改字：拿掉「現在：」）。
        expect(in_step(page, "#wall-zone-what-ceiling-whole_wall")).to_contain_text(
            "沒貼東西（原本的天花「天花 纖維水泥板 8 mm＋岩棉毯 30 mm 平鋪在板背＋18 cm 空腔（剛背）」原樣）")
        choose_fixed(page, "ceiling", "whole_wall", ceiling, said_part="選的跟原本一樣，當成不貼")
        expect_mode(page, "ceiling", "whole_wall", "keep_original")
        # 那一列自己也寫為什麼（舊表那一列的新家：第 2 段右欄那一區，id 照舊）。
        expect(page.locator("#zone-same-ceiling-whole_wall")).to_contain_text("跟原本一樣，當成不貼")
        assert page.evaluate("structuredClone(scheme.scene.surface_zones_by_wall.ceiling[0].material)") == built
        assert _modes(page, "ceiling") == {"whole_wall": {"mode": "keep_original"}}
        in_step(page, "#elevation-panel").screenshot(path=str(tmp_path / "same-as-original.png"))
        # 那一區再改做法：那一句拿掉，改回不貼也不再出現。
        choose_mode(page, "ceiling", "whole_wall", "search")
        choose_mode(page, "ceiling", "whole_wall", "keep_original")
        expect(page.locator("#zone-same-ceiling-whole_wall")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []



@pytest.mark.parametrize("change", ["kind", "preset"])
def test_the_same_as_original_remark_goes_once_the_original_ceiling_changes(tmp_path: Path, browser: Browser, change: str) -> None:
    """「選的跟原本一樣，當成不貼」那一句（#1265 單元 3 之二收尾追加第 5 條）：只在那一區現在跟記下它的時候一樣才寫——
    之後在輸入頁「換原本的牆」把天花換成固定阻抗（kind）、或換一套構造預設（preset），原本那一面變了，那一句就不寫
    （做法照樣是不貼，主句照新的原本那一面講）。"""
    ceiling = "ceiling_fibrecement8mm_wool30_on_board_gap180"
    built = next(entry["material"] for entry in SAMPLE_USER_ENTRIES if entry["id"] == ceiling)
    document = room109_document()
    cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]["ceiling"][0]["material"] = (
        cast(dict[str, object], built))
    _write(tmp_path, document)
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-ceiling").click()
        choose_fixed(page, "ceiling", "whole_wall", ceiling, said_part="選的跟原本一樣，當成不貼")
        same = page.locator("#zone-same-ceiling-whole_wall")
        expect(same).to_contain_text("跟原本一樣，當成不貼")
        in_step(page, "#edit-wall-original").click()
        if change == "kind":
            page.locator("#material-kind-ceiling").select_option("constant_impedance")
        else:
            page.locator("#preset-ceiling").select_option("glass_wool_48k_50mm_gap50")
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy && zoneLimitsShown === zoneLimitsGeneration")
        assert page.evaluate("structuredClone(scheme.scene.surface_zones_by_wall.ceiling[0].material)") != built
        expect_mode(page, "ceiling", "whole_wall", "keep_original")
        expect(same).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []

def test_the_same_as_original_remark_goes_while_a_layer_of_the_original_ceiling_is_typed(tmp_path: Path, browser: Browser) -> None:
    """#1265 單元 3 之二收尾第二趟 B2：「換原本的牆」直接改天花構造的某一層（厚度），原本那一面就變了——右欄那一句
    「選的…跟原本一樣，當成不貼」要馬上收，不等按「檢查」、不等限制重判；也不准打斷打字（那一格還是同一格、焦點與字都在）。"""
    ceiling = "ceiling_fibrecement8mm_wool30_on_board_gap180"
    built = next(entry["material"] for entry in SAMPLE_USER_ENTRIES if entry["id"] == ceiling)
    document = room109_document()
    cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]["ceiling"][0]["material"] = (
        cast(dict[str, object], built))
    _write(tmp_path, document)
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-ceiling").click()
        choose_fixed(page, "ceiling", "whole_wall", ceiling, said_part="選的跟原本一樣，當成不貼")
        same = page.locator("#zone-same-ceiling-whole_wall")
        expect(same).to_contain_text("跟原本一樣，當成不貼")
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy && zoneLimitsShown === zoneLimitsGeneration")
        in_step(page, "#edit-wall-original").click()
        before = page.evaluate("zoneLimitsGeneration")
        layer = page.locator("#layer-ceiling-1-thickness_m")
        handle = layer.element_handle()
        layer.fill("0.05")
        expect(same).to_have_count(0)
        assert page.evaluate("zoneLimitsGeneration") == before  # 不是重判限制收掉的
        assert handle.evaluate("node => node.isConnected && document.activeElement === node && node.value === '0.05'")
        layer.press("Tab")
        expect(same).to_have_count(0)
        expect_mode(page, "ceiling", "whole_wall", "keep_original")
        assert watched.page_errors == [] and watched.console_errors == []


def test_floor_and_ceiling_are_never_called_the_original_wall(tmp_path: Path, browser: Browser) -> None:
    """#1176 第 B 支（用語表）：做法名稱六面一律「沒圈，用初始材質」；地板叫「原本的地板」、天花叫「原本的天花」，不叫原牆——
    表上每一格、底部那一行（伺服器回的那一句也照面叫）、原方案那一列都算。假房間 zone-naming-sample：地板本身是木地板、靠前牆鋪地毯，
    天花本身是那一套吊頂（另外掛一片雲板、一條吊櫃，這裡考後面那塊沒貼東西的）。牆面照舊叫原牆。"""
    _write(tmp_path, ZONE_NAMING_SCHEME)
    write_zone_naming_library(tmp_path)
    wood = "木地板 架在龍骨上（考卷假設）"
    built = "天花 礦纖板＋泡棉 45 mm＋22 cm 空腔（考卷假設）"
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "zone-naming-sample")
        in_step(page, "#elevation-wall-floor").click()
        # 舊表（#elevation-zones）拆了：表上每一格 → 第 2 段右欄清單與「每一區的位置與大小」（都在 #elevation-list 裡）；
        # 底部那一行（伺服器回的那一句）→ 小框套用後那一頁結果列上面那一行，回輸入頁前讀（said_part）。
        zones = in_step(page, "#elevation-list")
        # 舊表改做法那一路伺服器回的「：這一區放回原本的地板」只有舊表那一路會講（丙）；小框的回話（#zone-page-note）不准叫原牆，
        # 原題考的三處（地板改不貼、地板貼地毯、天花改不貼）照考，回話逐字比，免得空的那一句也算過（#1265 單元 3 之二收尾追加設計洞）。
        said = page.locator("#zone-page-note")
        choose_mode(page, "floor", "rug", "keep_original")
        expect(said).to_have_text("1 區改成「沒圈，用初始材質」")
        expect(said).not_to_contain_text("原牆")
        expect(in_step(page, "#wall-zone-what-floor-rug")).to_have_text(re.compile(rf"^原本的地板「{re.escape(wood)}」原樣，不貼東西。"))
        choose_mode(page, "floor", "auto2", "search")
        # 舊表「現在：…，程式選了」那一格 → 右欄那一句（改字：「現在存的是「…」」）；「不貼」方塊上的字跟著表走（丙）。
        expect(in_step(page, "#wall-zone-what-floor-auto2")).to_contain_text(f"現在存的是「沒貼東西（原本的地板「{wood}」原樣）」")
        # 「貼在原本的地板上（最後一層背後接原本的地板）」也是舊表那一路伺服器回的那一句（丙）。
        choose_fixed(page, "floor", "rug", "carpet_on_concrete")
        expect(said).to_have_text("1 區改成「指定材料：地毯直接鋪混凝土（文獻擬合）」")
        expect(said).not_to_contain_text("原牆")
        assert mode_words(page, "floor", "rug") == ["最佳化材料", "指定", "初始材質"]
        assert "原牆" not in zones.inner_text()
        in_step(page, "#elevation-panel").screenshot(path=str(tmp_path / "floor-words.png"))

        in_step(page, "#elevation-wall-ceiling").click()
        # 舊表下拉第一項「現在：沒貼東西（…）」→ 右欄那一句（改字：拿掉「現在：」）。
        expect(in_step(page, "#wall-zone-what-ceiling-auto1")).to_contain_text(f"沒貼東西（原本的天花「{built}」原樣）")
        choose_mode(page, "ceiling", "auto1", "keep_original")  # 「：這一區放回原本的天花」同上（丙）
        expect(said).to_have_text("1 區改成「沒圈，用初始材質」")
        expect(said).not_to_contain_text("原牆")
        expect(in_step(page, "#wall-zone-what-ceiling-auto1")).to_have_text(re.compile(rf"^原本的天花「{re.escape(built)}」原樣，不貼東西。"))
        expect(in_step(page, "#zone-numbers-ceiling-auto1")).to_contain_text("原本的天花：")
        choose_mode(page, "ceiling", "auto1", "search")
        expect(in_step(page, "#wall-zone-what-ceiling-auto1")).to_contain_text(f"現在存的是「沒貼東西（原本的天花「{built}」原樣）」")
        assert "原牆" not in zones.inner_text()
        in_step(page, "#elevation-panel").screenshot(path=str(tmp_path / "ceiling-words.png"))

        # 牆面照舊叫原牆。
        in_step(page, "#elevation-wall-yL").click()
        expect(in_step(page, "#wall-zone-what-yL-auto1")).to_contain_text("沒貼東西（原牆原樣）")
        assert watched.page_errors == [] and watched.console_errors == []


def _is_curve_of(response: Response, material_id: str) -> bool:
    return response.url.endswith("/api/material-curve") and json.loads(response.request.post_data or "{}").get("id") == material_id


@contextmanager
def _hold_other_curves(page: Page, allow_id: str) -> Iterator[list[str]]:
    """扣住 allow_id 以外材料的 /api/material-curve（交回被扣住的代號）。縮圖逐筆取（zone_overview.js drawPendingSparks），
    扣住第一批的第一筆，後面的縮圖就排不到，曲線只會由展開明細去取。離開時全部放行。"""
    held: list[Route] = []
    held_ids: list[str] = []
    released = False

    def handle(route: Route) -> None:
        material_id = json.loads(route.request.post_data or "{}").get("id")
        if released or material_id == allow_id:
            route.continue_()
        else:
            held.append(route)
            held_ids.append(material_id)

    page.route("**/api/material-curve", handle)
    try:
        yield held_ids
    finally:
        released = True
        while held:
            held.pop(0).continue_()
        page.unroute("**/api/material-curve")


def _check_tunable_vpr_choice(tmp_path: Path, browser: Browser, curve_order: str = "as_it_comes") -> None:
    """curve_order：as_it_comes 照頁面自己跑；spark_first 等「再顯示」露出的縮圖先把 VPR 曲線取回來再展開明細
    （慢機器上考卷比頁面慢時的順序，#1925）；detail_first 扣住其他縮圖，讓展開明細一定是第一個取 VPR 曲線的。"""
    from tests.engine.test_material_library_vpr import VPR, WOOL, _write_library

    _write(tmp_path, room109_document())
    _write_library(tmp_path / "materials.json", with_vpr=True)
    _old_search_design(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        assert page.evaluate(f"libraryEntry('{VPR}').front_depth_m") == [0.001, 0.003]
        assert page.evaluate(f"adjustWords(libraryEntry('{VPR}'))") == "可調：厚 60～100 mm、空腔：沒有（直接貼牆）、鋼板板厚 1～3 mm"
        hold: AbstractContextManager[list[str]] = _hold_other_curves(page, VPR) if curve_order == "detail_first" else nullcontext([])
        with hold as held:
            open_panel(page, "x0", "whole_wall")
            show_more = page.locator("#zone-material-adjustable").get_by_role("button", name="再顯示")
            # VPR 曲線只取一次（zone_overview.js）：「再顯示」露出的縮圖（visibleCurves → drawPendingSparks）或展開明細
            # （pickerDetails 的 showCurve → curveBlock），誰先誰取，後到的讀 cachedCurve 不再送。所以從按「再顯示」前就聽，
            # 收的是那唯一一次回覆。兩條都經 loadCurve 送材料庫那一筆，而不是交給搜尋的資料。
            with page.expect_response(lambda response: _is_curve_of(response, VPR)) as answer:
                if curve_order == "spark_first":
                    with page.expect_response(lambda response: _is_curve_of(response, VPR)):
                        show_more.click()
                else:
                    show_more.click()
                # 兩大類預設先列四種，展開後還是原本照面別列出的候選。
                selected = page.locator("#zone-panel-list .zv-candidate[data-choice]")
                assert selected.evaluate_all("rows => rows.map(row => row.dataset.choice)") == ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", WOOL, VPR, "none"]
                row = page.locator(f"#zone-panel-list .zv-candidate[data-choice='{VPR}']")
                if curve_order == "detail_first":
                    assert held, "沒扣到任何縮圖曲線，這一組沒有排除縮圖先取"
                row.locator(".zv-row-options > summary").press("Enter")
            assert answer.value.status == 200 and answer.value.json()["status"] == "no_precision"
            assert json.loads(answer.value.request.post_data or "{}")["kind"] == "tunable_layers"
            expect(row.locator(".zv-row-options")).to_have_attribute("open", "")
            expect(row.locator(".zv-detail-curve")).to_contain_text(answer.value.json()["message"])
        expect(row).to_contain_text("鋼板 VPR（自編）")
        expect(row).to_contain_text("可調")
        page.locator("#zone-panel").screenshot(path=str(tmp_path / "vpr-zone-panel.png"))
        page.locator("#zone-panel-cancel").click()  # 只看不改：先取消，才換得到下一面（#2103）
        page.locator("#zone-page-close").click()
        in_step(page, "#elevation-wall-floor").click()
        assert VPR not in _chips(page, "floor", "whole_wall")
        # 它只交給搜尋調：指定材料的選單（牆面、地板）照舊沒有它。
        for wall in ("x0", "floor"):
            in_step(page, f"#elevation-wall-{wall}").click()
            assert VPR not in material_values(page, wall, "whole_wall")
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_tunable_vpr_in_the_library_is_a_search_choice_on_the_zone_page(tmp_path: Path, browser: Browser) -> None:
    """#1564 第 4 支（以前 #1200 第 1 支藏起來）：材料庫有一筆可調 VPR，搜尋收它了，分區頁也要列得出來、可以不勾：
    牆面的現成清單排在使用者可最佳化材料後面；小框那一列寫鋼板板厚的範圍、背襯厚、剖面多畫鋼板那一層、深度條算進鋼板；
    地板那一面（它不是地板用的）不列。曲線照材料庫原本那一筆畫得出來，頁面不壞。"""
    _check_tunable_vpr_choice(tmp_path, browser)


@pytest.mark.parametrize("curve_order", ["spark_first", "detail_first"])
def test_tunable_vpr_curve_check_holds_whichever_takes_the_curve_first(tmp_path: Path, browser: Browser, curve_order: str) -> None:
    """#1925：縮圖與明細共用同一份曲線（zone_overview.js curves），VPR 的曲線只取一次。「再顯示」露出的縮圖先取完、
    或明細先取，考卷都要收到那一次回覆，而且明細照它畫出結果。"""
    _check_tunable_vpr_choice(tmp_path, browser, curve_order)


def test_old_mounted_door_changes_only_depth_after_save(tmp_path: Path, browser: Browser) -> None:
    document = room109_document()
    walls = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]
    door = next(entry for entry in SAMPLE_USER_ENTRIES if entry["id"] == DOOR)
    walls["x0"][0]["material"] = {"kind": "mounted_on_wall", "layers": cast(dict[str, object], door["material"])["layers"],
                                 "wall": walls["x0"][0]["material"]}
    _write(tmp_path, document)
    _sample_library(tmp_path)
    path = tmp_path / "schemes" / "room109.json"
    before = json.loads(path.read_bytes())["scene"]["surface_zones_by_wall"]["x0"][0]["material"]
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        open_panel(page, "x0", "whole_wall")
        expect(page.locator(f"#zone-panel-material-{DOOR}")).to_be_checked()
        page.locator("#zone-panel-depth").fill("220")
        apply_and_return(page)
        _save(page, "room109")
    assert json.loads(path.read_bytes())["scene"]["surface_zones_by_wall"]["x0"][0]["material"] == before
    setting = json.loads((tmp_path / "designs" / "room109.json").read_bytes())["zones"]["x0"]["whole_wall"]
    assert setting == {"mode": "fixed", "max_depth_m": 0.22}


def test_expanding_door_depth_edit_preserves_methods_until_a_material_is_chosen(tmp_path: Path, browser: Browser) -> None:
    document = room109_document()
    walls = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]
    door = next(entry for entry in SAMPLE_USER_ENTRIES if entry["id"] == DOOR)["material"]
    old = {"kind": "mounted_on_wall", "layers": cast(dict[str, object], door)["layers"], "wall": walls["x0"][0]["material"]}
    walls["x0"][0]["material"] = old
    bare = walls["xL"][0]["material"]
    _write(tmp_path, document)
    _sample_library(tmp_path)
    path = tmp_path / "designs" / "room109.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"scheme_id": "room109", "zones": {"xL": {"whole_wall": {"mode": "keep_original"}}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        for replace in (False, True):
            in_step(page, "#zone-page-open").click()
            _click_zone(page, "x0/whole_wall")
            expect(page.locator(f"#zone-panel-material-{DOOR}")).to_be_checked()
            if replace:  # 兩區做法不同一起選：先不替使用者選哪一種，選了材料才一起換
                _click_zone(page, "xL/whole_wall")
                expect(page.locator("#zone-panel [role=radio][aria-checked=true]")).to_have_count(0)
                pick_fixed_row(page, DOOR)
            else:  # 只改了最深就點另一面：不加進來（#2103），套用只寫原本那一區
                page.locator("#zone-panel-depth").fill("220")
                _click_zone(page, "xL/whole_wall")
                expect(page.locator("#zone-panel-hold")).to_be_visible()
                expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/whole_wall")
            apply_and_return(page)
            _save(page, "room109")
            saved = json.loads((tmp_path / "schemes" / "room109.json").read_bytes())["scene"]["surface_zones_by_wall"]
            settings = json.loads(path.read_bytes())["zones"]
            if replace:
                for wall in ("x0", "xL"):
                    assert saved[wall][0]["material"] == door
                    assert settings[wall]["whole_wall"]["mode"] == "fixed"
            else:
                assert saved["x0"][0]["material"] == old and saved["xL"][0]["material"] == bare
                assert settings["x0"]["whole_wall"] == {"mode": "fixed", "max_depth_m": 0.22}
                assert settings["xL"]["whole_wall"] == {"mode": "keep_original"}


def test_apply_and_search_goes_on_when_one_zone_keeps_its_unknown_wall(tmp_path: Path, browser: Browser) -> None:
    document = room109_document()
    walls = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]
    door = next(entry for entry in SAMPLE_USER_ENTRIES if entry["id"] == DOOR)["material"]
    walls["x0"][0]["material"] = door
    original = walls["xL"][0]["material"]
    walls["xL"][0]["material"] = {"kind": "mounted_on_wall", "layers": cast(dict[str, object], door)["layers"], "wall": original}
    _write(tmp_path, document)
    _sample_library(tmp_path)
    path = tmp_path / "designs" / "room109.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"scheme_id": "room109", "zones": {"x0": {"whole_wall": {"mode": "fixed", "picked_entry": DOOR}},
        "y0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k", "none"]}}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#zone-page-open").click()
        for zone in ("x0/whole_wall", "xL/whole_wall"):
            _click_zone(page, zone)
        page.locator("#zone-panel-mode-keep_original").check()
        go = page.locator("#zone-page-search")
        expect(go).to_have_text("套用，讓程式最佳化材料 ›試不同材料，找更好的")
        # 原牆不明是正常狀態（#1334 預期行為第 1 條）：按一次就套用並送去搜尋，不用按第二次。
        with page.expect_response(lambda r: r.url.endswith("/api/schemes/room109") and r.request.method == "PUT") as design:
            go.click()
        assert design.value.ok
        assert "zone_design" in cast(dict[str, object], design.value.request.post_data_json)  # 做法跟方案一起送了（#1468 A-4）
        page.wait_for_url("**/gradient?scheme=room109")
        saved = json.loads((tmp_path / "schemes" / "room109.json").read_text(encoding="utf-8"))["scene"]["surface_zones_by_wall"]
        assert saved["x0"][0]["material"] == door
        assert saved["xL"][0]["material"] == original


def test_depth_only_keeps_mounted_door_and_replacement_window(tmp_path: Path, browser: Browser) -> None:
    document = room109_document()
    walls = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]
    window_id = "side_window_glass_12mm_single"
    door = next(entry for entry in SAMPLE_USER_ENTRIES if entry["id"] == DOOR)["material"]
    window = next(entry for entry in SAMPLE_USER_ENTRIES if entry["id"] == window_id)["material"]
    mounted = {"kind": "mounted_on_wall", "layers": cast(dict[str, object], door)["layers"], "wall": walls["x0"][0]["material"]}
    walls["x0"][0]["material"] = mounted
    walls["xL"][0]["material"] = window
    _write(tmp_path, document)
    _sample_library(tmp_path)
    path = tmp_path / "designs" / "room109.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"scheme_id": "room109", "zones": {"xL": {"whole_wall": {"mode": "fixed", "picked_entry": window_id}}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#zone-page-open").click()
        _click_zone(page, "x0/whole_wall")
        expect(page.locator(f"#zone-panel-material-{DOOR}")).to_be_checked()
        _click_zone(page, "xL/whole_wall")
        page.locator("#zone-panel-depth").fill("220")
        expect(page.locator("#zone-panel-mode-fixed")).to_be_checked()
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        apply_and_return(page)
        _save(page, "room109")
        saved = json.loads((tmp_path / "schemes" / "room109.json").read_bytes())["scene"]["surface_zones_by_wall"]
        settings = json.loads(path.read_bytes())["zones"]
        assert saved["x0"][0]["material"] == mounted and saved["xL"][0]["material"] == window
        assert settings["x0"]["whole_wall"] == {"mode": "fixed", "max_depth_m": 0.22}
        assert settings["xL"]["whole_wall"] == {"mode": "fixed", "picked_entry": window_id, "max_depth_m": 0.22}


def test_crossing_original_cut_refuses_both_zones_on_each_search_click(tmp_path: Path, browser: Browser) -> None:
    original = room109_document("before-cut")
    room109_quarters(original, "xL", (510.0, 620.0, 730.0, 840.0))
    _write(tmp_path, original)
    document = room109_document()
    door = next(entry for entry in SAMPLE_USER_ENTRIES if entry["id"] == DOOR)["material"]
    walls = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])["surface_zones_by_wall"]
    walls["x0"][0]["material"] = door
    _write(tmp_path, document)
    _sample_library(tmp_path)
    path = tmp_path / "designs" / "room109.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"scheme_id": "room109", "original_scheme_id": "before-cut",
                                "zones": {"x0": {"whole_wall": {"mode": "fixed", "picked_entry": DOOR}}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#zone-page-open").click()
        for zone in ("x0/whole_wall", "xL/whole_wall"):
            _click_zone(page, zone)
        page.locator("#zone-panel-mode-search").check()
        before = page.evaluate("[scheme, zoneDesign, zonePageHasEdits()]")
        sent: list[str] = []
        page.on("request", lambda r: sent.append(r.url) if r.method == "PUT" or r.is_navigation_request() else None)
        for _ in range(2):
            with page.expect_response("**/api/zone-material/batch") as batch:
                page.get_by_role("button", name="套用，讓程式最佳化材料 ›").click()
            assert batch.value.status == 400
            reason = batch.value.json()
            assert (reason["index"], reason["wall"], reason["zone"]) == (1, "xL", "whole_wall")
            assert "切線劃過" in reason["reason"]
            # 等這次送搜尋的處理結束，再核對兩區、未存旗標、選區和存檔請求。
            page.wait_for_function("!document.body.inert")
            expect(page.locator("#zone-page-note")).to_contain_text("一區都沒改")
            assert page.evaluate("[scheme, zoneDesign, zonePageHasEdits()]") == before
            expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/whole_wall xL/whole_wall")
            expect(page.locator("#zone-panel-mode-search")).to_be_checked()
            assert sent == []


def test_search_leaves_a_picked_bare_panel_alone_when_the_original_wall_is_unknown(tmp_path: Path, browser: Browser) -> None:
    """第 4 包複審 H2：前牆整面選了 63 mm 的裸構造（沒指原方案，看不出原牆），再交給搜尋：修前網頁改成最佳化、
    選料紀錄丟掉，把那一塊當成牆在前面再加層，深度上限量不到它；下一次「用初始材質」就記成原牆。
    門那種直接取代牆面的照舊當背後的牆（上一題）；選上去的裸構造不准，這一區留在指定材料、紀錄留著，上面那句點名。"""
    from tests.engine._construction_cases import construction

    panel = construction("air", id="bare_panel", label="自編整塊面板")
    _write(tmp_path, room109_document())
    _sample_library(tmp_path, panel)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        choose_fixed(page, "x0", "whole_wall", "bare_panel")
        assert page.evaluate("zoneSetting('x0', 'whole_wall')")["picked_entry"] == "bare_panel"
        in_step(page, "#zone-page-open").click()
        _click_zone(page, "x0/whole_wall")
        page.locator("#zone-panel-mode-search").check()
        with page.expect_response("**/api/zone-material/batch") as batch:
            page.locator("#zone-panel-apply").click()
        assert batch.value.json()["changes"][0]["origin"] == "unknown"
        note = page.locator("#zone-page-note")
        expect(note).to_contain_text("A-1")
        expect(note).to_contain_text("「自編整塊面板」是之前選上去的")
        expect(note).not_to_contain_text("改成「最佳化材料」")
        setting = page.evaluate("zoneSetting('x0', 'whole_wall')")
        assert (setting["mode"], setting.get("picked_entry")) == ("fixed", "bare_panel")


def test_search_uses_the_assigned_door_as_backing_and_names_its_zone(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, room109_document())
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        choose_fixed(page, "x0", "whole_wall", DOOR)
        door = page.evaluate("zoneList('x0')[0].material")
        name = page.evaluate("id => libraryEntry(id).label", DOOR)
        in_step(page, "#zone-page-open").click()
        _click_zone(page, "x0/whole_wall")
        page.locator("#zone-panel-mode-search").check()
        page.locator("#zone-panel-apply").click()
        note = page.locator("#zone-page-note")
        expect(note).to_contain_text("1 區改成「最佳化材料」")
        expect(note).to_contain_text("A-1")
        expect(note).to_contain_text(f"「{name}」當作最佳化時背後的牆面")
        expect(page.locator("#zone-panel")).to_have_count(0)
        page.locator("#zone-page-close").click()
        _save(page, "room109")
        saved = json.loads((tmp_path / "schemes" / "room109.json").read_bytes())["scene"]["surface_zones_by_wall"]
        settings = json.loads((tmp_path / "designs" / "room109.json").read_bytes())["zones"]["x0"]["whole_wall"]
        assert saved["x0"][0]["material"] == door
        assert settings["mode"] == "search" and "none" in settings["allowed"] and "picked_entry" not in settings


def test_a_list_naming_a_missing_material_says_so_instead_of_over_the_limits(tmp_path: Path, browser: Browser) -> None:
    """雲端新增 C-3：准用清單裡有材料庫找不到的代號（ghost_material，考卷自編的名字），伺服器把那一區標紅、「開始挑材料」擋下
    （逐塊審主線第五步 agy 5B-04）。擋下的那一句要講「材料庫找不到」，不准講成「超過限制」（這一區沒有超過任何限制）：
    輸入頁頁底那一句、「這間房貼什麼」那一頁按鈕底下那一句都一樣。修前兩處照「標紅的區超過限制」「有超過限制的區要先改」寫。"""
    _write(tmp_path, room109_document())
    design = tmp_path / "designs" / "room109.json"
    design.parent.mkdir(exist_ok=True)
    design.write_text(json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": "room109", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k_50mm", "ghost_material"]}}}}), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        codes = cast(list[str], page.evaluate("""[...Object.values(zoneLimits.zones ?? {}).flatMap(items => Object.values(items)),
            ...Object.values(zoneLimits.walls ?? {}), zoneLimits.design ?? []].flat().filter(line => line.level === 'red').map(line => line.code)"""))
        assert codes == ["allowed_unknown"], codes
        note = in_step(page, "#zone-to-search-note")
        expect(in_step(page, "#zone-to-search")).to_be_disabled()
        expect(note).not_to_contain_text("超過限制")
        expect(note).to_contain_text("找不到")
        open_zone_page(page)
        why = page.locator("#zone-page-search-why")
        expect(why).not_to_contain_text("超過限制")
        expect(why).to_contain_text("找不到")
        expect(page.locator("#zone-page-blocked > p")).not_to_contain_text("超過限制")
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_top_bar_counts_a_missing_material_apart_from_the_limits(tmp_path: Path, browser: Browser) -> None:
    """雲端新增 C-3 的頂條那一半（協調方 12-04 加）：同上一題，准用清單裡只有一個材料庫找不到的代號、沒有任何超過限制。
    03 頂條那一顆字講「材料庫找不到」，不准講成「1 條超過限制」（修前頂條只寫條數加「超過限制」）。"""
    _write(tmp_path, room109_document())
    design = tmp_path / "designs" / "room109.json"
    design.parent.mkdir(exist_ok=True)
    design.write_text(json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": "room109", "zones": {
        "x0": {"whole_wall": {"mode": "search", "allowed": ["glass_wool_48k_50mm", "ghost_material"]}}}}), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        show_step(page, "03")
        limits = page.locator("#check-limits")
        expect(limits).to_contain_text("找不到")
        expect(limits).not_to_contain_text("超過限制")
        assert watched.page_errors == [] and watched.console_errors == []
