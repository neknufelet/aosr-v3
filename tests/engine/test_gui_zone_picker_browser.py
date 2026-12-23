"""在分區頁以實際選區、候選清單與存檔驗證選材小框。"""
import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Locator, Page, expect

from tests.engine._zone_material_steps import open_groups, show_all_picker_matches
from tests.engine._zone_material_steps import pick_fixed_row, row_options
from tests.engine._construction_cases import construction
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._construction_gui_server import shared_real_server
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_vpr_reference import HIT
from tests.engine.test_gui_vpr_reference_browser import (
    COMPUTED_MS, _click_zone as click_reference_zone, _no_library, _open_page, _prepare as prepare_reference,
)
from tests.engine.test_gui_zone_material_pick_browser import (
    FLOOR_ONLY, FRONT, ONLY_48K, PLAIN_PRODUCT, _TEXT_STYLES, _add_candidate, _boss_room, _design,
)
from tests.engine.test_gui_zone_overview_browser import SAMPLE, WOOLS
from tests.engine.test_gui_zone_overview_tasks_browser import (
    _ALLOWED, _SELECTED, _apply, _click_zone, _expect_value, _open_overview, _prepare, _send_to_search, _settled, _stored,
)
from tests.engine._input_step import in_step


def test_picker_lists_only_selected_candidates_and_filters_both_groups(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        rows = page.locator("#zone-panel-list .zv-candidate[data-choice]")
        _expect_value(page, "() => [...document.querySelectorAll('#zone-panel-list .zv-candidate[data-choice]')].map(row => row.dataset.choice)",
                      [WOOLS[0], WOOLS[1], "none"])
        expect(page.locator("#zone-panel-picker")).to_be_visible()
        page.locator("#zone-panel-picker-search").focus()
        search = page.locator("#zone-panel-picker-search")
        expect(search).to_be_focused()
        elsewhere = page.evaluate("""zoneLibrary.filter(e => (e.kind === 'optimizable' || fixedCandidate(e)) &&
            e.backing !== 'zone_wall' && !e.placement.surfaces.includes('yL')).length""")
        expect(page.locator(".zv-picker-foot")).to_contain_text(f"只能貼在別面的 {elsewhere} 筆不列")
        search.fill("玻璃")
        show_all_picker_matches(page)
        for group, kind in (("#zone-material-fixed", "fixed"), ("#zone-material-adjustable", "optimizable")):
            options = page.locator(group).get_by_role("checkbox")
            assert options.count() and kind in options.evaluate_all("rows => rows.map(row => row.dataset.entryKind)")
            for option in options.all():
                highlight = option.locator("strong mark")
                expect(highlight, f"{option.get_attribute('id')} 應標亮「玻璃」").to_have_text("玻璃")
                expect(highlight).to_be_visible()
                expect(option.locator(".zv-description")).to_be_visible()
        search.fill("NoMatch")
        expect(page.locator("#zone-panel-form")).to_contain_text("沒有符合「NoMatch」的")
        search.press("Escape")
        expect(search).to_have_value("")
        page.locator("#zone-panel-picker-search").focus()
        search.fill("96k")
        search.press("Enter")
        expect(search).to_have_value("")
        assert rows.evaluate_all("rows => rows.map(row => row.dataset.choice)") == WOOLS
        assert watched.page_errors == []


def _visible_candidate_texts(page: Page, rows: Locator) -> list[str]:
    # 每次都展開同一批候選列的選項，讀取畫面實際顯示的範圍、區號與動作。
    # 先等面板畫的是伺服器判決後那一版（暫定列之後還會重畫一次，展開的選項會被收起）。
    expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
    page.locator("#zone-panel h2").hover()
    for menu in rows.locator(".zv-row-options").all():
        if menu.get_attribute("open") is None:
            menu.locator("summary").press("Enter")
    return cast(list[str], rows.evaluate_all("""rows => rows.map(row => {
        let text = row.innerText;
        for (const plot of row.querySelectorAll(".zv-detail-curve")) {
            if (plot.getClientRects().length && plot.innerText) text = text.replace(plot.innerText, "");
        }
        return text.split("\\n").filter(Boolean).join("\\n");
    })"""))


def test_only_and_undo_restore_each_zones_draft_and_ranges(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    design = tmp_path / "designs" / f"{SAMPLE}.json"
    original = design.read_bytes()
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        for zone in ("z3", "auto2", "auto1"):
            _click_zone(page, f"yL/{zone}")
        row_options(page, "glass_wool_48k")
        page.locator("#zone-panel-range-toggle-glass_wool_48k").click()
        high = page.locator("#zone-panel-range-glass_wool_48k-porous-high")
        high.select_option("0.1")
        rows = page.locator("#zone-panel-list .zv-candidate[data-choice]")
        before = _visible_candidate_texts(page, rows)
        row_options(page, "glass_wool_24k")
        page.locator("#zone-panel-only-glass_wool_24k").click()
        notice = page.locator("#zone-panel-notice")
        for words in ("A-3", "A-4", "A-5", "48K 玻璃棉（2 區有）", "96K 玻璃棉（1 區有）", "「也可以不貼」沒動"):
            expect(notice).to_contain_text(words)
        first_step = _visible_candidate_texts(page, rows)
        expect(page.locator("#zone-panel-none-row")).to_have_attribute("data-state", "all")
        row_options(page, "none")
        page.locator("#zone-panel-remove-none").click()
        expect(page.locator("#zone-panel-none-row")).to_have_attribute("data-state", "none")
        assert design.read_bytes() == original
        page.locator("#zone-panel-undo").click()
        assert _visible_candidate_texts(page, rows) == first_step
        expect(page.locator("#zone-panel-none-row")).to_have_attribute("data-state", "all")
        expect(notice).to_contain_text("已只留")
        page.locator("#zone-panel-undo").click()
        assert _visible_candidate_texts(page, rows) == before
        expect(high).to_have_value("0.1")
        expect(notice).to_have_count(0)
        assert design.read_bytes() == original
        assert watched.page_errors == []


def test_partial_none_and_material_actions_save_only_the_affected_zones(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/auto2")
        row_options(page, "none")
        page.locator("#zone-panel-remove-none").click()
        _apply(page)
        for zone in ("z3", "auto2", "auto1"):
            _click_zone(page, f"yL/{zone}")
        expect(page.locator("#zone-panel-addto-none")).to_have_text("加到 1 區")
        row_options(page, "glass_wool_48k")
        page.locator("#zone-panel-remove-glass_wool_48k").click()
        notice = page.locator("#zone-panel-notice")
        for words in ("A-3", "A-4", "48K 玻璃棉", "「也可以不貼」沒動"):
            expect(notice).to_contain_text(words)
        expect(notice).not_to_contain_text("A-5")
        row_options(page, "glass_wool_24k")
        page.locator("#zone-panel-addto-glass_wool_24k").click()
        expect(notice).to_contain_text("A-4")
        row_options(page, "none")
        page.locator("#zone-panel-remove-none").click()
        expect(page.locator("#zone-panel-pick-none")).not_to_be_checked()
        expect(page.locator("#zone-panel-remove-none")).to_have_count(0)
        expect(page.locator("#zone-panel-addto-none")).to_have_text("加上")
        row_options(page, "none")
        page.locator("#zone-panel-addto-none").click()
        expect(page.locator("#zone-panel-addto-none")).to_have_count(0)
        _apply(page)
        _send_to_search(page)
        assert watched.page_errors == []
    zones, _ = _stored(tmp_path)
    for zone in ("z3", "auto2", "auto1"):
        expected = [WOOLS[1], "none"] + ([WOOLS[2]] if zone == "auto2" else [])
        setting = cast(dict[str, object], zones["yL"][zone])
        assert sorted(cast(list[str], setting["allowed"])) == sorted(expected)


def test_mixed_methods_name_the_actual_starting_list_and_previous_product(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        page.locator("#zone-whole-yL").click()
        panel = page.locator("#zone-panel")
        expect(panel).to_contain_text("現在：2 區指定材料、3 區最佳化材料")
        page.locator("#zone-panel-mode-search").check()
        for number in ("A-1", "A-2"):
            choices = panel.locator(".zv-candidate").evaluate_all("""(rows, n) => rows.filter(row =>
                [...row.querySelectorAll(".zv-num.has")].some(dot => dot.textContent === n)).map(row => row.dataset.choice)""", number)
            assert set(choices) == {WOOLS[0], WOOLS[1], "none"}
        expect(panel).to_contain_text("A-1、A-2 原本指定材料的 自編前牆吸音板 沒放進清單")
        assert watched.page_errors == []


def test_picker_width_and_readability_in_four_panel_states(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 960})
        _open_overview(page)
        _click_zone(page, "yL/z3")
        panel = page.locator("#zone-panel")
        # #1342 照稿（IA03）：小框住在右欄裡，跟右欄的內容一樣寬。
        assert panel.evaluate("""p => { const side = p.closest('.zv-side'), style = getComputedStyle(side);
            const inner = side.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
            return Math.abs(p.getBoundingClientRect().width - inner) <= 1; }""")
        for state in ("single", "multiple", "range", "picker", "floor"):
            if state == "multiple":
                _click_zone(page, "yL/auto2")
                row_options(page, "glass_wool_48k")
            elif state == "range":
                row_options(page, "glass_wool_48k")
                page.locator("#zone-panel-range-toggle-glass_wool_48k").click()
            elif state == "picker":
                page.locator("#zone-panel-picker-search").focus()
            elif state == "floor":
                page.locator("#zone-panel-cancel").click()
                _click_zone(page, "floor/auto1")
                page.locator("#zone-panel-mode-search").check()
                expect(panel.locator(".zv-form-note")).to_contain_text("這裡沒有可調的材料")
            samples = panel.evaluate(_TEXT_STYLES)
            assert samples and all(row["size"] >= 13 and row["contrast"] >= 4.5 for row in samples), (state, [row for row in samples if row["size"] < 13 or row["contrast"] < 4.5])
            if state == "multiple":
                markers = [row for row in samples if "border" in row]
                assert {row["stroke"] for row in markers} == {"solid", "dashed"}
                assert all(row["border"] >= 3 for row in markers), markers
            assert page.evaluate("document.documentElement.scrollWidth <= 1440")
        assert watched.page_errors == []


def test_only_names_the_face_that_cannot_take_it_and_keeps_that_faces_none(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": ONLY_48K}},
                                "floor": {"auto2": {"mode": "search", "allowed": [FLOOR_ONLY, WOOLS[0], "none"]}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        _click_zone(page, "floor/auto2")
        row_options(page, "glass_wool_48k")
        page.locator("#zone-panel-only-glass_wool_48k").click()
        notice = page.locator("#zone-panel-notice")
        expect(notice).to_contain_text("E-2 貼不了 48K 玻璃棉")
        expect(notice).to_contain_text("E-2 只剩「也可以不貼」")
        _apply(page)
        assert page.evaluate(_ALLOWED) == {"floor/auto2": ["none"], "yL/z3": ONLY_48K}


def test_missing_candidate_can_be_removed_and_a_product_alone_blocks_apply(tmp_path: Path, browser: Browser) -> None:
    missing = "sample_missing"
    _prepare(tmp_path, _design({"yL": {"z1": {"mode": "search", "allowed": [missing, PLAIN_PRODUCT]}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        expect(page.locator(f"#zone-panel-row-{missing}")).to_contain_text("照原樣留著，開跑時伺服器會點名")
        row_options(page, missing)
        page.locator(f"#zone-panel-remove-{missing}").click()
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        expect(page.locator("#zone-panel-problem")).to_contain_text("只放了固定成品，程式沒得選。")
        page.locator("#zone-panel-undo").click()
        expect(page.locator("#zone-panel-apply")).to_be_enabled()


def test_add_to_missing_zone_preserves_an_existing_candidate_on_an_ineligible_face(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path, _design({
        "yL": {"z3": {"mode": "search", "allowed": ["none"]}},
        "floor": {"auto1": {"mode": "search", "allowed": ONLY_48K},
                  "auto2": {"mode": "search", "allowed": ["none"]}},
    }))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        for zone in ("yL/z3", "floor/auto1", "floor/auto2"):
            _click_zone(page, zone)
        expect(page.locator("#zone-panel-row-glass_wool_48k")).to_contain_text("2 區那一面貼不了這一種，不會加")
        row_options(page, "glass_wool_48k")
        add = page.locator("#zone-panel-addto-glass_wool_48k")
        expect(add).to_have_text("加到 1 區")
        add.click()
        _apply(page)
        _send_to_search(page)
    zones, _ = _stored(tmp_path)
    assert zones == {"floor": {"auto1": {"mode": "search", "allowed": ONLY_48K},
                                "auto2": {"mode": "search", "allowed": ["none"]}},
                     "yL": {"z3": {"mode": "search", "allowed": ["none", WOOLS[0]]}}}


def test_adding_the_previously_pasted_product_clears_its_reminder_until_undo(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        page.locator("#zone-whole-yL").click()
        page.locator("#zone-panel-mode-search").check()
        missing = page.locator("#zone-panel .zv-start-note").filter(has_text="沒放進清單")
        expect(missing).to_contain_text("A-1、A-2 原本指定材料的 自編前牆吸音板")
        _add_candidate(page, "sample_front_panel")
        expect(missing).to_have_count(0)
        expect(page.locator("#zone-panel-row-sample_front_panel")).to_have_attribute("data-state", "all")
        for choice in (WOOLS[0], WOOLS[1], "none"):
            assert {"A-1", "A-2"} <= set(page.locator(f"#zone-panel-options-{choice} .zv-num.has").all_text_contents())
        page.locator("#zone-panel-undo").click()
        expect(missing).to_contain_text("A-1、A-2 原本指定材料的 自編前牆吸音板")


def test_pasted_reference_explanation_meets_the_panel_font_and_contrast_minimum(tmp_path: Path, browser: Browser) -> None:
    prepare_reference(tmp_path)
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        click_reference_zone(page, "x0/a")
        pick_fixed_row(page, HIT)
        note = page.locator("#zone-panel-ref-note")
        page.locator("#zone-panel-preview > summary").click()
        expect(note).to_be_visible(timeout=COMPUTED_MS)
        note.locator("summary").click()
        expect(note.locator("details p")).to_be_visible()
        samples = page.locator("#zone-panel").evaluate(_TEXT_STYLES)
        assert any(row["words"] == "藍底：" for row in samples)
        assert [row for row in samples if row["size"] < 13 or row["contrast"] < 4.5] == []


def test_unread_library_explains_why_the_panel_cannot_list_candidates(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _no_library(page)
        _open_overview(page)
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-search").check()
        expect(page.locator("#zone-panel-search-from")).to_have_text("程式從全部可調材料與「不貼」裡選（材料庫沒讀全，列不出是哪幾種）")
        expect(page.locator("#zone-panel-list")).to_have_count(0)
        expect(page.locator("#zone-panel-add")).to_have_count(0)


def test_stored_covered_product_can_be_removed_after_unchecking_family(tmp_path: Path, browser: Browser) -> None:
    product = "glass_wool_48k_50mm"
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": [WOOLS[0], product, "none"]}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        row = page.locator(f"#zone-panel-row-{product}")
        expect(row).to_have_count(0)
        page.locator(f"#zone-panel-pick-{WOOLS[0]}").click()
        expect(row.get_by_role("checkbox")).to_be_checked()
        row.get_by_role("checkbox").click()
        page.get_by_role("searchbox", name="找材料").fill(WOOLS[0])
        page.locator(f"#zone-panel-pick-{WOOLS[0]}").click()
        page.get_by_role("searchbox", name="找材料").fill("")
        expect(page.locator(f"#zone-panel-pick-{product}")).to_have_count(0)
        detail = page.locator(f"#zone-panel-members-{WOOLS[0]}")
        detail.locator("summary").click()
        expect(detail.locator(f"[data-member={product}]")).to_be_visible()
        _apply(page)
        assert page.evaluate(_ALLOWED) == {"yL/z3": ONLY_48K}


HELD = "這裡改的還沒套用，先按套用或取消，再選別區。"


def _prepare_two_cards(tmp_path: Path) -> None:
    front: dict[str, object] = dict.fromkeys(("z1", "z2", "z3", "auto1", "auto2"), {"mode": "search", "allowed": ONLY_48K})
    _prepare(tmp_path, _design({"yL": front, "ceiling": {"z1": {"mode": "search", "allowed": WOOLS}}}))


def test_another_group_cannot_be_picked_over_a_draft_and_loads_its_own_list_after_cancel(tmp_path: Path, browser: Browser) -> None:
    _prepare_two_cards(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        page.locator("#zone-group-2-select").click()
        row_options(page, "glass_wool_48k")
        page.locator("#zone-panel-remove-glass_wool_48k").click()
        page.locator("#zone-panel-depth").fill("125")
        fixed = page.locator("#zone-panel-mode-fixed")
        fixed.check()
        picked = page.evaluate(_SELECTED)
        expect(page.locator("#zone-group-select")).to_have_count(0)  # 改一區開著：清單收起來，點不到另一組
        _click_zone(page, FRONT[0])
        expect(page.locator("#zone-panel-hold")).to_have_text(HELD)
        assert page.evaluate(_SELECTED) == picked
        expect(fixed).to_be_checked()
        page.locator("#zone-panel-mode-search").check()
        expect(page.locator("#zone-panel-depth")).to_have_value("125")
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-group-select").click()  # 取消後整組選另一列：清單是那一組存著的，不是剛才的草稿
        assert set(page.evaluate(_SELECTED)) == set(FRONT)
        expect(page.locator("#zone-panel-depth")).not_to_have_value("125")
        assert page.locator("#zone-panel-list [data-choice]").evaluate_all("rows => rows.map(r => r.dataset.choice)") == [WOOLS[0], "none"]
        _apply(page)
        assert page.evaluate(_ALLOWED) == {**dict.fromkeys(FRONT, ONLY_48K), "ceiling/z1": WOOLS}


def test_picking_a_card_scrolls_the_panel_heading_into_view(tmp_path: Path, browser: Browser) -> None:
    _prepare_two_cards(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 700})
        _open_overview(page)
        open_groups(page)
        # 等限制檢查回來、清單重畫完再捲（5c 第二趟整套撞到：捲到一半那張卡片被重畫換掉，Element is not attached）。
        _settled(page)
        button = page.locator("#zone-group-2-select")
        button.scroll_into_view_if_needed()
        button.click()
        # 同一次排版讀取標題和面板，避免候選回覆重畫時量到上一個已拆掉的節點。
        heading, panel = page.evaluate("""() => ['#zone-panel h2', '#zone-panel'].map(selector =>
            document.querySelector(selector).getBoundingClientRect().toJSON())""")
        assert heading["height"] > 0 and heading["width"] > 0
        assert 0 <= heading["y"] <= 700 - heading["height"]
        assert panel["height"] > 0 and panel["width"] > 0
        assert 8 <= panel["y"] < 700


@pytest.mark.parametrize("action", ["remove-glass_wool_24k", "only-glass_wool_48k"])
def test_a_list_action_holds_the_selection_and_cancel_discards_it(tmp_path: Path, browser: Browser, action: str) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        before = page.evaluate(_ALLOWED)
        row_options(page, action.split("-", 1)[1])
        page.locator(f"#zone-panel-{action}").click()
        _click_zone(page, "yL/auto1")  # 改到一半點別區：選區不換、剛才那一下還在
        expect(page.locator("#zone-panel-hold")).to_have_text(HELD)
        assert page.evaluate(_SELECTED) == ["yL/z3"]
        expect(page.locator("#zone-panel-undo")).to_have_count(1)
        page.locator("#zone-panel-cancel").click()  # 取消就放掉，不帶到新選的區
        _click_zone(page, "yL/z3")
        _click_zone(page, "yL/auto1")
        expect(page.locator("#zone-panel-row-glass_wool_24k")).to_be_visible()
        expect(page.locator("#zone-panel-undo")).to_have_count(0)
        _apply(page)
        assert page.evaluate(_ALLOWED) == before


@pytest.mark.parametrize("change", ["add", "panel-drop", "wall-whole"])
def test_a_list_draft_holds_the_selection_in_fixed_mode_too(
    tmp_path: Path, browser: Browser, change: str,
) -> None:
    allowed = {"z1": ONLY_48K, "z2": ["none"], "z3": WOOLS, "auto1": [WOOLS[1], "none"], "auto2": ONLY_48K}
    _prepare(tmp_path, _design({"yL": {key: {"mode": "search", "allowed": ids} for key, ids in allowed.items()}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        if change == "panel-drop":
            _click_zone(page, "yL/auto1")
        row_options(page, "glass_wool_24k")
        page.locator("#zone-panel-remove-glass_wool_24k").click()
        page.locator("#zone-panel-mode-fixed").check()
        if change == "panel-drop":
            page.locator("#zone-panel-zones > summary").click()
            page.locator("#zone-panel-drop-yL-auto1").click()
        elif change == "wall-whole":
            page.locator("#zone-whole-yL").click()
        else:
            _click_zone(page, "yL/auto1")
        expect(page.locator("#zone-panel-hold")).to_have_text(HELD)
        assert page.evaluate(_SELECTED) == (["yL/z3", "yL/auto1"] if change == "panel-drop" else ["yL/z3"])
        expect(page.locator("#zone-panel-mode-fixed")).to_be_checked()
        page.locator("#zone-panel-cancel").click()
        for zone in ("yL/z3", "yL/auto1", "yL/auto2"):
            _click_zone(page, zone)
        page.locator("#zone-panel-mode-search").check()
        expect(page.locator("#zone-panel-undo")).to_have_count(0)
        expect(page.locator("#zone-panel-row-glass_wool_24k")).to_be_visible()
        _apply(page)
        assert page.evaluate(_ALLOWED) == {f"yL/{key}": ids for key, ids in allowed.items()}


@pytest.mark.parametrize("change", ["drop", "whole"])
def test_a_range_only_draft_holds_the_selection_until_cancelled(
    tmp_path: Path, browser: Browser, change: str,
) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        _click_zone(page, "yL/auto1")
        page.locator("#zone-panel-depth").fill("160")
        row_options(page, "glass_wool_48k")
        toggle = page.locator("#zone-panel-range-toggle-glass_wool_48k")
        toggle.click()
        high = page.locator("#zone-panel-range-glass_wool_48k-porous-high")
        high.select_option("0.1")
        if change == "whole":
            page.locator("#zone-panel-zones > summary").click()
            page.locator("#zone-panel-whole").click()
        else:
            _click_zone(page, "yL/auto1")
        expect(page.locator("#zone-panel-hold")).to_have_text(HELD)
        assert sorted(page.evaluate(_SELECTED)) == ["yL/auto1", "yL/z3"]
        expect(page.locator("#zone-panel-depth")).to_have_value("160")
        expect(page.locator("#zone-panel-mode-search")).to_be_checked()
        expect(high).to_have_value("0.1")
        page.locator("#zone-panel-cancel").click()  # 取消才放掉：重新選起來是存著的那一份
        _click_zone(page, "yL/z3")
        row_options(page, "glass_wool_48k")
        expect(toggle).to_have_attribute("aria-expanded", "false")
        toggle.click()
        expect(high).to_have_value("0.2")


def test_undo_restores_removed_ranges_and_keeps_later_edits_on_surviving_rows(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        row_options(page, "glass_wool_24k")
        page.locator("#zone-panel-range-toggle-glass_wool_24k").click()
        removed = page.locator("#zone-panel-range-glass_wool_24k-porous-high")
        removed.select_option("0.1")
        row_options(page, "glass_wool_24k")
        page.locator("#zone-panel-remove-glass_wool_24k").click()
        row_options(page, "glass_wool_48k")
        other = page.locator("#zone-panel-range-toggle-glass_wool_48k")
        other.click()
        survivor = page.locator("#zone-panel-range-glass_wool_48k-cavity-high")
        survivor.fill("13")
        page.locator("#zone-panel-undo").click()
        expect(removed).to_have_value("0.1")
        expect(other).to_have_attribute("aria-expanded", "false")
        other.click()
        expect(survivor).to_have_value("13")


def test_previous_reference_reminder_gives_the_disabled_options_reason(tmp_path: Path, browser: Browser) -> None:
    prepare_reference(tmp_path)
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        click_reference_zone(page, "x0/a")
        pick_fixed_row(page, HIT)
        _apply(page)
        click_reference_zone(page, "x0/a")
        page.locator("#zone-panel-mode-search").check()
        page.locator("#zone-panel-picker-search").fill(HIT)
        option = page.locator(f"#zone-panel-pick-{HIT}")
        expect(option).to_be_disabled()
        note = page.locator(".zv-start-note").filter(has_text="沒放進清單")
        expect(note).to_contain_text(option.locator(".zv-covered-why").inner_text())
        expect(note).not_to_contain_text("要用就從")


def test_starting_list_names_the_other_face_that_cannot_take_the_previous_product(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        _click_zone(page, "floor/auto1")
        page.locator("#zone-panel-mode-search").check()
        note = page.locator(".zv-start-note").filter(has_text="原本指定材料的 自編前牆吸音板")
        expect(note).to_have_text("A-1 原本指定材料的 自編前牆吸音板 沒放進清單，選中的另一面（地板）貼不了這一筆")


def _append_material(tmp_path: Path, entry: dict[str, object]) -> None:
    path = tmp_path / "materials.json"
    data = json.loads(path.read_bytes())
    data["materials"].append(entry)
    path.write_text(json.dumps(data))


def test_range_description_names_fixed_parts_and_the_tighter_depth_limit(tmp_path: Path, browser: Browser) -> None:
    wool = "sample_capped_wool"
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": [wool, "none"]}}}))
    _append_material(tmp_path, {**SAMPLE_USER_ENTRIES[0], "id": wool, "label": "自編可調空腔"})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        words = page.locator(f"#zone-panel-row-{wool} .zv-range")
        expected = "棉厚 75 mm 不調背後空腔 0–120 mm"
        expect(words).to_have_text(expected + "兩個加起來最多 180 mm（材料本身）")
        depth = page.locator("#zone-panel-depth")
        depth.fill("200")
        expect(words).to_have_text(expected + "兩個加起來最多 180 mm（材料本身）")
        depth.fill("120")
        expect(words).to_have_text(expected + "兩個加起來最多 120 mm（這一區最深）")
        row_options(page, wool)
        page.locator(f"#zone-panel-remove-{wool}").click()
        page.locator("#zone-panel-picker-search").fill(wool)
        expect(page.locator(f"#zone-panel-pick-{wool} .zv-description")).to_have_text("可以在這一區的 120 mm 內調：空腔 0–45 mm")


def test_depth_limit_is_shown_only_when_it_restricts_the_stack(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        direct = page.locator("#zone-panel-row-glass_wool_24k .zv-range")
        cavity = page.locator("#zone-panel-row-glass_wool_48k .zv-range")
        direct_words = "棉厚 50–200 mm背後空腔 沒有（直接貼牆）"
        cavity_words = "棉厚 50–200 mm背後空腔 0–250 mm"
        expect(direct).to_have_text(direct_words)
        depth = page.locator("#zone-panel-depth")
        depth.fill("150")
        expect(cavity).to_have_text(cavity_words + "兩個加起來最多 150 mm（這一區最深）")
        expect(direct).to_have_text(direct_words + "總厚最多 150 mm（這一區最深）")
        for limit in ("200", "250"):
            depth.fill(limit)
            expect(direct).to_have_text(direct_words)
            expect(cavity).to_have_text(cavity_words + f"兩個加起來最多 {limit} mm（這一區最深）")
        page.locator("#zone-panel-cancel").click()
        _click_zone(page, "yL/z3")
        _click_zone(page, "yL/auto2")
        depth.fill("250")
        expect(cavity).to_have_text(cavity_words + "兩個加起來最多 250 mm（這幾區最深）")


def test_rows_only_offer_range_and_only_buttons_when_they_can_act(tmp_path: Path, browser: Browser) -> None:
    still = "one_thickness"
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": [still, FLOOR_ONLY, "none"]}}}))
    _append_material(tmp_path, {**SAMPLE_USER_ENTRIES[0], "id": still, "label": "自編單一厚度",
                     "porous_thickness": {"adjustable": True, "choices_m": [0.075], "range_m": [0.075, 0.075], "initial_m": 0.075},
                     "cavity": {"adjustable": False, "range_m": [0.1, 0.1], "initial_m": 0.1}, "suggested_total_depth_m": 0.175})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        for entry in (still, FLOOR_ONLY):
            row_options(page, entry)
            expect(page.locator(f"#zone-panel-remove-{entry}")).to_be_visible()
        expect(page.locator(f"#zone-panel-range-toggle-{still}")).to_have_count(0)
        expect(page.locator(f"#zone-panel-only-{FLOOR_ONLY}")).to_have_count(0)
        words = page.locator(f"#zone-panel-row-{still} .zv-range")
        expect(words).to_have_text("棉厚 75 mm 不調背後空腔 100 mm 不調")


def test_cross_face_footer_counts_only_candidates_omitted_for_placement(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": ONLY_48K}},
                                "floor": {"auto1": {"mode": "search", "allowed": ["none"]}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        _click_zone(page, "floor/auto1")
        row_options(page, "glass_wool_48k")
        page.locator("#zone-panel-remove-glass_wool_48k").click()
        page.locator("#zone-panel-picker-search").focus()
        omitted = page.evaluate("""zoneLibrary.filter(e => (e.kind === 'optimizable' || fixedCandidate(e)) &&
            e.id !== 'glass_wool_48k' && ['yL', 'floor'].some(w => !e.placement.surfaces.includes(w))).length""")
        expect(page.locator(".zv-picker-foot")).to_have_text(f"選中的面有一面貼不了的 {omitted} 筆不列")


def test_picker_can_restore_removed_wall_candidate_across_wall_and_floor(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": ONLY_48K}},
                                "floor": {"auto1": {"mode": "search", "allowed": ["none"]}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        _click_zone(page, "floor/auto1")
        row_options(page, "glass_wool_48k")
        page.locator("#zone-panel-remove-glass_wool_48k").click()
        page.locator("#zone-panel-picker-search").focus()
        page.locator("#zone-panel-picker-search").fill("glass_wool_48k")
        option = page.locator("#zone-panel-pick-glass_wool_48k")
        expect(option).to_be_enabled()
        expect(page.locator("#zone-panel")).not_to_contain_text("這裡沒有可調的材料")
        option.click()
        _apply(page)
        assert page.evaluate(_ALLOWED) == {"yL/z3": ONLY_48K, "floor/auto1": ["none"]}


def test_stored_original_wall_construction_explains_why_and_only_allows_removal(tmp_path: Path, browser: Browser) -> None:
    entry = "sample_wall_back"
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": [entry, "none"]}}}))
    _append_material(tmp_path, construction(backing="zone_wall", id=entry))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        row = page.locator(f"#zone-panel-row-{entry}")
        expect(row).to_contain_text("背後要接這一區的原牆，不能整塊當候選")
        expect(row.locator(".zv-candidate-actions button")).to_have_count(0)
        expect(row.locator("[role=checkbox]")).to_have_attribute("aria-checked", "true")
        row_options(page, entry)
        page.locator(f"#zone-panel-remove-{entry}").click()
        expect(row).to_have_count(0)


def test_floor_without_tunable_material_explains_the_search_start(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "floor/auto1")
        page.locator("#zone-panel-mode-search").check()
        note = page.locator("#zone-panel .zv-form-note")
        expect(note).to_be_visible()
        expect(note).to_contain_text("這裡沒有可調的材料")
        size = note.evaluate("node => parseFloat(getComputedStyle(node).fontSize)")
        assert size >= 13
        page.locator("#zone-panel-picker-search").focus()
        expect(page.locator("#zone-panel")).to_contain_text("這裡沒有可調的材料：程式只能從「不貼」開始，可以再勾固定成品讓它比")


def test_disabled_apply_uses_the_main_button_colours(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        page.locator("#zone-whole-yL").click()
        apply = page.locator("#zone-panel-apply")
        expect(apply).to_be_disabled()
        # 深底（#1360）：停用的主要鈕是實心的細線色底（--line）配次要字色（--soft），不靠半透明變淡。
        expect(apply).to_have_css("background-color", "rgb(77, 80, 86)")  # 色票 --line（#1342 深灰）
        expect(apply).to_have_css("color", "rgb(196, 199, 203)")  # 色票 --soft


def test_picker_partial_candidate_is_added_only_to_the_remaining_zone(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        for key in ("z3", "auto2", "auto1"):
            _click_zone(page, f"yL/{key}")
        before = page.evaluate(_ALLOWED)
        page.locator("#zone-panel-picker-search").focus()
        option = page.locator("#zone-panel-pick-glass_wool_48k")
        expect(option).to_contain_text("2 區已有")
        option.click()
        _apply(page)
        assert page.evaluate(_ALLOWED) == {**before, "yL/auto1": [*before["yL/auto1"], WOOLS[0]]}


def test_click_outside_closes_picker_and_keeps_the_selection(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-picker-search").focus()
        expect(page.locator("#zone-panel-picker-search")).to_be_focused()
        page.locator("#zone-panel h2").click()
        expect(page.locator("#zone-panel-picker")).to_be_visible()
        expect(page.locator("#zone-panel-picker-search")).not_to_be_focused()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "yL/z3")


def test_enter_skips_the_first_disabled_match(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    _append_material(tmp_path, construction(product=True, id="keyboard_sample", label="48K 玻璃棉 鍵盤樣品"))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-picker-search").focus()
        search = page.locator("#zone-panel-picker-search")
        search.fill("48K 玻璃棉")
        show_all_picker_matches(page)
        options = page.locator("#zone-panel-picker button[role=checkbox][aria-checked=false]:visible")
        expected = page.evaluate("""() => zoneLibrary.filter(entry => entry.label.includes("48K 玻璃棉") &&
          entry.kind !== "optimizable").map(entry => entry.id).sort()""")
        assert len(expected) > 1
        assert options.evaluate_all("rows => rows.map(row => row.value).sort()") == expected
        expect(options.locator("xpath=self::button[not(@disabled)]")).to_have_count(1)
        expect(page.locator("#zone-panel-pick-keyboard_sample")).to_be_enabled()
        search.press("Enter")
        expect(search).to_have_value("")
        expect(page.locator("#zone-panel-row-keyboard_sample")).to_be_visible()


def test_notice_undo_open_layers_and_mixed_range_text_meet_readability_minimum(tmp_path: Path, browser: Browser) -> None:
    layer = "sample_layered"
    common = {"mode": "search", "allowed": [WOOLS[0], layer, "none"]}
    _prepare(tmp_path, _design({"yL": {"z3": common, "auto2": {**common, "ranges": {WOOLS[0]: {"porous_m": [0.05, 0.1]}}}}}))
    _append_material(tmp_path, construction(id=layer))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        _click_zone(page, "yL/auto2")
        row_options(page, "none")
        page.locator("#zone-panel-remove-none").click()
        row_options(page, layer)
        page.locator(f"#zone-panel-layers-{layer} summary").click()
        row_options(page, "glass_wool_48k")
        page.locator("#zone-panel-range-toggle-glass_wool_48k").click()
        samples = page.locator("#zone-panel").evaluate(_TEXT_STYLES)
        for words in ("拿掉 也可以不貼", "復原", "每一層現在還不能調", "各區不同；不動它", "A-3 50–200、A-4 50–100 mm"):
            assert any(words in row["words"] for row in samples), words
        assert [row for row in samples if row["size"] < 13 or row["contrast"] < 4.5] == []


@pytest.mark.parametrize("depth", ["199.6", "0.4"])
def test_depth_caption_uses_the_same_millimetres_as_apply(tmp_path: Path, browser: Browser, depth: str) -> None:
    _boss_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-depth").fill(depth)
        line = page.locator("#zone-panel-row-glass_wool_24k .zv-range")
        expect(line).to_contain_text("棉厚")
        expect(line).not_to_contain_text("最多")


def test_starting_list_groups_two_pasted_zones_by_the_ineligible_wall(tmp_path: Path, browser: Browser) -> None:
    _boss_room(tmp_path)
    path = tmp_path / "materials.json"
    library = json.loads(path.read_bytes())
    entry = next(row for row in library["materials"] if row["id"] == "sample_front_panel")
    entry["id"] = "sample_floor_panel"
    path.write_text(json.dumps(library))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        for zone in ("yL/z1", "yL/z2"):
            _click_zone(page, zone)
        page.locator("#zone-panel-mode-search").check()
        reason = page.locator(".zv-start-note").filter(has_text="沒放進清單")
        expect(reason).to_have_text("A-1、A-2 原本指定材料的 自編前牆吸音板 沒放進清單，前牆那一面貼不了這一筆")


def test_table_links_select_one_zone_once_another_zones_list_draft_is_cancelled(tmp_path: Path, browser: Browser) -> None:
    _prepare_two_cards(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        for entrance in ('.app-steps a[href="/?step=03"]', "#zone-page-open"):  # 頂列「03 貼什麼」與牆上切區那一顆「◂ 回貼什麼」
            page.locator("#zone-page-close").click()
            page.locator(entrance).click()
            expect(page.locator("#zone-panel")).to_have_count(0)
        _click_zone(page, "yL/z1")
        row_options(page, "glass_wool_48k")
        page.locator("#zone-panel-remove-glass_wool_48k").click()
        page.locator("#zone-page-close").click()
        in_step(page, "#elevation-wall-xL").click()
        # #1265 單元 3 起「改這一區 ▸」整顆搬到第 2 段右欄清單（派工單細節裁決 8），舊做法表裡不再有：一區一列改看清單。
        rows = in_step(page, "#elevation-list-zones .zone-item")
        assert rows.count() == 8
        expect(page.locator("#zone-table-fold")).to_have_count(0)  # 舊做法表整張拆了（#1265 單元 3 之二第二趟）
        for row in rows.all():
            key = str(row.get_attribute("id")).removeprefix("wall-zone-xL-")
            called = page.evaluate("key => zoneCalled('xL', key)", key)
            button = row.get_by_role("button", name="到「這間房貼什麼」改" + called, exact=True)
            expect(button).to_have_text("改這一區 ▸")
            expect(button).to_have_id(f"zone-goto-xL-{key}")
        third = rows.nth(2)
        key = str(third.get_attribute("id")).removeprefix("wall-zone-xL-")
        page.set_viewport_size({"width": cast(int, page.evaluate("innerWidth")), "height": 420})  # 03 那一步比較短（#1342）：視窗矮一點才捲得動
        # 捲到視窗底邊再記位置（#2025 第 2 項起頂上固定那排多一層、捲到中間會被它蓋住，按之前 Playwright 會自己再捲；指揮 2026-12-20 核准）。
        third.locator(f"#zone-goto-xL-{key}").evaluate("button => button.scrollIntoView({block: 'end'})")
        where = page.evaluate("window.scrollY")
        assert where > 0
        third.locator(f"#zone-goto-xL-{key}").click()
        # 上一區改到一半還沒套用：從切區那一頁點別區過來也一樣不換，先取消（#2103）；取消後再點就是那一區。
        expect(page.locator("#zone-panel-hold")).to_have_text(HELD)
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "yL/z1")
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-page-close").click()
        third.locator(f"#zone-goto-xL-{key}").click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", f"xL/{key}")
        expect(page.locator("#zone-panel h2")).to_be_in_viewport()
        expect(page.locator("#zone-panel-hold")).to_be_hidden()
        page.evaluate("window.openZoneOverview('missing/id')")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", f"xL/{key}")
        # 回輸入頁捲回剛才那一列（#1258 2b 審查：不然每改一區都要重新捲回舊表）。
        page.locator("#zone-page-close").click()
        expect(third).to_be_in_viewport()
        assert abs(page.evaluate("window.scrollY") - where) <= 1
        assert watched.page_errors == []


def test_saved_zone_depths_read_back_on_the_input_page_with_no_table_to_edit(tmp_path: Path, browser: Browser) -> None:
    """#1265 單元 3 之二第二趟起舊做法表拆了（這一題原名 test_table_displays_saved_depth_ranges_and_only_the_retained_controls）：
    舊表沒有輸入格、只留做法兩個下拉、唯讀那一句、三格「這一區給／沒給／不加層」與方塊上的範圍那幾件跟著表走（丙；
    輸入頁整頁沒有逐區控制項由 test_gui_input_wall_list_browser.py 新加那一題考；方塊上範圍那一句的寫法只有舊表有，
    「這間房貼什麼」那一頁的範圍是另一個寫法、由 test_gui_zone_range_browser.py 考，不算逐字蓋到）。
    留下的：存著的這一區最深 0.12 讀回輸入頁右欄那一區那一句（顯示毫米）。「這一面另設」那一塊連同三層說明拿掉了
    （深度只在每一區設，老闆 11-29），這裡考它不在。"""
    _prepare(tmp_path, _design({"yL": {
        "z3": {"mode": "search", "allowed": WOOLS, "max_depth_m": 0.12,
               "ranges": {WOOLS[0]: {"porous_m": [0.05, 0.10], "cavity_m": [0, 0.05]}}},
        "auto1": {"mode": "keep_original"},
    }}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        page.locator("#zone-page-close").click()
        in_step(page, "#elevation-wall-yL").click()
        expect(page.locator("#zone-table-fold")).to_have_count(0)
        expect(page.locator("#depth-limits")).to_have_count(0)
        page.wait_for_function("zoneLimitsGeneration > 0 && zoneLimitsShown === zoneLimitsGeneration && zoneLimitsReceived === zoneLimitsGeneration")
        expect(in_step(page, "#wall-zone-what-yL-z3")).to_contain_text("總厚度最多 120 mm（這一塊）")


def test_only_fixed_card_points_to_the_editor_while_selected(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": [PLAIN_PRODUCT]}}}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        problem = page.locator("#zone-group-problem")
        expect(problem).to_contain_text("或選這幾區改成「指定」。")
        page.locator("#zone-group-select").click()
        expect(page.locator("#zone-panel-problem")).to_contain_text("程式要從一個能調的東西開始：勾一種可調的材料，或勾「也可以不貼」")


def test_the_list_gives_way_to_the_editor_and_comes_back_after_cancel(tmp_path: Path, browser: Browser) -> None:
    _prepare_two_cards(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        listed = page.locator("#zone-list")
        expect(listed).to_be_visible()
        page.locator("#zone-group-select").click()
        expect(listed).to_have_count(0)  # 改一區開著就是在改它：清單讓位，不用另外標「正在改」
        assert set((page.locator("#zone-panel").get_attribute("data-zones") or "").split()) == set(FRONT)
        _click_zone(page, "yL/auto1")  # 還沒動草稿：點圖上照樣加減選區
        assert set((page.locator("#zone-panel").get_attribute("data-zones") or "").split()) == set(FRONT) - {"yL/auto1"}
        page.locator("#zone-panel-cancel").click()
        expect(listed).to_be_visible()
        expect(page.locator("#zone-map .zv-ring")).to_have_count(0)


def test_changing_a_group_selection_on_the_map_leaves_the_group_pickable_again(tmp_path: Path, browser: Browser) -> None:
    _prepare_two_cards(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        group = page.locator("button#zone-group-select")
        zones = group.get_attribute("data-zones")
        group.click()
        _click_zone(page, "ceiling/z1")
        assert "ceiling/z1" in cast(list[str], page.evaluate(_SELECTED))
        page.locator("#zone-panel-cancel").click()
        expect(group).to_be_enabled()
        group.click()
        assert set(cast(list[str], page.evaluate(_SELECTED))) == set((zones or "").split())


def test_clicking_a_visible_map_zone_moves_nothing_and_the_panel_keeps_its_scroll(tmp_path: Path, browser: Browser) -> None:
    """點圖上一區，圖不跳。#2099 起圖整張放在固定的畫布裡、不捲：改量每一區的位置前後一模一樣；
    右欄材料面板捲到一半時整頁重畫（限制檢查晚回來就是這樣），捲的位置照舊。"""
    boxes = """() => [scrollX, scrollY, ...[...document.querySelectorAll('#zone-map [data-zone] .zv-fill')].flatMap(node => {
        const box = node.getBoundingClientRect(); return [box.x, box.y, box.width, box.height]; })]"""
    _prepare_two_cards(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        before = cast(list[float], page.evaluate(boxes))
        assert len(before) > 40
        _click_zone(page, "yL/z3")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "yL/z3")
        assert page.evaluate(boxes) == before
        page.wait_for_function("() => { const body = document.querySelector('#zone-panel .zv-panel-body'); return body.scrollHeight > body.clientHeight + 60; }")
        page.evaluate("() => { document.querySelector('#zone-panel .zv-panel-body').scrollTop = 60; }")
        page.evaluate("() => { window.renderZoneOverview(); }")
        assert page.evaluate("document.querySelector('#zone-panel .zv-panel-body').scrollTop") == 60
        assert page.evaluate(boxes) == before


def test_enter_on_a_partly_listed_covered_product_preserves_its_zones(tmp_path: Path, browser: Browser) -> None:
    product = "glass_wool_48k_50mm"
    allowed = {"z1": [WOOLS[0], product, "none"], "z2": [WOOLS[0], "none"]}
    zones: dict[str, object] = {key: {"mode": "search", "allowed": choices} for key, choices in allowed.items()}
    _prepare(tmp_path, _design({"yL": zones}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        for key in zones:
            _click_zone(page, "yL/" + key)
        row = page.locator(f"#zone-panel-pick-{product}")
        expect(row).to_have_count(0)
        detail = page.locator(f"#zone-panel-members-{WOOLS[0]}")
        detail.locator("summary").click()
        name = detail.locator(f"[data-member={product}] span").first.inner_text()
        search = page.get_by_role("searchbox", name="找材料")
        search.fill(name)
        expect(row).to_be_visible()
        expect(row).to_have_attribute("data-remove-only", "")
        expect(row).to_have_attribute("aria-checked", "mixed")
        search.press("Enter")
        expect(search).to_have_value(name)
        expect(row.locator("xpath=..")).to_contain_text("已經包含")
        expect(row).to_have_attribute("aria-checked", "mixed")
        _apply(page)
        assert page.evaluate(_ALLOWED) == {"yL/" + key: choices for key, choices in allowed.items()}
