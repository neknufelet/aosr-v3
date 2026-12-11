"""深度上限把清單裡唯一的可調材料擋掉時，開跑前網頁先畫紅框並說明原因（#1178）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Locator, Page, expect

from tests.engine._construction_cases import construction
from tests.engine._construction_gui_server import real_server
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import open_zone_page
from tests.engine._input_step import in_step
from tests.engine._zone_material_steps import open_groups
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_material_pick_browser import _design
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _click_zone, _open_overview, _prepare, _settled
from tests.engine.test_gui_zone_picker_browser import _append_material

WOOL = "glass_wool_48k"
THIN_FIXED = "thin_fixed_pet_2cm"
THIN_OPTIMIZABLE = "thin_wool_2cm"


def _add_thin_materials(tmp_path: Path) -> None:
    _append_material(
        tmp_path,
        construction(
            id=THIN_FIXED,
            label="薄聚酯棉 2 cm（自編）",
            placement="wall",
            product=True,
            layers=[{"kind": "porous", "thickness_m": 0.02, "flow_resistivity_pa_s_m2": 15700.0,
                     "model": "komatsu", "material_class": "fibrous"}],
        ),
    )
    _append_material(
        tmp_path,
        {
            "id": THIN_OPTIMIZABLE,
            "label": "超薄吸音棉 2 cm（可調厚度）",
            "provenance": "literature",
            "source": "合成：考卷自編",
            "links": [],
            "notes": [],
            "kind": "optimizable",
            "porous": {"kind": "porous", "thickness_m": 0.02, "flow_resistivity_pa_s_m2": 20000.0,
                       "model": "komatsu", "material_class": "fibrous", "flow_resistivity_source": "catalog"},
            "porous_thickness": {"adjustable": True, "range_m": [0.02, 0.04], "choices_m": [0.02, 0.03, 0.04], "initial_m": 0.02},
            "cavity": {"adjustable": False, "range_m": [0.0, 0.0], "choices_m": None, "initial_m": 0.0},
            "max_total_depth_m": 0.04,
            "suggested_total_depth_m": 0.02,
            "preset_members": [],
            "template_preset": None,
        },
    )


def _limits_settled(page: Page) -> None:
    page.wait_for_function("zoneLimitsGeneration > 0 && zoneLimitsShown === zoneLimitsGeneration")


def _measure_group_borders(group: Locator) -> dict[str, object]:
    return cast(
        dict[str, object],
        group.evaluate(
            """el => {
              const probe = document.createElement('span');
              probe.style.color = 'var(--bad)';
              (el.closest('#zone-page') || document.body).append(probe);
              const red = getComputedStyle(probe).color;
              probe.remove();
              const s = getComputedStyle(el);
              const sides = ['Top', 'Right', 'Bottom', 'Left'].map(side => ({
                side,
                color: s['border' + side + 'Color'],
                width: parseFloat(s['border' + side + 'Width']),
                style: s['border' + side + 'Style'],
              }));
              return {red, sides};
            }"""
        ),
    )


def _expect_group_red_frame(page: Page, *, expected: bool, selector: str = "#zone-group") -> None:
    group = page.locator(selector)
    expect(group).to_be_visible()
    measured = _measure_group_borders(group)
    red = measured["red"]
    sides = cast(list[dict[str, object]], measured["sides"])
    if expected:
        assert len(sides) == 4 and all(
            s["color"] == red and float(cast(float, s["width"])) >= 1.0 and s["style"] != "none"
            for s in sides
        ), measured
    else:
        assert not any(
            s["color"] == red and float(cast(float, s["width"])) > 0 and s["style"] != "none"
            for s in sides
        ), measured


def _expect_red_frame_and_blocked(page: Page, *, zone_part: str) -> None:
    """檢查這區在輸入頁與「這間房貼什麼」都已標出紅框與原因，且「開始挑材料」停用。"""
    expect(in_step(page, "#zone-to-search")).to_be_disabled()
    input_note = in_step(page, "#zone-to-search-note")
    expect(input_note).to_have_class("limit-red")
    expect(input_note).to_contain_text(f"先處理{zone_part}")
    expect(input_note).to_contain_text("的紅框（48K 玻璃棉放不進深度上限，只剩固定成品，程式沒得選），處理好才能開始挑材料")

    open_zone_page(page)
    _settled(page)
    expect(page.locator("#zone-page-search")).to_be_disabled()
    expect(page.locator("#zone-page-search-why")).to_have_text("清單有紅框要先處理")
    blocked = page.locator("#zone-page-blocked")
    expect(blocked).to_have_class("limit-red")
    expect(blocked).to_contain_text(f"先處理{zone_part}")
    expect(blocked).to_contain_text("的紅框（48K 玻璃棉放不進深度上限，只剩固定成品，程式沒得選），處理好才能開始挑材料")

    open_groups(page)
    problem = page.locator("#zone-group-problem")
    expect(problem).to_have_attribute("role", "alert")
    expect(problem).to_contain_text("48K 玻璃棉放不進深度上限，只剩固定成品，程式沒得選。")
    _expect_group_red_frame(page, expected=True)


def test_depth_cap_dropping_only_optimizable_material_shows_red_frame_and_blocks_before_start(
        tmp_path: Path, browser: Browser) -> None:
    """深度上限 4 cm 擋掉 5 cm 起跳的 48K 玻璃棉、只剩 2 cm 固定成品時，開跑前就有紅框與原因，調整深度後立即同步。"""
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": [WOOL, THIN_FIXED], "max_depth_m": 0.04}}}))
    _add_thin_materials(tmp_path)
    with real_server(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        _limits_settled(page)
        assert page.evaluate("zoneLimits.red") == 0
        assert page.evaluate("zoneLimits.candidates.yL.z3.allowed") == [THIN_FIXED]

        _expect_red_frame_and_blocked(page, zone_part="前牆 ③「主位正前方那塊」")

        # 繞過按鈕直接呼叫 sendToSearch 也不存不跳、留在原頁。
        page.evaluate("sendToSearch()")
        expect(page).not_to_have_url(f"{base}/gradient?scheme={SAMPLE}")

        # 放寬到 10 cm，48K 玻璃棉放得下 → 紅框與擋鈕立即解除。
        page.locator("#zone-group-select").click()
        page.locator("#zone-panel-depth").fill("10")
        _apply(page)
        expect(page.locator("#zone-group-problem")).to_have_count(0)
        expect(page.locator("#zone-page-blocked")).to_have_count(0)
        expect(page.locator("#zone-page-search")).to_be_enabled()
        _expect_group_red_frame(page, expected=False)

        # 再改回 4 cm 套用 → 紅框與原因立即回來。
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-depth").fill("4")
        _apply(page)
        expect(page.locator("#zone-group-problem")).to_contain_text("48K 玻璃棉放不進深度上限，只剩固定成品，程式沒得選。")
        expect(page.locator("#zone-page-search")).to_be_disabled()
        expect(page.locator("#zone-page-search-why")).to_have_text("清單有紅框要先處理")
        _expect_group_red_frame(page, expected=True)
        page.locator("#zone-page-close").click()
        expect(in_step(page, "#zone-to-search")).to_be_disabled()
        expect(in_step(page, "#zone-to-search-note")).to_contain_text("48K 玻璃棉放不進深度上限")
        assert watched.page_errors == [] and watched.console_errors == []


def test_depth_cap_keeps_search_enabled_when_another_optimizable_material_fits(
        tmp_path: Path, browser: Browser) -> None:
    """48K 玻璃棉被 4 cm 上限擋掉，但清單裡還有另一個放得下的可調材料（或不貼）時，不畫紅框、照常可開始挑材料。"""
    zones: dict[str, dict[str, object]] = {
        "yL": {
            "z1": {"mode": "search", "allowed": [WOOL, THIN_FIXED, "none"], "max_depth_m": 0.04},
            "z3": {"mode": "search", "allowed": [WOOL, THIN_OPTIMIZABLE, THIN_FIXED], "max_depth_m": 0.04},
        }
    }
    _prepare(tmp_path, _design(zones))
    _add_thin_materials(tmp_path)
    with real_server(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        _limits_settled(page)
        assert page.evaluate("zoneLimits.red") == 0
        assert cast(list[str], page.evaluate("zoneLimits.candidates.yL.z1.allowed")) == [THIN_FIXED, "none"]
        assert cast(list[str], page.evaluate("zoneLimits.candidates.yL.z3.allowed")) == [THIN_OPTIMIZABLE, THIN_FIXED]

        expect(in_step(page, "#zone-to-search")).to_be_enabled()
        expect(in_step(page, "#zone-to-search-note")).not_to_contain_text("紅框")

        open_zone_page(page)
        _settled(page)
        open_groups(page)
        expect(page.locator(".zv-problem[id$='-problem']")).to_have_count(0)
        expect(page.locator("#zone-page-blocked")).to_have_count(0)
        expect(page.locator("#zone-page-search")).to_be_enabled()
        _expect_group_red_frame(page, expected=False, selector="#zone-group")
        _expect_group_red_frame(page, expected=False, selector="#zone-group-2")
        assert watched.page_errors == [] and watched.console_errors == []


def test_same_list_group_with_mixed_depth_caps_names_only_the_blocked_zone(
        tmp_path: Path, browser: Browser) -> None:
    """同一份清單卡的兩區深度不同，只有其中一區被上限擋成只剩固定成品時，只點名那一區。"""
    zones: dict[str, dict[str, object]] = {
        "yL": {
            "z1": {"mode": "search", "allowed": [WOOL, THIN_FIXED], "max_depth_m": 0.20},
            "z3": {"mode": "search", "allowed": [WOOL, THIN_FIXED], "max_depth_m": 0.04},
        }
    }
    _prepare(tmp_path, _design(zones))
    _add_thin_materials(tmp_path)
    with real_server(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        _limits_settled(page)
        expect(in_step(page, "#zone-to-search")).to_be_disabled()
        note = in_step(page, "#zone-to-search-note")
        expect(note).to_contain_text("前牆 ③「主位正前方那塊」")
        expect(note).not_to_contain_text("左聲道喇叭後面那塊")

        open_zone_page(page)
        _settled(page)
        open_groups(page)
        expect(page.locator("#zone-page .zv-search-group")).to_have_count(1)
        problem = page.locator("#zone-group-problem")
        expect(problem).to_contain_text("前牆 ③ 主位正前方那塊：48K 玻璃棉放不進深度上限，只剩固定成品，程式沒得選。")
        expect(problem).not_to_contain_text("左聲道喇叭後面那塊")
        _expect_group_red_frame(page, expected=True)
        assert watched.page_errors == [] and watched.console_errors == []
