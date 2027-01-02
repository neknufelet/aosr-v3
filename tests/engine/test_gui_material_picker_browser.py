"""03 材料選擇的瀏覽器考卷，使用合成房間、實際材料庫與存檔。"""
from collections.abc import Iterator
import re
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import open_groups, open_more, row_options, wait_candidates_shown
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import (
    PRODUCT, _apply, _click_zone, _open_overview, _prepare,
)

WOOL = "glass_wool_48k"


@pytest.fixture
def picker(tmp_path: Path, browser: Browser) -> Iterator[Page]:
    _prepare(tmp_path, {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE, "left_right_symmetry": "off", "zones": {"yL": {
        "z1": {"mode": "search", "allowed": [WOOL, "none"]},
        "z3": {"mode": "search", "allowed": [PRODUCT]},
    }}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        _open_overview(watched.page)
        yield watched.page
        assert watched.page_errors == []


def test_search_and_construction_filters_keep_picks(picker: Page) -> None:
    _click_zone(picker, "yL/z1")
    wait_candidates_shown(picker)
    summary = picker.locator("#zone-panel-picked")
    search = picker.locator("#zone-panel-picker-search")
    expect(summary).to_contain_text("已選 1 種", timeout=2000)
    search.fill("開縫")
    picker.locator("#zone-material-filters").get_by_role("button", name="槽・孔板").click()
    product = picker.locator(f"#zone-panel-pick-{PRODUCT}")
    product.click()
    expect(summary).to_contain_text("已選 2 種")
    search.fill("slotted_wood_typ9_absorber40_gap98")
    expect(product).to_have_attribute("aria-checked", "true")
    search.fill("")
    summary.get_by_role("button", name="拿掉", exact=False).last.click()
    expect(summary).to_contain_text("已選 1 種")
    search.fill("slotted_wood_typ9_absorber40_gap98")
    expect(product).to_have_attribute("aria-checked", "false")


def test_depth_marks_checked_product_and_recovers(picker: Page) -> None:
    _click_zone(picker, "yL/z1")
    wait_candidates_shown(picker)
    picker.locator("#zone-panel-picker-search").fill(PRODUCT)
    product = picker.locator(f"#zone-panel-pick-{PRODUCT}")
    expect(product).to_be_visible(timeout=2000)
    product.click()
    depth = picker.locator("#zone-panel-depth")
    depth.fill("120")
    row = picker.locator(f"#zone-panel-row-{PRODUCT}")
    expect(row).to_contain_text("這次不參與")
    expect(row).to_contain_text("多 49 mm")
    expect(product).to_have_attribute("aria-checked", "true")
    expect(picker.locator("#zone-panel-picked")).to_contain_text("實際可用 1 種")
    _apply(picker)
    _click_zone(picker, "yL/z1")
    wait_candidates_shown(picker)
    expect(product).to_have_attribute("aria-checked", "true")
    depth.fill("170")
    expect(row).not_to_contain_text("這次不參與")
    expect(product).to_have_attribute("aria-checked", "true")


def test_only_products_show_three_ways_forward(picker: Page) -> None:
    _click_zone(picker, "yL/z3")
    expect(picker.get_by_role("button", name="加入可以調整的材料")).to_be_visible(timeout=2000)
    expect(picker.get_by_role("button", name="改成指定材料")).to_be_visible()
    expect(picker.locator("#zone-panel-apply")).to_be_disabled()
    picker.get_by_role("button", name="也允許不貼", exact=True).click()
    expect(picker.locator("#zone-panel-apply")).to_be_enabled()


def test_saved_group_keeps_ranges_and_zones_edit_independently(picker: Page) -> None:
    _click_zone(picker, "yL/z1")
    wait_candidates_shown(picker)
    open_more(picker)
    save = picker.get_by_role("button", name="存成我的材料組", exact=True)
    expect(save).to_be_visible(timeout=2000)
    picker.locator(f"#zone-panel-options-{WOOL} > summary").click()
    picker.locator(f"#zone-panel-range-toggle-{WOOL}").click()
    picker.locator(f"#zone-panel-range-{WOOL}-cavity-high").fill("100")
    picker.locator("#zone-panel-depth").fill("150")
    save.click()
    picker.get_by_role("textbox", name="材料組名稱").fill("常用棉")
    picker.get_by_role("button", name="儲存材料組").click()
    expect(picker.get_by_label("我的材料組", exact=True).get_by_role("option", name="常用棉")).to_have_count(1)
    picker.reload()
    _open_overview(picker)
    _click_zone(picker, "yL/z3")
    open_more(picker)
    picker.get_by_label("我的材料組", exact=True).select_option(label="常用棉")
    expect(picker.locator("#zone-panel-depth")).to_have_value("")
    _apply(picker)
    assert picker.evaluate("zoneDesign.zones.yL.z3.ranges.glass_wool_48k.cavity_m") == [0, 0.1]
    assert picker.evaluate("zoneDesign.zones.yL.z3.allowed") == [WOOL, "none"]
    _click_zone(picker, "yL/z3")
    wait_candidates_shown(picker)
    picker.locator("#zone-panel-picked").get_by_role("button", name="拿掉", exact=False).click()
    _apply(picker)
    assert picker.evaluate("zoneDesign.zones.yL.z3.allowed") == ["none"]
    _click_zone(picker, "yL/z1")
    picker.get_by_label("我的材料組", exact=True).select_option(label="常用棉")
    expect(picker.locator("#zone-panel-picked")).to_contain_text("已選 1 種")
    _apply(picker)
    assert picker.evaluate("zoneDesign.zones.yL.z1.allowed") == [WOOL, "none"]
    assert picker.evaluate("zoneDesign.zones.yL.z3.allowed") == ["none"]


def test_new_zone_inherits_previous_candidate_list(picker: Page) -> None:
    _click_zone(picker, "yL/z1")
    wait_candidates_shown(picker)
    _apply(picker)
    _click_zone(picker, "yL/auto1")
    expect(picker.locator("#zone-panel-mode-search")).to_be_checked(timeout=2000)
    expect(picker.locator("#zone-panel-picked")).to_contain_text("沿用上一塊", timeout=2000)
    _apply(picker)
    assert picker.evaluate("zoneDesign.zones.yL.auto1.allowed") == [WOOL, "none"]


def _save_group(page: Page, name: str, allowed: list[str], ranges: dict[str, object]) -> None:
    page.evaluate("data => window.materialPreferences.request(data)", {
        "action": "group", "name": name, "group": {"allowed": allowed, "ranges": ranges},
    })


def test_switching_groups_twice_does_not_restore_removed_material(picker: Page) -> None:
    first = "glass_wool_24k"
    last = "glass_wool_96k"
    _save_group(picker, "第一組", [first, "none"], {})
    _save_group(picker, "第二組", [last, "none"], {})
    _click_zone(picker, "yL/z1")
    open_more(picker)
    menu = picker.get_by_label("我的材料組", exact=True)
    menu.select_option(label="第一組")
    expect(picker.locator("#zone-panel-picked .mp-tag")).to_have_text(["24K 玻璃棉✕"])
    menu.select_option(label="第二組")
    expect(picker.locator("#zone-panel-picked .mp-tag")).to_have_text(["96K 玻璃棉✕"])
    _apply(picker)
    assert set(picker.evaluate("zoneDesign.zones.yL.z1.allowed")) == {last, "none"}


def test_group_draft_does_not_change_another_zones_saved_range_card(picker: Page) -> None:
    _click_zone(picker, "yL/z1")
    row_options(picker, WOOL)
    picker.locator(f"#zone-panel-range-toggle-{WOOL}").click()
    picker.locator(f"#zone-panel-range-{WOOL}-cavity-high").fill("150")
    _apply(picker)
    _save_group(picker, "窄空腔", [WOOL, "none"], {WOOL: {"porous_m": [0.05, 0.2], "cavity_m": [0, 0.1]}})
    open_groups(picker)
    row = picker.locator('.zv-search-group[data-zones="yL/z1"] .zv-group-choices')
    card = row.locator(f'[data-choice="{WOOL}"]')
    saved_text, saved_summary = card.get_attribute("title") or "", row.inner_text()
    assert "空腔 0～150 mm" in saved_text and "範圍改窄了" in saved_summary
    _click_zone(picker, "yL/z3")
    open_more(picker)
    picker.get_by_label("我的材料組", exact=True).select_option(label="窄空腔")
    row_options(picker, WOOL)
    picker.locator(f"#zone-panel-range-toggle-{WOOL}").click()
    expect(picker.locator(f"#zone-panel-range-{WOOL}-cavity-high")).to_have_value("100")
    picker.locator("#zone-panel-cancel").click()  # 改一區開著時清單收起來（#2103）：取消後再看
    expect(card).to_have_attribute("title", saved_text)
    expect(row).to_have_text(saved_summary)
    assert picker.evaluate("zoneDesign.zones.yL.z1.ranges.glass_wool_48k.cavity_m") == [0, 0.15]


def test_search_group_count_uses_the_same_rows_for_selected_and_total(picker: Page) -> None:
    _save_group(picker, "三種棉", ["glass_wool_24k", WOOL, "glass_wool_96k", "none"], {})
    _click_zone(picker, "yL/z1")
    open_more(picker)
    picker.get_by_label("我的材料組", exact=True).select_option(label="三種棉")
    group, every = picker.locator("#zone-material-list"), picker.locator("#zone-material-kind-all")
    checked = group.locator("[role=checkbox][aria-checked=true]:not(#zone-panel-pick-none)")
    expect(picker.locator("#zone-panel-picked")).to_contain_text("這一區已選 3 種")
    expect(checked).to_have_count(3)
    before = every.inner_text()
    search = picker.get_by_role("searchbox", name="找材料")
    search.fill(WOOL)
    rows = group.get_by_role("checkbox")
    expect(rows.first).to_have_id(f"zone-panel-pick-{WOOL}")  # 找到的已選排最前
    expect(rows.first).to_be_checked()
    expect(every).to_have_text(f"全部 {rows.count()}")
    expect(picker.locator("#zone-panel-picked .mp-tag")).to_have_count(3)
    search.fill("")
    expect(every).to_have_text(before)
    expect(checked).to_have_count(3)


@pytest.mark.parametrize("name", ["玻璃", "岩棉"])
def test_search_for_named_material_excludes_pet_fabric(picker: Page, name: str) -> None:
    _click_zone(picker, "yL/z1")
    wait_candidates_shown(picker)
    search = picker.get_by_role("searchbox", name="找材料")
    pet = picker.locator("#zone-panel-pick-fabric_pet_a_gap100")
    search.fill("fabric_pet_a_gap100")
    expect(pet).to_be_visible()
    search.fill(name)
    expect(pet).to_have_count(0)


def test_range_fields_and_saved_cards_show_millimetres(picker: Page) -> None:
    _click_zone(picker, "yL/z1")
    row_options(picker, WOOL)
    picker.locator(f"#zone-panel-range-toggle-{WOOL}").click()
    fields = picker.locator(f"#zone-panel-range-{WOOL}")
    expect(fields.locator(".zv-unit")).to_have_text(["mm", "mm"])
    expect(fields.locator("select").first.locator("option")).to_have_text(["50", "100", "150", "200"])
    fields.locator("#zone-panel-range-glass_wool_48k-porous-high").select_option(label="100")
    fields.locator("#zone-panel-range-glass_wool_48k-cavity-high").fill("150")
    _apply(picker)
    assert picker.evaluate("zoneDesign.zones.yL.z1.ranges.glass_wool_48k") == {
        "porous_m": [0.05, 0.1], "cavity_m": [0, 0.15],
    }
    open_groups(picker)
    card = picker.locator(f'.zv-search-group[data-zones="yL/z1"] [data-choice="{WOOL}"]')
    expect(card).to_have_attribute("title", re.compile("這一區自己的範圍：棉 50～100 mm、空腔 0～150 mm（材料頁是棉 50～200 mm、空腔 0～250 mm）$"))


def test_default_range_card_also_shows_millimetres(picker: Page) -> None:
    open_groups(picker)
    row = picker.locator('.zv-search-group[data-zones="yL/z1"] .zv-group-choices')
    expect(row).to_have_text(re.compile(r"最深 \d+ mm|最深不限"))
    # 材料自己能調多少寫在小框那一列（清單只寫候選名稱與最深）。
    _click_zone(picker, "yL/z1")
    expect(picker.locator(f"#zone-panel-row-{WOOL} .zv-range")).to_contain_text("棉厚 50–200 mm背後空腔 0–250 mm")


def test_300_materials_keep_the_list_short_and_search_by_model(tmp_path: Path, browser: Browser) -> None:
    import json

    from tests.engine._construction_cases import construction

    _prepare(tmp_path)
    path = tmp_path / "materials.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["materials"].extend(construction(id=f"panel_model_{n:03d}", label=f"棉布樣品 {n:03d}", product=True)
                             for n in range(300))
    path.write_text(json.dumps(data), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-search").check()
        fixed = page.locator("#zone-material-list")
        expect(fixed.locator("[data-picker-first-batch]")).to_have_count(6, timeout=2000)
        expect(fixed.get_by_role("checkbox")).to_have_count(7)  # 首批 6 筆，加第一列「也可以不貼」
        expect(fixed.get_by_role("button", name="再顯示")).to_be_visible()
        search = page.locator("#zone-panel-picker-search")
        search.fill("panel_model_299")
        picked = fixed.get_by_role("checkbox", name="棉布樣品 299", exact=False)
        expect(picked).to_be_visible()
        picked.click()
        search.fill("")
        expect(page.locator("#zone-panel-picked")).to_contain_text("棉布樣品 299")
        assert watched.page_errors == []


def test_catalog_favorite_appears_in_the_zone_picker(picker: Page, browser: Browser) -> None:
    catalog = browser.new_page()
    try:
        catalog.route("**/api/material-curve?preview", lambda route: route.fulfill(json={
            "status": "drawn", "frequencies_hz": [80, 160], "absorption": [0.2, 0.4], "warnings": [], "spans": [],
        }))
        catalog.goto(picker.url.split("?")[0].rstrip("/") + "/materials")
        catalog.get_by_role("tab", name="最佳化材料").click()
        row = catalog.locator(f'article[data-id="{PRODUCT}"]')
        row.hover()
        star = row.get_by_role("button", name="收藏", exact=False)
        expect(star).to_have_attribute("aria-pressed", "false", timeout=2000)
        with catalog.expect_response("**/api/material-preferences") as response:
            star.click()
        assert response.value.ok
    finally:
        catalog.close()
    picker.reload()
    _open_overview(picker)
    _click_zone(picker, "yL/z1")
    picker.get_by_role("button", name="我的收藏", exact=False).click()
    expect(picker.locator(f"#zone-panel-pick-{PRODUCT}")).to_be_visible()
