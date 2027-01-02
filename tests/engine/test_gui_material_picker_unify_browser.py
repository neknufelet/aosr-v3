"""03 的單選與複選清單共用找材料的方式。"""
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.materials.library import builtin_entries
from tests.engine._construction_gui_server import shared_real_server
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import open_more, wait_candidates_shown
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import PRODUCT, _apply, _click_zone, _open_overview, _prepare

WOOL = "glass_wool_48k"
FIXED_WOOL = "glass_wool_48k_50mm"
SEARCH = "#zone-panel-picker-search"


@pytest.fixture
def materials_page(tmp_path: Path, browser: Browser, request: pytest.FixtureRequest) -> Iterator[Page]:
    _prepare(tmp_path, {
        "schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE, "left_right_symmetry": "off",
        "zones": {"yL": {"z1": {"mode": "search", "allowed": [WOOL, "none"]}}},
    })
    prefs = {"favorites": [PRODUCT, WOOL], "recent": [FIXED_WOOL, WOOL]}
    (tmp_path / "material-preferences.json").write_text(json.dumps(prefs), encoding="utf-8")
    serve = shared_real_server if getattr(request, "param", False) else _serve
    with serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_overview(page)
        _click_zone(page, "yL/z1")
        wait_candidates_shown(page)
        yield page
        assert watched.page_errors == []


def _fixed_row(page: Page, material: str) -> None:
    page.locator(SEARCH).fill(material)
    page.locator(f"#zone-panel-material-{material}").click()


def test_fixed_picker_shows_materials_before_any_selection(materials_page: Page) -> None:
    page = materials_page
    page.locator("#zone-panel-mode-fixed").check()
    group = page.locator("#zone-material-list")
    expect(group.get_by_role("radio").first).to_be_visible()
    expect(group.locator("[data-entry-kind][aria-checked=true]")).to_have_count(0)
    first = group.get_by_role("radio").evaluate_all("rows => rows.map(row => row.value)")
    search = page.get_by_role("searchbox", name="找材料")
    search.fill(FIXED_WOOL)
    expect(group.locator(f"#zone-panel-material-{FIXED_WOOL}")).to_be_visible()
    search.clear()
    assert group.get_by_role("radio").evaluate_all("rows => rows.map(row => row.value)") == first


def test_fixed_picker_keeps_the_applied_method_above_the_draft_and_the_builder_available(materials_page: Page) -> None:
    page = materials_page
    page.locator("#zone-panel-mode-fixed").check()
    _fixed_row(page, FIXED_WOOL)
    applied = page.locator("#zone-panel-now-search")
    expect(applied).to_have_text("目前最佳化材料")
    open_more(page)
    expect(page.get_by_role("button", name="＋ 組一個新的")).to_be_visible()
    # 目前的做法寫在標題底下（#2296），在草稿的已選框上面。
    assert applied.evaluate("mark => mark.compareDocumentPosition(document.querySelector('#zone-panel-picked')) & Node.DOCUMENT_POSITION_FOLLOWING")


def test_fixed_picker_searches_and_filters_assignable_materials(materials_page: Page) -> None:
    page = materials_page
    page.locator("#zone-panel-mode-fixed").check()
    search = page.get_by_role("searchbox", name="找材料")
    expect(search).to_be_visible()
    search.fill("48K")
    group = page.locator("#zone-material-list")
    expect(group).to_be_visible(timeout=2000)
    page.locator("#zone-material-filters").get_by_role("button", name="棉・布").click()
    expect(group.locator(f"#zone-panel-material-{FIXED_WOOL}")).to_be_visible()
    expect(page.locator(f"#zone-panel-material-{WOOL}")).to_have_count(0)
    expect(page.get_by_role("combobox", name="我的材料組")).to_have_count(0)


@pytest.mark.parametrize(("shortcut", "material"), [("我的收藏", PRODUCT), ("最近使用", FIXED_WOOL)])
def test_fixed_shortcuts_exclude_materials_that_cannot_be_assigned(
    materials_page: Page, shortcut: str, material: str,
) -> None:
    page = materials_page
    page.locator("#zone-panel-mode-fixed").check()
    button = page.get_by_role("button", name=shortcut)
    expect(button).to_have_text(f"{'★ ' if shortcut == '我的收藏' else ''}{shortcut} 1", timeout=2000)
    button.click()
    rows = page.locator("#zone-material-list [data-picker-first-batch]").get_by_role("radio")
    expect(rows).to_have_count(1)
    expect(rows.first).to_have_attribute("value", material)


@pytest.mark.parametrize("materials_page", [True], indirect=True, ids=["real-curves"])
@pytest.mark.parametrize(("mode", "prefix", "material"), [
    ("search", "pick", WOOL), ("search", "pick", PRODUCT),
    ("fixed", "material", FIXED_WOOL), ("fixed", "material", PRODUCT),
])
def test_material_row_shows_section_and_absorption_curve(
    materials_page: Page, mode: str, prefix: str, material: str,
) -> None:
    page = materials_page
    page.locator(f"#zone-panel-mode-{mode}").check()
    page.locator(SEARCH).fill(material)
    row = page.locator(f"#zone-panel-{prefix}-{material}")
    row.scroll_into_view_if_needed()
    expect(row.locator(".zv-cutaway .zv-slab").first).to_be_visible(timeout=2000)
    expect(row.locator(".zv-spark polyline")).to_be_visible(timeout=10000)


@pytest.mark.parametrize("materials_page", [True], indirect=True, ids=["real-curves"])
@pytest.mark.parametrize(("mode", "role", "material_ids"), [
    pytest.param("fixed", "radio", [
        FIXED_WOOL, "glass_wool_48k_50mm_gap50", "glass_wool_48k_50mm_gap100", "glass_wool_48k_100mm",
    ], id="fixed"),
    pytest.param("search", "checkbox", [WOOL, "glass_wool_24k", "glass_wool_96k"], id="search"),
])
def test_initial_material_rows_each_draw_their_absorption_curve(
    materials_page: Page, mode: str, role: Literal["radio", "checkbox"], material_ids: list[str],
) -> None:
    page = materials_page
    page.locator(f"#zone-panel-mode-{mode}").check()
    rows = page.locator("#zone-material-list [data-picker-first-batch]").get_by_role(role)
    assert rows.evaluate_all("(rows, n) => rows.slice(0, n).map(row => row.value)", len(material_ids)) == material_ids

    # 只向真伺服器確認資料，不捲動右欄。第一批列應在使用者捲到前就畫好。
    entries = {entry.id: entry for entry in builtin_entries()}
    curve_url = urljoin(page.url, "/api/material-curve")
    for material_id in material_ids:
        result = page.request.post(curve_url, data=entries[material_id].model_dump(mode="json"))
        assert result.ok and result.json()["status"] == "drawn", (material_id, result.json())
    for material_id in material_ids:
        row = rows.and_(page.locator(f'[value="{material_id}"]'))
        expect(row.locator(".zv-cutaway .zv-slab").first).to_be_visible()
        expect(row.locator(".zv-spark polyline[points]:not([points=''])")).to_be_visible(timeout=10000)


def test_fixed_selection_replaces_the_summary_and_can_be_cleared(materials_page: Page) -> None:
    page = materials_page
    page.locator("#zone-panel-mode-fixed").check()
    summary = page.locator("#zone-panel-picked")
    expect(summary.locator(".mp-picked-head")).to_have_text("還沒指定材料")
    _fixed_row(page, PRODUCT)
    expect(page.locator("#zone-panel-picked .mp-tag")).to_have_count(1, timeout=2000)
    _fixed_row(page, FIXED_WOOL)
    expect(page.locator("#zone-panel-material [aria-checked=true]")).to_have_attribute("value", FIXED_WOOL)
    expect(page.locator(f"#zone-panel-material-{FIXED_WOOL} .mp-search-state")).to_contain_text("剛選的")
    expect(summary.locator(".mp-picked-head")).to_have_text("已指定：48K 玻璃棉 50 mm 貼牆✕")
    expect(summary.locator(".mp-tag")).to_have_count(1)
    expect(summary.locator(".mp-tag")).to_contain_text("48K")
    summary.locator(".mp-tag button").first.click()
    expect(page.locator(f"#zone-panel-material-{FIXED_WOOL}")).to_be_focused()
    summary.get_by_role("button", name="拿掉").click()
    expect(summary.locator(".mp-picked-head")).to_have_text("還沒指定材料")
    expect(summary.locator(".mp-tag")).to_have_count(0)


def test_switching_modes_preserves_candidate_checks_without_importing_the_fixed_pick(materials_page: Page) -> None:
    page = materials_page
    page.locator(SEARCH).fill(PRODUCT)
    page.locator(f"#zone-panel-pick-{PRODUCT}").click()
    page.locator("#zone-panel-mode-fixed").check()
    first_fixed = page.locator("#zone-panel-material [aria-checked=true]").evaluate_all("rows => rows.map(row => row.value)")
    _fixed_row(page, FIXED_WOOL)
    page.locator("#zone-panel-mode-search").check()
    wait_candidates_shown(page)
    expect(page.locator("#zone-panel-picked")).to_contain_text("這一區已選 2 種")
    expect(page.locator(f"#zone-panel-pick-{PRODUCT}")).to_be_checked()
    expect(page.locator(f"#zone-panel-pick-{WOOL}")).to_be_checked()
    page.locator(SEARCH).fill(FIXED_WOOL)
    expect(page.locator(f"#zone-panel-pick-{FIXED_WOOL}")).not_to_be_checked()
    page.locator("#zone-panel-mode-fixed").check()
    assert page.locator("#zone-panel-material [aria-checked=true]").evaluate_all("rows => rows.map(row => row.value)") == first_fixed


def test_fixed_picker_saves_the_same_bytes(materials_page: Page, tmp_path: Path) -> None:
    page = materials_page
    page.locator("#zone-panel-mode-fixed").check()
    _fixed_row(page, PRODUCT)
    _fixed_row(page, FIXED_WOOL)
    page.locator("#zone-panel-depth").fill("120")
    with page.expect_response(lambda r: r.url.endswith(f"/api/schemes/{SAMPLE}") and r.request.method == "PUT") as saved:
        _apply(page)
    assert saved.value.ok
    design = tmp_path / "designs" / f"{SAMPLE}.json"
    scheme = tmp_path / "schemes" / f"{SAMPLE}.json"
    stored = json.loads(design.read_bytes())["zones"]["yL"]["z1"]
    assert stored["mode"] == "fixed" and stored["max_depth_m"] == 0.12
    # 08ab18b95 實際套用同樣選擇後的兩份檔案，包含空白、順序、換行。
    assert hashlib.sha256(design.read_bytes()).hexdigest() == "d76a6024c7683e447a963d366ab7a998016114c23b9d0a1c258cd528c60bc0c5"
    assert hashlib.sha256(scheme.read_bytes()).hexdigest() == "64e33d3455429cd173bc7bfe5d4f8057b91234d8283f17d5bf3541e4e2dbdae3"
    if target := os.environ.get("AOSR_PICKER_SAVE_EVIDENCE"):
        for path in (design, scheme):
            (Path(target) / f"{path.parent.name}.json").write_bytes(path.read_bytes())
