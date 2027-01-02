"""03 貼什麼右欄的預覽回歸，使用實際瀏覽器與合成房間。"""
import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.gpu_status import GpuStatus
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import show_all_picker_matches, wait_candidates_shown
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import PRODUCT, _click_zone, _open_overview, _prepare

WOOL = "glass_wool_48k"
SECOND_WOOL = "glass_wool_24k"
PERFORATED = "perforated_0p8mm_d10_gw24k_50mm"
SLOTTED = "slotted_gypsum_b6_backed_gap65"
SEARCH = "#zone-panel-picker-search"
CANDIDATES = "**/api/zone-candidates"


@pytest.fixture
def front_picker(tmp_path: Path, browser: Browser) -> Iterator[Page]:
    _prepare(tmp_path, {
        "schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE, "left_right_symmetry": "off",
        "zones": {"yL": {"z1": {"mode": "search", "allowed": [WOOL, PRODUCT, "none"]}}},
    })
    prefs = {"favorites": [PRODUCT, PERFORATED], "recent": [PERFORATED, PRODUCT]}
    (tmp_path / "material-preferences.json").write_text(json.dumps(prefs), encoding="utf-8")
    # 預覽的長提示會讓頂列換行。給網頁同樣長度的顯卡訊息，重現 1440×900 的排版。
    gpu_warning = "顯卡沒接上：計算程式載入顯卡失敗（" + "RuntimeError: Unable to initialize backend 'cuda'. " * 4 + "）"
    with _serve(tmp_path, gpu_check=lambda: GpuStatus(False, gpu_warning)) as base, \
            _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_overview(page)
        expect(page.locator(".app-top .gpu-warn")).to_be_visible()
        _click_zone(page, "yL/z1")
        wait_candidates_shown(page)
        expect(page.get_by_role("button", name="最近使用", exact=False)).to_have_text("最近使用 2")
        yield page
        assert watched.page_errors == []


@pytest.mark.parametrize("group", ["adjustable", "fixed"])
def test_category_total_matches_the_construction_buttons(front_picker: Page, group: str) -> None:
    """「全部 N」跟各構造鈕加總、跟真的列出來的筆數一致；每一列的小標籤跟它是可調還是固定成品對得上。"""
    chips = front_picker.locator("#zone-material-filters .mp-chips button").all_text_contents()
    counts = [int(label.rsplit(" ", 1)[1]) for label in chips]
    assert chips[0].startswith("全部 ") and counts[0] == sum(counts[1:]), chips
    show_all_picker_matches(front_picker)
    rows = front_picker.locator("#zone-material-list .zv-material:not(#zone-panel-pick-none)")
    assert rows.count() == counts[0]
    kind, tag = ("optimizable", "調厚度") if group == "adjustable" else ("fixed", "固定規格")
    tags = front_picker.locator(f"#zone-material-list [data-entry-kind={kind}] .zv-kind").all_text_contents()
    assert tags and set(tags) == {tag}, (kind, tags)
    if group == "fixed":
        assert front_picker.locator("#zone-panel-pick-glass_wool_48k_50mm").count() == 0
        assert front_picker.locator("#zone-panel-pick-sample_carpet_11mm").count() == 0


@pytest.mark.parametrize("shortcut", ["最近使用", "我的收藏"])
def test_shortcut_shows_its_count_across_constructions(front_picker: Page, shortcut: str) -> None:
    quick = front_picker.get_by_role("button", name=shortcut, exact=False)
    front_picker.locator("#zone-material-kind-panel").click()
    before = front_picker.locator("#zone-material-filters .mp-chips [aria-pressed=true]")
    expect(before).to_have_text(re.compile(r"^槽・孔板 "))
    quick.click()
    shown = front_picker.locator("#zone-material-list [data-picker-first-batch]").get_by_role("checkbox")
    assert shown.evaluate_all("rows => rows.map(row => row.id).sort()") == [
        f"zone-panel-pick-{PERFORATED}", f"zone-panel-pick-{PRODUCT}",
    ]
    expect(quick).to_have_text(re.compile(r" 2$"))
    front_picker.locator(SEARCH).fill(PERFORATED)
    expect(quick).to_have_text(re.compile(r" 1$"))
    expect(shown).to_have_attribute("id", f"zone-panel-pick-{PERFORATED}")
    front_picker.locator(SEARCH).fill("")
    quick.click()
    expect(before).to_have_text(re.compile(r"^槽・孔板 "))


@pytest.mark.parametrize("edit", ["check", "remove"])
def test_summary_jump_keeps_row_focus_after_the_delayed_response(front_picker: Page, edit: str) -> None:
    page = front_picker
    product = page.locator(f"#zone-panel-pick-{PRODUCT}")
    summary = page.locator("#zone-panel-picked")
    product_tag = summary.locator(".mp-tag button:first-child").filter(has_text=product.locator("strong").inner_text())
    page.locator(SEARCH).fill(SECOND_WOOL)
    extra = page.locator(f"#zone-panel-pick-{SECOND_WOOL}")
    if edit == "check":
        action = extra
    else:
        extra.click()
        wait_candidates_shown(page)
        page.locator("#zone-panel-picked-more").click()  # 已選三種收成一行（PR #2029 R1 擋項 3），先按「看全部」才點得到標籤
        action = summary.get_by_role("button", name=f"拿掉 {extra.locator('strong').inner_text()}", exact=True)
    held: list[Route] = []
    page.route(CANDIDATES, lambda route: held.append(route))
    with page.expect_request(CANDIDATES):
        action.click()
    if edit == "check":  # 勾到第三種就收成一行，同上先按「看全部」
        page.locator("#zone-panel-picked-more").click()
    product_tag.click()
    expect(product).to_be_focused()
    held.pop().continue_()
    wait_candidates_shown(page)
    expect(product).to_be_focused(timeout=1200)
    assert product.evaluate("""row => {
        const {x, y, width, height} = row.getBoundingClientRect();
        return row.contains(document.elementFromPoint(x + width / 2, y + height / 2));
    }""")


def test_panel_actions_clear_the_page_action_at_1440_by_900(front_picker: Page) -> None:
    footer = front_picker.locator("#zone-panel .zv-editfoot")
    go = front_picker.locator("#zone-page-search")
    expect(footer).to_be_in_viewport()
    expect(go).to_be_in_viewport()
    actions, start = footer.bounding_box(), go.bounding_box()
    assert actions is not None and start is not None
    assert actions["y"] + actions["height"] <= start["y"], (actions, start)


@pytest.mark.parametrize(("material", "status"), [
    (PRODUCT, "已在這一區"),
    (SLOTTED, "剛勾的"),
    (PERFORATED, "最近用過"),
])
def test_search_row_names_its_selection_or_recent_status(front_picker: Page, material: str, status: str) -> None:
    search = front_picker.locator(SEARCH)
    search.fill(material)
    row = front_picker.locator(f"#zone-panel-pick-{material}")
    if material == SLOTTED:
        row.click()
    expect(row).to_contain_text(f"· {status}", timeout=1200)
    search.fill("")
    search.fill(material)
    expect(row).to_contain_text(f"· {status}", timeout=1200)


@pytest.mark.parametrize(("material", "words"), [
    (WOOL, "可以在這一區的 120 mm 內調"),
    (PRODUCT, "最深改到 169 mm 以上就會回來"),
])
def test_depth_limit_explains_adjustment_and_recovery(front_picker: Page, material: str, words: str) -> None:
    depth = front_picker.locator("#zone-panel-depth")
    row = front_picker.locator(f"#zone-panel-row-{material}")
    depth.fill("120")
    wait_candidates_shown(front_picker)
    expect(row).to_contain_text(words, timeout=1200)
    expect(row.get_by_role("checkbox")).to_have_attribute("aria-checked", "true")
    depth.fill("")
    wait_candidates_shown(front_picker)
    expect(row).not_to_contain_text(words)
    expect(row.get_by_role("checkbox")).to_have_attribute("aria-checked", "true")


def test_new_check_flashes_the_summary_tag(front_picker: Page) -> None:
    search = front_picker.locator(SEARCH)
    search.fill(SECOND_WOOL)
    # 同一個瀏覽器工作內勾選再讀動畫，慢機器也不會在閃完後才取樣。
    animations = front_picker.locator(f"#zone-panel-pick-{SECOND_WOOL}").evaluate("""pick => {
        pick.click();
        const tag = [...document.querySelectorAll('#zone-panel-picked .mp-tag')]
            .find(tag => tag.textContent.includes('24K'));
        const row = document.querySelector('#zone-panel-row-glass_wool_24k');
        return [getComputedStyle(tag).animationName, getComputedStyle(row).animationName];
    }""")
    assert animations[0] != "none" and animations[1] == "none", animations


def test_apply_button_names_the_selected_zone(front_picker: Page) -> None:
    expect(front_picker.locator("#zone-panel-apply")).to_have_text("套用到 A-1", timeout=1200)
    front_picker.locator("#zone-panel-cancel").click()
    _click_zone(front_picker, "yL/z3")
    expect(front_picker.locator("#zone-panel-apply")).to_have_text("套用到 A-3")
