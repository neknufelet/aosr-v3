"""分區的單一候選清單，七題操作真瀏覽器。兩款家族與未來的窗構造只放進考卷的材料庫。"""
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Locator, Page, expect
from pydantic import TypeAdapter

from aosr.gui import material_editor
from aosr.gui.gradient_plan import GradientRequest, plan_search, start_arguments
from aosr.gui.zone_design import DesignSettings
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.scoring.scheme import Scheme
from aosr.materials.library import LibraryEntry, builtin_entries
from tests.engine._opening_cases import CURTAIN
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import open_more, show_all_picker_matches, wait_candidates_shown
from tests.engine._construction_gui_server import shared_real_server
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_zone_material_pick_browser import _design
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _click_zone, _open_overview, _prepare
from tests.engine.test_gui_zone_picker_browser import _append_material

WOOL = "glass_wool_48k"
MEMBERS = ["glass_wool_48k_50mm", "glass_wool_48k_50mm_gap50"]
GLASS = ["glass_single_3mm", "glass_double_gap30", "side_window_glass_12mm_single", "side_window_glass_table_upper"]
DOORS = ["door_wood_solid", "sample_door_solid_26kg", "hall_door_hollow_core"]
# 用頁面自己的那一筆、照 loadCurve 的拿法送出，送的跟縮圖之後送的是同一份（表的點數不同就要重新編譯）。
WARM_CURVE = """id => { const entry = libraryEntry(id); const {basis: _basis, placement: _placement, ...doc} = entry;
    if (entry.kind === "construction") doc.placement = entry.placement.group;
    return fetch("/api/material-curve", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(doc)})
        .then(response => response.json()).then(data => data.status); }"""


@pytest.fixture
def panel(tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> Iterator[Page]:
    zones: dict[str, dict[str, object]] = {"yL": {"z1": {"mode": "search", "allowed": ["none"]},
                                              "z3": {"mode": "search", "allowed": [WOOL, MEMBERS[0], "none"]}}}
    _prepare(tmp_path, _design(zones))
    _append_material(tmp_path, construction(id="exam_floor", label="架高試片", placement="floor", product=True))
    floor = next(entry for entry in SAMPLE_USER_ENTRIES if entry["id"] == "joist_floor_plank_fixed")
    _append_material(tmp_path, dict(floor, id="exam_glass_floor", label="強化玻璃地板"))
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    windows = adapter.validate_python([
        construction(id=key, label=label, placement="door_window", backing="air", product=True, layers=layers)
        for key, label, layers in (
            (GLASS[0], "單片玻璃", [{"kind": "board", "surface_mass_kg_m2": 7.4, "resistance_pa_s_m": 0.0}]),
            (GLASS[1], "雙片玻璃", [{"kind": "board", "surface_mass_kg_m2": 7.8, "resistance_pa_s_m": 0.0},
                                  {"kind": "air", "thickness_m": 0.03},
                                  {"kind": "board", "surface_mass_kg_m2": 7.4, "resistance_pa_s_m": 0.0}]))])
    original = builtin_entries()
    old_members = next(entry.preset_members for entry in original if entry.kind == "optimizable" and entry.id == WOOL)
    replaced = set(GLASS[:2]) | (set(old_members) - set(MEMBERS))
    entries = tuple(entry.model_copy(update={"preset_members": tuple(MEMBERS)}) if entry.id == WOOL else entry
                    for entry in original if entry.id not in replaced)
    monkeypatch.setattr(material_editor, "builtin_entries", lambda: (*entries, *windows))
    with shared_real_server(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        listing = material_editor.MaterialStore(tmp_path).listing()
        page.route("**/api/materials", lambda route: route.fulfill(json=listing))
        _open_overview(page)
        _click_zone(page, "yL/z3")
        wait_candidates_shown(page)
        expect(page.locator("#zone-panel-mode-search")).to_be_checked()
        yield page
        assert watched.page_errors == [] and watched.console_errors == []


def _expect_row_curve(row: Locator) -> None:
    expect(row.locator(".zv-cutaway")).to_be_visible()
    row.scroll_into_view_if_needed()
    expect(row.locator(".zv-spark polyline")).to_be_visible(timeout=10000)


def test_row_shows_depth_curve_and_selected_edge(panel: Page) -> None:
    checked = panel.locator(f"#zone-panel-pick-{WOOL}")
    other = panel.locator("#zone-panel-pick-glass_wool_24k")
    expect(checked).to_be_checked()
    expect(other).not_to_be_checked()
    expect(checked.locator(".zv-description")).to_have_text("棉厚 50／100／150／200 mm、空腔 0–250 mm")
    expect(checked.locator(".zv-kind")).to_have_text("調厚度")
    _expect_row_curve(checked)
    _expect_row_curve(other)
    panel.locator(f"#zone-panel-options-{WOOL} > summary").press("Enter")
    expect(panel.locator(f"#zone-panel-row-{WOOL} .zv-curve-chart polyline")).to_be_visible()
    style = """el => [getComputedStyle(el).backgroundColor, getComputedStyle(el).borderLeftColor,
                       getComputedStyle(el.querySelector('strong')).fontWeight]"""
    before, after = checked.evaluate(style), other.evaluate(style)
    assert before[0] == after[0] and before[1] != after[1] and int(before[2]) > int(after[2])
    panel.get_by_role("searchbox", name="找材料").fill("fabric_pet_a_gap100")
    fixed = panel.locator("#zone-panel-pick-fabric_pet_a_gap100")
    expect(fixed.locator(".zv-description")).to_have_text("照產品原樣，總厚 100 mm")
    expect(fixed.locator(".zv-kind")).to_have_text("固定規格")
    _expect_row_curve(fixed)


def test_members_are_grouped_and_remain_available_after_family_unchecked(panel: Page, tmp_path: Path) -> None:
    detail = panel.locator(f"#zone-panel-members-{WOOL}")
    expect(detail.locator("summary")).to_have_text("查看 2 種現成尺寸")
    panel.locator(f"#zone-panel-options-{WOOL} > summary").press("Enter")  # 現成尺寸收在那一列的「›」裡（#2296）
    detail.locator("summary").click()
    expect(detail.locator("[data-member]")).to_have_count(2)
    for key, depth in zip(MEMBERS, ("50 mm", "100 mm"), strict=True):
        member = detail.locator(f"[data-member={key}]")
        expect(member).to_contain_text("48K 玻璃棉")
        expect(member.locator(".zv-member-depth")).to_have_text(f"總厚 {depth}")
        expect(member.get_by_role("button")).to_be_disabled()
        expect(panel.locator(f"#zone-panel-pick-{key}")).to_have_count(0)
    _expect_row_curve(panel.locator(f"#zone-panel-pick-{WOOL}"))
    search = panel.get_by_role("searchbox", name="找材料")
    search.fill("fabric_pet_a_gap100")
    _expect_row_curve(panel.locator("#zone-panel-pick-fabric_pet_a_gap100"))
    search.clear()
    panel.screenshot(path=tmp_path / "members.png")
    panel.locator(f"#zone-panel-pick-{WOOL}").click()
    for key in MEMBERS:
        search.fill(key)
        expect(panel.locator(f"#zone-panel-pick-{key}")).to_be_enabled()
    search.fill(MEMBERS[0])
    expect(panel.locator(f"#zone-panel-pick-{MEMBERS[0]}")).to_be_checked()
    search.fill(MEMBERS[1])
    expect(panel.locator(f"#zone-panel-pick-{MEMBERS[1]}")).not_to_be_checked()
    panel.locator(f"#zone-panel-pick-{MEMBERS[1]}").click()
    expect(panel.locator(f"#zone-panel-pick-{MEMBERS[1]}")).to_be_checked()


def test_none_is_an_independent_checkbox_on_the_first_row(panel: Page) -> None:
    none = panel.locator("#zone-panel-pick-none")
    expect(none).to_be_checked()
    assert none.evaluate("""el => document.querySelectorAll('.mp-group').length === 1 &&
        el.closest('.mp-group > *') === document.querySelector('.mp-group').firstElementChild""")
    none.click()
    expect(none).not_to_be_checked()
    expect(panel.locator(f"#zone-panel-pick-{WOOL}")).to_be_checked()


def test_candidate_filter_counts_independent_choices(panel: Page, tmp_path: Path) -> None:
    toggle = panel.get_by_role("button", name="只看候選 2")
    expect(toggle).to_have_text("只看候選 2")
    toggle.click()
    expect(toggle).to_have_attribute("aria-pressed", "true")
    rows = panel.locator("#zone-panel [role=checkbox]:visible")
    assert rows.evaluate_all("els => els.map(el => el.id)") == ["zone-panel-pick-none", f"zone-panel-pick-{WOOL}"]
    _expect_row_curve(panel.locator(f"#zone-panel-pick-{WOOL}"))
    panel.locator(f"#zone-panel-options-{WOOL} > summary").press("Enter")
    expect(panel.locator(f"#zone-panel-row-{WOOL} .zv-curve-chart polyline")).to_be_visible()
    panel.screenshot(path=tmp_path / "candidates.png")
    _assert_start_arguments(panel, [WOOL, "none"])
    panel.locator("#zone-panel-pick-none").click()
    toggle = panel.get_by_role("button", name="只看候選 1")
    expect(rows).to_have_count(1)
    toggle.click()
    expect(panel.locator("#zone-panel-pick-none")).to_be_visible()
    panel.locator("#zone-panel-cancel").click()
    panel.locator("#zone-page-close").click()
    panel.locator("#elevation-wall-yL").click()
    expect(panel.locator("#wall-zone-what-yL-z3")).to_contain_text("從 2 種裡挑")


def test_parameters_and_axes_are_in_the_expanded_detail(panel: Page) -> None:
    options = panel.locator(f"#zone-panel-options-{WOOL}")
    expect(options.locator(".zv-range")).to_be_hidden()
    options.locator(":scope > summary").press("Enter")
    parts = options.locator(".zv-parameter")
    expect(parts).to_have_text(["棉厚 50–200 mm", "背後空腔 0–250 mm"])
    first, last = parts.first.bounding_box(), parts.last.bounding_box()
    assert first and last and first["y"] < last["y"]
    axis = options.locator(".zv-depth-axis")
    band = axis.locator("i")
    expect(axis).to_have_attribute("aria-label", "總厚 50–300 mm")
    before_width = band.evaluate("e => e.getBoundingClientRect().width")
    panel.locator("#zone-panel-depth").fill("120")
    expect(axis).to_have_attribute("aria-label", "總厚 50–120 mm")
    assert 0 < band.evaluate("e => e.getBoundingClientRect().width") < before_width
    expect(options.locator(".zv-curve-chart polyline")).to_be_visible()


def test_the_single_list_remembers_each_methods_construction_filter(panel: Page) -> None:
    """一份清單、沒有摺疊（#2296）：按了哪一種構造，換做法再回來照樣按著；「最佳化材料」與「指定」各記各的。"""
    panels, whole = panel.locator("#zone-material-kind-panel"), panel.locator("#zone-material-kind-all")
    expect(panel.locator("#zone-panel-picker details.mp-group, #zone-panel-picker > details")).to_have_count(0)
    expect(whole).to_have_attribute("aria-pressed", "true")
    panels.click()
    expect(panels).to_have_attribute("aria-pressed", "true")
    expect(whole).to_have_attribute("aria-pressed", "false")
    expect(panel.locator(f"#zone-panel-pick-{WOOL}")).to_have_count(0)
    panel.locator("#zone-panel-mode-keep_original").check()
    panel.locator("#zone-panel-mode-search").check()
    expect(panels).to_have_attribute("aria-pressed", "true")
    panel.locator("#zone-panel-mode-fixed").check()
    expect(panel.locator("#zone-material-list [data-entry-kind=optimizable]")).to_have_count(0)
    expect(whole).to_have_attribute("aria-pressed", "true")
    panel.locator("#zone-material-kind-porous").click()
    panel.locator("#zone-panel-mode-search").check()
    expect(panels).to_have_attribute("aria-pressed", "true")
    panels.click()
    expect(whole).to_have_attribute("aria-pressed", "true")
    expect(panel.locator(f"#zone-panel-pick-{WOOL}")).to_be_checked()
    panel.locator("#zone-panel-mode-fixed").check()
    expect(panel.locator("#zone-material-kind-porous")).to_have_attribute("aria-pressed", "true")


def test_glass_windows_and_group_search_in_both_modes(panel: Page, tmp_path: Path) -> None:
    # 表列資料首次計算要編譯。先暖機，這題驗的是分組、搜尋及每列的圖。
    assert panel.evaluate(WARM_CURVE, GLASS[3]) == "drawn"
    for mode in ("search", "fixed"):
        panel.locator(f"#zone-panel-mode-{mode}").check()
        find = panel.get_by_role("searchbox", name="找材料")
        prefix = "pick" if mode == "search" else "material"
        fixed = panel.locator("#zone-material-list")
        windows = [*GLASS, "sample_window_glass_5mm"]
        # #1979：名字有「窗」的多了厚吸音窗簾；找「玻璃窗」仍只有玻璃窗。
        for term, ids in (("門", DOORS), ("窗", [*windows, CURTAIN]), ("玻璃窗", windows)):
            find.fill(term)
            show_all_picker_matches(panel)
            expect(fixed.locator(".zv-material:visible")).to_have_count(len(ids))
            for key in ids:
                expect(fixed.locator(f"#zone-panel-{prefix}-{key}")).to_be_visible()
            expect(panel.locator("#zone-material-list [data-entry-kind=optimizable]:visible")).to_have_count(0)
        find.fill("玻璃")
        show_all_picker_matches(panel)
        for key in GLASS:
            row = fixed.locator(f"#zone-panel-{prefix}-{key}")
            expect(row.locator("strong")).to_have_text(panel.evaluate("id => libraryEntry(id).label", key))
            _expect_row_curve(row)
            expect(row).to_be_in_viewport()
        if mode == "search":
            expect(panel.locator(f"#zone-panel-pick-{WOOL} strong")).to_have_text("48K 玻璃棉")
    panel.screenshot(path=tmp_path / "glass.png")
    panel.locator("#zone-panel-cancel").click()
    _click_zone(panel, "floor/auto1")
    for mode, prefix in (("fixed", "material"), ("search", "pick")):
        panel.locator(f"#zone-panel-mode-{mode}").check()
        wait_candidates_shown(panel)
        panel.get_by_role("searchbox", name="找材料").fill("地板")
        floor = panel.locator("#zone-material-list")
        show_all_picker_matches(panel)
        expected = panel.evaluate("""mode => zoneLibrary.filter(entry => ['fixed', 'construction'].includes(entry.kind) &&
            (entry.placement.surfaces.includes('floor')
              ? entry.placement.family === 'surface' || entry.placement.surfaces.length === 1 || entry.label.includes('地板')
              : mode === 'search' && entry.label.includes('地板'))
        ).map(entry => entry.id).sort()""", mode)
        assert len(expected) > 1
        rows = floor.locator(".zv-material:visible")
        expect(rows).to_have_count(len(expected))
        assert rows.evaluate_all("items => items.map(item => item.value).sort()") == expected
        expect(floor.locator(f"#zone-panel-{prefix}-exam_floor")).to_be_visible()

def _assert_start_arguments(page: Page, choices: list[str], fixed: tuple[str, ...] = ()) -> None:
    scheme = Scheme.model_validate(page.evaluate("wallDocument()"))
    design = DesignSettings.model_validate(page.evaluate("zoneDesign"))
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    plan = plan_search(scheme, design, GradientRequest(), settings, frozenset([*MEMBERS, *fixed]), pair=False)
    args = start_arguments(plan)
    actual = [value for flag, value in zip(args, args[1:]) if flag == "--allowed" and value.startswith("yL@z3=")]
    assert actual == ["yL@z3=" + ",".join(choices)]


def test_cross_zone_member_remains_available_only_where_needed(panel: Page) -> None:
    _click_zone(panel, "yL/z1")
    choice = panel.locator(f"#zone-panel-pick-{MEMBERS[0]}")
    search = panel.get_by_role("searchbox", name="找材料")
    search.fill(MEMBERS[0])
    expect(choice).not_to_be_checked()
    choice.click()
    search.fill(MEMBERS[1])
    panel.locator(f"#zone-panel-pick-{MEMBERS[1]}").click()
    _apply(panel)
    _click_zone(panel, "yL/z1")
    expect(choice).to_be_checked()
    panel.locator("#zone-panel-cancel").click()
    _click_zone(panel, "yL/z3")
    search.fill(MEMBERS[0])
    expect(choice).to_be_checked()
    expect(choice.locator("xpath=..")).to_contain_text("已經包含")
    search.fill("")
    panel.locator(f"#zone-panel-pick-{WOOL}").click()
    expect(choice).to_be_checked()
    search.fill(MEMBERS[1])
    expect(panel.locator(f"#zone-panel-pick-{MEMBERS[1]}")).not_to_be_checked()


def test_narrowed_family_keeps_five_centimetre_member_in_search(panel: Page) -> None:
    options = panel.locator(f"#zone-panel-options-{WOOL}")
    options.locator(":scope > summary").press("Enter")
    panel.locator(f"#zone-panel-range-toggle-{WOOL}").click()
    panel.locator(f"#zone-panel-range-{WOOL}-porous-low").select_option("0.1")
    expect(panel.locator(f"#zone-panel-pick-{MEMBERS[0]}")).to_be_checked()
    expect(panel.locator("#zone-panel-candidates-only")).to_have_text("只看候選 3")
    _apply(panel)
    _assert_start_arguments(panel, [WOOL, "fixed:" + MEMBERS[0], "none"])


def test_training_notice_uses_effective_candidates(panel: Page) -> None:
    expect(panel.locator(f"#zone-panel-pick-{WOOL}")).to_be_checked()
    hint = panel.get_by_text("固定款會多花訓練時間", exact=True)
    expect(hint).to_have_count(0)
    expect(panel.locator(".zone-candidate-cost")).to_have_count(0)
    panel.locator(f"#zone-panel-pick-{WOOL}").click()
    expect(hint).to_be_visible()
    open_more(panel)
    detail = panel.locator("#zone-panel-candidate-info")
    expect(detail.locator(".zone-candidate-cost")).to_be_hidden()
    detail.locator("summary").click()
    expect(detail.locator(".zone-candidate-cost")).to_contain_text("放進訓練")


def test_glass_floor_has_no_window_alias(panel: Page) -> None:
    panel.locator("#zone-panel-cancel").click()
    _click_zone(panel, "floor/auto1")
    panel.locator("#zone-panel-mode-fixed").check()
    search = panel.get_by_role("searchbox")
    row = panel.locator("#zone-panel-material-exam_glass_floor")
    search.fill("玻璃")
    expect(row.locator("strong")).to_have_text("強化玻璃地板")
    search.fill("玻璃窗")
    expect(row).to_be_hidden()


DEEP_MEMBER = "glass_wool_48k_50mm_gap100"
INDEPENDENT = "slotted_wood_typ9_absorber40_gap98"


def test_depth_filters_panel_and_start_without_losing_saved_choices(tmp_path: Path, browser: Browser) -> None:
    allowed = [WOOL, DEEP_MEMBER, "none"]
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": allowed}}}))
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-depth").fill("120")
        toggle = page.locator("#zone-panel-candidates-only")
        toggle.click()
        expect(toggle).to_have_text("只看候選 2")
        expect(page.locator("#zone-panel-search-from")).to_contain_text("2 種")
        expect(page.locator("#zone-panel-list [role=checkbox]:visible")).to_have_count(2)
        for key in (WOOL, "none"):
            expect(page.locator(f"#zone-panel-pick-{key}")).to_be_checked()
        expect(page.locator(".zone-candidate-cost")).to_have_count(0)
        _apply(page)
        assert page.evaluate("zoneLimits.red") == 0
        assert page.evaluate("zoneDesign.zones.yL.z3.allowed") == allowed
        _assert_start_arguments(page, [WOOL, "none"], (DEEP_MEMBER,))
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-depth").fill("200")
        page.locator(f"#zone-panel-pick-{WOOL}").click()
        expect(page.locator(f"#zone-panel-pick-{DEEP_MEMBER}")).to_be_checked()


def test_return_to_saved_depth_repaints_rows_count_and_cost(tmp_path: Path, browser: Browser) -> None:
    allowed = [WOOL, DEEP_MEMBER, INDEPENDENT, "none"]
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": allowed, "max_depth_m": 0.2}}}))
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        toggle = page.locator("#zone-panel-candidates-only")
        toggle.click()
        depth = page.locator("#zone-panel-depth")
        expect(depth).to_have_value("200")
        for mm, count in (("200", 3), ("120", 2), ("200", 3)):
            if depth.input_value() != mm:
                depth.fill(mm)
            expect(toggle).to_have_text(f"只看候選 {count}")
            expect(page.locator("#zone-panel-search-from")).to_contain_text(f"{count} 種")
            expect(page.locator("#zone-panel-list [role=checkbox]:visible")).to_have_count(count)
            expect(page.locator(".zone-candidate-cost")).to_have_count(int(mm == "200"))
            fixed = page.locator(f"#zone-panel-pick-{INDEPENDENT}")
            if mm == "200":
                expect(fixed).to_be_checked()
            else:
                expect(fixed).to_have_count(0)


def test_mixed_depth_axis_names_each_zone_and_limit(tmp_path: Path, browser: Browser) -> None:
    zones: dict[str, object] = {key: {"mode": "search", "allowed": [WOOL, "none"], "max_depth_m": cap}
                                for key, cap in (("z1", 0.12), ("z3", 0.25))}
    _prepare(tmp_path, _design({"yL": zones}))
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        for key in zones:
            _click_zone(page, f"yL/{key}")
        options = page.locator(f"#zone-panel-options-{WOOL}")
        options.locator(":scope > summary").press("Enter")
        axis = options.locator(".zv-depth-axis")
        expect(axis).to_contain_text("各區不同")
        expect(axis).to_contain_text("A-1：120 mm")
        expect(axis).to_contain_text("A-3：250 mm")


def test_overlapping_depth_replies_update_the_visible_candidates(tmp_path: Path, browser: Browser) -> None:
    choices = [WOOL, DEEP_MEMBER, INDEPENDENT, "none"]
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "allowed": choices, "max_depth_m": 0.2}}}))
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        toggle = page.locator("#zone-panel-candidates-only")
        toggle.click()
        expect(toggle).to_have_text("只看候選 3")
        expect(page.locator(f"#zone-panel-pick-{INDEPENDENT}")).to_be_checked()
        # 兩份回覆均由真伺服器計算。先扣住已收到的結果，等兩次輸入完成，再依序交還面板。
        page.evaluate("""() => {
            const original = api;
            window.releaseDepth = {};
            api = async (path, method, body, headers) => {
                const result = await original(path, method, body, headers);
                if (path !== "/api/zone-candidates") return result;
                return new Promise(resolve => { releaseDepth[body[0].cap] = () => resolve(result); });
            };
        }""")
        depth = page.locator("#zone-panel-depth")
        depth.fill("120")
        depth.fill("130")
        page.wait_for_function("() => Boolean(releaseDepth[0.12] && releaseDepth[0.13])")
        page.evaluate("releaseDepth[0.12]()")
        expect(toggle).to_have_text("只看候選 3")
        page.evaluate("releaseDepth[0.13]()")
        expect(toggle).to_have_text("只看候選 2")
        expect(depth).to_have_value("130")
        expect(page.locator("#zone-panel-search-from")).to_contain_text("2 種")
        rows = page.locator("#zone-panel-list [role=checkbox]:visible")
        assert rows.evaluate_all("els => els.map(el => el.id)") == ["zone-panel-pick-none", f"zone-panel-pick-{WOOL}"]


def test_default_search_candidates_match_the_read_only_wall(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path, _design({"yL": {"z3": {"mode": "search", "max_depth_m": 0.01}}}))
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-candidates-only").click()
        expect(page.locator("#zone-panel-candidates-only")).to_have_text("只看候選 1")
        expect(page.locator("#zone-panel-list [role=checkbox]:visible")).to_have_count(1)
        expect(page.locator("#zone-panel-pick-none")).to_be_checked()
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-page-close").click()
        page.locator("#elevation-wall-yL").click()
        expect(page.locator("#wall-zone-what-yL-z3")).to_contain_text("從 1 種裡挑（不貼）")
        assert "allowed" not in page.evaluate("zoneSetting('yL', 'z3')")
