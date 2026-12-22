"""分區頁「最佳化材料」那一格的「背後」（#1330）：背後換成材料庫一筆（VPR 鋼板共振吸音固定當背牆），程式只調前面的層。

用自編房間（``_zone_naming_room``）在真瀏覽器操作：選背後、填最深、套用、存檔、重開，核方案那一區的材料逐欄等於選的那一筆、
設計設定記得換之前的原牆、開跑預覽的前層上限＝最深－背後總深；換回原牆逐欄放回原本那一面；最深比背後還淺就擋。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TypedDict, cast

from playwright.sync_api import Browser, Locator, Page, expect

from pydantic import TypeAdapter

from aosr.materials.library import LibraryEntry, builtin_entries, fixed_surface
import json
import re

from tests.engine._construction_cases import construction
from tests.engine._construction_preset_answers import FITTED_VPR_IDS
from tests.engine.test_gui_zone_range_browser import _cell
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import (
    _apply, _click_zone, _materials_before, _open_overview, _prepare, _save, _stored,
)
from tests.engine._input_step import in_step

VPR, = FITTED_VPR_IDS


class Box(TypedDict):
    """圖上一個部位的框（getBBox 換成左上右下）與它的 class。"""
    name: str
    x: float
    y: float
    r: float
    b: float

ZONE = ("yL", "z1")  # 自編房間裡貼在原牆上的一區：換回原牆要拆得回它記的原牆
SHOTS = Path(os.environ.get("AOSR_BACKING_SHOTS", "")) if os.environ.get("AOSR_BACKING_SHOTS") else None


def _vpr_material() -> dict[str, object]:
    entry, = [item for item in builtin_entries() if item.id == VPR]
    material = fixed_surface(entry)
    assert material is not None
    return cast(dict[str, object], material.model_dump(mode="json"))


def _original_wall() -> dict[str, object]:
    material = _materials_before()[ZONE[0]][ZONE[1]]
    assert material["kind"] == "mounted_on_wall"
    return cast(dict[str, object], material["wall"])


def _open_search_panel(page: Page) -> None:
    page.set_viewport_size({"width": 1440, "height": 900})
    _open_overview(page)
    _click_zone(page, "/".join(ZONE))
    page.locator("#zone-panel-mode-search").check()
    expect(page.locator("#zone-panel-backing-pick")).to_be_visible()


def _leave_and_save(page: Page) -> None:
    """回輸入頁按儲存（方案與設計設定一起存）。"""
    page.locator("#zone-details summary").click()
    page.locator("#zone-page-close").click()
    _save(page, design=True)


def _shot(page: Page, name: str) -> None:
    if SHOTS is not None:
        page.screenshot(path=str(SHOTS / name))


def test_backing_swaps_the_zone_wall_keeps_the_original_and_counts_in_the_depth(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    # 這一題要讀開跑前的預覽，預覽會問整台機器有沒有一跑在算：給假的那一層，不問跑考卷那台機器的 systemctl
    # （沒有使用者服務匯流排的機器上整個預覽回錯；在老闆的機器上會讀到真的在跑的服務）。
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_search_panel(page)
        expect(page.locator("#zone-panel-backing-pick")).to_have_value("")
        _shot(page, "backing-plain.png")
        page.locator("#zone-panel-backing-pick").select_option(VPR)
        expect(page.locator("#zone-panel-backing-strip")).to_be_visible()
        page.locator("#zone-panel-depth").fill("250")
        expect(page.locator("#zone-panel-deepest .zv-extra-name")).to_contain_text("最深（含 VPR")
        expect(page.locator("#zone-panel-front-room")).to_have_text("前面最多 149 mm")
        expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
        expect(page.locator("#zone-panel-list")).to_contain_text("也可以不貼（只有 VPR")
        _shot(page, "backing-vpr.png")
        _apply(page)
        _leave_and_save(page)

        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert saved["mode"] == "search"
        assert saved["backing_entry"] == VPR
        assert saved["backing_wall"] == _original_wall()
        assert saved["max_depth_m"] == 0.25
        assert materials[ZONE[0]][ZONE[1]] == _vpr_material()
        plan = page.request.post(f"{base}/api/gradient/schemes/{SAMPLE}/plan", data={}).json()["plan"]
        assert abs(plan["max_depths"][f"{ZONE[0]}@{ZONE[1]}"] - 0.149) < 1e-12

        page.reload()
        _open_search_panel(page)
        expect(page.locator("#zone-panel-backing-pick")).to_have_value(VPR)
        expect(page.locator("#zone-panel-front-room")).to_have_text("前面最多 149 mm")
        page.locator("#zone-panel-backing-pick").select_option("")
        expect(page.locator("#zone-panel-backing-strip")).to_have_count(0)
        _apply(page)
        _leave_and_save(page)

        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert "backing_entry" not in saved and "backing_wall" not in saved
        assert materials[ZONE[0]][ZONE[1]] == _original_wall()


def test_backing_deeper_than_the_depth_cannot_be_applied(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_search_panel(page)
        page.locator("#zone-panel-backing-pick").select_option(VPR)
        page.locator("#zone-panel-depth").fill("80")
        expect(page.locator("#zone-panel-apply")).to_be_disabled()
        expect(page.locator("#zone-panel")).to_contain_text("最深沒有比背後的VPR深")
        assert base


def test_backing_menu_lists_the_vpr_under_resonant_and_no_porous_product(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_search_panel(page)
        groups = page.locator("#zone-panel-backing-pick optgroup")
        labels = [groups.nth(index).get_attribute("label") for index in range(groups.count())]
        assert "共振吸音" in labels
        resonant = page.locator('#zone-panel-backing-pick optgroup[label="共振吸音"] option')
        assert VPR in [resonant.nth(index).get_attribute("value") for index in range(resonant.count())]
        assert page.locator('#zone-panel-backing-pick option[value="glass_wool_48k_50mm"]').count() == 0
        assert base


# 自編實測表（數字全是編的）：底構造 12 mm 板＋40 mm 空腔、剛背，共 52 mm。
_MEASURED_ON_GAP: dict[str, object] = {
    "id": "lab_measured_on_gap", "label": "自編實測表（板背 40 mm 空腔）", "provenance": "literature",
    "source": "合成：考卷自己編的數字，不對應任何真實材料或量測", "links": [], "notes": [], "kind": "fixed",
    "material": {"kind": "measured_impedance",
                 "points": [{"frequency_hz": hz, "real_pa_s_m": 9000.5 + hz, "imag_pa_s_m": -4000.5}
                            for hz in (63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0)],
                 "base_assembly": {"kind": "assembly", "layers": [
                     {"kind": "board", "surface_mass_kg_m2": 8.5, "resistance_pa_s_m": 0.0, "thickness_m": 0.012},
                     {"kind": "air", "thickness_m": 0.04}], "backing": "rigid"},
                 "source_and_conditions": "合成表：考卷自己編的，沒有量測條件", "fill_rule": "log_linear_table_base_assembly_outside_v1"}}


def test_measured_backing_counts_its_base_construction_like_the_server(tmp_path: Path, browser: Browser) -> None:
    """實測表當背後：面板照它的底構造扣，跟伺服器同一個數。

    #2025 第 6 項起背後下拉不列型錄表面（原本這題選的內建「實心木門」底構造只是補值用的 1 mm 空氣，選不到了），
    改用考卷當場存的一筆自編實測表，底構造是真的分層（12 mm 板＋40 mm 空腔）：最深 250 扣 52 剩 198（指揮 2026-12-20 核准）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/lab_measured_on_gap", data=_MEASURED_ON_GAP).ok
        _open_search_panel(page)
        page.locator("#zone-panel-backing-pick").select_option("lab_measured_on_gap")
        page.locator("#zone-panel-depth").fill("250")
        expect(page.locator("#zone-panel-front-room")).to_have_text("前面最多 198 mm")
        assert base


def test_changing_only_the_backing_rechecks_the_candidates(tmp_path: Path, browser: Browser) -> None:
    """已存最深 18 公分的最佳化材料區，只把背後換成 VPR：候選照剩下的 8 公分重判，不沿用已存那一份。"""
    _prepare(tmp_path, {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE,
                        "zones": {ZONE[0]: {ZONE[1]: {"mode": "search", "allowed": ["glass_wool_48k", "none"], "max_depth_m": 0.18}}}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_search_panel(page)
        expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
        expect(page.locator("#zone-panel-list")).to_contain_text("目前範圍含 4 款")
        page.locator("#zone-panel-backing-pick").select_option(VPR)
        expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
        expect(page.locator("#zone-panel-list")).to_contain_text("目前範圍含 1 款")
        assert base


def _vpr_applied(page: Page, depth: str = "250") -> None:
    _open_search_panel(page)
    page.locator("#zone-panel-backing-pick").select_option(VPR)
    page.locator("#zone-panel-depth").fill(depth)
    expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
    _apply(page)


def test_depth_only_apply_keeps_the_saved_backing_material(tmp_path: Path, browser: Browser) -> None:
    """背後沒重選、只改最深：送出的那一區帶 keep_backing（伺服器照方案裡那一份留著，不從材料庫換新版）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _vpr_applied(page)
        _click_zone(page, "/".join(ZONE))
        page.locator("#zone-panel-depth").fill("300")
        with page.expect_request(lambda r: r.url.endswith("/api/zone-material/batch")) as sent:
            _apply(page)
        change, = json.loads(cast(str, sent.value.post_data))["changes"]
        assert change["choice"] == "backing" and change["material_id"] == VPR and change["keep_backing"] is True
        assert change["backing_wall"] == _original_wall()
        assert base


def test_switching_back_and_narrowing_in_one_apply_checks_ranges_against_the_original_wall(tmp_path: Path, browser: Browser) -> None:
    """已存背後 VPR、最深 25（前面 15）。同一次把背後換回原牆、48K 棉厚收成 20 cm：套用前範圍檢查照換回後的 25 公分判，放得下就套用。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _vpr_applied(page)
        _click_zone(page, "/".join(ZONE))
        page.locator("#zone-panel-backing-pick").select_option("")
        page.locator(_cell(page, "glass_wool_48k", "porous", "low")).select_option("0.2")
        page.locator(_cell(page, "glass_wool_48k", "porous", "high")).select_option("0.2")
        _apply(page)
        _leave_and_save(page)
        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert "backing_entry" not in saved
        assert cast(dict[str, dict[str, object]], saved["ranges"])["glass_wool_48k"]["porous_m"] == [0.2, 0.2]
        assert materials[ZONE[0]][ZONE[1]] == _original_wall()
        assert base


def test_own_rigid_construction_as_backing_reads_as_a_normal_search_zone(tmp_path: Path, browser: Browser) -> None:
    """自己組的剛背構造當背後：選得到（我組的）、套用後那一區照最佳化材料畫，不說看不出；截圖給人看。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        own = construction(id="lab_rigid", label="自編剛背共振板")
        assert page.request.put(f"{base}/api/materials/lab_rigid", data=own).ok
        _open_search_panel(page)
        expect(page.locator('#zone-panel-backing-pick optgroup[label="我組的"] option[value="lab_rigid"]')).to_have_count(1)
        page.locator("#zone-panel-backing-pick").select_option("lab_rigid")
        page.locator("#zone-panel-depth").fill("250")
        expect(page.locator("#zone-panel-front-room")).to_have_text("前面最多 187 mm")
        expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
        _apply(page)
        zone = page.locator(f"#zone-map [data-wall='{ZONE[0]}'][data-zone='{ZONE[1]}']")
        expect(zone).not_to_contain_text("看不出")
        expect(page.locator("#zone-page")).not_to_contain_text("看不出")
        _shot(page, "backing-own-applied.png")
        _click_zone(page, "/".join(ZONE))
        expect(page.locator("#zone-panel-backing-pick")).to_have_value("lab_rigid")
        _shot(page, "backing-own-panel.png")


def test_map_names_the_backing_until_switched_back(tmp_path: Path, browser: Browser) -> None:
    """套用背後 VPR 之後，圖上那一區寫「背後 VPR」、滑過去的說明也有；換回原牆那一行就拿掉（#1338）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _vpr_applied(page)
        zone = page.locator(f"#zone-map [data-wall='{ZONE[0]}'][data-zone='{ZONE[1]}']")
        expect(zone.locator(".zv-backing-label")).to_have_text("背後 VPR")
        expect(zone.locator("title")).to_contain_text("最佳化材料，背後 VPR")
        _laid_apart(zone)
        _shot(page, "backing-map.png")
        _click_zone(page, "/".join(ZONE))
        page.locator("#zone-panel-backing-pick").select_option("")
        _apply(page)
        expect(zone.locator(".zv-backing-label")).to_have_count(0)
        expect(zone.locator("title")).not_to_contain_text("背後")
        assert base


def _laid_apart(zone: Locator) -> None:
    """那一區上的號碼圈、做法字、背後那一行、配對記號互不重疊，而且都在那一區裡面（#1338 審查：只核字會漏掉壓字與越界）。"""
    boxes = cast(list[Box], zone.evaluate("""group => {
        const box = node => { const b = node.getBBox(); return {name: node.getAttribute('class') || node.tagName, x: b.x, y: b.y, r: b.x + b.width, b: b.y + b.height}; };
        const parts = [...group.querySelectorAll('.zv-badge, .zv-search-label, .zv-backing-label, .zv-pair-mark, .zv-missed-bg, .zv-pair-words:not(.zv-hide)')];
        return [box(group.querySelector('.zv-fill')), ...parts.map(box)]; }"""))
    _apart(boxes)


def test_long_backing_name_is_cut_inside_the_zone(tmp_path: Path, browser: Browser) -> None:
    """自組剛背構造短名是一長串大寫英文：圖上那一行截短加「…」、整行留在那一區裡面。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        own = construction(id="lab_wide", label="WWWWWWWWWWWWWWWWWWWW 自編剛背")
        assert page.request.put(f"{base}/api/materials/lab_wide", data=own).ok
        _open_search_panel(page)
        page.locator("#zone-panel-backing-pick").select_option("lab_wide")
        page.locator("#zone-panel-depth").fill("250")
        expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
        _apply(page)
        zone = page.locator(f"#zone-map [data-wall='{ZONE[0]}'][data-zone='{ZONE[1]}']")
        expect(zone.locator(".zv-backing-label")).to_have_text(re.compile(r"^背後 W+…$"))
        _laid_apart(zone)


def test_ceiling_with_a_backing_names_it_on_the_plan(tmp_path: Path, browser: Browser) -> None:
    """天花那一塊（自編房間裡最大的那塊）最佳化材料、背後換成一筆：天花圖上那一塊也寫「背後 ○○」（#1338 審查：地板、天花另一支畫法）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_overview(page)
        _click_zone(page, "ceiling/auto1")
        page.locator("#zone-panel-mode-search").check()
        pick = page.locator("#zone-panel-backing-pick")
        expect(pick).to_be_visible()
        pick.select_option(VPR)
        page.locator("#zone-panel-depth").fill("600")
        expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
        _apply(page)
        zone = page.locator("#zone-map [data-wall='ceiling'][data-zone='auto1']")
        expect(zone.locator(".zv-backing-label")).to_have_text("背後 VPR")
        expect(zone.locator("title")).to_contain_text("背後 VPR")
        assert base


# 頁面給考卷的畫一區口（window.zoneShapeFor），用指定的大小與配對記號重畫背後換成 VPR 的那一區、量各部位的框（重現審查那幾種排法）。
DRAW = """([wall, key, width, height, mark]) => {
    const item = {wall, key, id: `${wall}/${key}`, label: {number: 1, numberText: '①', name: '一區'}, zone: {material: {}, area: 'rectangle'},
                  method: 'search', shown: 'search'};
    const group = window.zoneShapeFor(item, width, height, mark);
    const map = document.getElementById('zone-map'); (map.tagName.toLowerCase() === 'svg' ? map : map.querySelector('svg')).append(group);
    const box = node => { const b = node.getBBox(); return {name: node.getAttribute('class') || node.tagName, x: b.x, y: b.y, r: b.x + b.width, b: b.y + b.height}; };
    const parts = [...group.querySelectorAll('.zv-badge, .zv-search-label, .zv-backing-label, .zv-pair-mark, .zv-missed-bg, .zv-pair-words:not(.zv-hide)')];
    const found = [box(group.querySelector('.zv-fill')), ...parts.map(box)];
    group.remove();
    return found; }"""


def _apart(boxes: list[Box], behind: bool = True) -> None:
    """第一個是那一區的底，其餘部位都要在底裡面、而且兩兩不疊（「沒配成一對」黑條本來就墊在那一句底下，不互比）。"""
    fill, parts = boxes[0], boxes[1:]
    assert any(part["name"] == "zv-backing-label" for part in parts) is behind, parts
    for part in parts:
        assert fill["x"] - 0.5 <= part["x"] and part["r"] <= fill["r"] + 0.5 and fill["y"] - 0.5 <= part["y"] and part["b"] <= fill["b"] + 0.5, (part, fill)
    apart = [part for part in parts if part["name"] != "zv-pair-words zv-missed-words"]
    for index, first in enumerate(apart):
        for second in apart[index + 1:]:
            overlap = min(first["r"], second["r"]) - max(first["x"], second["x"]) > 0.5 and min(first["b"], second["b"]) - max(first["y"], second["y"]) > 0.5
            assert not overlap, (first, second)


def test_backing_line_never_sits_on_the_badge_or_pair_marks(tmp_path: Path, browser: Browser) -> None:
    """窄區（80 × 100，號碼圈會壓到整句）、窄又有記號（放不下背後那一行）、成對（六角形記號）、沒配成（黑條）、沒有記號：背後那一行與號碼圈、做法字、記號都不疊（#1338 審查）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _vpr_applied(page)
        cases = [(80, 100, None, True), (80, 140, "pair", True), (190, 140, "pair", True), (190, 140, "missed", True), (120, 140, None, True),
                 (80, 100, "pair", False), (80, 100, "missed", False)]  # 最後兩種放不下背後那一行：不寫，也不壓字
        for width, height, mark, behind in cases:
            _apart(cast(list[Box], page.evaluate(DRAW, [ZONE[0], ZONE[1], width, height, mark])), behind)
        assert base


def test_leaving_with_an_unapplied_backing_says_so_on_the_input_page(tmp_path: Path, browser: Browser) -> None:
    """選了背後、沒按套用就回「房間方案輸入」：草稿照留（回來接著改），輸入頁講一句沒套用、儲存不會帶上
    （#1340：老闆選了 VPR 沒套用，存檔裡沒有）；回分區頁那一句就收掉，套用後再回去也不講。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_search_panel(page)
        page.locator("#zone-panel-backing-pick").select_option(VPR)
        expect(page.locator("#zone-page-search")).to_have_text("套用並前往最佳化材料")
        page.locator("#zone-details summary").click()
        page.locator("#zone-page-close").click()
        expect(page.locator("#zone-map")).to_be_hidden()
        expect(page.locator("#zone-pending-note")).to_be_visible()
        expect(page.locator("#zone-pending-note")).to_contain_text("沒套用")
        in_step(page, "#zone-page-open").click()
        expect(page.locator("#zone-pending-note")).to_be_hidden()
        expect(page.locator("#zone-panel-backing-pick")).to_have_value(VPR)
        page.locator("#zone-panel-apply").click()
        page.locator("#zone-details summary").click()
        page.locator("#zone-page-close").click()
        expect(page.locator("#zone-map")).to_be_hidden()
        expect(page.locator("#zone-pending-note")).to_be_hidden()
        assert base


def test_backing_changed_back_to_the_wall_is_not_unapplied(tmp_path: Path, browser: Browser) -> None:
    """背後改成 VPR 又改回原牆＝跟存的一樣：回房間方案輸入不講沒套用（#1340 審查）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_search_panel(page)
        page.locator("#zone-panel-apply").click()  # 先把「最佳化材料」套用，這一區存的就是背後原牆
        expect(page.locator("#zone-page-search")).to_have_text("前往最佳化材料")
        _click_zone(page, "/".join(ZONE))  # 套用後選取清掉了，再點回這一區
        pick = page.locator("#zone-panel-backing-pick")
        pick.select_option(VPR)
        expect(page.locator("#zone-page-search")).to_have_text("套用並前往最佳化材料")
        pick.select_option("")
        expect(page.locator("#zone-page-search")).to_have_text("前往最佳化材料")
        page.locator("#zone-page-close").click()
        expect(page.locator("#zone-map")).to_be_hidden()
        expect(page.locator("#zone-pending-note")).to_have_count(0)
        assert base


def test_backing_and_a_narrowed_range_apply_together_on_a_zone_with_a_mounted_layer(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 agy N1：貼在原牆上的一區，同一次換成最佳化材料、背後選 VPR、又收窄一格範圍。套用前範圍檢查要照
    貼之前的那一面原牆記背後（修前把整個貼層構造當原牆送去，伺服器回「設計設定格式不對」、這一區永遠套用不了）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_search_panel(page)
        page.locator("#zone-panel-backing-pick").select_option(VPR)
        page.locator("#zone-panel-depth").fill("250")
        expect(page.locator("#zone-panel-form")).to_have_attribute("data-candidates", "checked")
        page.locator(_cell(page, "glass_wool_48k", "porous", "low")).select_option("0.1")
        page.locator(_cell(page, "glass_wool_48k", "porous", "high")).select_option("0.1")
        _apply(page)
        _leave_and_save(page)
        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert saved["backing_entry"] == VPR
        assert saved["backing_wall"] == _original_wall()
        assert cast(dict[str, dict[str, object]], saved["ranges"])["glass_wool_48k"]["porous_m"] == [0.1, 0.1]
        assert materials[ZONE[0]][ZONE[1]] == _vpr_material()
        assert base


def test_back_to_the_wall_over_a_replacement_backing_changes_nothing_and_says_why(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 agy 5B-01：背後換之前那一塊是之前從材料庫選上去取代牆面的（設計設定記著 replaced_entry）。改成
    「用初始材質」：看不出原牆，這一區整個不改（方案還是 VPR、設計設定還記著背後），上面那句說為什麼；修前材料換回那一塊、
    設計設定記成用初始材質，深度上限與改善基準都繞過。"""
    panel = {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}
    design: dict[str, object] = {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE, "zones": {ZONE[0]: {ZONE[1]: {
        "mode": "search", "allowed": ["glass_wool_48k", "none"], "max_depth_m": 0.25, "backing_entry": VPR, "backing_wall": panel,
        "replaced_entry": "some_measured_panel"}}}}
    _prepare(tmp_path, design)
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    scheme = json.loads(path.read_text(encoding="utf-8"))
    zone, = [item for item in scheme["scene"]["surface_zones_by_wall"][ZONE[0]] if item.get("id") == ZONE[1]]
    zone["material"] = _vpr_material()
    path.write_text(json.dumps(scheme), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_overview(page)
        _click_zone(page, "/".join(ZONE))
        page.locator("#zone-panel-mode-keep_original").check()
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-page")).to_contain_text("看不出")
        _leave_and_save(page)
        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert saved["mode"] == "search" and saved["backing_entry"] == VPR and saved["backing_wall"] == panel
        assert materials[ZONE[0]][ZONE[1]] == _vpr_material()
        assert base


def test_a_picked_construction_with_a_layer_on_it_keeps_the_layer_when_search_is_refused(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 Astra 5-01：這一區是之前選上去的裸構造（記著選料代號）、上面再貼一層。改成最佳化材料：伺服器說
    看不出原牆、交給搜尋會把裸構造當牆，這一區不改——方案那一區的貼層要原樣留著（修前材料先換成拆掉貼層的那一塊，
    設計設定卻沒動，存檔後貼層不見了）。"""
    entry = construction("rigid", id="picked_panel", label="自編硬背板")
    surface = fixed_surface(TypeAdapter(LibraryEntry).validate_python(entry))
    assert surface is not None
    panel = cast(dict[str, object], surface.model_dump(mode="json"))
    design: dict[str, object] = {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE,
              "zones": {ZONE[0]: {ZONE[1]: {"mode": "fixed", "picked_entry": "picked_panel"}}}}
    _prepare(tmp_path, design)
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    scheme = json.loads(path.read_text(encoding="utf-8"))
    zone, = [item for item in scheme["scene"]["surface_zones_by_wall"][ZONE[0]] if item.get("id") == ZONE[1]]
    assert zone["material"]["kind"] == "mounted_on_wall"
    zone["material"]["wall"] = panel
    mounted = json.loads(json.dumps(zone["material"]))
    path.write_text(json.dumps(scheme), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/picked_panel", data=entry).ok
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_overview(page)
        _click_zone(page, "/".join(ZONE))
        page.locator("#zone-panel-mode-search").check()
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-page")).to_contain_text("是之前選上去的")
        _leave_and_save(page)
        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert saved["mode"] == "fixed" and saved["picked_entry"] == "picked_panel"
        assert materials[ZONE[0]][ZONE[1]] == mounted


def test_a_picked_construction_is_not_moved_behind_a_backing(tmp_path: Path, browser: Browser) -> None:
    """第五步複審 H1（agy 5B-01 的另一條路）：這一區是之前選上去的裸構造（記著選料代號）。改成最佳化材料、背後換 VPR：伺服器
    回了選料紀錄、看不出原牆，這一區不改、說一句（修前換背後那一步不回紀錄，網頁照換，裸構造被記成背後換之前的原牆，
    之後換回來就當原牆、深度上限與基準都繞過）。"""
    entry = construction("rigid", id="picked_panel", label="自編硬背板")
    surface = fixed_surface(TypeAdapter(LibraryEntry).validate_python(entry))
    assert surface is not None
    panel = cast(dict[str, object], surface.model_dump(mode="json"))
    design: dict[str, object] = {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE,
              "zones": {ZONE[0]: {ZONE[1]: {"mode": "fixed", "picked_entry": "picked_panel"}}}}
    _prepare(tmp_path, design)
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    scheme = json.loads(path.read_text(encoding="utf-8"))
    zone, = [item for item in scheme["scene"]["surface_zones_by_wall"][ZONE[0]] if item.get("id") == ZONE[1]]
    zone["material"] = panel
    path.write_text(json.dumps(scheme), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/picked_panel", data=entry).ok
        _open_search_panel(page)
        page.locator("#zone-panel-backing-pick").select_option(VPR)
        page.locator("#zone-panel-depth").fill("250")
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-page")).to_contain_text("是之前選上去的")
        _leave_and_save(page)
        settings, materials = _stored(tmp_path)
        saved = cast(dict[str, dict[str, object]], settings[ZONE[0]])[ZONE[1]]
        assert saved["mode"] == "fixed" and saved["picked_entry"] == "picked_panel" and "backing_entry" not in saved, saved
        assert materials[ZONE[0]][ZONE[1]] == panel
