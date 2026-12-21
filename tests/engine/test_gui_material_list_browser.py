"""材料庫兩頁（指定材料、最佳化材料）用同一把尺比較。用自編材料考收合群組、分組、初值剖面與搜尋。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Route, expect

from aosr.gui.material_editor import user_library_path
from aosr.materials.library import SCHEMA_VERSION
from tests.engine._material_list_steps import material_row
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._construction_gui_server import shared_real_server
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine._construction_cases import construction
from tests.engine.test_material_library_vpr import _panel, _table, _vpr, _wool


def _sample_library(folder: Path) -> None:
    materials = [_panel(), _table(), _wool(), _vpr(),
                 _panel() | {"id": "demo109_sample", "label": "示範房吸音板"},
                 _table() | {"id": "trial_table", "label": "牆板草稿"}]
    user_library_path(folder).write_text(json.dumps({"schema_version": SCHEMA_VERSION, "materials": materials}), encoding="utf-8")


def test_material_tabs_count_folded_rows_and_show_sections_and_curves(tmp_path: Path, browser: Browser) -> None:
    """兩頁（設計稿 IAM1／IAM1b）：分頁上的數字＝攤開列出的筆數（示範房、草稿、現成尺寸收起來不算）；分組照種類、順序固定；
    每一列有剖面小圖、吸音小曲線、125 Hz；最佳化材料多一格可調範圍；數據來源與代號收在第三層「細節」。"""
    _sample_library(tmp_path)
    with shared_real_server(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        expect(page.get_by_role("tab")).to_have_count(3)
        fixed = page.get_by_role("tab", name=re.compile("指定材料"))
        optimizable = page.get_by_role("tab", name=re.compile("最佳化材料"))
        expect(fixed).to_have_attribute("aria-selected", "true")
        panel = page.get_by_role("tabpanel")
        for group, material in (("示範房", "demo109_sample"), ("草稿", "trial_table")):
            row = page.locator(f'.catalog-list [data-id="{material}"]')
            home = row.evaluate("node => node.closest('[role=tabpanel]').id.replace('panel-', '')")
            page.locator(f"#tab-{home}").click()
            expect(row).to_be_hidden()
            panel.locator("summary").filter(has_text=group).click()
            expect(row).to_be_visible()
        orders = {"fixed": ["窗", "門", "牆", "地板", "天花"], "optimizable": ["多孔（棉、布）", "共振（開孔板、開縫板）", "薄板（低頻）"]}
        for tab, kind in ((fixed, "fixed"), (optimizable, "optimizable")):
            tab.click()
            listed = panel.locator(".catalog-list > .material-item")
            expect(listed.first).to_be_visible()
            expect(tab.locator("small")).to_have_text(str(listed.count()))
            headings = [text.rstrip("0123456789") for text in panel.locator(".catalog-heading").all_inner_texts()]
            assert headings == [name for name in orders[kind] if name in headings], headings
            for row in listed.all():
                expect(row.get_by_role("img", name=re.compile("剖面"))).to_be_visible()
                expect(row.locator("svg.curve polyline")).to_be_visible(timeout=60_000)
                expect(row.locator(".a125")).to_have_text(re.compile(r"^(\d\.\d\d|—)$"))
            expect(panel.locator(".catalog-list > .material-item .range")).to_have_count(listed.count() if kind == "optimizable" else 0)
        expect(panel.locator('[data-id="user_wool_32k"] .range')).to_contain_text("棉")
        sample = panel.locator('[data-id="user_panel"]')  # 自編吸音板（貼上去的處理）在最佳化材料那一頁
        expect(sample.get_by_text("user_panel", exact=True)).to_be_hidden()
        sample.get_by_text("細節", exact=True).click()
        expect(sample.get_by_text("user_panel", exact=True)).to_be_visible()
        expect(sample).to_contain_text("30 mm")
        expect(sample.locator(".source-badge")).to_be_visible()
        fixed.click()
        page.get_by_role("searchbox", name="搜尋名稱").fill("玻璃窗")
        shown = panel.locator(".material-item:visible")
        expect(shown).to_have_count(2)
        expect(shown.first).to_contain_text("玻璃窗")
        assert (watched.console_errors, watched.page_errors) == ([], [])


def test_preview_shows_flagged_bands_and_verbatim_warnings_after_reload(tmp_path: Path, browser: Browser) -> None:
    _sample_library(tmp_path)
    warnings = ["低頻使用考卷補值。", "高頻是考卷外推。"]
    reference = {"sentence": "界線以下僅供參考。", "why_only": "考卷給的原因。"}
    expected_warnings = [*warnings, reference["sentence"], reference["why_only"]]
    reply = {"status": "drawn", "frequencies_hz": [31.5, 100, 250, 500, 1000, 2000], "absorption": [.2] * 6,
             "spans": [{"kind": "model_fill", "low_hz": 31.5, "high_hz": 100},
                       {"kind": "extrapolation", "low_hz": 1000, "high_hz": 2000}],
             "warnings": [{"text": text} for text in warnings], "reference_only": {"band_hz": 250, **reference}}
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        page.route("**/api/material-curve?preview", lambda route: route.fulfill(json=reply))
        page.goto(f"{base}/materials")
        row = material_row(page, "user_table")
        for reload_list in (False, True):
            if reload_list:
                page.evaluate("loadListing()")
            badge = row.get_by_text("⚠ 有提醒", exact=True)
            expect(badge).to_be_visible()
            assert badge.get_attribute("title") == "\n".join(expected_warnings)
            curve = row.locator("svg.curve")
            band = curve.locator("rect.reference-only")
            expect(band).to_be_visible()
            assert float(band.get_attribute("width") or "0") == pytest.approx(77, abs=1)  # 20 Hz–5 kHz 對數軸上的 250 Hz
            line = curve.locator("polyline")
            mask = line.get_attribute("mask")
            assert mask and mask.startswith("url(#") and mask.endswith(")")
            fades = curve.locator(f'{mask[4:-1]} rect[data-kind]')
            assert fades.evaluate_all("rs => rs.map(r => [r.dataset.kind, r.x.baseVal.value, r.width.baseVal.value])") == [
                ["model_fill", pytest.approx(15.5, abs=1), pytest.approx(34.3, abs=1)],
                ["extrapolation", pytest.approx(118.2, abs=1), pytest.approx(20.6, abs=1)]]
            assert fades.evaluate_all("rs => rs.every(r => getComputedStyle(r).fill !== 'rgb(255, 255, 255)')")
            row.get_by_text("細節", exact=True).click()
            expect(row.get_by_role("listitem")).to_have_text(expected_warnings)


@pytest.mark.parametrize(("fields", "show_badge"), [
    pytest.param({"spans": [{"kind": "extrapolation", "low_hz": 12, "high_hz": 19},
                            {"kind": "extrapolation", "low_hz": 5900, "high_hz": 11000}],
                  "warnings": [{"level": "note", "text": "低頻段採外推。"}, {"level": "note", "text": "高頻段採外推。"}]},
                 False, id="offscreen-notes"),
    pytest.param({"spans": [{"kind": "extrapolation", "low_hz": 20, "high_hz": 71}]}, True, id="overlapping-span"),
    pytest.param({"warnings": [{"level": "strong", "text": "材料條件超出限制。"}]}, True, id="strong-warning"),
    pytest.param({"reference_only": {"band_hz": 25, "sentence": "低頻僅供參考。", "why_only": "超出適用範圍。"}},
                 True, id="reference-only"),
])
def test_preview_warning_badge(tmp_path: Path, browser: Browser, fields: dict[str, object], show_badge: bool) -> None:
    _sample_library(tmp_path)
    reply = {"status": "drawn", "frequencies_hz": [100, 500], "absorption": [.2, .5], "spans": [], "warnings": [], **fields}
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        page.route("**/api/material-curve?preview", lambda route: route.fulfill(json=reply))
        page.goto(f"{base}/materials")
        row = material_row(page, "user_panel")
        expect(row.locator("svg.curve")).to_be_visible()
        badge = row.get_by_text("⚠ 有提醒", exact=True)
        if show_badge:
            expect(badge).to_be_visible()
        else:
            expect(badge).to_have_count(0)
            row.get_by_text("細節", exact=True).click()
            expect(row.get_by_text("曲線提醒", exact=True)).to_be_visible()
            expect(row.get_by_role("listitem")).to_have_text(["低頻段採外推。", "高頻段採外推。"])


def test_timed_out_preview_allows_next_row_and_retries_after_reload(tmp_path: Path, browser: Browser) -> None:
    _sample_library(tmp_path)
    calls: list[str] = []

    def handle(route: Route) -> None:
        entry = route.request.post_data_json
        assert isinstance(entry, dict)
        material_id = entry["id"]
        calls.append(material_id)
        if material_id != "user_panel" or calls.count(material_id) > 1:
            route.fulfill(json={"status": "drawn", "frequencies_hz": [100, 500], "absorption": [.2, .5],
                                "spans": [], "warnings": []})

    with _serve(tmp_path) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        page.route("**/api/material-curve?preview", handle)
        with page.expect_request(lambda req: req.url.endswith("?preview") and (req.post_data_json or {}).get("id") == "user_panel"):
            page.goto(f"{base}/materials#param")  # 自編吸音板在最佳化材料那一頁：一進門就畫那一頁
        row = page.locator('[data-id="user_panel"]')
        page.clock.fast_forward(60_001)
        expect(row.locator(".preview")).to_have_text("曲線沒算完（等太久）")
        row.get_by_text("細節", exact=True).click()
        expect(row.locator("dd").filter(has_text="逾時")).to_be_visible()
        expect(page.locator('[data-id="fabric_pet_a_gap100"] svg.curve')).to_be_visible()
        page.evaluate("loadListing()")
        expect(row.locator("svg.curve")).to_be_visible()
        assert calls.count("user_panel") == 2


@pytest.mark.parametrize(("designer", "source", "saved_id", "label", "group"), [
    (False, "user_panel", "demo109_copy", "自編示範吸音板", "示範房"),
    (True, "user_wool_32k", "draft_copy", "自編草稿", "草稿"),
])
def test_saved_copy_reveals_its_tab_group_and_row(tmp_path: Path, browser: Browser, designer: bool, source: str,
                                                   saved_id: str, label: str, group: str) -> None:
    """複製一筆存起來：自編吸音板（表單編輯器）與可調玻璃棉（設計器）都回到最佳化材料那一頁、打開收著它的那一格。"""
    _sample_library(tmp_path)
    kind = "optimizable"
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        material_row(page, source).locator("button.copy").click()
        if designer:
            page.locator("#name").fill(label)
            page.locator("#save").click()
            expect(page.locator("#save-message")).to_contain_text("已存到「最佳化材料」頁")
            page.get_by_role("link", name="← 材料庫").click()
            folded = page.locator(f'#panel-optimizable details[data-name="{group}"]')
            folded.locator("summary").first.click()
            expect(folded.locator(f'[data-id="{source}_copy"]')).to_contain_text(label)
            return
        page.locator("#material-id").fill(saved_id)
        page.locator("#material-label").fill(label)
        page.locator("#tab-fixed").click()
        page.locator("#save").click()
        message = page.locator("#editor-message")
        tab_name = "最佳化材料"
        expect(message).to_have_class("ok")
        expect(message).to_be_in_viewport(ratio=1)
        expect(message).to_have_text(f"已儲存「{label}」：在「{tab_name}」頁「{group}」")
        expect(page.locator(f"#tab-{kind}")).to_have_attribute("aria-selected", "true")
        row = page.get_by_role("tabpanel").locator(f'details[open][data-name="{group}"] [data-id="{saved_id}"]')
        expect(row.get_by_role("button", name="刪除")).to_be_visible()


def test_materials_page_lists_old_product_and_three_construction_backings(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        docs = [_panel(), *(construction(back, id=f"panel_{back}", label=label, product=back == "rigid")
                            for back, label in (("rigid", "剛背布面成品"), ("air", "空氣背布面"), ("zone_wall", "原牆布面")))]
        for doc in docs:
            response = page.request.put(f"{base}/api/materials/{doc['id']}", data=doc)
            assert response.ok, response.text()
        page.goto(f"{base}/materials")
        for tab, ids in (("fixed", ["panel_rigid"]), ("optimizable", ["user_panel", "panel_air", "panel_zone_wall"])):
            page.locator(f"#tab-{tab}").click()
            panel = page.get_by_role("tabpanel")
            for identifier in ids:
                row = panel.locator(f'[data-id="{identifier}"]')
                expect(row).to_be_visible()
                if identifier == "user_panel":
                    continue
                expect(row.locator("svg.cutaway g")).to_have_count(3 if identifier == "panel_rigid" else 2)
                if identifier == "panel_zone_wall":
                    expect(row.get_by_text("背後接原牆", exact=True)).to_be_visible()
                row.locator(".open").click()
                name = page.get_by_label("名稱", exact=True)
                if tab == "fixed":
                    expect(name).to_be_disabled()
                    expect(page.locator("#save")).to_be_hidden()
                else:
                    expect(name).to_be_editable()
                    expect(page.locator("#save")).to_be_visible()
                page.goto(f"{base}/materials")
                page.locator(f"#tab-{tab}").click()
        row.get_by_role("button", name="複製去改").click()
        page.locator("#save").click()
        expect(page.locator("#save-message")).to_contain_text("已存到「最佳化材料」頁")
        page.goto(f"{base}/materials#param")
        copy = panel.locator('[data-id="panel_zone_wall_copy"]')
        expect(copy).to_be_visible()
        stored = page.request.get(f"{base}/api/materials").json()["materials"]
        entries = {item["entry"]["id"]: item["entry"] for item in stored}
        assert entries["panel_zone_wall_copy"] == {**entries["panel_zone_wall"], "id": "panel_zone_wall_copy", "label": "原牆布面（複本）",
            "source": "照「原牆布面」改的", "provenance": "model", "links": [],
            "notes": ["原來源：文獻，出處：考卷自編，網址：https://example.org/test", "自編條件"]}
        page.once("dialog", lambda dialog: dialog.accept())
        copy.get_by_role("button", name="刪除").click()
        expect(copy).to_have_count(0)
        assert watched.page_errors == []


def test_an_adjustable_wool_named_like_a_floor_still_goes_to_the_optimizable_page(tmp_path: Path, browser: Browser) -> None:
    """審查（#1425 第 13 條）：可調的棉代號裡有 floor（貼法照代號猜成地板類）也是交給程式調的，在「最佳化材料」頁。"""
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        wool = {**SAMPLE_USER_ENTRIES[0], "id": "floor_wool_under_desk", "label": "書桌下的可調棉（自編）"}
        assert page.request.put(f"{base}/api/materials/{wool['id']}", data=wool).ok
        page.goto(f"{base}/materials")
        row = material_row(page, "floor_wool_under_desk")
        expect(row).to_be_visible()
        assert row.evaluate("node => node.closest('[role=tabpanel]').id") == "panel-optimizable"
        assert watched.page_errors == []


def test_1257_f_return_from_designer_opens_the_saved_draft_group(tmp_path: Path, browser: Browser) -> None:
    """#1257-f：從清單「複製去改」進設計器，存成名字有「草稿」的一筆，按「← 材料庫」回來：最佳化材料那一頁、收著它的
    「草稿」那一組要已經打開、那一列看得到；考卷不自己去點那一組。"""
    _sample_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        material_row(page, "user_wool_32k").locator("button.copy").click()
        page.locator("#name").fill("棉層草稿")
        page.locator("#save").click()
        expect(page.locator("#save-message")).to_contain_text("已存到「最佳化材料」頁")
        page.get_by_role("link", name="← 材料庫").click()
        expect(page.locator("#tab-optimizable")).to_have_attribute("aria-selected", "true")
        folded = page.get_by_role("tabpanel").locator('details[data-name="草稿"]')
        expect(folded).to_have_js_property("open", True)
        expect(folded.locator('[data-id="user_wool_32k_copy"]').get_by_role("link", name="棉層草稿")).to_be_visible()
        assert watched.page_errors == []


def test_1247_g_original_wall_preview_names_its_calculation_backing(tmp_path: Path, browser: Browser) -> None:
    """#1247-g：背後接原牆的構造，清單小曲線是當硬牆算的；曲線旁要照伺服器回的那一句寫出計算條件（跟分區頁同一句），
    清單重讀、預覽走快取那一次也一樣。"""
    entry = construction("zone_wall", id="panel_zone_wall", label="原牆布面")
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/panel_zone_wall", data=entry).ok
        arrangement = page.request.post(f"{base}/api/material-curve", data=entry).json()["arrangement"]
        assert arrangement
        page.goto(f"{base}/materials#param")
        row = page.get_by_role("tabpanel").locator('[data-id="panel_zone_wall"]')
        for refresh in (False, True):
            if refresh:
                page.evaluate("loadListing()")
            expect(row.locator("svg.curve")).to_be_visible()
            expect(row.locator(".preview").get_by_text(arrangement, exact=True)).to_be_visible()
        assert watched.page_errors == []


def test_l5_the_preview_note_looks_like_the_other_small_notes_on_the_row(tmp_path: Path, browser: Browser) -> None:
    """#1468 材料線審查 L5：小曲線底下那一句計算條件（.preview-note）要有自己的樣式：自成一行、字色與字級跟同一列名稱旁的說明小字
    （「我的」）一樣（修前沒有規則，跟著小曲線那一格縮成約 10 px、字色也不一樣）。"""
    entry = construction("zone_wall", id="panel_zone_wall", label="原牆布面")
    look = "n => { const s = getComputedStyle(n); return [s.color, s.fontSize]; }"
    with shared_real_server(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/panel_zone_wall", data=entry).ok
        # 先照 1247-g 那一題算一次曲線（伺服器第一次算要編譯），清單上的小曲線才在等候時間內畫得出來。
        assert page.request.post(f"{base}/api/material-curve", data=entry).json()["arrangement"]
        page.goto(f"{base}/materials#param")
        row = page.get_by_role("tabpanel").locator('[data-id="panel_zone_wall"]')
        note = row.locator(".preview-note")
        expect(note).to_be_visible()
        assert note.evaluate("n => getComputedStyle(n).display") == "block"
        assert note.evaluate(look) == row.locator(".material-name small").first.evaluate(look)
        assert watched.page_errors == []


def test_a_cavity_the_search_does_not_tune_is_not_listed_as_a_range(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第二步「材料庫與設計器」高 7（Astra）：內建 24K、96K 的空腔標成能調、初值是空的，樣板沒有空氣層，
    搜尋不調它；修前清單與設計器的上下限表照樣寫「空腔 0–250」。48K 有空腔初值，照列範圍。"""
    with _serve(tmp_path) as base, _open(browser, f"{base}/materials") as watched:
        page = watched.page
        page.locator("#tab-optimizable").click()
        for wool in ("glass_wool_24k", "glass_wool_96k"):
            expect(material_row(page, wool).locator(".range")).to_contain_text("直接貼牆，這一場不調空腔")
            expect(material_row(page, wool).locator(".range")).not_to_contain_text("空腔 0")
        expect(material_row(page, "glass_wool_48k").locator(".range")).to_contain_text("空腔 0–250")
        page.goto(f"{base}/materials/designer?id=glass_wool_24k")
        limits = page.locator("#limits")
        expect(limits).to_contain_text("直接貼牆，這一場不調")
        expect(limits).not_to_contain_text("0–250")
        assert watched.page_errors == []


# 一列上面最近的那個分組標題（標題第一個子節點是組名，後面的 small 是筆數）。
_HEADING = ("node => { let at = node.previousElementSibling; while (at && !at.matches('.catalog-heading')) at = at.previousElementSibling; "
            "return at ? at.firstChild.textContent : null; }")


def test_a28_a_total_that_skips_a_layer_says_so(tmp_path: Path, browser: Browser) -> None:
    """g2 A28：50 mm 棉加一片沒填板厚的薄板，「總厚」修前寫「50 mm」、沒講薄板沒算進去；要跟設計器一樣標明未計的層。"""
    board = {"kind": "fixed", "id": "wool_board", "label": "棉加薄板（自編）", "provenance": "model", "source": "考卷自編",
             "material": {"kind": "assembly", "backing": "rigid", "layers": [
                 {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"},
                 {"kind": "board", "surface_mass_kg_m2": 8.0, "resistance_pa_s_m": 0.0}]}}
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/wool_board", data=board, headers={"If-None-Match": "*"}).ok
        page.goto(f"{base}/materials")
        row = material_row(page, "wool_board")
        row.get_by_text("細節", exact=True).click()
        expect(row.locator('xpath=.//dt[normalize-space()="總厚"]/following-sibling::dd[1]')).to_have_text("50 mm（未計無厚度資料的層）")
        assert watched.page_errors == []


def test_a29_ranges_keep_fractions_and_list_tunable_variables(tmp_path: Path, browser: Browser) -> None:
    """g2 A29：產品厚度 12.5 與 13 mm 修前都寫成 13；可調 VPR 修前一律寫「上下限未定」，要照它登記的變數寫（板的面密度照原單位）。"""
    porous = {"kind": "porous", "thickness_m": 0.0125, "flow_resistivity_pa_s_m2": 11000.0, "material_class": "fibrous"}
    thin = _wool() | {"id": "thin_wool", "label": "薄棉兩規格（自編）", "porous": porous,
                      "porous_thickness": {"adjustable": True, "range_m": [0.0125, 0.013], "choices_m": [0.0125, 0.013], "initial_m": 0.0125},
                      "cavity": None, "max_total_depth_m": None, "suggested_total_depth_m": None}
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for doc in (thin, _vpr()):
            assert page.request.put(f"{base}/api/materials/{doc['id']}", data=doc, headers={"If-None-Match": "*"}).ok
        page.goto(f"{base}/materials")
        expect(material_row(page, "thin_wool").locator(".range")).to_have_text("棉 12.5／13")
        vpr = material_row(page, "steel_vpr").locator(".range")
        expect(vpr).not_to_have_text("上下限未定")
        expect(vpr).to_contain_text("60／80／100")
        expect(vpr).to_contain_text("7.85–23.55 kg/m²")
        assert watched.page_errors == []


def test_a36_groups_follow_layer_kinds_and_where_it_may_go(tmp_path: Path, browser: Browser) -> None:
    """g2 A36：自己做的單層棉修前歸「共振（開孔板、開縫板）」，要在「多孔（棉、布）」；只准用在天花、名字叫 P1 的成品修前歸「牆」，
    要在「天花」。"""
    wool = construction(id="wool_single", label="自製單層棉", layers=[
        {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 12000.0, "material_class": "fibrous"}])
    ceiling = construction(id="p1_ceiling", label="P1", placement="ceiling_build", product=True)
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for doc in (wool, ceiling):
            assert page.request.put(f"{base}/api/materials/{doc['id']}", data=doc, headers={"If-None-Match": "*"}).ok
        page.goto(f"{base}/materials")
        assert material_row(page, "wool_single").evaluate(_HEADING) == "多孔（棉、布）"
        assert material_row(page, "p1_ceiling").evaluate(_HEADING) == "天花"
        assert watched.page_errors == []


def test_l9_a_tunable_vpr_range_uses_the_plate_and_backing_words(tmp_path: Path, browser: Browser) -> None:
    """Fable 審 L9：可調 VPR 那一列的可調範圍要跟分區頁、搜尋同一套字（鋼板的「板重」、「背襯厚」）；
    修前照層種類的通用名寫成「薄板層面密度」「多孔層厚」。"""
    vpr = _vpr()
    with _serve(tmp_path) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/{vpr['id']}", data=vpr, headers={"If-None-Match": "*"}).ok
        page.goto(f"{base}/materials")
        limits = material_row(page, str(vpr["id"])).locator(".range")
        expect(limits).to_contain_text("鋼板板重 7.85–23.55 kg/m²")
        expect(limits).to_contain_text("背襯厚 60／80／100")
        expect(limits).not_to_contain_text("薄板層")
        expect(limits).not_to_contain_text("多孔層")
        assert watched.page_errors == []
