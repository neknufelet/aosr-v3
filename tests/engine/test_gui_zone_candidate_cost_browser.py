"""真瀏覽器驗證分區的起始候選清單，以及整塊候選在逐區表、小框與清單卡顯示的代價。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Locator, Page, Route, expect

from tests.engine._zone_material_steps import open_groups
from tests.engine._zone_material_steps import row_options
from tests.engine._zone_panel_steps import choose_mode, open_panel
from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_elevation_browser import _open_scheme
from tests.engine.test_gui_zone_material_pick_browser import PLAIN_PRODUCT, _TEXT_STYLES, _design, _pick_search
from tests.engine.test_gui_zone_overview_browser import SAMPLE, WOOLS
from tests.engine.test_gui_zone_overview_tasks_browser import (
    _apply, _click_zone, _open_overview, _prepare, _save, _stored)
from tests.engine._input_step import in_step


def _prepare_candidates(tmp_path: Path) -> None:
    _prepare(tmp_path)
    path = tmp_path / "materials.json"
    library = json.loads(path.read_bytes())
    tunable = next(entry for entry in library["materials"] if entry["kind"] == "optimizable")
    panel = construction("rigid", id="sample_rigid", label="自編剛背構造")
    product = {"id": "sample_product", "kind": "fixed", "label": "自編吸音成品", "provenance": "model",
               "source": "考卷自編", "material": {"kind": "assembly", "backing": "rigid", "layers": panel["layers"]}}
    library["materials"].extend([tunable | {"id": "sample_tunable", "label": "自編可調岩棉"}, panel, product])
    path.write_text(json.dumps(library), encoding="utf-8")


def _open_candidate_table(page: Page) -> Locator:
    """輸入頁上那一區：以前是舊做法表那一格（#zone-material-yL-z3），#1265 單元 3 之二第二趟表拆了，
    改看第 2 段右欄那一區那一列（同一區在輸入頁上的新家）。"""
    in_step(page, "#elevation-wall-yL").click()
    return in_step(page, "#wall-zone-yL-z3")


def test_new_search_zone_saves_explicit_builtin_candidates(tmp_path: Path, browser: Browser) -> None:
    """補既有行為：自編可調材料、剛背構造、固定成品都能用，首次改最佳化材料仍只存內建玻璃棉和不貼。"""
    _prepare_candidates(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        in_step(page, "#elevation-wall-yL").click()
        choose_mode(page, "yL", "z3", "search")
        open_panel(page, "yL", "z3")
        for choice in ("sample_tunable", "sample_rigid", "sample_product"):
            page.locator("#zone-panel-picker-search").fill(choice)
            box = page.locator(f"#zone-panel-pick-{choice}")
            expect(box).to_be_visible()
            expect(box).to_be_enabled()
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-page-close").click()
        _save(page, design=True)
    zones, _ = _stored(tmp_path)
    assert zones["yL"]["z3"] == {"mode": "search", "allowed": WOOLS}


# #1914：文字和樣式要讀同一版。Playwright 的 locator.evaluate 先找元素、再另一趟執行，中間面板可能因
# material-preferences 重畫、整個表單被換掉；這時拿到的舊表單已離開頁面，所有字都被當成看不見。
# 所以文字和樣式在同一次頁面內執行裡一起讀，舊表單已離開就改讀現在同 id 的那一版（同一塊面板重畫後的樣子）。
_COST_NOTE_AND_STYLES = f"""root => {{
    const live = root.isConnected ? root : document.getElementById(root.id);
    const note = live?.querySelector('.zone-candidate-cost');
    return {{words: note ? note.innerText : null, rows: live ? ({_TEXT_STYLES})(live) : []}};
}}"""


def _expect_candidate_cost(surface: Locator, present: bool) -> None:
    expect(surface).to_be_visible()
    # 面板先畫暫定列、伺服器判決回來再畫一次：等畫的是判決後那一版再讀（慢的機器上兩版之間會被讀到一半）。
    form = surface.page.locator("#zone-panel-form")
    if form.count():
        expect(form).to_have_attribute("data-candidates", "checked")
    note = surface.locator(".zone-candidate-cost")
    if not present:
        expect(note).to_have_count(0)
        return
    expect(surface.get_by_text("這次搜尋需要重新訓練", exact=True)).to_have_count(0)
    expect(surface.get_by_text("固定款會多花訓練時間", exact=True)).to_be_visible()
    details = surface.locator("#zone-panel-candidate-info")
    if details.get_attribute("open") is None:
        expect(note).to_be_hidden()
        details.locator("summary").click()
    expect(note).to_be_visible()
    seen = cast(dict[str, object], surface.evaluate(_COST_NOTE_AND_STYLES))
    assert seen["words"] is not None, seen
    words = cast(str, seen["words"])
    for phrase in ("整塊貼上去的材料", "每筆都要放進訓練", "再多核對一次", "清單、深度上限、裝法或方案有改",
                   "就要重建替身", "第三階段搜尋頁", "「預覽轉好的參數」", "是否需要重建及原因"):
        assert phrase in words
    assert not any(char.isdecimal() for char in words)
    rows = cast(list[dict[str, object]], seen["rows"])
    style = next(row for row in rows if row["words"] == words)
    assert cast(float, style["size"]) >= 12 and cast(float, style["contrast"]) >= 4.5, style


def test_whole_candidate_cost_follows_the_choice_only_in_the_panel(tmp_path: Path, browser: Browser) -> None:
    _prepare_candidates(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        for choice, checked in (("sample_product", True), ("sample_product", False), ("sample_rigid", True)):
            _click_zone(page, "yL/z3")
            _pick_search(page)
            if checked:
                page.locator("#zone-panel-picker-search").fill(choice)
                page.locator(f"#zone-panel-pick-{choice}").click()
            else:
                row_options(page, choice)
                page.locator(f"#zone-panel-remove-{choice}").click()
            form = page.locator("#zone-panel-form")
            _expect_candidate_cost(form, checked)
            if checked and choice == "sample_product":
                product = form.locator("#zone-panel-row-sample_product")
                expect(product).to_have_attribute("data-state", "all")
            _apply(page)
            card = page.locator("#zone-group")
            _expect_candidate_cost(card, False)
            if checked and choice == "sample_product":
                expect(card.locator("[data-choice=sample_product]")).to_be_visible()
            card.get_by_role("button", name="選這幾區").click()
            _expect_candidate_cost(form, checked)
            _expect_candidate_cost(card, False)
            page.locator("#zone-panel-cancel").click()
            page.locator("#zone-page-close").click()
            _expect_candidate_cost(_open_candidate_table(page), False)
            in_step(page, "#zone-page-open").click()
            open_groups(page)
        assert watched.page_errors == [] and watched.console_errors == []


def test_only_tunable_candidates_and_none_show_no_cost_in_all_three_views(tmp_path: Path, browser: Browser) -> None:
    _prepare_candidates(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        _click_zone(page, "yL/z3")
        _pick_search(page)
        page.locator("#zone-panel-picker-search").fill("sample_tunable")
        page.locator("#zone-panel-pick-sample_tunable").click()
        expect(page.locator("#zone-panel-none-row")).to_have_attribute("data-state", "all")
        _expect_candidate_cost(page.locator("#zone-panel-form"), False)
        _apply(page)
        card = page.locator("#zone-group")
        _expect_candidate_cost(card, False)
        page.locator("#zone-group-select").click()
        _expect_candidate_cost(page.locator("#zone-panel-form"), False)
        _expect_candidate_cost(card, False)
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-page-close").click()
        _expect_candidate_cost(_open_candidate_table(page), False)
        assert watched.page_errors == [] and watched.console_errors == []


def test_panel_shows_cost_when_only_one_selected_zone_has_a_fixed_product(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path, _design({"yL": {
        "z1": {"mode": "search", "allowed": ["none"]},
        "z2": {"mode": "search", "allowed": ["none", PLAIN_PRODUCT]},
    }}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        _click_zone(page, "yL/z2")
        form = page.locator("#zone-panel-form")
        product = form.locator(f"#zone-panel-row-{PLAIN_PRODUCT}")
        expect(product).to_have_attribute("data-state", "some")
        _expect_candidate_cost(form, True)
        form.locator(f"#zone-panel-pick-{PLAIN_PRODUCT}").click()
        expect(product).to_have_attribute("data-state", "all")
        form.locator(f"#zone-panel-pick-{PLAIN_PRODUCT}").click()
        _expect_candidate_cost(form, False)


def _read_after_preferences_redraw(
    page: Page, held: list[Route], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """把最近使用的回應排在 Playwright 取得元素之後、執行讀取之前。"""
    def evaluate(locator: Locator, expression: str) -> object:
        target = locator.element_handle()
        try:
            old_form = page.locator("#zone-panel-form").element_handle()
            try:
                assert held, "最近使用的寫入應仍扣在路上"
                _release(held)
                held.clear()
                page.wait_for_function("(form) => !form.isConnected", arg=old_form).dispose()
                return target.evaluate(expression)
            finally:
                old_form.dispose()
        finally:
            target.dispose()

    monkeypatch.setattr(Locator, "evaluate", evaluate)


def test_candidate_cost_check_survives_material_preferences_redraw_mid_read(
    tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1914：套用後背景寫「最近使用」晚回，回來時派發 material-preferences 重畫面板、換掉 #zone-panel-form。
    重畫剛好落在 locator.evaluate 找到元素之後、執行之前（雲端慢機器上碰巧發生的那個縫，這裡用扣住回應固定排出來），
    讀樣式不應因拿到已離開頁面的舊表單而拋 StopIteration。"""
    _prepare_candidates(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        open_groups(page)
        _click_zone(page, "yL/z3")
        _pick_search(page)
        page.locator("#zone-panel-picker-search").fill("sample_product")
        page.locator("#zone-panel-pick-sample_product").click()
        form = page.locator("#zone-panel-form")
        _expect_candidate_cost(form, True)
        held: list[Route] = []

        def hold_post(route: Route) -> None:
            if route.request.method == "POST":
                held.append(route)
            else:
                route.continue_()

        endpoint = "**/api/material-preferences"
        page.route(endpoint, hold_post)
        try:
            with page.expect_request(lambda req: req.url.endswith("/api/material-preferences") and req.method == "POST"):
                _apply(page)
            page.locator("#zone-group").get_by_role("button", name="選這幾區").click()
            with monkeypatch.context() as during_read:
                _read_after_preferences_redraw(page, held, during_read)
                _expect_candidate_cost(form, True)
            assert not held
        finally:
            _release(held)
            page.unroute(endpoint, hold_post)
        assert watched.page_errors == [] and watched.console_errors == []
