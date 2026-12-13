"""就地切區。房間、材料與擺位使用考卷自編的假方案。"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_cut_link_browser import _cut_front_inside_auto2, _said
from tests.engine.test_gui_zone_elevation_browser import _cut_by, _drag, _ready_pixel, _write
from aosr.gui.zone_edit import CutBox
from tests.engine.test_gui_zone_mirror_draw_browser import END, FIRST, H, SECOND, START, W, _drawn, _matches_mirror, _room
from tests.engine.test_gui_zone_overview_tasks_browser import _SELECTED, _click_zone, _open_overview, _prepare, _settled
from tests.engine._input_step import in_step, show_step
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
from tests.engine.test_gui_zone_overview_browser import WOOLS


def _enter(page: Page) -> None:
    url = page.url
    page.locator("#zone-cut-yL").click()
    assert page.url == url
    expect(page.locator("#zone-page")).to_be_visible()
    expect(page.locator("#zone-map")).to_be_hidden()
    expect(page.locator("#zone-page #elevation-svg")).to_have_attribute("data-wall", "yL")


def test_finished_cut_exposes_all_new_zones_for_setting(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _settled(page)
        front = page.locator("#zone-map [data-wall=yL][data-zone]")
        expect(front).to_have_count(1)
        _enter(page)
        _drag(page, W, H, START, END)
        _settled(page)
        # 完成那一下就要看見伺服器補滿後的整面，不靠下一次判決或另開分區頁。
        keys = in_step(page, "#elevation .zone").evaluate_all("zones => zones.map(z => z.dataset.zoneId).sort()")
        assert "z1" in keys and "auto1" in keys
        page.locator("#zone-tab-flat").click()
        assert front.evaluate_all("zones => zones.map(z => z.dataset.zone).sort()") == keys
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-search").check()
        page.locator("#zone-panel-apply").click()
        _settled(page)
        expect(page.locator("#zone-map [data-wall=yL][data-zone=z1]")).to_have_attribute("data-shown", "search")


@pytest.mark.parametrize("on", [True, False])
def test_mirror_switch_controls_the_other_box(tmp_path: Path, browser: Browser, on: bool) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        toggle = in_step(page, "#elevation-symmetry-on" if on else "#elevation-symmetry-off")
        toggle.click()
        expect(toggle).to_have_attribute("aria-pressed", "true")
        _drag(page, W, H, START, END)
        boxes = _drawn(page)
        assert set(boxes) == ({"z1", "z2"} if on else {"z1"})
        if on:
            _matches_mirror(page, "yL", boxes["z1"], boxes["z2"])
        page.locator("#zone-tab-flat").click()
        expect(page.locator("#zone-map [data-wall=yL][data-zone=z2]")).to_have_count(int(on))


def test_move_resize_and_clear_use_the_same_editor(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        panel = in_step(page, "#elevation-panel").element_handle()
        in_step(page, "#zone-page-open").click()
        _enter(page)
        assert panel is not None and panel.evaluate("p => !!p.closest('#zone-page')")
        _drag(page, W, H, (0.9, 0.75), (1.1, 0.75))
        moved = _drawn(page)
        assert moved["z1"]["u_m"] == pytest.approx([0.75, 1.55])
        _drag(page, W, H, (1.55, 1.8), (1.8, 2.0))
        resized = _drawn(page)
        assert resized["z1"]["u_m"] == pytest.approx([0.75, 1.8])
        assert resized["z1"]["v_m"] == pytest.approx([0, 2])
        _matches_mirror(page, "yL", resized["z1"], resized["z2"])
        _cut_by(page, "#elevation-clear")
        assert not _drawn(page)
        page.locator("#zone-tab-flat").click()
        expect(page.locator("#zone-map [data-wall=yL][data-zone=whole_wall]")).to_be_visible()
        page.locator("#zone-page-close").click()
        assert panel.evaluate("p => !!p.closest('#wall-section')")
        expect(in_step(page, "#elevation-frame")).to_be_visible()


def test_escape_during_drag_discards_it_and_returns(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        pixel = _ready_pixel(page, W, H)
        requests: list[str] = []
        page.on("request", lambda request: requests.append(request.url))
        page.mouse.move(*pixel(START))
        page.mouse.down()
        page.mouse.move(*pixel(END), steps=6)
        assert page.evaluate("elevationDrawing()")
        page.keyboard.press("Escape")
        page.mouse.up()
        expect(page.locator("#zone-map")).to_be_visible()
        _settled(page)
        assert not any(url.endswith("/api/zone-cut") for url in requests)
        assert not _drawn(page)
        _enter(page)
        page.keyboard.press("Escape")
        expect(page.locator("#zone-cut-yL")).to_be_focused()


def test_selection_is_reconciled_only_when_finished(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        _click_zone(page, "yL/auto2")
        _click_zone(page, "yL/z1")
        panel = page.locator("#zone-panel")
        page.locator("#zone-panel-mode-search").check()
        _enter(page)
        _cut_front_inside_auto2(page)
        _settled(page)
        expect(panel).to_be_visible()
        expect(panel).to_have_attribute("data-zones", "yL/auto2 yL/z1")
        assert _said(page) == ""
        page.keyboard.press("Escape")
        assert page.evaluate(_SELECTED) == ["yL/z1"]
        expect(page.locator("#zone-panel-mode-search")).to_be_checked()
        assert _said(page) == "剛才選的區有 1 區那一面重切過，已經不是原來那一塊，不再算選著，要的話重新選"


def test_all_faces_fit_and_done_can_be_hit(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        page.set_viewport_size({"width": 1440, "height": 900})
        in_step(page, "#zone-page-open").click()
        for face in ("yL", "y0", "x0", "xL", "floor", "ceiling"):
            page.locator(f"#zone-cut-{face}").click()
            svg = page.locator("#zone-page #elevation-svg")
            expect(svg).to_have_attribute("data-wall", face)
            expect(svg).to_be_in_viewport(ratio=1)
            done = page.locator("#zone-tab-cut")
            assert done.evaluate("""button => { const r = button.getBoundingClientRect();
                return button === document.elementFromPoint(r.x + r.width/2, r.y + r.height/2); }""")
            done.click()
            expect(done).to_be_focused()
            expect(page.locator(f"#zone-tab-{face}")).to_have_attribute("aria-pressed", "true")
            page.locator("#zone-tab-flat").click()
            expect(page.locator(f"#zone-cut-{face}")).to_be_visible()


def test_cut_toolbar_controls_the_scheme_symmetry(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        title = in_step(page, "#elevation-symmetry-title").inner_text()
        in_step(page, "#elevation-symmetry-off").click()
        page.locator("#zone-tab-cut").click()
        expect(page.locator("#zone-symmetry-off")).to_have_attribute("aria-pressed", "true")
        assert title == "兩邊一起畫"
        assert page.locator("#zone-symmetry-title").inner_text() == "左右對稱"


def test_one_done_click_applies_the_typed_width(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        pixel = _ready_pixel(page, W, H)
        page.mouse.click(*pixel((0.9, 0.9)))
        in_step(page, "#elevation-width").fill("0.6")
        with page.expect_response("**/api/zone-cut") as cut:
            page.locator("#zone-tab-cut").click()
        assert cut.value.ok
        expect(page.locator("#zone-tab-cut")).to_be_focused()
        expect(page.locator("#zone-face-map [data-wall=yL][data-zone=z1]")).to_be_visible()
        assert _drawn(page)["z1"]["u_m"] == pytest.approx([0.55, 1.15])


@pytest.mark.parametrize(("finish", "accepted"), [("Escape", True), ("click", True), ("Escape", False), (None, True)])
def test_finish_during_a_pending_cut(tmp_path: Path, browser: Browser, finish: str | None, accepted: bool) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        done = page.locator("#zone-tab-cut")
        held: list[Route] = []
        page.route("**/api/zone-cut", lambda route: held.append(route))
        pixel = _ready_pixel(page, W, H)
        page.mouse.move(*pixel(START))
        page.mouse.down()
        page.mouse.move(*pixel(END), steps=6)
        with page.expect_request("**/api/zone-cut"):
            page.mouse.up()
        if finish == "Escape":
            page.keyboard.press("Escape")
        elif finish == "click":
            done.click()
        expect(page.locator("#zone-map")).to_be_hidden()
        if accepted:
            held[0].continue_()
        else:
            held[0].fulfill(status=422, json={"error": "這一塊超出牆面"})
        _settled(page)
        if accepted and finish == "click":
            expect(page.locator("#zone-face-map")).to_have_attribute("aria-label", "前牆正視")
            expect(done).to_be_focused()
        elif accepted and finish:
            expect(page.locator("#zone-map")).to_be_visible()
            expect(page.locator("#zone-cut-yL")).to_be_focused()
        else:
            expect(done).to_be_focused()
            if not accepted:
                expect(in_step(page, "#elevation-note")).to_have_text("沒有切：這一塊超出牆面")
                expect(in_step(page, "#elevation-banner")).to_have_text("沒有切：這一塊超出牆面")
                expect(in_step(page, "#elevation-banner")).to_be_visible()
                assert not _drawn(page)


def test_cut_locks_prior_settings_and_footer_but_keeps_navigation(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        expect(page.locator(".zv-side #elevation-symmetry")).to_be_visible()
        expect(page.locator(".zv-side #elevation-clear")).to_be_visible()
        for selector in (".zv-prior", ".zv-foot"):
            region = page.locator(f"#zone-page {selector}")
            assert region.evaluate("e => e.inert")
            assert 0 < region.evaluate("e => Number(getComputedStyle(e).opacity)") < 1
            expect(region).to_have_attribute("aria-disabled", "true")
        page.locator("#zone-tab-cut").click()
        for selector in (".zv-side", ".zv-foot"):
            region = page.locator(f"#zone-page {selector}")
            assert region.evaluate("e => !e.inert && getComputedStyle(e).opacity === '1'")
            expect(region).not_to_have_attribute("aria-disabled", "true")


def test_mirror_drag_shows_one_preview_sentence_in_overview(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        words = "放開後，另一邊跟著出現"

        def preview() -> None:
            expect(in_step(page, "#elevation-banner")).to_have_text(words)
            expect(in_step(page, "#elevation-banner")).to_be_visible()
            expect(page.get_by_text(words, exact=True).locator("visible=true")).to_have_count(1)

        _drag(page, W, H, START, END, during=preview)
        page.locator("#zone-tab-cut").click()
        page.locator("#zone-page-close").click()
        _cut_by(page, "#elevation-clear")

        def input_preview() -> None:
            expect(in_step(page, "#elevation-banner")).to_have_text(words)
            expect(page.get_by_text(words, exact=True).locator("visible=true")).to_have_count(2)

        _drag(page, W, H, START, END, during=input_preview)


@pytest.mark.parametrize(("field", "value", "overview"), [
    ("left", "-", True), ("bottom", "", True), ("left", "", False), ("bottom", "-", False)])
def test_invalid_offset_is_marked_without_sending_a_cut(tmp_path: Path, browser: Browser, field: str, value: str, overview: bool) -> None:
    raised = CutBox(id="z1", u_m=(0.5, 1.5), v_m=(0.5, 1.5))
    with _room(tmp_path, browser, (raised,)) as page:
        if overview:
            in_step(page, "#zone-page-open").click()
            _enter(page)
        page.mouse.click(*_ready_pixel(page, W, H)((0.9, 0.9)))
        original = _drawn(page)
        sent = []
        page.on("request", lambda r: sent.append(r.url) if r.url.endswith("/api/zone-cut") else None)
        box = in_step(page, "#elevation-" + field)
        box.fill("")
        if value:
            box.press(value)
        if overview:
            page.locator("#zone-tab-cut").click()
        else:
            box.press("Tab")
        expect(box).to_have_attribute("aria-invalid", "true")
        expect(box).to_be_visible()
        if overview:
            page.locator("#zone-tab-cut").click()
            expect(page.locator("#zone-map")).to_be_hidden()
        assert sent == [] and _drawn(page) == original


@pytest.mark.parametrize(("step", "target"), [("01", "#plan-frame"), ("04", "#results-drawer")])
def test_top_step_closes_cut_with_invalid_width(tmp_path: Path, browser: Browser, step: str, target: str) -> None:
    """寬度不合法會擋住切區鈕，但頂列換步驟仍要關掉 03、露出目的頁。"""
    raised = CutBox(id="z1", u_m=(0.5, 1.5), v_m=(0.5, 1.5))
    with _room(tmp_path, browser, (raised,)) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        page.mouse.click(*_ready_pixel(page, W, H)((0.9, 0.9)))
        width = page.locator("#elevation-width")
        width.fill("")
        width.press("-")
        page.locator("#zone-tab-cut").click()
        expect(width).to_have_attribute("aria-invalid", "true")
        expect(width).to_be_visible()

        show_step(page, step)
        expect(page.locator("#zone-page")).to_be_hidden()
        expect(page.locator(target)).to_be_visible()


@pytest.mark.parametrize("gesture", ["mouse", "Escape", "one_wall"])
def test_held_finish_keeps_cut_warning_until_a_fresh_press(tmp_path: Path, browser: Browser, gesture: str) -> None:
    with _room(tmp_path, browser) as page:
        wall = "x0" if gesture == "one_wall" else "yL"
        in_step(page, "#zone-page-open").click()
        page.locator("#zone-cut-" + wall).click()
        done = page.locator("#zone-tab-cut")
        held: list[Route] = []
        page.route("**/api/zone-cut", lambda r: held.append(r))
        pixel = _ready_pixel(page, 5.5 if wall == "x0" else W, H)
        page.mouse.move(*pixel(START))
        page.mouse.down()
        page.mouse.move(*pixel(END), steps=6)
        with page.expect_request("**/api/zone-cut"):
            page.mouse.up()
        if gesture == "one_wall":
            done.click()
            with page.expect_response("**/api/zone-cut") as cut:
                held[0].continue_()
            reason = cut.value.json()["reason"]
            assert reason == "左牆切成 4 區，右牆仍是整面"
        else:
            reason = "沒有切：自編越界"
            if gesture == "mouse":
                done.hover()
                page.mouse.down()
            else:
                page.keyboard.down("Escape")
            held[0].fulfill(status=422, json={"error": "自編越界"})
        _settled(page)
        if gesture == "mouse":
            page.mouse.up()
        elif gesture == "Escape":
            page.keyboard.down("Escape")
            page.keyboard.up("Escape")
        if gesture == "one_wall":
            expect(in_step(page, "#elevation-note")).to_be_empty()
        else:
            expect(in_step(page, "#elevation-note")).to_contain_text("自編越界")
        expect(in_step(page, "#elevation-banner")).to_be_visible()
        expect(in_step(page, "#elevation-banner")).to_have_text(reason)
        if gesture == "one_wall":
            assert _drawn(page, "x0") and not _drawn(page, "xL")
        done.click()
        expect(page.locator("#zone-face-map")).to_be_visible()
        expect(done).to_have_attribute("aria-pressed", "false")


OTHER = "zone-naming-other"


def test_opening_another_room_while_cutting_ends_the_cut_and_draws_the_new_room(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 agy N3：A 打開「這間房貼什麼」，按前牆「切區 ▸」進切區；不收起切區，直接從頂列打開 B
    （考卷直接叫頂列打開別間用的同一支 openScheme）。切區要收掉、03 照 B 重畫（B 的前牆 z1 是最佳化材料，A 的不是），
    B 打開之後沒改過、不准被標成沒存（修前切區卡著不收，03 外框與右欄、底列全是 A，收起切區還把 B 標成沒存）。
    B 是同一間假房間換個名字，做法檔考卷自己寫。"""
    _prepare(tmp_path)
    other = deepcopy(ZONE_NAMING_SCHEME)
    other["scheme_id"] = OTHER
    _write(tmp_path, other)
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{OTHER}.json").write_text(json.dumps({
        "schema_version": "aosr.zone_design.v1", "scheme_id": OTHER,
        "zones": {"yL": {"z1": {"mode": "search", "allowed": WOOLS}}}}), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        expect(page.locator("#zone-map [data-wall=yL][data-zone=z1]")).not_to_have_attribute("data-shown", "search")
        _enter(page)
        page.evaluate(f"() => {{ void openScheme('{OTHER}'); }}")
        page.wait_for_function("name => openedId === name && !inputBusy && !document.querySelector('main').inert", arg=OTHER)
        expect(page.locator("#zone-tab-cut")).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#zone-page #elevation-panel")).to_have_count(0)
        expect(page.locator("#zone-map")).to_be_visible()
        expect(page.locator("#zone-map [data-wall=yL][data-zone=z1]")).to_have_attribute("data-shown", "search")
        _settled(page)
        locked = page.evaluate("[...document.querySelectorAll('#zone-page .zv-side, #zone-page .zv-foot')].some(part => part.inert)")
        assert locked is False, "換了方案，03 的右欄或底列還鎖著（切區那時鎖的）"
        assert page.evaluate("formHasEdits()") is False, "B 打開之後沒改過，被標成沒存"
        assert watched.page_errors == []
