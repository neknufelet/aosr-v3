"""就地切區。房間、材料與擺位使用考卷自編的假方案。拖完先問貼什麼、切完接到貼法那些在 ``test_gui_zone_cut_flow_browser.py``（#2112）。"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_cut_link_browser import AUTO2, _box, _cut_done, _cut_here, _said
from tests.engine.test_gui_zone_elevation_browser import _cut_by, _drag, _ready_pixel, _write
from aosr.gui.zone_edit import CutBox
from tests.engine.test_gui_zone_mirror_draw_browser import END, FIRST, H, NAME, SECOND, START, W, _drawn, _matches_mirror, _room
from tests.engine.test_gui_zone_overview_tasks_browser import _SELECTED, _click_zone, _open_overview, _prepare, _settled
from tests.engine._input_page_steps import wait_autosaved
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
        _cut_here(page, W, H, START, END)
        # 完成那一下就要看見伺服器補滿後的整面，不靠下一次判決或另開分區頁。
        keys = in_step(page, "#elevation .zone").evaluate_all("zones => zones.map(z => z.dataset.zoneId).sort()")
        assert "z1" in keys and "auto1" in keys
        page.locator("#zone-tab-flat").click()
        assert front.evaluate_all("zones => zones.map(z => z.dataset.zone).sort()") == keys
        assert "yL/z1" in page.evaluate(_SELECTED)  # 切完就選著，不用再去圖上找
        page.locator("#zone-panel-mode-search").check()
        page.locator("#zone-panel-apply").click()
        _settled(page)
        expect(page.locator("#zone-map [data-wall=yL][data-zone=z1]")).to_have_attribute("data-shown", "search")


@pytest.mark.parametrize("on", [True, False])
def test_mirror_switch_controls_the_other_box(tmp_path: Path, browser: Browser, on: bool) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        toggle = page.locator("#cut-mirror")
        expect(toggle).to_be_checked()
        if not on:
            toggle.uncheck()
        _cut_here(page, W, H, START, END)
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
        page.locator("#zone-page-close").click()  # 搬框、拉邊在尺寸表那一頁；03 只管切（#2112）
        assert panel.evaluate("p => !!p.closest('#wall-section')")
        _drag(page, W, H, (0.9, 0.75), (1.1, 0.75))
        moved = _drawn(page)
        assert moved["z1"]["u_m"] == pytest.approx([0.75, 1.55])
        _drag(page, W, H, (1.55, 1.8), (1.8, 2.0))
        resized = _drawn(page)
        assert resized["z1"]["u_m"] == pytest.approx([0.75, 1.8])
        assert resized["z1"]["v_m"] == pytest.approx([0, 2])
        _matches_mirror(page, "yL", resized["z1"], resized["z2"])
        in_step(page, "#zone-page-open").click()
        _enter(page)
        _cut_by(page, "#cut-whole")
        _cut_done(page)
        expect(page.locator("#cut-undo")).to_be_enabled()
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
        expect(page.locator("#cut-title")).to_contain_text("在虛線初始區上拖出一個框")  # 只清掉框，還在切區
        page.keyboard.press("Escape")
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
        page.locator("#zone-cut-yL").click()  # 還沒套用的改動：先擋下，不進切區
        expect(page.locator("#zone-page #elevation-panel")).to_have_count(0)
        expect(panel).to_have_attribute("data-zones", "yL/auto2 yL/z1")
        page.locator("#zone-panel-mode-keep_original").check()
        page.locator("#zone-panel-cancel").click()
        _click_zone(page, "yL/auto2")
        _enter(page)
        _cut_here(page, *AUTO2)
        page.locator("#zone-tab-cut").click()
        expect(panel).to_have_attribute("data-zones", "yL/z4")  # 之前選的那一區被切掉了，改選新切的那一塊，不必再講「重切過」
        assert _said(page) == ""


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


def test_unticking_the_other_side_only_changes_this_cut_not_the_whole_room(tmp_path: Path, browser: Browser) -> None:
    """#2165：切區取消「另一邊也照樣切」只管這一次切；整間房的左右對稱照舊開著，下一次進切區又是勾著的。"""
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        assert page.locator("#cut-panel label:has(#cut-mirror)").inner_text() == "另一邊也照樣切"
        page.locator("#cut-mirror").uncheck()
        _cut_here(page, W, H, START, END)
        expect(page.locator("#cut-mirror")).not_to_be_checked()
        assert set(_drawn(page)) == {"z1"}  # 這一次真的只切一邊
        page.locator("#zone-tab-cut").click()
        _settled(page)
        assert page.locator("#zone-symmetry-title").inner_text() == "左右對稱"
        expect(page.locator("#zone-symmetry-on")).to_have_attribute("aria-pressed", "true")
        assert page.evaluate("zoneDesign?.left_right_symmetry ?? null") is None
        expect(page.locator("#elevation-symmetry-on")).to_have_attribute("aria-pressed", "true")  # 尺寸表那一頁的開關也沒被畫成關
        page.locator("#zone-tab-flat").click()
        _enter(page)
        expect(page.locator("#cut-mirror")).to_be_checked()


@pytest.mark.parametrize("path", ["untick_quit", "untick_cut", "mirrored_cut"])
def test_ticking_the_other_side_in_a_room_with_symmetry_off_never_turns_the_room_on(
        tmp_path: Path, browser: Browser, path: str) -> None:
    """#2165：整間房的左右對稱本來關著，切區勾「另一邊也照樣切」只管這一次切：勾了再取消（切或不切）、勾著切兩塊，
    磁碟上都還是關、離開後兩處開關都是關、下一次進切區也沒勾；勾著的時候另一邊照樣畫出來、照鏡子切下來。"""
    with _room(tmp_path, browser, search_floor=True) as page:
        saved = tmp_path / "designs" / f"{NAME}.json"
        in_step(page, "#zone-page-open").click()
        _settled(page)
        page.locator("#zone-symmetry-off").click()
        _settled(page)
        wait_autosaved(page)
        assert json.loads(saved.read_text(encoding="utf-8"))["left_right_symmetry"] == "off"
        _enter(page)
        toggle = page.locator("#cut-mirror")
        expect(toggle).not_to_be_checked()
        toggle.check()
        _settled(page)
        if path == "mirrored_cut":
            _box(page, W, H, START, END)
            expect(page.locator(".zone-held-twin")).to_be_visible()
            page.locator("#cut-clear").click()
        else:
            toggle.uncheck()
        if path != "untick_quit":
            _cut_here(page, W, H, START, END)
        page.locator("#zone-tab-cut").click()
        _settled(page)
        page.evaluate("window.flushAutosave()")
        wait_autosaved(page)
        assert json.loads(saved.read_text(encoding="utf-8")).get("left_right_symmetry") == "off"
        boxes = _drawn(page)
        assert set(boxes) == {"untick_quit": set(), "untick_cut": {"z1"}, "mirrored_cut": {"z1", "z2"}}[path]
        if path == "mirrored_cut":
            _matches_mirror(page, "yL", boxes["z1"], boxes["z2"])
        expect(page.locator("#zone-symmetry-off")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#elevation-symmetry-off")).to_have_attribute("aria-pressed", "true")
        page.locator("#zone-tab-flat").click()
        _enter(page)
        expect(toggle).not_to_be_checked()


def test_one_done_click_applies_the_typed_width(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        _box(page, W, H, START, END)
        left = float(page.locator("#cut-left").input_value())
        page.locator("#cut-width").fill("0.6")
        with page.expect_response("**/api/zone-cut") as cut:
            page.locator("#zone-tab-cut").click()
        assert cut.value.ok
        _cut_done(page)
        expect(page.locator("#zone-face-map [data-wall=yL][data-zone=z1]")).to_be_visible()
        assert _drawn(page)["z1"]["u_m"] == pytest.approx([left, left + 0.6])


@pytest.mark.parametrize(("finish", "accepted"), [("Escape", True), ("click", True), ("Escape", False), (None, True)])
def test_finish_during_a_pending_cut(tmp_path: Path, browser: Browser, finish: str | None, accepted: bool) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        done = page.locator("#zone-tab-cut")
        held: list[Route] = []
        page.route("**/api/zone-cut", lambda route: held.append(route))
        _box(page, W, H, START, END)
        with page.expect_request("**/api/zone-cut"):
            page.locator("#cut-land").click()
        # 送出去以後 Esc、右上角都不作用（#2112）：切成才切成，切不成框還在。
        expect(done).to_be_disabled()
        if finish == "Escape":
            page.keyboard.press("Escape")
        elif finish == "click":
            done.click(force=True)
        expect(page.locator("#zone-map")).to_be_hidden()
        if accepted:
            held[0].continue_()
        else:
            held[0].fulfill(status=422, json={"error": "這一塊超出牆面"})
        _cut_done(page)
        if accepted:
            expect(page.locator("#cut-title")).to_contain_text("切好 ")
            _settled(page)
            assert "z1" in _drawn(page)
        else:
            expect(page.locator("#cut-why")).to_contain_text("這一塊超出牆面")
            expect(page.locator("#cut-title")).to_have_text("這一塊用哪種材料？")
            assert not _drawn(page)
        expect(done).to_be_enabled()
        expect(done).to_have_text("切好了")


def test_cut_locks_prior_settings_and_footer_but_keeps_navigation(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        expect(page.locator(".zv-side #cut-mirror")).to_be_visible()
        expect(page.locator("#zone-keys #cut-whole")).to_be_visible()
        expect(page.locator("#zone-panel")).to_have_count(0)  # 材料的設定整塊換成切區的右欄
        assert page.locator("#zone-page .zv-foot").evaluate("e => e.inert")
        expect(page.locator("#zone-page .zv-foot")).to_have_attribute("aria-disabled", "true")
        page.locator("#zone-tab-cut").click()
        for selector in (".zv-side", ".zv-foot"):
            region = page.locator(f"#zone-page {selector}")
            assert region.evaluate("e => !e.inert && getComputedStyle(e).opacity === '1'")
            expect(region).not_to_have_attribute("aria-disabled", "true")


def test_mirror_drag_draws_the_other_box_here_and_says_it_on_the_dimension_page(tmp_path: Path, browser: Browser) -> None:
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        words = "放開後，另一邊跟著出現"

        # 03：另一邊的框直接畫出來，放開還不會切，所以沒有「放開後」那一句。
        pixel = _ready_pixel(page, W, H)
        page.mouse.move(*pixel(START))
        page.mouse.down()
        page.mouse.move(*pixel(END), steps=6)
        expect(page.locator(".zone-held-twin")).to_be_visible()
        expect(page.get_by_text(words, exact=True).locator("visible=true")).to_have_count(0)
        page.mouse.up()
        page.locator("#cut-clear").click()
        page.locator("#zone-page-close").click()

        def input_preview() -> None:
            expect(in_step(page, "#elevation-banner")).to_have_text(words)
            expect(page.get_by_text(words, exact=True).locator("visible=true")).to_have_count(2)

        _drag(page, W, H, START, END, during=input_preview)


@pytest.mark.parametrize(("field", "value", "overview"), [
    ("left", "-", True), ("floor", "9", True), ("left", "", False), ("bottom", "-", False)])
def test_invalid_offset_is_marked_without_sending_a_cut(tmp_path: Path, browser: Browser, field: str, value: str, overview: bool) -> None:
    raised = CutBox(id="z1", u_m=(0.5, 1.5), v_m=(0.5, 1.5))
    with _room(tmp_path, browser, (raised,)) as page:
        if overview:
            in_step(page, "#zone-page-open").click()
            _enter(page)
            _box(page, W, H, (2.2, 0.5), (2.5, 1.5))
        else:
            page.mouse.click(*_ready_pixel(page, W, H)((0.9, 0.9)))
        original = _drawn(page)
        sent = []
        page.on("request", lambda r: sent.append(r.url) if r.url.endswith("/api/zone-cut") else None)
        box = in_step(page, ("#cut-" if overview else "#elevation-") + field)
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
def test_top_step_waits_for_the_box_then_leaves(tmp_path: Path, browser: Browser, step: str, target: str) -> None:
    """框還沒落定（寬度還打成不合法的）：頂列換步驟停在這裡、框還在；清掉框以後照常關掉 03、露出目的頁（#2112）。"""
    raised = CutBox(id="z1", u_m=(0.5, 1.5), v_m=(0.5, 1.5))
    with _room(tmp_path, browser, (raised,)) as page:
        in_step(page, "#zone-page-open").click()
        _enter(page)
        _box(page, W, H, (2.2, 0.5), (2.5, 1.5))
        width = page.locator("#cut-width")
        width.fill("")
        width.press("-")
        page.locator("#zone-tab-cut").click()
        expect(width).to_have_attribute("aria-invalid", "true")
        expect(width).to_be_visible()
        page.locator(".app-steps a", has_text=step).click()
        expect(page.locator("#zone-page")).to_be_visible()
        expect(page.locator(".zone-held-box")).to_be_visible()

        page.locator("#cut-clear").click()
        show_step(page, step)
        expect(page.locator("#zone-page")).to_be_hidden()
        expect(page.locator(target)).to_be_visible()


@pytest.mark.parametrize("gesture", ["mouse", "Escape", "one_wall"])
def test_held_finish_keeps_cut_warning_until_a_fresh_press(tmp_path: Path, browser: Browser, gesture: str) -> None:
    """送出去那一段時間按著不放的滑鼠或 Esc，不准把晚到的原因與框一起收掉；要再按一次才算。"""
    with _room(tmp_path, browser) as page:
        wall = "x0" if gesture == "one_wall" else "yL"
        in_step(page, "#zone-page-open").click()
        page.locator("#zone-cut-" + wall).click()
        done = page.locator("#zone-tab-cut")
        held: list[Route] = []
        page.route("**/api/zone-cut", lambda r: held.append(r))
        _box(page, 5.5 if wall == "x0" else W, H, START, END)
        with page.expect_request("**/api/zone-cut"):
            page.locator("#cut-land").click()
        why = page.locator("#cut-why")
        if gesture == "one_wall":
            done.click(force=True)  # 正在送：右上角不作用，晚到的那一句還是看得到
            with page.expect_response("**/api/zone-cut") as cut:
                held[0].continue_()
            reason = cut.value.json()["reason"]
            assert reason == "左牆切成 4 區，右牆仍是整面"
            _cut_done(page)
            expect(page.locator("#cut-title")).to_have_text("切好 1 塊：D-1")
            expect(page.locator("#cut-panel")).to_contain_text("只切左牆")  # 喇叭不在正中，左右兩面配不成對
            expect(page.locator("#cut-panel")).to_contain_text("不在正中")
            _settled(page)
            assert _drawn(page, "x0") and not _drawn(page, "xL")
        else:
            if gesture == "mouse":
                done.hover(force=True)
                page.mouse.down()
            else:
                page.keyboard.down("Escape")
            held[0].fulfill(status=422, json={"error": "自編越界"})
            _settled(page)
            if gesture == "mouse":
                page.mouse.up()
            else:
                page.keyboard.down("Escape")
                page.keyboard.up("Escape")
            _cut_done(page)
            expect(why).to_contain_text("自編越界")
            expect(page.locator(".zone-held-box")).to_be_visible()
            page.keyboard.press("Escape")  # 放開再按一次：框清掉
            expect(page.locator(".zone-held-box")).to_have_count(0)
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
