"""#1265 單元 6 第二趟：審查五錯與三條保險行。

改牆面表單（厚度、流阻）也重問限制，改超過、改回來頂條都跟著換；切過區的房間連改兩格尺寸，頂條不停在「檢查中…」；
牆面表單裡會改到方案的格子（下拉、文字格、實測表增刪列）改定就檢查，還沒套用的實測草稿不發；頁底兩顆碰上平面圖檢查
連不上也停在問題上；停在問題上之前重看一次（使用者已經改好、點進別格就不搶焦點）。另三題：頂條寫「限制沒檢查成」、
個別那一顆字不在時焦點退回整句、按的那一顆自己問過平面圖，放開後不再問。方案、設計設定、數字都是考卷自己編的。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine._direct_gui_cases import _hold as _hold_route, _release as _let_route_go
from tests.engine._input_page_steps import no_autosave, set_room
from tests.engine._surface_zone_cases import NEW, room109_document
from tests.engine.test_gui_browser import Watched, _open, _serve, browser as browser
from tests.engine.test_gui_input_auto_check_2_browser import FOCUSED, _bottom, _search_room, _sent
from tests.engine.test_gui_input_auto_check_browser import (
    ROOM, _commit, _hold, _let_go, _opened, _quiet_but_refused, _room, _seen)
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_elevation_browser import _write
from tests.engine._input_step import in_step, show_step
from urllib.parse import urlsplit
from tests.engine._direct_gui_cases import _same_path
from tests.engine.test_gui_input_clear_undo_browser import _until_held

# 平面圖只有一條問題：底列那一行就是那一條原因加「 ▸」，不帶「（共 N 條）」（#1264 IA01c 第三刀）。
# 限制超限、限制沒檢查成、平面圖沒檢查成，都不是平面圖的欄位問題（審查 #1459 第 7 條）。
ONE_PLAN_PROBLEM = re.compile(r"^(?!.*（共 )(?!平面圖沒檢查成 ▸$)(?!限制沒檢查成 ▸$)(?!\d+ 條超過限制 ▸$)[^；]+ ▸$")
SETTLED = "!inputBusy && document.getElementById('check-state').dataset.kind !== 'pending'"


def _requests(page: Page, path: str) -> list[str]:
    """記下之後每一個打到 ``path`` 的請求。"""
    seen: list[str] = []
    page.on("request", lambda request: seen.append(request.method) if request.url.endswith(path) else None)
    return seen


def _quiet_but_cut_off(watched: Watched) -> None:
    """頁面沒丟錯、伺服器沒回錯；主控台只有考卷自己斷線的那幾條（net::ERR_FAILED）。"""
    assert watched.page_errors == []
    assert watched.failed_responses == []
    assert all("ERR_FAILED" in text for text in watched.console_errors), watched.console_errors


def _quiet_but_refused_or_previewed(watched: Watched) -> None:
    """頁面沒丟錯；伺服器回的錯只有照規則拒收的兩種：平面圖檢查 422、表單預覽 400（房間尺寸剛改、分區還沒縮放，或某一格
    收不下），主控台每一條對得上一個。"""
    assert watched.page_errors == []
    allowed = {"422 /api/plan", "400 /api/input-preview"}
    assert all(item in allowed for item in watched.failed_responses), watched.failed_responses
    assert len(watched.console_errors) == len(watched.failed_responses), (watched.console_errors, watched.failed_responses)
    assert all(re.search(r"status of (422|400)", text) for text in watched.console_errors), watched.console_errors


def _ceiling_room(tmp_path: Path, thickness: float) -> None:
    """天花整面貼一層多孔棉（貼在原本那面固定阻抗上）、指定材料；房間預設總厚度上限 0.2 公尺；前牆整面交給程式最佳化。"""
    document = room109_document(ROOM)
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    zones["ceiling"] = [{"area": "whole_wall", "material": {"kind": "mounted_on_wall", "layers": [
        {"kind": "porous", "thickness_m": thickness, "flow_resistivity_pa_s_m2": 12500.0, "model": "komatsu",
         "material_class": "fibrous"}], "wall": {"kind": "constant_impedance", "impedance_pa_s_m": 7000.0}}}]
    _write(tmp_path, document)
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps({
        "schema_version": "aosr.zone_design.v1", "scheme_id": ROOM, "left_right_symmetry": "off", "room_max_depth_m": 0.2,
        "zones": {"ceiling": {"whole_wall": {"mode": "fixed"}},
                  "x0": {"whole_wall": {"mode": "search", "allowed": ["none", "glass_wool_48k"]}}}}), encoding="utf-8")


def _ceiling_form(page: Page) -> None:
    in_step(page, "#elevation-wall-ceiling").click()
    in_step(page, "#edit-wall-original").click()


def test_a_wall_form_edit_past_the_depth_limit_turns_the_top_bar_red_and_holds_back_search(tmp_path: Path,
                                                                                         browser: Browser) -> None:
    """發現 1（改超過）：牆面表單把天花那層棉改厚到超過上限，離開那一格就重問限制：頂條紅字「1 條超過限制」、搜尋鈕停用；
    改流阻也重問限制。"""
    _ceiling_room(tmp_path, 0.12)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        _ceiling_form(page)
        asked = _requests(page, "/api/zone-limits")
        _commit(page, "#layer-ceiling-0-thickness_m", "0.26")
        page.wait_for_function(SETTLED)
        expect(page.locator("#check-state")).to_have_text("1 條超過限制 ▸")
        expect(in_step(page, "#zone-to-search")).to_be_disabled()
        assert asked, "改厚度沒有重問限制"
        asked.clear()
        _commit(page, "#layer-ceiling-0-flow_resistivity_pa_s_m2", "15500")
        page.wait_for_function(SETTLED)
        assert asked, "改流阻沒有重問限制"
        expect(page.locator("#check-state")).to_have_text("1 條超過限制 ▸")
        _quiet_but_refused(watched)


def test_a_wall_form_edit_back_under_the_depth_limit_clears_the_red(tmp_path: Path, browser: Browser) -> None:
    """發現 1（改回來）：開頁時天花那層棉超過上限；在牆面表單改薄到上限內，頂條回「檢查通過」、搜尋鈕按得下。"""
    _ceiling_room(tmp_path, 0.26)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        show_step(page, "03")  # 限制只在 03 講
        expect(page.locator("#check-state")).to_have_text("1 條超過限制 ▸")
        expect(in_step(page, "#zone-to-search")).to_be_disabled()
        _ceiling_form(page)
        _commit(page, "#layer-ceiling-0-thickness_m", "0.12")
        page.wait_for_function(SETTLED)
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        expect(in_step(page, "#zone-to-search")).to_be_enabled()
        _quiet_but_refused(watched)


@pytest.mark.parametrize("move_focus", [False, True], ids=["restore", "moved-away"])
def test_limits_recheck_while_the_plan_is_red_respects_keyboard_focus(
    tmp_path: Path, browser: Browser, move_focus: bool,
) -> None:
    """限制鈕重查收起來時平面圖仍紅；焦點留在原地才放回限制鈕，按確認鍵可直達紅區。"""
    _ceiling_room(tmp_path, 0.26)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)
        _commit(page, "#speaker-left-x", "20")
        plan = page.locator("#check-plan")
        expect(plan).to_contain_text("座標超出房間")
        page.wait_for_function("zoneLimitsFresh()")
        front = in_step(page, "#elevation-wall-x0")
        front.click()
        limits = page.locator("#check-limits")
        expect(limits).to_have_text("1 條超過限制 ▸")
        ceiling = page.locator("#elevation-wall-ceiling")
        expect(ceiling).to_have_attribute("aria-pressed", "false")
        limits.focus()
        held = _hold(page, "**/api/zone-limits")
        page.evaluate("() => { refreshZoneLimits(); }")
        _seen(page, held, "限制重查")
        expect(limits).to_have_count(0)
        expect(plan).to_be_visible()
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "problem")
        if move_focus:
            front.focus()
            expect(front).to_be_focused()
            front.blur()
        expect(page.locator("body")).to_be_focused()
        _let_go(page, "**/api/zone-limits", held)
        expect(limits).to_have_text("1 條超過限制 ▸")
        if move_focus:
            expect(page.locator("body")).to_be_focused()
        else:
            expect(limits).to_be_focused()
            page.keyboard.press("Enter")
            expect(ceiling).to_have_attribute("aria-pressed", "true")
        _quiet_but_refused(watched)


def test_a_passing_limits_recheck_forgets_the_old_focus_before_another_failure(tmp_path: Path, browser: Browser) -> None:
    """焦點所在的限制鈕重查後通過；之後又超限，焦點留在頁面本身。"""
    _ceiling_room(tmp_path, 0.26)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)
        _ceiling_form(page)
        limits, check = page.locator("#check-limits"), page.locator("#check-state")
        expect(limits).to_have_text("1 條超過限制 ▸")
        limits.focus()
        held = _hold(page, "**/api/zone-limits")
        thickness = page.locator("#layer-ceiling-0-thickness_m")
        set_thickness = "(field, value) => { field.value = value; delete field.dataset.originalValue; }"
        thickness.evaluate(set_thickness, "0.12")
        page.evaluate("() => { refreshZoneLimits(); }")
        _seen(page, held, "改薄後的限制重查")
        expect(check).to_have_attribute("data-kind", "pending")
        expect(page.locator("body")).to_be_focused()
        _let_go(page, "**/api/zone-limits", held)
        expect(check).to_have_attribute("data-kind", "ok")
        expect(limits).to_have_count(0)
        thickness.evaluate(set_thickness, "0.26")
        page.evaluate("() => { refreshZoneLimits(); }")
        expect(limits).to_have_text("1 條超過限制 ▸")
        expect(page.locator("body")).to_be_focused()
        _quiet_but_refused(watched)


def test_two_size_edits_whose_resizes_finish_out_of_order_never_leave_the_top_bar_checking(tmp_path: Path,
                                                                                         browser: Browser) -> None:
    """發現 2：切過區的房間先改長、再改寬，兩次分區縮放倒著回來（後改的先回）：所有請求都結束之後，頂條是最新那一次的結果，
    不停在「檢查中…」；先改的那一次醒來時已經不是最新，不送平面圖檢查。"""
    _room(tmp_path, deep_ceiling=True)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)  # 考的是檢查與請求的先後；自動存檔每秒那一下另有考卷
        resizes, plans = _hold(page, "**/api/zone-resize"), _hold(page, "**/api/plan")
        set_room(page, "Lx", "6.6")
        _seen(page, resizes, "第一次分區縮放")
        set_room(page, "Ly", "4.55")
        for _ in range(250):
            if len(resizes) >= 2:
                break
            page.wait_for_timeout(20)
        assert len(resizes) >= 2, "第二次分區縮放沒有出去"
        resizes[1].continue_()
        _seen(page, plans, "後改那一次的平面圖檢查")
        sent_before = len(plans)
        resizes[0].continue_()
        _release(resizes[2:])
        page.unroute("**/api/zone-resize")
        page.wait_for_timeout(400)
        assert len(plans) == sent_before, "先改的那一次醒來時已經過時，還是送了平面圖檢查"
        _let_go(page, "**/api/plan", plans)
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        assert page.evaluate("planVerdict.state") == "ok"
        _quiet_but_refused_or_previewed(watched)


def _perforated(page: Page) -> None:
    """前牆換成材料構造、套一個有穿孔板的預設（孔排法那一格是一般下拉、沒有自己的交接）。"""
    in_step(page, "#elevation-wall-x0").click()
    in_step(page, "#edit-wall-original").click()
    page.locator("#material-kind-x0").select_option("assembly")
    page.wait_for_function(SETTLED)
    presets = cast(list[dict[str, object]], page.evaluate(
        "() => inputDefaults.construction_presets.map(p => ({id: p.id, kinds: p.material.layers.map(l => l.kind)}))"))
    page.locator("#preset-x0").select_option(next(
        str(p["id"]) for p in presets if any(kind in ("perforated", "micro_perforated") for kind in cast(list[str], p["kinds"]))))
    page.wait_for_function(SETTLED)


def test_one_plan_problem_pattern_rejects_the_limits_service_error() -> None:
    assert ONE_PLAN_PROBLEM.fullmatch("限制沒檢查成 ▸") is None


def test_wall_form_dropdowns_text_boxes_and_measured_rows_check_but_an_unapplied_draft_does_not(tmp_path: Path,
                                                                                              browser: Browser) -> None:
    """發現 3：牆面表單裡改到方案的都自己檢查一次——孔排法下拉、實測表出處文字格、「增加一列」「刪除這列」；
    還沒套用的實測草稿（底構造數字格）改了不發。"""
    _room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)  # 數的是自動檢查那幾次；自動存檔另外問的那一次不算在這題
        _perforated(page)
        plans, check = _requests(page, "/api/plan"), page.locator("#check-state")
        hole = in_step(page, "#wall-editor-x0 select[data-layer-field='hole_pattern']")
        restore = hole.input_value()
        hole.select_option("")
        page.wait_for_function(SETTLED)
        assert plans == ["POST"], plans
        plan = page.locator("#check-plan")
        expect(plan).to_be_visible()
        expect(plan).to_contain_text("孔排法")
        expect(check).to_have_text(ONE_PLAN_PROBLEM)
        hole.select_option(restore)
        page.wait_for_function(SETTLED)
        expect(check).to_have_attribute("data-kind", "ok")
        page.locator("#material-kind-x0").select_option("measured_impedance")
        page.locator("#measured-paste-x0").fill("63 1200 0\n125 1200 0\n250 1200 0")
        page.locator("#measured-source-x0").fill("考卷自己編的阻抗管")
        plans.clear()
        draft = page.locator("#measured-draft-x0 input[type=number]").first
        draft.fill("0.07")
        draft.blur()
        page.wait_for_timeout(300)
        assert plans == [], "還沒套用的草稿改了也發平面圖檢查"
        page.locator("#measured-apply-x0").click()
        page.wait_for_function("Boolean(document.getElementById('measured-add-x0')) && " + SETTLED)
        expect(check).to_have_attribute("data-kind", "ok")
        # None：檢查通過（底列不寫字，只看 data-kind）。
        steps: list[tuple[Callable[[], None], re.Pattern[str] | None]] = [
            (partial(_commit, page, "#measured-source-x0", ""), ONE_PLAN_PROBLEM),
            (partial(_commit, page, "#measured-source-x0", "考卷自己編的阻抗管"), None),
            (page.locator("#measured-add-x0").click, ONE_PLAN_PROBLEM),
            (page.locator("#measured-delete-x0-3").click, None)]
        for press, words in steps:
            plans.clear()
            press()
            page.wait_for_function(SETTLED)
            assert plans == ["POST"], plans
            if words is None:
                expect(check).to_have_attribute("data-kind", "ok")
            else:
                expect(check).to_have_text(words)
        _quiet_but_refused_or_previewed(watched)


def test_both_bottom_buttons_stop_at_the_plan_when_its_check_cannot_reach_the_server(tmp_path: Path,
                                                                                   browser: Browser) -> None:
    """發現 4：按頁底兩顆時平面圖檢查連不上（請求斷線）：一樣算平面圖沒過——不存、不開算、不跳，捲回第 1 段平面圖、
    焦點在頂條「平面圖沒檢查成」那一顆。"""
    _search_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        # 視窗 800 高（不是 900）：#1265 說明字瘦身後整頁變矮，900 高捲到底時平面圖還露出約 25 像素，「先捲離平面圖」做不到；
        # 800 高捲到底時平面圖在視窗上緣外約 75 像素。斷言不動。
        page.set_viewport_size({"width": 1440, "height": 800})
        _opened(page)
        sent = _sent(page)
        page.route("**/api/plan", lambda route: route.abort())
        for button in ("#calculate", "#zone-to-search"):
            in_step(page, button)  # 頁底兩顆住在 03 貼什麼（#1342）
            _bottom(page)
            expect(page.locator("#plan-xy")).not_to_be_in_viewport()
            page.locator(button).click()
            page.wait_for_function(FOCUSED, arg="check-plan")
            expect(page.locator("#check-state")).to_have_text("平面圖沒檢查成 ▸")
            # 平面圖住在 01 房間：頁面自己換回 01 再捲過去（考卷不替它換）。
            expect(page.locator("body")).to_have_attribute("data-step", "01")
            expect(page.locator("#plan-xy")).to_be_in_viewport()
            page.wait_for_function("!inputBusy")
        assert sent == []
        _quiet_but_cut_off(watched)


def test_a_stop_at_the_problem_that_comes_back_late_leaves_alone_a_user_who_already_fixed_it(tmp_path: Path,
                                                                                            browser: Browser) -> None:
    """發現 5：按「算」被平面圖擋下，停在問題上之前要等限制判決；等的時候使用者已經改好、點進別格：判決回來不捲、不搶焦點。"""
    _room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _opened(page)
        _commit(page, "#speaker-left-x", "20")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "problem")
        _bottom(page)
        limits = _hold(page, "**/api/zone-limits")
        in_step(page, "#calculate").click()
        _seen(page, limits, "限制判決")
        page.wait_for_function("!inputBusy")
        _commit(page, "#speaker-left-x", "1.2")
        in_step(page, "#room-min-Lz").focus()
        # 焦點留在房間高那一格（#1342 起在 01 房間，整步一屏放得下）：判決回來不准換步、不准捲、不搶焦點。
        page.evaluate("window.scrollTo(0, 40)")
        where = page.evaluate("window.scrollY")
        _let_go(page, "**/api/zone-limits", limits)
        page.wait_for_function(SETTLED)
        page.wait_for_timeout(300)
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        assert page.evaluate("document.activeElement?.id") == "room-min-Lz"
        assert page.evaluate("[document.body.dataset.step, window.scrollY]") == ["01", where]
        _quiet_but_refused(watched)


def test_a_limits_check_that_fails_says_so_in_the_top_bar(tmp_path: Path, browser: Browser) -> None:
    """保險行 1：限制判決沒檢查成（伺服器回 500）：頂條紅字「限制沒檢查成」，不是「檢查通過」。"""
    _room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        page.route("**/api/zone-limits", lambda route: route.fulfill(status=500, content_type="application/json",
                                                                       body='{"error": "考卷讓限制判決壞掉"}'))
        set_room(page, "Lz", "3.05")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")  # 01 不講限制
        show_step(page, "03")
        expect(page.locator("#check-state")).to_have_text("限制沒檢查成 ▸")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "problem")
        expect(page.locator("#check-limits")).to_be_visible()
        assert watched.page_errors == []
        assert watched.failed_responses and all(item == "500 /api/zone-limits" for item in watched.failed_responses)


def test_the_focus_falls_back_to_the_whole_sentence_when_its_button_is_not_there(tmp_path: Path, browser: Browser) -> None:
    """保險行 4：按「算」被平面圖擋下、等限制判決的時候又有一次平面圖檢查在路上（頂條「檢查中…」，沒有那一顆字）：
    停在問題上時焦點放在頂條整句上。"""
    _room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _opened(page)
        _commit(page, "#speaker-left-x", "20")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "problem")
        _bottom(page)
        limits = _hold(page, "**/api/zone-limits")
        in_step(page, "#calculate").click()
        _seen(page, limits, "限制判決")
        page.wait_for_function("!inputBusy")
        plans = _hold(page, "**/api/plan")
        # 不動焦點、直接讓房間高那一格發改定（別處來的一次平面圖檢查），按下的那一顆還是焦點所在。
        page.evaluate("document.getElementById('room-Lz').dispatchEvent(new Event('change', {bubbles: true}))")
        _seen(page, plans, "又一次平面圖檢查")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "pending")
        _let_go(page, "**/api/zone-limits", limits)
        page.wait_for_function(FOCUSED, arg="check-state")
        _let_go(page, "**/api/plan", plans)
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "problem")
        _quiet_but_refused(watched)


# ---- 限制回覆晚到時焦點還回來（原 test_gui_gradient_switch_late_browser） ----


def test_limits_focus_waits_while_the_plan_message_changes(browser: Browser, tmp_path: Path) -> None:
    """限制鈕重查收起後，平面圖先回錯誤，限制回覆抵達時仍要還焦點。"""
    _ceiling_room(tmp_path, 0.26)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)
        show_step(page, "03")
        limits = page.locator("#check-limits")
        expect(limits).to_be_visible()
        limits.focus()
        path = "/api/zone-limits"
        held = _hold_route(page, path)
        page.route(_same_path("/api/plan"), lambda route: route.fulfill(status=500, json={"error": "暫時讀不到"}))
        with page.expect_request(lambda request: urlsplit(request.url).path == path):
            page.evaluate("() => { refreshPlan(undefined, true); }")
        expect(page.locator("#check-plan")).to_contain_text("平面圖沒檢查成")
        expect(limits).to_have_count(0)
        expect(page.locator("body")).to_be_focused()
        _until_held(page, held, "限制檢查的請求沒有攔到")
        _let_route_go(page, held)
        expect(limits).to_be_focused()
