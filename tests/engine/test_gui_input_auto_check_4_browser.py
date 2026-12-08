"""#1265 單元 6 第三趟：複查兩錯與兩題只考現況的補題。

頁底兩顆用的判決要是按下那一刻的表單問過的：改了牆面表單、沒離開那一格就按「交給程式最佳化 ▸」，延後的那一次自動檢查
當場做掉、等它之後的限制判決，超過就不存、不跳；「照現在牆上貼的算一次」照它自己的規則（限制不擋）。按的是哪一顆在按下那一刻
就記住：等判決的時候使用者把焦點移到別格，判決回來不捲、不搶焦點。另兩題只考現況：自己有交接的格子（換種類、套預設）各剛好問
一次、切進實測草稿不問；平面圖檢查舊的那一次在新的那一次等分區縮放時回來，不准把舊結果畫上去。方案、數字都是考卷自己編的。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from playwright.sync_api import Browser, Route, expect

from tests.engine._surface_zone_cases import NEW
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_input_auto_check_2_browser import _bottom, _sent
from tests.engine.test_gui_input_auto_check_3_browser import (
    SETTLED, _ceiling_form, _ceiling_room, _quiet_but_refused_or_previewed, _requests)
from tests.engine.test_gui_input_auto_check_browser import ROOM, _commit, _hold, _let_go, _opened, _quiet_but_refused, _room, _seen
from tests.engine._input_step import in_step, show_step
from tests.engine._input_page_steps import no_autosave, set_room

OVER = "1 條超過限制 ▸"


def _saved_thickness(tmp_path: Path) -> float:
    """磁碟上那一份方案天花那層棉的厚度。"""
    document = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
    return cast(float, document["scene"][NEW]["ceiling"][0]["material"]["layers"][0]["thickness_m"])


def test_search_pressed_right_after_a_wall_form_edit_past_the_limit_uses_the_verdict_on_that_edit(tmp_path: Path,
                                                                                                 browser: Browser) -> None:
    """複查發現 1：牆面表單把天花那層棉改厚到超過上限、沒離開那一格就直接按「交給程式最佳化 ▸」：不存、不跳，頂條紅字。"""
    _ceiling_room(tmp_path, 0.12)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440, fake_clock=True) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)  # 考的是紅著時開始挑材料不存不跳；自動存檔照存畫面上的草稿，另有考卷
        _ceiling_form(page)
        sent, left = _sent(page), []

        def leave(route: Route) -> None:
            request = route.request
            if urlsplit(request.url).path == "/api/gradient/jobs" and request.method == "GET":
                route.fallback()  # 頂列查工作狀態，讓伺服器正常回覆。
                return
            left.append(request.url)
            route.fulfill(status=200, body="ok")

        page.route(lambda url: urlsplit(url).path == "/gradient", leave)
        page.route(f"{base}/api/gradient/**", leave)
        # 按之前用假時鐘觸發一次頂列輪詢，確認工作清單由伺服器回覆。
        with page.expect_response(
            lambda reply: urlsplit(reply.url).path == "/api/gradient/jobs" and reply.request.method == "GET"
        ) as status:
            page.clock.run_for(5000)
        assert sent == [] and left == [], (sent, left)
        assert status.value.json()["jobs"] == []
        field = page.locator("#layer-ceiling-0-thickness_m")
        field.focus()
        field.fill("0.27")
        in_step(page, "#zone-to-search").click()
        page.wait_for_timeout(1500)
        assert sent == [] and left == [], (sent, left)
        page.wait_for_function(SETTLED)
        expect(page.locator("#check-state")).to_have_text(OVER)
        assert _saved_thickness(tmp_path) == 0.12
        _quiet_but_refused(watched)


def test_calculate_pressed_right_after_a_wall_form_edit_past_the_limit_still_calculates(tmp_path: Path,
                                                                                       browser: Browser) -> None:
    """複查發現 1 的另一顆：同樣改超過、沒離開就按「照現在牆上貼的算一次」：限制不擋算，照樣存、照樣開算；頂條照講超過。"""
    _ceiling_room(tmp_path, 0.12)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        _ceiling_form(page)
        # 開算請求送到就算數（不真的算）：考卷自己回 409，頁面照講。
        page.route("**/api/runs", lambda route: route.fulfill(status=409, content_type="application/json",
                   body=json.dumps({"error": "考卷不開算"})) if route.request.method == "POST" else route.continue_())
        sent = _sent(page)
        field = page.locator("#layer-ceiling-0-thickness_m")
        field.focus()
        field.fill("0.27")
        in_step(page, "#calculate").click()
        expect(page.locator("#messages")).to_have_text("考卷不開算")
        assert [line.split(" ")[0] for line in sent] == ["PUT", "POST"], sent
        assert _saved_thickness(tmp_path) == 0.27
        page.wait_for_function(SETTLED)
        expect(page.locator("#check-state")).to_have_text(OVER)
        assert watched.page_errors == []
        assert all(item == "409 /api/runs" for item in watched.failed_responses), watched.failed_responses


def test_search_waiting_for_limits_leaves_alone_a_user_who_moved_to_another_box(tmp_path: Path, browser: Browser) -> None:
    """複查發現 2：限制判決還在路上時按「交給程式最佳化 ▸」，按下之後使用者點進房間高那一格、捲回頁頂：判決回來是超過，
    不存、不跳，但不捲、不搶焦點（按的是哪一顆在按下那一刻就記住）。"""
    _ceiling_room(tmp_path, 0.12)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _opened(page)
        no_autosave(page)  # 考的是檢查與請求的先後；自動存檔每秒那一下另有考卷
        _ceiling_form(page)
        limits = _hold(page, "**/api/zone-limits")
        _commit(page, "#layer-ceiling-0-thickness_m", "0.27")
        _seen(page, limits, "限制判決")
        _bottom(page)
        sent = _sent(page)
        in_step(page, "#zone-to-search").click()
        page.wait_for_timeout(100)
        in_step(page, "#room-min-Lz").focus()
        page.evaluate("window.scrollTo(0, 0)")
        _let_go(page, "**/api/zone-limits", limits)
        page.wait_for_function(SETTLED)
        # SETTLED 只等平面圖檢查，不等限制判決：雲端算判決慢時，它先成立、判決還沒回來，底下全都考不到（主線紅過）。
        # 等到按下那一顆真的走到「超過、不存不跳」那一句，再看有沒有捲、有沒有搶焦點。
        page.wait_for_function("zoneSearchSaid?.text === LIMITS_RED_WORDS")
        page.wait_for_timeout(300)
        # 判決是超過，但使用者已經在 01：01 不講限制（#1264 IA01c 第三刀），換到 03 才看得到那一句。
        assert page.evaluate("zoneLimits.red") > 0
        assert page.evaluate("document.activeElement?.id") == "room-min-Lz"
        assert page.evaluate("Math.round(window.scrollY)") == 0
        assert sent == []
        # 01 底列真的沒寫限制（不是只看焦點與捲動；審查 #1459 第 6 條）：平面圖通過，那一行是 ok、空的。
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        expect(page.locator("#check-state")).to_have_text("")
        show_step(page, "03")
        expect(page.locator("#check-state")).to_have_text(OVER)
        _quiet_but_refused(watched)


def test_controls_with_their_own_handoff_ask_once_and_a_measured_draft_asks_none(tmp_path: Path, browser: Browser) -> None:
    """只考現況（複查不擋合併第 1 條）：換種類、套預設那兩格自己有交接，各剛好一次平面圖檢查（不准再多一次）；
    換成實測阻抗只開草稿、還沒改到方案，零次。"""
    _room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)  # 考的是檢查與請求的先後；自動存檔每秒那一下另有考卷
        in_step(page, "#elevation-wall-x0").click()
        in_step(page, "#edit-wall-original").click()
        plans = _requests(page, "/api/plan")
        page.locator("#material-kind-x0").select_option("assembly")
        page.wait_for_function(SETTLED)
        page.wait_for_load_state("networkidle")
        assert plans == ["POST"], plans
        presets = cast(list[str], page.evaluate("() => inputDefaults.construction_presets.map(p => p.id)"))
        plans.clear()
        page.locator("#preset-x0").select_option(presets[-1])
        page.wait_for_function(SETTLED)
        page.wait_for_load_state("networkidle")
        assert plans == ["POST"], plans
        plans.clear()
        page.locator("#material-kind-x0").select_option("measured_impedance")
        expect(page.locator("#measured-draft-x0")).to_be_visible()
        page.wait_for_load_state("networkidle")
        assert plans == [], plans
        _quiet_but_refused_or_previewed(watched)


def test_an_old_plan_answer_landing_while_the_newer_check_waits_for_a_resize_is_not_drawn(tmp_path: Path,
                                                                                        browser: Browser) -> None:
    """只考現況（複查不擋合併第 2 條）：切過區的房間先把左喇叭搬到房外（那一次平面圖檢查扣在路上），再把房間加長到裝得下
    （分區縮放扣在路上，新的那一次在等它）。舊的那一次先回來：已經不是最新，訊息列不准寫它的「座標超出房間」、
    頂條不准換成它的結果；縮放回來、新的那一次問完，頂條是「檢查通過」。"""
    _room(tmp_path, deep_ceiling=True)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)  # 考的是檢查與請求的先後；自動存檔每秒那一下另有考卷
        plans: list[Route] = _hold(page, "**/api/plan")
        _commit(page, "#speaker-left-x", "7.2")
        _seen(page, plans, "搬喇叭那一次平面圖檢查")
        resizes = _hold(page, "**/api/zone-resize")
        # 預覽與牆面倍數等分區縮完才問（app.js 的 afterRoomResize，12-01）：縮放扣在路上時訊息列不寫舊尺寸那一句。
        set_room(page, "Lx", "7.5")
        _seen(page, resizes, "加長那一次分區縮放")
        page.wait_for_load_state("networkidle")
        assert "外框必須正好蓋滿整面" not in page.locator("#messages").inner_text()
        said = page.locator("#messages").inner_text()
        with page.expect_response("**/api/plan"):
            plans[0].continue_()
        page.wait_for_timeout(300)
        assert "座標超出房間" not in page.locator("#messages").inner_text(), page.locator("#messages").inner_text()
        assert page.locator("#messages").inner_text() == said
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "pending")
        _release(plans)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
        page.unroute("**/api/plan")
        _let_go(page, "**/api/zone-resize", resizes)
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        _quiet_but_refused_or_previewed(watched)


def test_the_over_limit_button_keeps_its_focus_and_stays_on_03_when_going_back(tmp_path: Path, browser: Browser) -> None:
    """審查 #1459 第 1、5 條：03 那一顆「超過限制」上的焦點，判決照樣重畫（字一樣）時不被換掉；瀏覽器上一頁回 01，
    底列不把 03 的限制帶回來。"""
    _ceiling_room(tmp_path, 0.12)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page)
        no_autosave(page)  # 考的是底列那一行；自動存檔另有考卷
        _ceiling_form(page)
        _commit(page, "#layer-ceiling-0-thickness_m", "0.27")
        page.wait_for_function(SETTLED)
        expect(page.locator("#check-state")).to_have_text(OVER)
        page.locator("#check-limits").focus()
        page.evaluate("renderCheckState()")
        assert page.evaluate("document.activeElement?.id") == "check-limits"
        # 又檢查一次：中間「檢查中」那一下字收掉，結果回來同一顆還在，焦點放回去（不掉在頁面本身）。
        page.evaluate("() => { staleZoneLimits(); refreshZoneLimits(); }")
        page.wait_for_function(SETTLED)
        expect(page.locator("#check-state")).to_have_text(OVER)
        assert page.evaluate("document.activeElement?.id") == "check-limits"
        page.go_back()
        expect(page.locator("body")).to_have_attribute("data-step", "01")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        expect(page.locator("#check-state")).to_have_text("")
        _quiet_but_refused(watched)
