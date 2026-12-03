"""真瀏覽器考「這間房貼什麼」那一頁的晚到回覆（#1468 分區 P3）：使用者已經往下做了，前面那一下的回覆才回來，
不准把畫面推回去。

資料全是考卷自己編的：左右對稱考卷那間假房間（``_zone_symmetry_room``，5.0 × 4.0 × 2.7 m，前牆 x0）、區名考卷那間假房間
（``_zone_naming_room``）與考卷自編的構造（``_construction_cases``）。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import pick_fixed_row
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _open_overview, _prepare as _prepare_named
from tests.engine.test_gui_zone_symmetry_browser import ALL_CUTS, _design, _open_page, _prepare, _settled

_HOLD = "**/api/zone-limits"
_SELECTED = "#zone-map [data-selected=true]"


def test_cancel_pressed_while_a_click_waits_for_the_pairing_stays_cancelled_when_the_reply_lands(
        tmp_path: Path, browser: Browser) -> None:
    """#1272-c（Astra 補審 #1272 第 6 條）：選著前牆一對（點 b、a 跟著選），限制檢查重問、回覆還在路上；這時再點右邊那一區
    （要等配對回來才知道它的對面是誰，先等著），接著按面板「取消」。回覆回來之後選取還是空的：取消比那一下晚按，
    不准被那一下推翻（修前那一下回來看到選取是空的，又把那一對選回來）。"""
    _prepare(tmp_path, ALL_CUTS, _design({"x0": ["b", "a"], "y0": ["s"], "yL": ["s"]}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        page.locator("#zone-map [data-wall='x0'][data-zone='b'] .zv-fill").click()
        expect(page.locator(_SELECTED)).to_have_count(2)
        held: list[Route] = []
        page.route(_HOLD, lambda route: held.append(route))
        with page.expect_request(_HOLD):
            page.evaluate("() => { refreshZoneLimits(); }")
        page.locator("#zone-map [data-wall='y0'][data-zone='s'] .zv-fill").click()
        page.locator("#zone-panel-cancel").click()
        expect(page.locator(_SELECTED)).to_have_count(0)
        with page.expect_response(_HOLD):
            held[0].continue_()
        _release(held)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
        page.unroute(_HOLD)
        _settled(page)
        expect(page.locator("#zone-symmetry")).to_have_attribute("data-state", "paired")
        expect(page.locator(_SELECTED)).to_have_count(0)
        expect(page.locator("#zone-panel")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []


def test_leaving_a_face_while_a_click_waits_for_the_pairing_drops_the_late_click(tmp_path: Path, browser: Browser) -> None:
    """#1468 分區 P3 L2（#1272-c 同類）：一區都沒選，從右欄打開前牆的正視圖；限制檢查重問、回覆還在路上，這時點前牆 b
    （要等配對回來才知道對面是誰，先等著），接著按「← 回 3D」。回覆回來之後還是一區都沒選、面板沒開
    （修前關面時選取本來就是空的，不算清掉選取，晚到的那一下在已經關掉的面選上那一對、打開面板）。"""
    _prepare(tmp_path, ALL_CUTS, _design({"x0": ["b", "a"], "y0": ["s"], "yL": ["s"]}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        page.locator("#zone-face-row-x0").click()
        expect(page.locator("#zone-face-map")).to_be_visible()
        held: list[Route] = []
        page.route(_HOLD, lambda route: held.append(route))
        with page.expect_request(_HOLD):
            page.evaluate("() => { refreshZoneLimits(); }")
        page.locator("#zone-face-map [data-wall='x0'][data-zone='b'] .zv-fill").click()
        page.locator("#zone-face-back").click()
        expect(page.locator("#zone-face-map")).to_have_count(0)
        with page.expect_response(_HOLD):
            held[0].continue_()
        _release(held)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
        page.unroute(_HOLD)
        _settled(page)
        expect(page.locator("#zone-symmetry")).to_have_attribute("data-state", "paired")
        expect(page.locator(_SELECTED)).to_have_count(0)  # 一區都沒選（同檔 #1272-c 那題的讀法；selected 不是頁面上的全域）
        expect(page.locator("#zone-panel")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []


PANEL = "curve_panel"
_SHOW = "#zone-panel-show"


def _old_curve(url: str, body: object) -> bool:
    """這一筆改之前（剛背）那一份的曲線請求。"""
    return url.endswith("/api/material-curve") and isinstance(body, dict) and body.get("id") == PANEL and body.get("backing") == "rigid"


def test_a_material_rewritten_under_the_same_id_gets_a_new_curve_and_the_late_old_one_is_dropped(
        tmp_path: Path, browser: Browser) -> None:
    """#1247-a（Astra 補審 #1247 第 1 條）：區名考卷那間假房間，指定材料選一筆自編構造（剛背），它的曲線還在算（考卷扣著）；
    另一個分頁把同一個代號改成空氣背，回來重新打開方案、再選它：要照新的內容重算一次、畫新的（修前曲線快取只認代號，
    一直停在舊那一次）。舊的那一次之後才回來：不准蓋掉新的。曲線回覆是考卷編的（status failed 帶一句考卷的字，面板照寫那一句）。"""
    _prepare_named(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/{PANEL}", data=construction("rigid", id=PANEL, label="自編曲線板")).ok
        held: list[Route] = []

        def answer(route: Route) -> None:
            body = route.request.post_data_json
            if _old_curve(route.request.url, body):
                held.append(route)
            elif not isinstance(body, dict) or body.get("id") != PANEL:
                route.continue_()
            else:
                route.fulfill(json={"status": "failed", "message": "新版曲線（考卷）"})

        page.route("**/api/material-curve", answer)
        _open_overview(page)
        with page.expect_request(lambda request: _old_curve(request.url, request.post_data_json)):
            _click_zone(page, "yL/z3")
            pick_fixed_row(page, PANEL)
        expect(page.locator(_SHOW)).to_contain_text("計算吸音曲線中")
        assert page.request.put(f"{base}/api/materials/{PANEL}", data=construction("air", id=PANEL, label="自編曲線板")).ok
        page.locator("#zone-page-close").click()
        _open_overview(page)
        _click_zone(page, "yL/z3")
        pick_fixed_row(page, PANEL)
        expect(page.locator(_SHOW)).to_contain_text("新版曲線（考卷）")
        assert held  # 舊那一次還扣在考卷手上（修前快取停在它，第二次選根本不再問）
        with page.expect_event("requestfinished", lambda request: _old_curve(request.url, request.post_data_json)):
            for route in held:
                route.fulfill(json={"status": "failed", "message": "舊版曲線（考卷）"})
        # 重新選一次（面板照快取重畫）：快取裡是新的那一份，舊的那一次沒有寫進去。
        page.locator("#zone-panel-cancel").click()
        expect(page.locator("#zone-panel")).to_have_count(0)
        _click_zone(page, "yL/z3")
        pick_fixed_row(page, PANEL)
        expect(page.locator(_SHOW)).to_contain_text("新版曲線（考卷）")
        expect(page.locator(_SHOW)).not_to_contain_text("舊版曲線")
        assert watched.page_errors == []
