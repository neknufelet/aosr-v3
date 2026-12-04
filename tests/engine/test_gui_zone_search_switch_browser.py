"""Astra 補審 #1268 第 4 條（12-01）：在 A 按「開始挑材料」，等限制判決的時候換開了 B；修前判決回來就存 B、跳 B 的搜尋頁
（還沒開跑，但人以為在挑 A）。現在按下那一刻記開著的是哪一份，等完換了就不存不跳、照講。
房間是考卷自己編的 109 號房（_surface_zone_cases），伺服器是考卷自己起的。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Request, Route

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release, _until_held
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_modes_browser import _write_room109_design

A, B = "room109", "room110"


def test_switching_rooms_while_the_search_press_waits_does_not_send_the_other_room(tmp_path: Path, browser: Browser) -> None:
    _write_room109_design(tmp_path, {"zones": {}})
    _write(tmp_path, room109_document(B))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, A)
        page.wait_for_function("zoneLimitsGeneration > 0 && zoneLimitsShown === zoneLimitsGeneration && !inputBusy")
        held: list[Route] = []
        page.route("**/api/zone-limits", lambda route: held.append(route), times=1)
        puts: list[str] = []

        def sent(request: Request) -> None:
            if request.method == "PUT":
                puts.append(request.url)

        page.on("request", sent)
        page.evaluate("() => { refreshZoneLimits(); window.searchPress = sendToSearch(); }")
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(25)
        assert held, "限制判決沒有送出去"
        page.evaluate(f"openScheme('{B}')")
        page.wait_for_function(f"openedId === '{B}' && !inputBusy")
        held[0].continue_()
        page.evaluate("() => window.searchPress")
        page.wait_for_timeout(300)
        assert "/gradient" not in page.url, "在 A 按的，跳去 B 的搜尋頁"
        assert puts == [], puts
        assert watched.page_errors == []


def test_a_search_page_that_answers_too_late_no_longer_takes_the_page_away(tmp_path: Path, browser: Browser) -> None:
    """Astra 補審 #1196-2：存好跳搜尋頁，搜尋頁超過等待時間才回；修前計時器放開鎖讓人接著改，跳頁卻沒取消，
    慢到的搜尋頁還是把頁面帶走（人以為留在原頁改，搜尋讀的是先前存的那一份）。現在超時先取消跳頁。"""
    _write_room109_design(tmp_path, {"zones": {}})
    with _serve(tmp_path) as base, _open(browser, base, fake_clock=True) as watched:
        page = watched.page
        _open_scheme(page, A)
        held: list[Route] = []
        page.route("**/gradient?*", lambda route: held.append(route), times=1)
        page.evaluate(f"() => {{ window.leaving = leaveForSearch('/gradient?scheme={A}'); }}")
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(25)
        assert held, "沒有送出跳頁"
        page.clock.run_for(10_500)
        page.evaluate("() => window.leaving")
        try:
            held[0].continue_()
        except Exception:  # 跳頁已取消：瀏覽器那一頭的請求不在了
            pass
        page.wait_for_timeout(500)
        assert "/gradient" not in page.url, "超時放開了鎖，慢到的搜尋頁還是把頁面帶走"
        assert watched.page_errors == []


def test_a_late_autosave_reply_from_the_old_room_does_not_mark_the_new_room_saved(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 agy 工作筆記第 1 條：A 改了做法（關掉左右對稱），自動存檔送出去、考卷扣著回覆；這時換開 B（考卷直接叫頂列打開別間
    用的同一支 openScheme），再放行 A 的回覆。A 的回覆只准記在 A 身上：「做法存好了」那一下（zoneDesignWritten → zonePageSaved）
    只准發生在 A 還開著的時候，不准在已經換成 B 之後才發生（審查說修前先記「存好了」才比方案換了沒，晚到的回覆把 B 記成存好）。
    考卷把 zonePageSaved 包一層，記下每次叫它時開著的是第幾份做法。"""
    _write_room109_design(tmp_path, {"zones": {}})
    _write(tmp_path, room109_document(B))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, A)
        page.wait_for_function("zoneLimitsGeneration > 0 && zoneLimitsShown === zoneLimitsGeneration && !inputBusy")
        page.evaluate("""() => { window.savedAt = []; const saved = window.zonePageSaved;
            window.zonePageSaved = mark => { window.savedAt.push(zoneDesignGeneration); return saved(mark); }; }""")
        generation = page.evaluate("zoneDesignGeneration")
        held: list[Route] = []
        page.route(f"**/api/schemes/{A}", lambda route: held.append(route) if route.request.method == "PUT" else route.continue_())
        page.evaluate("window.zoneSymmetry.set(false)")
        _until_held(page, held, "A 的自動存檔應該扣在路上")
        page.evaluate(f"() => {{ void openScheme('{B}'); }}")
        page.wait_for_timeout(300)
        _release(held)  # 先放行、再拿掉攔截（#1307）
        page.unroute(f"**/api/schemes/{A}")
        page.wait_for_function(f"openedId === '{B}' && !inputBusy && !document.querySelector('main').inert")
        page.wait_for_timeout(500)
        written = page.evaluate("window.savedAt")
        assert written and all(at == generation for at in written), f"A 的存檔回覆在換成 B 之後才記「存好了」：A 是第 {generation} 份，記在 {written}"
        assert watched.page_errors == []
