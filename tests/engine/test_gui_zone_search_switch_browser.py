"""Astra 補審 #1268 第 4 條（12-01）：在 A 按「開始挑材料」，等限制判決的時候換開了 B；修前判決回來就存 B、跳 B 的搜尋頁
（還沒開跑，但人以為在挑 A）。現在按下那一刻記開著的是哪一份，等完換了就不存不跳、照講。
房間是考卷自己編的 109 號房（_surface_zone_cases），伺服器是考卷自己起的。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Request, Route

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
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
    """逐塊審主線第五步 agy 工作筆記第 1 條：A 的存檔回覆在換開 B 之後才到，不准把 B 記成「做法存好了」。

    審查補（這一版）：上一版用「扣住 A 的自動存檔 → openScheme(B) → 放行」製造不出那個情境——openScheme 會先等自動存檔，
    A 的回覆在換方案之前就到，舊順序（先記「存好了」才比方案換了沒）也一樣綠。所以這一版自己控制順序：
    A 按下存檔那一刻取得存檔完成的回呼（prepareZoneDesignSave），換上 B 的做法狀態（applyZoneDesign，openScheme 用的同一支），
    再執行 A 的回呼。「做法存好了」那一下（zoneDesignWritten → zonePageSaved）在換成 B 之後一次都不准發生，B 的做法仍是沒存。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})  # A 存過做法：存檔走真的那一條（回呼才會比方案換了沒）
    _write(tmp_path, room109_document(B))
    (tmp_path / "designs" / f"{B}.json").write_text(
        json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": B, "zones": {}}), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, A)
        page.wait_for_function("zoneLimitsGeneration > 0 && zoneLimitsShown === zoneLimitsGeneration && !inputBusy")
        page.evaluate("""() => { window.savedAt = []; const saved = window.zonePageSaved;
            window.zonePageSaved = mark => { window.savedAt.push(zoneDesignGeneration); return saved(mark); }; }""")
        late = page.evaluate("""async ([oldName, newName]) => {
            const save = prepareZoneDesignSave(oldName);  // A 按下存檔那一刻：這一份回呼只認 A 的世代
            const payload = save.payload();
            if (!payload || !payload.settings) throw new Error("考卷沒走到真的存檔那一條（回呼是空的），這一題咬不到東西");
            const before = zoneDesignGeneration;
            applyZoneDesign(await fetchZoneDesign(newName));  // 換開 B：openScheme 用的同一支
            const after = zoneDesignGeneration;
            save.finish({zone_design: {version: 1}});  // A 的回覆這時才到
            return {before, after, savedAt: window.savedAt.slice(), saved: zoneDesignSaved};
        }""", [A, B])
        assert late["after"] == late["before"] + 1, f"考卷沒真的換上 B 的做法：{late}"
        assert late["savedAt"] == [], f"A 的存檔回覆在換成 B 之後才記「存好了」：A 是第 {late['before']} 份，記在 {late['savedAt']}"
        assert late["saved"] is False, f"晚到的回覆把 B 的做法記成存好了：{late}"
        assert watched.page_errors == []
