"""房間改尺寸時分區跟著調的那一趟沒送成，同一個尺寸要有地方再送一次（#1468 補審 #1268 第 4 條）。

房間取自 zone-naming-sample（考卷自編）：房高 3.15 改成 3.2，讓 /api/zone-resize 第一次斷線。房間已經是 3.2、分區還停在
3.15；房間尺寸格再填一次 3.2 不算改動（不發 change），修前畫面只講「沒有調整」、沒有任何再送的入口。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import no_autosave, set_room, wait_autosaved
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _zones
from tests.engine.test_gui_zone_room_resize_browser import _files
from tests.engine.test_gui_zone_overview_browser import SAMPLE


def test_a_failed_zone_resize_can_be_sent_again_for_the_same_size(tmp_path: Path, browser: Browser) -> None:
    _files(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        no_autosave(page)
        tops = [cast(list[float], zone["v_m"])[1] for zone in _zones(page, "yL") if zone["area"] == "rectangle"]
        assert 3.15 in tops, tops
        page.route("**/api/zone-resize", lambda route: route.abort())
        set_room(page, "Lz", "3.2")
        page.wait_for_function("!pendingRoomResize()")
        note = in_step(page, "#elevation-note")
        expect(note).to_contain_text("分區尺寸沒有調整")
        page.unroute("**/api/zone-resize")
        # 之後點別的地方（換一面牆、點一塊框），提示列會換成別的話：再送的入口要跟著尺寸那一行留著，不能點一下就沒了。
        in_step(page, "#elevation-wall-y0").click()
        in_step(page, "#elevation-wall-yL").click()
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        line = in_step(page, "#elevation-size")
        expect(line).to_contain_text("分區尺寸沒有調整")
        retry: list[str] = []
        page.on("request", lambda request: retry.append(request.url) if request.url.endswith("/api/zone-resize") else None)
        line.get_by_role("button", name="再調一次").click()
        page.wait_for_function("!pendingRoomResize()")
        assert len(retry) == 1
        tops = [cast(list[float], zone["v_m"])[1] for zone in _zones(page, "yL") if zone["area"] == "rectangle"]
        assert 3.15 not in tops and 3.2 in tops, tops
        expect(line).not_to_contain_text("分區尺寸沒有調整")


def test_after_a_successful_retry_the_stuck_autosave_saves_again(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 agy 5a N2：調分區那一趟第一次斷線，房間已經是 3.2、分區還停在 3.15，自動存檔那一秒過不了圖面檢查、
    記成「沒存成」（同一份沒再改就不重送）。之後按「再調一次」成功、分區換成新座標，修前改動號碼沒動，自動存檔一直當成
    同一份跳過，檔案停在舊房間、頁底一直說還沒存。"""
    scheme_path, _design = _files(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        page.route("**/api/zone-resize", lambda route: route.abort())
        set_room(page, "Lz", "3.2")
        page.wait_for_function("!pendingRoomResize()")
        expect(in_step(page, "#elevation-note")).to_contain_text("分區尺寸沒有調整")
        page.wait_for_function("window.autosaveStuck() !== ''")  # 新房間配舊分區：自動存檔過不了圖面檢查、記成沒存成
        page.unroute("**/api/zone-resize")
        in_step(page, "#elevation-size").get_by_role("button", name="再調一次").click()
        page.wait_for_function("!pendingRoomResize()")
        wait_autosaved(page)
        saved = json.loads(scheme_path.read_text(encoding="utf-8"))
        assert saved["scene"]["room_m"]["Lz"] == 3.2
        tops = [zone["v_m"][1] for zone in saved["scene"]["surface_zones_by_wall"]["yL"] if zone["area"] == "rectangle"]
        assert 3.15 not in tops and 3.2 in tops, tops
