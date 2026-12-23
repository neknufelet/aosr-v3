"""真瀏覽器考「這間房貼什麼」那一頁的晚到回覆（#1468 分區 P3）：使用者已經往下做了，前面那一下的回覆才回來，
不准把畫面推回去。

資料全是考卷自己編的：左右對稱考卷那間假房間（``_zone_symmetry_room``，5.0 × 4.0 × 2.7 m，前牆 x0）、區名考卷那間假房間
（``_zone_naming_room``）與考卷自編的構造（``_construction_cases``）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Route, expect
from pydantic import TypeAdapter

from aosr.gui.zone_design import DesignSettings, write_design
from aosr.materials.library import LibraryEntry, dump_user_library, fixed_surface
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import pick_fixed_row
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_zone_overview_tasks_browser import _SELECTED as _SELECTED_IDS
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _open_overview, _prepare as _prepare_named
from tests.engine.test_gui_zone_symmetry_browser import ALL_CUTS, _design, _open_page, _prepare, _settled
from tests.engine._input_step import in_step
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._zone_naming_room import ZONE_NAMING_LIBRARY
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME as SYMMETRY, symmetry_document
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write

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
    （要等配對回來才知道對面是誰，先等著），接著按「全部」回 3D。回覆回來之後還是一區都沒選、面板沒開
    （修前關面時選取本來就是空的，不算清掉選取，晚到的那一下在已經關掉的面選上那一對、打開面板）。"""
    _prepare(tmp_path, ALL_CUTS, _design({"x0": ["b", "a"], "y0": ["s"], "yL": ["s"]}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        page.locator("#zone-list-by-wall").click()
        page.locator("#zone-face-row-x0").click()
        expect(page.locator("#zone-face-map")).to_be_visible()
        held: list[Route] = []
        page.route(_HOLD, lambda route: held.append(route))
        with page.expect_request(_HOLD):
            page.evaluate("() => { refreshZoneLimits(); }")
        page.locator("#zone-face-map [data-wall='x0'][data-zone='b'] .zv-fill").click()
        page.locator("#zone-tab-all").click()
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


def test_the_panel_whole_face_link_waits_for_the_verdict_before_leaving_out_a_designed_window(
        tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 Astra M6：右欄「選區明細」裡那一條「改選…整面」跟牆圖上的「選整面」同一件事，也要等限制檢查回來、
    認出設計器做的窗之後再算整面。左右對稱關著（這一題不考配對）。判決還在路上時點前牆 b、展開「選區明細」按「改選…整面」，
    再放行判決：選到的不准有那一扇窗 a（修前那一條用畫右欄那一刻的整面清單，那時還認不出窗，就把它選進去、套用時一起換掉）。"""
    window_doc = construction("air", "door_window", id="studio_window", label="自編隔音窗")
    surface = fixed_surface(TypeAdapter(LibraryEntry).validate_python(window_doc))
    assert surface is not None
    document = symmetry_document({"x0": FRONT_PAIR})
    scene = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])
    next(zone for zone in scene["surface_zones_by_wall"]["x0"] if zone.get("id") == "a")["material"] = surface.model_dump(mode="json")
    _write(tmp_path, document)
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    (tmp_path / "materials.json").write_text(dump_user_library(adapter.validate_python(
        [*ZONE_NAMING_LIBRARY, *SAMPLE_USER_ENTRIES, window_doc])), encoding="utf-8")
    (tmp_path / "designs").mkdir(exist_ok=True)
    write_design(tmp_path, DesignSettings.model_validate({
        "scheme_id": SYMMETRY, "schema_version": "aosr.zone_design.v1", "left_right_symmetry": "off",
        "zones": {"x0": {"a": {"mode": "fixed", "picked_entry": "studio_window"}}}}), Scheme.model_validate(document))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        held: list[Route] = []
        page.route(_HOLD, lambda route: held.append(route))   # 打開之後的判決一直卡在路上
        _open_scheme(page, SYMMETRY, checks_held=True)
        in_step(page, "#zone-page-open").click()
        assert page.evaluate("zoneLimitsFresh()") is False
        page.locator("#zone-map [data-wall='x0'][data-zone='b'] .zv-fill").click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/b")
        page.locator("#zone-panel-zones > summary").click()
        page.locator("#zone-panel-whole").click()
        _release(held)   # 扣著的先放行，再拿掉攔截：攔截一直開著，拿掉不會順手放行（test_gui_browser._open）
        page.unroute(_HOLD)   # 之後的照常放行
        _settled(page)
        expect(page.locator(_SELECTED).nth(1)).to_be_attached()
        picked = set(cast(list[str], page.evaluate(_SELECTED_IDS)))
        assert "x0/b" in picked and all(zone.startswith("x0/") for zone in picked), picked
        assert "x0/a" not in picked, f"判決還沒回來時按右欄「改選整面」，把設計器做的窗選進去了：{picked}"
        assert watched.page_errors == []
