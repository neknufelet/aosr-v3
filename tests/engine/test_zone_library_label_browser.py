"""#1109 r1-2：材料庫有兩筆層一樣、只有散射不同的固定材料，選了第二筆，畫面與再套用都要認第二筆。"""
from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _click_zone, _prepare
from tests.engine.test_gui_zone_page_v2_browser import _open_zone

LOW = {"value": 0.12, "source": "考卷自編"}
HIGH = {"value": 0.73, "source": "考卷自編"}
ZONE = "() => scheme.scene.surface_zones_by_wall.yL.find(entry => entry.id === 'z1')"
LABEL = "() => { const zone = scheme.scene.surface_zones_by_wall.yL.find(entry => entry.id === 'z1');" \
        " return libraryLabel(zone.material, 'yL', 'z1')?.id ?? null; }"


def test_two_entries_differing_only_in_scattering_keep_the_one_picked(tmp_path: Path, browser: Browser) -> None:
    """修前照材料庫順序認第一筆：選了「試驗室板二」（散射 0.73），這一區的標籤與再開面板都當成「試驗室板一」，
    再按套用散射就被換成 0.12。現在照這一區帶的散射認回第二筆；再套用一次散射照舊 0.73；之後只改那一筆散射的出處文字，
    照數字照樣認回第二筆（審查補：出處只是記帳）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        low = construction("zone_wall", id="sample_board_a", label="試驗室板一") | {"scattering": LOW}
        high = construction("zone_wall", id="sample_board_b", label="試驗室板二") | {"scattering": HIGH}
        for item in (low, high):
            assert page.request.put(f"{base}/api/materials/{item['id']}", data=item).ok
        page.reload()
        _open_zone(page)
        page.locator("#zone-panel-mode-fixed").check()
        page.get_by_role("searchbox", name="找材料").fill("試驗室")
        page.locator("#zone-panel-material-sample_board_b").click()
        _apply(page)
        zone = page.evaluate(ZONE)
        assert zone["material"]["kind"] == "mounted_on_wall" and zone.get("scattering") == HIGH, zone
        assert page.evaluate(LABEL) == "sample_board_b"
        _click_zone(page, "yL/z1")
        # 再開面板，預選的要是第二筆（修前預選第一筆，按套用就送第一筆、散射換成 0.12）；沒改東西按套用不送請求。
        expect(page.locator("#zone-panel-material-sample_board_b")).to_have_attribute("aria-checked", "true")
        _apply(page)
        assert page.evaluate(ZONE).get("scattering") == HIGH
        assert page.evaluate(LABEL) == "sample_board_b"
        # 只改第二筆散射的出處文字（數字不變）：這一區帶的還是舊出處，照數字照樣認回第二筆。
        renamed = high | {"scattering": HIGH | {"source": "考卷自編（改過出處）"}}
        assert page.request.put(f"{base}/api/materials/{high['id']}", data=renamed).ok
        page.evaluate("async () => { await loadZoneLibrary(); }")
        assert page.evaluate("() => libraryEntry('sample_board_b').scattering.source") == "考卷自編（改過出處）"
        assert page.evaluate(LABEL) == "sample_board_b"
        assert watched.page_errors == []
