"""#1999：03 開頁時 /api/zone-limits 的面名還沒回來，右欄每一面那幾列不准先排出地板、也不准先給點（手快會點錯面）。

扣住限制判決的回覆（不靠機器快慢碰運氣）：扣著的時候看右欄，放行之後再看一次。放行不拿掉攔截（``_open`` 註解：
拿掉最後一條 route 時雲端瀏覽器會卡住剛發出的請求），改成同一條攔截之後的請求直接放行。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine._input_page_steps import open_example_scheme, open_zone_page
from tests.engine.test_gui_browser import _open, _serve, browser as browser


def test_face_rows_wait_for_the_face_names_and_never_start_with_the_floor(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_zone_page(page)
        held: list[Route] = []
        holding = [True]

        def hold(route: Route) -> None:
            if holding[0]:
                held.append(route)
            else:
                route.continue_()

        page.route("**/api/zone-limits", hold)
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("#zone-map")).to_be_visible()
        page.locator("#zone-list-by-wall").click()
        expect(page.locator("#zone-slot button.zv-face-row")).to_have_count(6)
        assert held, "限制判決應該還扣著"
        rows = page.locator("#zone-slot button.zv-face-row")
        before = rows.locator(".zv-face-name").all_text_contents()
        assert "地板" not in before[0], before
        assert before[-2:] == ["地板", "天花"] or before[-2:] == ["E 地板", "F 天花"], before
        # 扣著的時候每一列都還不能點：點下去不會打開任何一面。
        for index in range(6):
            expect(rows.nth(index)).to_be_disabled()
        rows.first.click(force=True)
        expect(page.locator("#zone-face-map")).to_have_count(0)
        holding[0] = False
        for route in held:
            route.continue_()
        expect(rows.first).to_be_enabled()
        expect(rows.first.locator(".zv-face-name")).to_have_text("A 前牆")
        expect(rows.locator(".zv-face-name")).to_have_text(["A 前牆", "B 右牆", "C 後牆", "D 左牆", "E 地板", "F 天花"])
        rows.first.click()
        expect(page.locator("#zone-face-map")).to_have_attribute("aria-label", "前牆正視")
        assert watched.page_errors == []
