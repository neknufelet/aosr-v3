"""拖框時的鏡像預覽跟放開後的結果要對得上（#1468 補審 #1275 第 4、5、8 條）。

房間取自 zone-naming-sample（考卷自編），前牆 yL 寬 5.2、高 3.15，喇叭與座位對齊在軸上。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_zone_elevation_browser import _ready_pixel
from tests.engine.test_gui_zone_mirror_draw_browser import H, W, _room
from tests.engine.test_gui_zone_mirror_refused_browser import RIGHT_END, RIGHT_START, _top


def test_a_verdict_that_arrives_mid_drag_still_brings_the_mirror_preview(tmp_path: Path, browser: Browser) -> None:
    """第 5 條：上一個改動的限制判決還在路上就開始拖，拖到越界處停住；判決回來後不再動滑鼠，也要問一次預覽、畫出「放不下」。
    修前沒有最新的對稱軸就直接返回、不記落點，判決回來也不補問，要再動一下滑鼠才有。"""
    with _room(tmp_path, browser) as page:
        _top(page)
        pixel = _ready_pixel(page, W, H)
        held: list[Route] = []
        checks: list[str] = []
        page.on("request", lambda request: checks.append(request.url) if request.url.endswith("/api/zone-mirror-check") else None)
        page.route("**/api/zone-limits", lambda route: held.append(route))
        page.evaluate("void refreshZoneLimits()")
        page.wait_for_function("!zoneLimitsFresh()")
        page.mouse.move(*pixel(RIGHT_START))
        page.mouse.down()
        page.mouse.move(*pixel(RIGHT_END), steps=6)
        while not held:
            page.wait_for_timeout(20)
        assert checks == []
        page.unroute("**/api/zone-limits")
        held[0].continue_()
        page.wait_for_function("zoneLimitsFresh()")
        expect(page.locator(".mirror-preview")).to_contain_text("放不下")
        assert len(checks) == 1
        with page.expect_response("**/api/zone-cut"):
            page.mouse.up()
