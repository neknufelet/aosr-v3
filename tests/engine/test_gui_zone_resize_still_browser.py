"""只在縮放把手上按一下、完全沒拖，不能改動任何框（#1468 補審 #1272 第 5 條）。

房間取自 zone-naming-sample（考卷自編），前牆 yL 上一對左右對稱的框 z1、z2。先用數字把 z1 寬改成 0.82（右緣 1.37，
不在 5 公分格上），再在右上角把手原地按下放開：修前放開時一律把右緣吸到格線、送出切牆，兩塊都變成 1.35 那一格。"""
from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import Browser

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_zone_elevation_browser import _cut_by
from tests.engine.test_gui_zone_mirror_draw_browser import FIRST, SECOND, _drawn, _room
from tests.engine.test_gui_zone_symmetry_browser import _settled


@pytest.mark.parametrize("jitter", [0, 1])  # 按著時手抖 1 像素也算點一下（同搬框那一把）
def test_pressing_the_resize_handle_without_moving_changes_nothing(tmp_path: Path, browser: Browser, jitter: int) -> None:
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        in_step(page, "#elevation-width").fill("0.82")
        _cut_by(page, "press:Enter")
        _settled(page)
        before = _drawn(page)
        assert before["z1"]["u_m"] == pytest.approx([0.55, 1.37]), before
        cuts: list[str] = []
        page.on("request", lambda request: cuts.append(request.url) if request.url.endswith("/api/zone-cut") else None)
        handle = page.locator(".mirror-resize").bounding_box()
        assert handle is not None
        centre = (handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2)
        page.mouse.move(*centre)
        page.mouse.down()
        if jitter:
            page.mouse.move(centre[0] + jitter, centre[1])
        page.mouse.up()
        _settled(page)
        assert cuts == []
        assert _drawn(page) == before
