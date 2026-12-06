"""只在縮放把手上按一下、完全沒拖，不能改動任何框（#1468 補審 #1272 第 5 條）。

房間取自 zone-naming-sample（考卷自編），前牆 yL 上一對左右對稱的框 z1、z2。先用數字把 z1 寬改成 0.82（右緣 1.37，
不在 5 公分格上），再在右上角把手原地按下放開：修前放開時一律把右緣吸到格線、送出切牆，兩塊都變成 1.35 那一格。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser

from aosr.gui.zone_edit import CutBox
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_zone_elevation_browser import _cut_by
from tests.engine.test_gui_zone_mirror_draw_browser import FIRST, H, SECOND, W, _drawn, _room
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


def test_dragging_the_handle_straight_down_changes_only_the_height(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 Astra 5a M10：上面另有一框 z2（從牆邊到比 z1 右緣多 10 公分，在吸附距離內；高度不相交）。
    拉 z1 右上角的把手只往下拉（只改高度），修前放開時四條邊都拿去吸，沒動的那一條直立邊被吸到 z2 的邊、框變寬 10 公分；
    要像打數字改框那樣，只吸這一次改到的邊（elevation.js 的 editSelected）。z2 從牆邊起，補滿之後沒有窄條（不然開頁那一刀就被擋）。"""
    above = CutBox(id="z2", u_m=(0.0, 1.45), v_m=(2.2, 3.15))
    with _room(tmp_path, browser, (FIRST, above)) as page:
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        _settled(page)
        before = _drawn(page)
        assert before["z1"]["u_m"] == pytest.approx([0.55, 1.35]) and before["z1"]["v_m"] == pytest.approx([0.0, 1.8]), before
        frame = page.locator("#elevation-frame").bounding_box()
        handle = page.locator(".mirror-resize").bounding_box()
        assert frame is not None and handle is not None
        centre = (handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2)
        lower = 0.3 / H * frame["height"]  # 往下 30 公分（畫面座標：上緣 1.8 → 1.5）
        page.mouse.move(*centre)
        page.mouse.down()
        page.mouse.move(centre[0], centre[1] + lower, steps=6)
        with page.expect_response("**/api/zone-cut") as response:
            page.mouse.up()
        assert response.value.ok, response.value.text()
        _settled(page)
        after = _drawn(page)
        assert after["z1"]["u_m"] == pytest.approx([0.55, 1.35]), after
        assert after["z1"]["v_m"] == pytest.approx([0.0, 1.5]), after


def test_dragging_straight_down_keeps_an_off_grid_width(tmp_path: Path, browser: Browser) -> None:
    """唯讀審查（#1468 M10 沒修完整）：右緣 1.37 不在 5 公分格上，只往下拉時水平座標先被吸成 1.35、跟原值差 2 公分，
    修前被當成「右緣也動了」，寬度跟著被改（0.82 變 0.80）。沒動的方向要用原框的值，不吸格、不吸鄰框。"""
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        in_step(page, "#elevation-width").fill("0.82")
        _cut_by(page, "press:Enter")
        _settled(page)
        before = _drawn(page)
        assert before["z1"]["u_m"] == pytest.approx([0.55, 1.37]), before
        bottom, top = cast(list[float], before["z1"]["v_m"])
        frame = page.locator("#elevation-frame").bounding_box()
        handle = page.locator(".mirror-resize").bounding_box()
        assert frame is not None and handle is not None
        centre = (handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2)
        lower = 0.3 / H * frame["height"]  # 往下 30 公分（畫面座標：上緣原值 − 0.3）
        page.mouse.move(*centre)
        page.mouse.down()
        page.mouse.move(centre[0], centre[1] + lower, steps=6)
        with page.expect_response("**/api/zone-cut") as response:
            page.mouse.up()
        assert response.value.ok, response.value.text()
        _settled(page)
        after = _drawn(page)
        assert after["z1"]["u_m"] == pytest.approx([0.55, 1.37]), after
        assert after["z1"]["v_m"] == pytest.approx([bottom, top - 0.3]), after


def test_dragging_down_with_a_small_sideways_drift_keeps_an_off_grid_width(tmp_path: Path, browser: Browser) -> None:
    """真人用滑鼠往下拉，水平一定會飄一兩個像素：右緣 1.37 不在格線上，往左飄 1 公分（1.36）還在 1.35 那一格（1.325～1.375），
    不算使用者要改右緣。修前（737a6a6f0）拿 1e-6 公尺當「有沒有動」的判準，飄 1 公分就被當成右緣也動了、右緣被吸到 1.35。"""
    with _room(tmp_path, browser, (FIRST, SECOND)) as page:
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        in_step(page, "#elevation-width").fill("0.82")
        _cut_by(page, "press:Enter")
        _settled(page)
        before = _drawn(page)
        assert before["z1"]["u_m"] == pytest.approx([0.55, 1.37]), before
        bottom, top = cast(list[float], before["z1"]["v_m"])
        frame = page.locator("#elevation-frame").bounding_box()
        handle = page.locator(".mirror-resize").bounding_box()
        assert frame is not None and handle is not None
        centre = (handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2)
        lower = 0.3 / H * frame["height"]  # 往下 30 公分（畫面座標：上緣原值 − 0.3）
        drift = 0.01 / W * frame["width"]  # 往左飄 1 公分：1.37 → 1.36，還在 1.35 那一格，不跨格
        page.mouse.move(*centre)
        page.mouse.down()
        page.mouse.move(centre[0] - drift, centre[1] + lower, steps=6)
        with page.expect_response("**/api/zone-cut") as response:
            page.mouse.up()
        assert response.value.ok, response.value.text()
        _settled(page)
        after = _drawn(page)
        assert after["z1"]["u_m"] == pytest.approx([0.55, 1.37]), after
        assert after["z1"]["v_m"] == pytest.approx([bottom, top - 0.3]), after


def test_dragging_straight_right_keeps_an_off_grid_height(tmp_path: Path, browser: Browser) -> None:
    """同一條反過來：上緣 2.37 不在 5 公分格上，只往右拉時垂直座標先被吸成 2.35、跟原值差 2 公分，
    修前被當成「上緣也動了」，高度跟著被改。往右 30 公分：右緣 1.35 → 1.65（落在格線上）。
    這間房只有 z1 沒有鏡像鄰框：上緣 2.37 離牆頂 3.15 有 0.78、離牆底 0 有 2.37，都超過吸附距離 0.2，不會被吸走
    （有鏡像鄰框時那個框的上緣也是 2.37，吸附會把 2.35 拉回 2.37，缺陷被鄰框遮掉）。"""
    with _room(tmp_path, browser, (FIRST,)) as page:
        in_step(page, "#elevation [data-zone-id=z1] > rect").click()
        in_step(page, "#elevation-height").fill("2.37")
        _cut_by(page, "press:Enter")
        _settled(page)
        before = _drawn(page)
        assert before["z1"]["v_m"] == pytest.approx([0.0, 2.37]), before
        frame = page.locator("#elevation-frame").bounding_box()
        handle = page.locator(".mirror-resize").bounding_box()
        assert frame is not None and handle is not None
        centre = (handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2)
        right = 0.3 / W * frame["width"]  # 往右 30 公分（右緣 1.35 → 1.65）
        page.mouse.move(*centre)
        page.mouse.down()
        page.mouse.move(centre[0] + right, centre[1], steps=6)
        with page.expect_response("**/api/zone-cut") as response:
            page.mouse.up()
        assert response.value.ok, response.value.text()
        _settled(page)
        after = _drawn(page)
        assert after["z1"]["v_m"] == pytest.approx([0.0, 2.37]), after
        assert after["z1"]["u_m"] == pytest.approx([0.55, 1.65]), after
