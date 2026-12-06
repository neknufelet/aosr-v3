"""02 平面圖的座位範圍框要畫在搜尋真的會放座位的地方（逐塊審主線第一步 #6，兩輪）。

搜尋把喇叭與主位放在「前牆正中＋中軸偏移」那一條線上（``search.layout.place``）；修前座位框照方案現在的主位橫向位置畫，
中軸偏移了 0.8 m，喇叭框跟著偏、座位框留在原處，照圖畫禁區會畫錯地方。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_ia02_browser import _data, _no_mode


def _centre(page: Page, selector: str) -> tuple[float, float]:
    points = page.locator(selector).get_attribute("points")
    assert points is not None
    xy = [tuple(float(value) for value in pair.split(",")) for pair in points.split()]
    return sum(x for x, _ in xy) / len(xy), sum(y for _, y in xy) / len(xy)


def test_the_seat_range_follows_the_axis_offset_like_the_speaker_ranges(browser: Browser, tmp_path: Path) -> None:
    data_dir = _no_mode(_data(tmp_path))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#ss-plan polygon.seat-range")).to_have_count(1)
        on_tab(page, "#axis-offset").fill("0.8")
        on_tab(page, "#axis-offset").dispatch_event("input")
        on_tab(page, "#axis-offset").dispatch_event("change")
        page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
        left, right = _centre(page, "#ss-plan polygon.range:not(.mirror):not(.seat-range)"), _centre(page, "#ss-plan polygon.range.mirror")
        seat = _centre(page, "#ss-plan polygon.seat-range")
        # 兩支喇叭框分開的那一個方向就是沿前牆（橫向）；兩框的正中＝搜尋的中軸，座位框要在同一條線上。
        lateral = 0 if abs(left[0] - right[0]) > abs(left[1] - right[1]) else 1
        axis = (left[lateral] + right[lateral]) / 2
        assert abs(seat[lateral] - axis) < 0.5, (seat, left, right)
        _clean(page, watched.page_errors + watched.console_errors)
