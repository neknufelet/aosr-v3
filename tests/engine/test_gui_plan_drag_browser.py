"""01 圖上拖喇叭與主位（#1342 設計稿 IA01）真網頁：平面圖拖一支喇叭，另一支照房間中線鏡像跟著動；主位只沿中線前後動；
側面圖拖喇叭，兩支一起換高度。放開後「座標輸入」那幾格與方案都是拖到的公尺數（到公分）。

房間是 _furniture_cases 手定的（長 7、寬 6、高 3.2；喇叭靠 x 起點牆，y＝2 與 4，中線 y＝3）；答案照考卷自己算的鏡像。"""
from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page

from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write

SCREEN = """([id, u, v]) => {
  const svg = document.getElementById(id), map = JSON.parse(svg.dataset.map);
  const point = new DOMPoint(map.left + (u - map.u0) * map.scale, map.base - (v - map.v0) * map.scale).matrixTransform(svg.getScreenCTM());
  return [point.x, point.y];
}"""


def _drag(page: Page, view: str, start: tuple[float, float], end: tuple[float, float]) -> None:
    page.locator(f"#view-{view}").click()
    page.wait_for_function("id => document.getElementById(id).dataset.map", arg=view)
    x0, y0 = page.evaluate(SCREEN, [view, *start])
    x1, y1 = page.evaluate(SCREEN, [view, *end])
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move((x0 + x1) / 2, (y0 + y1) / 2, steps=4)
    page.mouse.move(x1, y1, steps=4)
    page.mouse.up()
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")


def _value(page: Page, field: str) -> float:
    return float(page.locator(f"#{field}").input_value())


def test_dragging_keeps_the_speakers_mirrored_and_the_seat_on_the_centre_line(tmp_path: Path, browser: Browser) -> None:
    document = _room(ROOM)
    _write(tmp_path, document)
    speakers = document["speakers"]
    assert isinstance(speakers, dict)
    left = speakers["left"]
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        primary = page.evaluate("scheme.receiver_set.points.find(point => point.role === 'primary').receiver_id")
        width = 6.0
        # 左喇叭往前牆外側挪：x 1 → 1.4、y 往牆邊挪 0.5。
        moved_y = left["y"] + (0.5 if left["y"] > width / 2 else -0.5)
        _drag(page, "plan-xy", (left["x"], left["y"]), (1.4, moved_y))
        assert _value(page, "speaker-left-x") == pytest.approx(1.4, abs=0.011)
        assert _value(page, "speaker-left-y") == pytest.approx(moved_y, abs=0.011)
        assert _value(page, "speaker-right-x") == _value(page, "speaker-left-x")
        assert _value(page, "speaker-right-y") == pytest.approx(width - _value(page, "speaker-left-y"), abs=1e-9)
        # 主位往後拖、順便往旁邊拉：只有前後動，左右留在中線。
        _drag(page, "plan-xy", (3.0, 3.0), (3.8, 3.7))
        assert _value(page, f"receiver-{primary}-x") == pytest.approx(3.8, abs=0.011)
        assert _value(page, f"receiver-{primary}-y") == pytest.approx(width / 2)
        # 側面圖拖右喇叭往上：兩支一起換高度。
        right_x, right_z = _value(page, "speaker-right-x"), _value(page, "speaker-right-z")
        _drag(page, "plan-xz", (right_x, right_z), (right_x, right_z + 0.3))
        assert _value(page, "speaker-left-z") == _value(page, "speaker-right-z") == pytest.approx(right_z + 0.3, abs=0.011)
        _assert_quiet(watched)
