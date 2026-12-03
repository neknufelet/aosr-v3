"""02 平面圖照房間真的形狀畫、照真的形狀判周圍點出界（主線審查第一步第 34 條）。

方案是考卷自編的（``flow_project`` 的書架腳架方案，6 × 4 × 3 m、前牆 x0），加一張平面（``scene.plan``，非長方形房間的地板）：
後左角切一刀，沿後牆、沿側牆各 2 m，地板只剩五個角 (0,0)、(4,0)、(6,2)、(6,4)、(0,4)。周圍點放在 (4.9, 0.3)，在外框裡、
在切掉的那一角裡——搜尋判它「座位越界」；修前平面圖照外框畫長方形、周圍點畫成在房內，圖上合法的位置實際在房外。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_start_ia02_browser import _data, _no_mode

_NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
_PLAN = {"front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
         "right": {"front_inset_m": 0.0, "back_inset_m": 0.0}, "front_left": _NO_CUT, "front_right": _NO_CUT,
         "back_left": {"along_end_m": 2.0, "along_side_m": 2.0}, "back_right": _NO_CUT}
_ROOM = (6.0, 4.0)


def _cut_corner(data_dir: Path) -> Path:
    path = data_dir / "schemes" / f"{NAME}.json"
    document = cast(Record, json.loads(path.read_text(encoding="utf-8")))
    cast(Record, document["scene"])["plan"] = _PLAN
    for point in cast(list[Record], cast(Record, document["receiver_set"])["points"]):
        if point["role"] == "surrounding":
            point["position_m"] = [4.9, 0.3, 1.2]
    path.write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def _metres(points: str) -> list[list[float]]:
    """平面圖上房間外框的角（畫面座標）換回公尺：外框貼著 x、y 兩軸的最小、最大，照這個比例換。"""
    xy = [[float(value) for value in pair.split(",")] for pair in points.split()]
    left, right = min(x for x, _ in xy), max(x for x, _ in xy)
    top = min(y for _, y in xy)
    scale = (right - left) / _ROOM[0]
    return [[(x - left) / scale, _ROOM[1] - (y - top) / scale] for x, y in xy]


def test_a_cut_corner_room_is_drawn_and_judged_by_its_own_outline(browser: Browser, tmp_path: Path) -> None:
    """切掉後左角的房間：平面圖外框照五個角畫（不是長方形），周圍點在切掉的那一角裡要標紅、右欄講它會跑出房間。"""
    data_dir = _cut_corner(_no_mode(_data(tmp_path)))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#ss-plan polygon.room")).to_have_count(1)
        points = page.locator("#ss-plan polygon.room").get_attribute("points")
        assert points is not None
        assert _metres(points) == [pytest.approx(corner) for corner in ([0, 0], [4, 0], [6, 2], [6, 4], [0, 4])]
        expect(page.locator("#ss-plan circle.around")).to_have_count(1)
        expect(page.locator("#ss-plan circle.around.out")).to_have_count(1)
        expect(page.locator("#around-message")).to_have_text("左那一點會跑出房間")
        _clean(page, watched.page_errors + watched.console_errors)
