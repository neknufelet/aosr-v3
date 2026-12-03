"""老闆 12-04「中間哪五顆球是甚麼」：02 平面圖上周圍點（主位四周拿來評聽音區的六個試聽點）整組畫在主位前面一大段。
圖沒畫錯，是方案裡存的周圍點整組不在主位旁邊（12-01 以前改主位時周圍點不跟著走留下的；搜尋照存的位移擺，聽音區量的就是那一塊）。
02 要講出來、給一顆鈕把整組搬回主位旁邊（彼此間距不變）；本來就圍著主位的不講。

方案是考卷自編的書架腳架方案（flow_project，不是老闆的房間）：前牆 x0、面向 −x，主位 (3.2, 2.0, 1.2)，
周圍點換成前後左右上下各 0.1 m 的十字。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_start_ia02_browser import _data

PRIMARY = (3.2, 2.0, 1.2)
# 面向 −x（前牆 x0）：前＝−x、後＝+x、左＝−y、右＝+y。
CROSS = {"front": (-0.1, 0.0, 0.0), "back": (0.1, 0.0, 0.0), "left": (0.0, -0.1, 0.0),
         "right": (0.0, 0.1, 0.0), "up": (0.0, 0.0, 0.1), "down": (0.0, 0.0, -0.1)}
# 整組往前牆 1.58 m、往左 0.1075 m（老闆那一份的形狀，數字是這裡自編的）。
AWAY = (-1.58, -0.1075, 0.0)


def _cross(data_dir: Path, shift: tuple[float, float, float]) -> Path:
    path = data_dir / "schemes" / f"{NAME}.json"
    document = cast(Record, json.loads(path.read_text(encoding="utf-8")))
    points: list[Record] = [{"receiver_id": "main", "role": "primary", "position_m": list(PRIMARY), "importance": 1.0}]
    for name, offset in CROSS.items():
        points.append({"receiver_id": name, "role": "surrounding", "importance": 1.0, "direction_relative_to_primary": name,
                       "position_m": [round(p + o + s, 6) for p, o, s in zip(PRIMARY, offset, shift, strict=True)]})
    document["receiver_set"] = {"points": points}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _stored(path: Path) -> dict[str, list[float]]:
    document = cast(Record, json.loads(path.read_text(encoding="utf-8")))
    return {cast(str, point["receiver_id"]): cast(list[float], point["position_m"])
            for point in cast(list[Record], cast(Record, document["receiver_set"])["points"])}


def test_points_away_from_the_seat_are_named_and_one_click_brings_them_back(browser: Browser, tmp_path: Path) -> None:
    path = _cross(_data(tmp_path), AWAY)
    with _serve(path.parent.parent, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        away = page.locator("#around-away")
        expect(away).to_be_visible()
        expect(away).to_contain_text("周圍點不在主位旁邊")
        expect(away).to_contain_text("1.6 m")
        page.click("#around-back")
        page.wait_for_function("window.searchFacts()?.surrounding_m?.every((item) => Math.max(...item.offset_m.map(Math.abs)) < 0.1 + 1e-9)")
        expect(away).to_be_hidden()
        stored = _stored(path)
        assert stored["main"] == list(PRIMARY)
        for name, offset in CROSS.items():
            assert stored[name] == [round(p + o, 6) for p, o in zip(PRIMARY, offset, strict=True)], name
        # 平面圖上小點圍著主位那一格畫：小點（圖上座標）的中心就是主位方塊的中心（存好重讀後下一格畫面才重畫，等它）。
        page.wait_for_function("""() => {
          const plan = document.getElementById("ss-plan"), seat = plan.querySelector("[data-drag=now-seat]");
          const circles = [...plan.querySelectorAll("circle.around")];
          if (!seat || circles.length !== 6) return false;
          const corners = seat.getAttribute("points").trim().split(" ").map((pair) => pair.split(",").map(Number));
          const dots = circles.map((dot) => [Number(dot.getAttribute("cx")), Number(dot.getAttribute("cy"))]);
          const mean = (list, axis) => list.reduce((sum, point) => sum + point[axis], 0) / list.length;
          return [0, 1].every((axis) => Math.abs(mean(corners, axis) - mean(dots, axis)) < 1e-6);
        }""")
        _clean(page, watched.page_errors + watched.console_errors)


def test_points_already_around_the_seat_say_nothing(browser: Browser, tmp_path: Path) -> None:
    path = _cross(_data(tmp_path), (0.0, 0.0, 0.0))
    with _serve(path.parent.parent, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#around-distance")).to_have_value("0.1")
        expect(page.locator("#ss-plan circle.around")).to_have_count(len(CROSS))
        expect(page.locator("#around-away")).to_be_hidden()
        _clean(page, watched.page_errors + watched.console_errors)
