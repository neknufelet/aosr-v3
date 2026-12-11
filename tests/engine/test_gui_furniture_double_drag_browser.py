"""01 平面圖同一件家具連拖兩次（#1703）：第一次放開送出的那一份回覆比第二次晚到。

第一次拖完放開，自動檢查（/api/plan，重畫平面圖的那一次）的回覆先扣住不放；第二次拖完、放開之後才放行。
放行之後畫面、表單與存到磁碟的方案都要停在第二次放開的位置：第一次的移動不能被晚到的舊回覆塗掉，
第二次拖的起點也要是畫面上看到的那一格（上一次拖完、圖還沒重畫的位置），不是圖上還沒更新的舊位置。
只攔網路，伺服器是考卷自己起的；房間與家具都是考卷自己編的。
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import APIResponse, Browser, Locator, Page, Route

from tests.engine._gui_furniture_drawings import listening_document
from tests.engine._input_page_steps import pick_furniture, wait_settled
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_furniture_plan_edit_browser import _item
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _write

Box = dict[str, float]
# 房間座標 [x, y]（公尺）換成畫面上的點：平面圖用同一份 planMap，外框跟著前牆轉向。
SCREEN = """([u, v]) => {
  const svg = document.getElementById('plan-xy');
  const point = new DOMPoint(...window.planMap.toScreen(svg, [u, v])).matrixTransform(svg.getScreenCTM());
  return [point.x, point.y];
}"""


def _box(locator: Locator) -> Box:
    box = locator.bounding_box()
    assert box is not None, f"看不到 {locator}"
    return cast(Box, box)


def _centre(box: Box) -> tuple[float, float]:
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _drag_off_centre(page: Page, polygon: Locator, dy: float) -> None:
    """按住那一件偏一邊的一點（正中間是主位那一點，按下去不算拖到家具）上下拖一段畫面上的距離，放開。"""
    box = _box(polygon)
    x, y = box["x"] + box["width"] * 0.25, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y + dy, steps=5)
    page.mouse.up()


def _forward(page: Page) -> float:
    return cast(dict[str, float], _item(page, "sofa")["placement"])["forward_m"]


@dataclass
class _Held:
    """扣住的那一次回覆。released 之後同一個路徑的請求照常放行。"""
    route: Route | None = None
    response: APIResponse | None = None
    released: bool = False


def _hold_first(page: Page, pattern: str, method: str) -> _Held:
    """把第一個符合的請求連回覆一起扣住（伺服器那一份已經算好，只是不交回頁面）；之後的照放。"""
    held = _Held()

    def handler(route: Route) -> None:
        if route.request.method == method and held.route is None:
            held.route, held.response = route, route.fetch()
        else:
            route.continue_()

    page.route(pattern, handler)
    return held


def _release(held: _Held) -> None:
    """放行扣住的那一次回覆；已經放過就什麼都不做。"""
    if held.route is not None and not held.released:
        held.released = True
        held.route.fulfill(response=held.response)


def _sofa_coordinates(page: Page) -> list[float]:
    return cast(list[float], page.evaluate("() => inputPreview.coordinates.sofa"))


def test_the_second_drag_wins_when_the_first_save_reply_lands_late(tmp_path: Path, browser: Browser) -> None:
    """同一件家具連拖兩次，第一次送出後的平面圖檢查回覆與存檔回覆都等第二次放開之後才回來：
    第一次那一動（0.3 m）與第二次那一動（0.5 m）都要留住，畫面、表單與磁碟上的方案都停在第二次的位置；
    晚到的回覆不准把家具搬回第一次的位置，選取框也跟著家具。"""
    _write(tmp_path, listening_document() | {"scheme_id": ROOM})
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        wait_settled(page)
        pick_furniture(page, "sofa")
        plan = page.locator("#plan-xy")
        scale = _box(plan.locator(":scope > rect").first)["height"] / 6
        sofa = plan.locator('g[data-furniture="sofa"] polygon')

        before = _forward(page)
        held_plan = _hold_first(page, "**/api/plan", "POST")
        held_save = _hold_first(page, f"**/api/schemes/{ROOM}", "PUT")
        try:
            _drag_off_centre(page, sofa, 0.3 * scale)  # 往下（朝後牆）0.3 m，離茶几遠一點才不會被判成貼在一起
            for _ in range(200):
                if held_plan.route is not None and held_save.route is not None:
                    break
                page.wait_for_timeout(50)
            assert held_plan.route is not None, "第一次的平面圖回覆沒有送出"
            assert held_save.route is not None, "第一次的存檔回覆沒有送出"
            assert _forward(page) == pytest.approx(before - 0.3)  # 第一次那一動已經寫回表單，圖還沒重畫

            # 第二次：從畫面上那一格起算、再往下 0.5 m；放開之後才把第一次的回覆放回去。
            _drag_off_centre(page, sofa, 0.5 * scale)
            assert _forward(page) == pytest.approx(before - 0.8)  # 兩次移動疊起來，不是從舊圖重算
            shown = _box(sofa)
            _release(held_plan)
            _release(held_save)
            wait_settled(page)

            # 晚到的回覆回來之後，家具仍在第二次的位置，選取框也跟著。
            redrawn = _box(sofa)
            assert redrawn["x"] == pytest.approx(shown["x"], abs=1)
            assert redrawn["y"] == pytest.approx(shown["y"], abs=1)
            pick = _box(page.locator("#plan-xy .furniture-pick rect").first)
            assert _centre(pick) == pytest.approx(_centre(redrawn), abs=1)
            assert _forward(page) == pytest.approx(before - 0.8)

            # 表單（房間座標的兩格）與頁面上的方案也停在第二次的位置。
            at = _sofa_coordinates(page)
            assert float(page.locator("#furniture-sofa-x").input_value()) == pytest.approx(at[0], abs=1e-4)
            assert float(page.locator("#furniture-sofa-y").input_value()) == pytest.approx(at[1], abs=1e-4)
            assert _centre(redrawn) == pytest.approx(page.evaluate(SCREEN, at), abs=1)
            assert cast(dict[str, float], _item(page, "sofa")["placement"])["forward_m"] == pytest.approx(before - 0.8)

            # 存到磁碟的那一份也是第二次的位置（自動存檔每秒一次；等它存完、沒有沒存的改動）。
            page.wait_for_function("!autosaving && !formHasEdits()")
            stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
            saved = [item for item in stored["furniture"] if item["furniture_id"] == "sofa"][0]
            assert cast(dict[str, float], saved["placement"])["forward_m"] == pytest.approx(before - 0.8)
            _assert_quiet(watched)
        finally:
            _release(held_plan)  # 失敗時也把扣住的回覆放掉，頁面收得乾淨
            _release(held_save)
