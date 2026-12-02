"""01 門窗在牆面圖上直接擺（老闆 12-01：門窗在 01 加，左邊就地換成那面牆的立面）真網頁：打開「門窗」那一列換到牆面圖，
加一個門就選中它，拖它搬、拖角改大小，一次 0.1 m、不拖出牆；右欄只露選中那一個的格子；點空白取消選取；牆名換面。

房間是考卷自編的那一間（長 7、寬 6、高 3.2；前牆是 x 起點牆，寬 6、高 3.2）。門預設離左 0.3、離地 0、寬 0.9、高 2.1。
位置照牆面圖的畫面座標（站在房間裡看那一面：離左、離地），答案手算。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import wait_settled
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import DOOR, _row
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write

# 牆面圖上 (離左, 離地) 公尺換成畫面上的點：照 svg 上那一面牆的外框比例算，不讀頁面的換算。
SCREEN = """([a, b]) => {
  const svg = document.getElementById('opening-wall'), wall = svg.querySelector('rect[data-wall]');
  const [width, height] = window.elevationGeometry.wallSize(wall.dataset.wall);
  const x0 = Number(wall.getAttribute('x')), y0 = Number(wall.getAttribute('y'));
  const scale = Number(wall.getAttribute('width')) / width;
  const point = new DOMPoint(x0 + a * scale, y0 + (height - b) * scale).matrixTransform(svg.getScreenCTM());
  return [point.x, point.y];
}"""
PLACE = "() => { const picked = initialOpenings.picked(); return initialOpenings.items(picked.wall).find(item => item.id === picked.id).place; }"


def _door_on_front_wall(page: Page) -> None:
    _row(page).click()
    expect(page.locator("#view-opening-wall")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#opening-wall")).to_be_visible()
    editor = page.locator(".initial-openings")
    editor.get_by_label("加在哪面牆").select_option(label="前牆")
    editor.get_by_label("加哪一種").select_option(DOOR)
    editor.locator("#initial-opening-add").click()
    expect(_row(page)).to_contain_text("門 1")
    page.wait_for_function("initialOpenings.picked() !== null && !inputBusy")
    wait_settled(page)


def _drag(page: Page, start: tuple[float, float], end: tuple[float, float]) -> None:
    x0, y0 = page.evaluate(SCREEN, list(start))
    x1, y1 = page.evaluate(SCREEN, list(end))
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move((x0 + x1) / 2, (y0 + y1) / 2, steps=4)
    page.mouse.move(x1, y1, steps=4)
    page.mouse.up()
    page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
    wait_settled(page)


def test_a_door_is_dragged_and_resized_on_the_wall_view(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page)
        assert page.locator("#opening-wall rect[data-wall]").get_attribute("data-wall") == "x0"
        # 前牆那一列還是牆本身的材質，不寫成門。
        expect(page.locator('#initial-materials .initial-row[data-group="x0"]')).not_to_contain_text("門")
        # 加好就選中：右欄只露它那一行、牆面圖上畫四角。
        expect(page.locator(".initial-opening")).to_have_count(1)
        expect(page.locator("#opening-wall [data-opening-handle]")).to_have_count(4)
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.3, "bottom": 0, "width": 0.9, "height": 2.1})
        # 抓門的中間往右 0.33、往上 0.04：一次 0.1 m → 離左 0.6，離地不動。
        _drag(page, (0.75, 1.0), (1.08, 1.04))
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.6, "bottom": 0, "width": 0.9, "height": 2.1})
        expect(page.locator(".initial-opening").get_by_label("離左")).to_have_value("0.6")
        # 右上角往右 0.26、往下 0.24 → 寬 1.2、高 1.9。
        _drag(page, (1.5, 2.1), (1.76, 1.86))
        assert page.evaluate(PLACE) == pytest.approx({"left": 0.6, "bottom": 0, "width": 1.2, "height": 1.9})
        # 往左拖過頭：停在牆邊（離左 0）。
        _drag(page, (1.0, 1.0), (-3.0, 1.0))
        assert cast(dict[str, float], page.evaluate(PLACE))["left"] == pytest.approx(0)
        _assert_quiet(watched)


def test_empty_wall_drops_the_pick_and_the_wall_names_switch_faces(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _door_on_front_wall(page)
        x, y = page.evaluate(SCREEN, [4.5, 2.8])
        page.mouse.click(x, y)
        page.wait_for_function("initialOpenings.picked() === null")
        expect(page.locator(".initial-opening")).to_have_count(0)
        expect(page.locator("#initial-openings-hint")).to_be_visible()
        expect(page.locator("#opening-wall [data-opening-handle]")).to_have_count(0)
        # 點門：選回來、右欄露它那一行。
        x, y = page.evaluate(SCREEN, [0.75, 1.0])
        page.mouse.click(x, y)
        page.wait_for_function("initialOpenings.picked() !== null")
        expect(page.locator(".initial-opening")).to_have_count(1)
        # 換到後牆：牆面圖換那一面、選取放掉、「加在哪面牆」跟著換。
        page.locator("#opening-walls button", has_text="後牆").click()
        expect(page.locator("#opening-walls button", has_text="後牆")).to_have_attribute("aria-pressed", "true")
        assert page.locator("#opening-wall rect[data-wall]").get_attribute("data-wall") == "xL"
        expect(page.locator("#opening-wall g[data-opening]")).to_have_count(0)
        expect(page.locator(".initial-openings").get_by_label("加在哪面牆")).to_have_value("xL")
        assert page.evaluate("initialOpenings.picked()") is None
        _assert_quiet(watched)
