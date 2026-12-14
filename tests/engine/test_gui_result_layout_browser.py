"""結果頁桌機配置的真瀏覽器驗證。"""
from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result


@pytest.mark.parametrize(("width", "height"), [(1440, 1000), (1780, 900)])
def test_the_result_page_is_a_big_drawing_left_and_a_380_px_column_right(
        tmp_path: Path, browser: Browser, result: SchemeResult, width: int, height: int) -> None:
    """預設頻響在房間大圖之前，左側兩張圖不越界，右欄固定且數字卡直排。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": width, "height": height})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-first")).to_be_visible()

            right = page.locator("#result-first").bounding_box()
            room = page.locator("#result-room").bounding_box()
            pane = page.locator("#rs-pane").bounding_box()
            figures = page.locator("#result-figures").bounding_box()
            assert right is not None
            assert room is not None
            assert pane is not None
            assert figures is not None
            assert 379 <= right["width"] <= 381
            assert room["x"] + room["width"] <= right["x"]
            assert pane["x"] + pane["width"] <= right["x"]
            assert room["y"] >= pane["y"] + pane["height"]
            assert figures["x"] >= right["x"]
            assert room["width"] > 900

            expect(page.locator("#result-first #unsure-list")).to_have_count(1)
            cards = page.locator("#result-figures .rs-figure")
            expect(cards.first).to_be_visible()
            first_card = cards.first.bounding_box()
            assert first_card is not None
            for index in range(cards.count()):
                card = cards.nth(index).bounding_box()
                assert card is not None
                assert abs(card["x"] - first_card["x"]) <= 1
        finally:
            page.close()


def test_a_narrow_screen_puts_the_right_column_on_top_in_one_column(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """窄螢幕收成一欄時，結論與數字要在最上面，不能掉到大圖和圖表底下。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 900, "height": 700})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-headline")).to_be_visible()

            cols = page.locator("#rs-cols").bounding_box()
            right = page.locator("#result-first").bounding_box()
            room = page.locator("#result-room").bounding_box()
            assert cols is not None
            assert right is not None
            assert room is not None
            assert abs(right["width"] - cols["width"]) <= 1
            assert right["y"] + right["height"] <= room["y"]
            assert room["height"] >= 300

            page.set_viewport_size({"width": 360, "height": 700})
            page.wait_for_function(
                "() => document.querySelector('#summary-chart .uplot').getBoundingClientRect().right"
                " <= document.querySelector('#summary-chart').getBoundingClientRect().right + 1")
        finally:
            page.close()


def test_shrinking_the_window_keeps_the_chart_out_of_the_right_column(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """開在寬螢幕再把視窗縮窄，頻響圖要跟著變窄，不能跨進右欄。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            chart = page.locator("#summary-chart .uplot")
            expect(chart).to_be_visible()
            page.set_viewport_size({"width": 1100, "height": 1000})
            right = page.locator("#result-first")
            page.wait_for_function(
                "() => document.querySelector('#summary-chart .uplot').getBoundingClientRect().right"
                " <= document.querySelector('#result-first').getBoundingClientRect().left")
            box = chart.bounding_box()
            column = right.bounding_box()
            assert box is not None
            assert column is not None
            assert box["x"] + box["width"] <= column["x"]
        finally:
            page.close()



def _top(page: Page, selector: str) -> float:
    box = page.locator(selector).bounding_box()
    assert box is not None
    return box["y"]


def _chart_on_first_screen(page: Page, tab: str, chart: str, height: int) -> None:
    """從頁首點右欄分頁：選中的那張圖整張不用捲就在畫面裡。"""
    page.evaluate("() => window.scrollTo(0, 0)")
    page.locator(f'#result-tabs [data-tab="{tab}"]').click()
    expect(page.locator(f'#rs-pane[data-pane="{tab}"]')).to_be_visible()
    assert page.evaluate("() => window.scrollY") == 0
    box = page.locator(chart).first.bounding_box()
    assert box is not None
    assert box["y"] >= 0
    assert box["y"] + box["height"] <= height


def test_a_wide_screen_puts_the_chart_beside_the_drawing(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """寬螢幕：右欄換分頁，左邊的圖表就在大圖旁邊，整張一打開就看得到，不用往下捲。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1920, "height": 1000})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            for width, height in ((1920, 1000), (1780, 900)):  # 1780：老闆螢幕的網頁寬
                page.set_viewport_size({"width": width, "height": height})
                for tab, chart in (("response", "#summary-chart .uplot"), ("low", "#rs-pane .uplot"),
                                   ("reflect", "#reflect-chart"), ("decay", "#decay-chart")):
                    _chart_on_first_screen(page, tab, chart, height)
                    room = page.locator("#result-room").bounding_box()
                    pane = page.locator("#rs-pane").bounding_box()
                    right = page.locator("#result-first").bounding_box()
                    assert room is not None
                    assert pane is not None
                    assert right is not None
                    assert pane["x"] >= room["x"] + room["width"]
                    assert pane["x"] + pane["width"] <= right["x"]
                    column = page.locator("#rs-left .rs-roomcol").bounding_box()
                    assert column is not None
                    assert column["width"] <= 330  # 引導小：房間圖一條窄欄
                    assert pane["width"] >= 2 * column["width"]  # 結果大
        finally:
            page.close()


def test_the_reflection_chart_stays_readable_on_both_sides_of_the_side_by_side_switch(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """視窗寬度跨過「並排」那一點，反射圖不能突然縮成一小張（字小到看不清）。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="reflect"]').click()
            for width in range(1400, 2001, 20):
                page.set_viewport_size({"width": width, "height": 1000})
                page.wait_for_timeout(50)
                box = page.locator("#reflect-chart").bounding_box()
                assert box is not None
                assert box["width"] >= 540, width
        finally:
            page.close()


def test_a_laptop_screen_puts_the_picked_chart_above_the_drawing(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """筆電開頁先看貼前貼後頻響，切其他分頁也在首屏看到圖表；回貼前貼後仍先畫頻響。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 900})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-room")).to_be_visible()
            assert _top(page, "#result-data") < _top(page, "#result-room")
            for tab, chart in (("response", "#summary-chart .uplot"), ("low", "#rs-pane .uplot"),
                               ("reflect", "#reflect-chart"), ("decay", "#decay-chart")):
                _chart_on_first_screen(page, tab, chart, 900)
                assert _top(page, "#result-data") < _top(page, "#result-room")
            page.locator('#result-tabs [data-tab="overview"]').click()
            expect(page.locator('#rs-pane[data-pane="overview"] #summary-chart .uplot')).to_be_in_viewport()
            assert _top(page, "#result-data") < _top(page, "#result-room")
        finally:
            page.close()



# 大圖裡畫出來的東西（房間框）在畫面上的上下緣，與圖表畫圖區（頻響的 u-over、反射／衰減的格線範圍）的上下緣。
_LINES = """(picture) => {
  const svg = document.querySelector(picture), box = svg.getBBox(), m = svg.getScreenCTM();
  const over = document.querySelector('#rs-pane .uplot .u-over');
  let plot;
  if (over) { const r = over.getBoundingClientRect(); plot = [r.top, r.bottom]; }
  else { const r = [...document.querySelectorAll('#rs-pane svg.rs-stems .rs-grid-line')].map((l) => l.getBoundingClientRect());
         plot = [Math.min(...r.map((b) => b.top)), Math.max(...r.map((b) => b.bottom))]; }
  return [[box.y * m.d + m.f, (box.y + box.height) * m.d + m.f], plot];
}"""


def test_side_by_side_drawing_and_chart_share_top_and_bottom_lines(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """並排時像格子：房間小圖的上緣跟圖表畫圖區的上緣在同一條線上、不超出下緣（3D、平面、側面都是）；頻響圖約半個畫面高。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1780, "height": 900})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            for view, picture in (("3d", "#result-room"), ("plan", "#result-view-plan"), ("side", "#result-view-side")):
                page.locator(f'#room-views [data-view="{view}"]').click()
                for tab, chart in (("response", "#summary-chart .uplot"), ("low", "#rs-pane .uplot"),
                                   ("reflect", "#reflect-chart"), ("decay", "#decay-chart")):
                    page.locator(f'#result-tabs [data-tab="{tab}"]').click()
                    expect(page.locator(f'#rs-pane[data-pane="{tab}"]')).to_be_visible()
                    page.wait_for_function(f"(picture) => {{ const [d, p] = ({_LINES})(picture);"
                                           " return p[1] - p[0] > 40 && Math.abs(d[0] - p[0]) <= 3"
                                           " && d[1] <= p[1] + 3; }", arg=picture)
            page.locator('#result-tabs [data-tab="response"]').click()
            plot = page.locator("#summary-chart .u-over").bounding_box()
            assert plot is not None
            assert plot["height"] >= 0.4 * 900
            # 畫面變矮、欄變窄：已畫的圖跟著重設高度（跟同大小直接打開一樣），房間小圖照樣對齊
            page.set_viewport_size({"width": 1700, "height": 700})
            page.wait_for_function("() => document.querySelector('#summary-chart .uplot').offsetHeight === 350")
            page.wait_for_function(f"() => {{ const [d, p] = ({_LINES})('#result-view-side');"
                                   " return Math.abs(d[0] - p[0]) <= 3 && d[1] <= p[1] + 3; }")
        finally:
            page.close()
