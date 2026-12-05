"""結果頁桌機配置的真瀏覽器驗證。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result


def test_the_result_page_is_a_big_drawing_left_and_a_380_px_column_right(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """確認左側大圖與圖表不越界，右欄固定且數字卡直排。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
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
            assert figures["x"] >= right["x"]
            assert room["width"] > 600

            expect(page.locator("#result-first #unsure-list")).to_have_count(1)
            cards = page.locator("#result-figures .rs-figure")
            assert cards.count() > 0
            first_card = cards.first.bounding_box()
            assert first_card is not None
            for index in range(cards.count()):
                card = cards.nth(index).bounding_box()
                assert card is not None
                assert abs(card["x"] - first_card["x"]) <= 1
        finally:
            page.close()
