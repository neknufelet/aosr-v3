"""結果頁右欄分頁與頁尾的真瀏覽器驗證。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result


def test_the_right_column_has_eight_square_tabs_and_overview_is_first(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            tabs = page.locator("#result-tabs [data-tab]")
            expect(tabs).to_have_text(["總覽", "頻響", "低頻", "反射", "衰減", "聽位", "不確定", "施工"])
            expect(page.locator('#result-tabs [data-tab="build"]')).to_be_hidden()
            expect(page.locator('#result-tabs [data-tab="overview"]')).to_have_attribute("aria-selected", "true")
            expect(page.locator("#result-figures .rs-figure")).to_have_count(5)
            expect(page.locator("#unsure-section")).to_be_hidden()
            expect(page.locator("#rs-pane #summary-chart")).to_be_visible()

            boxes = [tabs.nth(index).bounding_box() for index in range(5)]
            assert all(box is not None for box in boxes)
            first = boxes[0]
            assert first is not None
            for box in boxes[1:]:
                assert box is not None
                assert abs(box["y"] - first["y"]) <= 1
                assert abs(box["width"] - first["width"]) <= 1
            expect(page.locator("#result-foot #back-to-input")).to_be_visible()
            expect(page.locator("#result-foot #result-more-open")).to_be_visible()
            assert errors == []
        finally:
            page.close()


def test_each_tab_shows_its_own_cards_and_chart(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            cards = page.locator("#result-figures .rs-figure")
            page.locator('#result-tabs [data-tab="reflect"]').click()
            assert cards.evaluate_all("nodes => nodes.map(node => node.dataset.key)") == ["reflection", "flutter"]
            expect(page.locator("#reflect-chart")).to_be_visible()
            expect(page.locator("#unsure-section")).to_be_visible()
            expect(page.locator("#baseline-box")).to_be_hidden()
            assert cards.first.evaluate("node => getComputedStyle(node).borderTopWidth") == "0px"

            page.locator('#result-tabs [data-tab="decay"]').click()
            assert cards.evaluate_all("nodes => nodes.map(node => node.dataset.key)") == ["reverberation"]
            expect(page.locator("#decay-chart")).to_be_visible()
            page.locator('#result-tabs [data-tab="unsure"]').click()
            expect(cards).to_have_count(0)
            expect(page.locator(".rs-grid")).to_be_hidden()
            expect(page.locator("#unsure-section")).to_be_visible()

            page.locator('#result-tabs [data-tab="overview"]').click()
            page.locator("#unsure-button").click()
            expect(page.locator('#result-tabs [data-tab="unsure"]')).to_have_attribute("aria-selected", "true")
            assert errors == []
        finally:
            page.close()


def test_the_chosen_tab_is_remembered_and_a_missing_build_falls_back(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="low"]').click()
            page.reload(wait_until="networkidle")
            expect(page.locator('#result-tabs [data-tab="low"]')).to_have_attribute("aria-selected", "true")
            page.evaluate("() => localStorage.setItem('aosr-result-tab', 'build')")
            page.reload(wait_until="networkidle")
            expect(page.locator('#result-tabs [data-tab="overview"]')).to_have_attribute("aria-selected", "true")
            assert errors == []
        finally:
            page.close()


def test_narrow_and_phone_widths_do_not_scroll_sideways(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 900, "height": 800})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-first")).to_be_visible()
            assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
            tabs = page.locator("#result-tabs [data-tab]")
            boxes = [tabs.nth(index).bounding_box() for index in range(5)]
            assert all(box is not None for box in boxes)
            first = boxes[0]
            assert first is not None
            for box in boxes[1:]:
                assert box is not None
                assert abs(box["y"] - first["y"]) <= 1

            page.set_viewport_size({"width": 360, "height": 700})
            page.wait_for_function("() => document.documentElement.scrollWidth <= window.innerWidth")
            assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
            assert errors == []
        finally:
            page.close()


BUILD = {"lead_text": "貼 1.0 m² 以後", "rows": [{"depth_text": "5 cm", "method_text": "吸音板", "where_text": "後牆",
                                                  "area_text": "1.0 m²", "patches": []}]}


def _zones(build: object) -> str:
    """分區附表（由考卷自己編，跟 test_gui_baseline_auto_browser 同一個樣子）：原牆跟改後一樣、不用開算。"""
    return json.dumps({"zoned": True, "rows": [], "notes": [], "state": "same", "state_text": "", "can_start": False,
                       "auto_start": False, "running": False, "baseline_run_id": None, "baseline_result_url": None,
                       "improvement": None, "build": build})


def test_the_build_tab_shows_the_build_table_under_the_drawing(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """有施工表：「施工」那一格出現；按它，大圖底下換成施工表、右欄沒有數字格；記得施工，重新整理還在施工。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route(f"**/api/results/{RUN_ID}/zones",
                   lambda route: route.fulfill(content_type="application/json", body=_zones(BUILD)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            build = page.locator('#result-tabs [data-tab="build"]')
            expect(build).to_be_visible()
            expect(page.locator("#build-block")).to_be_hidden()
            build.click()
            expect(page.locator("#build-block")).to_be_visible()
            expect(page.locator("#build-list tr")).to_have_count(1 + 1)
            expect(page.locator("#result-data")).to_be_hidden()
            expect(page.locator(".rs-grid")).to_be_hidden()
            block = page.locator("#build-block").bounding_box()
            right = page.locator("#result-first").bounding_box()
            assert block is not None
            assert right is not None
            assert block["x"] + block["width"] <= right["x"]
            page.reload(wait_until="networkidle")
            expect(build).to_have_attribute("aria-selected", "true")
            expect(page.locator("#build-block")).to_be_visible()
            assert errors == []
        finally:
            page.close()


def test_a_remembered_build_tab_never_leaves_a_blank_page_when_the_table_cannot_be_read(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """記得的是「施工」，分區附表卻讀不到（500）：先看總覽（大圖底下有圖、右欄有數字），不停在一頁空白。"""
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route(f"**/api/results/{RUN_ID}/zones",
                   lambda route: route.fulfill(status=500, content_type="application/json", body='{"error": "考卷故意的"}'))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.evaluate("() => localStorage.setItem('aosr-result-tab', 'build')")
            page.reload(wait_until="networkidle")
            expect(page.locator('#result-tabs [data-tab="overview"]')).to_have_attribute("aria-selected", "true")
            expect(page.locator("#result-data")).to_be_visible()
            expect(page.locator("#summary-chart")).to_be_visible()
            expect(page.locator("#result-figures .rs-figure")).to_have_count(5)
            assert errors == []
        finally:
            page.close()
