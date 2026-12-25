"""結果頁右欄分頁與頁尾的真瀏覽器驗證。"""
from __future__ import annotations

import json
import re
from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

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
            expect(page.locator(".rs-subhead #result-more-open")).to_be_visible()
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

            # 低頻分頁（#2163）：扣分、左右差、起伏三格，圖說用白話講這是什麼、看哪一段、不含幾何聲學；全頻圖註明高頻含幾何聲學。
            page.locator('#result-tabs [data-tab="low"]').click()
            assert cards.evaluate_all("nodes => nodes.map(node => node.dataset.key)") == [
                "low_frequency", "left_right", "low_ripple"]
            expect(cards.locator(".rs-label")).to_have_text(["低頻扣分", "左右差", "主位低頻起伏"])
            expect(page.locator("#rs-pane > .rs-cap").first).to_have_text(
                re.compile(r"^主位聽到的低頻(，扣分看 30–250 Hz)? · 線越平、L 和 R 越貼近越好 · 不含幾何聲學$"))
            page.locator('#result-tabs [data-tab="response"]').click()
            expect(page.locator("#rs-pane > .rs-cap").first).to_have_text("主位頻響 · 全頻 · 150 Hz 以上含幾何聲學")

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


BUILD = {"lead_text": "貼 1.0 m² 以後", "rows": [{"depth_text": "5 cm", "method_text": "PANEL" * 30, "where_text": "後牆",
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
            # 手機寬：做法一長串沒有空格也不撐寬整頁（太寬只捲那張表）。
            page.set_viewport_size({"width": 360, "height": 700})
            page.wait_for_function("() => document.documentElement.scrollWidth <= window.innerWidth")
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


def test_a_late_table_shows_the_overview_meanwhile_and_does_not_redraw_the_chart(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """分區附表晚到：記得的是「施工」時，等附表那段時間看到的是總覽（左邊有圖、右邊有數字），附表到了有施工表才回施工；
    附表到了沒換分頁，左邊那張圖不重畫（正在看、放大過的不被洗掉）。"""
    _save(tmp_path, result)
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    with _serve(tmp_path) as base:
        for build, wanted in ((BUILD, "build"), (None, "overview")):
            page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.add_init_script("localStorage.setItem('aosr-result-tab', 'build')")
            page.route(f"**/api/results/{RUN_ID}/zones", hold)
            try:
                page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
                expect(page.locator("#summary-chart .uplot")).to_be_visible(timeout=60_000)
                expect(page.locator('#result-tabs [data-tab="overview"]')).to_have_attribute("aria-selected", "true")
                expect(page.locator("#result-figures .rs-figure")).to_have_count(5)
                page.locator("#summary-chart .uplot").evaluate("node => { node.dataset.mark = 'kept'; }")
                for _ in range(600):  # 等攔截那一邊真的收到附表的請求
                    if held:
                        break
                    page.wait_for_timeout(100)
                assert len(held) == 1, held
                held.pop().fulfill(content_type="application/json", body=_zones(build))
                # 頁面處理完附表才會寫原牆那一框的狀態（藏著也寫）：等它，再看分頁與圖
                expect(page.locator('#baseline-box[data-state="same"]')).to_have_count(1)
                expect(page.locator(f'#result-tabs [data-tab="{wanted}"]')).to_have_attribute("aria-selected", "true")
                if build is None:
                    expect(page.locator("#build-block")).to_be_hidden()
                    expect(page.locator('#summary-chart .uplot[data-mark="kept"]')).to_have_count(1)
                else:
                    expect(page.locator("#build-block")).to_be_visible()
                assert errors == []
            finally:
                page.close()


def test_a_remembered_build_tab_survives_the_result_being_drawn_twice_before_the_table(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """記得的是「施工」：附表到之前結果被畫了兩次（重讀），附表到了有施工表還是回施工，不在第二次就忘掉。"""
    _save(tmp_path, result)
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script("localStorage.setItem('aosr-result-tab', 'build')")
        page.route(f"**/api/results/{RUN_ID}/zones", hold)
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
            expect(page.locator("#summary-chart .uplot")).to_be_visible(timeout=60_000)
            page.evaluate(f"async () => window.drawFirstLayer(await (await fetch('/api/results/{RUN_ID}')).json())")
            for _ in range(600):
                if held:
                    break
                page.wait_for_timeout(100)
            assert len(held) == 1, held
            held.pop().fulfill(content_type="application/json", body=_zones(BUILD))
            expect(page.locator('#result-tabs [data-tab="build"]')).to_have_attribute("aria-selected", "true")
            expect(page.locator("#build-block")).to_be_visible()
            assert errors == []
        finally:
            page.close()
