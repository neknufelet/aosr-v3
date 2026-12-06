"""結果頁 3D 大圖看得出是哪個階段（KKT 12-05）：還沒選喇叭（全向聲源）喇叭與主位只畫點；選了喇叭才畫箱子與人頭。"""
from __future__ import annotations

from pathlib import Path

import json

from playwright.sync_api import Browser, Page, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result


def _open(base: str, browser: Browser, *, aimed: bool = False) -> Page:
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    if aimed:  # 選了喇叭的方案：伺服器給每支喇叭一個朝向（plan_view.plan_for 只在 product_default 時給）
        def aim(route: Route) -> None:
            data = route.fetch().json()
            for speaker in data["plan"]["speakers"]:
                speaker["aim"] = {"x": 3.0, "y": 2.0, "z": 1.2}
            route.fulfill(content_type="application/json", body=json.dumps(data))
        page.route(f"**/api/results/{RUN_ID}", aim)
    page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
    expect(page.locator("#result-room line.rs-edge").first).to_be_attached()
    return page


def test_an_omnidirectional_result_draws_speakers_and_seat_as_points(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    assert result.scheme.source_model == "omnidirectional"
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page = _open(base, browser)
        try:
            expect(page.locator("#result-room circle.rs-mark")).to_have_count(len(result.scheme.speakers) + 1)
            expect(page.locator("#result-room circle.rs-ear")).to_have_count(0)
            expect(page.locator("#result-room path.rs-figure-line")).to_have_count(0)
        finally:
            page.close()


def test_a_result_with_chosen_speakers_draws_cabinets_and_a_head(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page = _open(base, browser, aimed=True)
        try:
            expect(page.locator("#result-room circle.rs-mark")).to_have_count(1)
            expect(page.locator("#result-room circle.rs-ear")).to_have_count(2)
            expect(page.locator("#result-room path.rs-figure-line")).to_have_count(1)
        finally:
            page.close()
