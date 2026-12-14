"""結果頁 KKT 12-05 看預覽後的兩張圖：
「衰減」畫成折線（「我這個比較習慣看折線」）：每個量得到的頻帶一點、連成一條線，目標是一條淡色帶；
「聽位」看 deviation（「不是 divation 喔」）：周圍各點減主位，0 dB 線加淡帶（20–300 Hz），跟 01 搜房型同一種圖。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
from playwright.sync_api import Browser, Page, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result


def test_the_decay_tab_is_a_line_through_every_measured_band_over_a_target_band(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
            bands = client.get(f"/api/results/{RUN_ID}").json()["reverberation"]["bands"]
        measured = [band for band in bands if band["t20_text"][:1].isdigit() and math.isfinite(float(band["t20_text"].split()[0]))]
        page: Page = browser.new_page(viewport={"width": 1780, "height": 900})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="decay"]').click()
            chart = page.locator("#decay-chart")
            expect(chart).to_be_visible()
            expect(chart.locator("circle.rs-decay-dot")).to_have_count(len(measured))
            expect(chart.locator("path.rs-decay-line")).to_have_count(1)
            assert (chart.locator("path.rs-decay-line").get_attribute("d") or "").count("L") == len(measured) - 1
            expect(chart.locator(".rs-decay-bar")).to_have_count(0)
            if any(band.get("target_low_text") and band.get("target_high_text") for band in bands):
                expect(chart.locator("path.rs-target")).to_have_count(1)
        finally:
            page.close()


def test_the_seats_tab_is_the_surrounding_points_minus_the_main_seat(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1780, "height": 900})
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="seats"]').click()
            chart = page.locator("#seats-chart")
            expect(chart.locator(".uplot")).to_be_visible()
            expect(chart).not_to_have_class("rs-pending")
            expect(page.locator("#rs-pane")).not_to_contain_text("之後的計算才有")
            expect(page.locator("#rs-pane")).to_contain_text("座位差異")
            buttons = page.locator("#result-response-controls .rs-channels button")
            expect(buttons).to_have_text(["L", "R"])
            expect(page.locator('#result-response-controls .rs-channels button[aria-pressed="true"]')).to_have_count(2)
            expect(page.locator("#rs-pane")).to_contain_text("減主位")
        finally:
            page.close()


def test_a_missing_band_breaks_the_decay_line_and_the_target_band(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """中間一帶量不到 T20、另一帶沒有目標：折線與淡帶都在缺口斷開，不跨過去；只剩一帶的目標留一格寬。"""
    _save(tmp_path, result)

    def gap(route: Route) -> None:
        data = route.fetch().json()
        bands = data["reverberation"]["bands"]
        bands[3]["t20_text"] = "量不到"
        bands[1]["target_low_text"] = None
        bands[1]["target_high_text"] = None
        route.fulfill(content_type="application/json", body=json.dumps(data))

    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1780, "height": 900})
        page.route(f"**/api/results/{RUN_ID}", gap)
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="decay"]').click()
            chart = page.locator("#decay-chart")
            expect(chart.locator("circle.rs-decay-dot")).to_have_count(6)
            expect(chart.locator("path.rs-decay-line")).to_have_count(2)  # 0–2、4–6 兩段
            expect(chart.locator("path.rs-target")).to_have_count(2)  # 第 0 帶一格、2–6 一段
            first = chart.locator("path.rs-target").first.bounding_box()
            assert first is not None
            assert first["width"] > 10
        finally:
            page.close()
