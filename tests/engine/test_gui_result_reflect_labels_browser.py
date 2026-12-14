"""結果頁「反射」圖的字（KKT 12-06「這個都黏在一起（字）」，選「只標最強幾條＋滑過顯示」）：
圖上只標最強的 5 條（加上選中的那條）、一面牆一個字的縮寫，字不准互相疊；其他條滑過才浮出全名、延遲、大小。"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result

_WALLS = (("後牆",), ("右牆",), ("後牆", "天花"), ("後牆", "右牆"), ("地板", "左牆"), ("右牆", "天花"), ("前牆", "後牆"),
          ("後牆", "天花", "左牆"), ("地板",), ("左牆",))


def _crowded(route: Route) -> None:
    """24 條反射擠在 8–14 毫秒、-5～-14 dB：照舊每條寫全名一定疊成一團。"""
    data = route.fetch().json()
    for channel in data["reflections"]:
        model = channel["paths"][0]
        paths = []
        for index in range(24):
            walls = _WALLS[index % len(_WALLS)]
            level_db = float(-5 - (index * 7 % 10))
            paths.append({**model, "surface_text": "", "wall_sequence": list(walls), "within_window": True,
                          "delay_text": f"{8 + index * 0.25:.2f} 毫秒", "level_text": f"{level_db:.1f} dB",
                          "level_db_raw": level_db})
        channel["paths"] = paths
    route.fulfill(content_type="application/json", body=json.dumps(data))


def test_only_the_strongest_reflections_carry_short_labels_that_never_overlap(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1780, "height": 900})
        page.route(f"**/api/results/{RUN_ID}", _crowded)
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="reflect"]').click()
            page.locator('#result-response-controls [data-channel="right"]').click()
            chart = page.locator("#reflect-chart")
            expect(chart.locator(".rs-stem-group")).to_have_count(24)
            labels = chart.locator("text.rs-stem-label")
            count = labels.count()
            assert 1 <= count <= 6, count
            # 排名照 dB、同分照延遲：-5 dB 的 0、10、20 號，再來 -6 dB 的 3、13 號；一開始選中最強的 0 號，一定有字。
            marked = {int(labels.nth(index).get_attribute("data-index") or -1) for index in range(count)}
            assert 0 in marked and marked <= {0, 10, 20, 3, 13}, marked
            texts = labels.all_text_contents()
            assert "後＋天" in texts or "後" in texts, texts
            assert not any("牆" in text or "天花" in text or "地板" in text for text in texts), texts
            boxes = [box for box in (labels.nth(index).bounding_box() for index in range(count)) if box is not None]
            assert len(boxes) == count
            for index, one in enumerate(boxes):
                for other in boxes[index + 1:]:
                    overlap = (one["x"] < other["x"] + other["width"] and other["x"] < one["x"] + one["width"]
                               and one["y"] < other["y"] + other["height"] and other["y"] < one["y"] + one["height"])
                    assert not overlap, (one, other)
            tip = page.locator("#rs-pane .rs-tip")
            expect(tip).to_be_hidden()
            unlabelled = chart.locator(".rs-stem-group").nth(23)
            dot = unlabelled.locator(".rs-stem-dot").bounding_box()
            assert dot is not None
            page.mouse.move(dot["x"] + dot["width"] / 2, dot["y"] + dot["height"] / 2)  # 寬的透明感應線蓋在點上，滑過它也算
            expect(tip).to_be_visible()
            expect(tip).to_contain_text("後牆 → 右牆")
            expect(tip).to_contain_text("13.75 毫秒 · -6.0 dB")
            shown = tip.bounding_box()
            assert shown is not None
            assert abs(shown["x"] + shown["width"] / 2 - (dot["x"] + dot["width"] / 2)) < 3  # 浮窗對準滑到的那一條
            assert shown["y"] + shown["height"] <= dot["y"]
            page.mouse.move(5, 5)
            expect(tip).to_be_hidden()
            # 點第六名（23 號，-6 dB 但最晚）：選中的那條先占位，一定標得出來。
            page.mouse.click(dot["x"] + dot["width"] / 2, dot["y"] + dot["height"] / 2)
            expect(chart.locator('[data-selected="true"]')).to_have_attribute("data-index", "23")
            expect(chart.locator('text.rs-stem-label[data-index="23"]')).to_have_count(1)
        finally:
            page.close()


def _near_direct(route: Route) -> None:
    """最強的一條只比直達小 0.4 dB、跟第二強同一個延遲：點上方沒空間，要放下方；同延遲照原順序排。"""
    data = route.fetch().json()
    for channel in data["reflections"]:
        model = channel["paths"][0]
        channel["paths"] = [{**model, "surface_text": "", "wall_sequence": walls, "within_window": True,
                             "delay_text": delay, "level_text": f"{level_db:.1f} dB", "level_db_raw": level_db}
                            for walls, delay, level_db in ((["地板"], "1.30 毫秒", -0.4), (["左牆"], "1.30 毫秒", -0.4),
                                                           (["後牆"], "8.00 毫秒", -9.0))]
    route.fulfill(content_type="application/json", body=json.dumps(data))


def test_a_reflection_right_under_the_top_still_gets_its_label(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        page: Page = browser.new_page(viewport={"width": 1780, "height": 900})
        page.route(f"**/api/results/{RUN_ID}", _near_direct)
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            page.locator('#result-tabs [data-tab="reflect"]').click()
            page.locator('#result-response-controls [data-channel="right"]').click()
            chart = page.locator("#reflect-chart")
            expect(chart.locator('[data-selected="true"]')).to_have_attribute("data-index", "0")  # 同分同延遲：原順序第一條
            expect(chart.locator("text.rs-stem-label")).to_have_count(3)
            expect(chart.locator('text.rs-stem-label[data-index="0"]')).to_have_text("地")
            top = chart.bounding_box()
            label = chart.locator('text.rs-stem-label[data-index="0"]').bounding_box()
            assert top is not None and label is not None
            assert label["y"] >= top["y"]
        finally:
            page.close()
