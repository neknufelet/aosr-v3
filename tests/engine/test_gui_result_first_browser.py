"""#1342 04 結果第一層，真瀏覽器：一開頁只看到結論、三個數字、主位頻響、小 3D 與一排「更多」；明細收著，
按「更多」裡的一顆才打開、捲到那一節，打開與否這台瀏覽器記得；字與數字等於伺服器給的那一份。
（不是分區的結果：沒有施工清單、沒有原牆那一框；分區的那一條由 test_gui_zone_result_browser 走真算。）"""
from __future__ import annotations

from pathlib import Path

import httpx
from playwright.sync_api import Browser, ConsoleMessage, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result


def test_the_first_screen_is_the_result_and_the_details_open_on_demand(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _save(tmp_path, result)
    with _serve(tmp_path) as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
            data = client.get(f"/api/results/{RUN_ID}").json()
        summary = data["summary"]
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []

        def on_console(message: ConsoleMessage) -> None:
            if message.type == "error":
                errors.append(message.text)

        page.on("console", on_console)
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-first")).to_be_visible()
            expect(page.locator("#result-more")).to_be_hidden()
            # 不是分區的結果：結論就是伺服器那一句，沒有「貼多少以後」、沒有施工清單與匯出、沒有原牆那一框。
            expect(page.locator("#result-headline")).to_have_text(summary["issues_text"])
            for hidden in ("#build-block", "#export-build", "#baseline-box"):
                expect(page.locator(hidden)).to_be_hidden()
            cards = page.locator("#result-figures .rs-figure")
            expect(cards).to_have_count(3)
            assert cards.evaluate_all("nodes => nodes.map(node => [node.dataset.key, node.dataset.verdict])") == [
                [figure["key"], figure["verdict"]] for figure in summary["figures"]]
            for card, figure in zip(cards.all(), summary["figures"], strict=True):
                expect(card.locator(".rs-label")).to_have_text(figure["label"])
                expect(card.locator(".rs-value")).to_have_text(figure["value_text"])
                expect(card.locator(".rs-note")).to_contain_text("原牆 還沒算")
            # 主位頻響：一支喇叭一條；小 3D：每支喇叭一個點加主位一個點，沒有要貼的地方。
            speakers = {item["role"] for item in data["frequency_responses"]}
            expect(page.locator("#summary-chart .u-legend .u-series")).to_have_count(len(speakers))
            expect(page.locator("#result-room circle")).to_have_count(len(data["plan"]["speakers"]) + 1)
            expect(page.locator("#result-room polygon")).to_have_count(0)
            unsure = [item for item in data["caveats"] if item["kind"] == "uncertainty"]
            expect(page.locator("#unsure-button")).to_have_text(f"{len(unsure)} 處不確定 ▸")
            # 「反射 ▸」：打開明細與反射那一摺、捲到它；重新整理還是開著；「收起明細」收回去，第一層還在最上面。
            page.locator('#result-more-bar button[data-more="reflections-fold"]').click()
            expect(page.locator("#result-more")).to_be_visible()
            assert page.locator("#reflections-fold").evaluate("node => node.open")
            expect(page.locator("#reflections-fold")).to_be_in_viewport()
            page.reload(wait_until="networkidle")
            expect(page.locator("#result-more")).to_be_visible()
            page.locator("#result-more-close").click()
            expect(page.locator("#result-more")).to_be_hidden()
            page.locator('#result-more-bar button[data-more="unsure-section"]').click()
            expect(page.locator("#unsure-list li")).to_have_text([item["short"] for item in unsure])
            assert errors == []
        finally:
            page.close()
