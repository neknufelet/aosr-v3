"""#1342 04 結果（設計稿 IA04），真瀏覽器：一開頁看到總覽、一句結論、3D、五格數字（每格標它那一類的「N 處可能不準」編號）、
「聲學數據」分頁（頻響／低頻／反射／衰減／聽位能量，右邊一直列 N 處可能不準）；全部明細收著，分頁裡的「▸」才打開、捲到那一節，
打開與否、看哪一頁這台瀏覽器記得；字與數字等於伺服器給的那一份。
（不是分區的結果：沒有施工表與匯出、沒有原牆那一格；分區的那一條由 test_gui_zone_result_browser 走真算。）"""
from __future__ import annotations

from pathlib import Path

import httpx
from playwright.sync_api import Browser, ConsoleMessage, Page, expect

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui.caveats import CaveatItem
from aosr.gui.result_summary import ResultSummary
from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import RUN_ID, _save, _serve, browser as browser, result as result
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan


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
            # 不是分區的結果：結論就是伺服器那一句，沒有施工表與匯出、沒有原牆那一格。
            expect(page.locator("#result-headline")).to_have_text(summary["issues_text"])
            for hidden in ("#build-block", "#export-build", "#baseline-box"):
                expect(page.locator(hidden)).to_be_hidden()
            unsure = [item for item in data["caveats"] if item["kind"] == "uncertainty"]
            _figures(page, ResultSummary.model_validate(summary), [CaveatItem.model_validate(item) for item in unsure])
            # 3D：全向聲源（還沒選喇叭）喇叭與主位只畫點（選了喇叭畫箱子與頭：test_gui_result_stage_marks_browser），沒有要貼的地方。
            expect(page.locator("#result-room circle.rs-mark")).to_have_count(3)
            expect(page.locator("#result-room circle.rs-ear")).to_have_count(0)
            expect(page.locator("#result-room polygon")).to_have_count(0)
            expect(page.locator("#result-room line.rs-edge")).to_have_count(12)  # 長方形：外框 12 條邊
            # 頻響分頁先開：主位頻響一支喇叭一條，圖例同數。
            speakers = {item["role"] for item in data["frequency_responses"]}
            expect(page.locator("#summary-chart .rs-key .rs-swatch")).to_have_count(len(speakers))
            # 反射分頁：主位的早期反射一條一根，先選最強那一根；換頁這台瀏覽器記得。
            page.locator('#result-tabs [data-tab="reflect"]').click()
            expect(page.locator("#reflect-chart")).to_be_visible()
            expect(page.locator("#reflect-chart [data-selected=true]")).to_have_count(1)
            expect(page.locator("#unsure-list li")).to_have_count(len(unsure))
            # 「逐條路徑 ▸」：打開明細與反射那一摺、捲到它；重新整理還是開著、還在反射分頁；「收起明細」收回去。
            page.locator('#rs-pane [data-more="reflections-fold"]').click()
            expect(page.locator("#result-more")).to_be_visible()
            assert page.locator("#reflections-fold").evaluate("node => node.open")
            expect(page.locator("#reflections-fold")).to_be_in_viewport()
            page.reload(wait_until="networkidle")
            expect(page.locator("#result-more")).to_be_visible()
            expect(page.locator('#result-tabs [data-tab="reflect"]')).to_have_attribute("aria-selected", "true")
            page.locator("#result-more-close").click()
            expect(page.locator("#result-more")).to_be_hidden()
            for tab, figure in (("decay", "#decay-chart"), ("low", "#low-chart"), ("seats", "#seats-chart")):
                page.locator(f'#result-tabs [data-tab="{tab}"]').click()
                expect(page.locator(figure)).to_be_visible()
            assert errors == []
        finally:
            page.close()


def _figures(page: Page, summary: ResultSummary, unsure: list[CaveatItem]) -> None:
    """五格數字照伺服器那一份；每一格標的是「不確定」裡寫了這一類的那幾條（整份結果都適用的不標在格子上）。"""
    cards = page.locator("#result-figures .rs-figure")
    expect(cards).to_have_count(5)
    assert cards.evaluate_all("nodes => nodes.map(node => [node.dataset.key, node.dataset.verdict])") == [
        [figure.key, figure.verdict] for figure in summary.figures]
    for card, figure in zip(cards.all(), summary.figures, strict=True):
        expect(card.locator(".rs-label")).to_have_text(figure.label)
        expect(card.locator(".rs-number")).to_have_text(figure.value_text)
        expect(card.locator(".rs-before")).to_have_count(0)  # 不是分區的結果：沒有原牆可比，格子裡不提原牆
        expect(card.locator(".rs-note")).not_to_contain_text("原牆")
        expect(card.locator(".rs-tag")).to_have_text([f"N{index + 1}" for index, item in enumerate(unsure)
                                                      if figure.category in item.categories])
    # 第一層只有一個數，而且等於點開之後的標題與條數（上線後看到「5 個數字」和「10 處」並存才改）。
    expect(page.locator("#unsure-button")).to_have_text(f"{len(unsure)} 處可能不準 ▸")
    expect(page.locator("#unsure-title")).to_have_text(f"{len(unsure)} 處可能不準")
    expect(page.locator("#unsure-list li .rs-why")).to_have_text([f"{item.short} ▸" for item in unsure])


def test_a_cut_room_is_drawn_with_its_real_walls(tmp_path: Path, browser: Browser) -> None:
    """後兩角各切 0.8 m 的房間（#1450）：3D 照地板輪廓畫，六段牆各三條邊（地板、天花、直立），不是外框的 12 條。"""
    cut = _run(_with_plan(_scheme("wall-1"), _plan(back_left=BACK_CUT, back_right=BACK_CUT)),
               load_capabilities(config_path("capabilities.toml")))
    _save(tmp_path, cut)
    with _serve(tmp_path) as base:
        with httpx.Client(base_url=base, trust_env=False, timeout=120) as client:
            outline = client.get(f"/api/results/{RUN_ID}").json()["plan"]["outline"]
        assert len(outline) == 6
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"{base}/results/{RUN_ID}", wait_until="networkidle")
            expect(page.locator("#result-room line.rs-edge")).to_have_count(18)
            expect(page.locator("#result-room circle.rs-mark")).to_have_count(3)  # 全向聲源：兩支喇叭與主位都是點
            assert errors == []
        finally:
            page.close()
