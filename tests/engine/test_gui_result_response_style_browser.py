"""04 用聲道顏色與線型分辨主位頻響，總覽與不確定仍有各自的內容。"""
from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Locator, Page, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_baseline_auto_browser import _routes, _zones
from tests.engine.test_gui_browser import RUN_ID, _open, _save, _serve, browser as browser, result as result

# 比較頁色票的藍、橘。記下 Canvas 實際畫線時的色碼與虛線，避免只驗圖例做對。
BLUE = "#7fb2e8"
ORANGE = "#f39a5b"
STROKES = """() => {
    const stroke = CanvasRenderingContext2D.prototype.stroke;
    CanvasRenderingContext2D.prototype.stroke = function (...args) {
        (this.canvas.strokes ??= []).push([this.strokeStyle, this.getLineDash().length > 0]);
        return stroke.apply(this, args);
    };
}"""
BACKGROUNDS = """(canvas) => {
    let painted = canvas;
    while (getComputedStyle(painted).backgroundColor === "rgba(0, 0, 0, 0)") {
        painted = painted.parentElement;
    }
    return [getComputedStyle(painted).backgroundColor, getComputedStyle(document.body).backgroundColor];
}"""


@pytest.fixture
def treated_page(tmp_path: Path, browser: Browser, result: SchemeResult) -> Iterator[Page]:
    _save(tmp_path, result)
    baseline_id = "b" * 32
    (tmp_path / "results" / f"{baseline_id}.json").write_text(result.model_dump_json(), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.add_init_script(f"({STROKES})()")
        _routes(page, [_zones("done", baseline_run_id=baseline_id)], [], [])
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.locator("#result-overlay")).to_be_visible(timeout=60_000)
        yield page
        assert watched.page_errors == []


def test_overview_names_the_treatment_consistently(treated_page: Page) -> None:
    expect(treated_page.get_by_role("tab", name="總覽", exact=True)).to_have_attribute("aria-selected", "true")
    expect(treated_page.get_by_role("heading", name="原牆 → 貼後", exact=True)).to_be_visible()
    expect(treated_page.locator("#baseline-say")).to_contain_text("原牆 → 貼後")
    for tab in ("總覽", "頻響", "低頻", "不確定"):
        treated_page.get_by_role("tab", name=tab, exact=True).click()
        expect(treated_page.locator("#content")).not_to_contain_text(re.compile("貼前|改造後"))
        expect(treated_page.locator("#rs-pane .rs-key")).to_contain_text("貼後")


@pytest.mark.parametrize("tab", ["overview", "response", "low", "unsure"])
def test_response_chart_uses_the_page_background_and_channel_line_styles(treated_page: Page, tab: str) -> None:
    treated_page.locator(f'#result-tabs [data-tab="{tab}"]').click()
    canvas = treated_page.locator("#rs-pane canvas")
    expect(canvas).to_be_visible()
    strokes = canvas.evaluate("node => new Promise(resolve => requestAnimationFrame(() => resolve(node.strokes)))")
    colors = {tuple(stroke) for stroke in strokes or []}
    assert {(BLUE, False), (BLUE, True)} <= colors
    if tab == "low":
        treated_page.locator('#rs-pane [data-role="right"]').click()
        strokes = canvas.evaluate("node => new Promise(resolve => requestAnimationFrame(() => resolve(node.strokes)))")
        colors = {tuple(stroke) for stroke in strokes or []}
    assert {(ORANGE, False), (ORANGE, True)} <= colors
    actual, page_background = canvas.evaluate(BACKGROUNDS)
    assert actual == page_background


def test_overview_chart_has_no_separate_background(treated_page: Page) -> None:
    canvas = treated_page.locator("#summary-chart canvas")
    actual, page_background = canvas.evaluate(BACKGROUNDS)
    assert actual == page_background


def test_uncertainty_can_switch_channels_without_showing_the_overview_cards(treated_page: Page) -> None:
    treated_page.get_by_role("tab", name="不確定", exact=True).click()
    expect(treated_page.locator("#unsure-section")).to_be_visible()
    expect(treated_page.locator("#result-treatment-title")).to_be_hidden()
    controls = treated_page.get_by_role("group", name="看哪一支喇叭")
    legend = treated_page.locator("#summary-chart .rs-key")
    for channel, word, other in (("L", "右聲道", "左聲道"), ("R", "左聲道", "右聲道")):
        button = controls.get_by_role("button", name=channel, exact=True)
        button.click(timeout=2_000)
        expect(legend).to_contain_text(word)
        expect(legend).not_to_contain_text(other)
        button.click(timeout=2_000)
    expect(legend).to_contain_text("左聲道")
    expect(legend).to_contain_text("右聲道")


@pytest.mark.parametrize("tab", ["總覽", "頻響", "不確定"])
def test_primary_frequency_channels_stay_on_until_toggled(treated_page: Page, tab: str) -> None:
    treated_page.get_by_role("tab", name=tab, exact=True).click()
    controls = treated_page.get_by_role("group", name="看哪一支喇叭")
    buttons = controls.get_by_role("button")
    expect(buttons).to_have_text(["L", "R"], timeout=2_000)
    left, right = buttons.all()
    expect(left).to_have_css("background-color", "rgb(127, 178, 232)")
    expect(right).to_have_css("background-color", "rgb(243, 154, 91)")
    _assert_visible_channels(treated_page, left, right, {"L", "R"})

    left.click()
    _assert_visible_channels(treated_page, left, right, {"R"})
    expect(left).to_have_css("border-top-color", "rgb(127, 178, 232)")
    expect(right).to_be_disabled()
    right.evaluate("node => node.click()")
    _assert_visible_channels(treated_page, left, right, {"R"})

    left.click()
    _assert_visible_channels(treated_page, left, right, {"L", "R"})
    right.click()
    _assert_visible_channels(treated_page, left, right, {"L"})
    expect(right).to_have_css("border-top-color", "rgb(243, 154, 91)")
    expect(left).to_be_disabled()
    left.evaluate("node => node.click()")
    _assert_visible_channels(treated_page, left, right, {"L"})

    right.click()
    _assert_visible_channels(treated_page, left, right, {"L", "R"})


def _assert_visible_channels(page: Page, left: Locator, right: Locator, active: set[str]) -> None:
    expected = {"L": ("左聲道", BLUE), "R": ("右聲道", ORANGE)}
    legend = page.locator("#summary-chart .rs-key span")
    strokes = page.locator("#summary-chart canvas").evaluate(
        "node => new Promise(resolve => requestAnimationFrame(() => resolve(node.strokes)))")
    assert {tuple(stroke) for stroke in strokes or [] if stroke[0] in (BLUE, ORANGE)} == {
        (color, dashed) for side, (_, color) in expected.items() if side in active for dashed in (False, True)}
    expect(legend).to_have_count(2 * len(active))
    for side, button in (("L", left), ("R", right)):
        speaker, _ = expected[side]
        expect(button).to_have_attribute("aria-pressed", str(side in active).lower())
        expect(legend.filter(has_text=speaker)).to_have_count(2 if side in active else 0)


def test_primary_frequency_channel_selection_persists_across_tabs(treated_page: Page) -> None:
    controls = treated_page.get_by_role("group", name="看哪一支喇叭")
    left, right = (controls.get_by_role("button", name=name, exact=True) for name in ("L", "R"))
    expect(right).to_be_visible(timeout=2_000)
    right.click()
    for tab in ("頻響", "不確定", "總覽"):
        treated_page.get_by_role("tab", name=tab, exact=True).click()
        _assert_visible_channels(treated_page, left, right, {"L"})


def test_frequency_details_keep_the_channel_color_at_each_position(treated_page: Page) -> None:
    chart = treated_page.locator("#chart")
    canvas = chart.locator("canvas")
    expect(canvas).to_be_visible()
    for role, rgb, color, other in (("left", "rgb(127, 178, 232)", BLUE, ORANGE),
                                    ("right", "rgb(243, 154, 91)", ORANGE, BLUE)):
        treated_page.locator(f'#speaker-buttons [data-role="{role}"]').click()
        markers = chart.locator(".u-series .u-marker").evaluate_all(
            "nodes => nodes.map(node => [getComputedStyle(node).borderTopColor, getComputedStyle(node).borderTopStyle])")
        assert len(markers) > 1
        assert all(marker == [rgb, "solid"] for marker in markers)
        strokes = canvas.evaluate("node => new Promise(resolve => requestAnimationFrame(() => resolve(node.strokes)))")
        assert [color, False] in strokes
        assert all(stroke[0] != other for stroke in strokes)
