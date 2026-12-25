"""04 用聲道顏色與線型分辨主位頻響，總覽與不確定仍有各自的內容。"""
from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Locator, Page, Route, expect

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
    assert {(ORANGE, False), (ORANGE, True)} <= colors
    if tab == "low":
        treated_page.locator('#result-response-controls [data-channel="left"]').click()
        strokes = canvas.evaluate("node => new Promise(resolve => requestAnimationFrame(() => resolve(node.strokes)))")
        colors = {tuple(stroke) for stroke in strokes or []}
        assert {(ORANGE, False), (ORANGE, True)} <= colors
        assert all(color != BLUE for color, _ in colors)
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
    legend = treated_page.locator("#summary-chart .rs-key span")
    for channel, shown in (("L", "R"), ("R", "L")):
        button = controls.get_by_role("button", name=channel, exact=True)
        button.click(timeout=2_000)
        expect(legend).to_have_text([f"{shown} 貼後", f"{shown} 原牆"])
        button.click(timeout=2_000)
    expect(legend).to_have_text(["L 貼後", "R 貼後", "L 原牆", "R 原牆"])


@pytest.mark.parametrize("tab", ["總覽", "頻響", "不確定"], ids=["overview", "response", "unsure"])
def test_primary_legend_matches_the_visible_response_lines(treated_page: Page, tab: str) -> None:
    treated_page.get_by_role("tab", name=tab, exact=True).click()
    controls = treated_page.get_by_role("group", name="看哪一支喇叭")
    left = controls.get_by_role("button", name="L", exact=True)
    right = controls.get_by_role("button", name="R", exact=True)
    original = treated_page.get_by_role("checkbox", name="原牆", exact=True)
    entries = treated_page.locator("#summary-chart .rs-key span")
    left_after = ("L 貼後", "rgb(127, 178, 232)", "solid")
    right_after = ("R 貼後", "rgb(243, 154, 91)", "solid")
    left_original = ("L 原牆", "rgb(127, 178, 232)", "dashed")
    right_original = ("R 原牆", "rgb(243, 154, 91)", "dashed")

    def assert_legend(*expected: tuple[str, str, str]) -> None:
        expect(entries).to_have_text([label for label, _, _ in expected], timeout=2_000)
        for label, color, line_style in expected:
            entry = entries.filter(has_text=re.compile(f"^{label}$"))
            mark = entry.locator("xpath=preceding-sibling::i[1]")
            expect(mark).to_be_visible()
            expect(mark).to_have_css("border-top-color", color)
            expect(mark).to_have_css("border-top-style", line_style)

    assert_legend(left_after, right_after, left_original, right_original)
    left.click()
    assert_legend(right_after, right_original)
    original.uncheck()
    assert_legend(right_after)
    left.click()
    right.click()
    assert_legend(left_after)
    original.check()
    assert_legend(left_after, left_original)
    right.click()
    assert_legend(left_after, right_after, left_original, right_original)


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
    colors = {"L": BLUE, "R": ORANGE}
    legend = page.locator("#summary-chart .rs-key span")
    strokes = page.locator("#summary-chart canvas").evaluate(
        "node => new Promise(resolve => requestAnimationFrame(() => resolve(node.strokes)))")
    assert {tuple(stroke) for stroke in strokes or [] if stroke[0] in (BLUE, ORANGE)} == {
        (color, dashed) for side, color in colors.items() if side in active for dashed in (False, True)}
    expect(legend).to_have_count(2 * len(active))
    for side, button in (("L", left), ("R", right)):
        expect(button).to_have_attribute("aria-pressed", str(side in active).lower())
        expect(legend.filter(has_text=re.compile(rf"^{side} "))).to_have_count(2 if side in active else 0)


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
    for hidden, rgb, color, other in (("right", "rgb(127, 178, 232)", BLUE, ORANGE),
                                      ("left", "rgb(243, 154, 91)", ORANGE, BLUE)):
        toggle = treated_page.locator(f'#speaker-buttons [data-channel="{hidden}"]')
        toggle.click()
        markers = chart.locator(".u-series .u-marker").evaluate_all(
            "nodes => nodes.map(node => [getComputedStyle(node).borderTopColor, getComputedStyle(node).borderTopStyle])")
        assert len(markers) > 1
        assert all(marker == [rgb, "solid"] for marker in markers)
        strokes = canvas.evaluate("node => new Promise(resolve => requestAnimationFrame(() => resolve(node.strokes)))")
        assert [color, False] in strokes
        assert all(stroke[0] != other for stroke in strokes)
        toggle.click()


@pytest.mark.parametrize("tab", ["頻響", "不確定", "低頻"])
def test_r4_original_wall_checkbox_controls_each_overlay(treated_page: Page, tab: str) -> None:
    overlay = treated_page.get_by_role("checkbox", name="原牆", exact=True)
    original_position = overlay.bounding_box()
    assert original_position is not None
    treated_page.get_by_role("tab", name=tab, exact=True).click()
    expect(overlay).to_be_checked(timeout=2_000)
    position = overlay.bounding_box()
    assert position is not None and position["x"] == original_position["x"]
    canvas = treated_page.locator("#rs-pane canvas")
    legend = treated_page.locator("#rs-pane .rs-key")
    for checked in (False, True):
        overlay.set_checked(checked)
        strokes = canvas.evaluate("node => new Promise(resolve => requestAnimationFrame(() => resolve(node.strokes)))")
        assert {tuple(stroke) for stroke in strokes if stroke[0] in (BLUE, ORANGE) and stroke[1]} == (
            {(BLUE, True), (ORANGE, True)} if checked else set())
        expect(legend.get_by_text("原牆")).to_have_count(2 if checked else 0)
    overlay.uncheck()
    treated_page.get_by_role("tab", name="總覽", exact=True).click()
    expect(overlay).not_to_be_checked()


# 用真的結果頁和兩組不同數值的曲線。原本一個周圍點會畫單線，這裡加一個周圍點才有兩條真正的淡帶。
def _extra_surrounding_point(route: Route) -> None:
    data = route.fetch().json()
    for role, values in (("left", (3.2, 1.1)), ("right", (5.7, 2.4))):
        extra = next(item for item in data["frequency_responses"]
                     if item["role"] == role and item["receiver_role"] == "surrounding")
        data["frequency_responses"].append({**extra, "receiver_id": "extra-test-seat"})
        plots = data["frequency_plot_data"][role]
        plots.append([level + values[1] if level is not None else None for level in plots[-1]])
        # 低頻分頁畫計分曲線、不畫總能量那一份（#2163）：這裡多加兩個點，兩頁的點數不同才分得出畫的是哪一份。
        curves = data["summary"]["low_frequency"]["curves"]
        around = next(item for item in curves if item["role"] == role and item["receiver_role"] == "surrounding")
        curves.extend({**around, "receiver_id": f"extra-test-seat-{at}", "level_db": [
            level + values[1] * at if level is not None else None for level in around["level_db"]]} for at in (1, 2))
        figures = (*data["summary"]["figures"], *data["summary"]["low_frequency"]["figures"])
        for key, value in zip(("low_ripple", "seats"), values, strict=True):
            next(entry for entry in figures if entry["key"] == key).setdefault("channels", {})[role] = f"{value} dB"
    route.fulfill(json=data)


BAND_PAINT = """() => {
    const fill = CanvasRenderingContext2D.prototype.fill;
    const sample = document.createElement("canvas").getContext("2d");
    CanvasRenderingContext2D.prototype.fill = function (...args) {
        sample.clearRect(0, 0, 1, 1);
        sample.fillStyle = this.fillStyle;
        sample.fillRect(0, 0, 1, 1);
        (this.canvas.fills ??= []).push([...sample.getImageData(0, 0, 1, 1).data]);
        return fill.apply(this, args);
    };
}"""


@pytest.mark.parametrize("tab, around, l_values, r_values", [
    ("聽位", 2, ("1.1 dB",), ("2.4 dB",)),
    ("低頻", 3, ("3.2 dB", "1.1 dB"), ("5.7 dB", "2.4 dB")),
])
def test_r4_each_enabled_channel_draws_its_own_band_values_and_legend(
        treated_page: Page, tab: str, around: int, l_values: tuple[str, ...], r_values: tuple[str, ...]) -> None:
    treated_page.route(f"**/api/results/{RUN_ID}", _extra_surrounding_point)
    treated_page.add_init_script(f"({BAND_PAINT})()")
    treated_page.reload(wait_until="domcontentloaded")
    treated_page.get_by_role("tab", name=tab, exact=True).click()
    group = treated_page.get_by_role("group", name="看哪一支喇叭")
    expect(group.get_by_role("button")).to_have_text(["L", "R"], timeout=2_000)
    left, right = group.get_by_role("button").all()
    expect(left).to_have_css("background-color", "rgb(127, 178, 232)")
    expect(right).to_have_css("background-color", "rgb(243, 154, 91)")
    _assert_bands_and_values(treated_page, l_values, r_values)
    expect(treated_page.locator("#rs-pane > .rs-cap").first).to_contain_text(f"{around} 個周圍點", timeout=2_000)
    right.click()
    expect(left).to_be_disabled()
    _assert_bands_and_values(treated_page, l_values, ())
    right.click()
    left.click()
    expect(right).to_be_disabled()
    _assert_bands_and_values(treated_page, (), r_values)


def _assert_bands_and_values(page: Page, l_values: tuple[str, ...], r_values: tuple[str, ...]) -> None:
    numbers = page.locator("#rs-pane .rs-big")
    legend = page.locator("#rs-pane .rs-key")
    canvas = page.locator("#rs-pane canvas")
    paint = canvas.evaluate("""node => new Promise(resolve => requestAnimationFrame(() => resolve({
        fills: node.fills || [], strokes: node.strokes || []
    })))""")
    for role, values, rgb, hex_color in (("L", l_values, (127, 178, 232), BLUE),
                                          ("R", r_values, (243, 154, 91), ORANGE)):
        expect(numbers.locator(f'[data-channel="{role}"] b')).to_have_text(list(values))
        assert any(max(abs(actual - wanted) for actual, wanted in zip(
            paint_rgb, rgb, strict=True)) < 6 and 0 < alpha < 255 for *paint_rgb, alpha in paint["fills"]) == bool(values)
        assert any(color == hex_color for color, _ in paint["strokes"]) == bool(values)
        marks = legend.get_by_text(re.compile(rf"^{role} "))
        if values:
            expect(marks.first).to_be_visible()
        else:
            expect(marks).to_have_count(0)


def test_r4_reflection_channels_filter_stems_in_the_shared_toolbar(treated_page: Page) -> None:
    treated_page.get_by_role("tab", name="反射", exact=True).click()
    buttons = treated_page.get_by_role("group", name="看哪一支喇叭").get_by_role("button")
    expect(buttons).to_have_text(["L", "R"], timeout=2_000)
    left, right = buttons.all()
    for role, rgb in (("left", "rgb(127, 178, 232)"), ("right", "rgb(243, 154, 91)")):
        stems = treated_page.locator(f'#reflect-chart g[data-channel="{role}"] .rs-stem')
        expect(stems.first).to_have_css("stroke", rgb)
    left.click()
    expect(right).to_be_disabled()
    expect(treated_page.locator('#reflect-chart g[data-channel="left"]')).to_have_count(0)
    expect(treated_page.locator('#reflect-chart g[data-channel="right"]').first).to_be_visible()


def test_r4_frequency_details_default_to_both_channels(treated_page: Page) -> None:
    chart = treated_page.locator("#chart .u-legend")
    buttons = treated_page.locator("#speaker-buttons button")
    expect(buttons).to_have_text(["L", "R"], timeout=2_000)
    left, right = buttons.all()
    expect(chart).to_contain_text("左聲道")
    expect(chart).to_contain_text("右聲道")
    right.click()
    expect(left).to_be_disabled()
    expect(chart).to_contain_text("左聲道")
    expect(chart).not_to_contain_text("右聲道")
