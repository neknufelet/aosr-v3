"""04 用聲道顏色與線型分辨主位頻響，總覽與不確定仍有各自的內容。"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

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


BASELINE_ID = "b" * 32


@pytest.fixture
def treated_page(tmp_path: Path, browser: Browser, result: SchemeResult) -> Iterator[Page]:
    _save(tmp_path, result)
    (tmp_path / "results" / f"{BASELINE_ID}.json").write_text(result.model_dump_json(), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.add_init_script(f"({STROKES})()")
        _routes(page, [_zones("done", baseline_run_id=BASELINE_ID)], [], [])
        page.goto(f"{base}/results/{RUN_ID}", wait_until="domcontentloaded")
        expect(page.locator("#result-overlay")).to_be_visible(timeout=60_000)
        yield page
        assert watched.page_errors == []


Answer = dict[str, Any]  # 伺服器回的整份結果（JSON），考卷只改其中幾格
Change = Callable[[Answer], None]


class HeldOriginal:
    """重新整理結果頁，把原牆扣在考卷手上：先停在「貼後畫好了、原牆還沒到」，:meth:`release` 才放行。
    原牆是頁面另外抓的第二份結果，慢機器上伺服器光算這一份就要好幾秒（#2194）：不靠原牆的先核，要原牆的放行之後才核。

    兩份回應都在重新整理之前由考卷自己跟伺服器拿齊（拿不到就在這一題紅），攔截函式只把請求扣下、不等伺服器也不判對錯：
    這一題紅了也沒有半路上的回呼拖垮下一題。交出備好的那一份之前，在考題這邊先核頁面真的送對了請求（:meth:`_take`）。"""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.held: list[Route] = []
        self.original: Answer = {}
        # 「原牆」欄名：讀到原牆才出現，跟圖在同一趟重畫（result_summary.js 的 loadBaseline）；每一頁都有這一格。
        self.arrived = page.locator("#result-figure-before:not([hidden])")

    def _url(self, run_id: str) -> str:
        return self.page.url.replace(f"/results/{RUN_ID}", f"/api/results/{run_id}")

    def _take(self, run_id: str) -> Route:
        """等頁面要這一份的請求被扣下（最多約 30 秒），核恰好一筆、是 GET、網址一字不差，才交出來。"""
        for _ in range(600):
            if any(f"/{run_id}" in route.request.url for route in self.held):
                break
            self.page.wait_for_timeout(50)
        sent = [route for route in self.held if f"/{run_id}" in route.request.url]  # 等完才點名：最後一次等待裡才到的也算
        assert [(route.request.method, route.request.url) for route in sent] == [("GET", self._url(run_id))]
        self.held.remove(sent[0])
        return sent[0]

    def _answer(self, run_id: str, change: Change | None) -> Answer:
        response = self.page.request.get(self._url(run_id))
        assert response.ok, response.status
        data: Answer = response.json()
        if change is not None:
            change(data)
        return data

    def reload(self, tab: str, change: Change, change_original: Change | None = None) -> None:
        """重新整理、點到那一頁；原牆還沒到，左右兩顆按鈕也要在。"""
        page, view = self.page, self._answer(RUN_ID, change)
        self.original = self._answer(BASELINE_ID, change_original)
        # 網址後面多帶了 ?… 也扣下來，才核得到它送錯。
        page.route(re.compile(rf"/api/results/({RUN_ID}|{BASELINE_ID})(\?|$)"), lambda route: self.held.append(route))
        page.reload(wait_until="domcontentloaded")
        self._take(RUN_ID).fulfill(json=view)
        page.get_by_role("tab", name=re.compile(rf"^{tab}( \d+)?$")).click()
        expect(page.get_by_role("group", name="看哪一支喇叭").get_by_role("button")).to_have_text(["L", "R"], timeout=2_000)
        expect(self.arrived).to_have_count(0)

    def release(self) -> None:
        """放行原牆，等它整份讀完、畫上去。"""
        route = self._take(BASELINE_ID)
        with self.page.expect_request_finished(lambda request: request.url == route.request.url):
            route.fulfill(json=self.original)
        expect(self.arrived).to_have_count(1)


@pytest.fixture
def original_wall(treated_page: Page) -> Iterator[HeldOriginal]:
    wall = HeldOriginal(treated_page)
    yield wall
    for route in wall.held:  # 考卷在放行之前就紅了：扣著的請求在這裡結束，不留到關頁
        route.abort()


def test_overview_names_the_treatment_consistently(treated_page: Page) -> None:
    expect(treated_page.get_by_role("tab", name="總覽", exact=True)).to_have_attribute("aria-selected", "true")
    expect(treated_page.get_by_role("heading", name="原牆 → 貼後", exact=True)).to_be_visible()
    expect(treated_page.locator("#baseline-say")).to_contain_text("原牆 → 貼後")
    for tab in ("總覽", "頻響", "低頻", "不確定"):
        treated_page.get_by_role("tab", name=re.compile(rf"^{tab}( \d+)?$")).click()
        expect(treated_page.locator("#content")).not_to_contain_text(re.compile("貼前|改造後"))
        expect(treated_page.locator("#rs-pane .rs-key")).to_contain_text("貼後")


@pytest.mark.parametrize("tab", ["overview", "response", "low", "unsure"])
def test_response_chart_uses_the_page_background_and_channel_line_styles(treated_page: Page, tab: str) -> None:
    treated_page.locator(f'#result-tabs [data-tab="{tab}"]').click()
    if tab == "low":  # 低頻的原牆預設是灰細虛線，勾了才上左右的顏色
        treated_page.get_by_role("checkbox", name="原牆分左右", exact=True).check()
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
    treated_page.get_by_role("tab", name=re.compile(r"^不確定")).click()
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
    treated_page.get_by_role("tab", name=re.compile(rf"^{tab}( \d+)?$")).click()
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
    treated_page.get_by_role("tab", name=re.compile(rf"^{tab}( \d+)?$")).click()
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
        treated_page.get_by_role("tab", name=re.compile(rf"^{tab}( \d+)?$")).click()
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


@pytest.mark.parametrize("tab", ["頻響", "不確定"])
def test_r4_original_wall_checkbox_controls_each_overlay(treated_page: Page, tab: str) -> None:
    overlay = treated_page.get_by_role("checkbox", name="原牆", exact=True)
    original_position = overlay.bounding_box()
    assert original_position is not None
    treated_page.get_by_role("tab", name=re.compile(rf"^{tab}( \d+)?$")).click()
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
def _extra_surrounding_point(data: Answer) -> None:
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
        treated_page: Page, original_wall: HeldOriginal, tab: str, around: int, l_values: tuple[str, ...], r_values: tuple[str, ...]) -> None:
    treated_page.add_init_script(f"({BAND_PAINT})()")
    original_wall.reload(tab, _extra_surrounding_point)
    group = treated_page.get_by_role("group", name="看哪一支喇叭")
    expect(group.get_by_role("button")).to_have_text(["L", "R"], timeout=2_000)
    left, right = group.get_by_role("button").all()
    expect(left).to_have_css("background-color", "rgb(127, 178, 232)")
    expect(right).to_have_css("background-color", "rgb(243, 154, 91)")
    if tab == "低頻":
        treated_page.get_by_role("checkbox", name="座位範圍", exact=True).check()
    _assert_bands_and_values(treated_page, l_values, r_values)
    expect(treated_page.locator("#rs-pane > .rs-cap").first).to_contain_text(f"{around} 個周圍點", timeout=2_000)

    def switch_channels() -> None:
        right.click()
        expect(left).to_be_disabled()
        _assert_bands_and_values(treated_page, l_values, ())
        right.click()
        left.click()
        expect(right).to_be_disabled()
        _assert_bands_and_values(treated_page, (), r_values)

    switch_channels()
    original_wall.release()  # 以上都不靠原牆；左邊關著時原牆到了、整塊重畫：選擇、淡帶與數字照舊
    expect(right).to_be_disabled()
    _assert_bands_and_values(treated_page, (), r_values)
    left.click()
    _assert_bands_and_values(treated_page, l_values, r_values)
    switch_channels()
    original_wall.reload(tab, _extra_surrounding_point)  # 原牆一頁只到一次：再來一遍，這次左右都開著等它到
    if tab == "低頻":
        treated_page.get_by_role("checkbox", name="座位範圍", exact=True).check()
    _assert_bands_and_values(treated_page, l_values, r_values)
    original_wall.release()  # 放行到核對之間什麼都不按：再按一次就會重畫，蓋掉原牆到的那一趟畫錯的
    _assert_bands_and_values(treated_page, l_values, r_values)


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


GREY = "#a3a7ae"
PAINT = """node => new Promise(resolve => requestAnimationFrame(() => resolve({
    fills: (node.fills || []).filter(([, , , alpha]) => alpha > 0 && alpha < 255).length,
    lines: (node.strokes || []).map(([color, dashed]) => `${color} ${dashed ? "虛" : "實"}`)})))"""
# 記下低頻那張圖每次畫出來的縱軸上下界（圖表物件藏在頁面程式裡，從建立那一步攔）。
SCALES = """() => {
    let real;
    window.lowScales = [];
    Object.defineProperty(window, "uPlot", {configurable: true, get: () => real, set: (made) => {
        real = new Proxy(made, {construct(target, [options, data, place]) {
            const chart = new target(options, data, place);
            if (place.id === "low-chart") requestAnimationFrame(() => {
                window.lowScales.push([chart.scales.y.min, chart.scales.y.max]);
                window.lowZeroAt = chart.valToPos(0, "y");
            });
            return chart;
        }});
    }});
}"""


def _low_with_two_places(data: Answer) -> None:
    """兩個靠很近的標註（左邊那支的凹洞、左右差），右邊的原牆整條低 40 dB：兩條原牆分得開，縱軸也看得出有沒有跟著開關跳。"""
    words = {"title_text": "第一行", "place_text": "約 95 Hz", "note_text": "小字", "marked": True}
    data["summary"]["low_frequency"]["places"] = [
        {**words, "component": "dip", "mark_text": "寬凹洞最深", "low_hz": 90.0, "high_hz": 100.0, "roles": ["left"]},
        {**words, "component": "side", "mark_text": "左右差主要在這段", "low_hz": 101.0, "high_hz": 115.0, "roles": ["left", "right"]},
        {**words, "component": "quiet", "mark_text": "不標的那一格", "low_hz": 40.0, "high_hz": 50.0, "roles": [], "marked": False}]


def _lower_right_original(data: Answer) -> None:
    for curve in data["summary"]["low_frequency"]["curves"]:
        if curve["role"] == "right":
            curve["level_db"] = [None if level is None else level - 40 for level in curve["level_db"]]


def test_low_tab_opens_with_two_solid_lines_and_keeps_the_rest_behind_switches(treated_page: Page, original_wall: HeldOriginal) -> None:
    """低頻分頁一打開只有貼後兩條實線當主角：原牆是灰細虛線、座位範圍不畫；開關打得開原本每一條，縱軸不跟著跳。"""
    page = treated_page
    page.add_init_script(f"({BAND_PAINT})()")
    page.add_init_script(f"({SCALES})()")
    original_wall.reload("低頻", _low_with_two_places, _lower_right_original)
    original, split, bands = (page.get_by_role("checkbox", name=name, exact=True) for name in ("原牆", "原牆分左右", "座位範圍"))
    legend, canvas = page.locator("#low-chart .rs-key span"), page.locator("#low-chart canvas")
    after = ["L 貼後", "R 貼後"]
    solid = {f"{BLUE} 實", f"{ORANGE} 實"}

    def assert_drawn(words: list[str], lines: set[str], *, bands_drawn: bool) -> None:
        expect(legend).to_have_text(words)
        paint = canvas.evaluate(PAINT)
        assert {line for line in paint["lines"] if line.split()[0] in (BLUE, ORANGE, GREY)} == lines
        assert (paint["fills"] > 0) == bands_drawn

    expect(bands).not_to_be_checked()
    assert_drawn(after, solid, bands_drawn=False)
    original_wall.release()
    expect(original).to_be_checked()
    expect(split).not_to_be_checked()
    expect(bands).not_to_be_checked()
    assert_drawn([*after, "原牆（L、R 各一條）"], {*solid, f"{GREY} 虛"}, bands_drawn=False)
    split.check()
    assert_drawn([*after, "L 原牆", "R 原牆"], {*solid, f"{BLUE} 虛", f"{ORANGE} 虛"}, bands_drawn=False)
    split.uncheck()
    original.uncheck()
    expect(split).to_be_hidden()
    assert_drawn(after, solid, bands_drawn=False)
    bands.check()
    assert_drawn([*after, "L 座位範圍", "R 座位範圍"], solid, bands_drawn=True)
    expect(page.locator("#rs-pane > .rs-cap").first).to_contain_text("個周圍點的範圍")
    bands.uncheck()
    original.check()
    # 有原牆之後每一次重畫縱軸都一樣，而且裝得下低 40 dB 的那一條。
    scales = page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => resolve(window.lowScales)))")[-6:]
    assert len(scales) == 6 and len({tuple(scale) for scale in scales}) == 1
    low, high = scales[0]
    assert high - low >= 40 and low % 5 == high % 5 == 0


def _flat_low(data: Answer) -> None:
    for curve in data["summary"]["low_frequency"]["curves"]:
        curve["level_db"] = [None if level is None else 0.0 for level in curve["level_db"]]


def test_low_tab_keeps_a_height_when_every_curve_is_flat(treated_page: Page, original_wall: HeldOriginal) -> None:
    """每一條都剛好 0 dB（整 5 dB 倍數）：縱軸還是有高度，0 dB 落在畫圖區裡。"""
    page = treated_page
    page.add_init_script(f"({SCALES})()")
    original_wall.reload("低頻", _flat_low, _flat_low)
    expect(page.locator("#low-chart .rs-key span")).to_have_text(["L 貼後", "R 貼後"])
    original_wall.release()
    expect(page.locator("#low-chart .rs-key span")).to_have_text(["L 貼後", "R 貼後", "原牆（L、R 各一條）"])  # 原牆那一份也畫好了
    # NaN 直接傳回來不好比：先轉成字。
    low, high, zero_at, tall = page.evaluate("""() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() =>
        resolve([...window.lowScales.at(-1), String(window.lowZeroAt), document.querySelector('#low-chart .u-over').clientHeight]))))""")
    assert (low, high) == (-5, 5)
    assert float(zero_at) == pytest.approx(tall / 2, abs=1)


def _left_without_surrounding(data: Answer) -> None:
    low = data["summary"]["low_frequency"]
    low["curves"] = [curve for curve in low["curves"] if curve["role"] != "left" or curve["receiver_role"] == "primary"]
    assert any(curve["receiver_role"] == "surrounding" for curve in low["curves"])


def test_low_tab_only_explains_the_seat_range_while_it_is_drawn(treated_page: Page, original_wall: HeldOriginal) -> None:
    """只有右邊那支有周圍點：勾了座位範圍再關掉右邊，開關收起來、淡帶沒了，圖說也不准再講淡帶；開回來照舊。"""
    page = treated_page
    original_wall.reload("低頻", _left_without_surrounding)
    bands, caption = page.locator("#result-bands-label"), page.locator("#rs-pane > .rs-cap").first
    legend = page.locator("#low-chart .rs-key span")
    page.get_by_role("checkbox", name="座位範圍", exact=True).check()
    expect(caption).to_contain_text("個周圍點的範圍")
    expect(legend.filter(has_text="座位範圍")).to_have_text(["R 座位範圍"])
    right = page.get_by_role("group", name="看哪一支喇叭").get_by_role("button", name="R", exact=True)
    right.click()
    expect(bands).to_be_hidden()
    expect(legend.filter(has_text="座位範圍")).to_have_count(0)
    expect(caption).to_contain_text("主位聽到的低頻")
    assert "淡帶" not in caption.inner_text()
    original_wall.release()  # 以上都不靠原牆；原牆到了整塊重畫，關掉的右邊不准自己開回來
    expect(bands).to_be_hidden()
    assert "淡帶" not in caption.inner_text()
    right.click()
    expect(bands).to_be_visible()
    expect(caption).to_contain_text("個周圍點的範圍")


def test_low_tab_marks_the_named_places_without_covering_each_other(treated_page: Page, original_wall: HeldOriginal) -> None:
    """上面每一格都寫；圖上只標該標的，兩個字不疊、不出圖；只看一支時，左右差與另一支的凹洞不標。"""
    page = treated_page
    original_wall.reload("低頻", _low_with_two_places)
    names, shades = page.locator("#low-chart .rs-place-name"), page.locator("#low-chart .rs-place-shade")
    expect(page.locator(".rs-places > div")).to_have_count(3)
    expect(page.locator(".rs-place-at").first).to_have_text("約 95 Hz")
    for width in (1440, 420):
        page.set_viewport_size({"width": width, "height": 1000})
        expect(names).to_have_text(["寬凹洞最深", "左右差主要在這段"])
        boxes = page.evaluate("""() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => {
            const box = (node) => { const {left, right} = node.getBoundingClientRect(); return [left, right]; };
            resolve([...document.querySelectorAll("#low-chart .u-over, #low-chart .rs-place-name, #low-chart .rs-place-shade")]
                .map((node) => [node.className, ...box(node)]));
        })))""")
        plot, = ((left, right) for kind, left, right in boxes if kind == "u-over")
        spots = [(left, right) for kind, left, right in boxes if kind == "rs-place-name"]
        assert spots[0][1] <= spots[1][0]
        assert all(plot[0] - 1 <= left < right <= plot[1] + 1 for kind, left, right in boxes if kind != "u-over")
    page.set_viewport_size({"width": 1440, "height": 1000})
    channels = page.get_by_role("group", name="看哪一支喇叭")
    for original_arrives in (False, True):  # 第一輪原牆都還沒到；第二輪關著 R 時原牆到了、整塊重畫，標註照舊
        for hidden, left_over in (("R", ["寬凹洞最深"]), ("L", [])):
            toggle = channels.get_by_role("button", name=hidden, exact=True)
            toggle.click()
            expect(names).to_have_text(left_over)
            expect(shades).to_have_count(len(left_over))
            if original_arrives and hidden == "R":
                original_wall.release()
                expect(names).to_have_text(left_over)
                expect(shades).to_have_count(len(left_over))
            toggle.click()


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


# 記下圖上真的畫了哪些數字：uPlot 收到的那一份。
PLOTTED = """() => {
    const original = window.uPlot;
    window.drawn = [];
    window.uPlot = class extends original { constructor(options, data, target) { super(options, data, target); window.drawn.push(data); } };
}"""


def _rough(curve: Sequence[float | None]) -> float:
    """一條線上相鄰兩點差的總和：越平越小。"""
    known = [value for value in curve if value is not None]
    return math.fsum(abs(a - b) for a, b in zip(known, known[1:], strict=False))


def _picked(page: Page, choose: Callable[[], object]) -> list[list[float | None]]:
    """做一個動作，等圖重畫，回最後一張圖的資料。"""
    page.evaluate("window.drawn = []")
    choose()
    page.wait_for_function("window.drawn.length > 0")
    data: list[list[float | None]] = page.evaluate("window.drawn.at(-1)")
    return data


def test_smoothing_only_changes_the_drawn_line_and_says_so(treated_page: Page) -> None:
    """頻響圖的「平滑」：開頁是原始、逐點等於伺服器給的；選了寬度線變平、標「計分照原始曲線」；選回原始逐點還原（#2263）。"""
    page = treated_page
    view = page.request.get(page.url.replace("/results/", "/api/results/")).json()
    raw = [curve for data in view["frequency_plot_data"].values() for curve in data[1:]]
    page.evaluate(PLOTTED)
    controls, note = page.locator("#result-response-controls"), page.locator("#rs-pane .smoothing-note")
    select = controls.get_by_label("平滑")
    expect(select).to_have_value("")
    expect(select.locator("option")).to_have_text(["原始", "1/24 八度", "1/12 八度", "1/6 八度", "1/3 八度"])
    before = _picked(page, lambda: page.get_by_role("tab", name="頻響", exact=True).click())
    assert before[1:] and all(curve in raw for curve in before[1:])
    expect(note).to_have_count(0)
    select.select_option("1/3")
    expect(note).to_have_text("只改顯示，計分用原始曲線")
    after: list[list[float]] = page.evaluate("window.drawn.at(-1)")
    assert after[0] == before[0] and after[1:] != before[1:]
    assert all(_rough(new) < _rough(old) for new, old in zip(after[1:], before[1:], strict=True))
    # 數字那幾格不因此改變；相減用的聽位、反射沒有這個選單，低頻有、照樣標；全部明細那張圖跟著同一個選擇。
    page.get_by_role("tab", name="低頻", exact=True).click()
    expect(note).to_have_text("只改顯示，計分用原始曲線")
    for name in ("反射", "聽位"):
        page.get_by_role("tab", name=name, exact=True).click()
        expect(select).to_be_hidden()
        expect(note).to_have_count(0)
    page.get_by_role("tab", name="頻響", exact=True).click()
    page.locator('#rs-pane [data-more="response-section"]').click()
    expect(page.locator("#response-section .smoothing-note")).to_have_text("只改顯示，計分用原始曲線")
    page.locator("#response-section").get_by_label("平滑").select_option("")
    expect(select).to_have_value("")
    expect(page.locator(".smoothing-note")).to_have_count(0)
    page.locator("#result-more-close").click()
    again = _picked(page, lambda: page.get_by_role("tab", name="頻響", exact=True).click())
    assert again == before
    # 伺服器算不出來：退回原始、照實說，不留一張空圖。
    page.route("**/api/frequency-smoothing", lambda route: route.fulfill(status=400, json={"error": "平滑"}))
    select.select_option("1/6")
    expect(note).to_have_text("平滑算不出來，畫的是原始曲線")
    expect(select).to_have_value("")
    assert page.evaluate("window.drawn.at(-1)") == before


def test_going_back_to_a_result_never_shows_a_smoothing_the_chart_does_not_use(treated_page: Page) -> None:
    """選了平滑、離開、按瀏覽器的上一頁回來（#2262 讓人在幾頁之間來回）：圖重畫成原始，選單也要是「原始」，不能還寫著 1/3。"""
    page = treated_page
    select = page.locator("#result-response-controls").get_by_label("平滑")
    select.select_option("1/3")
    expect(page.locator("#rs-pane .smoothing-note")).to_have_text("只改顯示，計分用原始曲線")
    page.goto(page.url.split("/results/")[0] + "/")
    page.go_back()
    expect(page.locator("#content")).to_be_visible()
    page.wait_for_load_state("load")
    page.wait_for_timeout(300)  # 瀏覽器把舊的選擇填回去，在這一格長出來之後
    expect(page.locator("#rs-pane .smoothing-note")).to_have_count(0)
    expect(select).to_have_value("")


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
