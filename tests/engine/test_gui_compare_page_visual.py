"""比較頁的版面：寬螢幕摘要與「改了哪裡」左右並排、疊圖佔滿整頁寬；窄螢幕照閱讀順序上下排。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_load_result_memo, gui_startup_identity_memo
from tests.engine.test_gui_browser import _assert_quiet, _assert_text_is_formatted, _open, _serve, browser
from tests.engine.test_gui_result_page_visual import assert_capability_lists
from tests.engine.test_gui_compare_browser import A_ID, B_ID, _data, _has_lines
from tests.engine.test_gui_compare_routes import _files
from tests.engine.test_scheme_pipeline import shared_control_result


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[SchemeResult, SchemeResult]:
    return (shared_control_result(tmp_path_factory, worker_id, "wall-1"),
            shared_control_result(tmp_path_factory, worker_id, "wall-2"))


def _box(page: Page, selector: str) -> dict[str, float]:
    box = page.locator(selector).bounding_box()
    assert box is not None, selector
    return {"left": box["x"], "top": box["y"], "right": box["x"] + box["width"],
            "bottom": box["y"] + box["height"], "width": box["width"]}


def _unfold_changes(page: Page) -> None:
    """完整那張原始參數表收在「比較條件與計算紀錄」裡面那一層（#2263）。"""
    page.locator("#conditions > summary").click()
    page.get_by_text("改動的原始參數（逐層）", exact=True).click()


def _chart_width(page: Page) -> float:
    return cast(float, page.evaluate("() => plot.width"))


def test_wide_screen_puts_changes_beside_summary_and_chart_full_width(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 寬螢幕：摘要在左、改了哪裡在右，同一列、中間一條線隔開不重疊；疊圖區塊從左欄左緣到右欄右緣整頁寬，
    # 圖本身也撐滿那一塊，不再被右欄擠窄（老闆 1440 寬的螢幕）。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440) as watched:
            page = watched.page
            _has_lines(page)
            summary, changes = _box(page, "#compare-summary"), _box(page, "#compare-changes")
            chart, content = _box(page, "#compare-chart"), _box(page, "#content")
            assert abs(summary["top"] - changes["top"]) < 1
            assert summary["right"] <= changes["left"]
            assert chart["top"] > max(summary["bottom"], changes["bottom"])
            assert abs(chart["left"] - summary["left"]) < 1 and abs(chart["right"] - changes["right"]) < 1
            assert abs(chart["width"] - content["width"]) < 1
            inner = cast(float, page.evaluate(
                "() => document.getElementById('chart').clientWidth"))
            assert abs(_chart_width(page) - inner) < 1
            assert _chart_width(page) > 0.9 * chart["width"]
            # 兩個總代價框上下排、一樣寬、左緣對齊（摘要欄只有半頁寬，左右並排放不下）。
            box_a, box_b = _box(page, "#table-a"), _box(page, "#table-b")
            assert abs(box_a["left"] - box_b["left"]) < 1 and abs(box_a["width"] - box_b["width"]) < 1
            assert box_b["top"] >= box_a["bottom"]
            # 視窗改大小，圖跟著區塊寬度重畫（不是停在原來的寬度）。
            wide = _chart_width(page)
            page.set_viewport_size({"width": 1100, "height": 1100})
            try:
                page.wait_for_function(
                    "() => Math.abs(plot.width - document.getElementById('chart').clientWidth) < 1",
                    timeout=5000)
            except PlaywrightTimeoutError:
                pass  # 沒重畫就落到下面的斷言，紅在「圖寬跟區塊寬對不上」。
            narrow_inner = cast(float, page.evaluate("() => document.getElementById('chart').clientWidth"))
            assert abs(_chart_width(page) - narrow_inner) < 1
            assert _chart_width(page) < wide
            _assert_quiet(watched)


def test_narrow_screen_stacks_summary_changes_then_chart(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 手機寬：按閱讀順序上下排（摘要、改了哪裡、疊圖），圖不超出畫面；按鈕換行不擠出去。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=390) as watched:
            page = watched.page
            _has_lines(page)
            summary, changes = _box(page, "#compare-summary"), _box(page, "#compare-changes")
            chart = _box(page, "#compare-chart")
            assert summary["bottom"] <= changes["top"] and changes["bottom"] <= chart["top"]
            assert chart["right"] <= 390
            assert _chart_width(page) <= chart["width"]
            buttons = page.locator("#position-buttons button").all()
            assert all(cast(dict[str, float], button.bounding_box())["x"]
                       + cast(dict[str, float], button.bounding_box())["width"] <= 390 for button in buttons)
            _unfold_changes(page)
            # 分項表不擠成一字一行：表頭與各格都只佔一行，放不下就在那一塊裡左右捲，整頁不橫捲。
            # 「改了哪裡」也一樣：項目名不被 A、B 兩欄擠成一字一行。
            lines = cast(list[list[object]], page.evaluate(
                LINES_PER_CELL_JS, "#categories th, #categories td, #changes th, #changes td"))
            assert [item for item in lines if item[1] != 1] == []
            low = page.locator("#categories tr").filter(has=page.get_by_text("低頻頻響", exact=True))
            assert low.locator("summary").inner_text() == "低頻頻響詳情"
            assert not low.locator("details").evaluate("node => node.open")
            assert cast(int, page.evaluate("() => document.documentElement.scrollWidth")) <= 390
            _assert_quiet(watched)


# 每一格的字排成幾行（用 Range 量字的外框，一行一個框）；空格不算。
LINES_PER_CELL_JS = """selector => [...document.querySelectorAll(selector)]
  .filter((cell) => cell.textContent.trim())
  .map((cell) => {
    const range = document.createRange();
    // 低頻新增摺疊詳情：只量實際可見的摘要；其他七類仍量整格。
    const details = cell.querySelector("details");
    const target = details && cell.parentElement.cells[0].textContent === "低頻頻響" ?
      details.querySelector("summary") : cell;
    range.selectNodeContents(target);
    const tops = new Set([...range.getClientRects()].map((rect) => Math.round(rect.top)));
    return [cell.textContent, tops.size];
  })"""


def test_better_side_is_marked_by_weight_not_only_colour(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 比較好的那一份：整列加粗、底下換成粗線，分項表那一格代價加粗；不只靠顏色（色弱也看得出來）。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440, response_path=f"/api/compare/{A_ID}/{B_ID}") as watched:
            page = watched.page
            _has_lines(page)
            data = _data(page, base, watched.response)
            assert data.table.better in {"a", "b"}
            other = {"a": "b", "b": "a"}[data.table.better]
            weight = "el => Number(getComputedStyle(el).fontWeight)"
            border = "el => parseFloat(getComputedStyle(el).borderBottomWidth)"
            better, plain = page.locator(f"#table-{data.table.better}"), page.locator(f"#table-{other}")
            assert better.evaluate(weight) >= 700 > plain.evaluate(weight)
            assert better.evaluate(border) > plain.evaluate(border)
            cells = page.locator("#categories td.better").all()
            assert {cell.inner_text() for cell in cells} == {
                getattr(row, row.better).cost_text for row in data.categories if row.better in {"a", "b"}}
            assert all(cell.evaluate(weight) >= 700 for cell in cells)
            _assert_quiet(watched)


def test_opened_folds_stay_inside_their_own_column(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 「逐區明細」「比較條件與計算紀錄」全部打開：寬螢幕只往下長、不擠到左欄也不把整頁撐出左右捲軸，疊圖跟著往下讓；
    # 對照表與逐區明細每一格都在自己那一欄裡。手機寬度同樣不橫捲。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440) as watched:
            page = watched.page
            _has_lines(page)
            closed = _box(page, "#compare-changes")
            page.locator("#zone-detail > summary").click()
            _unfold_changes(page)
            for width in (1440, 390):
                page.set_viewport_size({"width": width, "height": 900})
                changes, chart = _box(page, "#compare-changes"), _box(page, "#compare-chart")
                assert changes["bottom"] <= chart["top"]
                assert cast(int, page.evaluate("() => document.documentElement.scrollWidth")) <= width
                for table in ("#changes-brief table", "#zone-rows table"):
                    inside = _box(page, table)
                    assert changes["left"] <= inside["left"] and inside["right"] <= changes["right"] + 1, (width, table)
                if width == 1440:
                    assert changes["bottom"] > closed["bottom"]
                    assert (changes["left"], changes["right"]) == (closed["left"], closed["right"])
            _assert_quiet(watched)


def test_equal_totals_verdict_is_not_green(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    # 兩份總代價相同、分不出好壞（伺服器那一邊的判法在 test_equal_totals_print_no_rank）：
    # 那一句用一般字、不用粗體（不像在報好消息），兩列總代價一樣粗、一樣的線。頁面只照伺服器給的字排版，這裡把回應換成相同那一種。
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440) as watched:
            page = watched.page
            same = {"a_text": "總代價 4.395（越低越好）", "b_text": "總代價 4.395（越低越好）",
                    "verdict_text": "兩份總代價相同，分不出哪一份比較好", "better": "same"}

            def equal_totals(route: Route) -> None:
                body = route.fetch().json()
                body["table"].update(same)
                route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
            page.route(f"**/api/compare/{A_ID}/{B_ID}", equal_totals)
            page.reload(wait_until="networkidle")
            _has_lines(page)
            verdict = page.locator("#table-verdict")
            assert verdict.inner_text() == same["verdict_text"]
            # 跟內文同一個顏色、不到粗體。
            style = cast(dict[str, str], verdict.evaluate(
                "el => ({weight: getComputedStyle(el).fontWeight, color: getComputedStyle(el).color,"
                " plain: getComputedStyle(document.body).color})"))
            assert int(style["weight"]) < 700
            assert style["color"] == style["plain"]
            assert not page.locator("#totals .better, #table-verdict.decided").all()
            rows = [page.locator(f"#table-{side}").evaluate(
                "el => [el, ...el.children].map((one) => [getComputedStyle(one).fontWeight, getComputedStyle(one).borderBottomWidth, getComputedStyle(one).color])")
                for side in "ab"]
            assert rows[0] == rows[1]
            _assert_quiet(watched)


def test_csv_links_look_like_the_png_button() -> None:
    """兩個 CSV 下載連結跟旁邊的 PNG 按鈕同一個樣子，不是底線字夾在按鈕旁邊。

    #1350 換新外框：按鈕改成 app.css 的細框透明底（舊版是 style.css 的藍底白字），連結的框、底、字色、字級、內距逐項照按鈕那一條比。"""
    static = Path(__file__).resolve().parents[2] / "src" / "aosr" / "gui" / "static"
    css = (static / "compare.css").read_text(encoding="utf-8")
    rule = css[css.index("#compare-exports a{"):]
    rule = rule[:rule.index("}")]
    shared = (static / "app.css").read_text(encoding="utf-8")
    button = shared[shared.index(".app button{"):]
    button = button[:button.index("}")]
    assert "text-decoration:none" in rule
    for prop in ("font-size", "color", "background", "border", "border-radius", "padding"):
        value = re.search(rf"[{{;]{prop}:([^;}}]+)", button)
        assert value, prop
        assert f"{prop}:{value.group(1)}" in rule, prop


# 老闆 2026-10-19 原話逐字（#558 第 ② 塊第 3 題之二）；考卷自己抄一份，不從程式讀。
_IDEAL_SOURCE_SENTENCE = "未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同"


def test_summary_shows_the_ideal_source_sentence(
        tmp_path: Path, browser: Browser, pair: tuple[SchemeResult, SchemeResult]) -> None:
    """票 #668：摘要判哪一份比較好，那個判斷也只適用於理想聲源基準；上半兩欄底下一開頁就看得到那一句，
    不收進折疊、也不用捲動。
    同一頁另核能力表兩份清單（兩份合併去重，#972 由 test_gui_capability_lists_browser 併入）。"""
    with _serve(tmp_path) as base:
        _files(tmp_path, pair[0], A_ID)
        _files(tmp_path, pair[1], B_ID)
        with _open(browser, f"{base}/compare/{A_ID}/{B_ID}", viewport_width=1440) as watched:
            page = watched.page
            _has_lines(page)
            note = page.locator("#ideal-source-note")
            assert note.is_visible()
            assert _box(page, "#ideal-source-note")["bottom"] <= _box(page, "#compare-chart")["top"]
            assert note.inner_text() == _IDEAL_SOURCE_SENTENCE
            assert_capability_lists(page, compare=True)
            _assert_text_is_formatted(page)
            _assert_quiet(watched)
