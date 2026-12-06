"""瀏覽器能看到失敗產物，但不把它當完成結果或比較勝負。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from playwright.sync_api import Browser, Locator, Page, Route, expect

from aosr.gui.labels import RESULT_RUN_LABELS, RUN_EXIT_TEXT
from aosr.reporting.result import SchemeResult, save_result
from tests.engine._gui_cache import gui_load_result_memo, gui_startup_identity_memo
from tests.engine._input_page_steps import open_results
from tests.engine.test_gui_browser import _open, _serve, browser, result
from tests.engine.test_gui_compare_routes import pair
from tests.engine.test_gui_compare_browser import _has_lines
from tests.engine.test_gui_failed_results import _client, _path, _runner, _start, _wait_file, _wait_state


def _populate(tmp_path: Path, result: SchemeResult, other: SchemeResult) -> tuple[str, str]:
    runner = _runner(tmp_path, {result.scheme.scheme_id: (result, 3, False),
                                other.scheme.scheme_id: (other, 0, False)})
    with _client(tmp_path, runner) as client:
        failed, done = _start(client, result), _start(client, other)
        _wait_state(client, failed, "failed")
        _wait_state(client, done, "done")
    return failed, done


def _populate_four(tmp_path: Path, result: SchemeResult, other: SchemeResult
                   ) -> tuple[str, str, str, str]:
    failed, done = _populate(tmp_path, result, other)
    runner = _runner(tmp_path, {other.scheme.scheme_id: (other, 3, True)})
    with _client(tmp_path, runner) as client:
        stopped = _start(client, other)
        try:
            _wait_file(_path(tmp_path, "results", stopped))
            response = client.post(f"/api/runs/{stopped}/stop", json={})
            assert response.status_code == 200 and response.json()["status"] == "stopped"
        finally:
            client.post(f"/api/runs/{stopped}/stop", json={})
    untracked = "d" * 32
    save_result(result, _path(tmp_path, "results", untracked))
    return failed, stopped, done, untracked


@pytest.fixture(scope="module")
def pair_runs(tmp_path_factory: pytest.TempPathFactory, pair: tuple[SchemeResult, SchemeResult]
              ) -> tuple[Path, tuple[str, str, str, str, str]]:
    """比較那一對的四種狀態加一筆 A 方案正常算完，模組內只做一次（#972：原本兩格 PNG 與兩份未完成比較各做一次）。
    用的題只讀這個資料夾、不改。"""
    folder = tmp_path_factory.mktemp("failed-results-pair")
    failed, stopped, done, untracked = _populate_four(folder, *pair)
    runner = _runner(folder, {pair[0].scheme.scheme_id: (pair[0], 0, False)})
    with _client(folder, runner) as client:
        finished_a = _start(client, pair[0])
        _wait_state(client, finished_a, "done")
    return folder, (failed, stopped, done, untracked, finished_a)


def _result_row(page: Page, run_id: str) -> Locator:
    open_results(page)  # #1265 單元 4：結果清單住在結果抽屜裡
    return page.locator("#results-list tr").filter(has=page.locator(f'a[href="/results/{run_id}"]'))


def test_home_marks_four_statuses_and_compare_selection(
        tmp_path: Path, browser: Browser, result: SchemeResult,
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    failed, stopped, done, untracked = _populate_four(tmp_path, result, pair[1])
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        failed_row, done_row = _result_row(page, failed), _result_row(page, done)
        for run_id, text in ((failed, "失敗：內容可能不完整"), (stopped, "已停止：內容可能不完整")):
            row = _result_row(page, run_id)
            expect(row.locator("td.res-main").locator(".run-status")).to_have_text(text)
            assert "not-finished" in (row.get_attribute("class") or "").split()
        for run_id in (done, untracked):
            row = _result_row(page, run_id)
            expect(row).to_be_visible()
            assert "not-finished" not in (row.get_attribute("class") or "").split()
            assert row.locator("td.res-main").evaluate("node => node.querySelector('.run-status') === null")
        assert failed_row.evaluate("node => getComputedStyle(node).backgroundColor") != (
            done_row.evaluate("node => getComputedStyle(node).backgroundColor"))
        # 勾成 A 的那一筆（舊的「選為 A」）：比較那一列寫出它的狀態。
        _result_row(page, stopped).get_by_role("checkbox").check()
        expect(_result_row(page, stopped).locator(".compare-mark")).to_have_text("A")
        expect(page.locator("#compare-hint")).to_contain_text("已停止：內容可能不完整")
        assert watched.page_errors == []


def test_result_notice_visible_only_for_failed(
        tmp_path: Path, browser: Browser, result: SchemeResult,
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    failed, done = _populate(tmp_path, result, pair[1])
    with _serve(tmp_path) as base:
        with _open(browser, f"{base}/results/{failed}") as watched:
            expect(watched.page.locator("#run-notice")).to_be_visible()
            expect(watched.page.locator("#run-notice")).to_contain_text("失敗（離開碼 3）")
            expect(watched.page.locator("#content")).to_be_visible()
            assert watched.page_errors == []
        with _open(browser, f"{base}/results/{done}") as watched:
            expect(watched.page.locator("#content")).to_be_visible()
            expect(watched.page.locator("#run-notice")).to_be_hidden()
            assert watched.page_errors == []


def test_failed_compare_has_notice_and_no_better_elements(
        tmp_path: Path, browser: Browser, result: SchemeResult,
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    failed, done = _populate(tmp_path, result, pair[1])
    with _serve(tmp_path) as base, _open(browser, f"{base}/compare/{failed}/{done}") as watched:
        page = watched.page
        expect(page.locator("#run-notices")).to_be_visible()
        expect(page.locator("#run-notices")).to_contain_text("A：這一筆計算回報失敗")
        expect(page.locator("#table-verdict")).to_contain_text("A：失敗")
        assert "比較好：" not in page.locator("#table-verdict").inner_text()
        # 頁面上找不到任何一格被標成比較好（問有沒有，不數個數）。
        assert page.evaluate("() => document.querySelector('.better') === null")
        expect(page.locator("#content")).to_be_visible()
        assert watched.page_errors == []


def test_two_unfinished_compare_shows_both_notices(
        browser: Browser, pair_runs: tuple[Path, tuple[str, str, str, str, str]]) -> None:
    folder, (failed, stopped, _, _, _) = pair_runs
    with _serve(folder) as base, _open(browser, f"{base}/compare/{failed}/{stopped}") as watched:
        notices = watched.page.locator("#run-notices")
        expect(notices).to_contain_text("A：這一筆計算回報失敗（離開碼 3）")
        expect(notices).to_contain_text("B：這一筆計算被停止")
        expect(watched.page.locator("#table-verdict")).to_contain_text("兩份計算都沒有正常完成")
        assert watched.page_errors == []


# 頁面載入前包住畫字入口；只記下載用、沒有掛進頁面的畫布。
PNG_TEXT_RECORDER = """(() => {
  window.pngTexts = [];
  const original = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function(text, x, y, ...rest) {
    if (!this.canvas.isConnected) window.pngTexts.push({text: String(text), x, y,
      width: this.measureText(String(text)).width, color: this.fillStyle,
      font: this.font, canvasWidth: this.canvas.width, canvasHeight: this.canvas.height});
    return original.call(this, text, x, y, ...rest);
  };
  const drawImage = CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage = function(image, x, y, ...rest) {
    if (!this.canvas.isConnected) window.pngChartTop = y;
    return drawImage.call(this, image, x, y, ...rest);
  };
})();"""


def _assert_png_texts(page: Page, expected: list[str]) -> None:
    texts = cast(list[dict[str, object]], page.evaluate("() => window.pngTexts"))
    joined = "".join(str(item["text"]) for item in texts)
    for notice in expected:
        assert notice in joined
    if expected:
        assert any(str(item["text"]).startswith("A：") and "失敗" in str(item["text"])
                   for item in texts)
        warning_color = page.locator("#run-notices .notice").first.evaluate(
            "node => getComputedStyle(node).color")
        color = page.evaluate("""color => {
          const ctx = document.createElement('canvas').getContext('2d');
          ctx.fillStyle = color; return ctx.fillStyle;
        }""", warning_color)
        warnings = [item for item in texts if item["color"] == color]
        assert "".join(str(item["text"]) for item in warnings) == "".join(expected)
        chart_top = page.evaluate("() => window.pngChartTop")
        assert all(float(cast(float, item["y"])) < chart_top for item in warnings)
        assert float(cast(float, warnings[0]["y"])) > float(cast(float, texts[0]["y"]))
    else:
        assert all("沒有正常完成" not in str(item["text"]) and "失敗" not in str(item["text"])
                   for item in texts)
    for item in texts:
        x, y, width = (float(cast(float, item[key])) for key in ("x", "y", "width"))
        assert 0 <= x and x + width <= float(cast(float, item["canvasWidth"]))
        font_size = float(str(item["font"]).split("px")[0])
        assert 0 < y and y + font_size * 0.25 <= float(cast(float, item["canvasHeight"]))


def test_png_download_keeps_all_failure_notices_and_finished_control(
        browser: Browser, pair_runs: tuple[Path, tuple[str, str, str, str, str]]) -> None:
    """兩種寬度與縮放（1440×1、390×2）同一場輪流（#972 由兩格參數合成一題、計算只做一次，每格斷言原樣保留）。"""
    folder, (failed, stopped, done, untracked, finished_a) = pair_runs
    failed_notice = "A：" + RESULT_RUN_LABELS["failed"][2].format(exit_text=RUN_EXIT_TEXT.format(code=3))
    stopped_notice = "B：" + RESULT_RUN_LABELS["stopped"][2]
    with _serve(folder) as base:
        for width, scale in ((1440, 1), (390, 2)):
            page = browser.new_page(viewport={"width": width, "height": 900}, device_scale_factor=scale)
            try:
                page.add_init_script(PNG_TEXT_RECORDER)
                for left, right, expected in ((failed, done, [failed_notice]),
                                               (failed, stopped, [failed_notice, stopped_notice]),
                                               (untracked, done, []), (finished_a, done, [])):
                    page.goto(f"{base}/compare/{left}/{right}", wait_until="networkidle")
                    _has_lines(page)
                    page.evaluate("() => { window.pngTexts = []; }")
                    with page.expect_download() as event:
                        page.get_by_role("button", name="下載曲線圖片（PNG）").click()
                    assert event.value.path().read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), (width, left, right)
                    _assert_png_texts(page, expected)
            finally:
                page.close()


def test_failure_notices_visible_above_rejected_result_and_compare(
        tmp_path: Path, browser: Browser, result: SchemeResult,
        pair: tuple[SchemeResult, SchemeResult]) -> None:
    failed, done = _populate(tmp_path, result, pair[1])
    _path(tmp_path, "results", failed).write_text("{}", encoding="utf-8")
    with _serve(tmp_path) as base:
        for route, notice in ((f"/results/{failed}", "#run-notice"),
                              (f"/compare/{failed}/{done}", "#run-notices")):
            with _open(browser, f"{base}{route}") as watched:
                page = watched.page
                expect(page.locator("#rejection")).to_be_visible()
                expect(page.locator(notice)).to_be_visible()
                expect(page.locator(notice)).to_contain_text("失敗")
                notice_box = page.locator(notice).bounding_box()
                rejection_box = page.locator("#rejection").bounding_box()
                assert notice_box is not None and rejection_box is not None
                assert notice_box["y"] < rejection_box["y"]
                assert watched.page_errors == []


@pytest.mark.parametrize("broken", ["offline", "not_json"])
def test_first_read_failure_does_not_show_the_unbound_rerun_button(tmp_path: Path, browser: Browser,
                                                                   broken: str) -> None:
    """審查 4a 24：第一次讀結果就斷線、或伺服器回的不是 JSON：頁面顯示讀取失敗，
    但拒收區塊裡「用現在的程式重算」那顆鈕這時還沒綁事件（按了沒反應），不准露出來。"""
    run_id = "e" * 32

    def fail(route: Route) -> None:
        if broken == "offline":
            route.abort()
        else:
            route.fulfill(status=200, content_type="text/html", body="<html></html>")

    with _serve(tmp_path) as base, _open(browser, f"{base}/results/{run_id}") as watched:
        page = watched.page
        page.route(f"{base}/api/results/{run_id}", fail)
        page.reload(wait_until="networkidle")
        expect(page.locator("#rejection")).to_be_visible()
        expect(page.locator("#rerun")).to_be_hidden()
