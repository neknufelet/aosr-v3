"""換到 04 結果要重讀結果清單：別的分頁（或命令列）算好的新結果，換過去就看得到，不用重新整理。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, expect

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import close_results, open_example_scheme, open_results
from tests.engine.test_gui_archive import _bundle
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser, result as result


def test_switching_to_results_shows_a_result_finished_elsewhere(tmp_path: Path, browser: Browser,
                                                                 result: SchemeResult) -> None:
    """Astra 審第二步第 1 組合併表第 34 列（agy 附記）：換到 04 結果只把記著的清單重畫一次、不向伺服器重讀，
    別的分頁算好的新結果要按重新整理才出現。修好之後換過去就讀一次。"""
    first, second = "a" * 32, "b" * 32
    _bundle(tmp_path, result, first)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_results(page)
        rows = page.locator("#results-list tr")
        expect(rows).to_have_count(1)
        close_results(page)
        _bundle(tmp_path, result, second)  # 像另一個分頁剛算好一筆
        open_results(page)
        expect(page.locator(f'#results-list tr[data-run-id="{second}"]')).to_have_count(1)
        expect(rows).to_have_count(2)
        _assert_quiet(watched)
