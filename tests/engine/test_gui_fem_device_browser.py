"""#1645 雲端 shard-d：網頁照預設用顯卡算，顯卡用不了時，頁上要很快講出原因，不是一直轉。

計算入口是正式的 scheme_cli，只把顯卡分解器換成「這台沒有顯卡」（_gpu_unavailable_runner.py），雲端與本機一樣。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import Browser, expect

from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import scheme_open_button
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_construction_calculation_browser import small_document

RUNNER = Path(__file__).with_name("_gpu_unavailable_runner.py")
# 只防卡死：小房間在顯卡分解器建立那一步就停，實際幾秒內。
DEADLINE_MS = 120_000


def test_gpu_unavailable_shows_the_reason_promptly(tmp_path: Path, browser: Browser) -> None:
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "small.json").write_text(Scheme.model_validate(small_document()).model_dump_json(),
                                                     encoding="utf-8")
    with _serve(tmp_path, (sys.executable, "-B", str(RUNNER), "run")) as base, _open(browser, base) as watched:
        page = watched.page
        with page.expect_response("**/api/input-preview"):
            scheme_open_button(page, "small").click()
        page.wait_for_function("!document.querySelector('main').inert")
        started = time.perf_counter()
        with page.expect_response("**/api/runs"):
            in_step(page, "#calculate").click()
        title = page.locator("#next-title")
        expect(title).to_contain_text("沒算完：顯卡不能用", timeout=DEADLINE_MS)
        # 白話講原因、講怎麼改用處理器；不准顯示「算好了」或結果連結。
        expect(title).to_contain_text("CUDA_ERROR_NO_DEVICE")
        expect(title).to_contain_text("「所有參數」頁")
        expect(page.locator("#result-link")).to_be_hidden()
        assert time.perf_counter() - started < DEADLINE_MS / 1000
        assert watched.page_errors == []
