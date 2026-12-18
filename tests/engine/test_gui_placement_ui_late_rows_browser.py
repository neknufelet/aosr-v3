"""#2017 02 擺位結果晚回來：雲端忙的時候 ``/placements`` 要好幾秒（主線 a931e8944 那一跑 33 題全紅在 ``#pv-board``
等 5 秒逾時；本機閒置 16 核也要 1.7 秒）。這裡把伺服器那一支照舊算、回覆前多扣 6 秒，重現「回得比 5 秒慢」：

- 頁面只問一次，晚到的那一份照樣畫出四張卡片、小平面、低頻圖與比較表（沒有被 5 秒一輪的整頁輪詢重問、作廢）；
- 開頁等結果區畫好的那一段（``_drawn``）不能比雲端回得慢的時候還短。

資料是 ``_placement_ui_cases`` 的自編房間與四組細算（#314）。"""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from playwright.sync_api import Browser, expect

from aosr.gui.placement_rows import placement_rows
from aosr.reporting.result import SchemeResult
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_placement_ui_wave23_browser import _board, _quiet
from tests.engine.test_low_frequency_response_reload import saved as saved

HOLD_S = 6.0  # 比 Playwright 預設等 5 秒多一點：舊的開頁等待一定紅在 #pv-board


def test_rows_arriving_after_five_seconds_are_asked_once_and_still_drawn(
    browser: Browser, tmp_path: Path, saved: SchemeResult, monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[float] = []

    def late(folder: Path) -> dict[str, object]:
        asked.append(time.monotonic())
        found = placement_rows(folder)
        time.sleep(HOLD_S)
        return found
    monkeypatch.setattr("aosr.gui.search_jobs.placement_rows", late)  # 伺服器 /placements 叫的那一個名字
    with _board(browser, tmp_path, saved) as (watched, _, _):
        page = watched.page
        assert len(asked) == 1, f"晚回覆期間又問了 {len(asked) - 1} 次"
        expect(page.locator("#pr-list button")).to_have_count(4)
        expect(page.locator("#pr-list button").first).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#pr-read-issue")).to_be_empty()
        _quiet(watched)
