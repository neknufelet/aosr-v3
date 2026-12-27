"""可調範圍那一頁裡要開到舊流程最佳化材料頁的那一題（#2208）：從 test_gui_zone_range_browser.py 原封不動搬來，整支跑在考卷專用的舊程式樹。"""
from __future__ import annotations

import re
from pathlib import Path

from playwright.sync_api import Browser, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine.test_gui_browser import _open
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_gradient_browser import _serve as serve_gradient
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_zone_overview_tasks_browser import _apply, _click_zone, _open_overview, _send_to_search
from tests.engine.test_gui_zone_range_browser import (
    THIN,
    WOOL,
    _cell,
    _design,
    _prepare,
)


def test_the_stage_three_preview_shows_the_range_the_zone_uses(tmp_path: Path, browser: Browser) -> None:
    """z3 改範圍（48K 棉 5～10、空腔 0～15；24K 棉 10～20）套用、按「開始挑材料」：第三階段頁房間圖點那一區，右欄那張卡的「範圍」
    一種一行「48K 玻璃棉…：棉 50～100 mm、空腔 0～150 mm」「24K 玻璃棉…：棉 100～200 mm」（不調空腔的不寫空腔）；
    沒寫範圍的區沒有這一行（截一張：第三階段預覽）。"""
    # 範例方案前牆 z1 是貼在原牆上的構造、這份設計卻交給搜尋：引擎建起跑配置時拒收。逐塊審主線第五步 agy 5B-05 起左右對稱
    # 開著時開跑計畫照實拒（修前默默拆掉綁定、開到第三階段頁）；這一題要看的是範圍那一行，不核綁定，對稱關掉。
    _prepare(tmp_path, {**_design(), "left_right_symmetry": "off"})
    with serve_gradient(tmp_path, FakeLauncher()) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z3")
        page.locator(_cell(page, WOOL, "porous", "high")).select_option("0.1")
        page.locator(_cell(page, WOOL, "cavity", "high")).fill("150")
        page.locator(_cell(page, THIN, "porous", "low")).select_option("0.1")
        _apply(page)
        _send_to_search(page)
        # 房間圖點那一區，右欄那張卡的「範圍」一種一行。
        card = page.locator("#zone-card")
        page.locator('.zm-zone[data-zone="yL/z3"]').click()
        expect(card.locator(".range-line")).to_have_count(2)
        expect(card.locator(f".range-line[data-family={WOOL}]")).to_contain_text("：棉 50～100 mm、空腔 0～150 mm")
        expect(card.locator(f".range-line[data-family={THIN}]")).to_contain_text("：棉 100～200 mm")
        assert card.locator(f".range-line[data-family={THIN}]").inner_text().rsplit("：", 1)[1] == "棉 100～200 mm"
        expect(card).not_to_contain_text(" cm")
        page.set_viewport_size({"width": 1440, "height": 900})
        card.scroll_into_view_if_needed()
        page.screenshot(path=str(tmp_path / "03-stage-three-preview.png"))
        page.locator('.zm-zone[data-zone="yL/z1"]').click()
        expect(page.locator('.zm-zone[data-zone="yL/z1"]')).to_have_class(re.compile(r"\bselected\b"))
        expect(card.locator(".range-line")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []
