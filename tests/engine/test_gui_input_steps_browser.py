"""方案輸入頁分 01 房間、03 貼什麼兩步（#1342，input_steps.js）：頂列換步、上一頁、從 02 回 03 都停在對的那一步、那一份方案。"""
from __future__ import annotations

import os
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Browser, expect

from tests.engine._input_page_steps import EXAMPLE, open_example_scheme, open_zone_page
from tests.engine._input_step import show_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def test_top_bar_01_closes_the_zone_page_and_forgets_the_zones_link(tmp_path: Path, browser: Browser) -> None:
    """「這間房貼什麼」開著時按頂列 01：那一頁關掉、房間那一步露出來；網址不留 ?zones=，重新整理還是 01。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        page.goto(f"{base}/?zones={EXAMPLE}")
        expect(page.locator("#zone-map")).to_be_visible()
        show_step(page, "01")
        expect(page.locator("#zone-map")).to_be_hidden()
        expect(page.locator("#plan-frame")).to_be_visible()
        assert "zones" not in _query(page.url) and "step" not in _query(page.url)
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("#plan-frame")).to_be_visible()
        expect(page.locator("#zone-map")).to_be_hidden()
        open_zone_page(page)
        show_step(page, "01")
        expect(page.locator("#zone-map")).to_be_hidden()
        expect(page.locator("#plan-frame")).to_be_visible()
        assert watched.page_errors == []


def test_back_and_forward_follow_the_step(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        show_step(page, "03")
        expect(page.locator("#wall-section")).to_be_visible()
        page.go_back()
        expect(page.locator("body")).to_have_attribute("data-step", "01")
        expect(page.locator("#plan-frame")).to_be_visible()
        expect(page.locator('.app-steps a[aria-current="page"]')).to_contain_text("房間")
        page.go_forward()
        expect(page.locator("body")).to_have_attribute("data-step", "03")
        expect(page.locator("#wall-section")).to_be_visible()
        assert watched.page_errors == []


def test_the_top_bar_from_02_opens_the_same_scheme_on_03(tmp_path: Path, browser: Browser) -> None:
    """02 看著「first」、另一份「second」比它晚存：按頂列 03 打開的是 first，不是最近存的那一份。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path, "first")
        open_example_scheme(page, base, tmp_path, "second")
        later = time.time() + 60
        os.utime(tmp_path / "schemes" / "second.json", (later, later))
        page.goto(f"{base}/search-start?scheme=first")
        expect(page.locator("#form-block")).to_be_visible()
        page.locator(".app-steps a", has_text="貼什麼").click()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        assert _query(page.url).get("scheme") == ["first"]
        expect(page.locator("body")).to_have_attribute("data-step", "03")
        expect(page.locator("#save-id")).to_have_value("first")
        assert watched.page_errors == []
