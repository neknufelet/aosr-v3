"""01 一開始就選工作／聆聽模式（老闆 12-03）真網頁：開新房間「工作模式」已亮、底下一行寫搜房型照哪個範圍找喇叭和座位；
按「聆聽模式」換亮、那一行跟著換、家具換成沙發加茶几（跟 02 同一顆快捷）。

答案照考卷自己讀的模式表（src/aosr/gui/listening_modes.toml）寫。"""
from __future__ import annotations

import tomllib
from pathlib import Path

from playwright.sync_api import Browser, expect

from aosr.gui.app import repo_root
from tests.engine._input_page_steps import open_example_scheme, wait_settled
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser

WORDS = (("spacing_m", "喇叭間距"), ("listening_distance_m", "座位離喇叭"), ("front_distance_m", "喇叭離前牆"))


def _line(name: str) -> str:
    with (repo_root() / "src" / "aosr" / "gui" / "listening_modes.toml").open("rb") as handle:
        table = tomllib.load(handle)[name]
    return "搜房型照這個找：" + "、".join(f"{word} {table[key]['low']:g}–{table[key]['high']:g} 公尺" for key, word in WORDS)


def test_a_new_room_opens_in_work_mode_and_listening_mode_is_one_press_away(browser: Browser, tmp_path: Path) -> None:
    with _serve(tmp_path) as url, _open(browser, url) as watched:
        page = watched.page
        open_example_scheme(page, url, tmp_path, "fresh", new_room=True)
        wait_settled(page)
        working, listening = page.locator("#shortcut-working"), page.locator("#shortcut-listening")
        expect(working).to_be_visible()
        expect(working).to_have_text("工作模式")
        expect(working).to_have_attribute("aria-pressed", "true")
        expect(listening).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#fact-mode-text")).to_have_text(_line("working"))
        expect(page.locator("#fact-furniture-text")).to_have_text("書桌")
        page.screenshot(path=str(tmp_path / "01-work-mode.png"))
        with page.expect_response(lambda response: response.url.endswith("/api/input-edit")) as edited:
            listening.click()
        assert edited.value.ok
        wait_settled(page)
        expect(listening).to_have_attribute("aria-pressed", "true")
        expect(working).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#fact-mode-text")).to_have_text(_line("listening"))
        expect(page.locator("#fact-furniture-text")).to_have_text("茶几、沙發")  # 書桌那一格換成茶几、沙發接在後面
        _assert_quiet(watched)
