"""03 貼什麼在四種視窗大小（1120×760、1280×800、1440×900、1920×1080）都排得下（#2010 驗收）：瀏覽器沒有錯誤、沒有橫向捲軸；
右欄選了一區之後，標題與尺寸固定在上面、中間那一段自己捲、底下動作列（套用、取消）整條在視窗裡；
捲到最上、最下那一列都整列看得到（不切半列）。房間與材料都是考卷自編。

設 ``AOSR_SHOTS_DIR`` 就把每一種大小、每一個狀態截一張圖放那裡（驗收時親眼看用）；沒設不截。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine._opening_cases import WINDOW
from tests.engine._zone_symmetry_room import NAME
from tests.engine.test_gui_browser import _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_opening_lock_browser import _room
from tests.engine.test_gui_zone_overview_tasks_browser import _library, _settled

SIZES = [(1120, 760), (1280, 800), (1440, 900), (1920, 1080)]
# 整頁、這一頁、左邊圖那一欄、右欄都不准左右捲（圖那一欄自己捲也算橫向捲軸）。
_NO_SIDEWAYS = """() => [document.documentElement, document.getElementById('zone-page'),
    ...document.querySelectorAll('#zone-page .zv-mapwrap, #zone-page .zv-side')]
    .filter(node => node.scrollWidth > node.clientWidth + 1).map(node => {
        const right = node.getBoundingClientRect().left + node.clientWidth;
        const out = [...node.querySelectorAll('*')].filter(child => child.getBoundingClientRect().right > right + 1).slice(0, 3)
            .map(child => `${child.tagName.toLowerCase()}#${child.id}.${child.getAttribute('class')}`);
        return `${node.id || node.className}：${node.scrollWidth}>${node.clientWidth}（${out.join('、')}）`; })"""
_PANEL = """() => {
    const box = id => { const node = document.querySelector(id); if (!node) return null;
        const r = node.getBoundingClientRect(); return {top: r.top, bottom: r.bottom, left: r.left, right: r.right}; };
    const body = document.querySelector('#zone-panel .zv-panel-body');
    return {head: box('#zone-panel .zv-panel-head'), body: box('#zone-panel .zv-panel-body'), foot: box('#zone-panel .zv-editfoot'),
            overflow: body ? getComputedStyle(body).overflowY : null, height: innerHeight, width: innerWidth};
}"""
_ROW_SEEN = """id => { const row = document.getElementById(id), body = row.closest('.zv-panel-body');
    const r = row.getBoundingClientRect(), b = body.getBoundingClientRect();
    return r.top >= b.top - 1 && r.bottom <= b.bottom + 1; }"""


def _shot(page: Page, name: str) -> None:
    folder = os.environ.get("AOSR_SHOTS_DIR")
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(folder) / f"{name}.png"))


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_zone_page_fits_and_the_panel_scrolls_inside_itself(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    _write(tmp_path, _room(WINDOW))
    _library(tmp_path)
    context = browser.new_context(viewport={"width": width, "height": height})
    errors: list[str] = []
    with _serve(tmp_path) as base:
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        page.goto(base)
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        _open_scheme(page, NAME)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        assert page.evaluate(_NO_SIDEWAYS) == [], f"{width}×{height} 有橫向捲軸"
        _shot(page, f"03-{width}x{height}-room")
        page.evaluate("window.openZoneOverview('x0/b')")
        expect(page.locator("#zone-panel")).to_be_visible()
        page.locator("#zone-panel-option-search").click()
        _settled(page)
        assert page.evaluate(_NO_SIDEWAYS) == [], f"{width}×{height} 選了區之後有橫向捲軸"
        panel = cast(dict[str, object], page.evaluate(_PANEL))
        head, body, foot = (cast(dict[str, float], panel[key]) for key in ("head", "body", "foot"))
        assert panel["overflow"] in ("auto", "scroll"), panel
        assert head["bottom"] <= body["top"] + 1 and body["bottom"] <= foot["top"] + 1, panel
        assert foot["bottom"] <= height and foot["right"] <= width, f"動作列掉出視窗：{panel}"
        _shot(page, f"03-{width}x{height}-panel-search")
        rows = page.locator("#zone-panel .zv-panel-body .zv-material:visible")
        count = rows.count()
        assert count > 1
        for index in (0, count - 1):
            row = rows.nth(index)
            row.focus()
            row_id = cast(str, row.evaluate("node => node.id || (node.id = 'zone-width-probe-' + Math.random().toString(36).slice(2))"))
            assert page.evaluate(_ROW_SEEN, row_id), f"{width}×{height} 第 {index} 列聚焦後只看得到半列"
        _shot(page, f"03-{width}x{height}-panel-last")
        page.evaluate("window.openZoneOverview('x0/a')")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/a")
        _settled(page)
        assert page.evaluate(_NO_SIDEWAYS) == []
        _shot(page, f"03-{width}x{height}-window-locked")
        # 3D、只看門窗、單牆視圖也一樣排得下。
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-tab-all").click()
        expect(page.locator("#zone-3d")).to_be_visible()
        _settled(page)
        assert page.evaluate(_NO_SIDEWAYS) == [], f"{width}×{height} 3D 有橫向捲軸"
        _shot(page, f"03-{width}x{height}-3d")
        page.locator("#zone-only-openings").check()
        expect(page.locator("#zone-opening-list")).to_be_visible()
        assert page.evaluate(_NO_SIDEWAYS) == []
        _shot(page, f"03-{width}x{height}-3d-openings-only")
        page.locator("#zone-only-openings").uncheck()
        page.evaluate("window.openZoneOverview('x0/a')")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/a")
        _settled(page)
        assert page.evaluate(_NO_SIDEWAYS) == []
        _shot(page, f"03-{width}x{height}-3d-window-selected")
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-tab-x0").click()
        expect(page.locator("#zone-face-map")).to_be_visible()
        _settled(page)
        assert page.evaluate(_NO_SIDEWAYS) == [], f"{width}×{height} 單牆視圖有橫向捲軸"
        _shot(page, f"03-{width}x{height}-face")
        page.close()
    context.close()
    assert errors == [], errors
