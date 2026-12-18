"""03 貼什麼在四種視窗大小（1120×760、1280×800、1440×900、1920×1080）都排得下（#2010 驗收）：瀏覽器沒有錯誤、沒有橫向捲軸；
右欄選了一區之後，標題與尺寸固定在上面、中間那一段自己捲、底下動作列（套用、取消）整條在視窗裡；
捲到最上、最下那一列都整列看得到（不切半列）。房間與材料都是考卷自編。

設 ``AOSR_SHOTS_DIR`` 就把每一種大小、每一個狀態截一張圖放那裡（驗收時親眼看用）；沒設不截。"""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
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


# 面板標題那一段（區名、尺寸、狀態、不選、鎖的那一列）有沒有東西伸出面板右緣、被切掉（右欄不橫捲，伸出去就看不到）。
_HEAD_CLIPPED = """() => { const panel = document.getElementById('zone-panel'); if (!panel) return [];
    const edge = panel.getBoundingClientRect().right;
    return [...panel.querySelectorAll('.zv-panel-head *')].filter(node => node.getClientRects().length && node.getBoundingClientRect().right > edge + 1)
        .map(node => node.id || node.className || node.tagName); }"""


def _fits(page: Page, size: str, state: str) -> None:
    """這個狀態沒有橫向捲軸、面板標題那一段沒有被右緣切掉，截一張（設了 AOSR_SHOTS_DIR 才截）。"""
    assert page.evaluate(_NO_SIDEWAYS) == [], f"{size} {state}有橫向捲軸"
    assert page.evaluate(_HEAD_CLIPPED) == [], f"{size} {state}面板標題那一段被右緣切掉"
    _shot(page, f"03-{size}-{state}")


def _check_panel(page: Page, width: int, height: int) -> None:
    """選一區、最佳化材料：標題、中段、動作列三段不重疊，中段自己捲，動作列整條在視窗裡；最上、最下那一列聚焦時整列看得到。"""
    size = f"{width}x{height}"
    page.evaluate("window.openZoneOverview('x0/b')")
    expect(page.locator("#zone-panel")).to_be_visible()
    page.locator("#zone-panel-option-search").click()
    _settled(page)
    panel = cast(dict[str, object], page.evaluate(_PANEL))
    head, body, foot = (cast(dict[str, float], panel[key]) for key in ("head", "body", "foot"))
    assert panel["overflow"] in ("auto", "scroll"), panel
    assert head["bottom"] <= body["top"] + 1 and body["bottom"] <= foot["top"] + 1, panel
    assert foot["bottom"] <= height and foot["right"] <= width, f"動作列掉出視窗：{panel}"
    _fits(page, size, "panel-search")
    rows = page.locator("#zone-panel .zv-panel-body .zv-material:visible")
    count = rows.count()
    assert count > 1
    for index in (0, count - 1):
        row = rows.nth(index)
        row.focus()
        row_id = cast(str, row.evaluate("node => node.id || (node.id = 'zone-width-probe-' + Math.random().toString(36).slice(2))"))
        assert page.evaluate(_ROW_SEEN, row_id), f"{size} 第 {index} 列聚焦後只看得到半列"
    _shot(page, f"03-{size}-panel-last")


# ---- 第 1 輪審查（PR #2016）F5 與兩項小外觀：四種寬度量字框 ----
# 三選一那一排每一格：字（含換行的每一行）離格子左右邊各多遠。
_SEGMENT_GAPS = """() => [...document.querySelectorAll('#zone-panel .zv-modes .zv-segment')].map(segment => {
    const box = segment.getBoundingClientRect(), range = document.createRange();
    range.selectNodeContents(segment.querySelector('.zv-opt-words'));
    const lines = [...range.getClientRects()];
    return [segment.id, Math.min(...lines.map(line => line.left)) - box.left, box.right - Math.max(...lines.map(line => line.right))]; })"""
# 單牆小俯視圖的「前」字：字框頂離圖頂多遠、字框底離前牆那條線（含線寬的一半）多遠。
_COMPASS = """() => { const pic = document.getElementById('zone-face-compass'), word = pic.querySelector('text.zv-compass-word');
    const wall = pic.querySelector('line.zv-compass-wall[data-role=front]');
    const frame = pic.getBoundingClientRect(), text = word.getBoundingClientRect();
    const scale = frame.height / pic.viewBox.baseVal.height, half = parseFloat(getComputedStyle(wall).strokeWidth) * scale / 2;
    const edge = frame.top + wall.y1.baseVal.value * scale - half;
    return {word: word.textContent, top: text.top - frame.top, gap: edge - text.bottom, left: text.left - frame.left,
            right: frame.right - text.right, overflow: getComputedStyle(pic).overflow}; }"""
# 右上十格：看哪一面的牆格與三個工具格（展開圖、切區、尺寸表）中間那條分隔：寬度、顏色、兩邊的底色（透明就往上找）。
_TOOL_SPLIT = """() => { const back = node => { for (let at = node; at; at = at.parentElement) {
        const color = getComputedStyle(at).backgroundColor; if (color && color !== 'transparent' && !color.endsWith(', 0)')) return color; }
        return 'rgb(0, 0, 0)'; };
    const tool = document.getElementById('zone-tab-flat'), wall = tool.previousElementSibling;
    const shadow = getComputedStyle(tool).boxShadow.match(/^(rgba?\\([^)]*\\))\\s+(-?[\\d.]+)px/);
    return {wall: wall.id, wallBack: back(wall), toolBack: back(tool), line: shadow ? shadow[1] : null, width: shadow ? Math.abs(parseFloat(shadow[2])) : 0}; }"""


def _segments_roomy(page: Page, size: str) -> None:
    """三選一每一格的字離左右邊都至少 4 px（修前 1280 寬第三格「不貼（原本的牆）」左邊只剩 0.59 px，貼著選中格的斜角）。"""
    gaps = cast(list[list[object]], page.evaluate(_SEGMENT_GAPS))
    assert len(gaps) == 3, gaps
    tight = [(name, round(cast(float, left), 2), round(cast(float, right), 2)) for name, left, right in gaps
             if cast(float, left) < 4 or cast(float, right) < 4]
    assert tight == [], f"{size} 三選一的字太貼格子邊：{tight}"


def _compass_whole(page: Page, size: str) -> None:
    """單牆小俯視圖的「前」字整個落在圖裡（修前字框頂在圖外 1.5 px、被切掉），也不碰前牆那條線（留至少 1 px）。"""
    found = cast(dict[str, object], page.evaluate(_COMPASS))
    assert found["word"] == "前", found
    assert cast(float, found["top"]) >= 0 and cast(float, found["left"]) >= 0 and cast(float, found["right"]) >= 0, f"{size} 「前」字被圖邊切掉：{found}"
    assert cast(float, found["gap"]) >= 1, f"{size} 「前」字碰到前牆那條線：{found}"


def _tools_apart(page: Page, size: str) -> None:
    """牆格與工具格中間的分隔線至少 2 px，對兩邊底色都有 3:1（WCAG 2.2 非文字對比；修前 2.2:1 與 2.9:1，沒按時分不出哪幾格是工具）。"""
    from tests.engine.test_gui_zone_opening_lock_browser import contrast

    found = cast(dict[str, object], page.evaluate(_TOOL_SPLIT))
    line = found["line"]
    assert isinstance(line, str) and cast(float, found["width"]) >= 2, f"{size} 牆格與工具格中間沒有分隔線：{found}"
    sides = [round(contrast(line, cast(str, found[key])), 2) for key in ("wallBack", "toolBack")]
    assert min(sides) >= 3, f"{size} 分隔線對兩邊底色的對比 {sides}：{found}"


def _check_views(page: Page, size: str) -> None:
    """鎖著的窗、3D、只看門窗、3D 選到窗、單牆視圖也一樣排得下。"""
    page.evaluate("window.openZoneOverview('x0/a')")
    expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/a")
    _settled(page)
    _fits(page, size, "window-locked")
    page.locator("#zone-panel-cancel").click()
    page.locator("#zone-tab-all").click()
    expect(page.locator("#zone-3d")).to_be_visible()
    _settled(page)
    _fits(page, size, "3d")
    page.locator("#zone-only-openings").check()
    expect(page.locator("#zone-opening-list")).to_be_visible()
    _fits(page, size, "3d-openings-only")
    page.locator("#zone-only-openings").uncheck()
    page.evaluate("window.openZoneOverview('x0/a')")
    expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/a")
    _settled(page)
    _fits(page, size, "3d-window-selected")
    page.locator("#zone-panel-cancel").click()
    page.locator("#zone-tab-x0").click()
    expect(page.locator("#zone-face-map")).to_be_visible()
    _settled(page)
    _fits(page, size, "face")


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
        # 開始鍵左邊那一行（要不要重建計算資料）也在頁底：等它寫出來再量，四種寬度都連那一行一起排得下。
        expect(page.locator("#zone-result #zone-surrogate")).to_be_visible()
        _fits(page, f"{width}x{height}", "room")
        _check_panel(page, width, height)
        _check_views(page, f"{width}x{height}")
        page.close()
    context.close()
    assert errors == [], errors


def test_a_short_window_keeps_the_panel_whole_and_brings_its_title_into_view(tmp_path: Path, browser: Browser) -> None:
    """視窗只有 420 高（頁底兩列）：面板不被擠成 0 高，右欄改成自己捲，剛選的那一區標題捲進看得到的範圍
    （修前三段式把右欄鎖死不捲、面板跟著縮到 0，標題整個被切掉）。"""
    _write(tmp_path, _room(WINDOW))
    _library(tmp_path)
    context = browser.new_context(viewport={"width": 1400, "height": 420})
    with _serve(tmp_path) as base:
        page = context.new_page()
        page.goto(base)
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        _open_scheme(page, NAME)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        expect(page.locator("#zone-result #zone-surrogate")).to_be_visible()
        page.evaluate("window.openZoneOverview('x0/b')")
        expect(page.locator("#zone-panel")).to_be_visible()
        _settled(page)
        head = page.locator("#zone-panel .zv-panel-head").bounding_box()
        panel = page.locator("#zone-panel").bounding_box()
        assert head and panel and panel["height"] >= head["height"], (panel, head)
        expect(page.locator("#zone-panel h2")).to_be_in_viewport()
        assert page.evaluate(_NO_SIDEWAYS) == []
        page.close()
    context.close()


@contextmanager
def _zone_page(tmp_path: Path, browser: Browser, width: int, height: int) -> Iterator[Page]:
    """這一種大小打開 03 貼什麼（房間與材料自編），交出頁面；收尾時頁面沒有錯誤。"""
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
        yield page
        page.close()
    context.close()
    assert errors == [], errors


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_three_way_tabs_leave_room_at_every_width(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 1 輪小外觀：三選一第三格「不貼（原本的牆）」在 1280 寬左邊只剩 0.6 px。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        page.evaluate("window.openZoneOverview('x0/a')")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/a")
        _settled(page)
        _segments_roomy(page, f"{width}x{height}")


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_walls_and_tools_are_split_by_a_clear_line_at_every_width(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 1 輪小外觀：右上十格沒按時分不出哪三格是工具（分隔線對兩邊底色只有 2.6:1、2.9:1）。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        page.locator("#zone-tab-all").click()
        expect(page.locator("#zone-3d")).to_be_visible()
        _settled(page)
        page.mouse.move(0, 0)
        _tools_apart(page, f"{width}x{height}")


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_the_face_compass_word_is_whole_at_every_width(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 1 輪 F5：單牆小俯視圖的「前」字四種寬度都被圖頂切掉 1.5 px、字底碰前牆那條粗線。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        page.locator("#zone-tab-x0").click()
        expect(page.locator("#zone-face-map")).to_be_visible()
        _settled(page)
        _compass_whole(page, f"{width}x{height}")
