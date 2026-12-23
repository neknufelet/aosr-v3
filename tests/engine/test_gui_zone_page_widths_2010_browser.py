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
# 小俯視圖每一面的字母（#2099 換掉單牆小指北圖）：字框離自己那一格四邊、離整塊小俯視圖四邊各多遠，格子彼此疊不疊。
_LETTERS = """() => { const plan = document.querySelector('#zone-mini-plan .zf-plan').getBoundingClientRect();
    const spare = (inner, outer) => Math.min(inner.left - outer.left, inner.top - outer.top, outer.right - inner.right, outer.bottom - inner.bottom);
    const cells = [...document.querySelectorAll('#zone-mini-plan button[data-face]')].map(cell => { const range = document.createRange();
        range.selectNodeContents(cell.querySelector('b')); return {name: cell.textContent, text: range.getBoundingClientRect(), box: cell.getBoundingClientRect()}; });
    const over = (a, b) => a.left < b.right - 0.01 && b.left < a.right - 0.01 && a.top < b.bottom - 0.01 && b.top < a.bottom - 0.01;
    return cells.map((cell, index) => ({name: cell.name, inCell: spare(cell.text, cell.box), inPlan: spare(cell.box, plan),
        crowded: cells.slice(index + 1).filter(other => over(cell.box, other.box)).map(other => other.name)})); }"""
# 看哪一面（右欄上半的小俯視圖）跟工具（標頭的三種看法與切區）分在兩處；小俯視圖與底下內容之間有一條線；工具的框對底色夠清楚。
_TOOL_SPLIT = """() => { const back = node => { for (let at = node; at; at = at.parentElement) {
        const color = getComputedStyle(at).backgroundColor; if (color && color !== 'transparent' && !color.endsWith(', 0)')) return color; }
        return 'rgb(0, 0, 0)'; };
    const box = node => node.getBoundingClientRect(), nav = document.getElementById('zone-mini-plan'), below = nav.nextElementSibling;
    const line = getComputedStyle(nav), head = box(document.getElementById('zone-head'));
    const tools = [document.querySelector('#zone-head .zf-seg'), document.getElementById('zone-tab-cut')];
    return {width: line.borderBottomStyle === 'solid' ? parseFloat(line.borderBottomWidth) : 0, line: line.borderBottomColor, back: back(nav),
            above: box(nav).bottom <= box(below).top + 0.5, inHead: tools.every(tool => box(tool).top >= head.top && box(tool).bottom <= head.bottom && box(tool).right <= box(nav).left),
            tools: tools.map(tool => [parseFloat(getComputedStyle(tool).borderTopWidth), getComputedStyle(tool).borderTopColor, back(tool.parentElement)])}; }"""


def _segments_roomy(page: Page, size: str) -> None:
    """三選一每一格的字離左右邊都至少 4 px（修前 1280 寬第三格「不貼（原本的牆）」左邊只剩 0.59 px，貼著選中格的斜角）。"""
    gaps = cast(list[list[object]], page.evaluate(_SEGMENT_GAPS))
    assert len(gaps) == 3, gaps
    tight = [(name, round(cast(float, left), 2), round(cast(float, right), 2)) for name, left, right in gaps
             if cast(float, left) < 4 or cast(float, right) < 4]
    assert tight == [], f"{size} 三選一的字太貼格子邊：{tight}"


def _letters_whole(page: Page, size: str) -> None:
    """小俯視圖每一面的字母整個落在自己那一格、那一格整個落在小俯視圖裡，彼此不疊（修前單牆小指北圖的「前」字被圖頂切掉）。"""
    found = cast(list[dict[str, object]], page.evaluate(_LETTERS))
    assert len(found) == 6, found
    bad = [cell for cell in found if cast(float, cell["inCell"]) < 0 or cast(float, cell["inPlan"]) < 0 or cell["crowded"]]
    assert bad == [], f"{size} 字母被切掉或疊在一起：{bad}"


def _tools_apart(page: Page, size: str) -> None:
    """看哪一面與工具分得出來：工具在標頭、看哪一面在右欄上半，中間不混排；小俯視圖下緣有線；工具的框對底色有 3:1（WCAG 2.2 非文字對比）。"""
    from tests.engine.test_gui_zone_opening_lock_browser import contrast

    found = cast(dict[str, object], page.evaluate(_TOOL_SPLIT))
    assert found["inHead"] and found["above"], f"{size} 工具跟看哪一面混在一起：{found}"
    assert cast(float, found["width"]) >= 1 and contrast(cast(str, found["line"]), cast(str, found["back"])) > 1.3, f"{size} 小俯視圖下緣沒有線：{found}"
    for width, colour, back in cast(list[tuple[float, str, str]], found["tools"]):
        assert width >= 1 and contrast(colour, back) >= 3, f"{size} 工具的框看不清楚：{found}"


def _check_views(page: Page, size: str) -> None:
    """鎖著的窗、3D、圖例只看門窗、3D 選到窗、單牆視圖也一樣排得下。"""
    page.locator("#zone-panel-cancel").click()  # 前一段小框改過沒套用：先取消才換得了區（#2103）
    page.evaluate("window.openZoneOverview('x0/a')")
    expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/a")
    _settled(page)
    _fits(page, size, "window-locked")
    page.locator("#zone-panel-cancel").click()
    page.locator("#zone-tab-all").click()
    expect(page.locator("#zone-3d")).to_be_visible()
    _settled(page)
    _fits(page, size, "3d")
    page.locator("#zone-result-opening").click()
    expect(page.locator("#zone-opening-list")).to_be_visible()
    _fits(page, size, "3d-openings-only")
    page.locator("#zone-result-opening").click()
    expect(page.locator("#zone-opening-list")).to_have_count(0)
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
def test_faces_and_tools_are_clearly_apart_at_every_width(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 1 輪小外觀：右上十格沒按時分不出哪三格是工具；#2099 起工具在標頭、看哪一面在小俯視圖。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        page.locator("#zone-tab-all").click()
        expect(page.locator("#zone-3d")).to_be_visible()
        _settled(page)
        page.mouse.move(0, 0)
        _tools_apart(page, f"{width}x{height}")


@pytest.mark.parametrize(("width", "height"), SIZES)
def test_every_mini_plan_letter_is_whole_at_every_width(tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    """抓第 1 輪 F5：單牆小指北圖的「前」字四種寬度都被圖頂切掉；#2099 起換成小俯視圖，每一面的字母都要完整。"""
    with _zone_page(tmp_path, browser, width, height) as page:
        page.locator("#zone-tab-x0").click()
        expect(page.locator("#zone-face-map")).to_be_visible()
        _settled(page)
        _letters_whole(page, f"{width}x{height}")
