"""01 搜房型實機視覺審查（#2004）的五項真瀏覽器考卷：

1. 3D 跟平面同一份外框：後牆雙切角的房間上下各 6 條邊（共 18 條、12 個角點），長方形各 4 條（12 條、8 個角點）。
2. 曲線讀取中：曲線框標 ``aria-busy``、角標只寫「讀取曲線中」、不先下「只畫 0.1 空殼」；讀回來下面兩張卡不跳；讀不到寫「讀取失敗」。
3. 清單標頭照顯示的列數寫「顯示 X／共 Y 間」，表頭說明綠線；一欄印出來的數字一樣、只有原始值最低那一格標綠時寫明。
4. 三邊固定時橘鈕寫「計算目前設定」並帶出要算的尺寸；檢視中哪一間跟「用第 N 間到 02」分開寫；對照席寫「只供比較」照樣停用。
5. 兩張低頻圖各自寫用途、頻段（照畫出來的頻點）、牆況與分貝基準。

資料夾真的走完搜尋與細算（能量是考卷的假計算，見 _three_axis_room_cases.py），方案是考卷自編的房間，不是哪一間真的房間。"""
from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.search.store import refine_result_name
from tests.engine._input_step import show_setup_tab
from tests.engine._three_axis_room_cases import install_job, three_axis_store
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_room_search_three_axis_browser import (
    AXES, CHART, CLASHES, CLIPPED, DETAIL, EARLY, LIST, NEARBY, SHORT, _pick, _printed, _real_state, _seats, _shown_list)
from tests.engine.test_gui_search_results_late_browser import _until

NAMES = {"low": "超低頻", "mid": "中低頻", "seat": "座位穩定度"}
TIE = "依原始數值比較，顯示值相同"
# 3D 房間的邊：只收房間那兩種筆（實線淡灰、靠近看的人那幾條虛線），不收喇叭、椅子、家具；回幾條線、幾個不同的角點（取到 0.1 像素）。
ROOM_EDGES = """() => {
  const proto = CanvasRenderingContext2D.prototype, kept = {beginPath: proto.beginPath, moveTo: proto.moveTo, lineTo: proto.lineTo, stroke: proto.stroke};
  let path = [], start = null;
  const strokes = [];
  proto.beginPath = function (...args) { path = []; return kept.beginPath.apply(this, args); };
  proto.moveTo = function (x, y) { start = [x, y]; return kept.moveTo.call(this, x, y); };
  proto.lineTo = function (x, y) { path.push([start, [x, y]]); start = [x, y]; return kept.lineTo.call(this, x, y); };
  proto.stroke = function (...args) { strokes.push({style: String(this.strokeStyle).toLowerCase(), dashed: this.getLineDash().length > 0, path}); return kept.stroke.apply(this, args); };
  try { window.drawRoom3d(); } finally { Object.assign(proto, kept); }
  const room = strokes.filter(item => item.style === '#8a8e95' || item.dashed).flatMap(item => item.path);
  const corners = new Set(room.flat().map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`));
  return [room.length, corners.size];
}"""
# 一個平面圖多邊形有幾個不同的角點。
CORNERS = "(node) => new Set(node.getAttribute('points').trim().split(/\\s+/)).size"
ROOMS_REPLY = re.compile(r".*/api/search-jobs/[^/]+/rooms/\d+$")


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    with pytest.MonkeyPatch.context() as patch:
        yield three_axis_store(tmp_path_factory.mktemp("visual"), patch).path


def _show_3d(page: Page) -> tuple[int, int]:
    page.locator("#view-room-3d").click()
    expect(page.locator("#room-3d")).to_be_visible()
    page.wait_for_function("document.getElementById('room-3d').clientWidth > 200")
    return cast(tuple[int, int], tuple(page.evaluate(ROOM_EDGES)))


# ---- 1. 3D 外框 ----

def test_3d_of_a_picked_room_draws_the_same_cut_corners_as_its_plan(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        for seat in (seats[0], seats[1], seats[-1]):
            _pick(page, seat["trial_number"])
            plan = page.locator("#room-search-plan polygon.outline")
            assert plan.evaluate(CORNERS) == 6, "上方小平面要是後牆切兩角的六邊形，這一題才考得到"
            assert _show_3d(page) == (18, 12), "3D 上下各 6 條邊、6 條垂直邊，共 12 個角點"
            page.locator("#view-plan-xy").click()
            expect(page.locator("#plan-xy polygon.plan-outline")).to_have_count(1, timeout=SHORT)
            page.wait_for_function("(n) => new Set(document.querySelector('#plan-xy polygon.plan-outline').getAttribute('points')"
                                   ".trim().split(/\\s+/)).size === n", arg=6)
            # 轉一下再量：旋轉後照樣是同一份外框。
            page.locator("#view-room-3d").click()
            canvas = page.locator("#room-3d").bounding_box()
            assert canvas is not None
            page.mouse.move(canvas["x"] + 60, canvas["y"] + 60)
            page.mouse.down()
            page.mouse.move(canvas["x"] + 160, canvas["y"] + 90)
            page.mouse.up()
            assert _show_3d(page) == (18, 12)
        _assert_quiet(watched)


def test_3d_of_the_form_room_follows_its_cut_plan_and_a_box_stays_a_box(folder: Path, tmp_path: Path, browser: Browser) -> None:
    cut, box = tmp_path / "cut", tmp_path / "box"
    install_job(folder, cut)
    shutil.rmtree(cut / "search-jobs")  # 只留那一份有切角的方案，沒有搜房型結果：3D 畫的是表單那一間
    _write(box, _room(ROOM))
    for data, wanted in ((cut, (18, 12)), (box, (12, 8))):
        with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
            page = watched.page
            _opened(page, ROOM)
            page.locator("#view-plan-xy").click()
            expect(page.locator("#plan-xy polygon.plan-outline")).to_have_count(1 if data == cut else 0, timeout=SHORT)
            assert _show_3d(page) == wanted
            _assert_quiet(watched)


# ---- 2. 曲線讀取中 ----

def _hold(page: Page, held: list[Route], state: dict[str, bool]) -> None:
    def answer(route: Route) -> None:
        if state["hold"]:
            held.append(route)
        else:
            route.continue_()
    page.route(ROOMS_REPLY, answer)


def _nth(page: Page, held: list[Route], count: int) -> Route:
    """等到扣住第 ``count`` 個請求（路由回呼在 Python 這邊記，頁面上沒有條件可等；有上限，等不到就紅）。"""
    for _ in range(400):
        if len(held) >= count:
            return held[count - 1]
        page.wait_for_timeout(25)
    raise AssertionError("等不到那一個請求")


def _tops(page: Page) -> list[float]:
    return cast(list[float], page.evaluate(f"""() => ['{EARLY}', '{NEARBY}', '{CHART}'].map(id => {{
      const box = document.querySelector(id).getBoundingClientRect(); return [box.top + scrollY, box.height]; }}).flat()"""))


@pytest.mark.parametrize("height", [800, 900])  # 曲線高度照視窗高低分兩種（860 上下），兩種都要留得剛好
def test_curve_loading_says_only_loading_and_nothing_below_jumps(folder: Path, tmp_path: Path, browser: Browser, height: int) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    held: list[Route] = []
    state = {"hold": True}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": height})
        _hold(page, held, state)
        page.goto(base)
        _opened(page, ROOM)
        first = _until(page, held)
        box, chart = page.locator("#room-search-chart"), page.locator(CHART)
        expect(page.locator(DETAIL)).to_be_visible(timeout=SHORT)
        expect(box).to_have_attribute("aria-busy", "true", timeout=SHORT)
        expect(chart.locator(".head .only")).to_have_text("讀取曲線中")
        expect(chart).not_to_contain_text("只畫 0.1 空殼")
        expect(page.locator(f"{DETAIL} .detail-title")).to_have_text("決賽第 1 間")
        expect(chart.locator(".chart-meta")).to_contain_text("牆況 讀取中")
        state["hold"] = False
        first.continue_()
        expect(chart.locator("polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
        expect(box).not_to_have_attribute("aria-busy", "true")
        expect(chart.locator(".head .only")).not_to_have_text("讀取曲線中")
        # 游標停在這一間的圖上，換一間（曲線還在路上）：上一間的游標與讀數不留。
        drawn = chart.locator(".chart > svg").bounding_box()
        assert drawn is not None
        page.mouse.move(drawn["x"] + drawn["width"] / 2, drawn["y"] + drawn["height"] / 2)
        expect(chart.locator(".read")).not_to_have_text("")
        state["hold"] = True
        page.locator(f"{LIST} tr[data-trial='{seats[1]['trial_number']}'] .pick").click()
        second = _nth(page, held, 2)
        expect(box).to_have_attribute("aria-busy", "true")
        assert chart.locator(".cursor[visibility=visible]").count() == 0
        assert all(not text.strip() for text in chart.locator(".read").all_inner_texts())
        state["hold"] = False
        second.continue_()
        expect(chart.locator("polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
        _assert_quiet(watched)


@pytest.mark.parametrize("height", [800, 900])
def test_cards_below_stay_put_when_curves_arrive(folder: Path, tmp_path: Path, browser: Browser, height: int) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    held: list[Route] = []
    state = {"hold": True}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": height})
        _hold(page, held, state)
        page.goto(base)
        _opened(page, ROOM)
        first = _until(page, held)
        expect(page.locator(f"{DETAIL} .detail-title")).to_have_text("決賽第 1 間", timeout=SHORT)
        expect(page.locator(NEARBY)).to_be_visible()
        page.evaluate("document.fonts.ready")
        before = _tops(page)
        state["hold"] = False
        first.continue_()
        expect(page.locator(f"{CHART} polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
        assert _tops(page) == pytest.approx(before, abs=1), "曲線讀回來，下面的早反射與附近擺位卡不准跳位"
        _assert_quiet(watched)


def test_curve_that_cannot_be_read_says_so_and_a_retry_reads_again(folder: Path, tmp_path: Path, browser: Browser) -> None:
    """第 1 間的曲線第一次讀不到：寫讀取失敗、不寫只畫空殼；換一間再點回來重讀，讀的時候寫讀取中，讀到了不再掛著讀取失敗。"""
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    held: list[Route] = []
    state = {"fail": True, "hold": False}

    def answer(route: Route) -> None:
        if state["fail"]:
            route.fulfill(status=500, json={"error": "讀不到存檔"})
        elif state["hold"]:
            held.append(route)
        else:
            route.continue_()
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.route(ROOMS_REPLY, answer)
        page.goto(base)
        _opened(page, ROOM)
        chart, say = page.locator(CHART), page.locator(f"{CHART} .head .only")
        expect(chart).to_contain_text("這一間的頻響讀不到", timeout=SHORT)
        expect(say).to_have_text("讀取失敗")
        expect(page.locator("#room-search-chart")).not_to_have_attribute("aria-busy", "true")
        state["fail"] = False
        _pick(page, seats[1]["trial_number"])
        state["hold"] = True
        page.locator(f"{LIST} tr[data-trial='{seats[0]['trial_number']}'] .pick").click()
        again = _nth(page, held, 1)
        expect(say).to_have_text("讀取曲線中")
        expect(page.locator("#room-search-chart")).to_have_attribute("aria-busy", "true")
        state["hold"] = False
        again.continue_()
        expect(chart.locator("polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
        expect(say).not_to_have_text("讀取失敗")
        assert watched.page_errors == []


# ---- 3. 清單標頭與綠線 ----

def _ties(seats: list[dict[str, float]]) -> set[str]:
    """哪幾欄印出來的最低值不只一列、但只有原始值最低那一列標綠。"""
    found = set()
    for key in AXES:
        values = [row[f"axis_{key}"] for row in seats]
        best = min(values)
        if any(_printed(value) == _printed(best) and value != best for value in values):
            found.add(key)
    return found


def test_list_header_counts_shown_rows_and_explains_display_ties(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        panel, count, note = page.locator("#room-search-axes"), page.locator("#room-search-count"), page.locator("#room-search-tie-note")
        expect(panel).to_contain_text("綠線＝目前清單最低")
        seen: set[str] = set()
        for shown, only in ((seats, False), (seats[:5], True)):
            page.get_by_label("只看決賽前 5 間").set_checked(only)
            expect(count).to_have_text(f"顯示 {len(shown)}／共 {len(seats)} 間")
            ties = _ties(cast(list[dict[str, float]], shown))
            seen |= {f"tie:{key}" for key in ties} | {f"plain:{key}" for key in set(AXES) - ties}
            if ties:
                expect(note).to_be_visible()
                expect(note).to_contain_text(TIE)
            else:
                expect(note).to_be_hidden()
            said = note.inner_text() if ties else ""
            for key in AXES:
                assert (NAMES[key] in said) == (key in ties), (key, said)
                best = panel.locator(f"tbody td.best:nth-child({AXES.index(key) + 2})")
                titles = best.evaluate_all("cells => cells.map(cell => cell.title)")
                assert titles and all((TIE in title) == (key in ties) for title in titles), (key, titles)
        assert any(item.startswith("tie:") for item in seen) and any(item.startswith("plain:") for item in seen), "考卷資料要兩種都有"
        _assert_quiet(watched)


def test_green_marks_keep_the_raw_minimum_and_only_flag_true_display_ties(tmp_path: Path, browser: Browser) -> None:
    """對照組：原始值完全一樣（兩格都綠）、顯示值不一樣，都不寫；只有顯示一樣、原始值較高的不綠時才寫。綠的那一格照舊是原始最低。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        found = page.evaluate("""(cases) => cases.map((values) => {
          const table = document.createElement('table');
          table.innerHTML = '<thead><tr><th><button data-sort="order"></button></th></tr></thead><tbody></tbody>';
          const rows = values.map((value, index) => ({trial: index, axes: {low: 1, mid: 2 + index, seat: value}, pareto: {layer: 1}}));
          const ties = window.roomSearchDetail.rows(table.tBodies[0], rows, [], 'x0', () => {});
          const best = [...table.querySelectorAll('tbody tr')].map((row) => row.cells[3].classList.contains('best'));
          return [ties, best];
        })""", [[0.41, 0.44], [0.41, 0.41], [0.41, 0.56], [0.44, 0.41]])
        assert found == [[["seat"], [True, False]], [[], [True, True]], [[], [True, False]], [["seat"], [False, True]]]
        _assert_quiet(watched)


# ---- 4. 橘鈕、檢視中、採用 ----

def test_fixed_room_button_says_what_it_computes(tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        go, eta = page.locator("#room-search"), page.locator("#room-search-eta")
        expect(go).to_have_text("計算目前設定")
        expect(eta).to_have_text("要算 7 × 6 × 3.2 m")
        expect(page.locator("#room-search-viewing")).to_be_hidden()
        # 改一個固定的邊：要算的尺寸跟著換。
        page.locator("#room-max-Lx").fill("7.6")
        page.locator("#room-min-Lx").fill("7.6")
        page.locator("#room-min-Lx").press("Tab")
        expect(eta).to_have_text("要算 7.6 × 6 × 3.2 m", timeout=SHORT)
        # 自訂房沒有橘鈕：旁邊那一行尺寸也不寫。
        page.locator("#room-upload").click()
        expect(page.locator("body")).to_have_attribute("data-custom-room", "")
        expect(go).to_be_hidden()
        expect(eta).to_be_hidden()
        page.locator("#room-box").click()
        expect(eta).to_be_visible()
        page.locator("#room-max-Lx").fill("8.5")
        expect(go).to_have_text("確認，開始搜房型", timeout=SHORT)
        expect(eta).not_to_contain_text("要算")
        _assert_quiet(watched)


def test_viewing_and_taking_are_written_apart_and_contrast_room_is_only_for_comparing(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        viewing, link = page.locator("#room-search-viewing"), page.locator("#to-step-02")
        expect(viewing).to_have_text("檢視中・決賽第 1 間")
        expect(link).to_have_text("用第 1 間到 02")
        other = seats[-1]["trial_number"]
        role = page.locator(f"{LIST} tr[data-trial='{other}'] .tag").inner_text()
        _pick(page, other)
        expect(viewing).to_have_text(f"檢視中・{role}")
        expect(link).to_have_text("只供比較")
        expect(link).to_have_attribute("aria-disabled", "true")
        _pick(page, seats[1]["trial_number"])
        expect(viewing).to_have_text("檢視中・決賽第 2 間")
        expect(link).to_have_text("用第 2 間到 02")
        expect(link).not_to_have_attribute("aria-disabled", "true")
        _assert_quiet(watched)


# ---- 5. 兩張低頻圖各自的標題、頻段、牆況、分貝基準 ----

def _band(frequencies: list[float], low: float, high: float) -> str:
    kept = [f for f in frequencies if low <= f <= high]
    return f"頻段 {round(min(kept))}–{round(max(kept))} Hz"


def test_two_low_frequency_charts_say_what_they_show(folder: Path, tmp_path: Path, browser: Browser) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    scored = next(seat for seat in seats if _real_state(seat) == "scored")
    unscored = next(seat for seat in seats[:5] if _real_state(seat) != "scored")
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        title, top, lower = page.locator(f"{CHART} .head h2"), page.locator(f"{CHART} .chart-meta"), page.locator("#room-search-seats-head")
        for seat, walls in ((scored, "牆況 0.1 空殼＋真實原牆"), (unscored, "牆況 只有 0.1 空殼")):
            _pick(page, seat["trial_number"])
            curves = json.loads((folder / refine_result_name(seat["trial_number"])).read_bytes())["curves"]
            frequencies = [f for f, energy in zip(curves[0]["primary"]["frequencies_hz"], curves[0]["primary"]["fem_energy"], strict=True)
                           if energy is not None and math.isfinite(energy)]
            expect(title).to_have_text("空殼和原牆對照")
            for words in (_band(frequencies, 30, 300), walls, "分貝 各線對自己的平均"):
                expect(top).to_contain_text(words)
            expect(lower.locator("b")).to_have_text("主位和周圍座位範圍", timeout=SHORT)
            for words in (_band(frequencies, 20, 200), "牆況 0.1 空殼", "分貝 相對聲級，基準未提供"):
                expect(lower).to_contain_text(words)
        _assert_quiet(watched)


# ---- 四種寬度：新加的字不擠、不疊、不裁，3D 照樣是切角 ----

@pytest.mark.parametrize(("width", "height"), [(1120, 760), (1280, 800), (1440, 900), (1920, 1080)])
def test_new_words_fit_every_width(folder: Path, tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    with _serve(data) as base, _open(browser, base, viewport_width=width) as watched:
        page = watched.page
        page.set_viewport_size({"width": width, "height": height})
        _shown_list(watched)
        for seat in (seats[0], seats[-1]):
            _pick(page, seat["trial_number"])
            expect(page.locator("#room-search-viewing")).to_be_visible()
            page.evaluate("scrollTo(0, 0)")
            parts = [page.locator(name).bounding_box() for name in ("#room-search", "#room-search-viewing", "#to-step-02")]
            assert all(parts), parts
            boxes = cast(list[dict[str, float]], parts)
            for left, right in zip(boxes, boxes[1:], strict=False):
                assert left["x"] + left["width"] <= right["x"] + 1, f"頁底三個字疊在一起：{boxes}"
            assert boxes[-1]["x"] + boxes[-1]["width"] <= width + 1
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth"), "整頁可以左右捲"
            assert page.evaluate(CLASHES) == []
            assert page.evaluate(CLIPPED) == []
            assert _show_3d(page) == (18, 12)
        _assert_quiet(watched)


# ---- Florian 12-18 補：01 左圖右控、寬螢幕平面放大、搜尋前 3D 的喇叭與主位寫示意 ----

TABS = ("mode", "room", "materials", "openings", "furniture", "search")


@pytest.mark.parametrize(("width", "height"), [(1120, 760), (1280, 800), (1440, 900), (1920, 1080)])
def test_controls_stay_on_the_right_whatever_tab_is_open(folder: Path, tmp_path: Path, browser: Browser, width: int, height: int) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    with _serve(data) as base, _open(browser, base, viewport_width=width) as watched:
        page = watched.page
        page.set_viewport_size({"width": width, "height": height})
        _shown_list(watched)
        edge = cast(int, page.evaluate("document.documentElement.clientWidth"))
        seen = []
        for tab in (*TABS, "search"):
            show_setup_tab(page, tab)
            panel, picture = page.locator("#input-setup").bounding_box(), page.locator("#scheme-section .room-plan").bounding_box()
            assert panel is not None and picture is not None
            assert picture["x"] + picture["width"] <= panel["x"] + 1, f"{tab}：操作面板要在圖的右邊 {panel} {picture}"
            assert panel["x"] + panel["width"] == pytest.approx(edge, abs=2), f"{tab}：操作面板要貼右邊"
            seen.append(round(panel["x"]))
        assert max(seen) - min(seen) <= 1, f"換分頁時操作面板跳邊：{seen}"
        show_setup_tab(page, "search")
        detail, panel = page.locator(DETAIL).bounding_box(), page.locator("#input-setup").bounding_box()
        assert detail is not None and panel is not None and detail["x"] + detail["width"] <= panel["x"] + 1
        listed = page.locator("#room-search-axes").bounding_box()
        assert listed is not None and listed["x"] >= panel["x"] - 1, "候選清單在右邊的操作面板裡"
        _assert_quiet(watched)


@pytest.mark.parametrize(("width", "wide"), [(1440, False), (1920, True)])
def test_wide_screens_scale_up_the_plan_column(folder: Path, tmp_path: Path, browser: Browser, width: int, wide: bool) -> None:
    data = tmp_path / "data"
    install_job(folder, data)
    with _serve(data) as base, _open(browser, base, viewport_width=width) as watched:
        page = watched.page
        page.set_viewport_size({"width": width, "height": 1080})
        _shown_list(watched)
        card = page.locator("#room-search-part-plan").bounding_box()
        drawn = page.locator("#room-search-plan svg").bounding_box()
        assert card is not None and drawn is not None
        if wide:
            assert card["width"] == pytest.approx(min(510, 0.28 * width), abs=2), card
            assert drawn["width"] > 400, "平面圖跟著那一欄放大"
        else:
            assert card["width"] <= 337, card
        assert page.evaluate(CLASHES) == []
        assert page.evaluate(CLIPPED) == []
        _assert_quiet(watched)


# 3D 上喇叭、椅子、頭（線寬 1.2 的那幾筆）用什麼顏色，左下角寫了哪幾句。
PEOPLE = """() => {
  const proto = CanvasRenderingContext2D.prototype, kept = {stroke: proto.stroke, fillText: proto.fillText};
  const inks = new Set(), words = [];
  proto.stroke = function (...args) { if (Math.abs(this.lineWidth - 1.2) < 1e-6) inks.add(String(this.strokeStyle).toLowerCase()); return kept.stroke.apply(this, args); };
  proto.fillText = function (text, ...rest) { words.push(String(text)); return kept.fillText.call(this, text, ...rest); };
  try { window.drawRoom3d(); } finally { Object.assign(proto, kept); }
  const css = (name) => { const probe = document.createElement('i'); probe.style.color = `var(${name})`; document.body.append(probe);
    const [r, g, b] = getComputedStyle(probe).color.match(/\\d+/g).map(Number); probe.remove(); return '#' + [r, g, b].map(v => v.toString(16).padStart(2, '0')).join(''); };
  return {inks: [...inks], words, soft: css('--soft'), ink: css('--ink')};
}"""


def _light(colour: str) -> float:
    return sum(int(colour[index:index + 2], 16) for index in (1, 3, 5)) / 3


def test_people_in_the_3d_before_search_are_brighter_than_walls_and_marked_as_sketch(folder: Path, tmp_path: Path, browser: Browser) -> None:
    box, found = tmp_path / "box", tmp_path / "found"
    _write(box, _room(ROOM))
    install_job(folder, found)
    with _serve(box) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _show_3d(page)
        drawn = cast(dict[str, object], page.evaluate(PEOPLE))
        assert drawn["inks"] == [drawn["soft"]], drawn
        assert _light(cast(str, drawn["soft"])) > _light("#8a8e95"), "喇叭與主位要比牆線亮"
        assert "喇叭、主位為示意" in cast(list[str], drawn["words"])
        _assert_quiet(watched)
    with _serve(found) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        _show_3d(page)
        drawn = cast(dict[str, object], page.evaluate(PEOPLE))
        assert drawn["inks"] == [drawn["ink"]] and "喇叭、主位為示意" not in cast(list[str], drawn["words"]), "搜出來那一間照樣畫清楚"
        _assert_quiet(watched)
