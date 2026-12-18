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
from playwright.sync_api import Browser, FloatRect, Page, Route, expect

from aosr.geometry.plan_walls import CORNERS as CUT_CORNERS, CornerCut, PlanFrame, PlanWalls, SideWall
from aosr.geometry.shoebox import Room
from aosr.physics.report_plan import plan_limits
from aosr.search.store import refine_result_name
from tests.engine._input_step import show_setup_tab
from tests.engine._three_axis_room_cases import install_job, three_axis_store
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_room_search_three_axis_browser import (
    AXES, CHART, CLASHES, CLIPPED, DETAIL, EARLY, LIST, NEARBY, SHORT, _pick, _printed, _real_state, _seats, _shown_list)
from tests.engine.test_gui_search_results_late_browser import _until

Doc = dict[str, object]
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


# ---- 第一輪審查五個反例（PR #2005 r1）：換房當下頁底、斜牆點選、同房亂序、曲線錯誤殘留、沒有線的角標 ----

# 01 表單那一間 6 × 4 × 3 m、前牆 x0；切前左角（兩腿各幾公尺）、左牆前端內推幾公尺。考卷自編的房間。
PLAN_NONE = {"along_end_m": 0.0, "along_side_m": 0.0}


def _cut_room(name: str, legs: float, inset: float = 0.0, back_inset: float = 0.0) -> Doc:
    document = _room(name)
    scene = cast(Doc, document["scene"])
    scene["room_m"] = {"Lx": 6.0, "Ly": 4.0, "Lz": 3.0}
    document["speakers"] = {"left": {"x": 1.0, "y": 1.3, "z": 1.2}, "right": {"x": 1.0, "y": 2.7, "z": 1.2}}
    document["receiver_set"] = {"points": [
        {"receiver_id": "main", "role": "primary", "position_m": (3.2, 2.0, 1.2), "importance": 1.0},
        {"receiver_id": "side", "role": "surrounding", "position_m": (3.3, 2.0, 1.2), "importance": 1.0,
         "direction_relative_to_primary": "left"}]}
    if legs or inset:
        scene["plan"] = {"front_wall": "x0", "left": {"front_inset_m": inset, "back_inset_m": back_inset},
                         "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                         "front_left": {"along_end_m": legs, "along_side_m": legs},
                         "front_right": PLAN_NONE, "back_left": PLAN_NONE, "back_right": PLAN_NONE}
    return document


def _screen(box: FloatRect, room: tuple[float, float, float], point: tuple[float, float, float], yaw: float = -2.35) -> tuple[float, float]:
    """room3d.js 的視角（開頁 yaw −2.35、pitch 0.5；拖轉過就傳轉後的 yaw）把房間座標一點換到螢幕上（照 drawRoom3d 的置中與縮放）。"""
    pitch = 0.5
    lx, ly, lz = room

    def turn(x: float, y: float, z: float) -> tuple[float, float]:
        x, y, z = x - lx / 2, y - ly / 2, z - lz / 2
        return x * math.cos(yaw) - y * math.sin(yaw), (x * math.sin(yaw) + y * math.cos(yaw)) * math.sin(pitch) + z * math.cos(pitch)
    corners = [turn(x, y, z) for x in (0, lx) for y in (0, ly) for z in (0, lz)]
    us, vs = [c[0] for c in corners], [c[1] for c in corners]
    w, h = box["width"], box["height"]
    scale = 0.86 * min(w / (max(us) - min(us)), h / (max(vs) - min(vs)))
    ox, oy = w / 2 - (max(us) + min(us)) / 2 * scale, h / 2 + (max(vs) + min(vs)) / 2 * scale
    u, v = turn(*point)
    return box["x"] + ox + u * scale, box["y"] + oy - v * scale


def test_clicking_a_slanted_or_straight_wall_in_3d_names_that_wall(tmp_path: Path, browser: Browser) -> None:
    """3D 點斜牆送斜牆名、點直牆送直牆名，跟斜牆多長無關（審查 r1 第 2 條：前左兩腿各 1.6 m 的斜牆長 2.26 m，
    超過短邊一半就被猜成左牆 y0、真的左牆反而點成天花）。小切角 0.5 m、左牆內推的斜側牆、長方形一起考。"""
    names = {"front": "x0", "left": "y0", "front_left": "front_left"}
    for legs, inset in ((1.6, 0.0), (0.5, 0.0), (1.0, 0.4), (0.0, 0.0)):
        name = f"cut-{legs}-{inset}".replace(".", "_")
        data = tmp_path / name
        _write(data, _cut_room(name, legs, inset))
        cut = CornerCut(legs, legs) if legs else CornerCut(0.0, 0.0)
        plan = PlanWalls(6.0, 4.0, SideWall(inset, 0.0), SideWall(0.0, 0.0), (cut, *(CornerCut(0.0, 0.0),) * 3))
        edges = [edge for edge in plan.edges(plan_limits()) if edge.wall in names]
        assert ("front_left" in {edge.wall for edge in edges}) == bool(legs)
        with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
            page = watched.page
            _opened(page, name)
            page.locator("#view-plan-xy").click()
            expect(page.locator("#plan-xy polygon.plan-outline")).to_have_count(1 if legs or inset else 0, timeout=SHORT)
            _show_3d(page)
            page.evaluate("() => { window.faces = []; addEventListener('room3d-face', (event) => window.faces.push(event.detail)); }")
            box = page.locator("#room-3d").bounding_box()
            assert box is not None
            got: dict[str, str] = {}
            for edge in edges:
                middle = ((edge.start[0] + edge.end[0]) / 2, (edge.start[1] + edge.end[1]) / 2, 1.5)
                page.mouse.click(*_screen(box, (6.0, 4.0, 3.0), middle))
                page.wait_for_function("(n) => window.faces.length === n", arg=len(got) + 1)
                got[edge.wall] = page.evaluate("window.faces.at(-1)")
                expect(page.locator(f'#initial-materials .initial-row[data-group="{names[edge.wall]}"]')).to_have_attribute(
                    "data-picked", "true")
            assert got == {edge.wall: names[edge.wall] for edge in edges}, (legs, inset, got)
            _assert_quiet(watched)


def test_a_deeply_inset_left_wall_with_a_cut_corner_stays_on_the_left(tmp_path: Path, browser: Browser) -> None:
    """左牆前端內推 1.8 m、後端 1.7 m、前左兩腿 1.6 m（審查 r2）：左邊那幾段的平均座標跨過房間中線，之前整邊被當成右邊，
    點前左斜牆得 front_right、點左牆得 yL，真的右牆也被蓋掉。前牆、前左斜牆、左牆照開頁視角點，右牆、後牆轉半圈再點。"""
    name = "deep-inset"
    data = tmp_path / name
    document = _cut_room(name, 1.6, 1.8, 1.7)
    document["speakers"] = {"left": {"x": 1.8, "y": 2.8, "z": 1.2}, "right": {"x": 1.8, "y": 3.5, "z": 1.2}}
    for point, at in zip(cast(list[Doc], cast(Doc, document["receiver_set"])["points"]), ((3.3, 3.1, 1.2), (3.4, 3.1, 1.2)), strict=True):
        point["position_m"] = at
    _write(data, document)
    plan = PlanWalls(6.0, 4.0, SideWall(1.8, 1.7), SideWall(0.0, 0.0), (CornerCut(1.6, 1.6), *(CornerCut(0.0, 0.0),) * 3))
    assert plan.shortfalls(plan_limits()) == ()
    edges = {edge.wall: edge for edge in plan.edges(plan_limits())}
    names = {"front": "x0", "front_left": "front_left", "left": "y0", "right": "yL", "back": "xL"}
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, name)
        page.locator("#view-plan-xy").click()
        expect(page.locator("#plan-xy polygon.plan-outline")).to_have_count(1, timeout=SHORT)
        _show_3d(page)
        page.evaluate("() => { window.faces = []; addEventListener('room3d-face', (event) => window.faces.push(event.detail)); }")
        canvas = page.locator("#room-3d")
        got: dict[str, str] = {}

        def click(wall: str, yaw: float) -> None:
            box = canvas.bounding_box()
            assert box is not None
            edge = edges[wall]
            page.mouse.click(*_screen(box, (6.0, 4.0, 3.0), ((edge.start[0] + edge.end[0]) / 2, (edge.start[1] + edge.end[1]) / 2, 1.5), yaw))
            page.wait_for_function("(n) => window.faces.length === n", arg=len(got) + 1)
            got[wall] = page.evaluate("window.faces.at(-1)")
            expect(page.locator(f'#initial-materials .initial-row[data-group="{names[wall]}"]')).to_have_attribute("data-picked", "true")
            expect(page.locator("#initial-materials .initial-row[data-picked]")).to_have_count(1)
        for wall in ("front", "front_left", "left"):
            click(wall, -2.35)
        box = canvas.bounding_box()
        assert box is not None
        page.mouse.move(box["x"] + 100, box["y"] + 100)
        page.mouse.down()
        page.mouse.move(box["x"] + 414, box["y"] + 100, steps=10)  # 往右拖 314 像素＝轉 3.14（room3d.js 每像素 0.01）
        page.mouse.up()
        for wall in ("right", "back"):
            click(wall, -2.35 + 3.14)
        assert got == names, got
        _assert_quiet(watched)


# room3d.js 裡認牆名那一段（RING 到 drawRoom3d 之前），單獨載進一頁直接叫 ringWalls。
RING_WALLS = Path(__file__).resolve().parents[2] / "src" / "aosr" / "gui" / "static" / "room3d.js"


def test_ring_walls_match_the_engine_for_every_front_wall_and_input(browser: Browser) -> None:
    """四個前牆方向 × 三種輸入（伺服器牆段＋平面、只有平面、只有外框與前牆）× 無內推 1.6 m／斜側牆 0.5 m 各 16 種切角、
    加審查 r2 的深內推（1.8／1.7 m＋前左 1.6 m）：每一段的名字逐段等於引擎 PlanWalls.edges 配 PlanFrame.box_wall，沒有重名。"""
    source = RING_WALLS.read_text(encoding="utf-8")
    block = source[source.index("const RING"):source.index("function drawRoom3d()")]
    page = browser.new_page()
    try:
        page.evaluate("() => {" + block + "window.ringWalls = ringWalls; }")
        wrong = []
        checked = 0
        for front in ("x0", "xL", "y0", "yL"):
            room = Room(6.0, 4.0, 3.0) if front[0] == "x" else Room(4.0, 6.0, 3.0)
            frame = PlanFrame(front, room)
            for label, side, legs, masks in (("basic", SideWall(0.0, 0.0), 1.6, range(16)), ("slant", SideWall(0.4, 0.0), 0.5, range(16)),
                                             ("deep", SideWall(1.8, 1.7), 1.6, (1,))):
                for mask in masks:
                    cuts = tuple(CornerCut(legs, legs) if mask & (1 << i) else CornerCut(0.0, 0.0) for i in range(4))
                    plan = PlanWalls(6.0, 4.0, side, SideWall(0.0, 0.0), cast(tuple[CornerCut, CornerCut, CornerCut, CornerCut], cuts))
                    assert plan.shortfalls(plan_limits()) == ()
                    edges = plan.edges(plan_limits())
                    ring = [list(frame.to_room(edge.start)) for edge in edges]
                    want = [edge.wall if edge.wall in CUT_CORNERS else frame.box_wall(edge.wall) for edge in edges]
                    segments = {frame.box_wall(edge.wall): [list(frame.to_room(edge.start)), list(frame.to_room(edge.end))]
                                for edge in edges if edge.wall not in CUT_CORNERS}
                    facts = {corner: {"along_end_m": cut.along_end_m, "along_side_m": cut.along_side_m} for corner, cut in zip(CUT_CORNERS, cuts, strict=True)}
                    for mode, given, meta in (("server", segments, facts), ("plan", None, facts), ("outline", None, {})):
                        got = page.evaluate("(args) => window.ringWalls(...args)", [ring, given, front, meta, room.Lx, room.Ly])
                        checked += 1
                        if got != want or len(set(got)) != len(got):
                            wrong.append((front, label, mask, mode, want, got))
        assert checked == 4 * 33 * 3
        assert wrong == [], wrong[:6]
    finally:
        page.close()


def _click_room(page: Page, trial: int) -> None:
    page.locator(f"{LIST} tr[data-trial='{trial}'] .pick").click()


def test_footer_follows_the_picked_room_while_its_curves_are_still_coming(folder: Path, tmp_path: Path, browser: Browser) -> None:
    """點第 2 間、曲線還扣著：頁底當下就寫第 2 間，按下送的也是第 2 間（審查 r1 第 1 條：之前要等曲線回來才換，按下去送的卻是新選的）。"""
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    held: list[Route] = []
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        _hold(page, held, {"hold": True})
        _click_room(page, seats[1]["trial_number"])
        waiting = _nth(page, held, 1)
        expect(page.locator(f"{DETAIL} .detail-title")).to_have_text("決賽第 2 間")
        expect(page.locator("#room-search-viewing")).to_have_text("檢視中・決賽第 2 間")
        expect(page.locator("#to-step-02")).to_have_text("用第 2 間到 02")
        expect(page.locator("#to-step-02")).not_to_have_attribute("aria-disabled", "true")
        page.route("**/adopt", lambda route: route.fulfill(status=409, json={"error": "考卷攔下，不存檔"}))
        with page.expect_request("**/adopt") as asked:
            page.locator("#to-step-02").click()
        assert asked.value.url.endswith(f"/rooms/{seats[1]['trial_number']}/adopt"), asked.value.url
        waiting.continue_()
        expect(page.locator(f"{CHART} polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
        assert watched.page_errors == []


def test_a_late_failure_of_an_older_request_never_covers_a_newer_success(folder: Path, tmp_path: Path, browser: Browser) -> None:
    """2 → 1 → 2：第 2 間的第二次請求先成功、第一次晚回 500，已畫好的曲線與角標不被蓋成讀取失敗（審查 r1 第 3 條）。"""
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    held: list[Route] = []
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        _hold(page, held, {"hold": True})
        second, first = seats[1]["trial_number"], seats[0]["trial_number"]
        _click_room(page, second)
        older = _nth(page, held, 1)
        _click_room(page, first)
        expect(page.locator(f"{CHART} polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
        _click_room(page, second)
        _nth(page, held, 2).continue_()
        say, note = page.locator(f"{CHART} .head .only"), page.locator("#room-search-note")
        expect(page.locator(f"{CHART} polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
        with page.expect_response(lambda reply: reply.status == 500):
            older.fulfill(status=500, json={"error": "舊的那一次"})
        page.wait_for_timeout(300)  # 晚到的那一筆有時間落地；要看的是它「沒有」改畫面
        assert page.locator(f"{CHART} polyline[data-line=shell]").count() == 1
        assert say.inner_text() != "讀取失敗"
        assert "舊的那一次" not in note.inner_text()
        _click_room(page, first)
        expect(page.locator(f"{LIST} tr[data-trial='{first}']")).to_have_attribute("aria-selected", "true")
        _click_room(page, second)
        expect(page.locator(f"{LIST} tr[data-trial='{second}']")).to_have_attribute("aria-selected", "true")
        expect(page.locator(f"{CHART} polyline[data-line=shell]")).to_have_count(1)
        expect(say).not_to_have_text("讀取失敗")
        assert len(held) == 2, "第 2 間已經讀到，再點回來不再讀"
        assert watched.page_errors == []


def test_a_curve_error_note_goes_away_on_a_good_retry_or_another_room_but_other_notes_stay(
        folder: Path, tmp_path: Path, browser: Browser) -> None:
    """第 2 間第一次 500 寫在下方提示；換回第 1 間、重讀成功都要收掉那一句，別的提示不誤收（審查 r1 第 4 條）。"""
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    held: list[Route] = []
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        _hold(page, held, {"hold": True})
        first, second = seats[0]["trial_number"], seats[1]["trial_number"]
        note = page.locator("#room-search-note")
        _click_room(page, second)
        _nth(page, held, 1).fulfill(status=500, json={"error": "第一次讀不到"})
        expect(note).to_contain_text("第一次讀不到")
        _click_room(page, first)  # 換到別間：那一句收掉
        expect(page.locator(f"{LIST} tr[data-trial='{first}']")).to_have_attribute("aria-selected", "true")
        expect(note).not_to_contain_text("第一次讀不到")
        _click_room(page, second)
        _nth(page, held, 2).fulfill(status=500, json={"error": "第二次讀不到"})
        expect(note).to_contain_text("第二次讀不到")
        _click_room(page, second)  # 同一間重讀、這次讀到：那一句收掉
        _nth(page, held, 3).continue_()
        expect(page.locator(f"{CHART} polyline[data-line=shell]")).to_have_count(1, timeout=SHORT)
        expect(note).not_to_contain_text("讀不到")
        # 別處寫的提示（不是曲線讀不到那一句）換房時照樣留著。
        page.evaluate("document.getElementById('room-search-note').textContent = '別處寫的提示'")
        _click_room(page, first)
        expect(page.locator(f"{LIST} tr[data-trial='{first}']")).to_have_attribute("aria-selected", "true")
        expect(note).to_have_text("別處寫的提示")
        assert watched.page_errors == []


def test_the_corner_note_says_which_lines_are_really_drawn(folder: Path, tmp_path: Path, browser: Browser) -> None:
    """兩條都沒有（together、real_together 都是 null）不寫「只畫 0.1 空殼」；只有真實原牆不寫雙線（審查 r1 第 5 條）。"""
    data = tmp_path / "data"
    install_job(folder, data)
    seats = _seats(folder)
    real_only = next(seat for seat in seats[1:] if _real_state(seat) == "scored")
    neither = next(seat for seat in seats[1:] if seat is not real_only)
    drop: dict[str, tuple[str, ...]] = {"keys": ()}
    replies: list[dict[str, object]] = []

    def answer(route: Route) -> None:
        reply = route.fetch()
        body = cast(dict[str, object], reply.json())
        replies.append(body)
        route.fulfill(response=reply, json={**body, **dict.fromkeys(drop["keys"])})
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = _shown_list(watched)
        page.route(ROOMS_REPLY, answer)
        chart, say = page.locator(CHART), page.locator(f"{CHART} .head .only")
        drop["keys"] = ("together", "real_together")
        _click_room(page, neither["trial_number"])
        expect(chart).to_contain_text("這一間的頻響讀不到", timeout=SHORT)
        expect(chart.locator("polyline")).to_have_count(0)
        expect(say).to_have_text("沒有可畫的曲線")
        expect(chart.locator(".chart > svg")).not_to_have_attribute("aria-label", re.compile("空殼"))
        drop["keys"] = ("together",)
        _click_room(page, real_only["trial_number"])
        expect(chart.locator("polyline[data-line=real]")).to_have_count(1, timeout=SHORT)
        assert replies[-1].get("real_together"), "這一間要有真實原牆那條線，這一題才考得到"
        expect(chart.locator("polyline[data-line=shell]")).to_have_count(0)
        expect(say).to_have_text("0.1 空殼那條讀不到，只畫真實原牆")
        expect(chart.locator(".chart-meta")).to_contain_text("牆況 只有真實原牆")
        expect(chart.locator(".chart > svg")).to_have_attribute("aria-label", "主位低頻頻響：只有真實原牆")
        assert watched.page_errors == []
