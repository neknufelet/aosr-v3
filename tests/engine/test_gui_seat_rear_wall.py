"""網頁上「座位離後牆至少」那一格（#1414，Florian 2026-11-30 選 A：預設 1.0 m、可改；12-15：要在座位範圍裡設）。

01 搜房型（「用途」那一頁，三種模式都看得到）與 02 喇叭和座位（座位的搜尋範圍底下）同一個數字：改了記得住、
平面圖的座位範圍跟著變、房間太短當場講。方案全是考卷自編的，搜尋命令列不真跑。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.params_view import advanced_default
from aosr.gui.room_search import RoomSearchRefused, room_search_settings
from tests.engine import _furniture_cases as cases
from tests.engine._input_page_steps import show_view
from tests.engine._input_step import show_setup_tab
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve as _serve_input, browser as browser
from tests.engine.test_gui_custom_mode_browser import _drag, _search, _sent
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_room_search import DAY, RANGE, _mode, ready_project
from tests.engine.test_gui_search_jobs import NAME, Record, _body
from tests.engine.test_gui_search_plan_cut_corner_browser import _cut_corner
from tests.engine.test_gui_search_start_ia02_browser import _data, _no_mode, _settings
from tests.engine.test_gui_search_start_posture_previous_browser import _load_scheme, _previous
from tests.engine.test_search_room_plan import plan_document

KEY = "seat_rear_wall_min_m"
DEFAULT = 1.0  # Florian 2026-11-30 選 A


def _minimum(body: dict[str, object]) -> object:
    layout = room_search_settings(_mode("working"), {"room_range": RANGE} | body, today=DAY)["layout"]
    assert isinstance(layout, dict)
    return layout.get(KEY, "沒有這一格")


def test_the_default_lives_in_the_one_parameter_list_and_room_search_uses_it() -> None:
    assert advanced_default("seat_range.rear_wall_min_m") == DEFAULT
    assert _minimum({}) == DEFAULT  # 沒送＝照清單
    assert _minimum({"seat_rear_min_m": 1.6}) == 1.6
    for unlimited in (None, 0):
        assert _minimum({"seat_rear_min_m": unlimited}) == "沒有這一格"


@pytest.mark.parametrize("bad", [-0.1, "1", True, float("nan"), [1.0]])
def test_room_search_refuses_a_number_it_cannot_use(bad: object) -> None:
    with pytest.raises(RoomSearchRefused, match="座位離後牆至少"):
        _minimum({"seat_rear_min_m": bad})


def test_room_search_refuses_a_room_too_short_for_the_three_distances() -> None:
    """工作模式離前牆 0.1、離喇叭 0.9：房型最長 6.5 m 時後面最多剩 5.5 m。方案前牆不在 x 那兩面就換另一邊。"""
    project = _mode("working")
    ranges = {"Lx": {"low": 5.0, "high": 6.5}, "Ly": {"low": 5.0, "high": 6.5}}
    room_search_settings(project, {"room_range": ranges, "seat_rear_min_m": 5.5}, today=DAY)
    with pytest.raises(RoomSearchRefused, match="座位放不下.*加起來要 6.6 公尺.*最長只有 6.5 公尺"):
        room_search_settings(project, {"room_range": ranges, "seat_rear_min_m": 5.6}, today=DAY)
    assert ready_project().scene.plan is None


# ---- 01 搜房型 ----


def test_room_page_shows_the_default_in_every_mode_keeps_a_change_and_sends_it(tmp_path: Path, browser: Browser) -> None:
    """房間 7 × 6、前牆 x 起點牆：三種模式都看得到 1；改 2 之後平面圖那條線離後牆 2 m、重新整理還在、搜房型送 2。"""
    _write(tmp_path, _room(ROOM))
    with _serve_input(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        show_setup_tab(page, "mode")
        rear = page.get_by_label("座位離後牆至少（公尺）")
        for mode in ("working", "listening", "custom"):
            page.locator(f"#shortcut-{mode}").click()
            page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
            expect(rear).to_be_visible()
            expect(rear).to_have_value("1")
        assert _limit_01(page) == pytest.approx(6.0, abs=0.01)
        page.locator("#custom-front_distance_m-low").fill("0.5")
        page.locator("#custom-front_distance_m-high").fill("2")
        page.locator("#custom-listening_distance_m-high").fill("3.5")
        page.locator("#custom-listening_distance_m-high").press("Tab")
        assert _seat_end_01(page) == pytest.approx(5.5, abs=0.01)
        rear.fill("2")
        rear.press("Tab")
        expect(page.locator("#seat-rear-state")).to_have_text("")
        assert _limit_01(page) == pytest.approx(5.0, abs=0.01)
        assert _seat_end_01(page) == pytest.approx(5.0, abs=0.01)  # 座位那一段收到界線
        # 最遠那個白方塊也在界線上；往後牆拖 1 m 停在界線（7 − 2 − 離前牆最遠 2 ＝ 3），不拖進界線後面。
        _drag(page, page.locator('.custom-handle[data-range="listening_distance_m"][data-end="high"]'), 1.0)
        expect(page.locator("#custom-listening_distance_m-high")).to_have_value("3")
        page.reload()
        _opened(page, ROOM)
        show_setup_tab(page, "mode")
        expect(rear).to_have_value("2")
        sent = _sent(page)
        _search(page)
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert sent[-1]["seat_rear_min_m"] == 2
        assert watched.page_errors == []


def _limit_01(page: Page) -> float:
    """平面圖上「離後牆至少」那條界線離前牆幾公尺（照圖自己的換算讀回來，前牆是 x 起點牆）。"""
    return cast(float, page.locator("#plan-xy .seat-rear-limit").evaluate(
        "line => window.planMap.toRoom(line.ownerSVGElement, [Number(line.getAttribute('x1')), Number(line.getAttribute('y1'))])[0]"))


def _seat_end_01(page: Page) -> float:
    return cast(float, page.locator("#plan-xy .custom-ranges line").evaluate(
        "line => window.planMap.toRoom(line.ownerSVGElement, [Number(line.getAttribute('x2')), Number(line.getAttribute('y2'))])[0]"))


def test_room_page_says_at_once_when_the_room_is_too_short_and_holds_the_search(tmp_path: Path, browser: Browser) -> None:
    """工作模式離前牆 0.1、離喇叭 0.9，房型長 7～8.5 m：後面 7.5 只剩最長那間剛好、7.6 全放不下；空白＝不限，送 null。"""
    _write(tmp_path, _room(ROOM))
    with _serve_input(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "mode")
        page.locator("#shortcut-working").click()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        show_setup_tab(page, "room")
        page.locator("#room-max-Lx").fill("8.5")
        page.locator("#room-max-Lx").blur()
        show_setup_tab(page, "mode")
        rear, state = page.locator("#seat-rear"), page.locator("#seat-rear-state")
        rear.fill("7.5")
        expect(state).to_have_text("短於 8.5 m 的房間放不下，會跳過")
        rear.fill("7.6")  # 打字當下就講，不用先離開那一格
        expect(state).to_have_text("房間太短，座位放不下：離前牆 0.1、離喇叭 0.9、離後牆 7.6，加起來要 8.6 m，前後最長只有 8.5 m")
        expect(rear).to_have_attribute("aria-invalid", "true")
        sent = _sent(page)
        _search(page)
        expect(page.locator("#setup-tab-mode")).to_have_attribute("aria-pressed", "true")
        expect(rear).to_be_focused()
        assert sent == []
        rear.fill("-1")
        expect(state).to_have_text("座位離後牆至少：不能小於 0")
        rear.fill("")
        expect(state).to_have_text("")
        expect(page.locator("#plan-xy .seat-rear-limit")).to_have_count(0)
        _search(page)
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert sent and sent[-1]["seat_rear_min_m"] is None
        assert watched.page_errors == []


def _ranged(page: Page, low: str, high: str, key: str = "Lx") -> None:
    """房型把長度開成範圍，再回「用途」那一頁（那一格在這裡）。"""
    show_setup_tab(page, "room")
    for kind, value in (("min", low), ("max", high)):
        page.locator(f"#room-{kind}-{key}").fill(value)
    page.locator(f"#room-max-{key}").blur()
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
    show_setup_tab(page, "mode")


def _depths_01(page: Page, selector: str, axis: int = 0) -> list[float]:
    """平面圖上那幾條線在房間座標的位置（兩端一樣才算一條橫線），由小到大；前牆是 x 起點牆時就是離前牆幾公尺。"""
    found = cast(list[list[float]], page.locator(f"#plan-xy {selector}").evaluate_all(
        "(lines, axis) => lines.map(line => [1, 2].map(end => window.planMap.toRoom(line.ownerSVGElement,"
        " [Number(line.getAttribute('x' + end)), Number(line.getAttribute('y' + end))])[axis]))", axis))
    for start, end in found:
        assert start == pytest.approx(end, abs=1e-6)
    return sorted(start for start, _ in found)


def _inside_frame(page: Page) -> bool:
    """那一層的線與字都在圖框裡：最長那間比表單這一間長時，畫布要跟著撐到那面牆。"""
    return cast(bool, page.locator("#plan-xy .seat-rear").evaluate("""group => {
      const [x, y, w, h] = group.ownerSVGElement.getAttribute('viewBox').split(' ').map(Number), box = group.getBBox();
      return box.x >= x && box.y >= y && box.x + box.width <= x + w && box.y + box.height <= y + h;
    }"""))


def test_room_page_with_a_length_range_measures_from_both_rear_walls(tmp_path: Path, browser: Browser) -> None:
    """Florian 2026-12-16：第一階段後牆會動。表單這一間長 5、範圍 4.9～6：兩面後牆在 4.9 與 6，各往前 1 m 是 3.9 與 5；
    改 2 就是 2.9 與 4。兩格一樣（長度固定）就回到一條，從這一間的後牆 5 量。"""
    document = _room(ROOM)
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 5.0, "Ly": 4.5, "Lz": 3.0}
    _write(tmp_path, document)
    with _serve_input(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        show_setup_tab(page, "mode")
        rear, note, state = page.locator("#seat-rear"), page.locator("#seat-rear-note"), page.locator("#seat-rear-state")
        expect(note).to_have_text("")
        assert _depths_01(page, ".seat-rear-limit") == pytest.approx([4.0], abs=0.01)
        _ranged(page, "4.9", "6")
        expect(note).to_have_text("每間房從它自己的後牆量")
        expect(state).to_have_text("")
        assert _depths_01(page, ".seat-rear-wall") == pytest.approx([4.9, 6.0], abs=0.01)
        assert _depths_01(page, ".seat-rear-limit") == pytest.approx([3.9, 5.0], abs=0.01)
        words = page.locator("#plan-xy .seat-rear text").all_text_contents()
        assert sorted(words) == sorted(["最短 4.9 m", "最長 6 m", "離後牆 1 m", "離後牆 1 m"])
        assert _inside_frame(page)
        rear.fill("2")
        assert _depths_01(page, ".seat-rear-wall") == pytest.approx([4.9, 6.0], abs=0.01)
        assert _depths_01(page, ".seat-rear-limit") == pytest.approx([2.9, 4.0], abs=0.01)
        _ranged(page, "5", "5")
        expect(note).to_have_text("")
        expect(page.locator("#plan-xy .seat-rear-wall")).to_have_count(0)
        assert _depths_01(page, ".seat-rear-limit") == pytest.approx([3.0], abs=0.01)
        assert watched.page_errors == []


@pytest.mark.parametrize("facing,wall,key,cut", [
    ("north", "yL", "Ly", False),
    ("east", "xL", "Lx", True),
])
def test_both_rear_walls_follow_the_front_wall_and_survive_cut_corners(
    tmp_path: Path, browser: Browser, facing: str, wall: str, key: str, cut: bool,
) -> None:
    """前牆在座標大的那一邊：深度要從那面牆往回量（房間 7 × 6，開到比現在各短、長 1 m）。有切角時最長那面照畫、
    不接側牆（切角接在哪裡每一間不同，圖上只示意）。"""
    document = cases.document(facing=facing)
    now = {"Lx": 7.0, "Ly": 6.0}[key]
    scene = cast(dict[str, object], document["scene"])
    document["scheme_id"], scene["room_m"] = ROOM, {"Lx": 7.0, "Ly": 6.0, "Lz": 3.2}
    if cut:
        scene["plan"] = plan_document(back={"along_end_m": 1.2, "along_side_m": 1.2}, front_wall=wall)
    _write(tmp_path, document)
    with _serve_input(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        _ranged(page, f"{now - 1:g}", f"{now + 1:g}", key)
        axis = 0 if key == "Lx" else 1
        # 從前牆量：深度 d 在房間座標是 now − d，最長那面在外框外 1 m。
        assert [now - at for at in _depths_01(page, ".seat-rear-wall", axis)] == pytest.approx([now + 1, now - 1], abs=0.01)
        assert [now - at for at in _depths_01(page, ".seat-rear-limit", axis)] == pytest.approx([now, now - 2], abs=0.01)
        expect(page.locator("#plan-xy .seat-rear-side")).to_have_count(0 if cut else 2)
        assert _inside_frame(page)
        assert watched.page_errors == []


def test_room_page_says_which_rooms_are_skipped_and_still_starts(tmp_path: Path, browser: Browser) -> None:
    """工作模式離前牆 0.1、離喇叭 0.9，長度 4.9～6：離後牆 3.9 剛好每間都放得下；4.5 要 5.5 m，短於 5.5 的放不下、照樣開始；
    5.1 要 6.1 m，連最長都放不下才擋。"""
    _write(tmp_path, _room(ROOM))
    with _serve_input(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "mode")
        page.locator("#shortcut-working").click()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        _ranged(page, "4.9", "6")
        rear, state = page.locator("#seat-rear"), page.locator("#seat-rear-state")
        rear.fill("3.9")
        expect(state).to_have_text("")
        sent = _sent(page)
        rear.fill("5.1")
        expect(state).to_have_text("房間太短，座位放不下：離前牆 0.1、離喇叭 0.9、離後牆 5.1，加起來要 6.1 m，前後最長只有 6 m")
        expect(rear).to_have_attribute("aria-invalid", "true")
        page.locator("#room-search").click()
        expect(rear).to_be_focused()
        assert sent == []
        rear.fill("4.5")
        expect(state).to_have_text("短於 5.5 m 的房間放不下，會跳過")
        assert rear.get_attribute("aria-invalid") is None
        page.locator("#room-search").click()
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert sent[-1]["seat_rear_min_m"] == 4.5
        assert watched.page_errors == []


# ---- 02 喇叭和座位（房間 6 × 4 × 3、前牆 x 起點牆、喇叭離前牆 1 m、主位離喇叭 2.2 m） ----


def _limit_02(page: Page) -> float:
    return cast(float, page.locator("#ss-plan .seat-rear-limit").evaluate(
        "line => window.planMap.toRoom(line.ownerSVGElement, [Number(line.getAttribute('x1')), Number(line.getAttribute('y1'))])[0]"))


def _seat_range_02(page: Page) -> tuple[float, float]:
    """平面圖上座位範圍那一框最前與最後離前牆幾公尺。"""
    page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    depths = cast(list[float], page.locator("#ss-plan .seat-range").evaluate(
        "shape => shape.getAttribute('points').split(' ').map(pair => window.planMap.toRoom(shape.ownerSVGElement, pair.split(',').map(Number))[0])"))
    return min(depths), max(depths)


def test_seat_page_shows_the_default_draws_it_keeps_a_change_and_starts_with_it(browser: Browser, tmp_path: Path) -> None:
    data_dir = _no_mode(_data(tmp_path))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        rear = page.get_by_label("座位離後牆至少（公尺）")
        expect(rear).to_be_visible()  # 在座位的搜尋範圍底下，不用打開「進階」
        expect(rear).to_have_value("1")
        expect(page.locator("#ss-plan .seat-rear-limit")).to_have_count(1)
        assert _limit_02(page) == pytest.approx(5.0, abs=0.01)
        assert list(_seat_range_02(page)) == pytest.approx([2.7, 3.7], abs=0.01)
        rear.fill("2.6")
        assert list(_seat_range_02(page)) == pytest.approx([2.7, 3.4], abs=0.01)  # 收到界線 6 − 2.6
        assert _limit_02(page) == pytest.approx(3.4, abs=0.01)
        page.reload()
        expect(rear).to_have_value("2.6")
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert cast(Record, _settings(data_dir)["layout"])[KEY] == 2.6
        _clean(page, watched.page_errors + watched.console_errors)


def test_seat_page_blank_means_no_limit(browser: Browser, tmp_path: Path) -> None:
    data_dir = _no_mode(_data(tmp_path))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.locator("#seat-rear").fill("")
        expect(page.locator("#ss-plan .seat-rear-limit")).to_have_count(0)
        page.reload()
        expect(page.locator("#budget")).to_be_enabled()
        expect(page.locator("#seat-rear")).to_have_value("")  # 記得的是「不限」，不是沒設過
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert KEY not in cast(Record, _settings(data_dir)["layout"])
        _clean(page, watched.page_errors + watched.console_errors)


def test_seat_page_says_at_once_when_the_room_is_too_short(browser: Browser, tmp_path: Path) -> None:
    """範圍最近那一端：離前牆 0.5、離喇叭 1.7，房間 6 m，後面最多剩 3.8 m。"""
    with _serve(_no_mode(_data(tmp_path)), FakeLauncher()) as url, _open(
            browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        rear, words = page.locator("#seat-rear"), page.locator("#range-message")
        rear.fill("3.8")
        expect(words).to_have_text("")
        expect(page.locator("#start")).to_be_enabled()
        rear.fill("3.9")
        expect(words).to_have_text("房間太短，座位放不下：離前牆 0.5、離喇叭 1.7、離後牆 3.9，加起來要 6.1 m，前後只有 6 m")
        expect(rear).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#start")).to_be_disabled()
        rear.fill("-1")
        expect(words).to_have_text("座位離後牆至少：不能小於 0")
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_locked_seat_too_close_is_told_and_not_moved(browser: Browser, tmp_path: Path) -> None:
    """主位在 x=3.2、離後牆 2.8 m：要求 3 m 就講差 0.2 m、擋開跑；方案裡的座位一個字都不動。"""
    data_dir = _no_mode(_data(tmp_path))
    path = data_dir / "schemes" / f"{NAME}.json"
    before = path.read_text(encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#seat-locked").check()
        rear = on_tab(page, "#seat-rear")
        expect(rear).to_be_visible()  # 座位不能搬也看得到這一格
        rear.fill("3")
        expect(page.locator("#range-message")).to_have_text(
            "座位鎖定，現在離後牆 2.8 公尺，少於要求的 3 公尺（差 0.2 公尺）；座位不會自動搬")
        expect(page.locator("#start")).to_be_disabled()
        rear.fill("2.8")
        expect(page.locator("#range-message")).to_have_text("")
        expect(page.locator("#start")).to_be_enabled()
        assert path.read_text(encoding="utf-8") == before
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_cut_corner_room_measures_to_the_wall_really_behind(browser: Browser, tmp_path: Path) -> None:
    """後左角沿兩邊各切 2 m（斜牆 y = x − 4）：中軸往左偏 1 m（y=1）時後面那面牆在 x=5，界線畫在 x=4。"""
    with _serve(_cut_corner(_no_mode(_data(tmp_path))), FakeLauncher()) as url, _open(
            browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#axis-offset").fill("-1")
        page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
        assert _limit_02(page) == pytest.approx(4.0, abs=0.01)
        on_tab(page, "#seat-rear").fill("3")
        expect(page.locator("#range-message")).to_contain_text("前後只有 5 m")
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_old_search_without_the_number_is_told_not_silently_filled(browser: Browser, tmp_path: Path) -> None:
    """同一份方案上一場（這一格還沒有的時候搜的）：開頁自動帶入時填預設 1 並講一句；人自己點那一場就照它＝不限，也講一句。"""
    settings = _body()
    assert KEY not in cast(Record, settings["layout"])
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page

        def answer(route: Route) -> None:
            route.fulfill(json=_previous(settings, stage_one=False))

        page.route("**/api/search-jobs/previous", answer)
        _load_scheme(page)
        said = page.locator("#previous-message")
        expect(said).to_contain_text("座位離後牆至少：那一場沒設，照預設 1 m")
        expect(page.locator("#seat-rear")).to_have_value("1")
        page.locator("#previous-menu").evaluate("details => { details.open = true; }")
        on_tab(page, "#previous-list button").first.dispatch_event("click")
        expect(said).to_contain_text("座位離後牆至少：那一場沒設，照那一場不限")
        expect(page.locator("#seat-rear")).to_have_value("")
        _clean(page, watched.page_errors + watched.console_errors)


def test_both_pages_share_the_number_of_the_same_scheme(browser: Browser, tmp_path: Path) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve_input(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "mode")
        page.locator("#seat-rear").fill("1.4")
        page.goto(f"{base}/search-start?scheme={ROOM}")
        expect(page.locator("#seat-rear")).to_have_value("1.4")
        page.locator("#seat-rear").fill("1.2")
        page.goto(base)
        _opened(page, ROOM)
        show_setup_tab(page, "mode")
        expect(page.locator("#seat-rear")).to_have_value("1.2")
        assert json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))["scheme_id"] == ROOM
        _assert_quiet(watched)
