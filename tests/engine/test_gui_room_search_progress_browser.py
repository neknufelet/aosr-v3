"""01 搜房型的頁底進度條、圖上那一間與頂列尺寸（老闆 12-04：進度條、房間跟著目前第一名換、右上角那一行不對）。

搜尋端點換成假的回覆（只考頁面這一段），方案是考卷自編的長 7、寬 6、高 3.2 公尺房間（``_room``），不是哪一間真的房間；
「目前第一名」那一間長 7.4 公尺，也是考卷編的。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Locator, expect

from tests.engine._input_page_steps import put_room_directly
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_room_search_late_browser import _job, _row
from tests.engine.test_gui_search_jobs import Record
from tests.engine.test_gui_search_results_late_browser import _answer


def _searching(*, finished: int, remaining_s: int | None, elapsed_s: int) -> Record:
    best = _row(9, 7.4)["placed"]
    return {"rooms": [], "asked": finished + 2, "budget": 150, "finished": finished, "remaining_s": remaining_s,
            "elapsed_s": elapsed_s, "best": best, "best_trial": 9, "refine": None}


def _finished(*rows: Record) -> Record:
    return {"rooms": list(rows), "asked": 150, "budget": 150, "finished": 150, "remaining_s": 0, "elapsed_s": 0, "refine": None}


def _pressed(buttons: Locator) -> list[str | None]:
    return [buttons.nth(index).get_attribute("aria-pressed") for index in range(buttons.count())]


def test_searching_shows_a_bar_time_left_and_draws_the_current_best_room(browser: Browser, tmp_path: Path) -> None:
    """搜尋中：進度條照算完的題數（派出去還在算的不算）、跑了多久與約剩多久照伺服器給的秒數寫成白話；
    平面圖換成目前第一名那一間（伺服器照那一間排的圖），圖上方與頂列都寫那一間的尺寸。最後細算時改寫細算到第幾間。"""
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1", state="searching", stop=True)]},
                                  "/api/search-jobs/j1/rooms": _searching(finished=10, remaining_s=140 * 180, elapsed_s=1860)}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440, fake_clock=True) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        line = page.locator("#room-search-eta")
        expect(line).to_have_text("已算 10／150 題 · 跑了 31 分 · 約剩 7 小時")
        expect(page.locator("#room-search-progress")).to_be_visible()
        part = page.evaluate("Number(document.getElementById('room-search-progress').style.getPropertyValue('--p'))")
        assert abs(part - 10 / 150) < 1e-9
        expect(page.locator("#room-search-shown")).to_have_text("搜尋中，圖上是目前第一名：7.4 × 6 × 3.2 m")
        expect(page.locator("#top-room-size")).to_have_text("目前第一名 7.4 × 6 × 3.2 m")
        # 平面、側面換成那一間：伺服器照那一間排的圖（房間 7.4 長），不是表單那一間（7 長）。
        page.wait_for_function("window.searchShownPlan?.()?.room?.Lx === 7.4")
        width = page.evaluate("JSON.parse(document.getElementById('plan-xy').dataset.map).scale")
        assert width > 0
        # 最後細算：寫細算到第幾間，條照細算的份數走。
        replies["/api/search-jobs"] = {"jobs": [_job("j1", state="finishing", stop=True)]}
        replies["/api/search-jobs/j1/rooms"] = _searching(finished=150, remaining_s=0, elapsed_s=7 * 3600 + 5 * 60) | {
            "refine": {"done": 2, "total": 7}}
        page.clock.run_for(5100)
        expect(line).to_have_text("細算 2／7 間 · 跑了 7 小時 5 分")
        # 搜完：清單點哪一間，3D、平面、側面與頂列都換成那一間（老闆 12-05：切換前 5 間平面、側面不動就看不出差別）。
        replies["/api/search-jobs"] = {"jobs": [_job("j1")]}
        replies["/api/search-jobs/j1/rooms"] = {"rooms": [_row(9, 7.4, curves=2), _row(4, 6.6, curves=2)], "asked": 150,
                                                "budget": 150, "finished": 150, "remaining_s": 0, "elapsed_s": 0, "refine": None}
        page.clock.run_for(5100)
        expect(page.locator("#room-search-shown")).to_have_text("圖上是搜出來的第 1 間：7.4 × 6 × 3.2 m")
        expect(page.locator("#top-room-size")).to_have_text("搜出來的第 1 間 7.4 × 6 × 3.2 m")
        page.wait_for_function("window.searchShownPlan?.()?.room?.Lx === 7.4")
        page.locator("#room-search-list button").nth(1).click()
        expect(page.locator("#room-search-shown")).to_have_text("圖上是搜出來的第 2 間：6.6 × 6 × 3.2 m")
        expect(page.locator("#top-room-size")).to_have_text("搜出來的第 2 間 6.6 × 6 × 3.2 m")
        page.wait_for_function("window.searchShownPlan?.()?.room?.Lx === 6.6")
        assert page.evaluate("JSON.parse(document.getElementById('plan-xy').dataset.map).scale") > 0
        assert watched.page_errors == []


def test_no_time_left_before_the_first_trial_comes_back(browser: Browser, tmp_path: Path) -> None:
    """還沒算完任何一題（伺服器估不出來、給 null）：不寫約剩多久，不拿固定的每題幾分鐘頂。"""
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1", state="searching", stop=True)]},
                                  "/api/search-jobs/j1/rooms": _searching(finished=0, remaining_s=None, elapsed_s=40)}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        expect(page.locator("#room-search-eta")).to_have_text("已算 0／150 題 · 跑了 不到 1 分")
        assert watched.page_errors == []


def test_after_the_search_the_drawings_follow_the_clicked_room_until_the_room_is_edited(browser: Browser, tmp_path: Path) -> None:
    """搜完：點哪一間平面就照那一間重排；讀不回的那一間不留上一間的圖；自己改了房間尺寸，圖與頂列回到表單那一間
    （審查 #1680：不然搜完之後 01 怎麼改，平面、側面都卡在搜出來的那一間）。"""
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    broken: Record = {"trial": 3, "problem": "壞了"}
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]},
                                  "/api/search-jobs/j1/rooms": _finished(_row(9, 7.4, curves=2), _row(4, 6.6, curves=2), broken)}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        shown, top, buttons = page.locator("#room-search-shown"), page.locator("#top-room-size"), page.locator("#room-search-list button")
        page.wait_for_function("window.searchShownPlan?.()?.room?.Lx === 7.4")
        first = page.evaluate("document.getElementById('plan-xy').dataset.map")
        buttons.nth(1).click()
        page.wait_for_function("map => document.getElementById('plan-xy').dataset.map !== map", arg=first)  # 平面真的重畫了
        buttons.nth(2).click()
        expect(shown).to_be_hidden()
        expect(top).to_have_text("7 × 6 × 3.2 m")
        assert page.evaluate("window.searchShownPlan()") is None
        buttons.nth(0).click()
        expect(shown).to_have_text("圖上是搜出來的第 1 間：7.4 × 6 × 3.2 m")
        put_room_directly(page, "Lx", "6.8", leave=True)  # 範圍改定時房間夾進去走的同一條路
        expect(shown).to_be_hidden()
        expect(top).to_have_text("6.8 × 6 × 3.2 m")
        assert page.evaluate("window.searchShownPlan()") is None
        assert _pressed(buttons) == ["false", "false", "false"]
        expect(page.locator("#to-step-02")).to_have_text("下一步")  # 不然按下去會把剛改的蓋回第 1 間
        expect(page.locator("#room-search-pick")).to_have_text("")
        assert watched.page_errors == []


def test_coming_back_after_using_a_room_shows_that_room_not_the_first(browser: Browser, tmp_path: Path) -> None:
    """用了第 2 間、存好再回 01：清單選在第 2 間（表單現在就是那一間），不是又跳回第 1 間、圖與表單對不上。"""
    data = tmp_path / "data"
    document = _room(ROOM)
    cast(Record, document["scene"])["room_m"] = {"Lx": 6.6, "Ly": 6.0, "Lz": 3.2}
    _write(data, document)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]},
                                  "/api/search-jobs/j1/rooms": _finished(_row(9, 7.4, curves=2), _row(4, 6.6, curves=2))}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        expect(page.locator("#room-search-shown")).to_have_text("圖上是搜出來的第 2 間：6.6 × 6 × 3.2 m")
        assert _pressed(page.locator("#room-search-list button")) == ["false", "true"]
        expect(page.locator("#to-step-02")).to_have_text("用第 2 間，下一步")
        assert watched.page_errors == []


def _zoned(document: Record) -> Record:
    """六面改成分區寫法、前牆（x0）切左右兩半（材料都是固定阻抗）：老闆的方案存的就是分區，舊考卷的方案是六個固定阻抗。"""
    scene = cast(Record, document["scene"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: dict[str, list[Record]] = {wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
                                      for wall, value in impedance.items()}
    wall: Record = {"kind": "constant_impedance", "impedance_pa_s_m": impedance["x0"]}
    zones["x0"] = [{"area": "rectangle", "id": "a", "u_m": [0.0, 3.0], "v_m": [0.0, 3.2], "material": wall},
                   {"area": "rectangle", "id": "b", "u_m": [3.0, 6.0], "v_m": [0.0, 3.2], "material": wall}]
    scene["surface_zones_by_wall"] = zones
    return document


def test_clicked_room_redraws_the_plan_when_the_walls_are_zoned(browser: Browser, tmp_path: Path) -> None:
    """牆是分區寫法的方案：點前 5 間，平面也要照那一間重排（老闆 12-05「頻率響應有動，但上面圖片就沒動」：
    頁面把分區那一格送成 null，伺服器當成兩種牆面都給了、回 422，平面一直停在表單那一間）。"""
    data = tmp_path / "data"
    _write(data, _zoned(_room(ROOM)))
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]},
                                  "/api/search-jobs/j1/rooms": _finished(_row(9, 7.4, curves=2), _row(4, 6.6, curves=2))}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        page.wait_for_function("window.searchShownPlan?.()?.room?.Lx === 7.4")
        page.locator("#room-search-list button").nth(1).click()
        page.wait_for_function("window.searchShownPlan?.()?.room?.Lx === 6.6")
        assert watched.page_errors == []
