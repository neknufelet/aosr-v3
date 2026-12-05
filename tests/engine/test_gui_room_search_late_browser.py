"""01 頁底搜房型結果的先後順序（主線審查第一步第 21、22b、23 條，#1468）：

- 第 22b 條：同一份方案前後兩場、都選第 1 間，前一場那一間的頻響晚到——不准蓋掉後一場的頻響。
- 第 21 條：頁底前後跟了兩次，第一次那份房型清單晚到——不准把排名換回第一場。
- 第 23 條：找到第二場、它的房型清單讀不到——第一場的房型不准還留著能採用，而且要繼續追、讀到了就列第二場的。

搜尋端點換成假的回覆（只考頁面這一段），方案是考卷自編的長 7、寬 6、高 3.2 公尺房間（``_room``），不是哪一間真的房間。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Route, expect

from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_search_jobs import Record
from tests.engine.test_gui_search_results_late_browser import _answer, _until


def _job(job_id: str, *, created: int = 1, state: str = "done", stop: bool = False) -> Record:
    return {"job_id": job_id, "scheme_id": ROOM, "stage_one": True, "created_at": created, "state": state,
            "search_id": f"s-{job_id}", "actions": {"stop": True} if stop else {}, "steps": [], "state_text": state}


def _row(trial: int, length: float, *, curves: int = 0) -> Record:
    """一間候選房：長 ``length``、寬 6、高 3.2 公尺；喇叭與座位照方案現在的。``curves`` 給幾條頻響（0＝要另外讀）。"""
    document = _room(ROOM)
    points = cast(list[Record], cast(Record, document["receiver_set"])["points"])
    placed = {"room_m": {"Lx": length, "Ly": 6.0, "Lz": 3.2}, "speakers": document["speakers"],
              "receivers": {point["receiver_id"]: list(cast(tuple[float, ...], point["position_m"])) for point in points}}
    row: Record = {"trial": trial, "room_m": [length, 6.0, 3.2], "principal_db": 4.5, "seat_from_front_m": 2.0, "placed": placed}
    if curves:
        row["curves"] = _curves(curves)
    return row


def _curves(count: int) -> list[Record]:
    return [{"points": [[20.0, 0.0 - index], [100.0, 3.0 - index], [200.0, -2.0 - index]]} for index in range(count)]


def _rooms(*rows: Record) -> Record:
    return {"rooms": list(rows), "asked": 4, "budget": 8}


def _setup(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    return data


def test_an_earlier_runs_curve_landing_late_does_not_replace_the_later_runs(browser: Browser, tmp_path: Path) -> None:
    """第 22b 條：第一場第 1 間（第 3 題）的頻響扣住；別處開了第二場（也是第 3 題排第 1），按採用時換過去、它的兩條頻響先畫好；
    再放第一場那一條——畫面照樣是第二場的兩條。"""
    data = _setup(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/rooms": _rooms(_row(3, 7.0)),
                                  "/api/search-jobs/j2/rooms": _rooms(_row(3, 7.5)),
                                  "/api/search-jobs/j2/rooms/3": {"curves": _curves(2)}}
    held: dict[str, list[Route]] = {"/api/search-jobs/j1/rooms/3": []}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, held)
        page.goto(base)
        _opened(page, ROOM)
        first = _until(page, held["/api/search-jobs/j1/rooms/3"])
        replies["/api/search-jobs"] = {"jobs": [_job("j2", created=2), _job("j1")]}
        page.locator("#to-step-02").click()  # 採用前重核清單：看到第二場，換過去、不採用
        page.wait_for_function("document.querySelectorAll('#room-search-chart svg polyline').length === 2")
        with page.expect_event("requestfinished", lambda request: request.url.endswith("/j1/rooms/3")):
            first.fulfill(json={"curves": _curves(1)})
        # 晚到的舊頻響「不准畫上去」：照對的做法頁面什麼都不變，沒有條件可等；留一小段讓頁面處理完那一份再讀定。
        page.wait_for_timeout(300)
        lines = page.evaluate("() => document.querySelectorAll('#room-search-chart svg polyline').length")
        assert lines == 2, f"第一場那一間的頻響晚到，蓋掉了第二場的（剩 {lines} 條）"
        assert "/search-start" not in page.url
        assert watched.page_errors == []


def test_rooms_of_an_older_follow_landing_late_do_not_bring_the_earlier_run_back(browser: Browser, tmp_path: Path) -> None:
    """第 21 條（01）：第一場搜房型中，按「停止」後那一次跟到的房型清單扣住；再按一次「停止」，這一次跟到第二場、
    排名先畫好；再放第一次那份——頁底照樣是第二場的房型，不准換回第一場。"""
    data = _setup(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1", state="searching", stop=True)]},
                                  "/api/search-jobs/j1/rooms": _rooms(_row(3, 7.0, curves=2)),
                                  "/api/search-jobs/j2/rooms": _rooms(_row(5, 7.5, curves=2))}
    held: dict[str, list[Route]] = {}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, held)
        page.route(f"{base}/api/search-jobs/*/stop", lambda route: route.fulfill(json={}))
        page.goto(base)
        _opened(page, ROOM)
        listed = page.locator("#room-search-list")
        page.wait_for_function("document.getElementById('room-search-list').textContent.includes('7 × 6')")
        held["/api/search-jobs/j1/rooms"] = []
        page.locator("#room-search-stop").click()
        older = _until(page, held["/api/search-jobs/j1/rooms"])
        held.pop("/api/search-jobs/j1/rooms")
        replies["/api/search-jobs"] = {"jobs": [_job("j2", created=2), _job("j1")]}
        page.locator("#room-search-stop").click()
        page.wait_for_function("document.getElementById('room-search-list').textContent.includes('7.5 × 6')")
        with page.expect_event("requestfinished", lambda request: request.url.endswith("/j1/rooms")):
            older.fulfill(json=_rooms(_row(3, 7.0, curves=2)))
        # 晚到的舊房型「不准換回去」：照對的做法頁面什麼都不變，沒有條件可等；留一小段讓頁面處理完那一份再讀定。
        page.wait_for_timeout(300)
        shown = listed.text_content() or ""
        assert "7.5 × 6" in shown, f"第一次那份房型晚到，頁底換回了第一場：{shown}"
        assert page.locator("#room-search-stop").is_hidden(), "第二場已經搜完，停止鈕卻跟著第一場那份舊回覆回來了"
        assert watched.page_errors == []


def test_a_newer_run_whose_rooms_cannot_be_read_hides_the_old_rooms_and_keeps_following(browser: Browser, tmp_path: Path) -> None:
    """第 23 條：第一場搜完、列著房型；別處開了第二場，按採用時換過去，第二場的房型清單回 503——
    第一場的房型不准還留著能採用；過 5 秒再讀一次，讀到了就列第二場的。"""
    data = _setup(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]},
                                  "/api/search-jobs/j1/rooms": _rooms(_row(3, 7.0, curves=2))}
    failing: list[str] = []

    def newer(route: Route) -> None:
        if failing:
            route.fulfill(status=503, json={"error": "考卷：這一次讀不到"})
        else:
            route.fulfill(json=_rooms(_row(5, 7.5, curves=2)))
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440, fake_clock=True) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.route(f"{base}/api/search-jobs/j2/rooms", newer)
        page.goto(base)
        _opened(page, ROOM)
        link = page.locator("#to-step-02")
        page.wait_for_function("document.getElementById('to-step-02').textContent === '用第 1 間，下一步'")
        replies["/api/search-jobs"] = {"jobs": [_job("j2", created=2), _job("j1")]}
        failing.append("on")
        link.click()  # 採用前重核清單：看到第二場，換過去、不採用
        page.wait_for_function("document.getElementById('room-search-note').textContent.includes('考卷：這一次讀不到')")
        # 修前第一場的房型一直留著、按鈕一直是「用第 1 間」，不會短暫變成「下一步」：等得到才算丟掉了。
        expect(link).to_have_text("下一步")
        expect(page.locator("#room-search-result")).to_be_hidden()
        failing.clear()
        page.clock.run_for(5_000)
        page.wait_for_function("document.getElementById('room-search-list').textContent.includes('7.5 × 6')")
        assert link.text_content() == "用第 1 間，下一步"
        assert "/search-start" not in page.url
        assert watched.page_errors == []


def test_a_run_started_elsewhere_shows_up_without_reloading(browser: Browser, tmp_path: Path) -> None:
    """老闆 12-05：上一場停了之後，後台（或別的分頁）開了新的一場，開著的 01 頁一直沒出現、要重新整理才看得到。
    沒在搜時也隔 30 秒看一眼：這份方案最新那一場換了就跟過去（進度、停止鈕、目前第一名都出現）；同一場不重追。"""
    data = _setup(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]},
                                  "/api/search-jobs/j1/rooms": _rooms(_row(3, 7.0, curves=2)),
                                  "/api/search-jobs/j2/rooms": _rooms(_row(5, 7.5, curves=2))}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440, fake_clock=True) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        page.wait_for_function("document.getElementById('room-search-list').textContent.includes('7 × 6')")
        asked: list[str] = []
        page.on("request", lambda request: asked.append(request.url) if request.url.endswith("/j1/rooms") else None)
        page.clock.run_for(30_000)  # 同一場：看一眼就好，不重讀它的房型
        page.wait_for_timeout(300)
        assert asked == []
        replies["/api/search-jobs"] = {"jobs": [_job("j2", created=2, state="searching", stop=True), _job("j1")]}
        page.clock.run_for(30_000)
        expect(page.locator("#room-search-stop")).to_be_visible()
        page.wait_for_function("document.getElementById('room-search-shown').textContent.includes('7.5')")
        assert watched.page_errors == []


def test_a_run_resumed_elsewhere_shows_up_without_reloading(browser: Browser, tmp_path: Path) -> None:
    """Fable 審 #1684 第 1 條：同一場在別處按「接續」（工作代號不變、又搜起來了），開著的 01 頁也要看得到在搜。"""
    data = _setup(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1", state="failed")]},
                                  "/api/search-jobs/j1/rooms": _rooms(_row(3, 7.0, curves=2))}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440, fake_clock=True) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        page.wait_for_function("document.getElementById('room-search-list').textContent.includes('7 × 6')")
        expect(page.locator("#room-search-stop")).to_be_hidden()
        replies["/api/search-jobs"] = {"jobs": [_job("j1", state="searching", stop=True)]}
        page.clock.run_for(30_000)
        expect(page.locator("#room-search-stop")).to_be_visible()
        assert watched.page_errors == []
