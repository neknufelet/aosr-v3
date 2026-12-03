"""01 頁底搜房型結果的先後順序（主線審查第一步第 21、22b、23 條，#1468）：

- 第 22b 條：同一份方案前後兩場、都選第 1 間，前一場那一間的頻響晚到——不准蓋掉後一場的頻響。

搜尋端點換成假的回覆（只考頁面這一段），方案是考卷自編的長 7、寬 6、高 3.2 公尺房間（``_room``），不是哪一間真的房間。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Route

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
        landed: list[str] = []
        page.on("requestfinished", lambda request: landed.append(request.url) if request.url.endswith("/j1/rooms/3") else None)
        first.fulfill(json={"curves": _curves(1)})
        for _ in range(200):
            if landed:
                break
            page.wait_for_timeout(25)
        page.wait_for_timeout(300)
        lines = page.evaluate("() => document.querySelectorAll('#room-search-chart svg polyline').length")
        assert lines == 2, f"第一場那一間的頻響晚到，蓋掉了第二場的（剩 {lines} 條）"
        assert "/search-start" not in page.url
        assert watched.page_errors == []
