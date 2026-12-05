"""01 搜房型中，房間圖下面畫目前第一名的主位頻響與兩支一起的主位＋周圍 6 點範圍（老闆 12-05：搜的時候就要看得到曲線，右邊那張兩支一起；六條全畫沒意思，改成主位一條線＋周圍各點一條淡帶，同 04 低頻）。

搜尋端點換成假的回覆（只考頁面這一段），方案是考卷自編的長 7、寬 6、高 3.2 公尺房間（``_room``）；曲線的數字也是考卷編的。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write
from tests.engine.test_gui_room_search_late_browser import _curves, _job, _row
from tests.engine.test_gui_search_jobs import Record
from tests.engine.test_gui_search_results_late_browser import _answer, _until

DIRECTIONS = ("front", "back", "left", "right", "up", "down")


def _together() -> Record:
    """主位 80 dB 平的；周圍 6 點在 20 Hz 分別高低 0～5 dB，100 Hz 全一樣，200 Hz 低 1 dB。"""
    return {"main": [[20.0, 80.0], [100.0, 80.0], [200.0, 80.0]],
            "seats": [{"direction": direction, "points": [[20.0, 80.0 + (index - 2.5) * 2], [100.0, 80.0], [200.0, 79.0]]}
                      for index, direction in enumerate(DIRECTIONS)]}


def _band(page: Page, box: str) -> list[tuple[float, float]]:
    """淡帶那一塊的頂點（畫面座標）。"""
    text = page.locator(f"#{box} polygon.band").get_attribute("points") or ""
    return [(float(a), float(b)) for a, b in (pair.split(",") for pair in text.split())]


def _searching(best_trial: int, length: float = 7.4) -> Record:
    return {"rooms": [], "asked": 12, "budget": 150, "finished": 10, "remaining_s": 3600, "elapsed_s": 600,
            "best": _row(best_trial, length)["placed"], "best_trial": best_trial, "refine": None}


def _best(trial: int, gain: float | None) -> Record:
    return {"trial": trial, "curves": _curves(2), "together": _together(), "principal_db": 3.24, "robustness_db": 2.06, "gain": gain}


def _lines(page: Page, box: str) -> int:
    return page.locator(f"#{box} polyline").count()


def _check_band(page: Page) -> None:
    """兩支一起那張：主位一條線＋主位與周圍 6 點的範圍一條淡帶（上下緣各一條細線），不畫六條。"""
    assert _lines(page, "room-search-live-seats") == 3
    band = _band(page, "room-search-live-seats")
    assert len(band) == 6  # 三個頻點的上緣＋倒回來的下緣
    upper, lower = band[:3], band[3:][::-1]
    assert upper[0][1] < lower[0][1]  # 20 Hz：上下差 10 dB，帶子有寬度
    assert upper[1][1] == lower[1][1]  # 100 Hz：七點一樣高，帶子收成一點
    assert lower[2][1] > upper[2][1]  # 200 Hz：上緣是主位 80、下緣是周圍 79
    expect(page.locator("#room-search-live-seats .chart-legend")).to_have_text("主位周圍 6 點範圍")


def _finish(page: Page, replies: dict[str, object]) -> None:
    """搜完：這一塊收起來，換回前幾間的清單；點的那一間只畫兩支一起那一張（左右聲道那張重複，老闆 12-05 拿掉）。"""
    live = page.locator("#room-search-live")
    replies["/api/search-jobs"] = {"jobs": [_job("j1")]}
    replies["/api/search-jobs/j1/rooms"] = {"rooms": [_row(12, 7.2, curves=2) | {"together": _together()}], "asked": 150,
                                            "budget": 150, "finished": 150, "remaining_s": 0, "elapsed_s": 0, "refine": None}
    page.clock.run_for(5100)
    expect(live).to_be_hidden()
    expect(page.locator("#room-search-result")).to_be_visible()
    expect(page.locator("#room-search-result svg")).to_have_count(1)
    expect(page.locator("#room-search-seats polygon.band")).to_have_count(1)


def test_searching_draws_the_current_best_curves_under_the_room_and_follows_a_new_best(browser: Browser, tmp_path: Path) -> None:
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    held: dict[str, list[Route]] = {}
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1", state="searching", stop=True)]},
                                  "/api/search-jobs/j1/rooms": _searching(9),
                                  "/api/search-jobs/j1/best/9": _best(9, 0.083)}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440, fake_clock=True) as watched:
        page = watched.page
        _answer(page, base, replies, held)
        page.goto(base)
        _opened(page, ROOM)
        live = page.locator("#room-search-live")
        expect(live).to_be_visible()
        head = page.locator("#room-search-live-head")
        expect(head).to_contain_text("目前第一名")
        expect(head).to_contain_text("第 10 題 · 主位起伏 3.2 dB · 跟周圍差 2.1 dB")
        expect(head.locator(".gain")).to_have_text("比上一個第一名好 8%")
        assert _lines(page, "room-search-live-chart") == 2  # 左右聲道各一條
        _check_band(page)
        # 3D 縮到騰出位置：房間圖跟兩張曲線同一個畫面看得到。
        room = page.locator("#room-3d").bounding_box()
        chart = live.bounding_box()
        assert room is not None and chart is not None and room["y"] + room["height"] <= chart["y"] + 1

        # 第一名換了才問新的那一題；還沒到之前留著舊那一題（上面一行寫明第幾題），房間圖不一縮一放。
        held["/api/search-jobs/j1/best/12"] = []
        replies["/api/search-jobs/j1/rooms"] = _searching(12, 7.2)
        page.clock.run_for(5100)
        late = _until(page, held["/api/search-jobs/j1/best/12"])
        expect(head).to_contain_text("第 10 題")
        late.fulfill(json=_best(12, None))
        expect(head).to_contain_text("第 13 題")
        expect(head.locator(".gain")).to_have_count(0)  # 沒有「上一個第一名」就不寫
        assert _lines(page, "room-search-live-seats") == 3

        # 新的第一名讀不到：不拿上一題的曲線頂著，收起來，房間圖照樣換。
        replies["/api/search-jobs/j1/rooms"] = _searching(14, 7.1)
        page.route(f"{base}/api/search-jobs/j1/best/14", lambda route: route.fulfill(status=500, json={"error": "讀不到"}))
        page.clock.run_for(5100)
        expect(live).to_be_hidden()
        page.clock.run_for(5100)  # 每一輪重問的時候，舊那一題不准又冒出來
        expect(live).to_be_hidden()
        # 換到別頁：搜尋照跑，曲線那一塊看不到，3D 也不再為了它縮著。
        replies["/api/search-jobs/j1/best/14"] = _best(14, None)
        page.unroute(f"{base}/api/search-jobs/j1/best/14")
        page.clock.run_for(5100)
        expect(head).to_contain_text("第 15 題")
        cap = "getComputedStyle(document.getElementById('room-3d')).maxHeight"
        shrunk = page.evaluate(cap)
        page.evaluate("document.body.dataset.step = '02'")
        assert page.evaluate(cap) != shrunk
        page.evaluate("document.body.dataset.step = '01'")

        _finish(page, replies)
        assert watched.page_errors == []
