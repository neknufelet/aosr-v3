"""02「現在」那幾格（喇叭離前牆、間距、離喇叭、耳高）存回方案的五個順序（Astra 審老闆 12-01 包三的五條高）：
排著的那一下等到輪到才查方案名字、存到換過去的那一份；改了位置馬上按橘鈕，開跑複製的是還沒存的舊方案；讀跟寫用不同的前牆；
只改耳高把不對稱的兩支拉成對稱、把別的分頁剛存的位置蓋回去；搬主位連獨立的其他座位一起搬。方案是考卷自編的書架腳架方案。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_start_ia02_browser import _data

OTHER = f"{NAME}-b"


def _stored(data_dir: Path, name: str = NAME) -> Record:
    return cast(Record, json.loads((data_dir / "schemes" / f"{name}.json").read_text(encoding="utf-8")))


def _speakers(document: Record) -> dict[str, Record]:
    return cast(dict[str, Record], document["speakers"])


def _points(document: Record) -> dict[str, list[float]]:
    points = cast(list[Record], cast(Record, document["receiver_set"])["points"])
    return {cast(str, point["receiver_id"]): cast(list[float], point["position_m"]) for point in points}


def _hold_puts(page: Page, name: str) -> list[Route]:
    """把 name 那一份的第一個 PUT 扣住（考卷自己決定什麼時候放）；GET 與之後的 PUT 照常。"""
    held: list[Route] = []
    seen: list[str] = []

    def hold(route: Route) -> None:
        if route.request.method == "PUT" and not seen:
            seen.append(route.request.url)
            held.append(route)
        else:
            route.continue_()

    page.route(lambda url: url.endswith(f"/api/schemes/{name}"), hold)
    return held


def _settled(page: Page) -> None:
    page.wait_for_function("window.pendingSaves() === null")


def test_a_queued_edit_stays_on_the_room_it_was_made_in(browser: Browser, tmp_path: Path) -> None:
    """第 1 條：甲改離前牆（PUT 還在路上）再改間距，接著讀乙；輪到第二筆時頁面已是乙——它要存回甲，乙一個位元都不准變。"""
    data_dir = _data(tmp_path)
    (data_dir / "schemes" / f"{OTHER}.json").write_text(json.dumps(_stored(data_dir) | {"scheme_id": OTHER}), encoding="utf-8")
    other_before = (data_dir / "schemes" / f"{OTHER}.json").read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            page.fill("#now-front", "1.4")
            page.locator("#now-front").press("Tab")
        page.fill("#now-spacing", "1.8")
        page.locator("#now-spacing").press("Tab")
        # 頂列換房間走的是同一條：下拉換成乙、按「讀這份方案」。
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", OTHER)
        page.wait_for_function("name => window.searchSchemeName() === name", arg=OTHER)
        held.pop().continue_()
        _settled(page)
        assert (data_dir / "schemes" / f"{OTHER}.json").read_bytes() == other_before
        speakers = _speakers(_stored(data_dir))
        assert (speakers["left"]["x"], speakers["right"]["x"]) == (1.4, 1.4)
        assert (speakers["left"]["y"], speakers["right"]["y"]) == (1.1, 2.9)
        _clean(page, watched.page_errors + watched.console_errors)


def test_start_waits_for_the_moved_speakers_to_be_saved(browser: Browser, tmp_path: Path) -> None:
    """第 2 條前半：改了離前牆馬上按橘鈕，那次 PUT 還沒回來——要等它存好才開跑，開跑複製的方案是新位置。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            page.fill("#now-front", "1.4")
            page.locator("#now-front").press("Tab")
        page.click("#start")
        expect(page.locator("#start-message")).to_have_text("等右欄改的存好…")
        page.wait_for_timeout(300)
        assert launcher.launched == []
        held.pop().continue_()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        job, = (data_dir / "search-jobs").iterdir()
        copied = _speakers(cast(Record, json.loads((job / "scheme.json").read_text(encoding="utf-8"))))
        assert (copied["left"]["x"], copied["right"]["x"]) == (1.4, 1.4)
        _clean(page, watched.page_errors + watched.console_errors)


def test_start_refuses_when_the_moved_speakers_were_not_saved(browser: Browser, tmp_path: Path) -> None:
    """第 2 條後半：那次 PUT 被拒——不開跑，四格照存著的填回（畫面不留沒存進去的位置）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            page.fill("#now-front", "1.4")
            page.locator("#now-front").press("Tab")
        page.click("#start")
        expect(page.locator("#start-message")).to_have_text("等右欄改的存好…")
        held.pop().fulfill(status=409, json={"error": "這一份算過了，要回 01 另存新名字"})
        expect(page.locator("#start-message")).to_contain_text("沒存成")
        expect(page.locator("#now-front")).to_have_value("1")
        assert launcher.launched == []
        assert watched.page_errors == []


def test_the_now_fields_and_the_move_use_the_wall_picked_as_front(browser: Browser, tmp_path: Path) -> None:
    """第 3 條：前牆改選對面（xL），「現在」那幾格改從 xL 量（喇叭離它 5 m、主位在喇叭後面＝離喇叭 −2.2 m，紅框）；
    再改耳高，方案一個位元都不准變（以前讀照 x0、寫照 xL：格子還是 1／1.2／2.2，只改耳高就把整組搬到對面）。"""
    data_dir = _data(tmp_path)
    before = (data_dir / "schemes" / f"{NAME}.json").read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        page.locator("#more").evaluate("details => { details.open = true; }")
        page.select_option("#front-wall", "xL")
        expect(page.locator("#now-front")).to_have_value("5")  # 房深 6，喇叭在 x = 1
        expect(page.locator("#now-listen")).to_have_value("-2.2")
        expect(page.locator("#now-listen")).to_have_attribute("aria-invalid", "true")
        page.fill("#ear-height", "1.3")
        page.locator("#ear-height").press("Tab")
        page.wait_for_timeout(300)
        assert page.evaluate("window.pendingSaves()") is None
        assert (data_dir / "schemes" / f"{NAME}.json").read_bytes() == before
        page.select_option("#front-wall", "x0")
        expect(page.locator("#now-front")).to_have_value("1")
        expect(page.locator("#now-listen")).to_have_value("2.2")
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_ear_only_edit_keeps_both_speakers_and_other_seats_where_the_file_has_them(browser: Browser, tmp_path: Path) -> None:
    """第 4、5 條：頁面開著時，別處（01、另一分頁）把兩支喇叭存成不對稱的 1.3／1.5、另加一個獨立的其他座位；
    這一頁只改耳高——兩支喇叭照檔裡的不動（不拉成對稱、不搬回這一頁看到的舊值），主位與周圍點升高，其他座位不動。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        document = _stored(data_dir)
        _speakers(document)["left"]["x"], _speakers(document)["right"]["x"] = 1.3, 1.5
        points = cast(list[Record], cast(Record, document["receiver_set"])["points"])
        points.append({"receiver_id": "guest", "position_m": [4.0, 2.0, 1.0], "role": "other_seat", "importance": 1.0,
                       "direction_relative_to_primary": None})
        (data_dir / "schemes" / f"{NAME}.json").write_text(json.dumps(document), encoding="utf-8")
        page.fill("#ear-height", "1.3")
        page.locator("#ear-height").press("Tab")
        _settled(page)
        stored = _stored(data_dir)
        assert (_speakers(stored)["left"]["x"], _speakers(stored)["right"]["x"]) == (1.3, 1.5)
        assert _points(stored) == {"main": [3.2, 2.0, 1.3], "side": [3.3, 2.0, 1.3], "guest": [4.0, 2.0, 1.0]}
        _clean(page, watched.page_errors + watched.console_errors)
