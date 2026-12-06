"""01 頁底搜房型結果的先後順序（主線審查第一步第 21、22b、23 條，#1468）：

- 第 22b 條：同一份方案前後兩場、都選第 1 間，前一場那一間的頻響晚到——不准蓋掉後一場的頻響。
- 第 21 條：頁底前後跟了兩次，第一次那份房型清單晚到——不准把排名換回第一場。
- 第 23 條：找到第二場、它的房型清單讀不到——第一場的房型不准還留著能採用，而且要繼續追、讀到了就列第二場的。

搜尋端點換成假的回覆（只考頁面這一段），方案是考卷自編的長 7、寬 6、高 3.2 公尺房間（``_room``），不是哪一間真的房間。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Route, expect

from tests.engine._input_page_steps import add_furniture, remove_furniture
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


def _together(points: int) -> Record:
    """兩支一起那一張要的：主位一條 ``points`` 個頻點的線，沒有周圍點（淡帶上下緣就貼著主位）。"""
    return {"main": [[20.0 * 10 ** (index / max(1, points - 1)), float(index)] for index in range(points)], "seats": []}


# 選中那一間的曲線（只有兩支一起那一張）：主位那條線（最後畫的那一條）有幾個頻點；還沒畫是 0。
MAIN_POINTS = """() => { const lines = document.querySelectorAll('#room-search-seats svg polyline');
  return lines.length ? lines[lines.length - 1].getAttribute('points').trim().split(/\s+/).length : 0; }"""


def _rooms(*rows: Record) -> Record:
    return {"rooms": list(rows), "asked": 4, "budget": 8}


def _setup(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    return data


def test_an_earlier_runs_curve_landing_late_does_not_replace_the_later_runs(browser: Browser, tmp_path: Path) -> None:
    """第 22b 條：第一場第 1 間（第 3 題）的頻響扣住；別處開了第二場（也是第 3 題排第 1），按採用時換過去、它的曲線先畫好；
    再放第一場那一份——畫面照樣是第二場的（主位那條線三個頻點；第一場的五個）。"""
    data = _setup(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/rooms": _rooms(_row(3, 7.0)),
                                  "/api/search-jobs/j2/rooms": _rooms(_row(3, 7.5)),
                                  "/api/search-jobs/j2/rooms/3": {"curves": _curves(2), "together": _together(3)}}
    held: dict[str, list[Route]] = {"/api/search-jobs/j1/rooms/3": []}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, held)
        page.goto(base)
        _opened(page, ROOM)
        first = _until(page, held["/api/search-jobs/j1/rooms/3"])
        replies["/api/search-jobs"] = {"jobs": [_job("j2", created=2), _job("j1")]}
        page.locator("#to-step-02").click()  # 採用前重核清單：看到第二場，換過去、不採用
        page.wait_for_function(f"({MAIN_POINTS})() === 3")
        with page.expect_event("requestfinished", lambda request: request.url.endswith("/j1/rooms/3")):
            first.fulfill(json={"curves": _curves(1), "together": _together(5)})
        # 晚到的舊頻響「不准畫上去」：照對的做法頁面什麼都不變，沒有條件可等；留一小段讓頁面處理完那一份再讀定。
        page.wait_for_timeout(300)
        points = page.evaluate(MAIN_POINTS)
        assert points == 3, f"第一場那一間的頻響晚到，蓋掉了第二場的（主位那條線變成 {points} 個頻點）"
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


def test_a_searched_room_draws_its_speakers_and_seat_clearly(browser: Browser, tmp_path: Path) -> None:
    """老闆 12-05「座位好像都沒有標示（平面）」「頻率響應有動，但上面圖片就沒動」：
    - 方案的牆是分區寫的（01 存過的方案都是）：排那一間的圖時把分區拿掉、六面補固定阻抗，之前是把分區那一格設成空值，
      伺服器當成兩種寫法都給了、退件，平面一直停在表單那一間（家具、範圍框都還在），點前 5 間哪一間座位都不動。
    - 01 平面圖上喇叭與座位淡淡畫（40%），在深底上幾乎看不見。圖上換成搜出來的那一間時，那就是搜出來的擺位：照常畫清楚。"""
    data = tmp_path / "data"
    document = _room(ROOM)
    scene = cast(Record, document["scene"])
    walls = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: Record = {name: [{"area": "whole_wall", "material": {
        "kind": "constant_impedance", "impedance_pa_s_m": value}}] for name, value in walls.items()}
    # 前牆切成兩塊（像門窗那樣）：整面同一種的 01 會讀成固定阻抗，切開了才留著分區。
    zones["x0"] = [{"area": "rectangle", "id": f"half{index}", "u_m": [3.0 * index, 3.0 * index + 3.0], "v_m": [0.0, 3.2],
                    "material": {"kind": "constant_impedance", "impedance_pa_s_m": walls["x0"]}} for index in range(2)]
    scene["surface_zones_by_wall"] = zones
    _write(data, document)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]},
                                  "/api/search-jobs/j1/rooms": _rooms(_row(3, 7.0, curves=2), _row(4, 7.5, curves=2))}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        page.locator("#view-plan-xy").click()
        page.wait_for_function("document.getElementById('room-search-shown').textContent.startsWith('圖上是')")
        seat = page.locator('#plan-xy g[data-keys~="receiver:main"]')
        expect(seat).to_have_count(1)
        expect(seat).not_to_have_attribute("opacity", "0.4")
        expect(page.locator('#plan-xy g[data-keys="speaker:left"]')).not_to_have_attribute("opacity", "0.4")
        page.locator("#room-search-list button").nth(1).click()
        page.wait_for_function("document.getElementById('room-search-shown').textContent.includes('第 2 間')"
                               " && document.getElementById('room-search-shown').textContent.startsWith('圖上是')")
        expect(seat).not_to_have_attribute("opacity", "0.4")
        assert watched.page_errors == []


def test_the_plan_follows_a_searched_room_even_when_the_form_has_points_that_do_not_fit_it(
        browser: Browser, tmp_path: Path) -> None:
    """老闆 12-05「頻率響應有動，但上面圖片就沒動」：點前 5 間的別一間，3D 與尺寸換了，平面還停在表單那一間（家具、範圍框都在）。
    搜出來那一間只帶主位與喇叭的新座標，表單上別的點（這裡是周圍點）照原本的位置，掉到那一間外面：伺服器照樣排得出圖
    （超出的點標紅），只是回 422。之前只收 200，於是平面一直不換。"""
    data = _setup(tmp_path)
    narrow = _row(3, 7.0, curves=2)
    narrow["room_m"] = [7.0, 2.5, 3.2]
    narrow["placed"] = {"room_m": {"Lx": 7.0, "Ly": 2.5, "Lz": 3.2},
                        "speakers": {"left": {"x": 1.0, "y": 0.6, "z": 1.2}, "right": {"x": 1.0, "y": 1.9, "z": 1.2}},
                        "receivers": {"main": [3.0, 1.25, 1.2]}}
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/rooms": _rooms(narrow)}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        page.locator("#view-plan-xy").click()
        page.wait_for_function("document.getElementById('room-search-shown').textContent.startsWith('圖上是')")
        # 平面換成那一間：主位畫在新的位置（y 1.25），超出那一間的周圍點標紅。
        seat = page.locator('#plan-xy g[data-keys~="receiver:main"] title')
        expect(seat).to_contain_text("y 1.25")
        assert watched.page_errors == []


def test_furniture_added_on_a_searched_room_shows_on_its_plan_and_can_be_picked(
        browser: Browser, tmp_path: Path) -> None:
    """老闆 12-05「算好了，點家具要去加上東西，他沒反應」：圖上是搜出來的那一間時，「＋ 家具」放的那一件畫不出來
    （排那一間的圖時家具整個不帶），也點不到。改成帶表單的家具排那一間：放了就畫在那一間的平面上、選得到；
    移除也跟著拿掉；圖一直是搜出來那一間（長 8 公尺），不閃回表單那一間（長 7）。"""
    data = _setup(tmp_path)
    # 那一間的主位與喇叭都比表單往 +y 挪 0.5 公尺：沙發跟著主位，畫在那一間的主位旁邊；拖完寫回表單時要換回表單的主位，
    # 不然放開之後整件多挪 0.5 公尺（Fable 審第 1 條）。
    row = _row(3, 8.0, curves=2)
    placed = cast(Record, row["placed"])
    placed["speakers"] = {name: {**cast(Record, speaker), "y": cast(float, cast(Record, speaker)["y"]) + 0.5}
                          for name, speaker in cast(Record, placed["speakers"]).items()}
    placed["receivers"] = {name: [point[0], point[1] + 0.5, point[2]]
                           for name, point in cast(dict[str, list[float]], placed["receivers"]).items()}
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]},
                                  "/api/search-jobs/j1/rooms": _rooms(row)}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        page.locator("#view-plan-xy").click()
        page.wait_for_function("document.getElementById('room-search-shown').textContent.startsWith('圖上是')")
        add_furniture(page, "sofa")
        sofa = page.locator('#plan-xy g[data-furniture="sofa"]')
        expect(sofa).to_have_count(1)
        assert page.evaluate("window.searchShownPlan().room.Lx") == 8.0
        assert page.evaluate("window.searchShownPlan().furniture.map(item => item.id)") == ["sofa"]
        # 在那一間的平面上往上拖：放開之後那一間重排，沙發停在放開的地方（不彈回、不多挪、不換回表單那一間）。
        edges = """() => { const xs = window.searchShownPlan().furniture[0].polygon.map(p => p[0]);
          return [Math.min(...xs), Math.max(...xs)]; }"""
        low, high = page.evaluate(edges)
        box = sofa.locator("polygon").bounding_box()
        assert box is not None
        pixels = 0.3 * box["height"] / (high - low)  # 拖 0.3 公尺（拖的時候一格 0.1 公尺）
        page.mouse.move(box["x"] + 4, box["y"] + 4)
        page.mouse.down()
        page.mouse.move(box["x"] + 4, box["y"] + 4 - pixels, steps=5)
        page.mouse.up()
        page.wait_for_function(f"!inputBusy && !window.searchPlanWaiting() && ({edges})()[0] < {low} - 0.1")
        assert abs(page.evaluate(edges)[0] - (low - 0.3)) < 0.01
        # 往 -y 按一下方向鍵（0.1 公尺）：那一間的主位比表單偏 0.5，換回表單座標寫回，畫回來正好挪 0.1。
        bottom = "Math.min(...window.searchShownPlan().furniture[0].polygon.map(p => p[1]))"
        before = page.evaluate(bottom)
        assert page.evaluate("window.furniturePicked()") == "sofa"
        page.locator("#plan-xy").dispatch_event("keydown", {"key": "ArrowLeft"})
        page.wait_for_function(f"!inputBusy && !window.searchPlanWaiting() && {bottom} < {before} - 0.05")
        assert abs(page.evaluate(bottom) - (before - 0.1)) < 0.01
        assert page.evaluate("window.searchShownPlan().room.Lx") == 8.0
        remove_furniture(page, "sofa")
        expect(sofa).to_have_count(0)
        assert page.evaluate("window.searchShownPlan().room.Lx") == 8.0
        assert watched.page_errors == []


def test_the_search_tab_shows_only_with_rooms_and_jumps_once_per_run(browser: Browser, tmp_path: Path) -> None:
    """老闆 12-05：前 5 間住在右欄「搜房結果」那一格（Fable 審 #1685 第 2 條補考）。
    - 沒有搜過：那一格藏著；這台瀏覽器記著上次看「搜房結果」也不開一頁空的，回「用途」。
    - 有一場沒看過的：清單一出來就換到那一格；看著它重新整理還是它；看過了（換回「用途」再重新整理）不再搶。
    - 搜完自己改了表單：圖下面那一間的曲線收掉。"""
    data = _setup(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": []}}
    with _serve(data) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        _answer(page, base, replies, {})
        page.goto(base)
        _opened(page, ROOM)
        tab, mode = page.locator("#setup-tab-search"), page.locator('[data-setup-panel="mode"]')
        expect(tab).to_be_hidden()
        page.evaluate("localStorage.setItem('aosr-setup-tab', 'search')")
        page.reload()
        _opened(page, ROOM)
        expect(mode).to_be_visible()
        expect(page.locator('[data-setup-panel="search"]')).to_be_hidden()
        replies["/api/search-jobs"] = {"jobs": [_job("j1")]}
        replies["/api/search-jobs/j1/rooms"] = _rooms(_row(3, 7.0, curves=2), _row(4, 7.5, curves=2))
        page.reload()
        _opened(page, ROOM)
        expect(tab).to_be_visible()
        expect(tab).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#room-search-list button")).to_have_count(2)
        expect(page.locator("#room-search-result")).to_be_visible()
        page.reload()  # 看著這一格重新整理：照記的還是這一格（開頁時它還藏著，清單到了補開）
        _opened(page, ROOM)
        expect(tab).to_have_attribute("aria-pressed", "true")
        expect(page.locator('[data-setup-panel="search"]')).to_be_visible()
        page.locator("#setup-tab-mode").click()
        page.reload()
        _opened(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(2)
        expect(mode).to_be_visible()
        expect(tab).to_have_attribute("aria-pressed", "false")
        page.evaluate("document.getElementById('room-fields').dispatchEvent(new Event('input', {bubbles: true}))")
        expect(page.locator("#room-search-result")).to_be_hidden()
        assert watched.page_errors == []
