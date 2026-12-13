"""02 頁底結果區的先後順序（主線審查第一步第 10、20、21、22a 條、包一審查 M1、包一複查 N1、L-a、L-b，#1468）：

- 第 10 條：右欄改的（這裡是喇叭離前牆）還在存，就按「用第 1 組，下一步」——要等那一筆存好才讀方案、寫回候選，
  不准兩筆整份存檔同時在路上（晚到的那一筆會把候選座標蓋回去）。
- 包一複查 L-b：等完右欄存檔、寫回候選那一段，右欄又改——這一下不收、講原因，不准讀舊版的那一筆存回去蓋掉候選；
  進 03 之後這一頁被從快取還回來，右欄要照常收改動、「寫回方案中…」要拿掉；右欄與「現在」幾格要換成寫回之後的位置（Fable 複查第 2 點）。
- Fable 複查第 1 點：寫回之後去 03 的導覽沒成（停在原頁）——等過退路時間，右欄要改得動、「寫回方案中…」要拿掉、
  右欄與「現在」幾格換成寫回之後的位置。
- Fable 複查第 3 點：「用第 1 組，下一步」連按兩下——只准開一次寫回、只送一筆候選；那一筆失敗之後旗子要放下。
- 第 20 條：甲正在搜，頁面換讀乙、乙的搜尋清單還沒回來時按頁底「停止」——不准停到甲那一場。
- 包一審查 M1：甲正在搜，重讀甲失敗、頁面方案名字一直是空的——按頁底「停止」要停得到甲那一場，不准永遠擋掉。
- 包一複查 N1：甲正在搜，換讀乙、乙還在讀或讀失敗（頁面方案名字空著）——按「停止」不准退回甲、停到甲那一場。
- 包一複查 L-a：同 M1，停止送出之後——頁底要換成停下的狀態，不准一直顯示搜擺位中與停止鈕。
- 第 22a 條：同一份方案前後兩場、都選第 1 組，前一場那一組的圖晚到——不准蓋掉後一場的圖。
- 第 21 條：頁底前後跟了兩次搜尋清單，第一次那份（只有前一場）晚到——不准把排名換回前一場。

搜尋端點換成假的回覆（只考頁面這一段），方案是考卷自編的書架腳架房間（``flow_project``），不是哪一間真的房間。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import APIResponse, Browser, Page, Route, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_start_ia02_browser import _data
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_now_saves_browser import _hold_puts

OTHER = f"{NAME}-b"


def _scheme(data_dir: Path, name: str = NAME) -> Path:
    return data_dir / "schemes" / f"{name}.json"


def _placed(data_dir: Path, shift: float) -> Record:
    """候選那一組的落點：兩支喇叭往房內挪 ``shift`` 公尺，座位照方案現在的。"""
    document = cast(Record, json.loads(_scheme(data_dir).read_text(encoding="utf-8")))
    speakers = cast(dict[str, Record], document["speakers"])
    points = cast(list[Record], cast(Record, document["receiver_set"])["points"])
    return {"front_wall": "x0",
            "speakers": {key: {**point, "x": round(cast(float, point["x"]) + shift, 6)} for key, point in speakers.items()},
            "receivers": {point["receiver_id"]: point["position_m"] for point in points},
            "primary_m": points[0]["position_m"], "furniture": []}


def _job(job_id: str, *, created: int = 1, state: str = "done", stop: bool = False) -> Record:
    return {"job_id": job_id, "scheme_id": NAME, "stage_one": False, "created_at": created, "state": state,
            "search_id": f"s-{job_id}", "actions": {"stop": True} if stop else {}, "steps": [], "state_text": state}


def _rows() -> Record:
    return {"trials": [[0, 0.5]], "rows": [{"trial": 0, "total": 0.25, "ripple_db": 1.0, "seats_db": 1.0, "reflection_db": -12.0,
                                            "params": {"front_distance": 1.0, "spacing": 2.0, "listening_distance": 3.0}}]}


def _answer(page: Page, url: str, replies: dict[str, object], held: dict[str, list[Route]]) -> None:
    """搜尋端點照 ``replies`` 回；``held`` 列的路徑（GET）先扣住，考卷自己決定什麼時候放。"""
    def answer(route: Route) -> None:
        key = route.request.url.removeprefix(url).split("?")[0]
        if route.request.method == "GET" and key in held:
            held[key].append(route)
        elif route.request.method == "GET" and key in replies:
            route.fulfill(json=replies[key])
        else:
            route.continue_()
    page.route(f"{url}/api/search-jobs**", answer)


def _until(page: Page, found: list[Route]) -> Route:
    for _ in range(400):
        if found:
            return found[-1]
        # 扣住的請求是 Python 這邊的路由回呼記下的，頁面上沒有條件可等；同步介面要靠這一小段讓回呼進來（有上限，等不到就紅）。
        page.wait_for_timeout(25)
    raise AssertionError("等不到那一個請求")


def _pause_clock(page: Page) -> None:
    """開頁讀定之後把頁面的假時鐘停住：寫回之後的退路計時器只在考卷快轉時才走，不靠「真時間幾秒內跑完」才綠。"""
    page.clock.pause_at(cast(int, page.evaluate("Date.now()")) + 50)


def _leave_wait_ms(page: Page) -> int:
    """寫回之後離頁沒成的退路等多久：照頁面上那一個共用常數讀（app_shell.js 的 window.LEAVE_WAIT_MS），考卷不另寫一個數字。"""
    return cast(int, page.evaluate("() => window.LEAVE_WAIT_MS"))


def _shows_the_written_back_place(page: Page, placed: Record) -> None:
    """頁面換成寫回之後的位置：前牆是 x 起點牆、候選兩支喇叭的 x 一樣，離前牆就是那個 x；右欄那一份方案的喇叭要等於候選的。
    這兩條也等重讀落定，之後再改才不會撞上重讀那一段。"""
    expect(page.locator("#now-front")).to_have_value(str(cast(dict[str, Record], placed["speakers"])["left"]["x"]))
    page.wait_for_function("want => Object.entries(want).every(([key, point]) => ['x', 'y', 'z'].every("
                           "(axis) => window.searchSchemeDocument()?.speakers?.[key]?.[axis] === point[axis]))",
                           arg=placed["speakers"])


def test_using_a_placement_waits_for_the_right_column_edit_still_saving(browser: Browser, tmp_path: Path) -> None:
    """第 10 條：改了離前牆（那一筆 PUT 扣住）馬上按採用——扣住的那段時間不准送出候選的 PUT；放行後才寫回候選、進 03。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        expect(page.locator("#now-front")).to_have_value("1")
        puts: list[str] = []
        page.on("request", lambda request: puts.append(request.url) if request.method == "PUT" else None)
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            on_tab(page, "#now-front").fill("1.4")
            on_tab(page, "#now-front").press("Tab")
        go.click()
        # 照對的做法這段時間什麼都不送，沒有條件可等；留一小段讓修前那條路（不等就讀方案、送出候選）有時間走到送出。
        page.wait_for_timeout(400)
        assert len(puts) == 1, f"擺法那一筆還沒存好，採用就送出了第二筆整份存檔：{puts}"
        held.pop().continue_()
        page.wait_for_url(lambda address: "step=03" in address)  # 重讀方案的 replaceState 也算導覽，要等真的進 03
        stored = json.loads(_scheme(data_dir).read_text(encoding="utf-8"))
        assert stored["speakers"] == placed["speakers"]
        assert watched.page_errors == []


def test_an_edit_made_while_the_placement_is_being_written_back_is_refused(browser: Browser, tmp_path: Path) -> None:
    """包一複查 L-b：沒有排著的改動，按「用第 1 組，下一步」；寫回那一段讀方案（扣住、內容是伺服器那一刻的舊版）時改離前牆——
    右欄這一下不收、講原因、格子填回、一筆都不送；放行後方案是候選座標，不被那一筆改動蓋掉、也不默默吃掉它。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    armed: list[str] = []
    held: list[Route] = []
    answers: list[APIResponse] = []

    def hold_read(route: Route) -> None:
        if route.request.method != "GET" or not armed or held:
            route.continue_()
            return
        answers.append(route.fetch())  # 寫回那一段讀到的方案：伺服器那一刻的版本，晚一點才交回頁面
        held.append(route)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.route(f"{url}/api/schemes/{NAME}", hold_read)
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        expect(page.locator("#now-front")).to_have_value("1")
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=NAME)  # 右欄開頁那一次讀完，不讓它被扣住
        puts: list[str] = []
        page.on("request", lambda request: puts.append(request.url) if request.method == "PUT" else None)
        armed.append("on")
        go.click()
        reading = _until(page, held)
        on_tab(page, "#now-front").fill("1.4")
        on_tab(page, "#now-front").press("Tab")
        expect(page.locator("#now-message")).to_have_text("正在把選的那一組寫回方案，這一下沒收")
        expect(page.locator("#now-front")).to_have_value("1")
        assert page.evaluate("() => window.pendingSaves()") is None, "寫回那一段，右欄還是把改動排進去了"
        # 進 03 之後那一頁可能自己也存檔，送出幾筆只在這裡數：放行之前，那一下改動一筆都不准送出。
        assert puts == [], f"寫回那一段，右欄的改動還是送出了整份存檔：{puts}"
        reading.fulfill(response=answers[0])
        page.wait_for_url(lambda address: "step=03" in address)
        stored = json.loads(_scheme(data_dir).read_text(encoding="utf-8"))
        assert stored["speakers"] == placed["speakers"]
        assert watched.page_errors == []


def test_coming_back_to_the_page_from_the_cache_takes_edits_again(browser: Browser, tmp_path: Path) -> None:
    """包一複查 L-b 補：寫回候選、要進 03 之後，這一頁被瀏覽器從快取原樣還回來（pageshow、persisted）——右欄要照常收改動，
    不准一直講「正在把選的那一組寫回方案」。

    考卷開的無頭瀏覽器不一定有上一頁快取，真的按上一頁可能整頁重載、走不到那一段：所以進 03 那一次導覽由考卷回 204
    （瀏覽器收到 204 就留在原頁、不換頁），頁面停在寫回之後的樣子；再由頁面自己發一個 persisted 的 pageshow，
    考的是收到這個事件之後的那一段，不是瀏覽器什麼時候發它。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.route(lambda address: "step=03" in address, lambda route: route.fulfill(status=204))
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        expect(page.locator("#now-front")).to_have_value("1")
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=NAME)
        _pause_clock(page)
        with page.expect_request(lambda request: "step=03" in request.url):
            go.click()
        assert "/search-start" in page.url
        stored = json.loads(_scheme(data_dir).read_text(encoding="utf-8"))
        assert stored["speakers"] == placed["speakers"]
        expect(page.locator("#pr-note")).to_have_text("寫回方案中…")
        # 寫回之後、離頁之前：右欄照 L-b 拒收（這一段是對的，確認考卷真的停在「寫回之後」）。
        on_tab(page, "#now-front").fill("1.4")
        on_tab(page, "#now-front").press("Tab")
        expect(page.locator("#now-message")).to_have_text("正在把選的那一組寫回方案，這一下沒收")
        page.evaluate("() => window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}))")
        assert page.evaluate("() => window.searchApplying()") is False, "從快取還回這一頁，右欄還是一直拒收改動"
        expect(page.locator("#pr-note")).not_to_have_text("寫回方案中…")
        _shows_the_written_back_place(page, placed)  # Fable 複查第 2 點：還回來的這一頁要換成寫回之後的位置
        with page.expect_request(lambda request: request.method == "PUT"):
            on_tab(page, "#now-front").fill("1.4")
            on_tab(page, "#now-front").press("Tab")
        assert watched.page_errors == []


def test_a_trip_to_03_that_never_happens_gives_the_right_column_back(browser: Browser, tmp_path: Path) -> None:
    """Fable 複查第 1 點：寫回候選之後去 03 的導覽沒成（這裡讓它回 204，瀏覽器留在原頁；人在 03 載入時按停止也是這樣）——
    等過退路時間（快轉頁面的假時鐘，不真等），右欄要改得動、「寫回方案中…」那一句要拿掉，不准一直拒收；
    右欄與「現在」幾格換成寫回之後的位置（退路走完也重讀方案）。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.route(lambda address: "step=03" in address, lambda route: route.fulfill(status=204))
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        expect(page.locator("#now-front")).to_have_value("1")
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=NAME)
        _pause_clock(page)
        with page.expect_request(lambda request: "step=03" in request.url):
            go.click()
        assert "/search-start" in page.url
        stored = json.loads(_scheme(data_dir).read_text(encoding="utf-8"))
        assert stored["speakers"] == placed["speakers"]
        # 快轉之前先確認真的卡在「寫回之後、等離頁」：旗子立著、那一句掛著。
        expect(page.locator("#pr-note")).to_have_text("寫回方案中…")
        assert page.evaluate("() => window.searchApplying()") is True
        page.clock.run_for(_leave_wait_ms(page))
        assert page.evaluate("() => window.searchApplying()") is False, "去 03 沒成，等過退路時間右欄還是一直拒收改動"
        expect(page.locator("#pr-note")).not_to_have_text("寫回方案中…")
        _shows_the_written_back_place(page, placed)
        with page.expect_request(lambda request: request.method == "PUT"):
            on_tab(page, "#now-front").fill("1.4")
            on_tab(page, "#now-front").press("Tab")
        expect(page.locator("#now-message")).not_to_have_text("正在把選的那一組寫回方案，這一下沒收")
        assert watched.page_errors == []


# 數 use() 開了幾次寫回：每一次寫回第一件事是拿搜尋清單，getJson 在 use 裡同步叫 fetch；只記堆疊裡有 use 那一層的
# （點擊處理叫起來時那一層寫成「HTMLAnchorElement.use」），頁底跟追、整頁輪詢拿同一份清單的不算。
COUNT_USE_FETCHES = r"""() => {
  window.useFetches = [];
  const real = window.fetch;
  window.fetch = (...args) => {
    if ((new Error().stack || "").match(/[ .]use \(/)) window.useFetches.push(String(args[0]));
    return real(...args);
  };
}"""


@pytest.mark.parametrize("waiting", ["idle", "saving"])
def test_pressing_use_twice_writes_back_only_once(browser: Browser, tmp_path: Path, waiting: str) -> None:
    """Fable 複查第 3 點：「用第 1 組，下一步」連按兩下（idle：右欄沒有排著的；saving：右欄有一筆在存，兩下都在等它）——
    只准開一次寫回、只送一筆候選的整份存檔；那一筆失敗（回 503）之後旗子要放下、右欄照常收改動，不准另一次寫回還在路上。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    plan: list[str] = []  # 接下來那幾筆整份存檔怎麼處理：hold 扣住、fail 回 503；用一個拿掉一個
    held: list[Route] = []
    puts: list[str] = []  # 這一份方案每一筆整份存檔（在攔截裡記：照送到的先後，不靠另一條事件）

    def scheme(route: Route) -> None:
        if route.request.method == "PUT":
            puts.append(route.request.url)
        if route.request.method != "PUT" or not plan:
            route.continue_()
        elif plan.pop(0) == "hold":
            held.append(route)
        else:
            route.fulfill(status=503, json={"error": "考卷：這一次存不進去"})
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.route(f"{url}/api/schemes/{NAME}", scheme)
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        expect(page.locator("#now-front")).to_have_value("1")
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=NAME)
        if waiting == "saving":
            plan.append("hold")
            on_tab(page, "#now-front").fill("1.2")
            on_tab(page, "#now-front").press("Tab")
            _until(page, held)
        before = len(puts)
        plan.append("fail")
        page.evaluate(COUNT_USE_FETCHES)
        # 兩下在同一段頁面程式裡按完：第二下一定落在第一次寫回的第一個 await 回來之前（saving：兩下都還在等右欄那一筆）。
        page.evaluate("() => { const go = document.getElementById('use-first'); go.click(); go.click(); }")
        for route in held:
            route.continue_()
        # 兩次寫回拿清單是同一段頁面程式裡接連叫的（idle：同一次點擊處理之內；saving：右欄那一筆存完之後同一串），
        # 等得到第一次時，第二次要是有，早就記下了。
        page.wait_for_function("() => window.useFetches.includes('/api/search-jobs')")
        started = cast(list[str], page.evaluate("() => window.useFetches"))
        assert started.count("/api/search-jobs") == 1, f"連按兩下開了不只一次寫回：{started}"
        expect(page.locator("#pr-note")).to_have_text("寫不回方案（方案沒有改）：考卷：這一次存不進去")
        assert puts[before:] == [f"{url}/api/schemes/{NAME}"], f"連按兩下送出了不只一筆候選：{puts[before:]}"
        assert page.evaluate("() => window.searchApplying()") is False, "寫回失敗之後旗子沒放下，右欄一直拒收"
        with page.expect_request(lambda request: request.method == "PUT"):
            on_tab(page, "#now-front").fill("1.4")
            on_tab(page, "#now-front").press("Tab")
        assert watched.page_errors == []


def test_stop_at_the_bottom_does_not_stop_the_previous_schemes_search(browser: Browser, tmp_path: Path) -> None:
    """第 20 條：甲那一場搜擺位中，換讀乙、乙的搜尋清單扣住不回；這時按頁底「停止」，不准送出甲那一場的停止。"""
    data_dir = _data(tmp_path)
    document = json.loads(_scheme(data_dir).read_text(encoding="utf-8"))
    _scheme(data_dir, OTHER).write_text(json.dumps(document | {"scheme_id": OTHER}), encoding="utf-8")
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("jA", state="searching", stop=True)]},
                                  "/api/search-jobs/jA/placements": _rows() | {"asked": 1, "budget": 10}}
    held: dict[str, list[Route]] = {}
    stops: list[str] = []

    def record_stop(route: Route) -> None:
        stops.append(route.request.url)
        route.fulfill(json={})
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, held)
        page.route(f"{url}/api/search-jobs/*/stop", record_stop)
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#pr-stop")).to_be_visible()
        held["/api/search-jobs"] = []
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", OTHER)
        page.wait_for_function("name => window.searchSchemeName() === name", arg=OTHER)
        _until(page, held["/api/search-jobs"])
        on_tab(page, "#pr-stop").click()
        # stop() 在按下那一刻就決定送不送：先等拒收那一句出現，再看有沒有送出停止。
        expect(page.locator("#pr-note")).to_have_text("搜尋結果還在換成這一份方案的，等一下再按")
        assert stops == [], f"頁面已是乙，停止卻打到甲那一場：{stops}"
        assert watched.page_errors == []


def test_stop_still_works_when_rereading_the_same_scheme_failed(browser: Browser, tmp_path: Path) -> None:
    """包一審查 M1：甲那一場搜擺位中，重讀甲（例如右欄存完那一次）回 503，頁面方案名字一直是空的；
    這時按頁底「停止」要停得到甲那一場，不准永遠被「等一下再按」擋掉。"""
    data_dir = _data(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("jA", state="searching", stop=True)]},
                                  "/api/search-jobs/jA/placements": _rows() | {"asked": 1, "budget": 10}}
    stops: list[str] = []
    failing: list[str] = []

    def record_stop(route: Route) -> None:
        stops.append(route.request.url)
        route.fulfill(json={})

    def reread(route: Route) -> None:
        if failing:
            route.fulfill(status=503, json={"error": "考卷：這一次讀不到"})
        else:
            route.continue_()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.route(f"{url}/api/search-jobs/*/stop", record_stop)
        page.route(f"{url}/api/search-jobs/schemes/{NAME}", reread)
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#pr-stop")).to_be_visible()
        failing.append("on")
        page.evaluate("() => { window.reloadSearchScheme(); }")
        expect(page.locator("#scheme-message")).to_have_text("考卷：這一次讀不到")
        assert page.evaluate("() => window.searchSchemeName()") is None
        with page.expect_response(lambda response: response.url.endswith("/api/search-jobs/jA/stop")):  # 路由記下之後才回
            on_tab(page, "#pr-stop").click()
        assert [stop.removeprefix(url) for stop in stops] == ["/api/search-jobs/jA/stop"], "頁面還是甲，停止卻送不出去"
        expect(page.locator("#pr-note")).not_to_have_text("搜尋結果還在換成這一份方案的，等一下再按")
        assert watched.page_errors == []


@pytest.mark.parametrize("reading", ["held", "failed"])
def test_stop_does_not_fall_back_to_the_previous_scheme_while_another_is_read(
        browser: Browser, tmp_path: Path, reading: str) -> None:
    """包一複查 N1：甲那一場搜擺位中，下拉換成乙按「讀這份」，乙的方案資訊扣住不回（held）或回 503（failed）——
    頁面方案名字空著，但下拉已是乙，不准退回頁底追的甲；按頁底「停止」不准送出甲那一場的停止。"""
    data_dir = _data(tmp_path)
    document = json.loads(_scheme(data_dir).read_text(encoding="utf-8"))
    _scheme(data_dir, OTHER).write_text(json.dumps(document | {"scheme_id": OTHER}), encoding="utf-8")
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("jA", state="searching", stop=True)]},
                                  "/api/search-jobs/jA/placements": _rows() | {"asked": 1, "budget": 10}}
    stops: list[str] = []
    read: list[Route] = []

    def record_stop(route: Route) -> None:
        stops.append(route.request.url)
        route.fulfill(json={})

    def read_other(route: Route) -> None:
        read.append(route)
        if reading == "failed":
            route.fulfill(status=503, json={"error": "考卷：乙這一次讀不到"})
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.route(f"{url}/api/search-jobs/*/stop", record_stop)
        page.route(f"{url}/api/search-jobs/schemes/{OTHER}", read_other)
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#pr-stop")).to_be_visible()
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", OTHER)
        _until(page, read)
        if reading == "failed":
            expect(page.locator("#scheme-message")).to_have_text("考卷：乙這一次讀不到")
        assert page.evaluate("() => window.searchSchemeName()") is None
        on_tab(page, "#pr-stop").click()
        # stop() 在按下那一刻就決定送不送：先等拒收那一句出現，再看有沒有送出停止。
        expect(page.locator("#pr-note")).to_have_text("搜尋結果還在換成這一份方案的，等一下再按")
        assert stops == [], f"下拉已是乙，停止卻退回頁底追的甲、停到甲那一場：{stops}"
        assert watched.page_errors == []


def test_stop_after_rereading_the_same_scheme_failed_shows_the_stopped_state(browser: Browser, tmp_path: Path) -> None:
    """包一複查 L-a：甲那一場搜擺位中，重讀甲回 503、頁面方案名字一直空著；按頁底「停止」送出之後，
    頁底要照甲那一場停下的狀態重畫（停止鈕、搜擺位中的進度收起來），不准一直顯示搜擺位中。"""
    data_dir = _data(tmp_path)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("jA", state="searching", stop=True)]},
                                  "/api/search-jobs/jA/placements": _rows() | {"asked": 1, "budget": 10}}
    failing: list[str] = []

    def record_stop(route: Route) -> None:
        replies["/api/search-jobs"] = {"jobs": [_job("jA", state="stopped")]}  # 伺服器收下停止：那一場停了
        route.fulfill(json={})

    def reread(route: Route) -> None:
        if failing:
            route.fulfill(status=503, json={"error": "考卷：這一次讀不到"})
        else:
            route.continue_()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.route(f"{url}/api/search-jobs/*/stop", record_stop)
        page.route(f"{url}/api/search-jobs/schemes/{NAME}", reread)
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#pr-stop")).to_be_visible()
        failing.append("on")
        page.evaluate("() => { window.reloadSearchScheme(); }")
        expect(page.locator("#scheme-message")).to_have_text("考卷：這一次讀不到")
        with page.expect_request(lambda request: request.url.endswith("/api/search-jobs/jA/stop")):
            on_tab(page, "#pr-stop").click()
        expect(page.locator("#pr-stop")).to_be_hidden()
        expect(page.locator("#pr-progress")).to_be_hidden()
        assert watched.page_errors == []


def test_an_earlier_runs_chart_landing_late_does_not_replace_the_later_runs(browser: Browser, tmp_path: Path) -> None:
    """第 22a 條：第一場第 1 組的圖扣住；換成第二場（也選第 1 組）、它的圖先畫好；再放第一場的圖——畫面照樣是第二場的。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.0)
    replies: dict[str, object] = {
        "/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
        "/api/search-jobs/j2/placements": _rows(),
        "/api/search-jobs/j2/placements/0": {"curves": [], "reflections": {"error": "第二場那一組的圖"}, "placed": placed}}
    held: dict[str, list[Route]] = {"/api/search-jobs/j1/placements/0": []}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, held)
        page.goto(f"{url}/search-start?scheme={NAME}")
        first = _until(page, held["/api/search-jobs/j1/placements/0"])
        replies["/api/search-jobs"] = {"jobs": [_job("j2", created=2), _job("j1")]}
        page.evaluate("() => window.followPlacementSearch()")
        expect(page.locator("#pr-refl")).to_have_text("第二場那一組的圖")
        with page.expect_event("requestfinished", lambda request: request.url.endswith("/j1/placements/0")):
            first.fulfill(json={"curves": [], "reflections": {"error": "第一場那一組的圖"}, "placed": placed})
        # 晚到的舊圖「不准畫上去」：照對的做法頁面什麼都不變，沒有條件可等；留一小段讓頁面處理完那一份再讀定。
        page.wait_for_timeout(300)
        expect(page.locator("#pr-refl")).to_have_text("第二場那一組的圖")
        assert watched.page_errors == []


def test_an_older_follow_landing_late_does_not_bring_the_earlier_run_back(browser: Browser, tmp_path: Path) -> None:
    """第 21 條（02）：頁底第一次跟著搜尋清單（那時只有第一場）扣住；第二次跟到第二場、排名先畫好；
    再放第一次那份舊清單——頁底照樣是第二場的排名，不准換回第一場。"""
    data_dir = _data(tmp_path)
    detail = {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": _placed(data_dir, 0.0)}
    later_rows = {"trials": [[5, 0.9]], "rows": [{**cast(list[Record], _rows()["rows"])[0], "trial": 5, "total": 0.75}]}
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": detail, "/api/search-jobs/j2/placements": later_rows,
                                  "/api/search-jobs/j2/placements/5": detail}
    held: dict[str, list[Route]] = {}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, held)
        page.goto(f"{url}/search-start?scheme={NAME}")
        listed = page.locator("#pr-list")
        expect(listed).to_contain_text("0.25")
        held["/api/search-jobs"] = []
        page.evaluate("() => { window.followPlacementSearch(); }")
        _until(page, held["/api/search-jobs"])
        older = held.pop("/api/search-jobs")
        replies["/api/search-jobs"] = {"jobs": [_job("j2", created=2), _job("j1")]}
        page.evaluate("() => { window.followPlacementSearch(); }")
        expect(listed).to_contain_text("0.75")
        landed: list[str] = []
        page.on("requestfinished", lambda request: landed.append(request.url) if request.url.endswith("/api/search-jobs") else None)
        for route in older:
            route.fulfill(json={"jobs": [_job("j1")]})
        # 扣住的可能不只一個（整頁輪詢也打同一條），一個 expect_event 只等得到一個：照數量等，Python 這邊的計數沒有頁面條件可等。
        for _ in range(200):
            if len(landed) >= len(older):
                break
            page.wait_for_timeout(25)
        # 晚到的舊清單「不准換回去」：照對的做法頁面什麼都不變，沒有條件可等；留一小段讓頁面處理完那幾份再一次讀定。
        page.wait_for_timeout(400)
        # 一次讀定、不重試：整頁輪詢 5 秒後會看到第二場比較新、叫頁底換回去，重試的斷言會等到那時才綠，量不到舊的蓋上去那一段。
        shown = page.evaluate("() => [window.placementJobId(), document.getElementById('pr-list').textContent]")
        assert shown[0] == "j2" and "0.75" in shown[1], f"第一次那份舊清單晚到，頁底換回了第一場：{shown}"
        assert watched.page_errors == []
