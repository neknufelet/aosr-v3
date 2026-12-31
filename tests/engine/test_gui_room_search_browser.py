"""01 頁底搜房型（#1342 設計稿 v50 起）真網頁：按鈕跟著有沒有範圍換字、開跑送的設定、搜房型結果點一間 3D 與頻響一起換、
「用第 N 間到 02」把那一間填回表單存好再去 02（不再帶範圍）。

細算完的那一場用考卷的假計算建（test_stage_one_shortlist 的 _finished），答案照考卷自己讀的細算結果檔。"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Page, Request, Route, expect

from aosr.search.store import SearchStore, refine_result_name
from tests.engine._input_step import in_step, show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _ready, _reopen, _room, _write
from tests.engine.test_stage_one_shortlist import _finished

JOB = "9" * 32


def _finished_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> Path:
    """一場細算完的搜房型，掛在 ROOM 這一份方案底下（網頁的工作檔照 search_jobs.py 的格式）。"""
    store = _finished(tmp_path / "work", monkeypatch, budget=8, top_n=5)
    target = data_dir / "searches" / store.path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(store.path), str(target))
    job = data_dir / "search-jobs" / JOB
    (job / "steps").mkdir(parents=True)
    (job / "job.json").write_text(json.dumps({"schema_version": "aosr.gui.search_job.v1", "job_id": JOB, "scheme_id": ROOM,
                                              "created_at": time.time(), "stage_one": True, "steps": []}), encoding="utf-8")
    (job / "search.id").write_text(store.path.name + "\n", encoding="utf-8")
    # 開跑那一刻方案的耳高就是那一場的耳高（room_search_settings 照方案填）：方案這一份對齊那一場，像真的從這一份開跑。
    path = data_dir / "schemes" / f"{ROOM}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    points = document["receiver_set"]["points"]
    lift = store.settings.layout.ear_height_m - next(point for point in points if point["role"] == "primary")["position_m"][2]
    for point in points:
        point["position_m"][2] += lift
    path.write_text(json.dumps(document), encoding="utf-8")
    return target


def _top(folder: Path) -> list[int]:
    raw = json.loads((folder / "stage_one_refine.json").read_bytes())
    ranks = {seat["trial_number"]: seat["refine_rank"] for seat in raw["results"]}
    return sorted((seat["trial_number"] for seat in raw["selection"]["candidates"] if "top_n" in seat["roles"]),
                  key=lambda number: ranks[number])


def _opened_and_checked(page: Page) -> None:
    """打開 ROOM，等到打開那一次自己的平面圖檢查也回來、頂條記下了才放手（``_opened`` 只等到頁面解鎖）。
    解鎖之後頁面還要先讀完開門方向（``/view``）才問這一次檢查（app.js 的 openScheme）；伺服器慢時這一次會夾進後面的動作：
    換模式那一題把它當成換模式問的那一次壓住，號碼就差兩號（雲端 8≠6，#1951）。
    開頁時同一份已經開過一次，所以要連方案物件也換了新的才算，不會拿按下去之前的舊記號放行。"""
    _ready(page)
    before = page.evaluate_handle("scheme")
    _opened(page, ROOM)
    page.wait_for_function("before => scheme !== before && planShownFor.scheme === scheme && planShownFor.revision === editRevision",
                           arg=before)


def test_button_follows_the_range_and_sends_the_whole_room_search(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")  # 範圍格在右欄「房間」那一頁（12-05 分頁）
        go, budget = page.locator("#room-search"), page.locator("#room-search-budget")
        expect(go).to_have_text("計算目前設定")
        expect(budget).to_be_hidden()
        page.locator("#room-max-Lx").fill("8.5")
        expect(go).to_have_text("確認，開始搜房型")
        expect(budget).to_have_value("150")  # 進階參數清單的預設
        eta = page.locator("#room-search-eta")
        expect(eta).to_have_text("約 2 小時")  # 150 × 0.75 分鐘（#2235）
        expect(eta).to_have_attribute("title", "依單張顯卡估計，含最後細算；房間越大越久，改用處理器會明顯更慢")
        budget.fill("50")
        expect(eta).to_have_text("約 40 分鐘")
        sent: list[object] = []

        def fake(route: Route) -> None:
            sent.append(json.loads(route.request.post_data or "null"))
            route.fulfill(status=409, content_type="application/json", body=json.dumps({"error": "考卷攔下：不真的開跑"}))

        page.route("**/room-search", fake)
        go.click()
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert sent == [{"room_range": {"Lx": {"low": 7, "high": 8.5}}, "budget": 50, "seat_rear_min_m": 1}]  # 座位離後牆至少的預設（#1414）
        assert watched.page_errors == []
        assert all("409" in text for text in watched.console_errors), watched.console_errors  # 只有考卷攔下的那一次


def test_results_strip_switches_3d_and_curve_and_adopts_the_room(tmp_path: Path, browser: Browser,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    folder = _finished_job(tmp_path, monkeypatch, data)
    top = _top(folder)
    rooms = [json.loads((folder / refine_result_name(number)).read_bytes())["scheme"]["scene"]["room_m"] for number in top]
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        rows = page.locator("#room-search-list button")
        expect(rows).to_have_count(len(top))
        expect(rows.nth(0)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#room-search-result svg")).to_have_count(1)  # 只畫兩支一起那一張（左右聲道那張重複，老闆 12-05）
        expect(page.locator("#room-search-seats svg polygon.band")).to_have_count(1)
        rows.nth(1).click()
        expect(rows.nth(1)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#to-step-02")).to_have_text("用第 2 間到 02")
        assert page.evaluate("window.room3dScheme().scene.room_m") == rooms[1]
        rows.nth(0).click()
        chosen = page.evaluate("window.room3dScheme().scene.room_m")
        with page.expect_request(lambda request: "/search-start?" in request.url) as went:
            page.locator("#to-step-02").click()
        assert "Lx" not in parse_qs(urlsplit(went.value.url).query)  # 房間定了：不再帶範圍去 02
        stored = json.loads((data / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert stored["scene"]["room_m"] == pytest.approx(chosen)
        _assert_quiet(watched)


def test_rooms_found_for_another_mode_are_not_written_back_after_the_mode_changed(
        tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 審 #1557 第 1 條：搜完再換模式（耳高換了），「用第 1 間到 02」不准把舊模式的座位與耳高存回方案、不去 02。"""
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    folder = _finished_job(tmp_path, monkeypatch, data)
    searched = SearchStore.open(folder).settings.layout.ear_height_m
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened_and_checked(page)
        expect(page.locator("#room-search-list button")).to_have_count(len(_top(folder)))
        other = "listening" if searched != 1.05 else "working"
        with page.expect_response(lambda response: response.url.endswith("/api/input-edit")):
            in_step(page, f"#shortcut-{other}").click()
        expect(page.locator(f"#shortcut-{other}")).to_have_attribute("aria-pressed", "true")
        page.wait_for_function("!inputBusy")
        # 換模式那一下改完表單就放開，接著才問平面圖，回來寫「檢查通過」：伺服器慢時這一句晚到，蓋掉下面按下去那一句。
        # 先等頂條記的那一次檢查對上現在這一次改動再按（跟 test_gui_furniture_plan_edit_browser.py 轉一下那一處同一個等法）。
        # 上一行 !inputBusy 不能拿掉：要先等換模式改完表單，這一行才不會拿換之前那一次的記號就放行。
        page.wait_for_function("planShownFor.scheme === scheme && planShownFor.revision === editRevision")
        page.locator("#to-step-02").click()
        expect(page.locator("#messages")).to_contain_text("這幾間是照另一個模式搜的")
        assert "/search-start" not in page.url
        page.wait_for_function("!inputBusy")
        # 表單留在換過的模式（耳高照那個模式），沒有被那一間的座位蓋回去。
        assert page.evaluate("collect().receiver_set.points.find((point) => point.role === 'primary').position_m[2]") != searched
        _assert_quiet(watched)


def test_a_late_check_from_the_mode_change_does_not_cover_the_warning(
        tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    """換模式那一下問的平面圖檢查晚回來（伺服器慢）：不能把之後按「用第 1 間到 02」寫的警告蓋成「檢查通過」。
    頂條照樣記那一次檢查（檢查本身照收），只是訊息列不拿舊的回話蓋掉它出發之後才寫的那一句。"""
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    folder = _finished_job(tmp_path, monkeypatch, data)
    searched = SearchStore.open(folder).settings.layout.ear_height_m
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened_and_checked(page)
        expect(page.locator("#room-search-list button")).to_have_count(len(_top(folder)))
        other = "listening" if searched != 1.05 else "working"
        held: list[Route] = []
        # 只壓表單那一份的檢查：換模式也換了家具，圖上那一間（搜出來的第 1 間）照新家具重排也會問 /api/plan，那一次不壓。
        form_room = page.evaluate("scheme.scene.room_m")
        assert form_room != page.evaluate("window.room3dScheme().scene.room_m")

        def form_check(request: Request) -> bool:
            return request.url.endswith("/api/plan") and json.loads(request.post_data or "{}")["scene"]["room_m"] == form_room

        def hold_first(route: Route) -> None:
            if held or not form_check(route.request):
                route.continue_()
            else:
                held.append(route)

        page.route("**/api/plan", hold_first)
        with page.expect_request(form_check):
            in_step(page, f"#shortcut-{other}").click()
        # 壓著那一次是第幾號（refreshPlan 開頭取的 planSeq）：它一送出就記，之後換模式自己要是又問一次也抓得到。
        # 回來時比這一把，不是最新就整筆丟掉。
        turn = page.evaluate("planSeq")
        expect(page.locator(f"#shortcut-{other}")).to_have_attribute("aria-pressed", "true")
        page.wait_for_function("!inputBusy")
        assert len(held) == 1
        # 壓到的要是換模式問的那一次（耳高已經是新模式的），不是更早的動作晚送出來的。
        points = json.loads(held[0].request.post_data or "{}")["receiver_set"]["points"]
        assert next(point for point in points if point["role"] == "primary")["position_m"][2] != pytest.approx(searched)
        page.locator("#to-step-02").click()
        warning = "這幾間是照另一個模式搜的"
        expect(page.locator("#messages")).to_contain_text(warning)
        shown = "planShownFor.scheme === scheme && planShownFor.revision === editRevision"
        assert not page.evaluate(shown), "頂條要還在等換模式那一次檢查，下面等的才是它晚回來那一下"
        # 中間要是又取了一次號（又問了一次檢查），壓著那一次就不是最新、回來整筆丟掉，下面幾行會沒考到就過。
        # 比號碼、不數請求：自動存檔每秒那一下存之前也問 /api/plan（autosavePlanCheck），它不取號、不動頂條，
        # 落在這段空檔裡是運氣（雲端 #1637 shard-d 數到 2），不是壓著那一次被作廢。
        assert page.evaluate("planSeq") == turn
        with page.expect_response(lambda response: form_check(response.request)):
            held[0].continue_()
        page.wait_for_function(shown)
        assert warning in page.locator("#messages").inner_text()
        assert page.locator("#check-state").get_attribute("data-kind") != "pending"
        assert "/search-start" not in page.url
        _assert_quiet(watched)


def test_adopting_a_room_whose_surrounding_point_comes_before_the_main_seat(
        tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 審第二步第 1 組 2-06（＝第一步第 19 條）：「用第 N 間到 02」照那一間座位點的順序一格一格填；周圍點排在
    主位前面時，先填進去的周圍點照舊主位記了位移，主位填進去又把它整個平移一次，存進方案的周圍點不是那一間的
    （審查例：那一間 3.1，表單變 4.1）。伺服器回的清單由考卷把每一間的座位點改成表單的兩個代號、周圍點排前面
    （周圍點離主位的位移跟表單一樣，只有主位換到那一間的主位），其餘照真的那一場。"""
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    folder = _finished_job(tmp_path, monkeypatch, data)
    wanted: dict[str, list[float]] = {}

    def side_first(route: Route) -> None:
        reply = route.fetch()
        listed = reply.json()
        for row in listed["rooms"]:
            if "placed" in row:
                main = row["placed"]["primary_m"]
                row["placed"]["receivers"] = {"side": [main[0] + .1, main[1], main[2]], "main": main}
        wanted.update(listed["rooms"][0]["placed"]["receivers"])
        route.fulfill(response=reply, json=listed)

    top = _top(folder)
    assert len(top) >= 1, "那一場要有細算的候選房，清單按鈕數才不會是 0 == 0 混過"
    rooms = f"**/api/search-jobs/{JOB}/rooms"
    with _serve(data) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        # 開頁（_open 的 goto）時已經打開最近存的那一份（就是 ROOM），房型清單在那一下就讀完了；之後再開同一份
        # 不會重讀（room_search.js 的 renderRoomSearch 只在換方案時追那一場）。所以先掛攔截再整頁重開，清單才會經過 side_first。
        page.route(rooms, side_first)
        _reopen(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(len(top))
        assert list(wanted) == ["side", "main"]
        form = page.evaluate("collect().receiver_set.points.find((point) => point.role === 'primary').position_m")
        assert form != pytest.approx(wanted["main"])  # 那一間的主位跟表單上的不同，周圍點才會被多搬一次
        # 02 的頂列（search_source.js）也讀同一份房型清單：走之前拿掉攔截，免得關頁時 side_first 的 route.fetch 還在路上。
        # side_first 沒有扣著任何請求（每一個都當場回），不用先放行。
        page.unroute(rooms)
        with page.expect_request(lambda request: "/search-start?" in request.url):
            page.locator("#to-step-02").click()
        stored = json.loads((data / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        points = {point["receiver_id"]: point["position_m"] for point in stored["receiver_set"]["points"]}
        assert points == {key: pytest.approx(value) for key, value in wanted.items()}
        _assert_quiet(watched)


def test_confirming_the_fixed_room_again_while_it_runs_starts_nothing_new(tmp_path: Path, browser: Browser) -> None:
    """Astra 審第二步第 1 組 2-29：三邊都固定時 01 的「計算目前設定」按的是頁底那顆一般計算鈕（算著時藏起來、沒停用）；
    第一次開算之後、還在算時再按一次，修前又開一筆同一份的計算。還在算就講一句，不再開。"""
    script = tmp_path / "sleep-runner.py"
    script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    data = tmp_path / "data"
    _write(data, _room(ROOM))
    posted: list[str] = []
    headers = {"Content-Type": "application/json"}
    with _serve(data, (sys.executable, str(script))) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.on("request", lambda request: posted.append(request.url)
                if request.method == "POST" and request.url == f"{base}/api/runs" else None)
        try:
            _opened(page, ROOM)
            go = page.locator("#room-search")
            expect(go).to_have_text("計算目前設定")
            go.click()
            page.wait_for_function("Boolean(formRunning())")
            go.click()
            expect(page.locator("#messages")).to_contain_text("這一次沒有再開")
            assert len(posted) == 1
            _assert_quiet(watched)
        finally:
            for state in page.request.get(f"{base}/api/runs").json()["running"]:
                page.request.post(f"{base}/api/runs/{state['run_id']}/stop", data="{}", headers=headers)
