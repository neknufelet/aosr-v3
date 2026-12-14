"""02 開跑頁晚到的回覆與等待中的切換（Astra 往前補審第十批 #1130 的高風險，2026-12-02）：

- r1-4：連按兩次「讀這份方案」（同名），第一次的回覆晚到，不准把第二次讀到的新版房間蓋回舊的。
- r1-3：重讀先失敗再成功，剛才填的表單不准被清掉、換回上一場設定。
- r2-C：上一場設定還在路上時按「＋ 禁區」，回來後不准悄悄清掉剛加的那一塊（加不進去也算對）。
- r2-B：在 A 按開始、等右欄存檔的時候改讀 B，不准直接開跑 B。
- r1-1：檢查過設定之後，同名方案在別處被改存了，開跑不准拿新的那一份跑（要重新檢查）。
- r1-2：開跑之後畫面還停在上一跑時，按那一跑的按鈕要打到畫面上那一跑，不是剛開的那一跑。

資料全是考卷自己編的（``flow_project`` 那間假房間），不是哪一間真的房間。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import APIResponse, Browser, Request, Route, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, _folder, _jobs
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_browser import _data, _menu, _preview, _pretend_done, _rich_body, _wait_held


def _scheme_path(data_dir: Path, name: str = NAME) -> Path:
    return data_dir / "schemes" / f"{name}.json"


def _set_ear_height(data_dir: Path, height: float) -> None:
    """主位（main）那一點的耳高改成 ``height``：模擬別的分頁把同名方案改存了。"""
    path = _scheme_path(data_dir)
    document = json.loads(path.read_text(encoding="utf-8"))
    for point in document["receiver_set"]["points"]:
        if point["receiver_id"] == "main":
            point["position_m"][2] = height
    path.write_text(json.dumps(document), encoding="utf-8")


def test_an_older_read_of_the_same_scheme_landing_late_does_not_bring_the_old_room_back(browser: Browser, tmp_path: Path) -> None:
    """r1-4：第一次讀扣住，期間方案改存成耳高 1.61、第二次讀照常回來；再放第一次（舊的那一份）回來，畫面照樣是 1.61。"""
    data_dir = _data(tmp_path)
    _set_ear_height(data_dir, 1.13)
    held: list[Route] = []
    answers: list[APIResponse] = []

    def hold_first(route: Route) -> None:
        if held:
            route.continue_()
            return
        answers.append(route.fetch())  # 伺服器那一刻讀到的舊版（耳高 1.13），晚一點才交回頁面
        held.append(route)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#facts-list")).to_contain_text("高 1.13 公尺")
        page.route(f"**/api/search-jobs/schemes/{NAME}", hold_first)
        _menu(page)
        on_tab(page, "#load-scheme").click()
        old = _wait_held(page, held)
        _set_ear_height(data_dir, 1.61)
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#facts-list")).to_contain_text("高 1.61 公尺")
        with page.expect_response(f"**/api/search-jobs/schemes/{NAME}") as landed:
            old.fulfill(response=answers[0])
        landed.value.finished()
        page.wait_for_timeout(300)
        expect(page.locator("#facts-list")).to_contain_text("高 1.61 公尺")
        expect(page.locator("#ear-height")).to_have_value("1.61")
        assert watched.page_errors == []


def test_a_failed_reread_then_a_good_one_keeps_what_was_typed(browser: Browser, tmp_path: Path) -> None:
    """r1-3：讀好、填了離牆間隙 0.37；重讀一次斷線，再讀一次成功：0.37 還在，而且講「表單照你填的留著」，不換回預設。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(on_tab(page, "#form-block")).to_be_visible()
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#wall-gap").fill("0.37")
        page.route(f"**/api/search-jobs/schemes/{NAME}", lambda route: route.abort())
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_contain_text("連不到網頁伺服器")
        page.unroute(f"**/api/search-jobs/schemes/{NAME}")
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_have_text(f"已重讀方案「{NAME}」；表單照你填的留著")
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#wall-gap")).to_have_value("0.37")
        assert watched.page_errors == []


def test_a_keep_out_added_while_the_previous_search_is_on_its_way_is_not_dropped(browser: Browser, tmp_path: Path) -> None:
    """r2-C：同一份方案搜過（帶一塊禁區）；讀方案時上一場設定扣住，這時按「＋ 禁區」：放回來之後，按得下去的那一塊要還在
    （上一場那一塊加上剛加的）；按不下去也算對，那就只有上一場那一塊。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    job_id = cast(str, jobs.start(NAME, _rich_body())["job_id"])
    _folder(jobs, job_id)
    launcher.active.clear()
    held: list[Route] = []
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#scheme-pick")).to_have_value(NAME)
        page.route("**/api/search-jobs/previous", lambda route: held.append(route))
        _menu(page)
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#facts-list li")).not_to_have_count(0)
        route = _wait_held(page, held)
        button = page.locator("#add-keep-out")
        expect(button).to_be_disabled()  # 表單還收著：這時加的那一塊上一場設定回來就會被換掉，先不給按
        added = button.is_visible() and button.is_enabled()
        if added:
            button.click()
        route.continue_()
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        expect(page.locator("#keep-out .box-row")).to_have_count(2 if added else 1)
        assert watched.page_errors == []


def test_switching_scheme_while_start_waits_for_a_save_does_not_start_the_other_scheme(browser: Browser, tmp_path: Path) -> None:
    """r2-B：在 A 按開始，右欄的存檔還沒好；等的時候改讀 B。存好之後不准接著拿 B 開跑：一跑都不開、照講為什麼。"""
    data_dir = _data(tmp_path, "other")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(on_tab(page, "#form-block")).to_be_visible()
        page.evaluate("() => { window.pendingSaves = () => new Promise(resolve => { window.releaseSave = resolve; }); }")
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_have_text("等右欄改的存好…")
        _menu(page)
        on_tab(page, "#scheme-pick").select_option("other")
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_have_text("已讀方案「other」")
        expect(on_tab(page, "#form-block")).to_be_visible()
        page.evaluate("() => window.releaseSave(true)")
        expect(page.locator("#start-message")).to_contain_text("換讀了別份方案")
        page.wait_for_timeout(300)
        assert launcher.launched == []
        assert watched.page_errors == []


def test_a_scheme_saved_again_after_the_check_is_not_started_unchecked(browser: Browser, tmp_path: Path) -> None:
    """r1-1：檢查過設定之後，別的分頁把同名方案改存了（耳高 1.13 → 1.61）；按開始不准拿改過的那一份跑：一跑都不開，
    講方案在檢查之後改過、要重新檢查。"""
    data_dir = _data(tmp_path)
    _set_ear_height(data_dir, 1.13)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(on_tab(page, "#form-block")).to_be_visible()
        _preview(page)
        expect(on_tab(page, "#preview-block")).to_be_visible()
        _set_ear_height(data_dir, 1.61)
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_contain_text("檢查之後改過")
        assert launcher.launched == []
        # 擋下來之後頁面照新的那一份重讀（Fable 審第 1 條）：房間事實與耳高換成 1.61，再按一次跑的才是看得到的那一份。
        expect(page.locator("#facts-list")).to_contain_text("高 1.61 公尺")
        expect(page.locator("#ear-height")).to_have_value("1.61")
        assert watched.page_errors == []


def test_a_button_of_the_run_on_screen_acts_on_that_run_not_on_the_one_just_started(browser: Browser, tmp_path: Path) -> None:
    """r1-2：看著做完的那一跑（B），在同一頁開跑 A；清單還沒更新（畫面還是 B）時按 B 的「放進結果清單」：
    送出去的要是 B，不是剛開的 A。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    done = cast(str, jobs.start(NAME, _rich_body())["job_id"])
    folder = _folder(jobs, done)
    (folder / "stop").touch()  # _pretend_done 收的是停過的那一跑：先放兩個停止記號再換成做完
    (folder / "refine-stop").touch()
    _pretend_done(data_dir, launcher, jobs, done, folder)
    held: list[Route] = []
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}&job={done}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        expect(on_tab(page, "#job-select")).to_be_visible()
        page.route("**/api/search-jobs", lambda route: held.append(route) if route.request.method == "GET" else route.continue_())
        on_tab(page, "#start").click()
        _wait_held(page, held)
        assert len(launcher.launched) == 2
        sent: list[str] = []

        def record(request: Request) -> None:
            if request.method == "POST" and request.url.endswith("/select"):
                sent.append(request.url)
        page.on("request", record)
        on_tab(page, "#job-select").click()
        page.wait_for_timeout(300)
        assert len(sent) == 1 and f"/api/search-jobs/{done}/select" in sent[0], sent
        for route in held:
            route.continue_()
        assert watched.page_errors == []



def test_a_newer_run_whose_list_cannot_be_read_does_not_offer_the_older_runs_placement(browser: Browser, tmp_path: Path) -> None:
    """Astra 補審第九批 #1137 r2-N1：同一份方案跑了 A、又跑了 B；B 的擺位清單一直讀不到（503）。修前畫面留著 A 的排名，
    按「用第 1 組，下一步」把 A 的座標寫進方案。現在換成 B 就不再畫 A 的，按了也不寫。搜尋端點換成假的回覆（只考這一段）。"""
    data_dir = _data(tmp_path)
    path = _scheme_path(data_dir)
    document = json.loads(path.read_text(encoding="utf-8"))
    before = path.read_bytes()
    moved = {key: {**point, "x": round(point["x"] + 0.1, 6)} for key, point in document["speakers"].items()}
    placed = {"speakers": moved, "receivers": {point["receiver_id"]: point["position_m"] for point in document["receiver_set"]["points"]},
              "primary_m": document["receiver_set"]["points"][0]["position_m"], "furniture": [], "front_wall": "x0"}
    older = {"job_id": "j1", "scheme_id": NAME, "stage_one": False, "created_at": 1, "state": "done", "search_id": "s1", "actions": {}}
    replies: dict[str, object] = {
        "/api/search-jobs": {"jobs": [older]},
        "/api/search-jobs/j1/placements": {"trials": [[0, 0.5]], "rows": [
            {"trial": 0, "total": 0.25, "params": {"front_distance": 1.0, "spacing": 2.0, "listening_distance": 3.0},
             "ripple_db": 1.0, "seats_db": 1.0, "reflection_db": -12.0}]},
        "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed},
    }
    failing = {"/api/search-jobs/j2/placements"}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page

        def answer(route: Route) -> None:
            key = route.request.url.removeprefix(url).split("?")[0]
            if route.request.method == "GET" and key in failing:
                route.fulfill(status=503, json={"error": "考卷：清單讀不到"})
            elif route.request.method == "GET" and key in replies:
                route.fulfill(json=replies[key])
            else:
                route.continue_()

        page.route(f"{url}/api/search-jobs**", answer)
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        replies["/api/search-jobs"] = {"jobs": [{**older, "job_id": "j2", "created_at": 2, "search_id": "s2"}, older]}
        with page.expect_response(f"{url}/api/search-jobs/j2/placements"):
            page.evaluate("() => window.followPlacementSearch()")
        page.wait_for_timeout(300)
        if go.is_visible() and go.get_attribute("aria-disabled") != "true":
            go.click()
            page.wait_for_timeout(500)
        assert path.read_bytes() == before, "B 的清單讀不到，卻把 A 那一組的座標寫進了方案"
        expect(page.locator("#placement-result")).to_be_hidden()
        expect(go).to_have_attribute("aria-disabled", "true")
        assert watched.page_errors == []


def test_a_scheme_saved_elsewhere_before_the_first_check_is_not_started_unseen(browser: Browser, tmp_path: Path) -> None:
    """逐塊審主線第一步 #4（兩輪）：頁面讀進來的是耳高 1.13；還沒檢查過，別的分頁把同名方案改存成 1.61；直接按橘鈕。
    修前按鈕先檢查、拿到的是伺服器現在那一版，接著就用它開跑：跑的是畫面上從沒出現過的 1.61。檢查的版本跟頁面讀進來的
    那一版對不上就不開跑，照新的那一份重讀、講清楚，看過再按一次。"""
    data_dir = _data(tmp_path)
    _set_ear_height(data_dir, 1.13)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#ear-height")).to_have_value("1.13")
        _set_ear_height(data_dir, 1.61)
        on_tab(page, "#start").click()
        expect(page.locator("#facts-list")).to_contain_text("高 1.61 公尺")
        expect(page.locator("#form-message")).to_contain_text("讀進來之後改存過")
        assert launcher.launched == []
        assert watched.page_errors == []


def test_a_finished_run_on_screen_gives_way_to_a_newer_run_started_in_another_tab(browser: Browser, tmp_path: Path) -> None:
    """逐塊審主線第一步 #8（兩輪）：畫面停在做完的 A（頁底「用第 1 組」可以按）；另一個分頁對同一份方案開了 B。修前頁面
    做完就不再追擺位清單：整頁輪詢看得到 B，頁底仍是 A 的那一組，按下去把舊場的座標寫進方案。換成 B 之後頁底照 B 現在的
    狀態（搜擺位中、不給按）。搜尋端點換成假的回覆（只考這一段）。"""
    data_dir = _data(tmp_path)
    document = json.loads(_scheme_path(data_dir).read_text(encoding="utf-8"))
    placed = {"speakers": document["speakers"],
              "receivers": {point["receiver_id"]: point["position_m"] for point in document["receiver_set"]["points"]},
              "primary_m": document["receiver_set"]["points"][0]["position_m"], "furniture": [], "front_wall": "x0"}
    older = {"job_id": "j1", "scheme_id": NAME, "stage_one": False, "created_at": 1, "state": "done", "search_id": "s1", "actions": {}}
    replies: dict[str, object] = {
        "/api/search-jobs": {"jobs": [older]},
        "/api/search-jobs/j1/placements": {"trials": [[0, 0.5]], "rows": [
            {"trial": 0, "total": 0.25, "params": {"front_distance": 1.0, "spacing": 2.0, "listening_distance": 3.0},
             "ripple_db": 1.0, "seats_db": 1.0, "reflection_db": -12.0}]},
        "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed},
        "/api/search-jobs/j2/placements": {"trials": [], "rows": [], "asked": 0, "budget": 10},
    }
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page

        def answer(route: Route) -> None:
            key = route.request.url.removeprefix(url).split("?")[0]
            if route.request.method == "GET" and key in replies:
                route.fulfill(json=replies[key])
            else:
                route.continue_()

        page.route(f"{url}/api/search-jobs**", answer)
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        newer = {**older, "job_id": "j2", "created_at": 2, "state": "running", "search_id": "s2", "actions": {"stop": True}}
        replies["/api/search-jobs"] = {"jobs": [newer, older]}
        with page.expect_response(f"{url}/api/search-jobs/j2/placements"):
            page.clock.run_for(6000)  # 整頁每 5 秒輪詢一次清單
        expect(go).to_have_attribute("aria-disabled", "true")
        assert watched.page_errors == []
