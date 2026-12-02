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
        page.click("#load-scheme")
        old = _wait_held(page, held)
        _set_ear_height(data_dir, 1.61)
        _menu(page)
        page.click("#load-scheme")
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
        expect(page.locator("#form-block")).to_be_visible()
        page.locator("#more").evaluate("details => { details.open = true; }")
        page.fill("#wall-gap", "0.37")
        page.route(f"**/api/search-jobs/schemes/{NAME}", lambda route: route.abort())
        _menu(page)
        page.click("#load-scheme")
        expect(page.locator("#scheme-message")).to_contain_text("連不到網頁伺服器")
        page.unroute(f"**/api/search-jobs/schemes/{NAME}")
        _menu(page)
        page.click("#load-scheme")
        expect(page.locator("#scheme-message")).to_have_text(f"已重讀方案「{NAME}」；表單照你填的留著")
        expect(page.locator("#form-block")).to_be_visible()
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
        page.click("#load-scheme")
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
        expect(page.locator("#form-block")).to_be_visible()
        page.evaluate("() => { window.pendingSaves = () => new Promise(resolve => { window.releaseSave = resolve; }); }")
        page.click("#start")
        expect(page.locator("#start-message")).to_have_text("等右欄改的存好…")
        _menu(page)
        page.select_option("#scheme-pick", "other")
        page.click("#load-scheme")
        expect(page.locator("#scheme-message")).to_have_text("已讀方案「other」")
        expect(page.locator("#form-block")).to_be_visible()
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
        expect(page.locator("#form-block")).to_be_visible()
        _preview(page)
        expect(page.locator("#preview-block")).to_be_visible()
        _set_ear_height(data_dir, 1.61)
        page.click("#start")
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
        expect(page.locator("#job-select")).to_be_visible()
        page.route("**/api/search-jobs", lambda route: held.append(route) if route.request.method == "GET" else route.continue_())
        page.click("#start")
        _wait_held(page, held)
        assert len(launcher.launched) == 2
        sent: list[str] = []

        def record(request: Request) -> None:
            if request.method == "POST" and request.url.endswith("/select"):
                sent.append(request.url)
        page.on("request", record)
        page.click("#job-select")
        page.wait_for_timeout(300)
        assert len(sent) == 1 and f"/api/search-jobs/{done}/select" in sent[0], sent
        for route in held:
            route.continue_()
        assert watched.page_errors == []

