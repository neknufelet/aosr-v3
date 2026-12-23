"""第三階段頁先準備那一格的晚到回覆（Astra 往前補審第九批 #1143 r2-N1、第十批 #1126 r1-1、r2-新1、r2-新2；#1742 改由按「開始挑材料」先準備）：

- 1126 r1-1：甲填 99 按開始、開建回覆還在路上就換到乙、乙填 777；甲回覆晚到，不准把乙的預算格換成甲的數字、鎖住。
- 1143 r2-N1：看著甲在準備換到沒建過替身的乙：左欄忙碌行寫明是甲在準備，乙的預算格放開、是乙自己的預設，不是甲的 99。
- 1126 r2-新1：甲那一份的舊輪詢回覆晚到（乙已經開始準備了），畫面照樣是乙在準備、按停止停的是乙。
- 1126 r2-新2：同一份準備已經結束，較早送出的輪詢回覆（還寫著準備中）晚到，不准倒回準備中、鎖住預算格。
- 審查回合：開始先準備的回覆扣住、同一份方案重讀一次；回覆晚到照樣跟著它、顯示停止鈕並鎖預算格。
- 雲端 #1521 shard-c：開建前送出的建模預設回覆，在開建之後才到，不准把畫面換回上一份、收掉新那一份的停止鈕。
- #1468：結果檔的略過說明由 API 照實回傳，失敗時左欄顯示白話原因且細節區有收起的輸出最後幾行。

資料全是考卷自己編的（``_axis_scheme`` 那間假房間）。"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, Response, Route, expect

from aosr.gradient.surrogate_files import RESULT_FILE, holdout_skip_text, holdout_summary
from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX
from aosr.gui.surrogate_slots import SLOTS_DIR
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _data, _installed, _serve, _tick
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher
from tests.engine.test_gui_gradient_switch_browser import ONE_ZONE, SECOND, _add_scheme, _flush, _switch
from tests.engine.test_surrogate_build_ranges import COMPUTABLE, SKIPPED


def _wait(page: Page, held: list[Route]) -> Route:
    for _ in range(200):
        if held:
            return held[0]
        page.wait_for_timeout(25)
    raise AssertionError("沒有扣到那一個請求")


def _until_prepare_settles(page: Page, url: str) -> str | None:
    """等伺服器那一筆準備離開「準備中」（接續開跑做完，或寫明失敗）再推輪詢，照伺服器的狀態等、不照時間等。

    建好的替身由讀狀態的那一次請求（或每秒巡一次的背景監看）接續開跑，開跑做完才回；本機量到推那一格輪詢後
    ``/api/gradient/jobs`` 3.1 秒才回來，畫面「開跑前核對中」緊接著出來，慢機一慢就超過 ``expect`` 的 5 秒
    （#2001 雲端：``#job-state`` 5 秒內還是空的）。先在這裡等開跑做完，``expect`` 只量頁面讀到之後畫出來那一段。
    這裡讀狀態本身也會讓伺服器照檔案接續；沒等到就是伺服器 30 秒還沒開完，照實紅。
    接續開跑了就回那一跑的代號；準備失敗沒有那一跑，回 ``None``。"""
    deadline = time.monotonic() + 30
    while True:
        reply = page.request.get(f"{url}/api/gradient/jobs")
        assert reply.ok, reply.text()
        prepare = reply.json().get("prepare")
        if prepare is None or prepare["state"] != "preparing":
            return str(prepare["job_id"]) if prepare is not None and prepare["state"] == "started" else None
        if time.monotonic() > deadline:
            raise AssertionError(f"伺服器 30 秒內還在準備：{prepare}")
        page.wait_for_timeout(25)


def _poll_page(page: Page) -> None:
    """推一格頁面輪詢，等它讀到工作清單（準備的狀態跟著清單回來）再往下。"""
    with page.expect_response(lambda response: response.request.method == "GET"
                              and urlsplit(response.url).path == "/api/gradient/jobs") as listed:
        _tick(page)
    listed.value.finished()


def _poll_page_to_job(page: Page, job_id: str) -> None:
    """推一格輪詢，等頁面問完這一跑：單筆那一塊要 ``jobs/{id}`` 與 ``runs/{id}/detail`` 都回來才畫（gradient.js 的 refreshJob），
    清單先到不算（頁首也會問同一份清單，#2065）。兩個等待在推之前就掛好。"""
    def asked(path: str) -> Callable[[Response], bool]:
        return lambda response: response.request.method == "GET" and urlsplit(response.url).path == path
    with page.expect_response(asked(f"/api/gradient/jobs/{job_id}")) as view, \
            page.expect_response(asked(f"/api/gradient/runs/{job_id}/detail")) as detail:
        _poll_page(page)
    for reply in (view.value, detail.value):
        assert reply.ok, (reply.status, reply.url)
        assert reply.body(), reply.url  # 等到整份收完；中途斷掉會丟錯


def _build_path(unit: str) -> str:
    return f"/api/gradient/surrogates/{unit.removeprefix(BUILD_UNIT_PREFIX)}"


def _open_advanced(page: Page) -> None:
    if page.locator("#run-options").get_attribute("open") is None:
        page.locator("#run-options summary").click()


def _typed(page: Page, value: str) -> None:
    _open_advanced(page)
    page.locator("#max-full-solves").fill(value)


def _fail_build(data_dir: Path, launcher: FakeLauncher, unit: str) -> None:
    """假裝建替身以失敗結束（不放進格子、不自動開搜尋）。"""
    from aosr.gui import gradient_exec

    build_id = unit.removeprefix(BUILD_UNIT_PREFIX)
    gradient_exec.write_exit(data_dir / SLOTS_DIR / "builds" / build_id / "steps" / "0.exit.json",
                             gradient_exec.StepExit(exit_code=1, error=None, finished_at=1.0))
    launcher.active.discard(unit)


def test_fail_build_records_exit_before_launcher_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """伺服器看到服務已停時，離開碼檔必須已經存在。"""
    from aosr.gui import gradient_exec

    launcher = FakeLauncher()
    unit = f"{BUILD_UNIT_PREFIX}example"
    launcher.active.add(unit)
    exit_path = tmp_path / SLOTS_DIR / "builds" / "example" / "steps" / "0.exit.json"
    exit_path.parent.mkdir(parents=True)
    write_exit = gradient_exec.write_exit

    def record_exit(path: Path, step: gradient_exec.StepExit) -> None:
        assert launcher.is_active(unit), "服務已消失，伺服器可能把失敗誤判成中斷"
        write_exit(path, step)

    monkeypatch.setattr(gradient_exec, "write_exit", record_exit)
    _fail_build(tmp_path, launcher, unit)
    assert exit_path.is_file()
    assert not launcher.is_active(unit)


def _defaults_path(name: str) -> str:
    return f"/api/gradient/schemes/{name}/surrogate/plan"


# #1817：頁內攔住某一份的建模預設回覆（伺服器已經回了，頁面先拿不到），等到預算格拿到焦點才交給頁面。
# Playwright 的 fill 對數字格分兩步：頁內「全選＋焦點」一段同步跑完，再另外送一次插字；焦點事件放行的回覆
# 在那一段跑完、插字送到之前就落地，等於重演雲端那一次「預設剛好落在 fill 兩步中間」。
# 回覆整份讀進頁內、扣住時設 window.__defaultsHeld；也可以用 window.__landDefaults() 明講放行。
# 回給頁面的只有頁面 api() 讀的 ok、status、json()。
_LAND_DEFAULTS_AT_BUDGET_FOCUS = """(path) => {
  const realFetch = window.fetch.bind(window);
  let land;
  const gate = new Promise((resolve) => { land = resolve; });
  window.__landDefaults = () => land();
  document.getElementById("max-full-solves").addEventListener("focus", () => land(), {once: true});
  window.fetch = async (input, init) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    if (url.pathname !== path) return realFetch(input, init);
    const reply = await realFetch(input, init);
    const data = await reply.json();
    window.__defaultsHeld = true;
    await gate;
    return {ok: reply.ok, status: reply.status, json: async () => data};
  };
}"""


@pytest.mark.parametrize("defaults_land", ["as_served", "at_budget_focus"])
def test_a_build_reply_landing_after_a_switch_does_not_take_over_the_other_schemes_budget(
    browser: Browser, tmp_path: Path, defaults_land: str,
) -> None:
    """1126 r1-1：甲填 99 按開始先準備，回覆扣住；換到乙、乙填 777；放甲的回覆回來：乙那一格還是 777、沒被鎖。
    #1817 ``at_budget_focus``：乙的建模預設晚到、剛好在填 777 拿到焦點那一刻落地（雲端 1000777 那一次）。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        _typed(page, "99")
        held: list[Route] = []
        page.route(f"**/api/gradient/schemes/{NAME}/start*", lambda route: held.append(route), times=1)
        page.locator("#start").click()
        route = _wait(page, held)
        if defaults_land == "at_budget_focus":
            page.evaluate(_LAND_DEFAULTS_AT_BUDGET_FOCUS, _defaults_path(SECOND))
        with page.expect_response(lambda response: urlsplit(response.url).path == _defaults_path(SECOND)) as served:
            _switch(page, SECOND)
        if defaults_land == "at_budget_focus":
            # 排程的一部分（不是修法）：回覆要先到頁內被扣住，焦點那一刻才有東西可落地；
            # 沒等這一步時回覆偶爾晚於整個 fill 才到，就重演不到（第一次三跑有一次綠）。
            page.wait_for_function("() => window.__defaultsHeld === true")
        expect(page.locator("#start")).to_be_enabled()
        # #1817 修法：開始鈕在乙的開跑選項回來時就放開（gradient.js readPlan 的 showPreview），乙的建模預設是之後另一個請求
        # （loadSurrogateDefaults），落地時把空的預算格填上預設；fill 對數字格分「全選＋焦點」與「插字」兩步，
        # 預設落在中間就變 1000777。先等乙自己的預設真的寫進格子再填。扣住那一組由考卷扮演網路先放行。
        if defaults_land == "at_budget_focus":
            page.evaluate("() => window.__landDefaults()")
        _open_advanced(page)
        expect(page.locator("#max-full-solves")).to_have_value(str(served.value.json()["defaults"]["max_full_solves"]))
        _typed(page, "777")
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/start") as event:
            route.continue_()
        event.value.finished()
        _flush(page)
        expect(page.locator("#max-full-solves")).to_have_value("777")
        expect(page.locator("#max-full-solves")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_switching_to_a_scheme_without_a_build_names_whose_build_is_still_shown(browser: Browser, tmp_path: Path) -> None:
    """1143 r2-N1：甲填 99 開準備、進度與停止鈕在；換到沒建過替身的乙：左欄忙碌行寫明是甲正在先準備，
    乙的預算格放開、是乙自己的預設，不是甲的 99。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        _typed(page, "99")
        page.locator("#start").click()
        expect(page.locator("#stop-prepare")).to_be_visible()
        expect(page.locator("#max-full-solves")).to_be_disabled()
        _switch(page, SECOND)
        _tick(page)
        _flush(page)
        expect(page.locator("#busy-line")).to_contain_text(f"「{NAME}」正在先準備資料")
        _open_advanced(page)
        expect(page.locator("#max-full-solves")).to_be_enabled()
        expect(page.locator("#max-full-solves")).not_to_have_value("99")
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_old_poll_reply_of_the_last_build_does_not_point_the_stop_button_elsewhere(browser: Browser, tmp_path: Path) -> None:
    """1126 r2-新1：甲開準備；輪詢 /api/gradient/jobs 的那一次扣住（回的是甲準備中）；甲失敗結束後換到乙、乙開準備；
    放甲那一次舊回覆回來：畫面上照樣是乙在準備，按停止停的是乙。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        _typed(page, "99")
        page.locator("#start").click()
        expect(page.locator("#stop-prepare")).to_be_visible()
        first = launcher.launched[-1][0]
        held: list[Route] = []
        answers = []

        def hold(route: Route) -> None:
            answers.append(route.fetch())
            held.append(route)
        page.route("**/api/gradient/jobs", hold, times=1)
        _tick(page)
        route = _wait(page, held)
        _fail_build(data_dir, launcher, first)
        _switch(page, SECOND)
        _tick(page)
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#stop-prepare")).to_be_visible()
        second = launcher.launched[-1][0]
        assert second != first
        route.fulfill(response=answers[0])
        _flush(page)
        _flush(page)
        expect(page.locator("#stop-prepare")).to_be_visible()
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == "/api/gradient/prepare/stop") as stop_reply:
            page.locator("#stop-prepare").click()
        assert stop_reply.value.ok, stop_reply.value.text()
        sent_stop = json.loads(stop_reply.value.request.post_data or "{}")
        assert sent_stop == {"build_id": second.removeprefix(BUILD_UNIT_PREFIX)}
        _flush(page)
        assert launcher.stopped == [second]
        _clean(page, watched.page_errors + watched.console_errors)


def test_stale_tab_stop_button_for_first_prepare_does_not_stop_second_prepare(browser: Browser, tmp_path: Path) -> None:
    """審查 A1 與考卷漏洞 2：分頁一還顯示甲的停止鈕，甲已結束、別處已開乙；點分頁一的停止會帶甲的 build_id，
    伺服器拒絕並講白話，絕不停掉乙。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#stop-prepare")).to_be_visible()
        first_unit = launcher.launched[-1][0]
        first_id = first_unit.removeprefix(BUILD_UNIT_PREFIX)

        # 不讓分頁一輪詢：甲在伺服器結束，分頁二（API）開乙
        _fail_build(data_dir, launcher, first_unit)
        assert page.request.get(f"{url}/api/gradient/prepare").ok
        started_b = page.request.post(f"{url}/api/gradient/schemes/{SECOND}/start", data={"prepare": True})
        assert started_b.ok, started_b.text()
        second_unit = launcher.launched[-1][0]
        assert second_unit != first_unit

        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == "/api/gradient/prepare/stop") as stop_reply:
            page.locator("#stop-prepare").click()
        sent_stop = json.loads(stop_reply.value.request.post_data or "{}")
        assert sent_stop == {"build_id": first_id}
        assert stop_reply.value.status == 409
        assert launcher.stopped == []
        expect(page.locator("#start-message")).to_contain_text("沒有停掉")
        assert first_id not in page.locator("#start-message").inner_text()
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "status of 409" not in error])


def test_late_empty_jobs_listing_does_not_clear_active_prepare(browser: Browser, tmp_path: Path) -> None:
    """審查 A8：先扣住一份回覆 prepare=null、busy=null 的清單，再按開始進入先準備中；
    放行舊清單後，準備進度與停止鈕照舊留著，開始鈕不會重新亮起。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        held: list[Route] = []
        page.route("**/api/gradient/jobs", lambda route: held.append(route))
        page.evaluate("() => { window.__lateJobs = refreshJobs(); }")
        _wait(page, held)

        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_be_visible()
        expect(page.locator("#stop-prepare")).to_be_visible()
        expect(page.locator("#plan-foot .finish-go")).to_be_disabled()

        for route in held:  # 先把扣住的舊清單全部放回去，再拿掉攔截（守衛 tests/test_browser_release_before_unroute.py）
            route.fulfill(status=200, json={"jobs": [], "busy": None, "busy_problem": None, "prepare": None})
        page.unroute("**/api/gradient/jobs")
        page.evaluate("() => window.__lateJobs")
        expect(page.locator("#prepare-progress")).to_be_visible()
        expect(page.locator("#stop-prepare")).to_be_visible()
        expect(page.locator("#plan-foot .finish-go")).to_be_disabled()
        _clean(page, watched.page_errors + watched.console_errors)


# 只扣明確發動的那一次 refreshJobs()：請求照常送出、伺服器照常回，回覆扣在頁內，window.__landOldJobs() 才交給頁面。
# refreshJobs() 一叫就同步發出 fetch（gradient.js 的 api() 之前沒有等待點），認到那一次馬上還原，頁首與輪詢問的同一路徑都不攔。
# 不能扣輪詢（poll）那一次：poll 停在等那個回覆，後面的輪詢都排在它後面，新狀態永遠問不到（#2104）。
_HOLD_ONE_JOBS_REPLY = """async () => {
  const realFetch = window.fetch;
  let asked = null, answer = null;
  const gate = new Promise((resolve) => { window.__landOldJobs = resolve; });
  window.fetch = (input, init) => {
    window.fetch = realFetch;
    asked = String(input);
    const reply = realFetch.call(window, input, init);
    answer = reply.then((response) => response.clone().json());
    return reply.then(async (response) => { await gate; return response; });
  };
  window.__oldJobs = refreshJobs();
  window.fetch = realFetch;
  return {asked, prepare: (await answer).prepare};
}"""


def test_an_older_reply_of_the_same_build_does_not_turn_installed_back_into_building(browser: Browser, tmp_path: Path) -> None:
    """1126 r2-新2：開準備、讀清單那一次的回覆扣住（準備中）；準備結束後預算格放開、人填 321；
    放那一次舊回覆回來：畫面不倒回準備中、預算格還是 321、沒被鎖。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#stop-prepare")).to_be_visible()
        unit = launcher.launched[-1][0]
        old = page.evaluate(_HOLD_ONE_JOBS_REPLY)
        assert old["asked"] == "/api/gradient/jobs"
        assert (old["prepare"]["state"], old["prepare"]["build_id"]) == ("preparing", unit.removeprefix(BUILD_UNIT_PREFIX))
        _fail_build(data_dir, launcher, unit)
        page.evaluate("() => refreshJobs()")
        expect(page.locator("#start-message")).to_contain_text("準備失敗")
        _open_advanced(page)
        expect(page.locator("#max-full-solves")).to_be_enabled()
        _typed(page, "321")
        page.evaluate("async () => { window.__landOldJobs(); await window.__oldJobs; }")
        _flush(page)
        expect(page.locator("#prepare-progress")).to_be_hidden()
        expect(page.locator("#max-full-solves")).to_have_value("321")
        expect(page.locator("#max-full-solves")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_build_reply_landing_after_a_reread_of_the_same_scheme_is_still_followed(browser: Browser, tmp_path: Path) -> None:
    """審查回合：開始先準備的回覆扣住、同一份方案重讀一次；放回覆回來：準備是這一份的，照樣看得到進度與停止鈕、預算格鎖住。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        held: list[Route] = []
        page.route(f"**/api/gradient/schemes/{NAME}/start*", lambda route: held.append(route), times=1)
        page.locator("#start").click()
        route = _wait(page, held)
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/plan"):
            page.evaluate("readPlan()")
        _flush(page)
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/start") as event:
            route.continue_()
        event.value.finished()
        _flush(page)
        expect(page.locator("#stop-prepare")).to_be_visible()
        _open_advanced(page)
        expect(page.locator("#max-full-solves")).to_be_disabled()
        expect(page.locator("#start-message")).not_to_contain_text("正在開跑")
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_options_reply_asked_before_a_new_build_does_not_bring_back_the_last_build(browser: Browser, tmp_path: Path) -> None:
    """偶發紅的根（#1521 shard-c）：第一份準備填 99 後結束；再讀一次建模預設，那一次的回覆扣住；這時按開始開第二份；
    放舊回覆回來：畫面照樣是第二份在準備（停止鈕在、預算格鎖住），按停止停第二份。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        _typed(page, "99")
        page.locator("#start").click()
        expect(page.locator("#stop-prepare")).to_be_visible()
        first = launcher.launched[-1][0]
        _fail_build(data_dir, launcher, first)
        _tick(page)
        _flush(page)
        expect(page.locator("#start")).to_be_enabled()
        held: list[Route] = []
        answers = []

        def hold(route: Route) -> None:
            answers.append(route.fetch())
            held.append(route)
        page.route(f"**/api/gradient/schemes/{NAME}/surrogate/plan", hold, times=1)
        page.evaluate("() => { void loadSurrogateDefaults(planSeq); }")
        route = _wait(page, held)
        _typed(page, "")
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/start") as started:
            page.locator("#start").click()
        assert started.value.ok, started.value.text()
        expect(page.locator("#stop-prepare")).to_be_visible()
        second = launcher.launched[-1][0]
        assert second != first
        route.fulfill(response=answers[0])
        _flush(page)
        _flush(page)
        expect(page.locator("#stop-prepare")).to_be_visible()
        expect(page.locator("#max-full-solves")).to_be_disabled()
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == "/api/gradient/prepare/stop") as stop_reply:
            page.locator("#stop-prepare").click()
        assert stop_reply.value.ok, stop_reply.value.text()
        sent_stop = json.loads(stop_reply.value.request.post_data or "{}")
        assert sent_stop == {"build_id": second.removeprefix(BUILD_UNIT_PREFIX)}
        _flush(page)
        assert launcher.stopped == [second]
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_build_status_and_result_explain_skips_and_read_old_files(browser: Browser, tmp_path: Path,
                                                                legacy: bool, failed: bool) -> None:
    """#1468：實讀結果檔，建模 API 狀態與結果照舊寫略過句、舊檔照讀不編出略過；頁面在失敗時顯示左欄白話原因與收起的輸出最後幾行。"""
    from aosr.gui.gradient_exec import StepExit, write_exit
    from tests.engine.test_gui_gradient_browser import _axis_scheme
    from tests.engine.test_gui_gradient_jobs import _place_surrogate

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    _, skipped, reason = holdout_summary((COMPUTABLE,) * 7 + (SKIPPED,) * 3)
    words = holdout_skip_text(10, skipped, reason)
    assert words == "10 組裡略過 3 組：這幾組的材料組合，分數本來就算不出來（完整計算也一樣），不算替身不準"
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#stop-prepare")).to_be_visible()
        unit = launcher.launched[-1][0]
        if not failed:
            _place_surrogate(data_dir, _axis_scheme())
        _installed(data_dir, launcher, unit)
        build_dir = data_dir / SLOTS_DIR / "builds" / unit.removeprefix(BUILD_UNIT_PREFIX)
        path = build_dir / "work" / RESULT_FILE
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("holdout_total", "holdout_skipped", "holdout_skip_reason"):
            payload.pop(key, None)
        if not legacy:
            payload.update(holdout_total=10, holdout_skipped=skipped, holdout_skip_reason=reason)
        if failed:
            payload.update(verdict="not_validated", message="留出驗證沒過", within_contract=False)
            write_exit(build_dir / "steps" / "0.exit.json", StepExit(exit_code=4, finished_at=1.0))
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        job_id = _until_prepare_settles(page, url)
        assert (job_id is None) == failed
        if job_id is None:
            _poll_page(page)
        else:
            _poll_page_to_job(page, job_id)
        view = page.request.get(f"{url}{_build_path(unit)}").json()
        assert view["state"] == ("not_validated" if failed else "installed"), view
        if legacy:
            assert "略過" not in view["state_text"] and "略過" not in view["result"]["message"]
        else:
            assert words in view["state_text"] and words in view["result"]["message"]
        if failed:
            expect(page.locator("#start-message")).to_have_text("準備好了但留出驗證沒過，這份模型不能用")
            expect(page.locator("#prepare-failure-details")).to_be_visible()
            expect(page.locator("#prepare-failure-details")).not_to_have_attribute("open", "")
        else:
            expect(page.locator("#job-state")).to_contain_text("開跑前核對中")
        _clean(page, watched.page_errors + watched.console_errors)
