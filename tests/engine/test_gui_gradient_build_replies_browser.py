"""第三階段頁建替身那一格的晚到回覆（Astra 往前補審第九批 #1143 r2-N1、第十批 #1126 r1-1、r2-新1、r2-新2，2026-12-02）：

- 1126 r1-1：甲按建替身、開建的回覆還在路上就換到乙、乙填了預算；甲的回覆晚到，不准把乙的預算格換成甲的數字、鎖住。
- 1143 r2-N1：看著甲的建模換到沒建過替身的乙：甲的進度與停止鈕還在（甲照樣在建，要停得掉），但要寫明是甲的，
  不准看起來像乙的、按下去才停掉甲；乙的預算格也不准被甲的建模鎖住、換成甲的數字。
- 1126 r2-新1：甲那一份的舊輪詢回覆晚到（乙已經開建了），畫面不准換回甲、停止鈕卻打到乙。
- 1126 r2-新2：同一份建模已經建好了，較早送出的輪詢回覆（還寫著建模中）晚到，不准把「已放進格子」倒回建模中、鎖住預算格。
- 雲端 #1521 shard-c 偶發紅：開建之前送出的建模選項回覆，在開建之後才到，不准把畫面換回上一份建好的建模、收掉新那一份的停止鈕。

資料全是考卷自己編的（``_axis_scheme`` 那間假房間）。"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gradient.surrogate_files import RESULT_FILE, holdout_skip_text, holdout_summary
from aosr.gui.surrogate_slots import SLOTS_DIR
from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX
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


def _build_path(unit: str) -> str:
    return f"/api/gradient/surrogates/{unit.removeprefix(BUILD_UNIT_PREFIX)}"


def _typed(page: Page, value: str) -> None:
    page.locator("#max-full-solves").fill(value)


def test_a_build_reply_landing_after_a_switch_does_not_take_over_the_other_schemes_budget(browser: Browser, tmp_path: Path) -> None:
    """1126 r1-1：甲填 99 按建替身，開建的回覆扣住；換到乙、乙填 777；放甲的回覆回來：乙那一格還是 777、沒被鎖。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        _typed(page, "99")
        held: list[Route] = []
        page.route(f"**/api/gradient/schemes/{NAME}/surrogate", lambda route: held.append(route), times=1)
        page.locator("#build-surrogate").click()
        route = _wait(page, held)
        _switch(page, SECOND)
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        _typed(page, "777")
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/surrogate") as event:
            route.continue_()
        event.value.finished()
        _flush(page)
        expect(page.locator("#max-full-solves")).to_have_value("777")
        expect(page.locator("#max-full-solves")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_switching_to_a_scheme_without_a_build_names_whose_build_is_still_shown(browser: Browser, tmp_path: Path) -> None:
    """1143 r2-N1：甲填 99 開建、進度與停止鈕在；換到沒建過替身的乙：那一格寫明是方案甲的建模，乙的預算格放開、
    是乙自己的預設，不是甲的 99。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        _typed(page, "99")
        page.locator("#build-surrogate").click()
        expect(page.locator("#stop-build")).to_be_visible()
        expect(page.locator("#max-full-solves")).to_be_disabled()
        _switch(page, SECOND)
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        _tick(page)
        _flush(page)
        expect(page.locator("#build-state")).to_contain_text(f"方案「{NAME}」的建模")
        expect(page.locator("#max-full-solves")).to_be_enabled()
        expect(page.locator("#max-full-solves")).not_to_have_value("99")
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_old_poll_reply_of_the_last_build_does_not_point_the_stop_button_elsewhere(browser: Browser, tmp_path: Path) -> None:
    """1126 r2-新1：甲開建；輪詢甲的那一次扣住（回的是建模中）；甲建好之後換到乙、乙開建；放甲那一次舊回覆回來：
    畫面上照樣是乙的建模（不是甲），按停止停的是乙。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        _typed(page, "99")
        page.locator("#build-surrogate").click()
        expect(page.locator("#build-state")).to_contain_text("完整解上限 99 次")
        first = launcher.launched[-1][0]
        held: list[Route] = []
        answers = []

        def hold(route: Route) -> None:
            answers.append(route.fetch())
            held.append(route)
        page.route(f"**{_build_path(first)}", hold, times=1)
        _tick(page)
        route = _wait(page, held)
        _installed(data_dir, launcher, first)
        _switch(page, SECOND)
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        page.locator("#build-surrogate").click()
        expect(page.locator("#build-state")).not_to_contain_text("完整解上限 99 次")
        second = launcher.launched[-1][0]
        assert second != first
        route.fulfill(response=answers[0])
        _flush(page)
        _flush(page)
        expect(page.locator("#build-state")).not_to_contain_text("完整解上限 99 次")
        # 等停止那一下的回覆回來：伺服器停完（launcher.stop 之後）才回。只靠頁內來回兩趟不夠：那兩趟跟停止那一條
        # 在伺服器上各自排執行緒，誰先做完不一定，機器擠時兩趟就先回來了（雲端 #1651 shard-c）。認的是任何一份的 /stop：停到甲（不在算）伺服器回 409，下面 ok 那一句就紅。
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path.endswith("/stop")) as stop_reply:
            page.locator("#stop-build").click()
        assert stop_reply.value.ok, stop_reply.value.text()
        _flush(page)
        assert launcher.stopped == [second]
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_older_reply_of_the_same_build_does_not_turn_installed_back_into_building(browser: Browser, tmp_path: Path) -> None:
    """1126 r2-新2：開建、輪詢那一次扣住（建模中）；建好之後重讀這份方案，畫面寫已放進格子、預算格放開、人填 321；
    放那一次舊回覆回來：畫面還是已放進格子、預算格還是 321、沒被鎖。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        page.locator("#build-surrogate").click()
        expect(page.locator("#stop-build")).to_be_visible()
        unit = launcher.launched[-1][0]
        held: list[Route] = []
        answers = []

        def hold(route: Route) -> None:
            answers.append(route.fetch())
            held.append(route)
        page.route(f"**{_build_path(unit)}", hold, times=1)
        _tick(page)
        route = _wait(page, held)
        _installed(data_dir, launcher, unit)
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/surrogate/plan"):
            page.evaluate("loadSurrogatePlan(false)")
        _flush(page)
        expect(page.locator("#build-state")).to_contain_text("已放進這份切法的格子")
        expect(page.locator("#max-full-solves")).to_be_enabled()
        _typed(page, "321")
        route.fulfill(response=answers[0])
        _flush(page)
        _flush(page)
        expect(page.locator("#build-state")).to_contain_text("已放進這份切法的格子")
        expect(page.locator("#max-full-solves")).to_have_value("321")
        expect(page.locator("#max-full-solves")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_build_reply_landing_after_a_reread_of_the_same_scheme_is_still_followed(browser: Browser, tmp_path: Path) -> None:
    """審查回合：開建的回覆扣住、同一份方案重讀一次；放回覆回來：建模是這一份的，照樣看得到進度與停止鈕、預算格鎖住。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        held: list[Route] = []
        page.route(f"**/api/gradient/schemes/{NAME}/surrogate", lambda route: held.append(route), times=1)
        page.locator("#build-surrogate").click()
        route = _wait(page, held)
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/plan"):
            page.evaluate("readPlan()")
        _flush(page)
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/surrogate") as event:
            route.continue_()
        event.value.finished()
        _flush(page)
        expect(page.locator("#stop-build")).to_be_visible()
        expect(page.locator("#max-full-solves")).to_be_disabled()
        expect(page.locator("#surrogate-message")).not_to_contain_text("正在開建")
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_options_reply_asked_before_a_new_build_does_not_bring_back_the_last_build(browser: Browser, tmp_path: Path) -> None:
    """偶發紅的根（#1521 shard-c）：第一份建模填 99、建好放進格子；再讀一次建模選項，那一次的回覆扣住（裡面最新一份還是
    第一份）；這時按建替身開第二份；放舊回覆回來：畫面照樣是第二份在建（停止鈕在、預算格鎖住），不是第一份的 99。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        _typed(page, "99")
        page.locator("#build-surrogate").click()
        expect(page.locator("#stop-build")).to_be_visible()
        first = launcher.launched[-1][0]
        _installed(data_dir, launcher, first)
        _tick(page)
        _flush(page)
        expect(page.locator("#build-state")).to_contain_text("已放進這份切法的格子")
        expect(page.locator("#build-state")).to_contain_text("完整解上限 99 次")
        held: list[Route] = []
        answers = []

        def hold(route: Route) -> None:
            answers.append(route.fetch())
            held.append(route)
        page.route(f"**/api/gradient/schemes/{NAME}/surrogate/plan", hold, times=1)
        page.evaluate("() => { void loadSurrogatePlan(false); }")
        route = _wait(page, held)
        _typed(page, "")
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == f"/api/gradient/schemes/{NAME}/surrogate") as started:
            page.locator("#build-surrogate").click()
        assert started.value.ok, started.value.text()
        expect(page.locator("#stop-build")).to_be_visible()
        second = launcher.launched[-1][0]
        assert second != first
        route.fulfill(response=answers[0])
        _flush(page)
        _flush(page)
        expect(page.locator("#build-state")).not_to_contain_text("完整解上限 99 次")
        expect(page.locator("#stop-build")).to_be_visible()
        expect(page.locator("#max-full-solves")).to_be_disabled()
        # 等停止那一下的回覆回來：伺服器停完（launcher.stop 之後）才回。只靠頁內來回兩趟不夠：那兩趟跟停止那一條
        # 在伺服器上各自排執行緒，誰先做完不一定，機器擠時兩趟就先回來了（雲端 #1651 shard-c）。認的是任何一份的 /stop：停到甲（不在算）伺服器回 409，下面 ok 那一句就紅。
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path.endswith("/stop")) as stop_reply:
            page.locator("#stop-build").click()
        assert stop_reply.value.ok, stop_reply.value.text()
        _flush(page)
        assert launcher.stopped == [second]
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_build_status_and_result_explain_skips_and_read_old_files(browser: Browser, tmp_path: Path,
                                                                legacy: bool, failed: bool) -> None:
    """#1468：實讀結果檔、實開網頁，狀態與結果都寫略過句；沒新欄位的舊檔照讀、不編出略過。"""
    from aosr.gui.gradient_exec import StepExit, write_exit

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    _, skipped, reason = holdout_summary((COMPUTABLE,) * 7 + (SKIPPED,) * 3)
    words = holdout_skip_text(10, skipped, reason)
    assert words == "10 組裡略過 3 組：這幾組的材料組合，分數本來就算不出來（完整計算也一樣），不算替身不準"
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#surrogate-build-form")).to_be_visible()
        page.locator("#build-surrogate").click()
        expect(page.locator("#stop-build")).to_be_visible()
        unit = launcher.launched[-1][0]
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
        with page.expect_response(lambda response: urlsplit(response.url).path == _build_path(unit)) as reply:
            _tick(page)
        view = reply.value.json()
        assert view["state"] == ("not_validated" if failed else "installed"), view
        if legacy:
            assert "略過" not in view["state_text"] and "略過" not in view["result"]["message"]
            expect(page.locator("#build-state")).not_to_contain_text("略過")
            expect(page.locator("#build-estimate")).not_to_contain_text("略過")
        else:
            assert words in view["state_text"] and words in view["result"]["message"]
            expect(page.locator("#build-state")).to_contain_text(words)
            expect(page.locator("#build-estimate")).to_contain_text(words)
        _clean(page, watched.page_errors + watched.console_errors)
