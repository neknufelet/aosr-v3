"""真瀏覽器考第三階段搜尋頁換方案時回覆晚到（#1188 第 1 條）：新那份的開跑選項還沒回來之前，上一份的預覽、表單、
「開始搜尋」都不能用；晚到的回覆（連換兩次的中間那一份、換方案前按的預覽）整個丟掉；讀不到就留在不能開跑。

不靠真時間等：用路由攔住回覆、等請求與回覆事件、頁內跟伺服器來回，再看畫面。開服務那一層是假的（同 test_gui_gradient_browser）。
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import APIResponse, Browser, Page, Route, expect

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX
from aosr.gui.zone_design import write_design
from tests.engine._gradient_page_steps import open_options, open_records, open_zone, pick_record
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import (
    REFUSED, _axis_scheme, _clean, _data, _installed, _plan_posts, _serve, _shot, _tick,
)
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _design, _finish, _jobs, _place_surrogate

SECOND, THIRD, BARE = "second", "third", "bare"
ONE_ZONE = {"x0": {"r0_c0": "search"}}
THREE_ZONES = {"x0": {"r0_c0": "search", "r1_c1": "search"}, "xL": {"r0_c0": "search"}}
BLOCKS = ("form-block", "plan-block", "start-block")


def _add_scheme(data_dir: Path, name: str, zones: dict[str, dict[str, str]] | None) -> None:
    """同一份切法換個名字再存一份（替身照切法放，共用 ``_data`` 放的那一份）；``zones`` 給 None 就不寫設計設定。"""
    scheme = _axis_scheme().model_copy(update={"scheme_id": name})
    (data_dir / "schemes" / f"{name}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    if zones is not None:
        write_design(data_dir, _design(zones).model_copy(update={"scheme_id": name}), scheme)


def _plan_path(name: str) -> str:
    return f"/api/gradient/schemes/{name}/plan"


def _count_starts(page: Page) -> list[str]:
    """瀏覽器真的送出去的開跑請求（記下網址再照常放行給伺服器）。"""
    starts: list[str] = []

    def handle(route: Route) -> None:
        starts.append(urlsplit(route.request.url).path)
        route.continue_()

    page.route("**/api/gradient/schemes/*/start*", handle)
    return starts


def _hold_plan(page: Page, name: str) -> list[Route]:
    held: list[Route] = []
    page.route(f"**{_plan_path(name)}", lambda route: held.append(route))
    return held


def _switch(page: Page, name: str) -> None:
    """選另一份方案（選了就讀，沒有另一顆鈕），等到那一份的請求真的送出去。"""
    with page.expect_request(lambda request: urlsplit(request.url).path == _plan_path(name)):
        open_options(page)
        page.locator("#scheme-pick").select_option(name)


def _flush(page: Page) -> None:
    """頁內跟伺服器來回兩趟：在這之前已經回到瀏覽器的回覆，頁面都處理完了（不靠真時間等）。"""
    for _ in range(2):
        page.evaluate("() => fetch('/api/schemes').then((reply) => reply.json())")


def _release(page: Page, held: list[Route], name: str) -> None:
    """放行攔住的那一份回覆，等它整份回到瀏覽器、頁面處理完。"""
    assert len(held) == 1
    with page.expect_response(lambda response: urlsplit(response.url).path == _plan_path(name)) as event:
        held[0].continue_()
    event.value.finished()
    _flush(page)


def _force_start(page: Page) -> None:
    """繞過畫面直接按「開始搜尋」（藏著、停用都照按）：考的是開跑那一支自己認不認這份預覽。"""
    page.evaluate("() => { start(); }")
    _flush(page)


def _poll_once(page: Page) -> None:
    """推一格輪詢、等清單回來處理完：輪詢會重算「開始搜尋」亮不亮。"""
    with page.expect_response(lambda response: urlsplit(response.url).path == "/api/gradient/jobs") as event:
        _tick(page)
    event.value.finished()
    _flush(page)


def _saved_files(data_dir: Path, folders: tuple[str, ...] = ("schemes", "designs", "gradient")) -> dict[Path, bytes]:
    """比對工作、方案及分區設計的相對路徑和原始位元組，連新增或消失的檔案也會被抓到。"""
    return {path.relative_to(data_dir): path.read_bytes()
            for folder in folders
            for path in (data_dir / folder).rglob("*") if path.is_file()}


@pytest.mark.parametrize("reload_page", [False, True], ids=["direct", "reloaded"])
@pytest.mark.parametrize("read_new_plan", [False, True], ids=["job", "plan"])
def test_return_to_input_follows_last_selection(browser: Browser, tmp_path: Path,
                                                read_new_plan: bool, reload_page: bool) -> None:
    """從甲開始挑材料、看乙的舊工作；再讀丙的開跑選項才改回丙。重整前後都實際點回輸入頁。"""
    origin, old, other = "maple-loft", "birch-gallery", "cedar-studio"
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, origin, ONE_ZONE)
    _add_scheme(data_dir, old, ONE_ZONE)
    _add_scheme(data_dir, other, THREE_ZONES)
    launcher = FakeLauncher()
    job = _jobs(data_dir, launcher).start(old, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _finish(data_dir, launcher, job, EXIT_STOPPED)
    before = _saved_files(data_dir, ("schemes", "gradient"))
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/?zones={origin}") as watched:
        page = watched.page
        page.locator("#zone-page-search").click()
        expect(page.locator("#scheme-pick")).to_have_value(origin)
        expect(page.locator("#plan-block")).to_be_visible()
        # 分區頁的「開始挑材料」會先存設計再換頁。從搜尋頁開始，三類檔案都必須逐位相同。
        designs_at_search = _saved_files(data_dir, ("designs",))
        pick_record(page, str(job["job_id"]))
        title = page.locator("#job-title")
        job_title = f"這一次：{old}（{str(job['job_id'])[:8]}"
        expect(title).to_contain_text(job_title)
        back = page.get_by_role("link", name="‹ 回 03 改貼法")
        expect(back).to_have_attribute("href", f"/?scheme={old}&step=03")
        expect(page.locator("#scheme-pick")).to_have_value(origin)
        if read_new_plan:
            _switch(page, other)
            expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        if reload_page:
            page.reload()
            expect(title).to_be_empty() if read_new_plan else expect(title).to_contain_text(job_title)
            expect(page.locator("#scheme-pick")).to_have_value(other if read_new_plan else origin)
            _shot(page, f"1282-search-{'plan' if read_new_plan else 'job'}")
        back.click()
        try:
            expect(page.locator("#save-id")).to_have_value(other if read_new_plan else old)
        finally:
            _shot(page, f"1282-input-{'plan' if read_new_plan else 'job'}-{'reloaded' if reload_page else 'direct'}")
        page.go_back()
        expect(page.locator("#scheme-pick")).to_have_value(other if read_new_plan else origin)
        expect(title).to_be_empty() if read_new_plan else expect(title).to_contain_text(job_title)
    assert _saved_files(data_dir) == before | designs_at_search


@pytest.mark.parametrize("plan", ["alder-hall", None, NAME], ids=["mixed", "job-only", "same"])
def test_saved_job_url_returns_to_its_owner(browser: Browser, tmp_path: Path, plan: str | None) -> None:
    """舊書籤只記工作和可選的開跑方案；重整同一網址再點返回，以實際打開的方案代號為準。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, "alder-hall", ONE_ZONE)
    launcher = FakeLauncher()
    job = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _finish(data_dir, launcher, job, EXIT_STOPPED)
    before = _saved_files(data_dir)
    query = f"job={job['job_id']}"
    if plan:
        query = f"scheme={plan}&{query}"
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?{query}") as watched:
        page = watched.page
        page.reload()
        expect(page.locator("#job-title")).to_contain_text(f"這一次：{NAME}（{str(job['job_id'])[:8]}")
        # 沒指定開跑方案時，下拉停在空的「選一份方案…」（審查 #1374），沒有替使用者讀入工作所屬方案的表單。
        expect(page.locator("#scheme-pick")).to_have_value(plan or "")
        expect(page.locator("#plan-block")).to_be_visible(visible=bool(plan))
        _shot(page, f"1282-bookmark-search-{plan or 'job-only'}")
        page.get_by_role("link", name="‹ 回 03 改貼法").click()
        try:
            expect(page.locator("#save-id")).to_have_value(NAME)
        finally:
            _shot(page, f"1282-bookmark-input-{plan or 'job-only'}")
    assert _saved_files(data_dir) == before


def test_loading_bookmark_waits_for_owner_and_respects_a_new_plan(browser: Browser, tmp_path: Path) -> None:
    """舊網址等工作詳情時不能先開錯方案；等候中明確讀取開跑方案，晚到的工作也不能改掉返回目標。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    job = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _finish(data_dir, launcher, job, EXIT_STOPPED)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={SECOND}&job={job['job_id']}") as watched:
        page = watched.page
        path = f"/api/gradient/jobs/{job['job_id']}"
        held: list[Route] = []
        page.route(f"**{path}", lambda route: held.append(route))
        with page.expect_request(lambda request: urlsplit(request.url).path == path):
            page.reload()
        back = page.locator("#back-to-input")
        # 工作詳情還沒回來，但工作清單已經記著它屬於哪一份：返回先指向那一份，不指開跑方案。
        expect(back).to_have_attribute("href", f"/?scheme={NAME}&step=03")
        _switch(page, SECOND)
        expect(back).to_have_attribute("href", f"/?scheme={SECOND}&step=03")
        held[0].continue_()
        expect(page.locator("#job-title")).to_contain_text(f"這一次：{NAME}")
        back.click()
        expect(page.locator("#save-id")).to_have_value(SECOND)


@pytest.mark.parametrize("plan", [SECOND, None], ids=["with-scheme", "job-only"])
def test_unknown_job_falls_back_to_the_open_plan_or_home(browser: Browser, tmp_path: Path, plan: str | None) -> None:
    """網址裡的工作不在清單、詳情也讀不到：返回退回開跑方案，沒有開跑方案就回首頁，不能一直點不動。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    query = "job=0123456789abcdef"
    if plan:
        query = f"scheme={plan}&{query}"
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?{query}") as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        expect(page.locator("#back-to-input")).to_have_attribute("href", f"/?scheme={plan}&step=03" if plan else "/?step=03")


def test_job_detail_failure_still_returns_to_the_job_owner(browser: Browser, tmp_path: Path) -> None:
    """舊網址（開跑方案是別份）讀工作詳情失敗時，返回照工作清單記的所屬方案，不退回開跑方案。
    清單另有一筆較新的、屬於別份方案的工作排在最前面：所屬方案要照工作代號找，不是拿清單第一筆。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    job = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _finish(data_dir, launcher, job, EXIT_STOPPED)
    newer = _jobs(data_dir, launcher).start(SECOND, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _finish(data_dir, launcher, newer, EXIT_STOPPED)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={SECOND}&job={job['job_id']}") as watched:
        page = watched.page
        page.route(f"**/api/gradient/jobs/{job['job_id']}",
                   lambda route: route.fulfill(status=500, json={"error": "暫時讀不到"}))
        page.reload()
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        back = page.locator("#back-to-input")
        expect(back).to_have_attribute("href", f"/?scheme={NAME}&step=03")
        back.click()
        expect(page.locator("#save-id")).to_have_value(NAME)


def test_switching_scheme_voids_the_old_preview_until_the_new_plan_is_back(browser: Browser, tmp_path: Path) -> None:
    """抓換方案後、新那份的開跑選項還沒回來時，舊那份的預覽、表單、「開始搜尋」還開著，按下去拿新方案代號配舊表單開跑。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.locator("#run-options summary").click()
        page.locator("#max-steps").fill("45")
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 2 區")
        expect(page.locator("#plan-arguments")).to_contain_text("--max-steps 45")
        expect(page.locator("#start")).to_be_enabled()
        starts = _count_starts(page)
        held = _hold_plan(page, SECOND)
        _switch(page, SECOND)
        _poll_once(page)
        shown = [block for block in BLOCKS if page.locator(f"#{block}").is_visible()]
        usable = page.locator("#start").is_visible() and page.locator("#start").is_enabled()
        _force_start(page)
        _release(page, held, SECOND)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        expect(page.locator("#plan-arguments")).not_to_contain_text("--max-steps 45")
        expect(page.locator("#max-steps")).to_have_value("60")
        assert starts == [] and launcher.launched == [], (
            f"等新方案回覆時送出了開跑請求 {starts}；伺服器照它開了服務，步數上限 "
            f"{[argv[argv.index('--max-steps') + 1] for _, argv, _, _ in launcher.launched]}（45 是舊那份表單填的）")
        assert shown == [] and not usable, f"等新方案回覆時舊那份還開著：{shown}，開始搜尋按得下去：{usable}"
        # 新那份回來、照它自己的選項預覽過，才開得了；開的是新那份、帶它自己的步數。
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#job-title")).to_contain_text(f"這一次：{SECOND}")
        assert starts == [f"/api/gradient/schemes/{SECOND}/start"]
        _, argv, _, _ = launcher.launched[-1]
        assert argv[argv.index("--max-steps") + 1] == "60"
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_plan_reply_that_lands_after_a_later_switch_is_dropped(browser: Browser, tmp_path: Path) -> None:
    """抓連換兩次（第一份 → 第二份 → 第三份）、第二份的回覆比第三份晚到時，畫面被晚到的第二份蓋掉、開跑拿第三份的代號配第二份的表單。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    _add_scheme(data_dir, THIRD, THREE_ZONES)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 2 區")
        starts = _count_starts(page)
        held = _hold_plan(page, SECOND)
        _switch(page, SECOND)
        _switch(page, THIRD)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        # 第二份等超過 15 秒：它已經不算數，不准在第三份底下寫「還在等伺服器回應」（回覆被丟掉，那一句沒人清）。
        page.clock.run_for(15_000)
        expect(page.locator("#scheme-message")).to_have_text("")
        _release(page, held, SECOND)
        expect(page.locator("#scheme-message")).to_have_text("")
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        expect(page.locator(".zm-zone.search")).to_have_count(3)
        expect(page.locator("#scheme-pick")).to_have_value(THIRD)
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#job-title")).to_contain_text(f"這一次：{THIRD}")
        assert starts == [f"/api/gradient/schemes/{THIRD}/start"]
        _, argv, _, _ = launcher.launched[-1]
        # 開的是第三份的三區：第二份裡固定不調的那兩區，這一跑沒有被列成固定面。
        assert not [word for word in argv if word.startswith(("xL@r0_c0=", "x0@r1_c1="))]
        assert [word for word in argv if word.startswith("xL@r0_c1=")]
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_scheme_that_cannot_run_does_not_fall_back_to_the_old_preview(browser: Browser, tmp_path: Path) -> None:
    """抓換到開不了第三階段搜尋的方案後，舊那份的預覽還算數：按「開始搜尋」拿開不了的那份代號配舊表單送出去。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, BARE, None)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        starts = _count_starts(page)
        _switch(page, BARE)
        expect(page.locator("#scheme-message")).to_contain_text("這一間還不能最佳化材料")
        # 換方案那一刻「開始搜尋」就停用了：當下看一次、不重試（重試會等到下一輪輪詢替它停用）。
        assert page.locator("#start").is_disabled()
        _poll_once(page)
        for block in BLOCKS:
            expect(page.locator(f"#{block}")).to_be_hidden()
        _force_start(page)
        assert starts == [] and launcher.launched == [], f"開不了的方案送出了開跑請求 {starts}"
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "status of 400" not in error])


def test_a_preview_reply_that_lands_after_a_switch_is_dropped(browser: Browser, tmp_path: Path) -> None:
    """抓改了選項、自己重讀的預覽還沒回來就換方案、舊那份的預覽晚到時，畫面被舊那份蓋掉、「開始搜尋」照舊那份亮起來。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        starts = _count_starts(page)
        held = _hold_plan(page, NAME)
        page.locator("#run-options summary").click()
        with page.expect_request(lambda request: urlsplit(request.url).path == _plan_path(NAME)):
            page.locator("#max-steps").fill("45")
        _switch(page, SECOND)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        # 換方案那一刻預覽那一行就清掉；舊那份預覽等超過 15 秒，也不准在新那份底下寫「還在等伺服器回應」。
        expect(page.locator("#form-message")).to_have_text("")
        page.clock.run_for(15_000)
        expect(page.locator("#form-message")).to_have_text("")
        _release(page, held, NAME)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        expect(page.locator("#form-message")).to_have_text("")
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#job-title")).to_contain_text(f"這一次：{SECOND}")
        assert starts == [f"/api/gradient/schemes/{SECOND}/start"]
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_rebuild_overtaken_by_a_switch_stops_there(browser: Browser, tmp_path: Path) -> None:
    """被拒收工作的舊方案換到另一份已有可用替身的方案後，不留舊方案的重建提示，也不發舊方案的預覽。"""
    from aosr.config.frequency_axis import LowFrequencyAxis

    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    other = _axis_scheme().model_copy(update={
        "scheme_id": THIRD,
        "scene": _axis_scheme().scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH_48}),
    })
    (data_dir / "schemes" / f"{THIRD}.json").write_text(other.model_dump_json(), encoding="utf-8")
    write_design(data_dir, _design(THREE_ZONES).model_copy(update={"scheme_id": THIRD}), other)
    _place_surrogate(data_dir, other)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(SECOND, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
    _finish(data_dir, launcher, view, 1)
    with _serve(data_dir, launcher) as url, \
            _open(browser, f"{url}/gradient?scheme={SECOND}&job={job_id}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("先準備的資料核不過")
        expect(page.locator("#job-rebuild")).to_have_count(0)
        expect(page.locator("#rebuild-note")).to_be_visible()
        held = _hold_plan(page, NAME)
        _switch(page, NAME)
        _switch(page, THIRD)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        _release(page, held, NAME)
        _flush(page)
        expect(page.locator("#rebuild-note")).to_be_hidden()
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        expect(page.locator("#scheme-pick")).to_have_value(THIRD)
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_build_finishing_after_a_switch_does_not_preview_for_the_other_scheme(browser: Browser, tmp_path: Path) -> None:
    """抓先準備途中換到開不了的方案、替身建好那一刻，頁面拿那份開不了的方案代號配舊表單自己送一次預覽。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, BARE, None)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#prepare-hint")).to_be_visible()
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        unit = launcher.launched[-1][0]
        _switch(page, BARE)
        expect(page.locator("#scheme-message")).to_contain_text("這一間還不能最佳化材料")
        seen = _plan_posts(page)
        _installed(data_dir, launcher, unit)
        with page.expect_response(lambda response: urlsplit(response.url).path == "/api/gradient/surrogates") as event:
            _tick(page)
        event.value.finished()
        _flush(page)
        assert seen == [], f"替身建好時替開不了的那份方案送了預覽：{seen}"
        for block in BLOCKS:
            expect(page.locator(f"#{block}")).to_be_hidden()
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "status of 400" not in error])


def test_reading_the_same_scheme_again_voids_its_old_preview_until_the_reply_is_back(browser: Browser, tmp_path: Path) -> None:
    """抓同一份方案再按一次「讀這份方案的開跑選項」、回覆還沒回來（或回來是開不了）時，上一次讀出來的預覽還能開跑。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        starts = _count_starts(page)
        held = _hold_plan(page, NAME)
        _switch(page, NAME)
        _poll_once(page)
        _force_start(page)
        assert starts == [] and launcher.launched == [], f"重讀同一份方案、回覆還沒回來時送出了開跑請求 {starts}"
        assert len(held) == 1
        with page.expect_response(lambda response: urlsplit(response.url).path == _plan_path(NAME)) as event:
            held[0].fulfill(status=400, json={"error": "方案在別處被改過，沒有交給搜尋的區了"})
        event.value.finished()
        expect(page.locator("#scheme-message")).to_contain_text("這一間還不能最佳化材料：方案在別處被改過")
        _force_start(page)
        assert starts == [] and launcher.launched == [], f"重讀同一份方案、這一次開不了時送出了開跑請求 {starts}"
        for block in BLOCKS:
            expect(page.locator(f"#{block}")).to_be_hidden()
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "status of 400" not in error])


def test_opening_the_page_without_a_scheme_lets_the_only_scheme_be_picked(browser: Browser, tmp_path: Path) -> None:
    """審查 #1374：側欄直接點進來（網址沒帶方案）、只有一份方案。以前下拉顯示著它、選它不會發 change，那一份永遠讀不出來；
    現在最上面一個空的「選一份方案…」，選那一份就讀；換方案前先把上一份排好還沒送的自動預覽收掉。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#scheme-pick option")).to_have_text(["選一間…", NAME])
        expect(page.locator("#scheme-pick")).to_have_value("")
        expect(page.locator("#plan-block")).to_be_hidden()
        _switch(page, NAME)
        expect(page.locator("#plan-table svg")).to_be_visible()
        open_zone(page)
        expect(page.locator("#zone-card")).to_be_visible()
        _clean(page, watched.page_errors + watched.console_errors)


def test_switching_schemes_takes_the_old_baseline_row_and_zone_card_away_until_the_new_one_lands(
        browser: Browser, tmp_path: Path) -> None:
    """審查 #1374、#1742：03 頁不再有 #baseline-block；從甲換到乙、乙的開跑選項還沒回來時右欄那張卡收起來。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#baseline-block")).to_have_count(0)
        open_zone(page)
        expect(page.locator("#zone-card")).to_be_visible()
        held = _hold_plan(page, SECOND)
        _switch(page, SECOND)
        expect(page.locator("#zone-card")).to_be_hidden()
        _release(page, held, SECOND)
        open_zone(page)
        expect(page.locator("#zone-card")).to_be_visible()
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_build_form_of_the_last_scheme_does_not_build_the_next_one(browser: Browser, tmp_path: Path) -> None:
    """Astra 補審 #1204-1、#1742、審查考卷漏洞 3：甲在進階填了完整解上限 999，換到乙；乙的開跑選項回來了、建模預設還在路上，
    這時真的按開始不會把甲的 999 帶給乙（實查送出內文與命令列），乙的建模預設回來後預算格是乙自己的預設。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.locator("#run-options summary").click()
        expect(page.locator("#max-full-solves")).to_have_value("1000")
        page.locator("#max-full-solves").fill("999")
        held: list[Route] = []
        page.route(f"**/api/gradient/schemes/{SECOND}/surrogate/plan", lambda route: held.append(route), times=1)
        _switch(page, SECOND)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(25)
        expect(page.locator("#max-full-solves")).to_have_value("")
        with page.expect_response(lambda response: response.request.method == "POST"
                                  and urlsplit(response.url).path == f"/api/gradient/schemes/{SECOND}/start") as started:
            page.locator("#start").click()
        assert started.value.ok, started.value.text()
        sent = json.loads(started.value.request.post_data or "{}")
        assert "max_full_solves" not in sent, sent
        assert len(launcher.launched) == 1
        assert "--max-full-solves" not in launcher.launched[0][1]
        unit = launcher.launched[0][0]
        from aosr.gui import gradient_exec
        from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX
        from aosr.gui.surrogate_slots import SLOTS_DIR
        build_id = unit.removeprefix(BUILD_UNIT_PREFIX)
        assert launcher.is_active(unit), "服務已消失，伺服器可能把失敗誤判成中斷"
        gradient_exec.write_exit(data_dir / SLOTS_DIR / "builds" / build_id / "steps" / "0.exit.json",
                                 gradient_exec.StepExit(exit_code=1, error=None, finished_at=1.0))
        launcher.active.discard(unit)
        _tick(page)
        held[0].continue_()
        expect(page.locator("#max-full-solves")).to_have_value("1000")
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_rebuild_from_another_schemes_job_does_not_carry_this_schemes_budget(browser: Browser, tmp_path: Path) -> None:
    """Astra 第六批補審第 3 條、#1742：甲在進階打了完整解上限 999，切換到替身曾被拒收的乙，
    乙的預算格回到乙自己的預設（不帶甲的 999），左欄顯示重建提示。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(SECOND, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(view["job_id"])
    (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
    _finish(data_dir, launcher, view, 1)
    with _serve(data_dir, launcher) as url, \
            _open(browser, f"{url}/gradient?scheme={NAME}&job={job_id}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("先準備的資料核不過")
        page.locator("#run-options summary").click()
        page.locator("#max-full-solves").fill("999")
        with page.expect_response(lambda response: urlsplit(response.url).path.endswith(f"/{SECOND}/surrogate/plan")) as event:
            _switch(page, SECOND)
        defaults = event.value.json()["defaults"]
        expect(page.locator("#rebuild-note")).to_be_visible()
        _flush(page)
        assert str(defaults["max_full_solves"]) != "999"
        expect(page.locator("#max-full-solves")).to_have_value(str(defaults["max_full_solves"]))
        _clean(page, watched.page_errors + watched.console_errors)


JOBS_PATH = "/api/gradient/jobs"


def _same_path(path: str) -> Callable[[str], bool]:
    """只比網址的路徑、不管問號後面：開跑網址帶 ?checked=<輸入版本>（#1518）。"""
    return lambda url: urlsplit(url).path == path


def _hold_reply(page: Page, path: str) -> list[Route]:
    held: list[Route] = []
    page.route(_same_path(path), lambda route: held.append(route))
    return held


def _release_reply(page: Page, held: list[Route], path: str) -> None:
    assert len(held) == 1
    with page.expect_response(lambda response: urlsplit(response.url).path == path) as event:
        held[0].continue_()
    assert event.value.ok
    event.value.finished()
    _flush(page)


def _fail_reply(page: Page, path: str) -> Callable[[str], bool]:
    """這條路徑回 500；回傳比對網址的那支，要拿掉時交給 page.unroute。"""
    matcher = _same_path(path)
    page.route(matcher, lambda route: route.fulfill(status=500, json={"error": "暫時讀不到"}))
    return matcher


def _stopped_job(data_dir: Path, launcher: FakeLauncher, scheme: str) -> str:
    job = _jobs(data_dir, launcher).start(scheme, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _finish(data_dir, launcher, job, EXIT_STOPPED)
    return str(job["job_id"])


@pytest.mark.parametrize("choose_plan", [True, False], ids=["plan", "job"])
def test_a_late_start_reply_keeps_the_latest_selection(browser: Browser, tmp_path: Path, choose_plan: bool) -> None:
    """開跑成功前已讀另一份開跑方案或重選舊工作，晚到的開跑回覆不能改掉這次選擇。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    _add_scheme(data_dir, THIRD, THREE_ZONES)
    launcher = FakeLauncher()
    old = _stopped_job(data_dir, launcher, SECOND)
    query = f"scheme={NAME}&job={old}"
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?{query}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-title")).to_contain_text(old[:8])
        start_path = f"/api/gradient/schemes/{NAME}/start"
        held = _hold_reply(page, start_path)
        with page.expect_request(lambda request: urlsplit(request.url).path == start_path):
            page.locator("#start").click()
        if choose_plan:
            _switch(page, THIRD)
            expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        else:
            pick_record(page, old)
        chosen_url = page.url
        _release_reply(page, held, start_path)
        assert page.url == chosen_url
        expect(page.locator("#back-to-input")).to_have_attribute("href", f"/?scheme={THIRD if choose_plan else SECOND}&step=03")
        expect(page.locator("#scheme-pick")).to_have_value(THIRD if choose_plan else NAME)
        expect(page.locator("#job-title")).to_contain_text(old[:8])


@pytest.mark.parametrize("saved_owner", [False, True], ids=["fallback", "wrong-job-scheme"])
def test_a_recovered_job_list_corrects_the_return_link_and_url(browser: Browser, tmp_path: Path, saved_owner: bool) -> None:
    """清單與單筆查詢先讀不到，清單恢復後，用它確認的歸屬修正返回連結和書籤。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    job = _stopped_job(data_dir, launcher, NAME)
    query = f"scheme={SECOND}&job={job}"
    if saved_owner:
        query += f"&jobScheme={SECOND}"
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient", fake_clock=True) as watched:
        page = watched.page
        failing_jobs = _fail_reply(page, JOBS_PATH)
        _fail_reply(page, f"{JOBS_PATH}/{job}")
        page.goto(f"{base}/gradient?{query}", wait_until="domcontentloaded")
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        back = page.locator("#back-to-input")
        expect(back).to_have_attribute("href", f"/?scheme={SECOND}&step=03")
        _flush(page)
        page.unroute(failing_jobs)
        _poll_once(page)
        open_records(page)
        expect(page.locator(f'#job-list tr[data-job="{job}"]')).to_be_visible()
        expect(back).to_have_attribute("href", f"/?scheme={NAME}&step=03")
        assert parse_qs(urlsplit(page.url).query) == {"scheme": [SECOND], "job": [job], "jobScheme": [NAME]}


def test_a_rebuild_waiting_for_its_job_keeps_the_new_plan(browser: Browser, tmp_path: Path) -> None:
    """看乙的被拒收舊工作時暫扣輪詢查工作的回覆，換方案到丙後才放行，返回連結與選擇都要留在丙。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    _add_scheme(data_dir, THIRD, THREE_ZONES)
    launcher = FakeLauncher()
    job = _jobs(data_dir, launcher).start(SECOND, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(job["job_id"])
    (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
    _finish(data_dir, launcher, job, 1)
    query = f"scheme={NAME}&job={job_id}"
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?{query}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("先準備的資料核不過")
        expect(page.locator("#job-rebuild")).to_have_count(0)
        job_path = f"{JOBS_PATH}/{job_id}"
        held = _hold_reply(page, job_path)
        rebuild_plan = _hold_plan(page, SECOND)
        with page.expect_request(lambda request: urlsplit(request.url).path == job_path):
            _tick(page)
        _switch(page, THIRD)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        chosen_url = page.url
        _release_reply(page, held, job_path)
        assert page.url == chosen_url
        expect(page.locator("#back-to-input")).to_have_attribute("href", f"/?scheme={THIRD}&step=03")
        expect(page.locator("#scheme-pick")).to_have_value(THIRD)
        assert rebuild_plan == []


def test_the_blank_option_keeps_the_last_plan_before_and_after_reload(browser: Browser, tmp_path: Path) -> None:
    """從只記工作的書籤進頁，先選方案再選空白，返回目標與選單都要保留上一次明確選擇。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    job = _stopped_job(data_dir, launcher, NAME)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?job={job}") as watched:
        page = watched.page
        pick = page.locator("#scheme-pick")
        expect(pick).to_have_value("")
        _switch(page, SECOND)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        chosen_url = page.url
        pick.select_option("")
        back = page.locator("#back-to-input")
        expect(back).to_have_attribute("href", f"/?scheme={SECOND}&step=03")
        expect(pick).to_have_value(SECOND)
        assert page.url == chosen_url
        page.reload()
        expect(back).to_have_attribute("href", f"/?scheme={SECOND}&step=03")
        expect(pick).to_have_value(SECOND)


def test_a_job_owner_sets_the_return_link_while_progress_is_pending(browser: Browser, tmp_path: Path) -> None:
    """清單讀不到，單筆工作先回來，進度明細還扣著時就要能返回工作所屬方案。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    job = _stopped_job(data_dir, launcher, NAME)
    job_path = f"{JOBS_PATH}/{job}"
    detail = f"/api/gradient/runs/{job}/detail"
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient", fake_clock=True) as watched:
        page = watched.page
        _fail_reply(page, JOBS_PATH)
        held = _hold_reply(page, detail)
        with page.expect_response(lambda response: urlsplit(response.url).path == job_path) as event:
            with page.expect_request(lambda request: urlsplit(request.url).path == detail):
                page.goto(f"{base}/gradient?scheme={SECOND}&job={job}", wait_until="domcontentloaded")
        assert event.value.json()["scheme_id"] == NAME
        expect(page.locator("#back-to-input")).to_have_attribute("href", f"/?scheme={NAME}&step=03")
        _release_reply(page, held, detail)
        expect(page.locator("#job-title")).to_contain_text(job[:8])


def test_a_job_link_remembers_its_owner_before_requests_return_on_reload(browser: Browser, tmp_path: Path) -> None:
    """按「看這一跑」產生的網址重整，清單及單筆工作都還沒回覆時，返回連結就要指向工作歸屬。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    job = _stopped_job(data_dir, launcher, NAME)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={SECOND}") as watched:
        page = watched.page
        job_path = f"{JOBS_PATH}/{job}"
        _hold_reply(page, JOBS_PATH)
        _hold_reply(page, job_path)
        with page.expect_request(lambda request: urlsplit(request.url).path == job_path):
            pick_record(page, job)
        chosen_url = page.url
        with page.expect_request(lambda request: urlsplit(request.url).path == JOBS_PATH):
            page.reload(wait_until="domcontentloaded")
        assert page.url == chosen_url
        expect(page.locator("#back-to-input")).to_have_attribute("href", f"/?scheme={NAME}&step=03")


def _hold_first_reply(page: Page, path: str) -> list[Route]:
    """扣住第一次查詢，後來的查詢直接交給伺服器。"""
    held: list[Route] = []

    def handle(route: Route) -> None:
        if held:
            route.continue_()
        else:
            held.append(route)

    page.route(f"**{path}", handle)
    return held


def _snapshot_without_surrogate(page: Page, held: list[Route]) -> APIResponse:
    """讓伺服器先算完沒替身的預覽，回覆仍扣在瀏覽器外面。"""
    _flush(page)
    assert len(held) == 1
    response = held[0].fetch()
    assert response.ok and not response.json()["surrogate"]["found"]
    return response


def _deliver_plan(page: Page, route: Route, response: APIResponse, scheme: str) -> None:
    with page.expect_response(lambda reply: urlsplit(reply.url).path == _plan_path(scheme)) as event:
        route.fulfill(response=response)
    event.value.finished()
    _flush(page)


def _install_and_poll(page: Page, data_dir: Path, launcher: FakeLauncher) -> None:
    """寫入替身，讓頁面先收到這一跑已經安裝的狀態。"""
    unit = launcher.launched[-1][0]
    _place_surrogate(data_dir, _axis_scheme())
    _installed(data_dir, launcher, unit)
    build_id = unit.removeprefix(BUILD_UNIT_PREFIX)
    for _ in range(3):  # 放檔之前就送出去的那一趟輪詢可能這時才回來，寫的是放檔前的狀態；再輪詢一次才是放檔後的
        with page.expect_response(lambda reply: urlsplit(reply.url).path == "/api/gradient/surrogates") as event:
            _tick(page)
        states = [item["state"] for item in event.value.json()["builds"] if item["build_id"] == build_id]
        if states == ["installed"]:
            break
    assert states == ["installed"]
    _flush(page)


def test_install_seen_while_reading_a_shared_surrogate_refreshes_the_new_plan(browser: Browser, tmp_path: Path) -> None:
    """乙的預覽先算出甲乙共用的替身還沒裝，輪詢先說裝好了，才送達乙的舊回覆。"""
    data_dir = _data(tmp_path, surrogate=False)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        posts = _plan_posts(page)
        held = _hold_first_reply(page, _plan_path(SECOND))
        _switch(page, SECOND)
        before = _snapshot_without_surrogate(page, held)
        _install_and_poll(page, data_dir, launcher)
        assert posts == [f"{base}{_plan_path(SECOND)}"]
        _deliver_plan(page, held[0], before, SECOND)
        _poll_once(page)
        _poll_once(page)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        expect(page.locator("#prepare-hint")).to_be_hidden()
        assert posts == [f"{base}{_plan_path(SECOND)}", f"{base}{_plan_path(SECOND)}"]
        assert (watched.console_errors, watched.page_errors) == ([], [])


def test_an_older_preview_with_the_same_options_cannot_undo_installation(browser: Browser, tmp_path: Path) -> None:
    """兩份預覽都用 45 步。已安裝的回覆先畫，扣住的舊回覆後到，小字不重現且步數維持 45。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        # 先把開跑準備停掉（避免安裝後立刻開搜尋佔著機器），只驗證替身安裝與舊預覽競態
        page.locator("#stop-prepare").click()
        page.locator("#run-options summary").click()
        held = _hold_first_reply(page, _plan_path(NAME))
        with page.expect_request(lambda request: urlsplit(request.url).path == _plan_path(NAME)):
            page.locator("#max-steps").fill("45")
        before = _snapshot_without_surrogate(page, held)
        posts = _plan_posts(page)
        with page.expect_response(lambda reply: urlsplit(reply.url).path == _plan_path(NAME)) as new_preview:
            _install_and_poll(page, data_dir, launcher)
        assert new_preview.value.request.post_data_json == held[0].request.post_data_json
        expect(page.locator("#prepare-hint")).to_be_hidden()
        _deliver_plan(page, held[0], before, NAME)
        expect(page.locator("#prepare-hint")).to_be_hidden()
        expect(page.locator("#plan-arguments")).to_contain_text("--max-steps 45")
        assert posts == [f"{base}{_plan_path(NAME)}"]
        assert (watched.console_errors, watched.page_errors) == ([], [])


def _refused_job(data_dir: Path, launcher: FakeLauncher, scheme: str) -> str:
    job = _jobs(data_dir, launcher).start(scheme, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(job["job_id"])
    (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
    _finish(data_dir, launcher, job, 1)
    return job_id


@pytest.mark.parametrize("rebuild_missing", [False, True], ids=["blank-option", "missing-job-scheme"])
def test_a_pending_plan_never_becomes_a_preview_for_the_blank_scheme(browser: Browser, tmp_path: Path,
                                                                       rebuild_missing: bool) -> None:
    """從空白頁選乙並扣住回覆，再選空白或看著已移除方案的被拒收工作。保留乙，開跑網址要有乙。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    launcher = FakeLauncher()
    query = ""
    if rebuild_missing:
        job = _refused_job(data_dir, launcher, NAME)
        (data_dir / "schemes" / f"{NAME}.json").unlink()
        query = f"?job={job}"
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient{query}", fake_clock=True) as watched:
        page = watched.page
        pick = page.locator("#scheme-pick")
        expect(pick).to_have_value("")
        starts = _count_starts(page)
        held = _hold_plan(page, SECOND)
        _switch(page, SECOND)
        if rebuild_missing:
            expect(pick.locator(f'option[value="{NAME}"]')).to_have_count(0)
            expect(page.locator("#job-rebuild")).to_have_count(0)
            _flush(page)
        else:
            pick.select_option("")
        expect(pick).to_have_value(SECOND)
        expect(page.locator("#start")).to_be_disabled()
        _release(page, held, SECOND)
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        if rebuild_missing:
            # 乙與已移除的甲共用被拒收的那一格替身：按開始會先準備重建
            expect(page.locator("#prepare-progress")).to_contain_text("先準備中")
        else:
            expect(page.locator("#job-title")).to_contain_text(f"這一次：{SECOND}")
        assert starts == [f"/api/gradient/schemes/{SECOND}/start"]
        assert (watched.console_errors, watched.page_errors) == ([], [])


def test_a_late_start_refusal_does_not_report_or_query_a_surrogate_for_the_new_plan(browser: Browser,
                                                                                   tmp_path: Path) -> None:
    """甲的開跑被拒時頁面已顯示乙，不能在乙底下說要建甲的替身，或去問乙的建模選項。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, f"{base}/gradient?scheme={NAME}") as watched:
        page = watched.page
        start_path = f"/api/gradient/schemes/{NAME}/start"
        held = _hold_reply(page, start_path)
        with page.expect_request(lambda request: urlsplit(request.url).path == start_path):
            page.locator("#start").click()
        _switch(page, SECOND)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 1 區")
        _flush(page)
        other_path = f"/api/gradient/schemes/{SECOND}/surrogate/plan"
        other_plans = _hold_reply(page, other_path)
        with page.expect_response(lambda reply: urlsplit(reply.url).path == start_path) as event:
            held[0].fulfill(status=409, json={"needs": "surrogate", "error": "甲的替身要重建", "slot": "/old-slot"})
        event.value.finished()
        _flush(page)
        assert (page.locator("#start-message").inner_text(), [route.request.url for route in other_plans]) == ("", [])
        expect(page.locator("#start")).to_be_enabled()


def test_the_first_rebuild_reply_cannot_return_to_the_old_job_scheme(browser: Browser, tmp_path: Path) -> None:
    """控制組：乙的舊工作輪詢回覆晚到，丙的選擇、預覽、返回連結都要留著。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    _add_scheme(data_dir, THIRD, THREE_ZONES)
    launcher = FakeLauncher()
    job = _refused_job(data_dir, launcher, SECOND)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={NAME}&job={job}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-state")).to_contain_text("先準備的資料核不過")
        job_path = f"{JOBS_PATH}/{job}"
        held = _hold_first_reply(page, job_path)
        with page.expect_request(lambda request: urlsplit(request.url).path == job_path):
            _tick(page)
        _flush(page)
        assert len(held) == 1
        snapshot = held[0].fetch()
        assert snapshot.json()["scheme_id"] == SECOND
        _switch(page, THIRD)
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        posts = _plan_posts(page)
        with page.expect_response(lambda reply: urlsplit(reply.url).path == job_path) as event:
            held[0].fulfill(response=snapshot)
        event.value.finished()
        _flush(page)
        expect(page.locator("#scheme-pick")).to_have_value(THIRD)
        expect(page.locator("#back-to-input")).to_have_attribute("href", f"/?scheme={THIRD}&step=03")
        expect(page.locator("#plan-summary")).to_contain_text("最佳化材料 3 區")
        assert posts == []
