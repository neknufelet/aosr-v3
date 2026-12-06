"""#1735：在哪一頁都能一鍵回到正在算的那一跑（頂列「正在算 …　回去看 ▸」、02 沒方案不留空白、
02 打開正在搜擺位的那一份就是算的畫面、執行紀錄「到這一跑 ▸」、04 寫明還在算）。

搜尋與第三階段清單換成假的回覆（只考頁面這一段）；方案是考卷自編的書架腳架房間（flow_project），名字自編，
不是哪一間真的房間。
"""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher

NAME = "nav-running-a"  # 正在算的那一份
OTHER = "nav-running-b"  # 別份
JOB = "job-1735"
RUNNING_HREF = f"/search-start?scheme={NAME}&job={JOB}"


def _data(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    for name in (NAME, OTHER):
        document = flow_project("stand").model_dump(mode="json") | {"scheme_id": name}
        (data_dir / "schemes" / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def _job(state: str = "searching", *, scheme: str = NAME, stage_one: bool = False) -> dict[str, object]:
    return {"job_id": JOB, "scheme_id": scheme, "stage_one": stage_one, "created_at": 10.0, "state": state,
            "search_id": "s-1735", "actions": {"stop": True}, "steps": [], "state_text": "搜尋中", "summary": "",
            "outer": "", "search_url": ""}


def _listing(*jobs: dict[str, object], busy: str | None = None) -> dict[str, object]:
    return {"jobs": list(jobs), "busy": busy, "busy_problem": None}


def _answer(page: Page, base: str, replies: dict[str, object]) -> None:
    """搜尋與第三階段清單照 replies 回；沒列到的路徑（讀方案、讀排名…）照舊送給真的伺服器。"""
    def answer(route: Route) -> None:
        key = route.request.url.removeprefix(base).split("?")[0]
        if key in replies:
            route.fulfill(json=replies[key])
        else:
            route.continue_()
    page.route(f"{base}/api/search-jobs**", answer)
    page.route(f"{base}/api/gradient/jobs", answer)


def _running() -> dict[str, object]:
    return {"/api/search-jobs": _listing(_job(), busy=JOB), "/api/gradient/jobs": _listing(),
            f"/api/search-jobs/{JOB}/placements": {"trials": [], "rows": []}}


def _idle() -> dict[str, object]:
    return {"/api/search-jobs": _listing(), "/api/gradient/jobs": _listing()}


def test_every_page_shows_the_running_job_and_nothing_when_idle(browser: Browser, tmp_path: Path) -> None:
    """有一場搜擺位在算：四頁頂列都有「正在算 …　回去看 ▸」、連到那一跑、02 那格有小橘點；沒在算時四頁都沒有。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        replies = _running()
        _answer(page, base, replies)
        for path in ("/", "/?step=04", "/searches", f"/search-start?scheme={OTHER}"):
            page.goto(base + path)
            top = page.locator("#top-running")
            expect(top).to_have_text(f"正在算 {NAME} · 搜擺位中　回去看 ▸")
            expect(top).to_have_attribute("href", RUNNING_HREF)
            expect(top).to_have_attribute("title", "搜尋中")
            expect(page.locator(".app-steps a").nth(1).locator(".top-running-dot")).to_have_attribute("aria-label", "正在算")
        replies.update(_idle())
        for path in ("/", "/?step=04", "/searches", f"/search-start?scheme={OTHER}"):
            page.goto(base + path)
            expect(page.locator("#top-running")).to_have_count(0)
        assert watched.page_errors == []


def test_the_top_step_02_from_the_search_log_carries_the_last_opened_scheme(browser: Browser, tmp_path: Path) -> None:
    """先開過 /?scheme=A 再去搜尋紀錄頁：點頂列 02，網址要帶上上次打開的那一份，不留一大片空白。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, base, _idle())
        page.goto(f"{base}/?scheme={NAME}")
        page.goto(f"{base}/searches")
        expect(page.locator(".app-steps a[aria-current]")).to_have_count(0)  # 搜尋紀錄不是 04 結果
        expect(page.locator(".app-top .title.shown")).to_be_visible()
        page.locator(".app-steps a").nth(1).click()
        page.wait_for_url(f"{base}/search-start?scheme={NAME}")
        assert watched.page_errors == []


def test_02_without_a_scheme_offers_the_running_one(browser: Browser, tmp_path: Path) -> None:
    """02 沒帶方案、清單也沒有上次那一份：看得到「還沒打開方案。」與「打開正在算的 … ▸」，平面圖與執行紀錄藏起來；
    下拉寫明哪一份在算。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, base, _running())
        page.goto(f"{base}/search-start")
        expect(page.locator("#ss-empty")).to_be_visible()
        expect(page.locator("#ss-empty")).to_contain_text("還沒打開方案。")
        opening = page.locator("#ss-empty a.ss-running")
        expect(opening).to_have_text(f"打開正在算的 {NAME} ▸")
        expect(opening).to_have_attribute("href", RUNNING_HREF)
        expect(page.locator("#ss-empty button")).to_have_text("選一份方案 ▾")
        expect(page.locator("#ss-plan")).to_be_hidden()
        expect(page.locator("#run-log")).to_be_hidden()
        expect(page.locator("#scheme-pick option")).to_have_text([f"{NAME}　· 正在搜擺位", OTHER])
        assert watched.page_errors == []


def test_opening_the_scheme_that_is_running_locks_the_right_column(browser: Browser, tmp_path: Path) -> None:
    """讀進正在搜擺位的那一份：右欄出現鎖住的說明、欄位停用、頁底不寫紅字；那一跑算完就全部解開。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        replies = _running()
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={NAME}")
        expect(page.locator("#now-front")).to_be_visible()
        expect(page.locator("#ss-locked")).to_contain_text("正在搜擺位：下面是這一跑用的設定，先鎖住。")
        expect(page.locator("#now-front")).to_be_disabled()
        expect(page.locator("#add-keep-out")).to_be_disabled()
        expect(page.locator("#busy-line")).to_be_hidden()
        expect(page.locator("#start")).to_be_disabled()  # 不寫紅字，但機器還被這一跑佔著：照舊不准再開一跑
        expect(page.locator("#ss-tab-cloud")).to_be_enabled()  # 右欄分頁照常能切
        replies["/api/search-jobs"] = _listing(_job("done"))
        page.clock.run_for(5100)
        page.clock.run_for(5100)
        expect(page.locator("#ss-locked")).to_have_count(0)
        expect(page.locator("#now-front")).to_be_enabled()
        expect(page.locator("#add-keep-out")).to_be_enabled()
        assert watched.page_errors == []


def test_the_run_log_button_goes_to_that_run(browser: Browser, tmp_path: Path) -> None:
    """執行紀錄的按鈕改「到這一跑 ▸」：第二階段換到 02 那一跑（網址帶 job），第一階段回 01。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        replies: dict[str, object] = {"/api/search-jobs": _listing(_job("done")), "/api/gradient/jobs": _listing()}
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={OTHER}")
        expect(page.locator("#job-list button")).to_have_text("到這一跑 ▸")
        page.evaluate("document.getElementById('run-log').open = true")
        page.locator("#job-list button").click()
        page.wait_for_url(f"{base}{RUNNING_HREF}")
        expect(page.locator("#job-block")).to_be_visible()
        replies["/api/search-jobs"] = _listing(_job("done", stage_one=True))
        page.goto(f"{base}/search-start?scheme={OTHER}")
        page.evaluate("document.getElementById('run-log').open = true")
        page.locator("#job-list button").click()
        page.wait_for_url(f"{base}/?scheme={NAME}")
        assert watched.page_errors == []


def test_the_results_drawer_says_the_scheme_is_still_running(browser: Browser, tmp_path: Path) -> None:
    """04 結果：這一份方案正在算時多一塊橘框「這份方案還在算：…」，連到那一跑；不在算就不出現；
    「查舊的搜尋紀錄 ▸」字換了、連結不變。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        replies = _running()
        _answer(page, base, replies)
        page.goto(f"{base}/?step=04&scheme={NAME}")
        box = page.locator("#results-running")
        expect(box).to_be_visible()
        expect(box).to_contain_text("這份方案還在算：搜擺位中，算完才有結果列在這裡")
        expect(box.locator("a")).to_have_text("回去看 ▸")
        expect(box.locator("a")).to_have_attribute("href", RUNNING_HREF)
        expect(page.locator("#results-searches")).to_have_text("查舊的搜尋紀錄 ▸")
        expect(page.locator("#results-searches")).to_have_attribute("href", "/searches")
        replies.update(_idle())
        page.goto(f"{base}/?step=04&scheme={NAME}")
        expect(page.locator("#results-running")).to_be_hidden()
        assert watched.page_errors == []


def test_review_fixes_on_the_02_page(browser: Browser, tmp_path: Path) -> None:
    """審查 #1735 第 2、4、5、9 條：鎖著時被放開的欄位會再鎖回去；同一場「接續」後頁底重追、右欄鎖上；
    「選一份方案 ▾」按了選單留著；同一跑還在算時頂列那一顆不重建、鍵盤焦點留著。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        replies: dict[str, object] = {"/api/search-jobs": _listing(_job("stopped")), "/api/gradient/jobs": _listing(),
                                      f"/api/search-jobs/{JOB}/placements": {"trials": [], "rows": []}}
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={NAME}")
        expect(page.locator("#now-front")).to_be_enabled()
        replies["/api/search-jobs"] = _listing(_job(), busy=JOB)  # 同一場被接續：job id 沒變
        page.clock.run_for(5100)
        page.clock.run_for(5100)
        expect(page.locator("#ss-locked")).to_be_visible()
        expect(page.locator("#now-front")).to_be_disabled()
        page.evaluate("document.getElementById('now-front').disabled = false")  # 右欄重畫把它放開
        expect(page.locator("#now-front")).to_be_disabled()
        top = page.locator("#top-running")
        top.focus()
        page.clock.run_for(5100)
        expect(top).to_be_focused()
        page.goto(f"{base}/search-start")
        expect(page.locator("#ss-empty")).to_be_visible()
        page.locator("#ss-empty p").first.click()  # 點外面：頂列自動打開的選單收起來
        expect(page.locator("#source-menu")).to_be_hidden()
        page.locator("#ss-empty button").click()
        expect(page.locator("#source-menu")).to_be_visible()
        assert watched.page_errors == []


def test_review_fixes_on_links_and_slow_lists(browser: Browser, tmp_path: Path) -> None:
    """審查 #1735 第 1、3、7、8 條：指名方案的連結帶 data-keep-scheme；右欄存不成時「到這一跑 ▸」留在這一頁；
    頁面自己讀到的方案先於上次打開的那一份；工作清單一直不回，02 照樣讀得進方案。"""
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        replies: dict[str, object] = {"/api/search-jobs": _listing(_job("done")), "/api/gradient/jobs": _listing()}
        _answer(page, base, replies)
        page.goto(f"{base}/search-start?scheme={OTHER}")
        page.evaluate("window.pendingSaves = () => Promise.resolve(false)")
        page.evaluate("document.getElementById('run-log').open = true")
        page.locator("#job-list button").click()
        expect(page.locator("#job-message")).to_have_text("右欄有改動沒存成，先處理再換頁")
        assert f"scheme={OTHER}" in page.url
        replies.update(_running())
        page.goto(f"{base}/?scheme={OTHER}")
        expect(page.locator("#top-running")).to_have_attribute("data-keep-scheme", "1")
        page.goto(f"{base}/searches")
        page.evaluate(f"document.body.dataset.scheme = {json.dumps(NAME)}")
        page.locator(".app-steps a").nth(1).click()
        page.wait_for_url(f"{base}/search-start?scheme={NAME}")
        page.unroute(f"{base}/api/gradient/jobs")
        page.route(f"{base}/api/gradient/jobs", lambda route: None)  # 一直不回
        page.goto(f"{base}/search-start?scheme={OTHER}")
        expect(page.locator("#now-front")).to_be_visible(timeout=3000)
        assert watched.page_errors == []


def test_go_back_from_01_with_unsaved_edits_keeps_the_running_scheme(browser: Browser, tmp_path: Path) -> None:
    """審查 #1735 第 1 條：01 開著別份、改了沒存，按頂列「正在算 … 回去看 ▸」、選「不存走」——網址要是正在算的那一份與那一跑，
    不准被 01 的離頁那一問換成開著的這一份（換了就帶著別份的 job 開這一份）。"""
    from tests.engine._input_page_steps import no_autosave, reveal
    from tests.engine.test_gui_zone_elevation_browser import _open_scheme
    with _serve(_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, base, _running())
        page.goto(base)
        _open_scheme(page, OTHER)
        no_autosave(page)
        field = reveal(page, "#speaker-left-x")
        field.fill(str(round(float(field.input_value()) + 0.1, 3)))
        field.press("Tab")
        page.locator("#top-running").click()
        expect(page.locator("#leave-edits")).to_be_visible()
        page.get_by_role("button", name="不存走", exact=True).click()
        page.wait_for_url(f"{base}{RUNNING_HREF}")
        assert watched.page_errors == []
