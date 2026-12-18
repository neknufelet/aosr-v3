"""#1994：02 按頂列「讀這份」之後、方案還沒讀回來的那一小段，頁面方案名字是空的；這時按「開始搜擺位」或頁底「用第 N 組，下一步」，
舊版兩個都默默沒反應（橘鈕那一句被讀完時清掉、採用那一下直接丟掉）。考卷把 ``/api/search-jobs/schemes/{名字}`` 那一筆回覆扣住，
按下去之後再放：要嘛等的那一段按鈕停用並說在等，放了之後照讀到的那一份開跑或寫回，不准無聲不見；讀不到就照講。

方案是考卷自編的書架腳架房間（``flow_project``），不是哪一間真的房間（#314）；頁底那一場的搜尋清單是假的回覆。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_results_late_browser import _answer, _job, _placed, _rows, _scheme, _until
from tests.engine.test_gui_search_start_ia02_browser import _data
from tests.engine._search_tab import on_tab

READ = f"/api/search-jobs/schemes/{NAME}"


def _reload_held(page: Page, held: dict[str, list[Route]]) -> Route:
    """從此扣住讀方案那一筆，按頂列「讀這份」，等到那一筆真的發出去、被扣住為止；回扣住的那一筆。"""
    held[READ] = []
    page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", NAME)
    route = _until(page, held[READ])
    page.wait_for_function("() => window.searchSchemeName() === null")
    return route


def _release(held: dict[str, list[Route]], route: Route) -> None:
    del held[READ]
    route.continue_()


def test_start_pressed_while_the_scheme_is_being_read_waits_and_then_starts(browser: Browser, tmp_path: Path) -> None:
    """讀方案扣住時按橘鈕：等的那一段橘鈕停用、講「等方案讀完…」；放了之後照讀到的這一份開跑（命令列真的叫到一次）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    held: dict[str, list[Route]] = {}
    with _serve(data_dir, launcher) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, url, {}, held)
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        route = _reload_held(page, held)
        on_tab(page, "#start").click()
        expect(page.locator("#start")).to_be_disabled()
        expect(page.locator("#start-message")).to_have_text("等方案讀完…")
        with page.expect_request(lambda request: request.method == "POST" and "/start" in request.url, timeout=15_000):
            _release(held, route)
        for _ in range(200):
            if launcher.launched:
                break
            page.wait_for_timeout(50)
        assert len(launcher.launched) == 1, launcher.launched
        assert watched.page_errors == []


def test_start_pressed_while_a_read_fails_says_so(browser: Browser, tmp_path: Path) -> None:
    """讀方案扣住時按橘鈕、那一筆回失敗：不開跑，橘鈕下面照講「方案沒讀到」，不准那一下無聲不見。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    held: dict[str, list[Route]] = {}
    with _serve(data_dir, launcher) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, url, {}, held)
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        route = _reload_held(page, held)
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_have_text("等方案讀完…")
        del held[READ]
        route.fulfill(status=500, json={"error": "考卷讓這一次讀不到"})
        expect(page.locator("#start-message")).to_have_text("方案沒讀到，沒有開跑；請在頂列再按「讀這份」")
        page.wait_for_timeout(300)
        assert launcher.launched == []
        assert watched.page_errors == []


def test_use_pressed_while_the_scheme_is_being_read_writes_back_after_it_arrives(browser: Browser, tmp_path: Path) -> None:
    """讀方案扣住時按頁底「用第 1 組，下一步」：放了之後照讀到的這一份寫回那一組、往 03 走，不准這一下默默丟掉。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    held: dict[str, list[Route]] = {}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, url, replies, held)
        page.route(lambda address: "step=03" in address, lambda route: route.fulfill(status=204))
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=NAME)
        route = _reload_held(page, held)
        go.click()
        expect(page.locator("#pr-note")).to_have_text("等方案讀完…")
        with page.expect_request(lambda request: "step=03" in request.url, timeout=15_000):
            _release(held, route)
        stored = cast(Record, json.loads(_scheme(data_dir).read_text(encoding="utf-8")))
        assert stored["speakers"] == placed["speakers"]
        assert watched.page_errors == []


def test_use_pressed_while_a_read_fails_says_so(browser: Browser, tmp_path: Path) -> None:
    """讀方案扣住時按頁底採用、那一筆回失敗：方案一個位元都不動，頁底照講「方案沒讀到」。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    held: dict[str, list[Route]] = {}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, url, replies, held)
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=NAME)
        before = _scheme(data_dir).read_bytes()
        route = _reload_held(page, held)
        go.click()
        expect(page.locator("#pr-note")).to_have_text("等方案讀完…")
        del held[READ]
        route.fulfill(status=500, json={"error": "考卷讓這一次讀不到"})
        expect(page.locator("#pr-note")).to_have_text("方案沒讀到，這一組沒有寫回；請在頂列再按「讀這份」")
        assert _scheme(data_dir).read_bytes() == before
        assert watched.page_errors == []


# ---- 第 1 輪審查返工（PR #2011 F2、F11）：修前紅 ----

def test_r1_f2_switching_to_another_scheme_while_start_waits_cancels_that_start(browser: Browser, tmp_path: Path) -> None:
    """F2：讀 room 途中按橘鈕，等的時候改讀另一份 second：當下就取消、請人再按一次；room 那一筆晚到也不准替 second 檢查或開跑。"""
    data_dir = _data(tmp_path)
    second = json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")) | {"scheme_id": "second"}
    (data_dir / "schemes" / "second.json").write_text(json.dumps(second), encoding="utf-8")
    launcher = FakeLauncher()
    held: dict[str, list[Route]] = {}
    with _serve(data_dir, launcher) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, url, {}, held)
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        sent: list[str] = []
        page.on("request", lambda request: sent.append(request.url) if request.method == "POST" and (
            "/preview" in request.url or "/start" in request.url) else None)
        route = _reload_held(page, held)
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_have_text("等方案讀完…")
        page.evaluate("() => { document.getElementById('scheme-pick').value = 'second'; document.getElementById('load-scheme').click(); }")
        expect(page.locator("#start-message")).to_contain_text("等的時候換讀了別份方案")
        page.wait_for_function("() => window.searchSchemeName() === 'second'")
        _release(held, route)
        page.wait_for_timeout(500)
        expect(page.locator("#start-message")).to_contain_text("等的時候換讀了別份方案")
        assert sent == [] and launcher.launched == []
        assert watched.page_errors == []


def test_r1_f11_reading_the_scheme_again_after_a_failed_read_clears_the_reread_request(browser: Browser, tmp_path: Path) -> None:
    """F11：讀方案途中按採用、那一次讀不到，人再按「讀這份」讀成了：頁底不准還掛著「請在頂列再按」，要講方案讀回來、那一組沒寫回、可以再採用。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": _rows(),
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    held: dict[str, list[Route]] = {}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, url, replies, held)
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=NAME)
        before = _scheme(data_dir).read_bytes()
        route = _reload_held(page, held)
        go.click()
        expect(page.locator("#pr-note")).to_have_text("等方案讀完…")
        del held[READ]
        route.fulfill(status=500, json={"error": "考卷讓這一次讀不到"})
        expect(page.locator("#pr-note")).to_have_text("方案沒讀到，這一組沒有寫回；請在頂列再按「讀這份」")
        page.evaluate("() => document.getElementById('load-scheme').click()")
        page.wait_for_function("name => window.searchSchemeName() === name", arg=NAME)
        expect(page.locator("#pr-note")).to_contain_text("已讀回來")
        expect(page.locator("#pr-note")).not_to_contain_text("請在頂列再按")
        assert _scheme(data_dir).read_bytes() == before
        assert watched.page_errors == []
