"""#1949：結果清單與封存清單的回覆不照發出的順序到時，畫面與呼叫的人各拿到什麼。

刪之前發出的讀取，回覆在刪後重讀畫好之後才到，不准把刪掉的列畫回來、也不准蓋掉剛封存的那一包；丟掉的只有「比畫面上
那一次更早發出」的（app.js 的 readInOrder）。資料都是考卷自己編的（控制組結果改名複製）。"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import (delete_button, no_autosave, open_example_scheme, open_other_schemes, open_past, open_results,
                                            result_row)
from tests.engine.test_gui_archive import _bundle
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_input_results_drawer_browser import FIRST, _dialogs, _relisted, _renamed

__all__ = ["browser", "result"]

HELD = "考卷扣到了那一張"  # 攔截扣到請求那一刻，由頁面寫進主控台的一句；_send 等的就是這個事件
CHANGED = "改之前的方案算的"


@contextmanager
def _first_held(page: Page, path: str) -> Iterator[list[Route]]:
    """扣住接下來第一張 GET ``path``，之後的照走；考卷自己從清單拿出來放行，離開時還扣著的一起放掉再拿掉攔截。"""
    held: list[Route] = []
    seen = False

    def intercept(route: Route) -> None:
        nonlocal seen
        if seen:
            route.continue_()
            return
        seen = True
        held.append(route)
        page.evaluate("text => console.debug(text)", HELD)

    page.route(f"**{path}", intercept)
    try:
        yield held
    finally:
        _release(held)
        page.unroute(f"**{path}", intercept)


def _send(page: Page, held: list[Route], act: Callable[[], object]) -> None:
    """做 ``act``，等它發出的那張真的扣到了才往下：請求的事件比攔截先到，太早掛別的攔截會被它搶走那一張。"""
    with page.expect_console_message(lambda message: message.text == HELD):
        act()
    assert len(held) == 1


def _settled_results(page: Page) -> None:
    """換到 04，等那一下背景重讀（home.js openResults：先結果清單、再封存清單）的最後一張回來：之後扣的才是考卷自己發的。
    networkidle 開頁時到過就算數，等不到這一張。"""
    with page.expect_response("**/api/archive"):
        open_results(page)


def _expect_deleted(page: Page) -> None:
    """FIRST 刪掉之後的畫面：那一列不在，封存區有一包、不寫「還沒有刪掉的結果」。"""
    expect(result_row(page, FIRST)).to_have_count(0)
    expect(page.locator("#archive-none")).to_be_hidden()
    open_past(page)
    expect(page.locator("#archived")).to_be_visible()
    expect(page.locator("#archived-packages-list tr")).to_have_count(1)


def test_results_reply_sent_before_delete_does_not_bring_the_row_back(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """#1949：刪之前發出的 GET /api/results，回覆在刪後重讀畫好之後才到：剛刪掉的那一列不准畫回來。"""
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=600) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _dialogs(page)
        before_delete = page.request.get(f"{base}/api/results").json()
        _settled_results(page)
        with _first_held(page, "/api/results") as held:
            _send(page, held, lambda: page.evaluate("() => { window.staleResults = loadResultList(); }"))
            _relisted(page, delete_button(result_row(page, FIRST)).click)
            _expect_deleted(page)
            held.pop().fulfill(json=before_delete)
            returned = page.evaluate("() => window.staleResults")  # 等頁面處理完這張舊回覆
            _expect_deleted(page)
            assert returned == []  # 被作廢的那一次回的是畫面上現在那一份，不是它自己讀到的
        _assert_quiet(watched)


def test_archive_reply_sent_before_delete_does_not_hide_the_new_package(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """#1949：「看已封存的」進 04 那一下背景發出的 GET /api/archive（home.js openResults），回覆在刪後重讀畫好之後才到：
    剛封存的那一包不准不見，也不准改回「還沒有刪掉的結果」。"""
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=600) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _dialogs(page)
        before_delete = page.request.get(f"{base}/api/archive").json()
        page.evaluate("""() => {
          const original = loadArchiveList;
          loadArchiveList = (...args) => { const read = original(...args); window.staleArchive ??= read; return read; };
        }""")
        with _first_held(page, "/api/archive") as held:
            open_other_schemes(page)
            _send(page, held, page.locator("#show-archived").click)
            _relisted(page, delete_button(result_row(page, FIRST)).click)
            _expect_deleted(page)
            held.pop().fulfill(json=before_delete)
            page.evaluate("() => window.staleArchive.then(() => null)")  # 等頁面處理完這張舊回覆
            _expect_deleted(page)
        _assert_quiet(watched)


@pytest.mark.parametrize(("loader", "path", "rows", "before", "after"), [
    ("loadResultList", "/api/results", "#results-list tr", 1, 0),
    ("loadArchiveList", "/api/archive", "#archived-packages-list tr", 0, 1)])
def test_only_a_read_older_than_the_drawn_one_is_dropped(
        tmp_path: Path, browser: Browser, result: SchemeResult,
        loader: str, path: str, rows: str, before: int, after: int) -> None:
    """#1949：丟掉的只有「比畫面上那一次更早發出」的。最新那一次讀不到、早發的那一次讀到了：照畫早發的（它比畫面上的新），
    丟掉它畫面就停在更舊的一份。反過來早發的那一次讀不到、晚發的已經畫好：不丟錯，呼叫的人不會說清單更新不了。"""
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    settled = f"{loader}().then(() => '', errorText)"
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _settled_results(page)
        drawn = page.locator(rows)
        expect(drawn).to_have_count(before)
        # 別的分頁刪掉那一份：這一頁還不知道，之後讀到的才是新的。
        assert page.request.post(f"{base}/api/schemes/room-one/archive", data={}).ok

        def refuse(route: Route) -> None:
            route.fulfill(status=500, json={"error": "暫時讀不到"})

        with _first_held(page, path) as held:
            _send(page, held, lambda: page.evaluate(f"() => {{ window.older = {settled}; }}"))
            page.route(f"**{path}", refuse)
            assert page.evaluate(f"() => {settled}") == "暫時讀不到"
            expect(drawn).to_have_count(before)
            held.pop().continue_()
            assert page.evaluate("() => window.older") == ""
            page.unroute(f"**{path}", refuse)
            expect(drawn).to_have_count(after)
        with _first_held(page, path) as held:
            _send(page, held, lambda: page.evaluate(f"() => {{ window.older = {settled}; }}"))
            assert page.evaluate(f"() => {settled}") == ""
            refuse(held.pop())
            assert page.evaluate("() => window.older") == ""
            expect(drawn).to_have_count(after)
        assert watched.page_errors == []
        assert watched.failed_responses == [f"500 {path}"] * 2


@pytest.mark.parametrize(("drawn_mark", "late_mark", "linked", "said"), [
    (CHANGED, "", False, "「room-one」算完了；表單上現在不是算的那一份"),
    ("", CHANGED, True, "「room-one」算完了，按頁底的「看結果」")], ids=["drawn-changed", "late-changed"])
def test_finished_run_judges_by_the_drawn_list_not_its_own_late_reply(
        tmp_path: Path, browser: Browser, result: SchemeResult,
        drawn_mark: str, late_mark: str, linked: bool, said: str) -> None:
    """#1949：算完那一刻重讀清單（app.js poll）的回覆晚到、畫面上已經是更新的一份：兩份同一列的「改之前的方案算的」標記相反，
    照畫面上那一份判。畫面上有標就不掛「看結果」連結；畫面上沒標就要找得到那一列、掛上它的連結（回空的或回自己讀到的都不行）。"""
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        no_autosave(page)
        _settled_results(page)
        early = page.request.get(f"{base}/api/results").json()
        early["results"][0]["scheme_text"] = late_mark
        later = {**early, "results": [{**early["results"][0], "scheme_text": drawn_mark}]}

        def answer_later(route: Route) -> None:
            route.fulfill(json=later)

        with _first_held(page, "/api/results") as held:
            _send(page, held, lambda: page.evaluate("""id => {
                  const real = api;
                  api = async (path, ...rest) => path !== `/api/runs/${id}` ? real(path, ...rest) :
                    {scheme_id: "room-one", status: "done", stderr_tail: [], display_text: "完成", result_url: `/results/${id}`};
                  openedId = "room-one"; runEdited = false; runId = id; window.polled = poll();
                }""", FIRST))
            page.route("**/api/results", answer_later)
            page.evaluate("() => loadResultList().then(() => null)")
            changed = result_row(page, FIRST).locator(".scheme-changed")
            marks = [drawn_mark] if drawn_mark else []
            expect(changed).to_have_text(marks)
            held.pop().fulfill(json=early)
            page.evaluate("() => window.polled")
            page.unroute("**/api/results", answer_later)
            expect(changed).to_have_text(marks)
            expect(page.locator("#messages")).to_contain_text(said)
            link = page.locator("#result-link")
            expect(link).to_have_js_property("hidden", not linked)
            if linked:
                expect(link).to_have_attribute("href", f"/results/{FIRST}")
        _assert_quiet(watched)
