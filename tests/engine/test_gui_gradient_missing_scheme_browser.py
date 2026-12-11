"""#1205：第三階段頁遇到「不在清單裡的方案」重建替身時，把舊的四塊收掉、講一句白話，不拿舊的那份繼續問。

#1742 之後畫面上已經沒有「重建替身」那一顆鈕（重建替身改成「開始挑材料」時伺服器自己先準備）；
那條舊路留下來的是共用的 ``loadPlan``：下拉裡沒有這一場的方案時，它會先回到舊的那一份。
這一題直接走同一支：把下拉指到一個不在清單上的名字，看畫面有沒有收乾淨、有沒有送出空代號的請求。
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Browser, Page, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _data, _serve
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher
from tests.engine.test_gui_gradient_switch_browser import ONE_ZONE, SECOND, _add_scheme, _flush, _switch

MISSING = "archived-scheme"
PROMPT = "這一場的方案不在清單裡"


def _record_paths(page: Page) -> list[str]:
    """這個時間點之後頁面真的送出的每個請求路徑（含空代號那幾條）。"""
    seen: list[str] = []
    page.on("request", lambda request: seen.append(urlsplit(request.url).path))
    return seen


def _scheme_paths(paths: list[str]) -> list[str]:
    """只看方案相關的請求：建替身那兩支（``/surrogate``）不算，其他一支都不該在收乾淨之後送出。"""
    return [path for path in paths
            if path.startswith("/api/gradient/schemes/") and "/surrogate" not in path]


def test_rebuild_for_a_scheme_missing_from_the_list_collapses_the_old_plan(browser: Browser,
                                                                          tmp_path: Path) -> None:
    """甲的計畫在畫面上；重建替身時那一場的方案已不在下拉清單裡：四塊收起來、講一句、什麼都不送。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as base, \
            _open(browser, f"{base}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#form-block")).to_be_visible()
        expect(page.locator("#plan-block")).to_be_visible()
        expect(page.locator("#start-block")).to_be_visible()
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#scheme-message")).to_have_text("")

        paths = _record_paths(page)
        # 重建替身那一條路會把下拉指到那一場的方案；那一份不在清單裡時，select 的值會變成空的。
        page.evaluate("(name) => { document.getElementById('scheme-pick').value = name; }", MISSING)
        page.locator("#scheme-pick").dispatch_event("change")

        # 不再停在舊那份：表單、計畫、開始（連同準備失敗那一塊）都收起來。
        expect(page.locator("#form-block")).to_be_hidden()
        expect(page.locator("#plan-block")).to_be_hidden()
        expect(page.locator("#start-block")).to_be_hidden()
        expect(page.locator("#prepare-failure-block")).to_be_hidden()
        expect(page.locator("#start")).to_be_disabled()
        # 換成一句白話提示。
        expect(page.locator("#scheme-message")).to_contain_text(PROMPT)
        expect(page.locator("#scheme-message")).to_contain_text("重新整理網頁")
        # 就算硬按開始，也不准拿舊的那份或空代號去問（含 ``/schemes//plan``、``/schemes//start``）。
        page.evaluate("() => { const button = document.getElementById('start'); button.disabled = false; button.click(); }")
        _flush(page)
        assert _scheme_paths(paths) == [], _scheme_paths(paths)
        assert (watched.console_errors, watched.page_errors) == ([], [])


def test_a_scheme_still_in_the_list_still_loads_after_the_missing_one(browser: Browser, tmp_path: Path) -> None:
    """控制組：收乾淨之後，選一份還在清單裡的方案，照舊讀到計畫、開得起來。"""
    data_dir = _data(tmp_path)
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    with _serve(data_dir, FakeLauncher()) as base, \
            _open(browser, f"{base}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#form-block")).to_be_visible()

        page.evaluate("(name) => { document.getElementById('scheme-pick').value = name; }", MISSING)
        page.locator("#scheme-pick").dispatch_event("change")
        expect(page.locator("#scheme-message")).to_contain_text(PROMPT)

        _switch(page, SECOND)
        _flush(page)
        expect(page.locator("#form-block")).to_be_visible()
        expect(page.locator("#plan-block")).to_be_visible()
        expect(page.locator("#start-block")).to_be_visible()
        expect(page.locator("#plan-summary")).to_contain_text("程式挑 1 區")
        expect(page.locator("#scheme-message")).to_have_text("")
        expect(page.locator("#start")).to_be_enabled()
        assert (watched.console_errors, watched.page_errors) == ([], [])
