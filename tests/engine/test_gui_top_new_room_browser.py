"""頂列的「開新房間」（老闆 12-01：「好像也沒有一個開新房間的選項，我找不到」）：每一頁頂列都看得到一顆白框的
「開新房間」，房間名字那顆選單鈕也有白框（全站規矩：可以按的就有白框）；從別頁按，回到輸入頁就打開範本那一塊。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Locator, Page, expect

from aosr.reporting.result import SchemeResult
from tests.engine.test_scheme_pipeline import _run_control
from tests.engine.test_gui_archive import _saved
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result

ROOM = "studio-west"
READY = "document.body.dataset.inputReady === 'true' && !inputBusy && !document.querySelector('main').inert"
PAGES = ("/", "/?step=03", "/?step=04", "/search-start", "/materials", "/searches", "/params")
__all__ = ["browser", "result"]


def _framed(button: Locator) -> None:
    """白框：四邊都有至少 1 px 的框線，顏色跟其他可以按的東西一樣（app.css 的 --ctl-line）。"""
    expect(button).to_be_visible()
    widths = button.evaluate("node => ['Top', 'Right', 'Bottom', 'Left'].map(side => parseFloat(getComputedStyle(node)[`border${side}Width`]))")
    assert min(widths) >= 1, widths
    line = button.evaluate("node => getComputedStyle(node).borderTopColor")
    want = button.evaluate("""() => { const probe = document.createElement('i'); probe.style.color = 'var(--ctl-line)';
        document.body.append(probe); const color = getComputedStyle(probe).color; probe.remove(); return color; }""")
    assert line == want, (line, want)


def _new_room(page: Page) -> Locator:
    return page.locator(".app-top").get_by_text("開新房間", exact=True)


def test_every_page_shows_a_framed_new_room_button(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _saved(tmp_path, _run_control(result.scheme.model_copy(update={"scheme_id": ROOM})))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        for path in PAGES:
            page.goto(base + path)
            if path.startswith("/?") or path == "/":
                page.wait_for_function(READY)
                _framed(page.locator("#scheme-menu-button"))
            _framed(_new_room(page))
        _assert_quiet(watched)


def test_new_room_from_another_page_opens_the_template_box(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _saved(tmp_path, _run_control(result.scheme.model_copy(update={"scheme_id": ROOM})))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.goto(base + "/search-start")
        _new_room(page).click()
        page.wait_for_function(READY)
        expect(page.locator("#template-box")).to_be_visible()
        assert "new" not in page.evaluate("location.search")
        page.locator("#new-scheme-cancel").click()
        expect(page.locator("#template-box")).to_be_hidden()
        _new_room(page).click()
        expect(page.locator("#template-box")).to_be_visible()
        _assert_quiet(watched)
