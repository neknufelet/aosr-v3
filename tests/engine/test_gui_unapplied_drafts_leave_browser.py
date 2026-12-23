"""兩種還沒按「套用」的草稿，換方案或離頁前要先問（逐塊審主線第五步 Astra 高 H4、H6），真瀏覽器。

H4：03「這間房貼什麼」右欄點了別的做法、還沒套用，修前換方案或點連結離頁直接放行（右欄草稿不在方案裡、自動存檔存不到），
換好後草稿被清掉。H6：實測阻抗表草稿只改了底構造（還沒貼表、沒填量測條件），修前一樣不問就丟。
修後兩種都先問；按取消留在原地，草稿還在。打開沒動的草稿照舊不問。
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import open_example_scheme, reveal
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _open_overview, _prepare

_LEAVE = "() => { window.leaveAnswer = undefined; canLeaveForm().then(value => { window.leaveAnswer = value; }); }"


def _asked_then_cancelled(page: Page, words: str) -> None:
    page.evaluate(_LEAVE)
    dialog = page.locator("#leave-edits")
    expect(dialog).to_be_visible()
    expect(page.locator("#leave-note")).to_contain_text(words)
    dialog.get_by_role("button", name="取消", exact=True).click()
    page.wait_for_function("window.leaveAnswer === false")


def _not_asked(page: Page) -> None:
    page.evaluate(_LEAVE)
    page.wait_for_function("window.leaveAnswer === true")
    expect(page.locator("#leave-edits")).to_be_hidden()


def test_an_unapplied_zone_panel_change_is_asked_about_before_leaving(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/auto1")
        _not_asked(page)  # 只是選了區、沒改做法
        page.locator("#zone-panel-mode-search").check()
        _asked_then_cancelled(page, "「03 材料」")
        expect(page.locator("#zone-panel-mode-search")).to_be_checked()
        assert watched.page_errors == []


def test_a_measured_draft_with_only_its_base_construction_changed_is_asked_about(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1400) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        reveal(page, "#material-kind-floor").select_option("measured_impedance")
        expect(page.locator("#measured-draft-floor")).to_be_visible()
        _not_asked(page)  # 打開沒動的草稿
        chooser = page.locator("#measured-draft-floor select#preset-floor")
        if chooser.count():
            chooser.select_option(index=1)
        else:
            field = page.locator("#measured-draft-floor [data-layer-field]").first
            field.fill(str(float(field.input_value() or "0") + 0.01))
        expect(page.locator("#measured-draft-floor")).to_be_visible()
        _asked_then_cancelled(page, "實測")
        expect(page.locator("#measured-draft-floor")).to_be_visible()
        assert watched.page_errors == []
