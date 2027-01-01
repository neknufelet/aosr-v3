"""房間方案輸入的頂條、選單和頁底。方案、結果與計算行程都是考卷的臨時資料。"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from playwright.sync_api import Browser, expect

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import (archive_scheme, close_results, new_from_template, open_other_schemes, open_results, open_scheme, reveal, scheme_open_button, set_room)
from tests.engine.test_scheme_pipeline import _run_control
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _assert_quiet, _copy_runner, _open, _serve, browser, result
from tests.engine._input_step import in_step

ROOM = "studio-west"


def _studio(result: SchemeResult) -> SchemeResult:
    return _run_control(result.scheme.model_copy(update={"scheme_id": ROOM}))


def _one_yellow_zone(root: Path) -> None:
    folder = root / "designs"
    folder.mkdir(exist_ok=True)
    (folder / f"{ROOM}.json").write_text(json.dumps({
        "schema_version": "aosr.zone_design.v1", "scheme_id": ROOM,
        "zones": {"floor": {"whole_wall": {"mode": "search", "allowed": ["none", "glass_wool_48k"]}}}}))


def test_saved_idle_and_sticky_results_jump(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _saved(tmp_path, _studio(result))
    _one_yellow_zone(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_scheme(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        expect(page.locator("#save-state")).to_have_text("都存好了")
        expect(in_step(page, "#next-title")).to_have_text("改好了就選一個往下走")
        expect(in_step(page, "#zone-to-search-note")).to_contain_text("交出 1 區最佳化材料")
        open_results(page)
        expect(page.locator("#results-room")).to_be_in_viewport()
        expect(page.locator("#results-room")).to_have_text(ROOM)
        close_results(page)
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        expect(page.locator("#scheme-menu-button")).to_be_in_viewport()
        expect(in_step(page, "#calculate")).to_be_in_viewport()
        _assert_quiet(watched)


def test_locked_then_edited_saves_as_a_new_name(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    room = _studio(result)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, "1" * 32)
    _one_yellow_zone(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_scheme(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        expect(page.locator("#save-state")).to_have_text("算過了，改了會存成新的一份")
        expect(in_step(page, "#calculate")).to_be_enabled()
        expect(in_step(page, "#zone-to-search")).to_be_enabled()
        reveal(page, "#speaker-left-x").fill("1.62")
        reveal(page, "#speaker-left-x").press("Tab")
        expect(page.locator("#save-id")).to_have_value(f"{ROOM}-2")
        expect(in_step(page, "#calculate")).to_be_enabled()
        expect(in_step(page, "#zone-to-search")).to_be_enabled()
        _assert_quiet(watched)


READY = "document.body.dataset.inputReady === 'true' && !inputBusy && !document.querySelector('main').inert"


def test_menu_keyboard_delete_and_template(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """頂條那顆就是房間名字（#1264 IA01c 第二刀）：方向鍵從這一間那顆直達走到「切換別間 ▸」，它展開清單；
    刪掉唯一的一份回空畫面，卡上看得到封存的那一包，再從範本開新的。"""
    _saved(tmp_path, _studio(result))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        trigger = page.locator("#scheme-menu-button")
        # 只存了這一份：開頁就開著它，不再按一次「打開」（12-01 主線 shard-e 紅：多按的那一次跟封存賽跑）。
        expect(page.locator("#save-id")).to_have_value(ROOM)
        page.wait_for_function(READY)  # 刪掉拿鎖：開頁還沒做完時按會被擋
        expect(trigger).to_have_text(f"{ROOM} ▾")
        trigger.press("ArrowDown")
        expect(page.locator("#room-now .room-direct")).to_be_focused()  # #2089：第一層是這一間，最前面是一顆直達
        page.keyboard.press("ArrowDown")
        expect(page.locator("#open-other")).to_be_focused()
        expect(page.locator("#open-other")).to_contain_text("切換別間 ▸")
        expect(page.locator("#other-schemes")).to_be_hidden()
        page.keyboard.press("Enter")
        expect(page.locator("#home-schemes")).to_have_text("沒有其他房間")  # 開著的這一間不重列（#2093）
        expect(page.locator("#open-other")).to_be_focused()  # 沒有別間可選：游標留在原處，方向鍵也不停在那一句上
        for item in ("#copy-scheme", "#delete-scheme", "#show-archived"):
            page.keyboard.press("ArrowDown")
            expect(page.locator(f"#scheme-menu {item}")).to_be_focused()
        page.keyboard.press("Escape")
        expect(trigger).to_be_focused()
        expect(page.get_by_role("menu")).to_be_hidden()
        page.on("dialog", lambda dialog: dialog.accept())
        archive_scheme(page, ROOM)
        page.wait_for_function("document.body.dataset.inputStart === 'empty' && !inputBusy")
        page.locator("#empty-archived").click()
        expect(page.locator("#archived-packages-list")).to_contain_text(ROOM)
        close_results(page)
        new_from_template(page, "stage-copy", "stage_one")
        expect(page.locator("#open-note")).to_have_text("已從範本「第一階段範本」開一份新的「stage-copy」，存好了")
        expect(page.locator("#save-state")).to_have_text("都存好了")
        expect(trigger).to_have_text("stage-copy ▾")
        _assert_quiet(watched)


def test_copy_this_room_keeps_the_original_and_opens_the_copy(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """「複製這一間」：表單上改的先自動存進原來那一份，再存成下一個沒用過的名字（studio-west → studio-west-2）並開著它。"""
    _saved(tmp_path, _studio(result))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        expect(page.locator("#save-id")).to_have_value(ROOM)
        page.wait_for_function(READY)
        width = str(result.scheme.scene.room_m.Lx + 0.3)
        set_room(page, "Lx", width, leave=False)
        page.locator("#scheme-menu-button").click()
        page.locator("#copy-scheme").click()
        copy = f"{ROOM}-2"
        expect(page.locator("#open-note")).to_have_text(f"已複製成「{copy}」，現在開著它")
        page.wait_for_function(READY)
        expect(page.locator("#scheme-menu-button")).to_have_text(f"{copy} ▾")
        for name in (ROOM, copy):
            saved = json.loads((tmp_path / "schemes" / f"{name}.json").read_text(encoding="utf-8"))
            assert saved["scheme_id"] == name and saved["scene"]["room_m"]["Lx"] == float(width), name
        _assert_quiet(watched)


def test_running_pill_and_stop(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    room = _studio(result)
    _saved(tmp_path, room)
    with _serve(tmp_path, _copy_runner(tmp_path, room, wait=True)) as base, _open(browser, base) as watched:
        page = watched.page
        open_scheme(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        in_step(page, "#calculate").click()
        expect(page.locator("#save-state")).to_have_text("正在算，改了會存成新的一份")
        expect(in_step(page, "#next-title")).to_have_text("正在算這一份")
        expect(page.locator("#top-calc .top-calc-time")).to_have_text(re.compile(r"^\d+ 秒$"))
        expect(in_step(page, "#calculate")).to_be_hidden()
        expect(in_step(page, "#zone-to-search")).to_be_disabled()
        expect(in_step(page, "#stop")).to_be_hidden()  # 停止只在頂列那一格
        page.locator("#top-calc button").click()
        expect(in_step(page, "#next-title")).to_have_text("沒算完：已停止")
        _assert_quiet(watched)


def test_done_opens_this_result(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    room = _studio(result)
    _saved(tmp_path, room)
    with _serve(tmp_path, _copy_runner(tmp_path, room)) as base, _open(browser, base) as watched:
        page = watched.page
        open_scheme(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        in_step(page, "#calculate").click()
        link = page.get_by_role("link", name="算好了 ▸ 看結果")
        expect(link).to_be_visible()
        expect(page.locator("#save-state")).to_have_text("算過了，改了會存成新的一份")
        href = link.get_attribute("href")
        assert href and href.startswith("/results/")
        link.click()
        page.wait_for_url(base + href)
        # 結果頁讀回時伺服器要用存下的資料重評一次才回（「正在讀取並核對結果…」）：等內容真的畫出來再看標題，
        # 不拿 5 秒去賭那一次重評（負載重時會超過）。跟 test_gui_input_room_section_browser.py 同一個等法（#1436）。
        page.locator("#content").wait_for(state="visible")
        expect(page.locator("#page-title")).to_contain_text(ROOM)


def test_failed_shows_reason_log_and_retry(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _saved(tmp_path, _studio(result))
    runner = (sys.executable, "-c", "import sys; sys.exit('測試房的計算被中斷')")
    with _serve(tmp_path, runner) as base, _open(browser, base) as watched:
        page = watched.page
        open_scheme(page, ROOM)
        expect(page.locator("#save-id")).to_have_value(ROOM)
        in_step(page, "#calculate").click()
        expect(in_step(page, "#next-title")).to_have_text("沒算完：測試房的計算被中斷")
        expect(page.locator("#save-state")).to_have_text("都存好了")
        page.get_by_text("看出錯紀錄", exact=True).click()
        expect(in_step(page, "#run-log-text")).to_have_text("測試房的計算被中斷")
        with page.expect_response(lambda r: r.url.endswith("/api/runs") and r.request.method == "POST") as retry:
            page.get_by_role("button", name="再算一次").click()
        assert retry.value.ok
        _assert_quiet(watched)


def test_menu_lists_newest_five_then_opens_older_scheme(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    names = [f"studio-{number}" for number in range(7)]  # 最新那一份開頁就開著、不列在清單裡（#2093），別間剩 6 份
    for index, name in enumerate(names):
        room = result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": name})})
        saved = _saved(tmp_path, room)
        when = 1700000000 + index
        os.utime(saved, (when, when))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_other_schemes(page)
        visible = page.locator("#home-schemes .home-open:visible b")
        expect(visible).to_have_text(names[5:0:-1])
        page.get_by_role("menuitem", name="看全部方案（6 份）").click()
        expect(visible).to_have_text(names[5::-1])
        page.get_by_role("menuitem", name=names[0], exact=True).click()
        expect(page.locator("#save-id")).to_have_value(names[0])
        _assert_quiet(watched)
