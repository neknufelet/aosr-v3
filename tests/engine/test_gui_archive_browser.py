"""首頁能按封存、搬回，並保住比較選擇與卡片內的版面。"""
from __future__ import annotations

import os
import re
import json
from datetime import datetime
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Dialog, Locator, Page, Route, expect

from aosr.geometry.shoebox import Room
from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import (archive_scheme, check_result, close_results, delete_button, no_autosave, open_archived, open_example_scheme, open_past, open_results, open_scheme, open_zone_page, press_save, result_row, reveal, set_room, show_all_rooms)
from tests.engine._gui_cache import gui_load_result_memo, gui_startup_identity_memo
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import BUTTON_LOOK_JS, _assert_quiet, _open, _serve, browser, result
from tests.engine.test_gui_failed_results import _path, _runner
from tests.engine._input_step import in_step


def _renamed(result: SchemeResult, name: str) -> SchemeResult:
    return result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": name})})


def _expand_archived(page: Page) -> None:
    """展開「已封存」：跟人一樣點標題；同一頁第二次以後它可能還開著，再點會收起來，所以只在收著時點。
    #1265 單元 4 起它住在結果抽屜裡，先打開抽屜（open_archived）。"""
    open_archived(page)


def _clear_messages(page: Page) -> None:
    # 同一頁做下一段前清掉訊息列，「方案已儲存」這類等待才等得到這一段的字、不被上一段的字放行。
    page.evaluate("() => { document.getElementById('messages').textContent = ''; }")


def test_deleting_the_open_scheme_drops_its_unsaved_edits_and_opens_another(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """三種結果狀態（沒結果、失敗、算完）在同一頁輪流做（#972 由三格參數合成一題）。#1264 IA01c 第二刀：頂條「刪掉這一間」
    刪的是開著的那一份，沒存的改動跟著丟，頁面改開剩下最近存的那一份；救回來的是刪之前存的那一份，不是表單上的。"""
    cases = {run_status: _renamed(result, f"{result.scheme.scheme_id}-{run_status}")
             for run_status in ("no_result", "failed", "done")}
    for index, (run_status, item) in enumerate(cases.items()):
        _saved(tmp_path, item)
        if run_status != "no_result":
            _bundle(tmp_path, item, f"{index:x}" * 32, run_status)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _confirm(page)
        for run_status, item in cases.items():
            name = item.scheme.scheme_id
            saved = tmp_path / "schemes" / f"{name}.json"
            before = saved.read_bytes()
            open_scheme(page, name)
            expect(page.locator("#save-id")).to_have_value(name)
            no_autosave(page)  # 考的是刪掉時沒存的改動不寫回去；自動存檔另有考卷
            set_room(page, "Lx", "6.7", leave=False)
            archive_scheme(page, name)
            page.wait_for_function("name => openedId !== null && openedId !== name && !inputBusy"
                                   " && !document.querySelector('main').inert", arg=name)
            expect(page.locator("#scheme-name")).to_have_text(page.evaluate("openedId"))
            assert not saved.exists(), run_status
            _expand_archived(page)
            _package_row(page, name).get_by_role("button", name="救回", exact=True).click()
            expect(page.locator(f'[data-scheme="{name}"] .home-open b')).to_have_text(name)
            assert saved.read_bytes() == before, run_status
            close_results(page)
        _assert_quiet(watched)


def test_delete_stops_the_pending_autosave_and_opens_the_newest_other(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1456 第 1、7 條：改定了一格、背景那一秒的自動存檔還沒跑就按「刪掉這一間」。開著的那一份算過，自動存檔會把改動
    存成新的一份（room-doomed-2）：按下去那一刻起不准再存，刪的就是開著的那一份，沒有多出新的一份。之後開剩下最近存的那一份
    （照存檔時間，不是隨便哪一份），另外兩份的檔一個位元組都沒動。考卷用假時鐘停住那一秒的計時器，按完刪掉才放開。"""
    names = ("room-older", "room-newer", "room-doomed")
    for index, name in enumerate(names):
        saved = _saved(tmp_path, _renamed(result, name))
        os.utime(saved, (1_700_000_000 + index, 1_700_000_000 + index))
    _bundle(tmp_path, _renamed(result, "room-doomed"), "d" * 32, "done")
    before = {name: (tmp_path / "schemes" / f"{name}.json").read_bytes() for name in names}
    with _serve(tmp_path) as base, _open(browser, base, fake_clock=True) as watched:
        page = watched.page
        _confirm(page)
        page.wait_for_function("openedId === 'room-doomed' && finishedNames.has('room-doomed') && !inputBusy"
                               " && !document.querySelector('main').inert")
        page.clock.pause_at(cast(int, page.evaluate("Date.now()")) + 50)
        set_room(page, "Lx", str(result.scheme.scene.room_m.Lx + 0.2))  # 改定了：自動存檔等的就是這一刻，下一次計時器就會存
        assert page.evaluate("autosaveWanted(false)")
        # 刪之前要先問伺服器有幾筆結果（確認那一句要寫）：把那一問攔住，讓計時器在這段空檔真的走過好幾次。
        held: list[Route] = []
        page.route("**/archive-preview", lambda route: held.append(route))
        page.locator("#scheme-menu-button").click()
        page.locator("#delete-scheme").click()
        for _ in range(100):
            if held:
                break
            page.wait_for_timeout(50)
        assert len(held) == 1
        page.clock.run_for(3000)
        page.wait_for_load_state("networkidle")
        held[0].continue_()
        page.clock.resume()
        page.wait_for_function("openedId === 'room-newer' && !inputBusy && !document.querySelector('main').inert")
        assert sorted(path.name for path in (tmp_path / "schemes").glob("*.json")) == ["room-newer.json", "room-older.json"]
        for name in ("room-older", "room-newer"):
            assert (tmp_path / "schemes" / f"{name}.json").read_bytes() == before[name], name
        open_archived(page)
        expect(_package_row(page, "room-doomed")).to_be_visible()
        _assert_quiet(watched)


def test_restoring_a_package_leaves_the_open_scheme_alone(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """救回別間：開著的那一份不換、表單上的改動照留，存檔照樣存進開著的那一份。"""
    name = result.scheme.scheme_id
    _saved(tmp_path, result)
    other = result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": "other-scheme"})})
    _saved(tmp_path, other)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _confirm(page)
        archive_scheme(page, "other-scheme")
        page.wait_for_function("name => openedId === name && !inputBusy && !document.querySelector('main').inert", arg=name)
        no_autosave(page)  # 考的是救回不動表單；自動存檔另有考卷
        set_room(page, "Lx", "6.7", leave=False)
        open_archived(page)
        _package_row(page, "other-scheme").get_by_role("button", name="救回", exact=True).click()
        expect(_package_row(page, "other-scheme")).not_to_be_attached()
        expect(page.locator("#save-id")).to_have_value(name)
        expect(in_step(page, "#room-Lx")).to_have_value("6.7")
        close_results(page)
        press_save(page)
        expect(page.locator("#messages")).to_have_text("方案已儲存")
        assert page.request.get(f"{base}/api/schemes/{name}").json()["scheme"]["scene"]["room_m"]["Lx"] == float("6.7")
        _assert_quiet(watched)


def test_archive_confirmation_uses_server_count_for_broken_result(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """身分來源（狀態檔、快照）兩格在同一頁輪流封存（#972 由兩格參數合成一題，每格斷言原樣保留）。"""
    cases = {identity_source: (_renamed(result, f"{result.scheme.scheme_id}-{identity_source}"), run_id)
             for identity_source, run_id in (("state", "a" * 32), ("snapshot", "b" * 32))}
    for identity_source, (item, run_id) in cases.items():
        _saved(tmp_path, item)
        _bundle(tmp_path, item, run_id, "failed" if identity_source == "state" else "none")
        _path(tmp_path, "results", run_id).write_text("{")
    _saved(tmp_path, _renamed(result, "keep"))  # 刪掉開著的那一份會改開別間：留一份，兩格刪完都不回空畫面
    expected_results = ["a" * 32]
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        messages = _confirm(page)
        for index, (identity_source, (item, _)) in enumerate(cases.items()):
            name = item.scheme.scheme_id
            _clear_messages(page)
            archive_scheme(page, name)
            # 開著的那一間本來就不列在「切換別間」（#2093），等清單裡真的沒有它，不看那一列在不在。
            page.wait_for_function("name => !schemeNames.includes(name)", arg=name)
            assert f"{len(expected_results)} 筆結果" in messages[index], identity_source
            _expand_archived(page)
            expect(_package_row(page, name).locator("td").nth(2)).to_have_text(f"{len(expected_results)} 筆")
        _assert_quiet(watched)


def test_archive_displays_incomplete_and_corrupt_packages_with_legacy(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _saved(tmp_path, result)
    _bundle(tmp_path / "archive", result, "a" * 32, "failed")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        name = result.scheme.scheme_id
        package = page.request.post(f"{base}/api/schemes/{name}/archive", data={}).json()
        manifest = tmp_path / "archive" / "packages" / package["package_id"] / "manifest.json"
        document = json.loads(manifest.read_text())
        document["status"] = "incomplete"
        manifest.write_text(json.dumps(document))
        broken_id = "b" * 32
        broken = manifest.parent.parent / broken_id
        broken.mkdir()
        (broken / "manifest.json").write_text("{")
        page.reload(wait_until="networkidle")
        open_archived(page)
        expect(_package_row(page, name)).to_contain_text("刪掉沒做完，請助理檢查")
        expect(_package_row(page, name).get_by_role("button", name="救回", exact=True)).to_be_enabled()
        bad_row = page.locator(f'#archived-packages-list tr[data-package-id="{broken_id}"]')
        expect(bad_row).to_contain_text("這一包清單讀不出，請助理檢查")
        expect(bad_row.get_by_role("button", name="救回", exact=True)).not_to_be_attached()
        expect(page.locator("#legacy-archive h3")).to_have_text("舊的單筆")
        _package_row(page, name).get_by_role("button", name="救回", exact=True).click()
        expect(_package_row(page, name)).not_to_be_attached()
        expect(bad_row).to_be_visible()
        _assert_quiet(watched)


def _row(page: Page, run_id: str, archived: bool = False) -> Locator:
    # #1265 單元 4：結果清單與已封存都在結果抽屜裡，先打開抽屜（已開著不動）。
    if not archived:
        return result_row(page, run_id)
    open_results(page)
    return page.locator(f'#archived-list tr[data-run-id="{run_id}"]')


def _marked(page: Page, side: str) -> Locator:
    """勾來比較、標著 A 或 B 的那一列（取代舊的 #compare-a／#compare-b 那一格）。"""
    open_results(page)
    return page.locator("#results-list tr").filter(has=page.locator(".compare-mark", has_text=re.compile(f"^{side}$")))


def _assert_text_on_one_line(node: Locator) -> None:
    assert node.evaluate("""node => {
      const text = node.firstChild;
      if (!text || text.nodeType !== Node.TEXT_NODE) return false;
      const range = document.createRange(); range.selectNodeContents(text);
      const rects = [...range.getClientRects()];
      return rects.some(rect => rect.width > 0) && rects.every(rect => rect.top === rects[0].top);
    }""")


def _long_name_results(root: Path, result: SchemeResult) -> None:
    long = result.model_copy(update={"scheme": result.scheme.model_copy(
        update={"scheme_id": "reference-room-original2"})})
    # 30 字、沒有連字號：本機字型下 32 字在 1440 寬只剩約 1.6 像素餘裕，雲端字型稍寬就會紅；
    # 30 字留約 15 像素，照樣把表格擠到日期與時刻上下疊（日期小段可折的錯法才會現形）。
    unbroken = result.model_copy(update={"scheme": result.scheme.model_copy(
        update={"scheme_id": "classroom_reference_original_2"})})
    for run_id, item, status in (("a" * 32, long, "done"), ("b" * 32, result, "failed"),
                                 ("c" * 32, result, "none"), ("d" * 32, unbroken, "done")):
        _bundle(root, item, run_id, status)
        stamp = datetime(2026, 9, 30, 18, 47).timestamp()
        os.utime(_path(root, "results", run_id), (stamp, stamp))


def _package_row(page: Page, name: str) -> Locator:
    return page.locator(f'#archived-packages-list tr[data-scheme-id="{name}"]')


def _confirm(page: Page) -> list[str]:
    messages: list[str] = []

    def accept(dialog: Dialog) -> None:
        messages.append(dialog.message)
        dialog.accept()

    page.on("dialog", accept)
    return messages


def test_archive_restore_buttons_confirmation_and_whole_scheme(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    ids, name = {"a" * 32, "b" * 32}, result.scheme.scheme_id
    for run_id in ids:
        _bundle(tmp_path, result, run_id, "failed")
    _saved(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_scheme(page, name)
        expect(page.locator("#save-id")).to_have_value(name)
        no_autosave(page)  # 考的是刪掉開著的那一份時沒存的改動不寫回去；自動存檔另有考卷
        set_room(page, "Lx", "6.7", leave=False)
        row = _row(page, "a" * 32)
        archive = delete_button(row)
        # 「···」裡的「看結果」「刪掉」是同一組：底色、圓角、內距、字級一樣，只有刪掉是紅字。
        look, gone = (row.get_by_role("menuitem", name=name).evaluate(BUTTON_LOOK_JS) for name in ("看結果", "刪掉"))
        assert [look[index] for index in (0, 2, 3, 4, 5)] == [gone[index] for index in (0, 2, 3, 4, 5)]
        assert (look[1], gone[1]) == ("rgb(228, 229, 231)", "rgb(232, 143, 134)")
        dismissed: list[str] = []

        def dismiss(dialog: Dialog) -> None:
            dismissed.append(dialog.message)
            dialog.dismiss()

        page.once("dialog", dismiss)
        with page.expect_event("dialog"):
            archive.click()
        expect(row).to_be_visible()
        assert dismissed and f"「{name}」" in dismissed[0]
        messages = _confirm(page)
        delete_button(row).click()
        for run_id in ids:
            expect(_row(page, run_id)).to_have_count(0)
        page.wait_for_function("name => !schemeNames.includes(name)", arg=name)
        assert messages and f"{len(ids)} 筆結果" in messages[0]
        assert "救回刪掉的" in messages[0]
        # 刪的是開著的那一份（#1264 IA01c 第二刀）：改開剩下的那一份（開頁存的範例），表單不再留著刪掉的那一份。
        page.wait_for_function("name => openedId !== null && openedId !== name && !inputBusy"
                               " && !document.querySelector('main').inert", arg=name)
        expect(page.locator("#save-id")).not_to_have_value(name)
        open_past(page)
        expect(page.locator("#archived")).to_be_visible()
        open_archived(page)
        archived = _package_row(page, name)
        expect(archived).to_be_visible()
        expect(archived.locator("td").nth(2)).to_have_text(f"{len(ids)} 筆")
        assert page.locator("#archived-packages-list tr").evaluate_all(
            "rows => rows.map(row => row.dataset.schemeId)") == [name]
        archived.get_by_role("button", name="救回", exact=True).click()
        for run_id in ids:
            expect(_row(page, run_id)).to_be_visible()
        expect(page.locator(f'[data-scheme="{name}"] .home-open b')).to_have_text(name)
        open_past(page)
        expect(page.locator("#archived")).to_be_hidden()
        expect(page.locator("#messages")).to_contain_text("已救回")
        assert page.request.get(f"{base}/api/schemes/{name}").json()["scheme"]["scene"]["room_m"]["Lx"] != float("6.7")
        _assert_quiet(watched)


def test_deleting_the_last_scheme_goes_to_the_empty_start_and_restoring_opens_it(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """只剩一份時「刪掉這一間」：回空畫面（從範本開一份新的那張卡）；卡上「看已封存的方案」救回它，救回來就打開它。
    從「這間房貼什麼」（03）按頂條刪：那一頁畫的是刪掉的那一份，要跟著關掉，不留一頁還按得下去的舊房間（審查 #1456 第 2 條）。"""
    name = result.scheme.scheme_id
    _saved(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _confirm(page)
        page.wait_for_function("name => openedId === name && document.body.dataset.inputReady === 'true' && !inputBusy"
                               " && !document.querySelector('main').inert", arg=name)
        open_zone_page(page)
        page.locator("#scheme-menu-button").click()
        page.locator("#delete-scheme").click()
        page.wait_for_function("document.body.dataset.inputStart === 'empty' && !inputBusy"
                               " && !document.querySelector('main').inert")
        expect(page.locator("#empty-start")).to_be_visible()
        expect(page.locator("#zone-page")).to_be_hidden()
        assert not (tmp_path / "schemes" / f"{name}.json").exists()
        page.wait_for_function("name => !schemeNames.includes(name)", arg=name)
        page.locator("#empty-archived").click()
        expect(_package_row(page, name).locator("td").nth(2)).to_have_text("0 筆")
        _package_row(page, name).get_by_role("button", name="救回", exact=True).click()
        page.wait_for_function("name => openedId === name && document.body.dataset.inputStart === undefined", arg=name)
        expect(page.locator("#scheme-name")).to_have_text(name)  # 救回來就開著它，開著的不列在「切換別間」（#2093）
        _assert_quiet(watched)


def test_legacy_single_archive_label_and_restore(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    run_id = "a" * 32
    _bundle(tmp_path / "archive", result, run_id, "failed")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_archived(page)
        expect(page.locator("#legacy-archive h3")).to_have_text("舊的單筆")
        row = _row(page, run_id, True)
        expect(row.locator(".run-status")).to_have_text("失敗：內容可能不完整")
        row.get_by_role("button", name="救回", exact=True).click()
        expect(_row(page, run_id)).to_be_visible()
        expect(page.locator("#results-note")).to_contain_text("；在「算過的結果與比較」裡可以查看")
        open_past(page)
        expect(page.locator("#archived")).to_be_hidden()
        _assert_quiet(watched)


def test_archive_clears_selected_compare_sides(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """封存清掉比較選擇（#972 由 clears_selected_compare_side[A]／[B] 與 clears_both_compare_choices_from_same_scheme
    三題合成一題，同一頁三段）：封存 A 那份只清 A、封存 B 那份只清 B、兩邊同一份方案就兩邊都清。"""
    first, other, third, both = "a" * 32, "b" * 32, "c" * 32, ("d" * 32, "e" * 32)
    _bundle(tmp_path, result, first)
    _bundle(tmp_path, _renamed(result, "other-scheme"), other)
    _bundle(tmp_path, _renamed(result, "third-scheme"), third)
    for run_id in both:
        _bundle(tmp_path, _renamed(result, "same-scheme"), run_id)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _confirm(page)
        # 原 [A]：封存勾成 A 的那份，A 那一筆放掉、B 那一筆留著。（#1265 單元 4：選為 A／B 改成勾選，先勾的是 A；
        # 「比較」看得見／藏起來＝比較鈕能按／停用。第二趟 F4：「先勾的是 A」照字面成立，留下的那筆遞補成 A、B 空出來。）
        check_result(page, first)
        check_result(page, other)
        expect(page.locator("#compare-go")).to_have_attribute("aria-disabled", "false")
        delete_button(_row(page, first)).click()
        expect(_marked(page, "B")).to_have_count(0)
        expect(_marked(page, "A")).to_contain_text("other-scheme")
        expect(page.locator("#compare-go")).to_have_attribute("aria-disabled", "true")
        # 原 [B]：封存勾成 B 的那份，B 回到未選、A 不動。
        check_result(page, third)
        expect(page.locator("#compare-go")).to_have_attribute("aria-disabled", "false")
        delete_button(_row(page, third)).click()
        expect(_marked(page, "B")).to_have_count(0)
        expect(_marked(page, "A")).to_contain_text("other-scheme")
        expect(page.locator("#compare-go")).to_have_attribute("aria-disabled", "true")
        # 原 clears_both：兩邊是同一份方案的兩筆結果，封存一次兩邊都清。（舊的「選為 A」會換掉 A；
        # 勾選第三筆被擋下，先取消勾選留著的 other 那一筆。）
        _row(page, other).get_by_role("checkbox").uncheck()
        check_result(page, both[0])
        check_result(page, both[1])
        expect(page.locator("#compare-go")).to_have_attribute("aria-disabled", "false")
        delete_button(_row(page, both[0])).click()
        for side in ("A", "B"):
            expect(_marked(page, side)).to_have_count(0)
        expect(page.locator("#compare-go")).to_have_attribute("aria-disabled", "true")
        _assert_quiet(watched)


def test_archive_hides_latest_result_link(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    runner = _runner(tmp_path, {result.scheme.scheme_id: (result, 0, False)})
    with _serve(tmp_path, runner=runner) as base, _open(browser, base) as watched:
        page = watched.page
        _confirm(page)
        name = result.scheme.scheme_id
        response = page.request.put(f"{base}/api/schemes/{name}", data=result.scheme.model_dump(mode="json"))
        assert response.status == 200
        page.reload(wait_until="networkidle")
        open_scheme(page, name)
        expect(page.locator("#save-id")).to_have_value(name)
        # 考的是封存把結果連結收掉；算完那一下重畫座標格，打著字的那一格被換掉、自動存檔就把改動另存成新的一份，
        # 「這份結果是修改前算的」那句跟著收掉（自動存檔另有考卷），這裡關掉它。
        no_autosave(page)
        in_step(page, "#calculate").click()
        expect(in_step(page, "#result-link")).to_be_visible(timeout=20_000)
        reveal(page, "#speaker-left-x").fill("1.7")
        expect(in_step(page, "#result-stale")).to_be_visible()
        expect(in_step(page, "#result-stale")).to_have_text("設定已修改，這份結果是修改前算的")
        run_id = str(in_step(page, "#result-link").get_attribute("href")).rsplit("/", 1)[1]
        delete_button(_row(page, run_id)).click()
        # 刪掉的是整份（方案連同結果），頁面回到空畫面；那兩句自己也收掉，不是只因為整段藏起來才看不到。
        page.wait_for_function("document.body.dataset.inputStart === 'empty'")
        close_results(page)
        for line in ("result-link", "result-stale"):
            expect(page.locator(f"#{line}")).to_be_hidden()
            assert page.evaluate("id => document.getElementById(id).hidden", line), line
        _assert_quiet(watched)


def test_long_scheme_table_fits_card_and_date_stays_on_one_line(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _long_name_results(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _confirm(page)
        show_all_rooms(page)  # #2089：04 平常只列開著的這一間
        for run_id, name in (("a" * 32, "reference-room-original2"),
                             ("d" * 32, "classroom_reference_original_2")):
            row = _row(page, run_id)
            expect(row).to_contain_text(name)
            _assert_text_on_one_line(row.locator("td.res-main .res-room"))
            date = row.locator(".finished-date")
            expect(date).to_have_text("2026-09-30")
            _assert_text_on_one_line(date)
        assert page.locator("table:has(#results-list)").evaluate("""table => {
          const card = table.closest('section');
          return card.scrollWidth <= card.clientWidth;
        }""")
        # 擠窄：抽屜寬是 min(680px,100vw)，1100 寬時跟 1440 一樣 680、擠不到（第二趟實量：名字格 441 對 441）；
        # 640 寬抽屜跟著縮成 640（名字格 410）。只驗名字與日期各自不斷行，不驗凸不凸出；驗完回 1440 寬。
        page.set_viewport_size({"width": 640, "height": 900})
        for run_id in ("a" * 32, "d" * 32):
            squeezed = _row(page, run_id)
            _assert_text_on_one_line(squeezed.locator("td.res-main .res-room"))
            _assert_text_on_one_line(squeezed.locator(".finished-date"))
        # 「房名｜階段」擠窄時階段自己一行、整個看得到，不跟著房名被收成省略號。
        stage = page.evaluate("""() => { const row = drawerRow({...resultRows[0], display_name: "a-very-long-room-name-indeed｜最佳化後・第 3 版"});
          document.getElementById("results-list").append(row); const name = row.querySelector(".res-room"), part = name.querySelector(".res-stage");
          const seen = [name.textContent, part.textContent, part.scrollWidth <= name.clientWidth, name.scrollWidth > name.clientWidth]; row.remove(); return seen; }""")
        assert stage == ["a-very-long-room-name-indeed｜最佳化後・第 3 版", "｜最佳化後・第 3 版", True, True]
        page.set_viewport_size({"width": 1440, "height": 900})
        delete_button(_row(page, "d" * 32)).click()
        open_past(page)
        expect(page.locator("#archived")).to_be_visible()
        # 沒有斷點的長名字撐寬第一欄時，帶連字號的名字永遠不會被擠；封存它之後再量一次，
        # 名字格若可折，reference-room-original2 這時就會在連字號斷成兩行。
        remaining = _row(page, "a" * 32)
        expect(remaining).to_contain_text("reference-room-original2")
        _assert_text_on_one_line(remaining.locator("td.res-main .res-room"))
        open_archived(page)
        archived = _package_row(page, "classroom_reference_original_2")
        expect(archived).to_contain_text("classroom_reference_original_2")
        _assert_text_on_one_line(archived.locator("td").first)
        _assert_text_on_one_line(archived.locator(".finished-date"))
        assert page.locator("table:has(#archived-packages-list)").evaluate("""table => {
          const card = table.closest('section');
          return card.scrollWidth <= card.clientWidth;
        }""")
        _assert_quiet(watched)


def test_restore_collision_shows_chinese_message_and_keeps_package(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    run_id, name = "a" * 32, result.scheme.scheme_id
    _bundle(tmp_path, result, run_id)
    _saved(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _confirm(page)
        delete_button(_row(page, run_id)).click()
        expect(_row(page, run_id)).to_have_count(0)
        _saved(tmp_path, result)
        open_archived(page)
        row = _package_row(page, name)
        row.get_by_role("button", name="救回", exact=True).click()
        expect(page.locator("#messages")).to_have_text("原位置已有同名方案或同代號結果；請先把現在那份刪掉或改名，沒有搬動任何檔案")
        expect(row).to_be_visible()
        assert watched.page_errors == []
        assert all("409" in message for message in watched.console_errors)


def test_changed_scheme_row_says_it_was_computed_before_the_change(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    # #755：同名方案在這筆算完之後改過（封存後放開名字才改得到），代號底下多一行「改之前的方案算的」；
    # 存著的方案跟結果帶的一樣時不出現。
    run_id = "a" * 32
    _bundle(tmp_path, result, run_id)
    saved = tmp_path / "schemes" / f"{result.scheme.scheme_id}.json"
    saved.parent.mkdir(exist_ok=True)
    room = result.scheme.scene.room_m
    changed = result.scheme.model_copy(update={"scene": result.scheme.scene.model_copy(update={
        "room_m": Room(room.Lx + 0.1, room.Ly, room.Lz)})})
    saved.write_text(changed.model_dump_json(), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        expect(_row(page, run_id).locator(".scheme-changed")).to_have_text("改之前的方案算的")
        saved.write_text(result.scheme.model_dump_json(), encoding="utf-8")
        page.reload()
        expect(_row(page, run_id)).to_be_visible()
        expect(_row(page, run_id).locator(".scheme-changed")).to_have_count(0)
        _assert_quiet(watched)


def test_finished_rerun_of_old_scheme_is_not_attached_to_the_form(tmp_path: Path, browser: Browser) -> None:
    # #755 審查：名字放開後，重算的可能是改之前的方案；那一筆在清單上標了，算完就不掛在同名表單旁邊。
    # 只換掉頁面的 api（伺服器回什麼由考卷手寫），驗 poll 照清單那一格決定掛不掛。
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function("document.getElementById('messages').textContent === '檢查通過'")
        # 清單那一格有字（改之前的方案算的）與沒字兩格，同一頁輪流（#972 由兩格參數合成一題）。
        for scheme_text in ("改之前的方案算的", ""):
            shown = page.evaluate("""async (schemeText) => {
              const row = {run_id: "r".repeat(32), scheme_id: scheme.scheme_id, finished_text: "2026-10-10 12:00",
                duration_text: "1.000 秒", calculation_text: "跟現在相同", calculation_detail: "",
                registry_text: "跟現在相同", result_url: "/results/" + "r".repeat(32), run_status: "done",
                status_text: "", scheme_text: schemeText};
              api = async (path) => path.startsWith("/api/runs/") ? {scheme_id: scheme.scheme_id, status: "done",
                stderr_tail: [], display_text: "完成", result_url: row.result_url}
                : path === "/api/results" ? {results: [row]} : {results: []};
              runId = row.run_id; openedId = scheme.scheme_id; runEdited = false;
              await poll();
              return {link: !document.getElementById("result-link").hidden,
                      message: document.getElementById("messages").textContent};
            }""", scheme_text)
            if scheme_text:
                assert shown == {"link": False, "message": f"「{page.evaluate('scheme.scheme_id')}」算完了；表單上現在不是算的那一份（開算後改過、換了方案，或算的是改之前的方案），結果在 04"}
            else:
                assert shown["link"] is True and "算完了，按頁底的「看結果」" in shown["message"]
        _assert_quiet(watched)


def test_saving_changed_scheme_marks_archived_row_without_reload(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    # #755 審查：封存後同名改存，封存區那一筆要馬上標「改之前的方案算的」，不等重新整理。
    run_id = "a" * 32
    _bundle(tmp_path / "archive", result, run_id)
    saved = tmp_path / "schemes" / f"{result.scheme.scheme_id}.json"
    saved.parent.mkdir(exist_ok=True)
    saved.write_text(result.scheme.model_dump_json(), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_scheme(page, result.scheme.scheme_id)
        page.wait_for_function("id => document.getElementById('save-id').value === id"
                               " && !document.querySelector('main').inert", arg=result.scheme.scheme_id)
        set_room(page, "Lx", str(result.scheme.scene.room_m.Lx + 0.1), leave=False)
        press_save(page)
        open_archived(page)
        expect(_row(page, run_id, True).locator(".scheme-changed")).to_have_text("改之前的方案算的")
        _assert_quiet(watched)


def test_poll_and_save_survive_list_races_and_failures(tmp_path: Path, browser: Browser) -> None:
    # #755 複查：
    # ① 清單上找不到那一列不掛連結（另一分頁已封存）；
    # ② 等清單時已開了另一筆計算，舊的這一次不動畫面；
    # ③ 清單讀不到，說清楚、不掛、停止鈕灰掉；
    # ④ 存檔後清單讀不到，存檔照樣算成功，後面的「計算」照開。伺服器回什麼由考卷手寫。
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.wait_for_function("document.getElementById('messages').textContent === '檢查通過'")
        outcome = page.evaluate("""async () => {
          const old = "a".repeat(32), next = "b".repeat(32), name = scheme.scheme_id;
          const done = {scheme_id: name, status: "done", stderr_tail: [], display_text: "完成",
                        result_url: "/results/" + old};
          const link = () => !document.getElementById("result-link").hidden;
          const realApi = api, realList = loadResultList, found = {};
          api = async () => done;
          openedId = name; runEdited = false;

          runId = old; loadResultList = async () => [];
          await poll(); found.missing = {link: link()};

          document.getElementById("result-link").hidden = true; say("前一句", "ok");
          let release; loadResultList = () => new Promise((resolve) => { release = resolve; });
          runId = old; const pending = poll(); await Promise.resolve(); await Promise.resolve();
          runId = next; release([{run_id: old, scheme_text: "改之前的方案算的"}, {run_id: next, scheme_text: ""}]);
          await pending; found.raced = {link: link(), message: document.getElementById("messages").textContent};

          runId = old; document.getElementById("stop").disabled = false;
          loadResultList = async () => { throw new Error("封存清單讀不到"); };
          await poll(); found.failed = {link: link(), stop: document.getElementById("stop").disabled,
                                        message: document.getElementById("messages").textContent};

          api = async (path, method) => method === "PUT" ? {message: "方案已儲存"} : {schemes: []};
          refreshPlan = async () => true;
          const stored = await holdInput(() => storeScheme());
          if (stored) await refreshAfterSave(stored.message);
          found.saved = Boolean(stored);
          api = realApi; loadResultList = realList;
          return found;
        }""")
        assert outcome["missing"] == {"link": False}
        assert outcome["raced"] == {"link": False, "message": "前一句"}
        assert outcome["failed"]["link"] is False and outcome["failed"]["stop"] is True
        assert "算完了，但結果清單讀不到：封存清單讀不到" in outcome["failed"]["message"]
        assert outcome["failed"]["message"].endswith("；重新整理頁面後到 04 看")
        assert outcome["saved"] is True
