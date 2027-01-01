"""#1265 單元 4：輸入頁的結果清單搬進「算過的結果與比較」；#1264 IA01c 第三刀起它是輸入頁的第 04 步（頂列「04 結果」），
不再是 01 底列打開的抽屜。資料都是考卷自己編的（控制組結果改名複製）。

一列＝一筆結果（一次計算）；勾兩筆比較（先勾的是 A，第三筆擋下）；評分設定不同的兩筆標紅；刪掉、救回刪掉的、
永久刪除的確認框字不變；存檔鎖住期間裡面的按鈕按不了；01、03 不再有第二份結果清單。"""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from playwright.sync_api import Browser, Dialog, Locator, Page, Request, Response, Route, expect

from aosr.gui.labels import RESULT_RUN_LABELS
from aosr.reporting.result import SchemeResult
from tests.engine._gui_cache import gui_load_result_memo, gui_startup_identity_memo
from tests.engine._input_step import show_step
from tests.engine._input_page_steps import (EXAMPLE, check_result, close_results, delete_button, no_autosave, open_archived, open_example_scheme, open_other_schemes, open_past, open_results, open_scheme, press_save, result_row, set_room)
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser, result
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_result_standing import changed_snapshot

FIRST, SECOND, THIRD = "1" * 32, "2" * 32, "3" * 32
# 評分不同的紅底：比單一類別名（同一列另有 not-finished 等類別時也比得準，第三趟審查建議 2）。
REGISTRY_DIFFERS = re.compile(r"(^|\s)registry-differs(\s|$)")


def _renamed(result: SchemeResult, name: str) -> SchemeResult:
    return result.model_copy(update={"scheme": result.scheme.model_copy(update={"scheme_id": name})})


def _three(root: Path, result: SchemeResult) -> None:
    """三筆正常算完、評分設定都跟現在相同的結果，三個不同名字。"""
    for run_id, name in ((FIRST, "room-one"), (SECOND, "room-two"), (THIRD, "room-three")):
        _bundle(root, _renamed(result, name), run_id)


def _active_inside_panel(page: Page) -> bool:
    return bool(page.evaluate("() => document.getElementById('results-panel').contains(document.activeElement)"))


def _dialogs(page: Page) -> list[str]:
    messages: list[str] = []

    def accept(dialog: Dialog) -> None:
        messages.append(dialog.message)
        dialog.accept()

    page.on("dialog", accept)
    return messages


def test_results_live_on_step_04_and_leave_with_it(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _three(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        # 頁面中間不再有第二份結果清單：舊的段落、A／B 兩格、舊比較連結、「選為 A」都不在了。
        for gone in ("#result-section", "#compare-a", "#compare-b", "#compare-link"):
            expect(page.locator(gone)).to_have_count(0)
        expect(page.get_by_role("button", name="選為 A")).to_have_count(0)
        expect(page.get_by_role("button", name="選為 B")).to_have_count(0)
        expect(page.locator("#results-panel")).to_be_hidden()
        # 01 底列不再有打開它的那顆鈕（#1264 IA01c：底列可以按的東西只留三樣）。
        expect(page.locator("#show-results")).to_have_count(0)
        open_results(page)
        panel = page.locator("#results-panel")
        expect(page.locator("#results-title")).to_have_text("結果")
        expect(page.locator('.app-steps a[href="/?step=04"]')).to_have_attribute("aria-current", "page")
        assert "step=04" in page.url
        assert _active_inside_panel(page)
        # 01、03 的內容不在 04 上；換回 01 就收起來，網址也回 01。
        for gone in ("#scheme-section", "#wall-section", "#input-footer"):
            expect(page.locator(gone)).to_be_hidden()
        page.locator("#scope-all").click()  # 這三筆是別間的；「全部房間」這個分頁記得，重新整理照舊
        expect(result_row(page, FIRST)).to_be_visible()
        page.go_back()
        expect(panel).to_be_hidden()
        expect(page.locator("body")).to_have_attribute("data-step", "01")
        page.go_forward()
        expect(panel).to_be_visible()
        # 重新整理還在 04，清單照樣讀得出來。
        page.reload()
        expect(panel).to_be_visible()
        expect(result_row(page, FIRST)).to_be_visible()
        # 頂列「04 結果」底下另有搜尋紀錄。
        expect(page.locator("#results-searches")).to_have_attribute("href", "/searches")
        _assert_quiet(watched)


def test_a_direct_04_load_does_not_flash_empty_and_04_leaves_the_zone_page(tmp_path: Path, browser: Browser,
                                                                           result: SchemeResult) -> None:
    """Fable 審查第 2、3 條：直接開 ?step=04 時清單還沒讀到不寫「還沒有算過」；03 那一頁開著時到 04、上一頁、下一頁，
    那一頁關掉、結果清單看得到。"""
    _three(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_results(page)
        page.locator("#scope-all").click()  # 這三筆是別間的；「全部房間」這個分頁記得，重新整理照舊
        panel = page.locator("#results-panel")
        # 直接開 ?step=04、清單還在路上：不先閃一句「還沒有算過的結果」（Fable 審查第 3 條）。
        held: list[Route] = []
        page.route("**/api/results", lambda route: held.append(route))
        page.reload()
        for _ in range(100):
            if held:
                break
            page.wait_for_timeout(50)
        assert held
        expect(panel).to_be_visible()
        expect(page.locator("#results-empty")).to_be_hidden()
        for route in held:
            route.continue_()
        page.unroute("**/api/results")
        expect(result_row(page, FIRST)).to_be_visible()
        # 「03 材料」開著時到 04、上一頁、下一頁：那一頁關掉，結果清單看得到（Fable 審查第 2 條）。
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        show_step(page, "03", zones=True)
        page.locator('.app-steps a[href="/?step=04"]').click()
        expect(panel).to_be_visible()
        page.go_back()
        expect(page.locator("body")).to_have_attribute("data-step", "03")
        expect(page.locator("#zone-page")).to_be_visible()
        page.go_forward()
        expect(page.locator("body")).to_have_attribute("data-step", "04")
        expect(page.locator("#zone-page")).to_be_hidden()
        expect(panel).to_be_visible()
        expect(result_row(page, FIRST)).to_be_visible()
        _assert_quiet(watched)


def test_empty_drawer_says_so_without_compare_row(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_results(page)
        expect(page.locator("#results-empty-title")).to_have_text("這一間還沒有結果")
        expect(page.locator("#results-foot .finish-go")).to_have_text("前往 03 材料")
        expect(page.locator("#results-list tr")).to_have_count(0)
        expect(page.locator("#compare-go")).to_be_hidden()
        _assert_quiet(watched)


def test_running_and_failed_rows_say_their_state(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _bundle(tmp_path, _renamed(result, "room-failed"), FIRST, "failed")
    _bundle(tmp_path, _renamed(result, "room-running"), SECOND)
    _bundle(tmp_path, _renamed(result, "room-done"), THIRD)
    running_text = RESULT_RUN_LABELS["running"][0]

    def mark_running(route: Route) -> None:
        # 計算中的那一筆：伺服器的計算行程是考卷造不出來的，清單那一格照伺服器的字改。
        body = route.fetch().json()
        for row in body["results"]:
            if row["run_id"] == SECOND:
                row.update(run_status="running", status_text=running_text)
        route.fulfill(json=body)

    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        page.route(f"{base}/api/results", mark_running)
        # 直接開在 04：開頁那一次讀清單還沒回來前 04 不另讀（home.js 的 openResults 看 resultsListed），只讀一次。
        # 開在 01 再換到 04，換的那一下會向伺服器重讀一次（合併表第 34 列）；這一題不等它，考完關頁時 mark_running 的
        # route.fetch 還在路上，錯誤冒到下一題開頁那一下（整檔跑時紅在 test_same_scheme_twice_… 的 _open）。
        page.goto(f"{base}/?scheme={EXAMPLE}&step=04", wait_until="networkidle")
        expect(result_row(page, FIRST).locator(".run-status")).to_have_text(RESULT_RUN_LABELS["failed"][0])
        expect(result_row(page, SECOND).locator(".run-status")).to_have_text(running_text)
        expect(result_row(page, THIRD).locator(".run-status")).to_have_count(0)
        for run_id in (FIRST, SECOND):
            assert "not-finished" in (result_row(page, run_id).get_attribute("class") or "").split()
        assert "not-finished" not in (result_row(page, THIRD).get_attribute("class") or "").split()
        _assert_quiet(watched)


def test_same_scheme_twice_is_two_rows_and_open_one_is_marked(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    name = result.scheme.scheme_id
    _saved(tmp_path, result)
    _bundle(tmp_path, result, FIRST, "failed")
    _bundle(tmp_path, result, SECOND)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        for run_id in (FIRST, SECOND):
            expect(result_row(page, run_id)).to_contain_text(name)
            expect(result_row(page, run_id).locator(".opened-mark")).to_have_count(0)
        open_scheme(page, name)
        expect(page.locator("#save-id")).to_have_value(name)
        for run_id in (FIRST, SECOND):
            expect(result_row(page, run_id).locator(".opened-mark")).to_have_text("目前開啟")
            expect(result_row(page, run_id).locator(".res-open")).to_have_attribute(
                "href", f"/results/{run_id}")
        _assert_quiet(watched)


# 記下結果清單現在的每一列，並數之後有幾列被拿掉。
WATCH_RESULT_ROWS = """() => {
  window.resultRowsBefore = [...document.querySelectorAll('#results-list tr')];
  window.resultRowsDropped = 0;
  new MutationObserver(changes => { for (const change of changes) for (const node of change.removedNodes)
    if (node.nodeType === 1 && node.matches('tr')) window.resultRowsDropped += 1;
  }).observe(document.getElementById('results-list'), {childList: true});
  return window.resultRowsBefore.length;
}"""


def test_switching_to_04_rereads_without_redrawing_unchanged_result_rows(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """#1653 同一個洞的結果清單那一半：合併表第 34 列起換到 04 會向伺服器重讀結果清單，回來時 drawResultRows 整張換掉，
    內容沒變也換，正在看、正在量的那幾列被拿掉。扣住那一次 /api/results、記下列，放了之後內容一樣，不准換列。
    重讀本身照留（第 34 列）；沒攔到那一下重讀就紅，不准空過。"""
    _three(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        held: list[Route] = []
        page.route("**/api/results", lambda route: held.append(route) if not held else route.continue_())
        open_results(page)  # 換到 04：先照記著的那一份畫，再重讀（扣在這裡）
        for _ in range(30):
            if held:
                break
            page.wait_for_timeout(100)
        assert page.evaluate(WATCH_RESULT_ROWS) == 3
        assert held, "沒攔到換到 04 那一下重讀（第 34 列）"
        with page.expect_response("**/api/results"):
            _release(held)
        page.wait_for_timeout(500)  # 回覆落地後頁面畫完（刪掉清單那一段也讀完）
        assert page.evaluate("window.resultRowsDropped") == 0
        assert page.evaluate("window.resultRowsBefore.every(row => row.isConnected)")
        expect(page.locator("#results-list tr")).to_have_count(3)
        _assert_quiet(watched)


def test_check_two_to_compare_third_is_blocked(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _three(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_results(page)
        go, hint = page.locator("#compare-go"), page.locator("#compare-hint")
        expect(hint).to_have_text("勾兩筆就能比較")
        expect(go).to_have_attribute("aria-disabled", "true")
        check_result(page, SECOND)
        expect(hint).to_contain_text("再勾一筆就能比較")
        expect(go).to_have_attribute("aria-disabled", "true")
        assert go.get_attribute("href") is None
        expect(result_row(page, SECOND).locator(".compare-mark")).to_have_text("A")
        check_result(page, FIRST)
        expect(go).to_have_attribute("aria-disabled", "false")
        expect(go).to_have_attribute("href", f"/compare/{SECOND}/{FIRST}?scheme={EXAMPLE}")
        expect(result_row(page, FIRST).locator(".compare-mark")).to_have_text("B")
        # 第三筆擋下：勾選格停用、照講怎麼換；網址不變。
        third = result_row(page, THIRD).get_by_role("checkbox")
        expect(third).to_be_disabled()
        expect(hint).to_contain_text("先取消勾選其中一筆")
        expect(go).to_have_attribute("href", f"/compare/{SECOND}/{FIRST}?scheme={EXAMPLE}")
        # 取消 A：B 遞補成 A（「先勾的是 A」照字面成立，第二趟 F4）；再勾第三筆是 B。網址、標記、提示句三處一致。
        result_row(page, SECOND).get_by_role("checkbox").uncheck()
        expect(go).to_have_attribute("aria-disabled", "true")
        expect(result_row(page, FIRST).locator(".compare-mark")).to_have_text("A")
        expect(hint).to_contain_text("已勾 A：room-one")
        expect(third).to_be_enabled()
        check_result(page, THIRD)
        expect(result_row(page, FIRST).locator(".compare-mark")).to_have_text("A")
        expect(result_row(page, THIRD).locator(".compare-mark")).to_have_text("B")
        expect(go).to_have_attribute("href", f"/compare/{FIRST}/{THIRD}?scheme={EXAMPLE}")
        expect(hint).to_have_text("已勾兩筆（A 是先勾的）；要換一筆，先取消勾選其中一筆")
        # 重讀清單（存檔、封存、算完都會）之後勾選照留。
        page.evaluate("() => loadResultList()")
        expect(go).to_have_attribute("href", f"/compare/{FIRST}/{THIRD}?scheme={EXAMPLE}")
        expect(result_row(page, THIRD).get_by_role("checkbox")).to_be_checked()
        _assert_quiet(watched)


def test_archive_two_picks_of_same_scheme_clears_both_even_if_reload_fails(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第三趟 G1：勾的 A、B 是同一份方案的兩筆，封存那一份時兩格一起清空；封存之後重讀清單失敗（不會再整張重畫）
    也一樣。再勾別筆它是 A，網址不指到已封存的那一筆。"""
    first, second, other = FIRST, SECOND, THIRD
    same = _renamed(result, "same-scheme")
    _saved(tmp_path, same)
    _bundle(tmp_path, same, first)
    _bundle(tmp_path, same, second)
    _bundle(tmp_path, _renamed(result, "other-scheme"), other)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _dialogs(page)
        check_result(page, first)
        check_result(page, second)
        page.route("**/api/results", lambda route: route.fulfill(
            status=500, content_type="application/json", body='{"error":"清單暫時讀不到"}'))
        delete_button(result_row(page, first)).click()
        expect(page.locator("#results-note")).to_contain_text("清單更新不了")
        assert page.evaluate("() => [compareChoice.a?.run_id ?? null, compareChoice.b?.run_id ?? null]") == [None, None]
        for run_id in (first, second):
            expect(result_row(page, run_id).locator(".compare-mark")).to_have_text("")
            expect(result_row(page, run_id).get_by_role("checkbox")).not_to_be_checked()
        expect(page.locator("#compare-hint")).to_have_text("勾兩筆就能比較")
        check_result(page, other)
        expect(result_row(page, other).locator(".compare-mark")).to_have_text("A")
        expect(page.locator("#compare-hint")).to_contain_text("已勾 A：other-scheme")
        go = page.locator("#compare-go")
        expect(go).to_have_attribute("aria-disabled", "true")
        assert go.get_attribute("href") is None
        # 主控台只准有攔下的那幾次 500（瀏覽器自己印的「讀取資源失敗」），頁面本身不准拋錯。
        assert all("500" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_different_scoring_settings_turn_both_rows_red(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    _bundle(tmp_path, _renamed(result, "room-two"), SECOND)
    other = _renamed(result, "room-old-scoring")
    _bundle(tmp_path, other.model_copy(update={"purpose_settings": changed_snapshot(other)}), THIRD)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        warning = page.locator("#compare-warning")
        check_result(page, FIRST)
        check_result(page, SECOND)
        for run_id in (FIRST, SECOND, THIRD):
            expect(result_row(page, run_id)).not_to_have_class(REGISTRY_DIFFERS)
        expect(warning).to_be_hidden()
        plain = result_row(page, THIRD).evaluate("node => getComputedStyle(node).backgroundColor")
        result_row(page, SECOND).get_by_role("checkbox").uncheck()
        check_result(page, THIRD)
        for run_id in (FIRST, THIRD):
            expect(result_row(page, run_id)).to_have_class("registry-differs")
            assert result_row(page, run_id).evaluate("node => getComputedStyle(node).backgroundColor") != plain
        expect(result_row(page, SECOND)).not_to_have_class(REGISTRY_DIFFERS)
        expect(warning).to_be_visible()
        expect(warning).to_have_text("評分設定不同，放在一起比會不準")
        # 不擋比較。
        expect(page.locator("#compare-go")).to_have_attribute("href", f"/compare/{FIRST}/{THIRD}?scheme={EXAMPLE}")
        # 取消其中一筆：紅底與那一句一起收起（審查建議 3）。
        result_row(page, THIRD).get_by_role("checkbox").uncheck()
        for run_id in (FIRST, THIRD):
            expect(result_row(page, run_id)).not_to_have_class(REGISTRY_DIFFERS)
        expect(warning).to_be_hidden()
        _assert_quiet(watched)


def test_archive_restore_and_delete_from_drawer_keep_confirm_words(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    name = "room-archive"
    item = _renamed(result, name)
    _saved(tmp_path, item)
    _bundle(tmp_path, item, FIRST)
    _bundle(tmp_path, _renamed(result, "room-stays"), SECOND)
    _saved(tmp_path, _renamed(result, "room-stays"))  # 刪掉開著的那一份會改開別間：留一份，抽屜不跟著空畫面收起來
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        messages = _dialogs(page)
        _relisted(page, delete_button(result_row(page, FIRST)).click)
        expect(result_row(page, FIRST)).to_have_count(0)
        assert messages[0] == f"刪掉「{name}」和它的 1 筆結果？之後可以從房間選單的「救回刪掉的」拿回來。"
        # 訊息列被抽屜蓋著：回話照抄在抽屜上方。
        expect(page.locator("#results-note")).to_have_text(page.locator("#messages").inner_text())
        expect(page.locator("#archived summary")).to_have_text("救回刪掉的（1 份方案、0 筆舊的單筆）")
        open_archived(page)
        package = page.locator(f'#archived-packages-list tr[data-scheme-id="{name}"]')
        package.get_by_role("button", name="救回", exact=True).click()
        expect(result_row(page, FIRST)).to_be_visible()
        open_past(page)
        expect(page.locator("#archived")).to_be_hidden()
        # 再封存一次、永久刪除：確認框的字跟搬家前一字不差（數字從伺服器的封存清單來）。
        _relisted(page, delete_button(result_row(page, FIRST)).click)
        expect(result_row(page, FIRST)).to_have_count(0)
        listed = page.request.get(f"{base}/api/archive").json()["packages"][0]
        open_archived(page)
        package.get_by_role("button", name="永久刪除", exact=True).click()
        expect(package).not_to_be_attached()
        assert messages[-1] == (f"會永久刪除刪掉的「{name}」（{listed['archived_text']} 刪掉、{listed['result_count']} 筆結果、"
                                f"{listed['size_text']}）。這個資料夾沒有備份，刪了救不回來。確定刪除嗎？")
        expect(result_row(page, SECOND)).to_be_visible()
        _assert_quiet(watched)


def test_menu_show_archived_opens_drawer_on_archive(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    name = "room-archive"
    _saved(tmp_path, _renamed(result, name))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        assert page.request.post(f"{base}/api/schemes/{name}/archive", data={}).ok
        page.reload(wait_until="networkidle")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        open_other_schemes(page)
        page.locator("#show-archived").click()
        expect(page.locator("#results-panel")).to_be_visible()
        expect(page.locator("#archived")).to_have_attribute("open", "")
        expect(page.locator("#archived summary")).to_be_focused()
        expect(page.locator("#archived-packages-list")).to_contain_text(name)
        expect(page.locator("body")).to_have_attribute("data-step", "04")
        _assert_quiet(watched)


def _click_center(page: Page, target: Locator) -> None:
    box = target.bounding_box()
    assert box is not None
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


def test_drawer_buttons_do_nothing_while_save_holds_the_page(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        no_autosave(page)  # 考的是拿鎖存檔時抽屜不動；自動存檔另有考卷
        set_room(page, "Lx", "5.5", leave=False)  # 存好的範例原樣存是「方案沒有變動」：改一格，存的才是新的內容
        held: list[Route] = []
        page.route("**/api/schemes/*", lambda route: held.append(route) if route.request.method == "PUT"
                   else route.continue_())
        # 記封存那一串的每一個請求（先問 archive-preview、確認後才 POST archive）。只有讀刪掉清單那一個（GET /api/archive）不記：
        # 換到 04 那一下重讀結果清單時順手讀它（合併表第 34 列），跟按「刪掉」無關；按刪掉要等封存送出去之後才會再讀它，
        # 所以鎖頁時真的按得動，archive-preview 照樣記到、照樣紅。不記的只限 GET：同一個網址送別的方法照記。
        asked: list[str] = []
        page.on("request", lambda request: asked.append(request.url) if "archive" in request.url and not (
            request.method == "GET" and urlsplit(request.url).path == "/api/archive") else None)
        dialogs: list[str] = []

        def dismiss(dialog: Dialog) -> None:
            dialogs.append(dialog.message)
            dialog.dismiss()

        page.on("dialog", dismiss)
        archive = delete_button(result_row(page, FIRST))
        # 存檔途中（伺服器還沒回）：整頁鎖住，抽屜裡的封存按了沒有反應——不問確認、不送封存。
        press_save(page)
        page.wait_for_function("document.querySelector('main').inert && inputBusy")
        for _ in range(100):  # 存檔先跑圖面檢查，再送方案：等送方案那一趟被攔住
            if held:
                break
            page.wait_for_timeout(100)
        assert len(held) == 1
        assert page.evaluate("document.querySelector('main').inert && inputBusy")
        _click_center(page, archive)
        page.wait_for_timeout(500)
        assert dialogs == [] and asked == []
        held[0].continue_()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        expect(page.locator("#messages")).to_have_text("方案已儲存")
        # 解鎖之後同一顆按得到（這次按取消，不封存）。
        delete_button(result_row(page, FIRST))
        with page.expect_event("dialog"):
            _click_center(page, archive)
        assert len(dialogs) == 1 and dialogs[0].startswith("刪掉「")
        expect(result_row(page, FIRST)).to_be_visible()
        _assert_quiet(watched)


def _order(page: Page, body: str, key: str) -> list[str]:
    """抽屜裡那張表由上到下每一列的代號（結果列 data-run-id、整包 data-package-id）。"""
    return list(page.locator(f"{body} tr").evaluate_all(f"rows => rows.map(row => row.dataset.{key})"))


def test_redraw_keeps_focus_on_same_button_of_same_row(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第二趟 F1：抽屜開著時重讀清單（存檔解鎖、算完、封存之後都會），游標留在同一筆的同一顆，不准跳去「看」。"""
    _three(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        row = result_row(page, SECOND)
        for target in (row.locator(".res-more"), row.locator(".res-open"), row.get_by_role("checkbox")):
            target.focus()
            page.evaluate("() => loadResultList().then(() => null)")
            expect(target).to_be_focused()
        delete_button(row).focus()  # 「···」開著、停在「刪掉」上：清單變了重畫，選單收起來，游標回打開它的那一顆
        page.evaluate("() => { resultRowsDrawn = null; return loadResultList().then(() => null); }")
        expect(row.locator(".res-more")).to_be_focused()
        # 結果列重畫完、封存清單還在路上（伺服器慢）的那一段：游標已經放回去了，不等封存清單回來。
        held: list[Route] = []
        page.route("**/api/archive", lambda route: held.append(route))
        target = row.locator(".res-more")
        target.focus()
        page.evaluate("() => { window.reloaded = loadResultList(); }")
        for _ in range(100):
            if held:
                break
            page.wait_for_timeout(50)
        assert len(held) == 1
        expect(target).to_be_focused()
        held[0].continue_()
        _release(held)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
        page.unroute("**/api/archive")
        page.evaluate("() => window.reloaded.then(() => null)")
        expect(target).to_be_focused()
        _assert_quiet(watched)


def test_row_gone_moves_focus_to_next_row_same_button_or_the_panel(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第二趟 F3：刪掉、救回把游標所在那一列拿掉時，游標落到下一列的同一顆；沒有下一列就落到整塊上，不准掉回頁面底層。"""
    _three(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _dialogs(page)
        order = _order(page, "#results-list", "runId")
        delete_button(result_row(page, order[1])).focus()
        _relisted(page, lambda: page.keyboard.press("Enter"))
        expect(result_row(page, order[1])).to_have_count(0)
        expect(result_row(page, order[2]).locator(".res-more")).to_be_focused()
        page.keyboard.press("Enter")  # 一路用鍵盤：打開「···」停在「看結果」，往下一格是「刪掉」
        expect(result_row(page, order[2]).get_by_role("menuitem", name="看結果")).to_be_focused()
        page.keyboard.press("ArrowDown")
        _relisted(page, lambda: page.keyboard.press("Enter"))
        expect(result_row(page, order[2])).to_have_count(0)
        expect(page.locator("#results-panel")).to_be_focused()
        # 救回刪掉的那一塊：救回第一包，游標落到下一包的「救回」；救回最後一包，落到整塊上。
        open_archived(page)
        packages = _order(page, "#archived-packages-list", "packageId")
        assert len(packages) == 2

        def restore(package: str) -> Locator:
            row = page.locator(f'#archived-packages-list tr[data-package-id="{package}"]')
            return row.get_by_role("button", name="救回", exact=True)

        restore(packages[0]).focus()
        _relisted(page, lambda: page.keyboard.press("Enter"))
        expect(restore(packages[0])).to_have_count(0)
        expect(restore(packages[1])).to_be_focused()
        _relisted(page, lambda: page.keyboard.press("Enter"))
        expect(restore(packages[1])).to_have_count(0)
        expect(page.locator("#results-panel")).to_be_focused()
        # 固定的那一顆被藏起來：游標在「全部永久刪除」上按確認，清完那一顆與整塊都藏起來，游標落到整塊上。
        _relisted(page, delete_button(result_row(page, order[0])).click)
        expect(result_row(page, order[0])).to_have_count(0)
        open_archived(page)
        page.wait_for_load_state("networkidle")
        # 藏起來的同一拍就要放好（不是等之後哪一次重讀清單才順手放回）：記下藏起來那一下的游標。
        page.evaluate("""() => new MutationObserver((changes, watch) => {
          window.whenHidden = document.activeElement.id || document.activeElement.tagName; watch.disconnect();
        }).observe(document.getElementById('clear-archive'), {attributes: true, attributeFilter: ['hidden']})""")
        page.locator("#clear-archive").focus()
        page.keyboard.press("Enter")
        expect(page.locator("#clear-archive")).to_be_hidden()
        assert page.evaluate("() => window.whenHidden") == "results-panel"
        expect(page.locator("#results-panel")).to_be_focused()
        _assert_quiet(watched)


def _relisted(page: Page, act: Callable[[], None]) -> None:
    """封存、搬回要等伺服器搬完檔（那一次 POST），再依序重讀方案、結果清單，最後才是已封存那一塊（/api/archive）：
    等搬完之後的那一次 /api/archive 回來且畫好新列，再看那一列不見了沒、游標落在哪、封存區有幾包——
    不拿 expect 的 5 秒去賭伺服器多快（慢機器上會超過，#1436）；只等結果清單也不夠，封存區那時可能還是舊的。
    「搬完之後」看的是請求什麼時候發，不看回覆什麼時候到：只認 POST 回覆之後才發出的那一次。進 04 那一下背景重讀
    （home.js openResults）在搬之前（甚至在叫這支之前）就發出的 /api/archive，回覆可能晚於 POST 才到，內容是搬之前的；
    拿它當答案，畫面早已畫好搬後的列，就永遠對不上（#1834）。"""
    moved: list[str] = []
    sent_after_move: list[Request] = []

    def note_archive_request(request: Request) -> None:
        if moved and request.method == "GET" and urlsplit(request.url).path == "/api/archive":
            sent_after_move.append(request)

    def archive_listed_after_move(response: Response) -> bool:
        path = urlsplit(response.url).path
        if response.request.method == "POST" and (path.startswith("/api/archive/") or
                                                   (path.startswith("/api/schemes/") and path.endswith("/archive"))):
            moved.append(path)
        return (bool(moved) and response.request.method == "GET" and path == "/api/archive"
                and response.request in sent_after_move)

    page.on("request", note_archive_request)
    try:
        with page.expect_response(archive_listed_after_move) as listed:
            act()
    finally:
        page.remove_listener("request", note_archive_request)
    archive = cast(dict[str, object], listed.value.json())
    packages = cast(list[dict[str, object]], archive["packages"])
    results = cast(list[dict[str, object]], archive["results"])
    expected = {"packages": [str(row["package_id"]) for row in packages],
                "results": [str(row["run_id"]) for row in results]}
    page.wait_for_function("""expected => {
      const ids = selector => [...document.querySelectorAll(selector)].map(row => row.dataset);
      const packages = ids('#archived-packages-list tr').map(row => row.packageId);
      const results = ids('#archived-list tr').map(row => row.runId);
      return JSON.stringify({packages, results}) === JSON.stringify(expected);
    }""", arg=expected)


def test_relisted_waits_for_archive_rows_after_json_parse(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """封存清單的回覆先到、JSON 晚解析時，等新列畫好才數包。"""
    _three(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_results(page)
        _dialogs(page)
        page.evaluate("""() => {
          const original = Response.prototype.json;
          Response.prototype.json = async function(...args) {
            if (new URL(this.url).pathname === '/api/archive') {
              await new Promise(resolve => setTimeout(resolve, 300));
            }
            return original.apply(this, args);
          };
        }""")
        page.route("**/__unrelated_post", lambda route: route.fulfill(json={}))

        def archive_after_noise() -> None:
            page.evaluate("""async () => {
              await fetch('/__unrelated_post', {method: 'POST'});
              await fetch('/api/archive');
            }""")
            delete_button(result_row(page, FIRST)).click()

        _relisted(page, archive_after_noise)
        assert len(_order(page, "#archived-packages-list", "packageId")) == 1
        _assert_quiet(watched)


def _stamp(root: Path, run_id: str, seconds: int) -> None:
    """結果清單照結果檔的修改時間新到舊排：把那一筆的時間釘住，抽屜的順序就固定。"""
    for path in (root / "results").glob(f"{run_id}*"):
        os.utime(path, (seconds, seconds))


def test_row_gone_lands_on_first_surviving_row_below(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第三趟 G2：那一筆不在了，游標落到「原本在它下面、現在還在的第一筆」的同一顆，不是照數字位置：
    同一份方案好幾筆一起被封存時不跳過真正的下一筆；上面同時插進新的一筆，也不落到原本在它上面的那一筆。"""
    a1, a2, b1, c1, d1, new = "1" * 32, "2" * 32, "3" * 32, "4" * 32, "5" * 32, "6" * 32
    same = _renamed(result, "room-one")
    _saved(tmp_path, same)
    for index, (item, run_id) in enumerate(((_renamed(result, "room-four"), d1), (_renamed(result, "room-three"), c1),
                                            (_renamed(result, "room-two"), b1), (same, a2), (same, a1))):
        _bundle(tmp_path, item, run_id)
        _stamp(tmp_path, run_id, 1700000000 + index * 60)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _dialogs(page)
        open_results(page)
        assert _order(page, "#results-list", "runId") == [a1, a2, b1, c1, d1]
        # 游標在 a2（第 2 列）按封存：a1、a2 同一份方案一起收走，剩 [b1, c1, d1]，落到 b1，不是第 2 列的 c1。
        delete_button(result_row(page, a2)).focus()
        _relisted(page, lambda: page.keyboard.press("Enter"))
        expect(result_row(page, a2)).to_have_count(0)
        assert _order(page, "#results-list", "runId") == [b1, c1, d1]
        expect(result_row(page, b1).locator(".res-more")).to_be_focused()
        # 游標在 c1（第 2 列）的「看」：c1 不在了、最上面同時多了新的一筆，剩 [new, b1, d1]，落到 d1，不是第 2 列的 b1。
        result_row(page, c1).locator(".res-open").focus()
        for path in (tmp_path / "results").glob(f"{c1}*"):
            path.unlink()
        _bundle(tmp_path, _renamed(result, "room-new"), new)
        _stamp(tmp_path, new, 1700001000)
        page.evaluate("() => loadResultList().then(() => null)")
        assert _order(page, "#results-list", "runId") == [new, b1, d1]
        expect(result_row(page, d1).locator(".res-open")).to_be_focused()
        _assert_quiet(watched)


def test_archive_block_folds_after_clear_then_new_archive(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第三趟順手（審查建議 1）：已封存那一塊清空時一併收合，之後再封存一筆，它出現時是收著的，沒按「看已封存的」不自己展開。"""
    _three(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _dialogs(page)
        _relisted(page, delete_button(result_row(page, FIRST)).click)
        expect(result_row(page, FIRST)).to_have_count(0)
        open_archived(page)
        page.wait_for_load_state("networkidle")
        page.locator("#clear-archive").click()
        open_past(page)
        expect(page.locator("#archived")).to_be_hidden()
        _relisted(page, delete_button(result_row(page, SECOND)).click)
        expect(result_row(page, SECOND)).to_have_count(0)
        open_past(page)
        expect(page.locator("#archived")).to_be_visible()
        assert page.locator("#archived").evaluate("node => node.open") is False
        _assert_quiet(watched)


def test_locked_page_ignores_escape_and_unlock_keeps_focus(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第二趟 F2＋F3：整頁鎖著（inert）時 Esc 不關抽屜；存檔、換方案解鎖後，游標還在抽屜裡同一筆的同一顆。"""
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        no_autosave(page)  # 考的是拿鎖存檔時抽屜不動；自動存檔另有考卷
        set_room(page, "Lx", "5.5", leave=False)  # 存好的範例原樣存是「方案沒有變動」：改一格，存的才是新的內容
        held: list[Route] = []
        page.route("**/api/schemes/*", lambda route: held.append(route) if route.request.method == "PUT"
                   else route.continue_())
        archive = result_row(page, FIRST).locator(".res-more")
        archive.focus()
        press_save(page)
        page.wait_for_function("document.querySelector('main').inert && inputBusy")
        for _ in range(100):  # 存檔先跑圖面檢查，再送方案：等送方案那一趟被攔住
            if held:
                break
            page.wait_for_timeout(100)
        assert len(held) == 1
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
        expect(page.locator("#results-panel")).to_be_visible()
        held[0].continue_()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        expect(page.locator("#messages")).to_have_text("方案已儲存")
        expect(archive).to_be_focused()
        # 換方案（開檔、範本共用的交接）鎖頁再解開：鎖著那一段伺服器慢、游標已掉回 body；解鎖後放回同一顆。
        page.wait_for_load_state("networkidle")
        previews: list[Route] = []
        page.route("**/api/input-preview", lambda route: previews.append(route))
        archive.focus()
        page.evaluate("() => { window.changed = changeInputScheme(async () => structuredClone(scheme)); }")
        page.wait_for_function("document.querySelector('main').inert && document.activeElement === document.body")
        for _ in range(100):
            if previews:
                break
            page.wait_for_timeout(50)
        assert len(previews) == 1
        previews[0].continue_()
        _release(previews)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
        page.unroute("**/api/input-preview")
        # 解鎖那一下就放回去（不是等之後哪一次重讀清單才順手放回）。
        assert page.evaluate("""async () => {
          const changed = await window.changed, active = document.activeElement;
          return [changed, active.tagName, active.textContent];
        }""") == [True, "BUTTON", "···"]
        expect(archive).to_be_focused()
        _assert_quiet(watched)


def test_show_archived_with_nothing_archived_says_so(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第二趟 F5：沒有封存時頂條「看已封存的」照樣打開抽屜、寫一句還沒有，不展開空表、不出滑動提示；
    之後從頂條結果鈕重開，那一塊照有沒有封存決定；真有表格時窄畫面才出滑動提示。"""
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=600) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _dialogs(page)
        none, archived = page.locator("#archive-none"), page.locator("#archived")
        scroll_note = page.locator(".archive-scroll-note")

        def show_archived() -> None:
            page.wait_for_function("document.body.dataset.inputReady === 'true'")
            open_other_schemes(page)
            page.locator("#show-archived").click()
            expect(page.locator("#results-panel")).to_be_visible()

        show_archived()
        expect(none).to_be_visible()
        expect(none).to_have_text("還沒有刪掉的結果")
        expect(none).to_be_focused()
        expect(archived).to_be_hidden()
        assert scroll_note.evaluate("node => getComputedStyle(node).display") == "none"
        close_results(page)  # 換到 01 再回 04：那一塊照有沒有刪掉的決定（#1264 IA01c 第三刀 b 起結果是 04 那一步）
        open_results(page)
        for gone in (none, archived):
            expect(gone).to_be_hidden()
        close_results(page)
        show_archived()
        expect(none).to_be_visible()
        _relisted(page, delete_button(result_row(page, FIRST)).click)
        expect(result_row(page, FIRST)).to_have_count(0)
        expect(none).to_be_hidden()
        open_archived(page)
        expect(scroll_note).to_be_visible()
        _assert_quiet(watched)


def test_results_note_keeps_line_breaks_like_messages(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """第二趟 F6：抽屜上方的回話跟訊息列一樣保留換行（全部清除封存有跳過的包時是兩行）。"""
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        open_results(page)
        page.evaluate("() => say('第一行\\n第二行', 'notice')")
        assert page.locator("#messages").inner_text() == "第一行\n第二行"
        assert page.locator("#results-note").inner_text() == "第一行\n第二行"
        _assert_quiet(watched)


def test_show_archived_relisted_ignores_stale_archive_from_open_results(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """#1834 重現：「看已封存的」進 04 時 openResults 背景重讀（home.js openResults → loadResultList → loadArchiveList）
    在刪掉之前就發出 GET /api/archive，它的回覆卻在刪掉的 POST 回覆之後才到（下面把它扣住，等刪後那一次重讀發出才放）。
    _relisted 不准拿這張刪前的空清單當答案：考卷程序慢一拍時（雲端），回頭看畫面時刪後那一次早已畫好一包，
    拿空清單去比就永遠對不上、等 30 秒逾時。按刪掉那一步就等到新的一包畫上去才交回，重現「慢一拍」。"""
    _bundle(tmp_path, _renamed(result, "room-one"), FIRST)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=600) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        _dialogs(page)
        stale_archive = page.request.get(f"{base}/api/archive").json()
        held: list[Route] = []
        seen_first = False
        released = 0

        def intercept_archive(route: Route) -> None:
            nonlocal seen_first, released
            if not seen_first:
                seen_first = True
                held.append(route)
                return
            if held:
                fresh = route.fetch()
                held.pop(0).fulfill(json=stale_archive)
                released += 1
                route.fulfill(response=fresh)
                return
            route.continue_()

        page.route("**/api/archive", intercept_archive)
        try:
            with page.expect_request("**/api/archive"):
                open_other_schemes(page)
                page.locator("#show-archived").click()
            expect(page.locator("#results-panel")).to_be_visible()
            expect(page.locator("#archive-none")).to_be_visible()
            def delete_and_lag() -> None:
                delete_button(result_row(page, FIRST)).click()
                page.wait_for_function("document.querySelectorAll('#archived-packages-list tr').length === 1")

            _relisted(page, delete_and_lag)
            assert released == 1
            assert len(_order(page, "#archived-packages-list", "packageId")) == 1
            expect(result_row(page, FIRST)).to_have_count(0)
            expect(page.locator("#archive-none")).to_be_hidden()
            open_archived(page)
            expect(page.locator(".archive-scroll-note")).to_be_visible()
        finally:
            for route in held:
                route.fulfill(json=stale_archive)
            held.clear()
            page.unroute("**/api/archive")
        _assert_quiet(watched)
