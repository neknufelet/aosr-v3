"""平面圖檢查（app.js 的 refreshPlan）晚到的回覆：換了方案之後舊的那一次失敗，不准寫到新那一份的底列（#1468 輸入頁那一包）。"""
from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route

from aosr.reporting.result import SchemeResult
from tests.engine._input_page_steps import no_autosave, open_scheme, set_room
from tests.engine._input_step import in_step
from tests.engine.test_gui_archive import _saved
from tests.engine.test_gui_archive_browser import _renamed
from tests.engine.test_gui_browser import _assert_quiet, _copy_runner, _open, _serve, browser, result

FIRST = "room-a"
RUNNING = "room-b"
READY = "!inputBusy && !document.querySelector('main').inert"


def _until(page: Page, held: Sequence[object], count: int) -> None:
    for _ in range(200):
        if len(held) >= count:
            return
        page.wait_for_timeout(50)
    raise AssertionError(f"扣住的請求不到 {count} 個：{len(held)}")


def test_a_late_failure_of_the_old_scheme_does_not_mark_the_new_one(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """審查 #1459 第 1 條：B、A 都在算（主畫面跟的是 A 那一筆）。A 改定一格、自動檢查那一次在路上時打開正在算的 B；B 打開了、正在接回計算進度（還沒送自己的檢查），
    這時 A 那一次斷線。B 的底列不准寫「平面圖沒檢查成」：那是 A 的事，B 的檢查還沒問，照樣是檢查中。"""
    for index, name in enumerate((RUNNING, FIRST)):
        saved = _saved(tmp_path, _renamed(result, name))
        os.utime(saved, (1_700_000_000 + index, 1_700_000_000 + index))
    plans: list[Route] = []
    runs: list[Route] = []
    holding = [False]
    # 假計算等 release 這個檔才結束：考卷中途紅了也要放行，不然那兩支計算行程一直留著（finally）。finally 放在 with 裡面：
    # 先放行、再關伺服器，紅了不用等關伺服器那一段等到上限才放行。
    with _serve(tmp_path, _copy_runner(tmp_path, result, wait=True)) as base, _open(browser, base) as watched:
        try:
            page = watched.page
            page.wait_for_function(f"openedId === '{FIRST}' && {READY}")
            open_scheme(page, RUNNING)
            page.wait_for_function(f"openedId === '{RUNNING}' && {READY} && document.getElementById('check-state').dataset.kind !== 'pending'")
            in_step(page, "#calculate").click()
            page.wait_for_function(f"Boolean(formRunning()) && {READY}")
            open_scheme(page, FIRST)
            page.wait_for_function(f"openedId === '{FIRST}' && {READY} && document.getElementById('check-state').dataset.kind !== 'pending'")
            # A 也開算：主畫面跟的換成 A 那一筆，等一下打開 B 才會先去接回 B 的進度（openScheme 的 follow），之後才送 B 的檢查。
            in_step(page, "#calculate").click()
            page.wait_for_function(f"Boolean(formRunning()) && {READY}")
            no_autosave(page)
            page.route("**/api/plan", lambda route: plans.append(route) if holding[0] else route.continue_())
            page.route("**/api/runs/*", lambda route: runs.append(route)
                       if holding[0] and route.request.method == "GET" else route.continue_())
            holding[0] = True
            set_room(page, "Lx", str(result.scheme.scene.room_m.Lx + 0.2))
            _until(page, plans, 1)
            open_scheme(page, RUNNING)
            page.wait_for_function(f"openedId === '{RUNNING}' && {READY}")
            _until(page, runs, 1)
            # 扣住的都是 A 的（改定那一下的自動檢查；離開那一格可能多問一次）：B 自己的檢查要等接回進度之後才送。
            assert {cast(dict[str, object], route.request.post_data_json)["scheme_id"] for route in plans} == {FIRST}
            # 扣住的那幾個斷線：等瀏覽器回報每一個都失敗了（requestfailed），再跟頁面往返一次（失敗那一條路在頁面上跑完），
            # 才讀底列；不是等一段固定時間就當「沒發生」（慢機器會假綠）。
            failed: list[str] = []
            page.on("requestfailed", lambda request: failed.append(request.url) if request.url.endswith("/api/plan") else None)
            for route in plans:
                route.abort()
            _until(page, failed, len(plans))
            page.evaluate("() => new Promise(resolve => setTimeout(resolve))")
            kind = page.locator("#check-state").get_attribute("data-kind")
            words = page.locator("#check-state").text_content()
            holding[0] = False
            for route in runs:
                route.continue_()
            page.wait_for_function(f"{READY} && document.getElementById('check-state').dataset.kind === 'ok'")
            (tmp_path / "release").write_text("", encoding="utf-8")
            assert (kind, words) == ("pending", "")
            watched.console_errors[:] = [text for text in watched.console_errors if "ERR_FAILED" not in text]
            _assert_quiet(watched)
        finally:
            (tmp_path / "release").write_text("", encoding="utf-8")
