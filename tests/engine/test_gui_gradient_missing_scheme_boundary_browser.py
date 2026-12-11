"""#1205 邊界題：不管下拉有沒有「選一份方案…」，清單外的方案都要收掉舊計畫、講一句、且不送舊方案的開跑請求。

前一支新題（``test_gui_gradient_missing_scheme_browser.py``）從已指定方案的網址進入，下拉沒有空白選項；
驗收者指出，從未指定方案的網址進入、先選一份方案後，空白選項仍留在清單裡：把下拉指到清單外的名字時，
值同樣是空的，舊實作卻只憑「空白選項存在」就恢復舊方案，於是舊表單留著、提示空白，還能送出舊方案的開跑請求。
這一支把有無空白選項、有無待回覆預覽四種組合擺在一起驗；真的選回空白選項的行為由既有考卷守著。
"""
from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _data, _serve
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher
from tests.engine.test_gui_gradient_missing_scheme_browser import MISSING, PROMPT
from tests.engine.test_gui_gradient_switch_browser import (
    _count_starts, _flush, _hold_plan, _plan_path, _release, _switch,
)

FULL_PROMPT = f"{PROMPT}，先重新整理網頁，再選一次方案。"
BLOCKS = ("form-block", "plan-block", "start-block")


def _snapshot(page: Page) -> dict[str, object]:
    """清乾淨的畫面：四塊（含準備失敗）收起、只留那句提示、下拉沒有值、開始不能按。"""
    return {**{name: page.locator(f"#{name}").is_visible() for name in BLOCKS},
            "prepare-failure": page.locator("#prepare-failure-block").is_visible(),
            "message": page.locator("#scheme-message").inner_text(),
            "pick": page.locator("#scheme-pick").input_value(),
            "start-disabled": page.locator("#start").is_disabled()}


def _force_start(page: Page) -> None:
    """繞過畫面直接按開始（停用也照按）：考的是開跑那一支自己認不認留在畫面上的舊預覽。"""
    page.evaluate("() => { const button = document.getElementById('start'); button.disabled = false; button.click(); }")
    _flush(page)


@pytest.mark.parametrize("blank_entry", [False, True], ids=["listed-entry", "blank-entry"])
@pytest.mark.parametrize("pending", [False, True], ids=["no-pending", "pending"])
def test_a_scheme_missing_from_the_list_is_cleared_either_way(browser: Browser, tmp_path: Path,
                                                              pending: bool, blank_entry: bool) -> None:
    """四種入口與待回覆預覽的組合：清單外的方案一律收乾淨、提示、不送舊方案的開跑請求。

    ``blank_entry``：從未指定方案的網址進入、先選一份方案，下拉因此留著空白選項。
    ``pending``：先扣住舊方案的預覽回覆，清掉之後才放行，晚到的舊回覆不准把畫面倒轉回去。
    """
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as base, \
            _open(browser, f"{base}/gradient" + ("" if blank_entry else f"?scheme={NAME}"),
                  fake_clock=True) as watched:
        page = watched.page
        if blank_entry:
            _switch(page, NAME)
        expect(page.locator("#start")).to_be_enabled()
        starts = _count_starts(page)
        if pending:
            held = _hold_plan(page, NAME)
            page.locator("#run-options summary").click()
            with page.expect_request(lambda request: _plan_path(NAME) in request.url):
                page.locator("#max-steps").fill("45")
        # 重建替身那一條路把下拉指到那一場的方案；那一份已不在清單裡，select 的值因此是空的。
        page.evaluate("(name) => { document.getElementById('scheme-pick').value = name; }", MISSING)
        page.locator("#scheme-pick").dispatch_event("change")
        if pending:
            _release(page, held, NAME)
        _flush(page)
        assert _snapshot(page) == {**{name: False for name in BLOCKS}, "prepare-failure": False,
                                   "message": FULL_PROMPT, "pick": "", "start-disabled": True}
        # 就算硬按開始，也不准拿舊方案或空代號去問（含 /schemes//start、/schemes/NAME/start）。
        _force_start(page)
        assert starts == []
        assert (watched.console_errors, watched.page_errors) == ([], [])
