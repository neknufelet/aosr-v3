"""第三階段搜尋頁瀏覽器考卷的乾淨判準：主控台的錯誤只准剛好是停止先問的那幾次，畫面上不准露出程式內的原始值（#1106）。"""
from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Page

from tests.engine.test_gui_browser import RAW_VALUES, Watched


def _drop_asks(watched: Watched, job_id: str, times: int) -> None:
    """整頁沒做成的回覆只准是停止先問的那幾次，次數也要剛好；瀏覽器替每一次印的那一行才拿掉，其他錯誤留給 :func:`_clean` 紅。"""
    assert watched.failed_responses == [f"409 /api/gradient/jobs/{job_id}/stop"] * times
    for _ in range(times):
        watched.console_errors.remove("Failed to load resource: the server responded with a status of 409 (Conflict)")


@pytest.mark.parametrize("extra", ["another address", "once more", "another error that says 409", "nothing"])
def test_only_the_expected_stop_question_is_excused(extra: str) -> None:
    """抓主控台裡有「409」就整批放過：別的網址、多一次、別的錯誤剛好帶這幾個字，都要紅。"""
    line, stop = "Failed to load resource: the server responded with a status of 409 (Conflict)", "409 /api/gradient/jobs/abc/stop"
    more = {"another address": (line, "409 /api/gradient/jobs/abc/resume"), "once more": (line, stop),
            "another error that says 409": ("TypeError: 409", None), "nothing": (None, None)}[extra]
    watched = Watched(cast(Page, None), console_errors=[line, *filter(None, more[:1])], failed_responses=[stop, *filter(None, more[1:])])
    caught = False
    try:
        _drop_asks(watched, "abc", 1)
        caught = watched.console_errors != []
    except AssertionError:
        caught = True
    assert caught == (extra != "nothing")


def _clean(page: Page, errors: list[str]) -> None:
    assert errors == []
    # 換新外框（#1287）後頁面分左欄（設定）與中間（main）兩塊、連線狀態在頂列：整份 body 都要乾淨，不只 main。
    text = page.locator("body").inner_text()
    assert not RAW_VALUES.search(text), RAW_VALUES.search(text)
