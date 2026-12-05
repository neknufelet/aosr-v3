"""能力表那一行的頻率範圍印法：兩個不同端點不准印成同一點（#1468 第四步 4-11）。

放在新檔是因為 test_capabilities.py 已經長到檔案行數上限。
"""
from __future__ import annotations

from aosr.physics.capability_report import format_frequency_range


def test_close_but_different_endpoints_print_differently() -> None:
    lower, upper = format_frequency_range((100.00001, 100.00002)).strip("[]").split(", ")
    assert lower != upper
    assert (float(lower), float(upper)) == (100.00001, 100.00002)


def test_ordinary_endpoints_keep_the_short_form() -> None:
    """一般範圍照舊用 :g 的短寫法，報告裡現有的那幾行一字不變。"""
    assert format_frequency_range((20.0, 300.0)) == "[20, 300]"
    assert format_frequency_range((226.27, 300.0)) == "[226.27, 300]"
