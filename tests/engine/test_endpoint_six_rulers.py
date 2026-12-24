"""第三階段終點報告（#1986）：JAX 續用原本兩個低頻分項、正式評分用三項低頻尺，低頻那一列不相減，總差只算其餘五類。"""
from __future__ import annotations

import re

import numpy as np
import pytest

from aosr.gradient import endpoint_six
from aosr.gradient.endpoint_six_report import six_endpoint_lines

FULL = (3.0, 1.0, 0.5, 0.25, 0.75, 8.0)
NUMPY = (2.5, 1.0, 0.5, 0.5, 0.75, 41.0)
# 手算：1.0×0.5＋0.5×0＋0.5×0＋0.25×(−0.25)＋0.25×0 = 0.4375；低頻 0.25×(8−41) 不准混進來。
WEIGHTS = np.asarray([1.0, 0.5, 0.5, 0.25, 0.25, 0.25])
FIVE = 0.4375


def _scores(categories: endpoint_six.Categories, product: float | None = 12.0) -> endpoint_six.SixScores:
    return endpoint_six.SixScores(categories=categories, objective_total=12.5, product_total=product,
                                  low_frequency_objective=9.0, proxy_db=1.0)


def _report(differences: endpoint_six.Categories, total: float | None, reference: endpoint_six.Categories = NUMPY,
            **changes: object) -> list[str]:
    scores = _scores(FULL)
    comparison = endpoint_six.SixComparison(
        reduced=scores, full=scores, surrogate_difference=0.0, numpy_categories=reference, numpy_total=20.0,
        numpy_unavailable_reason=None, implementation_difference=total, implementation_categories=differences,
        crossover=endpoint_six.CrossoverNotes(schroeder_frequency_hz=200.0, capped_by_upper_limit=False, reverberation_band_count=8))
    if changes:
        comparison = endpoint_six.SixComparison.model_validate({**comparison.model_dump(), 'numpy_total': None, **changes})
    return six_endpoint_lines(endpoint_six.EndpointSix(
        search_range_hz=(30.0, 300.0), product_range_hz=(20.0, 300.0), endpoint=comparison, baseline=comparison,
        improvement=endpoint_six.SixImprovement(reduced=scores, full=scores, numpy_categories=(0.0,) * 6, numpy_total=0.0)))


def _line(lines: list[str], start: str) -> str:
    return next(line for line in lines if line.strip().startswith(start))


def test_low_frequency_is_never_subtracted_and_the_total_covers_the_other_five() -> None:
    """抓低頻照樣相減、總差混進低頻、或漏乘類權重。"""
    each, total = endpoint_six._same_ruler_differences(_scores(FULL), NUMPY, 20.0, WEIGHTS)
    assert each == (0.5, 0.0, 0.0, -0.25, 0.0, None)
    assert total == pytest.approx(FIVE, abs=1e-15)


@pytest.mark.parametrize("full,reference,numpy_total", [
    (_scores(FULL), NUMPY, None), (_scores(FULL, None), NUMPY, 20.0),
    (_scores((3.0, None, *FULL[2:])), NUMPY, 20.0), (_scores(FULL), (None, *NUMPY[1:]), 20.0)])
def test_a_missing_side_leaves_the_total_blank(
        full: endpoint_six.SixScores, reference: endpoint_six.Categories, numpy_total: float | None) -> None:
    """抓缺一類或缺總分時拿剩下幾類湊出一個總差。"""
    each, total = endpoint_six._same_ruler_differences(full, reference, numpy_total, WEIGHTS)
    assert total is None and each[-1] is None


def test_report_says_the_two_rulers_differ_and_still_prints_the_formal_score() -> None:
    """抓低頻那一列印成「不可估」或印出差，或 numpy 欄沒照印正式的三項分數。"""
    lines = _report((0.5, 0.0, 0.0, -0.25, 0.0, None), FIVE)
    assert _line(lines, "低頻響應").endswith("｜8｜8｜41｜兩邊的尺不同，不比")
    assert _line(lines, "音色平衡").endswith("｜3｜3｜2.5｜0.5")
    total = _line(lines, "終點實作差")
    assert "numpy（正式六類評分，低頻用三項低頻尺）20；JAX 減 numpy（只算同一把尺的五類）0.4375" in total


def test_report_keeps_the_words_of_records_saved_before_the_change() -> None:
    """改尺前存的終點檔六類都有差：照印數字，不冠上「兩邊的尺不同」。"""
    lines = _report((0.5, 0.0, 0.0, -0.25, 0.0, 0.125), 0.46875)
    assert _line(lines, "低頻響應").endswith("｜0.125")
    total = _line(lines, "終點實作差")
    assert "numpy（正式六類評分）20；JAX 減 numpy 0.46875" in total and "兩邊的尺不同" not in "\n".join(lines)


def test_an_unavailable_category_still_reads_unavailable() -> None:
    """低頻自己不可估時印「不可估」，不冒充成兩把尺不同。"""
    lines = _report((0.5, 0.0, 0.0, -0.25, 0.0, None), None, (*NUMPY[:5], None))
    assert _line(lines, "低頻響應").endswith("｜不可估｜不可估")


SAME = (0.5, 0.0, 0.0, -0.25, 0.0, None)
# 舊檔與新檔的原因欄都是「狀態: 原因代碼」；每一個都不准原樣印給人看。
ENGLISH_CODE = re.compile(r"eliminated|not_evaluated|beyond_limit|solver_unavailable|brand_new_code|_difference|\bleft\b|\bmain\b")


def test_1795_breach_says_which_item_and_by_how_much_in_plain_words() -> None:
    """超線：講哪一項、最差多少、上限多少、超出多少、哪兩支聲道在哪個座位；不印英文狀態與代碼，也不說成不可估。"""
    lines = _report(SAME, None, numpy_unavailable_reason="eliminated", floor_breaches=(
        {"reason": "channel_matching_level_worst_beyond_limit", "worst": 9.5, "limit": 4.0, "unit": "dB",
         "roles": ("left", "right"), "receiver_id": "main"},
        {"reason": "channel_matching_tilt_worst_beyond_limit", "worst": 1.75, "limit": 1.5, "unit": "dB/oct",
         "roles": ("left", "right"), "receiver_id": "seat_7"}))
    text = "\n".join(lines)
    assert not ENGLISH_CODE.search(text), text
    assert "終點超過硬底線，正式評分淘汰、不排名" in text and "numpy（正式評分）不可估" not in text
    assert "聲道音量差超線：最差 9.5 dB，上限 4 dB，超出 5.5 dB（左聲道對右聲道，座位：主位）" in text
    assert "聲道傾斜差超線：最差 1.75 dB／八度，上限 1.5 dB／八度，超出 0.25 dB／八度（左聲道對右聲道，座位：seat_7）" in text


@pytest.mark.parametrize("reason,words", [
    ("eliminated", "正式評分淘汰、不排名；這份舊紀錄沒有存是哪一項、差多少"),
    ("eliminated: channel_matching_level_worst_beyond_limit", "正式評分淘汰、不排名：聲道音量差超線；這份舊紀錄沒有存差多少"),
    ("not_evaluated: solver_unavailable", "正式評分不可估（未評估）：求解不可用"),
    ("eliminated: brand_new_code", "這份程式不認得的原因"),
])
def test_1795_records_saved_before_the_change_read_in_plain_words(reason: str, words: str) -> None:
    """舊檔只有一個英文字也讀得回：翻成白話並照實說沒存哪一項；認不得的代碼不原樣印出來。"""
    text = "\n".join(_report(SAME, None, numpy_unavailable_reason=reason))
    assert words in text and not ENGLISH_CODE.search(text), text
