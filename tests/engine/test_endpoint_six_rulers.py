"""第三階段終點報告（#1986、#2142）：搜尋跟正式評分同一把低頻尺，實作差六類與總分都真的相減；換尺之前存的終點檔照原來的字印、標明舊尺。"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from aosr.gradient import endpoint_six
from aosr.gradient.endpoint_six_report import OLD_RULER_NOTE, six_endpoint_lines

FULL = (3.0, 1.0, 0.5, 0.25, 0.75, 8.0)
NUMPY = (2.5, 1.0, 0.5, 0.5, 0.75, 41.0)
SIX = (0.5, 0.0, 0.0, -0.25, 0.0, -33.0)


def _scores(*, old: bool, axes: endpoint_six.LowFrequencyAxes = (1.0, 4.5, 2.5)) -> endpoint_six.SixScores:
    if old:
        return endpoint_six.SixScores(categories=FULL, objective_total=12.5, product_total=12.0, low_frequency_objective=9.0, proxy_db=1.0)
    return endpoint_six.SixScores(categories=FULL, objective_total=12.0, product_total=12.0, low_frequency_axes=axes)


def _report(differences: endpoint_six.Categories, total: float | None, *, old: bool,
            reference: endpoint_six.Categories = NUMPY) -> list[str]:
    scores = _scores(old=old)
    comparison = endpoint_six.SixComparison(
        reduced=scores, full=scores, surrogate_difference=0.0, numpy_categories=reference, numpy_total=20.0,
        numpy_unavailable_reason=None, implementation_difference=total, implementation_categories=differences,
        crossover=endpoint_six.CrossoverNotes(schroeder_frequency_hz=200.0, capped_by_upper_limit=False, reverberation_band_count=8))
    return six_endpoint_lines(endpoint_six.EndpointSix(
        search_range_hz=(30.0, 300.0), product_range_hz=(20.0, 300.0), endpoint=comparison, baseline=comparison,
        improvement=endpoint_six.SixImprovement(reduced=scores, full=scores, numpy_categories=(0.0,) * 6, numpy_total=0.0)))


def _line(lines: list[str], start: str) -> str:
    return next(line for line in lines if line.strip().startswith(start))


def test_the_same_ruler_report_prints_every_difference() -> None:
    """抓低頻那一列又印「不比」、總差漏了低頻，或沒說兩邊同一把尺。"""
    lines = _report(SIX, -8.0, old=False)
    text = "\n".join(lines)
    assert _line(lines, "低頻響應").endswith("｜8｜8｜41｜-33")
    assert _line(lines, "終點實作差").endswith("搜尋減正式 -8")
    assert "同一把低頻分數" in lines[0] and "低段 1、中段 4.5、座位 2.5" in text
    assert not any(word in text for word in ("不比", "代理", "舊尺", "只算同一把尺的五類"))


def test_an_unavailable_category_still_reads_unavailable() -> None:
    """低頻自己不可估時印「不可估」，不冒充成兩把尺不同。"""
    lines = _report((*SIX[:5], None), None, old=False, reference=(*NUMPY[:5], None))
    assert _line(lines, "低頻響應").endswith("｜不可估｜不可估") and _line(lines, "終點實作差").endswith("不可估")


def test_records_saved_before_the_change_say_old_ruler_and_keep_their_words() -> None:
    """換尺之前存的終點（低頻那一格兩邊的尺不同）：照存的數字與原來的字印，開頭標明舊尺。"""
    lines = _report((*SIX[:5], None), 0.4375, old=True)
    assert lines[0].strip() == OLD_RULER_NOTE and "舊尺" in OLD_RULER_NOTE
    assert _line(lines, "低頻響應").endswith("｜8｜8｜41｜兩邊的尺不同，不比")
    assert "numpy（正式六類評分，低頻用三項低頻尺）20；JAX 減 numpy（只算同一把尺的五類）0.4375" in _line(lines, "終點實作差")


def test_records_saved_before_the_formal_ruler_changed_still_print_all_six() -> None:
    """正式評分換尺（#1986）之前存的終點六類都有差：照印數字，不冠上「兩邊的尺不同」。"""
    lines = _report((*SIX[:5], 0.125), 0.46875, old=True)
    assert _line(lines, "低頻響應").endswith("｜0.125") and "兩邊的尺不同" not in "\n".join(lines)


def test_two_rulers_never_mix_in_one_record() -> None:
    """抓一份終點裡有的分數帶三軸、有的是舊尺，還照樣相減或印出來。"""
    new, old = _scores(old=False), _scores(old=True)
    with pytest.raises(ValueError, match="同一把低頻尺"):
        endpoint_six._score_improvement(new, old)
    gain = endpoint_six._score_improvement(new, _scores(old=False, axes=(0.5, 4.0, 3.0)))
    assert gain.low_frequency_axes == (0.5, 0.5, -0.5) and gain.product_total == 0.0
    with pytest.raises(ValidationError):
        endpoint_six.SixScores.model_validate({**new.model_dump(), "low_frequency_axes": (1.0, 2.0)})


@pytest.mark.parametrize("extra", [{"proxy_db": 1.0}, {"low_frequency_objective": 9.0}, {"proxy_db": None},
                                   {"objective_total": 12.5}])
def test_new_ruler_scores_refuse_any_old_ruler_field(extra: dict[str, float | None]) -> None:
    """#2142 審查：舊終點檔改個版本字串、補上三軸就讀得進來。三軸在的分數不准再帶舊尺的欄位，兩個總分必須相等。"""
    new = _scores(old=False).model_dump()
    assert endpoint_six.SixScores.model_validate(new) == _scores(old=False)
    with pytest.raises(ValidationError, match="新舊兩把低頻尺"):
        endpoint_six.SixScores.model_validate({**new, **extra})


@pytest.mark.parametrize("missing", ["proxy_db", "low_frequency_objective"])
def test_old_ruler_scores_must_carry_their_own_fields(missing: str) -> None:
    """沒有三軸又缺舊尺欄位的，兩把尺都不是；舊檔裡記成空值（那次不可估）的照收。"""
    old = _scores(old=True).model_dump()
    with pytest.raises(ValidationError, match="新舊兩把低頻尺"):
        endpoint_six.SixScores.model_validate({key: value for key, value in old.items() if key != missing})
    assert endpoint_six.SixScores.model_validate({**old, missing: None}).low_frequency_axes is None
