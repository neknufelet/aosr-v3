"""第三階段終點報告（#1986、#2142）：搜尋跟正式評分同一把低頻尺，實作差六類與總分都真的相減；換尺之前存的終點檔照原來的字印、標明舊尺。"""
from __future__ import annotations

import json
import re

import pytest
from pydantic import ValidationError

from aosr.gradient import endpoint_six
from aosr.gradient.endpoint_run import ENDPOINT_VERSION, OLD_RULER_ENDPOINT_VERSION, EndpointRecord
from aosr.gradient.endpoint_six_report import OLD_RULER_NOTE, six_endpoint_lines
from aosr.gradient.report import _endpoint_section
from tests.engine._endpoint_v4_snapshot import SNAPSHOT_JSON

FULL = (3.0, 1.0, 0.5, 0.25, 0.75, 8.0)
NUMPY = (2.5, 1.0, 0.5, 0.5, 0.75, 41.0)
SIX = (0.5, 0.0, 0.0, -0.25, 0.0, -33.0)


def _scores(*, old: bool, axes: endpoint_six.LowFrequencyAxes = (1.0, 4.5, 2.5)) -> endpoint_six.SixScores:
    if old:
        return endpoint_six.SixScores(categories=FULL, objective_total=12.5, product_total=12.0, low_frequency_objective=9.0, proxy_db=1.0)
    return endpoint_six.SixScores(categories=FULL, objective_total=12.0, product_total=12.0, low_frequency_axes=axes)


def _six(differences: endpoint_six.Categories, total: float | None, *, old: bool,
         reference: endpoint_six.Categories = NUMPY, **changes: object) -> endpoint_six.EndpointSix:
    scores = _scores(old=old)
    comparison = endpoint_six.SixComparison(
        reduced=scores, full=scores, surrogate_difference=0.0, numpy_categories=reference, numpy_total=20.0,
        numpy_unavailable_reason=None, implementation_difference=total, implementation_categories=differences,
        crossover=endpoint_six.CrossoverNotes(schroeder_frequency_hz=200.0, capped_by_upper_limit=False, reverberation_band_count=8))
    if changes:
        comparison = endpoint_six.SixComparison.model_validate({**comparison.model_dump(), 'numpy_total': None, **changes})
    return endpoint_six.EndpointSix(
        search_range_hz=(30.0, 300.0), product_range_hz=(20.0, 300.0), endpoint=comparison, baseline=comparison,
        improvement=endpoint_six.SixImprovement(reduced=scores, full=scores, numpy_categories=(0.0,) * 6, numpy_total=0.0))


def _report(differences: endpoint_six.Categories, total: float | None, *, old: bool,
            reference: endpoint_six.Categories = NUMPY, **changes: object) -> list[str]:
    return six_endpoint_lines(_six(differences, total, old=old, reference=reference, **changes))


# 舊低頻分數那幾行才有的字；其餘幾行（逐頻差、30 Hz 以下、空腔、匯出方案、秒數）不是分數。
OLD_SCORE_WORDS = ("舊合分", "新合分", "大峰", "低頻歷史對照", "主位起伏", "內部最大殘差")


@pytest.mark.parametrize("old", [False, True], ids=("same_ruler", "old_ruler"))
def test_2164_six_category_report_hides_the_old_combined_score_but_keeps_the_rest(old: bool) -> None:
    """有六類結果就不印舊尺那一組分數（「新合分 +」看起來像總分變好）；檔裡的數字照存，不是分數的幾行照印。"""
    snapshot = json.loads(SNAPSHOT_JSON)
    six = _six((*SIX[:5], None), 0.4375, old=True) if old else _six(SIX, -8.0, old=False)
    record = EndpointRecord.model_validate({
        **snapshot["record"], "format_version": OLD_RULER_ENDPOINT_VERSION if old else ENDPOINT_VERSION,
        "six_category": six.model_dump()})
    lines, own = _endpoint_section(record), six_endpoint_lines(six)
    assert lines[1:1 + len(own)] == own
    rest = lines[1 + len(own):]
    assert not [word for word in OLD_SCORE_WORDS if word in "\n".join(rest)], rest
    kept = [line for line in snapshot["lines"][1:] if not any(word in line for word in OLD_SCORE_WORDS)]
    assert len(kept) == 6 and [line for line in rest if line in kept] == kept
    assert record.improvement.objective_total == snapshot["record"]["improvement"]["objective_total"]


def test_2164_a_record_without_six_categories_still_prints_the_old_combined_score() -> None:
    """沒有六類結果的歷史檔逐字照舊。"""
    snapshot = json.loads(SNAPSHOT_JSON)
    lines = _endpoint_section(EndpointRecord.model_validate(snapshot["record"]))
    assert lines == snapshot["lines"] and any("新合分 -0.057209" in line for line in lines)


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
                                   {"objective_total": 12.5}, {"low_frequency_axes": None}])
def test_new_ruler_scores_refuse_any_old_ruler_field(extra: dict[str, float | None]) -> None:
    """#2142 審查：舊終點檔改個版本字串、補上三軸就讀得進來。三軸在的分數不准再帶舊尺的欄位，兩個總分必須相等；
    三軸那一格寫空的、舊尺也沒有，兩把尺都不是。"""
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


def test_old_ruler_scores_refuse_even_an_empty_new_ruler_field() -> None:
    """複審：舊尺的分數夾一格空的三軸也讀得進來。看的是欄位有沒有出現，不是值；包在終點檔裡那一層也一樣。"""
    old = _scores(old=True).model_dump()
    assert "low_frequency_axes" not in old
    mixed = {**old, "low_frequency_axes": None}
    with pytest.raises(ValidationError, match="新舊兩把低頻尺"):
        endpoint_six.SixScores.model_validate(mixed)
    with pytest.raises(ValidationError, match="新舊兩把低頻尺"):
        endpoint_six.SixImprovement.model_validate({"reduced": old, "full": mixed, "numpy_categories": NUMPY, "numpy_total": 0.0})


@pytest.mark.parametrize("empty", [(), ("proxy_db",), ("low_frequency_objective",), ("low_frequency_objective", "proxy_db")])
def test_old_ruler_scores_read_back_what_they_wrote(empty: tuple[str, ...]) -> None:
    """複審：那次不可估、記成空值的舊尺欄位寫出去就不見，自己寫的自己讀不回來。寫出去的要跟讀進來的逐格一樣。"""
    old = {**_scores(old=True).model_dump(mode="json"), **dict.fromkeys(empty)}
    saved = {"reduced": old, "full": old, "numpy_categories": list(NUMPY), "numpy_total": 0.0}
    written = endpoint_six.SixImprovement.model_validate(saved).model_dump_json()
    assert json.loads(written) == saved
    assert endpoint_six.SixImprovement.model_validate_json(written).model_dump_json() == written


def test_new_ruler_scores_write_only_their_own_fields() -> None:
    """這一版的分數寫出去只有三軸，舊尺那兩格連空的都不寫；讀得回來。"""
    new = _scores(old=False, axes=(1.0, None, 2.5))
    assert list(json.loads(new.model_dump_json())) == ["categories", "objective_total", "product_total", "low_frequency_axes"]
    assert endpoint_six.SixScores.model_validate_json(new.model_dump_json()) == new


SAME = (0.5, 0.0, 0.0, -0.25, 0.0, None)
# 舊檔與新檔的原因欄都是「狀態: 原因代碼」；每一個都不准原樣印給人看。
ENGLISH_CODE = re.compile(r"eliminated|not_evaluated|beyond_limit|solver_unavailable|brand_new_code|_difference|\bleft\b|\bmain\b")


@pytest.mark.parametrize("old", [False, True], ids=("same_ruler", "old_ruler"))
def test_1795_breach_says_which_item_and_by_how_much_in_plain_words(old: bool) -> None:
    """超線：講哪一項、最差多少、上限多少、超出多少、哪兩支聲道在哪個座位；不印英文狀態與代碼，也不說成不可估。"""
    lines = _report(SAME, None, old=old, numpy_unavailable_reason="eliminated", floor_breaches=(
        {"reason": "channel_matching_level_worst_beyond_limit", "worst": 9.5, "limit": 4.0, "unit": "dB",
         "roles": ("left", "right"), "receiver_id": "main"},
        {"reason": "channel_matching_tilt_worst_beyond_limit", "worst": 1.75, "limit": 1.5, "unit": "dB/oct",
         "roles": ("left", "right"), "receiver_id": "seat_7"}))
    text = "\n".join(lines)
    assert not ENGLISH_CODE.search(text), text
    assert "已淘汰、沒有總分" in _line(lines, "終點實作差")
    assert "終點超過硬底線，正式評分淘汰、不排名" in text and "numpy（正式評分）不可估" not in text
    assert "聲道音量差超線：最差 9.5 dB，上限 4 dB，超出 5.5 dB（左聲道對右聲道，座位：主位）" in text
    assert "聲道傾斜差超線：最差 1.75 dB／八度，上限 1.5 dB／八度，超出 0.25 dB／八度（左聲道對右聲道，座位：seat_7）" in text


@pytest.mark.parametrize("old", [False, True], ids=("same_ruler", "old_ruler"))
@pytest.mark.parametrize("reason,words", [
    ("eliminated", "正式評分淘汰、不排名；這份舊紀錄沒有存是哪一項、差多少"),
    ("eliminated: channel_matching_level_worst_beyond_limit", "正式評分淘汰、不排名：聲道音量差超線；這份舊紀錄沒有存差多少"),
    ("not_evaluated: solver_unavailable", "正式評分不可估（未評估）：求解不可用"),
    ("eliminated: brand_new_code", "這份程式不認得的原因"),
])
def test_1795_records_saved_before_the_change_read_in_plain_words(reason: str, words: str, old: bool) -> None:
    """舊檔只有一個英文字也讀得回：翻成白話並照實說沒存哪一項；認不得的代碼不原樣印出來。"""
    text = "\n".join(_report(SAME, None, old=old, numpy_unavailable_reason=reason))
    assert words in text and not ENGLISH_CODE.search(text), text
