"""每一區可調範圍（``depth_fit.ZoneRange``）收進來的數字本身（#1468 補審 #1224 第 7、8 條）。

數字全是考卷自己編的。第 7 條：正零與負零 ``==`` 相等、位元不同，綁定面範圍比對放行、投影卻保留零的符號，下降起點
就判綁定斷掉；收進來時要統一成正零。第 8 條：JSON 的 ``false`` 被寬鬆轉型當成 0 公尺，要拒收；合法的整數 ``0`` 照收。"""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from aosr.gradient.depth_fit import ZoneRange


def _signs(given: ZoneRange) -> list[float]:
    pairs = [given.porous_m, *([given.cavity_m] if given.cavity_m is not None else [])]
    return [math.copysign(1.0, value) for pair in pairs for value in pair]


def test_negative_zero_range_is_folded_to_positive_zero_in_python_and_json() -> None:
    """抓沒統一零的符號：寫 ``-0`` 的那一面跟寫 ``0`` 的那一面，收進來要逐位相同（序列化也一樣）。"""
    plain = ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.0))
    signed = ZoneRange(porous_m=(0.05, 0.1), cavity_m=(-0.0, -0.0))
    parsed = ZoneRange.model_validate_json('{"porous_m": [0.05, 0.1], "cavity_m": [-0.0, -0.0]}')
    assert _signs(signed) == _signs(parsed) == _signs(plain) == [1.0] * 4
    assert signed.model_dump_json() == parsed.model_dump_json() == plain.model_dump_json()
    porous = ZoneRange(porous_m=(-0.0, 0.1))
    assert math.copysign(1.0, porous.porous_m[0]) == 1.0


@pytest.mark.parametrize("text", ['{"porous_m": [0.05, 0.1], "cavity_m": [false, false]}',
                                  '{"porous_m": [true, true]}',
                                  '{"porous_m": [0.05, 0.1], "cavity_m": [0, true]}'])
def test_boolean_metres_are_refused_from_json(text: str) -> None:
    """抓布林被當成公尺：``false`` 不是 0 公尺、``true`` 不是 1 公尺，拒收。"""
    with pytest.raises(ValidationError):
        ZoneRange.model_validate_json(text)


def test_boolean_metres_are_refused_from_python() -> None:
    with pytest.raises(ValidationError):
        ZoneRange.model_validate({"porous_m": (0.05, 0.1), "cavity_m": (False, False)})


def test_integer_zero_still_counts_as_zero_metres() -> None:
    """控制組：合法的整數 ``0`` 照收、當 0.0 公尺（擋布林不能連整數一起擋掉）。"""
    from_json = ZoneRange.model_validate_json('{"porous_m": [0.05, 0.1], "cavity_m": [0, 0]}')
    from_python = ZoneRange.model_validate({"porous_m": (0.05, 0.1), "cavity_m": (0, 0)})
    assert from_json.cavity_m == from_python.cavity_m == (0.0, 0.0)
    assert from_json.model_dump_json() == ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.0)).model_dump_json()


def test_boolean_metres_refusal_is_plain_words() -> None:
    """#1468 分區線審查 L3：拒收那一句是給人看的，不露 Python 原樣的「[False, False]」。"""
    for text in ('{"porous_m": [false, false]}', '{"porous_m": [0.05, 0.1], "cavity_m": [0, true]}'):
        with pytest.raises(ValidationError) as caught:
            ZoneRange.model_validate_json(text)
        message = str(caught.value.errors()[0]["msg"])
        assert "不能填「是」或「否」" in message and "False" not in message and "True" not in message, message
