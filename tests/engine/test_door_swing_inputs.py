"""#1830 開門方向：只給 01 平面圖畫門弧，不進任何計算輸入與場景指紋。

同一份方案只差開門方向時，送進計算的每一對輸入文件與場景指紋都要逐位相同；
舊方案沒有這一格照讀得進、存回去逐字不變；鍵與值寫錯就擋下。
"""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from aosr.reporting.scheme import DOOR_SWINGS, Scheme
from tests.engine._furniture_cases import fingerprint, pair, reference_document


def _document(**changes: object) -> dict[str, object]:
    return reference_document() | changes


def test_an_old_scheme_without_the_field_reads_and_dumps_unchanged() -> None:
    scheme = Scheme.model_validate(reference_document())
    assert scheme.door_swings is None
    assert "door_swings" not in json.loads(scheme.model_dump_json())


@pytest.mark.parametrize("swing", DOOR_SWINGS)
def test_each_swing_round_trips_through_the_saved_file(swing: str) -> None:
    scheme = Scheme.model_validate(_document(door_swings={"x0:z1": swing}))
    assert scheme.door_swings == {"x0:z1": swing}
    stored = json.loads(scheme.model_dump_json())
    assert stored["door_swings"] == {"x0:z1": swing}
    assert Scheme.model_validate(stored).door_swings == {"x0:z1": swing}


@pytest.mark.parametrize("bad", [{"x9:z1": "in_left"}, {"x0": "in_left"}, {"x0:z1": "sideways"}, {"x0:z1": 3}])
def test_a_key_or_value_that_is_not_a_door_swing_is_refused(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Scheme.model_validate(_document(door_swings=bad))


def test_swing_never_reaches_the_calculation_input_or_the_fingerprint() -> None:
    plain = Scheme.model_validate(reference_document())
    for swing in DOOR_SWINGS:
        swung = Scheme.model_validate(_document(door_swings={"x0:z1": swing, "yL:z2": swing}))
        assert pair(swung) == pair(plain)
        assert fingerprint(swung) == fingerprint(plain)
