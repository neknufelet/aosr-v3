"""宣告軸核對不了時，仍必須保留真實相鄰頻點的缺段檢查（票 #943 複驗修正）。

前版修補在宣告軸核對不了（_declared_axis_gap 回 None）時直接略過相鄰頻點間距檢查，
導致非正式軸貼近計分上界（8000 Hz 前最後一點）或中段少一點時，原本該拒算的缺段
被放成已量且產出分數。本考卷重現審查指出的等比頻率曲線（8000 * 2**(0.02*k + 0.015)）
並宣告 VERIFICATION 軸，確認缺點必拒算且完整資料照樣掛出無法核對的覆蓋不足旗標。
"""
from __future__ import annotations

import pytest

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.scoring.contract import EvaluationState, Flag, ReasonCode
from tests.engine.test_timbre_dependency_range import _evaluate, _input_on_axis
from tests.engine.test_timbre_gap_boundary import _room_curve


def _off_axis_geometric_frequencies() -> tuple[float, ...]:
    """審查重現案例：8000 * 2^(0.02k + 0.015)，k = -500..69，刻意不落在任何正式軸上。"""
    return tuple(float(8000.0 * (2.0 ** (0.02 * k + 0.015))) for k in range(-500, 70))


def _missing_last_point_before_8000() -> tuple[float, ...]:
    frequencies = _off_axis_geometric_frequencies()
    last_inside = max(index for index, value in enumerate(frequencies) if value <= 8000.0)
    return frequencies[:last_inside] + frequencies[last_inside + 1:]


def _missing_interior_point_near_1000() -> tuple[float, ...]:
    frequencies = _off_axis_geometric_frequencies()
    middle = min(range(len(frequencies)), key=lambda index: abs(frequencies[index] - 1000.0))
    return frequencies[:middle] + frequencies[middle + 1:]


@pytest.mark.parametrize(
    ("case_name", "frequencies"),
    [
        ("last-point-below-8000hz", _missing_last_point_before_8000()),
        ("interior-point-near-1000hz", _missing_interior_point_near_1000()),
    ],
)
def test_unverifiable_declared_axis_still_rejects_local_adjacent_gaps(
    case_name: str, frequencies: tuple[float, ...]
) -> None:
    """宣告軸核對不了時，真實相鄰頻點的缺段檢查仍要拒算，並同時標出覆蓋不足。"""
    del case_name
    data = _input_on_axis(frequencies, _room_curve).model_copy(
        update={"low_frequency_axis": LowFrequencyAxis.VERIFICATION}
    )

    result = _evaluate(data)

    assert result.state is EvaluationState.UNAVAILABLE
    assert result.reason_codes == (ReasonCode.TIMBRE_SCORING_RANGE_GAP,)
    assert Flag.DATA_COVERAGE_SHORT in result.flags
    assert result.payload is None


def test_unverifiable_declared_axis_complete_curve_keeps_payload_and_flags_mismatch() -> None:
    """同一條非正式軸完整無缺段時，維持已量與相同數值，同時照樣標出宣告軸無法核對。"""
    frequencies = _off_axis_geometric_frequencies()
    baseline_input = _input_on_axis(frequencies, _room_curve)
    declared_input = baseline_input.model_copy(
        update={"low_frequency_axis": LowFrequencyAxis.VERIFICATION}
    )

    baseline = _evaluate(baseline_input)
    result = _evaluate(declared_input)

    assert result.state is EvaluationState.MEASURED
    assert Flag.DATA_COVERAGE_SHORT in result.flags
    assert result.payload is not None
    assert result.payload == baseline.payload
