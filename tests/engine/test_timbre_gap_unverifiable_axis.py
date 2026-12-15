"""音色缺段判定：宣告軸核對不了時要照實標示（票 #943）。

驗收者兩組反例：①直接給驗證軸曲線、沒有宣告軸，交界少 300 或 302.04 Hz 仍被當成已量；
②有宣告驗證軸，但逐點表是另一來源的合成軸（首尾不變、內點乘 1+1e-9），完整資料與
分別少 300、302.04 Hz 都核對不了。兩種情況都不能默默回「已量、有數值、理由空、沒有
覆蓋不足旗標」；本題要求至少帶既有的 ``Flag.DATA_COVERAGE_SHORT`` 或改判不可估。
"""
from __future__ import annotations

import pytest

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.quality_targets import load_quality_targets
from aosr.scoring.contract import EvaluationState, Flag, TimbrePayload
from aosr.scoring.timbre import TimbreInput
from aosr.scoring.timbre_cost import cost_timbre_evaluation
from tests.engine.test_timbre_dependency_range import (
    _PURPOSE,
    _QUALITY_TARGETS,
    _evaluate,
    _input_on_axis,
)
from tests.engine.test_timbre_gap_boundary import _report_axis, _room_curve


def _data_on(
    axis: LowFrequencyAxis, missing: float | None = None, *, declared: bool = True
) -> TimbreInput:
    """照指定軸造資料；``declared=False`` 模擬直接呼叫評估器、報表沒宣告軸。"""
    full = _report_axis(axis)
    kept = tuple(f for f in full if missing is None or round(f, 2) != missing)
    data = _input_on_axis(kept, _room_curve)
    if declared:
        return data.model_copy(update={"low_frequency_axis": axis})
    return data


@pytest.mark.parametrize("missing", [300.0, 302.04])
def test_without_a_declared_axis_is_not_silently_scored(missing: float) -> None:
    """沒有宣告軸、資料正好是驗證軸少交界一點：不能默默已量且沒有任何覆蓋標示。"""
    result = _evaluate(_data_on(LowFrequencyAxis.VERIFICATION, missing, declared=False))

    assert result.state is EvaluationState.UNAVAILABLE or Flag.DATA_COVERAGE_SHORT in result.flags


@pytest.mark.parametrize("missing", [None, 300.0, 302.04])
def test_declared_axis_that_cannot_be_matched_is_explicitly_marked(
    missing: float | None,
) -> None:
    """宣告軸與逐點表無法逐點相等：完整資料、少 300、少 302.04 都要明確標示核對不了。"""
    axis = LowFrequencyAxis.VERIFICATION
    full = _report_axis(axis)
    # 合成另一來源的軸：內點微移，首尾範圍不動；不是宣稱找到真實歷史檔。
    kept = tuple(
        frequency if index in (0, len(full) - 1) else frequency * (1.0 + 1e-9)
        for index, frequency in enumerate(full)
        if missing is None or round(frequency, 2) != missing
    )
    data = _input_on_axis(kept, _room_curve).model_copy(
        update={"low_frequency_axis": axis}
    )

    result = _evaluate(data)

    assert result.state is EvaluationState.UNAVAILABLE or Flag.DATA_COVERAGE_SHORT in result.flags


def test_unmatched_declared_axis_keeps_a_complete_curves_measurement() -> None:
    """核對不了但資料完整：照實掛旗標，不把沒有缺段的正常曲線改成不可估、也不改數值。"""
    axis = LowFrequencyAxis.VERIFICATION
    full = _report_axis(axis)
    kept = tuple(
        frequency if index in (0, len(full) - 1) else frequency * (1.0 + 1e-9)
        for index, frequency in enumerate(full)
    )
    data = _input_on_axis(kept, _room_curve)

    result = _evaluate(data.model_copy(update={"low_frequency_axis": axis}))
    baseline = _evaluate(data)

    assert result.state is EvaluationState.MEASURED
    assert Flag.DATA_COVERAGE_SHORT in result.flags
    assert result.payload is not None
    assert result.payload == baseline.payload


def _shifted_verification_axis(missing: float | None = None) -> tuple[float, ...]:
    """沿用不同來源軸的做法：正式驗證軸首尾不變、內點乘 1+1e-9，可選刪掉一點。"""
    full = _report_axis(LowFrequencyAxis.VERIFICATION)
    shifted = (full[0], *(frequency * (1.0 + 1e-9) for frequency in full[1:-1]), full[-1])
    if missing is None:
        return shifted
    return tuple(frequency for frequency in shifted if round(frequency, 2) != missing)


@pytest.mark.parametrize(
    ("frequencies", "declared_axis", "coverage_short", "rms_hex", "cost_hex"),
    [
        (
            _shifted_verification_axis(302.04),
            None,
            True,
            "0x1.32e857e089327p+1",
            "0x1.40ca0a6b16c0cp-1",
        ),
        (
            _shifted_verification_axis(None),
            None,
            True,
            "0x1.32e13930b743dp+1",
            "0x1.40c919bfa7b9dp-1",
        ),
        (
            _shifted_verification_axis(302.04),
            LowFrequencyAxis.VERIFICATION,
            True,
            "0x1.32e857e089327p+1",
            "0x1.40ca0a6b16c0cp-1",
        ),
        (
            _report_axis(LowFrequencyAxis.VERIFICATION),
            None,
            False,
            "0x1.32e13930a3e95p+1",
            "0x1.40c919bfdcdbbp-1",
        ),
    ],
    ids=[
        "foreign-missing-302-undeclared",
        "foreign-complete-undeclared",
        "foreign-missing-302-declared",
        "official-complete-undeclared",
    ],
)
def test_unmatched_undeclared_axis_flags_short_coverage_and_keeps_scores_bit_for_bit(
    frequencies: tuple[float, ...],
    declared_axis: LowFrequencyAxis | None,
    coverage_short: bool,
    rms_hex: str,
    cost_hex: str,
) -> None:
    """重現 #1858：未宣告軸且核對不上任何正式軸時必須掛覆蓋不足；對照組逐位不變。"""
    data = _input_on_axis(frequencies, _room_curve).model_copy(
        update={"low_frequency_axis": declared_axis}
    )

    result = _evaluate(data)
    purpose = load_quality_targets(_QUALITY_TARGETS).purpose(_PURPOSE)
    costed = cost_timbre_evaluation(result, purpose, result.settings_fingerprint)

    assert result.state is EvaluationState.MEASURED
    assert isinstance(result.payload, TimbrePayload)
    assert result.payload.residual_rms_db.hex() == rms_hex
    assert costed.category_cost is not None
    assert costed.category_cost.value.hex() == cost_hex
    assert (Flag.DATA_COVERAGE_SHORT in result.flags) is coverage_short


@pytest.mark.parametrize("axis", list(LowFrequencyAxis))
def test_complete_official_axis_without_declaration_stays_unflagged_and_identical(
    axis: LowFrequencyAxis,
) -> None:
    """三種正式完整軸未宣告時都不誤掛覆蓋不足，酬載與宣告軸版本逐位相同。"""
    undeclared = _input_on_axis(_report_axis(axis), _room_curve)
    declared = undeclared.model_copy(update={"low_frequency_axis": axis})

    result = _evaluate(undeclared)
    baseline = _evaluate(declared)

    assert result.state is EvaluationState.MEASURED
    assert Flag.DATA_COVERAGE_SHORT not in result.flags
    assert result.flags == baseline.flags
    assert result.payload == baseline.payload
