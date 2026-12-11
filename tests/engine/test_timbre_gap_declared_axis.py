"""音色缺段判定：宣告軸逐點核對（票 #943）。

300 Hz 由密變疏的交界缺一點時，舊的鄰距尺（缺口兩邊間距和要大於較大者的 1.5 倍）剛好放過：
驗證軸那一格 1 Hz 只有交界步距的 0.49 倍，兩步加起來還是差一點才到 1.5 倍。這條路現在先認
報表頂欄宣告的低頻軸，逐點核對：資料都在宣告軸上、卻少了一個宣告點就是缺段。
考卷走「報表宣告軸」那條路（``timbre_input_from_report``）：驗證軸少 300 Hz 或交界後第一點
302.04 Hz 都必須不可估、回「計分依賴範圍內缺段」，不再照算；完整的三種合法軸照舊已量，
三個量跟主線凍結答案逐位相同。曲線直接造在宣告軸上，不跑物理；報表其餘各節借用控制組那一份。
"""
from __future__ import annotations

import numpy as np
import pytest

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.physics.report_io import PointRow, ReportOutput
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import CategoryEvaluation, EvaluationState, Flag, ReasonCode, TimbrePayload
from aosr.scoring.timbre import evaluate_timbre, timbre_input_from_report
from tests.engine.test_scheme_pipeline import shared_control_result
from tests.engine.test_timbre_dependency_range import _PROVENANCE, _PURPOSE, _QUALITY_TARGETS
from tests.engine.test_timbre_gap_boundary import _MAIN_ANSWERS, _report_axis, _room_curve

_SOURCE_REFERENCE = "共同聲源功率基準"


@pytest.fixture(scope="module")
def base_report(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> ReportOutput:
    """控制組第一對報表：只借場景與能力宣告，逐點表與宣告軸在每一題自己造。"""
    result: SchemeResult = shared_control_result(tmp_path_factory, worker_id, "wall-1")
    report = result.pairs[0].report
    assert report.points is not None
    return report


def _on_declared_axis(
    axis: LowFrequencyAxis, frequencies: tuple[float, ...], base: ReportOutput
) -> CategoryEvaluation:
    """照宣告軸造一份報表逐點表，走產品同一條「報表 → 音色輸入」的路量一次。"""
    db_values = _room_curve(np.asarray(frequencies, dtype=np.float64))
    energies = tuple(float(10.0 ** (value / 10.0)) for value in db_values)
    points = tuple(
        PointRow(
            frequency_hz=float(frequency),
            fem_energy=None,
            direct_energy=energy,
            reflected_energy=0.0,
            interference_energy=0.0,
            late_energy=0.0,
            scattering=0.0,
            geometric_energy=energy,
            w_fem=0.0,
            w_geo=1.0,
            total_energy=energy,
        )
        for frequency, energy in zip(frequencies, energies, strict=True)
    )
    report = base.model_copy(update={
        "top": base.top.model_copy(update={"low_frequency_axis": axis}),
        "points": points,
    })
    data = timbre_input_from_report(
        report,
        candidate_id="candidate-943",
        speaker_id="left",
        receiver_id="seat-a",
        source_reference=_SOURCE_REFERENCE,
        provenance=_PROVENANCE,
    )
    return evaluate_timbre(data, purpose=_PURPOSE, quality_targets_path=_QUALITY_TARGETS)


@pytest.mark.parametrize("frequency", [300.0, 302.04])
def test_missing_transition_point_on_the_declared_axis_is_unavailable(
    base_report: ReportOutput, frequency: float
) -> None:
    """宣告驗證軸、逐點表少交界那一點（300 Hz 或交界後第一點 302.04 Hz）：不可估，不再照算。"""
    axis = LowFrequencyAxis.VERIFICATION
    full = _report_axis(axis)
    index = next(i for i, value in enumerate(full) if round(value, 2) == frequency)
    kept = full[:index] + full[index + 1:]

    evaluation = _on_declared_axis(axis, kept, base_report)

    assert evaluation.state is EvaluationState.UNAVAILABLE
    assert evaluation.reason_codes == (ReasonCode.TIMBRE_SCORING_RANGE_GAP,)
    assert evaluation.payload is None


@pytest.mark.parametrize("axis", list(LowFrequencyAxis))
def test_complete_declared_axis_keeps_the_main_answers_bit_for_bit(
    base_report: ReportOutput, axis: LowFrequencyAxis
) -> None:
    """三種合法宣告軸整條：照舊已量、沒有缺段旗標，三個量跟主線凍結答案逐位相同。"""
    frequencies = _report_axis(axis)

    evaluation = _on_declared_axis(axis, frequencies, base_report)

    assert evaluation.state is EvaluationState.MEASURED
    assert evaluation.reason_codes == ()
    assert Flag.DATA_COVERAGE_SHORT not in evaluation.flags
    payload = evaluation.payload
    assert isinstance(payload, TimbrePayload)
    measured = (payload.tilt_db_per_octave, payload.residual_rms_db, payload.target_deviation_rms_db)
    assert tuple(value.hex() for value in measured) == _MAIN_ANSWERS[axis]
