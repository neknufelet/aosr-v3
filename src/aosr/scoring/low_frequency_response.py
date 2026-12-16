"""第二階段低頻頻響：左右兩支各自量三項低頻尺（#1986，老闆 2026-12-16 第 2 波第 4 題），合分交給代價那一支。

這裡只量、只存原始 dB 與怎麼量的；三項等權相加（``sum3``）在 ``low_frequency_response_cost``。
"""
from __future__ import annotations

from aosr.config.quality_targets import QualityTargets
from aosr.scoring.contract import (
    CONTRACT_SCHEMA_VERSION, CategoryEvaluation, EvaluationState, QualityCategory, RawQuantity,
)
from aosr.scoring.contract_base import Flag, InputProvenance, ReasonCode
from aosr.scoring.low_frequency_response_contract import CHANNEL_SUMMATION, LowFrequencyResponsePayload
from aosr.scoring.low_frequency_three_axis import evaluate_three_axis, score_three_axis
from aosr.scoring.low_frequency_three_axis_contract import THREE_AXIS_SCORE_VERSION, ThreeAxisEvaluation
from aosr.scoring.low_frequency_three_axis_settings import ThreeAxisSettings, three_axis_settings
from aosr.scoring.placement import Placement
from aosr.scoring.stage_one_low_frequency import evaluate_stage_one_low_frequency
from aosr.scoring.stage_one_low_frequency_contract import StageOneLowFrequencyInput

EVALUATOR_VERSION = "aosr.scoring.low_frequency_response.v2"


def low_frequency_payload(
    evaluation: ThreeAxisEvaluation, data: StageOneLowFrequencyInput, settings: ThreeAxisSettings,
) -> LowFrequencyResponsePayload:
    """把一份量得到的三項尺評估裝成酬載；主位與喇叭清單照量的那一份輸入抄。

    主位起伏沿用第一階段低音量測，範圍給三項尺自己的直線擬合範圍：兩邊扣的是同一條直線，也不讀舊的計分範圍。
    """
    summation, text = CHANNEL_SUMMATION[evaluation.basis]
    plain = evaluate_stage_one_low_frequency(data, scoring_range_hz=settings.measure.line_fit_range_hz)
    return LowFrequencyResponsePayload(
        category="low_frequency_response", evaluation=evaluation, basis=evaluation.basis,
        score_version=THREE_AXIS_SCORE_VERSION, settings_fingerprint=settings.fingerprint,
        primary_receiver_id=data.speakers[0].primary.receiver_id,
        speaker_ids=tuple(speaker.speaker_id for speaker in data.speakers),
        primary_ripple_rms_db=tuple(speaker.payload.own_line_ripple_rms_db
                                    for speaker in plain.speakers if speaker.payload is not None),
        channel_summation=summation, channel_summation_text=text)


def evaluate_low_frequency_response(
    data: StageOneLowFrequencyInput | None, *, registry: QualityTargets, purpose: str,
    scene_fingerprint: str, placement: Placement, provenance: InputProvenance,
    input_reason: ReasonCode | None = None, candidate_id: str | None = None,
) -> CategoryEvaluation:
    """只量存下的有限元素能量；輸入組裝失敗帶原因，不把搜尋場景條件當量法前提。

    左右兩支要齊：少一支或多一支量不出左右差，整類不可估、不拿別的湊。
    """
    settings = three_axis_settings(registry, purpose)
    flags = (Flag.BASELINE_SETTINGS,) if settings.status == "baseline" else ()
    payload = None
    raw: tuple[RawQuantity, ...] = ()
    reasons: tuple[ReasonCode, ...]
    if data is None:
        if input_reason is None or candidate_id is None:
            raise ValueError("缺輸入時必須交候選代號與原因")
        reasons = (input_reason,)
    else:
        candidate_id = data.candidate_id
        evaluation = evaluate_three_axis(data, settings.measure)
        # 三項尺的每個原因碼在共用那一份都有同字面值的一條；少了就在這裡報錯，不改寫成別的原因。
        reasons = tuple(ReasonCode(code.value) for code in evaluation.reason_codes)
        if evaluation.payload is not None:
            payload = low_frequency_payload(evaluation, data, settings)
            raw = tuple(RawQuantity(name=item.name, value=item.value_db, unit="dB")
                        for item in score_three_axis(evaluation, settings).components)
    return CategoryEvaluation(
        schema_version=CONTRACT_SCHEMA_VERSION, candidate_id=candidate_id,
        scene_fingerprint=scene_fingerprint, source_model_fingerprint=None, placement=placement,
        category=QualityCategory.LOW_FREQUENCY_RESPONSE,
        state=EvaluationState.MEASURED if payload is not None else EvaluationState.UNAVAILABLE,
        payload=payload, raw_quantities=raw, category_cost=None, flags=flags, reason_codes=reasons,
        evaluator_version=EVALUATOR_VERSION, settings_fingerprint=settings.fingerprint, provenance=provenance,
    )
