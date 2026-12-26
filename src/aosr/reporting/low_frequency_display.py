"""低頻頻響的呈現：只讀評估原值與酬載，不重算量法或合分；這一類的字都住這裡（三項低頻尺，#1986）。"""
from __future__ import annotations

from typing import Final

from aosr.config.quality_targets import QualityTargets, WeightTable
from aosr.reporting.display import LABELS, listening_point_label, speaker_label
from aosr.scoring.contract import CategoryEvaluation
from aosr.scoring.low_frequency_response_contract import LegacyLowFrequencyResponsePayload, LowFrequencyResponsePayload
from aosr.scoring.low_frequency_three_axis_contract import LR_DIFFERENCE, THREE_AXIS_SCORE_VERSION, CurveExtreme
from aosr.scoring.low_frequency_three_axis_settings import three_axis_settings

LOW_FREQUENCY_LABELS: Final[dict[str, str]] = {
    "wide_dip_rms_low_db": "超低頻寬凹洞", "raw_peak_rms_low_db": "超低頻窄峰", "bass_deficit_db": "缺低頻",
    "wide_dip_rms_mid_db": "中低頻寬凹洞", "raw_peak_rms_mid_db": "中低頻窄峰", "lr_diff_rms_mid_db": "中低頻左右差",
    "seat_rms_db": "座位穩定度",
    "speaker_pair_required": "低頻量法需要左右各一支喇叭",
}
_WORDS: Final[dict[str, str]] = {**LABELS, **LOW_FREQUENCY_LABELS}


def low_frequency_response_description(registry: QualityTargets, purpose: str) -> str:
    """範圍與類權重只讀登記簿；這個用途沒有那一段就照實說從缺。"""
    if purpose not in {item.name for item in registry.stage_one_sections}:
        return "登記簿沒有這個用途的低頻尺，低頻頻響的範圍與類權重說明從缺"
    measure = three_axis_settings(registry, purpose).measure
    table = registry.purpose(purpose).entry("ranking.category_weights")
    if not isinstance(table, WeightTable):
        raise TypeError("ranking.category_weights 必須是權重表")
    weight = next(item.value for item in table.item if item.name == "low_frequency_response")
    parts = "、".join(f"{name} {low:g}～{high:g} Hz" for name, (low, high) in (
        ("超低頻", measure.low_band_hz), ("中低頻", measure.mid_band_hz), ("座位穩定度", measure.seat_range_hz)))
    return f"{parts}，三項相加、越小越好；類權重 {weight:g} 是暫定工程選擇，不宣稱聽感校準"


def _worst(name: str, *points: CurveExtreme) -> str:
    point = max(points, key=lambda item: item.value_db)
    return f"{name}最差 {point.value_db:.3f} dB，在 {point.frequency_hz:.1f} Hz（{speaker_label(point.speaker_id)}）"


def _component(name: str, value_db: float, *, smoothed: bool) -> str:
    """``smoothed``：左右差是不是先各自平滑過；照存檔印舊版（#2161 之前）時不是。"""
    how = "逐聲道平均" if name != LR_DIFFERENCE else "平滑後左右相減" if smoothed else "左右相減"
    return f"{_WORDS[name]} {value_db:.3f} dB（{how}）"


def low_frequency_response_lines(evaluation: CategoryEvaluation) -> tuple[str, ...]:
    """網頁、命令列與搜尋報告共用：每個細項的 dB、最差的頻率與座位（只列出、不計分）、兩支怎麼合。"""
    payload = evaluation.payload
    # 現在的入口都會先重新量、或把舊版這一類拿掉，走不到這裡；留著是怕有人直接拿存檔評估來印，被寫成「不可估」。
    if isinstance(payload, LegacyLowFrequencyResponsePayload):
        low, high = payload.scored_range_hz
        return ("這一類是舊版兩項合分量的，跟現在的三項低頻尺不能比",
                *(f"{_WORDS[item.name]} {item.value:.3f} dB（逐聲道平均）" for item in evaluation.raw_quantities),
                f"計分範圍 {low:g}～{high:g} Hz")
    if not isinstance(payload, LowFrequencyResponsePayload) or payload.evaluation.payload is None:
        return ("不可估：" + "、".join(_WORDS[reason.value] for reason in evaluation.reason_codes),)
    measured, seat = payload.evaluation.payload, payload.evaluation.payload.worst_seat
    smoothed = payload.score_version == THREE_AXIS_SCORE_VERSION
    return (*(_component(item.name, item.value, smoothed=smoothed) for item in evaluation.raw_quantities),
            _worst("寬凹洞", measured.worst_wide_dip_low, measured.worst_wide_dip_mid),
            _worst("窄峰", measured.worst_raw_peak_low, measured.worst_raw_peak_mid),
            f"座位差最大 {seat.difference_rms_db:.3f} dB，在{listening_point_label(seat.receiver_id)}"
            f"（{speaker_label(seat.speaker_id)}）",
            payload.channel_summation_text)


def low_frequency_response_note(evaluation: CategoryEvaluation | None,
                                registry: QualityTargets, purpose: str) -> str:
    """說明與詳情分行，缺評估時只列類別說明。"""
    return "\n".join((low_frequency_response_description(registry, purpose),
                      *(() if evaluation is None else low_frequency_response_lines(evaluation))))
