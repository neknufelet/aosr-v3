"""結果頁第一層（#1342 04 結果，設計稿 IA04）：一句結論的後半、五個數字、幾處不確定。

只讀結果裡已經算好的評估與結果頁那一份（:class:`~aosr.gui.result_view.ResultView`），不另立量法也不另訂線：
- 殘響：500 與 1000 Hz 兩帶 T20 的平均，目標與「太短／太長」照那兩帶的逐帶判定（跟殘響表同一份）。
- 主位低頻起伏：低頻頻響評估存下的主位起伏（逐聲道平均），範圍照評估；只給人看，不是那一類的分數。沒有目標線，不判好壞。
- 座位間差異：同一份評估周圍點對主位的差（逐聲道平均）。同樣不判好壞。
- 最強早期反射：主位、時間窗內、兩支喇叭裡最大的那一條（相對直達），寫打到哪一面、晚多少。
- 顫動回音：結果頁那一份的牆間顫動警戒（一對牆一筆），有幾對、哪幾對。
每一格帶它屬於哪一類（``category``，品質類別代號），頁面拿來對「幾處不確定」那幾條標的類別。
結論先講被淘汰，再標出尚未評估的項目，並列殘響不在目標內、主位超過警戒線的峰或谷（照峰谷警戒，同警戒明細那一份）、
顫動回音與它沒判的頻帶；都沒有才說沒有超過警戒線（#1843）。
幾處不確定照結果頁那一份 ``caveats``（第二層的字源），這裡不另算。
"""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.quality_targets import QualityTargets
from aosr.gui.labels import LABELS
from aosr.gui.result_view import ResultView, ReverberationBandView
from aosr.gui.wall_words import reflection_words, wall_words
from aosr.reporting.compare import compare_results
from aosr.reporting.result import SchemeResult
from aosr.scoring.category_registry import EliminationReason
from aosr.scoring.contract import QualityCategory, ReverberationPayload
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.reflections_contract import ReflectionPath, ReflectionsAndEchoPayload
from aosr.scoring.reflections_cost import _flutter_reason, _flutter_scan
from aosr.scoring.timbre_cost import timbre_review_alerts
from aosr.scoring.review_alert import PeakDipReviewAlert
from aosr.scoring.reverberation_cost import target_intervals

MID_BANDS_HZ = (500.0, 1000.0)
Verdict = Literal["within", "below", "above", "mixed", "none"]
NOTHING_OVER = "沒有超過警戒線的地方"


class SummaryFigure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    key: Literal["reverberation", "low_frequency", "seats", "reflection", "flutter"]
    category: str
    label: str
    value_text: str
    target_text: str
    detail_text: str
    verdict: Verdict
    # 低頻兩個數各聲道自己的值（聲道角色 → 字，量不到寫「量不到」）：結果頁低頻那一格選了哪一支就印那一支的
    # （逐塊審主線第四步 Astra 高 4a-04：修前切左右只換曲線，兩個數一直是兩聲道平均）。其餘卡沒有，不寫出來。
    channels: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    # 殘響兩帶一短一長時第一句要講的那半句（「500 Hz 殘響太短、1000 Hz 殘響太長」）；其餘卡與其餘情形沒有。
    bands_text: str = Field(default="", exclude_if=lambda value: not value)


class ResultSummary(BaseModel):
    """``issues_text`` 接在施工清單那一句（「貼 37.5 m² 以後」）後面；不是分區的結果就自己一句。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    issues_text: str
    figures: tuple[SummaryFigure, ...]
    # 有原牆可比時第一句改講改善多少，頁面另外要拿這兩段（#1843）：淘汰放最前面，還沒評估與顫動沒判的頻帶接在後面。
    # 兩段都已經在 ``issues_text`` 裡（淘汰一定是開頭那一段）；沒有就不寫出來。
    eliminated_text: str = Field(default="", exclude_if=lambda value: not value)
    unjudged_text: str = Field(default="", exclude_if=lambda value: not value)


def _payload(result: SchemeResult, category: QualityCategory) -> object | None:
    return next((item.payload for item in result.candidate.evaluations if item.category is category), None)


def _seconds(value: float) -> str:
    return f"{value:.2f} 秒"


def _reverberation(view: ResultView, result: SchemeResult, registry: QualityTargets) -> SummaryFigure:
    """兩帶齊全、同一邊（或都在目標內）才寫平均、標「500–1000 Hz」；一帶太短、一帶太長分開寫兩帶各自的值
    （判 ``mixed``），只剩一帶量得到就寫那一帶、標那一帶（逐塊審主線第六步 Astra 高 6-02：修前只說太短、寫平均）。"""
    payload = _payload(result, QualityCategory.REVERBERATION)
    values = ({band.center_frequency_hz: band.t20.value for band in payload.bands}
              if isinstance(payload, ReverberationPayload) else {})
    bands = [band for band in view.reverberation.bands if band.center_frequency_hz in MID_BANDS_HZ]
    measured = [(band.center_frequency_hz, value) for band in bands
                if (value := values.get(band.center_frequency_hz)) is not None]
    verdicts = {band.verdict for band in bands}
    verdict: Verdict = ("mixed" if {"below_range", "above_range"} <= verdicts
                        else "below" if "below_range" in verdicts else "above" if "above_range" in verdicts
                        else "within" if verdicts == {"within_range"} else "none")
    targets = target_intervals(registry.purpose(result.scheme.purpose))
    spans = {targets[band] for band in MID_BANDS_HZ if band in targets}
    target = f"目標 {min(spans)[0]:g}–{min(spans)[1]:g} 秒" if len(spans) == 1 else ""
    if verdict == "mixed":
        value_text = "／".join(_seconds(value) for _, value in measured)
        detail = "／".join(f"{band:g} Hz" for band, _ in measured)
    elif len(measured) == 1:
        value_text, detail = _seconds(measured[0][1]), f"{measured[0][0]:g} Hz"
    else:
        value_text = _seconds(sum(value for _, value in measured) / len(measured)) if measured else "量不到"
        detail = "500–1000 Hz"
    return SummaryFigure(key="reverberation", category=QualityCategory.REVERBERATION.value, label="殘響",
                         value_text=value_text, target_text=target, detail_text=detail, verdict=verdict,
                         bands_text=_mixed_text(bands) if verdict == "mixed" else "")


def _mixed_text(bands: list[ReverberationBandView]) -> str:
    words = {"below_range": "殘響太短", "above_range": "殘響太長"}
    return "、".join(f"{band.center_frequency_hz:g} Hz {words[band.verdict]}" for band in bands if band.verdict in words)


def _low_frequency_figure(result: SchemeResult, key: Literal["low_frequency", "seats"]) -> SummaryFigure:
    payload = _payload(result, QualityCategory.LOW_FREQUENCY_RESPONSE)
    own, span = dict[str, float](), ""
    if isinstance(payload, LowFrequencyResponsePayload):
        own = payload.ripples_db if key == "low_frequency" else payload.seat_differences_db
        low, high = payload.ripple_range_hz
        span = f"{low:g}–{high:g} Hz · 不計分"  # 三項低頻尺不含主位起伏，這一格只列出。
    around = sum(1 for point in result.scheme.receiver_set.points if point.role.value == "surrounding")
    detail = span if key == "low_frequency" else f"主位與周圍 {around} 點"
    return SummaryFigure(key=key, category=QualityCategory.LOW_FREQUENCY_RESPONSE.value,
                         label="主位低頻起伏" if key == "low_frequency" else "座位間差異",
                         value_text=f"{math.fsum(own.values()) / len(own):.1f} dB" if own else "量不到",
                         target_text="", detail_text=detail, verdict="none",
                         channels=_channel_texts(result, own))


def _channel_texts(result: SchemeResult, own: dict[str, float]) -> dict[str, str]:
    """各聲道自己的那一個數（聲道角色 → 字）；沒有低頻評估是空的。"""
    roles = {channel.speaker_id: channel.role for channel in result.scheme.channel_group.channels}
    return {str(roles.get(speaker, speaker)): f"{value:.1f} dB" for speaker, value in own.items()}


def _strongest(result: SchemeResult) -> ReflectionPath | None:
    payload = _payload(result, QualityCategory.REFLECTIONS_AND_ECHO)
    if not isinstance(payload, ReflectionsAndEchoPayload):
        return None
    levels = [(path.broadband_level_db, index, path) for channel in payload.channels if channel.is_primary
              for index, path in enumerate(channel.reflections)
              if path.within_window and path.broadband_level_db is not None]
    return max(levels, key=lambda item: (item[0], -item[1]))[2] if levels else None


def _reflection(result: SchemeResult) -> SummaryFigure:
    path = _strongest(result)
    if path is None:
        return SummaryFigure(key="reflection", category=QualityCategory.REFLECTIONS_AND_ECHO.value,
                             label="最強早期反射", value_text="量不到", target_text="",
                             detail_text="", verdict="none")
    # 斜牆照比較頁的叫法、家具列寫家具，其餘認不得的照代號（第六步 Astra 高 6-03：修前不是六面外框牆一律寫「家具」）。
    names = reflection_words(result.scheme)
    where = "＋".join(names.get(wall, wall) for wall in path.wall_sequence)
    return SummaryFigure(key="reflection", category=QualityCategory.REFLECTIONS_AND_ECHO.value,
                         label="最強早期反射", value_text=f"{path.broadband_level_db:.1f} dB",
                         target_text="", detail_text=f"{where} · 晚 {path.relative_direct_delay_s * 1000:.1f} 毫秒",
                         verdict="none")


def _flutter_gap(result: SchemeResult) -> tuple[bool, int]:
    """顫動警戒那幾個頻帶：有沒有判得了的、有幾個頻帶量不到。沒有反射評估是（沒有、0）。"""
    payload = _payload(result, QualityCategory.REFLECTIONS_AND_ECHO)
    if not isinstance(payload, ReflectionsAndEchoPayload):
        return False, 0
    bands = [band for pair in payload.wall_pairs for band in pair.bands
             if band.nominal_center_hz in payload.flutter_alert_band_centers_hz]
    missing = {band.nominal_center_hz for band in bands if _flutter_reason(band) is not None}
    return any(_flutter_reason(band) is None for band in bands), len(missing)


def _flutter_walls(result: SchemeResult, view: ResultView, registry: QualityTargets) -> list[tuple[str, str]]:
    """有警報的牆對。有類別還沒評的方案，結果頁那一份沒有警報可讀，照存下的反射評估用同一支掃描判：
    不能把看得到的警報藏成「部分未判」（#1843）。"""
    payload = _payload(result, QualityCategory.REFLECTIONS_AND_ECHO)
    if view.ranking_status != "not_evaluated" or not isinstance(payload, ReflectionsAndEchoPayload):
        return [group.walls for group in view.flutter_groups]
    alerts, _ = _flutter_scan(payload, registry.purpose(result.scheme.purpose))
    return sorted({alert.walls for alert in alerts})  # 跟排名那一份同一個順序（ranking_alerts._alert_key 照牆名排）


def _flutter(result: SchemeResult, view: ResultView, registry: QualityTargets) -> SummaryFigure:
    names = wall_words(result.scheme)
    pairs = [f"{names.get(first, first)}↔{names.get(second, second)}" for first, second in
             _flutter_walls(result, view, registry)]
    judged, missing = _flutter_gap(result)
    verdict: Verdict = "none"
    if pairs:
        value, detail, verdict = f"{len(pairs)} 對牆", "、".join(pairs), "above"
        detail += f"（另有 {missing} 個頻帶量不到）" if missing else ""
    elif judged and missing:
        value, detail = "部分未判", f"還有 {missing} 個頻帶量不到"
    # 沒有反射評估（沒有牆對可判）就是量不到，不是「沒有」（逐塊審主線第四步 Astra 高 4a-03）；每一帶都判得了的「沒有」
    # 只給排得上或被淘汰的方案（有類別還沒評的方案沒有警報那一格），其餘也是量不到（複審 M1）。
    elif judged and view.ranking_status in ("rankable", "eliminated"):
        value, detail, verdict = "沒有", "", "within"
    else:
        value, detail = "量不到", ""
    return SummaryFigure(key="flutter", category=QualityCategory.REFLECTIONS_AND_ECHO.value, label="顫動回音",
                         value_text=value, target_text="", detail_text=detail, verdict=verdict)


def _worst(alerts: tuple[PeakDipReviewAlert, ...], kind: str) -> PeakDipReviewAlert | None:
    over = [alert for alert in alerts if alert.kind == kind and abs(alert.depth_db) > alert.limit_db]
    return max(over, key=lambda alert: abs(alert.depth_db) - alert.limit_db, default=None)


def _primary_peaks(result: SchemeResult, registry: QualityTargets) -> list[str]:
    """主位超過警戒線的谷與峰，各講最超的那一個。"""
    primary = result.scheme.receiver_set.primary.receiver_id
    alerts = tuple(alert for evaluation in result.candidate.evaluations
                   if evaluation.category is QualityCategory.TIMBRE_BALANCE
                   for alert in timbre_review_alerts(evaluation, registry.purpose(result.scheme.purpose))
                   if isinstance(alert, PeakDipReviewAlert) and alert.receiver_id == primary)
    worst = [(word, _worst(alerts, kind)) for kind, word in (("dip", "凹"), ("peak", "凸"))]
    return [f"{alert.center_frequency_hz:.0f} Hz 一帶{word} {abs(alert.depth_db):.0f} dB" for word, alert in worst if alert]


def _eliminated_text(reasons: tuple[EliminationReason, ...]) -> str:
    """第一句要短：只寫第一個原因，其餘寫「等 N 項」；全部原因在明細的排名那一行。"""
    if not reasons:
        return ""
    more = f"等 {len(reasons)} 項" if len(reasons) > 1 else ""
    return f"被淘汰（{LABELS.get(reasons[0].value, '超過底線')}{more}）"


def build_summary(result: SchemeResult, view: ResultView, registry: QualityTargets) -> ResultSummary:
    """只接受先經讀回驗證的結果（同結果頁）。"""
    reverberation, flutter = _reverberation(view, result, registry), _flutter(result, view, registry)
    ranking = compare_results((result,), quality_targets=registry, run_date=result.run_date)
    # 淘汰優先：同時踩底線又缺必要項目的，缺的那幾項留在淘汰那一列，不在「還沒評估」那一組（#1843）。
    eliminated = _eliminated_text(tuple(reason for row in ranking.eliminated for reason in row.reasons))
    pending = "有項目還沒評估" if ranking.not_evaluated or any(row.missing for row in ranking.eliminated) else ""
    judged, missing = _flutter_gap(result)
    gap = "" if not missing else f"顫動回音還有 {missing} 個頻帶量不到" if judged else "顫動回音量不到"
    reverberation_text = {"below": "殘響太短", "above": "殘響太長", "mixed": reverberation.bands_text}.get(
        reverberation.verdict, "")
    # 顫動卡判了有，第一句也要講（4a-03：修前只看殘響與主位峰谷，有顫動警報照說「沒有超過警戒線的地方」）。
    echo = f"{flutter.value_text}有顫動回音" if flutter.verdict == "above" else ""
    issues = [eliminated, reverberation_text, pending, *_primary_peaks(result, registry), echo, gap]
    return ResultSummary(issues_text="，".join(filter(None, issues)) or NOTHING_OVER,
                         figures=(reverberation, _low_frequency_figure(result, "low_frequency"),
                                  _low_frequency_figure(result, "seats"), _reflection(result), flutter),
                         eliminated_text=eliminated, unjudged_text="，".join(filter(None, (pending, gap))))
