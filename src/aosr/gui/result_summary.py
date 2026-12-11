"""結果頁第一層（#1342 04 結果，設計稿 IA04）：一句結論的後半、五個數字、幾處不確定。

只讀結果裡已經算好的評估與結果頁那一份（:class:`~aosr.gui.result_view.ResultView`），不另立量法也不另訂線：
- 殘響：500 與 1000 Hz 兩帶 T20 的平均，目標與「太短／太長」照那兩帶的逐帶判定（跟殘響表同一份）。
- 主位低頻起伏：低頻頻響評估的「主位起伏」原值（逐聲道平均），計分範圍照評估。沒有登記目標線，所以不判好壞。
- 座位間差異：同一份評估的「座位間差異」原值（逐聲道平均，主位與周圍點）。同樣不判好壞。
- 最強早期反射：主位、時間窗內、兩支喇叭裡最大的那一條（相對直達），寫打到哪一面、晚多少。
- 顫動回音：結果頁那一份的牆間顫動警戒（一對牆一筆），有幾對、哪幾對。
每一格帶它屬於哪一類（``category``，品質類別代號），頁面拿來對「幾處不確定」那幾條標的類別。
結論標出尚未評估的項目，並列殘響不在目標內、主位超過警戒線的峰或谷（照峰谷警戒，同警戒明細那一份）。
幾處不確定照結果頁那一份 ``caveats``（第二層的字源），這裡不另算。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.quality_targets import QualityTargets
from aosr.gui.labels import LABELS
from aosr.gui.result_view import ResultView, ReverberationBandView
from aosr.gui.wall_words import reflection_words, wall_words
from aosr.reporting.compare import compare_results
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory, ReverberationPayload
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.reflections_contract import ReflectionPath, ReflectionsAndEchoPayload
from aosr.scoring.reflections_cost import _flutter_reason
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
    evaluation = next((item for item in result.candidate.evaluations
                       if item.category is QualityCategory.LOW_FREQUENCY_RESPONSE), None)
    name = "own_line_ripple_rms_db" if key == "low_frequency" else "seat_robustness_rms_db"
    value = None if evaluation is None else next(
        (item.value for item in evaluation.raw_quantities if item.name == name), None)
    payload = None if evaluation is None else evaluation.payload
    span = (f"{payload.scored_range_hz[0]:g}–{payload.scored_range_hz[1]:g} Hz"
            if isinstance(payload, LowFrequencyResponsePayload) else "")
    around = sum(1 for point in result.scheme.receiver_set.points if point.role.value == "surrounding")
    detail = span if key == "low_frequency" else f"主位與周圍 {around} 點"
    return SummaryFigure(key=key, category=QualityCategory.LOW_FREQUENCY_RESPONSE.value,
                         label="主位低頻起伏" if key == "low_frequency" else "座位間差異",
                         value_text="量不到" if value is None else f"{value:.1f} dB",
                         target_text="", detail_text=detail, verdict="none",
                         channels=_channel_texts(result, payload, name))


def _channel_texts(result: SchemeResult, payload: object, name: str) -> dict[str, str]:
    """各聲道自己的那一個數（聲道角色 → 字）；沒有低頻評估是空的。"""
    if not isinstance(payload, LowFrequencyResponsePayload):
        return {}
    roles = {channel.speaker_id: channel.role for channel in result.scheme.channel_group.channels}
    return {str(roles.get(speaker.speaker_id, speaker.speaker_id)):
            "量不到" if speaker.payload is None else f"{getattr(speaker.payload, name):.1f} dB"
            for speaker in payload.evaluation.speakers}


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


def _flutter(result: SchemeResult, view: ResultView) -> SummaryFigure:
    names = wall_words(result.scheme)
    pairs = [f"{names.get(first, first)}↔{names.get(second, second)}" for first, second in
             (group.walls for group in view.flutter_groups)]
    # 沒有反射評估（沒有牆對可判）就是量不到，不是「沒有」（逐塊審主線第四步 Astra 高 4a-03）；顫動警報只有排得上或被淘汰
    # 的方案才算過（有類別還沒評的方案沒有警報那一格），其餘也是量不到（複審 M1）；部分選定頻帶不可測時改標「部分未判」（#1843）。
    payload = _payload(result, QualityCategory.REFLECTIONS_AND_ECHO)
    active = isinstance(payload, ReflectionsAndEchoPayload) and view.ranking_status in ("rankable", "eliminated")
    selected = set(payload.flutter_alert_band_centers_hz) if isinstance(payload, ReflectionsAndEchoPayload) else set()
    bands = ([band for pair in payload.wall_pairs for band in pair.bands if band.nominal_center_hz in selected]
             if active and isinstance(payload, ReflectionsAndEchoPayload) else [])
    has_assessed = any(_flutter_reason(band) is None for band in bands)
    unassessed = sorted({band.frequency_hz for band in bands if _flutter_reason(band) is not None})
    all_present = (bool(selected) and isinstance(payload, ReflectionsAndEchoPayload) and bool(payload.wall_pairs)
                   and all(selected <= {band.nominal_center_hz for band in pair.bands} for pair in payload.wall_pairs))
    all_assessed = has_assessed and not unassessed and all_present
    if pairs:
        note = f"{'、'.join(pairs)}（另有 {len(unassessed)} 個頻帶量不到）" if unassessed else "、".join(pairs)
        return SummaryFigure(key="flutter", category=QualityCategory.REFLECTIONS_AND_ECHO.value, label="顫動回音",
                             value_text=f"{len(pairs)} 對牆", target_text="", detail_text=note, verdict="above")
    if all_assessed:
        return SummaryFigure(key="flutter", category=QualityCategory.REFLECTIONS_AND_ECHO.value, label="顫動回音",
                             value_text="沒有", target_text="", detail_text="", verdict="within")
    if has_assessed:
        note = f"還有 {len(unassessed)} 個頻帶量不到" if unassessed else "還有頻帶沒判"
        return SummaryFigure(key="flutter", category=QualityCategory.REFLECTIONS_AND_ECHO.value, label="顫動回音",
                             value_text="部分未判", target_text="", detail_text=note, verdict="none")
    return SummaryFigure(key="flutter", category=QualityCategory.REFLECTIONS_AND_ECHO.value, label="顫動回音",
                         value_text="量不到", target_text="", detail_text="", verdict="none")


def _worst(alerts: tuple[PeakDipReviewAlert, ...], kind: str) -> PeakDipReviewAlert | None:
    over = [alert for alert in alerts if alert.kind == kind and abs(alert.depth_db) > alert.limit_db]
    return max(over, key=lambda alert: abs(alert.depth_db) - alert.limit_db, default=None)


def _issues(result: SchemeResult, registry: QualityTargets, reverberation: SummaryFigure, flutter: SummaryFigure) -> str:
    ranking = compare_results((result,), quality_targets=registry, run_date=result.run_date)
    primary = result.scheme.receiver_set.primary.receiver_id
    alerts = tuple(alert for evaluation in result.candidate.evaluations
                   if evaluation.category is QualityCategory.TIMBRE_BALANCE
                   for alert in timbre_review_alerts(evaluation, registry.purpose(result.scheme.purpose))
                   if isinstance(alert, PeakDipReviewAlert) and alert.receiver_id == primary)
    issues = [{"below": "殘響太短", "above": "殘響太長", "mixed": reverberation.bands_text}[reverberation.verdict]] \
        if reverberation.verdict in ("below", "above", "mixed") else []
    # 淘汰優先於未評估：同時踩底線淘汰又缺必要頻帶／類別時，missing 留在 eliminated 上（#1843 第 4 條）。
    if ranking.not_evaluated or any(row.missing for row in ranking.eliminated):
        issues.append("有項目還沒評估")
    for row in ranking.eliminated:
        for reason in row.reasons:
            label = LABELS.get(reason.value, reason.value)
            if label not in issues:
                issues.append(label)
    for kind, word in (("dip", "凹"), ("peak", "凸")):
        alert = _worst(alerts, kind)
        if alert is not None:
            issues.append(f"{alert.center_frequency_hz:.0f} Hz 一帶{word} {abs(alert.depth_db):.0f} dB")
    # 顫動卡判了有，第一句也要講（4a-03）；部分頻帶未判也不准講「沒有超過警戒線的地方」（#1843 第 5 條）。
    if flutter.verdict == "above":
        issues.append(f"{flutter.value_text}有顫動回音")
    elif flutter.value_text == "部分未判":
        issues.append(f"顫動回音{flutter.value_text}（{flutter.detail_text}）")
    return "，".join(issues) or NOTHING_OVER


def build_summary(result: SchemeResult, view: ResultView, registry: QualityTargets) -> ResultSummary:
    """只接受先經讀回驗證的結果（同結果頁）。"""
    reverberation, flutter = _reverberation(view, result, registry), _flutter(result, view)
    return ResultSummary(issues_text=_issues(result, registry, reverberation, flutter),
                         figures=(reverberation, _low_frequency_figure(result, "low_frequency"),
                                  _low_frequency_figure(result, "seats"), _reflection(result), flutter))
