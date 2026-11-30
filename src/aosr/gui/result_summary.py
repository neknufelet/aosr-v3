"""結果頁第一層（#1342 04 結果）：一句結論的後半、三個數字對目標、幾處不確定。

只讀結果裡已經算好的評估與結果頁那一份（:class:`~aosr.gui.result_view.ResultView`），不另立量法也不另訂線：
- 殘響：500 與 1000 Hz 兩帶 T20 的平均，目標與「太短／太長」照那兩帶的逐帶判定（跟殘響表同一份）。
- 主位低頻起伏：低頻頻響評估的「主位起伏」原值（逐聲道平均），計分範圍照評估。沒有登記目標線，所以不判好壞。
- 最強早期反射：主位、時間窗內、兩支喇叭裡最大的那一條（相對直達），寫打到哪一面、晚多少。
結論只講超過的事：殘響不在目標內、主位有超過警戒線的峰或谷（照峰谷警戒，同警戒明細那一份）。
幾處不確定照結果頁那一份 ``caveats``（第二層的字源），這裡不另算。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from aosr.config.quality_targets import QualityTargets
from aosr.gui.result_view import ResultView
from aosr.gui.wall_words import wall_words
from aosr.reporting.compare import compare_results
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory, ReverberationPayload
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.reflections_contract import ReflectionPath, ReflectionsAndEchoPayload
from aosr.scoring.review_alert import PeakDipReviewAlert
from aosr.scoring.reverberation_cost import target_intervals

MID_BANDS_HZ = (500.0, 1000.0)
Verdict = Literal["within", "below", "above", "none"]
NOTHING_OVER = "沒有超過警戒線的地方"


class SummaryFigure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    key: Literal["reverberation", "low_frequency", "reflection"]
    label: str
    value_text: str
    target_text: str
    detail_text: str
    verdict: Verdict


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
    payload = _payload(result, QualityCategory.REVERBERATION)
    values = ({band.center_frequency_hz: band.t20.value for band in payload.bands}
              if isinstance(payload, ReverberationPayload) else {})
    bands = [band for band in view.reverberation.bands if band.center_frequency_hz in MID_BANDS_HZ]
    measured = [value for band in bands if (value := values.get(band.center_frequency_hz)) is not None]
    verdicts = {band.verdict for band in bands}
    verdict: Verdict = ("below" if "below_range" in verdicts else "above" if "above_range" in verdicts
                        else "within" if verdicts == {"within_range"} else "none")
    targets = target_intervals(registry.purpose(result.scheme.purpose))
    spans = {targets[band] for band in MID_BANDS_HZ if band in targets}
    target = f"目標 {min(spans)[0]:g}–{min(spans)[1]:g} 秒" if len(spans) == 1 else ""
    return SummaryFigure(key="reverberation", label="殘響",
                         value_text=_seconds(sum(measured) / len(measured)) if measured else "量不到",
                         target_text=target, detail_text="500–1000 Hz", verdict=verdict)


def _low_frequency(result: SchemeResult) -> SummaryFigure:
    evaluation = next((item for item in result.candidate.evaluations
                       if item.category is QualityCategory.LOW_FREQUENCY_RESPONSE), None)
    ripple = None if evaluation is None else next(
        (item.value for item in evaluation.raw_quantities if item.name == "own_line_ripple_rms_db"), None)
    payload = None if evaluation is None else evaluation.payload
    detail = (f"{payload.scored_range_hz[0]:g}–{payload.scored_range_hz[1]:g} Hz"
              if isinstance(payload, LowFrequencyResponsePayload) else "")
    return SummaryFigure(key="low_frequency", label="主位低頻起伏",
                         value_text="量不到" if ripple is None else f"{ripple:.1f} dB",
                         target_text="", detail_text=detail, verdict="none")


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
        return SummaryFigure(key="reflection", label="最強早期反射", value_text="量不到", target_text="",
                             detail_text="", verdict="none")
    names = wall_words(result.scheme)
    where = "＋".join(names.get(wall, "家具") for wall in path.wall_sequence)
    return SummaryFigure(key="reflection", label="最強早期反射", value_text=f"{path.broadband_level_db:.1f} dB",
                         target_text="", detail_text=f"{where} · 晚 {path.relative_direct_delay_s * 1000:.1f} 毫秒",
                         verdict="none")


def _worst(alerts: tuple[PeakDipReviewAlert, ...], kind: str) -> PeakDipReviewAlert | None:
    over = [alert for alert in alerts if alert.kind == kind and abs(alert.depth_db) > alert.limit_db]
    return max(over, key=lambda alert: abs(alert.depth_db) - alert.limit_db, default=None)


def _issues(result: SchemeResult, registry: QualityTargets, reverberation: SummaryFigure) -> str:
    ranking = compare_results((result,), quality_targets=registry, run_date=result.run_date)
    rows = tuple(ranking.rankable) + tuple(ranking.eliminated)
    primary = result.scheme.receiver_set.primary.receiver_id
    alerts = tuple(alert for row in rows if row.candidate_id == result.scheme.scheme_id
                   for alert in row.review_alerts
                   if isinstance(alert, PeakDipReviewAlert) and alert.receiver_id == primary)
    issues = [{"below": "殘響太短", "above": "殘響太長"}[reverberation.verdict]] if reverberation.verdict in (
        "below", "above") else []
    for kind, word in (("dip", "凹"), ("peak", "凸")):
        alert = _worst(alerts, kind)
        if alert is not None:
            issues.append(f"{alert.center_frequency_hz:.0f} Hz 一帶{word} {abs(alert.depth_db):.0f} dB")
    return "，".join(issues) or NOTHING_OVER


def build_summary(result: SchemeResult, view: ResultView, registry: QualityTargets) -> ResultSummary:
    """只接受先經讀回驗證的結果（同結果頁）。"""
    reverberation = _reverberation(view, result, registry)
    return ResultSummary(issues_text=_issues(result, registry, reverberation),
                         figures=(reverberation, _low_frequency(result), _reflection(result)))
