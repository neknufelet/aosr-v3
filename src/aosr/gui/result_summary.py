"""結果頁第一層（#1342 04 結果，設計稿 IA04）：一句結論的後半、五個數字、幾處不確定。

只讀結果裡已經算好的評估與結果頁那一份（:class:`~aosr.gui.result_view.ResultView`），不另立量法也不另訂線：
- 殘響：500 與 1000 Hz 兩帶 T20 的平均，目標與「太短／太長」照那兩帶的逐帶判定（跟殘響表同一份）。
- 低頻扣分：三項低頻尺照登記簿合出來的那一個數，跟分項表低頻頻響那一列同一個（#2163）。
- 座位間差異：低頻頻響評估周圍點對主位的差（逐聲道平均）。沒有目標線，不判好壞。
- 最強早期反射：主位、時間窗內、兩支喇叭裡最大的那一條（相對直達），寫打到哪一面、晚多少。
- 顫動回音：結果頁那一份的牆間顫動警戒（一對牆一筆），有幾對、哪幾對。
低頻分頁另有 ``low_frequency``：左右差、主位低頻起伏（逐聲道平均，只給人看、不計分）、計分用的那幾條曲線，與要指出來的位置（:mod:`~aosr.gui.low_frequency_places`）。
每一格帶它屬於哪一類（``category``，品質類別代號），頁面拿來對「幾處不確定」那幾條標的類別。
結論先講被淘汰，再標出尚未評估的項目，並列殘響不在目標內、主位超過警戒線的峰或谷（照峰谷警戒，同警戒明細那一份）、
顫動回音；都沒有才講顫動還有幾個頻帶沒判，連這個也沒有才說沒有超過警戒線（#1843）。
幾處不確定照結果頁那一份 ``caveats``（第二層的字源），這裡不另算。
"""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityTargets, load_quality_targets
from aosr.config.three_lane_crossover import CROSSOVER_LOWER_FLOOR_HZ
from aosr.gui.labels import LABELS
from aosr.gui.low_frequency_places import LowFrequencyPlace, ScoredCurve, low_frequency_places, scored_range_text
from aosr.gui.result_flutter import flutter_gap, flutter_gap_text
from aosr.gui.result_view import ResultView, ReverberationBandView
from aosr.gui.wall_words import reflection_words, wall_words
from aosr.reporting.compare import compare_results
from aosr.reporting.display import level_db
from aosr.reporting.result import SchemeResult
from aosr.scoring.category_registry import EliminationReason
from aosr.scoring.contract import QualityCategory, ReverberationPayload
from aosr.scoring.ranking_models import RankingResult
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.low_frequency_three_axis import score_three_axis
from aosr.scoring.low_frequency_three_axis_contract import ComponentName, ThreeAxisScore
from aosr.scoring.low_frequency_three_axis_settings import three_axis_settings
from aosr.scoring.reflections_contract import ReflectionPath, ReflectionsAndEchoPayload
from aosr.scoring.timbre_cost import timbre_review_alerts
from aosr.scoring.review_alert import PeakDipReviewAlert
from aosr.scoring.reverberation_cost import target_intervals

MID_BANDS_HZ = (500.0, 1000.0)
Verdict = Literal["within", "below", "above", "mixed", "none"]
NOTHING_OVER = "沒有超過警戒線的地方"
_FLOAT_TAIL = 1e-9  # 同一條曲線整條平移後各項會差 1e-15 左右，那是浮點尾數，不是變差
# 總能量那條線從這裡起加進幾何聲學（切換頻率的下限）；低於它跟計分曲線是同一條。
FULL_RANGE_NOTE = f"{CROSSOVER_LOWER_FLOOR_HZ:g} Hz 以上含幾何聲學"


class SummaryFigure(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    key: Literal["reverberation", "low_frequency", "seats", "reflection", "flutter",
                 "left_right", "low_ripple", "low_worst"]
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


class LowFrequencyDetail(BaseModel):
    """低頻分頁自己的兩個數、計分用的那幾條曲線與要指出來的位置（#2163）；原牆那一份也帶，頁面才寫得出「原牆 → 貼後」。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    figures: tuple[SummaryFigure, ...]
    curves: tuple[ScoredCurve, ...]
    places: tuple[LowFrequencyPlace, ...]  # 圖上方那兩格與圖上的淡底：哪裡不好、左右差在哪一段
    scored_range_text: str  # 扣分看的頻率範圍；沒有低頻評估是空的


class ResultSummary(BaseModel):
    """``issues_text`` 接在施工清單那一句（「貼 37.5 m² 以後」）後面；不是分區的結果就自己一句。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    issues_text: str
    figures: tuple[SummaryFigure, ...]
    low_frequency: LowFrequencyDetail
    full_range_note: str = FULL_RANGE_NOTE
    # 有原牆可比時第一句改講改善多少，頁面另外要拿這兩段（#1843）：淘汰放最前面，還沒評估與顫動整個量不到接在後面。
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


def low_frequency_score(result: SchemeResult, registry: QualityTargets) -> ThreeAxisScore | None:
    """照登記簿把存下的量測合一次分，跟分項表同一支算式；舊低頻尺的檔、量法跟登記簿不同的檔合不了，是 None。"""
    payload = _payload(result, QualityCategory.LOW_FREQUENCY_RESPONSE)
    if not isinstance(payload, LowFrequencyResponsePayload):
        return None
    try:
        return score_three_axis(payload.evaluation, three_axis_settings(registry, result.scheme.purpose))
    except (KeyError, ValueError):
        return None


def _low_figure(key: Literal["low_frequency", "seats", "left_right", "low_ripple", "low_worst"], label: str, value: str,
                detail: str = "", channels: dict[str, str] | None = None) -> SummaryFigure:
    return SummaryFigure(key=key, category=QualityCategory.LOW_FREQUENCY_RESPONSE.value, label=label, value_text=value,
                         target_text="", detail_text=detail, verdict="none", channels=channels or {})


def _mean_db(own: dict[str, float]) -> str:
    return f"{math.fsum(own.values()) / len(own):.1f} dB" if own else "量不到"


def _low_frequency_figure(result: SchemeResult, key: Literal["low_frequency", "seats"],
                          registry: QualityTargets | None = None) -> SummaryFigure:
    if key == "low_frequency":
        score = low_frequency_score(result, registry or load_quality_targets(config_path("quality_targets.toml")))
        cost = score.sum3 if score is not None else None
        return _low_figure(key, "低頻扣分", "量不到" if cost is None else f"{cost:.1f}")
    payload = _payload(result, QualityCategory.LOW_FREQUENCY_RESPONSE)
    own = payload.seat_differences_db if isinstance(payload, LowFrequencyResponsePayload) else {}
    around = sum(1 for point in result.scheme.receiver_set.points if point.role.value == "surrounding")
    return _low_figure(key, "座位間差異", _mean_db(own), f"主位與周圍 {around} 點", _channel_texts(result, own))


def _scored_low_frequency_curves(result: SchemeResult) -> tuple[ScoredCurve, ...]:
    """每支喇叭到每個位置一條，只轉換存下的逐點值、不重算（#2163）；頻響那一份是總能量，高頻含幾何聲學。"""
    roles = {point.receiver_id: point.role.value for point in result.scheme.receiver_set.points}
    curves = []
    for pair in result.pairs:
        rows = [(point.frequency_hz, level_db(point.fem_energy)) for point in pair.report.points or ()
                if point.fem_energy is not None]
        curves.append(ScoredCurve(role=pair.role, receiver_id=pair.receiver_id, receiver_role=roles[pair.receiver_id],
                                  frequencies_hz=tuple(frequency for frequency, _ in rows),
                                  level_db=tuple(level for _, level in rows)))
    return tuple(curves)


def _low_frequency_detail(result: SchemeResult, registry: QualityTargets) -> LowFrequencyDetail:
    """左右差（計分的那一段）與主位低頻起伏（三項低頻尺不含它，只列出）。"""
    payload = _payload(result, QualityCategory.LOW_FREQUENCY_RESPONSE)
    side, band, own, span, scored = None, "", dict[str, float](), "", ""
    curves, places = _scored_low_frequency_curves(result), tuple[LowFrequencyPlace, ...]()
    if isinstance(payload, LowFrequencyResponsePayload):
        measured, (low, high) = payload.evaluation.payload, payload.evaluation.measure.mid_band_hz
        side, band = measured.lr_diff_rms_mid_db if measured is not None else None, f"{low:g}–{high:g} Hz"
        own, (low, high) = payload.ripples_db, payload.ripple_range_hz
        span = f"{low:g}–{high:g} Hz · 不計分"
        roles = {channel.speaker_id: channel.role for channel in result.scheme.channel_group.channels}
        places = low_frequency_places(payload.evaluation, low_frequency_score(result, registry), curves, roles)
        scored = scored_range_text(payload.evaluation)
    return LowFrequencyDetail(
        figures=(_low_figure("left_right", "左右差", "量不到" if side is None else f"{side:.1f} dB", band),
                 _low_figure("low_ripple", "主位低頻起伏", _mean_db(own), span, _channel_texts(result, own))),
        curves=curves, places=places, scored_range_text=scored)


def low_frequency_worst(baseline: SchemeResult, design: SchemeResult, registry: QualityTargets) -> SummaryFigure | None:
    """貼了以後低頻哪一項多扣最多分（份量乘上那一軸的權重，加起來就是低頻扣分）；沒有哪一項多扣就沒有。"""
    def parts(score: ThreeAxisScore | None) -> dict[ComponentName, float]:
        weights = dict(score.axis_weights) if score is not None else {}
        return {} if score is None else {item.name: weights[item.axis] * item.weighted_cost for item in score.components}

    was, now = low_frequency_score(baseline, registry), low_frequency_score(design, registry)
    before, after = parts(was), parts(now)
    gaps = {name: after[name] - before[name] for name in after if name in before}
    name = max(gaps, key=lambda item: gaps[item], default=None)
    # 低頻扣分整體變多時，改善表與標題都說變差：再小也點名。沒變多才濾掉浮點尾數。
    old, new = (score.sum3 if score is not None else None for score in (was, now))
    worse = old is not None and new is not None and new > old
    if name is None or gaps[name] <= (0.0 if worse else _FLOAT_TAIL):
        return None
    shown = f"{gaps[name]:.1f}"
    return _low_figure("low_worst", "變差最多", LABELS[name], "扣分多不到 0.1" if shown == "0.0" else f"扣分多 {shown}")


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


def _flutter(result: SchemeResult, view: ResultView) -> SummaryFigure:
    names = wall_words(result.scheme)
    pairs = [f"{names.get(first, first)}↔{names.get(second, second)}"
             for first, second in (group.walls for group in view.flutter_groups)]
    judged, missing = flutter_gap(result)
    verdict: Verdict = "none"
    if pairs:
        value, detail, verdict = f"{len(pairs)} 對牆", "、".join(pairs), "above"
        detail += f"（另有 {missing} 個頻帶量不到）" if missing else ""
    elif judged and missing:
        value, detail = "部分未判", f"還有 {missing} 個頻帶量不到"
    # 沒有反射評估（沒有牆對可判）就是量不到，不是「沒有」（逐塊審主線第四步 Astra 高 4a-03）。每一帶都判得了又沒有警報
    # 才是「沒有」：結果頁那一份對還沒評完的方案也算過警報（#1843），所以不看排名狀態（複審 M1 擋的是沒算過就說沒有）。
    elif judged:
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


def eliminated_text(ranking: RankingResult) -> str:
    """這一份被淘汰的那一句；沒被淘汰是空字串。04 第一句與跟原牆比的結論（#2166）同一個字源。"""
    return _eliminated_text(tuple(reason for row in ranking.eliminated for reason in row.reasons))


def _eliminated_text(reasons: tuple[EliminationReason, ...]) -> str:
    """第一句要短：只寫第一個原因，其餘寫「等 N 項」；全部原因在明細的排名那一行。"""
    if not reasons:
        return ""
    more = f"等 {len(reasons)} 項" if len(reasons) > 1 else ""
    return f"被淘汰（{LABELS.get(reasons[0].value, '超過底線')}{more}）"


def build_summary(result: SchemeResult, view: ResultView, registry: QualityTargets) -> ResultSummary:
    """只接受先經讀回驗證的結果（同結果頁）。"""
    reverberation, flutter = _reverberation(view, result, registry), _flutter(result, view)
    ranking = compare_results((result,), quality_targets=registry, run_date=result.run_date)
    # 淘汰優先：同時踩底線又缺必要項目的，缺的那幾項留在淘汰那一列，不在「還沒評估」那一組（#1843）。
    eliminated = eliminated_text(ranking)
    pending = "有項目還沒評估" if ranking.not_evaluated or any(row.missing for row in ranking.eliminated) else ""
    reverberation_text = {"below": "殘響太短", "above": "殘響太長", "mixed": reverberation.bands_text}.get(
        reverberation.verdict, "")
    # 顫動卡判了有，第一句也要講（4a-03：修前只看殘響與主位峰谷，有顫動警報照說「沒有超過警戒線的地方」）。
    echo = f"{flutter.value_text}有顫動回音" if flutter.verdict == "above" else ""
    issues = [eliminated, reverberation_text, pending, *_primary_peaks(result, registry), echo]
    # 還有幾個頻帶量不到只在沒別的話要講時寫，下面那一格本來就會寫（Florian 2026-12-24 第一句先縮短）；整個都量不到照寫。
    gap = flutter_gap_text(result)
    unmeasurable = "" if flutter_gap(result)[0] else gap
    issues.append(unmeasurable if any(issues) else gap)
    return ResultSummary(issues_text="，".join(filter(None, issues)) or NOTHING_OVER,
                         figures=(reverberation, _low_frequency_figure(result, "low_frequency", registry),
                                  _low_frequency_figure(result, "seats"), _reflection(result), flutter),
                         low_frequency=_low_frequency_detail(result, registry),
                         eliminated_text=eliminated, unjudged_text="，".join(filter(None, (pending, unmeasurable))))
