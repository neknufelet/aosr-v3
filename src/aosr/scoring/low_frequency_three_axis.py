"""三項低頻尺（票 #1977，老闆 2026-12-16 第 2 波第 1、4 題）：超低頻、中低頻、座位穩定度三軸，越小越好。

每條主位曲線（dB 對 log2 f）量：
- 寬凹洞：先截尾平滑（分數八度窗內的 dB 由小到大排好，每端截掉登記的權重，剩下的平均），再看平滑線低於
  「平滑線自己那條直線」多少，取均方根。窄到佔不滿截尾份量的針洞進不了平滑線。
- 窄峰：沒平滑的原始線高於「原始線自己那條直線」多少，取均方根。
- 低頻多寡：低頻那一段的平均 dB 減對照那一段；兩支先平均，缺的才計（不足量），多的不倒扣。
- 座位差：六個周圍點各自減主位、逐頻均方根，再六點等權平均。
左右兩支各量一次取平均；左右差是兩支主位的原始 dB 線各自先做同一個截尾平滑、再逐頻相減的均方根，不扣平均、沒有容許值
（#2161，Florian 2026-12-25；之前沒平滑直接相減，同一條曲線的窄洞差一個頻點就被當成左右不同）。頻率權重一律是範圍內每八度等權、格子切到範圍
上下界，直線在登記的擬合範圍裡照同一套權重做最小平方（沿用 :mod:`aosr.scoring.timbre` 的純函式）。

平滑的點權重在整條宣告的有限元素軸上算、窗讀得到擬合範圍外面一點點的點（下界 30 Hz 的窗讀到 28.3 Hz），所以缺點也照
「平滑讀得到的範圍」查；軸到頂（300 Hz）以後沒有資料，窗就只平均到那裡，不外插。誰都讀不到的點不管。

量測與合分分兩步：評估只存量到的東西與怎麼量的，權重改了拿存下的評估重算分數就好。第二階段低頻頻響類用它（:mod:`aosr.scoring.low_frequency_response`，#1986）。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.scoring import timbre
from aosr.scoring.contract_base import FrequencyRange
from aosr.scoring.cost_shapes import shape_cost
from aosr.scoring.low_frequency_three_axis_contract import (
    AXIS_COMPONENTS,
    COHERENT_SUM_ID,
    LR_DIFFERENCE,
    SCORE_VERSIONS,
    THREE_AXIS_EVALUATOR_VERSION,
    AxisName,
    Basis,
    ComponentName,
    CurveExtreme,
    PressureSeatCurve,
    ThreeAxisComponent,
    ThreeAxisCurveMeasures,
    ThreeAxisEvaluation,
    ThreeAxisMeasureSettings,
    ThreeAxisPayload,
    ThreeAxisPressureInput,
    ThreeAxisReasonCode,
    ThreeAxisScore,
    ThreeAxisSeatDifference,
    ThreeAxisUnavailable,
)
from aosr.scoring.low_frequency_three_axis_settings import ThreeAxisSettings
from aosr.scoring.stage_one_low_frequency_contract import (
    IDEAL_SOURCE_ASSUMPTION,
    IDEAL_SOURCE_ASSUMPTION_TEXT,
    StageOneLowFrequencyInput,
    StageOneSeatCurve,
    StageOneSpeakerCurves,
)

FloatArray = NDArray[np.float64]
# 不平滑時的判洞尺寬度：0 讓 ``timbre._has_gap`` 走「相鄰距離對鄰近間距」那一支（同第一階段低音量測）。
_RAW_CURVE_WIDTH_OCTAVE = 0.0


def trimmed_smooth_db(
    octaves: FloatArray, point_weights: FloatArray, level_db: FloatArray, *, width_octave: float, trim_per_end: float
) -> FloatArray:
    """每一點取 ±半窗裡的 dB 值由小到大排好，只平均累積權重落在中間那一段的；跨界的點照留在段內的比例算。

    ``point_weights`` 是每點代表的八度寬（呼叫端照整條軸算好）。``trim_per_end`` 是 0 就是普通的 dB 平均。
    """
    half = timbre._smoothing_half_width_octave(width_octave)
    out = np.empty_like(level_db)
    for index, centre in enumerate(octaves):
        inside = np.flatnonzero(np.abs(octaves - centre) <= half)
        order = inside[np.argsort(level_db[inside], kind="stable")]
        share = point_weights[order] / np.sum(point_weights[inside])
        done = np.cumsum(share)
        kept = np.maximum(np.minimum(done, 1 - trim_per_end) - np.maximum(done - share, trim_per_end), 0.0)
        out[index] = np.sum(level_db[order] * kept) / np.sum(kept)
    return out


@dataclass(frozen=True)
class _Ruler:
    """一條宣告軸上的尺：平滑讀得到的那一段頻率、每點的平滑權重，與各範圍的遮罩與權重。"""

    frequencies: FloatArray
    octaves: FloatArray
    point_weights: FloatArray
    measure: ThreeAxisMeasureSettings

    @classmethod
    def on(cls, axis: LowFrequencyAxis, measure: ThreeAxisMeasureSettings) -> _Ruler:
        whole = np.asarray(low_frequency_axis_frequencies(axis)[0], dtype=np.float64)
        lower, upper = _read_range(measure)
        read = (whole >= lower) & (whole <= upper)
        octaves = np.log2(whole)
        return cls(whole[read], octaves[read], timbre._octave_weights(octaves)[read], measure)

    def inside(self, bounds: FrequencyRange) -> NDArray[np.bool_]:
        return np.asarray((self.frequencies >= bounds[0]) & (self.frequencies <= bounds[1]))

    def mean(self, values: FloatArray, bounds: FrequencyRange) -> float:
        mask = self.inside(bounds)
        weights = timbre._weights_in_range(self.octaves, mask, bounds)
        return float(np.sum(weights * values[mask]) / np.sum(weights))

    def rms(self, values: FloatArray, bounds: FrequencyRange) -> float:
        return math.sqrt(self.mean(values * values, bounds))

    def off_own_line(self, level_db: FloatArray) -> FloatArray:
        bounds = self.measure.line_fit_range_hz
        mask = self.inside(bounds)
        weights = timbre._weights_in_range(self.octaves, mask, bounds)
        slope, intercept = timbre._fit_line(self.octaves[mask], level_db[mask], weights)
        return np.asarray(level_db - (slope * self.octaves + intercept), dtype=np.float64)

    def smooth(self, level_db: FloatArray) -> FloatArray:
        return trimmed_smooth_db(self.octaves, self.point_weights, level_db,
                                 width_octave=self.measure.smoothing_width_octave, trim_per_end=self.measure.trim_per_end)

    def axis_problem(self) -> ThreeAxisReasonCode | None:
        """宣告軸本身夠不夠量：直線至少兩點、每一段至少一點（算術下限），上下界當虛擬點看有沒有洞。"""
        if int(np.sum(self.inside(self.measure.line_fit_range_hz))) < 2 or not all(
                bool(np.any(self.inside(bounds))) for bounds in self.measure.ranges):
            return ThreeAxisReasonCode.INSUFFICIENT_POINTS
        span = _span(self.measure)
        with_bounds = np.asarray((span[0], *self.frequencies[self.inside(span)], span[1]), dtype=np.float64)
        return ThreeAxisReasonCode.SCORING_RANGE_GAP if timbre._has_gap(with_bounds, _RAW_CURVE_WIDTH_OCTAVE) else None


def _span(measure: ThreeAxisMeasureSettings) -> FrequencyRange:
    """各段合起來最外面的上下界。"""
    return min(lower for lower, _ in measure.ranges), max(upper for _, upper in measure.ranges)


def _read_range(measure: ThreeAxisMeasureSettings) -> FrequencyRange:
    """平滑真的讀得到的範圍：最外面的上下界再往外半窗。"""
    return timbre._smoothing_dependency_range(_span(measure), measure.smoothing_width_octave)


def _levels(
    speaker: StageOneSpeakerCurves, ruler: _Ruler
) -> tuple[FloatArray, ...] | ThreeAxisReasonCode:
    """主位加六個周圍點的 dB（照宣告軸的順序）；任一條有問題就回原因。順序同第一階段低音量測：
    多出宣告軸沒有的頻率、宣告點缺值、能量取不了 dB、宣告軸本身不夠。"""
    bounds = _read_range(ruler.measure)
    declared = [float(value) for value in ruler.frequencies]
    rows = [{frequency: energy for frequency, energy in zip(seat.frequencies_hz, seat.fem_energy, strict=True)
             if bounds[0] <= frequency <= bounds[1]} for seat in (speaker.primary, *speaker.surrounding)]
    if any(set(row) - set(declared) for row in rows):
        return ThreeAxisReasonCode.FREQUENCY_AXIS_MISMATCH
    found = [[row.get(frequency) for frequency in declared] for row in rows]
    values = [[value for value in row if value is not None] for row in found]
    if any(len(row) != len(declared) for row in values):
        return ThreeAxisReasonCode.MISSING_DECLARED_POINT
    if not all(math.isfinite(value) and value > 0.0 for row in values for value in row):
        return ThreeAxisReasonCode.NON_POSITIVE_ENERGY
    problem = ruler.axis_problem()
    return problem if problem is not None else tuple(10.0 * np.log10(np.asarray(row, dtype=np.float64)) for row in values)


@dataclass(frozen=True)
class _Measured:
    """一條主位曲線量完的東西，與找最差點要用的逐頻線。"""

    measures: ThreeAxisCurveMeasures
    primary_db: FloatArray
    dip_db: FloatArray
    peak_db: FloatArray


def _measure_curve(speaker: StageOneSpeakerCurves, levels: tuple[FloatArray, ...], ruler: _Ruler) -> _Measured:
    measure, primary = ruler.measure, levels[0]
    # 各項只看形狀，先扣一個共同常數：整條一樣大聲時每一步都是真的 0，不留捨入渣。
    shape = primary - primary[0]
    dip = np.maximum(-ruler.off_own_line(ruler.smooth(shape)), 0.0)
    peak = np.maximum(ruler.off_own_line(shape), 0.0)
    seats = tuple(
        ThreeAxisSeatDifference(
            speaker_id=speaker.speaker_id, receiver_id=seat.receiver_id,
            direction_relative_to_primary=seat.direction_relative_to_primary or "",
            difference_rms_db=ruler.rms(level - primary, measure.seat_range_hz),
        )
        for seat, level in zip(speaker.surrounding, levels[1:], strict=True)
    )
    return _Measured(ThreeAxisCurveMeasures(
        speaker_id=speaker.speaker_id, primary_report_id=speaker.primary.report_id,
        wide_dip_rms_low_db=ruler.rms(dip, measure.low_band_hz), wide_dip_rms_mid_db=ruler.rms(dip, measure.mid_band_hz),
        raw_peak_rms_low_db=ruler.rms(peak, measure.low_band_hz), raw_peak_rms_mid_db=ruler.rms(peak, measure.mid_band_hz),
        bass_balance_db=ruler.mean(shape, measure.bass_range_hz) - ruler.mean(shape, measure.bass_reference_range_hz),
        seat_rms_db=_mean([item.difference_rms_db for item in seats]), seats=seats,
    ), primary, dip, peak)


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _worst(found: Sequence[_Measured], line: Callable[[_Measured], FloatArray], ruler: _Ruler, bounds: FrequencyRange) -> CurveExtreme:
    """那一段裡跨喇叭最大的一點；同值取前面那支、低的頻率。"""
    frequencies = ruler.frequencies[ruler.inside(bounds)]
    points = []
    for item in found:
        values = line(item)[ruler.inside(bounds)]
        at = int(np.argmax(values))
        points.append(CurveExtreme(speaker_id=item.measures.speaker_id, frequency_hz=float(frequencies[at]), value_db=float(values[at])))
    return max(points, key=lambda point: point.value_db)


def _payload(found: Sequence[_Measured], ruler: _Ruler, basis: Basis) -> ThreeAxisPayload:
    measure = ruler.measure

    def dip(item: _Measured) -> FloatArray:
        return item.dip_db

    def peak(item: _Measured) -> FloatArray:
        return item.peak_db

    return ThreeAxisPayload(
        curves=tuple(item.measures for item in found),
        # 平滑吃原始 dB，不吃扣過各自第一點的形狀線：那樣會多出兩支之間的常數差。
        lr_diff_rms_mid_db=(ruler.rms(ruler.smooth(found[0].primary_db) - ruler.smooth(found[1].primary_db), measure.mid_band_hz)
                            if basis == "speaker_pair" else None),
        worst_wide_dip_low=_worst(found, dip, ruler, measure.low_band_hz), worst_wide_dip_mid=_worst(found, dip, ruler, measure.mid_band_hz),
        worst_raw_peak_low=_worst(found, peak, ruler, measure.low_band_hz), worst_raw_peak_mid=_worst(found, peak, ruler, measure.mid_band_hz),
        worst_seat=max((seat for item in found for seat in item.measures.seats), key=lambda seat: seat.difference_rms_db),
    )


def _evaluation(
    candidate_id: str, axis: LowFrequencyAxis, speakers: Sequence[StageOneSpeakerCurves], measure: ThreeAxisMeasureSettings, basis: Basis,
    problems: Sequence[ThreeAxisUnavailable] = (),
) -> ThreeAxisEvaluation:
    ruler = _Ruler.on(axis, measure)
    unavailable, found = list(problems), []
    for speaker in speakers if not problems else ():
        levels = _levels(speaker, ruler)
        if isinstance(levels, ThreeAxisReasonCode):
            unavailable.append(ThreeAxisUnavailable(speaker_id=speaker.speaker_id, reason_code=levels))
        else:
            found.append(_measure_curve(speaker, levels, ruler))
    return ThreeAxisEvaluation(
        evaluator_version=THREE_AXIS_EVALUATOR_VERSION, candidate_id=candidate_id, basis=basis, low_frequency_axis=axis,
        measure=measure, state="unavailable" if unavailable else "measured",
        payload=None if unavailable else _payload(found, ruler, basis), unavailable=tuple(unavailable),
        assumption=IDEAL_SOURCE_ASSUMPTION, assumption_text=IDEAL_SOURCE_ASSUMPTION_TEXT,
    )


def _pair_problem(count: int) -> tuple[ThreeAxisUnavailable, ...]:
    """左右差要剛好兩支；相干疊加也只定義在左右一對上。"""
    if count == 2:
        return ()
    return (ThreeAxisUnavailable(speaker_id=None, reason_code=ThreeAxisReasonCode.SPEAKER_PAIR_REQUIRED),)


def evaluate_three_axis(data: StageOneLowFrequencyInput, measure: ThreeAxisMeasureSettings) -> ThreeAxisEvaluation:
    """左右兩支各自量、再量左右差；任一支不可估整個候選不可估，不拿另一支湊。"""
    return _evaluation(data.candidate_id, data.low_frequency_axis, data.speakers, measure, "speaker_pair",
                       _pair_problem(len(data.speakers)))


def _summed_seat(seats: Sequence[PressureSeatCurve]) -> StageOneSeatCurve:
    """同一個座位兩支的複數聲壓相加再取 |p|²；有一支缺那個頻點就是缺，不拿另一支頂。"""
    rows = [dict(zip(seat.frequencies_hz, seat.pressure, strict=True)) for seat in seats]
    frequencies = sorted(set().union(*rows))
    pressures: list[complex | None] = []
    for frequency in frequencies:
        values = [value for value in (row.get(frequency) for row in rows) if value is not None]
        pressures.append(sum(values) if len(values) == len(rows) else None)
    return PressureSeatCurve(
        receiver_id=seats[0].receiver_id, direction_relative_to_primary=seats[0].direction_relative_to_primary,
        report_id="+".join(seat.report_id for seat in seats), frequencies_hz=tuple(frequencies), pressure=tuple(pressures),
    ).energy()


def evaluate_coherent_sum(data: ThreeAxisPressureInput, measure: ThreeAxisMeasureSettings) -> ThreeAxisEvaluation:
    """同一個訊號同時從兩支放出來：聲壓直接相加後的那一條照同一把尺量，沒有左右差這一項。"""
    problems = _pair_problem(len(data.speakers))
    if problems:
        return _evaluation(data.candidate_id, data.low_frequency_axis, (), measure, "coherent_sum", problems)
    by_seat = [{seat.receiver_id: seat for seat in (speaker.primary, *speaker.surrounding)} for speaker in data.speakers]
    first = data.speakers[0]
    summed = StageOneSpeakerCurves(
        speaker_id=COHERENT_SUM_ID, primary=_summed_seat([seats[first.primary.receiver_id] for seats in by_seat]),
        surrounding=tuple(_summed_seat([seats[seat.receiver_id] for seats in by_seat]) for seat in first.surrounding),
    )
    return _evaluation(data.candidate_id, data.low_frequency_axis, (summed,), measure, "coherent_sum")


def _component_values(payload: ThreeAxisPayload) -> dict[ComponentName, float]:
    """跨喇叭等權平均的細項。缺低頻先平均再截零：一支缺、一支多會先抵掉。"""
    curves = payload.curves
    values: dict[ComponentName, float] = {
        "wide_dip_rms_low_db": _mean([curve.wide_dip_rms_low_db for curve in curves]),
        "raw_peak_rms_low_db": _mean([curve.raw_peak_rms_low_db for curve in curves]),
        "bass_deficit_db": max(0.0, -_mean([curve.bass_balance_db for curve in curves])),
        "wide_dip_rms_mid_db": _mean([curve.wide_dip_rms_mid_db for curve in curves]),
        "raw_peak_rms_mid_db": _mean([curve.raw_peak_rms_mid_db for curve in curves]),
        "seat_rms_db": _mean([curve.seat_rms_db for curve in curves]),
    }
    if payload.lr_diff_rms_mid_db is not None:
        values[LR_DIFFERENCE] = payload.lr_diff_rms_mid_db
    return values


def score_three_axis(evaluation: ThreeAxisEvaluation, settings: ThreeAxisSettings) -> ThreeAxisScore:
    """照登記簿的權重把細項合成三軸，再照登記的三軸權重相加；評估要是現在這一版量的，量法設定必須等於登記簿那一份。"""
    # 舊版的頻段、平滑、截尾跟現在一字不差，只比設定會放過：左右差的算法不同，要先認版本。
    if evaluation.evaluator_version != THREE_AXIS_EVALUATOR_VERSION:
        raise ValueError(f"這份三項低頻尺是舊版量的（{evaluation.evaluator_version}，左右差沒有先平滑），要用現在的量法重新量過才能合分")
    return recompute_stored_score(evaluation, settings)


def recompute_stored_score(evaluation: ThreeAxisEvaluation, settings: ThreeAxisSettings) -> ThreeAxisScore:
    """讀回存檔時核分數用：照那份評估自己的版本重算，舊版也收。合分的算式兩版相同，差別只在左右差怎麼量。

    要新算分數一律走 :func:`score_three_axis`；這一支不擋舊版，拿它的結果去排名就會混進兩把尺。"""
    if evaluation.measure != settings.measure:
        raise ValueError("評估用的量法設定（頻段、平滑、截尾）跟登記簿不同，要重量指標，不能直接重算分數")
    common = {
        "score_version": SCORE_VERSIONS[evaluation.evaluator_version], "candidate_id": evaluation.candidate_id, "basis": evaluation.basis,
        "reason_codes": evaluation.reason_codes, "settings_status": settings.status, "settings_fingerprint": settings.fingerprint,
        "assumption": evaluation.assumption, "assumption_text": evaluation.assumption_text,
        "axis_weights": settings.axis_weights,
    }
    if evaluation.payload is None:
        return ThreeAxisScore.model_validate({**common, "state": "unavailable", "components": (), "axis_low": None,
                                              "axis_mid": None, "axis_seat": None, "sum3": None})
    values = _component_values(evaluation.payload)
    components = tuple(
        ThreeAxisComponent(name=name, axis=axis, value_db=values[name], worse_reference_db=settings.target(name).worse_reference,
                           weight=settings.weight(name),
                           weighted_cost=settings.weight(name) * shape_cost(settings.target(name), (values[name],)))
        for axis, names in AXIS_COMPONENTS.items() for name in names if name in values
    )
    totals: dict[AxisName, float] = {
        axis: math.fsum(item.weighted_cost for item in components if item.axis == axis) for axis in AXIS_COMPONENTS}
    return ThreeAxisScore.model_validate({
        **common, "state": "scored", "components": components, **totals,
        "sum3": math.fsum(settings.axis_weight(axis) * total for axis, total in totals.items()),
    })
