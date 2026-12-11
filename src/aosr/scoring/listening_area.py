"""聆聽區穩定性疊層（票 #349 第一段）：疊單點音色結果，只量、不算代價。"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from typing import Annotated, Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.quality_targets import Unit
from aosr.scoring.contract import (
    CONTRACT_SCHEMA_VERSION,
    CategoryEvaluation,
    DeviationAggregate,
    DeviationEndpoint,
    EvaluationState,
    Feature,
    Flag,
    InputProvenance,
    ListeningAreaFrequencySupport,
    ListeningAreaStabilityPayload,
    PeakDipOccurrence,
    QualityCategory,
    RawQuantity,
    ReasonCode,
    ReceiverPointProvenance,
    ReceiverPointFrequencySupport,
    StabilityComparison,
    TargetDeviationPositionSpread,
    TimbrePayload,
    WorstDeviation,
    in_declared_order,
)
from aosr.scoring.receiver_set import ReceiverPoint, ReceiverRole, ReceiverSet
from aosr.scoring.timbre import _octave_mean_level_db
from aosr.scoring.unit_contract import LISTENING_AREA_TARGET_UNITS
from aosr.scoring.placement import (
    PlacementMismatchError,
    merge_or_empty,
    merge_placements,
)


from aosr.scoring.source_model_identity import (
    distinct_source_model_fingerprints, unique_source_model_fingerprint,
)

LISTENING_AREA_EVALUATOR_VERSION: Final[str] = "aosr.scoring.listening_area.v7"
# 有登記簿目標的原始量：量法名稱對到目標鍵；峰谷一致性的單位是 1，沒有目標鍵。
_LISTENING_AREA_METRIC_KEYS: Final[dict[str, str]] = {
    "tilt": "listening_area_stability.tilt_weighted_mean_deviation",
    "ripple_rms": "listening_area_stability.ripple_rms_weighted_mean_deviation",
    "overall_level": "listening_area_stability.overall_level_weighted_mean_deviation",
}
FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
Distance = Callable[["ReceiverPointResult", "ReceiverPointResult"], float]


class ReceiverPointResult(BaseModel):
    """一個接收點的既有音色評估與同點的原始總能量曲線。

    整體音量由評估器自己從原始曲線每八度等權算（#455），不收呼叫端算好的平均：
    呼叫端每點平均的話，低頻一加密就多拿票，分數會隨取樣密度變。
    """

    model_config = FROZEN

    receiver_id: str = Field(min_length=1)
    receiver_set_fingerprint: str = Field(min_length=1)
    timbre_evaluation: CategoryEvaluation
    frequencies_hz: tuple[float, ...] = Field(min_length=1)
    total_energy: tuple[float, ...]

    @model_validator(mode="after")
    def _curve_is_well_formed(self) -> Self:
        if len(self.frequencies_hz) != len(self.total_energy):
            raise ValueError("total_energy 必須與 frequencies_hz 等長")
        if any(not math.isfinite(value) or value <= 0.0 for value in self.frequencies_hz):
            raise ValueError("frequencies_hz 必須是有限正頻率")
        if any(
            upper <= lower
            for lower, upper in zip(self.frequencies_hz, self.frequencies_hz[1:], strict=False)
        ):
            raise ValueError("frequencies_hz 必須嚴格遞增")
        if any(not math.isfinite(value) or value <= 0.0 for value in self.total_energy):
            raise ValueError("total_energy 必須是有限正值")
        return self


class ListeningAreaSettings(BaseModel):
    """本層會改變量測答案的設定；只是對外比較身分四樣裡的一樣（見 ``_settings_fingerprint``）。

    這一型故意不自帶指紋：只雜湊它自己會漏掉上游量法與接收點佈局（票 #393）。
    """

    model_config = FROZEN

    feature_match_tolerance_hz: Annotated[float, Field(ge=0.0)]
    broadband_range_hz: tuple[float, float]


class PairDeviation(BaseModel):
    """一支喇叭的一種量法，在兩個已量位置間的原始差值。"""

    model_config = FROZEN
    metric: str
    group: str
    receiver_id: str
    reference_id: str
    value: float
    unit: Unit
    weight: float


@dataclass(frozen=True)
class _Sample:
    value: float
    receiver: DeviationEndpoint
    reference: DeviationEndpoint
    weight: float


@dataclass(frozen=True)
class _DiagnosticSpread:
    curve: tuple[TargetDeviationPositionSpread, ...]
    common_frequency_count: int
    discarded_frequency_value_count: int


class _CannotAggregate(Exception):
    def __init__(self, reason: ReasonCode) -> None:
        super().__init__(reason.value)
        self.reason = reason


def _endpoint(point: ReceiverPoint) -> DeviationEndpoint:
    return DeviationEndpoint(
        receiver_id=point.receiver_id,
        direction_relative_to_primary=point.direction_relative_to_primary,
        importance=point.importance,
    )


def _timbre_payload(result: ReceiverPointResult) -> TimbrePayload:
    payload = result.timbre_evaluation.payload
    if not isinstance(payload, TimbrePayload):
        raise _CannotAggregate(ReasonCode.TIMBRE_NOT_MEASURED)
    return payload


def _samples(
    receiver_set: ReceiverSet,
    results: dict[str, ReceiverPointResult],
    distance: Distance,
) -> tuple[tuple[_Sample, ...], tuple[_Sample, ...]]:
    """建立兩組偏差；周圍配對權重取兩端重要性相乘是實作選擇，拍板未規定。"""
    primary = receiver_set.primary
    surrounding = sorted(
        (point for point in receiver_set.points if point.role == ReceiverRole.SURROUNDING),
        key=lambda point: point.receiver_id,
    )
    primary_samples = tuple(
        _Sample(
            value=distance(results[point.receiver_id], results[primary.receiver_id]),
            receiver=_endpoint(point),
            reference=_endpoint(primary),
            weight=point.importance,
        )
        for point in surrounding
    )
    peer_samples = tuple(
        _Sample(
            value=distance(results[right.receiver_id], results[left.receiver_id]),
            receiver=_endpoint(right),
            reference=_endpoint(left),
            weight=left.importance * right.importance,
        )
        for left, right in combinations(surrounding, 2)
    )
    return primary_samples, peer_samples


def _aggregate(samples: Sequence[_Sample]) -> DeviationAggregate:
    if not samples:
        raise _CannotAggregate(ReasonCode.INSUFFICIENT_COVERAGE)
    total_weight = sum(sample.weight for sample in samples)
    if total_weight <= 0.0:
        raise _CannotAggregate(ReasonCode.ZERO_TOTAL_IMPORTANCE)
    worst = max(
        samples,
        key=lambda sample: (
            sample.value,
            sample.receiver.receiver_id,
            sample.reference.receiver_id,
        ),
    )
    return DeviationAggregate(
        weighted_mean_deviation=sum(sample.value * sample.weight for sample in samples)
        / total_weight,
        worst_deviation=WorstDeviation(
            value=worst.value,
            receiver=worst.receiver,
            reference=worst.reference,
        ),
    )


def _comparison(
    receiver_set: ReceiverSet,
    results: dict[str, ReceiverPointResult],
    distance: Distance,
) -> StabilityComparison:
    primary, peers = _samples(receiver_set, results, distance)
    return StabilityComparison(
        primary_to_surrounding=_aggregate(primary),
        surrounding_to_surrounding=_aggregate(peers) if peers else None,
        surrounding_to_surrounding_reason=(
            None if peers else ReasonCode.NO_SURROUNDING_PAIRS
        ),
    )


def _scalar_distance(getter: Callable[[TimbrePayload], float]) -> Distance:
    def distance(left: ReceiverPointResult, right: ReceiverPointResult) -> float:
        return abs(getter(_timbre_payload(left)) - getter(_timbre_payload(right)))

    return distance


def _broadband_level_db(result: ReceiverPointResult, bounds_hz: tuple[float, float]) -> float:
    """範圍內每八度等權的平均總能量（dB）；跟聲道匹配的寬頻音量同一支（#450）。"""
    return _octave_mean_level_db(
        np.asarray(result.frequencies_hz), np.asarray(result.total_energy), bounds_hz
    )


def _level_distance(bounds_hz: tuple[float, float]) -> Distance:
    def distance(left: ReceiverPointResult, right: ReceiverPointResult) -> float:
        return abs(_broadband_level_db(left, bounds_hz) - _broadband_level_db(right, bounds_hz))

    return distance


def _display_distances(bounds_hz: tuple[float, float]) -> tuple[tuple[str, Unit, Distance], ...]:
    """畫面與評估器共用的三種位置差量法。"""
    return (
        (
            "tilt",
            LISTENING_AREA_TARGET_UNITS[_LISTENING_AREA_METRIC_KEYS["tilt"]],
            _scalar_distance(lambda item: item.tilt_db_per_octave),
        ),
        (
            "ripple_rms",
            LISTENING_AREA_TARGET_UNITS[_LISTENING_AREA_METRIC_KEYS["ripple_rms"]],
            _scalar_distance(lambda item: item.residual_rms_db),
        ),
        (
            "overall_level",
            LISTENING_AREA_TARGET_UNITS[_LISTENING_AREA_METRIC_KEYS["overall_level"]],
            _level_distance(bounds_hz),
        ),
    )


def listening_area_pair_deviations(
    receiver_set: ReceiverSet,
    point_results: Sequence[ReceiverPointResult],
    *,
    broadband_range_hz: tuple[float, float],
) -> tuple[PairDeviation, ...]:
    """公開評估器同一組逐點差值；只含主位與其周圍點。"""
    results = {item.receiver_id: item for item in _relevant_results(receiver_set, point_results)}
    pairs: list[PairDeviation] = []
    try:
        _require_common_broadband_axis(results, broadband_range_hz)
        for metric, unit, distance in _display_distances(broadband_range_hz):
            primary, peers = _samples(receiver_set, results, distance)
            for group, samples in (("primary_to_surrounding", primary),
                                   ("surrounding_to_surrounding", peers)):
                pairs.extend(PairDeviation(
                    metric=metric, group=group, receiver_id=sample.receiver.receiver_id,
                    reference_id=sample.reference.receiver_id, value=sample.value,
                    unit=unit, weight=sample.weight,
                ) for sample in samples)
    except _CannotAggregate as exc:
        raise ValueError(exc.reason.value) from exc
    return tuple(pairs)


def _require_common_broadband_axis(
    results: dict[str, ReceiverPointResult], bounds_hz: tuple[float, float]
) -> tuple[float, ...]:
    """要比的各點在範圍內要有資料、而且是同一條軸；否則整體音量不可比，整類不可估。"""
    axes = {
        tuple(f for f in result.frequencies_hz if bounds_hz[0] <= f <= bounds_hz[1])
        for result in results.values()
    }
    if any(not axis for axis in axes):
        raise _CannotAggregate(ReasonCode.INSUFFICIENT_COVERAGE)
    if len(axes) > 1:
        raise _CannotAggregate(ReasonCode.FREQUENCY_AXIS_MISMATCH)
    return next(iter(axes))


def _feature_order(feature: Feature) -> tuple[str, float, float, str]:
    """同頻特徵再按完整內容排序，完全相同的特徵交換後也沒有可觀察差異。"""
    return (feature.kind, feature.center_frequency_hz, feature.depth_db, feature.model_dump_json())


def _matched_pairs(
    left: Sequence[Feature], right: Sequence[Feature], tolerance_hz: float
) -> tuple[tuple[int, int], ...]:
    """同種類按頻率順序配對；先配最低的可行一對可保留最多配對。"""
    left_order = sorted(range(len(left)), key=lambda i: _feature_order(left[i]))
    right_order = sorted(range(len(right)), key=lambda i: _feature_order(right[i]))
    matches: list[tuple[int, int]] = []
    left_cursor = right_cursor = 0
    while left_cursor < len(left_order) and right_cursor < len(right_order):
        left_index, right_index = left_order[left_cursor], right_order[right_cursor]
        a, b = left[left_index], right[right_index]
        if a.kind == b.kind and abs(a.center_frequency_hz - b.center_frequency_hz) <= tolerance_hz:
            matches.append((left_index, right_index))
            left_cursor += 1
            right_cursor += 1
        elif (a.kind, a.center_frequency_hz) < (b.kind, b.center_frequency_hz):
            left_cursor += 1
        else:
            right_cursor += 1
    return tuple(matches)


def _feature_distance(tolerance_hz: float) -> Distance:
    def distance(left: ReceiverPointResult, right: ReceiverPointResult) -> float:
        left_features = _timbre_payload(left).features
        right_features = _timbre_payload(right).features
        matches = _matched_pairs(left_features, right_features, tolerance_hz)
        return float(len(left_features) + len(right_features) - 2 * len(matches))

    return distance


def _peak_dip_occurrences(
    receiver_set: ReceiverSet,
    results: dict[str, ReceiverPointResult],
    tolerance_hz: float,
) -> tuple[PeakDipOccurrence, ...]:
    """只從主位峰谷往外找；第一版會漏掉周圍彼此共有、但主位沒有的峰谷。"""
    primary_id = receiver_set.primary.receiver_id
    primary_features = _timbre_payload(results[primary_id]).features
    found: list[list[str]] = [[primary_id] for _ in primary_features]
    comparison_points = sorted(
        (point for point in receiver_set.points if point.role == ReceiverRole.SURROUNDING),
        key=lambda point: point.receiver_id,
    )
    for point in comparison_points:
        point_features = _timbre_payload(results[point.receiver_id]).features
        for primary_index, _ in _matched_pairs(primary_features, point_features, tolerance_hz):
            found[primary_index].append(point.receiver_id)
    return tuple(
        PeakDipOccurrence(
            kind=feature.kind,
            primary_center_frequency_hz=feature.center_frequency_hz,
            receiver_ids=tuple(found[index]),
            occurrence_count=len(found[index]),
        )
        for index, feature in enumerate(primary_features)
    )


def _diagnostic_curve(
    receiver_set: ReceiverSet, results: dict[str, ReceiverPointResult]
) -> _DiagnosticSpread:
    comparison_ids = [
        point.receiver_id
        for point in receiver_set.points
        if point.role in (ReceiverRole.PRIMARY, ReceiverRole.SURROUNDING)
    ]
    curves = [dict(_timbre_payload(results[receiver_id]).deviation_curve) for receiver_id in comparison_ids]
    common_frequencies = set(curves[0])
    for curve in curves[1:]:
        common_frequencies &= set(curve)
    spread = tuple(
        TargetDeviationPositionSpread(
            frequency_hz=frequency,
            spread_db=max(curve[frequency] for curve in curves)
            - min(curve[frequency] for curve in curves),
        )
        for frequency in sorted(common_frequencies)
    )
    discarded = sum(len(set(curve) - common_frequencies) for curve in curves)
    return _DiagnosticSpread(
        curve=spread,
        common_frequency_count=len(common_frequencies),
        discarded_frequency_value_count=discarded,
    )


def _measured_points(receiver_set: ReceiverSet) -> tuple[ReceiverPoint, ...]:
    return tuple(
        point
        for point in receiver_set.points
        if point.role in (ReceiverRole.PRIMARY, ReceiverRole.SURROUNDING)
    )


def _relevant_results(
    receiver_set: ReceiverSet, results: Sequence[ReceiverPointResult]
) -> tuple[ReceiverPointResult, ...]:
    ignored_ids = {
        point.receiver_id for point in receiver_set.points if point.role == ReceiverRole.OTHER_SEAT
    }
    return tuple(result for result in results if result.receiver_id not in ignored_ids)


def _upstream_evaluator_versions(
    receiver_set: ReceiverSet, results: Sequence[ReceiverPointResult]
) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                result.timbre_evaluation.evaluator_version
                for result in _relevant_results(receiver_set, results)
            }
        )
    )


def _settings_fingerprint(
    settings: ListeningAreaSettings,
    receiver_set: ReceiverSet,
    results: Sequence[ReceiverPointResult],
    timbre_settings_fingerprint: str,
) -> str:
    canonical = json.dumps(
        {
            "listening_area": settings.model_dump(mode="json"),
            "timbre_settings_fingerprint": timbre_settings_fingerprint,
            "timbre_evaluator_versions": _upstream_evaluator_versions(
                receiver_set, results
            ),
            "receiver_layout_fingerprint": receiver_set.layout_fingerprint,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _identity_reasons(
    receiver_set: ReceiverSet,
    results: Sequence[ReceiverPointResult],
    candidate_id: str,
    speaker_id: str,
    settings_fingerprint: str,
    scene_fingerprint: str,
) -> tuple[ReasonCode, ...]:
    reasons: list[ReasonCode] = []
    expected_ids = {point.receiver_id for point in _measured_points(receiver_set)}
    checked_results = _relevant_results(receiver_set, results)
    if len(distinct_source_model_fingerprints(
        result.timbre_evaluation.source_model_fingerprint for result in checked_results
    )) > 1:
        reasons.append(ReasonCode.SOURCE_MODEL_MISMATCH)
    actual_ids = [result.receiver_id for result in checked_results]
    if expected_ids - set(actual_ids):
        reasons.append(ReasonCode.MISSING_POINTS)
    if set(actual_ids) - expected_ids:
        reasons.append(ReasonCode.RECEIVER_ID_MISMATCH)
    if len(actual_ids) != len(set(actual_ids)):
        reasons.append(ReasonCode.RECEIVER_ID_MISMATCH)
    if len(_upstream_evaluator_versions(receiver_set, results)) > 1:
        reasons.append(ReasonCode.EVALUATOR_VERSION_MISMATCH)
    if any(
        result.timbre_evaluation.scene_fingerprint != scene_fingerprint
        for result in checked_results
    ):
        reasons.append(ReasonCode.SCENE_FINGERPRINT_MISMATCH)
    try:
        merge_placements(result.timbre_evaluation.placement for result in checked_results)
    except PlacementMismatchError:
        reasons.append(ReasonCode.PLACEMENT_MISMATCH)
    for result in checked_results:
        evaluation = result.timbre_evaluation
        if evaluation.candidate_id != candidate_id:
            reasons.append(ReasonCode.CANDIDATE_ID_MISMATCH)
        if evaluation.provenance.speaker_id != speaker_id:
            reasons.append(ReasonCode.SPEAKER_ID_MISMATCH)
        if result.receiver_set_fingerprint != receiver_set.fingerprint:
            reasons.append(ReasonCode.RECEIVER_SET_FINGERPRINT_MISMATCH)
        if evaluation.settings_fingerprint != settings_fingerprint:
            reasons.append(ReasonCode.SETTINGS_FINGERPRINT_MISMATCH)
        if result.receiver_id != evaluation.provenance.receiver_id:
            reasons.append(ReasonCode.RECEIVER_ID_MISMATCH)
        if evaluation.state != EvaluationState.MEASURED or not isinstance(
            evaluation.payload, TimbrePayload
        ):
            reasons.append(ReasonCode.TIMBRE_NOT_MEASURED)
    return in_declared_order(reasons)


def _provenance(
    receiver_set: ReceiverSet,
    results: Sequence[ReceiverPointResult],
    candidate_id: str,
    speaker_id: str,
) -> InputProvenance:
    primary_id = receiver_set.primary.receiver_id
    source = next(
        (result.timbre_evaluation.provenance for result in results if result.receiver_id == primary_id),
        None,
    )
    return InputProvenance(
        report_id=source.report_id if source is not None else f"listening-area:{candidate_id}",
        engine_commit=source.engine_commit if source is not None else "not-available",
        speaker_id=speaker_id,
        receiver_id=primary_id,
    )


def _flags(
    results: Sequence[ReceiverPointResult], extra: Sequence[Flag] = ()
) -> tuple[Flag, ...]:
    return in_declared_order(
        [
            *(flag for result in results for flag in result.timbre_evaluation.flags),
            *extra,
        ]
    )


def _unavailable(
    receiver_set: ReceiverSet,
    results: Sequence[ReceiverPointResult],
    candidate_id: str,
    speaker_id: str,
    listening_area_settings_fingerprint: str,
    scene_fingerprint: str,
    reasons: tuple[ReasonCode, ...],
) -> CategoryEvaluation:
    return CategoryEvaluation(
        schema_version=CONTRACT_SCHEMA_VERSION,
        candidate_id=candidate_id,
        scene_fingerprint=scene_fingerprint,
        source_model_fingerprint=unique_source_model_fingerprint(
            result.timbre_evaluation.source_model_fingerprint
            for result in _relevant_results(receiver_set, results)
        ),
        placement=merge_or_empty(
            result.timbre_evaluation.placement
            for result in _relevant_results(receiver_set, results)
        ),
        category=QualityCategory.LISTENING_AREA_STABILITY,
        state=EvaluationState.UNAVAILABLE,
        payload=None,
        raw_quantities=(),
        category_cost=None,
        flags=_flags(_relevant_results(receiver_set, results)),
        reason_codes=reasons,
        evaluator_version=LISTENING_AREA_EVALUATOR_VERSION,
        settings_fingerprint=listening_area_settings_fingerprint,
        provenance=_provenance(receiver_set, results, candidate_id, speaker_id),
    )


def _raw_quantities(payload: ListeningAreaStabilityPayload) -> tuple[RawQuantity, ...]:
    metrics: tuple[tuple[str, StabilityComparison], ...] = (
        ("tilt", payload.tilt_stability),
        ("ripple_rms", payload.ripple_rms_stability),
        ("overall_level", payload.overall_level_stability),
        ("peak_dip_consistency", payload.peak_dip_consistency),
    )
    quantities: list[RawQuantity] = []
    for name, metric in metrics:
        key = _LISTENING_AREA_METRIC_KEYS.get(name)
        unit: Unit = "1" if key is None else LISTENING_AREA_TARGET_UNITS[key]
        for comparison_name, summary in (
            ("primary_to_surrounding", metric.primary_to_surrounding),
            ("surrounding_to_surrounding", metric.surrounding_to_surrounding),
        ):
            if summary is None:
                continue
            quantities.extend(
                (
                    RawQuantity(
                        name=f"{name}.{comparison_name}.weighted_mean_deviation",
                        value=summary.weighted_mean_deviation,
                        unit=unit,
                    ),
                    RawQuantity(
                        name=f"{name}.{comparison_name}.worst_deviation",
                        value=summary.worst_deviation.value,
                        unit=unit,
                    ),
                )
            )
    return tuple(quantities)


def _payload(
    receiver_set: ReceiverSet,
    results: dict[str, ReceiverPointResult],
    candidate_id: str,
    speaker_id: str,
    timbre_settings_fingerprint: str,
    listening_area_settings_fingerprint: str,
    tolerance_hz: float,
    broadband_range_hz: tuple[float, float],
) -> ListeningAreaStabilityPayload:
    broadband_axis = _require_common_broadband_axis(results, broadband_range_hz)
    diagnostic = _diagnostic_curve(receiver_set, results)
    distances = dict((name, distance) for name, _, distance in _display_distances(broadband_range_hz))
    return ListeningAreaStabilityPayload(
        category="listening_area_stability",
        candidate_id=candidate_id,
        speaker_id=speaker_id,
        receiver_set_fingerprint=receiver_set.fingerprint,
        timbre_settings_fingerprint=timbre_settings_fingerprint,
        settings_fingerprint=listening_area_settings_fingerprint,
        point_provenance=tuple(
            ReceiverPointProvenance(
                receiver_id=point.receiver_id,
                report_id=results[point.receiver_id].timbre_evaluation.provenance.report_id,
                evaluator_version=results[point.receiver_id].timbre_evaluation.evaluator_version,
                settings_fingerprint=results[
                    point.receiver_id
                ].timbre_evaluation.settings_fingerprint,
            )
            for point in _measured_points(receiver_set)
        ),
        frequency_support=ListeningAreaFrequencySupport(
            overall_level_frequencies_hz=broadband_axis,
            points=tuple(
                ReceiverPointFrequencySupport(
                    receiver_id=point.receiver_id,
                    timbre_frequencies_hz=_timbre_payload(
                        results[point.receiver_id]
                    ).frequency_support_hz,
                )
                for point in _measured_points(receiver_set)
            ),
        ),
        tilt_stability=_comparison(receiver_set, results, distances["tilt"]),
        ripple_rms_stability=_comparison(receiver_set, results, distances["ripple_rms"]),
        overall_level_stability=_comparison(receiver_set, results, distances["overall_level"]),
        peak_dip_consistency=_comparison(
            receiver_set, results, _feature_distance(tolerance_hz)
        ),
        peak_dip_occurrences=_peak_dip_occurrences(receiver_set, results, tolerance_hz),
        target_deviation_position_spread_curve_db=diagnostic.curve,
        target_deviation_common_frequency_count=diagnostic.common_frequency_count,
        target_deviation_discarded_frequency_value_count=(
            diagnostic.discarded_frequency_value_count
        ),
    )


def _validated_settings(
    candidate_id: str,
    speaker_id: str,
    timbre_settings_fingerprint: str,
    feature_match_tolerance_hz: float,
    broadband_range_hz: tuple[float, float],
) -> ListeningAreaSettings:
    for name, value in (
        ("candidate_id", candidate_id),
        ("speaker_id", speaker_id),
        ("timbre_settings_fingerprint", timbre_settings_fingerprint),
    ):
        if not value.strip():
            raise ValueError(f"{name} 不可為空白")
    if not math.isfinite(feature_match_tolerance_hz) or feature_match_tolerance_hz < 0.0:
        raise ValueError("feature_match_tolerance_hz 必須是有限非負數")
    lower, upper = broadband_range_hz
    if not (math.isfinite(lower) and math.isfinite(upper) and 0.0 < lower < upper):
        raise ValueError("broadband_range_hz 必須是遞增的有限正頻率範圍")
    return ListeningAreaSettings(
        feature_match_tolerance_hz=feature_match_tolerance_hz,
        broadband_range_hz=(lower, upper),
    )


def _measured_evaluation(
    receiver_set: ReceiverSet,
    results: Sequence[ReceiverPointResult],
    payload: ListeningAreaStabilityPayload,
    candidate_id: str,
    speaker_id: str,
    settings_fingerprint: str,
    scene_fingerprint: str,
) -> CategoryEvaluation:
    frequency_flags = (
        (Flag.PARTIAL_FREQUENCY_OVERLAP,)
        if payload.target_deviation_discarded_frequency_value_count > 0
        else ()
    )
    return CategoryEvaluation(
        schema_version=CONTRACT_SCHEMA_VERSION,
        candidate_id=candidate_id,
        scene_fingerprint=scene_fingerprint,
        source_model_fingerprint=unique_source_model_fingerprint(
            result.timbre_evaluation.source_model_fingerprint for result in results
        ),
        placement=merge_placements(
            result.timbre_evaluation.placement for result in results
        ),
        category=QualityCategory.LISTENING_AREA_STABILITY,
        state=EvaluationState.MEASURED,
        payload=payload,
        raw_quantities=_raw_quantities(payload),
        category_cost=None,
        flags=_flags(results, frequency_flags),
        reason_codes=(),
        evaluator_version=LISTENING_AREA_EVALUATOR_VERSION,
        settings_fingerprint=settings_fingerprint,
        provenance=_provenance(receiver_set, results, candidate_id, speaker_id),
    )


def evaluate_listening_area(
    receiver_set: ReceiverSet,
    point_results: Sequence[ReceiverPointResult],
    *,
    candidate_id: str,
    speaker_id: str,
    timbre_settings_fingerprint: str,
    scene_fingerprint: str,
    feature_match_tolerance_hz: Annotated[float, Field(ge=0.0)],
    broadband_range_hz: tuple[float, float],
) -> CategoryEvaluation:
    """完整且身分、場景與擺位一致才疊；失敗回 unavailable，成功只回 measured。

    身分、場景與擺位只核對主位與周圍點，其他座位角色的點不量也不核對。
    """
    settings = _validated_settings(
        candidate_id,
        speaker_id,
        timbre_settings_fingerprint,
        feature_match_tolerance_hz,
        broadband_range_hz,
    )
    fingerprint = _settings_fingerprint(
        settings, receiver_set, point_results, timbre_settings_fingerprint,
    )
    reasons = _identity_reasons(
        receiver_set,
        point_results,
        candidate_id,
        speaker_id,
        timbre_settings_fingerprint,
        scene_fingerprint,
    )
    unavailable = partial(
        _unavailable,
        receiver_set,
        point_results,
        candidate_id,
        speaker_id,
        fingerprint,
        scene_fingerprint,
    )
    if reasons:
        return unavailable(reasons)
    relevant_results = _relevant_results(receiver_set, point_results)
    by_id = {result.receiver_id: result for result in relevant_results}
    try:
        payload = _payload(
            receiver_set,
            by_id,
            candidate_id,
            speaker_id,
            timbre_settings_fingerprint,
            fingerprint,
            feature_match_tolerance_hz,
            settings.broadband_range_hz,
        )
    except _CannotAggregate as exc:
        return unavailable((exc.reason,))
    return _measured_evaluation(
        receiver_set,
        relevant_results,
        payload,
        candidate_id,
        speaker_id,
        fingerprint,
        scene_fingerprint,
    )
