"""保存零件的評估編排、品質登記簿設定與結果讀回驗證。"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from pathlib import Path
from typing import Final, NamedTuple

from pydantic import ValidationError

from aosr.config.capabilities import Capability, CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.config.quality_targets import QualityPurpose, QualityTargets, SettingEntry, Unit, load_quality_targets
from aosr.physics.reflection_window import ReflectionWindow, build_reflection_window
from aosr.physics.report_io import ReportInput, ReportOutput, load_input_document, solver_inputs
from aosr.physics.report_source import SourceModelKind
from aosr.physics.report_validation import ReportInputError
from aosr.scoring.category_registry import CATEGORY_REGISTRY
from aosr.scoring.channel_matching import ChannelPointInput, ChannelResponse, evaluate_channel_matching
from aosr.scoring.channel_matching_settings import BROADBAND_KEY
from aosr.scoring.contract import (
    CONTRACT_SCHEMA_VERSION, CandidateEvaluation, CategoryEvaluation, ChannelMatchingPayload,
    ChannelSourceEvaluation, EvaluationState, ListeningAreaChannelsPayload, QualityCategory,
    ReceiverPointProvenance, TimbrePayload,
)
from aosr.scoring.listening_area import (
    PairDeviation, ReceiverPointResult,
    evaluate_listening_area, listening_area_pair_deviations, listening_area_settings_fingerprint,
)
from aosr.scoring.listening_area_channels import evaluate_listening_area_channels
from aosr.scoring.listening_area_contract import ListeningAreaChannel
from aosr.scoring.placement import point_placement
from aosr.scoring.receiver_set import ReceiverRole, ReceiverSet
from aosr.scoring.reflections import WINDOW_KEY, evaluate_reflections
from aosr.scoring.reverberation import evaluate_reverberation
from aosr.scoring.reverberation_cost import LOG_BASE_KEY
from aosr.scoring.timbre import evaluate_timbre, timbre_input_from_report
from aosr.scoring.timbre_channels import evaluate_timbre_channels
from aosr.reporting.result import (RESULT_SCHEMA_VERSION, PairResult, PurposeSettings, SchemeResult,
                                  check_declared_axes)
from aosr.reporting.compare import compare_results
from aosr.reporting.display import LABELS
from aosr.reporting.low_frequency_response import evaluate_result_low_frequency
from aosr.reporting.scheme import Scheme
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import SurfaceMaterial


SOURCE_REFERENCE = "三路接合報表共同能量基準"


def build_pair_window(inputs: ReportInput, report: ReportOutput,
                      window_s: float, *, materials_by_wall: Mapping[Wall, SurfaceMaterial]) -> ReflectionWindow:
    """核保存表頭與輸入家具，再用保存的頻率與散射建窗；有家具才讀接觸尺。"""
    table = report.path_table
    if table is None:
        raise ValueError("存下來的報表缺 path_table，無法建反射窗")
    ids = None if inputs.furniture is None else tuple(item.furniture_id for item in inputs.furniture)
    if ids is not None and table.furniture_ids is None:
        raise ValueError("輸入有家具，存下來的路徑表表頭沒有家具")
    if ids is None and table.furniture_ids is not None:
        raise ValueError("輸入沒有家具，存下來的路徑表表頭卻有家具")
    if table.furniture_ids != ids:
        raise ValueError("存下來的路徑表表頭與輸入的家具代號不一致")
    materials = None if inputs.furniture is None else tuple(
        (item.furniture_id, item.material) for item in inputs.furniture)
    stored_materials = None if table.furniture_materials is None else tuple(
        (item.furniture_id, item.material) for item in table.furniture_materials)
    if stored_materials != materials:
        raise ValueError("存下來的路徑表表頭與輸入的家具材質不一致")
    contact_rel = furniture_contact_rel(default_precision_contracts_path()) if inputs.furniture is not None else None
    return build_reflection_window(inputs, frequencies_hz=table.frequencies_hz,
                                   scattering_coefficient=table.scattering_coefficient,
                                   window_s=window_s, contact_rel=contact_rel,
                                   materials_by_wall=materials_by_wall)


class RegistrySettings(NamedTuple):
    window_s: float
    broadband_range_hz: tuple[float, float]
    logarithm_base: float


def _setting(purpose: QualityPurpose, key: str, unit: str) -> float | tuple[float, ...]:
    found = purpose.entry(key)
    if not isinstance(found, SettingEntry) or found.unit != unit:
        raise ValueError(f"{key} 必須是 {unit} 量法設定")
    return found.value


def read_registry_settings(path: Path, purpose_name: str) -> RegistrySettings:
    """同一次載入核反射窗、寬頻與殘響對數底的值及單位。"""
    purpose = load_quality_targets(path).purpose(purpose_name)
    # 三條的鍵名用讀它的評分模組的常數：各類宣告「評估器那一層讀的尺」時才對得上（#633）。
    window = _setting(purpose, WINDOW_KEY, "ms")
    broadband = _setting(purpose, BROADBAND_KEY, "Hz")
    base = _setting(purpose, LOG_BASE_KEY, "1")
    if isinstance(window, tuple) or isinstance(base, tuple):
        raise ValueError("反射窗與殘響對數底必須是單值")
    if not isinstance(broadband, tuple) or len(broadband) != 2:
        raise ValueError("寬頻範圍必須有兩端點")
    return RegistrySettings(float(window) / 1000.0,
                            (float(broadband[0]), float(broadband[1])), float(base))


def _curve(report: ReportOutput) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if report.points is None:
        raise ValueError("存下來的報表缺逐點資料")
    return (tuple(point.frequency_hz for point in report.points),
            tuple(point.total_energy for point in report.points))


def receiver_point_results(
    scheme: Scheme, pairs: dict[tuple[str, str], PairResult],
    timbres: dict[tuple[str, str], CategoryEvaluation], role: str,
) -> tuple[ReceiverPointResult, ...]:
    """重建單支喇叭逐座位輸入；重評與結果畫面共用。"""
    return tuple(ReceiverPointResult(
        receiver_id=point.receiver_id,
        receiver_set_fingerprint=scheme.receiver_set.fingerprint,
        timbre_evaluation=timbres[role, point.receiver_id],
        frequencies_hz=_curve(pairs[role, point.receiver_id].report)[0],
        total_energy=_curve(pairs[role, point.receiver_id].report)[1],
    ) for point in scheme.receiver_set.points)


def _channel_matching_sources(
    candidates: Sequence[CandidateEvaluation | None],
) -> dict[tuple[str, str], ChannelSourceEvaluation]:
    """從最先出現的聲道匹配 payload 取回當時的單點音色；(role, receiver_id) -> 評估。"""
    for candidate in candidates:
        if candidate is None:
            continue
        matching = next(
            (item for item in candidate.evaluations if item.category is QualityCategory.CHANNEL_MATCHING),
            None,
        )
        if matching is not None and isinstance(matching.payload, ChannelMatchingPayload):
            return {
                (source.role, point.receiver_id): source
                for point in matching.payload.point_sources
                for source in point.channels
            }
    return {}


def _source_as_timbre_evaluation(
    source: ChannelSourceEvaluation,
    pair: PairResult,
    listening_evaluation: CategoryEvaluation,
) -> CategoryEvaluation:
    return CategoryEvaluation(
        schema_version=source.schema_version,
        candidate_id=source.candidate_id,
        scene_fingerprint=listening_evaluation.scene_fingerprint,
        source_model_fingerprint=listening_evaluation.source_model_fingerprint,
        placement=point_placement(
            source.speaker_id, pair.report.scene.source_m.as_tuple(),
            pair.receiver_id, pair.report.scene.receiver_m.as_tuple(),
        ),
        category=QualityCategory.TIMBRE_BALANCE,
        state=source.state,
        payload=source.payload,
        raw_quantities=source.raw_quantities,
        category_cost=None,
        flags=source.flags,
        reason_codes=source.reason_codes,
        evaluator_version=source.evaluator_version,
        settings_fingerprint=source.settings_fingerprint,
        provenance=source.provenance,
    )


def _matches_point_provenance(
    item: ChannelSourceEvaluation | CategoryEvaluation,
    speaker_id: str,
    prov: ReceiverPointProvenance,
) -> bool:
    return (
        item.provenance.speaker_id == speaker_id
        and item.state is EvaluationState.MEASURED
        and isinstance(item.payload, TimbrePayload)
        and item.provenance.report_id == prov.report_id
        and item.evaluator_version == prov.evaluator_version
        and item.settings_fingerprint == prov.settings_fingerprint
    )


def _channel_points_matching_provenance(
    result: SchemeResult,
    pair_map: Mapping[tuple[str, str], PairResult],
    channel: ListeningAreaChannel,
    listening_evaluation: CategoryEvaluation,
    stored_sources: Mapping[tuple[str, str], ChannelSourceEvaluation],
    fresh_timbres_loader: Callable[[], dict[tuple[str, str], CategoryEvaluation]],
) -> tuple[ReceiverPointResult, ...] | None:
    """依 point_provenance 取對得上版次與設定的逐點音色；對不上時寧可不畫明細也不重算冒充。"""
    provenances = channel.payload.point_provenance
    stored: list[ReceiverPointResult] = []
    if listening_evaluation.source_model_fingerprint is not None:
        for prov in provenances:
            src = stored_sources.get((channel.role, prov.receiver_id))
            pair = pair_map.get((channel.role, prov.receiver_id))
            if src is None or pair is None or not _matches_point_provenance(src, channel.speaker_id, prov):
                stored = []
                break
            freq, energy = _curve(pair.report)
            stored.append(ReceiverPointResult(
                receiver_id=prov.receiver_id,
                receiver_set_fingerprint=result.scheme.receiver_set.fingerprint,
                timbre_evaluation=_source_as_timbre_evaluation(src, pair, listening_evaluation),
                frequencies_hz=freq, total_energy=energy,
            ))
    if stored:
        return tuple(stored)
    fresh = fresh_timbres_loader()
    matched: list[ReceiverPointResult] = []
    for prov in provenances:
        ev = fresh.get((channel.role, prov.receiver_id))
        pair = pair_map.get((channel.role, prov.receiver_id))
        if ev is None or pair is None or not _matches_point_provenance(ev, channel.speaker_id, prov):
            return None
        freq, energy = _curve(pair.report)
        matched.append(ReceiverPointResult(
            receiver_id=prov.receiver_id,
            receiver_set_fingerprint=result.scheme.receiver_set.fingerprint,
            timbre_evaluation=ev, frequencies_hz=freq, total_energy=energy,
        ))
    return tuple(matched)


def _purpose_broadband_range(result: SchemeResult) -> tuple[float, float] | None:
    try:
        purpose = QualityPurpose.model_validate(result.purpose_settings.content)
        broadband = _setting(purpose, BROADBAND_KEY, "Hz")
    except (ValidationError, KeyError, ValueError):
        return None
    if isinstance(broadband, tuple) and len(broadband) == 2:
        lower, upper = float(broadband[0]), float(broadband[1])
        if 0.0 < lower < upper:
            return (lower, upper)
    return None


def _matches_channel_broadband_range(
    result: SchemeResult,
    channel: ListeningAreaChannel,
    broadband_range_hz: tuple[float, float],
) -> bool:
    versions = tuple(
        sorted({prov.evaluator_version for prov in channel.payload.point_provenance})
    )
    return (
        listening_area_settings_fingerprint(
            feature_match_tolerance_hz=result.scheme.channel_group.feature_match_tolerance_hz,
            broadband_range_hz=broadband_range_hz,
            timbre_settings_fingerprint=channel.payload.timbre_settings_fingerprint,
            timbre_evaluator_versions=versions,
            receiver_layout_fingerprint=result.scheme.receiver_set.layout_fingerprint,
        )
        == channel.payload.settings_fingerprint
    )


def _broadband_range_for_channel(
    result: SchemeResult,
    channel: ListeningAreaChannel,
    current_range: tuple[float, float],
) -> tuple[float, float] | None:
    """依存檔設定指紋分辨重評與照存檔顯示：只回傳經設定指紋證實的寬頻帶；證實不了時回 None。"""
    if _matches_channel_broadband_range(result, channel, current_range):
        return current_range
    purpose_range = _purpose_broadband_range(result)
    if purpose_range is not None and _matches_channel_broadband_range(result, channel, purpose_range):
        return purpose_range
    axis = channel.payload.frequency_support.overall_level_frequencies_hz
    if len(axis) >= 2 and axis[0] < axis[-1]:
        axis_range = (float(axis[0]), float(axis[-1]))
        if _matches_channel_broadband_range(result, channel, axis_range):
            return axis_range
    return None


def _timbre_pair_deviations(
    receiver_set: ReceiverSet,
    point_results: Sequence[ReceiverPointResult],
) -> tuple[PairDeviation, ...]:
    """只依已證實音色點算傾斜與起伏逐座位差值（不含無法證實寬頻帶的 overall_level）。"""
    by_id = {item.receiver_id: item for item in point_results}
    primary = receiver_set.primary
    surrounding = sorted(
        (point for point in receiver_set.points if point.role is ReceiverRole.SURROUNDING),
        key=lambda point: point.receiver_id,
    )
    if primary.receiver_id not in by_id or any(point.receiver_id not in by_id for point in surrounding):
        return ()
    primary_payload = by_id[primary.receiver_id].timbre_evaluation.payload
    if not isinstance(primary_payload, TimbrePayload):
        return ()
    specs: tuple[tuple[str, Unit, str], ...] = (
        ("tilt", "dB/oct", "tilt_db_per_octave"),
        ("ripple_rms", "dB", "residual_rms_db"),
    )
    pairs: list[PairDeviation] = []
    for metric, unit, attr in specs:
        primary_value = float(getattr(primary_payload, attr))
        for point in surrounding:
            point_payload = by_id[point.receiver_id].timbre_evaluation.payload
            if not isinstance(point_payload, TimbrePayload):
                return ()
            pairs.append(PairDeviation(
                metric=metric, group="primary_to_surrounding",
                receiver_id=point.receiver_id, reference_id=primary.receiver_id,
                value=abs(float(getattr(point_payload, attr)) - primary_value),
                unit=unit, weight=point.importance,
            ))
        for left, right in combinations(surrounding, 2):
            left_payload = by_id[left.receiver_id].timbre_evaluation.payload
            right_payload = by_id[right.receiver_id].timbre_evaluation.payload
            if not isinstance(left_payload, TimbrePayload) or not isinstance(right_payload, TimbrePayload):
                return ()
            pairs.append(PairDeviation(
                metric=metric, group="surrounding_to_surrounding",
                receiver_id=right.receiver_id, reference_id=left.receiver_id,
                value=abs(float(getattr(right_payload, attr)) - float(getattr(left_payload, attr))),
                unit=unit, weight=left.importance * right.importance,
            ))
    return tuple(pairs)


def listening_area_deviations_by_role(
    result: SchemeResult,
    listening_evaluation: CategoryEvaluation,
    payload: ListeningAreaChannelsPayload,
    *,
    quality_targets_path: Path,
    stored_candidate: CandidateEvaluation | None = None,
) -> dict[str, tuple[PairDeviation, ...]]:
    """依各聲道 point_provenance 取同版音色算逐座位差值（優先取存檔 point_sources）。"""
    pair_map = {(pair.role, pair.receiver_id): pair for pair in result.pairs}
    stored_sources = _channel_matching_sources((result.candidate, stored_candidate))
    current_broadband_range = read_registry_settings(
        quality_targets_path, result.scheme.purpose
    ).broadband_range_hz
    fresh_cache: dict[tuple[str, str], CategoryEvaluation] | None = None

    def load_fresh() -> dict[tuple[str, str], CategoryEvaluation]:
        nonlocal fresh_cache
        if fresh_cache is None:
            fresh_cache = evaluate_point_timbres(result, quality_targets_path)
        return fresh_cache

    result_by_role: dict[str, tuple[PairDeviation, ...]] = {}
    for channel in payload.channels:
        points = _channel_points_matching_provenance(
            result, pair_map, channel, listening_evaluation, stored_sources, load_fresh,
        )
        if points is None:
            result_by_role[channel.role] = ()
            continue
        broadband_range_hz = _broadband_range_for_channel(
            result, channel, current_broadband_range,
        )
        result_by_role[channel.role] = (
            listening_area_pair_deviations(
                result.scheme.receiver_set, points, broadband_range_hz=broadband_range_hz,
            )
            if broadband_range_hz is not None
            else _timbre_pair_deviations(result.scheme.receiver_set, points)
        )
    return result_by_role


def evaluate_point_timbres(
    result: SchemeResult, quality_targets_path: Path,
) -> dict[tuple[str, str], CategoryEvaluation]:
    """逐支逐座位音色；重評與結果畫面走同一條輸入路。"""
    return {(pair.role, pair.receiver_id): evaluate_timbre(timbre_input_from_report(
        pair.report, candidate_id=result.scheme.scheme_id, speaker_id=pair.speaker_id,
        receiver_id=pair.receiver_id, source_reference=SOURCE_REFERENCE,
        provenance=pair.provenance(result.engine_commit),
    ), purpose=result.scheme.purpose, quality_targets_path=quality_targets_path)
        for pair in result.pairs}


def _distance(report: ReportOutput) -> float:
    return math.dist(report.scene.source_m.as_tuple(), report.scene.receiver_m.as_tuple())


def _channel_points(
    result: SchemeResult, timbres: dict[tuple[str, str], CategoryEvaluation],
    listening: CategoryEvaluation,
) -> tuple[ChannelPointInput, ...]:
    pairs = {(pair.role, pair.receiver_id): pair for pair in result.pairs}
    group = result.scheme.channel_group
    first = group.channels[0].role
    return tuple(ChannelPointInput(
        receiver_id=point.receiver_id,
        receiver_set_fingerprint=result.scheme.receiver_set.fingerprint,
        timbre_settings_fingerprint=timbres[first, point.receiver_id].settings_fingerprint,
        listening_area_settings_fingerprint=listening.settings_fingerprint,
        channel_group_fingerprint=group.fingerprint,
        responses=tuple(ChannelResponse(
            role=channel.role,
            timbre_evaluation=timbres[channel.role, point.receiver_id],
            frequencies_hz=_curve(pairs[channel.role, point.receiver_id].report)[0],
            total_energy=_curve(pairs[channel.role, point.receiver_id].report)[1],
            direct_distance_m=_distance(pairs[channel.role, point.receiver_id].report),
        ) for channel in group.channels),
    ) for point in result.scheme.receiver_set.points)


def _listening_evaluation(
    scheme: Scheme, pairs: dict[tuple[str, str], PairResult],
    timbres: dict[tuple[str, str], CategoryEvaluation],
    settings_values: RegistrySettings, scene: str, settings: str,
) -> CategoryEvaluation:
    """逐聲道量聆聽區，再依聲道組收成唯一的候選類別。"""
    singles = {
        channel.role: evaluate_listening_area(
            scheme.receiver_set,
            receiver_point_results(scheme, pairs, timbres, channel.role),
            candidate_id=scheme.scheme_id, speaker_id=channel.speaker_id,
            timbre_settings_fingerprint=settings, scene_fingerprint=scene,
            feature_match_tolerance_hz=scheme.channel_group.feature_match_tolerance_hz,
            broadband_range_hz=settings_values.broadband_range_hz,
        ) for channel in scheme.channel_group.channels
    }
    first = scheme.channel_group.channels[0].role
    return evaluate_listening_area_channels(
        scheme.channel_group, scheme.receiver_set, singles,
        candidate_id=scheme.scheme_id, scene_fingerprint=scene,
        listening_area_settings_fingerprint=singles[first].settings_fingerprint,
    )


def evaluate_parts(result: SchemeResult, quality_targets_path: Path,
                    settings_values: RegistrySettings, *, capabilities: CapabilityTable,
                    directivity: DirectivityDefaults,
                    materials_by_wall: Mapping[Wall, SurfaceMaterial]) -> CandidateEvaluation:
    scheme = result.scheme
    pairs = {(pair.role, pair.receiver_id): pair for pair in result.pairs}
    timbres = evaluate_point_timbres(result, quality_targets_path)
    first = scheme.channel_group.channels[0].role
    primary = scheme.receiver_set.primary.receiver_id
    scene = timbres[first, primary].scene_fingerprint
    settings = timbres[first, primary].settings_fingerprint
    # 聆聽區寬頻量與聲道匹配呼叫同一支寬頻能量計算，共用登記簿鍵。
    listening = _listening_evaluation(scheme, pairs, timbres, settings_values,
                                      scene, settings)
    reflections = evaluate_reflections(
        scheme.channel_group,
        tuple(pair.reflection_input(result.engine_commit, build_pair_window(
            load_input_document(pair.input_document, capabilities, directivity),
            pair.report, settings_values.window_s, materials_by_wall=materials_by_wall)) for pair in result.pairs),
        primary_receiver_id=primary, candidate_id=scheme.scheme_id,
        purpose=scheme.purpose, quality_targets_path=quality_targets_path,
    )
    evaluations = (
        evaluate_timbre_channels(
            scheme.channel_group, primary,
            {channel.role: timbres[channel.role, primary]
             for channel in scheme.channel_group.channels},
            candidate_id=scheme.scheme_id, scene_fingerprint=scene,
            timbre_settings_fingerprint=settings,
        ),
        listening, reflections,
        evaluate_result_low_frequency(result, quality_targets_path, scene),
        evaluate_channel_matching(
            scheme.receiver_set, _channel_points(result, timbres, listening),
            candidate_id=scheme.scheme_id, scene_fingerprint=scene,
            timbre_settings_fingerprint=settings,
            listening_area_settings_fingerprint=listening.settings_fingerprint,
            channel_group=scheme.channel_group, purpose=scheme.purpose,
            quality_targets_path=quality_targets_path, reflections=reflections,
            sound_speed_m_s=scheme.scene.sound_speed_m_s,
        ),
        evaluate_reverberation(
            pairs[first, primary].report, candidate_id=scheme.scheme_id,
            provenance=pairs[first, primary].provenance(result.engine_commit),
            logarithm_base=settings_values.logarithm_base,
        ),
    )
    return CandidateEvaluation(schema_version=CONTRACT_SCHEMA_VERSION,
                               candidate_id=scheme.scheme_id,
                               scene_fingerprint=scene, evaluations=evaluations)


def reevaluate(result: SchemeResult, *, quality_targets_path: Path,
               capabilities: CapabilityTable, directivity: DirectivityDefaults) -> CandidateEvaluation:
    """只讀保存的報表與反射零件，重跑六類評估。"""
    settings_values = read_registry_settings(quality_targets_path, result.scheme.purpose)
    inputs = load_input_document(result.pairs[0].input_document, capabilities, directivity)
    materials = solver_inputs(inputs).materials_by_wall
    return evaluate_parts(result, quality_targets_path, settings_values,
                          capabilities=capabilities, directivity=directivity, materials_by_wall=materials)


def quality_targets_fingerprint(path: Path) -> str:
    """品質登記簿內容的指紋（排名表頭同一把尺）；結果檔記它，讀回時比對。"""
    return load_quality_targets(path).fingerprint


def purpose_settings(quality_targets_path: Path, purpose: str) -> PurposeSettings:
    """保存該用途的正規化完整快照，不把其他用途的設定牽進來。"""
    try:
        settings = load_quality_targets(quality_targets_path).purpose(purpose)
    except KeyError as exc:
        raise ValueError(f"品質登記簿沒有這個用途（{purpose}），要先把用途加回登記簿") from exc
    return PurposeSettings(purpose=purpose, fingerprint=settings.fingerprint,
                           content=settings.canonical())


class ResultStanding(StrEnum):
    """讀回結果相對於現在的物理與評分的等級。"""

    CURRENT = "current"
    RERANKED = "reranked"
    REMEASURED = "remeasured"
    NEEDS_PHYSICS = "needs_physics"


@dataclass(frozen=True)
class LoadedResult:
    """畫面與比較使用重新量過的候選包，存檔候選另留給查證。"""

    result: SchemeResult
    standing: ResultStanding
    stored_candidate: CandidateEvaluation | None
    # 照存檔顯示（#1468 第四步 4-08）：候選包是當時量的，不是現在的量法；note 是給人看的那一句。
    shown_as_stored: bool = False
    note: str = ""


STORED_SHOWN_NOTE: Final = "照存檔顯示：現在的能力表不收這份當時的輸入，數字是當時量的，要重跑物理才有現在的數字"


EVALUATOR_VERSION = re.compile(
    r"(aosr\.scoring\.(?:timbre|timbre_channels|listening_area|listening_area_channels|"
    r"channel_matching|reflections|reverberation|low_frequency_response))"
    r"\.v[0-9]+"
)
RESULT_VERSION = re.compile(r"aosr\.scheme_result\.v([0-9]+)\Z")


def _registry_labels(node: object) -> set[str]:
    """登記簿整份的身分保存在代價設定指紋；找齊各層 payload 的同一格。"""
    if isinstance(node, dict):
        labels = {value for key, value in node.items()
                  if key == "cost_settings_fingerprint" and isinstance(value, str)}
        return labels | set().union(*(_registry_labels(value) for value in node.values()))
    if isinstance(node, list):
        return set().union(*(_registry_labels(value) for value in node))
    return set()


def _fold_measurement(node: object, labels: dict[str, str]) -> object:
    if isinstance(node, dict):
        return {key: _fold_measurement(value, labels) for key, value in node.items()}
    if isinstance(node, list):
        return [_fold_measurement(value, labels) for value in node]
    if isinstance(node, str):
        for label, placeholder in labels.items():
            node = node.replace(label, placeholder)
        return EVALUATOR_VERSION.sub(r"\1.v*", node)
    return node


def _measurement(candidate: CandidateEvaluation) -> str:
    document = candidate.model_dump(mode="json")
    labels = {evaluation.settings_fingerprint: f"<{evaluation.category.value} settings>"
              for evaluation in candidate.evaluations}
    labels.update({label: "<registry>" for label in _registry_labels(document)})
    return json.dumps(_fold_measurement(document, labels), sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _same_measurement(a: CandidateEvaluation, b: CandidateEvaluation) -> bool:
    """逐字比量出的內容，設定身分與評估器版尾另由讀回分級處理。

    每類 settings_fingerprint 的值在整份包（包含內嵌 JSON 字串）換成類名佔位字；
    登記簿整份指紋換成 registry 佔位字，八支評估器的 .v數字換成 .v*。
    聆聽區聲道彙總評估器也用同一規則摺疊版尾。
    只變權重、出處、未使用用途或評估器版尾而量出的內容相同，會判成相同；
    數字、狀態、旗標、原因碼與其他指紋任何一格改動都判成不同。
    """
    return _measurement(a) == _measurement(b)


def stage_one_scoped_categories() -> frozenset[str]:
    """讀第一階段那一段設定的類別名；明細讀回（下一支）與結果清單（``gui.result_list``）用同一份。"""
    return frozenset(category.value for category, registration in CATEGORY_REGISTRY.items()
                     if registration.settings_scope == "stage_one")


def _stage_one_settings_changed(stored: CandidateEvaluation, remeasured: CandidateEvaluation) -> bool:
    """讀第一階段那一段設定的類別，評估設定指紋變了就是排名可能變了。

    用途設定指紋不收第一階段那一段（``QualityTargets.fingerprint`` 刻意排除），只改那一段的權重或
    較差參考時量出的數字相同、用途指紋也相同，不另判就會冒充 current（照舊）。
    """
    scoped = stage_one_scoped_categories()
    before = {item.category: item.settings_fingerprint for item in stored.evaluations if item.category in scoped}
    after = {item.category: item.settings_fingerprint for item in remeasured.evaluations if item.category in scoped}
    return before != after


def _check_result_version(document: object) -> None:
    version = document.get("schema_version") if isinstance(document, dict) else None
    if version == RESULT_SCHEMA_VERSION:
        return
    found = RESULT_VERSION.fullmatch(version) if isinstance(version, str) else None
    current = RESULT_VERSION.fullmatch(RESULT_SCHEMA_VERSION)
    if found is not None and current is not None and int(found[1]) < int(current[1]):
        raise ValueError("結果檔格式是舊版（欄位 schema_version），請重算")
    raise ValueError("結果檔格式認不得（欄位 schema_version），請用現在的程式重算")


def _stored_candidate(stored_document: dict[str, object]) -> CandidateEvaluation | None:
    """存下的候選包照現行評分契約讀；形狀對不上回 None（照「已重新量指標」處理）。"""
    try:
        return CandidateEvaluation.model_validate(stored_document)
    except ValidationError:
        return None


def _source_withdrawn(pair_input: Mapping[str, object], error: ReportInputError,
                      capabilities: CapabilityTable) -> bool:
    """這一對被拒收，原因確定只是現行能力表停用（或不再列）當時的指向聲源種類（#1468 第四步 4-08 收窄）。

    能力表變了，物理身分跟著變，這種拒收是「版本換了」；其他拒收（參數壞掉、多欄、範圍外）是存檔本身壞了。
    只有指向聲源走能力表開關，所以全向或認不得的種類一律不算。
    """
    if any(path != "source_model" for path, _, _ in error.issues):
        return False
    source = pair_input.get("source_model")
    kind = source.get("kind") if isinstance(source, Mapping) else None
    if kind != SourceModelKind.ANALYTIC_AXISYMMETRIC_TWO_PARAMETER_V1.value:
        return False
    rows = [row for row in capabilities.for_entry("source_directivity").capability if row.materials == kind]
    return not rows or any(row.status == "unsupported" for row in rows)


def _capabilities_allowing_source(capabilities: CapabilityTable, kind: str) -> CapabilityTable:
    """回傳暫時開放指定指向聲源種類的能力表複本，用來驗證停用聲源以外的物理輸入。"""
    entry = capabilities.for_entry("source_directivity")
    rows = tuple(
        item.model_copy(update={"status": "experimental", "evidence": ()})
        if item.materials == kind else item
        for item in entry.capability
    )
    if not any(item.materials == kind for item in rows):
        rows = (*rows, Capability(
            room="none", materials=kind, frequency_hz=(20.0, 11166.0),
            outputs=("scene.source_model",), status="experimental",
            evidence=(), note="withdrawn source input check",
        ))
    updated_entry = entry.model_copy(update={"capability": rows})
    return capabilities.model_copy(update={
        "entry": tuple(updated_entry if item.name == "source_directivity" else item for item in capabilities.entry)
    })


def _rejection_blocker(
    rejected: Sequence[tuple[Mapping[str, object], ReportInputError]],
    capabilities: CapabilityTable,
    directivity: DirectivityDefaults,
) -> ReportInputError | None:
    """檢查全部拒收是否只有停用聲源；停用聲源以外的輸入或參數越界一律回傳應擋下的錯誤。"""
    kind = SourceModelKind.ANALYTIC_AXISYMMETRIC_TWO_PARAMETER_V1.value
    allowing = _capabilities_allowing_source(capabilities, kind)
    for pair_input, exc in rejected:
        if not _source_withdrawn(pair_input, exc, capabilities):
            return exc
        try:
            load_input_document(pair_input, allowing, directivity)
        except ReportInputError as inner_exc:
            return inner_exc
    return None


def _rejected_inputs(result: SchemeResult, capabilities: CapabilityTable,
                     directivity: DirectivityDefaults) -> list[tuple[Mapping[str, object], ReportInputError]]:
    """每一對用現行能力表重驗一次，收下所有拒收（不在第一個就停，才判得出是不是每一對都只是停用聲源）。"""
    rejected: list[tuple[Mapping[str, object], ReportInputError]] = []
    for pair in result.pairs:
        try:
            load_input_document(pair.input_document, capabilities, directivity)
        except ReportInputError as exc:
            rejected.append((pair.input_document, exc))
    return rejected

def _ranks_now(shown: SchemeResult, registry: QualityTargets) -> bool:
    """這份結果能不能用現行品質登記簿排（結果頁與摘要都這樣排）；排名層整份拒收時回 False。"""
    try:
        compare_results((shown,), quality_targets=registry, run_date=shown.run_date)
    except ValueError:
        return False
    return True


def _shown_as_stored(document: dict[str, object], stored: CandidateEvaluation,
                     quality_targets_path: Path) -> tuple[SchemeResult, str]:
    """存檔候選包照當時的量法顯示；排不進現行登記簿的類拿掉、在那一句裡講明（R丙 Fable M2）。

    登記簿不再列的類、或量法設定跟現行登記簿對不上的類（例如音色目標傾斜改了），排名層會整份拒收、結果頁就打不開。
    那一句只講看得到的事（現在的評分不認得這幾類），不推斷原因：程式沒去比當時與現在的登記簿。
    逐類試排，排得進的留下；留下的整組仍排不進就一類都不留，只顯示物理部分。登記簿沒改時存檔候選原樣顯示。
    """
    def with_candidate(evaluations: tuple[CategoryEvaluation, ...]) -> SchemeResult:
        return SchemeResult.model_validate({**document, "candidate": stored.model_copy(update={"evaluations": evaluations})})

    full = with_candidate(stored.evaluations)
    purpose_settings(quality_targets_path, full.scheme.purpose)  # 用途不在登記簿：跟重評那條路同一句拒收
    registry = load_quality_targets(quality_targets_path)
    if _ranks_now(full, registry):
        return full, STORED_SHOWN_NOTE
    kept = tuple(item for item in stored.evaluations if _ranks_now(with_candidate((item,)), registry))
    shown = with_candidate(kept)
    if not _ranks_now(shown, registry):
        kept, shown = (), with_candidate(())
    dropped = "、".join(LABELS.get(item.category.value, item.category.value)
                        for item in stored.evaluations if item not in kept)
    return shown, f"{STORED_SHOWN_NOTE}；這幾類現在的評分不認得，先不顯示：{dropped}"


def _has_legacy_chair(result: SchemeResult) -> bool:
    return any(
        isinstance(furniture, list)
        and any(isinstance(item, dict) and item.get("kind") == "chair" for item in furniture)
        for pair in result.pairs
        if (furniture := pair.input_document.get("furniture")) is not None
    )


def _chair_fallback(
    document: dict[str, object],
    result: SchemeResult,
    stored_document: dict[str, object],
    quality_targets_path: Path,
) -> LoadedResult:
    # 舊結果的報表與反射窗是含椅子的物理輸出；保留原檔，只展示當時的候選包，
    # 不把舊椅子再交給現行重評，並要求以不計椅子的物理重新計算。
    stored = _stored_candidate(stored_document)
    note = "座椅不計入；舊結果含座椅，物理要重算"
    if stored is None:
        return LoadedResult(result, ResultStanding.NEEDS_PHYSICS, None, note=note)
    shown, stored_note = _shown_as_stored(document, stored, quality_targets_path)
    return LoadedResult(shown, ResultStanding.NEEDS_PHYSICS, stored,
                        shown_as_stored=True, note=f"{stored_note}；{note}")


def load_result(path: Path, *, capabilities: CapabilityTable,
                directivity: DirectivityDefaults, quality_targets_path: Path,
                physics_identity: str) -> LoadedResult:
    """讀入 JSON，重驗報表輸入並由零件重評候選包，再判物理、量法或排名是否改過。"""
    with path.open(encoding="utf-8") as handle:
        document = json.load(handle)
    _check_result_version(document)
    result, stored_document = SchemeResult.validate_saved_parts(document)
    has_chair = _has_legacy_chair(result)
    rejected = _rejected_inputs(result, capabilities, directivity)
    if rejected:
        # 物理身分已不同、而且每一個拒收都只是現行能力表停用了當時的聲源（#1468 第四步 4-08）：現版重評不了，
        # 照存檔量出的候選包顯示、標「要重跑物理」（決策紙 shared-search-flow 九之 3：舊物理照樣顯示）。
        # 其他拒收或停用聲源下的參數越界／非座椅物理輸入錯誤，物理身分不同也照舊擋下。
        if result.physics_identity == physics_identity:
            raise rejected[0][1]
        blocker = _rejection_blocker(rejected, capabilities, directivity)
        if blocker is not None:
            raise blocker
        if has_chair:
            return _chair_fallback(document, result, stored_document, quality_targets_path)
        stored = _stored_candidate(stored_document)
        if stored is None:
            raise rejected[0][1]
        shown, note = _shown_as_stored(document, stored, quality_targets_path)
        return LoadedResult(shown, ResultStanding.NEEDS_PHYSICS, stored, shown_as_stored=True, note=note)
    if result.physics_identity == physics_identity:
        check_declared_axes(result)
    if has_chair:
        return _chair_fallback(document, result, stored_document, quality_targets_path)
    current_settings = purpose_settings(quality_targets_path, result.scheme.purpose)
    remeasured = reevaluate(result, quality_targets_path=quality_targets_path,
                           capabilities=capabilities, directivity=directivity)
    result = SchemeResult.model_validate({**document, "candidate": remeasured})
    stored = _stored_candidate(stored_document)
    if result.physics_identity != physics_identity:
        standing = ResultStanding.NEEDS_PHYSICS
    elif stored is None or (stored != remeasured and not _same_measurement(stored, remeasured)):
        standing = ResultStanding.REMEASURED
    elif (result.purpose_settings.fingerprint != current_settings.fingerprint
          or (stored is not None and _stage_one_settings_changed(stored, remeasured))):
        standing = ResultStanding.RERANKED
    else:
        standing = ResultStanding.CURRENT
    return LoadedResult(result, standing, stored)
