"""六類終點的三組數；只消費既有聲壓，不求解完整模型。"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from aosr.config.capabilities import CapabilityTable
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityPurpose, TargetEntry, load_quality_targets
from aosr.gradient.boundary import scheme_corner_scattering
from aosr.gradient.material_gradient import SurfaceDesign
from aosr.gradient.impedance_angles import impedance_at_angles_or_empty
from aosr.gradient.surrogate_guard import require_matching_frequencies, require_matching_sources
from aosr.gradient.six_category_chain import design_materials, design_scattering, impedance_function
from aosr.gradient.material_gradient import design_template_material
from aosr.materials.construction import surface_impedance, surface_impedance_at_angles
from aosr.materials.construction_models import SurfaceMaterial
from aosr.reporting.compare import compare_results
from aosr.scoring.category_registry import EliminationReason
from aosr.scoring.contract import CategoryEvaluation, ChannelMatchingPayload
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from aosr.scoring.stage_one_score import stage_one_score_settings
from aosr.physics.fem_reduced import ReducedModel, evaluate_reduced, system_coefficients
from aosr.reporting.pipeline import run_scheme
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.runtime import configure_calculation_jax
from aosr.scoring.gradient_objective_jax import gradient_objective_from_pressures
from aosr.scoring.six_category_jax import (
    CATEGORY_NAMES as CATEGORY_NAMES, SixCategoryArrays, SixCategoryConstants, build_constants, constant_absorption_mask, six_category_costs,
)

_FROZEN = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)
type Categories = tuple[float | None, float | None, float | None, float | None, float | None, float | None]
# JAX（第三階段梯度目標）續用原本兩個低頻分項，正式評分 #1986 起用三項低頻尺：這一列兩邊的尺不同，絕不相減。
_DIFFERENT_RULER = CATEGORY_NAMES.index('low_frequency_response')
# 聲道匹配四條硬底線的淘汰原因 → 量哪一個最差值；上限讀登記簿 ``channel_matching.<量>_worst``。
_CHANNEL_FLOORS = {EliminationReason.CHANNEL_MATCHING_TILT_WORST_BEYOND_LIMIT: 'tilt_difference',
                   EliminationReason.CHANNEL_MATCHING_RIPPLE_WORST_BEYOND_LIMIT: 'ripple_rms_difference',
                   EliminationReason.CHANNEL_MATCHING_LEVEL_WORST_BEYOND_LIMIT: 'broadband_level_difference',
                   EliminationReason.CHANNEL_MATCHING_DIRECT_TIME_WORST_BEYOND_LIMIT: 'direct_time_difference'}


class SixScores(BaseModel):
    """產品六類、搜尋 J（含代理）、產品合分與低頻代理；不可估明記空值。"""
    model_config = _FROZEN
    categories: Categories
    objective_total: float | None
    product_total: float | None
    low_frequency_objective: float | None
    proxy_db: float | None


class CrossoverNotes(BaseModel):
    """房間的交接頻率、上限截斷旗標，以及殘響可估頻帶數。"""
    model_config = _FROZEN
    schroeder_frequency_hz: float | None
    capped_by_upper_limit: bool
    reverberation_band_count: int


class FloorBreach(BaseModel):
    """正式評分淘汰時踩到的一條硬底線（#1795）：原因代碼、最差值、上限、單位、哪兩支聲道、哪個座位。
    只有聲道匹配四條帶數字；其他原因只有代碼，數字那幾格是空的。"""
    model_config = _FROZEN
    reason: str = Field(min_length=1)
    worst: float | None = None
    limit: float | None = None
    unit: str | None = None
    roles: tuple[str, str] | None = None
    receiver_id: str | None = None


class SixComparison(BaseModel):
    """一套材料的替身誤差、實作差及兩邊逐類值；正差為完整較高或 JAX 較高。

    ``floor_breaches`` 是正式評分踩到的硬底線：空的＝沒有踩到，None＝這份舊檔沒存（#1795 之前，不代表沒超線）。
    實作差只比同一把尺的五類：低頻那一格記空值，總差是五類差照登記簿類權重加總（#1986）。在那之前存的檔六類都有值。
    """
    model_config = _FROZEN
    reduced: SixScores
    full: SixScores
    surrogate_difference: float | None
    numpy_categories: Categories
    numpy_total: float | None
    numpy_unavailable_reason: str | None
    implementation_difference: float | None
    implementation_categories: Categories
    crossover: CrossoverNotes
    floor_breaches: tuple[FloorBreach, ...] | None = Field(default=None, exclude_if=lambda value: value is None)


class SixImprovement(BaseModel):
    """同一定義的原牆減終點，替身、完整與 numpy 各自相減。"""
    model_config = _FROZEN
    reduced: SixScores
    full: SixScores
    numpy_categories: Categories
    numpy_total: float | None


class EndpointSix(BaseModel):
    """v5 必填的終點、原牆基準與改善三組數。"""
    model_config = _FROZEN
    search_range_hz: tuple[float, float]
    product_range_hz: tuple[float, float]
    endpoint: SixComparison
    baseline: SixComparison
    improvement: SixImprovement


class ScoringContext(NamedTuple):
    scheme: Scheme
    constants: SixCategoryConstants
    capabilities: CapabilityTable
    directivity: DirectivityDefaults
    program_fingerprint: str
    physics_identity: str
    engine_commit: str


def scoring_context(scheme: Scheme, model: ReducedModel, purpose: str, *, capabilities: CapabilityTable,
                    directivity: DirectivityDefaults, capabilities_path: Path, engine_commit: str | None) -> ScoringContext:
    """沿搜尋的聲源序、目的與逐對輸入建六類常數；全程保持雙精度。"""
    configure_calculation_jax()
    channels = {channel.speaker_id: channel for channel in scheme.channel_group.channels}
    group = scheme.channel_group.model_copy(update={'channels': tuple(channels[name] for name in model.source_names)})
    scored = scheme.model_copy(update={'purpose': purpose, 'channel_group': group})
    _, pairs = checked_scheme_inputs(scored, capabilities=capabilities, directivity=directivity)
    constants = build_constants(scored, pair_inputs={key: value[1] for key, value in pairs.items()},
                                quality_targets_path=config_path('quality_targets.toml'))
    require_matching_sources(model, constants.source_ids)
    require_matching_frequencies(model, model.frequencies_hz, constants.fem_frequencies_hz)
    return ScoringContext(scored, constants, capabilities, directivity,
        calculation_fingerprint(capabilities_path=capabilities_path),
        physics_identity(capabilities=capabilities, directivity=directivity), engine_commit or '未記錄')


def _finite(value: float) -> float | None:
    return value if np.isfinite(value) else None


def _categories(values: tuple[float | None, ...]) -> Categories:
    a, b, c, d, e, f = values
    return a, b, c, d, e, f


def _reading(arrays: SixCategoryArrays, pressure: NDArray[np.complex128], c: SixCategoryConstants) -> SixScores:
    low = gradient_objective_from_pressures(c.objective(), jnp.asarray(pressure, dtype=jnp.complex128))
    return SixScores(categories=_categories(tuple(_finite(float(v)) for v in arrays[:6])),
        objective_total=_finite(float(arrays.objective_total)), product_total=_finite(float(arrays.product_total)),
        low_frequency_objective=_finite(float(arrays.low_frequency_objective)), proxy_db=_finite(float(low.big_peak_proxy_db)))


def _notes(arrays: SixCategoryArrays) -> CrossoverNotes:
    return CrossoverNotes(schroeder_frequency_hz=_finite(float(arrays.schroeder_frequency_hz)),
        capped_by_upper_limit=bool(arrays.capped_by_upper_limit), reverberation_band_count=int(arrays.reverberation_band_count))


class NumpyScores(NamedTuple):
    """正式評分的逐類代價、總分（沒進排名是 None）、沒進排名的原因（狀態: 代碼）、踩到的硬底線。"""
    categories: Categories
    total: float | None
    unavailable_reason: str | None
    floor_breaches: tuple[FloorBreach, ...] = ()


def _floor_breach(reason: EliminationReason, evaluations: tuple[CategoryEvaluation, ...], purpose: QualityPurpose) -> FloorBreach:
    """一條淘汰原因配上它的最差值與上限：最差值取各聲道對裡最大的那一個，上限只讀登記簿、不在這裡另寫。"""
    metric = _CHANNEL_FLOORS.get(reason)
    payload = next((item.payload for item in evaluations if isinstance(item.payload, ChannelMatchingPayload)), None)
    if metric is None or payload is None:
        return FloorBreach(reason=reason.value)
    target = purpose.entry(f'channel_matching.{metric}_worst')
    if not isinstance(target, TargetEntry) or isinstance(target.value, tuple):
        raise TypeError(f'{target.key} 不是單一數字的品質目標')
    pair, worst = max(((pair, summary) for pair in payload.aggregates if (summary := getattr(pair, metric)) is not None),
                      key=lambda found: float(found[1].worst_absolute_difference))
    return FloorBreach(reason=reason.value, worst=worst.worst_absolute_difference, limit=target.value, unit=target.unit,
                       roles=(pair.left_role, pair.right_role), receiver_id=worst.worst_receiver_id)


def numpy_scores(context: ScoringContext, scheme: Scheme, pressure: NDArray[np.complex128]) -> NumpyScores:
    """既有完整聲壓的能量按 ROM 聲源序注入；總分只讀正式排名可排名列。"""
    energy = np.abs(pressure) ** 2
    injected = {(channel.speaker_id, point.receiver_id): tuple(float(v) for v in energy[:, s, r])
        for s, channel in enumerate(context.scheme.channel_group.channels) for r, point in enumerate(scheme.receiver_set.points)}
    result = run_scheme(scheme, capabilities=context.capabilities, directivity=context.directivity,
        quality_targets_path=config_path('quality_targets.toml'), engine_commit=context.engine_commit,
        program_fingerprint=context.program_fingerprint, physics_identity=context.physics_identity,
        run_date=date.today(), fem_energies=injected)
    quality = load_quality_targets(config_path('quality_targets.toml'))
    ranked = compare_results((result,), quality_targets=quality, run_date=date.today())
    rows = tuple(row for row in ranked.rankable if row.candidate_id == result.scheme.scheme_id)
    if rows:
        values = {line.identity.category.value: line.category_cost for line in rows[0].categories}
        return NumpyScores(_categories(tuple(values.get(name) for name in CATEGORY_NAMES)), rows[0].total_cost, None)
    eliminated = tuple(row for row in ranked.eliminated if row.candidate_id == result.scheme.scheme_id)
    unranked = tuple(row.evaluations for row in eliminated) + tuple(
        row.evaluations for row in ranked.not_evaluated if row.candidate_id == result.scheme.scheme_id)
    evaluations = next(iter(unranked), result.candidate.evaluations)
    partial = {item.category.value: None if item.category_cost is None else item.category_cost.value for item in evaluations}
    categories = _categories(tuple(partial.get(name) for name in CATEGORY_NAMES))
    status = ranked.status_of(result.scheme.scheme_id).value
    reasons = ','.join(code.value for item in result.candidate.evaluations for code in item.reason_codes)
    breaches = tuple(_floor_breach(reason, row.evaluations, quality.purpose(result.scheme.purpose))
                     for row in eliminated for reason in row.reasons)
    return NumpyScores(categories, None, status + (': ' + reasons if reasons else ''), breaches)


def baseline_impedances(designs: tuple[SurfaceDesign, ...], c: SixCategoryConstants, *,
                        model: ReducedModel) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
    """無梯度原牆沿產品材料入口求四路；實測表的晚期吸音照產品入口逐頻分流（constant_absorption_mask）。"""
    air, ranges = construction_environment(density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s)
    materials: list[SurfaceMaterial] = []
    for design in designs:
        material = design_template_material(design) if design.material is not None else design.kept_material
        if material is None:
            raise ValueError(f'原牆 {design.surface_id} 沒有材料')
        materials.append(material)
    def impedance(material: SurfaceMaterial, axis: np.ndarray, angles: np.ndarray | None = None) -> jax.Array:
        frequencies = jnp.asarray(axis, dtype=jnp.float64)
        incidence = None if angles is None else jnp.asarray(angles, dtype=jnp.float64)
        def calculate() -> jax.Array:
            if incidence is None:
                return surface_impedance(material, frequencies, air=air, ranges=ranges)[0]
            return surface_impedance_at_angles(material, frequencies, incidence, air=air, ranges=ranges)[0]
        return impedance_at_angles_or_empty(frequencies, incidence, calculate)
    fem = jnp.stack([impedance(m, c.fem_frequencies_hz) for m in materials])
    normal = jnp.stack([impedance(m, c.frequencies_hz) for m in materials])
    early = jnp.concatenate([impedance(m, c.frequencies_hz, c.angles_deg[int(a):int(b)])
        for m, a, b in zip(materials, c.angle_offsets[:-1], c.angle_offsets[1:], strict=True)], axis=1)
    paris = jnp.stack([impedance(m, c.union_frequencies_hz, c.paris_angles_deg) for m in materials])
    return (fem, normal, early, paris), jnp.asarray(constant_absorption_mask(materials, c.union_frequencies_hz))


def _difference(base: float | None, end: float | None) -> float | None:
    return None if base is None or end is None else base - end


def _same_ruler_differences(full: SixScores, numpy_categories: Categories, numpy_total: float | None,
                            weights: NDArray[np.float64]) -> tuple[Categories, float | None]:
    """JAX 減 numpy：逐類差（低頻兩邊的尺不同，記空值）與其餘五類照類權重加總的差；任一邊沒有總分就不給總差。"""
    each = tuple(None if index == _DIFFERENT_RULER else _difference(jax_cost, reference)
                 for index, (jax_cost, reference) in enumerate(zip(full.categories, numpy_categories, strict=True)))
    parts = [float(weight) * value for weight, value in zip(weights, each, strict=True) if value is not None]
    complete = full.product_total is not None and numpy_total is not None and len(parts) == len(each) - 1
    return _categories(each), math.fsum(parts) if complete else None


def score_comparison(context: ScoringContext, model: ReducedModel, designs: tuple[SurfaceDesign, ...],
                     theta: NDArray[np.float64], full: NDArray[np.complex128],
                     reduced: NDArray[np.complex128] | None, material_scheme: Scheme) -> SixComparison:
    """四路阻抗同一 θ 共用；交接頻率只依阻抗，替身與完整恆相等，故只記一份。評分固定 CPU 雙精度。"""
    configure_calculation_jax()
    if jnp.asarray(theta, dtype=jnp.float64).dtype != np.dtype(np.float64):
        raise ValueError('六類終點評分需要中央處理器雙精度')
    # 換材料連散射一起換；新材料沒帶就退回牆值或產品預設，原牆那一側照舊。
    corners = scheme_corner_scattering(context.scheme)
    c = design_scattering(designs, context.constants, scattering_by_wall=context.scheme.scene.scattering_by_wall,
                          corner_walls=corners.walls, inherited_corners=corners.inherited)
    air, ranges = construction_environment(density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s)
    if reduced is None:
        impedances, flags = baseline_impedances(designs, c, model=model)
    else:
        impedances = impedance_function(designs, c, air=air, ranges=ranges)(jnp.asarray(theta, dtype=jnp.float64), c)
        flags = jnp.asarray(constant_absorption_mask(design_materials(designs), c.union_frequencies_hz))
    if reduced is None:
        rows = np.asarray(impedances[0])
        reduced_rows = []
        for index, frequency in enumerate(model.frequencies_hz):
            k2, coefficients = system_coefficients(frequency, dict(zip(model.patch_keys, rows[:, index], strict=True)),
                density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s, patch_keys=model.patch_keys)
            reduced_rows.append(evaluate_reduced(model.matrices, k2, coefficients, model.fixed_coefficients_at(frequency)))
        reduced = np.asarray(reduced_rows)
    cpu = jax.local_devices(backend="cpu")[0]
    z_fem, z_normal, z_early, z_paris = (jax.device_put(jnp.asarray(z, dtype=jnp.complex128), device=cpu) for z in impedances)
    scoring_flags = jax.device_put(flags, device=cpu)
    def evaluate(pressure: NDArray[np.complex128]) -> SixCategoryArrays:
        p = jax.device_put(jnp.asarray(pressure.transpose(1, 2, 0), dtype=jnp.complex128), device=cpu)
        return six_category_costs(c, z_fem, z_normal, z_early, z_paris, p, scoring_flags)
    reduced_arrays, full_arrays = evaluate(reduced), evaluate(full)
    reduced_scores, full_scores = _reading(reduced_arrays, reduced, c), _reading(full_arrays, full, c)
    numpy_categories, numpy_total, unavailable, breaches = numpy_scores(context, material_scheme, full)
    differences, difference = _same_ruler_differences(full_scores, numpy_categories, numpy_total, c.category_weights)
    return SixComparison(reduced=reduced_scores, full=full_scores,
        surrogate_difference=_difference(full_scores.objective_total, reduced_scores.objective_total),
        numpy_categories=numpy_categories, numpy_total=numpy_total, numpy_unavailable_reason=unavailable,
        implementation_difference=difference,
        implementation_categories=differences,
        crossover=_notes(full_arrays), floor_breaches=breaches)


def _score_improvement(base: SixScores, end: SixScores) -> SixScores:
    return SixScores(categories=_categories(tuple(_difference(b, e) for b, e in zip(base.categories, end.categories, strict=True))),
        objective_total=_difference(base.objective_total, end.objective_total), product_total=_difference(base.product_total, end.product_total),
        low_frequency_objective=_difference(base.low_frequency_objective, end.low_frequency_objective), proxy_db=_difference(base.proxy_db, end.proxy_db))


def six_improvement(base: SixComparison, end: SixComparison) -> SixImprovement:
    """逐類與兩種總分均為基準減終點，不把 J 與產品定義交叉比較。"""
    return SixImprovement(reduced=_score_improvement(base.reduced, end.reduced), full=_score_improvement(base.full, end.full),
        numpy_categories=_categories(tuple(_difference(b, e) for b, e in zip(base.numpy_categories, end.numpy_categories, strict=True))),
        numpy_total=_difference(base.numpy_total, end.numpy_total))


def score_endpoint(context: ScoringContext, model: ReducedModel, designs: tuple[SurfaceDesign, ...],
                   theta: NDArray[np.float64], full: NDArray[np.complex128], reduced: NDArray[np.complex128],
                   original_designs: tuple[SurfaceDesign, ...], baseline: NDArray[np.complex128], exported: Scheme) -> EndpointSix:
    """兩套既有完整聲壓各評一次三組數，原牆減終點另記；不求完整解。"""
    material_scheme = context.scheme.model_copy(update={'scene': exported.scene})
    end = score_comparison(context, model, designs, theta, full, reduced, material_scheme)
    base = score_comparison(context, model, original_designs, np.empty(0, dtype=np.float64), baseline, None, context.scheme)
    quality = load_quality_targets(config_path('quality_targets.toml'))
    return EndpointSix(search_range_hz=gradient_objective_settings(quality, context.scheme.purpose).stage_one.scored_range_hz,
        product_range_hz=stage_one_score_settings(quality, context.scheme.purpose).scored_range_hz,
        endpoint=end, baseline=base, improvement=six_improvement(base, end))
