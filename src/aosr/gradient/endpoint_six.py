"""六類終點的三組數；只消費既有聲壓，不求解完整模型。"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.capabilities import CapabilityTable
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient.boundary import scheme_corner_scattering
from aosr.gradient.material_gradient import SurfaceDesign
from aosr.gradient.impedance_angles import impedance_at_angles_or_empty
from aosr.gradient.surrogate_guard import require_matching_frequencies, require_matching_sources
from aosr.gradient.six_category_chain import design_materials, design_scattering, impedance_function
from aosr.gradient.material_gradient import design_template_material
from aosr.materials.construction import surface_impedance, surface_impedance_at_angles
from aosr.materials.construction_models import SurfaceMaterial
from aosr.reporting.compare import compare_results
from aosr.scoring.low_frequency_three_axis_settings import three_axis_settings
from aosr.physics.fem_reduced import ReducedModel, evaluate_reduced, system_coefficients
from aosr.reporting.pipeline import run_scheme
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.runtime import configure_calculation_jax
from aosr.scoring.six_category_jax import (
    CATEGORY_NAMES as CATEGORY_NAMES, SixCategoryArrays, SixCategoryConstants, build_constants, constant_absorption_mask, six_category_costs,
)

_FROZEN = ConfigDict(frozen=True, extra='forbid', allow_inf_nan=False)
type Categories = tuple[float | None, float | None, float | None, float | None, float | None, float | None]
type LowFrequencyAxes = tuple[float | None, float | None, float | None]


class SixScores(BaseModel):
    """產品六類、搜尋 J、產品合分與低頻三軸代價（低段、中段、座位）；不可估明記空值。

    v6 起搜尋跟正式評分同一把低頻尺（#2142）：``objective_total`` 與 ``product_total`` 同一個值、三軸相加就是低頻那一類。
    v5 是舊低頻尺：沒有三軸，另記含代理的低頻搜尋目標與代理（不可估時檔裡寫空值）。兩把尺的欄位互斥，混著就拒收。"""
    model_config = _FROZEN
    categories: Categories
    objective_total: float | None
    product_total: float | None
    low_frequency_axes: LowFrequencyAxes | None = Field(default=None, exclude_if=lambda value: value is None)
    low_frequency_objective: float | None = Field(default=None, exclude_if=lambda value: value is None)
    proxy_db: float | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode='after')
    def _one_ruler(self) -> Self:
        old = {'low_frequency_objective', 'proxy_db'} & self.model_fields_set
        if self.low_frequency_axes is None:
            if len(old) != 2:
                raise ValueError('新舊兩把低頻尺的欄位只能有一套：沒有三軸就要有舊尺的低頻目標與代理')
        elif old or self.objective_total != self.product_total:
            raise ValueError('新舊兩把低頻尺的欄位只能有一套：有三軸就不准有舊尺的低頻目標與代理，而且兩個總分要相等')
        return self


class CrossoverNotes(BaseModel):
    """房間的交接頻率、上限截斷旗標，以及殘響可估頻帶數。"""
    model_config = _FROZEN
    schroeder_frequency_hz: float | None
    capped_by_upper_limit: bool
    reverberation_band_count: int


class SixComparison(BaseModel):
    """一套材料的替身誤差、實作差及兩邊逐類值；正差為完整較高或 JAX 較高。

    實作差六類與總分都真的相減（#2142 起兩邊同一把低頻尺）；v5 裡 #1986 之後存的檔，低頻那一格是空值、總差只算其餘五類。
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


class SixImprovement(BaseModel):
    """同一定義的原牆減終點，替身、完整與 numpy 各自相減。"""
    model_config = _FROZEN
    reduced: SixScores
    full: SixScores
    numpy_categories: Categories
    numpy_total: float | None


class EndpointSix(BaseModel):
    """v5 起必填的終點、原牆基準與改善三組數；是哪一把低頻尺看有沒有三軸（:meth:`same_ruler`）。"""
    model_config = _FROZEN
    search_range_hz: tuple[float, float]
    product_range_hz: tuple[float, float]
    endpoint: SixComparison
    baseline: SixComparison
    improvement: SixImprovement

    def same_ruler(self) -> bool:
        """搜尋跟正式評分是不是同一把低頻尺；六組分數要全有三軸或全沒有，混著就報錯。"""
        scores = (self.endpoint.reduced, self.endpoint.full, self.baseline.reduced, self.baseline.full,
                  self.improvement.reduced, self.improvement.full)
        present = {item.low_frequency_axes is not None for item in scores}
        if len(present) != 1:
            raise ValueError('六類終點的低頻三軸要全有或全沒有：兩把低頻尺不能混在同一份')
        return present.pop()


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


def _reading(arrays: SixCategoryArrays) -> SixScores:
    low, mid, seat = (_finite(float(value)) for value in arrays.low_frequency_axes)
    return SixScores(categories=_categories(tuple(_finite(float(v)) for v in arrays[:6])),
        objective_total=_finite(float(arrays.objective_total)), product_total=_finite(float(arrays.product_total)),
        low_frequency_axes=(low, mid, seat))


def _notes(arrays: SixCategoryArrays) -> CrossoverNotes:
    return CrossoverNotes(schroeder_frequency_hz=_finite(float(arrays.schroeder_frequency_hz)),
        capped_by_upper_limit=bool(arrays.capped_by_upper_limit), reverberation_band_count=int(arrays.reverberation_band_count))


def numpy_scores(context: ScoringContext, scheme: Scheme, pressure: NDArray[np.complex128]) -> tuple[Categories, float | None, str | None]:
    """既有完整聲壓的能量按 ROM 聲源序注入；總分只讀正式排名可排名列。"""
    energy = np.abs(pressure) ** 2
    injected = {(channel.speaker_id, point.receiver_id): tuple(float(v) for v in energy[:, s, r])
        for s, channel in enumerate(context.scheme.channel_group.channels) for r, point in enumerate(scheme.receiver_set.points)}
    result = run_scheme(scheme, capabilities=context.capabilities, directivity=context.directivity,
        quality_targets_path=config_path('quality_targets.toml'), engine_commit=context.engine_commit,
        program_fingerprint=context.program_fingerprint, physics_identity=context.physics_identity,
        run_date=date.today(), fem_energies=injected)
    ranked = compare_results((result,), quality_targets=load_quality_targets(config_path('quality_targets.toml')),
                             run_date=date.today())
    rows = tuple(row for row in ranked.rankable if row.candidate_id == result.scheme.scheme_id)
    if rows:
        values = {line.identity.category.value: line.category_cost for line in rows[0].categories}
        return _categories(tuple(values.get(name) for name in CATEGORY_NAMES)), rows[0].total_cost, None
    unranked = tuple(row.evaluations for row in ranked.eliminated if row.candidate_id == result.scheme.scheme_id) + tuple(
        row.evaluations for row in ranked.not_evaluated if row.candidate_id == result.scheme.scheme_id)
    evaluations = next(iter(unranked), result.candidate.evaluations)
    partial = {item.category.value: None if item.category_cost is None else item.category_cost.value for item in evaluations}
    categories = _categories(tuple(partial.get(name) for name in CATEGORY_NAMES))
    status = ranked.status_of(result.scheme.scheme_id).value
    reasons = ','.join(code.value for item in result.candidate.evaluations for code in item.reason_codes)
    return categories, None, status + (': ' + reasons if reasons else '')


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
    reduced_scores, full_scores = _reading(reduced_arrays), _reading(full_arrays)
    numpy_categories, numpy_total, unavailable = numpy_scores(context, material_scheme, full)
    return SixComparison(reduced=reduced_scores, full=full_scores,
        surrogate_difference=_difference(full_scores.objective_total, reduced_scores.objective_total),
        numpy_categories=numpy_categories, numpy_total=numpy_total, numpy_unavailable_reason=unavailable,
        implementation_difference=_difference(full_scores.product_total, numpy_total),
        implementation_categories=_categories(tuple(
            _difference(jax_cost, reference) for jax_cost, reference in zip(full_scores.categories, numpy_categories, strict=True))),
        crossover=_notes(full_arrays))


def _score_improvement(base: SixScores, end: SixScores) -> SixScores:
    if base.low_frequency_axes is None or end.low_frequency_axes is None:
        raise ValueError('改善只算同一把低頻尺的分數，舊尺的終點不重算')
    low, mid, seat = (_difference(b, e) for b, e in zip(base.low_frequency_axes, end.low_frequency_axes, strict=True))
    return SixScores(categories=_categories(tuple(_difference(b, e) for b, e in zip(base.categories, end.categories, strict=True))),
        objective_total=_difference(base.objective_total, end.objective_total), product_total=_difference(base.product_total, end.product_total),
        low_frequency_axes=(low, mid, seat))


def six_improvement(base: SixComparison, end: SixComparison) -> SixImprovement:
    """逐類與總分均為基準減終點；正數是終點比原牆好。"""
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
    measure = three_axis_settings(load_quality_targets(config_path('quality_targets.toml')), context.scheme.purpose).measure
    bands = (measure.low_band_hz, measure.mid_band_hz, measure.seat_range_hz)
    scored = (min(lower for lower, _ in bands), max(upper for _, upper in bands))  # 搜尋與正式評分同一把尺、同一段
    return EndpointSix(search_range_hz=scored, product_range_hz=scored,
        endpoint=end, baseline=base, improvement=six_improvement(base, end))
