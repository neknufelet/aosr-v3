"""固定幾何的六類 JAX（可微陣列）組裝；不接材料參數、替身或搜尋。

常數只在 CPU 雙精度準備一次，扁平到每欄都可 np.asarray 後雜湊；用閉包交進 jit。
阻抗順序是 patch_ids；斜入射為 (F, sum(A_patch))，晚期為 (N,F_union,A_paris)。
共六個輸入：四路阻抗、聲壓 (聲源,座位,F_fem)、constant_material 布林 (N,)；有實測表時是逐頻 (N,F_union)。
垂直入射阻抗分別為 (N,F_fem)、(N,F_report)。
product_total 用第一階段常數；objective_total 的低頻項原樣呼叫既有含代理入口。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from aosr.physics import amplitude_jax as amplitude
from aosr.physics import geometric_early_jax as early
from aosr.physics.crossover_jax import eyring_t60_arrays, schroeder_frequency_arrays, crossover_weights_arrays, stitched_energy_arrays
from aosr.physics.late_decay_jax import LateDecayGeometry, late_decay_arrays
from aosr.physics.late_energy_jax import LateEnergyGeometry, ZonedLateEnergyGeometry
from aosr.physics.late_family_jax import constant_absorption_arrays, paris_absorption_arrays, late_family_arrays
from aosr.physics.reflection_energy_jax import reflection_path_energy
from aosr.scoring._six_category_constants import CATEGORY_NAMES as CATEGORY_NAMES, PLAN_ONLY_FIELDS as PLAN_ONLY_FIELDS, SixCategoryConstants as SixCategoryConstants
from aosr.scoring._six_category_build import build_constants as build_constants
from aosr.scoring._six_category_build import constant_absorption_mask as constant_absorption_mask, constant_material_flags as constant_material_flags
from aosr.scoring.gradient_objective_jax import gradient_objective_from_pressures
from aosr.scoring.reflections_jax import ReflectionGeometry, reflection_cost_arrays, primary_category_cost
from aosr.scoring.reverberation_cost_jax import reverberation_cost_arrays, reverberation_eligible
from aosr.scoring.stage_one_objective_jax import objective_from_pressures
from aosr.scoring.timbre_cost_jax import cost_arrays


class SixCategoryArrays(NamedTuple):
    """六類產品代價／旗標，搜尋低頻原值、兩種合分，另保留衰減與交接診斷。"""

    timbre_cost: jax.Array
    listening_cost: jax.Array
    reflections_cost: jax.Array
    reverberation_cost: jax.Array
    matching_cost: jax.Array
    low_frequency_cost: jax.Array
    timbre_valid: jax.Array
    listening_valid: jax.Array
    reflections_valid: jax.Array
    reverberation_valid: jax.Array
    matching_valid: jax.Array
    low_frequency_valid: jax.Array
    low_frequency_objective: jax.Array
    product_total: jax.Array
    objective_total: jax.Array
    reverberation_band_count: jax.Array
    reverberation_pair_count: jax.Array
    schroeder_frequency_hz: jax.Array
    capped_by_upper_limit: jax.Array
    # #1468 六乙 6-25：聲道匹配最差值超硬底線（CPU 排名會淘汰）另立旗標；代價與合分照算，
    # 不把整個方案變 NaN，否則起點超線的搜尋開跑即當、也沒有梯度可往外走。
    matching_floor_breached: jax.Array


def path_table(c: SixCategoryConstants, index: int) -> amplitude.PathTable:
    start, end = (int(v) for v in c.path_offsets[index:index+2])
    # 整面固定斜牆（非長方形房間）接在設計面片後面，每片的角表另外放（長方體是空的）。
    angles = _segments(c.angles_deg, c.angle_offsets)+_segments(c.fixed_angles_deg, c.fixed_angle_offsets)
    cosines = _segments(c.cosines, c.angle_offsets)+_segments(c.fixed_cosines, c.fixed_angle_offsets)
    return amplitude.PathTable(c.frequencies_hz, c.order[start:end], c.dist_m[start:end], c.delay_s[start:end],
        c.bounce_wall[start:end], c.bounce_cos[start:end], c.bounce_mask[start:end], c.inverse_distance[start:end],
        c.phase[start:end], c.path_patch_ids(), c.bounce_patch[start:end], c.bounce_angle[start:end], cosines, angles)


def _segments(values: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, ...]:
    """一維陣列照每片的起訖切段。"""
    return tuple(values[int(a):int(b)] for a, b in zip(offsets[:-1], offsets[1:], strict=True))


def _fixed_count(c: SixCategoryConstants) -> int:
    """斜牆幾片；長方體是 0（每一段都跳過，算式逐位照舊）。"""
    return int(np.asarray(c.fixed_patch_ids).size)


def geometric_early_table(c: SixCategoryConstants) -> early.GeometricEarlyTable:
    count = c.direct_distances_m.size
    pairs = []
    for index in range(count):
        start, end = (int(v) for v in c.path_offsets[index:index+2])
        pairs.append(early.EarlyPairTable(path_table(c, index), c.directivity[start:end], c.furniture_pressure[index]))
    shape = (*c.direct_distances_m.shape, len(c.frequencies_hz))
    return early.GeometricEarlyTable(tuple(pairs), shape, c.patch_areas_m2, float(c.rho_c), int(c.reflection_order_k))


def _late(c: SixCategoryConstants, z: jax.Array, scattering: jax.Array, constant_material: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    constant = constant_absorption_arrays(z[..., 0], float(c.rho_c))
    angles = jnp.asarray(c.paris_angles_deg, dtype=z.real.dtype)
    # 正式角度生成器同一個 dtype 護欄：double 的 90 度前一格轉 single 會捨成 90。
    edge = jnp.nextafter(jnp.asarray(90., dtype=z.real.dtype), jnp.asarray(0., dtype=z.real.dtype))
    angles = jnp.minimum(angles, edge)
    paris = paris_absorption_arrays(z, angles, float(c.rho_c))
    # (N,) 是整列同一個入口（逐位照舊）；(N, F_union) 是實測表的表內／表外逐頻分流（constant_absorption_mask）。
    mask = constant_material[:, None] if constant_material.ndim == 1 else constant_material
    alpha = jnp.where(mask, constant.values, paris.values)
    if _fixed_count(c):
        alpha = jnp.concatenate((alpha, jnp.asarray(c.fixed_late_alpha, dtype=alpha.dtype)), axis=0)
    geometry = ZonedLateEnergyGeometry(LateEnergyGeometry(c.form_factors, c.late_patch_areas, c.late_wall_index, c.wall_areas),
                                      c.patch_weights, c.wall_weights)
    s = jnp.zeros(len(c.union_frequencies_hz), dtype=z.real.dtype).at[jnp.asarray(c.report_indices)].set(scattering)
    result = late_family_arrays(geometry, alpha, s, max_order=int(c.reflection_order_k),
        air_absorption_fraction=jnp.asarray(c.air_absorption_fraction, dtype=z.real.dtype),
        furniture_absorption_area_m2=jnp.asarray(c.furniture_absorption_area_m2, dtype=z.real.dtype) if bool(c.has_furniture) else None)
    return result.late_share_energy[jnp.asarray(c.report_indices)], result.alpha_by_wall, result.alpha_by_patch


def _reflections(c: SixCategoryConstants, rows: tuple[jax.Array, ...], scattering: jax.Array) -> jax.Array:
    channels = []
    offset = 0
    for channel, index in enumerate(c.primary_pair_indices):
        table = path_table(c, int(index))
        start, end = (int(v) for v in c.path_offsets[int(index):int(index)+2])
        z = amplitude.bounce_impedances_by_patch(table, rows)
        energy = reflection_path_energy(table, z, scattering, float(c.rho_c), jnp.asarray(c.directivity[start:end]))
        rows_here = slice(offset, offset + table.path_count)
        geometry = ReflectionGeometry(
            paths=table, zone_mask=c.reflection_zone_mask[:, rows_here], time_weight=c.reflection_time_weight[rows_here],
            frequency_weights=c.reflection_frequency_weights, thresholds_db=c.reflection_thresholds_db,
            zone_weights=c.reflection_zone_weights, worse_reference_db=float(c.reflection_worse_reference_db),
            frequency_coverage=True)
        channels.append(reflection_cost_arrays(geometry, energy.energy, jnp.asarray(c.reflection_coverage[channel]),
                                               c.reflection_furniture_excess_db[channel]).channel_cost)
        offset += table.path_count
    return primary_category_cost(jnp.stack(channels))


def _reverberation(c: SixCategoryConstants, patches: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    decay = late_decay_arrays(LateDecayGeometry(c.form_factors, c.late_patch_areas, float(c.collision_frequency_hz)),
                              patches[:, jnp.asarray(c.decay_indices)])
    mask = jnp.asarray(c.decay_band_mask)
    valid = jnp.all(~mask | decay.valid, axis=1) & jnp.any(mask, axis=1)
    safe_t20 = jnp.where(decay.valid, decay.t20_s, 0.0)
    means = jnp.sum(jnp.where(mask, safe_t20, 0.0), axis=1)/jnp.maximum(jnp.sum(mask, axis=1), 1)
    result = reverberation_cost_arrays(c.reverb(), means, ~valid)
    # 三條排名資格沒過（例如關鍵帶 125 Hz 衰減不夠深）跟 CPU 排名一樣判不可估：類代價 NaN，兩種合分跟著 NaN（6-24）。
    eligible = reverberation_eligible(c.reverb_eligibility(), result.unavailable_bands)
    return jnp.where(eligible, result.category_cost, jnp.nan), result.band_count, result.pair_count


def category_totals(costs: jax.Array, valid: jax.Array, low_frequency_objective: jax.Array,
                    weights: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """雙層遮罩：先替掉不可用類再乘權重，最後才標 NaN；單獨可驗每一類旗標。"""
    safe = jnp.where(valid, costs, 0.0)
    product = jnp.sum(weights*safe)
    objective = jnp.sum(weights[:-1]*safe[:-1])+weights[-1]*jnp.where(valid[-1], low_frequency_objective, 0.0)
    return (jnp.where(valid, costs, jnp.nan), jnp.where(jnp.all(valid), product, jnp.nan),
            jnp.where(jnp.all(valid), objective, jnp.nan))


def six_category_costs(c: SixCategoryConstants, impedance_fem: jax.Array, impedance_normal: jax.Array,
                       impedance_early: jax.Array, impedance_paris: jax.Array, fem_pressures: jax.Array,
                       constant_material: jax.Array) -> SixCategoryArrays:
    """五個數值輸入須由呼叫端統一精度；constant_material 只有 ConstantImpedance（固定阻抗）時 True。

    貼構造或 MountedOnWall（原牆上貼構造）由呼叫端傳 False，採 Paris 積分；旗標可隨設計變。
    裸實測表（MeasuredImpedance）照產品入口逐頻分流：傳 (N, F_union)（constant_absorption_mask），表內 True、表外 False。
    輸入順序必須照 c.patch_ids（這裡只守旗標長度，無法檢查材料身分）。
    旗標 True 的面片，impedance_paris[n,:,0] 必須是真 Z，且該面片整列阻抗有限。
    任一類無效則兩種合分 NaN。
    """
    def low_frequency(pressures: jax.Array) -> jax.Array:
        return gradient_objective_from_pressures(c.objective(), pressures).objective_total
    return _six_category_costs(c, impedance_fem, impedance_normal, impedance_early, impedance_paris,
                               fem_pressures, constant_material, low_frequency=low_frequency)


def _six_category_costs(c: SixCategoryConstants, impedance_fem: jax.Array, impedance_normal: jax.Array,
                       impedance_early: jax.Array, impedance_paris: jax.Array, fem_pressures: jax.Array,
                       constant_material: jax.Array, *, low_frequency: Callable[[jax.Array], jax.Array]) -> SixCategoryArrays:
    """共用本體；低頻函式接收安全聲壓 (F,S,L)，也可傳回呼叫端已算好的低頻值。

    預算低頻可來自未替換聲壓；無效聲壓仍將 J 標 NaN（梯度可非有限）而判不可估，安全替換不改有效點的微分。
    """
    if (constant_material.shape not in ((len(c.patch_ids),), (len(c.patch_ids), len(c.union_frequencies_hz)))
            or constant_material.dtype != jnp.bool_):
        raise ValueError("constant_material 必須是逐面片的布林 (N,) 陣列，或實測表逐頻分流的 (N, F_union)")
    rows = tuple(impedance_early[:, int(a):int(b)] for a, b in zip(c.angle_offsets[:-1], c.angle_offsets[1:], strict=True))
    normal = impedance_normal
    if _fixed_count(c):
        # 精度跟呼叫端走；阻抗是複數，實數輸入就升成同精度的複數，不丟虛部。
        fixed = jnp.asarray(c.fixed_normal, dtype=jnp.result_type(impedance_normal.dtype, jnp.complex64))
        early_dtype = jnp.result_type(impedance_early.dtype, jnp.complex64)
        fixed_early = jnp.asarray(c.fixed_early, dtype=early_dtype)
        rows = rows+tuple(fixed_early[:, int(a):int(b)] for a, b in zip(c.fixed_angle_offsets[:-1], c.fixed_angle_offsets[1:], strict=True))
        normal = jnp.concatenate((impedance_normal, fixed), axis=0)
    table = geometric_early_table(c)
    scattering_by_patch = jnp.asarray(c.scattering_by_patch)
    geo = early.solve_geometric_early(table, rows, normal, scattering_by_patch)
    scattering = geo.scattering[0, 0]
    late, walls, patches = _late(c, impedance_paris, scattering, constant_material)
    t60 = eyring_t60_arrays(c.wall_areas, float(c.volume_m3), walls[:, jnp.asarray(c.midband_indices)])
    fs = schroeder_frequency_arrays(float(c.volume_m3), t60.values)
    weights = crossover_weights_arrays(jnp.asarray(c.frequencies_hz, dtype=impedance_normal.real.dtype), fs.values)
    geometric = geo.direct_energy+geo.reflected_energy+geo.interference_energy+late[None, None, :]*jnp.asarray(c.source_power_ratio, dtype=late.dtype)[:, None, :]
    energy = jnp.abs(fem_pressures)**2
    padded = jnp.pad(energy, ((0, 0), (0, 0), (0, len(c.frequencies_hz)-len(c.fem_frequencies_hz))), constant_values=jnp.nan)
    stitched = stitched_energy_arrays(weights, padded, geometric)
    timbre = cost_arrays(c.timbre(), stitched.values, jnp.asarray(c.direct_distances_m, dtype=energy.dtype))
    # 反射計分只看各主位窗內的路徑，散射不承接第一組聲源與座位的路徑遮罩。
    reflection_scattering, scattering_valid = early.room_scattering(table, normal, scattering_by_patch)
    reflection = _reflections(c, rows, jnp.where(scattering_valid, reflection_scattering, jnp.nan))
    reverb, bands, pairs = _reverberation(c, patches)
    pressure_valid = jnp.all(jnp.isfinite(fem_pressures) & (energy > 0.0)) & jnp.all(jnp.isfinite(impedance_fem))
    safe_pressure = jnp.where(pressure_valid, fem_pressures, jnp.ones_like(fem_pressures))
    pressures = jnp.transpose(safe_pressure, (2, 0, 1))
    product = objective_from_pressures(c.product(), pressures).screening_total
    objective = low_frequency(pressures)
    raw = jnp.stack((timbre.category_costs[0], timbre.category_costs[1], reflection, reverb, timbre.category_costs[2], product))
    valid = jnp.isfinite(raw).at[-1].set(pressure_valid & jnp.isfinite(product) & jnp.isfinite(objective))
    values, product_total, objective_total = category_totals(raw, valid, objective, jnp.asarray(c.category_weights, dtype=energy.dtype))
    return SixCategoryArrays(values[0], values[1], values[2], values[3], values[4], values[5],
        valid[0], valid[1], valid[2], valid[3], valid[4], valid[5], jnp.where(valid[-1], objective, jnp.nan),
        product_total, objective_total,
        bands, pairs, fs.values, weights.capped_by_upper_limit,
        jnp.any(timbre.matching_components[1] > 0.0))
