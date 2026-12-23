"""終點接線的獨立小矩陣控制；不建 FEM，也不沿用前次測試答案。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import DirectivityDefaults, load_directivity_defaults
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.shoebox import Wall
from aosr.gradient import endpoint_six, material_gradient, run
from aosr.gradient.material_gradient import SurfaceDesign
from aosr.gradient.six_category_chain import design_materials, impedance_function
from aosr.materials.construction_models import Assembly, MeasuredImpedance
from aosr.physics.fem_reduced import BuildLedger, ReducedMatrices, ReducedModel
from aosr.physics.fem_reduced_jax import ReducedConstants
from aosr.physics.report_surfaces import WholeWallZone
from aosr.reporting.compare import compare_results
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.scoring.contract import ChannelMatchingPayload
from aosr.scoring.ranking_models import RankingResult
from aosr.scoring.six_category_jax import SixCategoryConstants, constant_absorption_mask, six_category_costs
from tests.engine._frequency_batch_probe import problem
from tests.engine._six_category_endpoint_probe import _baseline_inputs
from tests.engine._six_category_jax_cases import (
    array_inputs, numpy_result, objective_low_frequency_cost, on_objective_ruler, scheme_case,
)
from tests.engine._six_category_measured_probe import tables
from tests.engine.test_six_category_jax import _tolerances
from tests.engine.test_fem_reduced import _settings
from tests.engine.test_material_gradient import PURPOSE


@dataclass(frozen=True)
class _SharedInputs:
    """兩場共用的唯讀前置與快取表；各場仍自行建立 scheme／c／designs／model 與陣列副本。"""

    pressure_scheme: Scheme
    caps: CapabilityTable
    directivity: DirectivityDefaults
    settings: MaterialGradientSettings
    problems: dict[int, ReducedConstants]
    pressures: dict[tuple[bytes, int], NDArray[np.complex128]]


def _shared_inputs() -> _SharedInputs:
    return _SharedInputs(
        pressure_scheme=scheme_case('zoned').model_copy(update={'purpose': PURPOSE}),
        caps=load_capabilities(config_path('capabilities.toml')),
        directivity=load_directivity_defaults(config_path('directivity_defaults.toml')),
        settings=load_material_gradient_settings(config_path('material_gradient.toml')),
        problems={},
        pressures={},
    )


def _with_measured_floor(scheme: Scheme) -> Scheme:
    """地板整面換成合成實測表（有虛部、表外用 x0 那份構造補值；``_six_category_measured_probe.tables``）。"""
    from tests.engine._six_category_jax_cases import constants

    zones = dict(scheme.scene.surface_zones_by_wall or {})
    base = next(zone.material for cells in zones.values() for zone in cells if isinstance(zone.material, Assembly))
    table, _ = tables(constants(scheme), base)
    zones['floor'] = (WholeWallZone(area='whole_wall', material=table),)
    return Scheme.model_validate(scheme.model_copy(update={'scene': scheme.scene.model_copy(
        update={'surface_zones_by_wall': zones})}).model_dump())


def _formal(scheme: Scheme, items: tuple[SurfaceDesign, ...], values: np.ndarray, pressure: np.ndarray,
            settings: MaterialGradientSettings) -> SchemeResult:
    """照設計匯出材料、用這份聲壓走一次正式 numpy 評分（獨立於終點自己的 numpy 那一條）。"""
    from aosr.gradient.endpoint import materials_from_surfaces, scene_with_materials

    exported = scheme.model_copy(update={'scene': scene_with_materials(scheme.scene, materials_from_surfaces(items, values, settings))})
    return numpy_result(exported, pressure.transpose(1, 2, 0))


def _ranked(result: SchemeResult) -> tuple[RankingResult, float]:
    """正式 numpy 排名；另附梯度目標那把低頻尺的值。"""
    return compare_results((result,), quality_targets=load_quality_targets(config_path('quality_targets.toml')),
                           run_date=date.today()), objective_low_frequency_cost(result)


def _breach_control(context: endpoint_six.ScoringContext, pressure: np.ndarray, result: SchemeResult) -> dict[str, object]:
    """正式評分踩到聲道音量差硬底線（#1795）：拿已經算好的正式結果，只把最差音量差改成 9.5 dB、那一條代價改成大於零，
    再走真的排名與終點評分入口（省掉重算聲場；真聲場超線的那一跑記在 PR）。"""
    found = next(item for item in result.candidate.evaluations if isinstance(item.payload, ChannelMatchingPayload))
    assert isinstance(found.payload, ChannelMatchingPayload) and found.category_cost is not None
    pair, *others = found.payload.aggregates
    assert pair.broadband_level_difference is not None
    level = pair.broadband_level_difference.model_copy(update={'worst_absolute_difference': 9.5})
    payload = found.payload.model_copy(update={'aggregates': (pair.model_copy(update={'broadband_level_difference': level}), *others)})
    cost = found.category_cost.model_copy(update={'components': {
        name: 2.75 if name.startswith('broadband_level_difference.worst') else value
        for name, value in found.category_cost.components.items()}})
    breached = found.model_copy(update={'payload': payload, 'category_cost': cost})
    candidate = result.candidate.model_copy(update={'evaluations': tuple(
        breached if item is found else item for item in result.candidate.evaluations)})
    with patch.object(endpoint_six, 'run_scheme', return_value=result.model_copy(update={'candidate': candidate})):
        scores = endpoint_six.numpy_scores(context, result.scheme, pressure)
    return {'total': scores.total, 'reason': scores.unavailable_reason, 'worst_receiver': level.worst_receiver_id,
            'floors': [item.model_dump(mode='json') for item in scores.floor_breaches]}


def _within_bound(c: SixCategoryConstants, saved: endpoint_six.SixComparison, ranked: RankingResult, low: float) -> bool:
    """JAX 終點分數對正式 numpy 排名總分，差在登記的六類容差加權和內（沿用 slow_six_category_endpoint 那一把）。

    正式那一類低頻是三項低頻尺（#1986），比之前換成梯度目標那把尺的獨立重算 ``low``；容差不變。終點存下的 numpy 欄照留
    正式值、低頻那一格的差記空值、總差只算其餘五類，在這裡一起核。"""
    formal = np.asarray([next(line.category_cost for line in ranked.rankable[0].categories
        if line.identity.category.value == name) for name in endpoint_six.CATEGORY_NAMES])
    costs, total = on_objective_ruler(formal, ranked.rankable[0].total_cost, low, c.category_weights)
    bounds = c.category_weights * _tolerances(costs)
    assert saved.full.product_total is not None and saved.implementation_difference is not None
    assert saved.numpy_categories == tuple(formal.tolist()) and formal[-1] != low
    assert saved.implementation_categories[-1] is None and None not in saved.implementation_categories[:-1]
    assert abs(saved.implementation_difference) <= float(np.sum(bounds[:-1]))
    return abs(saved.full.product_total - total) <= float(np.sum(bounds))


def _build_case(
    measured: bool, shared: _SharedInputs,
) -> tuple[Scheme, SixCategoryConstants, ReducedModel, tuple[SurfaceDesign, ...], tuple[SurfaceDesign, ...],
           NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128],
           endpoint_six.ScoringContext, Scheme]:
    from aosr.gradient.endpoint import materials_from_surfaces, scene_with_materials
    from tests.engine._six_category_jax_cases import constants

    scheme = shared.pressure_scheme.model_copy(deep=True)
    # 合成聲壓只看頻率軸與座位（array_inputs 自己組材料阻抗、收不了實測表），換地板之前先取。
    if measured:
        scheme = _with_measured_floor(scheme)
    scheme = scheme.model_copy(update={'scene': scheme.scene.model_copy(update={'low_frequency_axis': LowFrequencyAxis.SEARCH})})
    channels = scheme.channel_group.channels[::-1]
    scheme = scheme.model_copy(update={'channel_group': scheme.channel_group.model_copy(update={'channels': channels})})
    # 幾何與正式材料入口沿用既有案例；小矩陣只供原牆替身，不冒充經驗證 ROM。
    c = constants(scheme)
    small = shared.problems.get(len(c.fem_frequencies_hz))
    if small is None:
        small, _, _ = problem(len(c.fem_frequencies_hz))
        shared.problems[len(c.fem_frequencies_hz)] = small
    receivers = np.asarray(small.receivers)[np.arange(len(scheme.receiver_set.points)) % len(small.receivers)]
    matrices = ReducedMatrices(np.asarray(small.stiffness).copy(), np.asarray(small.mass).copy(),
        np.concatenate((small.boundary, small.boundary[:1])).copy(), np.asarray(small.sources).copy(), receivers.copy())
    ledger = BuildLedger(0, 0, len(small.mass), (), 'synthetic', {}, _settings())
    keys = tuple((Wall.from_name(str(name).partition('@')[0]), str(name).partition('@')[2]) for name in c.patch_ids)
    model = ReducedModel(matrices, tuple(ch.speaker_id for ch in channels),
        tuple(p.receiver_id for p in scheme.receiver_set.points), tuple(c.fem_frequencies_hz),
        scheme.scene.density_kg_m3, scheme.scene.sound_speed_m_s, '0' * 64, 'phys-v1:' + '0' * 64, '0' * 64, ledger, keys)
    kept = run.scene_wall_materials(scheme, capabilities=shared.caps, directivity=shared.directivity)
    designs = run.designs_for((None, None, 'glass_wool_48k_50mm_gap50', None, None, None, None), shared.settings, kept=kept)
    originals = run.designs_for((None,) * len(designs), shared.settings, kept=kept)
    theta = np.asarray(material_gradient.baseline_theta(designs), dtype=np.float64)
    pressure_key = (c.fem_frequencies_hz.tobytes(), len(shared.pressure_scheme.receiver_set.points))
    raw_pressure = shared.pressures.get(pressure_key)
    if raw_pressure is None:
        raw_pressure = np.asarray(array_inputs(shared.pressure_scheme, c)[4]).transpose(2, 0, 1).copy()
        shared.pressures[pressure_key] = raw_pressure
    full = raw_pressure.copy()
    context = endpoint_six.ScoringContext(scheme, c, shared.caps, shared.directivity, 'calc-v1:' + '0' * 64, 'phys-v1:' + '0' * 64, 'test')
    exported = scheme.model_copy(update={'scene': scene_with_materials(scheme.scene, materials_from_surfaces(designs, theta, shared.settings))})
    return scheme, c, model, designs, originals, theta, full, full[::-1].copy(), full.conjugate()[::-1].copy(), context, exported


def _measure_case(measured: bool, shared: _SharedInputs | None = None) -> dict[str, object]:
    base = _shared_inputs() if shared is None else shared
    scheme, c, model, designs, originals, theta, full, reduced, baseline, context, exported = _build_case(measured, base)
    six = endpoint_six.score_endpoint(context, model, designs, theta, full, reduced, originals, baseline, exported)
    air, ranges = construction_environment(density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s)
    # 與 endpoint_six.score_comparison 同樣明確放在 cpu 裝置上，避免同一套 eager micro-kernel 因
    # UnspecifiedValue 與 SingleDeviceSharding(CpuDevice(id=0)) 簽名不同而重複編譯。
    cpu = jax.local_devices(backend='cpu')[0]
    actual = []
    for items, values, pressure, saved in ((designs, theta, full, six.endpoint), (originals, np.empty(0), baseline, six.baseline)):
        z = (impedance_function(items, c, air=air, ranges=ranges)(jnp.asarray(values), c) if items is designs else
             _baseline_inputs(items, c, air, ranges)[1])
        z_fem, z_normal, z_early, z_paris = (jax.device_put(jnp.asarray(item, dtype=jnp.complex128), device=cpu) for item in z)
        mask_cpu = jax.device_put(jnp.asarray(constant_absorption_mask(design_materials(items), c.union_frequencies_hz)), device=cpu)
        pressure_cpu = jax.device_put(jnp.asarray(pressure.transpose(1, 2, 0), dtype=jnp.complex128), device=cpu)
        expected = six_category_costs(c, z_fem, z_normal, z_early, z_paris, pressure_cpu, mask_cpu)
        actual.append(np.asarray([*saved.full.categories, saved.full.objective_total, saved.full.product_total]).tobytes() ==
            np.asarray([*(float(v) for v in expected[:6]), float(expected.objective_total), float(expected.product_total)]).tobytes())
    # 終點那一場的正式排名只算一次：數值相等與容差那兩項比的是同一份匯出與同一份聲壓（#1363：重算一場約占這支六分之一）。
    formal = _formal(scheme, designs, theta, full, base.settings)
    ranking, low = _ranked(formal)
    numpy_equal = six.endpoint.numpy_total == ranking.rankable[0].total_cost
    gain = six.improvement.full
    improved = [*gain.categories, gain.objective_total, gain.product_total]
    expected_gain = np.asarray([*six.baseline.full.categories, six.baseline.full.objective_total, six.baseline.full.product_total]) - np.asarray([*six.endpoint.full.categories, six.endpoint.full.objective_total, six.endpoint.full.product_total])
    improvement = np.asarray(improved).tobytes() == expected_gain.tobytes()
    bounds = [_within_bound(c, six.endpoint, ranking, low),
              _within_bound(c, six.baseline, *_ranked(_formal(scheme, originals, np.empty(0), baseline, base.settings)))]
    kinds = sorted({type(material).__name__ for material in design_materials(originals)})
    return {'jax_bitwise': actual, 'numpy_bitwise': numpy_equal, 'improvement_bitwise': improvement,
            'within_registered_sum_bound': bounds, 'measured_kept': MeasuredImpedance.__name__ in kinds,
            'breach': _breach_control(context, full, formal),
            'floor_recorded': six.endpoint.floor_breaches == () and six.baseline.floor_breaches == ()}


def main(output: Path, measured: bool = False) -> None:
    output.write_text(json.dumps(_measure_case(measured)), encoding='utf-8')


def run_both(output: Path) -> None:
    """單一冷雙精度子行程連跑兩場，輸出 ``{"constant_and_assembly": ..., "measured_floor": ...}``。"""
    shared = _shared_inputs()
    payload = {
        'constant_and_assembly': _measure_case(False, shared=shared),
        'measured_floor': _measure_case(True, shared=shared),
    }
    output.write_text(json.dumps(payload), encoding='utf-8')


def _cli(argv: list[str]) -> None:
    output = Path(argv[0])
    mode = argv[1:]
    if not mode:
        main(output, measured=False)
    elif mode == ['measured']:
        main(output, measured=True)
    elif mode == ['both']:
        run_both(output)
    else:
        raise ValueError(f'不支援的探針模式：{mode!r}')


if __name__ == '__main__':
    _cli(sys.argv[1:])
