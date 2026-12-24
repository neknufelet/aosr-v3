"""在冷行程量一種幾何的十組換材料散射案例。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from aosr.materials.scattering import MaterialScattering
from tests.engine._fixed_scattering_cases import CARRIED, REPLACEMENT_KINDS, WALL_VALUES, _fixed_entry

if TYPE_CHECKING:
    from aosr.gradient.endpoint_six import NumpyScores
    from aosr.gradient.surface_design import SurfaceDesign
    from aosr.physics.fem_reduced import ReducedModel
    from aosr.reporting.scheme import Scheme
    from aosr.scoring.six_category_jax import SixCategoryArrays, SixCategoryConstants


def _replacement_scheme(layout: str, wall_value: float | None = None) -> tuple[Scheme, str]:
    from aosr.reporting.scheme import Scheme
    from tests.engine import _six_category_jax_cases as cases

    scheme = cases.scheme_case('zoned' if layout == 'rectangle' else 'changed_wall')
    original = MaterialScattering(value=0.7, source='合成考卷：換材料前的擴散板')
    zones = {wall: tuple(zone.model_copy(update={'scattering': original}) for zone in cells)
             for wall, cells in (scheme.scene.surface_zones_by_wall or {}).items()}
    walls = None if wall_value is None else dict.fromkeys(zones, wall_value)
    scene = scheme.scene.model_copy(update={'surface_zones_by_wall': zones, 'scattering_by_wall': walls})
    return Scheme.model_validate({**scheme.model_dump(), 'scene': scene.model_dump()}), 'x0@a' if layout == 'rectangle' else 'x0'


def _replacement_designs(scheme: Scheme, constants: SixCategoryConstants, target: str, kind: str) -> tuple[SurfaceDesign, ...]:
    from aosr.gradient import material_gradient as old
    from aosr.materials.search_library import FixedCandidate
    from tests.engine.test_material_gradient import _presets, _settings

    zones = scheme.scene.surface_zones_by_wall or {}
    kept = {str(name): next(zone.material for zone in zones[str(name).partition('@')[0]]
                           if getattr(zone, 'id', '') == str(name).partition('@')[2]) for name in constants.patch_ids}
    preset = 'glass_wool_48k_50mm_gap50' if kind == 'family' else None
    designs = old.designs_from_presets(tuple((str(name), preset if str(name) == target else None)
                                           for name in constants.patch_ids), _settings(), _presets(), kept=kept)
    if kind in ('carried', 'bands', 'fixed_none'):
        scattering = CARRIED if kind == 'carried' else MaterialScattering.model_validate({
            'source': '合成考卷：新材料逐頻帶散射', 'bands': [
                {'frequency_hz': 250.0, 'value': 0.2}, {'frequency_hz': 4000.0, 'value': 0.9}]}) if kind == 'bands' else None
        candidate = FixedCandidate(id='fixed:replacement', material=_fixed_entry(None).material.model_dump(mode='json'),
                                   scattering=scattering)
        designs = tuple(old.fixed_candidate_design(target, candidate.id, {candidate.id: candidate}, 'rigid')
                        if design.surface_id == target else design for design in designs)
    return designs


def _empty_six_category_arrays() -> SixCategoryArrays:
    """只回符合型別與上游呼叫契約的佔位值；本探針只讀散射常數與聲壓，不讀六類分數。"""
    import jax.numpy as jnp

    from aosr.scoring.six_category_jax import SixCategoryArrays

    nan = jnp.asarray(jnp.nan, dtype=jnp.float64)
    no = jnp.asarray(False, dtype=jnp.bool_)
    zero = jnp.asarray(0, dtype=jnp.int64)
    return SixCategoryArrays(
        timbre_cost=nan, listening_cost=nan, reflections_cost=nan,
        reverberation_cost=nan, matching_cost=nan, low_frequency_cost=nan,
        timbre_valid=no, listening_valid=no, reflections_valid=no,
        reverberation_valid=no, matching_valid=no, low_frequency_valid=no,
        low_frequency_objective=nan, product_total=nan, objective_total=nan,
        reverberation_band_count=zero, reverberation_pair_count=zero,
        schroeder_frequency_hz=nan, capped_by_upper_limit=no,
        matching_floor_breached=no,
    )


def _empty_numpy_scores(*_args: object) -> NumpyScores:
    """只回符合型別與上游呼叫契約的佔位值；本探針不讀取終點 numpy 分數。"""
    from aosr.gradient.endpoint_six import NumpyScores

    return NumpyScores((None, None, None, None, None, None), None, None)


_REAL_SCORING_CASES = frozenset({
    ('whole', 'family', 0.23),
    ('whole', 'bands', 0.23),
})


def _measure_replacement(scheme: Scheme, model: ReducedModel, constants: SixCategoryConstants,
                         target: str, kind: str, run_real_scoring: bool = False) -> dict[str, object]:
    from contextlib import nullcontext
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp

    from aosr.config.construction_environment import construction_environment
    from aosr.gradient import endpoint, endpoint_six, material_gradient as old, six_category_chain as chain
    from aosr.gui.zone_result import derive_baseline
    from aosr.materials.scattering import scattering_row
    from aosr.reporting.scheme import Scheme
    from aosr.scoring import six_category_jax
    from aosr.scoring.six_category_jax import SixCategoryArrays, SixCategoryConstants
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine._furniture_cases import CAPABILITIES
    from tests.engine.test_material_gradient import _settings

    designs = _replacement_designs(scheme, constants, target, kind)
    theta = jnp.asarray(old.baseline_theta(designs))
    seen: list[SixCategoryConstants] = []
    pressures: list[np.ndarray] = []

    placeholder = None if run_real_scoring else _empty_six_category_arrays()

    def observe(c: SixCategoryConstants, impedance_fem: jax.Array, impedance_normal: jax.Array,
                impedance_early: jax.Array, impedance_paris: jax.Array, fem_pressures: jax.Array,
                constant_material: jax.Array) -> SixCategoryArrays:
        seen.append(c)
        pressures.append(np.asarray(fem_pressures).transpose(2, 0, 1))
        if placeholder is not None:
            return placeholder
        return six_category_jax.six_category_costs(
            c, impedance_fem, impedance_normal, impedance_early, impedance_paris, fem_pressures, constant_material)

    air, ranges = construction_environment(density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s)
    objective = chain.six_category_chain_objective(model, designs, constants.objective(), constants,
        air=air, ranges=ranges, frequencies=model.frequencies_hz, scattering_by_wall=scheme.scene.scattering_by_wall)
    exported = Scheme.model_validate({**scheme.model_dump(),
        'scene': endpoint.exported_scene(scheme.scene, designs, np.asarray(theta), _settings()).model_dump()})
    with patch.object(chain, 'six_category_costs', observe):
        objective(theta)
    context = endpoint_six.ScoringContext(scheme, constants, CAPABILITIES, DIRECTIVITY,
                                         'calc-v1:' + '0' * 64, 'phys-v1:' + '0' * 64, 'test')
    numpy_patch = nullcontext() if run_real_scoring else patch.object(endpoint_six, 'numpy_scores', _empty_numpy_scores)
    with patch.object(endpoint_six, 'six_category_costs', observe), numpy_patch:
        endpoint_six.score_comparison(context, model, designs, np.asarray(theta), pressures[0], pressures[0], exported)
    report = tuple(float(f) for f in np.asarray(constants.union_frequencies_hz)[constants.report_indices])
    index = list(constants.patch_ids).index(target)
    wall, _, zone_id = target.partition('@')
    zone = next(zone for zone in (exported.scene.surface_zones_by_wall or {})[wall] if getattr(zone, 'id', '') == zone_id)
    page = next(zone for zone in derive_baseline(exported).zones if zone.wall == wall and zone.zone_id == (zone_id or 'whole_wall'))
    wall_value = (exported.scene.scattering_by_wall or {}).get(wall)

    def row(c: SixCategoryConstants, position: int) -> list[float]:
        values = np.asarray(c.scattering_by_patch)[position]
        return [float(value) for value in np.broadcast_to(values, (len(report),))]

    return {'search': row(seen[0], index), 'endpoint': row(seen[1], index),
        'export': list(scattering_row(zone.scattering, wall_value, report)),
        'page': list(scattering_row(page.design_scattering, wall_value, report)),
        'removed': 'scattering' not in zone.model_dump(), 'report': list(report),
        'kept': [row(c, i) for c in (seen[0], seen[1]) for i in range(len(designs)) if i != index]}


def _write_replacement_measurement(layout: str, output: Path) -> None:
    from tests.engine import _six_category_jax_cases as cases
    from tests.engine._six_category_chain_probe import model_for

    results = {}
    scheme, _ = _replacement_scheme(layout)
    model = model_for(scheme)
    for wall_value in WALL_VALUES:
        scheme, target = _replacement_scheme(layout, wall_value)
        constants = cases.constants(scheme)
        for kind in REPLACEMENT_KINDS:
            results[f'{layout}:{kind}:{wall_value}'] = _measure_replacement(
                scheme, model, constants, target, kind,
                run_real_scoring=(layout, kind, wall_value) in _REAL_SCORING_CASES)
    output.write_text(json.dumps(results, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    _write_replacement_measurement(sys.argv[1], Path(sys.argv[2]))
