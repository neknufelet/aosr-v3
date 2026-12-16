"""CPU 雙精度冷行程（Astra 補審 #1103 r2-N2＝#1121 r2-N4）：准用清單的固定材料自己帶散射係數，換上一個分區之後，
搜尋那套（第三階段六類鏈）與匯出的方案都要用那份材料的散射，不是方案原本那一區的。

同一間小房、同一份替身與六類常數（沿用 ``_six_category_measured_probe`` 的分區方案）；原方案 ``x0@a`` 那一區明填散射 0.12，
固定材料是一份合成固定阻抗（不是真實量測），三種帶法：一個數 0.85、逐頻帶兩列、沒帶。答案是匯出方案走正式 numpy 管線
（同一份聲壓）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from aosr.config.construction_environment import construction_environment
from aosr.gradient import endpoint, endpoint_six, material_gradient as old, six_category_chain as chain
from aosr.gradient.six_category_gpu import double_precision_score_arrays
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import FixedCandidate
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme
from aosr.scoring.six_category_jax import SixCategoryConstants, six_category_costs
from tests.engine import _six_category_jax_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._six_category_chain_probe import candidate_designs, model_for
from tests.engine._six_category_measured_probe import _scheme as zoned_scheme
from tests.engine.test_material_gradient import _settings

ZONE, TARGET = 'x0@a', 'fixed:panel_scatter'
ORIGINAL = MaterialScattering(value=0.12, source='合成考卷：原方案這一區明填的散射')
CARRIED = {
    'value': MaterialScattering(value=0.85, source='合成考卷：材料庫那一筆帶的散射'),
    'bands': MaterialScattering.model_validate({'source': '合成考卷：逐頻帶', 'bands': [
        {'frequency_hz': 250.0, 'value': 0.2}, {'frequency_hz': 2000.0, 'value': 0.9}]}),
    'none': None,
}


def scheme_with_original_scattering() -> Scheme:
    scheme = zoned_scheme()
    zones = {name: tuple(z.model_copy(update={'scattering': ORIGINAL})
                         if isinstance(z, RectangleZone) and f'{name}@{z.id}' == ZONE else z for z in cells)
             for name, cells in (scheme.scene.surface_zones_by_wall or {}).items()}
    return Scheme.model_validate({**scheme.model_dump(), 'scene': {**scheme.scene.model_dump(),
                                  'surface_zones_by_wall': {k: [z.model_dump() for z in v] for k, v in zones.items()}}})


def designs_for(scheme: Scheme, c: SixCategoryConstants, carried: MaterialScattering | None) -> tuple[old.SurfaceDesign, ...]:
    material = ConstantImpedance(impedance_pa_s_m=411.6 * 4.0).model_dump(mode='json')
    presets = {TARGET: FixedCandidate(id=TARGET, material=material, scattering=carried)}
    return tuple(old.fixed_candidate_design(ZONE, TARGET, presets, 'rigid') if d.surface_id == ZONE else d
                 for d in candidate_designs(scheme, c, 'rigid'))


def _two_d(rows: object, report: np.ndarray) -> np.ndarray:
    values = np.asarray(rows, dtype=np.float64)
    return values if values.ndim == 2 else np.repeat(values[:, None], len(report), axis=1)


def measure(scheme: Scheme, model: ReducedModel, c: SixCategoryConstants, carried: MaterialScattering | None) -> dict[str, object]:
    designs = designs_for(scheme, c, carried)
    theta = jnp.asarray(old.baseline_theta(designs))
    air, ranges = construction_environment(density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s)
    objective = chain.six_category_chain_objective(model, designs, c.objective(), c, air=air, ranges=ranges,
                                                   frequencies=model.frequencies_hz, scattering_by_wall=scheme.scene.scattering_by_wall)
    seen: list[tuple[SixCategoryConstants, tuple[jax.Array, ...]]] = []

    def observe(constants: SixCategoryConstants, *args: jax.Array) -> object:
        seen.append((constants, args))
        return six_category_costs(constants, *args)
    with patch.object(chain, 'six_category_costs', observe):
        result = objective(theta)[1]
    used, inputs = seen[0]
    row = [str(x) for x in c.patch_ids].index(ZONE)
    exported = Scheme.model_validate({**scheme.model_dump(),
                                      'scene': endpoint.exported_scene(scheme.scene, designs, np.asarray(theta), _settings()).model_dump()})
    zone = next(z for z in (exported.scene.surface_zones_by_wall or {})['x0'] if getattr(z, 'id', '') == 'a')
    reference = cases.numpy_result(exported, np.asarray(inputs[4]))
    costs, total = cases.numpy_costs(reference)
    # 終點評分那一條（endpoint_six.score_comparison）：同一份聲壓、同一份匯出方案，JAX 與 numpy 兩邊。
    pressure = np.transpose(np.asarray(inputs[4]), (2, 0, 1))
    context = endpoint_six.ScoringContext(scheme, c, CAPABILITIES, DIRECTIVITY, 'calc-v1:' + '0' * 64, 'phys-v1:' + '0' * 64, 'test')
    ending = endpoint_six.score_comparison(context, model, designs, np.asarray(theta), pressure, pressure, exported)
    # 終點的 numpy 那一欄低頻是正式的三項低頻尺；比 JAX 之前換成梯度目標那把尺的獨立重算（#1986）。
    assert ending.numpy_total is not None
    ending_costs, ending_total = cases.on_objective_ruler(np.asarray(ending.numpy_categories, dtype=float), ending.numpy_total,
                                                          cases.objective_low_frequency_cost(reference), c.category_weights)
    # 顯卡那條（單精度包裝）：搜尋開跑時每個候選共用一份雙精度評分陣列（run.load_problem），跟自己建的那份要同一個值。
    single = {name: float(chain.six_category_chain_objective(model, designs, c.objective(), c, air=air, ranges=ranges,
                                                              frequencies=model.frequencies_hz, single_precision=True,
                                                              score_arrays=arrays, scattering_by_wall=scheme.scene.scattering_by_wall)(theta)[0])
              for name, arrays in (('shared', double_precision_score_arrays(c)), ('own', None))}
    report = np.asarray(c.union_frequencies_hz)[np.asarray(c.report_indices)]
    return dict(
        exported=None if zone.scattering is None else zone.scattering.model_dump(mode='json'),
        used_row=_two_d(used.scattering_by_patch, report)[row].tolist(),
        other_rows_same=bool(np.array_equal(np.delete(_two_d(used.scattering_by_patch, report), row, axis=0),
                                            np.delete(_two_d(c.scattering_by_patch, report), row, axis=0))),
        expected_row=(list(carried.on_axis(tuple(float(f) for f in report))) if carried is not None
                      else _two_d(c.scattering_by_patch, report)[row].tolist()),
        chain=np.asarray(result.categories[:6]).tolist(), chain_product=float(result.product_total),
        reference=costs.tolist(), reference_product=total, weights=c.category_weights.tolist(),
        endpoint=list(ending.full.categories), endpoint_product=ending.full.product_total,
        endpoint_numpy=ending_costs.tolist(), endpoint_numpy_product=ending_total,
        endpoint_difference=ending.implementation_difference, endpoint_differences=list(ending.implementation_categories), single=single)


def main(output: Path) -> None:
    scheme = scheme_with_original_scattering()
    model = model_for(scheme)
    c = cases.constants(scheme)
    record = {name: measure(scheme, model, c, carried) for name, carried in CARRIED.items()}
    output.write_text(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
