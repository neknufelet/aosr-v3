"""非長方形房間六類常數的冷行程雙精度實量（#1403 第四刀 e2）；答案走正式單一方案管線與排名。

外框跟長方體六類考卷同一間小房，後兩角各切 0.8 m，兩面斜牆各自給材質；有限元素注入同一份聲壓。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gradient.six_category_gpu import double_precision_score_arrays, score_array_names
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring.six_category_jax import SixCategoryConstants, build_constants, six_category_costs
from tests.engine import _six_category_jax_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_material_gradient import DIFFERENCE_STEP

CUT = {"along_end_m": 0.8, "along_side_m": 0.8}
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
ASSEMBLY = {"kind": "assembly", "layers": [
    {"kind": "porous", "material_class": "fibrous", "model": "komatsu", "thickness_m": .05, "flow_resistivity_pa_s_m2": 16000.0},
    {"kind": "air", "thickness_m": .05}], "backing": "rigid"}


def plan_case(name: str, *, corners: dict[str, object] | None = None) -> Scheme:
    """長方體六類考卷那幾間房加平面；``corner`` 那一題左後斜牆換成構造（不是固定阻抗）。"""
    document = cases.scheme_case('whole' if name == 'corner' else name).model_dump(mode='json')
    given = corners if corners is not None else {
        "back_left": {"material": ASSEMBLY if name == 'corner' else {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}},
        "back_right": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 2100.0}, "scattering": {"value": .3, "source": "考卷用"}}}
    document['scene']['plan'] = RoomPlan.model_validate({
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": CUT, "back_right": CUT,
        "corner_materials": given}).model_dump(mode='json')
    return Scheme.model_validate(document)


def constants(scheme: Scheme) -> SixCategoryConstants:
    _, pairs = checked_scheme_inputs(scheme, capabilities=load_capabilities(config_path('capabilities.toml')), directivity=DIRECTIVITY)
    return build_constants(scheme, pair_inputs={key: value[1] for key, value in pairs.items()})


def measure(name: str) -> dict[str, object]:
    scheme = plan_case(name)
    c = constants(scheme)
    inputs = cases.array_inputs(scheme, c)
    result = six_category_costs(c, *inputs)
    compiled = jax.jit(lambda *args: six_category_costs(c, *args))(*inputs)
    reference = cases.numpy_result(scheme, np.asarray(inputs[4]))
    values, total = cases.numpy_costs(reference)
    swapped = six_category_costs(c._replace(fixed_normal=c.fixed_normal[::-1], fixed_late_alpha=c.fixed_late_alpha[::-1]), *inputs)
    names = score_array_names(c)
    dynamic = jax.jit(lambda arrays, *args: six_category_costs(c._replace(**dict(zip(names, arrays, strict=True))), *args))(
        double_precision_score_arrays(c), *inputs) if name == 'whole' else None
    return dict(low_formal=cases.numpy_low_frequency(scheme, np.asarray(inputs[4])), low_double=cases.jax_low_frequency(c, inputs[4], result),
        low_compiled=cases.jax_low_frequency(c, inputs[4], compiled, compiled=True),
        reference=values.tolist(), reference_total=total, double=np.asarray(result[:6]).tolist(),
        compiled=np.asarray(compiled[:6]).tolist(), dynamic=None if dynamic is None else np.asarray(dynamic[:6]).tolist(),
        dynamic_names=[n for n in names if n.startswith('fixed_')], product_total=float(result.product_total), flags=np.asarray(result[6:12]).tolist(),
        swapped=np.asarray(swapped[:6]).tolist(), weights=c.category_weights.tolist(),
        patch_ids=[str(x) for x in c.patch_ids], fixed_patch_ids=[str(x) for x in c.fixed_patch_ids],
        angles=c.angles_deg.tolist(), angle_offsets=c.angle_offsets.tolist(),
        reflection_orders=[int(max(c.order[int(c.path_offsets[int(i)]):int(c.path_offsets[int(i)+1])])) for i in c.primary_pair_indices],
        reflection_coverage=np.asarray(c.reflection_coverage).tolist())


def gradients() -> dict[str, object]:
    """兩種合分對四路阻抗與聲壓的自動微分，跟中央差分比（同長方體那一題的五個方向）。

    交接權重照設計不帶導數（crossover_weights_arrays），跟長方體那一題一樣避開可變權重：兩面斜牆給硬牆，
    Schroeder 頻率落在上限以上（硬切），差分裡就沒有權重跟著材料動的那一份。"""
    hard = {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 411.6*150}}
    scheme = plan_case('zoned', corners={"back_left": hard, "back_right": hard})
    c = constants(scheme)
    inputs = cases.array_inputs(scheme, c)

    def value(theta: jax.Array) -> jax.Array:
        perturbed = [x*(1.+theta[i]) for i, x in enumerate(inputs[:5])]+[inputs[5]]
        ripple = jnp.sin(jnp.log2(jnp.asarray(c.fem_frequencies_hz)))
        perturbed[4] = inputs[4]*(1.+theta[-1]*ripple[None, None, :])
        r = six_category_costs(c, *perturbed)
        return jnp.stack((r.objective_total, r.product_total))
    origin = jnp.zeros(5, dtype=jnp.float64)
    evaluate = jax.jit(value)
    automatic = np.asarray(jax.jit(jax.jacrev(value))(origin))
    central = np.empty_like(automatic)
    for i in range(5):
        delta = origin.at[i].set(DIFFERENCE_STEP)
        central[:, i] = (np.asarray(evaluate(delta))-np.asarray(evaluate(-delta)))/(2*DIFFERENCE_STEP)
    capped = bool(six_category_costs(c, *inputs).capped_by_upper_limit)
    return dict(automatic=automatic.tolist(), central=central.tolist(), capped=capped)


def refused() -> str:
    """切了角卻沒給斜牆材質：第三階段不准讓斜牆跟著側牆（設計面片）換。"""
    try:
        constants(plan_case('whole', corners={"back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}}}))
    except ValueError as exc:
        return str(exc)
    return ''


def main(output: Path) -> None:
    records = {name: measure(name) for name in ('whole', 'zoned', 'furniture', 'corner')}
    output.write_text(json.dumps(dict(cases=records, gradients=gradients(), refused=refused()), allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
