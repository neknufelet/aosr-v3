"""冷行程雙精度實量；答案經 solve_reports、evaluate_parts、排名正式路徑。"""
from __future__ import annotations

from collections.abc import Callable
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.scoring.gradient_objective_jax import gradient_objective_constants, gradient_objective_from_pressures
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from aosr.config.quality_targets import load_quality_targets
from aosr.scoring.six_category_jax import SixCategoryArrays, SixCategoryConstants, six_category_costs, path_table, geometric_early_table
from aosr.physics.amplitude_jax import bounce_impedances_by_patch
from aosr.physics.geometric_early_jax import room_scattering
from aosr.physics.reflection_energy_jax import reflection_path_energy
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload
from tests.engine import _six_category_jax_cases as cases
from tests.engine.test_material_gradient import DIFFERENCE_STEP

CompiledRunner = Callable[..., SixCategoryArrays]
DirectRunner = Callable[[jax.Array], jax.Array]


def _compiled_runner(c: SixCategoryConstants, *, dynamic_scattering: bool = False) -> CompiledRunner:
    if dynamic_scattering:
        return jax.jit(lambda scattering, *args: six_category_costs(c._replace(scattering_by_patch=scattering), *args))
    return jax.jit(lambda *args: six_category_costs(c, *args))


def _measure(
    name: str,
    constants: SixCategoryConstants | None = None,
    *,
    compiled_run: CompiledRunner | None = None,
    dynamic_scattering: bool = False,
    direct_jit_fn: DirectRunner | None = None,
) -> tuple[dict[str, object], SixCategoryConstants, tuple[jax.Array, ...], CompiledRunner, DirectRunner]:
    scheme = cases.scheme_case(name)
    c = cases.constants(scheme) if constants is None else constants
    inputs = cases.array_inputs(scheme, c)
    result = six_category_costs(c, *inputs)
    result.objective_total.block_until_ready()
    reference = cases.numpy_result(scheme, np.asarray(inputs[4]))
    values, total = cases.numpy_costs(reference)
    reflection = next(e for e in reference.candidate.evaluations if e.category.value=='reflections_and_echo')
    assert isinstance(reflection.payload, ReflectionsAndEchoPayload)
    coverage = [channel.coverage for channel in reflection.payload.channels if channel.is_primary]
    run = _compiled_runner(c, dynamic_scattering=dynamic_scattering) if compiled_run is None else compiled_run
    start = perf_counter()
    if dynamic_scattering:
        scattering = jnp.asarray(c.scattering_by_patch)
        compiled = run(scattering, *inputs)
        compiled.objective_total.block_until_ready()
        seconds = perf_counter()-start
        single = run(scattering, *(x.astype(jnp.complex64) for x in inputs[:5]), inputs[5])
    else:
        compiled = run(*inputs)
        compiled.objective_total.block_until_ready()
        seconds = perf_counter()-start
        single = run(*(x.astype(jnp.complex64) for x in inputs[:5]), inputs[5])
    single.objective_total.block_until_ready()
    pressure = jnp.transpose(inputs[4], (2, 0, 1))
    direct_constants = gradient_objective_constants(c.fem_frequencies_hz,
        gradient_objective_settings(load_quality_targets(cases.TARGETS), scheme.purpose), scheme.receiver_set, 2)
    direct = gradient_objective_from_pressures(direct_constants, pressure).objective_total
    direct_runner: DirectRunner = (
        jax.jit(lambda p: gradient_objective_from_pressures(direct_constants, p).objective_total)
        if direct_jit_fn is None else direct_jit_fn
    )
    direct_jit = direct_runner(pressure)
    record: dict[str, object] = dict(reference=values.tolist(), reference_total=total,
        double=np.asarray(result[:6]).tolist(), compiled=np.asarray(compiled[:6]).tolist(),
        single=np.asarray(single[:6]).tolist(), product_total=float(result.product_total),
        objective_total=float(result.objective_total), flags=np.asarray(result[6:12]).tolist(),
        dtypes=[str(x.dtype) for x in result[:6]], single_dtypes=[str(x.dtype) for x in single[:6]],
        low_bitwise=np.asarray(result.low_frequency_objective).tobytes()==np.asarray(direct).tobytes(),
        low_jit_bitwise=np.asarray(compiled.low_frequency_objective).tobytes()==np.asarray(direct_jit).tobytes(),
        compile_s=seconds, constant_material=np.asarray(inputs[5]).tolist(), reused_constants=constants is not None, reflection_coverage=coverage, weights=c.category_weights.tolist(), fs=float(result.schroeder_frequency_hz),
        reflection_orders=[int(max(c.order[int(c.path_offsets[int(i)]):int(c.path_offsets[int(i)+1])])) for i in c.primary_pair_indices])
    return record, c, inputs, run, direct_runner


def measure(name: str, constants: SixCategoryConstants | None = None) -> tuple[dict[str, object], SixCategoryConstants, tuple[jax.Array, ...]]:
    record, c, inputs, _, _ = _measure(name, constants)
    return record, c, inputs


def reflection_margin(c: SixCategoryConstants, inputs: tuple[jax.Array, ...]) -> float:
    rows = tuple(inputs[2][:,int(a):int(b)] for a,b in zip(c.angle_offsets[:-1],c.angle_offsets[1:],strict=True))
    margins, offset = [], 0
    scattering, valid = room_scattering(geometric_early_table(c), inputs[1], jnp.asarray(c.scattering_by_patch))
    assert bool(jnp.all(valid))
    for index in c.primary_pair_indices:
        table = path_table(c, int(index))
        a,b = (int(v) for v in c.path_offsets[int(index):int(index)+2])
        energy = np.asarray(reflection_path_energy(table, bounce_impedances_by_patch(table, rows),
            scattering, float(c.rho_c), jnp.asarray(c.directivity[a:b])).energy)
        for mask in c.reflection_zone_mask[:,offset:offset+table.path_count]:
            if np.count_nonzero(mask) >= 2:
                ordered = np.sort(energy[mask], axis=0)
                used = (c.reflection_frequency_weights>0) & (ordered[-1]>0)
                margins.extend(((ordered[-1,used]-ordered[-2,used])/ordered[-1,used]).tolist())
        offset += table.path_count
    return float(min(margins))


def gradients(
    *,
    base_constants: SixCategoryConstants | None = None,
    base_inputs: tuple[jax.Array, ...] | None = None,
) -> dict[str, object]:
    if base_constants is None or base_inputs is None:
        scheme = cases.scheme_case('zoned')
        c = cases.constants(scheme)
        inputs = cases.array_inputs(scheme, c)
    else:
        c, inputs = base_constants, base_inputs

    def value(theta: jax.Array) -> jax.Array:
        # 各種阻抗與 FEM 聲壓各一個方向；法向 FEM 阻抗只作資格檢查，聲壓已由上游提供。
        perturbed = [x*(1.+theta[i]) for i,x in enumerate(inputs[:5])]+[inputs[5]]
        ripple = jnp.sin(jnp.log2(jnp.asarray(c.fem_frequencies_hz)))
        perturbed[4] = inputs[4]*(1.+theta[-1]*ripple[None,None,:])
        r = six_category_costs(c, *perturbed)
        return jnp.stack((r.objective_total, r.product_total))

    origin = jnp.zeros(5, dtype=jnp.float64)
    automatic = np.asarray(jax.jit(jax.jacrev(value))(origin))
    step_eye = jnp.eye(5, dtype=jnp.float64) * DIFFERENCE_STEP
    deltas = jnp.concatenate((step_eye, -step_eye), axis=0)
    samples = np.asarray(jax.jit(jax.vmap(value))(deltas))
    central = ((samples[:5] - samples[5:]) / (2 * DIFFERENCE_STEP)).T
    return dict(automatic=automatic.tolist(), central=central.tolist(), step=DIFFERENCE_STEP, reflection_margin=reflection_margin(c, inputs))


def invalid_inputs(
    *,
    base_constants: SixCategoryConstants | None = None,
    base_inputs: tuple[jax.Array, ...] | None = None,
) -> list[dict[str, object]]:
    if base_constants is None or base_inputs is None:
        scheme = cases.scheme_case('whole')
        c = cases.constants(scheme)
        inputs = cases.array_inputs(scheme, c)
    else:
        c, inputs = base_constants, base_inputs
    const_material = inputs[5]
    # 5 個被擾動的欄位皆為純陣列，無 Python bool 分支；單一 vmap(value_and_grad) 編譯批次處理全部 6 個變體。
    variants = [
        (np.asarray(True), c.timbre_primary_pairs_weights, c.reflection_coverage, c.reverb_weights, c.matching_weights),
        (c.response_insufficient_coverage, np.zeros_like(c.timbre_primary_pairs_weights), c.reflection_coverage, c.reverb_weights, c.matching_weights),
        (c.response_insufficient_coverage, c.timbre_primary_pairs_weights, np.zeros_like(c.reflection_coverage), c.reverb_weights, c.matching_weights),
        (c.response_insufficient_coverage, c.timbre_primary_pairs_weights, c.reflection_coverage, np.zeros_like(c.reverb_weights), c.matching_weights),
        (c.response_insufficient_coverage, c.timbre_primary_pairs_weights, c.reflection_coverage, c.reverb_weights, np.zeros_like(c.matching_weights)),
        (c.response_insufficient_coverage, c.timbre_primary_pairs_weights, c.reflection_coverage, c.reverb_weights, c.matching_weights),
    ]

    def surviving(
        theta: jax.Array,
        numeric: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        insufficient: jax.Array,
        timbre_weights: jax.Array,
        reflection_coverage: jax.Array,
        reverb_weights: jax.Array,
        matching_weights: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        patched = c._replace(
            # 編譯內僅透過 jnp.asarray 讀取，執行期可安全傳入 JAX 追蹤陣列。
            response_insufficient_coverage=cast(NDArray[np.bool_], insufficient),
            timbre_primary_pairs_weights=cast(NDArray[np.float64], timbre_weights),
            reflection_coverage=cast(NDArray[np.bool_], reflection_coverage),
            reverb_weights=cast(NDArray[np.float64], reverb_weights),
            matching_weights=cast(NDArray[np.float64], matching_weights),
        )
        varied = [arg * (1. + theta) for arg in numeric] + [const_material]
        evaluated = six_category_costs(patched, *varied)
        costs = jnp.stack(evaluated[:6])
        flags = jnp.stack(evaluated[6:12])
        return jnp.nansum(costs), (costs, flags, evaluated.product_total, evaluated.objective_total)

    evaluate_and_grad = jax.jit(jax.vmap(
        jax.value_and_grad(surviving, has_aux=True),
        in_axes=(None, (0, None, None, None, None), 0, 0, 0, 0, 0),
    ))
    zero = jnp.asarray(0., dtype=jnp.float64)
    all_0 = jnp.stack([inputs[0].at[0, 0].set(jnp.nan) if i == 5 else inputs[0] for i in range(6)])
    batched_fields = tuple(jnp.stack([jnp.asarray(v[k]) for v in variants]) for k in range(5))
    (_, (costs, flags, product_totals, objective_totals)), derivatives = evaluate_and_grad(
        zero, (all_0, inputs[1], inputs[2], inputs[3], inputs[4]), *batched_fields
    )
    costs_np = np.asarray(costs)
    flags_np = np.asarray(flags)
    product_nan_np = np.asarray(jnp.isnan(product_totals))
    objective_nan_np = np.asarray(jnp.isnan(objective_totals))
    finite_np = np.asarray(jnp.isfinite(derivatives))
    return [
        dict(valid_gradient_finite=bool(finite_np[index]), flags=flags_np[index].tolist(),
            nan=bool(np.isnan(costs_np[index, index])),
            product_nan=bool(product_nan_np[index]), objective_nan=bool(objective_nan_np[index]))
        for index in range(6)
    ]


def nonfinite_inputs(
    *,
    base_constants: SixCategoryConstants | None = None,
    base_inputs: tuple[jax.Array, ...] | None = None,
) -> list[dict[str, object]]:
    """真阻抗的壞格只污染使用它的類；其餘有效類對五路葉陣列的梯度有限。"""
    if base_constants is None or base_inputs is None:
        scheme = cases.scheme_case('zoned')
        c = cases.constants(scheme)
        original = cases.array_inputs(scheme, c)
    else:
        c, original = base_constants, base_inputs
    first_pair = int(c.primary_pair_indices[0])
    table = path_table(c, first_pair)
    used_path = int(np.flatnonzero(np.any(c.reflection_zone_mask[:, :table.path_count], axis=0))[0])
    bounce = int(np.flatnonzero(table.bounce_mask[used_path])[0])
    patch = int(table.bounce_patch[used_path, bounce])
    angle = int(table.bounce_angle[used_path, bounce])+int(c.angle_offsets[patch])
    frequency = int(np.flatnonzero(c.reflection_frequency_weights > 0)[0])
    assembly = int(np.flatnonzero(~np.asarray(original[5]))[0])
    const_material = original[5]

    def valid_costs(*numeric: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        evaluated = six_category_costs(c, numeric[0], numeric[1], numeric[2], numeric[3], numeric[4], const_material)
        costs = jnp.stack(evaluated[:6])
        flags = jnp.stack(evaluated[6:12])
        return jnp.nansum(costs), (costs, flags, evaluated.product_total, evaluated.objective_total)

    evaluate_and_grad = jax.jit(jax.value_and_grad(valid_costs, argnums=(0, 1, 2, 3, 4), has_aux=True))
    records = []
    for name in ('early', 'paris'):
        args = list(original[:5])
        if name == 'early':
            args[2] = args[2].at[frequency, angle].set(jnp.nan)
        else:
            args[3] = args[3].at[assembly].set(jnp.inf)
        (_, (costs, flags, product_total, objective_total)), derivatives = evaluate_and_grad(*args)
        records.append(dict(name=name, flags=np.asarray(flags).tolist(),
            nan=np.isnan(np.asarray(costs)).tolist(), product_nan=bool(jnp.isnan(product_total)),
            objective_nan=bool(jnp.isnan(objective_total)),
            valid_gradient_finite=all(bool(jnp.all(jnp.isfinite(d))) for d in derivatives)))
    return records


def main(output: Path) -> None:
    records = {}
    whole_constants: SixCategoryConstants | None = None
    whole_inputs: tuple[jax.Array, ...] | None = None
    whole_run: CompiledRunner | None = None
    whole_direct_jit: DirectRunner | None = None
    zoned_constants: SixCategoryConstants | None = None
    zoned_inputs: tuple[jax.Array, ...] | None = None
    for name in ('whole', 'zoned', 'furniture', 'default_scattering', 'no_extension', 'changed_wall'):
        if name == 'whole':
            record, c, inputs, run, direct_runner = _measure(name, dynamic_scattering=True)
            whole_constants, whole_inputs, whole_run, whole_direct_jit = c, inputs, run, direct_runner
        elif name == 'zoned':
            record, c, inputs, _, _ = _measure(name)
            zoned_constants, zoned_inputs = c, inputs
        elif name == 'default_scattering':
            record, c, _, _, _ = _measure(name, compiled_run=whole_run, dynamic_scattering=True, direct_jit_fn=whole_direct_jit)
        elif name == 'changed_wall':
            record, c, _, _, _ = _measure(name, whole_constants, compiled_run=whole_run, dynamic_scattering=True, direct_jit_fn=whole_direct_jit)
        else:
            record, c, _, _, _ = _measure(name)
        records[name] = record
    scheme = cases.scheme_case('unavailable')
    c = cases.constants(scheme)
    inputs = cases.array_inputs(scheme, c)
    r = six_category_costs(c, *inputs)
    numpy = cases.numpy_result(scheme, np.asarray(inputs[4]))
    reflection = next(e for e in numpy.candidate.evaluations if e.category.value=='reflections_and_echo')
    unavailable = dict(jax_valid=bool(r.reflections_valid), jax_nan=bool(jnp.isnan(r.reflections_cost)),
        product_nan=bool(jnp.isnan(r.product_total)), objective_nan=bool(jnp.isnan(r.objective_total)),
        numpy_state=reflection.state.value, numpy_cost_missing=reflection.category_cost is None)
    grad = gradients(base_constants=zoned_constants, base_inputs=zoned_inputs)
    invalid = invalid_inputs(base_constants=whole_constants, base_inputs=whole_inputs)
    nonfinite = nonfinite_inputs(base_constants=zoned_constants, base_inputs=zoned_inputs)
    output.write_text(json.dumps(dict(cases=records, unavailable=unavailable, gradients=grad, invalid=invalid, nonfinite=nonfinite), allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
