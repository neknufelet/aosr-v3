"""#2067：消除 transfer_matrix 已驗路徑 debug.callback，解開六類與斜入射 JAX 持久化磁碟快取。

輕量考卷（不使用 heavy_probe_slot，不改 verify-shards.toml）：
- 子行程一律走 forward_cpu_pins(child_process_env(...)) 與隔離暫存快取目錄。
- B1：冷子行程驗 JAX_ENABLE_X64=false/true 具體值依實際 JAX 型別與運算語意拒收（直接與 JIT 常數）。
- B2：確認公開入口不再暴露預驗旗標，且客製核心／衍生陣列／直接 impedance_function 仍拒收壞角度。
- B3：確認外層 JIT、forward/compiled/lower 換陣列與 score_arrays 改綁皆拒收；只換 category_weights 與常態 evaluate 零驗證零 callback。
- 驗證斜入射、積分、空氣背襯、six_category_chain jit(objective) 與 SixCategorySinglePrecisionObjective 跨子行程 0 host callbacks 且暖啟 0 miss 命中。
"""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import jax.numpy as jnp
import numpy as np
import pytest

from aosr.config.construction_environment import construction_environment
from aosr.materials import construction_diff, transfer_matrix as tmm
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins

ROOT = Path(__file__).resolve().parents[2]


def _child_env(cache_dir: Path, *, enable_x64: bool = True, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=cache_dir))
    configure_jax(platforms="cpu", enable_x64=enable_x64, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), env["PYTHONPATH"]))
    if extra:
        env.update(extra)
    return env


def _run_py(cache_dir: Path, script: str, *args: str, enable_x64: bool = True, extra: dict[str, str] | None = None,
            timeout: int = 180) -> tuple[str, str]:
    proc = subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=ROOT,
        env=_child_env(cache_dir, enable_x64=enable_x64, extra=extra),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined
    return proc.stdout, combined


_CACHE_CHILD_SCRIPT = (
    "import json, logging, sys\n"
    "from pathlib import Path\n"
    "logging.basicConfig(level=logging.INFO, force=True)\n"
    "import jax, jax.numpy as jnp\n"
    "from aosr.config.construction_environment import construction_environment\n"
    "from aosr.gradient import material_gradient as g, run\n"
    "from aosr.gradient.six_category_gpu import SixCategorySinglePrecisionObjective\n"
    "from aosr.materials import transfer_matrix as tmm\n"
    "from aosr.materials.construction_diff import build_template, surface_impedance_from_parameters\n"
    "from aosr.materials.construction_models import Assembly\n"
    "from tests.engine import _gpu_memory_2024_probe as probe\n"
    "mode, cache_root = sys.argv[1], Path(sys.argv[2])\n"
    "def eval_tmm():\n"
    "    preset = next(p for p in run.presets_table() if p.id == 'glass_wool_48k_50mm')\n"
    "    mat = Assembly.model_validate(preset.material)\n"
    "    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)\n"
    "    freqs = jnp.asarray([100.0, 500.0, 1000.0])\n"
    "    angles = tmm.diffuse_incidence_angles_deg([0.0, 80.0, 10.0], method='paris')\n"
    "    tmpl = build_template(mat, freqs, air=air, ranges=ranges)\n"
    "    params = tmpl.baseline_parameters()\n"
    "    if mode == 'oblique_closed':\n"
    "        return jax.jit(lambda p, f: surface_impedance_from_parameters(tmpl, p, f, air=air, incidence_angles_deg=angles))(params, freqs)\n"
    "    if mode == 'integration_closed':\n"
    "        z = jnp.ones((3, angles.size), dtype=jnp.complex128) * (400.0 + 10.0j)\n"
    "        return jax.jit(lambda v: tmm.diffuse_absorption_coefficient(v, angles, air=air))(z)\n"
    "    def eval_air(f):\n"
    "        layer = tmm.air_layer(f, jnp.asarray(0.03), air=air, incidence_angles_deg=angles)\n"
    "        return tmm.compute([layer], air=air, incidence_angles_deg=angles, backing='air')[0]\n"
    "    return jax.jit(eval_air)(freqs)\n"
    "if mode in ('oblique_closed', 'integration_closed', 'backing_air_closed'):\n"
    "    out = eval_tmm().block_until_ready()\n"
    "    shape, value = list(out.shape), None\n"
    "elif mode == 'chain_double':\n"
    "    room = probe.model(probe.CORNERS)\n"
    "    problem, _, _ = probe.loaded(room, probe.CORNERS, 'cpu')\n"
    "    theta = jnp.asarray(g.baseline_theta(problem.designs), dtype=jnp.float64)\n"
    "    val, _ = jax.jit(problem.objective)(theta)\n"
    "    val.block_until_ready()\n"
    "    shape, value = list(val.shape), float(val).hex()\n"
    "elif mode == 'gpu_single':\n"
    "    room = probe.model(probe.CORNERS)\n"
    "    problem, _, _ = probe.loaded(room, probe.CORNERS, 'gpu')\n"
    "    single = problem.objective\n"
    "    assert isinstance(single, SixCategorySinglePrecisionObjective)\n"
    "    theta = jnp.asarray(g.baseline_theta(problem.designs), dtype=jnp.float64)\n"
    "    fwd, _ = single(theta)\n"
    "    (ev, _), grad = single.evaluate(theta)\n"
    "    jax.block_until_ready((fwd, ev, grad))\n"
    "    shape, value = list(grad.shape), [float(fwd).hex(), float(ev).hex(), float(grad.sum()).hex()]\n"
    "else:\n"
    "    raise ValueError(mode)\n"
    "files = sorted(p.name for p in cache_root.rglob('*') if p.is_file())\n"
    "print('PAYLOAD=' + json.dumps({'shape': shape, 'value': value, 'count': len(files), 'files': files}))\n"
)


def _run_cache_child(cache_dir: Path, mode: str) -> tuple[str, dict[str, object]]:
    stdout, combined = _run_py(cache_dir, _CACHE_CHILD_SCRIPT, mode, str(cache_dir), extra={"JAX_EXPLAIN_CACHE_MISSES": "1"})
    line = next(row for row in stdout.splitlines() if row.startswith("PAYLOAD="))
    return combined, cast(dict[str, object], json.loads(line.removeprefix("PAYLOAD=")))


@pytest.mark.parametrize(
    ("mode", "expected_jit_name"),
    [
        ("oblique_closed", "jit__lambda"),
        ("integration_closed", "jit__lambda"),
        ("backing_air_closed", "jit_eval_air"),
        ("chain_double", "jit_objective"),
        ("gpu_single", "jit_single"),
    ],
)
def test_concrete_and_six_category_paths_persist_and_hit_across_subprocesses(
    tmp_path: Path, mode: str, expected_jit_name: str
) -> None:
    cache_dir = tmp_path / f"cache_{mode}"
    cold_log, cold = _run_cache_child(cache_dir, mode)
    assert "because it uses host callbacks" not in cold_log, cold_log
    assert f"Writing {expected_jit_name} to persistent compilation cache" in cold_log, cold_log
    assert cast(int, cold["count"]) > 0

    warm_log, warm = _run_cache_child(cache_dir, mode)
    assert "because it uses host callbacks" not in warm_log, warm_log
    assert "PERSISTENT COMPILATION CACHE MISS" not in warm_log, warm_log
    assert warm["files"] == cold["files"]
    assert warm["shape"] == cold["shape"]
    assert warm["value"] == cold["value"]


_B1_PRECISION_SCRIPT = (
    "import jax, jax.numpy as jnp, numpy as np\n"
    "from aosr.config.construction_environment import construction_environment\n"
    "from aosr.materials import transfer_matrix as tmm\n"
    "air, _ = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)\n"
    "f = jnp.array([500.0])\n"
    "layer = tmm.air_layer(f, jnp.array(0.03), air=air)\n"
    "x64 = jax.config.jax_enable_x64\n"
    "edge = float(np.nextafter(90.0, 0.0))\n"
    "def must_reject(label, fn):\n"
    "    try:\n"
    "        jax.block_until_ready(fn())\n"
    "    except ValueError:\n"
    "        return\n"
    "    raise AssertionError(f'{label} (x64={x64}) should have raised ValueError')\n"
    "def must_accept(label, fn):\n"
    "    out = np.asarray(jax.block_until_ready(fn()))\n"
    "    assert np.all(np.isfinite(out)), f'{label} (x64={x64}) returned non-finite {out}'\n"
    "if not x64:\n"
    "    must_reject('edge_direct', lambda: tmm.air_layer(f, jnp.array(0.03), air=air, incidence_angles_deg=edge))\n"
    "    must_reject('edge_jit', lambda: jax.jit(lambda q: tmm.air_layer(q, jnp.array(0.03), air=air, incidence_angles_deg=edge))(f))\n"
    "    for grid in ([np.nextafter(edge, 0.0), edge], [30.0, 30.0000001]):\n"
    "        arr = np.asarray(grid)\n"
    "        must_reject(f'field_{grid}', lambda a=arr: tmm.field_impedance(jnp.array([[430.0, 500.0]]), a))\n"
    "        must_reject(f'diffuse_{grid}', lambda a=arr: tmm.diffuse_absorption_coefficient(jnp.array([[430.0, 500.0]]), a, air=air))\n"
    "    for area in (1e-50, 1e50):\n"
    "        must_reject(f'pipe_{area}', lambda a=area: tmm.unflanged_pipe_radiation_load(f, air=air, radiation_area_m2=a))\n"
    "        must_reject(f'pipe_jit_{area}', lambda a=area: jax.jit(lambda q: tmm.unflanged_pipe_radiation_load(q, air=air, radiation_area_m2=a))(f))\n"
    "        must_reject(f'air_{area}', lambda a=area: tmm.compute([layer], air=air, backing='air', radiation_area_m2=a)[0])\n"
    "        must_reject(f'air_jit_{area}', lambda a=area: jax.jit(lambda l: tmm.compute([l], air=air, backing='air', radiation_area_m2=a)[0])(layer))\n"
    "else:\n"
    "    must_accept('edge_direct', lambda: tmm.air_layer(f, jnp.array(0.03), air=air, incidence_angles_deg=edge))\n"
    "    must_accept('pipe_1e-50', lambda: tmm.unflanged_pipe_radiation_load(f, air=air, radiation_area_m2=1e-50))\n"
    "    must_accept('pipe_1e50', lambda: tmm.unflanged_pipe_radiation_load(f, air=air, radiation_area_m2=1e50))\n"
    "    must_accept('field_close', lambda: tmm.field_impedance(jnp.array([[430.0, 500.0]]), np.asarray([30.0, 30.0000001])))\n"
    "    must_reject('pipe_denormal', lambda: tmm.unflanged_pipe_radiation_load(f, air=air, radiation_area_m2=1e-310))\n"
    "    must_reject('pipe_denormal_jit', lambda: jax.jit(lambda q: tmm.unflanged_pipe_radiation_load(q, air=air, radiation_area_m2=1e-310))(f))\n"
    "    must_reject('air_denormal', lambda: tmm.compute([layer], air=air, backing='air', radiation_area_m2=1e-310)[0])\n"
    "    must_reject('air_denormal_jit', lambda: jax.jit(lambda l: tmm.compute([l], air=air, backing='air', radiation_area_m2=1e-310)[0])(layer))\n"
    "print('OK')\n"
)


@pytest.mark.parametrize("enable_x64", [False, True])
def test_concrete_validation_matches_effective_jax_dtype_and_semantics(tmp_path: Path, enable_x64: bool) -> None:
    stdout, _ = _run_py(tmp_path / f"b1_{enable_x64}", _B1_PRECISION_SCRIPT, enable_x64=enable_x64)
    assert stdout.strip().endswith("OK"), stdout


def test_public_apis_do_not_expose_prevalidation_bypasses() -> None:
    for fn in (construction_diff.surface_impedance_from_parameters, construction_diff.measured_table_impedance):
        assert "angles_prevalidated" not in inspect.signature(fn).parameters
    assert not hasattr(tmm, "prevalidated_angles")


_SIX_CATEGORY_SECURITY_SCRIPT = (
    "from unittest.mock import patch\n"
    "import jax, jax.numpy as jnp, numpy as np\n"
    "from jax.extend import core as jax_core\n"
    "from aosr.config.construction_environment import construction_environment\n"
    "from aosr.gradient import material_gradient as g, run, six_category_chain as chain, six_category_gpu as gpu\n"
    "from aosr.gradient.six_category_gpu import SixCategorySinglePrecisionObjective, double_precision_score_arrays, score_array_names\n"
    "from aosr.materials import transfer_matrix as tmm\n"
    "from aosr.materials.construction_diff import build_template\n"
    "from aosr.materials.construction_models import Assembly\n"
    "from tests.engine import _gpu_memory_2024_probe as probe\n"
    "def callbacks(j):\n"
    "    found = []\n"
    "    for eqn in j.eqns:\n"
    "        if 'callback' in eqn.primitive.name: found.append(eqn.primitive.name)\n"
    "        for val in eqn.params.values():\n"
    "            if isinstance(val, jax_core.ClosedJaxpr): found.extend(callbacks(val.jaxpr))\n"
    "            elif isinstance(val, jax_core.Jaxpr): found.extend(callbacks(val))\n"
    "    return sorted(set(found))\n"
    "def must_reject(label, fn, exc=(ValueError, RuntimeError)):\n"
    "    try: jax.block_until_ready(fn())\n"
    "    except exc: return\n"
    "    raise AssertionError(f'{label} should have been rejected')\n"
    "room = probe.model(probe.CORNERS)\n"
    "cpu_problem, _, _ = probe.loaded(room, probe.CORNERS, 'cpu')\n"
    "theta = jnp.asarray(g.baseline_theta(cpu_problem.designs), dtype=jnp.float64)\n"
    "assert callbacks(jax.make_jaxpr(cpu_problem.objective)(theta).jaxpr) == []\n"
    "assert callbacks(jax.make_jaxpr(jax.value_and_grad(cpu_problem.objective, has_aux=True))(theta).jaxpr) == []\n"
    "gpu_problem, calls, _ = probe.loaded(room, probe.CORNERS, 'gpu')\n"
    "_, kwargs = calls[0]\n"
    "single = gpu_problem.objective\n"
    "assert isinstance(single, SixCategorySinglePrecisionObjective)\n"
    "base = probe.constants(probe.CORNERS)\n"
    "names = score_array_names(base)\n"
    "good = single.score_arrays\n"
    "assert 'angles_deg' in names and 'paris_angles_deg' in names\n"
    "assert callbacks(jax.make_jaxpr(single)(theta).jaxpr) == []\n"
    "assert callbacks(jax.make_jaxpr(single.evaluate)(theta).jaxpr) == []\n"
    "def swap(field, val): return tuple(val if n == field else a for n, a in zip(names, good, strict=True))\n"
    "with patch.object(gpu, 'validate_score_angles', side_effect=AssertionError('revalidated')), \\\n"
    "     patch.object(gpu, '_validate_concrete_angle_pair', side_effect=AssertionError('revalidated')), \\\n"
    "     patch.object(tmm, '_validate_angles_deg', side_effect=AssertionError('revalidated')):\n"
    "    val, _ = single(theta)\n"
    "    (ev, _), grad = single.evaluate(theta)\n"
    "    cw = good[names.index('category_weights')]\n"
    "    swapped = single.forward(theta, single.constants, swap('category_weights', cw * 2.0))[0]\n"
    "assert bool(jnp.isfinite(val)) and bool(jnp.isfinite(ev)) and bool(jnp.all(jnp.isfinite(grad))) and float(swapped) != float(val)\n"
    "paris = good[names.index('paris_angles_deg')]\n"
    "bad_paris = paris.at[0].set(-1.0)\n"
    "bad_arrays = swap('paris_angles_deg', bad_paris)\n"
    "must_reject('forward_bad', lambda: single.forward(theta, single.constants, bad_arrays), (ValueError,))\n"
    "must_reject('compiled_bad', lambda: single.compiled(theta, single.constants, bad_arrays), (ValueError,))\n"
    "must_reject('lower_bad', lambda: single.compiled.lower(theta, single.constants, bad_arrays), (ValueError,))\n"
    "single.score_arrays = bad_arrays\n"
    "must_reject('rebind_call', lambda: single(theta), (ValueError,))\n"
    "must_reject('rebind_eval', lambda: single.evaluate(theta), (ValueError,))\n"
    "single.score_arrays = good\n"
    "air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)\n"
    "f = jnp.array([500.0])\n"
    "preset = next(p for p in run.presets_table() if p.id == 'glass_wool_48k_50mm')\n"
    "mat = Assembly.model_validate(preset.material)\n"
    "tmpl = build_template(mat, f, air=air, ranges=ranges)\n"
    "params = tmpl.baseline_parameters()\n"
    "custom = SixCategorySinglePrecisionObjective(\n"
    "    lambda t, r, s: (chain._angle_impedance(mat, tmpl, params, f, t[:1], air=air).real.sum(), ()),\n"
    "    single.constants, base, device_constants=single.constants, score_arrays=good)\n"
    "must_reject('custom_theta_bad', lambda: custom(jnp.array([90.0])))\n"
    "eval_z = chain.impedance_function(tuple(gpu_problem.designs), base, air=kwargs['air'], ranges=kwargs['ranges'], single_precision=True)\n"
    "def z_kernel(t, r, s): return eval_z(t, s)[3].real.sum(), ()\n"
    "def mod_kernel(t, r, s): return z_kernel(t, r, s._replace(paris_angles_deg=s.paris_angles_deg.at[0].set(-1.0)))\n"
    "must_reject('impedance_modified', lambda: SixCategorySinglePrecisionObjective(mod_kernel, single.constants, base, device_constants=single.constants, score_arrays=good)(theta))\n"
    "outer = jax.jit(lambda q: SixCategorySinglePrecisionObjective(z_kernel, single.constants, base, device_constants=single.constants, score_arrays=swap('paris_angles_deg', q), _trusted_angle_fields=True)(theta))\n"
    "must_reject('outer_jit_bad', lambda: outer(bad_paris))\n"
    "for field, bad_val in (('angles_deg', np.asarray([90.0])), ('paris_angles_deg', np.asarray([30.0])), ('paris_angles_deg', np.asarray([30.0, 30.0])), ('paris_angles_deg', np.asarray([60.0, 30.0]))):\n"
    "    bad_c = base._replace(**{field: bad_val})\n"
    "    must_reject(f'double_arrays_{field}', lambda c=bad_c: double_precision_score_arrays(c), (ValueError,))\n"
    "    must_reject(f'factory_{field}', lambda c=bad_c: chain.six_category_chain_objective(room, gpu_problem.designs, base.objective(), c, air=kwargs['air'], ranges=kwargs['ranges'], frequencies=c.fem_frequencies_hz, scattering_by_wall=None), (ValueError,))\n"
    "print('OK')\n"
)


_LOWER_COMPILE_GUARD_SCRIPT = (
    "from unittest.mock import patch\n"
    "import jax, jax.numpy as jnp, numpy as np\n"
    "from aosr.gradient import material_gradient as g, six_category_chain as chain, six_category_gpu as gpu\n"
    "from aosr.gradient.six_category_gpu import SixCategorySinglePrecisionObjective\n"
    "from aosr.materials import transfer_matrix as tmm\n"
    "from tests.engine import _gpu_memory_2024_probe as probe\n"
    "room = probe.model(probe.CORNERS)\n"
    "problem, calls, _ = probe.loaded(room, probe.CORNERS, 'gpu')\n"
    "args, kw = calls[0]\n"
    "single = problem.objective\n"
    "assert isinstance(single, SixCategorySinglePrecisionObjective)\n"
    "theta = jnp.asarray(g.baseline_theta(problem.designs), dtype=jnp.float64)\n"
    "names = single.dynamic_names\n"
    "good = single.score_arrays\n"
    "def swap(field, val): return tuple(val if n == field else a for n, a in zip(names, good, strict=True))\n"
    "ang_idx, paris_idx, cw_idx = names.index('angles_deg'), names.index('paris_angles_deg'), names.index('category_weights')\n"
    "bad_ang = swap('angles_deg', good[ang_idx].at[2].set(-1.0))\n"
    "bad_paris = swap('paris_angles_deg', good[paris_idx].at[0].set(-1.0))\n"
    "doubled = swap('category_weights', good[cw_idx] * 2.0)\n"
    "def obj_val(fn_is_grad, out): return float(out[0][0] if fn_is_grad else out[0])\n"
    "for label, fn, is_grad in (('forward', single.forward, False), ('compiled', single.compiled, True)):\n"
    "    lowered = fn.lower(theta, single.constants, good)\n"
    "    assert 'func.func public @main' in lowered.as_text()\n"
    "    run = lowered.compile()\n"
    "    with patch.object(gpu, '_validate_concrete_angle_pair', side_effect=AssertionError('revalidated')), \\\n"
    "         patch.object(tmm, '_validate_angles_deg', side_effect=AssertionError('revalidated')):\n"
    "        base_v = obj_val(is_grad, jax.block_until_ready(run(theta, single.constants, good)))\n"
    "        dbl_v = obj_val(is_grad, jax.block_until_ready(run(theta, single.constants, doubled)))\n"
    "    assert np.isfinite(base_v) and np.isclose(dbl_v, base_v * 2.0, rtol=1e-12, atol=0.0), (label, base_v, dbl_v)\n"
    "    for bad_label, bad_arr in (('angles_deg', bad_ang), ('paris_angles_deg', bad_paris)):\n"
    "        try:\n"
    "            jax.block_until_ready(run(theta, single.constants, bad_arr))\n"
    "        except ValueError:\n"
    "            continue\n"
    "        raise AssertionError(f'{label}.lower().compile() accepted bad {bad_label}')\n"
    "np_arrays = list(good)\n"
    "np_arrays[ang_idx] = np.array(np.asarray(good[ang_idx]), copy=True)\n"
    "np_arrays[paris_idx] = np.array(np.asarray(good[paris_idx]), copy=True)\n"
    "np_single = chain.six_category_chain_objective(*args, **{**kw, 'score_arrays': tuple(np_arrays)})\n"
    "assert isinstance(np_single, SixCategorySinglePrecisionObjective)\n"
    "assert np.isfinite(float(np_single(theta)[0]))\n"
    "np_arrays[paris_idx][0] = -1.0\n"
    "for label, call in (('np_call', lambda: np_single(theta)), ('np_eval', lambda: np_single.evaluate(theta))):\n"
    "    try:\n"
    "        jax.block_until_ready(call())\n"
    "    except (ValueError, RuntimeError):\n"
    "        continue\n"
    "    raise AssertionError(f'{label} accepted mutated writable numpy array')\n"
    "print('OK')\n"
)


def test_lower_compile_and_writable_numpy_arrays_cannot_bypass_validation(tmp_path: Path) -> None:
    stdout, _ = _run_py(tmp_path / "lower_guard", _LOWER_COMPILE_GUARD_SCRIPT, timeout=240)
    assert stdout.strip().endswith("OK"), stdout


def test_six_category_security_and_zero_revalidation(tmp_path: Path) -> None:
    stdout, _ = _run_py(tmp_path / "six_sec", _SIX_CATEGORY_SECURITY_SCRIPT, timeout=240)
    assert stdout.strip().endswith("OK"), stdout


def test_invalid_concrete_angles_area_and_integration_grids_raise_value_error() -> None:
    air, _ = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    freqs = jnp.asarray([250.0, 500.0])
    for bad in ([-1.0], [90.0], [91.0], [np.nan], [np.inf], []):
        with pytest.raises(ValueError):
            tmm.air_layer(freqs, jnp.asarray(0.03), air=air, incidence_angles_deg=jnp.asarray(bad))
    for bad_area in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="radiation_area_m2"):
            tmm.unflanged_pipe_radiation_load(freqs, air=air, radiation_area_m2=bad_area)
        layer = tmm.air_layer(freqs, jnp.asarray(0.03), air=air, incidence_angles_deg=jnp.asarray([0.0, 30.0]))
        with pytest.raises(ValueError, match="radiation_area_m2"):
            tmm.compute([layer], air=air, incidence_angles_deg=jnp.asarray([0.0, 30.0]), backing="air", radiation_area_m2=bad_area)
    for bad_grid in ([30.0], [30.0, 30.0], [60.0, 30.0], [0.0, 90.0], [0.0, np.nan]):
        with pytest.raises(ValueError):
            tmm.field_impedance(jnp.ones((2, len(bad_grid))), jnp.asarray(bad_grid))
        with pytest.raises(ValueError):
            tmm.diffuse_absorption_coefficient(jnp.ones((2, len(bad_grid))), jnp.asarray(bad_grid), air=air)


_DYNAMIC_REJECT_SCRIPT = (
    "import jax, jax.numpy as jnp\n"
    "from aosr.config.construction_environment import construction_environment\n"
    "from aosr.gradient import run\n"
    "from aosr.materials import transfer_matrix as tmm\n"
    "from aosr.materials.construction_diff import build_template, surface_impedance_from_parameters\n"
    "from aosr.materials.construction_models import Assembly\n"
    "air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)\n"
    "freqs = jnp.asarray([500.0])\n"
    "def check_rejected(label, fn, arg):\n"
    "    try: jax.jit(fn)(arg).block_until_ready()\n"
    "    except (ValueError, RuntimeError): return\n"
    "    raise AssertionError(f'{label} should have been rejected')\n"
    "check_rejected('jit_grazing', lambda q: tmm.air_layer(freqs, jnp.asarray(0.03), air=air, incidence_angles_deg=q), jnp.asarray([90.0]))\n"
    "check_rejected('jit_area', lambda s: tmm.unflanged_pipe_radiation_load(freqs, air=air, radiation_area_m2=s), jnp.asarray(0.0))\n"
    "check_rejected('jit_noninc', lambda q: tmm.diffuse_absorption_coefficient(jnp.ones((1, 2)), q, air=air), jnp.asarray([60.0, 30.0]))\n"
    "preset = next(p for p in run.presets_table() if p.id == 'glass_wool_48k_50mm')\n"
    "tmpl = build_template(Assembly.model_validate(preset.material), freqs, air=air, ranges=ranges)\n"
    "params = tmpl.baseline_parameters()\n"
    "check_rejected('unvalidated_diff', lambda q: surface_impedance_from_parameters(tmpl, params, freqs, air=air, incidence_angles_deg=q), jnp.asarray([90.0]))\n"
    "def other_tracer(pair):\n"
    "    valid, bad = pair\n"
    "    with tmm._prevalidated_angles(valid): return tmm.air_layer(freqs, jnp.asarray(0.03), air=air, incidence_angles_deg=bad)\n"
    "check_rejected('other_tracer_in_scope', other_tracer, (jnp.asarray([30.0]), jnp.asarray([90.0])))\n"
)


def test_unvalidated_dynamic_tracers_still_rejected(tmp_path: Path) -> None:
    _run_py(tmp_path / "reject_cache", _DYNAMIC_REJECT_SCRIPT)
