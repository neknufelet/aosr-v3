"""#2067：消除 transfer_matrix 已驗路徑 debug.callback，解開六類與斜入射 JAX 持久化磁碟快取。

輕量考卷（不使用 heavy_probe_slot，不改 verify-shards.toml）：
- 子行程一律走 forward_cpu_pins(child_process_env(...)) 與隔離的暫存快取目錄。
- 驗證具體值與預驗動態角度皆 0 次 host callbacks 警告、確實寫入並跨子行程命中持久化快取。
- 驗證 six_category_chain 的 objective／value_and_grad 與 SixCategorySinglePrecisionObjective
  的 single／evaluate 計算圖不含任何 debug callback 原語，且 evaluate() 不再呼叫主機端驗證。
- 驗證所有無效具體值／六類常數／動態未預驗 Tracer（含 jit_grazing）維持同步或執行期拒收。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aosr.config.construction_environment import construction_environment
from aosr.materials import transfer_matrix as tmm
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins

ROOT = Path(__file__).resolve().parents[2]


def _child_env(cache_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=cache_dir))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), env["PYTHONPATH"]))
    if extra:
        env.update(extra)
    return env


def _run_cache_child(cache_dir: Path, mode: str) -> tuple[str, dict[str, object]]:
    script = (
        "import json, logging, sys\n"
        "from pathlib import Path\n"
        "logging.basicConfig(level=logging.INFO, force=True)\n"
        "import jax, jax.numpy as jnp\n"
        "from aosr.config.construction_environment import construction_environment\n"
        "from aosr.gradient import run\n"
        "from aosr.materials import transfer_matrix as tmm\n"
        "from aosr.materials.construction_diff import build_template, surface_impedance_from_parameters\n"
        "from aosr.materials.construction_models import Assembly\n"
        "mode, cache_root = sys.argv[1], Path(sys.argv[2])\n"
        "preset = next(p for p in run.presets_table() if p.id == 'glass_wool_48k_50mm')\n"
        "mat = Assembly.model_validate(preset.material)\n"
        "air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)\n"
        "freqs = jnp.asarray([100.0, 500.0, 1000.0])\n"
        "angles = tmm.diffuse_incidence_angles_deg([0.0, 80.0, 10.0], method='paris')\n"
        "tmpl = build_template(mat, freqs, air=air, ranges=ranges)\n"
        "params = tmpl.baseline_parameters()\n"
        "if mode == 'oblique_closed':\n"
        "    fn = jax.jit(lambda p, f: surface_impedance_from_parameters(tmpl, p, f, air=air, incidence_angles_deg=angles))\n"
        "    out = fn(params, freqs).block_until_ready()\n"
        "elif mode == 'oblique_prevalidated':\n"
        "    tmm.validate_angles_deg(angles)\n"
        "    fn = jax.jit(lambda p, f, a: surface_impedance_from_parameters(tmpl, p, f, air=air, incidence_angles_deg=a, angles_prevalidated=True))\n"
        "    out = fn(params, freqs, angles).block_until_ready()\n"
        "elif mode == 'integration_closed':\n"
        "    z = jnp.ones((3, angles.size), dtype=jnp.complex128) * (400.0 + 10.0j)\n"
        "    fn = jax.jit(lambda v: tmm.diffuse_absorption_coefficient(v, angles, air=air))\n"
        "    out = fn(z).block_until_ready()\n"
        "elif mode == 'backing_air_closed':\n"
        "    def eval_air(f):\n"
        "        layer = tmm.air_layer(f, jnp.asarray(0.03), air=air, incidence_angles_deg=angles)\n"
        "        return tmm.compute([layer], air=air, incidence_angles_deg=angles, backing='air')[0]\n"
        "    out = jax.jit(eval_air)(freqs).block_until_ready()\n"
        "else:\n"
        "    raise ValueError(mode)\n"
        "files = sorted(p.name for p in cache_root.rglob('*') if p.is_file())\n"
        "print('PAYLOAD=' + json.dumps({'shape': list(out.shape), 'count': len(files), 'files': files}))\n"
    )
    env = _child_env(cache_dir, {"JAX_EXPLAIN_CACHE_MISSES": "1"})
    proc = subprocess.run(
        [sys.executable, "-c", script, mode, str(cache_dir)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined
    payload_line = next(line for line in proc.stdout.splitlines() if line.startswith("PAYLOAD="))
    return combined, cast(dict[str, object], json.loads(payload_line.removeprefix("PAYLOAD=")))


@pytest.mark.parametrize(
    ("mode", "expected_jit_name"),
    [
        ("oblique_closed", "jit__lambda"),
        ("oblique_prevalidated", "jit__lambda"),
        ("integration_closed", "jit__lambda"),
        ("backing_air_closed", "jit_eval_air"),
    ],
)
def test_concrete_and_prevalidated_paths_persist_and_hit_across_subprocesses(
    tmp_path: Path, mode: str, expected_jit_name: str
) -> None:
    cache_dir = tmp_path / f"cache_{mode}"
    cold_log, cold = _run_cache_child(cache_dir, mode)
    assert "because it uses host callbacks" not in cold_log, cold_log
    assert f"Writing {expected_jit_name} to persistent compilation cache" in cold_log, cold_log
    assert cast(int, cold["count"]) > 0

    warm_log, warm = _run_cache_child(cache_dir, mode)
    assert "because it uses host callbacks" not in warm_log, warm_log
    assert f"PERSISTENT COMPILATION CACHE MISS for '{expected_jit_name}'" not in warm_log, warm_log
    assert f"Writing {expected_jit_name} to persistent compilation cache" not in warm_log, warm_log
    assert warm["files"] == cold["files"]
    assert warm["shape"] == cold["shape"]


_SIX_CATEGORY_CHECK_SCRIPT = (
    "from unittest.mock import patch\n"
    "import jax, jax.numpy as jnp, numpy as np\n"
    "from jax.extend import core as jax_core\n"
    "from aosr.gradient import material_gradient as g, six_category_chain as chain, six_category_gpu as gpu\n"
    "from aosr.gradient.six_category_gpu import SixCategorySinglePrecisionObjective, double_precision_score_arrays, score_array_names\n"
    "from tests.engine import _gpu_memory_2024_probe as probe\n"
    "def callbacks(j):\n"
    "    found = []\n"
    "    for eqn in j.eqns:\n"
    "        if 'callback' in eqn.primitive.name:\n"
    "            found.append(eqn.primitive.name)\n"
    "        for val in eqn.params.values():\n"
    "            if isinstance(val, jax_core.ClosedJaxpr):\n"
    "                found.extend(callbacks(val.jaxpr))\n"
    "            elif isinstance(val, jax_core.Jaxpr):\n"
    "                found.extend(callbacks(val))\n"
    "    return sorted(set(found))\n"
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
    "assert 'angles_deg' in names and 'paris_angles_deg' in names\n"
    "assert callbacks(jax.make_jaxpr(single)(theta).jaxpr) == []\n"
    "assert callbacks(jax.make_jaxpr(single.evaluate)(theta).jaxpr) == []\n"
    "with patch.object(gpu, 'validate_score_angles', side_effect=AssertionError('revalidated')), \\\n"
    "     patch.object(gpu, '_validate_score_arrays_angles', side_effect=AssertionError('revalidated')):\n"
    "    val, _ = single(theta)\n"
    "    (eval_val, _), grad = single.evaluate(theta)\n"
    "assert bool(jnp.isfinite(val)) and bool(jnp.isfinite(eval_val)) and bool(jnp.all(jnp.isfinite(grad)))\n"
    "valid_arrays = double_precision_score_arrays(base)\n"
    "def unused_kernel(t, r, s):\n"
    "    raise AssertionError('must not enter kernel')\n"
    "def must_raise(label, fn):\n"
    "    try:\n"
    "        fn()\n"
    "    except ValueError:\n"
    "        return\n"
    "    raise AssertionError(f'{label} did not raise ValueError')\n"
    "bad_cases = [\n"
    "    ('angles_deg', np.asarray([90.0]), True),\n"
    "    ('angles_deg', np.asarray([-1.0]), True),\n"
    "    ('angles_deg', np.asarray([np.nan]), True),\n"
    "    ('paris_angles_deg', np.asarray([30.0]), False),\n"
    "    ('paris_angles_deg', np.asarray([30.0, 30.0]), False),\n"
    "    ('paris_angles_deg', np.asarray([60.0, 30.0]), False),\n"
    "    ('paris_angles_deg', np.asarray([0.0, 90.0]), True),\n"
    "]\n"
    "for field, bad_value, check_impedance_fn in bad_cases:\n"
    "    bad_constants = base._replace(**{field: bad_value})\n"
    "    must_raise(f'double_arrays:{field}', lambda c=bad_constants: double_precision_score_arrays(c))\n"
    "    must_raise(f'chain_factory:{field}', lambda c=bad_constants: chain.six_category_chain_objective(\n"
    "        room, gpu_problem.designs, base.objective(), c, air=kwargs['air'], ranges=kwargs['ranges'],\n"
    "        frequencies=c.fem_frequencies_hz, scattering_by_wall=None))\n"
    "    if check_impedance_fn:\n"
    "        must_raise(f'impedance_fn:{field}', lambda c=bad_constants: chain._impedance_function(\n"
    "            gpu_problem.designs, c, air=kwargs['air'], ranges=kwargs['ranges']))\n"
    "    tampered = tuple(jnp.asarray(bad_value) if name == field else arr for name, arr in zip(names, valid_arrays, strict=True))\n"
    "    must_raise(f'single_init:{field}', lambda s=tampered: SixCategorySinglePrecisionObjective(\n"
    "        unused_kernel, single.constants, base, score_arrays=s))\n"
    "print('OK')\n"
)


def test_six_category_chain_jaxprs_no_eval_revalidation_and_host_rejections(tmp_path: Path) -> None:
    """在雙精度子行程驗六類鏈零 callback、evaluate 不重驗、以及無效 angles_deg／paris_angles_deg 同步拒收。"""
    env = _child_env(tmp_path / "six_cat_cache")
    proc = subprocess.run(
        [sys.executable, "-c", _SIX_CATEGORY_CHECK_SCRIPT],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().endswith("OK"), proc.stdout


def test_invalid_concrete_angles_area_and_integration_grids_raise_value_error() -> None:
    air, _ = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    freqs = jnp.asarray([250.0, 500.0])

    for bad in ([-1.0], [90.0], [91.0], [np.nan], [np.inf], []):
        with pytest.raises(ValueError):
            tmm.air_layer(freqs, jnp.asarray(0.03), air=air, incidence_angles_deg=jnp.asarray(bad))
        with pytest.raises(ValueError):
            tmm.validate_angles_deg(np.asarray(bad))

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
        with pytest.raises(ValueError):
            tmm.validate_integration_angles_deg(np.asarray(bad_grid))


def test_unvalidated_dynamic_tracers_still_rejected(tmp_path: Path) -> None:
    script = (
        "import jax, jax.numpy as jnp\n"
        "from aosr.config.construction_environment import construction_environment\n"
        "from aosr.gradient import run\n"
        "from aosr.materials import transfer_matrix as tmm\n"
        "from aosr.materials.construction_diff import build_template, surface_impedance_from_parameters\n"
        "from aosr.materials.construction_models import Assembly\n"
        "air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)\n"
        "freqs = jnp.asarray([500.0])\n"
        "def check_rejected(label, fn, arg):\n"
        "    try:\n"
        "        jax.jit(fn)(arg).block_until_ready()\n"
        "    except (ValueError, RuntimeError):\n"
        "        return\n"
        "    raise AssertionError(f'{label} should have been rejected')\n"
        "check_rejected('jit_grazing', lambda q: tmm.air_layer(freqs, jnp.asarray(0.03), air=air, incidence_angles_deg=q), jnp.asarray([90.0]))\n"
        "check_rejected('jit_area', lambda s: tmm.unflanged_pipe_radiation_load(freqs, air=air, radiation_area_m2=s), jnp.asarray(0.0))\n"
        "check_rejected('jit_noninc', lambda q: tmm.diffuse_absorption_coefficient(jnp.ones((1, 2)), q, air=air), jnp.asarray([60.0, 30.0]))\n"
        "preset = next(p for p in run.presets_table() if p.id == 'glass_wool_48k_50mm')\n"
        "tmpl = build_template(Assembly.model_validate(preset.material), freqs, air=air, ranges=ranges)\n"
        "params = tmpl.baseline_parameters()\n"
        "check_rejected('unvalidated_diff', lambda q: surface_impedance_from_parameters(tmpl, params, freqs, air=air, incidence_angles_deg=q), jnp.asarray([90.0]))\n"
        "def other_tracer_inside_scope(valid_and_bad):\n"
        "    valid, bad = valid_and_bad\n"
        "    with tmm.prevalidated_angles(valid):\n"
        "        return tmm.air_layer(freqs, jnp.asarray(0.03), air=air, incidence_angles_deg=bad)\n"
        "check_rejected('other_tracer_in_scope', other_tracer_inside_scope, (jnp.asarray([30.0]), jnp.asarray([90.0])))\n"
    )
    env = _child_env(tmp_path / "reject_cache")
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
