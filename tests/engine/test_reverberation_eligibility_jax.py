"""第三階段顯卡六類評分要套殘響的三條排名資格（逐塊審主線第六步 agy 高 6-24）。

CPU 排名（ranking + reverberation_cost）對「關鍵帶 125／250 Hz 量不到、不可估帶超過 2、可估帶少於 4」的方案判未評估；
修前 JAX 六類只看類代價是不是有限，同一個方案照樣算有效，難算的帶被剔出分母，總分反而更低、可能被選中。
"""
from __future__ import annotations

import itertools
import os
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.runtime import child_process_env, configure_jax
from aosr.scoring.reverberation_cost import eligibility_rules, target_intervals
from aosr.scoring.reverberation_cost_jax import reverberation_eligibility, reverberation_eligible
from tests.engine._cpu_pins import forward_cpu_pins

PURPOSE = "dedicated_two_channel_listening_room"


def test_every_unavailable_pattern_matches_the_three_registry_rules() -> None:
    purpose = load_quality_targets(config_path("quality_targets.toml")).purpose(PURPOSE)
    centers = tuple(target_intervals(purpose))
    max_unavailable, critical, min_valid = eligibility_rules(purpose)
    rules = reverberation_eligibility(purpose)
    assert critical and set(critical) <= set(centers)
    for pattern in itertools.product((False, True), repeat=len(centers)):
        missing = [center for center, gone in zip(centers, pattern, strict=True) if gone]
        expected = (len(missing) <= max_unavailable and not set(missing) & set(critical)
                    and len(centers) - len(missing) >= min_valid)
        assert bool(reverberation_eligible(rules, jnp.asarray(pattern))) is expected, (pattern, missing)


def _check_critical_band_makes_reverberation_unavailable() -> None:
    from aosr.physics.late_decay_jax import LateDecayGeometry, late_decay_arrays
    from aosr.scoring import six_category_jax as six
    from tests.engine import _six_category_jax_cases as cases

    c = cases.constants(cases.scheme_case("whole"))
    centers = tuple(float(center) for center in target_intervals(
        load_quality_targets(config_path("quality_targets.toml")).purpose(PURPOSE)))
    good = jnp.full((len(c.late_patch_areas), len(c.union_frequencies_hz)), .3, dtype=jnp.float64)

    def starved(bands: tuple[float, ...]) -> jnp.ndarray:
        """把指定幾個八度帶裡每個衰減頻點的吸音率壓到幾乎零，那幾帶衰減不夠深、判不可估。"""
        rows = [index for index, center in enumerate(centers) if center in bands]
        members = np.flatnonzero(np.any(np.asarray(c.decay_band_mask)[rows], axis=0))
        return good.at[:, jnp.asarray(c.decay_indices[members])].set(.001)

    geometry = LateDecayGeometry(c.form_factors, c.late_patch_areas, float(c.collision_frequency_hz))
    decay = late_decay_arrays(geometry, starved((125.0,))[:, jnp.asarray(c.decay_indices)])
    assert not bool(jnp.all(decay.valid)), "125 Hz 那幾點要衰減不夠深"
    cost, _, _ = six._reverberation(c, good)
    assert bool(jnp.isfinite(cost)), "全部可估要有限"
    # 關鍵帶 125 Hz 量不到：CPU 排名判未評估，JAX 這一類也要不可估（修前有限，而且比全部可估時還低）。
    cost, bands, _ = six._reverberation(c, starved((125.0,)))
    assert int(bands) == len(centers) - 1 and not bool(jnp.isfinite(cost)), (float(cost), int(bands))
    # 三個非關鍵帶量不到（超過上限 2）：也不可估；只缺一個非關鍵帶照算。
    cost, bands, _ = six._reverberation(c, starved((1000.0, 2000.0, 4000.0)))
    assert int(bands) == len(centers) - 3 and not bool(jnp.isfinite(cost)), (float(cost), int(bands))
    cost, bands, _ = six._reverberation(c, starved((1000.0,)))
    assert int(bands) == len(centers) - 1 and bool(jnp.isfinite(cost)), (float(cost), int(bands))


def test_a_critical_band_out_or_too_many_bands_out_makes_jax_reverberation_unavailable() -> None:
    env = forward_cpu_pins(child_process_env(threads=1)).copy()
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    script = ("from tests.engine.test_reverberation_eligibility_jax import "
              "_check_critical_band_makes_reverberation_unavailable as check; check()")
    run = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
