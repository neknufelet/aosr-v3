"""六乙 6-25：聲道匹配硬底線經六類組裝仍要淘汰。"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aosr.gradient.material_gradient import ChainObjective, DescentResult
from aosr.gradient.six_category_chain import SixCategoryChainAux
from aosr.physics.crossover_jax import CheckedBands
from aosr.scoring import six_category_jax as six
from aosr.scoring.timbre_cost_jax import cost_arrays
from tests.engine import _six_category_jax_cases as cases


def test_r6b_25_matching_floor_flags_six_category_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    # 只替換三路接合的輸出，給一個周圍座位左聲道 +6 dB；量測、代價、六類合分都走真入口。
    # 超線另立旗標、CPU 排名淘汰；代價與合分照算，起點超線的搜尋才開得了跑、有梯度往外走。
    with jax.enable_x64():
        scheme = cases.scheme_case("whole")
        constants = cases.constants(scheme)
        energies = jnp.ones((*constants.direct_distances_m.shape, len(constants.frequencies_hz)))
        energies = energies.at[0, 1, :].set(10.0 ** (6.0 / 10.0))
        measured = cost_arrays(constants.timbre(), energies, jnp.asarray(constants.direct_distances_m))
        assert np.any(np.asarray(measured.matching_components)[1] > 0.0)
        def stitched(weights: object, fem: jax.Array, geometric: jax.Array) -> CheckedBands:
            return CheckedBands(energies, jnp.zeros_like(energies, dtype=jnp.bool_))
        monkeypatch.setattr(six, "stitched_energy_arrays", stitched)
        result = six.six_category_costs(constants, *cases.array_inputs(scheme, constants))
        assert bool(result.matching_floor_breached)
        assert bool(result.matching_valid), (result.matching_cost, result.product_total)
        assert np.isfinite(float(result.product_total)) and np.isfinite(float(result.objective_total))


def test_r6b_25_scene_within_matching_floor_has_no_flag() -> None:
    with jax.enable_x64():
        scheme = cases.scheme_case("whole")
        constants = cases.constants(scheme)
        result = six.six_category_costs(constants, *cases.array_inputs(scheme, constants))
        assert not bool(result.matching_floor_breached)
        assert np.isfinite(float(result.product_total))


def test_r6b_matching_switch_changes_objective_fingerprint(tmp_path: Path) -> None:
    import hashlib
    import json
    from aosr.gradient.material_gradient_ledger import (
        DEVICE_DEPENDENT_FIELDS, FINGERPRINT_SKIPPED_FIELDS, objective_fingerprint,
    )
    from aosr.scoring._six_category_constants import PLAN_ONLY_FIELDS

    with jax.enable_x64():
        constants = cases.constants(cases.scheme_case("whole"))
    digest = hashlib.sha256()
    for name, value in zip(constants._fields, constants, strict=True):
        if name == "matching_enabled" or name in FINGERPRINT_SKIPPED_FIELDS:
            continue
        array = np.asarray(value)
        if name in PLAN_ONLY_FIELDS and array.size == 0:
            continue
        values = b"" if name in DEVICE_DEPENDENT_FIELDS else np.ascontiguousarray(array).tobytes()
        for part in (name.encode("utf-8"), str(array.dtype).encode("ascii"),
                     ",".join(str(size) for size in array.shape).encode("ascii"), values):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    legacy = digest.hexdigest()
    current = objective_fingerprint(constants)
    enabled = constants.matching_enabled.copy()
    enabled[-1] = ~enabled[-1]
    switched = objective_fingerprint(constants._replace(matching_enabled=enabled))
    assert legacy != current and current != switched
    evidence = {"legacy_without_switch": legacy, "current_with_switch": current,
                "direct_time_switch_toggled": switched, "matching_enabled": constants.matching_enabled.tolist()}
    (tmp_path / "objective-fingerprint-effect.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


def test_r6b_enabled_time_measurement_survives_zero_weight() -> None:
    from aosr.scoring.timbre_cost_jax import cost_constants
    from tests.engine._timbre_cost_jax_cases import PURPOSE, TARGETS, curves

    with jax.enable_x64():
        data = curves()
        constants = cost_constants(data.frequencies, data.receivers, data.group,
            quality_targets_path=TARGETS, purpose=PURPOSE, sound_speed_m_s=data.sound_speed)
        energies = jnp.ones_like(jnp.asarray(data.energies))
        distances = jnp.ones_like(jnp.asarray(data.distances)).at[0].add(data.sound_speed)
        disabled = cost_arrays(constants, energies, distances)
        enabled = constants.matching_enabled.copy()
        enabled[-1] = True
        weights = constants.matching_weights.copy()
        weights[-1] = 0.0
        measured = cost_arrays(constants._replace(matching_enabled=enabled, matching_weights=weights), energies, distances)
        assert np.all(np.asarray(disabled.matching_components)[:, -1] == 0.0)
        assert np.all(np.asarray(measured.matching_components)[:, -1] > 0.0)
        assert float(measured.category_costs[2]) == 0.0


def _floor_objective(edge: float) -> ChainObjective:
    """(θ−3)² 的合成目標：θ 超過 edge 就帶聲道匹配超線旗標；分數本身越靠近 3 越好。"""
    from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
    from tests.engine._six_search_helpers import six_aux

    def objective(theta: jax.Array) -> tuple[jax.Array, SixCategoryChainAux]:
        value = jnp.sum((theta - 3.0) ** 2)
        low = GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)
        aux = six_aux(value, low)
        flagged = aux.categories._replace(matching_floor_breached=jnp.any(theta > edge))
        return value, aux._replace(categories=flagged)
    return objective


def _descend_floor(start: float, edge: float) -> DescentResult:
    from aosr.config.material_gradient import DescentSettings
    from aosr.gradient import material_gradient as search

    settings = DescentSettings(max_steps=40, initial_step=0.25, backtrack_ratio=0.5, armijo_constant=1e-4,
                               gradient_norm_stop=1e-9, min_step=1e-6, warm_start=False)
    bounds = (np.asarray([-10.0]), np.asarray([10.0]))
    return search.projected_descent(_floor_objective(edge), np.asarray([start]), bounds, settings, limits=())


def test_r6b_25_descent_never_moves_into_matching_floor_breach() -> None:
    # 沒超線的起點：分數最好的 θ=3 在超線那一側，終點不能是超線方案（改前會走到 3＝紅）。
    with jax.enable_x64():
        result = _descend_floor(0.0, 1.0)
    assert 0.5 < float(result.theta[0]) <= 1.0  # 有往好的方向走，只是停在線內


def test_r6b_25_breached_start_still_descends() -> None:
    # 起點本來就超線：照舊只比分數，搜尋開得了跑、往好的方向走（不因超線卡死在起點）。
    with jax.enable_x64():
        result = _descend_floor(6.0, 1.0)
    assert len(result.steps) > 1
    assert abs(float(result.theta[0]) - 3.0) < abs(6.0 - 3.0)
