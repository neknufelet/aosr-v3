"""#2220 晚期尾巴直接解的回歸考卷：對稱正定共軛梯度、正解與轉置解都有收斂檢核。

真值在這裡用 numpy 直接解 ``(I−R)q=R^(K+1)E``，右側與解都是正數，沒有「總量減前幾階」的相消。尺讀登記簿與既有梯度尺。
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.source_reference import DIFFUSE_MONOPOLE_4PI
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.shoebox import Room
from aosr.physics import late_energy_jax, late_family_jax
from tests.engine._precision_contracts import contract_value
from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL

type Floats = NDArray[np.float64]

ROOM = Room(4.5, 3.5, 2.6)


@pytest.fixture(autouse=True)
def _double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


def _patches(geometry: late_energy_jax.LateEnergyGeometry, values: Floats) -> Floats:
    return np.asarray(values[geometry.wall_index], dtype=np.float64)


def _true_tail(geometry: late_energy_jax.LateEnergyGeometry, alpha: Floats) -> tuple[Floats, Floats]:
    """（逐頻尾巴, 尾巴對逐面吸音率的梯度），雙精度直接解；梯度用伴隨式 ``(I−Rᵀ)w=A/S``，另加 Eyring 比值的導數（中央差分）。"""
    form, areas, walls = geometry.form_factors, geometry.patch_areas, geometry.wall_areas
    reflectance, surface = 1.0 - _patches(geometry, alpha), float(np.sum(areas))
    tails, slopes = [], []

    def ratio(mean: float) -> float:
        return mean / -np.log1p(-mean) if 0.0 < mean < 1.0 - np.finfo(np.float32).eps else 1.0

    for band in range(alpha.shape[1]):
        row = reflectance[:, band]
        terms = [np.full(len(areas), 1.0 / surface)]
        for _ in range(REFLECTION_ORDER_K + 1):
            terms.append(row * (form @ terms[-1]))
        system = np.eye(len(areas)) - row[:, None] * form
        beyond, back = np.linalg.solve(system, terms[-1]), np.linalg.solve(system.T, areas / surface)
        slope = back * (form @ beyond)
        for order in range(REFLECTION_ORDER_K, -1, -1):
            slope, back = slope + back * (form @ terms[order]), form.T @ (row * back)
        raw, mean, step = float(areas @ beyond) / surface, float(walls @ alpha[:, band] / walls.sum()), 1e-6
        scale = DIFFUSE_MONOPOLE_4PI * 4.0
        turn = (ratio(mean + step) - ratio(mean - step)) / (2.0 * step)
        by_wall = np.bincount(geometry.wall_index, weights=slope, minlength=len(walls))
        tails.append(scale * raw * ratio(mean))
        slopes.append(scale * (raw * turn * walls / walls.sum() - by_wall * ratio(mean)))
    return np.asarray(tails), np.asarray(slopes).T


def _tail(geometry: late_energy_jax.LateEnergyGeometry) -> Callable[[jax.Array], late_family_jax.LateOrderArrays]:
    return lambda alpha: late_family_jax.late_energy_by_order_arrays(geometry, alpha)


def _tail_slope(geometry: late_energy_jax.LateEnergyGeometry, alpha: Floats) -> Floats:
    slope = jax.jit(jax.grad(lambda values: jnp.nansum(_tail(geometry)(values).tail_energy)))(jnp.asarray(alpha))
    return np.asarray(slope)


# ---- 尾巴 ----

HIGH = {
    "flat_0.95": np.full((6, 2), 0.95),
    "flat_0.9999": np.full((6, 2), 0.9999),
    "random_near_0.95": np.random.default_rng(2220).uniform(0.94, 0.97, (6, 4)),
    "black_walls": np.where(np.arange(6)[:, None] % 3 == 0, 1.0, np.random.default_rng(2221).uniform(0.02, 0.6, (6, 4))),
}


@pytest.mark.parametrize("name", HIGH)
def test_high_absorption_tail_matches_the_directly_solved_truth(name: str) -> None:
    """高吸音與部分全吸音：尾巴對雙精度直接真值守 ``late_family_jax_vs_python``（2^-39）。
    抓：又用「總量減前幾階」求尾巴（α=0.9999 時差 4e-5）。房間挑全面 0.95 時舊寫法就超尺的那一間（差 8e-12）。"""
    geometry = late_energy_jax.late_energy_geometry(Room(3.23, 3.14, 2.65), 4)
    result = jax.jit(_tail(geometry))(jnp.asarray(HIGH[name]))
    truth, _slope = _true_tail(geometry, HIGH[name])
    assert not np.any(np.asarray(result.invalid))
    np.testing.assert_allclose(np.asarray(result.tail_energy), truth, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)


@pytest.mark.parametrize("name", ("black_walls", "flat_0.95"))
def test_tail_gradient_is_finite_and_right_on_fully_absorbing_walls(name: str) -> None:
    """反射率 0 的牆面梯度有限而且對。抓：自動微分穿過 ``sqrt(r)``（反射率 0 時整格變 NaN）。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    slope = _tail_slope(geometry, HIGH[name])
    assert np.all(np.isfinite(slope))
    np.testing.assert_allclose(slope, _true_tail(geometry, HIGH[name])[1], rtol=GRADIENT_REL, atol=GRADIENT_ABS)


def test_low_absorption_is_solved_quickly_and_not_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    """極低吸音 0.008～0.02：40 步內收斂（放棄線是 80 步）、不准被收斂檢核誤標失效，值守 2^-39、梯度也對。

    解是右側的上百倍時，重算殘差自己的捨入就超過「殘差÷右側」的收斂線；檢核除的是「右側＋解」才分得出準不準。"""
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", 40)
    geometry = late_energy_jax.late_energy_geometry(ROOM, 3)
    alpha = np.random.default_rng(2222).uniform(0.008, 0.02, (6, 6))
    result = jax.jit(_tail(geometry))(jnp.asarray(alpha))
    truth, slope = _true_tail(geometry, alpha)
    assert not np.any(np.asarray(result.invalid))
    np.testing.assert_allclose(np.asarray(result.tail_energy), truth, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)
    np.testing.assert_allclose(_tail_slope(geometry, alpha), slope, rtol=GRADIENT_REL, atol=GRADIENT_ABS)


def test_unconverged_tail_is_flagged_and_does_not_poison_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    """正解沒收斂：那一頻標失效、值是 NaN、梯度是 0；一步就到的全面同吸音那一頻照常。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    alpha = np.column_stack((np.linspace(0.02, 0.6, 6), np.full(6, 0.2)))
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", 2)
    result = jax.jit(_tail(geometry))(jnp.asarray(alpha))
    assert np.asarray(result.invalid).tolist() == [True, False]
    for values in (result.total_energy, result.tail_energy, result.energy_by_order[:, 0]):
        assert np.isnan(np.asarray(values)).tolist() == [True, False]
    slope = _tail_slope(geometry, alpha)
    assert np.all(slope[:, 0] == 0.0) and np.all(np.isfinite(slope)) and np.any(slope[:, 1] != 0.0)


def test_unconverged_transpose_solve_gives_nan_instead_of_a_wrong_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    """反傳（轉置解）沒收斂：正解一步就到、旗標是好的，梯度不准默默交出去，要是 NaN；步數夠時對得上 numpy 的轉置解。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    form, areas = jnp.asarray(geometry.form_factors), jnp.asarray(geometry.patch_areas)
    patches = len(geometry.patch_areas)
    reflectance, right = np.full((patches, 1), 0.8), np.ones((patches, 1))
    weights = np.random.default_rng(2223).uniform(0.1, 1.0, (patches, 1))

    def weighted(given: jax.Array) -> tuple[jax.Array, jax.Array]:
        field, solved = late_energy_jax.solve_reflections(form, areas, jnp.asarray(reflectance), given)
        return jnp.sum(jnp.asarray(weights) * field), solved

    truth = np.linalg.solve(np.eye(patches) - (reflectance * geometry.form_factors).T, weights)
    slope, solved = jax.grad(weighted, has_aux=True)(jnp.asarray(right))
    assert np.asarray(solved).tolist() == [True]
    np.testing.assert_allclose(np.asarray(slope), truth, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", 2)
    slope, solved = jax.grad(weighted, has_aux=True)(jnp.asarray(right))
    assert np.asarray(solved).tolist() == [True]
    assert np.all(np.isnan(np.asarray(slope)))


def test_nonreciprocal_form_factors_are_refused_by_the_residual_check() -> None:
    """形狀因子不守互易時對稱式解的是另一題；收斂檢核用沒對稱化的原式重算才看得出來，那一頻標失效。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    broken = geometry.form_factors.copy()
    broken[0] = np.roll(broken[0], 1)
    result = _tail(geometry._replace(form_factors=broken))(jnp.asarray(np.linspace(0.05, 0.6, 6)[:, None]))
    assert np.asarray(result.invalid).tolist() == [True]


def test_single_precision_tiny_right_side_is_really_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """單精度、右側只有 1e-22：平方在單精度是 0。解得完要準、不誤標；步數不夠時要標失效，不准因為範數是 0 而「0 ≤ 0」永遠過。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    form, areas = jnp.asarray(geometry.form_factors, dtype=jnp.float32), jnp.asarray(geometry.patch_areas, dtype=jnp.float32)
    shape = np.random.default_rng(2229).uniform(0.1, 1.0, (len(geometry.patch_areas), 1))
    reflectance = np.random.default_rng(2230).uniform(0.5, 0.95, shape.shape)

    def solve(scale: float) -> tuple[np.ndarray, list[bool]]:
        field, solved = late_energy_jax.solve_reflections(form, areas, jnp.asarray(reflectance, dtype=jnp.float32),
                                                          jnp.asarray(shape * scale, dtype=jnp.float32))
        assert field.dtype == jnp.float32
        return np.asarray(field, dtype=np.float64) / scale, np.asarray(solved).tolist()

    large, tiny = solve(1.0), solve(1e-22)
    assert large[1] == [True] and tiny[1] == [True]
    np.testing.assert_allclose(tiny[0], large[0], rtol=late_energy_jax.solver_tolerance(form))
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", 2)
    assert solve(1.0)[1] == [False] and solve(1e-22)[1] == [False]


# ---- 幾何導數、批次 ----

def test_form_factor_gradient_of_the_tail_is_real_not_a_silent_zero() -> None:
    """反射方程的解對形狀因子的導數要是真的，不准默默回 0：守互易的擾動，對中央差分。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 1)
    form, areas = jnp.asarray(geometry.form_factors), jnp.asarray(geometry.patch_areas)
    alpha, step = jnp.asarray(np.random.default_rng(2225).uniform(0.05, 0.6, (6, 2))), 1e-6
    noise = np.random.default_rng(2226).uniform(0.1, 1.0, form.shape)
    towards = jnp.asarray(noise + noise.T) / areas[:, None]

    reflectance = 1.0 - alpha

    def solve(values: jax.Array) -> tuple[jax.Array, jax.Array]:
        return late_energy_jax.solve_reflections(values, areas, reflectance, jnp.ones_like(reflectance))

    def tail(values: jax.Array) -> jax.Array:
        return jnp.sum(solve(values)[0])

    central = float((tail(form + step * towards) - tail(form - step * towards)) / (2.0 * step))
    assert abs(central) > 1e-3 and np.all(np.asarray(solve(form)[1]))
    np.testing.assert_allclose(float(jnp.sum(jax.grad(tail)(form) * towards)), central, rtol=GRADIENT_REL, atol=0.0)


def test_batched_tail_matches_one_by_one() -> None:
    """整批向量化（vmap）跟逐份呼叫同一個答案：步數跟著最慢的那一份走，先收斂的不准被多推幾步推歪。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 1)
    alpha = jnp.asarray(np.stack([np.random.default_rng(2227 + index).uniform(low, high, (6, 2))
                                  for index, (low, high) in enumerate(((0.008, 0.02), (0.05, 0.6), (0.9, 0.99)))]))
    singles = np.stack([np.asarray(_tail(geometry)(values).tail_energy) for values in alpha])
    assert np.all(np.isfinite(singles))
    batch = np.asarray(jax.vmap(lambda values: _tail(geometry)(values).tail_energy)(alpha))
    np.testing.assert_allclose(batch, singles, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)
