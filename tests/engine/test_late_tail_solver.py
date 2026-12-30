"""#2220 晚期尾巴直接解的回歸考卷：對稱正定共軛梯度，正解與轉置解證不出夠準就逐頻改走直接解。

真值在這裡用 numpy 直接解 ``(I−R)q=R^(K+1)E``，右側與解都是正數，沒有「總量減前幾階」的相消。尺讀登記簿與既有梯度尺。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.paths import config_path
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.config.source_reference import DIFFUSE_MONOPOLE_4PI
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.shoebox import Room, Wall
from aosr.physics import late_energy_jax, late_family_jax
from aosr.physics.late_energy import LateEnergyInputs, LateEnergyOrderBand, solve_late_energy_by_order
from aosr.physics.shell_late_energy import shell_late_geometry, solve_shell_late_energy_by_order
from tests.engine._precision_contracts import contract_value
from tests.engine.test_shell_lane import _faces, _l_shaped_room, _prism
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
    """低吸音 0.008～0.02：40 步內收斂（上限是 200 步）、不准被標失效，值守 2^-39、梯度也對。"""
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", 40)
    geometry = late_energy_jax.late_energy_geometry(ROOM, 3)
    alpha = np.random.default_rng(2222).uniform(0.008, 0.02, (6, 6))
    result = jax.jit(_tail(geometry))(jnp.asarray(alpha))
    truth, slope = _true_tail(geometry, alpha)
    assert not np.any(np.asarray(result.invalid))
    np.testing.assert_allclose(np.asarray(result.tail_energy), truth, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)
    np.testing.assert_allclose(_tail_slope(geometry, alpha), slope, rtol=GRADIENT_REL, atol=GRADIENT_ABS)


def _refuse_everything(right: jax.Array, image: jax.Array, solution: jax.Array) -> jax.Array:
    """假裝直接解也解壞了：每一頻的驗收都不過。"""
    return jnp.zeros(right.shape[1], dtype=bool)


@pytest.mark.parametrize("steps", (0, 2))
def test_iteration_that_runs_out_of_steps_hands_over_to_the_direct_solve(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    """步數不夠時答案不准拿來用、也不必標失效：改走直接解，尾巴與梯度照樣守原本的尺。
    抓：第一頻有一面完全剛性，一步都不走時放大倍率是無限大，不准因此當成「方程無解」誤殺（審查第 2 輪）。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    alpha = np.column_stack((np.linspace(0.0, 0.6, 6), np.full(6, 0.2)))
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", steps)
    result, (truth, slope) = jax.jit(_tail(geometry))(jnp.asarray(alpha)), _true_tail(geometry, alpha)
    assert not np.any(np.asarray(result.invalid))
    np.testing.assert_allclose(np.asarray(result.tail_energy), truth, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)
    np.testing.assert_allclose(_tail_slope(geometry, alpha), slope, rtol=GRADIENT_REL, atol=GRADIENT_ABS)


def test_unsolved_tail_is_flagged_and_does_not_poison_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    """疊代走不完、直接解也驗不過：那一頻標失效、值是 NaN、梯度是 0；一步就到的全面同吸音那一頻照常。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    alpha = np.column_stack((np.linspace(0.02, 0.6, 6), np.full(6, 0.2)))
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", 2)
    monkeypatch.setattr(late_energy_jax, "_solved", _refuse_everything)
    result = jax.jit(_tail(geometry))(jnp.asarray(alpha))
    assert np.asarray(result.invalid).tolist() == [True, False]
    for values in (result.total_energy, result.tail_energy, result.energy_by_order[:, 0]):
        assert np.isnan(np.asarray(values)).tolist() == [True, False]
    slope = _tail_slope(geometry, alpha)
    assert np.all(slope[:, 0] == 0.0) and np.all(np.isfinite(slope)) and np.any(slope[:, 1] != 0.0)


def test_unsolved_transpose_gives_nan_instead_of_a_wrong_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    """反傳（轉置解）解不出來：正解一步就到、旗標是好的，梯度不准默默交出去，要是 NaN；解得出來時對得上 numpy 的轉置解。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    form, areas = jnp.asarray(geometry.form_factors), jnp.asarray(geometry.patch_areas)
    patches = len(geometry.patch_areas)
    reflectance, right = np.full((patches, 1), 0.8), np.ones((patches, 1))
    weights = np.random.default_rng(2223).uniform(0.1, 1.0, (patches, 1))

    def weighted(given: jax.Array) -> tuple[jax.Array, jax.Array]:
        field, solved = late_energy_jax.solve_reflections(form, areas, jnp.asarray(reflectance), given)
        return jnp.sum(jnp.asarray(weights) * field), solved

    truth = np.linalg.solve(np.eye(patches) - (reflectance * geometry.form_factors).T, weights)
    for steps in (late_energy_jax.CG_MAX_STEPS, 2):  # 第二趟步數不夠，由直接解接手
        monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", steps)
        slope, solved = jax.jit(jax.grad(weighted, has_aux=True))(jnp.asarray(right))
        assert np.asarray(solved).tolist() == [True]
        np.testing.assert_allclose(np.asarray(slope), truth, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)
    monkeypatch.setattr(late_energy_jax, "_solved", _refuse_everything)
    slope, solved = jax.jit(jax.grad(weighted, has_aux=True))(jnp.asarray(right))
    assert np.asarray(solved).tolist() == [True]
    assert np.all(np.isnan(np.asarray(slope)))


def test_nonreciprocal_form_factors_are_solved_by_the_original_equation() -> None:
    """形狀因子不守互易時對稱式解的是另一題：檢核用沒對稱化的原式重算才看得出來，改由直接解照原式解，不准交出對稱那一題的答案。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    broken = geometry.form_factors.copy()
    broken[0] = np.roll(broken[0], 1)
    geometry, alpha = geometry._replace(form_factors=broken), np.linspace(0.05, 0.6, 6)[:, None]
    result = jax.jit(_tail(geometry))(jnp.asarray(alpha))
    assert np.asarray(result.invalid).tolist() == [False]
    np.testing.assert_allclose(np.asarray(result.tail_energy), _true_tail(geometry, alpha)[0],
                               rtol=contract_value("late_family_jax_vs_python"), atol=0.0)


def test_single_precision_tiny_right_side_is_really_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """單精度、右側只有 1e-22：平方在單精度是 0。疊代走得完要準；步數不夠時要看得出來、改走直接解，不准因為範數是 0 而「0 ≤ 0」放行。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 2)
    form, areas = jnp.asarray(geometry.form_factors, dtype=jnp.float32), jnp.asarray(geometry.patch_areas, dtype=jnp.float32)
    shape = np.random.default_rng(2229).uniform(0.1, 1.0, (len(geometry.patch_areas), 1))
    reflectance = np.random.default_rng(2230).uniform(0.5, 0.95, shape.shape)

    def solve(scale: float) -> tuple[np.ndarray, list[bool]]:
        system = late_energy_jax._prepare(form, areas, jnp.asarray(reflectance, dtype=jnp.float32))
        answer = late_energy_jax._solve(system, jnp.asarray(shape * scale, dtype=jnp.float32))
        assert answer.field.dtype == jnp.float32 and np.asarray(answer.solved).tolist() == [True]
        return np.asarray(answer.field, dtype=np.float64) / scale, np.asarray(answer.direct).tolist()

    iterated = solve(1.0), solve(1e-22)
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", 2)
    direct = solve(1.0), solve(1e-22)
    assert [answer[1] for answer in (*iterated, *direct)] == [[False], [False], [True], [True]]
    for answer in (iterated[1], *direct):
        np.testing.assert_allclose(answer[0], iterated[0][0], rtol=2.0**-17, atol=0.0)  # 單精度 64 個最小刻度；不拿產品的收斂線當尺


# ---- 極低吸音：條件差，倒推誤差再小也保證不了答案（審查第 1 輪缺陷 1） ----

LOW_ROOMS = {
    "box_6m_1": (Room(6.0, 4.0, 3.0), 1),
    "box_6m_4": (Room(6.0, 4.0, 3.0), 2),
    "box_30m_1": (Room(30.0, 4.0, 3.0), 1),
    "box_100m_1": (Room(100.0, 4.0, 3.0), 1),
    "box_100m_4": (Room(100.0, 4.0, 3.0), 2),
}
LOW_SHELLS = {"prism_136": lambda: _prism(5), "l_room_144": _l_shaped_room}


def _low_alpha(layers: int) -> Floats:
    """每一欄一頻：輪流只有一面吸 1e-4、其餘全剛性，再加全面 1e-4、1e-3 與一組 1e-4～1e-3 的遞增。"""
    return np.column_stack((np.eye(layers) * 1e-4, np.full(layers, 1e-4), np.full(layers, 1e-3), np.geomspace(1e-4, 1e-3, layers)))


def _low_case(name: str) -> tuple[late_energy_jax.LateEnergyGeometry, Floats, tuple[LateEnergyOrderBand, ...]]:
    """（幾何, 逐面吸音率, 正式 Python 逐階解的每一頻）；長方體與非長方形房各走自己那一支正式函式。"""
    if name in LOW_ROOMS:
        room, cells = LOW_ROOMS[name]
        alpha = _low_alpha(6)
        inputs = LateEnergyInputs(room, 413.0, tuple(250.0 + np.arange(alpha.shape[1])),
                                  {wall: tuple(row) for wall, row in zip(Wall.wall_names(), alpha, strict=True)}, cells, 0.9)
        return (late_energy_jax.late_energy_geometry(room, cells), alpha,
                solve_late_energy_by_order(inputs, max_order=REFLECTION_ORDER_K).bands)
    faces = _faces(LOW_SHELLS[name](), load_room_shell_import_settings(config_path("room_shell_import.toml")))
    shell = shell_late_geometry(faces, patch_edge_m=2.0)
    alpha = _low_alpha(len(shell.layers))
    geometry = late_energy_jax.LateEnergyGeometry(shell.form_factors, shell.areas, shell.patch_layer, shell.layer_areas())
    return geometry, alpha, solve_shell_late_energy_by_order(shell, alpha, tuple(250.0 + np.arange(alpha.shape[1])),
                                                            max_order=REFLECTION_ORDER_K).bands


@pytest.mark.parametrize("name", (*LOW_ROOMS, *LOW_SHELLS))
def test_tiny_absorption_matches_the_formal_solver(name: str) -> None:
    """極低吸音：尾巴、總量、每一階都對正式 Python 守 ``late_family_jax_vs_python``（2^-39），一頻都不准標失效。

    抓：只看「殘差÷（右側＋解）」就放行共軛梯度的答案。只有一面吸 1e-4 時放大倍率約 1e5，4e-17 的倒推誤差會變成 4e-12。"""
    geometry, alpha, bands = _low_case(name)
    result = jax.jit(_tail(geometry))(jnp.asarray(alpha))
    assert not np.any(np.asarray(result.invalid))
    ruler = contract_value("late_family_jax_vs_python")
    for found, expected in ((result.tail_energy, [band.tail_energy for band in bands]),
                            (result.total_energy, [band.late_reverberant_energy for band in bands]),
                            (result.energy_by_order, [band.energy_by_order for band in bands])):
        np.testing.assert_allclose(np.asarray(found), np.asarray(expected), rtol=ruler, atol=0.0)


def _precise_transpose(form: Floats, reflectance: Floats, weights: Floats) -> Floats:
    """``(I−Rᵀ)w=c`` 的高精度真值：80 位元算殘差、反覆補到不動；只用雙精度直接解時，條件差的題目自己就差到 1e-10。"""
    wide = np.longdouble
    assert np.finfo(wide).nmant >= 63
    exact = np.eye(len(form), dtype=wide) - (reflectance.astype(wide)[:, None] * form.astype(wide)).T
    rough, answer = np.asarray(exact, dtype=np.float64), np.zeros(len(form), dtype=wide)
    for _ in range(8):
        answer = answer + np.linalg.solve(rough, np.asarray(weights.astype(wide) - exact @ answer, dtype=np.float64)).astype(wide)
    return np.asarray(answer, dtype=np.float64)


@pytest.mark.parametrize("name", (*LOW_ROOMS, *LOW_SHELLS))
def test_tiny_absorption_transpose_solve_matches_the_high_precision_truth(name: str) -> None:
    """極低吸音的反傳（轉置解）對 80 位元真值守 2^-39：一次照面積加權（尾巴用的那種），一次正負混合。"""
    geometry, alpha, _bands = _low_case(name)
    form, areas = geometry.form_factors, geometry.patch_areas
    reflectance = np.tile(1.0 - _patches(geometry, alpha), 2)
    count, patches = alpha.shape[1], len(areas)
    mixed = np.random.default_rng(2231).uniform(-1.0, 1.0, (patches, count))
    weights = np.column_stack((np.repeat(areas[:, None] / np.sum(areas), count, axis=1), mixed))

    def weighted(given: jax.Array, by: jax.Array) -> tuple[jax.Array, jax.Array]:
        field, solved = late_energy_jax.solve_reflections(jnp.asarray(form), jnp.asarray(areas), jnp.asarray(reflectance), given)
        return jnp.sum(by * field), solved

    slope, solved = jax.jit(jax.grad(weighted, has_aux=True))(jnp.full((patches, 2 * count), 1.0 / np.sum(areas)), jnp.asarray(weights))
    assert np.all(np.asarray(solved))
    for band in range(2 * count):
        truth = _precise_transpose(form, reflectance[:, band], weights[:, band])
        error = np.max(np.abs(np.asarray(slope)[:, band] - truth)) / np.max(np.abs(truth))
        assert error <= contract_value("late_family_jax_vs_python"), (name, band, error)


@pytest.mark.parametrize("single", (False, True), ids=("double", "single"))
@pytest.mark.parametrize("room", (ROOM, Room(30.0, 4.0, 3.0)), ids=("ordinary", "long"))
def test_ordinary_absorption_never_needs_the_direct_solve(room: Room, single: bool) -> None:
    """一般吸音（0.8% 以上、含部分全吸音）正解與轉置解都不准退到直接解；只有一面吸 1e-4 的那一頻要退。
    抓：檢核太嚴、每頻偷偷做一次完整分解——答案照樣對，只是變慢。"""
    dtype = jnp.float32 if single else jnp.float64
    geometry = late_energy_jax.late_energy_geometry(room, 3)
    patches, rng = len(geometry.patch_areas), np.random.default_rng(2233)
    black = np.where(np.arange(patches)[:, None] % 3 == 0, 1.0, rng.uniform(0.02, 0.9, (patches, 2)))
    ordinary = np.column_stack((np.tile([0.008, 0.1, 0.95, 0.9999], (patches, 1)), rng.uniform(0.008, 0.02, (patches, 2)), black))
    alpha = np.column_stack((ordinary, _patches(geometry, np.eye(6)[:, :1] * 1e-4)))
    areas = jnp.asarray(geometry.patch_areas, dtype=dtype)

    @jax.jit
    def used_direct(reflectance: jax.Array, mixed: jax.Array) -> tuple[jax.Array, ...]:
        system = late_energy_jax._prepare(jnp.asarray(geometry.form_factors, dtype=dtype), areas, reflectance)
        even = jnp.broadcast_to((areas / jnp.sum(areas))[:, None], reflectance.shape)
        return (late_energy_jax._solve(system, reflectance).direct, late_energy_jax._solve_transposed(system, even).direct,
                late_energy_jax._solve_transposed(system, mixed).direct)

    expected = [False] * ordinary.shape[1] + [True]
    for direct in used_direct(jnp.asarray(1.0 - alpha, dtype=dtype), jnp.asarray(rng.uniform(-1.0, 1.0, alpha.shape), dtype=dtype)):
        assert np.asarray(direct).tolist() == expected


def test_error_growth_is_a_proven_upper_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """放大倍率要蓋得住真的逆矩陣，也不准高估超過 1%。含弱相連的小區：小區自己幾乎不吸音，整房平均吸音率看不出來。
    抓：拿平均吸音率或解與右側的比值來猜。疊代走不完時要回無限大，不准回一個偏小的數。"""
    pair = np.array([[0.0, 1.0], [1.0, 0.0]])
    linked = np.block([[(1.0 - 1e-9) * pair, 1e-9 * np.eye(2)], [1e-3 * np.eye(2), (1.0 - 1e-3) * pair]])
    room = late_energy_jax.late_energy_geometry(ROOM, 2)
    cases = ((linked, np.array([1.0, 1.0, 1e-6, 1e-6]), np.array([[0.5, 0.3], [0.5, 0.2], [1e-6, 1e-2], [1e-6, 1e-2]])),
             (room.form_factors, room.patch_areas, _patches(room, np.column_stack((np.eye(6)[0] * 1e-4, np.linspace(0.0, 1.0, 6))))))
    for form, areas, alpha in cases:
        growth = np.asarray(late_energy_jax._prepare(jnp.asarray(form), jnp.asarray(areas), jnp.asarray(1.0 - alpha)).growth)
        for band, row in enumerate((1.0 - alpha).T):
            inverse = np.linalg.inv(np.eye(len(areas)) - row[:, None] * form)
            exact = max(np.max(np.sum(inverse, axis=1)), np.max(areas @ inverse / areas))
            assert exact * (1.0 - 1e-9) <= growth[band] <= exact * 1.01, (band, exact, growth[band])
    monkeypatch.setattr(late_energy_jax, "CG_MAX_STEPS", 0)
    form, areas, alpha = cases[1]
    unfinished = late_energy_jax._prepare(jnp.asarray(form), jnp.asarray(areas), jnp.asarray(1.0 - alpha))
    assert np.asarray(unfinished.growth)[0] == np.inf


def test_too_many_separate_modes_for_the_iteration_are_still_solved() -> None:
    """256 對只互看的面、吸音率從 1e-4 等比排到 0.8：200 步內收斂不了，要由直接解接手。每一對的尾巴就是等比級數。"""
    alpha = np.repeat(np.geomspace(1e-4, 0.8, 256), 2)
    count = len(alpha)
    form = np.zeros((count, count))
    form[np.arange(count), np.arange(count) ^ 1] = 1.0
    reflectance = 1.0 - alpha
    field, solved = late_energy_jax.solve_reflections(jnp.asarray(form), jnp.ones(count), jnp.asarray(reflectance[:, None]),
                                                      jnp.asarray(reflectance[:, None] ** 4))
    assert np.asarray(solved).tolist() == [True]
    np.testing.assert_allclose(np.asarray(field)[:, 0], reflectance**4 / alpha, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)


def test_row_shortfall_keeps_every_digit() -> None:
    """形狀因子每列離 1 差多少：對逐位精確加總，誤差不到最後一位的 1/32，單雙精度都是。一般加總會差到一整位，正好是要量的那一位。"""
    form = late_energy_jax.late_energy_geometry(Room(100.0, 4.0, 3.0), 3).form_factors
    for dtype in (np.float64, np.float32):
        rows = form.astype(dtype)
        exact = np.asarray([math.fsum((1.0, *(-float(value) for value in row))) for row in rows])
        assert np.max(np.abs(exact)) > 0.0
        np.testing.assert_allclose(np.asarray(jax.jit(late_energy_jax._row_shortfall)(jnp.asarray(rows))), exact,
                                   rtol=0.0, atol=float(np.finfo(dtype).eps) / 32.0)


# ---- 極小或極大的右側與餘切（審查第 1 輪缺陷 3） ----

@pytest.mark.parametrize("constant", (True, False), ids=("constant_weights", "traced_weights"))
@pytest.mark.parametrize(("single", "scale"), ((True, 1e-22), (True, 1e25), (False, 1e-200), (False, 1e200)),
                         ids=("single_1e-22", "single_1e25", "double_1e-200", "double_1e200"))
def test_one_band_of_extreme_weights_keeps_exact_gradients(single: bool, scale: float, constant: bool) -> None:
    """五頻一起反傳，只有末頻的權重極小或極大（平方會變成 0 或無限大）：每一頻對右側與反射率的梯度都要有限而且準。

    權重寫死在程式裡（編譯時常數）與當引數傳進來都要對。抓：編譯器把「先除再平方」排回「先平方再除」，末頻變 0/0。
    第 4 頻的權重整欄是零，梯度要恰為零。"""
    dtype = np.float32 if single else np.float64
    geometry = late_energy_jax.late_energy_geometry(Room(6.0, 4.0, 3.0), 2)
    form, areas = geometry.form_factors, geometry.patch_areas
    patches = len(areas)
    alpha = np.repeat(np.linspace(0.17, 0.76, patches)[:, None], 5, axis=1)
    alpha[0, 1], alpha[:4, 2], alpha[:, 3], alpha[:, 4] = 1.0, 1.0, 1.0, 0.95
    reflectance = (1.0 - alpha).astype(dtype)
    right = np.random.default_rng(32).uniform(0.1, 0.7, alpha.shape).astype(dtype)
    weights = np.random.default_rng(33).uniform(-1.0, 1.0, alpha.shape)
    weights[:, 3], weights[:, 4] = 0.0, weights[:, 4] * scale
    weights = weights.astype(dtype)

    def weighted(rows: jax.Array, given: jax.Array, by: jax.Array) -> jax.Array:
        return jnp.sum(late_energy_jax.solve_reflections(jnp.asarray(form, dtype=dtype), jnp.asarray(areas, dtype=dtype), rows, given)[0] * by)

    if constant:
        slopes = jax.jit(jax.grad(lambda rows, given: weighted(rows, given, jnp.asarray(weights)), (0, 1)))(reflectance, right)
    else:
        slopes = jax.jit(jax.grad(weighted, (0, 1)))(reflectance, right, weights)
    by_row, by_right = (np.asarray(slope, dtype=np.float64) for slope in slopes)
    assert np.all(np.isfinite(by_row)) and np.all(np.isfinite(by_right))
    np.testing.assert_array_equal(by_right[:, 3], 0.0)
    ruler = 2.0**-16 if single else contract_value("late_family_jax_vs_python")
    for band in (0, 1, 2, 4):
        row, size = reflectance[:, band].astype(np.float64), float(np.max(np.abs(weights[:, band])))
        system = np.eye(patches) - row[:, None] * form.astype(dtype).astype(np.float64)
        back = np.linalg.solve(system.T, weights[:, band].astype(np.float64) / size)
        field = np.linalg.solve(system, right[:, band].astype(np.float64))
        for found, truth in ((by_right[:, band], back), (by_row[:, band], back * (form @ field))):
            assert np.max(np.abs(found / size - truth)) <= ruler * np.max(np.abs(truth)), band


@pytest.mark.parametrize(("single", "scale"), ((True, 1e-22), (True, 1e25), (False, 1e-200), (False, 1e200)),
                         ids=("single_1e-22", "single_1e25", "double_1e-200", "double_1e200"))
def test_scaled_constant_columns_can_be_squared_after_compiling(single: bool, scale: float) -> None:
    """寫死在程式裡的欄先縮放、再拿去平方：編譯後要跟一般大小的欄算出一樣的數，零欄要是零。
    抓：編譯器把「先除再平方」排回「先平方再除」，極小或極大的欄變成非數字。
    縮放用的是 2 的次方（最大格落在 1～2），一位都不准掉：乘回去要逐位等於原來那一欄（審查第 2 輪；除最大格本身會先捨入一次）。"""
    dtype = np.float32 if single else np.float64
    plain = np.random.default_rng(2235).uniform(-1.0, 1.0, 24)
    columns = np.stack((plain, plain * scale, np.zeros(24)), axis=1).astype(dtype)

    def squared(factor: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        unit, size = late_energy_jax._unit_columns(jnp.asarray(columns))
        return factor * jnp.sum(unit * unit, axis=0), unit, size

    found, unit, size = (np.asarray(values) for values in jax.jit(squared)(jnp.ones((), dtype=dtype)))
    largest = np.max(np.abs(columns), axis=0)
    assert np.all((size[:2] <= largest[:2]) & (largest[:2] < 2.0 * size[:2])) and size[2] == 0.0
    np.testing.assert_array_equal(unit[:, :2] * size[:2], columns[:, :2])
    ratio, whole = (size[:2] / largest[:2]).astype(np.float64), np.sum((plain / np.max(np.abs(plain))) ** 2)
    np.testing.assert_allclose(found[:2] * ratio**2, whole, rtol=2.0**-17 if single else 2.0**-46)
    assert found[2] == 0.0


def test_zero_right_side_does_not_excuse_a_wrong_tiny_answer() -> None:
    """右側全零、解卻是極小的非零值：平方在單精度是 0，檢核不准因此變成「0 ≤ 0」放行；解真的是零才算對。"""
    for dtype, tiny in ((jnp.float32, 1e-22), (jnp.float64, 1e-170)):
        zero, wrong = jnp.zeros((2, 1), dtype=dtype), jnp.full((2, 1), tiny, dtype=dtype)
        assert np.asarray(jax.jit(late_energy_jax._solved)(zero, wrong, wrong)).tolist() == [False]
        assert np.asarray(jax.jit(late_energy_jax._solved)(zero, zero, zero)).tolist() == [True]


# ---- 右側正負抵銷的轉置解（審查第 2 輪缺陷 1） ----

def _decimal_solve(system: list[list[Decimal]], right: Floats) -> Floats:
    """``system·x=right`` 的 80 位真值，每一欄一組右側（高斯消去）。右側幾乎抵銷時，連 80 位元浮點補出來的真值都不夠準。"""
    rows = [[*row, *(Decimal(float(value)) for value in given)] for row, given in zip(system, right, strict=True)]
    for index, pivot in enumerate(rows):  # 對角線佔優，不必換列
        rows[index] = pivot = [value / pivot[index] for value in pivot]
        for other, row in enumerate(rows):
            if other != index:
                rows[other] = [value - row[index] * lead for value, lead in zip(row, pivot, strict=True)]
    return np.asarray([[float(value) for value in row[len(rows):]] for row in rows])


def _true_transpose(form: Floats, reflectance: Floats, weights: Floats) -> Floats:
    """``(I−Rᵀ)w=c`` 的 80 位真值；``form``、``reflectance`` 要給產品真的拿到的那個精度的數。"""
    with localcontext() as context:
        context.prec = 80
        rows, shares = [Decimal(float(value)) for value in reflectance], [[Decimal(float(value)) for value in row] for row in form]
        system = [[Decimal(int(here == there)) - rows[there] * shares[there][here] for there in range(len(rows))] for here in range(len(rows))]
        return _decimal_solve(system, weights)


def _transpose_error(form: Floats, areas: Floats, alpha: Floats, weights: Floats, single: bool) -> Floats:
    """同一組吸音率、``weights`` 每一欄一個餘切：反傳出來的轉置解對 80 位真值的最大相對誤差，逐欄。"""
    dtype = jnp.float32 if single else jnp.float64
    given_form, given_areas, given_weights = (jnp.asarray(values, dtype=dtype) for values in (form, areas, weights))
    row = 1.0 - jnp.asarray(alpha, dtype=dtype)
    reflectance = jnp.repeat(row[:, None], weights.shape[1], axis=1)

    def weighted(given: jax.Array, by: jax.Array) -> tuple[jax.Array, jax.Array]:
        field, solved = late_energy_jax.solve_reflections(given_form, given_areas, reflectance, given)
        return jnp.sum(by * field), solved

    slope, solved = jax.jit(jax.grad(weighted, has_aux=True))(jnp.ones_like(reflectance), given_weights)
    assert np.all(np.asarray(solved))
    truth = _true_transpose(*(np.asarray(values, dtype=np.float64) for values in (given_form, row, given_weights)))
    return np.asarray(np.max(np.abs(np.asarray(slope, dtype=np.float64) - truth), axis=0) / np.max(np.abs(truth), axis=0))


def _separate(first: int, second: int, link: float = 0.0) -> tuple[Floats, Floats]:
    """（形狀因子, 面積）：兩個封閉區各 ``first``、``second`` 格，區內任兩格互看一樣多、區間以 ``link`` 弱相連；格子面積都是 1。"""
    count = first + second
    form = np.zeros((count, count))
    form[:first, :first] = (1.0 - link) * (1.0 - np.eye(first)) / (first - 1)
    form[first:, first:] = (1.0 - link * first / second) * (1.0 - np.eye(second)) / (second - 1)
    form[:first, first:], form[first:, :first] = link / second, link / second
    return form, np.ones(count)


@pytest.mark.parametrize(("single", "alpha"), ((False, 1e-4), (False, 1e-9), (True, 1e-4)), ids=("double_1e-4", "double_1e-9", "single_1e-4"))
def test_right_side_that_cancels_out_keeps_the_ruler(alpha: float, single: bool) -> None:
    """只有 x0 一面吸音、六格餘切正負互相抵銷：轉置解對 80 位真值守 2^-39。六格是 ±0.1、±0.2、±0.3 的 66 種排法。

    這時答案不隨 1/α 變大，加總的捨入卻照樣放大 1/α 倍；審查量到 1e-4 時差 3.9e-12。抓：餘切先除最大格（捨入一次）、
    總和用一般加總、解完不補殘差。單精度沒有登記尺，守 64 個最小刻度。"""
    geometry = late_energy_jax.late_energy_geometry(Room(6.0, 4.0, 3.0), 1)
    rng, six = np.random.default_rng(333), np.array([0.1, 0.2, 0.3, -0.1, -0.2, -0.3])
    weights = np.column_stack((six, [-0.2, -0.1, 0.1, -0.3, 0.2, 0.3], *(rng.permutation(six) for _ in range(64))))
    walls = np.where(np.asarray(Wall.wall_names()) == "x0", alpha, 0.0)
    ruler = 2.0**-17 if single else contract_value("late_family_jax_vs_python")
    error = _transpose_error(geometry.form_factors, geometry.patch_areas, walls, weights, single)
    assert np.max(error) <= ruler, (int(np.argmax(error)), float(np.max(error)))


def test_single_precision_transpose_is_finished_by_energy_conservation() -> None:
    """單精度、30 米長房 54 格、只有 x0 吸 1e-4：補殘差的位數不夠，最後要靠能量守恆那一步，轉置解才守得住 64 個最小刻度。
    抓：守恆補被拿掉（實量從 2e-6 變 1.2e-5）；雙精度補殘差就夠，看不出來。"""
    geometry = late_energy_jax.late_energy_geometry(Room(30.0, 4.0, 3.0), 3)
    areas, walls = geometry.patch_areas, np.where(np.asarray(Wall.wall_names()) == "x0", 1e-4, 0.0)
    weights = np.column_stack((areas / np.sum(areas), np.random.default_rng(1).uniform(-1.0, 1.0, (len(areas), 6))))
    error = _transpose_error(geometry.form_factors, areas, walls[geometry.wall_index], weights, True)
    assert np.max(error) <= 2.0**-17, error


def test_nearly_closed_hard_region_is_solved_not_refused() -> None:
    """完全剛性的一區只靠 1e-10 的縫漏到隔壁：很難解但有解，不准標失效；轉置解對 80 位真值守 2^-39（每區自己抵銷、兩區互相抵銷各一組）。
    抓：把難解當無解誤殺；只照整房總量補一次（兩區各錯各的，總量看不出來）。"""
    form, areas = _separate(3, 4, 1e-10)
    alpha = np.repeat([0.0, 0.2], (3, 4))
    weights = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [0.1, 0.2, -0.3, 0.3, -0.1, -0.1, -0.1], [0.4, 0.4, 0.4, -0.3, -0.3, -0.3, -0.3]]).T
    error = _transpose_error(form, areas, alpha, weights, False)
    assert np.max(error) <= contract_value("late_family_jax_vs_python"), error


# ---- 方程無解（審查第 2 輪缺陷 2） ----

@pytest.mark.parametrize(("cells", "single"), ((2, False), (3, False), (4, False), (5, False), (6, False), (5, True)))
def test_closed_hard_region_is_flagged_and_does_not_poison_shared_gradients(cells: int, single: bool) -> None:
    """兩個互不相通的封閉區，第一頻前區完全不吸音（能量漏不掉，方程無解）、第二頻全部 0.2：第一頻標失效、值是 NaN；第二頻照常而且準。
    兩頻共用一個參數時，遮掉第一頻之後的梯度要有限，恰等於第二頻自己的梯度。

    真的奇異矩陣，不是把檢核換掉的替身。抓：直接解在捨入下回一個 5e16 的有限數、倒推誤差很小就放行；零餘切硬解成非數字。"""
    dtype = np.float32 if single else np.float64
    form, areas = _separate(cells, cells)
    geometry = late_energy_jax.LateEnergyGeometry(form, areas, np.arange(2 * cells), areas)
    alpha = np.column_stack((np.repeat([0.0, 0.2], cells), np.full(2 * cells, 0.2)))

    def masked(shared: jax.Array, values: jax.Array) -> tuple[jax.Array, late_family_jax.LateOrderArrays]:
        result = _tail(geometry)(shared * values)
        return jnp.nansum(result.tail_energy), result

    (_, result), (by_shared, by_wall) = jax.jit(jax.value_and_grad(masked, (0, 1), has_aux=True))(
        jnp.ones((), dtype=dtype), jnp.asarray(alpha, dtype=dtype))
    assert np.asarray(result.invalid).tolist() == [True, False]
    for values in (result.total_energy, result.tail_energy):
        assert np.isnan(np.asarray(values)).tolist() == [True, False]
    truth, slope = _true_tail(geometry, alpha[:, 1:])
    near = 2.0**-17 if single else GRADIENT_REL
    np.testing.assert_allclose(np.asarray(result.tail_energy)[1:], truth, atol=0.0,
                               rtol=2.0**-17 if single else contract_value("late_family_jax_vs_python"))
    np.testing.assert_array_equal(np.asarray(by_wall)[:, 0], 0.0)
    np.testing.assert_allclose(np.asarray(by_wall)[:, 1:], slope, rtol=near, atol=0.0)
    np.testing.assert_allclose(float(by_shared), float(np.sum(slope * alpha[:, 1:])), rtol=near, atol=0.0)


def test_unsolvable_band_never_hands_out_a_gradient() -> None:
    """呼叫端忘了遮掉無解的那一頻時，梯度要是 NaN，不准給一個 1e15 的有限數；同一批的另一頻照常。"""
    form, areas = _separate(4, 4)
    alpha = np.column_stack((np.repeat([0.0, 0.2], 4), np.full(8, 0.2)))

    def whole(given: jax.Array) -> tuple[jax.Array, jax.Array]:
        field, solved = late_energy_jax.solve_reflections(jnp.asarray(form), jnp.asarray(areas), jnp.asarray(1.0 - alpha), given)
        return jnp.sum(field), solved

    slope, solved = jax.jit(jax.grad(whole, has_aux=True))(jnp.ones(alpha.shape))
    assert np.asarray(solved).tolist() == [False, True]
    assert np.all(np.isnan(np.asarray(slope)[:, 0]))
    np.testing.assert_allclose(np.asarray(slope)[:, 1], 5.0, rtol=contract_value("late_family_jax_vs_python"))


# ---- 幾何導數、批次 ----

def test_form_factor_gradient_of_the_tail_is_real_not_a_silent_zero() -> None:
    """反射方程的解對形狀因子的導數要是真的，不准默默回 0：守互易的擾動，對中央差分。"""
    geometry = late_energy_jax.late_energy_geometry(ROOM, 1)
    form, areas = jnp.asarray(geometry.form_factors), jnp.asarray(geometry.patch_areas)
    alpha, step = jnp.asarray(np.random.default_rng(2225).uniform(0.05, 0.6, (6, 2))), 1e-6
    noise = np.random.default_rng(2226).uniform(0.1, 1.0, form.shape)
    towards = jnp.asarray(noise + noise.T) / areas[:, None]

    reflectance = 1.0 - alpha

    @jax.jit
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
    one = jax.jit(lambda values: _tail(geometry)(values).tail_energy)
    singles = np.stack([np.asarray(one(values)) for values in alpha])
    assert np.all(np.isfinite(singles))
    batch = np.asarray(jax.jit(jax.vmap(one))(alpha))
    np.testing.assert_allclose(batch, singles, rtol=contract_value("late_family_jax_vs_python"), atol=0.0)
