"""#2024／#2220 晚期混響的冷行程雙精度實量：晚期衰減逐頻最大根、晚期能量逐頻解、高吸音尾巴對正式 Python。

合成幾何，不用任何真實房間資料；只考接線與捨入一致性。每一段各自收錯誤原文，考卷逐題紅。
"""
from __future__ import annotations

import json
import sys
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from aosr.config.source_reference import DIFFUSE_MONOPOLE_4PI
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
from aosr.geometry.shoebox import Room, Wall
from aosr.physics import late_decay_jax, late_energy_jax, late_family_jax
from aosr.physics.late_energy import LateEnergyInputs, solve_late_energy_by_order
from tests.engine._precision_contracts import contract_value

type Record = dict[str, object]


def _relative(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = np.abs(expected)
    if np.any((scale == 0.0) & (actual != expected)):
        return float("inf")
    return float(np.max(np.where(scale == 0.0, 0.0, np.abs(actual - expected) / np.where(scale == 0.0, 1.0, scale))))


def _gradient_margin(actual: np.ndarray, expected: np.ndarray) -> float:
    """梯度差÷（GRADIENT_ABS＋GRADIENT_REL·|參考|）的最大值；≤1 就在既有梯度尺內。"""
    from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL
    return float(np.max(np.abs(actual - expected) / (GRADIENT_ABS + GRADIENT_REL * np.abs(expected))))


def _old_roots(form: jax.Array, areas: jax.Array, reflectivity: jax.Array) -> jax.Array:
    """合併前（9459e7fe）一次全部的寫法，逐行抄來當對照。"""
    exchange = areas[:, None] * form
    exchange = (exchange + exchange.T) / 2.0
    root_w = jnp.sqrt(reflectivity / areas[:, None]).T
    symmetric = root_w[:, :, None] * exchange * root_w[:, None, :]
    return jnp.asarray(jnp.linalg.eigvalsh(symmetric)[:, -1])


type RootsPairRunner = Callable[[jax.Array], tuple[jax.Array, jax.Array]]
type RootsRunner = Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]
type EnergyRunner = Callable[[jax.Array, jax.Array | None, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]
type OrdersRunner = Callable[
    [jax.Array, jax.Array | None, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, ...], jax.Array],
]
type TailOrdersRunner = Callable[[jax.Array], late_family_jax.LateOrderArrays]


def _make_roots_runner(function: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
                       form: np.ndarray, areas: np.ndarray, freq_count: int) -> RootsPairRunner:
    # form／areas／weights 留在閉包當編譯期常數，且值與梯度分開編譯（比照 #2012 經驗）：
    # 改動態入參或合併成單一 VJP 會讓 XLA 重排運算，造成 late.general.bitwise 或 single_value_relative 末位偏移。
    form_array, areas_array = jnp.asarray(form), jnp.asarray(areas)
    weights = jnp.asarray(np.linspace(0.5, 1.5, freq_count))
    value_fn = jax.jit(lambda r: function(form_array, areas_array, r))
    grad_fn = jax.jit(jax.grad(lambda r: jnp.sum(weights * function(form_array, areas_array, r))))

    def run_values_and_grad(reflectivity: jax.Array) -> tuple[jax.Array, jax.Array]:
        return value_fn(reflectivity), grad_fn(reflectivity)

    return run_values_and_grad


@cache
def _cached_roots_runner(use_old: bool, form_shape: tuple[int, ...], form_bytes: bytes,
                         areas_shape: tuple[int, ...], areas_bytes: bytes, freq_count: int) -> RootsPairRunner:
    form = np.frombuffer(form_bytes, dtype=np.float64).reshape(form_shape).copy()
    areas = np.frombuffer(areas_bytes, dtype=np.float64).reshape(areas_shape).copy()
    return _make_roots_runner(_old_roots if use_old else late_decay_jax._exact_roots, form, areas, freq_count)


def _make_t20_runner(geometry: late_decay_jax.LateDecayGeometry) -> RootsRunner:
    def run_t20_and_grad(values: jax.Array, weights: jax.Array) -> tuple[jax.Array, jax.Array]:
        def total(arrays: jax.Array) -> tuple[jax.Array, jax.Array]:
            t20 = late_decay_jax.late_decay_arrays(geometry, arrays).t20_s
            return jnp.nansum(weights * t20), t20

        (_loss, t20), gradient = jax.value_and_grad(total, has_aux=True)(values)
        return t20, gradient

    return cast(RootsRunner, jax.jit(run_t20_and_grad))


@cache
def _late_decay_t20_runners(room: Room, n_per_wall: int,
                            sound_speed_m_s: float) -> tuple[late_decay_jax.LateDecayGeometry, RootsRunner, RootsRunner]:
    geometry = late_decay_jax.late_decay_geometry(room, n_per_wall, sound_speed_m_s=sound_speed_m_s)
    return geometry, _make_t20_runner(geometry), _make_t20_runner(geometry)


def _roots_run(function: Callable[[jax.Array, jax.Array, jax.Array], jax.Array], form: np.ndarray, areas: np.ndarray,
               reflectivity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """值與 Σ_f w_f·最大根_f 對逐格反射率的梯度；新舊各自模組層編譯快取，不互相吃到快取。"""
    form_f64, areas_f64 = np.asarray(form, dtype=np.float64), np.asarray(areas, dtype=np.float64)
    runner = _cached_roots_runner(function is _old_roots, form_f64.shape, form_f64.tobytes(),
                                  areas_f64.shape, areas_f64.tobytes(), reflectivity.shape[1])
    values, gradient = runner(jnp.asarray(reflectivity))
    return np.asarray(values), np.asarray(gradient)


def _roots_case(form: np.ndarray, areas: np.ndarray, reflectivity: np.ndarray) -> Record:
    value, gradient = _roots_run(late_decay_jax._exact_roots, form, areas, reflectivity)
    expected, expected_gradient = _roots_run(_old_roots, form, areas, reflectivity)
    return dict(value_relative=_relative(value, expected), gradient_margin=_gradient_margin(gradient, expected_gradient),
                bitwise=value.tobytes() == expected.tobytes(), finite=bool(np.all(np.isfinite(gradient))))


def _repeated_case(form: np.ndarray, areas: np.ndarray, reflectivity: np.ndarray) -> Record:
    """兩塊互不相通、一模一樣的子系統：最大根是重根，特徵向量在兩塊之間怎麼分都對，逐格梯度沒有唯一答案
    （新舊兩種解法各自挑一個，逐格比不起來）。不變的是兩塊對應格的梯度相加＝單獨一塊的梯度：新舊都要對得上單獨一塊。"""
    patches = form.shape[0]
    block = np.zeros((2 * patches, 2 * patches))
    block[:patches, :patches] = form
    block[patches:, patches:] = form
    twice = np.concatenate((areas, areas))
    doubled = np.concatenate((reflectivity, reflectivity), axis=0)
    value, gradient = _roots_run(late_decay_jax._exact_roots, block, twice, doubled)
    expected, expected_gradient = _roots_run(_old_roots, block, twice, doubled)
    single, single_gradient = _roots_run(late_decay_jax._exact_roots, form, areas, reflectivity)
    summed, expected_summed = gradient[:patches] + gradient[patches:], expected_gradient[:patches] + expected_gradient[patches:]
    return dict(value_relative=_relative(value, expected), single_value_relative=_relative(value, single),
                summed_margin=_gradient_margin(summed, expected_summed), single_margin=_gradient_margin(summed, single_gradient),
                finite=bool(np.all(np.isfinite(gradient))))


def late_decay() -> Record:
    """逐頻最大根對一次全部：一般、整個房間吸音均勻（多重特徵值）、兩塊互不相通的相同子系統（最大根重根）與
    擾動 1e-9 的近重根；再比整條晚期 T20 與它對逐格吸音率的梯度（舊版要真的換進去：數換進去後追蹤了幾次）。"""
    geometry, t20_new, t20_old = _late_decay_t20_runners(Room(4.5, 3.5, 2.6), 2, 343.0)
    form, areas = np.asarray(geometry.form_factors), np.asarray(geometry.patch_areas)
    rng = np.random.default_rng(2024)
    alpha = rng.uniform(0.02, 0.4, (form.shape[0], 30))
    cube = late_decay_jax.late_decay_geometry(Room(4.0, 4.0, 4.0), 2, sound_speed_m_s=343.0)
    uniform = np.full((cube.form_factors.shape[0], 12), 0.1)
    patches = form.shape[0]
    block = np.zeros((2 * patches, 2 * patches))
    block[:patches, :patches] = form
    block[patches:, patches:] = form
    near = np.concatenate((1.0 - alpha[:, :12], 1.0 - alpha[:, :12]), axis=0)
    near[0] *= 1.0 + 1e-9
    records: Record = dict(general=_roots_case(form, areas, 1.0 - alpha), uniform_cube=_roots_case(
        np.asarray(cube.form_factors), np.asarray(cube.patch_areas), 1.0 - uniform),
        repeated_top=_repeated_case(form, areas, 1.0 - alpha[:, :12]),
        near_repeated_top=_roots_case(block, np.concatenate((areas, areas)), near))
    values = jnp.asarray(alpha)
    weights = jnp.asarray(np.linspace(0.5, 1.5, alpha.shape[1]))
    traced: list[int] = []

    def counted(form: jax.Array, areas: jax.Array, reflectivity: jax.Array) -> jax.Array:
        traced.append(1)
        return _old_roots(form, areas, reflectivity)

    current_arr, current_grad_arr = t20_new(values, weights)
    current, current_gradient = np.asarray(current_arr), np.asarray(current_grad_arr)
    with patch.object(late_decay_jax, "_exact_roots", counted):
        expected_arr, expected_grad_arr = t20_old(values, weights)
    expected, expected_gradient = np.asarray(expected_arr), np.asarray(expected_grad_arr)
    valid = np.isfinite(expected)
    records["t20"] = dict(valid_bands=int(np.sum(valid)), same_valid=bool(np.array_equal(valid, np.isfinite(current))),
        value_relative=_relative(current[valid], expected[valid]), gradient_margin=_gradient_margin(current_gradient, expected_gradient),
        old_traced=len(traced), finite=bool(np.all(np.isfinite(current_gradient))))
    return records


def _old_reflected(form_factors: jax.Array, reflectance: jax.Array, source: jax.Array) -> jax.Array:
    """合併前（9459e7fe）late_energy_arrays 一次疊成 (F,P,P) 的那幾行，逐行抄來當對照。"""
    transfer = reflectance[:, :, None] * form_factors[None, :, :]
    system = jnp.eye(form_factors.shape[0], dtype=form_factors.dtype)[None, :, :] - transfer
    field = jnp.linalg.solve(system, source[:, :, None])[:, :, 0]
    return jnp.einsum("fij,fj->fi", transfer, field, precision=jax.lax.Precision.HIGHEST)


def _old_by_order_arrays(geometry: late_energy_jax.LateEnergyGeometry, alpha: jax.Array, *,
                         alpha_by_patch: jax.Array | None = None,
                         max_order: int = REFLECTION_ORDER_K) -> late_family_jax.LateOrderArrays:
    """合併前（9459e7fe）整支 late_energy_by_order_arrays 逐行抄來當對照：逐階一次疊成 (F,P,P)、總量走 late_energy_arrays
    （換進 :func:`_old_reflected` 後就是舊版總量）。整支換掉、不碰現行的內部函式，同一份探針在修補前後的程式上都跑得動。"""
    if max_order < 1:
        raise ValueError("max_order 必須至少是一階")
    highest = jax.lax.Precision.HIGHEST
    patches = alpha[jnp.asarray(geometry.wall_index)] if alpha_by_patch is None else alpha_by_patch
    valid = jnp.all(jnp.isfinite(alpha) & (alpha >= 0.0) & (alpha <= 1.0), axis=0)
    valid = valid & jnp.all(jnp.isfinite(patches) & (patches >= 0.0) & (patches <= 1.0), axis=0)
    valid = valid & jnp.any(patches > 0.0, axis=0) & ~jnp.any((patches > 0.0) & ((1.0 - patches) >= 1.0), axis=0)
    safe_alpha, safe_patches = jnp.where(valid[None, :], alpha, 0.5), jnp.where(valid[None, :], patches, 0.5)
    total = late_energy_jax.late_energy_arrays(geometry, safe_alpha, alpha_by_patch=safe_patches)
    areas = jnp.asarray(geometry.patch_areas, dtype=alpha.dtype)
    surface = jnp.sum(areas)
    operator = (1.0 - safe_patches.T)[:, :, None] * jnp.asarray(geometry.form_factors, dtype=alpha.dtype)[None, :, :]
    term = jnp.broadcast_to(jnp.ones_like(areas) / surface, safe_patches.T.shape)
    orders = []
    for _ in range(max_order):
        term = jnp.einsum("fij,fj->fi", operator, term, precision=highest)
        raw = DIFFUSE_MONOPOLE_4PI * 4.0 * jnp.matmul(term, areas, precision=highest) / surface
        orders.append(raw * total.eyring_ratio)
    by_order = jnp.stack(orders, axis=-1)
    tail = total.late_reverberant_energy - sum(orders)
    magnitude = jax.lax.stop_gradient(jnp.abs(total.late_reverberant_energy))
    rounding = (jnp.nextafter(magnitude, jnp.inf) - magnitude) * (max_order + 1)
    valid = valid & jnp.isfinite(total.late_reverberant_energy) & (total.late_reverberant_energy >= 0.0) & (tail >= -rounding)
    return late_family_jax.LateOrderArrays(jnp.where(valid, total.late_reverberant_energy, jnp.nan),
        jnp.where(valid[:, None], by_order, jnp.nan), jnp.where(valid, jnp.maximum(tail, 0.0), jnp.nan), ~valid)


@contextmanager
def _old_version(traced: list[int]) -> Iterator[None]:
    """把晚期能量穩態解與逐階族都換成合併前寫法；每次真的追蹤到舊版就記一筆，考卷據此確認對照有換進去。"""
    def reflected(*args: jax.Array) -> jax.Array:
        traced.append(1)
        return _old_reflected(*args)

    with (patch.object(late_energy_jax, "_reflected_fields", reflected),
          patch.object(late_family_jax, "late_energy_by_order_arrays", _old_by_order_arrays)):
        yield


def _make_energy_and_grad(geometry: late_energy_jax.LateEnergyGeometry) -> EnergyRunner:
    # geometry 留在閉包當編譯期常數（比照 #2012 經驗），避免改動態入參引起末位偏移。
    def run_energy(values: jax.Array, by_patch: jax.Array | None, weights: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        def total(a: jax.Array) -> tuple[jax.Array, late_energy_jax.LateEnergyArrays]:
            result = late_energy_jax.late_energy_arrays(geometry, a, alpha_by_patch=by_patch)
            return jnp.sum(weights * result.late_reverberant_energy), result

        (_loss, result), gradient = jax.value_and_grad(total, has_aux=True)(values)
        return result.raw_reverberant_energy, result.late_reverberant_energy, gradient

    return cast(EnergyRunner, jax.jit(run_energy))


def _make_orders_and_grads(geometry: late_energy_jax.LateEnergyGeometry) -> OrdersRunner:
    # 每一階與尾巴各自一個純量、各自求梯度（審查第 1 輪）：全部同權重加起來就等於總量，逐階怎麼分的梯度變化會被抵消掉。
    def run_orders(
        values: jax.Array, by_patch: jax.Array | None, weights: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, ...], jax.Array]:
        def forward(a: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            result = late_family_jax.late_energy_by_order_arrays(geometry, a, alpha_by_patch=by_patch)
            return result.total_energy, result.energy_by_order, result.tail_energy

        (total, by_order, tail), pullback = jax.vjp(forward, values)
        zeros_total = jnp.zeros_like(total)
        zeros_orders = jnp.zeros_like(by_order)
        zeros_tail = jnp.zeros_like(tail)
        order_grads = tuple(
            pullback((zeros_total, zeros_orders.at[:, order].set(weights), zeros_tail))[0]
            for order in range(REFLECTION_ORDER_K)
        )
        tail_grad = pullback((zeros_total, zeros_orders, weights))[0]
        return total, by_order, tail, order_grads, tail_grad

    return cast(OrdersRunner, jax.jit(run_orders))


@cache
def _late_energy_runners(
    room: Room, n_per_wall: int,
) -> tuple[late_energy_jax.LateEnergyGeometry, EnergyRunner, EnergyRunner, OrdersRunner, OrdersRunner]:
    geometry = late_energy_jax.late_energy_geometry(room, n_per_wall)
    return (
        geometry,
        _make_energy_and_grad(geometry),
        _make_energy_and_grad(geometry),
        _make_orders_and_grads(geometry),
        _make_orders_and_grads(geometry),
    )


def _late_energy_run(geometry: late_energy_jax.LateEnergyGeometry, alpha: np.ndarray,
                     patches: np.ndarray | None, *, energy_runner: EnergyRunner,
                     orders_runner: OrdersRunner) -> dict[str, np.ndarray]:
    """晚期能量與逐階能量、尾巴，以及各純量對 α 的梯度；新舊各自編譯快取，不互相吃到快取。"""
    del geometry
    values = jnp.asarray(alpha)
    by_patch = None if patches is None else jnp.asarray(patches)
    weights = jnp.asarray(np.linspace(0.5, 1.5, alpha.shape[1]))
    raw, late, energy_gradient = energy_runner(values, by_patch, weights)
    total, by_order, tail, order_grads, tail_gradient = orders_runner(values, by_patch, weights)
    gradients = {f"order_{order + 1}_gradient": np.asarray(order_grads[order])
                 for order in range(REFLECTION_ORDER_K)}
    return dict(raw=np.asarray(raw), late=np.asarray(late), total=np.asarray(total), by_order=np.asarray(by_order),
                tail=np.asarray(tail), energy_gradient=np.asarray(energy_gradient),
                tail_gradient=np.asarray(tail_gradient), **gradients)


GRADIENT_KEYS = ("energy_gradient", *(f"order_{order + 1}_gradient" for order in range(REFLECTION_ORDER_K)), "tail_gradient")


def late_energy() -> Record:
    """晚期能量穩態解與逐階轉移逐頻對一次疊起來（舊寫法）：整面列與逐格吸音率兩種輸入，值與梯度；舊版要真的換進去。"""
    geometry, energy_new, energy_old, orders_new, orders_old = _late_energy_runners(Room(4.5, 3.5, 2.6), 2)
    rng = np.random.default_rng(2024)
    alpha = rng.uniform(0.02, 0.4, (6, 30))
    patches = rng.uniform(0.02, 0.4, (np.asarray(geometry.patch_areas).shape[0], 30))
    traced: list[int] = []
    records: Record = {}
    # 奇數頻點（逐頻分步最後一步要回頭重疊）與單一頻點也要跟舊版比值與梯度（審查第 1 輪）。
    for name, values, by_patch in (("walls", alpha, None), ("patches", alpha, patches), ("walls_odd", alpha[:, :7], None),
                                   ("patches_odd", alpha[:, :7], patches[:, :7]), ("walls_single", alpha[:, :1], None)):
        current = _late_energy_run(geometry, values, by_patch, energy_runner=energy_new, orders_runner=orders_new)
        with _old_version(traced):
            expected = _late_energy_run(geometry, values, by_patch, energy_runner=energy_old, orders_runner=orders_old)
        records[name] = dict(
            value_relative={key: _relative(current[key], expected[key]) for key in ("raw", "late", "total", "by_order", "tail")},
            gradient_margin={key: _gradient_margin(current[key], expected[key]) for key in GRADIENT_KEYS},
            finite=bool(all(np.all(np.isfinite(value)) for value in current.values())))
    records["old_traced"] = len(traced)
    return records


TAIL_ROOM = Room(5.3, 3.8, 2.73)
"""審查第 1 輪重現腳本的房間：每面 2×2 格（24 格）、K=3，頻率從 100 Hz 逐一加 1 Hz；吸音率考卷自編。"""
TAIL_ORDER = 3
TAIL_VALUES = (0.9, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.999, 0.9999)
TAIL_COUNTS = (2, 3, 7, 16, 32)


def _rng_alpha(count: int) -> np.ndarray:
    return np.random.default_rng(2028).uniform(0.13, 0.67, (6, count)) * 0.04 + 0.943


def _python_orders(alpha: np.ndarray) -> np.ndarray:
    """正式 ``solve_late_energy_by_order``：逐頻（總量, 前 K 階…, 尾巴），形狀 (F, K+2)。"""
    inputs = LateEnergyInputs(TAIL_ROOM, 411.6, tuple(100.0 + np.arange(alpha.shape[1])),
                              {name: tuple(row) for name, row in zip(Wall.wall_names(), alpha, strict=True)}, 2, 1.0)
    bands = solve_late_energy_by_order(inputs, max_order=TAIL_ORDER).bands
    return np.asarray([[band.late_reverberant_energy, *band.energy_by_order, band.tail_energy] for band in bands])


def _reference_orders(alpha: np.ndarray) -> np.ndarray:
    """判卷用的參考：總量與每一階照舊是正式 Python；尾巴換成直接解 ``(I−R)q=R^(K+1)E`` 的真值（#2220）。

    正式 Python 的尾巴也是「總量減前三階」，高吸音時自己就差到 4e-5（80 位元核過），不能拿來判 2^-39。"""
    table = _python_orders(alpha)
    geometry = late_energy_jax.late_energy_geometry(TAIL_ROOM, 2)
    form, areas, walls = geometry.form_factors, geometry.patch_areas, geometry.wall_areas
    for band in range(alpha.shape[1]):
        reflectance = 1.0 - alpha[geometry.wall_index, band]
        field = np.full(len(areas), 1.0 / float(np.sum(areas)))
        for _ in range(TAIL_ORDER + 1):
            field = reflectance * (form @ field)
        beyond = np.linalg.solve(np.eye(len(areas)) - reflectance[:, None] * form, field)
        mean = float(walls @ alpha[:, band] / np.sum(walls))
        table[band, -1] = DIFFUSE_MONOPOLE_4PI * 4.0 * float(areas @ beyond) / float(np.sum(areas)) * mean / -np.log1p(-mean)
    return table


def _make_tail_orders_runner(geometry: late_energy_jax.LateEnergyGeometry) -> TailOrdersRunner:
    # geometry 留在閉包當編譯期常數（比照 #2012 經驗）：尾巴用減的舊寫法改動態入參，rng_2028 第一頻會從 3.95e-16 跳成 2.06e-12，
    # 對照就不是當年那一份了。新寫法（#2220）兩種傳法一樣準，照同一套跑只是為了同場比。
    return cast(
        TailOrdersRunner,
        jax.jit(lambda values: late_family_jax.late_energy_by_order_arrays(geometry, values, max_order=TAIL_ORDER)),
    )


@cache
def _tail_orders_runners() -> tuple[TailOrdersRunner, TailOrdersRunner]:
    geometry = late_energy_jax.late_energy_geometry(TAIL_ROOM, 2)
    return _make_tail_orders_runner(geometry), _make_tail_orders_runner(geometry)


def _jax_orders(alpha: np.ndarray, *, runner: TailOrdersRunner) -> tuple[np.ndarray, bool]:
    """JAX 逐階族，同上排法；第二個值是任一頻點的求解失效旗標。新舊各自編譯快取，不互相吃到快取。"""
    result = runner(jnp.asarray(alpha))
    table = np.column_stack([np.asarray(result.total_energy), np.asarray(result.energy_by_order), np.asarray(result.tail_energy)])
    return table, bool(np.any(np.asarray(result.invalid)))


def _finite(value: float) -> float | None:
    """JSON 不收無限大與 NaN：不是有限數就記 None（考卷當不合格）。"""
    return value if np.isfinite(value) else None


def _errors(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """逐格相對差；零參考要恰為零（契約原文），不是就記無限大。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.abs(actual - expected) / np.abs(expected)
    return np.where(expected == 0.0, np.where(actual == 0.0, 0.0, np.inf), relative)


def high_absorption() -> Record:
    """審查第 1 輪擋項 1：高吸音時尾巴薄到只剩總量的末幾位，對 :func:`_reference_orders` 守 ``late_family_jax_vs_python``（2^-39）。

    兩個審查反例要過；另掃 110 個樣本（審查 minimal 那一套：五種頻點數 × 十個均勻吸音率取第一頻，加每種頻點數一組
    亂數吸音率的每一頻），新寫法（尾巴直接解，#2220）110 個都要合格。一次疊成 (F,P,P)、尾巴用減的舊寫法同場當對照：
    它要有合格也有不合格的（兩邊都有才分得出兩種算法），舊合格而新不合格的另外列名，要是 0。"""
    new_runner, old_runner = _tail_orders_runners()
    ruler = contract_value("late_family_jax_vs_python")
    traced: list[int] = []

    def old_orders(alpha: np.ndarray) -> np.ndarray:
        with _old_version(traced):
            return _jax_orders(alpha, runner=old_runner)[0]

    # 兩個反例照審查重現腳本比第一頻（總量、每一階、尾巴）；其餘頻點由下面 110 個樣本逐一守。舊寫法每一頻的差只記下來當對照。
    cases: Record = {}
    for name, alpha in (("uniform_0.9999", np.full((6, 2), 0.9999)), ("rng_2028", _rng_alpha(3))):
        expected, (current, invalid), old = _reference_orders(alpha), _jax_orders(alpha, runner=new_runner), old_orders(alpha)
        cases[name] = dict(expected_tail=_finite(float(expected[0, -1])), current_tail=_finite(float(current[0, -1])),
                           old_tail=_finite(float(old[0, -1])), current_error=_finite(float(np.max(_errors(current[:1], expected[:1])))),
                           old_error=_finite(float(np.max(_errors(old[:1], expected[:1])))), invalid=invalid,
                           old_band_errors=[_finite(float(np.max(_errors(old[band:band + 1], expected[band:band + 1]))))
                                            for band in range(alpha.shape[1])])
    samples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for count in TAIL_COUNTS:
        for value in TAIL_VALUES:
            alpha = np.full((6, count), value)
            samples.append((f"F={count} α={value} 第一頻", _reference_orders(alpha)[:1],
                            _jax_orders(alpha, runner=new_runner)[0][:1], old_orders(alpha)[:1]))
        alpha = _rng_alpha(count)
        expected, current, old = _reference_orders(alpha), _jax_orders(alpha, runner=new_runner)[0], old_orders(alpha)
        samples.extend((f"F={count} 亂數 第 {band} 頻", expected[band:band + 1], current[band:band + 1], old[band:band + 1])
                       for band in range(count))
    current_ok = [bool(np.all(_errors(current, expected) <= ruler)) for _, expected, current, _ in samples]
    old_ok = [bool(np.all(_errors(old, expected) <= ruler)) for _, expected, _, old in samples]
    regressed = [f"{label}：舊 {float(np.max(_errors(old, expected))):.3e}、新 {float(np.max(_errors(current, expected))):.3e}"
                 for (label, expected, current, old), now, before in zip(samples, current_ok, old_ok, strict=True) if before and not now]
    same_bits = sum(current.tobytes() == old.tobytes() for _, _, current, old in samples)
    return dict(ruler=ruler, cases=cases, samples=len(samples), old_within=sum(old_ok), current_within=sum(current_ok),
                regressed=regressed, same_bits=same_bits, old_traced=len(traced))


def section(name: str, call: Callable[[], Record]) -> Record:
    try:
        return call()
    except Exception:
        return {"error": f"{name}: {traceback.format_exc()}"}


def main(output: Path) -> None:
    result = dict(late=section("late", late_decay), late_energy=section("late_energy", late_energy),
                  high_absorption=section("high_absorption", high_absorption))
    output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
