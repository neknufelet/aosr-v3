"""晚期 T20 的可微陣列版；幾何先在 CPU 算好，吸音率為逐格 ``(P,F)``。

與 ``late_decay._solve_late_decay(include_t30=False)`` 共用定義：512 階能量（``LATE_DECAY_ORDERS``）、
精確根的尾巴、−5 至 −25 dB 軟視窗擬合。任何失敗逐帶亮旗標並回 NaN，
不拿 Perron 的漸近 T60 代替擬合。輸出與幾何常數的工作精度跟 α 走。
"""
from __future__ import annotations

import math
from typing import Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.art_lane import (
    ART_WLS_T20_HI_DB,
    ART_WLS_T20_LO_DB,
    ART_WLS_WINDOW_SOFTNESS_DB,
    LATE_DECAY_ORDERS,
)
from aosr.geometry.shoebox import Room
from aosr.physics.late_decay import ART_WLS_LOG_FLOOR_DB, ART_WLS_MIN_WEIGHT
from aosr.physics.late_energy_jax import late_energy_geometry

_HIGHEST = jax.lax.Precision.HIGHEST
LANCZOS_RESIDUAL_TOL: Final = 64.0
"""最大根疊代解的收斂線，單位是工作精度的 eps（雙精度 64 eps ＝ 2^-46，約 1.4e-14）。
這是演算法什麼時候停、什麼時候退回保底，不是裁判的尺：答案對不對照舊由 ``precision_contracts.toml`` 的 2^-38 判。"""
LANCZOS_STEPS: Final = 32
"""一輪 Lanczos 疊幾步（格數不到這麼多就疊到格數）；一輪的暫存是「步數＋1」份 ``(P,F)``。"""
LANCZOS_CYCLES: Final = 4
"""最多幾輪，每輪從上一輪找到的向量重開；大房七種吸音擺法實量最多 3 輪。跑滿還沒進收斂線的頻點退回 ``eigh``。"""


class LateDecayGeometry(NamedTuple):
    """材料無關的幾何常數，可整包傳進 ``jax.jit``（即時編譯）。"""

    form_factors: NDArray[np.float64]
    patch_areas: NDArray[np.float64]
    collision_frequency_hz: float


class LateDecayArrays(NamedTuple):
    """每格形狀 ``(F,)``；失敗原因逐帶互斥，valid 則相反。

    優先序為吸音無效、數值失敗、衰減不足、權重不足、非負斜率。
    """

    t20_s: jax.Array
    slope_db_per_s: jax.Array
    soft_weight_sum: jax.Array
    valid: jax.Array
    invalid_absorption: jax.Array
    insufficient_decay_range: jax.Array
    insufficient_weight: jax.Array
    nonnegative_slope: jax.Array
    numerical_failure: jax.Array


def late_decay_geometry(room: Room, n_per_wall: int, *, sound_speed_m_s: float) -> LateDecayGeometry:
    """借唯一一份 NumPy 形狀因子；只在編譯外驗幾何與聲速。"""
    if not math.isfinite(sound_speed_m_s) or sound_speed_m_s <= 0.0:
        raise ValueError("sound_speed_m_s 必須是有限正數")
    geometry = late_energy_geometry(room, n_per_wall)
    surface = 2.0 * (room.Lx * room.Ly + room.Ly * room.Lz + room.Lx * room.Lz)
    volume = room.Lx * room.Ly * room.Lz
    collision = sound_speed_m_s * surface / (4.0 * volume)
    return LateDecayGeometry(geometry.form_factors, geometry.patch_areas, collision)


def _symmetric_exchange(form: jax.Array, areas: jax.Array) -> jax.Array:
    """面積加權交換矩陣 ``B=diag(A)F``：形狀因子守互易，所以對稱；跟自己的轉置平均只去掉除面積又乘回的捨入差。"""
    exchange = areas[:, None] * form
    return (exchange + exchange.T) / 2.0


def _tolerance(like: jax.Array) -> float:
    """``like`` 那個工作精度下的收斂線。"""
    return LANCZOS_RESIDUAL_TOL * float(np.finfo(like.dtype).eps)


class _Perron(NamedTuple):
    """逐頻最大根的解：``seen`` 是 ``z=B D v``（``v`` 單位長），導數只要它；``fallback`` 是哪幾頻退回了 ``eigh``。"""

    root: jax.Array
    seen: jax.Array
    residual: jax.Array
    fallback: jax.Array


class _Restart(NamedTuple):
    vector: jax.Array
    root: jax.Array
    seen: jax.Array
    residual: jax.Array
    cycle: jax.Array


def _exact_roots(form: jax.Array, areas: jax.Array, reflectivity: jax.Array) -> jax.Array:
    """逐頻 ``T=W B`` 的最大根（``W=diag(r/A)``、``B`` 見 :func:`_symmetric_exchange`），回 ``(F,)``。

    T 與 ``sqrt(W) B sqrt(W)`` 相似；非負矩陣的 Perron 根是最大實根。對反射率、形狀因子與面積都可微（:func:`_largest_roots`）。
    """
    return jnp.asarray(_largest_roots(_symmetric_exchange(form, areas), reflectivity / areas[:, None]))


@jax.custom_vjp
def _largest_roots(exchange: jax.Array, weight: jax.Array) -> jax.Array:
    """每個頻點 ``sqrt(W) B sqrt(W)`` 的最大特徵值（解法見 :func:`_perron`），導數照 Hellmann–Feynman 直接寫。

    ``λ=vᵀ D B D v``（``D=sqrt(W)``、``v`` 單位長）。令 ``z=B D v``，則 ``∂λ/∂w_i=z_i²/λ``、``∂λ/∂B=y yᵀ``（``y=D v=w z/λ``）。
    兩式都不除以反射率，所以全吸音（``w_i=0``）那幾格的梯度照樣有限；穿過 ``sqrt`` 的自動微分在那裡是無限大乘 0。
    交換矩陣那一半也給真的導數，不准默默回 0：形狀因子或面積哪天被拿來求導，連鎖律接起來就是對的。
    整頻全吸音時根是 0，在那一點不可微，梯度給 0。只支援反向微分，前向微分（``jax.jvp``）會直接報錯。
    """
    return _perron(exchange, weight).root


def _largest_roots_forward(exchange: jax.Array, weight: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    found = _perron(exchange, weight)
    return found.root, (weight, found.root, found.seen)


def _largest_roots_backward(saved: tuple[jax.Array, ...], cotangent: jax.Array) -> tuple[jax.Array, jax.Array]:
    weight, root, seen = saved
    given = jnp.where(root > 0.0, cotangent, 0.0)
    safe = jnp.where(root > 0.0, root, 1.0)
    carried = weight * seen / safe
    return jnp.matmul(carried * given, carried.T, precision=_HIGHEST), given / safe * seen * seen


_largest_roots.defvjp(_largest_roots_forward, _largest_roots_backward)


def _perron(exchange: jax.Array, weight: jax.Array) -> _Perron:
    """全部頻點一起用 Lanczos 找最大根，過不了殘差的頻點才各自退回 ``eigh``（#2220）。

    不能用冪法：高吸音只剩兩面硬牆對打時，最小根幾乎等於負的最大根，冪法永遠來回擺。
    起始向量是 ``D A``（格子等亮；``B`` 的列和就是面積），在有反射的每一格都是正的，最大根的向量也不會是負的，所以不會漏掉最大根；
    全面同吸音時它就是答案，一輪都不用跑。最大的兩個根幾乎黏在一起時幾輪之內分不開，殘差過不了線，由保底接手。
    保底平常一次都不跑（條件分支）；包進 ``jax.vmap`` 時條件分支會變成兩邊都算，答案不變，但每頻都要付一次 ``eigh``。
    """
    root_weight = jnp.sqrt(weight)
    limit = _tolerance(weight)
    start = root_weight * jnp.sum(exchange, axis=1)[:, None]
    length = jnp.linalg.norm(start, axis=0)
    start = start / jnp.where(length > 0.0, length, 1.0)  # 整頻全吸音：向量是 0、根是 0，不必找

    def unfinished(state: _Restart) -> jax.Array:
        return jnp.any(~(state.residual <= limit)) & (state.cycle < LANCZOS_CYCLES)

    def restart(state: _Restart) -> _Restart:
        vector = _lanczos_cycle(exchange, root_weight, state.vector)
        tried = _Restart(vector, *_rayleigh(exchange, root_weight, vector), state.cycle + 1)
        better = tried.residual < state.residual
        return _Restart(jnp.where(better, tried.vector, state.vector), jnp.where(better, tried.root, state.root),
                        jnp.where(better, tried.seen, state.seen), jnp.where(better, tried.residual, state.residual), tried.cycle)

    state = jax.lax.while_loop(unfinished, restart, _Restart(start, *_rayleigh(exchange, root_weight, start), jnp.asarray(0)))
    fallback = ~(state.residual <= limit)  # 非數字也算沒過
    return _with_exact(exchange, root_weight, _Perron(state.root, state.seen, state.residual, fallback))


def _rayleigh(exchange: jax.Array, root_weight: jax.Array, vector: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """單位向量 ``v`` 的（瑞利商 ``λ``, ``z=B D v``, 相對殘差 ``|M v−λ v|/λ``），逐頻。"""
    seen = jnp.matmul(exchange, root_weight * vector, precision=_HIGHEST)
    image = root_weight * seen
    root = jnp.sum(vector * image, axis=0)
    return root, seen, jnp.linalg.norm(image - root * vector, axis=0) / jnp.where(root > 0.0, root, 1.0)


def _lanczos_cycle(exchange: jax.Array, root_weight: jax.Array, start: jax.Array) -> jax.Array:
    """從 ``start`` 疊一輪 Lanczos（每步對前面全部重新正交兩次），回每頻最大那個 Ritz 向量，單位長、``(P,F)``。"""
    patches, count = start.shape
    steps = min(LANCZOS_STEPS, patches)
    limit = _tolerance(start)

    def step(basis: jax.Array, index: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        image = root_weight * jnp.matmul(exchange, root_weight * basis[index], precision=_HIGHEST)
        rest, along = image, jnp.zeros((steps + 1, count), dtype=start.dtype)
        for _ in range(2):
            overlap = jnp.einsum("kpf,pf->kf", basis, rest, precision=_HIGHEST)
            rest, along = rest - jnp.einsum("kpf,kf->pf", basis, overlap, precision=_HIGHEST), along + overlap
        length = jnp.linalg.norm(rest, axis=0)
        # 剩下的只有捨入雜訊時，已經走完這個起點搆得到的空間（例如全面同吸音）：補零向量，不把雜訊放大成方向。
        alive = length > limit * jnp.linalg.norm(image, axis=0)
        following = jnp.where(alive, rest / jnp.where(alive, length, 1.0), 0.0)
        return basis.at[index + 1].set(following), (along[index], jnp.where(alive, length, 0.0))

    basis = jnp.zeros((steps + 1, patches, count), dtype=start.dtype).at[0].set(start)
    basis, (diagonal, beside) = jax.lax.scan(step, basis, jnp.arange(steps))
    index = jnp.arange(steps)
    small = jnp.zeros((count, steps, steps), dtype=start.dtype).at[:, index, index].set(diagonal.T)
    small = small.at[:, index[1:], index[:-1]].set(beside[:-1].T).at[:, index[:-1], index[1:]].set(beside[:-1].T)
    ritz = jnp.einsum("kpf,fk->pf", basis[:steps], jnp.linalg.eigh(small)[1][:, :, -1], precision=_HIGHEST)
    length = jnp.linalg.norm(ritz, axis=0)
    return ritz / jnp.where(length > 0.0, length, 1.0)


def _with_exact(exchange: jax.Array, root_weight: jax.Array, found: _Perron) -> _Perron:
    """``found.fallback`` 是真的頻點改用整個 ``eigh``；一次一頻，同時只放一份 P×P（#2024），沒有要退回的就整段不跑。"""

    def solve(one: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array, jax.Array]:
        column = one[0][:, None]
        vector = jnp.linalg.eigh(column * exchange * column.T)[1][:, -1:]
        root, seen, residual = _rayleigh(exchange, column, vector)
        return root[0], seen[:, 0], residual[0]

    def each(one: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array, jax.Array]:
        return cast("tuple[jax.Array, jax.Array, jax.Array]", jax.lax.cond(one[1], solve, lambda kept: kept[2:], one))

    def rescue(kept: _Perron) -> _Perron:
        root, seen, residual = jax.lax.map(each, (root_weight.T, kept.fallback, kept.root, kept.seen.T, kept.residual))
        return _Perron(root, seen.T, residual, kept.fallback)

    return cast(_Perron, jax.lax.cond(jnp.any(found.fallback), rescue, lambda kept: kept, found))


def _order_decay(form: jax.Array, reflection: jax.Array, areas: jax.Array) -> jax.Array:
    weight = areas / jnp.sum(areas)

    def step(energy: jax.Array, unused: None) -> tuple[jax.Array, jax.Array]:
        energy = reflection * jnp.einsum("ij,jf->if", form, energy, precision=jax.lax.Precision.HIGHEST)
        return energy, jnp.einsum("p,pf->f", weight, energy, precision=jax.lax.Precision.HIGHEST)

    initial = jnp.ones(reflection.shape, dtype=reflection.dtype)
    _last, orders = jax.lax.scan(step, initial, None, length=LATE_DECAY_ORDERS)
    return orders


def _decay_level(orders: jax.Array, roots: jax.Array) -> jax.Array:
    valid_root = (roots > 0.0) & (roots < 1.0)
    safe_root = jnp.where(valid_root, roots, 0.5)
    tail = jnp.where(valid_root, orders[-1] * safe_root / (1.0 - safe_root), 0.0)
    edc = jnp.cumsum(orders[::-1], axis=0)[::-1] + tail[None, :]
    initial = edc[0]
    ratio = jnp.where(initial > 0.0, edc / jnp.where(initial > 0.0, initial, 1.0), 1.0)
    above_floor = ratio > np.finfo(orders.dtype).tiny
    safe_ratio = jnp.where(above_floor, ratio, 1.0)
    return jnp.where(above_floor, 10.0 * jnp.log10(safe_ratio), ART_WLS_LOG_FLOOR_DB)


def _fit_decay_arrays(level_db: jax.Array, collision_frequency_hz: jax.Array) -> LateDecayArrays:
    """軟視窗與 NumPy 同式；先遮壞輸入、再除與取倒數，讓其他帶梯度有限。"""
    numerical = ~jnp.all(jnp.isfinite(level_db), axis=0)
    levels = jnp.where(numerical[None, :], 0.0, level_db)
    time = (jnp.arange(1, LATE_DECAY_ORDERS + 1, dtype=levels.dtype) / collision_frequency_hz)[:, None]
    upper = (ART_WLS_T20_HI_DB - levels) / ART_WLS_WINDOW_SOFTNESS_DB
    lower = (levels - ART_WLS_T20_LO_DB) / ART_WLS_WINDOW_SOFTNESS_DB
    weights = jax.nn.sigmoid(upper) * jax.nn.sigmoid(lower)
    weight_sum = jnp.sum(weights, axis=0)
    insufficient_weight = weight_sum <= ART_WLS_MIN_WEIGHT
    safe_weight = jnp.where(insufficient_weight, 1.0, weight_sum)
    time_mean = jnp.sum(weights * time, axis=0) / safe_weight
    level_mean = jnp.sum(weights * levels, axis=0) / safe_weight
    covariance = jnp.sum(weights * (time - time_mean) * (levels - level_mean), axis=0)
    variance = jnp.sum(weights * (time - time_mean)**2, axis=0)
    can_fit = (variance > 0.0) & ~insufficient_weight
    slope = jnp.where(can_fit, covariance / jnp.where(can_fit, variance, 1.0), 0.0)
    nonnegative_slope = ~insufficient_weight & (slope >= 0.0)
    insufficient_range = jnp.min(levels, axis=0) > ART_WLS_T20_LO_DB
    numerical = numerical | ~jnp.isfinite(slope) | ~jnp.isfinite(weight_sum)
    insufficient_range = insufficient_range & ~numerical
    fit_eligible = ~(numerical | insufficient_range)
    insufficient_weight = insufficient_weight & fit_eligible
    nonnegative_slope = nonnegative_slope & fit_eligible
    valid = ~(insufficient_weight | nonnegative_slope | insufficient_range | numerical)
    safe_slope = jnp.where(valid, slope, -1.0)
    t20 = -60.0 / safe_slope
    return LateDecayArrays(jnp.where(valid, t20, jnp.nan), slope, weight_sum, valid,
                           jnp.zeros_like(valid), insufficient_range, insufficient_weight,
                           nonnegative_slope, numerical)


def late_decay_arrays(geometry: LateDecayGeometry, alpha: jax.Array) -> LateDecayArrays:
    """逐格 α（P,F）→逐頻 T20 與原因旗標；jit 內只用陣列判斷，不丟例外。

    α 非有限、不在 [0,1)、或正吸音在工作精度下被捨成零時，整帶無效。
    先把整個無效帶換安全輸入，避免最大根或擬合的無效分支污染反傳。
    幾何由 ``late_decay_geometry`` 在 CPU 驗好；呼叫端負責形狀 (P,F)。
    """
    values = jnp.asarray(alpha)
    areas = jnp.asarray(geometry.patch_areas, dtype=values.dtype)
    form = jnp.asarray(geometry.form_factors, dtype=values.dtype)
    collision = jnp.asarray(geometry.collision_frequency_hz, dtype=values.dtype)
    invalid = jnp.any(~jnp.isfinite(values) | (values < 0.0) | (values >= 1.0)
                      | ((values > 0.0) & ((1.0 - values) == 1.0)), axis=0)
    invalid = invalid | ~jnp.any(values > 0.0, axis=0)
    safe_alpha = jnp.where(invalid[None, :], 0.5, values)
    reflection = 1.0 - safe_alpha
    roots = _exact_roots(form, areas, reflection)
    orders = _order_decay(form, reflection, areas)
    fit = _fit_decay_arrays(_decay_level(orders, roots), collision)
    numerical = ~invalid & (fit.numerical_failure | ~jnp.isfinite(roots))
    fit_eligible = ~(invalid | numerical)
    valid = fit.valid & fit_eligible
    return fit._replace(t20_s=jnp.where(valid, fit.t20_s, jnp.nan), valid=valid,
                        invalid_absorption=invalid, numerical_failure=numerical,
                        insufficient_decay_range=fit.insufficient_decay_range & fit_eligible,
                        insufficient_weight=fit.insufficient_weight & fit_eligible,
                        nonnegative_slope=fit.nonnegative_slope & fit_eligible)
