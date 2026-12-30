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
from aosr.physics.late_energy_jax import late_energy_geometry, solver_tolerance, symmetric_exchange

_HIGHEST = jax.lax.Precision.HIGHEST
LANCZOS_STEPS: Final = 32
"""一輪 Lanczos 疊幾步（格數不到這麼多就疊到格數）；一輪的暫存是「步數＋1」份 ``(P,F)``。"""
LANCZOS_CYCLES: Final = 4
"""最多幾輪，每輪從上一輪找到的向量重開；大房七種吸音擺法實量最多 3 輪。跑滿還沒進收斂線的頻點退回 ``eigh``。
另外找第二大的根那幾輪（:data:`SECOND_ROOT_CYCLES`）不算在裡面。"""
SECOND_ROOT_CYCLES: Final = 12
"""找第二大的根最多幾輪（:func:`_direction_is_settled`）；大房七種吸音擺法一到兩輪，細長的房間兩個根靠得近才要多疊幾輪。"""
SECOND_ROOT_REACH: Final = 10.0
"""疊 n 步分得清「相對距離 (10/n)² 以上」的兩個根：32 步 10%、64 步 2.4%、384 步 0.07%。量到的距離比這個小，就是步數還不夠下結論。
實量：貼著最大根藏一個、後面又緊跟一長串根時，一輪就認 4% 的話每二十萬案漏十幾案，認 10% 起一案都沒漏。"""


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


class _Second(NamedTuple):
    vector: jax.Array
    settled: jax.Array
    cycle: jax.Array


def _exact_roots(form: jax.Array, areas: jax.Array, reflectivity: jax.Array) -> jax.Array:
    """逐頻 ``T=W B`` 的最大根（``W=diag(r/A)``、``B`` 見 :func:`~aosr.physics.late_energy_jax.symmetric_exchange`），回 ``(F,)``。

    T 與 ``sqrt(W) B sqrt(W)`` 相似；非負矩陣的 Perron 根是最大實根。對反射率、形狀因子與面積都可微（:func:`_largest_roots`）。
    """
    return jnp.asarray(_largest_roots(symmetric_exchange(form, areas), reflectivity / areas[:, None]))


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
    """全部頻點一起用 Lanczos 找最大根，確認不了的頻點才各自退回 ``eigh``（#2220）。

    不能用冪法：高吸音只剩兩面硬牆對打時，最小根幾乎等於負的最大根，冪法永遠來回擺。
    起始向量是 ``D A``（格子等亮；``B`` 的列和就是面積），全面同吸音時它就是答案，一輪都不用跑。

    兩件事都過了才算數：殘差進收斂線，而且第二大的根離得夠遠（:func:`_direction_is_settled`）。只看殘差不夠（審查第 1 輪）：
    兩個根差 1e-14 時，兩個向量隨便混都是小殘差，根看起來對、導數卻平分；最大根住在面積很小的一區時，等亮起點也一開始就過線。
    保底平常一次都不跑（條件分支）；包進 ``jax.vmap`` 時條件分支會變成兩邊都算，答案不變，但每頻都要付一次 ``eigh``。
    """
    root_weight = jnp.sqrt(weight)
    limit = solver_tolerance(weight)
    start = root_weight * jnp.sum(exchange, axis=1)[:, None]
    length = jnp.linalg.norm(start, axis=0)
    start = start / jnp.where(length > 0.0, length, 1.0)  # 整頻全吸音：向量是 0、根是 0，不必找

    def unfinished(state: _Restart) -> jax.Array:
        return jnp.any(~(state.residual <= limit)) & (state.cycle < LANCZOS_CYCLES)

    nothing = jnp.zeros_like(start)

    def restart(state: _Restart) -> _Restart:
        vector = _lanczos_cycle(exchange, root_weight, state.vector, nothing, spare=nothing)
        tried = _Restart(vector, *_rayleigh(exchange, root_weight, vector), state.cycle + 1)
        better = tried.residual < state.residual
        return _Restart(jnp.where(better, tried.vector, state.vector), jnp.where(better, tried.root, state.root),
                        jnp.where(better, tried.seen, state.seen), jnp.where(better, tried.residual, state.residual), tried.cycle)

    state = jax.lax.while_loop(unfinished, restart, _Restart(start, *_rayleigh(exchange, root_weight, start), jnp.asarray(0)))
    settled = _direction_is_settled(exchange, root_weight, state)
    return _with_exact(exchange, root_weight, _Perron(state.root, state.seen, state.residual, ~settled))


def _direction_is_settled(exchange: jax.Array, root_weight: jax.Array, found: _Restart) -> jax.Array:
    """逐頻：最大根收斂了、而且找到的向量真的是它那一個方向，不是跟旁邊的混在一起。

    Davis–Kahan：向量歪掉的角度不超過「殘差÷到第二大根的距離」，要在 ``sqrt(eps)`` 以內（雙精度 1.5e-8，導數最多差它的兩倍）。
    第二大的根另外找：扣掉找到的向量，從亂數方向（:func:`_probes`）再疊一輪。不能拿第一次疊代裡的第二名充數——
    兩區一模一樣時，從等亮起點疊出來的每個向量都兩區對稱，永遠看不見「兩區相反」的那一個。
    這一輪找到的只會比真的第二大根小，所以加上它自己的殘差再比；比最大根還大（漏了更大的）也會在這裡現形。
    步數還不夠分清楚的距離不准拿來下結論（:data:`SECOND_ROOT_REACH`）：後面緊跟著一大串根時，一輪只看得到那一串，貼著最大根的那一個
    還沒浮出來。這時從疊到的地方再接一輪；真的靠很近時越疊越近，最後照樣過不了。兩個根一樣大時殘差常剛好算成 0，也是這一條擋下來的。"""
    first, second = _probes(root_weight)
    steepest = math.sqrt(float(np.finfo(found.root.dtype).eps))

    def unsure(state: _Second) -> jax.Array:
        return ~jnp.all(state.settled) & (state.cycle < SECOND_ROOT_CYCLES)

    def search(state: _Second) -> _Second:
        other = _lanczos_cycle(exchange, root_weight, state.vector, found.vector, spare=second)
        root, _seen, residual = _rayleigh(exchange, root_weight, other)
        distance, cycle = found.root - (root + residual * jnp.where(root > 0.0, root, 1.0)), state.cycle + 1
        reach = (SECOND_ROOT_REACH / (LANCZOS_STEPS * cycle.astype(root.dtype))) ** 2
        apart = (distance >= reach * found.root) & (found.residual * found.root <= steepest * distance)
        return _Second(other, state.settled | apart, cycle)

    failed = ~(found.residual <= solver_tolerance(found.root))  # 最大根自己就沒收斂（含非數字）：反正要退保底，不必找
    return ~failed & jax.lax.while_loop(unsure, search, _Second(first, failed, jnp.asarray(0))).settled


def _probes(root_weight: jax.Array) -> jax.Array:
    """每頻兩個亂數方向 ``(2,P,F)``，種子由那一頻自己的權重位元算出來：同樣的輸入每次都一樣，權重只差一個最小刻度就整組換掉。

    不能用寫死的方向（審查第 2 輪）：它跟「兩區相反」那個向量的內積隨面積比連續變化，總有一組面積比與格序讓內積剛好是 0，
    那一組就永遠看不見第二個根。種子跟著權重跳，內積就沒有連續的零點；給兩個是因為小矩陣走得完，兩個都要剛好垂直才會漏。"""
    words = root_weight.T.view(jnp.uint32)
    odd = np.random.default_rng(2220).integers(0, 2**32, words.shape[1], dtype=np.uint32) | np.uint32(1)
    seeds = jnp.sum(words * odd, axis=1, dtype=jnp.uint32)
    return jax.vmap(lambda seed: jax.random.normal(jax.random.key(seed), (2, *root_weight.shape[:1]), root_weight.dtype), out_axes=2)(seeds)


def _rayleigh(exchange: jax.Array, root_weight: jax.Array, vector: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """單位向量 ``v`` 的（瑞利商 ``λ``, ``z=B D v``, 相對殘差 ``|M v−λ v|/λ``），逐頻。"""
    seen = jnp.matmul(exchange, root_weight * vector, precision=_HIGHEST)
    image = root_weight * seen
    root = jnp.sum(vector * image, axis=0)
    return root, seen, jnp.linalg.norm(image - root * vector, axis=0) / jnp.where(root > 0.0, root, 1.0)


class _Lanczos(NamedTuple):
    basis: jax.Array
    before: jax.Array
    current: jax.Array
    beside: jax.Array


def _lanczos_cycle(exchange: jax.Array, root_weight: jax.Array, start: jax.Array, locked: jax.Array, spare: jax.Array) -> jax.Array:
    """從 ``start`` 疊一輪 Lanczos，回每頻最大那個 Ritz 向量，單位長、``(P,F)``。

    ``locked`` 是要避開的單位向量：整輪都只在跟它垂直的空間裡找；不必避開就給零向量。
    ``spare`` 是備用方向：從 ``start`` 搆得到的空間走完了（例如全面同吸音），剩下的步數從它接著疊；不要就給零向量。
    每步先照三項遞推扣掉前兩個向量，再對前面全部（含 ``locked``）重新正交一次，兩道合起來正交到捨入等級。
    基底排成 ``(F, 步數+2, P)``：重新正交是整輪最花時間的一步，同一頻的向量連著放，處理器上快三倍。"""
    patches, count = start.shape
    steps = min(LANCZOS_STEPS, patches)
    limit = solver_tolerance(start)

    def step(state: _Lanczos, index: jax.Array) -> tuple[_Lanczos, tuple[jax.Array, jax.Array]]:
        image = root_weight * jnp.matmul(exchange, root_weight * state.current, precision=_HIGHEST)
        along = jnp.sum(state.current * image, axis=0)
        rest, size = image - along * state.current - state.beside * state.before, jnp.linalg.norm(image, axis=0)
        # 剩下的只有捨入雜訊就是走完了：不把雜訊放大成方向，換 ``spare`` 接著疊；它也走完了就補零向量。
        ended = jnp.linalg.norm(rest, axis=0) <= limit * size
        rest, size = jnp.where(ended, spare, rest), jnp.where(ended, jnp.linalg.norm(spare, axis=0), size)
        overlap = jnp.einsum("fkp,pf->kf", state.basis, rest, precision=_HIGHEST)
        rest = rest - jnp.einsum("fkp,kf->pf", state.basis, overlap, precision=_HIGHEST)
        length = jnp.linalg.norm(rest, axis=0)
        alive = length > limit * size
        following, beside = jnp.where(alive, rest / jnp.where(alive, length, 1.0), 0.0), jnp.where(alive & ~ended, length, 0.0)
        return (_Lanczos(state.basis.at[:, index + 1].set(following.T), state.current, following, beside),
                (along + jnp.where(ended, 0.0, overlap[index]), beside))

    first = start
    for _ in range(2):
        first = first - locked * jnp.sum(locked * first, axis=0)
    length = jnp.linalg.norm(first, axis=0)
    first = first / jnp.where(length > 0.0, length, 1.0)
    # 第 0 格放要避開的向量，疊代從第 1 格起。
    basis = jnp.zeros((count, steps + 2, patches), dtype=start.dtype).at[:, 0].set(locked.T).at[:, 1].set(first.T)
    opening = _Lanczos(basis, jnp.zeros_like(first), first, jnp.zeros(count, dtype=start.dtype))
    ended, (diagonal, beside) = jax.lax.scan(step, opening, jnp.arange(1, steps + 1))
    index = jnp.arange(steps)
    small = jnp.zeros((count, steps, steps), dtype=start.dtype).at[:, index, index].set(diagonal.T)
    small = small.at[:, index[1:], index[:-1]].set(beside[:-1].T).at[:, index[:-1], index[1:]].set(beside[:-1].T)
    ritz = jnp.einsum("fkp,fk->pf", ended.basis[:, 1:-1], jnp.linalg.eigh(small)[1][:, :, -1], precision=_HIGHEST)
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
