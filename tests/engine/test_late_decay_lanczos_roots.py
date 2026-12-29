"""#2220 晚期衰減最大根的回歸考卷：批次 Lanczos、過不了殘差退回 ``eigh``、導數不除以反射率。

真值在這裡用 numpy 另外算，不走產品的對稱式：拿不對稱的 ``diag(r)F`` 做左右特徵向量。尺讀登記簿與既有梯度尺，不另立門檻。
小房、同行程、不開子行程。舊寫法（逐頻 ``eigh`` 直接自動微分）會紅的是反射率 0 的梯度與「整個分解只准當保底」那兩題；
其餘是控制組，守新寫法不准比舊的差。
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from decimal import Decimal, localcontext
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import ShapedArray
from jax.extend import core as jax_core
from numpy.typing import NDArray

from aosr.geometry.shoebox import Room
from aosr.physics import late_decay_jax, late_energy_jax
from aosr.physics.late_decay import late_decay_from_transfer
from tests.engine._precision_contracts import contract_value
from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL

type Floats = NDArray[np.float64]

ROOM = Room(4.5, 3.5, 2.6)


@pytest.fixture(autouse=True)
def _double_precision() -> Iterator[None]:
    with jax.enable_x64():
        yield


def _geometry(cells: int = 2) -> late_decay_jax.LateDecayGeometry:
    return late_decay_jax.late_decay_geometry(ROOM, cells, sound_speed_m_s=343.0)


def _roots(geometry: late_decay_jax.LateDecayGeometry) -> Callable[[jax.Array], jax.Array]:
    form, areas = jnp.asarray(geometry.form_factors), jnp.asarray(geometry.patch_areas)
    return lambda reflectivity: late_decay_jax._exact_roots(form, areas, reflectivity)


def _truth(form: Floats, reflectivity: Floats) -> tuple[Floats, Floats]:
    """逐頻（不對稱 ``T=diag(r)F`` 的最大實根, 它對 r 的導數 ``u_i (F x)_i/(u·x)``），x、u 是右、左特徵向量。"""
    tops, slopes = [], []
    for row in reflectivity.T:
        transfer = row[:, None] * form
        values, right = np.linalg.eig(transfer)
        other, left = np.linalg.eig(transfer.T)
        x, u = np.real(right[:, np.argmax(values.real)]), np.real(left[:, np.argmax(other.real)])
        tops.append(float(np.max(values.real)))
        slopes.append(u * (form @ x) / (u @ x))
    return np.asarray(tops, dtype=np.float64), np.asarray(slopes, dtype=np.float64).T


def _reflectivity(kind: str, patches: int) -> Floats:
    """逐格反射率（格子照六面排，每面一樣多格）。"""
    walls, rng = np.repeat(np.arange(6), patches // 6), np.random.default_rng(2224)
    if kind == "black_patches":  # 每三格一格全吸音
        return np.where(np.arange(patches)[:, None] % 3 == 0, 0.0, 1.0 - rng.uniform(0.02, 0.9, (patches, 3)))
    if kind == "facing_hard_walls":  # 只剩一對牆會反射、兩面還不一樣硬：最小根是最大根的 −0.9995 倍，冪法會來回擺
        rows = {0: [0.98, 0.9], 1: [0.4, 0.5]}
        return np.asarray([rows.get(int(wall), [1e-4, 1e-3]) for wall in walls])
    if kind == "low_absorption":
        return 1.0 - rng.uniform(0.008, 0.02, (patches, 4))
    if kind == "uniform":
        return np.tile([0.992, 0.9, 0.5, 0.05], (patches, 1))
    return 1.0 - rng.uniform(0.02, 0.9, (patches, 4))


@pytest.mark.parametrize("kind", ("black_patches", "facing_hard_walls", "low_absorption", "random"))
def test_root_and_gradient_match_the_unsymmetric_truth(kind: str) -> None:
    """最大根守 ``late_decay_t20_jax_vs_numpy``、對反射率的梯度守既有梯度尺，每一格都要有限。

    抓：導數又穿過 ``sqrt(r)`` 或除以反射率（``black_patches`` 整格變 NaN，舊寫法就是這樣）；換成冪法（``facing_hard_walls`` 不收斂）。
    正式入口會先把含全吸音的頻帶整帶標失效，所以這個 NaN 從 ``late_decay_arrays`` 看不到，要直接考最大根。"""
    geometry = _geometry()
    reflectivity = _reflectivity(kind, len(geometry.patch_areas))
    root, slope = _truth(geometry.form_factors, reflectivity)
    roots = _roots(geometry)
    np.testing.assert_allclose(np.asarray(jax.jit(roots)(jnp.asarray(reflectivity))), root,
                               rtol=contract_value("late_decay_t20_jax_vs_numpy"), atol=0.0)
    found = np.asarray(jax.jit(jax.grad(lambda values: jnp.sum(roots(values))))(jnp.asarray(reflectivity)))
    assert np.all(np.isfinite(found))
    np.testing.assert_allclose(found, slope, rtol=GRADIENT_REL, atol=GRADIENT_ABS)


def test_fully_absorbing_band_has_zero_root_and_zero_gradient() -> None:
    """整頻全吸音：根是 0、梯度是 0，不是 NaN；同一批裡的另一頻照常。"""
    geometry = _geometry()
    patches = len(geometry.patch_areas)
    reflectivity = jnp.asarray(np.column_stack((np.zeros(patches), np.full(patches, 0.7))))
    roots = _roots(geometry)
    np.testing.assert_allclose(np.asarray(roots(reflectivity)), [0.0, 0.7], rtol=contract_value("late_decay_t20_jax_vs_numpy"), atol=0.0)
    slope = np.asarray(jax.grad(lambda values: jnp.sum(roots(values)))(reflectivity))
    np.testing.assert_array_equal(slope[:, 0], 0.0)
    np.testing.assert_allclose(np.sum(slope[:, 1]), 1.0, rtol=GRADIENT_REL)


# ---- 保底 ----

def _facing_pairs(roots: Floats) -> tuple[jax.Array, jax.Array]:
    """每兩塊只互看的 N 對：第 j 對的根恰為 ``±roots[j]``，最大根的導數恰為第一對兩塊各 0.5。"""
    count = len(roots)
    exchange, first = np.zeros((2 * count, 2 * count)), 2 * np.arange(count)
    exchange[first, first + 1] = exchange[first + 1, first] = 1.0
    return jnp.asarray(exchange), jnp.asarray(np.repeat(roots, 2)[:, None])


def test_nearly_repeated_top_root_falls_back_to_the_exact_solver() -> None:
    """最大的兩個根只差 1e-7、其餘鋪滿：Lanczos 幾輪之內分不開，要退回 ``eigh``；根與導數都要準，已收斂的頻點不必退。

    抓：保底被拿掉或收斂線放寬。不退回時根差 4.5e-8、導數差 0.25（兩個向量混在一起）。"""
    exchange, close = _facing_pairs(np.concatenate(([0.9, 0.9 * (1.0 - 1e-7)], np.linspace(0.02, 0.88, 48))))
    _same, apart = _facing_pairs(np.concatenate(([0.9], np.full(49, 0.1))))
    weight = jnp.concatenate((close, apart), axis=1)
    found = late_decay_jax._perron(exchange, weight)
    assert np.asarray(found.fallback).tolist() == [True, False]
    np.testing.assert_allclose(np.asarray(found.root), 0.9, rtol=contract_value("late_decay_t20_jax_vs_numpy"), atol=0.0)
    slope = np.asarray(jax.jit(jax.grad(lambda values: jnp.sum(late_decay_jax._largest_roots(exchange, values))))(weight))
    expected = np.zeros(weight.shape)
    expected[:2] = 0.5
    np.testing.assert_allclose(slope, expected, rtol=GRADIENT_REL, atol=contract_value("late_decay_t20_jax_vs_numpy"))


@pytest.mark.parametrize("single", (False, True), ids=("double", "single"))
@pytest.mark.parametrize("room", (ROOM, Room(30.0, 4.0, 3.0)), ids=("ordinary", "long"))
def test_ordinary_absorption_never_needs_the_fallback(room: Room, single: bool) -> None:
    """一般房間與長條房的五種吸音擺法、單雙精度都要靠 Lanczos 自己收斂、自己確認第二大的根離得夠遠。
    抓：疊代壞掉（例如換成冪法）、每頻都偷偷退回完整分解——答案照樣對，只是變慢。"""
    dtype = jnp.float32 if single else jnp.float64
    geometry = late_decay_jax.late_decay_geometry(room, 3, sound_speed_m_s=343.0)
    areas = jnp.asarray(geometry.patch_areas, dtype=dtype)
    exchange = late_energy_jax.symmetric_exchange(jnp.asarray(geometry.form_factors, dtype=dtype), areas)
    kinds = ("black_patches", "facing_hard_walls", "low_absorption", "random", "uniform")
    each = [_reflectivity(kind, len(geometry.patch_areas)) for kind in kinds]
    found = jax.jit(late_decay_jax._perron)(exchange, jnp.asarray(np.column_stack(each), dtype=dtype) / areas[:, None])
    names = np.repeat(kinds, [values.shape[1] for values in each])
    assert names[np.asarray(found.fallback)].tolist() == [], np.asarray(found.residual)


def test_bands_called_converged_are_really_inside_the_line() -> None:
    """沒退回保底的頻點，殘差要真的在 2^-46（64 eps）以內。抓：收斂線放寬——根對殘差只有二次敏感，值看不出來，導數才會先歪。

    根距 3% 時一輪疊完殘差還有 3e-14 以上、要再疊一輪；收斂線放寬 16 倍就會停在那裡。"""
    exchange, weight = _facing_pairs(np.concatenate(([0.9, 0.9 * 0.97], np.linspace(0.02, 0.9 * 0.94, 48))))
    found = late_decay_jax._perron(exchange, weight)
    assert np.asarray(found.fallback).tolist() == [False]
    assert float(found.residual[0]) <= 2.0**-46


def test_running_out_of_cycles_falls_back_and_keeps_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """一輪都不准疊：每一頻都過不了殘差，全部退回 ``eigh``，根與梯度照樣守原本的尺。"""
    geometry = _geometry(1)
    reflectivity = _reflectivity("random", len(geometry.patch_areas))
    root, slope = _truth(geometry.form_factors, reflectivity)
    monkeypatch.setattr(late_decay_jax, "LANCZOS_CYCLES", 0)
    areas = jnp.asarray(geometry.patch_areas)
    exchange = late_energy_jax.symmetric_exchange(jnp.asarray(geometry.form_factors), areas)
    found = late_decay_jax._perron(exchange, jnp.asarray(reflectivity) / areas[:, None])
    assert np.all(np.asarray(found.fallback))
    np.testing.assert_allclose(np.asarray(found.root), root, rtol=contract_value("late_decay_t20_jax_vs_numpy"), atol=0.0)
    given = jax.jit(jax.grad(lambda values: jnp.sum(_roots(geometry)(values))))(jnp.asarray(reflectivity))
    np.testing.assert_allclose(np.asarray(given), slope, rtol=GRADIENT_REL, atol=GRADIENT_ABS)


# ---- 最大的兩個根幾乎一樣大：殘差小不代表方向對（審查第 1 輪缺陷 2） ----

def _joined(first: late_decay_jax.LateDecayGeometry, ratio: float, link: float) -> late_decay_jax.LateDecayGeometry:
    """兩份同樣的房間併成一個：第二份面積是第一份的 ``ratio`` 倍，對應格之間以 ``link`` 弱弱相連（第一份看第二份是 ``ratio·link``），守互易、列和是 1。"""
    form, count = first.form_factors, len(first.patch_areas)
    whole = np.block([[(1.0 - ratio * link) * form, ratio * link * np.eye(count)], [link * np.eye(count), (1.0 - link) * form]])
    return late_decay_jax.LateDecayGeometry(whole, np.concatenate((first.patch_areas, ratio * first.patch_areas)), first.collision_frequency_hz)


def _pair(collision: float) -> late_decay_jax.LateDecayGeometry:
    return late_decay_jax.LateDecayGeometry(np.array([[0.0, 1.0], [1.0, 0.0]]), np.ones(2), collision)


@pytest.mark.parametrize(("single", "ratio", "link", "gap"), ((False, 1e-6, 1e-12, 1e-11), (False, 1e-6, 1e-15, 1e-12), (True, 1e-3, 1e-7, -1e-4)),
                         ids=("double_1e-11", "double_1e-12", "single_1e-4"))
def test_small_region_with_the_larger_root_is_not_overlooked(single: bool, ratio: float, link: float, gap: float) -> None:
    """大區帶一個面積小很多、弱相連、衰減更慢的小區：最大根住在小區，等亮起點幾乎全在大區、殘差一開始就小到過線。

    T20 要對正式 Python：雙精度守 ``late_decay_t20_jax_vs_numpy``（2^-38）；單精度沒有登記尺，這裡只要求不漏掉小區（漏掉時差 9e-4）。"""
    dtype = np.float32 if single else np.float64
    geometry = _joined(_pair(50.0), ratio, link)
    alpha = np.repeat([0.012 + abs(gap), 0.012], 2).astype(dtype)[:, None]
    reflectivity = 1.0 - alpha.astype(np.float64)
    formal = late_decay_from_transfer(reflectivity[:, None, :] * geometry.form_factors[:, :, None], geometry.patch_areas, (100.0,),
                                      collision_frequency_hz=50.0, include_t30=False).bands[0].t20_s
    found = jax.jit(lambda values: late_decay_jax.late_decay_arrays(geometry, values))(jnp.asarray(alpha))
    assert np.asarray(found.valid).tolist() == [True]
    np.testing.assert_allclose(np.asarray(found.t20_s, dtype=np.float64), formal,
                               rtol=2.0**-13 if single else contract_value("late_decay_t20_jax_vs_numpy"), atol=0.0)


@pytest.mark.parametrize("single", (False, True), ids=("double", "single"))
def test_top_roots_equal_to_the_last_digit_always_fall_back(single: bool) -> None:
    """最大的兩個根完全相等、或只差一兩個最小刻度：一定要退保底，64 組根一頻都不准漏；差一兩格時導數要全歸大的那一對。

    這時混在一起的向量照樣是特徵向量，殘差常常剛好算成 0。抓：拿「0 ≤ 0」當作譜隙夠大；第二輪從對稱的起點找，找到零向量就當沒有第二個根。"""
    dtype = np.float32 if single else np.float64
    exchange = _facing_pairs(np.full(2, 0.5))[0].astype(dtype)
    top = np.random.default_rng(2234).uniform(0.3, 0.99, 64).astype(dtype)
    second = np.stack((top, np.nextafter(top, dtype(0.0)), np.nextafter(np.nextafter(top, dtype(0.0)), dtype(0.0))))
    weight = jnp.asarray(np.repeat(np.stack((np.tile(top, 3), second.ravel())), 2, axis=0))
    assert weight.dtype == dtype
    assert np.all(np.asarray(jax.jit(late_decay_jax._perron)(exchange, weight).fallback))
    slope = np.asarray(jax.jit(jax.grad(lambda values: jnp.sum(late_decay_jax._largest_roots(exchange, values))))(weight))
    np.testing.assert_allclose(np.sum(slope[:2, 64:], axis=0), 1.0, rtol=2.0**-17 if single else GRADIENT_REL)


def _two_pair_t20(form: Floats, first: Decimal, second: Decimal) -> Decimal:
    """四格兩對、碰撞頻率 100 Hz：兩對的反射率各是 ``first``、``second`` 時的 T20（80 位，照正式定義 512 階加精確根的尾巴）。"""
    near, far = Decimal(float(form[0, 1])), Decimal(float(form[0, 2]))
    root = (near * (first + second) + ((near * (first - second)) ** 2 + 4 * far * far * first * second).sqrt()) / 2
    left, right, orders = Decimal(1), Decimal(1), []
    for _ in range(512):
        left, right = first * (near * left + far * right), second * (near * right + far * left)
        orders.append((left + right) / 2)
    rest, decay = orders[-1] * root / (1 - root), []
    for energy in reversed(orders):
        rest += energy
        decay.append(rest)
    decay.reverse()
    level = [10 * (value / decay[0]).log10() for value in decay]
    weight = [1 / ((1 + (value + 5).exp()) * (1 + (-25 - value).exp())) for value in level]
    time = [Decimal(index + 1) / 100 for index in range(512)]
    none, whole = Decimal(0), sum(weight, Decimal(0))
    middle, mean = (sum((w * v for w, v in zip(weight, values, strict=True)), none) / whole for values in (time, level))
    spread = sum((w * (t - middle) ** 2 for w, t in zip(weight, time, strict=True)), none)
    return -60 * spread / sum((w * (t - middle) * (v - mean) for w, t, v in zip(weight, time, level, strict=True)), none)


@pytest.mark.parametrize("linked", (False, True), ids=("apart", "linked"))
@pytest.mark.parametrize(("single", "gap"), ((False, 1e-14), (True, 1e-5)), ids=("double", "single"))
def test_two_equal_regions_with_almost_equal_roots_get_their_own_gradients(single: bool, gap: float, linked: bool) -> None:
    """等面積兩區、吸音率只差一點點：等亮起點是兩個向量各半的混合，殘差一開始就過線。T20 對兩區吸音率的梯度各不相同，不准平分。

    真值是 80 位中央差分。譜隙逼近精度極限時，完整分解自己的向量也只準到「最小刻度÷譜隙」，所以只要求千分之五、單精度百分之五
    （平分時差 10% 以上）。抓：只看殘差就放行近重根。"""
    dtype, link = np.float32 if single else np.float64, gap / 100 if linked else 0.0
    geometry = _joined(_pair(100.0), 1.0, link)
    geometry = geometry._replace(form_factors=geometry.form_factors.astype(dtype).astype(np.float64))
    alpha = np.asarray([0.012, 0.012 + gap], dtype=dtype)
    slope = jax.jit(jax.grad(lambda values: late_decay_jax.late_decay_arrays(geometry, jnp.repeat(values, 2)[:, None]).t20_s[0]))(
        jnp.asarray(alpha))
    with localcontext() as context:
        context.prec = 80
        first, second = (Decimal(float(dtype(1.0) - value)) for value in alpha)
        step = Decimal("1e-23")
        truth = [float((_two_pair_t20(geometry.form_factors, first - a * step, second - b * step)
                        - _two_pair_t20(geometry.form_factors, first + a * step, second + b * step)) / (2 * step)) for a, b in ((1, 0), (0, 1))]
    assert abs(truth[0] / truth[1] - 1.0) > 0.2
    np.testing.assert_allclose(np.asarray(slope), truth, rtol=0.05 if single else 0.005)


@pytest.mark.parametrize(("cells", "uneven"), ((2, False), (3, True)), ids=("48_patches_even", "108_patches_uneven"))
@pytest.mark.parametrize(("single", "gap"), ((False, 1e-14), (True, 1e-5)), ids=("double", "single"))
def test_twin_rooms_with_almost_equal_roots_get_their_own_gradients(single: bool, gap: float, cells: int, uneven: bool) -> None:
    """兩間一樣的房擺在一起、反射率只差一點點，互不相通：最大根只屬於反射率高的那一間，另一間的根梯度要是零。

    108 格那組逐格吸音率不均勻：從等亮起點疊出來的空間永遠兩間對稱，看不見「兩間相反」的那個向量，疊幾步都不會提早走完。
    真值是把根換成單獨一間房的根（沒有近重根）再走同一條 T20。抓：只拿疊代空間裡看得到的第二大根當譜隙。"""
    dtype = np.float32 if single else np.float64
    room = _geometry(cells)
    patches = len(room.patch_areas)
    spread = np.random.default_rng(2232).uniform(0.008, 0.017, patches) if uneven else np.full(patches, 0.012)
    alpha = jnp.asarray(np.concatenate((spread + gap, spread)).astype(dtype)[:, None])
    twins = _joined(room, 1.0, 0.0)
    form, areas = jnp.asarray(room.form_factors, dtype=dtype), jnp.asarray(room.patch_areas, dtype=dtype)
    exact = late_decay_jax._exact_roots

    def t20(values: jax.Array) -> jax.Array:
        return late_decay_jax.late_decay_arrays(twins, values).t20_s[0]

    value, slope = jax.jit(jax.value_and_grad(t20))(alpha)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(late_decay_jax, "_exact_roots", lambda _form, _areas, rows: exact(form, areas, rows[patches:]))
        true_value, true_slope = jax.jit(jax.value_and_grad(lambda values: t20(values)))(alpha)
    sums, truth = (np.asarray(values).reshape(2, patches).sum(axis=1) for values in (slope, true_slope))
    assert abs(truth[0] / truth[1] - 1.0) > 0.1
    np.testing.assert_allclose(float(value), float(true_value), rtol=2.0**-15 if single else contract_value("late_decay_t20_jax_vs_numpy"))
    np.testing.assert_allclose(sums, truth, rtol=1e-3 if single else GRADIENT_REL)
    exchange = late_energy_jax.symmetric_exchange(jnp.asarray(twins.form_factors, dtype=dtype), jnp.asarray(twins.patch_areas, dtype=dtype))
    assert np.asarray(jax.jit(late_decay_jax._perron)(exchange, (1.0 - alpha) / jnp.tile(areas, 2)[:, None]).fallback).tolist() == [True]


def _whole_decompositions(expression: jax_core.ClosedJaxpr, patches: int) -> list[tuple[str, ...]]:
    """計算圖（含子圖）裡每一個吃 P×P 的 ``eigh`` 外面包著哪些運算（由外到內）。"""
    found: list[tuple[str, ...]] = []
    pending: list[tuple[object, tuple[str, ...]]] = [(expression.jaxpr, ())]
    while pending:
        node, inside = pending.pop()
        if isinstance(node, jax_core.ClosedJaxpr):
            pending.append((node.jaxpr, inside))
        elif isinstance(node, jax_core.Jaxpr):
            for equation in node.eqns:
                if equation.primitive.name == "eigh" and cast(ShapedArray, equation.invars[0].aval).shape[-2:] == (patches, patches):
                    found.append(inside)
                pending.extend((value, (*inside, equation.primitive.name)) for value in equation.params.values())
        elif isinstance(node, (tuple, list)):
            pending.extend((item, inside) for item in node)
    return found


def test_whole_matrix_decomposition_is_only_a_guarded_fallback() -> None:
    """正式入口 ``late_decay_arrays`` 的值與梯度：整個 P×P 的 ``eigh`` 只准待在條件分支裡當保底，平常一次都不跑。

    抓：又回到每頻無條件做一次完整分解（舊寫法；大房 1,372 格時最慢的就是它），或保底整段被拿掉（一個都找不到）。"""
    geometry = _geometry(3)
    patches = len(geometry.patch_areas)
    alpha = jnp.full((patches, 5), 0.1)

    def t20(values: jax.Array) -> jax.Array:
        return jnp.nansum(late_decay_jax.late_decay_arrays(geometry, values).t20_s)

    for function in (t20, jax.grad(t20)):
        found = _whole_decompositions(jax.make_jaxpr(function)(alpha), patches)
        assert found and all("cond" in inside for inside in found), found


# ---- 幾何導數、批次 ----

def test_geometry_gradients_are_real_not_silent_zeros() -> None:
    """拿形狀因子與面積求導要拿到真的導數，不准默默回 0。

    形狀因子：守互易的擾動，對中央差分。面積：最大根等於 ``diag(r)F`` 的根，跟面積無關，真值是 0；但它是「經過交換矩陣」與
    「經過權重 r/A」兩半相消來的，單獨一半是 0.1 以上，任何一半默默回 0 這裡就不是 0。"""
    geometry = _geometry(1)
    form, areas = jnp.asarray(geometry.form_factors), jnp.asarray(geometry.patch_areas)
    reflectivity, step = jnp.asarray(_reflectivity("random", len(geometry.patch_areas))), 1e-6
    noise = np.random.default_rng(2226).uniform(0.1, 1.0, form.shape)
    towards = jnp.asarray(noise + noise.T) / areas[:, None]

    def by_form(values: jax.Array) -> jax.Array:
        return jnp.sum(late_decay_jax._exact_roots(values, areas, reflectivity))

    central = float((by_form(form + step * towards) - by_form(form - step * towards)) / (2.0 * step))
    assert abs(central) > 1e-3
    np.testing.assert_allclose(float(jnp.sum(jax.grad(by_form)(form) * towards)), central, rtol=GRADIENT_REL, atol=0.0)

    whole = np.asarray(jax.grad(lambda values: jnp.sum(late_decay_jax._exact_roots(form, values, reflectivity)))(areas) * areas)
    half = np.asarray(jax.grad(lambda values: jnp.sum(late_decay_jax._exact_roots(form * (areas / values)[:, None], values,
                                                                              reflectivity)))(areas) * areas)
    assert np.max(np.abs(half)) > 0.1
    np.testing.assert_allclose(whole, 0.0, atol=GRADIENT_REL * float(np.max(np.abs(half))))


def test_batched_calls_match_one_by_one() -> None:
    """整批向量化（vmap）跟逐份呼叫同一個答案（保底的條件分支在 vmap 下兩邊都算，值不准變）。"""
    geometry = _geometry(1)
    alpha = jnp.asarray(np.random.default_rng(2227).uniform(0.05, 0.6, (3, len(geometry.patch_areas), 2)))

    def t20(values: jax.Array) -> jax.Array:
        return late_decay_jax.late_decay_arrays(geometry, values).t20_s

    singles = np.stack([np.asarray(jax.jit(t20)(values)) for values in alpha])
    assert np.all(np.isfinite(singles))
    np.testing.assert_allclose(np.asarray(jax.jit(jax.vmap(t20))(alpha)), singles, rtol=contract_value("late_decay_t20_jax_vs_numpy"), atol=0.0)
