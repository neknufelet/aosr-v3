"""鞋盒房間晚期混響能量的 JAX 版：同一套公式，對吸音率可微、可 ``jax.jit``。

公式照 :mod:`aosr.physics.late_energy`（決策紙
``late-energy-random-incidence-reciprocal-air-absorption.md``）：每格反射率
``1−α`` 乘中心點形狀因子得到逐頻反射算子 ``R``，直接解 ``(I−R)y=E``、取
reflected-only 的 ``Ry`` 做面積加權平均，再乘 Eyring 比值。

分兩半：

- 跟材料無關的幾何（分格面積、牆索引、形狀因子）由 :func:`late_energy_geometry`
  借 numpy 版那一份實作、用雙精度算好一次，當常數交進來；不在這裡另寫第二份
  形狀因子。
- 跟材料有關的那一半 :func:`late_energy_arrays` 只用 ``jax.numpy``，吸音率 ``α`` 形狀
  ``(6, F)``。**精度跟輸入走**：``α`` 是 float64 就整條雙精度、float32 就整條單精度；
  幾何常數換成 ``α`` 的精度再參與運算，``α`` 本身不轉型。矩陣乘法一律指定最高精度，
  不吃平台預設（有的顯卡單精度乘法預設會降精度）。

這一層不碰 JAX 全域設定（規矩卡 ``layers-import-downward-only``）：要雙精度，由呼叫端
在開機前經 runtime 那一層打開。jit 裡無法依數值報錯，所以 ``α`` 有限且在 ``[0,1]``
這件事由呼叫端負責，這裡只驗形狀與型別。

有效範圍用精度講、不用數字：``α > 0`` 的每一格，反射率 ``1−α`` 要在工作精度（``α`` 的 dtype）
下跟 1 分得開。分不開時（例如單精度下極小的 ``α`` 被捨掉、反射率恰為 1）那一格的吸音丟了，
全部丟光時耗散消失、``I−R`` 近奇異，求解沒有定義，但線性解照樣回一個有限的數、可能是負的。
``α`` 恰為 0 的剛性面是合法輸入，本來就沒有吸音可丟，不算。這裡不夾 ``α`` 下限、不把能量截成 0，
原始數字照算照回，另回逐頻旗標 ``dissipation_resolved``：有一格吸音被捨掉、或晚期能量非有限或
不大於 0，那一頻就是 False，呼叫端要自己查這一格。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.source_reference import DIFFUSE_MONOPOLE_4PI
from aosr.geometry.shoebox import Room, Wall
from aosr.physics.late_energy import _form_factors, _patch_geometry, _wall_areas
from aosr.physics.wall_surfaces import ZoneAbsorption, rectangle_patch_weights, validate_zone_absorption

_HIGHEST = jax.lax.Precision.HIGHEST
# Eyring 比值的上夾點跟 numpy 版同一個數：1 減單精度的一個最小刻度，單雙精度都表示得出來。
_EYRING_ALPHA_CEILING = 1.0 - float(np.finfo(np.float32).eps)
FREQUENCIES_PER_STEP: Final = 2
"""逐頻迴圈每一步解幾個頻點（#2024 審查第 1 輪）。處理器上「一批好幾點的批次乘法」跟「單一點的矩陣乘向量」走不同的
乘法核心、加總次序不同，總量的末位會變。每步留兩點的批次維，跟一次疊成 (F,P,P) 那版走同一個批次核心
（只有一點時兩版都退成單點，也一樣）。每步多放一個頻點的 P×P，顯存仍只要頻點數分之二。
當時非守住末位不可，是因為尾巴＝總量減前幾階；#2220 起尾巴直接解（:func:`solve_reflections`），不再從這裡的總量減出來。"""
SOLVER_RESIDUAL_TOL: Final = 64.0
"""殘差的收斂線，單位是工作精度的 eps（雙精度 64 eps ＝ 2^-46，約 1.4e-14）；共軛梯度、直接解的驗收與晚期衰減的最大根共用（#2220）。
這是演算法什麼時候停，不是裁判的尺：答案對不對照舊由 ``precision_contracts.toml`` 的 2^-38／2^-39 判。"""
ANSWER_ERROR_TOL: Final = 2048.0
"""共軛梯度的答案離真解最多幾個工作精度的 eps 才准用（雙精度 2048 eps ＝ 2^-41，約 4.5e-13）；證不出來的頻點改走逐頻直接解（#2220 審查第 1 輪）。
演算法的切換點，不是裁判的尺：只決定走哪一條路，兩條路的答案都由 ``precision_contracts.toml`` 的 2^-39 判。吸音率千分之幾以上不會切換。"""
NO_ANSWER_TOL: Final = 4.0
"""平均每次反射漏掉的能量不到幾個工作精度的 eps，就當那一頻沒有解（雙精度約 1e-15、單精度約 5e-7；#2220 審查第 2 輪）。完全不吸音的
封閉區漏不掉能量、方程無解，但形狀因子的捨入會假裝成一點點耗散（實量最多 0.9 個 eps）。也是演算法的切換點，不是裁判的尺。"""
CG_MAX_STEPS: Final = 200
"""共軛梯度最多幾步。大房 1,372 格實量最多 27 步（逐格吸音率 0.008～0.02）；走完還不夠準的那一頻改走直接解。"""


def _step_starts(count: int) -> tuple[int, tuple[int, ...]]:
    """（每步寬, 每步第一個頻點）：兩點一步；奇數時最後一步往前疊一點，重算前一點（逐位相同），不補假頻點也不切。"""
    width = min(count, FREQUENCIES_PER_STEP)
    starts = list(range(0, count - width + 1, width))
    if starts[-1] + width < count:
        starts.append(count - width)
    return width, tuple(starts)


def frequency_scan(step: Callable[..., tuple[jax.Array, ...]], inputs: tuple[jax.Array, ...],
                   outputs: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    """逐頻分步：每步從 ``inputs``（各 ``(F, …)``）取寬 :data:`FREQUENCIES_PER_STEP` 的列交給 ``step``（checkpoint：反傳時重算、
    不保存每步的中間矩陣），把它回的每一份 ``(寬, …)`` 寫回 ``outputs`` 同一批列，回寫好的 ``outputs``。

    結果直接寫進恰好 ``(F, …)`` 的陣列，不經過形狀轉換或切片：下游的面積加權（``(F,P)@(P)``）吃到的是迴圈結果本身，
    編譯器才會跟一次疊起來那版一樣排成獨立的矩陣乘向量；吃到形狀轉換或切片時它會被融合成另一種加總次序（審查第 1 輪，
    2026-12-20 florian-coder 實量）。奇數頻點那一步重算的前一點會被同值蓋掉，梯度只經最後寫入的那一份、每點只算一次。"""
    width, starts = _step_starts(inputs[0].shape[0])
    checked = jax.checkpoint(step)

    def body(written: tuple[jax.Array, ...], first: jax.Array) -> tuple[tuple[jax.Array, ...], None]:
        rows = tuple(jax.lax.dynamic_slice_in_dim(values, first, width) for values in inputs)
        results = checked(*rows)
        return tuple(jax.lax.dynamic_update_slice_in_dim(target, result, first, 0)
                     for target, result in zip(written, results, strict=True)), None

    written, _ = jax.lax.scan(body, outputs, jnp.asarray(starts))
    return tuple(written)


class LateEnergyGeometry(NamedTuple):
    """跟材料無關的那一半；NamedTuple 本身是 JAX 的樹狀資料，可以整包交進 jit。"""

    form_factors: NDArray[np.float64]
    patch_areas: NDArray[np.float64]
    wall_index: NDArray[np.int64]
    wall_areas: NDArray[np.float64]


def solver_tolerance(like: jax.Array) -> float:
    """``like`` 那個工作精度下的收斂線。"""
    return SOLVER_RESIDUAL_TOL * float(np.finfo(like.dtype).eps)


def symmetric_exchange(form_factors: jax.Array, patch_areas: jax.Array) -> jax.Array:
    """面積加權交換矩陣 ``B=diag(A)F``：形狀因子守互易，所以對稱；跟自己的轉置平均只去掉除面積又乘回的捨入差。"""
    exchange = patch_areas[:, None] * form_factors
    return (exchange + exchange.T) / 2.0


def _unit_columns(values: jax.Array) -> tuple[jax.Array, jax.Array]:
    """逐頻除掉一個 2 的次方，回（最大格在 1～2 之間的欄, 除掉的那個數）；整欄是零就照樣是零、除數回 0。

    不除最大格本身：那會先捨入一次，右側正負抵銷時這一點差會被放大成十幾萬倍（審查第 2 輪）。除 2 的次方一位都不會變。
    ``optimization_barrier`` 不能拿掉（#2220 審查第 1 輪）：右側或餘切是寫死的常數時，編譯器會把「先除再平方」排回「先平方再除」，
    單精度 1e-22 的平方是 0，算出來變成 0/0 的非數字。"""
    largest = jnp.max(jnp.abs(values), axis=0)
    size = jnp.where(largest > 0.0, _power_of_two(largest), 0.0)
    fenced = cast(Callable[[jax.Array], jax.Array], jax.lax.optimization_barrier)
    return fenced(values / jnp.where(size > 0.0, size, 1.0)), size


def _power_of_two(values: jax.Array) -> jax.Array:
    """不超過 ``values``（正數）的最大那個 2 的次方；乘除它都不會有捨入。"""
    return jnp.ldexp(jnp.ones_like(values), jnp.frexp(values)[1] - 1)


class _CgState(NamedTuple):
    solution: jax.Array
    residual: jax.Array
    direction: jax.Array
    squared: jax.Array
    step: jax.Array


def _conjugate_gradient(exchange: jax.Array, root_weight: jax.Array, right: jax.Array) -> jax.Array:
    """全部頻點一起解 ``(I−D B D) x = b``（``D=diag(root_weight)``，各 ``(P,F)``）；到收斂線的頻點先停，全部到了才收工。

    ``D B D`` 跟反射算子相似、譜半徑小於 1，所以系統對稱正定。先除掉每頻最大的一格再疊代：高階尾巴的右側是反射率的好幾次方，
    平方後在單精度會變成 0。這裡只管走到遞推殘差 ``|r|/|b|`` 進收斂線；答案準不準，由呼叫端拿原式核。
    右側整欄是零的頻點，答案就是零。"""
    unit, size = _unit_columns(right)
    squared = jnp.sum(unit * unit, axis=0)
    goal = squared * solver_tolerance(right) ** 2

    def unfinished(state: _CgState) -> jax.Array:
        return jnp.any(state.squared > goal) & (state.step < CG_MAX_STEPS)

    def advance(state: _CgState) -> _CgState:
        active = state.squared > goal
        weighted = jnp.matmul(exchange, root_weight * state.direction, precision=_HIGHEST)
        image = state.direction - root_weight * weighted
        curvature = jnp.sum(state.direction * image, axis=0)
        length = jnp.where(active, state.squared / jnp.where(active, curvature, 1.0), 0.0)
        solution, residual = state.solution + length * state.direction, state.residual - length * image
        squared = jnp.where(active, jnp.sum(residual * residual, axis=0), state.squared)
        turn = jnp.where(active, squared / jnp.where(active, state.squared, 1.0), 0.0)
        direction = jnp.where(active, residual + turn * state.direction, state.direction)
        return _CgState(solution, residual, direction, squared, state.step + 1)

    start = _CgState(jnp.zeros_like(unit), unit, unit, squared, jnp.asarray(0))
    return jax.lax.while_loop(unfinished, advance, start).solution * size


def _solved(right: jax.Array, image: jax.Array, solution: jax.Array) -> jax.Array:
    """逐頻：``image``（原式算子乘上 ``solution``）有沒有回到 ``right``；量法是殘差 ÷（右側＋解）≤ 收斂線，也就是倒推誤差。

    只拿來驗直接解有沒有解壞：這個數小只代表「解的是幾乎同一題」，條件差的時候答案還是可以差很多（:func:`_error_growth`）。
    用絕對值加總、不平方：右側只有 1e-22 時平方在單精度是 0，檢核會變成「0 ≤ 0」永遠過。非有限也算沒過。"""
    scale = jnp.sum(jnp.abs(right), axis=0) + jnp.sum(jnp.abs(solution), axis=0)
    return jnp.asarray(jnp.sum(jnp.abs(right - image), axis=0) <= solver_tolerance(right) * scale)


class _Reflections(NamedTuple):
    """一批頻點的反射方程 ``(I−R_f) x_f = b_f`` 解的時候要用的量（``R_f=diag(r_f)F``），全部不帶梯度。"""

    form: jax.Array
    areas: jax.Array
    reflectance: jax.Array
    exchange: jax.Array
    root_weight: jax.Array
    growth: jax.Array
    solvable: jax.Array


class _Answer(NamedTuple):
    """``field`` 是解；``solved`` 是逐頻可不可以用（正解不能用的頻點 ``field`` 是零）；``direct`` 是哪幾頻改走了直接解。"""

    field: jax.Array
    solved: jax.Array
    direct: jax.Array


def _prepare(form_factors: jax.Array, patch_areas: jax.Array, reflectance: jax.Array) -> _Reflections:
    form, areas, rows = (jax.lax.stop_gradient(values) for values in (form_factors, patch_areas, reflectance))
    exchange, root_weight = symmetric_exchange(form, areas), jnp.sqrt(rows / areas[:, None])
    growth = _error_growth(form, areas, rows, exchange, root_weight)
    return _Reflections(form, areas, rows, exchange, root_weight, growth, _solvable(form, areas, rows, growth))


def _error_growth(form: jax.Array, areas: jax.Array, reflectance: jax.Array, exchange: jax.Array, root_weight: jax.Array) -> jax.Array:
    """逐頻：殘差變成答案的誤差時，最多放大幾倍；全面同吸音率 α 時是 1/α。

    正解的誤差照能量量（面積加權的絕對值總和），轉置解照全部格子的絕對值總和量，這裡回兩者都適用的倍數。
    不是估計，是證得出來的上界：``R`` 沒有負值，只要找得到一組正的 ``h`` 讓 ``(I−R)h`` 每格都不小於 m > 0，``(I−R)`` 的逆矩陣就沒有
    負值、每一列的和不超過 ``max(h)/m``，轉置解的誤差就不超過殘差的這麼多倍；正解那一邊同理，換成 ``(I−Rᵀ)`` 與乘上面積的 ``F h``。
    ``h`` 拿全 1 的右側去解，解得粗也只會高估。找不到這種 ``h``（幾乎沒有吸音、疊代走不完）就回無限大。
    弱相連的小區也算得到：那一區漏不出去的能量會讓它自己那幾格的 ``h`` 變大。"""
    ones = root_weight * jnp.sum(exchange, axis=1)[:, None]
    reach = 1.0 + root_weight * _conjugate_gradient(exchange, root_weight, ones)
    seen = jnp.matmul(form, reach, precision=_HIGHEST)
    weighted = jnp.matmul(form.T, reflectance * areas[:, None] * seen, precision=_HIGHEST) / areas[:, None]
    least = jnp.min(jnp.minimum(reach - reflectance * seen, seen - weighted), axis=0)
    proven = (least > 0.0) & (jnp.min(jnp.minimum(reach, seen), axis=0) > 0.0)
    return jnp.where(proven, jnp.max(jnp.maximum(reach, seen), axis=0) / jnp.where(proven, least, 1.0), jnp.inf)


def _solvable(form: jax.Array, areas: jax.Array, reflectance: jax.Array, growth: jax.Array) -> jax.Array:
    """逐頻：反射方程到底有沒有解。不能拿答案回頭驗（審查第 2 輪）：有一塊封閉區完全不吸音時方程無解，直接解照樣回一個 1e15 的有限數，
    倒推誤差還很小。

    ``growth`` 遠小於 1/eps 就已經證明有解。其餘的可能真的無解、也可能只是共軛梯度步數不夠，逐頻另外證：直接解 ``(I−Rᵀ)w=A``，``w`` 每格都是正的、
    而且用兩倍位數重算的 ``(I−Rᵀ)w`` 每格都還有 ``A`` 的一半以上，``R`` 的譜半徑就一定小於 1。完全不吸音的封閉區過不了：
    那幾格的 ``(I−Rᵀ)w`` 加起來恰好是 0。最後 ``w/A``（能量平均要反射幾次才漏光）照 :data:`NO_ANSWER_TOL` 擋掉只靠捨入得來的耗散。"""

    def proven(row: jax.Array) -> jax.Array:
        visits = _transposed_direct(form, areas, row, areas)
        left = _exact_residual(form, row, areas, visits)
        real = jnp.max(visits / areas) * NO_ANSWER_TOL * float(np.finfo(row.dtype).eps) < 1.0
        return jnp.all(visits > 0.0) & jnp.all(jnp.abs(left) <= areas / 2.0) & real

    def each(one: tuple[jax.Array, jax.Array]) -> jax.Array:
        return jnp.asarray(jax.lax.cond(one[1], lambda: jnp.asarray(True), lambda: proven(one[0])))

    sure = growth * solver_tolerance(growth) < 1.0
    return jnp.asarray(jax.lax.cond(jnp.all(sure), lambda: sure, lambda: jax.lax.map(each, (reflectance.T, sure))))


def _good_enough(growth: jax.Array, residual: jax.Array, field: jax.Array) -> jax.Array:
    """逐頻：共軛梯度的答案證不證得出來夠準——殘差總和 × 放大倍數，在答案總和的 :data:`ANSWER_ERROR_TOL` 以內。

    殘差要加上它自己算出來時的捨入（解的一個最小刻度）：格數少時會剛好算成 0，不代表真的是 0。"""
    size, eps = jnp.sum(jnp.abs(field), axis=0), float(np.finfo(field.dtype).eps)
    return jnp.asarray(growth * (jnp.sum(jnp.abs(residual), axis=0) + eps * size) <= ANSWER_ERROR_TOL * eps * size)


def _with_direct(system: _Reflections, unit: jax.Array, field: jax.Array, trusted: jax.Array, *,
                 operator: Callable[[jax.Array], jax.Array],
                 direct: Callable[[jax.Array, jax.Array], jax.Array]) -> tuple[jax.Array, jax.Array]:
    """``trusted`` 是假的頻點改用 ``direct``（吃那一頻的反射率與右側），回（解, 逐頻可不可以用）。

    一次一頻，同時只放一份 P×P（#2024）；全部都可信（一般房間）就整段不跑。"""

    def each(one: tuple[jax.Array, ...]) -> jax.Array:
        row, right, kept, fine = one
        return jnp.asarray(jax.lax.cond(fine, lambda: kept, lambda: direct(row, right)))

    def rescue(kept: jax.Array) -> tuple[jax.Array, jax.Array]:
        found = jax.lax.map(each, (system.reflectance.T, unit.T, kept.T, trusted)).T
        return found, trusted | (system.solvable & _solved(unit, operator(found), found))

    found, solved = jax.lax.cond(jnp.all(trusted), lambda kept: (kept, trusted), rescue, field)
    return found, solved


def _solve(system: _Reflections, right: jax.Array) -> _Answer:
    """``(I−R)^-1 b = b + D (I−M)^-1 D B b``；保證不了答案的頻點改用 LU 直接解。

    直接解刻意跟正式 Python（:mod:`aosr.physics.late_energy`）同一個矩陣、同一種分解：吸音低到 1e-4 時，正式 Python 自己離真值
    就有 1e-12～1e-10，解得比它準反而對不上它。"""
    unit, size = _unit_columns(right)

    def operator(field: jax.Array) -> jax.Array:
        return field - system.reflectance * jnp.matmul(system.form, field, precision=_HIGHEST)

    def direct(row: jax.Array, given: jax.Array) -> jax.Array:
        return jnp.asarray(jnp.linalg.solve(jnp.eye(row.shape[0], dtype=row.dtype) - row[:, None] * system.form, given))

    weighted = system.root_weight * jnp.matmul(system.exchange, unit, precision=_HIGHEST)
    field = unit + system.root_weight * _conjugate_gradient(system.exchange, system.root_weight, weighted)
    trusted = (size == 0.0) | _good_enough(system.growth, system.areas[:, None] * (unit - operator(field)), system.areas[:, None] * field)
    found, solved = _with_direct(system, unit, field, trusted, operator=operator, direct=direct)
    return _Answer(jnp.where(solved, found, 0.0) * size, solved, ~trusted)


def _solve_transposed(system: _Reflections, right: jax.Array) -> _Answer:
    """反傳用的轉置解 ``(I−Rᵀ)^-1 c = c + B D (I−M)^-1 D c``；保證不了答案的頻點改用直接解（:func:`_transposed_direct`）。

    右側整欄是零（那一頻被呼叫端遮掉）答案就是零，不去解：無解的那一頻硬解會得到非數字，污染同一批的共用參數（審查第 2 輪）。"""
    unit, size = _unit_columns(right)

    def operator(field: jax.Array) -> jax.Array:
        return field - jnp.matmul(system.form.T, system.reflectance * field, precision=_HIGHEST)

    def direct(row: jax.Array, given: jax.Array) -> jax.Array:
        return _transposed_direct(system.form, system.areas, row, given)

    inner = system.root_weight * _conjugate_gradient(system.exchange, system.root_weight, system.root_weight * unit)
    field = unit + jnp.matmul(system.exchange, inner, precision=_HIGHEST)
    trusted = (size == 0.0) | _good_enough(system.growth, unit - operator(field), field)
    found, solved = _with_direct(system, unit, field, trusted, operator=operator, direct=direct)
    return _Answer(found * size, solved, ~trusted)


def _transposed_direct(form: jax.Array, areas: jax.Array, row: jax.Array, given: jax.Array) -> jax.Array:
    """一頻的 ``(I−Rᵀ)w=c``：直接解，拿兩倍位數的殘差再解兩次補回來，最後照能量守恆補一次。

    幾乎不吸音時誤差會放大 1/α 倍；右側正負抵銷時答案本身又很小，光是右側加總的捨入就超尺（審查第 2 輪），所以加總也要拆開加。
    殘差精化不管整房分成幾區都補得到，雙精度補完在 1e-15 以內。單精度格數多時殘差的位數不夠，剩下的誤差在「照面積分布」那個方向，
    靠守恆式扣掉：``(I−R)·1 = δ``（每格漏掉的比例），所以真解必有 ``Σδ_i w_i = Σc_i``。"""
    factors = jax.scipy.linalg.lu_factor((jnp.eye(row.shape[0], dtype=row.dtype) - row[:, None] * form).T)
    answer = jnp.asarray(jax.scipy.linalg.lu_solve(factors, given))
    for _ in range(2):
        answer = answer + jax.scipy.linalg.lu_solve(factors, _exact_residual(form, row, given, answer))
    lost = (1.0 - row) + row * _row_shortfall(form)
    whole, (front, rest) = jnp.sum(lost * areas), _halves(given)
    missing = jnp.sum(front) + jnp.sum(rest) - jnp.sum(lost * answer)
    return answer + areas * jnp.where(whole > 0.0, missing / jnp.where(whole > 0.0, whole, 1.0), 0.0)


def _halves(values: jax.Array) -> tuple[jax.Array, jax.Array]:
    """拆成「前半位數」與「剩下的」（給大小在 1 上下的數用）：前半都是同一個 2 的次方的整數倍，相加或兩兩相乘再相加，一位都不會掉。"""
    grid = 2.0 ** (np.finfo(values.dtype).nmant // 2)
    front = jnp.round(values * grid) / grid
    return front, values - front


def _exact_residual(form: jax.Array, row: jax.Array, given: jax.Array, answer: jax.Array) -> jax.Array:
    """``c−(I−Rᵀ)w``，差不多用兩倍位數算：每個數拆成兩半，大的那幾項加總一位都不掉，只有小的那幾項有捨入。

    大的那幾項每一步都沒有捨入，所以編譯器怎麼排加法次序、要不要合併乘加都不影響。先除 2 的次方，讓解與形狀因子的欄和都不到 1。"""
    load, reach = 2.0 * _power_of_two(jnp.max(jnp.sum(form, axis=0))), 2.0 * _power_of_two(jnp.max(jnp.abs(answer)))
    scaled = answer / reach
    (form_front, form_rest), (row_front, row_rest) = _halves(form / load), _halves(row)
    (front, rest), (given_front, given_rest) = _halves(scaled), _halves(given / reach)
    sent, sent_rest = _halves(row_front * front)
    sent_rest = sent_rest + (row_front * rest + row_rest * scaled)
    large = given_front - front + load * jnp.matmul(form_front.T, sent, precision=_HIGHEST)
    small = given_rest - rest + load * (jnp.matmul(form_front.T, sent_rest, precision=_HIGHEST)
                                        + jnp.matmul(form_rest.T, sent + sent_rest, precision=_HIGHEST))
    return (large + small) * reach


def _row_shortfall(form_factors: jax.Array) -> jax.Array:
    """每一列離 1 還差多少（``1−Σ_j F_ij``）。形狀因子的列和只準到最後一位，吸音 1e-5 時那一位就佔吸音的千億分之二，不能直接加。

    把每格拆成「前半位數」與「剩下的」分開加：前半都是同一個 2 的次方的整數倍，加總一位都不會掉。"""
    front, rest = _halves(form_factors)
    return (1.0 - jnp.sum(front, axis=1)) - jnp.sum(rest, axis=1)


def solve_reflections(form_factors: jax.Array, patch_areas: jax.Array, reflectance: jax.Array,
                      right: jax.Array) -> tuple[jax.Array, jax.Array]:
    """全部頻點一起解 ``(I−R_f) x_f = b_f``，``R_f=diag(r_f)F``；進出都是 ``(P,F)``，另回逐頻「正解可以用」。

    寫成對稱的 ``sqrt(r)`` 形式再交給自動微分不行：反射率 0（全吸音）時開根號的導數是無限大、梯度變 NaN。所以分兩層：
    自動微分看到的算子是 ``x−r·(F x)``，對 ``r``、``F``、``b`` 都是一次式，沒有開根號也沒有除法；解的時候才換成對稱正定形式
    （``D=sqrt(r/A)``、``B=diag(A)F``、``M=D B D``，``R=D²B``），全程不除以 ``r``。正解 :func:`_solve`、反傳 :func:`_solve_transposed`。

    共軛梯度的答案要先證得出來夠準（殘差 × :func:`_error_growth` 在 :data:`ANSWER_ERROR_TOL` 以內）才用，證不出來的頻點逐頻直接解。
    方程無解（:func:`_solvable`）或直接解也解壞時不默默交出去：正解那一頻回零、另回逐頻旗標，呼叫端要把那一頻標失效；轉置解沒有旗標可回，
    那一頻的梯度給 NaN，下游的有限性檢查會擋下來。呼叫端把失效的那一頻遮掉之後，梯度是零、不是 NaN：餘切是零就不解，正解也不是無限大。
    整批向量化（``jax.vmap``）照樣能用，但條件分支會變成兩邊都算，每頻都付幾次直接解。"""
    # 解法內部只負責把數解出來；對反射率與形狀因子的導數一律走 ``image`` 那條原式，面積本來就不在方程式裡。
    system = _prepare(form_factors, patch_areas, reflectance)

    def image(field: jax.Array) -> jax.Array:
        return field - reflectance * jnp.matmul(form_factors, field, precision=_HIGHEST)

    def forward(_: Callable[[jax.Array], jax.Array], given: jax.Array) -> tuple[jax.Array, jax.Array]:
        answer = _solve(system, given)
        return answer.field, answer.solved

    def backward(_: Callable[[jax.Array], jax.Array], given: jax.Array) -> tuple[jax.Array, jax.Array]:
        answer = _solve_transposed(system, given)
        return jnp.where(answer.solved, answer.field, jnp.nan), answer.solved

    field, solved = jax.lax.custom_linear_solve(image, right, forward, backward, has_aux=True)
    return field, solved


class LateEnergyArrays(NamedTuple):
    """逐頻輸出，每格形狀 ``(F,)``；前四格對應 ``LateEnergyBand`` 同名欄位。

    ``dissipation_resolved`` 是布林：那一頻 ``α > 0`` 的每一格 ``1−α`` 在工作精度下都小於 1、而且
    晚期能量有限且大於 0 才是 True。False 的那一頻求解沒有定義，前四格照算照回、不准當答案用。
    """

    alpha_bar: jax.Array
    raw_reverberant_energy: jax.Array
    eyring_ratio: jax.Array
    late_reverberant_energy: jax.Array
    dissipation_resolved: jax.Array


def late_energy_geometry(room: Room, n_per_wall: int) -> LateEnergyGeometry:
    """用 numpy 版唯一那一份分格與形狀因子實作，雙精度算好材料無關的常數。"""
    patches = _patch_geometry(room, n_per_wall)
    return LateEnergyGeometry(
        form_factors=_form_factors(patches),
        patch_areas=patches.areas,
        wall_index=patches.wall_index,
        wall_areas=_wall_areas(room),
    )


def checked_alpha(geometry: LateEnergyGeometry, alpha: jax.Array) -> jax.Array:
    """只驗形狀與型別（jit 裡也是靜態的）；不轉 ``α`` 的精度。"""
    values = jnp.asarray(alpha)
    if not jnp.issubdtype(values.dtype, jnp.floating):
        raise TypeError(f"吸音率必須是浮點陣列，收到 {values.dtype}")
    # 長方體是六面；非長方形房間（#1403 第四刀 e2）一個材料圖層一列，列數照幾何的牆面積（牆面積必須是一維）。
    if geometry.wall_areas.ndim != 1:
        raise ValueError(f"牆面積必須是一維，收到 {geometry.wall_areas.shape}")
    wall_count = geometry.wall_areas.shape[0]
    if values.ndim != 2 or values.shape[0] != wall_count or values.shape[1] == 0:
        raise ValueError(f"吸音率形狀必須是 ({wall_count}, F) 且 F>0，收到 {values.shape}")
    patch_count = geometry.patch_areas.shape[0]
    if geometry.form_factors.shape != (patch_count, patch_count):
        raise ValueError("形狀因子與分格面積的格數不同")
    if geometry.wall_index.shape != (patch_count,):
        raise ValueError("牆索引的形狀不對")
    return values


def patch_absorption(geometry: LateEnergyGeometry, alpha: jax.Array, alpha_by_patch: jax.Array | None) -> jax.Array:
    """逐塊吸音率 ``(P,F)``：沒另外給就照牆索引攤開；給了就只驗形狀與精度，不轉型。"""
    if alpha_by_patch is None:
        return alpha[jnp.asarray(geometry.wall_index), :]
    if alpha_by_patch.shape != (geometry.patch_areas.shape[0], alpha.shape[1]) or alpha_by_patch.dtype != alpha.dtype:
        raise ValueError("小塊吸音率的形狀或精度與逐牆列不同")
    return alpha_by_patch


def mean_absorption_and_eyring_ratio(geometry: LateEnergyGeometry, alpha: jax.Array) -> tuple[jax.Array, jax.Array]:
    """逐頻（牆面積加權平均吸音率, Eyring 比值）；穩態總量與逐階共用這一份。"""
    wall_areas = jnp.asarray(geometry.wall_areas, dtype=alpha.dtype)
    alpha_bar = jnp.matmul(wall_areas, alpha, precision=_HIGHEST) / jnp.sum(wall_areas)
    return alpha_bar, _eyring_ratio(alpha_bar)


def _eyring_ratio(alpha_bar: jax.Array) -> jax.Array:
    """``ᾱ/−ln(1−ᾱ)``，ᾱ 先夾進 ``[0, 1−ε32]``；ᾱ=0 回 1，梯度不經過 0/0。"""
    guarded = jnp.clip(alpha_bar, 0.0, _EYRING_ALPHA_CEILING)
    is_zero = guarded == 0.0
    safe = jnp.where(is_zero, jnp.ones_like(guarded), guarded)
    return jnp.where(is_zero, jnp.ones_like(guarded), safe / -jnp.log1p(-safe))


@jax.jit
def _reflected_fields(form_factors: jax.Array, reflectance: jax.Array, source: jax.Array) -> jax.Array:
    """逐頻 ``R_f y_f``：``R_f[i,j] = r_{f,i}·F_ij``、``(I−R_f) y_f = E_f``，回 ``(F, P)``。

    逐頻分步解（#2024，:func:`frequency_scan`）：每步只建 :data:`FREQUENCIES_PER_STEP` 個頻點的 P×P 反射算子與系統，
    反傳時重算、不保存每步的 LU；一次疊成 ``(F, P, P)`` 時，非長方形分區房 P 上千、聯集軸三百多點，光一份就好幾 GB，
    顯卡放不下。每步的寫法跟疊起來那一版逐行相同（同一個批次求解與批次乘法），算式不變；處理器雙精度連同下游面積加權
    跟疊起來那版逐位相同（2026-12-20 florian-coder 實量格數 6～216、頻點 1～316 共 120 例）。包一層 jit（編譯子函式）
    把逐頻迴圈收在子計算圖裡。"""
    def step(rows: jax.Array, energy: jax.Array) -> tuple[jax.Array]:
        transfer = rows[:, :, None] * form_factors[None, :, :]
        system = jnp.eye(form_factors.shape[0], dtype=form_factors.dtype)[None, :, :] - transfer
        field = jnp.linalg.solve(system, energy[:, :, None])[:, :, 0]
        return (jnp.einsum("fij,fj->fi", transfer, field, precision=_HIGHEST),)

    (reflected,) = frequency_scan(step, (reflectance, source), (jnp.zeros_like(reflectance),))
    return reflected


def late_energy_arrays(geometry: LateEnergyGeometry, alpha: jax.Array, *,
                       alpha_by_patch: jax.Array | None = None) -> LateEnergyArrays:
    """逐頻回（面積加權平均吸音率, 原始混響能量, Eyring 比值, 修正後晚期能量）。

    ``alpha`` 形狀 ``(牆數, F)``：長方體六面、牆的順序照 :meth:`Wall.wall_names`；非長方形房間一個材料圖層一列。輸出精度等於 ``alpha``
    的精度。逐頻反射算子 ``R_f[i,j] = (1−α_{w(i),f})·F_ij`` 逐頻分步直接解（:func:`_reflected_fields`，#2024）。

    ``α > 0`` 的格，``1−α`` 要在工作精度下跟 1 分得開；分不開（吸音被捨掉）時求解沒有定義、
    ``dissipation_resolved`` 為 False，呼叫端要自己查這格。``α`` 恰為 0 的剛性面合法、不算。
    旗標只由比較算出，不參與梯度，前四格的算法與它無關。
    """
    values = checked_alpha(geometry, alpha)
    dtype = values.dtype
    form_factors = jnp.asarray(geometry.form_factors, dtype=dtype)
    patch_areas = jnp.asarray(geometry.patch_areas, dtype=dtype)
    patch_count = patch_areas.shape[0]
    frequency_count = values.shape[1]
    total_area = jnp.sum(patch_areas)

    patch_alpha = patch_absorption(geometry, values, alpha_by_patch).T
    reflectance = 1.0 - patch_alpha
    source = jnp.broadcast_to(jnp.ones(patch_count, dtype=dtype) / total_area, (frequency_count, patch_count))
    reflected = _reflected_fields(form_factors, reflectance, source)
    mean_reflected = jnp.matmul(reflected, patch_areas, precision=_HIGHEST) / total_area
    raw = DIFFUSE_MONOPOLE_4PI * 4.0 * mean_reflected

    alpha_bar, ratio = mean_absorption_and_eyring_ratio(geometry, values)
    late = raw * ratio
    # 看實際參與求解的那一份反射率，不另算 1−α：「工作精度下分不分得開」就是這一份說了算。
    absorption_lost = jnp.any((patch_alpha > 0.0) & (reflectance >= 1.0), axis=1)
    resolved = jnp.any(patch_alpha > 0.0, axis=1) & ~absorption_lost & jnp.isfinite(late) & (late > 0.0)
    return LateEnergyArrays(
        alpha_bar=alpha_bar,
        raw_reverberant_energy=raw,
        eyring_ratio=ratio,
        late_reverberant_energy=late,
        dissipation_resolved=resolved,
    )


class ZonedLateEnergyGeometry(NamedTuple):
    """固定分區的交集權重；區域材料的列序是六面整面列後，按牆序接每面區序。"""

    whole: LateEnergyGeometry
    patch_weights: NDArray[np.float64]
    wall_weights: NDArray[np.float64]


def zoned_late_energy_geometry(room: Room, n_per_wall: int, absorption_by_zone: ZoneAbsorption) -> ZonedLateEnergyGeometry:
    """只用矩形座標生成權重；固定分區大小不參與材料梯度。"""
    whole = late_energy_geometry(room, n_per_wall)
    count = next((len(cell.absorption) for cells in absorption_by_zone.values() for cell in cells), 0)
    validate_zone_absorption(room, absorption_by_zone, count)
    row_count = len(Wall.all()) + sum(len(cells) for cells in absorption_by_zone.values())
    patches = np.zeros((len(whole.patch_areas), row_count), dtype=np.float64)
    walls = np.zeros((len(Wall.all()), row_count), dtype=np.float64)
    patches[np.arange(len(whole.patch_areas)), whole.wall_index] = 1.0
    walls[:, :len(Wall.all())] = np.eye(len(Wall.all()))
    offset = len(Wall.all())
    for index, name in enumerate(Wall.wall_names()):
        cells = absorption_by_zone.get(name, ())
        if not cells:
            continue
        start = index * n_per_wall**2
        patches[start:start+n_per_wall**2, index] = 0.0
        patches[start:start+n_per_wall**2, offset:offset+len(cells)] = rectangle_patch_weights(room, name, cells, n_per_wall)
        areas = [(cell.zone.u_m[1]-cell.zone.u_m[0]) *
                 (cell.zone.v_m[1]-cell.zone.v_m[0]) for cell in cells]
        walls[index, index] = 0.0
        walls[index, offset:offset+len(cells)] = [area / sum(areas) for area in areas]
        offset += len(cells)
    return ZonedLateEnergyGeometry(whole, patches, walls)


def _bounded_weighted_absorption(weights: NDArray[np.float64] | jax.Array, values: jax.Array) -> jax.Array:
    """分區凸組合只受正權重區的逐頻界約束；單一區直接取原列。"""
    coefficients = jnp.asarray(weights, dtype=values.dtype)
    active = coefficients > 0.0
    average = jnp.matmul(coefficients, values, precision=_HIGHEST) / jnp.sum(coefficients, axis=1)[:, None]
    lower = jnp.min(jnp.where(active[:, :, None], values[None, :, :], jnp.inf), axis=1)
    upper = jnp.max(jnp.where(active[:, :, None], values[None, :, :], -jnp.inf), axis=1)
    direct = values[jnp.argmax(coefficients, axis=1)]
    return jnp.where(jnp.sum(active, axis=1)[:, None] == 1, direct, jnp.clip(average, lower, upper))


@jax.custom_jvp
def _bounded_absorption_with_linear_gradient(weights: NDArray[np.float64] | jax.Array, values: jax.Array) -> jax.Array:
    """值沿用原浮點凸組合護欄；導數是固定權重平均，同材時也不能被 min/max 平分。

    非負權重的凸組合在數學上永遠在輸入上下界內；夾值只修捨入，不改物理導數。
    幾何權重明確傳入、不捕獲追蹤陣列；權重的切線不參與，只對材料吸音率求導。
    前向沿用原 helper，既有與新分區入口共用這份導數。
    """
    return _bounded_weighted_absorption(weights, values)


@_bounded_absorption_with_linear_gradient.defjvp
def _bounded_absorption_jvp(
    primals: tuple[jax.Array, jax.Array], tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    weights, values = primals
    coefficients = jnp.asarray(weights, dtype=values.dtype)
    tangent = jnp.matmul(coefficients, tangents[1], precision=_HIGHEST) / jnp.sum(coefficients, axis=1)[:, None]
    return _bounded_absorption_with_linear_gradient(weights, values), tangent


def zoned_late_energy_arrays(geometry: ZonedLateEnergyGeometry, alpha: jax.Array) -> LateEnergyArrays:
    """以固定交集對逐區 α 可微；六面整面列後，按 Wall.wall_names 與區宣告順序接矩形列。

    分區牆的整面輸入列不參與結果；有效範圍與旗標沿用原函式，呼叫端仍須保證 α 有限且在 [0,1]。
    """
    values = jnp.asarray(alpha)
    if not jnp.issubdtype(values.dtype, jnp.floating):
        raise TypeError("吸音率必須是浮點陣列")
    if values.ndim != 2 or values.shape[0] != geometry.wall_weights.shape[1] or values.shape[1] == 0:
        raise ValueError("分區吸音率形狀與幾何權重不同")
    walls = _bounded_absorption_with_linear_gradient(geometry.wall_weights, values)
    patches = _bounded_absorption_with_linear_gradient(geometry.patch_weights, values)
    return late_energy_arrays(geometry.whole, walls, alpha_by_patch=patches)
