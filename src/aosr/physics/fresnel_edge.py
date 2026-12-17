"""板邊平滑過渡：有限矩形面的菲涅耳積分係數，反射與遮擋共用（票 #702）。

既有簡化式 ``K_i=min(1, f/f_i)`` 的來源式（Rindel 的有限反射板）：沿面的兩條邊各算一個一維菲涅耳積分，

``W = W₁·W₂``，``W_i = (1+j)/2·[F(u₂)−F(u₁)]``，``F(u) = C(u) − j·S(u)``，
``u = g·√(2/λ·(1/d₁+1/d₂)·(1−(ê_i·r̂)²))·(±L_i/2 − x_i)``

``x_i`` 是聲線跟面所在平面的交點沿那條邊的位移，落在面外照算；``g=√(L₁L₂cosθ/(p₁p₂))`` 是斜切投影的面積歸一
（同 :func:`aosr.physics.finite_reflector.effective_edge_lengths`），低頻極限 ``|W|²`` 才對得回 ``K₁K₂``。

- **反射**乘 ``min(1, |W|)``；**遮擋**乘 ``min(1, |1−W|)``。兩個都是實數、只減不加（Florian 2026-12-17 定案夾在 1 以下），
  沒有調參常數。板子本身仍不透聲：低頻「透過去」的是繞過板邊的聲波。
- **距離**用整條折線攤平後、從聲源到穿越點與穿越點到接收點的長度。
- **一次入射**：折線的一段。折線在反射點攤平成一條直線，每一段看到的是盒子的一個鏡像，所以穿越點沿那一段所在的
  直線找（可以落在別段的範圍裡），只要在聲源與接收點之間就算；每個軸取聲線方向的進入面。這樣面的延伸平面滑過牆上
  的反射點時，前後兩次入射都看得到它，不會從一次跳到另一次。
- **離段權重**：每個交點的 W 先乘 ``w = min(1, L/D)`` 再合成。``L`` 是這一段自己的長度（貼地併段時是併起來的總長），
  ``D = √(d² + m²)``，``d`` 是交點落在這一段範圍外的沿線距離、``m`` 是交點離面矩形的面內距離。真的穿過面、或面比這一段
  還近時 ``w = 1``；牆角兩次反射之間的中段縮到零時，它對離開的面連續退回 0，不會沿直線伸到房外去擋（PR #2002 第 2 輪
  審查反例，指揮 2026-12-18 核准）。沒有調參常數，尺度就是那一段的長度。
- **厚盒子**：同一次入射的受光面 W 先相加再取 ``|1−ΣW|``。薄板自動退回單片板；共用稜線正好擦過時兩面各一半，加起來
  是 1，不從稜線漏聲；低頻對回從聲線看過去的投影面積。只取進入面，聲源與接收點對調時厚盒子不嚴格相等。
- **貼地家具**把地板下的鏡像併成同一個盒子（高度方向 −H 到 H）：地板反射點剛好在前緣時底邊不是自由邊。純地板反射點
  前後兩段在鏡像裡是同一條直線、看到同一個盒子，算同一次入射，用其中最長那段的直線。判斷上下鏡像的容差是 1e-9 加上
  極短段方向的捨入誤差上界（4 × 機器精度 × 座標大小 × (1/前段長 + 1/後段長)），純浮點誤差、不是物理常數：打在地板與
  牆的交界稜時中段只有幾奈米，方向只準到這麼多（PR #2002 第 2 輪，指揮 2026-12-18 核准）。
- **同一件穿過好幾次**（貼天花板的天雲去回各一次、沙發去程穿側面回程穿正面）：每一次各自合成，取擋得最多的那一次，
  不相乘、也不跨段把 W 加在一起（PR #2002 審查：跨段相加會讓兩次都擋住變回 0 dB）。間隙趨近零時板緣剩一半；
  兩次相隔很遠又都擦邊時會少算遮擋，最多約 6 dB。不同家具各自的係數相乘（近似）。
- **密軸補點**：只有呼叫端明確標明的 0.5 Hz 密軸才每 8 Hz 算一點再補；相位轉得快的面改用 4、2、1 Hz 節點，
  都不夠才逐點直算；整條軸上 |W| 小到可以忽略的面照樣用 8 Hz 節點（見下面常數）。

直達聲不走這裡（維持被擋就整份剔除）。
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import fresnel

from aosr.config.frequency_axis import GEOMETRIC_BAND_FREQUENCIES_HZ
from aosr.geometry.furniture import FurnitureBox, FurnitureFace, FurnitureKind, Vec3
from aosr.physics.finite_reflector import effective_edge_lengths

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
# 一維端點係數 (u₁, u₂)／√f：同一組端點在一次呼叫裡只積一次。
Ends = tuple[float, float]
Crossing = tuple[Ends, Ends]
# 一個面交點與它的離段權重 w（0 到 1，見模組說明）；W 乘上 w 再相加。
Weighted = tuple[Crossing, float]

# 核准的 0.5 Hz 密軸先每 8 Hz 算一點、再用 10 點多項式補回；指揮 2026-12-17 核准，誤差由考卷釘住。
# 呼叫端明確傳 ``dense_axis=True`` 才補點，而且軸必須逐點等於 GEOMETRIC_BAND_FREQUENCIES_HZ；其他頻率軸一律逐點直算。
# 內插的是取絕對值與夾值之前的平滑複數。
DENSE_NODE_STEP_HZ = 8.0
DENSE_NODE_POINTS = 10
# 一個面的 W 隨頻率轉的相位速度是 π/2·(u₁²+u₂²)（弧度／Hz，u 取兩條邊各自離得最遠的端點係數）。每個節點推進
# 不超過這個弧度才補點：8 Hz 節點不夠就改用 4、2、1 Hz 節點，都不夠才逐點直算。暫定，合併前請 Florian 核准：
# 校準掃描 0.75 以內單面最壞約 1.1e-6（PR #2002 第 1 輪返工報告）。
DENSE_PHASE_STEP_LIMIT_RAD = 0.75
# 相位轉得快、但整條節點軸上 |W| 的上界已經小於這個數的面照樣補點：補點誤差不超過 (1+Λ)·上界，
# Λ≈1.56 是 10 點多項式在中間那一格的 Lebesgue 常數，所以最多約 2.6e-8，遠小於 2e-5。這種面多半是喇叭或座位
# 剛好落在某個面的延伸平面上、交點離端點只有捨入誤差那麼近（端點係數上百萬），整條直算只是白花時間。
DENSE_NEGLIGIBLE_W = 1e-8
# 一維 |W_i| 的上界：兩端同號時 √2/(π·min|u|)（|F(u)−(1−j)/2·sgn u| ≤ 1/(π|u|)），否則 1.35（數值上界約 1.342）。
_EDGE_MAGNITUDE_CAP = 1.35
_DENSE_AXIS_HZ = np.asarray(GEOMETRIC_BAND_FREQUENCIES_HZ, dtype=np.float64)
# 判斷地板反射點前後兩段是不是上下鏡像（單位向量分量的捨入容差）。
_MIRROR_TOLERANCE = 1e-9
# 一段的單位方向誤差上界約是 這個倍數 × 機器精度 × 座標大小 ÷ 段長（相減與正規化各幾次捨入）。
_ROUNDING_FACTOR = 4.0


def is_dense_axis(frequencies_hz: Sequence[float]) -> bool:
    """這條軸是不是核准補點的 0.5 Hz 密軸本身（逐點相等）；接線層用它決定要不要傳 ``dense_axis=True``。"""
    return len(frequencies_hz) == len(_DENSE_AXIS_HZ) and bool(
        np.array_equal(np.asarray(frequencies_hz, dtype=np.float64), _DENSE_AXIS_HZ))


class _Grid:
    """密軸上一組等距節點與它的多項式權重；``step_hz`` 是節點間距。"""

    def __init__(self, frequencies: FloatArray, stride: int) -> None:
        step = float(frequencies[1] - frequencies[0])
        before = DENSE_NODE_POINTS // 2 - 1
        nodes = frequencies[0] + (np.arange(math.ceil(len(frequencies) / stride) + DENSE_NODE_POINTS - 1) - before) * (
            stride * step)
        self.step_hz = stride * step
        self.count = len(frequencies)
        self.weights = _lagrange_weights(stride)
        self.negative = nodes < 0.0
        self.root = np.sqrt(np.abs(nodes))
        self.lowest_root = float(np.min(self.root))

    def expand(self, values: ComplexArray) -> ComplexArray:
        """節點上的複數補回整條軸。低端補點落到零頻以下時，W 對頻率的解析延拓是共軛（兩個一維各變號一次）。"""
        mirrored = np.where(self.negative, np.conj(values), values)
        windows = np.lib.stride_tricks.sliding_window_view(mirrored, DENSE_NODE_POINTS)
        return np.asarray((windows @ self.weights.T).reshape(-1)[:self.count], dtype=np.complex128)


class _Axis:
    """一條頻率軸的取樣方式：預設逐點直算；明確指定的核准密軸另備 8、4、2、1 Hz 四組節點與多項式補點。"""

    def __init__(self, frequencies_hz: Sequence[float], *, dense_axis: bool) -> None:
        frequencies = np.asarray(frequencies_hz, dtype=np.float64)
        if frequencies.ndim != 1 or not bool(np.all(np.isfinite(frequencies) & (frequencies > 0.0))):
            raise ValueError("頻率必須是有限正數")
        self.count = len(frequencies)
        self.root = np.sqrt(frequencies)
        self.grids: tuple[_Grid, ...] = ()
        if dense_axis:
            if not is_dense_axis(frequencies_hz):
                raise ValueError("只有 0.5 Hz 密軸本身可以補點")
            coarsest = round(DENSE_NODE_STEP_HZ / float(frequencies[1] - frequencies[0]))
            self.grids = tuple(_Grid(frequencies, coarsest // divide) for divide in (1, 2, 4, 8))

    def grid_for(self, crossing: Crossing) -> int | None:
        """這個面用第幾組節點補點；都保證不了就回 None（逐點直算）。

        每個節點的相位推進 π/2·間距·(u₁²+u₂²) 不超過上限（u 是兩條邊各自最遠的端點係數）就用那組，越疏越先；
        或整條 8 Hz 節點軸上 |W| 的上界小到可以忽略，也用最疏那組。"""
        if not self.grids:
            return None
        squared = sum(max(abs(lower), abs(upper)) ** 2 for lower, upper in crossing)
        for index, grid in enumerate(self.grids):
            if 0.5 * math.pi * grid.step_hz * squared <= DENSE_PHASE_STEP_LIMIT_RAD:
                return index
        bound = 1.0
        for lower, upper in crossing:
            nearest = min(abs(lower), abs(upper)) * self.grids[0].lowest_root
            same_side = lower * upper > 0.0
            bound *= min(_EDGE_MAGNITUDE_CAP, math.sqrt(2.0) / (math.pi * nearest)) if same_side else _EDGE_MAGNITUDE_CAP
        return 0 if bound <= DENSE_NEGLIGIBLE_W else None


def _lagrange_weights(stride: int) -> FloatArray:
    """一格切成 ``stride`` 份時每一份的多項式權重（份數, 點數）；正好在節點上那一份恰是那一點。"""
    nodes = np.arange(DENSE_NODE_POINTS, dtype=np.float64) - (DENSE_NODE_POINTS // 2 - 1)
    at = np.arange(stride, dtype=np.float64) / stride
    weights = np.ones((stride, DENSE_NODE_POINTS), dtype=np.float64)
    for column, other in itertools.permutations(range(DENSE_NODE_POINTS), 2):
        weights[:, column] *= (at - nodes[other]) / (nodes[column] - nodes[other])
    return weights


def edge_integral(lower: float, upper: float, root_frequency: FloatArray) -> ComplexArray:
    """一維 ``(1+j)/2·[F(u₂)−F(u₁)]``；端點是 ``係數·√f``。無限寬趨近 1，端點同號且很遠趨近 0。"""
    high_s, high_c = fresnel(upper * root_frequency)
    low_s, low_c = fresnel(lower * root_frequency)
    cosine, sine = high_c - low_c, high_s - low_s
    out = np.empty(root_frequency.shape, dtype=np.complex128)
    out.real = 0.5 * (cosine + sine)
    out.imag = 0.5 * (cosine - sine)
    return out


def _integrals(axis: _Axis) -> Callable[[Sequence[Weighted]], ComplexArray]:
    """同一次入射幾個面的 ``Σw·W₁·W₂``（整條軸）：可補點的面按節點組在節點上相加、各補一次，其餘逐點直算再加上去。

    補點對節點值是線性的，所以先加後補等於各自補完再加；w 不超過 1，補點誤差界照舊。同一次呼叫裡重複的端點不重算。"""
    done: dict[tuple[Ends, int | None], ComplexArray] = {}

    def one(ends: Ends, grid: int | None) -> ComplexArray:
        key = (ends, grid)
        if key not in done:
            done[key] = edge_integral(*ends, axis.root if grid is None else axis.grids[grid].root)
        return done[key]

    def total(faces: Sequence[Weighted]) -> ComplexArray:
        out = np.zeros(axis.count, dtype=np.complex128)
        by_grid: dict[int | None, list[Weighted]] = {}
        for face in faces:
            by_grid.setdefault(axis.grid_for(face[0]), []).append(face)
        for grid, members in by_grid.items():
            summed = np.asarray(sum(weight * one(c[0], grid) * one(c[1], grid) for c, weight in members),
                                dtype=np.complex128)
            out = out + (summed if grid is None else axis.grids[grid].expand(summed))
        return out

    return total


def _clamped_magnitude(values: ComplexArray) -> FloatArray:
    return np.asarray(np.minimum(1.0, np.sqrt(values.real ** 2 + values.imag ** 2)), dtype=np.float64)


def reflection_factor(frequencies_hz: Sequence[float], face: FurnitureFace, hit: Vec3, incident_direction: Vec3, *,
                      d_inc: float, d_refl: float, c: float, dense_axis: bool = False) -> FloatArray:
    """一個面的反射聲壓倍率 ``min(1, |W|)``；``hit`` 是面所在平面上的鏡面反射點，可以在面外。

    ``dense_axis=True`` 只給核准的 0.5 Hz 密軸（:func:`is_dense_axis`），其他軸傳了會拒收。"""
    scale = math.sqrt(2.0 * (1.0 / d_inc + 1.0 / d_refl) / c)
    ends: list[Ends] = []
    for effective, length, offset in zip(effective_edge_lengths(face, incident_direction), face.edge_lengths_m,
                                         face.edge_offsets(hit), strict=True):
        per_meter = scale * effective / length
        ends.append((per_meter * (-length / 2.0 - offset), per_meter * (length / 2.0 - offset)))
    axis = _Axis(frequencies_hz, dense_axis=dense_axis)
    return _clamped_magnitude(_integrals(axis)([((ends[0], ends[1]), 1.0)]))


def transmission_factors(polylines: Sequence[Sequence[Vec3]], boxes: Sequence[FurnitureBox],
                         frequencies_hz: Sequence[float], *, c: float, margin_m: float,
                         dense_axis: bool = False) -> FloatArray:
    """每條折線（聲源、各反射點、接收點）每個頻率的遮擋聲壓倍率（折線數, 頻點數），落在 0 到 1；沒穿過任何盒子恰是 1。

    ``margin_m`` 是家具的接觸界線：貼地家具用它認地板反射點（高度在它以內）。
    ``dense_axis`` 同 :func:`reflection_factor`。"""
    axis = _Axis(frequencies_hz, dense_axis=dense_axis)
    integral = _integrals(axis)
    out = np.ones((len(polylines), axis.count), dtype=np.float64)
    by_length: dict[int, list[int]] = {}
    for row, polyline in enumerate(polylines):
        by_length.setdefault(len(polyline), []).append(row)
    for rows in by_length.values():
        vertices = np.asarray([polylines[row] for row in rows], dtype=np.float64)
        for box in boxes:
            for index, entries in _crossings(vertices, box, c, margin_m).items():
                out[rows[index]] *= _one_box(entries, integral)
    return out


def _one_box(entries: dict[int, list[Weighted]], integral: Callable[[Sequence[Weighted]], ComplexArray]) -> FloatArray:
    """一條折線對一件盒子：同一次入射的受光面 W 相加取 ``|1−ΣW|``；穿過好幾次時取擋得最多的那一次。"""
    rows = [_clamped_magnitude(1.0 - integral(crossings)) for crossings in entries.values()]
    return np.asarray(np.min(rows, axis=0), dtype=np.float64)


def _crossings(vertices: FloatArray, box: FurnitureBox, c: float, margin_m: float) -> dict[int, dict[int, list[Weighted]]]:
    """折線序號 → 第幾次入射 → 那一次穿進的各個面的兩組端點係數與離段權重（每個法向軸最多一面）。

    ``vertices`` 是（折線數, 頂點數, 3）。每一段是一次入射：把整條折線在反射點攤平成一條直線，這一段看到的是盒子的
    一個鏡像，所以穿越點照這一段所在的直線找（可以落在別段的範圍裡），只要在聲源與接收點之間就算。這樣交點滑過
    牆上的反射點時，前後兩次入射都還看得到那個面，不會從一次跳到另一次。貼地盒子的地板反射點（高度在接觸界線內）
    前後兩段在鏡像裡是同一條直線、看到同一個盒子，併成同一次。每個軸只取聲線方向的進入面；聲源或接收點就在面上
    的不算穿越。1−(ê·r̂)² 用另外兩個方向分量的平方和，掠射時不會相減成零。離段權重 ``min(1, L/D)`` 見模組說明。
    """
    axes = np.asarray(box.axes, dtype=np.float64)
    local = (vertices - np.asarray(box.bottom_center_m, dtype=np.float64)) @ axes.T
    low, high = (np.asarray(bound, dtype=np.float64) for bound in box.local_bounds)
    grounded = FurnitureKind(box.kind).grounded
    if grounded:
        low[2] = -high[2]
    step = np.diff(local, axis=1)
    length = np.linalg.norm(step, axis=2)
    before = np.cumsum(length, axis=1) - length
    total = length.sum(axis=1)
    # 每一段開一次新入射；貼地盒子在純地板反射點（高度在接觸界線內、前後兩段上下鏡像）接著上一段、用上一段的直線。
    with np.errstate(invalid="ignore", divide="ignore"):
        rays = step / length[..., None]
    # 極短的段方向只準到座標捨入誤差除以段長：容差加上這一項，牆角極短中段才不會因捨入沒併上（PR #2002 第 2 輪）。
    scale = np.max(np.abs(local), axis=(1, 2))[:, None]
    with np.errstate(divide="ignore"):
        tolerance = _MIRROR_TOLERANCE + _ROUNDING_FACTOR * np.finfo(np.float64).eps * scale * (
            1.0 / length[:, :-1] + 1.0 / length[:, 1:])
    mirrored = (np.all(np.abs(rays[:, :-1, :2] - rays[:, 1:, :2]) <= tolerance[..., None], axis=2)
                & (np.abs(rays[:, :-1, 2] + rays[:, 1:, 2]) <= tolerance))
    joined = (np.abs(local[:, 1:-1, 2]) <= margin_m) & mirrored if grounded else np.zeros(mirrored.shape, dtype=bool)
    # 長度為零的段（同一個反射點重複，例如打在牆角）沒有方向，不算一次入射。
    starts = np.concatenate([np.ones((len(local), 1), dtype=bool), ~joined], axis=1) & (length > 0.0)
    found: dict[int, dict[int, list[Weighted]]] = {}
    for path, leg in zip(*np.nonzero(starts), strict=True):
        last = leg  # 這一次入射的範圍：貼地併段時一路併到最後一段
        while last < len(joined[path]) and joined[path, last]:
            last += 1
        span = (before[path, leg], before[path, last] + length[path, last])
        # 併段用最長那段的直線（貼地盒子上下對稱，鏡像就是自己）；極短段的方向只準到捨入誤差。
        line = leg + int(np.argmax(length[path, leg:last + 1]))
        ray = rays[path, line]
        for normal in range(3):
            if ray[normal] == 0.0:
                continue
            first, second = (other for other in range(3) if other != normal)
            plane = low[normal] if ray[normal] > 0.0 else high[normal]
            distance = (plane - local[path, line, normal]) / ray[normal]
            along = before[path, line] + distance
            rest = total[path] - along
            if not (along > 0.0 and rest > 0.0):
                continue
            point = local[path, line] + distance * ray
            outside = max(0.0, span[0] - along, along - span[1])
            miss = math.hypot(*(max(0.0, low[edge] - point[edge], point[edge] - high[edge]) for edge in (first, second)))
            reach, apart = span[1] - span[0], math.hypot(outside, miss)
            weight = 1.0 if apart <= reach else float(reach / apart)
            across_first, across_second = math.hypot(ray[normal], ray[second]), math.hypot(ray[normal], ray[first])
            scale = math.sqrt(2.0 / c * (1.0 / along + 1.0 / rest) * abs(ray[normal]) / (across_first * across_second))
            ends = tuple((float(scale * across * (low[edge] - point[edge])), float(scale * across * (high[edge] - point[edge])))
                         for edge, across in ((first, across_first), (second, across_second)))
            found.setdefault(int(path), {}).setdefault(int(leg), []).append(((ends[0], ends[1]), weight))
    return found
