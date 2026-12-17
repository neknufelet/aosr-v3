"""板邊平滑過渡：有限矩形面的菲涅耳積分係數，反射與遮擋共用（票 #702）。

既有簡化式 ``K_i=min(1, f/f_i)`` 的來源式（Rindel 的有限反射板）：沿面的兩條邊各算一個一維菲涅耳積分，

``W = W₁·W₂``，``W_i = (1+j)/2·[F(u₂)−F(u₁)]``，``F(u) = C(u) − j·S(u)``，
``u = g·√(2/λ·(1/d₁+1/d₂)·(1−(ê_i·r̂)²))·(±L_i/2 − x_i)``

``x_i`` 是聲線跟面所在平面的交點沿那條邊的位移，落在面外照算；``g=√(L₁L₂cosθ/(p₁p₂))`` 是斜切投影的面積歸一
（同 :func:`aosr.physics.finite_reflector.effective_edge_lengths`），低頻極限 ``|W|²`` 才對得回 ``K₁K₂``。

- **反射**乘 ``min(1, |W|)``；**遮擋**乘 ``min(1, |1−W|)``。兩個都是實數、只減不加（Florian 2026-12-17 定案夾在 1 以下），
  沒有調參常數。板子本身仍不透聲：低頻「透過去」的是繞過板邊的聲波。
- **距離**用整條折線攤平後、從聲源到穿越點與穿越點到接收點的長度。
- **厚盒子**：射線穿進盒子的那幾個受光面，W 先相加再取 ``|1−W|``。薄板自動退回單片板；共用稜線正好擦過時兩面各一半，
  加起來是 1，不從稜線漏聲；低頻對回從聲線看過去的投影面積。只取進入面，聲源與接收點對調時厚盒子不嚴格相等。
- **貼地家具**把地板下的鏡像併成同一個盒子（高度方向 −H 到 H）：地板反射點剛好在前緣時底邊不是自由邊。
- **同一件同方向穿過兩次**（貼天花板的天雲）：取擋得最多的那一次，不相乘。間隙趨近零時板緣剩一半；
  兩次相隔很遠又都擦邊時會少算遮擋，最多約 6 dB。不同家具各自的係數相乘（近似）。

只算折線**實際穿過**的面。面的延伸平面剛好碰到牆上的反射點時，兩次穿越會同時出現或消失（只有斜天雲、斜牆房的垂直側面
會遇到，水平板與正放盒子不會），實測值寫在家具決策紙第 11 條。直達聲不走這裡（維持被擋就整份剔除）。
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import fresnel

from aosr.geometry.furniture import FurnitureBox, FurnitureFace, FurnitureKind, Vec3
from aosr.physics.finite_reflector import effective_edge_lengths

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
# 一維端點係數 (u₁, u₂)／√f：同一組端點在一次呼叫裡只積一次。
Ends = tuple[float, float]
Crossing = tuple[Ends, Ends]

# 等距密軸（0.5 Hz）先每 8 Hz 算一點、再用 10 點多項式補回；指揮 2026-12-17 核准，誤差由考卷釘住。
# 內插的是取絕對值與夾值之前的平滑複數；其他頻率軸（報表細軸）一律逐點直算。
DENSE_NODE_STEP_HZ = 8.0
DENSE_NODE_POINTS = 10


class _Axis:
    """一條頻率軸的取樣方式：直算的軸節點就是自己，等距密軸多一步多項式補點。"""

    def __init__(self, frequencies_hz: Sequence[float]) -> None:
        frequencies = np.asarray(frequencies_hz, dtype=np.float64)
        if frequencies.ndim != 1 or not bool(np.all(np.isfinite(frequencies) & (frequencies > 0.0))):
            raise ValueError("頻率必須是有限正數")
        self.count = len(frequencies)
        self._weights: FloatArray | None = None
        self._negative = np.zeros(0, dtype=bool)
        nodes = frequencies
        stride = _dense_stride(frequencies)
        if stride:
            before = DENSE_NODE_POINTS // 2 - 1
            cells = math.ceil(self.count / stride)
            nodes = frequencies[0] + (np.arange(cells + DENSE_NODE_POINTS - 1) - before) * (
                stride * (frequencies[1] - frequencies[0]))
            self._weights = _lagrange_weights(stride)
            self._negative = nodes < 0.0
        self.root = np.sqrt(np.abs(nodes))

    def expand(self, values: ComplexArray) -> ComplexArray:
        """節點上的複數補回整條軸。低端補點落到零頻以下時，W 對頻率的解析延拓是共軛（兩個一維各變號一次）。"""
        if self._weights is None:
            return values
        mirrored = np.where(self._negative, np.conj(values), values)
        windows = np.lib.stride_tricks.sliding_window_view(mirrored, DENSE_NODE_POINTS)
        return np.asarray((windows @ self._weights.T).reshape(-1)[:self.count], dtype=np.complex128)


def _dense_stride(frequencies: FloatArray) -> int:
    """等距而且節點真的比軸少很多才補點；不合回 0（逐點直算）。"""
    if len(frequencies) < 2:
        return 0
    step = float(frequencies[1] - frequencies[0])
    if step <= 0.0 or not bool(np.all(np.diff(frequencies) == step)):
        return 0
    stride = round(DENSE_NODE_STEP_HZ / step)
    return stride if stride > 1 and len(frequencies) > stride * DENSE_NODE_POINTS else 0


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


def _integrals(axis: _Axis) -> Callable[[Crossing], ComplexArray]:
    """一個面的 ``W₁·W₂``；同一次呼叫裡重複的端點不重算。"""
    done: dict[Ends, ComplexArray] = {}

    def one(ends: Ends) -> ComplexArray:
        if ends not in done:
            done[ends] = edge_integral(*ends, axis.root)
        return done[ends]

    return lambda crossing: one(crossing[0]) * one(crossing[1])


def _clamped_magnitude(values: ComplexArray) -> FloatArray:
    return np.asarray(np.minimum(1.0, np.sqrt(values.real ** 2 + values.imag ** 2)), dtype=np.float64)


def reflection_factor(frequencies_hz: Sequence[float], face: FurnitureFace, hit: Vec3, incident_direction: Vec3, *,
                      d_inc: float, d_refl: float, c: float) -> FloatArray:
    """一個面的反射聲壓倍率 ``min(1, |W|)``；``hit`` 是面所在平面上的鏡面反射點，可以在面外。"""
    scale = math.sqrt(2.0 * (1.0 / d_inc + 1.0 / d_refl) / c)
    ends: list[Ends] = []
    for effective, length, offset in zip(effective_edge_lengths(face, incident_direction), face.edge_lengths_m,
                                         face.edge_offsets(hit), strict=True):
        per_meter = scale * effective / length
        ends.append((per_meter * (-length / 2.0 - offset), per_meter * (length / 2.0 - offset)))
    axis = _Axis(frequencies_hz)
    return _clamped_magnitude(axis.expand(_integrals(axis)((ends[0], ends[1]))))


def transmission_factors(polylines: Sequence[Sequence[Vec3]], boxes: Sequence[FurnitureBox],
                         frequencies_hz: Sequence[float], *, c: float, margin_m: float) -> FloatArray:
    """每條折線（聲源、各反射點、接收點）每個頻率的遮擋聲壓倍率（折線數, 頻點數），落在 0 到 1；沒穿過任何盒子恰是 1。

    ``margin_m`` 是家具的接觸界線：反射點離面在它以內算在面上（貼著牆或天花板的板子）。"""
    axis = _Axis(frequencies_hz)
    integral = _integrals(axis)
    out = np.ones((len(polylines), axis.count), dtype=np.float64)
    by_length: dict[int, list[int]] = {}
    for row, polyline in enumerate(polylines):
        by_length.setdefault(len(polyline), []).append(row)
    for rows in by_length.values():
        vertices = np.asarray([polylines[row] for row in rows], dtype=np.float64)
        for box in boxes:
            for index, families in _crossings(vertices, box, c, margin_m).items():
                out[rows[index]] *= _one_box(families, integral, axis)
    return out


def _one_box(families: dict[int, list[Crossing]], integral: Callable[[Crossing], ComplexArray],
             axis: _Axis) -> FloatArray:
    """一條折線對一件盒子：不同朝向的受光面相加；同一朝向穿過好幾次時取擋得最多的那一次。"""
    per_family = [[integral(crossing) for crossing in crossings] for crossings in families.values()]
    rows = [_clamped_magnitude(axis.expand(np.asarray(1.0 - sum(combination), dtype=np.complex128)))
            for combination in itertools.product(*per_family)]
    return np.asarray(np.min(rows, axis=0), dtype=np.float64)


def _crossings(vertices: FloatArray, box: FurnitureBox, c: float, margin_m: float) -> dict[int, dict[int, list[Crossing]]]:
    """折線序號 → 受光面的法向軸 → 每一次穿進那個面的兩組端點係數。

    ``vertices`` 是（折線數, 頂點數, 3）。穿越照頂點在面的哪一側判；頂點在面上（接觸界線內）算還在外側，
    所以交點正好在頂點上只算一次，盒子貼齊牆或天花板時，回程那一次照樣算，跟間隙趨近零的極限相同。聲源或接收點
    就在面上的不算穿越。1−(ê·r̂)² 用另外兩個方向分量的平方和，掠射時不會相減成零。
    """
    axes = np.asarray(box.axes, dtype=np.float64)
    local = (vertices - np.asarray(box.bottom_center_m, dtype=np.float64)) @ axes.T
    low, high = (np.asarray(bound, dtype=np.float64) for bound in box.local_bounds)
    if FurnitureKind(box.kind).grounded:
        low[2] = -high[2]
    step = np.diff(local, axis=1)
    length = np.linalg.norm(step, axis=2)
    before = np.cumsum(length, axis=1) - length
    total = length.sum(axis=1)
    found: dict[int, dict[int, list[Crossing]]] = {}
    for normal in range(3):
        first, second = (other for other in range(3) if other != normal)
        start, stop = local[:, :-1, normal], local[:, 1:, normal]
        bottom, top = low[normal] + margin_m, high[normal] - margin_m
        rising, falling = (start <= bottom) & (stop > bottom), (start >= top) & (stop < top)
        for path, leg in zip(*np.nonzero(rising | falling), strict=True):
            plane = low[normal] if rising[path, leg] else high[normal]
            fraction = (plane - local[path, leg, normal]) / step[path, leg, normal]
            along = before[path, leg] + fraction * length[path, leg]
            rest = total[path] - along
            if along <= 0.0 or rest <= 0.0:
                continue
            point = local[path, leg] + fraction * step[path, leg]
            ray = step[path, leg] / length[path, leg]
            across_first, across_second = math.hypot(ray[normal], ray[second]), math.hypot(ray[normal], ray[first])
            scale = math.sqrt(2.0 / c * (1.0 / along + 1.0 / rest) * abs(ray[normal]) / (across_first * across_second))
            ends = tuple((float(scale * across * (low[edge] - point[edge])), float(scale * across * (high[edge] - point[edge])))
                         for edge, across in ((first, across_first), (second, across_second)))
            found.setdefault(int(path), {}).setdefault(normal, []).append((ends[0], ends[1]))
    return found
