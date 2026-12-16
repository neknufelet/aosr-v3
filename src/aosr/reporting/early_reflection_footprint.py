"""早期反射提醒單用的平面小幾何：凸多邊形相交、斜的橢圓落在多邊形裡的精確面積、天雲放不放得下。

只用標準庫、只看二維座標，不讀設定、不碰房間或物理。多邊形一律凸、頂點逆時針，不是就丟 ``ValueError``
（重複的頂點、邊中間多一個頂點照收）；只給 :mod:`aosr.reporting.early_reflection_advisory` 用。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Vec2 = tuple[float, float]
Ring = tuple[Vec2, ...]

# 「在邊上也算在裡面」讓的長度：只吸收幾公尺座標的浮點捨入（約 1e-15 m），遠小於任何施工尺寸。
EDGE_TOL_M = 1e-9
# 單位圓裡小於這個面積的交集是捨入（沿邊加總扇形角留下的），當作沒有交集。
_AREA_ROUNDING = 1e-12
# 挪移距離照真的邊界量；可行的地方退化成一條線或一點、被捨入裁光時，才依序讓這麼多（公尺）再試，最後一級就是「在邊上」那一把。
_SHIFT_SLACKS_M = (0.0, 1e-12, EDGE_TOL_M)


def _edges(ring: Sequence[Vec2]) -> list[tuple[Vec2, Vec2]]:
    return [(here, ring[(index + 1) % len(ring)]) for index, here in enumerate(ring)]


def _require_convex(ring: Sequence[Vec2]) -> None:
    """每個頂點都要在每一條邊的左手邊（或邊上），不然不是逆時針的凸多邊形；容許的捨入跟著多邊形自己的大小縮放。"""
    size = max((math.dist(ring[0], point) for point in ring), default=0.0)
    for (x0, y0), (x1, y1) in _edges(ring):
        if any((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0) < -EDGE_TOL_M * size for x, y in ring):
            raise ValueError(f"多邊形要是凸的、頂點逆時針，拿到 {tuple(ring)!r}")


def _inner_lines(ring: Sequence[Vec2]) -> list[tuple[Vec2, float]]:
    """每一條邊朝內的單位法線與常數：``法線·p ≥ 常數`` 就在這條邊的內側。重複的頂點之間沒有邊。"""
    _require_convex(ring)
    lines = []
    for (x0, y0), (x1, y1) in _edges(ring):
        length = math.hypot(x1 - x0, y1 - y0)
        if length == 0.0:
            continue
        normal = (-(y1 - y0) / length, (x1 - x0) / length)
        lines.append((normal, normal[0] * x0 + normal[1] * y0))
    return lines


def _clipped(ring: Ring, normal: Vec2, bound: float) -> Ring:
    """只留 ``normal·p ≥ bound`` 的那一半；縮成線段或一點也照樣回那幾個點。"""
    result: list[Vec2] = []
    for here, after in _edges(ring):
        a = normal[0] * here[0] + normal[1] * here[1] - bound
        b = normal[0] * after[0] + normal[1] * after[1] - bound
        if a >= 0.0:
            result.append(here)
        if (a > 0.0 > b) or (a < 0.0 < b):
            t = a / (a - b)
            result.append((here[0] + t * (after[0] - here[0]), here[1] + t * (after[1] - here[1])))
    return tuple(result)


def rectangle(u: Vec2, v: Vec2) -> Ring:
    """兩軸範圍的矩形。"""
    return (u[0], v[0]), (u[1], v[0]), (u[1], v[1]), (u[0], v[1])


def intersection(ring: Ring, other: Ring) -> Ring:
    """兩個凸多邊形的交集；沒有面積的交集回空的。"""
    _require_convex(ring)
    for normal, bound in _inner_lines(other):
        ring = _clipped(ring, normal, bound)
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in _edges(ring)) / 2.0
    return ring if area > EDGE_TOL_M**2 else ()


def contains(ring: Ring, point: Vec2) -> bool:
    """點在凸多邊形裡；剛好在邊上也算。"""
    return all(normal[0] * point[0] + normal[1] * point[1] - bound >= -EDGE_TOL_M for normal, bound in _inner_lines(ring))


@dataclass(frozen=True)
class Ellipse:
    """平面上的橢圓：圓心、長軸方向（單位向量）、長軸與短軸的全長。"""

    center: Vec2
    direction: Vec2
    long_m: float
    short_m: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) and value > 0.0 for value in (self.long_m, self.short_m)):
            raise ValueError(f"橢圓的兩個軸長都要是有限的正公尺數，拿到 {self.long_m!r}、{self.short_m!r}")

    def extent(self, axis: int) -> Vec2:
        """在第 ``axis`` 軸上從哪裡到哪裡。"""
        along, across = self.direction[axis], self.direction[1 - axis]
        half = math.hypot(self.long_m * along, self.short_m * across) / 2.0
        return self.center[axis] - half, self.center[axis] + half

    def share_inside(self, ring: Ring) -> float:
        """整個橢圓有多少比例落在凸多邊形裡（0 到 1，精確面積）：仿射成單位圓，再算圓跟多邊形的交集。"""
        _require_convex(ring)
        (dx, dy), (cx, cy) = self.direction, self.center
        unit = [(((x - cx) * dx + (y - cy) * dy) * 2.0 / self.long_m, ((y - cy) * dx - (x - cx) * dy) * 2.0 / self.short_m)
                for x, y in ring]
        area = sum(_disc_wedge(a, b) for a, b in _edges(unit))
        return min(1.0, area / math.pi) if area > _AREA_ROUNDING else 0.0


def _sector(a: Vec2, b: Vec2) -> float:
    return math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]) / 2.0


def _disc_wedge(a: Vec2, b: Vec2) -> float:
    """三角形（圓心、a、b）落在單位圓裡的帶號面積；沿多邊形每條邊加起來就是交集面積。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    square = dx * dx + dy * dy
    if square == 0.0:
        return 0.0
    middle = -(a[0] * dx + a[1] * dy) / square
    reach = middle * middle - (a[0] * a[0] + a[1] * a[1] - 1.0) / square
    if reach <= 0.0:
        return _sector(a, b)
    low, high = max(0.0, middle - math.sqrt(reach)), min(1.0, middle + math.sqrt(reach))
    if low >= high:
        return _sector(a, b)
    enter, leave = (a[0] + low * dx, a[1] + low * dy), (a[0] + high * dx, a[1] + high * dy)
    return _sector(a, enter) + (enter[0] * leave[1] - enter[1] * leave[0]) / 2.0 + _sector(leave, b)


def panel_fits(ring: Ring, center: Vec2, size: Vec2) -> bool:
    """邊順著兩軸的矩形板（``size`` 兩軸全長）中心放在 ``center``，四個角都在凸多邊形裡。"""
    (cx, cy), (hx, hy) = center, (size[0] / 2.0, size[1] / 2.0)
    return all(contains(ring, corner) for corner in rectangle((cx - hx, cx + hx), (cy - hy, cy + hy)))


def panel_shift_m(ring: Ring, point: Vec2, side_m: float) -> float | None:
    """方形板要離「對正 ``point``」多遠才放得下、而且還蓋得到 ``point``；對正就放得下是 0，怎麼挪都不行是 None。

    板的中心能待的地方＝凸多邊形每條邊各往內縮「板沿那條邊法線的半寬」，再限在離 ``point`` 兩軸都不超過半邊長的
    範圍裡；那塊也是凸多邊形，離 ``point`` 最近的距離就是答案。距離量到真的邊界，容差只用來判斷放不放得下。"""
    if panel_fits(ring, point, (side_m, side_m)):
        return 0.0
    half, lines = side_m / 2.0, _inner_lines(ring)
    for slack in _SHIFT_SLACKS_M:
        room = rectangle((point[0] - half, point[0] + half), (point[1] - half, point[1] + half))
        for normal, bound in lines:
            room = _clipped(room, normal, bound + half * (abs(normal[0]) + abs(normal[1])) - slack)
        if room:
            return min(_distance(point, a, b) for a, b in _edges(room))
    return None


def _distance(point: Vec2, a: Vec2, b: Vec2) -> float:
    """點到線段的距離。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    square = dx * dx + dy * dy
    t = 0.0 if square == 0.0 else min(1.0, max(0.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / square))
    return math.dist(point, (a[0] + t * dx, a[1] + t * dy))
