"""第一階段房型的平面描法：外框裡每面牆可推、可轉（老闆 2026-11-30 選的描法 ②）。

**怎麼描。** 從上往下看，房間是外框（前後 ``depth_m`` × 左右 ``width_m``）裡的一個凸多邊形，
最多八面牆：前牆、後牆、左右側牆，加上四個角各一面斜牆。
- 前牆、後牆就貼在外框上（要往內推，改外框的前後長度就是了）。
- 側牆用兩個數描：前端往內推多少、後端往內推多少。兩端推得不一樣，牆就轉了一個角度
  （前端推得多＝前窄後寬）；兩個數都不會是負的，所以牆永遠不會跑出外框。
- 角牆也用兩個數描：從那個轉角沿前牆（或後牆）量多少、沿側牆量多少，兩點連成那面斜牆。
  量的起點是側牆推完之後的真轉角，不是外框的角，所以每個不為零的數都真的會切到東西。
  轉角是直角（那一側的側牆沒斜）時，兩邊一樣長就是 45° 切角；不一樣長，斜牆就轉成別的角度。

長方形、梯形、前窄後寬、切角六角、八角都是這套描法的特例；房間一定是凸的（每面牆都是直線、
每個轉角都往外凸），所以凹形（L 形）、超過八面牆、弧形牆都描不出來。

**座標。** x 從前牆量起（前牆 x=0、後牆 x=``depth_m``），y 從左側牆量起（聆聽者面向前牆時的左手邊
是 y=0）。z 從地板量起。這一支只用這一個框；換到方案裡哪一面是前牆由呼叫端轉。

**太短的牆。** 施工上做不出、也不該出現的短牆由呼叫端傳的 :class:`PlanLimits` 判：
- 角牆斜邊短於最短牆長就當沒切（兩個數照存，畫出來的房間不切那個角），讓長方形留在搜尋範圍裡。
  只要有一邊是零（不超過長度容差），那面斜牆就躺在另一面牆上、根本沒有切到角，也當沒切。
- 前牆、後牆、側牆被兩端的角牆吃到剩不到最短牆長，就是不合法；:meth:`PlanWalls.shortfalls` 列出差多少，
  搜尋拿這個差當幾何違反量，不靜悄悄修掉。
- 跟最短牆長比之前一律讓一個長度容差：0.3、0.4 這種普通數字算出來的 0.5 m 常常是 0.4999…，
  剛好等於最短牆長的牆要算合法、要算有切，不能因為浮點捨入一下有一下沒有。

**這一支只做純幾何**：標準庫加上同層的房間殼型別，不讀設定、不碰物理；界線全部由呼叫端傳入。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from aosr.geometry.room_shell import LayerTriangle, Placement, RoomShell, Vec3


Vec2 = tuple[float, float]

FRONT = "front"
BACK = "back"
LEFT = "left"
RIGHT = "right"
FRONT_LEFT = "front_left"
FRONT_RIGHT = "front_right"
BACK_LEFT = "back_left"
BACK_RIGHT = "back_right"
FLOOR = "floor"
CEILING = "ceiling"
CORNERS: tuple[str, ...] = (FRONT_LEFT, FRONT_RIGHT, BACK_LEFT, BACK_RIGHT)
# 八面牆照平面上逆時針的順序（z 朝上，從 +x 轉向 +y 的方向）：前左角起，
# 沿左側牆往後、後牆往右、右側牆往前、前牆往左。這也是房間殼圖層名的固定次序。
WALLS: tuple[str, ...] = (FRONT_LEFT, LEFT, BACK_LEFT, BACK, BACK_RIGHT, RIGHT, FRONT_RIGHT, FRONT)


def _finite_nonnegative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} 必須是有限、不小於零的公尺數，拿到 {value!r}")


@dataclass(frozen=True)
class SideWall:
    """一面側牆：前端、後端各從外框往內推多少（m）。"""

    front_inset_m: float
    back_inset_m: float

    def __post_init__(self) -> None:
        _finite_nonnegative("側牆前端內推", self.front_inset_m)
        _finite_nonnegative("側牆後端內推", self.back_inset_m)


@dataclass(frozen=True)
class CornerCut:
    """一個角的斜牆：從真轉角沿前牆或後牆量 ``along_end_m``、沿側牆量 ``along_side_m``（m）。"""

    along_end_m: float
    along_side_m: float

    def __post_init__(self) -> None:
        _finite_nonnegative("角牆沿前後牆那一邊", self.along_end_m)
        _finite_nonnegative("角牆沿側牆那一邊", self.along_side_m)



NO_CUT = CornerCut(0.0, 0.0)


@dataclass(frozen=True)
class PlanLimits:
    """平面描法的兩個界線：最短牆長，與比大小時讓的長度容差（只吸收浮點捨入，遠小於最短牆長）。"""

    min_wall_m: float
    tolerance_m: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_wall_m) or self.min_wall_m <= 0.0:
            raise ValueError(f"最短牆長必須是有限的正公尺數，拿到 {self.min_wall_m!r}")
        if not math.isfinite(self.tolerance_m) or not 0.0 < self.tolerance_m < self.min_wall_m:
            raise ValueError(f"長度容差必須是有限的正數、而且小於最短牆長，拿到 {self.tolerance_m!r}")

    def too_short(self, length_m: float) -> bool:
        """比最短牆長短（扣掉容差之後還短）。"""
        return length_m < self.min_wall_m - self.tolerance_m


@dataclass(frozen=True)
class PlanEdge:
    """平面上的一段牆：牆名與起訖點，照逆時針方向走。"""

    wall: str
    start: Vec2
    end: Vec2

    def length_m(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])


@dataclass(frozen=True)
class Shortfall:
    """一面前牆、後牆或側牆被角牆吃到太短：剩下 ``length_m``，比 ``min_wall_m`` 短（扣掉容差之後）。"""

    wall: str
    length_m: float
    min_wall_m: float

    def violation_m(self) -> float:
        """差多少才合法；一定大於零。"""
        return self.min_wall_m - self.length_m


@dataclass(frozen=True)
class PlanWalls:
    """外框加上八面牆的推法；``corners`` 照 :data:`CORNERS` 的次序（前左、前右、後左、後右）。"""

    depth_m: float
    width_m: float
    left: SideWall
    right: SideWall
    corners: tuple[CornerCut, CornerCut, CornerCut, CornerCut]

    def __post_init__(self) -> None:
        for name, value in (("外框前後長", self.depth_m), ("外框左右寬", self.width_m)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name}必須是有限的正公尺數，拿到 {value!r}")

    @classmethod
    def rectangle(cls, depth_m: float, width_m: float) -> PlanWalls:
        """沒有推、沒有切：就是外框本身。"""
        return cls(depth_m, width_m, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (NO_CUT, NO_CUT, NO_CUT, NO_CUT))

    @classmethod
    def symmetric(cls, depth_m: float, width_m: float, *, side: SideWall,
                  front_corner: CornerCut = NO_CUT, back_corner: CornerCut = NO_CUT) -> PlanWalls:
        """左右對稱：兩面側牆同一組推法，前面兩角、後面兩角各同一組切法。"""
        return cls(depth_m, width_m, side, side, (front_corner, front_corner, back_corner, back_corner))

    def corner(self, name: str) -> CornerCut:
        return self.corners[CORNERS.index(name)]

    def _effective(self, name: str, limits: PlanLimits) -> CornerCut:
        """真的要切的角；有一邊是零、或切出來的斜牆比最短牆長短，就當沒切。

        相鄰的前（後）牆或側牆本身已經縮成一點（兩邊推到對穿或剛好碰在一起）時量不出斜牆，
        照給的兩條腿算有切：那面牆反正已經不合法，兩條腿要照實算進 :meth:`shortfalls` 的差額，
        不能因為量不出來就當沒切、讓差額忽大忽小。
        """
        cut = self.corner(name)
        if cut.along_end_m <= limits.tolerance_m or cut.along_side_m <= limits.tolerance_m:
            return NO_CUT
        quad = self._quad()
        here = quad[name]
        end_neighbor = {FRONT_LEFT: FRONT_RIGHT, FRONT_RIGHT: FRONT_LEFT, BACK_LEFT: BACK_RIGHT, BACK_RIGHT: BACK_LEFT}
        side_neighbor = {FRONT_LEFT: BACK_LEFT, BACK_LEFT: FRONT_LEFT, FRONT_RIGHT: BACK_RIGHT, BACK_RIGHT: FRONT_RIGHT}
        end_target, side_target = quad[end_neighbor[name]], quad[side_neighbor[name]]
        if math.dist(here, end_target) <= limits.tolerance_m:
            return cut
        # 側牆斜的時候兩條腿不垂直，斜牆長度要照真的兩個點量，不用畢氏定理。
        on_end = _toward(here, end_target, cut.along_end_m)
        on_side = _toward(here, side_target, cut.along_side_m)
        return NO_CUT if limits.too_short(math.dist(on_end, on_side)) else cut

    def _quad(self) -> dict[str, Vec2]:
        """側牆推完、還沒切角的四個真轉角。"""
        d, w = self.depth_m, self.width_m
        return {FRONT_LEFT: (0.0, self.left.front_inset_m), BACK_LEFT: (d, self.left.back_inset_m),
                BACK_RIGHT: (d, w - self.right.back_inset_m), FRONT_RIGHT: (0.0, w - self.right.front_inset_m)}

    def shortfalls(self, limits: PlanLimits) -> tuple[Shortfall, ...]:
        """前牆、後牆、兩面側牆各剩多長；短於最短牆長（扣掉容差）的列出來（照 :data:`WALLS` 的次序）。

        前牆或後牆兩端推過頭（左右對穿）時剩下的長度是負的，照樣列、違反量照算。
        """
        quad = self._quad()
        cut = {name: self._effective(name, limits) for name in CORNERS}
        front = quad[FRONT_RIGHT][1] - quad[FRONT_LEFT][1]
        back = quad[BACK_RIGHT][1] - quad[BACK_LEFT][1]
        left = math.dist(quad[FRONT_LEFT], quad[BACK_LEFT])
        right = math.dist(quad[FRONT_RIGHT], quad[BACK_RIGHT])
        remaining = {
            LEFT: left - cut[FRONT_LEFT].along_side_m - cut[BACK_LEFT].along_side_m,
            BACK: back - cut[BACK_LEFT].along_end_m - cut[BACK_RIGHT].along_end_m,
            RIGHT: right - cut[BACK_RIGHT].along_side_m - cut[FRONT_RIGHT].along_side_m,
            FRONT: front - cut[FRONT_RIGHT].along_end_m - cut[FRONT_LEFT].along_end_m,
        }
        return tuple(Shortfall(wall, remaining[wall], limits.min_wall_m) for wall in WALLS
                     if wall in remaining and limits.too_short(remaining[wall]))

    def edges(self, limits: PlanLimits) -> tuple[PlanEdge, ...]:
        """逆時針的牆段（沒切的角不出現）；有太短的牆就丟 ``ValueError``，先問 :meth:`shortfalls`。"""
        short = self.shortfalls(limits)
        if short:
            listed = "、".join(f"{item.wall} 剩 {item.length_m:.3f} m" for item in short)
            raise ValueError(f"牆太短（最短 {limits.min_wall_m} m）：{listed}")
        quad = self._quad()
        # 每個轉角往前一段牆、往後一段牆各量一段；端牆（前、後）量 along_end，側牆量 along_side。
        ring = (FRONT_LEFT, BACK_LEFT, BACK_RIGHT, FRONT_RIGHT)
        side_after = {FRONT_LEFT: LEFT, BACK_LEFT: BACK, BACK_RIGHT: RIGHT, FRONT_RIGHT: FRONT}
        points: list[tuple[str, Vec2]] = []  # (從這一點出發的那段牆名, 點)
        for index, name in enumerate(ring):
            here = quad[name]
            before = quad[ring[index - 1]]
            after = quad[ring[(index + 1) % 4]]
            cut = self._effective(name, limits)
            if cut == NO_CUT:
                points.append((side_after[name], here))
                continue
            incoming_leg = cut.along_end_m if side_after[ring[index - 1]] in (FRONT, BACK) else cut.along_side_m
            outgoing_leg = cut.along_end_m if side_after[name] in (FRONT, BACK) else cut.along_side_m
            points.append((name, _toward(here, before, incoming_leg)))
            points.append((side_after[name], _toward(here, after, outgoing_leg)))
        return tuple(PlanEdge(wall, start, points[(i + 1) % len(points)][1])
                     for i, (wall, start) in enumerate(points))

    def area_m2(self, limits: PlanLimits) -> float:
        """地板面積（鞋帶公式）。"""
        return _signed_area([edge.start for edge in self.edges(limits)])

    def scaled(self, factor: float) -> PlanWalls:
        """所有長度一起乘 ``factor``：形狀不變、大小變（研究形狀時固定容積用）。"""
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"縮放倍數必須是有限的正數，拿到 {factor!r}")

        def side(item: SideWall) -> SideWall:
            return SideWall(item.front_inset_m * factor, item.back_inset_m * factor)

        cuts = tuple(CornerCut(c.along_end_m * factor, c.along_side_m * factor) for c in self.corners)
        return PlanWalls(self.depth_m * factor, self.width_m * factor, side(self.left), side(self.right),
                         (cuts[0], cuts[1], cuts[2], cuts[3]))

    def room_shell(self, height_m: float, limits: PlanLimits, *, speakers: Sequence[Placement] = (),
                   seats: Sequence[Placement] = ()) -> RoomShell:
        """直立牆的房間殼：地板、天花各一個凸多邊形，每面牆兩個三角形，法線一律朝房內。

        圖層名就是牆名（:data:`WALLS` 加上 ``floor``、``ceiling``），之後貼材料照圖層走。
        """
        if not math.isfinite(height_m) or height_m <= 0.0:
            raise ValueError(f"房高必須是有限的正公尺數，拿到 {height_m!r}")
        edges = self.edges(limits)
        corners = [edge.start for edge in edges]
        low: list[Vec3] = [(x, y, 0.0) for x, y in corners]
        high: list[Vec3] = [(x, y, height_m) for x, y in corners]
        triangles: list[LayerTriangle] = []
        # 牆段照逆時針走，房內在走的方向的左手邊；(低起, 高起, 高訖) 的法線朝左手邊＝朝房內。
        for index, edge in enumerate(edges):
            following = (index + 1) % len(edges)
            triangles.append(LayerTriangle(edge.wall, low[index], high[index], high[following]))
            triangles.append(LayerTriangle(edge.wall, low[index], high[following], low[following]))
        # 凸多邊形從第一點扇形切；逆時針的地板三角形法線朝上（朝房內），天花反過來。
        for index in range(1, len(corners) - 1):
            triangles.append(LayerTriangle(FLOOR, low[0], low[index], low[index + 1]))
            triangles.append(LayerTriangle(CEILING, high[0], high[index + 1], high[index]))
        return RoomShell("m", tuple(triangles), (), tuple(speakers), tuple(seats))


def _toward(origin: Vec2, target: Vec2, distance: float) -> Vec2:
    """從 ``origin`` 朝 ``target`` 走 ``distance``；兩點重合（前牆或後牆被兩邊推到沒了）時原地不動，交給太短的牆去報。"""
    length = math.dist(origin, target)
    if length == 0.0:
        return origin
    return (origin[0] + (target[0] - origin[0]) * distance / length,
            origin[1] + (target[1] - origin[1]) * distance / length)


def _signed_area(points: Sequence[Vec2]) -> float:
    total = 0.0
    for index, (x0, y0) in enumerate(points):
        x1, y1 = points[(index + 1) % len(points)]
        total += x0 * y1 - x1 * y0
    return total / 2.0
