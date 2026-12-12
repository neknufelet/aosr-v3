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
是 y=0）。z 從地板量起。這叫「平面框」；方案的房間外框是長方體 ``Room``，前牆是它四面直立牆的哪一面，
由 :class:`PlanFrame` 換算（四種都是純旋轉加平移，逆時針還是逆時針、法線還是朝房內）。

**太短的牆。** 施工上做不出、也不該出現的短牆由呼叫端傳的 :class:`PlanLimits` 判：
- 角牆斜邊短於最短牆長就當沒切（兩個數照存，畫出來的房間不切那個角），讓長方形留在搜尋範圍裡。
  只要有一邊是零（不超過長度容差），那面斜牆就躺在另一面牆上、根本沒有切到角，也當沒切。
- 前牆、後牆、側牆被兩端的角牆吃到剩不到最短牆長，就是不合法；:meth:`PlanWalls.shortfalls` 列出差多少，
  搜尋拿這個差當幾何違反量，不靜悄悄修掉。
- 跟最短牆長比之前一律讓一個長度容差：0.3、0.4 這種普通數字算出來的 0.5 m 常常是 0.4999…，
  剛好等於最短牆長的牆要算合法、要算有切，不能因為浮點捨入一下有一下沒有。
- 長度為零的牆畫不出有法線的三角形，:meth:`PlanWalls.edges` 直接擋下，不等 :meth:`PlanWalls.shortfalls`。

**這一支只做純幾何**：標準庫加上同層的房間殼型別，不讀設定、不碰物理；界線全部由呼叫端傳入。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from aosr.geometry.room_shell import LayerTriangle, Placement, RoomShell, Vec3
from aosr.geometry.shoebox import Room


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


def _require_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} 必須是有限值，拿到 {value!r}")
    return value


def _require_finite_point(name: str, point: Vec2) -> Vec2:
    if not (math.isfinite(point[0]) and math.isfinite(point[1])):
        raise ValueError(f"{name} 座標必須是有限值，拿到 {point!r}")
    return point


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
    """平面描法的兩個界線：最短牆長，與比大小時讓的長度容差。"""

    min_wall_m: float
    tolerance_m: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_wall_m) or self.min_wall_m <= 0.0:
            raise ValueError(f"最短牆長必須是有限的正公尺數，拿到 {self.min_wall_m!r}")
        if not math.isfinite(self.tolerance_m) or not 0.0 < self.tolerance_m < self.min_wall_m:
            raise ValueError(f"長度容差必須是有限的正數、而且小於最短牆長，拿到 {self.tolerance_m!r}")

    def too_short(self, length_m: float) -> bool:
        """比最短牆長短（扣掉容差之後還短）。"""
        _require_finite("牆長", length_m)
        return length_m < self.min_wall_m - self.tolerance_m


@dataclass(frozen=True)
class PlanEdge:
    """平面上的一段牆：牆名與起訖點，照逆時針方向走。"""

    wall: str
    start: Vec2
    end: Vec2

    def __post_init__(self) -> None:
        _require_finite_point(f"牆段 {self.wall} 起點", self.start)
        _require_finite_point(f"牆段 {self.wall} 終點", self.end)

    def length_m(self) -> float:
        return _require_finite(
            f"牆段 {self.wall} 長度",
            math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]),
        )


@dataclass(frozen=True)
class Shortfall:
    """一面前牆、後牆或側牆被角牆吃到太短：剩下 ``length_m``，比 ``min_wall_m`` 短（扣掉容差之後）。"""

    wall: str
    length_m: float
    min_wall_m: float

    def __post_init__(self) -> None:
        _require_finite(f"短牆 {self.wall} 剩餘長度", self.length_m)
        _require_finite(f"短牆 {self.wall} 最短牆長", self.min_wall_m)

    def violation_m(self) -> float:
        """離最短牆長還差多少；一定大於零。

        這是「補到最短牆長」的差，不是「補到容差界線」的差：實際只要補到
        ``min_wall_m - tolerance_m`` 就合法，所以比這個數少一個容差（#1408 定案：保留這個定義，
        說明寫清楚，不改數值）。
        """
        return _require_finite(f"短牆 {self.wall} 違反量", self.min_wall_m - self.length_m)


# 前牆可以是外框的哪一面（跟 :class:`aosr.geometry.shoebox.Wall` 的牆名同一組字）。
FRONT_WALL_NAMES: tuple[str, ...] = ("x0", "xL", "y0", "yL")


@dataclass(frozen=True)
class PlanFrame:
    """平面框跟房間座標的換算：前牆是外框 ``room`` 的 ``front_wall`` 那一面。

    聆聽者面向前牆時左手邊是平面框的 y=0。四種前牆各是一個旋轉：
    x0：(x, y)→(x, y)；xL：→(Lx−x, Ly−y)；y0：→(Lx−y, x)；yL：→(y, Ly−x)。
    """

    front_wall: str
    room: Room

    def __post_init__(self) -> None:
        if self.front_wall not in FRONT_WALL_NAMES:
            raise ValueError(f"前牆只能是外框的 {'、'.join(FRONT_WALL_NAMES)}，拿到 {self.front_wall!r}")

    def depth_width(self) -> tuple[float, float]:
        """平面框的前後長與左右寬。"""
        if self.front_wall in ("x0", "xL"):
            return self.room.Lx, self.room.Ly
        return self.room.Ly, self.room.Lx

    def to_room(self, point: Vec2) -> Vec2:
        x, y = _require_finite_point("平面座標", point)
        lx, ly = self.room.Lx, self.room.Ly
        result = {"x0": (x, y), "xL": (lx - x, ly - y), "y0": (lx - y, x), "yL": (y, ly - x)}[self.front_wall]
        return _require_finite_point("房間座標", result)

    def box_wall(self, wall: str) -> str:
        """平面上一面牆最靠近外框的哪一面直立牆（給「每面外框牆一個材料」那種輸入對到圖層用）。

        前後牆就是外框的前後；側牆與它那一側的兩個角牆算外框的那一面側牆；地板、天花照舊。
        """
        back = {"x0": "xL", "xL": "x0", "y0": "yL", "yL": "y0"}[self.front_wall]
        left = {"x0": "y0", "xL": "yL", "y0": "xL", "yL": "x0"}[self.front_wall]
        right = {"x0": "yL", "xL": "y0", "y0": "x0", "yL": "xL"}[self.front_wall]
        table = {FRONT: self.front_wall, BACK: back, LEFT: left, FRONT_LEFT: left, BACK_LEFT: left,
                 RIGHT: right, FRONT_RIGHT: right, BACK_RIGHT: right, FLOOR: "floor", CEILING: "ceiling"}
        if wall not in table:
            raise ValueError(f"不認識的平面牆名 {wall!r}")
        return table[wall]

    def to_plan(self, point: Vec2) -> Vec2:
        x, y = _require_finite_point("房間座標", point)
        lx, ly = self.room.Lx, self.room.Ly
        result = {"x0": (x, y), "xL": (lx - x, ly - y), "y0": (y, lx - x), "yL": (ly - y, x)}[self.front_wall]
        return _require_finite_point("平面座標", result)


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

        相鄰的前（後）牆本身已經縮成一點（兩端剛好碰在一起、座標完全相同）時量不出斜牆，
        照給的兩條腿算有切：那面牆反正已經不合法，兩條腿要照實算進 :meth:`shortfalls` 的差額，
        不能因為量不出來就當沒切、讓差額忽大忽小。只是「差一點點」還不算縮成一點：那時斜牆
        長度照樣量得出來，用容差把它當成有切會多報一面短牆（#1408）。
        """
        cut = self.corner(name)
        if cut.along_end_m <= limits.tolerance_m or cut.along_side_m <= limits.tolerance_m:
            return NO_CUT
        quad = self._quad()
        here = quad[name]
        end_neighbor = {FRONT_LEFT: FRONT_RIGHT, FRONT_RIGHT: FRONT_LEFT, BACK_LEFT: BACK_RIGHT, BACK_RIGHT: BACK_LEFT}
        side_neighbor = {FRONT_LEFT: BACK_LEFT, BACK_LEFT: FRONT_LEFT, FRONT_RIGHT: BACK_RIGHT, BACK_RIGHT: FRONT_RIGHT}
        end_target, side_target = quad[end_neighbor[name]], quad[side_neighbor[name]]
        end_dist = _require_finite("相鄰端牆長度", math.dist(here, end_target))
        if end_dist == 0.0:
            return cut
        # 側牆斜的時候兩條腿不垂直，斜牆長度要照真的兩個點量，不用畢氏定理。
        on_end = _toward(here, end_target, cut.along_end_m)
        on_side = _toward(here, side_target, cut.along_side_m)
        cut_length = _require_finite("角牆斜邊長度", math.dist(on_end, on_side))
        return NO_CUT if limits.too_short(cut_length) else cut

    def _quad(self) -> dict[str, Vec2]:
        """側牆推完、還沒切角的四個真轉角。"""
        d, w = self.depth_m, self.width_m
        quad = {FRONT_LEFT: (0.0, self.left.front_inset_m), BACK_LEFT: (d, self.left.back_inset_m),
                BACK_RIGHT: (d, w - self.right.back_inset_m), FRONT_RIGHT: (0.0, w - self.right.front_inset_m)}
        return {name: _require_finite_point(f"轉角 {name}", point) for name, point in quad.items()}

    def _ring_segments(self, limits: PlanLimits) -> tuple[dict[str, Vec2], dict[str, CornerCut], tuple[PlanEdge, ...]]:
        """建出逆時針牆段與其真轉角、有效切角，讓 ``shortfalls()`` 與 ``edges()`` 用同一組端點量長度。"""
        quad = self._quad()
        cuts = {name: self._effective(name, limits) for name in CORNERS}
        # 每個轉角往前一段牆、往後一段牆各量一段；端牆（前、後）量 along_end，側牆量 along_side。
        ring = (FRONT_LEFT, BACK_LEFT, BACK_RIGHT, FRONT_RIGHT)
        side_after = {FRONT_LEFT: LEFT, BACK_LEFT: BACK, BACK_RIGHT: RIGHT, FRONT_RIGHT: FRONT}
        points: list[tuple[str, Vec2]] = []  # (從這一點出發的那段牆名, 點)
        for index, name in enumerate(ring):
            here = quad[name]
            before = quad[ring[index - 1]]
            after = quad[ring[(index + 1) % 4]]
            cut = cuts[name]
            if cut == NO_CUT:
                points.append((side_after[name], here))
                continue
            incoming_leg = cut.along_end_m if side_after[ring[index - 1]] in (FRONT, BACK) else cut.along_side_m
            outgoing_leg = cut.along_end_m if side_after[name] in (FRONT, BACK) else cut.along_side_m
            points.append((name, _toward(here, before, incoming_leg)))
            points.append((side_after[name], _toward(here, after, outgoing_leg)))
        segments = tuple(PlanEdge(wall, start, points[(i + 1) % len(points)][1])
                         for i, (wall, start) in enumerate(points))
        return quad, cuts, segments

    def _shortfalls_and_segments(self, limits: PlanLimits) -> tuple[tuple[Shortfall, ...], tuple[PlanEdge, ...]]:
        quad, cuts, segments = self._ring_segments(limits)
        edge_by_wall = {edge.wall: edge for edge in segments}
        front_span = _require_finite("前牆端點跨距", quad[FRONT_RIGHT][1] - quad[FRONT_LEFT][1])
        back_span = _require_finite("後牆端點跨距", quad[BACK_RIGHT][1] - quad[BACK_LEFT][1])
        remaining = {
            LEFT: _wall_length(edge_by_wall[LEFT], quad[FRONT_LEFT], quad[BACK_LEFT]),
            BACK: (_require_finite("後牆剩餘長度", back_span - cuts[BACK_LEFT].along_end_m - cuts[BACK_RIGHT].along_end_m)
                   if back_span <= 0.0 else _wall_length(edge_by_wall[BACK], quad[BACK_LEFT], quad[BACK_RIGHT])),
            RIGHT: _wall_length(edge_by_wall[RIGHT], quad[BACK_RIGHT], quad[FRONT_RIGHT]),
            FRONT: (_require_finite("前牆剩餘長度", front_span - cuts[FRONT_RIGHT].along_end_m - cuts[FRONT_LEFT].along_end_m)
                    if front_span <= 0.0 else _wall_length(edge_by_wall[FRONT], quad[FRONT_RIGHT], quad[FRONT_LEFT])),
        }
        short = tuple(Shortfall(wall, remaining[wall], limits.min_wall_m) for wall in WALLS
                      if wall in remaining and limits.too_short(remaining[wall]))
        return short, segments

    def shortfalls(self, limits: PlanLimits) -> tuple[Shortfall, ...]:
        """前牆、後牆、兩面側牆各剩多長；短於最短牆長（扣掉容差）的列出來（照 :data:`WALLS` 的次序）。

        前牆或後牆兩端推過頭（左右對穿）時剩下的長度是負的，照樣列、違反量照算。
        """
        short, _ = self._shortfalls_and_segments(limits)
        return short

    def edges(self, limits: PlanLimits) -> tuple[PlanEdge, ...]:
        """逆時針的牆段（沒切的角不出現）；有太短的牆就丟 ``ValueError``，先問 :meth:`shortfalls`。"""
        short, segments = self._shortfalls_and_segments(limits)
        if short:
            listed = "、".join(f"{item.wall} 剩 {item.length_m:.3f} m" for item in short)
            raise ValueError(f"牆太短（最短 {limits.min_wall_m} m）：{listed}")
        zero = [edge.wall for edge in segments if edge.length_m() == 0.0]
        if zero:
            # 就算 shortfalls() 的算式被不合理的界線放過，長度為零的牆也畫不出有法線的三角形。
            raise ValueError(f"牆長度為零：{'、'.join(zero)}")
        return segments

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

    def inside_distance(self, point: Vec2, limits: PlanLimits) -> float:
        """平面框裡一點離最近那面牆（整條直線）多遠；在房內為正、在牆外為負。

        房間是凸的，所以「每面牆的直線都在同一側」就等於在房內，最小的那個帶號距離就是離牆最近的距離。
        """
        _require_finite_point("查詢點", point)
        nearest = math.inf
        for edge in self.edges(limits):
            (x0, y0), (x1, y1) = edge.start, edge.end
            length = edge.length_m()
            # 逆時針走，房內在左手邊：左法線 (−dy, dx)。
            signed = ((x1 - x0) * (point[1] - y0) - (y1 - y0) * (point[0] - x0)) / length
            nearest = min(nearest, _require_finite("點到牆的距離", signed))
        return _require_finite("最近牆距", nearest)

    def room_shell(self, height_m: float, limits: PlanLimits, *, frame: PlanFrame | None = None,
                   speakers: Sequence[Placement] = (), seats: Sequence[Placement] = ()) -> RoomShell:
        """直立牆的房間殼：地板、天花各一個凸多邊形，每面牆兩個三角形，法線一律朝房內。

        圖層名就是牆名（:data:`WALLS` 加上 ``floor``、``ceiling``），之後貼材料照圖層走。
        給 ``frame`` 時頂點換成房間座標（外框前後左右要跟這張平面一樣大）；喇叭與座位照呼叫端給的座標原樣放。
        """
        if not math.isfinite(height_m) or height_m <= 0.0:
            raise ValueError(f"房高必須是有限的正公尺數，拿到 {height_m!r}")
        if frame is not None and frame.depth_width() != (self.depth_m, self.width_m):
            raise ValueError("平面框的外框跟這張平面的前後長、左右寬不一樣")
        edges = self.edges(limits)
        corners = [edge.start if frame is None else frame.to_room(edge.start) for edge in edges]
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


def _wall_length(edge: PlanEdge, corner_start: Vec2, corner_end: Vec2) -> float:
    """沿這面牆正向量的帶號長度：沒對穿時就是 ``edge.length_m()``，對穿時取負。"""
    dx, dy = edge.end[0] - edge.start[0], edge.end[1] - edge.start[1]
    wx, wy = corner_end[0] - corner_start[0], corner_end[1] - corner_start[1]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(wx) and math.isfinite(wy)):
        raise ValueError("牆段方向向量不是有限值")
    length = edge.length_m()
    # 先把兩個向量各依最大分量縮放到 [-1, 1] 再做內積，避免極小或極大尺寸下乘積下溢／溢位（#1408）。
    d_scale = max(abs(dx), abs(dy))
    w_scale = max(abs(wx), abs(wy))
    if d_scale == 0.0 or w_scale == 0.0:
        return length
    dot = (dx / d_scale) * (wx / w_scale) + (dy / d_scale) * (wy / w_scale)
    _require_finite("牆方向內積", dot)
    return -length if dot < 0.0 else length


def _toward(origin: Vec2, target: Vec2, distance: float) -> Vec2:
    """從 ``origin`` 朝 ``target`` 走 ``distance``；兩點重合（前牆或後牆被兩邊推到沒了）時原地不動，交給太短的牆去報。"""
    _require_finite_point("起點", origin)
    _require_finite_point("終點", target)
    _require_finite("步長", distance)
    length = _require_finite("線段長度", math.dist(origin, target))
    if length == 0.0:
        return origin
    dx, dy = target[0] - origin[0], target[1] - origin[1]
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError(f"方向向量不是有限值：({dx!r}, {dy!r})")
    px, py = dx * distance, dy * distance
    underflow = (dx != 0.0 and distance != 0.0 and px == 0.0) or (dy != 0.0 and distance != 0.0 and py == 0.0)
    if math.isfinite(px) and math.isfinite(py) and not underflow:
        x, y = origin[0] + px / length, origin[1] + py / length
    else:
        ratio = _require_finite("步長比例", distance / length)
        x, y = origin[0] + dx * ratio, origin[1] + dy * ratio
    return _require_finite_point("計算出的頂點", (x, y))


def _signed_area(points: Sequence[Vec2]) -> float:
    total = 0.0
    for index, (x0, y0) in enumerate(points):
        x1, y1 = points[(index + 1) % len(points)]
        term = _require_finite("面積鞋帶項", x0 * y1 - x1 * y0)
        total = _require_finite("面積累計", total + term)
    return _require_finite("地板面積", total / 2.0)
