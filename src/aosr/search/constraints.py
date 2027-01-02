"""求解前的工程硬限制；只回原因代碼與以公尺量的實際穿透／缺口。"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.config.room_plan import room_input_bounds
from aosr.geometry.furniture import contact_margin_m
from aosr.geometry.plan_walls import PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.shoebox import Point, Room, distance
from aosr.geometry.report_plan import PlanCorner, PlanSide, RoomPlan, plan_limits
from aosr.scoring.scheme import Scheme
from aosr.reporting.validation import SHELL_CLEARANCE_M, shell_clearance_m
from aosr.search.layout import Placement, floor_area_m2
from aosr.search.layout_settings import Box, Cabinet, LayoutSettings
from aosr.search.sampler import Illegal


class Reason(StrEnum):
    """設計紙第二節第 1、5 條的求解前不合法原因。"""

    CABINET_OUTSIDE_ROOM = "cabinet_outside_room"
    WALL_GAP = "wall_gap"
    CABINETS_OVERLAP = "cabinets_overlap"
    CABINET_IN_KEEP_OUT = "cabinet_in_keep_out"
    SEAT_IN_KEEP_OUT = "seat_in_keep_out"
    SEAT_OUTSIDE_ROOM = "seat_outside_room"
    RECEIVER_IN_CABINET = "receiver_in_cabinet"
    RECEIVER_AHEAD_OF_SPEAKERS = "receiver_ahead_of_speakers"
    OUTSIDE_SPEAKER_AREA = "outside_speaker_area"
    LISTENING_DISTANCE_OUT_OF_RANGE = "listening_distance_out_of_range"
    BASE_ANGLE_OUT_OF_RANGE = "base_angle_out_of_range"
    DIRECT_PATH_BLOCKED = "direct_path_blocked"
    FURNITURE_PLACEMENT_INVALID = "furniture_placement_invalid"
    CABINET_IN_FURNITURE = "cabinet_in_furniture"
    CABINET_OFF_TABLE = "cabinet_off_table"
    STAND_SPACE_OCCUPIED = "stand_space_occupied"
    FURNITURE_IN_KEEP_OUT = "furniture_in_keep_out"
    FLOOR_AREA_BELOW_MINIMUM = "floor_area_below_minimum"
    PLAN_WALL_TOO_SHORT = "plan_wall_too_short"
    # 房型輸入每段牆不得超過 room_input_bounds 的長度上限（#1848）；側牆斜推、切角後的牆段可能超過（#1933）。
    PLAN_WALL_TOO_LONG = "plan_wall_too_long"
    # 第一階段用這間房自己的牆（老闆 12-04）：房間變小、門窗照原大小放不進牆面；量的是差多少公尺。
    OPENINGS_DO_NOT_FIT = "openings_do_not_fit"
    # 主位離正後方那面牆至少（Florian 2026-11-30 選 A，#1414）；量差幾公尺，固定房間也用。
    SEAT_TOO_CLOSE_TO_REAR_WALL = "seat_too_close_to_rear_wall"


# 只在房間進搜尋時才會出現的原因；固定房間的第一版帳本不收。
ROOM_REASONS: frozenset[Reason] = frozenset({Reason.FLOOR_AREA_BELOW_MINIMUM, Reason.PLAN_WALL_TOO_SHORT,
                                             Reason.PLAN_WALL_TOO_LONG, Reason.OPENINGS_DO_NOT_FIT})


@dataclass(frozen=True)
class Violation:
    """某一種硬限制的最大違反量；不准用零、非數字或假分數冒充。"""

    reason: Reason
    amount_m: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.amount_m) or self.amount_m <= 0.0:
            raise ValueError("violation amount must be finite and positive")


@dataclass(frozen=True)
class _Prism:
    """水平凸多邊形加高度閉區間；箱體只轉水平角、不俯仰。"""

    polygon: tuple[tuple[float, float], ...]
    low_z: float
    high_z: float

    def corners(self) -> tuple[Point, ...]:
        return tuple(Point(x, y, z) for x, y in self.polygon for z in (self.low_z, self.high_z))


def _cabinet(center: Point, primary: Point, cabinet: Cabinet) -> _Prism:
    dx, dy = primary.x - center.x, primary.y - center.y
    norm = math.hypot(dx, dy)
    if norm == 0.0:
        raise ValueError("speaker and primary must define a horizontal facing")
    fx, fy = dx / norm, dy / norm
    sx, sy = -fy, fx
    half_width = cabinet.width_m / 2.0
    front = cabinet.acoustic_center_behind_front_m
    back = front - cabinet.depth_m
    polygon = tuple((center.x + f * fx + w * sx, center.y + f * fy + w * sy)
                    for f, w in ((back, -half_width), (front, -half_width),
                                 (front, half_width), (back, half_width)))
    above_bottom = cabinet.acoustic_center_above_bottom_m
    if above_bottom is None:
        above_bottom = cabinet.height_m / 2.0
    low_z = center.z - above_bottom
    return _Prism(polygon, low_z, low_z + cabinet.height_m)


def _box_prism(box: Box) -> _Prism:
    return _Prism(((box.x.low, box.y.low), (box.x.high, box.y.low),
                   (box.x.high, box.y.high), (box.x.low, box.y.high)), box.z.low, box.z.high)


def _axes(polygon: tuple[tuple[float, float], ...]) -> Iterable[tuple[float, float]]:
    """每条邊的單位法向量，投影後的重疊量才是公尺。"""
    for start, end in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        dx, dy = end[0] - start[0], end[1] - start[1]
        norm = math.hypot(dx, dy)
        yield -dy / norm, dx / norm


def _penetration(first: _Prism, second: _Prism) -> float:
    """高度有開區間重疊時，取全部分離軸的最小水平退出距離。

    投影 [a,b] 與 [c,d] 的退出距離是 min(b-c,d-a)，不是交集長度；
    這也涵蓋一個多邊形完全包住另一個的情形。接觸邊界算合法。
    高度只做重疊門檻；箱體移出的量按施工單在水平分離軸上量。
    """
    if min(first.high_z, second.high_z) <= max(first.low_z, second.low_z):
        return 0.0
    amounts = []
    for ax, ay in (*_axes(first.polygon), *_axes(second.polygon)):
        a = tuple(x * ax + y * ay for x, y in first.polygon)
        b = tuple(x * ax + y * ay for x, y in second.polygon)
        overlap = min(max(a) - min(b), max(b) - min(a))
        if overlap <= 0.0:
            return 0.0
        amounts.append(overlap)
    return min(amounts)


@dataclass(frozen=True)
class _Shape:
    """候選房間的形狀：外框，加上（非長方形時）平面與換座標的框；牆太短的平面不進來。"""

    room: Room
    plan: tuple[PlanWalls, PlanFrame, PlanLimits] | None = None

    def outside(self, point: Point, gap: float = 0.0, *, walls_only: bool = False) -> float:
        """最大的缺口；gap=0 就是角／點越界量。walls_only 只量四面牆（不量地板、天花板）。

        有平面時水平那一份換成到平面每面牆直線的帶號距離（房間是凸的，最小那個就是離牆最近）。
        """
        if self.plan is None:
            return _outside(point, self.room, gap, axes=WALL_AXES if walls_only else (0, 1, 2))
        walls, frame, limits = self.plan
        horizontal = gap - walls.inside_distance(frame.to_plan((point.x, point.y)), limits)
        if walls_only:
            return max(0.0, horizontal)
        return max(0.0, horizontal, *(max(-point.z, point.z - self.room.Lz),))


def _shape(room: Room, plan: RoomPlan | None) -> _Shape:
    if plan is None:
        return _Shape(room)
    return _Shape(room, (plan.plan_walls(room), plan.frame(room), plan_limits()))


def _outside(point: Point, room: Room, gap: float = 0.0, *, axes: tuple[int, ...] = (0, 1, 2)) -> float:
    """指定軸上最大的缺口；gap=0 就是角／點越界量。"""
    values = point.as_tuple()
    return max(0.0, *(max(gap - values[axis], values[axis] - (room.length(axis) - gap)) for axis in axes))


# 喇叭必要間隙只對四面牆（x、y 兩軸）：地板與天花板不算——落地喇叭箱底本來就貼地板，箱高與喇叭高
# 都是專案固定輸入，把地板算進去會讓每個候選都不合法（主對話判斷，2026-10-02 審查抓到）。
WALL_AXES = (0, 1)


def _seat_penetration(point: Point, box: Box) -> float:
    """座位在禁區裡（三軸都在裡面）時，水平方向退出去的最短距離；耳高不搜，不算往上下退。"""
    if not box.z.low < point.z < box.z.high:
        return 0.0
    distances = tuple(min(value - span.low, span.high - value)
                      for value, span in ((point.x, box.x), (point.y, box.y)))
    return max(0.0, min(distances))


def _receiver_cabinet_penetration(point: Point, cabinet: _Prism, margin: float) -> float:
    """點到原棱柱六面的最短退出距離；任一面在接觸帶內就不算箱內。

    箱體為水平矩形，單位分離軸上的投影距離就是到側面的垂直距離；
    高度也參與最短退出量，不沿用禁區只量水平的尺。
    """
    distances = [point.z - cabinet.low_z, cabinet.high_z - point.z]
    for ax, ay in _axes(cabinet.polygon):
        projection = point.x * ax + point.y * ay
        vertices = tuple(x * ax + y * ay for x, y in cabinet.polygon)
        distances.append(min(projection - min(vertices), max(vertices) - projection))
    depth = min(distances)
    return depth if depth > margin else 0.0


def _receiver_ahead_amount(point: Point, placement: Placement, margin: float) -> float:
    """place 的面向指向前牆；沿該軸量到兩聲學中心連線的有號距離，再加接觸界線。

    正值在前牆側，連線上回界線本身；後方接觸帶內也擋，違反量不填零。
    """
    midpoint_x = (placement.left.x + placement.right.x) / 2.0
    midpoint_y = (placement.left.y + placement.right.y) / 2.0
    return ((point.x - midpoint_x) * placement.facing[0]
            + (point.y - midpoint_y) * placement.facing[1] + margin)


def _distance_to_box(point: Point, box: Box) -> float:
    components = tuple(max(span.low - value, value - span.high, 0.0)
                       for value, span in zip(point.as_tuple(), (box.x, box.y, box.z), strict=True))
    return math.sqrt(sum(value * value for value in components))


def _record(amounts: dict[Reason, float], reason: Reason, amount: float) -> None:
    if amount > 0.0:
        amounts[reason] = max(amounts.get(reason, 0.0), amount)


def _check_cabinet(
    shape: _Shape, settings: LayoutSettings, cabinet: _Prism, amounts: dict[Reason, float],
) -> None:
    corners = cabinet.corners()
    _record(amounts, Reason.CABINET_OUTSIDE_ROOM, max(shape.outside(point) for point in corners))
    # 零表示專案未宣告額外間隙；出牆仍由上面的箱體越界記錄，不重複歸到零間隙。
    if settings.wall_gap_m > 0.0:
        _record(amounts, Reason.WALL_GAP,
                max(shape.outside(point, settings.wall_gap_m, walls_only=True) for point in corners))
    for box in settings.keep_out:
        _record(amounts, Reason.CABINET_IN_KEEP_OUT, _penetration(cabinet, _box_prism(box)))


def _base_angle_amount(settings: LayoutSettings, placement: Placement) -> float:
    """主位指向聲學中心的兩個水平向量，以叉積、內積求 0～180° 夾角。

    違反量＝平均水平距離 × 夾角差弧度，是該距離上的弧長；換成公尺才能與
    其他原因的最大違反量一起由 to_illegal 相加交回取樣器，不把度數混入距離。
    水平距離為零或主位與兩喇叭共線的退化幾何，夾角這一項不判不合法（第二節第 8 條）。
    """
    limits = settings.base_angle_deg
    if limits is None:
        return 0.0
    main = placement.primary
    lx, ly = placement.left.x - main.x, placement.left.y - main.y
    rx, ry = placement.right.x - main.x, placement.right.y - main.y
    left_radius, right_radius = math.hypot(lx, ly), math.hypot(rx, ry)
    cross = lx * ry - ly * rx
    if left_radius == 0.0 or right_radius == 0.0 or cross == 0.0:
        return 0.0
    angle = math.degrees(math.atan2(abs(cross), lx * rx + ly * ry))
    difference = max(limits.low - angle, angle - limits.high, 0.0)
    return (left_radius + right_radius) / 2.0 * math.radians(difference)


def _floor_area_amount(room: Room, plan: RoomPlan | None, settings: LayoutSettings) -> float:
    """面積不足時，只拉長一個可調地板邊所需的最短延長量；兩邊固定時兩邊都算。

    用「缺的面積÷另一邊」算：乘積只要小於下限，缺的面積就是正數；邊長在實際房間尺度（不是次正規浮點）時，延長量不會被捨入成 0 而漏判。
    有平面時缺的面積照平面圍出來的面積算，除的仍是外框的邊（只當違反量的尺度，不是精確的延長量）。
    """
    limits = settings.room_range
    if limits is None or limits.min_floor_area_m2 is None:
        return 0.0
    missing = limits.min_floor_area_m2 - floor_area_m2(room, plan)
    if missing <= 0.0:
        return 0.0
    fixed_floor = limits.Lx is None and limits.Ly is None
    amounts = []
    if limits.Lx is not None or fixed_floor:
        amounts.append(missing / room.Ly)
    if limits.Ly is not None or fixed_floor:
        amounts.append(missing / room.Lx)
    return min(amounts)


def _searched_rectangle(settings: LayoutSettings) -> RoomPlan | None:
    """搜房型時六格全零換回長方形（沒有平面）；最短牆照樣要量，同一個輪廓不准因寫法不同判法不同。"""
    limits = settings.room_range
    if limits is None or limits.plan is None:
        return None
    side = PlanSide(front_inset_m=0.0, back_inset_m=0.0)
    corner = PlanCorner(along_end_m=0.0, along_side_m=0.0)
    return RoomPlan(front_wall=settings.front_wall, left=side, right=side, front_left=corner,
                    front_right=corner, back_left=corner, back_right=corner)


def seat_rear_distance_m(project: Scheme, front_wall: Literal["x0", "xL", "y0", "yL"], seat: Point) -> float:
    """座位沿正後方走到第一面牆的水平距離（公尺）；已經在那面牆外面就是負的。

    在平面框裡量：前牆是 x=0、正後方是 +x。長方形的後牆是外框深度；有平面時取橫向位置那條線上最遠的牆
    （房間是凸的，線上最遠的那一面就是後面那面），切角、斜側牆擋在前面就量到它。
    """
    room, plan = project.scene.room_m, project.scene.plan
    frame = PlanFrame(front_wall, room)
    along, across = frame.to_plan((seat.x, seat.y))
    if plan is None:
        return frame.depth_width()[0] - along
    edges = plan.plan_walls(room).edges(plan_limits())
    sides = tuple(edge.start[1] for edge in edges)
    across = min(max(across, min(sides)), max(sides))  # 座位橫向已經出房間：照最靠近的那一邊量，越界另外記。
    crossings = []
    for edge in edges:
        (x0, y0), (x1, y1) = edge.start, edge.end
        if not min(y0, y1) <= across <= max(y0, y1):
            continue
        crossings.append(max(x0, x1) if y0 == y1 else x0 + (across - y0) / (y1 - y0) * (x1 - x0))
    return max(crossings) - along


def check(project: Scheme, settings: LayoutSettings, placement: Placement, *,
          shell_clearance: bool = True) -> tuple[Violation, ...]:
    """空 tuple＝合法；每種原因只回最大違反量，不建方案、不求解、不評分。

    ``shell_clearance``：非長方形房間的喇叭與座位要離每一面超過反射那一路要的間隙（第二階段起走房間殼那一路）；
    第一階段只算有限元素、不走房間殼，傳 False（跟建目錄那一道同一個分界，#1449 回頭審）。
    """
    amounts: dict[Reason, float] = {}
    _record(amounts, Reason.BASE_ANGLE_OUT_OF_RANGE, _base_angle_amount(settings, placement))
    room, plan = project.scene.room_m, project.scene.plan
    walls_plan = plan if plan is not None else _searched_rectangle(settings)
    if walls_plan is not None:
        walls = walls_plan.plan_walls(room)
        short = walls.shortfalls(plan_limits())
        if short:
            # 牆太短的平面圍不出房間：只記這一條（加上與房型無關的夾角），其餘幾何量不出來。
            _record(amounts, Reason.PLAN_WALL_TOO_SHORT, max(item.violation_m() for item in short))
            return tuple(Violation(reason, amounts[reason]) for reason in sorted(amounts))
        # 牆段超過房型輸入上限的平面建不成方案（report_plan.plan_input_text 同一條）：照樣只記這一條，不往下建。
        over = max(edge.length_m() for edge in walls.edges(plan_limits())) - room_input_bounds().max_length_m
        if over > 0.0:
            _record(amounts, Reason.PLAN_WALL_TOO_LONG, over)
            return tuple(Violation(reason, amounts[reason]) for reason in sorted(amounts))
    shape = _shape(room, plan)
    _record(amounts, Reason.FLOOR_AREA_BELOW_MINIMUM, _floor_area_amount(room, plan, settings))
    margin = contact_margin_m((room.Lx, room.Ly, room.Lz),
                              contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    speakers = (placement.left, placement.right)
    cabinets = tuple(_cabinet(center, placement.primary, settings.cabinet) for center in speakers)
    for cabinet in cabinets:
        _check_cabinet(shape, settings, cabinet, amounts)
    _record(amounts, Reason.CABINETS_OVERLAP, _penetration(cabinets[0], cabinets[1]))
    for _, seat in placement.receivers:
        _record(amounts, Reason.SEAT_OUTSIDE_ROOM, shape.outside(seat))
        if plan is not None and shell_clearance:
            _record(amounts, Reason.SEAT_OUTSIDE_ROOM, _shell_contact(plan, room, seat))
        for cabinet in cabinets:
            _record(amounts, Reason.RECEIVER_IN_CABINET, _receiver_cabinet_penetration(seat, cabinet, margin))
        _record(amounts, Reason.RECEIVER_AHEAD_OF_SPEAKERS, _receiver_ahead_amount(seat, placement, margin))
        for box in settings.keep_out:
            _record(amounts, Reason.SEAT_IN_KEEP_OUT, _seat_penetration(seat, box))
    if settings.seat_rear_wall_min_m is not None:
        # 只管主位（#1414）；接觸界線只吸收浮點尾差，剛好等於下限算合法。
        short_m = settings.seat_rear_wall_min_m - seat_rear_distance_m(project, settings.front_wall, placement.primary)
        _record(amounts, Reason.SEAT_TOO_CLOSE_TO_REAR_WALL, short_m if short_m > margin else 0.0)
    for center in speakers:
        if plan is not None and shell_clearance:
            # 箱體在牆裡不保證聲學中心離天花夠遠（中心在箱頂、箱頂貼天花）；求解入口照聲學中心擋，這裡同一條。
            _record(amounts, Reason.CABINET_OUTSIDE_ROOM, _shell_contact(plan, room, center))
        if settings.speaker_areas is not None:
            _record(amounts, Reason.OUTSIDE_SPEAKER_AREA,
                    min(_distance_to_box(center, box) for box in settings.speaker_areas))
        limits = settings.listening_range_m
        if limits is not None:
            value = distance(center, placement.primary)
            _record(amounts, Reason.LISTENING_DISTANCE_OUT_OF_RANGE,
                    max(limits.low - value, value - limits.high, 0.0))
    return tuple(Violation(reason, amounts[reason]) for reason in sorted(amounts))


def _shell_contact(plan: RoomPlan, room: Room, point: Point) -> float:
    """非長方形房間的點在房間裡、但離某一面不超過反射那一路要的間隙（判定跟求解入口同一支，#1449 回頭審）：
    回到安全間隙（兩倍 ``SHELL_CLEARANCE_M``）還差多少公尺，貼面時也是正數；離得夠遠，或已經在房間外
    （那一份由越界量記，量照實）都回零。"""
    clearance = shell_clearance_m(plan, room, point.as_tuple())
    return 2.0 * SHELL_CLEARANCE_M - clearance if 0.0 <= clearance <= SHELL_CLEARANCE_M else 0.0


def to_illegal(violations: Iterable[Violation]) -> Illegal:
    """各原因按字母排並以 + 連接，最大違反量逐項相加，交回取樣器。"""
    items = tuple(violations)
    if not items:
        raise ValueError("legal placements cannot be reported as illegal")
    return Illegal("+".join(sorted(item.reason.value for item in items)), sum(item.amount_m for item in items))
