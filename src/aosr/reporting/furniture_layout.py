"""家具第二層擺放驗證與直達判定，接在方案輸入關之前。

呼叫端明給登記簿的 contact_rel；盒子幾何與遮擋共用既有零件，供方案與搜尋共用。

固定側反射板（#2013）展開後的兩片跟家具同一套驗法：房內、平面內、件間（真實盒對盒，含兩組側板之間）、喇叭與每席不在盒內、
直達不被擋。任一片不合法整份方案拒收，訊息點名是哪一組的哪一片並說明整對拒收。

方案給了喇叭箱體尺寸（``speaker_setup``）時，箱體（放腳架另含腳架下方的空間）跟每一片側板用真實盒對盒（分離軸）判定，
間隙不超過一份接觸界線就算撞（:func:`speaker_panel_clashes`）；單次驗證與搜尋預篩共用這一份箱體盒與門檻（#2013 第 1 輪審查 F1、F2）。
沒給箱體尺寸只驗聲學中心點不在板內。這一關不放進 :func:`furniture_boxes`：搜尋預篩把那裡的錯當成「量越界與間隙」處理。
"""
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Literal, Protocol

from aosr.geometry.furniture import (
    FurnitureBox, FurnitureKind, SolidBox, Vec3, box_gap_m, box_within_room, boxes_too_close, contact_margin_m,
    point_inside_box,
)
from aosr.geometry.plan_walls import BACK, FRONT, LEFT, RIGHT, PlanEdge
from aosr.physics.report_furniture import AbsoluteFurniture
from aosr.physics.furniture_paths import Furniture, direct_path_blockers
from aosr.physics.report_plan import effective_plan, plan_limits
from aosr.reporting.scheme import Scheme, absolute_furniture
from aosr.reporting.side_panels import SIDES, Side, wall_facing


@dataclass(frozen=True)
class FurnitureLayout:
    """通過第二層驗證的具名盒子與同一次換算的公尺接觸界線。"""

    furniture: tuple[Furniture, ...]
    margin_m: float


PANEL_PAIR_NOTE = "（側板左右成對，任一片放不下整對拒收）"


def object_name(item: AbsoluteFurniture) -> str:
    """訊息裡怎麼稱呼一件：家具照舊，側板點名是哪一片。"""
    if item.kind == FurnitureKind.SIDE_PANEL:
        return f"側板 {item.furniture_id}"
    return f"家具 {item.furniture_id}"


def _note(item: AbsoluteFurniture) -> str:
    return PANEL_PAIR_NOTE if item.kind == FurnitureKind.SIDE_PANEL else ""


def _box(item: AbsoluteFurniture, margin: float) -> FurnitureBox:
    try:
        return FurnitureBox(kind=item.kind, width_m=item.width_m, depth_m=item.depth_m,
                            height_m=item.height_m, bottom_center_m=item.bottom_center_m,
                            yaw_deg=item.yaw_deg, tilt_deg=item.tilt_deg, margin_m=margin)
    except ValueError as exc:
        raise ValueError(f"{object_name(item)}：{exc}{_note(item)}") from exc


def furniture_boxes(scheme: Scheme, *, contact_rel: float) -> FurnitureLayout:
    """底面、房內、件間間隙、喇叭與每席逐一驗，再回具名盒子與界線。"""
    items = absolute_furniture(scheme)
    if items is None:
        return FurnitureLayout((), 0.0)
    room = scheme.scene.room_m
    room_size = (room.Lx, room.Ly, room.Lz)
    margin = contact_margin_m(room_size, contact_rel=contact_rel)
    boxes = tuple(_box(item, margin) for item in items)
    named = tuple(zip(items, boxes, strict=True))
    for item, box in named:
        if not box_within_room(box, room_size, margin_m=margin):
            detail = "（穿牆、穿地或穿天花）" if item.kind == FurnitureKind.SIDE_PANEL else ""
            raise ValueError(f"{object_name(item)} 超出房間接觸界線{detail}{_note(item)}")
    # 計算用的有效平面：沒切角又帶斜牆材料的全零平面照長方形驗，跟拿掉平面的同一份方案同一個結果（H7 sol 審）。
    plan = effective_plan(scheme.scene.plan, room)
    if plan is not None:
        # 非長方形房間（#1403 第四刀 b）：八個角都要在平面裡，界線跟外框那一格同一份（照外框最長邊換算）。
        walls, frame, limits = plan.plan_walls(room), plan.frame(room), plan_limits()
        for item, box in named:
            if any(walls.inside_distance(frame.to_plan((x, y)), limits) < -margin for x, y, _ in box.corners_m):
                raise ValueError(f"{object_name(item)} 超出平面（伸進切掉的角或推進來的牆外）的接觸界線{_note(item)}")
    for (first, first_box), (second, second_box) in combinations(named, 2):
        if boxes_too_close(first_box, second_box, margin_m=margin):
            if FurnitureKind.SIDE_PANEL in (first.kind, second.kind):
                raise ValueError(f"{object_name(first)} 與 {object_name(second)} 的間隙必須超過接觸界線"
                                 f"{_note(first) or _note(second)}")
            raise ValueError(f"家具 {first.furniture_id} 與 {second.furniture_id} 的間隙必須超過接觸界線")
    points = tuple((f"喇叭 {name}", point.as_tuple()) for name, point in scheme.speakers.items()) + tuple(
        (f"座位 {point.receiver_id}", point.position_m) for point in scheme.receiver_set.points)
    for item, box in named:
        for name, position in points:
            if point_inside_box(position, box, margin_m=margin):
                raise ValueError(f"{name} 在{object_name(item)} 的內部超過接觸界線{_note(item)}")
    return FurnitureLayout(tuple(Furniture(item.furniture_id, box) for item, box in named), margin)


def direct_blockers(scheme: Scheme, layout: FurnitureLayout) -> dict[tuple[str, str], tuple[str, ...]]:
    """左右主喇叭到主位、每個周圍點逐對判定；家具代號固定排序，暢通回空 tuple。"""
    sources = {name: point.as_tuple() for name, point in scheme.speakers.items()}
    receivers = {point.receiver_id: point.position_m for point in scheme.receiver_set.points}
    return direct_path_blockers(sources, receivers, layout.furniture, margin_m=layout.margin_m)


class CabinetSize(Protocol):
    """箱體尺寸：方案的 ``speaker_setup.cabinet`` 與搜尋設定的箱體同一組欄位。"""

    @property
    def width_m(self) -> float: ...

    @property
    def depth_m(self) -> float: ...

    @property
    def height_m(self) -> float: ...

    @property
    def acoustic_center_behind_front_m(self) -> float: ...

    @property
    def acoustic_center_above_bottom_m(self) -> float | None: ...


@dataclass(frozen=True)
class SpeakerSolids:
    """一支喇叭的箱體盒，放腳架時另有腳架下方的空間（地板到箱底）；其餘擺法沒有。"""

    cabinet: SolidBox
    stand: SolidBox | None


def speaker_solids(scheme: Scheme, layout: FurnitureLayout, cabinet: CabinetSize,
                   speaker_ids: tuple[str, ...] | None = None) -> dict[str, SpeakerSolids]:
    """每支喇叭的箱體盒，跟搜尋的箱體棱柱同一個擺法（:func:`aosr.search.constraints._cabinet`）。

    前面板水平朝主位，聲學中心在前面板後方 ``acoustic_center_behind_front_m``、左右置中、離箱底
    ``acoustic_center_above_bottom_m``（沒寫照箱高一半）；放桌面時箱底就是桌面頂（跟搜尋同一條，不從喇叭高度回推）。
    喇叭跟主位水平重合定不出朝向，丟 ``ValueError``。
    """
    setup = scheme.speaker_setup
    mount = setup.mount if setup is not None else None
    top = next((item.box.maximum_m[2] for item in layout.furniture if item.box.kind in (
        FurnitureKind.DESK, FurnitureKind.COFFEE_TABLE)), None) if mount == "desk" else None
    px, py, _ = scheme.receiver_set.primary.position_m
    above = cabinet.acoustic_center_above_bottom_m
    above = cabinet.height_m / 2.0 if above is None else above
    along = cabinet.acoustic_center_behind_front_m - cabinet.depth_m / 2.0
    out: dict[str, SpeakerSolids] = {}
    for speaker_id, point in scheme.speakers.items():
        if speaker_ids is not None and speaker_id not in speaker_ids:
            continue
        norm = math.hypot(px - point.x, py - point.y)
        if norm == 0.0:
            raise ValueError(f"喇叭 {speaker_id} 跟主位水平重合，定不出箱體朝向，無法核箱體跟側板的淨空")
        fx, fy = (px - point.x) / norm, (py - point.y) / norm
        axes: tuple[Vec3, Vec3, Vec3] = ((-fy, fx, 0.0), (fx, fy, 0.0), (0.0, 0.0, 1.0))
        x, y = point.x + along * fx, point.y + along * fy
        bottom = point.z - above if top is None else top
        body = SolidBox((x, y, bottom + cabinet.height_m / 2.0), axes, cabinet.width_m, cabinet.depth_m,
                        cabinet.height_m)
        stand = (SolidBox((x, y, bottom / 2.0), axes, cabinet.width_m, cabinet.depth_m, bottom)
                 if mount == "stand" and bottom > 0.0 else None)
        out[speaker_id] = SpeakerSolids(body, stand)
    return out


@dataclass(frozen=True)
class PanelClash:
    """一支喇叭的箱體（``cabinet``）或腳架下方的空間（``stand``）跟一片側板太近；``gap_m`` 是分離軸間隙（負值是重疊）。"""

    speaker_id: str
    panel_id: str
    part: Literal["cabinet", "stand"]
    gap_m: float


def speaker_panel_clashes(scheme: Scheme, layout: FurnitureLayout, cabinet: CabinetSize,
                          speaker_ids: tuple[str, ...] | None = None) -> tuple[PanelClash, ...]:
    """箱體與腳架下方的空間跟每片側板的真實盒對盒：間隙不超過一份接觸界線（貼面也算）就算撞，跟件間淨空同一個門檻。

    沒有側板回空 tuple（不含側板的方案一律不走這裡）。單次驗證與搜尋預篩都用這一份，界線上不會一邊放行一邊拒收。
    """
    if scheme.side_panels is None:
        return ()
    panels = tuple(item for item in layout.furniture if item.box.kind == FurnitureKind.SIDE_PANEL)
    out: list[PanelClash] = []
    for speaker_id, solids in speaker_solids(scheme, layout, cabinet, speaker_ids).items():
        for item in panels:
            parts: tuple[tuple[Literal["cabinet", "stand"], SolidBox | None], ...] = (
                ("cabinet", solids.cabinet), ("stand", solids.stand))
            for part, body in parts:
                if body is not None and (gap := box_gap_m(body, item.box)) <= layout.margin_m:
                    out.append(PanelClash(speaker_id, item.furniture_id, part, gap))
    return tuple(out)


@dataclass(frozen=True)
class PanelClearance:
    """一片側板離它那一側側牆的淨距（公尺）。

    ``clearance_m`` 一律是離自己那一側側牆：長方形房間從最靠牆的角量到側牆；非長方形房間量到平面上那一側側牆的牆段
    （板子水平投影到牆段最近的那一處，含牆段端點，#2013 第 1 輪審查 F3）。``nearest_wall_m`` 只在非長方形房間給，
    是離最近那面牆（含切角斜牆與前後牆）的淨距；比側牆淨距近超過一份接觸界線時 ``nearest_wall`` 標 ``nearest_plan_wall``。
    """

    furniture_id: str
    side: Side
    clearance_m: float
    nearest_wall: Literal["side_wall", "nearest_plan_wall"]
    nearest_wall_m: float | None


def _point_segment_m(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    """點到線段的距離；兩端重合（不轉的板子上下兩角投影到同一點）就是點到點。"""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    t = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length2))
    return math.hypot(point[0] - start[0] - t * dx, point[1] - start[1] - t * dy)


def _hull_segment_m(points: list[tuple[float, float]], start: tuple[float, float], end: tuple[float, float]) -> float:
    """板子水平投影（八角的凸包）到一段牆的距離：兩邊不相交時，最近處落在某個角到牆段、或牆段端點到某條邊上。

    角兩兩連線含凸包每一條邊，內部對角線不會比邊更近，所以逐對量就是凸包到牆段的距離。
    """
    return min(min(_point_segment_m(first, start, end), _point_segment_m(second, start, end),
                   _point_segment_m(start, first, second), _point_segment_m(end, first, second))
               for first, second in combinations(points, 2))


def _own_side_wall(edges: tuple[PlanEdge, ...], outward: tuple[float, float]) -> PlanEdge:
    """四面主牆裡內法線跟朝外方向最相反的那一面（逆時針走、房內在左手邊：內法線是 (−dy, dx)／長度）。"""
    best: PlanEdge | None = None
    score = math.inf
    for edge in edges:
        if edge.wall not in (LEFT, RIGHT, FRONT, BACK):
            continue
        dx, dy = edge.end[0] - edge.start[0], edge.end[1] - edge.start[1]
        facing = (dx * outward[1] - dy * outward[0]) / edge.length_m()
        if facing < score:
            best, score = edge, facing
    if best is None:
        raise ValueError("平面沒有前後牆與側牆")
    return best


def side_panel_wall_clearances(scheme: Scheme, layout: FurnitureLayout) -> tuple[PanelClearance, ...]:
    """每組側板左右兩片各自離側牆多遠；聆聽軸偏離房間中線時兩片會不同，照實回報、不取平均。"""
    if scheme.side_panels is None:
        return ()
    boxes = {item.furniture_id: item.box for item in layout.furniture}
    room = scheme.scene.room_m
    plan = effective_plan(scheme.scene.plan, room)
    out = []
    for pair in scheme.side_panels:
        fx, fy = wall_facing(pair.front_wall)
        left = (-fy, fx)
        lateral = 0 if left[0] != 0.0 else 1
        for side, panel_id in zip(SIDES, pair.panel_ids, strict=True):
            corners = boxes[panel_id].corners_m
            sign = 1.0 if side == "left" else -1.0
            if plan is not None:
                walls, frame, limits = plan.plan_walls(room), plan.frame(room), plan_limits()
                nearest = min(walls.inside_distance(frame.to_plan((x, y)), limits) for x, y, _ in corners)
                # 板子朝外（往自己那一側）的方向換到平面框，挑內法線跟它最相反的那面主牆（左右側牆，前牆轉過時也照方向挑）。
                ox, oy = frame.to_plan((left[0] * sign, left[1] * sign))
                zx, zy = frame.to_plan((0.0, 0.0))
                outward = (ox - zx, oy - zy)
                wall = _own_side_wall(walls.edges(limits), outward)
                points = [frame.to_plan((x, y)) for x, y, _ in corners]
                distance = _hull_segment_m(points, wall.start, wall.end)
                label: Literal["side_wall", "nearest_plan_wall"] = (
                    "nearest_plan_wall" if nearest < distance - layout.margin_m else "side_wall")
                out.append(PanelClearance(panel_id, side, distance, label, nearest))
                continue
            outward_axis = left[lateral] * sign
            far = (room.Lx, room.Ly)[lateral] if outward_axis > 0.0 else 0.0
            distance = min(outward_axis * (far - corner[lateral]) for corner in corners)
            out.append(PanelClearance(panel_id, side, distance, "side_wall", None))
    return tuple(out)
