"""家具第二層擺放驗證與直達判定，接在方案輸入關之前。

呼叫端明給登記簿的 contact_rel；盒子幾何與遮擋共用既有零件，供方案與搜尋共用。

固定側反射板（#2013）展開後的兩片跟家具同一套驗法：房內、平面內、件間（真實盒對盒，含兩組側板之間）、喇叭與每席不在盒內、
直達不被擋。任一片不合法整份方案拒收，訊息點名是哪一組的哪一片並說明整對拒收。
"""
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from aosr.geometry.furniture import (
    FurnitureBox, FurnitureKind, box_within_room, boxes_too_close, contact_margin_m, point_inside_box,
)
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


@dataclass(frozen=True)
class PanelClearance:
    """一片側板離它那一側側牆的淨距（公尺，最靠牆的角量起）；非長方形房間量離最近牆面（含切角斜牆）。"""

    furniture_id: str
    side: Side
    clearance_m: float
    nearest_wall: Literal["side_wall", "nearest_plan_wall"]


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
            if plan is not None:
                walls, frame, limits = plan.plan_walls(room), plan.frame(room), plan_limits()
                distance = min(walls.inside_distance(frame.to_plan((x, y)), limits) for x, y, _ in corners)
                out.append(PanelClearance(panel_id, side, distance, "nearest_plan_wall"))
                continue
            outward = left[lateral] * (1.0 if side == "left" else -1.0)
            wall = (room.Lx, room.Ly)[lateral] if outward > 0.0 else 0.0
            distance = min(outward * (wall - corner[lateral]) for corner in corners)
            out.append(PanelClearance(panel_id, side, distance, "side_wall"))
    return tuple(out)
