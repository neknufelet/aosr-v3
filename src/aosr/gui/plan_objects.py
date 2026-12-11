"""圖面的絕對盒子與箱體；沿用方案換算與搜尋的水平朝向。"""
from __future__ import annotations

from typing import cast

from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.geometry.furniture import FurnitureBox, contact_margin_m
from aosr.geometry.shoebox import Point
from aosr.gui.labels import speaker_label
from aosr.physics.furniture_paths import Furniture
from aosr.physics.report_furniture import AbsoluteFurniture, calculation_furniture
from aosr.reporting.display import furniture_name
from aosr.reporting.furniture_layout import FurnitureLayout, _box, direct_blockers
from aosr.reporting.scheme import ListenerPlacement, Scheme, absolute_furniture, project_facing
from aosr.search.constraints import _cabinet
from aosr.search.labels import SPEAKER_SETUP
from aosr.search.layout_settings import Cabinet


def _side(polygon: tuple[tuple[float, float], ...], bottom: float, top: float
          ) -> tuple[tuple[float, float], ...]:
    low, high = min(x for x, _ in polygon), max(x for x, _ in polygon)
    return (low, bottom), (high, bottom), (high, top), (low, top)


def _hull(points: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """凸包（逆時針）；斜天雲的平面與側面投影用。"""
    ordered = sorted(set(points))

    def turn(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    upper: list[tuple[float, float]] = []
    for point in ordered:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    for point in reversed(ordered):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return tuple(lower[:-1] + upper[:-1])


def _tilted_corners(item: AbsoluteFurniture) -> tuple[tuple[float, float, float], ...]:
    """斜天雲八個角；只借盒子的轉軸規則，不驗擺放（擺放錯也要畫得出來）。"""
    lift = 2.0 * (item.width_m + item.depth_m + item.height_m)
    x, y, z = item.bottom_center_m
    box = FurnitureBox(kind=item.kind, width_m=item.width_m, depth_m=item.depth_m, height_m=item.height_m,
                       bottom_center_m=(0.0, 0.0, lift), yaw_deg=item.yaw_deg, tilt_deg=item.tilt_deg, margin_m=0.0)
    return tuple((cx + x, cy + y, cz - lift + z) for cx, cy, cz in box.corners_m)


def _footprint(item: AbsoluteFurniture) -> tuple[tuple[float, float], ...]:
    if item.tilt_deg != 0.0:
        return _hull([(cx, cy) for cx, cy, _ in _tilted_corners(item)])
    x, y, _ = item.bottom_center_m
    # 只借貼地原點盒子的尺寸規則，避免擺放驗證擋掉懸空或出界家具的圖。
    width, depth, _ = FurnitureBox(
        kind="sofa", width_m=item.width_m, depth_m=item.depth_m, height_m=item.height_m,
        bottom_center_m=(0.0, 0.0, 0.0), yaw_deg=item.yaw_deg, margin_m=0.0).extents_m
    return ((x - width / 2, y - depth / 2), (x + width / 2, y - depth / 2),
            (x + width / 2, y + depth / 2), (x - width / 2, y + depth / 2))


def _tilt_text(item: AbsoluteFurniture, scheme: Scheme) -> str:
    """斜天雲照聆聽方向講哪一端低；面向定不出或天雲橫著放時講盒子自己的傾角（帶正負）。"""
    from aosr.search.layout import _depth_along_facing

    try:
        along = _depth_along_facing(item.yaw_deg, project_facing(scheme))
    except ValueError:
        along = 0.0
    if along == 0.0:
        return f"、傾角 {item.tilt_deg:g} 度"
    down = -item.tilt_deg * along
    return f"、靠喇叭那端往{'下' if down > 0.0 else '上'} {abs(item.tilt_deg):g} 度"


def _furniture(item: AbsoluteFurniture, scheme: Scheme) -> dict[str, object]:
    x, y, bottom = item.bottom_center_m
    polygon = _footprint(item)
    top = bottom + item.height_m
    side = _side(polygon, bottom, top)
    tilt_text = ""
    if item.tilt_deg != 0.0:
        corners = _tilted_corners(item)
        bottom, top = min(c[2] for c in corners), max(c[2] for c in corners)
        side = _hull([(cx, cz) for cx, _, cz in corners])
        tilt_text = _tilt_text(item, scheme)
    original = next(spec for spec in scheme.furniture or () if spec.furniture_id == item.furniture_id)
    placement = original.placement
    # 只寫房間座標（老闆 12-02：不再露「主位前方、左方」那一套）；跟著主位的那幾件只說它會跟著人走。
    relation = "跟著主位" if isinstance(placement, ListenerPlacement) else "固定在房間座標"
    detail = (f"{furniture_name(item.kind, item.furniture_id)}：{relation}；"
              f"底面中心 x {x:.2f}、y {y:.2f}、z {item.bottom_center_m[2]:.2f} 公尺、房間角度 {item.yaw_deg:g} 度{tilt_text}；"
              f"寬 {item.width_m:.2f} × 深 {item.depth_m:.2f} × 高 {item.height_m:.2f} 公尺；"
              + (f"最低 {bottom:.2f}、最高 {top:.2f} 公尺" if tilt_text else f"底面 {bottom:.2f}、頂面 {top:.2f} 公尺"))
    return {"id": item.furniture_id, "key": f"furniture:{item.furniture_id}", "kind": item.kind,
            "polygon": polygon, "side_polygon": side,
            "bottom_m": bottom, "top_m": top, "detail_text": detail, "blocked": False,
            # 圖上拖：位移照畫出這一份時存的那組數換回去（furniture_edit.js），不拿頁面上已經又改過的數字配舊圖。
            "placement": placement.model_dump(mode="json")}


def _blocked_paths(scheme: Scheme, items: tuple[AbsoluteFurniture, ...]) -> list[dict[str, object]]:
    room = scheme.scene.room_m
    margin = contact_margin_m((room.Lx, room.Ly, room.Lz),
                             contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    try:
        # 不驗房內、家具間隙；擺放錯仍有可畫的盒子。端點在實體內等無法判定的情形交回問題清單。
        layout = FurnitureLayout(tuple(Furniture(item.furniture_id, _box(item, margin)) for item in items), margin)
        blockers = direct_blockers(scheme, layout)
    except ValueError:
        return []
    receivers = {item.receiver_id: item.position_m for item in scheme.receiver_set.points}
    return [{"speaker_id": speaker, "receiver_id": receiver, "furniture_ids": ids,
             "start_m": scheme.speakers[speaker].as_tuple(), "end_m": receivers[receiver]}
            for (speaker, receiver), ids in blockers.items() if ids]


def _cabinets(scheme: Scheme, items: tuple[AbsoluteFurniture, ...], notes: list[str]) -> list[dict[str, object]]:
    setup = scheme.speaker_setup
    if setup is None:
        return []
    cabinet = Cabinet.model_validate(setup.cabinet.model_dump())
    tables = [item for item in items if item.kind in {"desk", "coffee_table"}]
    if setup.mount == "desk" and len(tables) != 1:
        raise ValueError("放桌面時定不出承托桌桌面頂")
    primary = Point(*scheme.receiver_set.primary.position_m)
    boxes = []
    roles = {channel.speaker_id: channel.role for channel in scheme.channel_group.channels}
    for name, point in scheme.speakers.items():
        if point.x == primary.x and point.y == primary.y:
            notes.append(f"{speaker_label(roles[name])}箱體沒畫："
                         "喇叭跟主位在同一個水平位置，定不出朝向")
            continue
        prism = _cabinet(point, primary, cabinet)
        bottom = (tables[0].bottom_center_m[2] + tables[0].height_m if setup.mount == "desk"
                  else 0.0 if setup.mount == "floor" else prism.low_z)
        top = bottom + cabinet.height_m
        model = SPEAKER_SETUP["representative_model" if setup.representative else "actual_model"]
        detail = (f"{SPEAKER_SETUP['cabinet']}（{name}）：{SPEAKER_SETUP[setup.kind]}、"
                  f"放{SPEAKER_SETUP[setup.mount]}；{model}；"
                  f"寬 {cabinet.width_m:.2f} × 深 {cabinet.depth_m:.2f} × 高 {cabinet.height_m:.2f} 公尺；"
                  f"底面 {bottom:.2f}、頂面 {top:.2f} 公尺；箱體只做碰撞檢查，反射暫不計")
        boxes.append({"id": name, "key": f"cabinet:{name}", "kind": "cabinet", "polygon": prism.polygon,
                      "side_polygon": _side(prism.polygon, bottom, top), "bottom_m": bottom,
                      "top_m": top, "detail_text": detail, "blocked": False})
    return boxes


def plan_objects(scheme: Scheme, *, mark_blockers: bool = False) -> dict[str, object]:
    """舊方案不加任何鍵；家具換算不了由輸入端點回問題，箱體失敗單獨降級。"""
    if not scheme.furniture and scheme.speaker_setup is None:
        return {}
    items = absolute_furniture(scheme, include_chairs=True) or ()
    furniture = [_furniture(item, scheme) for item in items]
    modeled = calculation_furniture(items)
    paths = _blocked_paths(scheme, modeled) if mark_blockers and modeled else []
    blocked = {name for path in paths for name in cast(tuple[str, ...], path["furniture_ids"])}
    for item in furniture:
        item["blocked"] = item["id"] in blocked
    notes: list[str] = []
    try:
        cabinets = _cabinets(scheme, items, notes)
    except ValueError as exc:
        cabinets = []
        notes.append(f"喇叭箱體沒畫：{exc}")
    # 圖上拖跟著主位的家具：位移換回「前方、左方」用的面向，跟圖同一份回覆（家具換算那一條），定不出就不給。
    try:
        facing: list[float] | None = list(project_facing(scheme)) if furniture else None
    except ValueError:
        facing = None
    return {"furniture": furniture, "cabinets": cabinets, "blocked_paths": paths, "drawing_notes": notes,
            **({"facing": facing} if facing is not None else {})}


def changed_furniture_keys(a: Scheme, b: Scheme) -> tuple[str, ...]:
    """只比畫出的絕對盒子；材質與相對欄位本身不影響邊線記號。"""
    def shape(item: AbsoluteFurniture) -> tuple[object, ...]:
        if item.tilt_deg == 0.0:
            return (_footprint(item), item.bottom_center_m[2], item.height_m)
        # 斜天雲比八個角（排好、捨到奈米）：同一塊板換一種寫法（轉 180 度加反向傾角）不算改，只差斜向就算改。
        return tuple(sorted(tuple(round(value, 9) + 0.0 for value in corner) for corner in _tilted_corners(item)))

    def boxes(scheme: Scheme) -> dict[str, tuple[object, ...]]:
        return {item.furniture_id: shape(item) for item in absolute_furniture(scheme, include_chairs=True) or ()}
    first, second = boxes(a), boxes(b)
    return tuple(f"furniture:{name}" for name in sorted(first.keys() | second.keys())
                 if first.get(name) != second.get(name))
