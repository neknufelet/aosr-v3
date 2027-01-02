"""計算前的家具預篩；判定共用家具配置入口，搜尋層只另量公尺違反量。

固定側反射板（#2013）固定在房間座標、不跟候選移動；每個候選照樣驗它跟側板的淨空與直達遮擋，
因側板被剔除的候選由 :func:`rejected_by_side_panels` 認出、搜尋層另外計數。牽涉轉過側板的件間間隙走真實盒對盒
（:func:`aosr.geometry.furniture.box_gap_m`），箱體與家具的水平穿入用盒子八個角的水平凸包，不用外框。
箱體與腳架下方的空間對側板先走真實盒對盒（:func:`aosr.reporting.furniture_layout.speaker_panel_clashes`，跟單次驗證同一份箱體盒與門檻），
判撞了才量：原契約的水平退出距離、界線減間隙與一份界線取最大；判撞的那一筆一定留下，不被「超過界線才留」濾掉（#2013 第 1 輪審查 F1）。
"""
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Literal

from aosr.geometry.furniture import (
    FaceDirection, FurnitureBox, FurnitureKind, Vec3, box_gap_m, contact_margin_m, segment_interval, uses_true_box_gap,
)
from aosr.geometry.shoebox import Point
from aosr.reporting import furniture_layout
from aosr.scoring.scheme import ListenerPlacement, Scheme, absolute_furniture
from aosr.geometry.report_plan import plan_limits
from aosr.reporting.validation import SchemeProblem
from aosr.search import constraints
from aosr.search.constraints import Reason, Violation
from aosr.search.layout_settings import Box, Cabinet, LayoutSettings


def segment_box_length_m(start: Vec3, end: Vec3, box: FurnitureBox) -> float:
    """逐軸切線段（slab 法），量穿過原盒子的長度；接觸帶只用於上游判定。

    t 限在 [0,1]，三軸進入值取最大、離開值取最小，再乘原線段長度。
    平行軸在面上或面外、單點交集與零長度都回零；不縮盒來少算實際長度。轉過的盒子在本地座標切。
    """
    if box.rotated:
        interval = segment_interval(start, end, box, shrink_m=0.0)
        return 0.0 if interval is None else (interval[1] - interval[0]) * math.dist(start, end)
    entering, leaving = 0.0, 1.0
    for first, last, low, high in zip(start, end, box.minimum_m, box.maximum_m, strict=True):
        delta = last - first
        if delta == 0.0:
            if first <= low or first >= high:
                return 0.0
            continue
        first_t, last_t = sorted(((low - first) / delta, (high - first) / delta))
        entering, leaving = max(entering, first_t), min(leaving, last_t)
        if entering >= leaving:
            return 0.0
    return (leaving - entering) * math.dist(start, end)


def _outside_m(box: FurnitureBox, room_size: Vec3) -> float:
    """每軸近牆與遠牆的超出距離，取最大；各軸用自己的房間邊長。"""
    return max(0.0, *(max(-low, high - length) for low, high, length
                      in zip(box.minimum_m, box.maximum_m, room_size, strict=True)))


def _outside_plan_m(scheme: Scheme, box: FurnitureBox) -> float:
    """非長方形房間（#1403 第四刀 c）：盒子八個角離平面最遠的那一角伸出去多少；沒有平面回零。"""
    plan = scheme.scene.plan
    if plan is None:
        return 0.0
    room = scheme.scene.room_m
    walls, frame, limits = plan.plan_walls(room), plan.frame(room), plan_limits()
    return max(0.0, *(-walls.inside_distance(frame.to_plan((x, y)), limits) for x, y, _ in box.corners_m))


def _separation_m(first: FurnitureBox, second: FurnitureBox) -> float:
    """各軸分離＝較大下緣減較小上緣，取最大；正值是間隙、負值是重疊。

    三軸均重疊時，最大分離的負值等於最小交集深度的負值（包含一盒包住另一盒）。
    缺口＝接觸界線減最大分離：分開時補不足間隙，重疊時加上最小交集深度。
    這是盒間接觸規格的違反量，並非把整件家具移出的最短位移。牽涉轉過的側板時軸換成分離軸（同一個定義）。
    """
    if uses_true_box_gap(first, second):
        return box_gap_m(first, second)
    return max(max(low_a, low_b) - min(high_a, high_b) for low_a, high_a, low_b, high_b
               in zip(first.minimum_m, first.maximum_m, second.minimum_m, second.maximum_m, strict=True))


def _point_depth_m(point: Vec3, box: FurnitureBox) -> float:
    """到六面距離的最小值；盒外或接觸為非正值。轉過的盒子照本地座標量。"""
    if box.rotated:
        low, high = box.local_bounds
        return min(min(coordinate - lo, hi - coordinate)
                   for coordinate, lo, hi in zip(box.local_coordinates(point), low, high, strict=True))
    return min(min(coordinate - low, high - coordinate)
               for coordinate, low, high in zip(point, box.minimum_m, box.maximum_m, strict=True))


def _lowest_corner_m(kind: FurnitureKind, size: Vec3, bottom: Vec3, yaw_deg: float, tilt_deg: float) -> float:
    """斜天雲最低角的高度；只借盒子的轉軸規則（抬高到一定合法再放回），不驗擺放。"""
    width, depth, height = size
    lift = 2.0 * (width + depth + height)
    x, y, z = bottom
    box = FurnitureBox(kind=kind, width_m=width, depth_m=depth, height_m=height, bottom_center_m=(x, y, z + lift),
                       yaw_deg=yaw_deg, tilt_deg=tilt_deg, margin_m=0.0)
    return box.minimum_m[2] - lift


def _placement_amount_m(scheme: Scheme, margin: float) -> float:
    """配置入口丟錯後重建原盒子，只量越界（外框與平面）、間隙與點內部三種已定義缺口。

    面向、底面或其他結構錯誤仍直接丟錯；不用錯誤文字辨因，也不補假量。
    """
    items = absolute_furniture(scheme)
    if items is None:
        raise ValueError("家具配置不合法卻沒有家具可量")
    amounts: list[float] = []
    built: list[FurnitureBox] = []
    for item in items:
        try:
            built.append(FurnitureBox(kind=item.kind, width_m=item.width_m, depth_m=item.depth_m,
                                      height_m=item.height_m, bottom_center_m=item.bottom_center_m,
                                      yaw_deg=item.yaw_deg, tilt_deg=item.tilt_deg, margin_m=margin))
        except ValueError:
            if item.tilt_deg == 0.0:
                raise
            # 斜天雲垂到地板（含接觸帶）以下：量最低角比接觸帶低多少，這件不再參與其他量。
            lowest = _lowest_corner_m(item.kind, (item.width_m, item.depth_m, item.height_m), item.bottom_center_m,
                                      item.yaw_deg, item.tilt_deg)
            amounts.append(max(margin, margin - lowest))
    boxes = tuple(built)
    room = scheme.scene.room_m
    room_size = (room.Lx, room.Ly, room.Lz)
    amounts.extend(amount for box in boxes if (amount := _outside_m(box, room_size)) > margin)
    amounts.extend(amount for box in boxes if (amount := _outside_plan_m(scheme, box)) > margin)
    for first, second in combinations(boxes, 2):
        separation = _separation_m(first, second)
        if separation <= margin:
            amounts.append(max(margin, margin - separation))
    points = tuple(point.as_tuple() for point in scheme.speakers.values()) + tuple(
        receiver.position_m for receiver in scheme.receiver_set.points)
    amounts.extend(depth for box in boxes for point in points if (depth := _point_depth_m(point, box)) > margin)
    if not amounts:
        raise ValueError("家具配置不合法，但無法量出越界、間隙不足或點在盒內的違反量")
    return max(margin, *amounts)


def check(scheme: Scheme, *, contact_rel: float) -> tuple[Violation, ...]:
    """空 tuple＝家具擺放與全部直達合法；擺放錯先於遮擋，只回一碼及最大量。"""
    if scheme.furniture is None and scheme.side_panels is None:
        return ()
    try:
        boxes = furniture_layout.furniture_boxes(scheme, contact_rel=contact_rel)
    except ValueError:
        room = scheme.scene.room_m
        margin = contact_margin_m((room.Lx, room.Ly, room.Lz), contact_rel=contact_rel)
        return (Violation(Reason.FURNITURE_PLACEMENT_INVALID, _placement_amount_m(scheme, margin)),)
    blocked = furniture_layout.direct_blockers(scheme, boxes)
    by_id = {item.furniture_id: item.box for item in boxes.furniture}
    receivers = {receiver.receiver_id: receiver.position_m for receiver in scheme.receiver_set.points}
    amounts = tuple(segment_box_length_m(scheme.speakers[speaker].as_tuple(), receivers[receiver], by_id[item])
                    for (speaker, receiver), ids in blocked.items() for item in ids)
    if not amounts:
        return ()
    amount = max(amounts)
    if not math.isfinite(amount) or amount <= 0.0:
        raise ValueError("直達判定被擋，但穿盒長度不是有限正公尺")
    return (Violation(Reason.DIRECT_PATH_BLOCKED, max(boxes.margin_m, amount)),)


def _furniture_prism(box: FurnitureBox) -> constraints._Prism:
    x, y, z = box.minimum_m
    xx, yy, zz = box.maximum_m
    if box.kind == FurnitureKind.SIDE_PANEL and box.rotated:
        # 側板：水平投影用八個角的凸包，轉 30 度的板子不會因外框膨脹而誤撞箱體；高度仍是外框（偏保守）。
        return constraints._Prism(_hull(tuple((corner[0], corner[1]) for corner in box.corners_m)), z, zz)
    return constraints._Prism(((x, y), (xx, y), (xx, yy), (x, yy)), z, zz)


def _hull(points: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
    """平面凸包（單調鏈，逆時針）；共線點不留。"""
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


def _clipped(polygon: tuple[tuple[float, float], ...], low: tuple[float, float],
             high: tuple[float, float]) -> list[tuple[float, float]]:
    """凸多邊形裁進水平長方形（逐邊裁切）；沒有交集回空串列。"""
    points = list(polygon)
    for axis in (0, 1):
        for bound, keep_below in ((low[axis], False), (high[axis], True)):
            def inside(point: tuple[float, float], axis: int = axis, bound: float = bound,
                       keep_below: bool = keep_below) -> bool:
                return point[axis] <= bound if keep_below else point[axis] >= bound
            kept: list[tuple[float, float]] = []
            for index, current in enumerate(points):
                previous = points[index - 1]
                if inside(current) != inside(previous):
                    fraction = (bound - previous[axis]) / (current[axis] - previous[axis])
                    kept.append((previous[0] + fraction * (current[0] - previous[0]),
                                 previous[1] + fraction * (current[1] - previous[1])))
                if inside(current):
                    kept.append(current)
            points = kept
            if not points:
                return []
    return points


def _area(points: list[tuple[float, float]]) -> float:
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1], strict=True))) / 2.0


def _under_tilted(prism: constraints._Prism, box: FurnitureBox, margin: float) -> bool:
    """斜天雲：柱體跟天雲平面重疊的那一塊，頂面處處比天雲下緣低過一份接觸界線，就整個在板子下面。

    只量平面上真的重疊的那一塊（柱體伸到天雲外面的部分不算，那裡上方沒有板子）。重疊落在底面投影內，
    下緣就是底面那個平面，平面在凸多邊形上的最低處落在角上；落在底面投影外（板厚斜出去的那一條），
    下緣不低於底面最低的那條邊。外框（偏保守）判不出這一種。
    """
    if not box.tilted or box.kind == FurnitureKind.SIDE_PANEL:
        return False
    face = next(face for face in box.faces if face.direction == FaceDirection.BOTTOM)
    (cx, cy, cz), (nx, ny, nz) = face.center_m, face.normal
    if nz >= 0.0:
        return False
    bottom_corners = [corner for corner in box.corners_m
                      if abs(nx * (corner[0] - cx) + ny * (corner[1] - cy) + nz * (corner[2] - cz)) <= 1e-9]
    face_low = (min(c[0] for c in bottom_corners), min(c[1] for c in bottom_corners))
    face_high = (max(c[0] for c in bottom_corners), max(c[1] for c in bottom_corners))
    under_face = _clipped(prism.polygon, face_low, face_high)
    if any(prism.high_z >= cz - (nx * (x - cx) + ny * (y - cy)) / nz - margin for x, y in under_face):
        return False
    whole = _clipped(prism.polygon, (box.minimum_m[0], box.minimum_m[1]), (box.maximum_m[0], box.maximum_m[1]))
    if _area(whole) > _area(under_face) + 1e-12:
        return prism.high_z < min(c[2] for c in bottom_corners) - margin
    return True


def _contact_penetration(first: constraints._Prism, second: constraints._Prism, margin: float) -> float:
    """高度只作門檻；水平退出距離仍是原幾何量，不扣接觸界線。"""
    if min(first.high_z, second.high_z) - max(first.low_z, second.low_z) <= margin:
        return 0.0
    return constraints._penetration(first, second)


def _placement_hits(scheme: Scheme, cabinet_size: Cabinet, keep_out: tuple[Box, ...], *, contact_rel: float,
                    speaker_ids: tuple[str, ...] | None = None) -> tuple[tuple[Reason, str, str | None, float], ...]:
    """同一份具名家具盒子；每支、每件的真實量供候選彙總與建檔定位（喇叭代號；禁區那類是家具自己，記 None）。"""
    boxes = furniture_layout.furniture_boxes(scheme, contact_rel=contact_rel)
    setup = scheme.speaker_setup
    table = next((item for item in boxes.furniture if item.box.kind in (
        FurnitureKind.DESK, FurnitureKind.COFFEE_TABLE)), None) if setup and setup.mount == "desk" else None
    primary = Point(*scheme.receiver_set.primary.position_m)
    cabinets = tuple((speaker_id, constraints._cabinet(point, primary, cabinet_size))
                     for speaker_id, point in scheme.speakers.items() if speaker_ids is None or speaker_id in speaker_ids)
    if table is not None:
        # 桌面承托是結構條件；不從喇叭 z 減中心回推，也不再比兩份浮點高度。
        top = table.box.maximum_m[2]
        cabinets = tuple((speaker_id, constraints._Prism(item.polygon, top, top + cabinet_size.height_m))
                         for speaker_id, item in cabinets)
    moving = {item.furniture_id for item in scheme.furniture or () if isinstance(item.placement, ListenerPlacement)}
    clashes = {(clash.panel_id, clash.speaker_id, clash.part): clash.gap_m for clash in
               furniture_layout.speaker_panel_clashes(scheme, boxes, cabinet_size, speaker_ids)}
    stand = setup is not None and setup.mount == "stand"
    hits: list[tuple[Reason, str, str | None, float]] = []
    kept: set[int] = set()  # 側板判撞的那幾筆：不管量多少都留
    for item in boxes.furniture:
        prism = _furniture_prism(item.box)
        for speaker_id, cabinet in cabinets:
            if item.box.kind == FurnitureKind.SIDE_PANEL:
                parts: tuple[tuple[Literal["cabinet", "stand"], Reason, constraints._Prism], ...] = (
                    ("cabinet", Reason.CABINET_IN_FURNITURE, cabinet),) + (
                    (("stand", Reason.STAND_SPACE_OCCUPIED, constraints._Prism(cabinet.polygon, 0.0, cabinet.low_z)),)
                    if stand else ())
                for part, reason, body in parts:
                    gap = clashes.get((item.furniture_id, speaker_id, part))
                    if gap is not None:
                        kept.add(len(hits))
                        hits.append((reason, item.furniture_id, speaker_id, max(
                            boxes.margin_m, boxes.margin_m - gap, _contact_penetration(body, prism, boxes.margin_m))))
                continue
            if item is not table:
                hits.append((Reason.CABINET_IN_FURNITURE, item.furniture_id, speaker_id,
                             0.0 if _under_tilted(cabinet, item.box, boxes.margin_m)
                             else _contact_penetration(cabinet, prism, boxes.margin_m)))
            if setup and setup.mount == "stand":
                column = constraints._Prism(cabinet.polygon, 0.0, cabinet.low_z)
                hits.append((Reason.STAND_SPACE_OCCUPIED, item.furniture_id, speaker_id,
                             0.0 if _under_tilted(column, item.box, boxes.margin_m)
                             else _contact_penetration(column, prism, boxes.margin_m)))
            if item is table:
                x, y, _ = item.box.minimum_m
                xx, yy, _ = item.box.maximum_m
                amount = max(max(x - px, px - xx, y - py, py - yy, 0.0) for px, py in cabinet.polygon)
                hits.append((Reason.CABINET_OFF_TABLE, item.furniture_id, speaker_id, amount))
        if item.furniture_id in moving:
            hits.extend((Reason.FURNITURE_IN_KEEP_OUT, item.furniture_id, None,
                         _contact_penetration(prism, constraints._box_prism(region), boxes.margin_m))
                        for region in keep_out)
    return tuple(hit for index, hit in enumerate(hits) if index in kept or hit[3] > boxes.margin_m)


def check_candidate(scheme: Scheme, settings: LayoutSettings, *, contact_rel: float) -> tuple[Violation, ...]:
    """只給搜尋候選：現有預篩之後補四條施工限制；原方案保留 check 的 B4 語意。"""
    if scheme.furniture is None and scheme.side_panels is None:
        return ()
    amounts: dict[Reason, float] = {}
    for reason, _, _, amount in _placement_hits(scheme, settings.cabinet, settings.keep_out, contact_rel=contact_rel):
        amounts[reason] = max(amounts.get(reason, 0.0), amount)
    return tuple(Violation(reason, amounts[reason]) for reason in sorted(amounts))


PLACEMENT_NAMES: dict[Reason, str] = {Reason.CABINET_IN_FURNITURE: "箱體穿入家具", Reason.CABINET_OFF_TABLE: "箱體超出桌面",
                                      Reason.STAND_SPACE_OCCUPIED: "腳架下方有家具"}


@dataclass(frozen=True)
class PlacementHit:
    """方案自己的一條擺放問題：哪一條、哪件家具、哪支喇叭、差多少（公尺）。代號原樣，不拼進路徑再切。"""

    reason: Reason
    furniture_id: str
    speaker_id: str
    amount_m: float


def scheme_placement_hits(scheme: Scheme, *, contact_rel: float,
                          speaker_ids: tuple[str, ...] | None = None) -> tuple[PlacementHit, ...]:
    """只用方案自己的喇叭設定與家具，不需要搜尋設定；箱體一律用方案的，禁區是提案要求、不套原方案。

    建搜尋前核原方案與輸入頁存檔前提醒（#753）共用這一份。speaker_ids 給了就只查那幾支
    （輸入頁一支一支查：一支定不出朝向，不吃掉另一支的提醒）；沒給查全部，跟建搜尋一樣。
    """
    setup = scheme.speaker_setup
    if setup is None:
        return ()
    cabinet = Cabinet.model_validate(setup.cabinet.model_dump())
    # 每支喇叭各一條、點名是哪一支（客戶現況准左右不對稱，量可能不同）。
    return tuple(PlacementHit(reason, identifier, speaker, amount)
                 for reason, identifier, speaker, amount in _placement_hits(scheme, cabinet, (), contact_rel=contact_rel,
                                                                           speaker_ids=speaker_ids)
                 if speaker is not None)


def original_placement_problems(scheme: Scheme, *, contact_rel: float) -> tuple[SchemeProblem, ...]:
    """建搜尋前只核現況物理可擺性；禁區是提案要求，不套原方案。"""
    return tuple(SchemeProblem(f"speakers.{hit.speaker_id}.furniture.{hit.furniture_id}.{hit.reason.value}",
        f"原方案喇叭 {hit.speaker_id} {PLACEMENT_NAMES[hit.reason]}：家具 {hit.furniture_id}，{hit.amount_m!r} m")
        for hit in scheme_placement_hits(scheme, contact_rel=contact_rel))


def rejected_by_side_panels(scheme: Scheme, settings: LayoutSettings, *, contact_rel: float) -> bool:
    """這個候選是不是因固定側反射板被剔除（#2013）：帶著側板不合法、拿掉側板（其餘不變）就合法。

    只給搜尋計數用，不改判定；同時被別的原因擋的不算在側板頭上。
    """
    if scheme.side_panels is None:
        return False

    def violations(candidate: Scheme) -> tuple[Violation, ...]:
        found = check(candidate, contact_rel=contact_rel)
        if not any(item.reason == Reason.FURNITURE_PLACEMENT_INVALID for item in found):
            found += check_candidate(candidate, settings, contact_rel=contact_rel)
        return found

    if not violations(scheme):
        return False
    bare = Scheme.model_validate(scheme.model_dump(exclude={"side_panels"}))
    return not violations(bare)
