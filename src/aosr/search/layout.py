"""單位搜尋空間換成候選房間與對稱擺位；限制檢查通過後才建正式方案。

原點固定在 x0、y0 與地板的交角；可調邊移動 xL、yL、天花板。
前牆選 xL 或 yL 時，place 讀牆在候選房間的平面，前牆隨房間移動。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from aosr.geometry.furniture import FurnitureKind
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.geometry.report_plan import PlanCorner, PlanSide, RoomPlan, plan_limits
from aosr.scoring.scheme import RoomPlacement, Scheme, project_facing, project_midpoint, speaker_pair_ids
from aosr.scoring.receiver_set import ReceiverSet
from aosr.search.layout_settings import LayoutSettings, Span


SEARCH_QUANTITIES = ("front_distance", "spacing", "listening_distance")
ROOM_QUANTITIES = ("room_Lx", "room_Ly", "room_Lz")
# 房型的六格（票 #1403），次序跟 PlanRange.spans() 一樣；左右對稱，所以只記左邊那一組。
PLAN_QUANTITIES = ("plan_side_front_inset", "plan_side_back_inset", "plan_front_corner_end",
                   "plan_front_corner_side", "plan_back_corner_end", "plan_back_corner_side")
# 第二階段天雲前後傾角（度，靠喇叭那一端往下為正）；只在設定給了範圍時進搜尋空間（#695、#838）。
CLOUD_TILT = "cloud_tilt"
UNIT_SPACE: Mapping[str, tuple[float, float]] = MappingProxyType(dict.fromkeys(SEARCH_QUANTITIES, (0.0, 1.0)))
LOCKED_QUANTITIES = ("front_distance", "spacing")
LOCKED_UNIT_SPACE: Mapping[str, tuple[float, float]] = MappingProxyType(dict.fromkeys(LOCKED_QUANTITIES, (0.0, 1.0)))
CARDINAL_FACINGS: Final[tuple[tuple[float, float], ...]] = (
    (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0), (0.0, 1.0),
)
# 起點往內推的次數上限：一般房間尺寸實測最多驗 6 次；只有巨大房間配近 180° 夾角這種不可能的配置會超過。
MAX_START_ADJUSTMENTS: Final = 16


@dataclass(frozen=True)
class LayoutParams:
    """第二節第 4 條的三個有限正距離；退化連線不進此型別。

    cloud_tilt_deg 是搜到的天雲前後傾角（度，靠喇叭那一端往下為正）；None＝不搜，天雲照方案存的角度。
    """

    front_distance_m: float
    spacing_m: float
    listening_distance_m: float
    cloud_tilt_deg: float | None = None

    def __post_init__(self) -> None:
        for value in (self.front_distance_m, self.spacing_m, self.listening_distance_m):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("layout distances must be finite and positive")
        if self.cloud_tilt_deg is not None and not -90.0 < self.cloud_tilt_deg < 90.0:
            raise ValueError("cloud tilt must be finite and strictly between -90 and 90 degrees")


@dataclass(frozen=True)
class Placement:
    """尚未判合法的點擺位；receivers 保留專案順序，facing 是聆聽者朝前牆的單位向量。"""

    left: Point
    right: Point
    primary: Point
    receivers: tuple[tuple[str, Point], ...]
    facing: tuple[float, float]
    cloud_tilt_deg: float | None = None


def placement_space_for(settings: LayoutSettings) -> Mapping[str, tuple[float, float]]:
    """三維常數保留原意；鎖定只給取樣器兩個量。"""
    return LOCKED_UNIT_SPACE if settings.seat_locked else UNIT_SPACE


def _room_spans(settings: LayoutSettings) -> tuple[tuple[str, Span], ...]:
    limits = settings.room_range
    if limits is None:
        return ()
    return tuple((name, span) for name, span in zip(ROOM_QUANTITIES, (limits.Lx, limits.Ly, limits.Lz), strict=True)
                 if span is not None)


def _plan_spans(settings: LayoutSettings) -> tuple[tuple[str, Span], ...]:
    limits = settings.room_range
    if limits is None or limits.plan is None:
        return ()
    return tuple((name, span) for name, span in zip(PLAN_QUANTITIES, limits.plan.spans(), strict=True)
                 if span is not None)


def space_for(settings: LayoutSettings) -> Mapping[str, tuple[float, float]]:
    """保留擺位量同名同序，再接可調房間邊、可調房型格或天雲傾角；都沒設回原常數物件。"""
    placement = placement_space_for(settings)
    if settings.cloud_tilt_deg is not None:
        return MappingProxyType(dict(placement) | {CLOUD_TILT: (0.0, 1.0)})
    if settings.room_range is None:
        return placement
    names = (*(name for name, _ in _room_spans(settings)), *(name for name, _ in _plan_spans(settings)))
    return MappingProxyType(dict(placement) | dict.fromkeys(names, (0.0, 1.0)))


def meter_quantities_for(settings: LayoutSettings) -> tuple[str, ...]:
    """擺位一律記三個公尺量；搜天雲時另記傾角（度）；有房間外框時三邊全記，有房型範圍時六格全記，都包含不可調的。"""
    if settings.cloud_tilt_deg is not None:
        return (*SEARCH_QUANTITIES, CLOUD_TILT)
    if settings.room_range is None:
        return SEARCH_QUANTITIES
    plan = PLAN_QUANTITIES if settings.room_range.plan is not None else ()
    return (*SEARCH_QUANTITIES, *ROOM_QUANTITIES, *plan)


def plan_values(plan: RoomPlan | None) -> tuple[float, ...]:
    """房型六格的公尺值（次序同 :data:`PLAN_QUANTITIES`）；沒有平面＝長方形，六格都是 0。只讀左邊那一組。"""
    if plan is None:
        return (0.0,) * len(PLAN_QUANTITIES)
    return (plan.left.front_inset_m, plan.left.back_inset_m, plan.front_left.along_end_m,
            plan.front_left.along_side_m, plan.back_left.along_end_m, plan.back_left.along_side_m)


def is_symmetric(plan: RoomPlan) -> bool:
    return (plan.left, plan.front_left, plan.back_left) == (plan.right, plan.front_right, plan.back_right)


def params_to_meters(params: LayoutParams, room: Room | None = None, *,
                     plan: RoomPlan | None = None, plan_recorded: bool = False) -> dict[str, float]:
    """保留擺位量名、順序與浮點值；給房間時另接三邊公尺值，plan_recorded 時再接房型六格（可以是 0）；搜天雲時另接傾角（度）。"""
    meters = dict(zip(SEARCH_QUANTITIES,
                    (params.front_distance_m, params.spacing_m, params.listening_distance_m), strict=True))
    if room is not None:
        meters.update(zip(ROOM_QUANTITIES, (room.Lx, room.Ly, room.Lz), strict=True))
    if plan_recorded:
        meters.update(zip(PLAN_QUANTITIES, plan_values(plan), strict=True))
    if params.cloud_tilt_deg is not None:
        meters[CLOUD_TILT] = params.cloud_tilt_deg
    return meters


def _spans(settings: LayoutSettings) -> tuple[Span, ...]:
    spans = (settings.front_distance_m, settings.spacing_m)
    if settings.seat_locked:
        return spans
    assert settings.listening_distance_m is not None  # 設定驗證已保證未鎖定時必填。
    return (*spans, settings.listening_distance_m)


def derived_listening_distance(project: Scheme, settings: LayoutSettings, front: float) -> float:
    """沿面向軸一次相減；喇叭連線的平面算式與 place 相同。"""
    wall = Wall.from_name(settings.front_wall)
    axis = wall.axis()
    inward = 1.0 if wall.kind() == "zero" else -1.0
    along = wall.plane(project.scene.room_m) + inward * front
    primary = project.receiver_set.primary.position_m[axis]
    return primary - along if inward > 0.0 else along - primary


def _check_unit(unit: Mapping[str, float], settings: LayoutSettings) -> None:
    if unit.keys() != space_for(settings).keys():
        raise ValueError("unit parameters must name exactly the search quantities")
    for name in space_for(settings):
        value = unit[name]
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"unit parameter {name} must be in [0, 1]")


def params_from_unit(unit: Mapping[str, float], settings: LayoutSettings, *, project: Scheme | None = None) -> LayoutParams:
    """抽到的量獨立用 low + u * (high-low) 換算；鎖定時另外從方案推出 L。"""
    _check_unit(unit, settings)
    values = []
    for name, span in zip(placement_space_for(settings), _spans(settings), strict=True):
        value = unit[name]
        # 夾回範圍內：u=1 時 low + (high-low) 可能比 high 多出最末一位。
        values.append(min(span.high, max(span.low, span.low + value * (span.high - span.low))))
    if settings.seat_locked:
        if project is None:
            raise ValueError("座位鎖定的單位換算需要原方案")
        values.append(derived_listening_distance(project, settings, values[0]))
    tilt = settings.cloud_tilt_deg
    if tilt is None:
        return LayoutParams(*values)
    angle = min(tilt.high, max(tilt.low, tilt.low + unit[CLOUD_TILT] * (tilt.high - tilt.low)))
    if tilt.low <= 0.0 <= tilt.high and unit[CLOUD_TILT] == (0.0 - tilt.low) / (tilt.high - tilt.low):
        angle = 0.0  # 水平起點來回會差最末幾位；同一個單位值就是水平，走正放盒子那條算式。
    return LayoutParams(values[0], values[1], values[2], cloud_tilt_deg=angle)


def room_from_unit(unit: Mapping[str, float], settings: LayoutSettings, project: Scheme) -> Room:
    """可調邊線性換算並夾回外框；固定邊抄專案，擺位量不改房間。"""
    if settings.room_range is None:
        raise ValueError("room_from_unit 需要 room_range")
    _check_unit(unit, settings)
    edges = dict(zip(ROOM_QUANTITIES, (project.scene.room_m.Lx, project.scene.room_m.Ly, project.scene.room_m.Lz), strict=True))
    for name, span in _room_spans(settings):
        edges[name] = min(span.high, max(span.low, span.low + unit[name] * (span.high - span.low)))
    return Room(*(edges[name] for name in ROOM_QUANTITIES))


def plan_from_unit(unit: Mapping[str, float], settings: LayoutSettings, project: Scheme) -> RoomPlan | None:
    """房型格線性換算並夾回範圍；不可調的格抄專案平面（沒有平面就是 0），一律左右對稱、前牆照設定。

    沒設房型範圍時原樣交回專案的平面（可能是 None＝長方形）。候選平面不帶斜牆材質，由
    stage_one_walls.refit_walls 每題補；換出來的牆可能太短，交給限制檢查記原因。
    """
    limits = settings.room_range
    if limits is None:
        raise ValueError("plan_from_unit 需要 room_range")
    if limits.plan is None:
        return project.scene.plan
    _check_unit(unit, settings)
    values = dict(zip(PLAN_QUANTITIES, plan_values(project.scene.plan), strict=True))
    for name, span in _plan_spans(settings):
        values[name] = min(span.high, max(span.low, span.low + unit[name] * (span.high - span.low)))
    return plan_from_cells(values, settings.front_wall)


def plan_from_cells(values: Mapping[str, float], front_wall: Literal["x0", "xL", "y0", "yL"]) -> RoomPlan | None:
    """房型六格（公尺，鍵同 :data:`PLAN_QUANTITIES`）換成左右對稱的平面；六格全零回 None（長方形）。"""
    side = PlanSide(front_inset_m=values["plan_side_front_inset"], back_inset_m=values["plan_side_back_inset"])
    front = PlanCorner(along_end_m=values["plan_front_corner_end"], along_side_m=values["plan_front_corner_side"])
    back = PlanCorner(along_end_m=values["plan_back_corner_end"], along_side_m=values["plan_back_corner_side"])
    if not any(values[name] for name in PLAN_QUANTITIES):
        return None  # 六格全零就是長方形，跟沒有平面的方案同一條計算路。
    return RoomPlan(front_wall=front_wall, left=side, right=side,
                    front_left=front, front_right=front, back_left=back, back_right=back)


def project_in(project: Scheme, room: Room, plan: RoomPlan | None = None, *, replace_plan: bool = False) -> Scheme:
    """略過驗證換房間（replace_plan 時連平面一起換），只給擺位、硬限制與預檢用；回傳值不准存檔、不准交給計算。

    原座位或喇叭可能在小房外；正式方案必須用 to_scheme 換擺位並整份驗證。
    """
    update: dict[str, object] = {"room_m": room}
    if replace_plan:
        update["plan"] = plan
    return project.model_copy(update={"scene": project.scene.model_copy(update=update)})


def unit_from_params(params: LayoutParams, settings: LayoutSettings, *, room: Room | None = None,
                     plan: RoomPlan | None = None) -> Mapping[str, float]:
    """反算固定比例供起點入列；不裁切範圍外的參數。有房型範圍時 plan 是要反算的平面（None＝長方形）。"""
    values = ((params.front_distance_m, params.spacing_m) if settings.seat_locked
              else (params.front_distance_m, params.spacing_m, params.listening_distance_m))
    unit: dict[str, float] = {}
    for name, span, value in zip(placement_space_for(settings), _spans(settings), values, strict=True):
        if not span.low <= value <= span.high:
            raise ValueError(f"parameter {name} is outside its search range")
        unit[name] = (value - span.low) / (span.high - span.low)
    if settings.room_range is not None:
        if room is None:
            raise ValueError("room_range 的反算需要 room")
        edges = dict(zip(ROOM_QUANTITIES, (room.Lx, room.Ly, room.Lz), strict=True))
        for name, span in _room_spans(settings):
            value = edges[name]
            if not span.low <= value <= span.high:
                raise ValueError(f"parameter {name} is outside its search range")
            unit[name] = (value - span.low) / (span.high - span.low)
        if settings.room_range.plan is not None:
            if plan is not None and not is_symmetric(plan):
                raise ValueError("房型搜尋只做左右對稱，平面左右不對稱")
            cells = dict(zip(PLAN_QUANTITIES, plan_values(plan), strict=True))
            for name, span in _plan_spans(settings):
                value = cells[name]
                if not span.low <= value <= span.high:
                    raise ValueError(f"parameter {name} is outside its search range")
                unit[name] = (value - span.low) / (span.high - span.low)
    elif room is not None:
        raise ValueError("未設 room_range 時不可給 room")
    tilt = settings.cloud_tilt_deg
    if tilt is not None:
        # 起點的天雲傾角：給了就用（範圍外拒收），沒給就從水平開始、夾回範圍內最近的那一端。
        value = params.cloud_tilt_deg if params.cloud_tilt_deg is not None else min(tilt.high, max(tilt.low, 0.0))
        if not tilt.low <= value <= tilt.high:
            raise ValueError(f"parameter {CLOUD_TILT} is outside its search range")
        unit[CLOUD_TILT] = (value - tilt.low) / (tilt.high - tilt.low)
    return MappingProxyType(unit)


def _rotate_offset(offset: tuple[float, float, float], turns: int) -> tuple[float, float, float]:
    """只交換、變號，不引入三角函數的近似；零轉時原位移逐位保留。"""
    x, y, z = offset
    return ((x, y, z), (-y, x, z), (-x, -y, z), (y, -x, z))[turns]


def _receivers(project: Scheme, primary: Point, facing: tuple[float, float]) -> tuple[tuple[str, Point], ...]:
    original_facing = project_facing(project)
    turns = (CARDINAL_FACINGS.index(facing) - CARDINAL_FACINGS.index(original_facing)) % 4
    original_primary = project.receiver_set.primary.position_m
    receivers = []
    for receiver in project.receiver_set.points:
        offset = tuple(a - b for a, b in zip(receiver.position_m, original_primary, strict=True))
        rotated = _rotate_offset((offset[0], offset[1], offset[2]), turns)
        receivers.append((receiver.receiver_id, Point(primary.x + rotated[0], primary.y + rotated[1],
                                                     primary.z + rotated[2])))
    return tuple(receivers)


def search_facing(front_wall: Literal["x0", "xL", "y0", "yL"]) -> tuple[float, float]:
    """面對這面前牆時聆聽者的面向（水平單位向量）。"""
    wall = Wall.from_name(front_wall)
    inward = 1.0 if wall.kind() == "zero" else -1.0
    return (-inward, 0.0) if wall.axis() == 0 else (0.0, -inward)


def turns_project(project: Scheme, settings: LayoutSettings) -> bool:
    """這一場面向的牆跟原方案不同（周圍座位跟著轉，聆聽區的比較身分也跟著變，跟原方案不能同表）。"""
    return search_facing(settings.front_wall) != project_facing(project)


def front_wall_span(project: Scheme, front_wall: str) -> tuple[float, float] | None:
    """前牆實際那一段的起訖（房間座標，沿牆那一軸）；沒有平面或牆太短回 None。"""
    plan = project.scene.plan
    if plan is None:
        return None
    room = project.scene.room_m
    walls = plan.plan_walls(room)
    limits = plan_limits()
    if walls.shortfalls(limits):
        return None
    frame = plan.frame(room)
    axis = 1 if front_wall in ("x0", "xL") else 0
    for edge in walls.edges(limits):
        if frame.box_wall(edge.wall) != front_wall:
            continue
        start, end = frame.to_room(edge.start)[axis], frame.to_room(edge.end)[axis]
        return min(start, end), max(start, end)
    return None


def axis_center(project: Scheme, settings: LayoutSettings) -> float:
    """中軸的橫向座標：有平面時用前牆實際那一段的中點，否則外框橫幅一半；再加偏移。

    擺位（:func:`place`）與座位鎖定的偏移換算（``search.seat_lock``）共用這一支，兩邊的算法不會各走各的。
    """
    wall = Wall.from_name(settings.front_wall)
    span = front_wall_span(project, settings.front_wall)
    if span is None:
        return project.scene.room_m.length(1 - wall.axis()) / 2.0 + settings.axis_offset_m
    return (span[0] + span[1]) / 2.0 + settings.axis_offset_m


def place(project: Scheme, settings: LayoutSettings, params: LayoutParams) -> Placement:
    """第二節第 2～5、9 條：對稱聲學中心、中軸主位、原座位佈局隨面向一起轉。"""
    room = project.scene.room_m
    wall = Wall.from_name(settings.front_wall)
    axis, plane = wall.axis(), wall.plane(room)
    inward = 1.0 if wall.kind() == "zero" else -1.0
    along = plane + inward * params.front_distance_m
    across = axis_center(project, settings)
    if settings.seat_locked:
        across = project.receiver_set.primary.position_m[1 - axis]
    mx, my = (along, across) if axis == 0 else (across, along)
    facing = search_facing(settings.front_wall)
    lx, ly = -facing[1], facing[0]  # 面向逆時針轉 90°＝聆聽者的左手方向。
    half = params.spacing_m / 2.0
    left = Point(mx + lx * half, my + ly * half, settings.speaker_height_m)
    right = Point(mx - lx * half, my - ly * half, settings.speaker_height_m)
    if settings.seat_locked:
        primary = Point(*project.receiver_set.primary.position_m)
        receivers = tuple((receiver.receiver_id, Point(*receiver.position_m)) for receiver in project.receiver_set.points)
        return Placement(left, right, primary, receivers, facing, params.cloud_tilt_deg)
    primary = Point(mx - facing[0] * params.listening_distance_m,
                    my - facing[1] * params.listening_distance_m, settings.ear_height_m)
    return Placement(left, right, primary, _receivers(project, primary, facing), facing, params.cloud_tilt_deg)


def cloud_center_xy(scheme: Scheme) -> tuple[float, float]:
    """天雲水平中心唯一的規則：兩喇叭水平中點與主位水平位置的中間（#705 老闆 10-26 回 A）。

    輸入頁勾選天雲（`aosr.gui.input_setup.default_furniture`）與搜尋建每個候選（`to_scheme`）共用這一支。
    高度不在這裡：輸入頁照房高定一次底面，第二階段房高不變，候選沿用方案存的高度（手調低的厚天雲才不會穿出天花板）。
    """
    mx, my = project_midpoint(scheme)
    px, py, _ = scheme.receiver_set.primary.position_m
    return (mx + px) / 2, (my + py) / 2


def _depth_along_facing(yaw_deg: float, facing: tuple[float, float]) -> float:
    """天雲本地 +深度方向（水平）跟聆聽者面向的內積：+1 同向、−1 反向、0 垂直（傾角搜不了）。"""
    depth = {0.0: (0.0, 1.0), 90.0: (-1.0, 0.0), 180.0: (0.0, -1.0), 270.0: (1.0, 0.0)}[yaw_deg]
    return depth[0] * facing[0] + depth[1] * facing[1]


def cloud_tilt_stored(yaw_deg: float, facing: tuple[float, float], tilt_deg: float) -> float:
    """搜尋設定那一格的傾角（相對聆聽方向講）換成方案存的 tilt_deg（天雲本地轉角）。

    02 固定角度與搜尋共用這一條，兩邊的正方向才一樣（Astra 審包三＋四第 5 條）；反過來換是同一個式子（along 只會是 ±1）。"""
    along = _depth_along_facing(yaw_deg, facing)
    if along == 0.0:
        raise ValueError("天雲的深度方向跟聆聽方向垂直，定不出前後傾角")
    return -tilt_deg * along + 0.0


def cloud_tilt_pose(depth_m: float, height_m: float, bottom_z_m: float, tilt_deg: float,
                    new_tilt_deg: float) -> float:
    """換傾角時天雲底面中心的新高度：最高點留在原本的高度，傾斜那一端往下垂（主對話定的掛法）。

    盒子繞本地寬度軸、以底面中心為支點轉；最高點＝底面中心高＋深度一半×|sin|＋厚度×cos。
    傾角沒變就原值交回，不經三角函數來回。
    """
    if new_tilt_deg == tilt_deg:
        return bottom_z_m

    def rise(angle: float) -> float:
        radians = math.radians(angle)
        return depth_m / 2.0 * abs(math.sin(radians)) + height_m * math.cos(radians)

    return bottom_z_m + rise(tilt_deg) - rise(new_tilt_deg)


def check_cloud_tilt(project: Scheme, settings: LayoutSettings, *, stage_one: bool) -> None:
    """天雲傾角建搜尋前就查：搜角度只在第二階段、方案要有天雲；搜角度或方案存的天雲已經斜著，
    天雲深度都要順著聆聽方向（斜的方向跟聆聽方向垂直就是左右歪，兩聲道不對稱，不收）。"""
    clouds = [item for item in project.furniture or () if item.kind == FurnitureKind.CEILING_CLOUD]
    if settings.cloud_tilt_deg is not None:
        if stage_one:
            raise ValueError("天雲角度只在第二階段搜，第一階段不收 cloud_tilt_deg")
        if not clouds:
            raise ValueError("設了天雲角度範圍，但這份方案沒有天雲")
    wall = Wall.from_name(settings.front_wall)
    facing = (1.0, 0.0) if wall.axis() == 0 else (0.0, 1.0)
    for item in clouds:
        assert isinstance(item.placement, RoomPlacement)  # 方案驗證已保證天雲用房間座標。
        if settings.cloud_tilt_deg is None and item.placement.tilt_deg == 0.0:
            continue
        if _depth_along_facing(item.placement.yaw_deg, facing) == 0.0:
            raise ValueError(f"天雲 {item.furniture_id} 的深度方向跟聆聽方向垂直（房間角度 {item.placement.yaw_deg:g} 度），"
                             "前後傾角定不出來；請把天雲轉 90 度")


def to_scheme(project: Scheme, placement: Placement, scheme_id: str, *, cloud_follows: bool = True) -> Scheme:
    """合法後才呼叫：保留場景、用途、聲源、聲道，以及每席的代號／角色／權重／方向。

    家具照專案原樣帶過去；跟著主位走的家具由使用處換算。天雲（每一件 ceiling_cloud）的水平中心照
    `cloud_center_xy` 用候選自己的喇叭與主位重算，高度與角度照方案存的值（#1147）。
    搜天雲角度時（placement.cloud_tilt_deg 不是 None），傾角換成候選的值（靠喇叭那一端往下為正，換成
    盒子的絕對傾角），高度照 `cloud_tilt_pose` 讓最高點不動。
    入選後的移位檢查傳 cloud_follows=False：天雲留在入選方案算好的位置與角度，當成裝好後喇叭擺偏。
    """
    left_id, right_id = speaker_pair_ids(project)
    positions = dict(placement.receivers)
    if positions.keys() != {receiver.receiver_id for receiver in project.receiver_set.points}:
        raise ValueError("placement must preserve project receiver identities")
    points = tuple(receiver.model_dump() | {"position_m": positions[receiver.receiver_id].as_tuple()}
                   for receiver in project.receiver_set.points)
    scheme = Scheme.model_validate(project.model_dump() | {
        "scheme_id": scheme_id,
        "speakers": {left_id: placement.left, right_id: placement.right},
        "receiver_set": ReceiverSet.model_validate({"points": points}),
    })
    if not cloud_follows or not any(item.kind == FurnitureKind.CEILING_CLOUD for item in scheme.furniture or ()):
        return scheme
    x, y = cloud_center_xy(scheme)
    furniture = []
    for item in scheme.furniture or ():
        document = item.model_dump()
        if item.kind == FurnitureKind.CEILING_CLOUD:
            assert isinstance(item.placement, RoomPlacement)  # 方案驗證已保證天雲用房間座標。
            z = item.placement.bottom_center_m[2]
            if placement.cloud_tilt_deg is not None:
                tilt = cloud_tilt_stored(item.placement.yaw_deg, placement.facing, placement.cloud_tilt_deg)
                z = cloud_tilt_pose(item.depth_m, item.height_m, z, item.placement.tilt_deg, tilt)
                document["placement"]["tilt_deg"] = tilt
            document["placement"]["bottom_center_m"] = (x, y, z)
        furniture.append(document)
    return Scheme.model_validate(scheme.model_dump() | {"furniture": furniture})


def _start_spacing_interval(settings: LayoutSettings, listening_factor: float) -> tuple[float, float] | None:
    """固定起點夾角，將三條距離範圍換成間距區間取交集，供選離原間距最近的值。"""
    assert settings.listening_distance_m is not None  # 此路只供三維起點。
    low = max(settings.spacing_m.low, settings.listening_distance_m.low / listening_factor)
    high = min(settings.spacing_m.high, settings.listening_distance_m.high / listening_factor)
    limits = settings.listening_range_m
    if limits is not None:
        height = abs(settings.speaker_height_m - settings.ear_height_m)
        if limits.high <= height:
            return None
        radius_factor = math.hypot(0.5, listening_factor)
        low = max(low, math.sqrt(max(0.0, limits.low ** 2 - height ** 2)) / radius_factor)
        high = min(high, math.sqrt(limits.high ** 2 - height ** 2) / radius_factor)
    if low > high:
        return None
    return low, high


def _listening_factor(angle: float) -> float:
    """60° 保留原本 sqrt(3)/2 的換算，其他角度按正切算。"""
    return math.sqrt(3.0) / 2.0 if angle == 60.0 else 1.0 / (2.0 * math.tan(math.radians(angle / 2.0)))


def _push_endpoint(value: float, low: float, high: float, steps: int) -> float | None:
    """端點從一個最小可表示浮點單位往區間內推；單點交集無處可推，留給實際路線判定。"""
    if low == high or low < value < high or steps == 0:
        return value
    toward = high if value == low else low
    shifted = value + (math.nextafter(value, toward) - value) * steps
    return shifted if low <= shifted <= high else None


def _start_rounding_clear(project: Scheme, settings: LayoutSettings, params: LayoutParams) -> bool:
    """起點自己保證的三條：單位來回仍在搜尋範圍內（取樣器不收範圍外的點）、夾角與耳距不出界。

    入列與試算走同一條捨入鏈；牆面間隙、禁區、座位出房等幾何條件不參與，交給搜尋記原因。
    """
    from aosr.search.constraints import Reason, check

    try:
        room = project.scene.room_m if settings.room_range is not None else None
        unit = unit_from_params(params, settings, room=room, plan=project.scene.plan)
        actual = params_from_unit(unit, settings, project=project)
    except ValueError:
        return False
    own = {Reason.BASE_ANGLE_OUT_OF_RANGE, Reason.LISTENING_DISTANCE_OUT_OF_RANGE}
    return not any(item.reason in own for item in check(project, settings, place(project, settings, actual)))


def _start_candidate(
    settings: LayoutSettings, front: float, original: float, factors: tuple[float, float, float], steps: int,
) -> LayoutParams | None:
    """factors＝(起點比例, 比例下限, 比例上限)；夾角端點的比例與間距各往區間內推 steps 個最小浮點單位。"""
    adjusted = _push_endpoint(*factors, steps)
    if adjusted is None:
        return None
    interval = _start_spacing_interval(settings, adjusted)
    if interval is None:
        return None
    low, high = interval
    spacing = _push_endpoint(min(high, max(low, original)), low, high, steps)
    if spacing is None:
        return None
    return LayoutParams(front, spacing, spacing * adjusted)


def _validated_start(
    project: Scheme, settings: LayoutSettings, front: float, original: float, angle: float,
) -> LayoutParams | None:
    """反推與擺位的兩條捨入鏈不同；三條自保條件驗不過才往內推，次數上限把推移限在捨入尺度。

    三條過了就交回，幾何不合法（例如撞牆面間隙、禁區）由搜尋記成不合法並寫原因；推到上限仍不過回 None。
    """
    factor = _listening_factor(angle)
    limits = settings.base_angle_deg
    factors = (factor, factor, factor)
    if limits is not None:
        factors = (factor, _listening_factor(limits.high), _listening_factor(limits.low))
    for attempt in range(MAX_START_ADJUSTMENTS):
        candidate = _start_candidate(settings, front, original, factors, 0 if attempt == 0 else 2 ** (attempt - 1))
        if candidate is None:
            return None
        if _start_rounding_clear(project, settings, candidate):
            return candidate
    return None


def standard_start(project: Scheme, settings: LayoutSettings) -> LayoutParams | None:
    """第二節第 6 條主對話做法：60° 正三角形僅為起點偏好，範圍外回 None。

    原離前牆＝兩聲學中心中點到**專案方案自己那面前牆**（主位面向的那面）的垂直距離——換牆搜尋時
    也沿用這個距離，起點是「專案原本的擺法換成正三角形」，不是專案喇叭到新那面牆的距離；
    原間距＝兩聲學中心的水平距離；新聆聽距離＝原間距 * sqrt(3) / 2。
    高度仍照專案設定，不以偏好改高度；箱體等硬限制交給搜尋同一條檢查路線判合法性。
    上述為原先的起點做法；以下調整同樣是主對話判斷，設計紙第二節第 6 條只說約 60° 當起點：
    60° 不在專案夾角範圍時選最近的端點；在固定夾角下，聆聽距離＝間距 / (2 tan(夾角 / 2))。
    將間距、水平聆聽距離、含高度差的三維耳距三條範圍取交集，原間距可行就保留，否則夾到
    可行區間內最近的間距。反推與擺位判定的捨入鏈不同，所以起點須經單位參數來回、擺位與
    硬限制檢查；搜尋範圍、夾角、耳距三條因捨入驗不過時，將間距與夾角端點的比例從一個最小
    浮點單位開始向內推，幅度逐次加倍，次數上限把推移限在捨入尺度。三條過了就交回；牆面間隙、
    禁區等幾何不合法不參與推的決定，由搜尋記成第 0 題不合法並寫原因。
    交集為空、原離前牆超出搜尋範圍、或推到上限三條仍不過時回 None。
    """
    facing = project_facing(project)
    axis = 0 if facing[0] != 0.0 else 1
    coordinate = project_midpoint(project)[axis]
    front = coordinate if facing[axis] < 0.0 else project.scene.room_m.length(axis) - coordinate
    left_id, right_id = speaker_pair_ids(project)
    left, right = project.speakers[left_id], project.speakers[right_id]
    angle = 60.0
    if settings.base_angle_deg is not None:
        angle = min(settings.base_angle_deg.high, max(settings.base_angle_deg.low, angle))
    if not settings.front_distance_m.low <= front <= settings.front_distance_m.high:
        return None
    if settings.seat_locked:
        return _locked_start(project, settings, front, angle)
    return _validated_start(project, settings, front, math.hypot(left.x - right.x, left.y - right.y), angle)


def floor_area_m2(room: Room, plan: RoomPlan | None) -> float:
    """地板面積：長方形是長乘寬，有平面時是平面圍出來的面積（牆太短的平面先問 shortfalls，這裡會丟錯）。"""
    if plan is None:
        return room.Lx * room.Ly
    return plan.plan_walls(room).area_m2(plan_limits())


def room_start(project: Scheme, settings: LayoutSettings) -> Mapping[str, float] | None:
    """專案房間（含平面）在外框與房型範圍內且面積夠時，將既有起點加上房間單位座標；來回須逐位保留三邊與六格。"""
    limits = settings.room_range
    if limits is None:
        raise ValueError("room_start 需要 room_range")
    room, plan = project.scene.room_m, project.scene.plan
    edges = dict(zip(ROOM_QUANTITIES, (room.Lx, room.Ly, room.Lz), strict=True))
    if any(not span.low <= edges[name] <= span.high for name, span in _room_spans(settings)):
        return None
    if limits.plan is not None:
        values = dict(zip(PLAN_QUANTITIES, plan_values(plan), strict=True))
        if any(not span.low <= values[name] <= span.high for name, span in _plan_spans(settings)):
            return None
    if limits.min_floor_area_m2 is not None and floor_area_m2(room, plan) < limits.min_floor_area_m2:
        return None
    params = standard_start(project, settings)
    if params is None:
        return None
    unit = unit_from_params(params, settings, room=room, plan=plan)
    restored = room_from_unit(unit, settings, project)
    if (restored.Lx.hex(), restored.Ly.hex(), restored.Lz.hex()) != (room.Lx.hex(), room.Ly.hex(), room.Lz.hex()):
        return None
    if limits.plan is not None:
        back = plan_values(plan_from_unit(unit, settings, project))
        if tuple(value.hex() for value in back) != tuple(float(value).hex() for value in plan_values(plan)):
            return None
    return unit


def _locked_spacing_interval(settings: LayoutSettings, listening: float) -> tuple[float, float] | None:
    """座位固定，夾角與型號三維耳距的範圍轉成間距；不裁搜尋設定。"""
    low, high = settings.spacing_m.low, settings.spacing_m.high
    angle = settings.base_angle_deg
    if angle is not None:
        low = max(low, listening / _listening_factor(angle.low))
        high = min(high, listening / _listening_factor(angle.high))
    limits = settings.listening_range_m
    if limits is not None:
        squared = listening ** 2 + (settings.speaker_height_m - settings.ear_height_m) ** 2
        if squared > limits.high ** 2:
            return None
        low = max(low, 2.0 * math.sqrt(max(0.0, limits.low ** 2 - squared)))
        high = min(high, 2.0 * math.sqrt(max(0.0, limits.high ** 2 - squared)))
    return None if low > high else (low, high)


def _locked_start(project: Scheme, settings: LayoutSettings, front: float, angle: float) -> LayoutParams | None:
    """留原離前牆、推出固定 L，60° 推間距；端點仍只往內推捨入尺度。"""
    listening = derived_listening_distance(project, settings, front)
    if listening <= 0.0:
        return None
    interval = _locked_spacing_interval(settings, listening)
    if interval is None:
        return None
    low, high = interval
    spacing = min(high, max(low, listening / _listening_factor(angle)))
    for attempt in range(MAX_START_ADJUSTMENTS):
        adjusted = _push_endpoint(spacing, low, high, 0 if attempt == 0 else 2 ** (attempt - 1))
        if adjusted is None:
            return None
        params = LayoutParams(front, adjusted, listening)
        if _start_rounding_clear(project, settings, params):
            return params
    return None
