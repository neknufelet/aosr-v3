"""單一具體擺法的輸入邊界。"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ModelWrapValidatorHandler, StrictBool, field_validator, model_validator

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.geometry.furniture import FurnitureKind
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics.report_plan import PlanCorner as PlanCorner, PlanSide as PlanSide, RoomPlan as RoomPlan
from aosr.physics.report_plan import (
    effective_plan as effective_plan,
    plan_limits as plan_limits,
    plan_shortfall_text,
    plan_zone_text,
)
from aosr.physics.report_furniture import (
    AbsoluteFurniture, CardinalYaw, FiniteCoordinate, FurnitureRecord, TiltDegrees, calculation_furniture,
    normalized_furniture,
)
from aosr.physics.report_surfaces import (
    RectangleZone, ZonesByWall, normalized_surfaces, validation_content, validate_surface_partition, whole_wall_materials,
)
from aosr.scoring.channel_group import ChannelGroup
from aosr.scoring.receiver_set import ReceiverSet


SCHEME_SCHEMA_VERSION = "aosr.scheme.v1"
# 開門方向只給平面圖畫門弧用（#1830）：內開／外開 × 鉸鏈在畫面左邊／右邊。
# 這四個字只影響顯示，不進任何計算輸入（pair_input_document 只拿 scene）。
DOOR_SWINGS = ("in_left", "in_right", "out_right", "out_left")
DoorSwing = Literal["in_left", "in_right", "out_right", "out_left"]
FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
logger = logging.getLogger(__name__)


class ListenerPlacement(BaseModel):
    """水平位移跟主位走；底面離地是絕對高度，相對直角轉向以聆聽者為基準。"""

    model_config = FROZEN
    forward_m: FiniteCoordinate
    left_m: FiniteCoordinate
    bottom_height_m: FiniteCoordinate
    yaw_deg: CardinalYaw


class RoomPlacement(BaseModel):
    """天雲的底面中心房間座標、絕對直角轉向與前後傾角（傾角 0 不寫出，舊方案逐字不變）。"""

    model_config = FROZEN
    bottom_center_m: tuple[FiniteCoordinate, FiniteCoordinate, FiniteCoordinate]
    yaw_deg: CardinalYaw
    tilt_deg: TiltDegrees = Field(default=0.0, exclude_if=lambda value: value == 0.0)


class FurnitureSpec(FurnitureRecord):
    """一件家具只收一種完整擺法；接觸界線的驗證留給 furniture_layout。"""

    placement: ListenerPlacement | RoomPlacement

    @model_validator(mode="after")
    def placement_matches_kind(self) -> Self:
        if self.kind == FurnitureKind.CEILING_CLOUD:
            if not isinstance(self.placement, RoomPlacement):
                raise ValueError(f"家具 {self.furniture_id}：天雲必須用房間座標")
        elif not isinstance(self.placement, ListenerPlacement):
            raise ValueError(f"家具 {self.furniture_id}：沙發、座椅、茶几、書桌必須跟著主位")
        return self


class Scene(BaseModel):
    """只收報表輸入的共用場景欄；選填 None 等於未給，交給報表模型補預設。"""

    model_config = FROZEN

    room_m: Room
    sound_speed_m_s: float = Field(gt=0.0)
    density_kg_m3: float = Field(gt=0.0)
    impedance_pa_s_per_m_by_wall: dict[str, float] | None = Field(default=None, exclude_if=lambda v: v is None)
    surface_zones_by_wall: ZonesByWall | None = Field(default=None, exclude_if=lambda v: v is None)
    scattering_by_wall: dict[str, float] | None = None
    reflection_order_k: int | None = None
    low_frequency_axis: LowFrequencyAxis | None = None
    plan: RoomPlan | None = Field(default=None, exclude_if=lambda v: v is None)


    @model_validator(mode="wrap")
    @classmethod
    def _normalized_surfaces(cls, value: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        result = handler(normalized_surfaces(value))
        validate_surface_partition(result.room_m, result.surface_zones_by_wall)
        if result.plan is not None:
            short = plan_shortfall_text(result.plan, result.room_m) or plan_zone_text(
                result.plan, result.room_m, result.surface_zones_by_wall)
            if short is not None:
                raise ValueError(short)
        return result

    def require_whole_walls(self) -> None:
        """還沒支援矩形分區的路先叫這一句；任何一面有矩形就丟 RectangleZonesUnsupported。"""
        whole_wall_materials(self.surface_zones_by_wall or {})


def effective_scene_plan(scene: Scene) -> RoomPlan | None:
    """換算成計算用的有效平面（全零平面＋斜牆材料回 None，其餘只留切到的角）；搜尋、梯度與介面共用這支。"""
    return effective_plan(scene.plan, scene.room_m)


def plan_room(scene: Scene) -> bool:
    """這間房在計算上是不是非長方形房間（全零平面＋斜牆材料當長方形，回 False）。"""
    return effective_scene_plan(scene) is not None


class SpeakerCabinet(BaseModel):
    """方案自帶的箱體；聲學中心必填，不讀代表資料、不採箱高一半。

    落地喇叭的箱高與聲學中心都從含底座的整體箱底量起，與代表值同一基準。
    聲學中心左右固定在箱中；深度不含背板，高度可落在底／頂面，照搜尋 Cabinet 的合理性。
    """

    model_config = FROZEN
    width_m: float = Field(gt=0.0)
    depth_m: float = Field(gt=0.0)
    height_m: float = Field(gt=0.0, description="箱高；落地喇叭從含底座的整體箱底量起")
    acoustic_center_behind_front_m: float = Field(ge=0.0, description="從前面板向箱背量起")
    acoustic_center_above_bottom_m: float = Field(
        ge=0.0, description="聲學中心離箱底；落地喇叭從含底座的整體箱底量起，與代表值同一基準")

    @model_validator(mode="after")
    def _center_in_cabinet(self) -> Self:
        if self.acoustic_center_behind_front_m >= self.depth_m:
            raise ValueError("聲學中心必須在箱體背板前方")
        if self.acoustic_center_above_bottom_m > self.height_m:
            raise ValueError("聲學中心不可高過箱體頂面")
        return self


class SpeakerSetup(BaseModel):
    """第七支第四步：每份方案明給類型、擺法、箱體及代表旗標。"""

    model_config = FROZEN
    kind: Literal["bookshelf", "floorstanding"]
    mount: Literal["stand", "desk", "floor"]
    cabinet: SpeakerCabinet
    representative: StrictBool

    @model_validator(mode="after")
    def _mount_matches_kind(self) -> Self:
        if self.kind == "bookshelf" and self.mount not in ("stand", "desk"):
            raise ValueError("書架喇叭只能放腳架或桌面")
        if self.kind == "floorstanding" and self.mount != "floor":
            raise ValueError("落地喇叭只能放地面")
        return self


class Scheme(BaseModel):
    """兩聲道、兩支喇叭與一組座位的已驗擺法。"""

    model_config = FROZEN

    @model_validator(mode="wrap")
    @classmethod
    def _revalidated_content(cls, value: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        return handler(validation_content(value))

    schema_version: Literal["aosr.scheme.v1"]
    scheme_id: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    scene: Scene
    source_model: Literal["product_default", "omnidirectional"]
    speakers: dict[str, Point]
    channel_group: ChannelGroup
    receiver_set: ReceiverSet
    furniture: tuple[FurnitureSpec, ...] | None = None
    speaker_setup: SpeakerSetup | None = Field(default=None, exclude_if=lambda value: value is None)
    # 門的開門方向（#1830）：鍵是「牆名:分區代號」（例：x0:z1），值是 DOOR_SWINGS 之一。
    # 舊方案沒有這一格：照原本畫法（內開、鉸鏈在沿牆座標小的那一頭）。
    door_swings: dict[str, DoorSwing] | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("door_swings")
    @classmethod
    def _door_swing_keys(cls, value: dict[str, DoorSwing] | None) -> dict[str, DoorSwing] | None:
        if value is None:
            return None
        walls = set(Wall.wall_names())
        for key in value:
            wall, _, zone = key.partition(":")
            if wall not in walls or not zone:
                raise ValueError(f"開門方向的鍵要是「牆名:分區代號」，現在是 {key!r}")
        return value

    @field_validator("furniture")
    @classmethod
    def _normalized_furniture(cls, value: tuple[FurnitureSpec, ...] | None) -> tuple[FurnitureSpec, ...] | None:
        return normalized_furniture(value)

    @model_validator(mode="after")
    def _valid_layout(self) -> Self:
        if not self.scheme_id.strip() or not self.purpose.strip():
            raise ValueError("scheme_id 與 purpose 不可為空白")
        group = self.channel_group
        if len(group.channels) != 2 or len(group.comparisons) != 1:
            raise ValueError("方案必須剛好兩個聲道角色與一個比較對")
        used = {channel.speaker_id for channel in group.channels}
        for speaker_id in used - self.speakers.keys():
            raise ValueError(f"聲道組引用不存在的喇叭 {speaker_id}")
        for speaker_id in self.speakers.keys() - used:
            raise ValueError(f"未使用的喇叭 {speaker_id}")
        for speaker_id, point in self.speakers.items():
            self._inside(point, f"喇叭 {speaker_id}")
        for receiver in self.receiver_set.points:
            self._inside(Point(*receiver.position_m), f"座位 {receiver.receiver_id}")
        if self.speaker_setup is not None and self.speaker_setup.mount == "desk":
            tables = sum(item.kind in (FurnitureKind.COFFEE_TABLE, FurnitureKind.DESK) for item in self.furniture or ())
            if tables != 1:
                raise ValueError(f"喇叭放桌面必須剛好一件茶几或書桌，現在有 {tables} 件")
        return self

    def _inside(self, point: Point, name: str) -> None:
        room = self.scene.room_m
        if not all(0.0 <= value <= limit for value, limit in zip(
            point.as_tuple(), (room.Lx, room.Ly, room.Lz), strict=True,
        )):
            raise ValueError(f"{name} 必須在房間閉區間內")


def scheme_from_document(document: object) -> Scheme:
    """從 JSON 形狀驗成方案。"""
    scheme = Scheme.model_validate(document)
    chairs = [item.furniture_id for item in scheme.furniture or () if item.kind == FurnitureKind.CHAIR]
    if chairs:
        logger.warning("方案 %s：座椅不計入（%s）", scheme.scheme_id, "、".join(chairs))
    return scheme


def speaker_pair_ids(project: Scheme) -> tuple[str, str]:
    """左、右聲道各用哪一支喇叭；搜尋與家具換算共用這一份。"""
    roles = {channel.role: channel.speaker_id for channel in project.channel_group.channels}
    if "left" not in roles or "right" not in roles:
        raise ValueError("方案必須有 left 與 right 兩個聲道角色")
    return roles["left"], roles["right"]


def project_midpoint(project: Scheme) -> tuple[float, float]:
    """兩支喇叭的水平中點。"""
    left_id, right_id = speaker_pair_ids(project)
    left, right = project.speakers[left_id], project.speakers[right_id]
    return (left.x + right.x) / 2.0, (left.y + right.y) / 2.0


def project_facing(project: Scheme) -> tuple[float, float]:
    """聆聽者面向＝兩喇叭中點相對主位、水平分量絕對值較大的那一軸（搜尋與家具換算共用）。

    專案方案只拿來定周圍座位與家具要轉幾個直角，不要求座位剛好在中軸上（客戶現況可能不對稱）。
    兩軸一樣大（含都為零）定不出前牆，拒收；比的是大小不是相等，不設容差。
    前方為 f、左方為 (−f_y, f_x)，即面向逆時針轉 90 度。
    """
    mx, my = project_midpoint(project)
    px, py, _ = project.receiver_set.primary.position_m
    dx, dy = mx - px, my - py
    if abs(dx) > abs(dy):
        return (1.0 if dx > 0.0 else -1.0), 0.0
    if abs(dy) > abs(dx):
        return 0.0, (1.0 if dy > 0.0 else -1.0)
    raise ValueError("專案方案的兩喇叭中點相對主位沒有主要方向（x、y 一樣大），定不出前牆")


def absolute_furniture(scheme: Scheme, *, include_chairs: bool = False) -> tuple[AbsoluteFurniture, ...] | None:
    """一份換算規則，所有耳朵採樣點共用主位換算後的場景。

    底面中心＝(主位 x + forward·f_x − left·f_y, 主位 y + forward·f_y + left·f_x, 底面離地)。
    面向基準角：(0,1)→0、(−1,0)→90、(0,−1)→180、(1,0)→270。
    絕對角＝(基準角＋相對角) mod 360；相對 0 度時寬沿聆聽者左右、深沿前後。
    天雲原樣留在房間座標；全部依 furniture_id 排序。圖面可讀回座椅的位置。
    """
    items = scheme.furniture if include_chairs else calculation_furniture(scheme.furniture)
    if items is None:
        return None
    facing = project_facing(scheme) if any(isinstance(item.placement, ListenerPlacement) for item in items) else None
    px, py, _ = scheme.receiver_set.primary.position_m
    absolute = []
    for item in items:
        placement = item.placement
        if isinstance(placement, ListenerPlacement):
            if facing is None:
                raise ValueError("跟著主位的家具缺少面向")
            fx, fy = facing
            bottom = (px + placement.forward_m * fx - placement.left_m * fy,
                      py + placement.forward_m * fy + placement.left_m * fx, placement.bottom_height_m)
            base = {(0.0, 1.0): 0, (-1.0, 0.0): 90, (0.0, -1.0): 180, (1.0, 0.0): 270}[facing]
            yaw = (base + placement.yaw_deg) % 360
            tilt = 0.0
        else:
            bottom, yaw, tilt = placement.bottom_center_m, placement.yaw_deg, placement.tilt_deg
        absolute.append(AbsoluteFurniture.model_validate(item.model_dump(exclude={"placement"}) |
                                                         {"bottom_center_m": bottom, "yaw_deg": yaw, "tilt_deg": tilt}))
    return normalized_furniture(tuple(absolute))


def expected_pairs(scheme: Scheme) -> tuple[tuple[str, str, str], ...]:
    """依宣告順序列出每支喇叭與每個座位的鍵及角色。"""
    return tuple((channel.speaker_id, receiver.receiver_id, channel.role)
                 for channel in scheme.channel_group.channels
                 for receiver in scheme.receiver_set.points)


def pair_input_document(scheme: Scheme, source: Point, receiver: Point,
                        source_model: object) -> dict[str, object]:
    """一對喇叭與座位的報表輸入文件；值是 None 的選填場景欄不放進去，交給報表模型的預設。

    管線組文件與結果檔的自我一致核對都用這一支，規則只有一份。
    """
    # 平面（非長方形，#1403）跟著進報表文件：場景指紋分得出外框一樣、平面不同的兩間房，
    # 報表、路徑表、時間窗都從這一份讀房型；哪幾路收非長方形由 checked_inputs 在門口守。
    document = scheme.scene.model_dump(mode="json", exclude_none=True)
    effective = effective_plan(scheme.scene.plan, scheme.scene.room_m)
    if effective is None:
        document.pop("plan", None)
    else:
        document["plan"] = effective.model_dump(mode="json")
    document["source_m"] = {"x": source.x, "y": source.y, "z": source.z}
    document["receiver_m"] = {"x": receiver.x, "y": receiver.y, "z": receiver.z}
    document["source_model"] = source_model
    furniture = absolute_furniture(scheme)
    if furniture is not None:
        document["furniture"] = [item.model_dump(mode="json") for item in furniture]
    return document


def load_scheme(path: Path) -> Scheme:
    """由呼叫端指定的路徑讀取方案。"""
    with path.open(encoding="utf-8") as handle:
        return scheme_from_document(json.load(handle))
