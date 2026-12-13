"""非長方形房間的平面輸入（票 #1403）：方案與報表輸入共用這一份描法，報表那一路才看得到房型。

描法與座標見 :mod:`aosr.geometry.plan_walls`。外框就是報表輸入的 ``room_m``；房高照外框的高，牆一律直立。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.room_plan import room_input_bounds, room_plan_settings
from aosr.geometry.plan_walls import CORNERS, CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.shoebox import Room
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.scattering import MaterialScattering


FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)



def plan_limits() -> PlanLimits:
    """產品設定裡的平面界線（最短牆長與長度容差），平面描法每一處都拿這一份。"""
    settings = room_plan_settings()
    return PlanLimits(settings.min_wall_m, settings.length_tolerance_m)


class PlanSide(BaseModel):
    """一面側牆：前端、後端各從外框往內推多少（m）。"""

    model_config = FROZEN
    front_inset_m: float = Field(ge=0.0)
    back_inset_m: float = Field(ge=0.0)


class PlanCorner(BaseModel):
    """一個角的斜牆：從真轉角沿前（後）牆量多少、沿側牆量多少（m）；兩個都是零就是沒切。"""

    model_config = FROZEN
    along_end_m: float = Field(ge=0.0, json_schema_extra={"maximum": room_input_bounds().max_length_m})
    along_side_m: float = Field(ge=0.0, json_schema_extra={"maximum": room_input_bounds().max_length_m})


CornerName = Literal["front_left", "front_right", "back_left", "back_right"]


class PlanCornerMaterial(BaseModel):
    """一面斜牆自己的初始材質（KKT 11-30 選「每面斜牆自己選」）：跟牆面「整面一區」同一型，只是不寫 ``area``。

    沒給的角跟它那一側的側牆同一種材質與散射。
    """

    model_config = FROZEN
    material: SurfaceMaterial = Field(description="這面斜牆的材料：構造、固定阻抗或實測")
    scattering: MaterialScattering | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="這面斜牆的散射係數；不給就照側牆那一格")


# 角名對斜牆材質（引擎各處收這一型；RoomPlan 那一格是它的 dict）。
CornerMaterials = Mapping[CornerName, PlanCornerMaterial]


class RoomPlan(BaseModel):
    """非長方形房間的平面：外框是哪一個 ``room_m``、前牆是它的哪一面，加上八面牆怎麼推。"""

    model_config = FROZEN
    front_wall: Literal["x0", "xL", "y0", "yL"]
    left: PlanSide
    right: PlanSide
    front_left: PlanCorner
    front_right: PlanCorner
    back_left: PlanCorner
    back_right: PlanCorner
    corner_materials: dict[CornerName, PlanCornerMaterial] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="有切到的斜牆各自的材質（#1403 第四刀 a2）；沒給的角跟它那一側的側牆一樣")

    def frame(self, room: Room) -> PlanFrame:
        return PlanFrame(self.front_wall, room)

    def plan_walls(self, room: Room) -> PlanWalls:
        """換成平面框裡的幾何；外框的前後長、左右寬照前牆是哪一面取。"""
        depth, width = self.frame(room).depth_width()

        def side(item: PlanSide) -> SideWall:
            return SideWall(item.front_inset_m, item.back_inset_m)

        def corner(item: PlanCorner) -> CornerCut:
            return CornerCut(item.along_end_m, item.along_side_m)

        return PlanWalls(depth, width, side(self.left), side(self.right),
                         (corner(self.front_left), corner(self.front_right),
                          corner(self.back_left), corner(self.back_right)))


def plan_zone_text(plan: RoomPlan, room: Room, zones_by_wall: Mapping[str, Sequence[object]] | None) -> str | None:
    """非長方形房間牆面上的矩形分區（第四刀 d）不合法就回一句人話，都沒事回 None。

    一條：側牆分了區，那一側切出來的斜牆要自己給材質
    （斜牆不切分區，跟側牆同一種就說不出是哪一區的，網頁照 01 頁的初始材質寫進 ``corner_materials``）。
    """
    rectangles = {wall: cells for wall, cells in (zones_by_wall or {}).items()
                  if any(getattr(cell, "area", None) == "rectangle" for cell in cells)}
    if not rectangles:
        return None
    limits, frame = plan_limits(), plan.frame(room)
    cut = {edge.wall for edge in plan.plan_walls(room).edges(limits)} & set(CORNERS)
    own = set(plan.corner_materials or {})
    missing = sorted(corner for corner in cut if frame.box_wall(corner) in rectangles and corner not in own)
    if missing:
        return f"側牆分了區，那一側切出來的斜牆要自己給材質（corner_materials）：{'、'.join(missing)}"
    return None


def room_dimension_text(room: Room) -> str | None:
    """外框三軸必須在輸入範圍內，含端點。"""
    bounds = room_input_bounds()
    if not all(bounds.min_dimension_m <= length <= bounds.max_length_m for length in (room.Lx, room.Ly, room.Lz)):
        return f"房間長、寬、高都必須在 {bounds.min_dimension_m:g} 到 {bounds.max_length_m:g} 公尺之間（含兩端）"
    return None


def plan_input_text(plan: RoomPlan, room: Room) -> str | None:
    """輸入時先查切角長度，再檢查建出的牆段。"""

    maximum = room_input_bounds().max_length_m
    corners = (plan.front_left, plan.front_right, plan.back_left, plan.back_right)
    if any(max(corner.along_end_m, corner.along_side_m) > maximum for corner in corners):
        return f"切角的兩段長度都不得超過 {maximum:g} 公尺"
    limits = plan_limits()
    walls = plan.plan_walls(room)
    short = walls.shortfalls(limits)
    if short:
        listed = "、".join(f"{item.wall} 剩 {item.length_m:.3f} m" for item in short)
        return f"房間平面有牆短於 {limits.min_wall_m} m：{listed}"
    if any(edge.length_m() > maximum for edge in walls.edges(limits)):
        return f"每段牆的長度都不得超過 {maximum:g} 公尺"
    return None


def effective_plan(plan: RoomPlan | None, room: Room) -> RoomPlan | None:
    """換算成計算用的平面：沒有側牆內推、沒有任何一個角真的被切、而且 ``corner_materials`` 不是空的時當成沒有平面
    （回 None）；沒帶斜牆材質的全零平面照舊走平面那一路；其餘只留真的切到的角的 ``corner_materials``，沒切到的角一律略過。
    有牆太短時原樣交回給驗證擋。"""
    if plan is None or not plan.corner_materials:
        return plan
    limits = plan_limits()
    walls = plan.plan_walls(room)
    if walls.shortfalls(limits):
        return plan
    cut = {edge.wall for edge in walls.edges(limits)} & set(CORNERS)
    no_inset = (
        plan.left.front_inset_m == 0.0
        and plan.left.back_inset_m == 0.0
        and plan.right.front_inset_m == 0.0
        and plan.right.back_inset_m == 0.0
    )
    if no_inset and not cut:
        return None
    kept = {corner: item for corner, item in plan.corner_materials.items() if corner in cut}
    if kept == plan.corner_materials:
        return plan
    return plan.model_copy(update={"corner_materials": kept or None})
