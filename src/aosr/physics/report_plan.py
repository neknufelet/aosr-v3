"""非長方形房間的平面輸入（票 #1403）：方案與報表輸入共用這一份描法，報表那一路才看得到房型。

描法與座標見 :mod:`aosr.geometry.plan_walls`。外框就是報表輸入的 ``room_m``；房高照外框的高，牆一律直立。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aosr.config.room_plan import room_plan_settings
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.shoebox import Room


FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


# 非長方形房間還不收的那一種牆面材料：方案與報表輸入兩個門口同一句。
PLAN_RECTANGLE_ZONES_TEXT = "非長方形房間還不收牆面上的矩形分區（整面一種材料可以）"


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
    along_end_m: float = Field(ge=0.0)
    along_side_m: float = Field(ge=0.0)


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


def plan_shortfall_text(plan: RoomPlan, room: Room) -> str | None:
    """有牆短於最短牆長就回一句人話（逐面列出剩多長）；都夠長回 None。"""
    limits = plan_limits()
    short = plan.plan_walls(room).shortfalls(limits)
    if not short:
        return None
    listed = "、".join(f"{item.wall} 剩 {item.length_m:.3f} m" for item in short)
    return f"房間平面有牆短於 {limits.min_wall_m} m：{listed}"
