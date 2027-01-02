"""非長方形房間的平面輸入（票 #1403）：方案與報表輸入共用這一份描法，報表那一路才看得到房型。

描法與座標見 :mod:`aosr.geometry.plan_walls`。外框就是報表輸入的 ``room_m``；房高照外框的高，牆一律直立。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aosr.config.paths import config_path
from aosr.config.room_plan import room_input_bounds, room_plan_settings
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry.plan_walls import CORNERS, CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import corner_partition_problem, corner_weld_problem
from aosr.geometry.shoebox import Room
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.geometry.report_surfaces import RectangleZone


FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)



def plan_limits() -> PlanLimits:
    """產品設定裡的平面界線（最短牆長與長度容差），平面描法每一處都拿這一份。"""
    settings = room_plan_settings()
    return PlanLimits(settings.min_wall_m, settings.length_tolerance_m)


def shell_snap_m() -> float:
    """斜牆分區造殼時的併線距離：網格焊接距離（``room_shell_import.toml``）與平面長度容差較大的那個，
    同 :func:`~aosr.geometry.plan_zones.zoned_room_shell` 收到 ``snap_m=weld_m`` 時用的那一個（#2026 R1 第 3 條）。"""
    weld_m = load_room_shell_import_settings(config_path("room_shell_import.toml")).weld_m
    return max(plan_limits().tolerance_m, weld_m)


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
# 角名對斜牆分區（#2026）：u 從前牆或後牆那一端沿斜牆量到側牆那一端（0 到斜牆寬），v 是離地高（0 到房高）。
CornerZones = Mapping[CornerName, Sequence[RectangleZone]]
CORNER_ZONES_TEXT = ("切出來的斜牆分區（#2026）：角名對一組蓋滿整面、互不重疊的矩形；u 從前牆或後牆那一端沿斜牆量到"
                     "側牆那一端（0 到斜牆寬），v 是離地高（0 到房高）；同一角不能同時給 corner_materials")


def ordered_corner_zones(zones: CornerZones | None) -> tuple[tuple[str, tuple[RectangleZone, ...]], ...]:
    """斜牆分區照 CORNERS 的次序（前左、前右、後左、後右），每一角的區照方案寫的次序。"""
    given = {str(corner): tuple(cells) for corner, cells in (zones or {}).items()}
    return tuple((corner, given[corner]) for corner in CORNERS if corner in given)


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
    corner_zones: dict[CornerName, tuple[RectangleZone, ...]] | None = Field(
        default=None, exclude_if=lambda value: value is None, description=CORNER_ZONES_TEXT)

    @field_validator("corner_zones")
    @classmethod
    def _empty_corner_zones_is_none(cls, value: dict[CornerName, tuple[RectangleZone, ...]] | None,
                                    ) -> dict[CornerName, tuple[RectangleZone, ...]] | None:
        """手填空的 ``{}`` 等於沒給（#2026 R1）：JSON 不留這一格，替身槽位與指紋跟沒給的方案相同。"""
        return value or None

    @model_validator(mode="after")
    def _corner_zones_shape(self) -> Self:
        """只看分區本身的那幾條（蓋滿與越界要房間尺寸，見 :func:`plan_zone_text`）：每角至少一區、代號不重複、
        同一角不准同時給整面材質與分區。"""
        for corner, cells in (self.corner_zones or {}).items():
            if not cells:
                raise ValueError(f"斜牆 {corner} 的分區清單不能是空的")
            ids = [cell.id for cell in cells]
            if len(set(ids)) != len(ids):
                raise ValueError(f"斜牆 {corner} 分區代號重複：{'、'.join(sorted({i for i in ids if ids.count(i) > 1}))}")
        both = sorted(set(self.corner_zones or {}) & set(self.corner_materials or {}))
        if both:
            raise ValueError(f"斜牆不能同時給整面材質（corner_materials）與分區（corner_zones）：{'、'.join(both)}")
        return self

    def own_corner_materials(self) -> tuple[SurfaceMaterial, ...]:
        """斜牆自己給的全部材料（能力表分類用）：整面那幾格照字典次序，接著分區的每一區（角照 CORNERS、區照方案）。"""
        return (*(item.material for item in (self.corner_materials or {}).values()),
                *(cell.material for _corner, cells in ordered_corner_zones(self.corner_zones) for cell in cells))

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

    兩條：側牆分了區，那一側切出來的斜牆要自己給材質（整面 ``corner_materials`` 或分區 ``corner_zones``；
    跟側牆同一種就說不出是哪一區的，網頁照 01 頁的初始材質寫進 ``corner_materials``）；
    斜牆自己的分區（#2026，:func:`corner_zone_text`）要在真的切出來的角上，而且剛好蓋滿那一面斜牆。
    """
    zoned_corners = corner_zone_text(plan, room)
    if zoned_corners is not None:
        return zoned_corners
    rectangles = {wall: cells for wall, cells in (zones_by_wall or {}).items()
                  if any(getattr(cell, "area", None) == "rectangle" for cell in cells)}
    if not rectangles:
        return None
    limits, frame = plan_limits(), plan.frame(room)
    cut = {edge.wall for edge in plan.plan_walls(room).edges(limits)} & set(CORNERS)
    own = set(plan.corner_materials or {}) | set(plan.corner_zones or {})
    missing = sorted(corner for corner in cut if frame.box_wall(corner) in rectangles and corner not in own)
    if missing:
        return f"側牆分了區，那一側切出來的斜牆要自己給材質（corner_materials）：{'、'.join(missing)}"
    return None


def corner_widths(plan: RoomPlan, room: Room) -> dict[str, float]:
    """真的切出來的每一面斜牆的寬（平面上那一段牆的長度，公尺），照 CORNERS 排；牆太短建不起來的平面回空的。"""
    limits = plan_limits()
    walls = plan.plan_walls(room)
    if walls.shortfalls(limits):
        return {}
    lengths = {edge.wall: edge.length_m() for edge in walls.edges(limits)}
    return {corner: lengths[corner] for corner in CORNERS if corner in lengths}


def corner_zone_text(plan: RoomPlan, room: Room) -> str | None:
    """斜牆分區（#2026）不合法就回一句人話：角沒真的切出來（斜邊短於最短牆長也算沒切）不能分區；每一角的分區要
    剛好蓋滿 0 到斜牆寬 × 0 到房高、互不重疊、不越界。斜牆寬是平面算出來的浮點數，外緣跟兩端差不到平面長度容差就算貼齊。
    造殼時會被併掉的窄區（區界彼此或離兩端不到網格焊接距離的兩倍）也擋，見 :func:`shell_snap_m`。"""
    zones = plan.corner_zones or {}
    if not zones:
        return None
    widths = corner_widths(plan, room)
    uncut = [corner for corner in CORNERS if corner in zones and corner not in widths]
    if uncut:
        return f"這幾面斜牆沒有真的切出來（沒切或斜邊短於最短牆長），不能分區（corner_zones）：{'、'.join(uncut)}"
    tolerance = plan_limits().tolerance_m
    snap = shell_snap_m()
    for corner, cells in ordered_corner_zones(zones):
        # 蓋滿之後再看造殼會不會併掉哪一區（#2026 R1 第 3 條）：跟造殼同一支判定、同一個焊接距離。
        problem = (corner_partition_problem(corner, cells, widths[corner], room.Lz, tolerance)
                   or corner_weld_problem(corner, cells, widths[corner], room.Lz, snap))
        if problem is not None:
            return problem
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
    有牆太短時原樣交回給驗證擋。斜牆分區（``corner_zones``）原樣保留：分在沒切的角上由驗證（:func:`corner_zone_text`）
    擋下，這裡不悄悄拿掉。"""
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
