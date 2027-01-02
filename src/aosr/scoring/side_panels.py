"""固定側反射板（#2013）：方案只存一組左右對稱的設定，計算前展開成左、右兩片鏡像的有厚度盒子。

規格照 Florian 2026-12-17 20:10 定案、指揮 2026-12-18 核准的欄位：

- 固定在房間座標：``front_wall`` 是聆聽者面向的那面牆（必須等於方案面向的牆，方案那一層驗），``axis_m`` 是對稱軸
  （聆聽軸）在房間座標的橫向位置，存死、不跟第二階段候選移動。喇叭或座位偏離房間中線時，兩片到側牆的距離會不同，
  由 :func:`aosr.reporting.furniture_layout.side_panel_wall_clearances` 各自回報。
- ``distance_from_front_wall_m`` 是板中心沿聆聽軸離前牆，``offset_from_axis_m`` 是板中心離對稱軸的橫向距離（左右相同），
  ``center_height_m`` 是板中心離地。
- 寬（沿聆聽軸）、高、厚是板子本身的尺寸；厚度方向就是正面法向。
- ``yaw_deg``：0 度平行側牆、正面法向朝聆聽軸；正值讓正面往聆聽座位那一側偏（背向前牆），負值往喇叭與前牆偏。
  右片對 ``axis_m`` 嚴格鏡像。``tilt_deg``：正值正面朝上仰，沿用盒子繞本地寬度軸轉的機制，以板中心為準換回盒底。
- 面材只准家具材質登記簿裡的 ``wood``（硬質反射）與 ``absorptive_cloud``（吸音），兩種都借天雲的資料，不自造數字。

這一支只做純算術（不匯入家具反射幾何），方案與報表輸入關照樣用它展開。
"""
from __future__ import annotations

import math
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from aosr.geometry.furniture_kinds import FurnitureKind
from aosr.geometry.shoebox import Room
from aosr.geometry.report_furniture import AbsoluteFurniture, FiniteCoordinate, PositiveDimension, finite_number

FrontWall: TypeAlias = Literal["x0", "xL", "y0", "yL"]
PanelMaterial: TypeAlias = Literal["wood", "absorptive_cloud"]
Side: TypeAlias = Literal["left", "right"]
SIDES: tuple[Side, Side] = ("left", "right")
FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

# 面向（聆聽者看向前牆的水平單位向量）對應的前牆；方案面向與這張表互查。
FACING_WALL: dict[tuple[float, float], FrontWall] = {
    (-1.0, 0.0): "x0", (1.0, 0.0): "xL", (0.0, -1.0): "y0", (0.0, 1.0): "yL"}
_WALL_FACING = {wall: facing for facing, wall in FACING_WALL.items()}
# 盒子本地深度軸 (−sin ψ, cos ψ) 指向這四個方向時的直角轉角 ψ。
_DEPTH_YAW = {(0.0, 1.0): 0.0, (-1.0, 0.0): 90.0, (0.0, -1.0): 180.0, (1.0, 0.0): 270.0}
_CARDINAL = {0.0: (1.0, 0.0), 90.0: (0.0, 1.0), 180.0: (-1.0, 0.0), 270.0: (0.0, -1.0)}


def _open_angle(value: object) -> float:
    """絕對值小於 90 度的有限角度；側板轉到 90 度以上正面就背向聆聽軸了。"""
    message = "側板角度必須是絕對值小於 90 度的有限數字"
    try:
        number = finite_number(value)
    except ValueError as exc:
        raise ValueError(message) from exc
    if not -90.0 < number < 90.0:
        raise ValueError(message)
    return number


PanelAngle: TypeAlias = Annotated[float, BeforeValidator(_open_angle)]


class SidePanelPair(BaseModel):
    """一組左右成對的固定側反射板；左右兩片只存這一份，不准填成不對稱。"""

    model_config = FROZEN
    pair_id: str = Field(min_length=1)
    front_wall: FrontWall
    axis_m: FiniteCoordinate
    distance_from_front_wall_m: PositiveDimension
    offset_from_axis_m: PositiveDimension
    center_height_m: PositiveDimension
    width_m: PositiveDimension
    height_m: PositiveDimension
    thickness_m: PositiveDimension
    yaw_deg: PanelAngle = 0.0
    tilt_deg: PanelAngle = 0.0
    material: PanelMaterial

    @field_validator("pair_id")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("側板代號不可為空白")
        return value

    @property
    def panel_ids(self) -> tuple[str, str]:
        """展開後左、右兩片的家具代號。"""
        return f"{self.pair_id}-left", f"{self.pair_id}-right"


def normalized_pairs(value: tuple[SidePanelPair, ...] | None) -> tuple[SidePanelPair, ...] | None:
    """空清單等同省略；代號唯一並排序，宣告順序不成為場景身分。"""
    if not value:
        return None
    ids = [pair.pair_id for pair in value]
    for pair_id in ids:
        if ids.count(pair_id) > 1:
            raise ValueError(f"側板代號不可重複：{pair_id}")
    return tuple(sorted(value, key=lambda pair: pair.pair_id))


def wall_facing(front_wall: FrontWall) -> tuple[float, float]:
    """前牆對應的聆聽者面向。"""
    return _WALL_FACING[front_wall]


def _cosine_sine(yaw: float) -> tuple[float, float]:
    """跟 :class:`aosr.geometry.furniture.FurnitureBox` 同一套：直角查表，其他角度用三角函數。"""
    if yaw in _CARDINAL:
        return _CARDINAL[yaw]
    radians = math.radians(yaw)
    return math.cos(radians), math.sin(radians)


def panel_center(pair: SidePanelPair, room: Room, side: Side) -> tuple[float, float, float]:
    """一片板子中心的房間座標：沿聆聽軸離前牆、離對稱軸各給的距離，左片在聆聽者左手邊。"""
    fx, fy = wall_facing(pair.front_wall)
    left = (-fy, fx)
    along = 0 if fx != 0.0 else 1
    lateral = 1 - along
    front = (0.0 if pair.front_wall.endswith("0") else (room.Lx, room.Ly)[along])
    center = [0.0, 0.0, pair.center_height_m]
    center[along] = front - pair.distance_from_front_wall_m * (fx, fy)[along]
    sign = 1.0 if side == "left" else -1.0
    center[lateral] = pair.axis_m + sign * pair.offset_from_axis_m * left[lateral]
    return center[0], center[1], center[2]


def panel_yaw(pair: SidePanelPair, side: Side) -> float:
    """盒子的絕對轉角 ψ（[0, 360)）：本地 +深度（正面法向）0 度時指向對稱軸，正的側板角度往座位那一側轉。"""
    fx, fy = wall_facing(pair.front_wall)
    sign = 1.0 if side == "left" else -1.0
    normal = (sign * fy + 0.0, -sign * fx + 0.0)  # 左片朝聽者的右手邊（−左向），右片相反；加 0.0 去掉負零
    base = _DEPTH_YAW[normal]
    yaw = (base - sign * pair.yaw_deg) % 360.0
    return 0.0 if yaw == 360.0 else yaw


def expand_pair(pair: SidePanelPair, room: Room) -> tuple[AbsoluteFurniture, AbsoluteFurniture]:
    """展開成（左片, 右片）兩件絕對家具：寬沿聆聽軸、深是板厚、高是板高，底面中心由板中心照傾角換回。"""
    items = []
    for side, panel_id in zip(SIDES, pair.panel_ids, strict=True):
        cx, cy, cz = panel_center(pair, room, side)
        yaw = panel_yaw(pair, side)
        cosine, sine = _cosine_sine(yaw)
        if pair.tilt_deg == 0.0:
            ct, st = 1.0, 0.0
        else:
            tilt = math.radians(pair.tilt_deg)
            ct, st = math.cos(tilt), math.sin(tilt)
        half = pair.height_m / 2.0
        bottom = (cx - half * sine * st, cy + half * cosine * st, cz - half * ct)
        items.append(AbsoluteFurniture(
            furniture_id=panel_id, kind=FurnitureKind.SIDE_PANEL, material=pair.material, width_m=pair.width_m,
            depth_m=pair.thickness_m, height_m=pair.height_m, bottom_center_m=bottom, yaw_deg=yaw,
            tilt_deg=pair.tilt_deg))
    return items[0], items[1]
