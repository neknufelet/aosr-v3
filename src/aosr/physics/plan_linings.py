"""低頻有限元素的貼材（非長方形房間 #2167、長方形房間 #2168）：貼在原牆上的材料佔掉真的厚度，不再只是牆面上的一個阻抗。

只看 :class:`~aosr.materials.construction_models.MountedOnWall` 新貼的那幾層；原牆自己的多層構造、固定阻抗與實測表
照舊是牆面阻抗，不佔房間體積。每塊貼材兩種算法擇一：

- **體積**：每一層都是棉、空腔或布。棉用等效流體的係數、空腔用空氣，側邊直接露在房間空氣裡（裸棉），空腔裡沒有隔板；
  布是零厚度的壓力跳躍面（:class:`LiningSheet`），蓋在外面或夾在中間都一樣，後面的棉與空腔照舊是體積；背後那片牆套
  原牆自己的阻抗，直接貼著原牆的布併進這一格。
- **挖掉**（``piston``）：有一層是板、微孔板、圓孔板、長縫板或黏住薄板的背襯（這些沒有體積模型）。整塊從房間裡拿掉，
  前表面直接套「整塊的垂直入射表面阻抗」，露出來的側邊是硬的，等於把房間縮到貼材表面。

單一方案（``three_lane_report_plan``、長方形房間 ``three_lane_report_batch``）與分片（``_fem_slices_core``）都從這一支取，
資料才會同源。這一支不匯入
圖層材料那一支（它帶晚期吸音）：只改晚期一族不准換有限元素身分（#1453 回頭審）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from aosr.geometry.plan_walls import CORNERS, PlanFrame
from aosr.geometry.plan_zones import plan_wall_of, zone_layer, zone_of
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial, layer_depth_m
from aosr.physics.plan_corner_impedances import LayerImpedance, own_normal_impedance
from aosr.geometry.report_surfaces import RectangleZone, ZonesByWall
from aosr.physics.wall_surfaces import SheetRow, lining_volume_rows

Row = tuple[complex, ...]
MediumKind = Literal["air", "fluid", "piston"]


class _HasMaterial(Protocol):
    """自己帶材料的一格：斜牆整面那一格。"""

    @property
    def material(self) -> SurfaceMaterial: ...


class _ZoneMaterial(_HasMaterial, Protocol):
    """自己帶材料的一區。"""

    @property
    def id(self) -> str: ...


@dataclass(frozen=True)
class LiningLayer:
    """一塊貼材的一層：離牆多深到多深、是哪一種介質。

    ``fluid``（棉）帶整條頻率軸的剛度係數（法向與切向同一列）與壓縮係數；``air``（空腔）跟房間同一種空氣、
    ``piston``（沒有體積模型、整塊挖掉）不在網格裡，兩列都留空。
    """

    start_m: float
    end_m: float
    kind: MediumKind
    stiffness: Row = ()
    mass: Row = ()


@dataclass(frozen=True)
class LiningSheet:
    """貼材裡的一片布：離牆多深、整條頻率軸的壓力跳躍阻抗（同一個深度疊了好幾片就是加起來）。"""

    depth_m: float
    impedance: Row


@dataclass(frozen=True)
class PlanLining:
    """一塊貼材：由牆往房間的各層、原牆自己的阻抗列、這塊貼材的 ``face``，與裡面或表面的布。

    ``face`` 是網格上叫這塊貼材圖層名的那一片要套的阻抗列：照體積算的是背後的牆，挖掉的是它的前表面。
    """

    layers: tuple[LiningLayer, ...]
    wall: Row
    face: Row
    sheets: tuple[LiningSheet, ...] = ()

    def ends_m(self) -> tuple[float, ...]:
        return tuple(layer.end_m for layer in self.layers)

    def carved(self) -> bool:
        """沒有體積模型、整塊從房間裡挖掉的貼材。"""
        return any(layer.kind == "piston" for layer in self.layers)


def _row(value: LayerImpedance, count: int, label: str) -> Row:
    if value is None:
        raise ValueError(f"{label}：貼材背後的原牆不能是剛性牆")
    return value if isinstance(value, tuple) else (complex(value),) * count


def plan_lining(material: SurfaceMaterial | None, frequencies_hz: tuple[float, ...], *, density_kg_m3: float,
                sound_speed_m_s: float, label: str) -> PlanLining | None:
    """一種材料佔的體積；不是貼在原牆上的材料、或貼材總深是零（只有布或沒填板厚的板）回 None，照舊只套牆面阻抗。"""
    if not isinstance(material, MountedOnWall):
        return None
    depths = [layer_depth_m(layer) for layer in reversed(material.layers)]  # 材料寫房間側 → 牆體側，這裡由牆往房間
    if not math.fsum(depths) > 0.0:
        return None

    def impedance(item: SurfaceMaterial) -> Row:
        return _row(own_normal_impedance(item, frequencies_hz, density_kg_m3=density_kg_m3,
                                         sound_speed_m_s=sound_speed_m_s, label=label)[0], len(frequencies_hz), label)

    wall = impedance(material.wall)
    try:
        rows = lining_volume_rows(material, frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    except ValueError as exc:
        raise ValueError(f"{label}：{exc}") from exc
    ends = [math.fsum(depths[:count]) for count in range(1, len(depths) + 1)]
    if rows is None:
        return PlanLining((LiningLayer(0.0, ends[-1], "piston"),), wall, impedance(material))
    layers: list[LiningLayer] = []
    sheets: dict[float, Row] = {}
    for start, end, layer, row in zip([0.0, *ends], ends, reversed(material.layers), reversed(rows), strict=False):
        if isinstance(row, SheetRow):
            sheets[end] = tuple(a + b for a, b in zip(sheets.get(end, (0j,) * len(row.impedance)), row.impedance, strict=True))
        elif layer.kind == "air":
            layers.append(LiningLayer(start, end, "air"))
        elif row.normal != row.tangential:
            raise ValueError(f"{label}：法向與切向係數不同的棉還不收")
        else:
            layers.append(LiningLayer(start, end, "fluid", row.normal, row.mass))
    behind = sheets.pop(0.0, None)
    face = wall if behind is None else tuple(z + sheet for z, sheet in zip(wall, behind, strict=True))
    return PlanLining(tuple(layers), wall, face, tuple(LiningSheet(depth, row) for depth, row in sorted(sheets.items())))


def plan_linings(*, walls: Mapping[str, SurfaceMaterial | None], zones: Mapping[str, Sequence[_ZoneMaterial]],
                 corner_materials: Mapping[str, _HasMaterial], corner_zones: Mapping[str, Sequence[_ZoneMaterial]],
                 frequencies_hz: tuple[float, ...], density_kg_m3: float, sound_speed_m_s: float) -> dict[str, PlanLining]:
    """整間房的貼材，鍵是材料寫在哪裡（照字母序）：外框牆名、「外框牆名.區代號」、角名、「角名.區代號」。

    ``walls`` 是整面一種材料的外框牆，``zones`` 是分了區的外框牆（兩邊不重複）；``corner_materials`` 只放真的切出來的角。
    同一種材料只算一次。沒有任何貼材就是空的，呼叫端照沒貼材的路走。
    """
    found: dict[str, tuple[SurfaceMaterial | None, str]] = {
        name: (material, name) for name, material in walls.items() if name not in zones}
    found.update({corner: (item.material, corner) for corner, item in corner_materials.items()})
    for name, cells in (*zones.items(), *corner_zones.items()):
        found.update({zone_layer(name, cell.id): (cell.material, f"{name} 分區 {cell.id}") for cell in cells})
    solved: dict[SurfaceMaterial, PlanLining | None] = {}
    linings: dict[str, PlanLining] = {}
    for address, (material, label) in sorted(found.items()):
        if not isinstance(material, MountedOnWall):
            continue
        if material not in solved:
            solved[material] = plan_lining(material, frequencies_hz, density_kg_m3=density_kg_m3,
                                           sound_speed_m_s=sound_speed_m_s, label=label)
        lining = solved[material]
        if lining is not None:
            linings[address] = lining
    return linings


def room_linings(materials_by_wall: Mapping[Wall, SurfaceMaterial | None], surface_zones_by_wall: ZonesByWall | None, *,
                 frequencies_hz: tuple[float, ...], density_kg_m3: float, sound_speed_m_s: float,
                 corner_materials: Mapping[str, _HasMaterial] | None = None,
                 corner_zones: Mapping[str, Sequence[_ZoneMaterial]] | None = None) -> dict[str, PlanLining]:
    """:func:`plan_linings`，材料照驗過的方案那種寫法給：六面各一種材料，加上「牆名 → 分區」（整面一區的當整面）。
    長方形房間的報表與兩種房型的分片都走這一支（#2168）；斜牆那兩格長方形房間沒有。"""
    walls = {wall.wall_name(): material for wall, material in materials_by_wall.items()}
    zones: dict[str, tuple[RectangleZone, ...]] = {}
    for name, cells in (surface_zones_by_wall or {}).items():
        rectangles = tuple(cell for cell in cells if isinstance(cell, RectangleZone))
        if rectangles:
            zones[name] = rectangles
        else:
            walls[name] = cells[0].material
    return plan_linings(walls=walls, zones=zones, corner_materials=corner_materials or {}, corner_zones=corner_zones or {},
                        frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)


def lining_address(layer: str, frame: PlanFrame, own_layers: Mapping[str, object]) -> str:
    """房間殼一個圖層的材料寫在哪裡（:func:`plan_linings` 的鍵）；跟阻抗同一套規則：斜牆自己給了材料或分了區就看
    它自己那一格，沒給的跟它那一側的側牆（貼材也一起跟，厚度照斜牆自己的法線長）；其餘照外框那一面。
    ``own_layers`` 是自己給了阻抗的圖層。"""
    wall, zone = plan_wall_of(layer), zone_of(layer)
    if wall in CORNERS and (zone is not None or layer in own_layers):
        return layer
    box = frame.box_wall(wall)
    return box if zone is None else zone_layer(box, zone)
