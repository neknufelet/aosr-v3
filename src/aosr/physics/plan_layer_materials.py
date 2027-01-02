"""非長方形房間每個圖層的材料（票 #1403 第四刀 a2）：外框六面各一種，切出來的斜牆可以自己給（``corner_materials``）。

沒給的斜牆跟它那一側的側牆同一種材料與散射（:meth:`~aosr.geometry.plan_walls.PlanFrame.box_wall`），所以不給這一格時
每一個數都跟第四刀 a 逐位相同。斜牆自己的材料借用六面的求值函式：那一面以外填剛性（不求值），只取那一面的結果，
長方體那一路一行都不動。

牆面上的矩形分區（第四刀 d）：照分區切出來的子圖層（「平面牆名.區代號」）也是「自己給」的那一種，材料與散射照那一區。
斜牆分區（#2026）：「角名.區代號」子圖層照那一角自己的分區取（不是它那一側側牆的分區，兩邊區代號可以同名）；
沒給散射的區跟它那一側側牆那一格，同沒分區的斜牆。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from aosr.geometry.plan_walls import CORNERS, PlanFrame
from aosr.geometry.plan_zones import plan_wall_of, zone_of
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstructionNote, SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.physics.plan_corner_impedances import CARRIER, LayerImpedance, own_normal_impedance, renamed
from aosr.geometry.report_plan import CornerMaterials, PlanCornerMaterial
from aosr.geometry.report_surfaces import RectangleZone, WallScattering, ZonesByWall
from aosr.physics.shell_bounce_impedance import BounceSurfaces
from aosr.physics.three_lane_report_materials import _scattering_by_name
from aosr.physics.wall_surfaces import merge_construction_notes, wall_normal_impedances, wall_surface_response

_CARRIER = CARRIER


class OwnMaterial(Protocol):
    """一個圖層自己給的材料：斜牆的 :class:`PlanCornerMaterial`，或分區的 :class:`RectangleZone`。"""

    @property
    def material(self) -> SurfaceMaterial: ...
    @property
    def scattering(self) -> MaterialScattering | None: ...


@dataclass(frozen=True)
class PlanLayerMaterials:
    """每個圖層的材料來源：外框那一面（``box_wall``），或斜牆自己給的那一格（``own``）。"""

    box_wall: dict[str, Wall]
    own: dict[str, OwnMaterial]

    @classmethod
    def of(cls, frame: PlanFrame, layers: Sequence[str], corner_materials: CornerMaterials | None,
           zones: Mapping[str, Sequence[RectangleZone]] | None = None,
           corner_zones: Mapping[str, Sequence[RectangleZone]] | None = None) -> PlanLayerMaterials:
        """``zones`` 是外框牆名對那一面的矩形分區（只放有矩形的那幾面）；子圖層照區代號取那一區。
        ``corner_zones``（#2026）是角名對那一面斜牆自己的分區；「角名.區代號」子圖層照它取。"""
        given: dict[str, OwnMaterial] = {str(name): value for name, value in (corner_materials or {}).items()}
        if not set(given) <= set(CORNERS):
            raise ValueError(f"斜牆材質只收四個角名，拿到 {sorted(set(given) - set(CORNERS))}")
        if not set(corner_zones or {}) <= set(CORNERS):
            raise ValueError(f"斜牆分區只收四個角名，拿到 {sorted(set(corner_zones or {}) - set(CORNERS))}")
        layer_set = set(layers)
        given = {name: value for name, value in given.items() if name in layer_set}
        box = {layer: Wall.from_name(frame.box_wall(plan_wall_of(layer))) for layer in layers}
        cells = {wall: {cell.id: cell for cell in items} for wall, items in (zones or {}).items()}
        corner_cells = {corner: {cell.id: cell for cell in items} for corner, items in (corner_zones or {}).items()}
        for layer in layers:
            zone, wall = zone_of(layer), plan_wall_of(layer)
            if zone is not None and wall in CORNERS:
                if zone not in corner_cells.get(wall, {}):
                    raise ValueError(f"{layer} 是斜牆分區的子圖層，但斜牆 {wall} 沒有 {zone} 這一區")
                given[layer] = corner_cells[wall][zone]
            elif zone is not None:
                given[layer] = cells[box[layer].wall_name()][zone]
            elif wall in corner_cells:
                raise ValueError(f"斜牆 {wall} 分了區，網格裡卻有整面那一層")
            elif box[layer].wall_name() in cells and layer not in given:
                raise ValueError(f"{layer} 在分了區的那一面外框牆上，要自己給材質")
        return cls(box, {layer: given[layer] for layer in layers if layer in given})

    def _note_key(self, layer: str) -> str:
        """構造註記記在哪個名下：外框牆分區的子圖層併回外框那一面（同長方體那一路）；整面斜牆記在角名下；
        斜牆分區（#2026）每一區記在自己的子圖層名「角名.區代號」下，同它的實測接縫：兩區各用不同實測表時，
        補值頻點不併成一面斜牆、命令列照這個名字查得到那一區的表（審查 R1 第 1 條）。"""
        if plan_wall_of(layer) in CORNERS:
            return layer
        return self.box_wall[layer].wall_name() if zone_of(layer) is not None else layer

    def _label(self, layer: str) -> str:
        """錯誤訊息裡的名字：分區寫成「外框牆 分區 代號」（同長方體那一路）或「角名 分區 代號」，其餘照圖層名。"""
        zone, wall = zone_of(layer), plan_wall_of(layer)
        if zone is None:
            return layer
        return f"{wall if wall in CORNERS else self.box_wall[layer].wall_name()} 分區 {zone}"

    def used_walls(self) -> frozenset[Wall]:
        """真的有圖層照外框那一面取材料的那幾面（分了區的牆與只剩斜牆自己給的不算）。"""
        return frozenset(wall for layer, wall in self.box_wall.items() if layer not in self.own)

    def _evaluated(self, materials_by_wall: Mapping[Wall, SurfaceMaterial]) -> dict[Wall, SurfaceMaterial]:
        """六面一起求值時，沒有圖層照外框取材料的那幾面（分了區的牆只是墊位）改墊一個真的會用到的材料：
        墊位以前是那一面第一區的材料，那一區整塊裁到平面外時，它的材料錯了就讓整面報錯、而且報成整面牆（#1454 回頭審）。
        用到的那幾面照舊，數字逐位不變。"""
        used = self.used_walls()
        stand_in = next((materials_by_wall[wall] for wall in Wall.all() if wall in used), None)
        if stand_in is None:
            stand_in = next(iter(self.own.values())).material
        return {wall: materials_by_wall[wall] if wall in used else stand_in for wall in Wall.all()}

    def normal_impedances(self, materials_by_wall: Mapping[Wall, SurfaceMaterial], frequencies_hz: tuple[float, ...], *,
                          density_kg_m3: float, sound_speed_m_s: float,
                          notes: dict[str, tuple[ConstructionNote, ...]] | None = None) -> dict[str, LayerImpedance]:
        """每個圖層的垂直入射阻抗 Z(f,0°)；六面照舊一次求完，斜牆自己的材料各求一次。"""
        wall_notes: dict[Wall, tuple[ConstructionNote, ...]] = {}
        walls = wall_normal_impedances(self._evaluated(materials_by_wall), frequencies_hz, density_kg_m3=density_kg_m3,
                                       sound_speed_m_s=sound_speed_m_s, notes_by_wall=wall_notes)
        own = self.own_normal_impedances(frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
                                         notes=notes)
        rows: dict[str, LayerImpedance] = {}
        for layer, wall in self.box_wall.items():
            if layer in own:
                rows[layer] = own[layer]
            else:
                rows[layer] = walls[wall]
                _merge(notes, wall.wall_name(), wall_notes.get(wall, ()))
        return rows

    def bounce_surfaces(self, materials_by_wall: Mapping[Wall, SurfaceMaterial], *, density_kg_m3: float,
                        sound_speed_m_s: float) -> BounceSurfaces:
        """每個圖層的材料本身（鏡像法每一次反彈照入射角求阻抗用，#2077）；圖層次序就是建這一份時給的次序。"""
        layers = tuple(self.box_wall)
        return BounceSurfaces(
            layers, tuple(self.own[layer].material if layer in self.own else materials_by_wall[self.box_wall[layer]]
                          for layer in layers),
            tuple(self._label(layer) if layer in self.own else self.box_wall[layer].wall_name() for layer in layers),
            density_kg_m3, sound_speed_m_s)

    def own_normal_impedances(self, frequencies_hz: tuple[float, ...], *, density_kg_m3: float, sound_speed_m_s: float,
                              notes: dict[str, tuple[ConstructionNote, ...]] | None = None) -> dict[str, LayerImpedance]:
        """只求斜牆自己給的那幾格（有限元素那一路六面另外照舊求）。"""
        rows: dict[str, LayerImpedance] = {}
        for layer, item in self.own.items():
            rows[layer], own_notes = own_normal_impedance(item.material, frequencies_hz, density_kg_m3=density_kg_m3,
                                                          sound_speed_m_s=sound_speed_m_s, label=self._label(layer))
            _merge(notes, self._note_key(layer), own_notes)
        return rows

    def random_absorption(self, materials_by_wall: Mapping[Wall, SurfaceMaterial], frequencies_hz: tuple[float, ...], *,
                          density_kg_m3: float, sound_speed_m_s: float,
                          notes: dict[str, tuple[ConstructionNote, ...]] | None = None) -> dict[str, tuple[float, ...]]:
        """每個圖層的無規入射吸音率（晚期與 Eyring 用）；六面照舊一次求完，斜牆自己的材料各求一次。"""
        materials_by_wall = self._evaluated(materials_by_wall)
        surfaces = wall_surface_response(materials_by_wall, frequencies_hz, density_kg_m3=density_kg_m3,
                                         sound_speed_m_s=sound_speed_m_s)
        rows: dict[str, tuple[float, ...]] = {}
        for layer, wall in self.box_wall.items():
            item = self.own.get(layer)
            if item is None:
                rows[layer] = surfaces.absorption_by_wall[wall]
                _merge(notes, wall.wall_name(), surfaces.notes_by_wall.get(wall, ()))
                continue
            # 借位求值時其他五面要有材料（這支不收剛性）：照原本六面填，只取借來那一格的結果。
            padded = {w: item.material if w is _CARRIER else materials_by_wall[w] for w in Wall.all()}
            try:
                own = wall_surface_response(padded, frequencies_hz, density_kg_m3=density_kg_m3,
                                            sound_speed_m_s=sound_speed_m_s)
            except ValueError as exc:
                raise ValueError(_renamed(exc, self._label(layer))) from exc
            rows[layer] = own.absorption_by_wall[_CARRIER]
            _merge(notes, self._note_key(layer), own.notes_by_wall.get(_CARRIER, ()))
        return rows

    def scattering_on_axis(self, scattering_by_wall: Mapping[Wall, WallScattering] | None, frequencies_hz: tuple[float, ...],
                           ) -> dict[str, float | tuple[float, ...]] | None:
        """每個圖層在這一路頻率軸上的散射係數：斜牆自己給了就用它的，否則照外框那一面那一格；都沒有回 None（照舊用預設值）。"""
        by_name = _scattering_by_name(scattering_by_wall, frequencies_hz) or {}
        rows: dict[str, float | tuple[float, ...]] = {}
        for layer, wall in self.box_wall.items():
            item = self.own.get(layer)
            if item is not None and item.scattering is not None:
                rows[layer] = item.scattering.on_axis(frequencies_hz)
            elif wall.wall_name() in by_name:
                rows[layer] = by_name[wall.wall_name()]
        return rows if rows or scattering_by_wall is not None else None

    def materials(self, materials_by_wall: Mapping[Wall, SurfaceMaterial]) -> tuple[SurfaceMaterial, ...]:
        """全部實際用到的材料（能力表分類用）：六面加上斜牆自己給的。"""
        return (*(materials_by_wall[wall] for wall in Wall.all() if wall in self.used_walls()),
                *(item.material for item in self.own.values()))


def plan_wall_materials(materials_by_wall: Mapping[Wall, SurfaceMaterial],
                        zones_by_wall: ZonesByWall | None) -> dict[Wall, SurfaceMaterial]:
    """非長方形房間的六面材料（第四刀 d）：有矩形分區時求解輸入的 ``materials_by_wall`` 是空的，整面一區的牆照它的材料，
    分了區的牆墊那一面第一區的材料——只墊位（六面一起求值的函式要六面齊），不會被任何圖層取用（見 :meth:`used_walls`）。"""
    if materials_by_wall and set(materials_by_wall) == set(Wall.all()):
        return dict(materials_by_wall)
    zones = zones_by_wall or {}
    missing = [wall.wall_name() for wall in Wall.all() if wall not in materials_by_wall and not zones.get(wall.wall_name())]
    if missing:
        raise ValueError(f"這幾面牆沒有材料：{'、'.join(missing)}")
    return {wall: materials_by_wall[wall] if wall in materials_by_wall else zones[wall.wall_name()][0].material
            for wall in Wall.all()}


def _merge(into: dict[str, tuple[ConstructionNote, ...]] | None, name: str, notes: tuple[ConstructionNote, ...]) -> None:
    merge_construction_notes(into, name, notes)


_renamed = renamed
