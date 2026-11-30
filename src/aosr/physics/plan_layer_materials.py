"""非長方形房間每個圖層的材料（票 #1403 第四刀 a2）：外框六面各一種，切出來的斜牆可以自己給（``corner_materials``）。

沒給的斜牆跟它那一側的側牆同一種材料與散射（:meth:`~aosr.geometry.plan_walls.PlanFrame.box_wall`），所以不給這一格時
每一個數都跟第四刀 a 逐位相同。斜牆自己的材料借用六面的求值函式：那一面以外填剛性（不求值），只取那一面的結果，
長方體那一路一行都不動。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from aosr.geometry.plan_walls import CORNERS, PlanFrame
from aosr.geometry.shoebox import Wall
from aosr.materials.construction_models import ConstructionNote, SurfaceMaterial
from aosr.physics.report_plan import CornerMaterials, PlanCornerMaterial
from aosr.physics.report_surfaces import WallScattering
from aosr.physics.three_lane_report_materials import _scattering_by_name
from aosr.physics.wall_surfaces import merge_construction_notes, wall_normal_impedances, wall_surface_response

# 斜牆借用六面求值函式時，求值的那一面放在這一格；錯誤訊息裡的這個牆名換成斜牆的名字。
_CARRIER = Wall.X0

LayerImpedance = float | None | tuple[complex, ...]


@dataclass(frozen=True)
class PlanLayerMaterials:
    """每個圖層的材料來源：外框那一面（``box_wall``），或斜牆自己給的那一格（``own``）。"""

    box_wall: dict[str, Wall]
    own: dict[str, PlanCornerMaterial]

    @classmethod
    def of(cls, frame: PlanFrame, layers: Sequence[str],
           corner_materials: CornerMaterials | None) -> PlanLayerMaterials:
        given: dict[str, PlanCornerMaterial] = {str(key): value for key, value in (corner_materials or {}).items()}
        if not set(given) <= set(CORNERS):
            raise ValueError(f"斜牆材質只收四個角名，拿到 {sorted(set(given) - set(CORNERS))}")
        missing = sorted(set(given) - set(layers))
        if missing:
            raise ValueError(f"這幾個角沒有切，不能給斜牆材質：{'、'.join(missing)}")
        return cls({layer: Wall.from_name(frame.box_wall(layer)) for layer in layers},
                   {layer: given[layer] for layer in layers if layer in given})

    def normal_impedances(self, materials_by_wall: Mapping[Wall, SurfaceMaterial], frequencies_hz: tuple[float, ...], *,
                          density_kg_m3: float, sound_speed_m_s: float,
                          notes: dict[str, tuple[ConstructionNote, ...]] | None = None) -> dict[str, LayerImpedance]:
        """每個圖層的垂直入射阻抗 Z(f,0°)；六面照舊一次求完，斜牆自己的材料各求一次。"""
        wall_notes: dict[Wall, tuple[ConstructionNote, ...]] = {}
        walls = wall_normal_impedances(materials_by_wall, frequencies_hz, density_kg_m3=density_kg_m3,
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

    def own_normal_impedances(self, frequencies_hz: tuple[float, ...], *, density_kg_m3: float, sound_speed_m_s: float,
                              notes: dict[str, tuple[ConstructionNote, ...]] | None = None) -> dict[str, LayerImpedance]:
        """只求斜牆自己給的那幾格（有限元素那一路六面另外照舊求）。"""
        rows: dict[str, LayerImpedance] = {}
        for layer, item in self.own.items():
            scratch: dict[Wall, tuple[ConstructionNote, ...]] = {}
            padded: dict[Wall, SurfaceMaterial | None] = {w: item.material if w is _CARRIER else None for w in Wall.all()}
            try:
                rows[layer] = wall_normal_impedances(padded, frequencies_hz, density_kg_m3=density_kg_m3,
                                                     sound_speed_m_s=sound_speed_m_s, notes_by_wall=scratch)[_CARRIER]
            except ValueError as exc:
                raise ValueError(_renamed(exc, layer)) from exc
            _merge(notes, layer, scratch.get(_CARRIER, ()))
        return rows

    def random_absorption(self, materials_by_wall: Mapping[Wall, SurfaceMaterial], frequencies_hz: tuple[float, ...], *,
                          density_kg_m3: float, sound_speed_m_s: float,
                          notes: dict[str, tuple[ConstructionNote, ...]] | None = None) -> dict[str, tuple[float, ...]]:
        """每個圖層的無規入射吸音率（晚期與 Eyring 用）；六面照舊一次求完，斜牆自己的材料各求一次。"""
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
                raise ValueError(_renamed(exc, layer)) from exc
            rows[layer] = own.absorption_by_wall[_CARRIER]
            _merge(notes, layer, own.notes_by_wall.get(_CARRIER, ()))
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
        return (*materials_by_wall.values(), *(item.material for item in self.own.values()))


def _merge(into: dict[str, tuple[ConstructionNote, ...]] | None, name: str, notes: tuple[ConstructionNote, ...]) -> None:
    merge_construction_notes(into, name, notes)


def _renamed(exc: ValueError, layer: str) -> str:
    text = str(exc)
    prefix = f"{_CARRIER.wall_name()}："
    return f"{layer}：{text[len(prefix):] if text.startswith(prefix) else text}"
