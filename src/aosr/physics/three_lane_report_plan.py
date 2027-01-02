"""非長方形房間（平面描出的直立牆房間殼，票 #1403）的三路報表：跟長方體那一路同一型的 :class:`ThreeLaneReport`。

長方體那一路（:mod:`aosr.physics.three_lane_report_batch`）的每一段，在這裡換成房間殼那一支：

- 有限元素：:func:`~aosr.physics.fem_batch.solve_plan_fem_energies_many`（第一階段已在用）。貼在原牆上的材料佔真的厚度
  （#2167，見 :mod:`aosr.physics.plan_linings`）；鏡像法與晚期照舊把它當牆面上的表面阻抗與吸音率。
- 鏡像法細軸與早期密軸：:mod:`aosr.physics.shell_geometric_lane`（路徑表照凸多面體逐面鏡射、逐條核可見）。
- 晚期能量與 T20／T30：:mod:`aosr.physics.shell_late_energy` 的分格與形狀因子，衰減用長方體那一路同一段
  :func:`~aosr.physics.late_decay.late_decay_from_transfer`。
- Eyring T60、Schroeder 頻率、空氣吸收的平均自由路徑 ``4V/S``：用平面算出的體積與表面積。

材料照「每面外框牆一個材料」那種輸入：每個圖層（平面牆名）照 :meth:`PlanFrame.box_wall` 取外框那一面的材料；
切出來的斜牆可以自己給（``corner_materials``，第四刀 a2，見 :mod:`aosr.physics.plan_layer_materials`），沒給的跟它那一側的側牆一樣。

跟長方體那一路的差別（照實寫進能力表那一列）：

- 鏡像法的牆面反射跟長方體同一條規矩（#2077）：構造每一次反彈照自己的入射角取 ``Z(f,θ)``，固定阻抗與實測表的
  表內值不隨角度變。差別只在入射角從房間殼的路徑表來。鏡面留存跟長方體一樣用房間合成散射（``retention="room"``）。
- 晚期分格照房間殼那一支的格邊長，不是長方體那一路的每面 n×n。
- 家具與天雲（第四刀 b）：跟長方體那一路同一套（:mod:`aosr.physics.plan_furniture`）——牆面路徑照頻率扣掉家具擋的、家具一次反射加在
  已乘散射的反射和上、整件吸音量用同一個 ε 進晚期一族（分母用平面算的各圖層面積），不進有限元素。
- 牆面上的矩形分區（第四刀 d）：照外框那一面的座標切開平面的牆，每一區一個子圖層（:mod:`aosr.geometry.plan_zones`），
  材料與散射照那一區；鏡像法、晚期分格、有限元素網格都逐圖層，同一面牆的子圖層共用一個平面。
- 斜牆分區（#2026，``corner_zones``）：照斜牆自己的座標切成「角名.區代號」子圖層，其餘同上；沒給散射的區跟它那一側的側牆。
- 還不收：剛性牆（材料是 None）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from aosr.config.air_absorption_environment import air_absorption_environment
from aosr.config.frequency_axis import (
    GEOMETRIC_BAND_FREQUENCIES_HZ,
    LATE_DECAY_FREQUENCIES_HZ,
    LowFrequencyAxis,
    low_frequency_axis_frequencies,
)
from aosr.config.paths import config_path
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.config.shell_lane import SHELL_FORM_FACTOR_SPLITS, SHELL_GEOMETRY_TOL_M, SHELL_PATCH_EDGE_M
from aosr.config.three_lane_crossover import EYRING_COEFFICIENT_S_PER_M, SCHROEDER_COEFFICIENT_SI, SCHROEDER_T60_BANDS_HZ
from aosr.geometry.plan_walls import CEILING, CORNERS, FLOOR, PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.plan_zones import plan_wall_of, zoned_room_shell
from aosr.geometry.shell_faces import FloatArray, ShellFaces, shell_faces
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstructionNote, SurfaceMaterial
from aosr.physics import three_lane_report as report
from aosr.physics.air_absorption import air_absorption_fraction, air_adjusted_absorption
from aosr.physics.crossover import CrossoverWeights, crossover_weights
from aosr.physics.fem_batch import corner_zone_arguments, lining_arguments, solve_plan_fem_energies_many
from aosr.physics.furniture_paths import direct_path_blockers
from aosr.physics.furniture_scene import (
    FurnitureLaneInputs, FurnitureReportInputs, FurnitureRows, furniture_absorption_area_m2, furniture_report_inputs, furniture_rows,
)
from aosr.physics.geometric_lane import _add_furniture_pressure
from aosr.physics.late_decay import LateDecayResult, late_decay_from_transfer
from aosr.physics.late_energy import LateEnergyOrderResult
from aosr.physics.plan_furniture import furniture_adjusted_layers, path_transmission, unblocked_paths
from aosr.physics.plan_layer_materials import PlanLayerMaterials
from aosr.physics.plan_linings import plan_linings
from aosr.geometry.report_furniture import AbsoluteFurniture, FurnitureRecord
from aosr.geometry.report_plan import (
    CornerMaterials, CornerName, PlanCornerMaterial, RoomPlan, ordered_corner_zones, plan_limits,
)
from aosr.geometry.report_source import SourceModelSpec, directivity_to_apply
from aosr.geometry.report_surfaces import RectangleZone, WallScattering, ZonesByWall, report_materials_code
from aosr.physics.room_preparation import PlanSolved, RoomPreparation, checked_solved, furniture_records, room_key
from aosr.physics.shell_bounce_impedance import BounceSurfaces
from aosr.physics.shell_geometric_lane import (
    ReflectedHook, ShellAcoustics, ShellLaneTables, shell_lane_tables, solve_shell_early_lane, solve_shell_geometric_lane,
)
from aosr.physics.shell_late_energy import ShellLateGeometry, shell_late_geometry, solve_shell_late_energy_by_order
from aosr.physics.shell_paths import shell_path_table
from aosr.physics.wall_surfaces import merge_construction_notes, wall_normal_impedances


@dataclass(frozen=True)
class PlanRoom:
    """一間非長方形房間：平面、它在外框裡的座標框，與平面界線（最短牆長、長度容差）。"""

    plan: PlanWalls
    frame: PlanFrame
    limits: PlanLimits
    # 外框牆名對那一面的矩形分區（只放有矩形的那幾面，照 Wall 的牆名排；第四刀 d），接著斜牆的分區（#2026，角名照
    # CORNERS 排）：兩種名字不重疊。斜牆分區住同一格而不另開一格，沒有斜牆分區的房間預備鑰匙（逐格收）才逐位不變。
    zones: tuple[tuple[str, tuple[RectangleZone, ...]], ...] = ()

    @classmethod
    def of(cls, plan: RoomPlan, room: Room, zones_by_wall: ZonesByWall | None = None) -> PlanRoom:
        """報表輸入那一格平面（外框是 ``room``）換成這一型；界線用產品設定那一份，矩形分區照外框牆名收、斜牆分區照角名收。"""
        rectangles = tuple(
            (wall.wall_name(), cells) for wall in Wall.all()
            if (cells := tuple(cell for cell in (zones_by_wall or {}).get(wall.wall_name(), ())
                               if isinstance(cell, RectangleZone))))
        return cls(plan.plan_walls(room), plan.frame(room), plan_limits(),
                   rectangles + ordered_corner_zones(plan.corner_zones))

    def zone_map(self) -> dict[str, tuple[RectangleZone, ...]]:
        """外框牆名對它的矩形分區（斜牆分區不在這裡，見 :meth:`corner_zone_map`）。"""
        return {name: cells for name, cells in self.zones if name not in CORNERS}

    def corner_zone_map(self) -> dict[str, tuple[RectangleZone, ...]]:
        """角名對那一面斜牆自己的分區（#2026）；沒有就是空的。"""
        return {name: cells for name, cells in self.zones if name in CORNERS}

    @property
    def height_m(self) -> float:
        return self.frame.room.Lz

    def floor_area_m2(self) -> float:
        return self.plan.area_m2(self.limits)

    def volume_m3(self) -> float:
        return self.floor_area_m2() * self.height_m

    def layer_areas_m2(self) -> dict[str, float]:
        """每個圖層（平面牆名、地板、天花；有分區時是子圖層）的面積。"""
        if self.zones:
            return _triangle_areas(plan_faces(self))
        areas: dict[str, float] = {}
        for edge in self.plan.edges(self.limits):
            areas[edge.wall] = areas.get(edge.wall, 0.0) + edge.length_m() * self.height_m
        areas[FLOOR] = areas[CEILING] = self.floor_area_m2()
        return areas

    def surface_area_m2(self) -> float:
        return sum(self.layer_areas_m2().values())


@dataclass(frozen=True)
class _Room:
    """只看房間與材料的那幾段（同一次搜尋的候選共用）。"""

    room: PlanRoom
    faces: ShellFaces
    late_geometry: ShellLateGeometry
    layer_materials: PlanLayerMaterials
    fem_wall_impedances: dict[Wall, float | None | tuple[complex, ...]]
    fem_corner_impedances: dict[str, float | None | tuple[complex, ...]]
    sound_speed_m_s: float
    rho_c_pa_s_per_m: float
    reflection_order_k: int
    low_frequency_axis: LowFrequencyAxis
    fem_frequencies_hz: tuple[float, ...]
    report_frequencies_hz: tuple[float, ...]
    t60: dict[float, float]
    f_s_hz: float
    full_weights: CrossoverWeights
    dense_weights: CrossoverWeights
    late_result: LateEnergyOrderResult
    decay: report._ReportLateDecay
    impedance_fine: dict[str, float | tuple[complex, ...]]
    impedance_dense: dict[str, float | tuple[complex, ...]]
    bounces: BounceSurfaces
    construction_notes: dict[str, tuple[ConstructionNote, ...]]
    furniture_rows: FurnitureRows | None


@dataclass(frozen=True)
class _Shared:
    room: _Room
    capability: report.ReportCapability
    source_model: SourceModelSpec
    fine_tables: ShellLaneTables
    dense_tables: ShellLaneTables
    furniture: FurnitureReportInputs | None = None


def _eyring_t60(room: PlanRoom, absorption_by_layer: Mapping[str, Mapping[float, float]]) -> dict[float, float]:
    """同 :func:`~aosr.physics.crossover.eyring_t60_by_band` 的式子，體積與各面面積用平面算的。"""
    areas = room.layer_areas_m2()
    surface = sum(areas.values())
    volume = room.volume_m3()
    result: dict[float, float] = {}
    for frequency_hz in SCHROEDER_T60_BANDS_HZ:
        average = sum(areas[layer] * absorption_by_layer[layer][frequency_hz] for layer in areas) / surface
        if not 0.0 < average < 1.0:
            raise ValueError(f"{frequency_hz:g} Hz 的面積加權平均吸音率必須落在 (0,1)")
        result[frequency_hz] = EYRING_COEFFICIENT_S_PER_M * volume / (-surface * math.log(1.0 - average))
    return result


def _schroeder_hz(room: PlanRoom, t60: Mapping[float, float]) -> float:
    """同 :func:`~aosr.physics.crossover.schroeder_frequency_hz`：500、1000 Hz 兩帶 T60 的算術平均。"""
    first, second = (t60[frequency] for frequency in SCHROEDER_T60_BANDS_HZ)
    return SCHROEDER_COEFFICIENT_SI * math.sqrt((first + second) / 2.0 / room.volume_m3())


def _triangle_areas(faces: ShellFaces) -> dict[str, float]:
    """外殼三角形逐圖層加總的面積（分區子圖層用）。"""
    corners = faces.corners[:faces.shell_triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    result: dict[str, float] = {}
    for triangle, layer in enumerate(faces.layer_of[:faces.shell_triangles]):
        name = faces.layers[int(layer)]
        result[name] = result.get(name, 0.0) + float(areas[triangle])
    return result


@lru_cache(maxsize=8)
def plan_faces(room: PlanRoom) -> ShellFaces:
    """平面描出來的房間殼的面（鏡像法用）；同一間房在行程裡只建一次，回傳的東西不准改。"""
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    shell = (zoned_room_shell(room.plan, room.height_m, room.limits, room.frame, room.zone_map(), snap_m=settings.weld_m,
                              corner_zones=room.corner_zone_map())
             if room.zones else
             room.plan.room_shell(room.height_m, room.limits, frame=room.frame))
    return shell_faces(shell, settings.coplanar_angle_deg, settings.coplanar_offset_m, SHELL_GEOMETRY_TOL_M,
                       planes_by_layer=True)


def report_wall_name(room: PlanRoom, layer: str) -> str:
    """報表上的牆名：前後左右四面與地板天花用外框那一面的名字（跟長方體同一套），四個角的斜牆用平面的名字；
    分區的子圖層照它那一面牆（路徑表跟長方體那一路一樣不列區代號）。"""
    wall = plan_wall_of(layer)
    return wall if wall in CORNERS else room.frame.box_wall(wall)


def layer_impedance_rows(room: PlanRoom, layers: Sequence[str], materials_by_wall: Mapping[Wall, SurfaceMaterial],
                         frequencies_hz: tuple[float, ...], *, density_kg_m3: float, sound_speed_m_s: float,
                         corner_materials: CornerMaterials | None = None,
                         ) -> dict[str, float | tuple[complex, ...]]:
    """每個圖層的垂直入射阻抗（外框那一面的材料，或斜牆自己給的）；剛性牆照實拒收。"""
    materials = PlanLayerMaterials.of(room.frame, layers, corner_materials, room.zone_map(), room.corner_zone_map())
    return _finite(materials.normal_impedances(materials_by_wall, frequencies_hz, density_kg_m3=density_kg_m3,
                                               sound_speed_m_s=sound_speed_m_s), materials)


def _finite(rows: Mapping[str, float | None | tuple[complex, ...]], materials: PlanLayerMaterials,
            ) -> dict[str, float | tuple[complex, ...]]:
    """剛性牆（None）在房間殼的鏡像法沒有有限阻抗可用，照實拒收。"""
    result: dict[str, float | tuple[complex, ...]] = {}
    for layer, value in rows.items():
        if value is None:
            name = layer if layer in materials.own else materials.box_wall[layer].wall_name()
            raise ValueError(f"非長方形房間還不收剛性牆：{name}")
        result[layer] = value
    return result


def _late_absorption(room: PlanRoom, rows: dict[str, tuple[float, ...]], axis: tuple[float, ...],
                     furniture: tuple[FurnitureRecord, ...] | None, rho_c: float) -> dict[str, tuple[float, ...]]:
    """晚期一族每個圖層的吸音率：家具整件吸音量先進（同長方體那一路，家具紙第 23 條），再乘同一個空氣存活率
    （平均自由路徑用平面的 4V/S）。"""
    if furniture:
        rows = furniture_adjusted_layers(room.layer_areas_m2(), axis, rows,
                                         furniture_absorption_area_m2(furniture, axis, rho_c))
    temperature, humidity, pressure = air_absorption_environment()
    epsilon = air_absorption_fraction(axis, 4.0 * room.volume_m3() / room.surface_area_m2(),
                                      temperature_c=temperature, relative_humidity_percent=humidity, pressure_pa=pressure)
    return {layer: tuple(float(value) for value in air_adjusted_absorption(row, epsilon)) for layer, row in rows.items()}


class PlanRoomCase(NamedTuple):
    """只看房間、材料與家具規格的那幾格輸入；同一次搜尋的候選只差喇叭、座位與家具位置，這一格全部一樣。"""

    room: PlanRoom
    materials: tuple[tuple[Wall, SurfaceMaterial], ...]
    corners: tuple[tuple[CornerName, PlanCornerMaterial], ...]
    sound_speed_m_s: float
    density_kg_m3: float
    reflection_order_k: int
    low_frequency_axis: LowFrequencyAxis
    furniture: tuple[FurnitureRecord, ...] | None

    def layer_materials(self) -> PlanLayerMaterials:
        return PlanLayerMaterials.of(self.room.frame, plan_faces(self.room).layers, dict(self.corners), self.room.zone_map(),
                                     self.room.corner_zone_map())

    def key(self, scattering_by_wall: Mapping[Wall, WallScattering] | None) -> str:
        return room_key("plan", **self._asdict(), scattering_by_wall=scattering_by_wall)


def _room_case(room: PlanRoom, materials_by_wall: Mapping[Wall, SurfaceMaterial], corner_materials: CornerMaterials | None,
               *, sound_speed_m_s: float, density_kg_m3: float, reflection_order_k: int, low_frequency_axis: LowFrequencyAxis,
               furniture: tuple[AbsoluteFurniture, ...] | None) -> PlanRoomCase:
    """六面材料要齊；沒有切出來的角給了材料也不算（不進求解，也不進鑰匙）。"""
    if set(materials_by_wall) != set(Wall.all()):
        raise ValueError("materials_by_wall 必須恰好包含六面牆")
    cut = {edge.wall for edge in room.plan.edges(room.limits)} & set(CORNERS)
    corners = tuple(sorted((name, item) for name, item in (corner_materials or {}).items() if name in cut))
    return PlanRoomCase(room, tuple((wall, materials_by_wall[wall]) for wall in Wall.all()), corners, sound_speed_m_s,
                        density_kg_m3, reflection_order_k, low_frequency_axis, furniture_records(furniture))


@lru_cache(maxsize=4)
def _solve_room(case: PlanRoomCase) -> PlanSolved:
    """只看房間的那幾段各算一次：晚期分格、各軸阻抗、晚期能量、衰減與 Eyring。

    同一間房、同一組材料在行程裡記下來重用；回傳的東西不准改。
    """
    room, materials, _corners, sound_speed_m_s, density_kg_m3, reflection_order_k, low_frequency_axis, furniture = case
    materials_by_wall = dict(materials)
    faces = plan_faces(room)
    late_geometry = shell_late_geometry(faces, patch_edge_m=SHELL_PATCH_EDGE_M, splits=SHELL_FORM_FACTOR_SPLITS,
                                        tol_m=SHELL_GEOMETRY_TOL_M)
    layer_materials = case.layer_materials()
    fem_frequencies, report_frequencies = low_frequency_axis_frequencies(low_frequency_axis)
    rho_c = density_kg_m3 * sound_speed_m_s
    notes: dict[str, tuple[ConstructionNote, ...]] = {}
    wall_notes: dict[Wall, tuple[ConstructionNote, ...]] = {}

    def normal(frequencies_hz: tuple[float, ...]) -> dict[str, float | tuple[complex, ...]]:
        return _finite(layer_materials.normal_impedances(materials_by_wall, frequencies_hz, density_kg_m3=density_kg_m3,
                                                         sound_speed_m_s=sound_speed_m_s, notes=notes), layer_materials)

    fem_walls = wall_normal_impedances(materials_by_wall, fem_frequencies, density_kg_m3=density_kg_m3,
                                       sound_speed_m_s=sound_speed_m_s, notes_by_wall=wall_notes)
    for wall, items in wall_notes.items():
        if wall in layer_materials.used_walls():  # 分了區的牆只拿來墊位，註記照各區自己的
            merge_construction_notes(notes, wall.wall_name(), items)
    fem_corners = layer_materials.own_normal_impedances(fem_frequencies, density_kg_m3=density_kg_m3,
                                                        sound_speed_m_s=sound_speed_m_s, notes=notes)
    impedance_fine = normal(report_frequencies)
    impedance_dense = normal(GEOMETRIC_BAND_FREQUENCIES_HZ)
    # 晚期一族：無規入射吸音（Paris）逐圖層取，家具與空氣見 _late_absorption。
    axis = tuple(sorted(set(report_frequencies) | set(LATE_DECAY_FREQUENCIES_HZ) | set(SCHROEDER_T60_BANDS_HZ)))
    absorption = _late_absorption(room, layer_materials.random_absorption(
        materials_by_wall, axis, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, notes=notes),
        axis, furniture, rho_c)
    index = {frequency: position for position, frequency in enumerate(axis)}

    def layer_rows(frequencies_hz: tuple[float, ...]) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
        return np.asarray([[absorption[layer][index[f]] for f in frequencies_hz]
                           for layer in late_geometry.layers], dtype=np.float64)

    t60 = _eyring_t60(room, {layer: {f: absorption[layer][index[f]] for f in SCHROEDER_T60_BANDS_HZ}
                             for layer in room.layer_areas_m2()})
    f_s_hz = _schroeder_hz(room, t60)
    late = solve_shell_late_energy_by_order(late_geometry, layer_rows(report_frequencies), report_frequencies,
                                            max_order=reflection_order_k)
    collision_hz = sound_speed_m_s * room.surface_area_m2() / (4.0 * room.volume_m3())

    def solve_decay(frequencies_hz: tuple[float, ...], include_t30: bool) -> LateDecayResult:
        alpha_patch = layer_rows(frequencies_hz)[late_geometry.patch_layer]
        transfer = np.asarray((1.0 - alpha_patch)[:, None, :] * late_geometry.form_factors[:, :, None], dtype=np.float64)
        return late_decay_from_transfer(transfer, late_geometry.areas, frequencies_hz,
                                        collision_frequency_hz=collision_hz, include_t30=include_t30, batched=True)

    return PlanSolved(
        late_geometry=late_geometry, fem_wall_impedances=fem_walls, fem_corner_impedances=fem_corners,
        impedance_fine=impedance_fine, impedance_dense=impedance_dense, construction_notes=notes,
        t60=t60, f_s_hz=f_s_hz, late_result=late, decay=report.report_late_decay_by_band(solve_decay),
        furniture_rows=furniture_rows(furniture, report_frequencies, GEOMETRIC_BAND_FREQUENCIES_HZ, rho_c))


def _assembled_room(case: PlanRoomCase, solved: PlanSolved) -> _Room:
    """求解結果補上便宜的那幾格（面、頻率軸、交接權重）；這個行程自己求的與拿現成的都走這裡。"""
    fem_frequencies, report_frequencies = low_frequency_axis_frequencies(case.low_frequency_axis)
    layer_materials = case.layer_materials()
    return _Room(
        room=case.room, faces=plan_faces(case.room), late_geometry=solved.late_geometry, layer_materials=layer_materials,
        fem_wall_impedances=solved.fem_wall_impedances, fem_corner_impedances=solved.fem_corner_impedances,
        sound_speed_m_s=case.sound_speed_m_s, rho_c_pa_s_per_m=case.density_kg_m3 * case.sound_speed_m_s,
        reflection_order_k=case.reflection_order_k, low_frequency_axis=case.low_frequency_axis,
        fem_frequencies_hz=fem_frequencies, report_frequencies_hz=report_frequencies,
        t60=solved.t60, f_s_hz=solved.f_s_hz,
        full_weights=crossover_weights(report_frequencies, solved.f_s_hz),
        dense_weights=crossover_weights(GEOMETRIC_BAND_FREQUENCIES_HZ, solved.f_s_hz),
        late_result=solved.late_result, decay=solved.decay,
        impedance_fine=solved.impedance_fine, impedance_dense=solved.impedance_dense,
        bounces=layer_materials.bounce_surfaces(dict(case.materials), density_kg_m3=case.density_kg_m3,
                                                sound_speed_m_s=case.sound_speed_m_s),
        construction_notes=solved.construction_notes, furniture_rows=solved.furniture_rows)


def prepare_plan_room(*, room: PlanRoom, sound_speed_m_s: float, density_kg_m3: float,
                      materials_by_wall: Mapping[Wall, SurfaceMaterial],
                      scattering_by_wall: Mapping[Wall, WallScattering] | None, reflection_order_k: int,
                      low_frequency_axis: LowFrequencyAxis, corner_materials: CornerMaterials | None,
                      furniture: tuple[AbsoluteFurniture, ...] | None) -> RoomPreparation:
    """只看房間與材料的那一段先算好，連同鑰匙交給同一間房的候選（:func:`solve_plan_reports` 的 ``preparation``）。"""
    case = _room_case(room, materials_by_wall, corner_materials, sound_speed_m_s=sound_speed_m_s,
                      density_kg_m3=density_kg_m3, reflection_order_k=reflection_order_k,
                      low_frequency_axis=low_frequency_axis, furniture=furniture)
    return RoomPreparation(case.key(scattering_by_wall), _solve_room(case))


def _shared_room(case: PlanRoomCase, scattering_by_wall: Mapping[Wall, WallScattering] | None,
                 preparation: RoomPreparation | None) -> _Room:
    """有現成的就核鑰匙後取用，沒有就自己求。"""
    if preparation is None:
        return _assembled_room(case, _solve_room(case))
    solved = checked_solved(preparation, case.key(scattering_by_wall))
    if not isinstance(solved, PlanSolved):
        raise ValueError("共用的房間預備不是非長方形房間的")
    return _assembled_room(case, solved)


def _check_direct_paths(lane: FurnitureLaneInputs, sources: Mapping[str, Point], receivers: Mapping[str, Point]) -> None:
    """有限元素前逐對拒收所有被擋直達，列齊喇叭、座位與家具代號（同長方體那一路）。"""
    blockers = direct_path_blockers({name: point.as_tuple() for name, point in sources.items()},
        {name: point.as_tuple() for name, point in receivers.items()}, lane.furniture, margin_m=lane.margin_m)
    reasons = [f"喇叭 {source} → 座位 {receiver}：家具 {'、'.join(items)}"
               for (source, receiver), items in blockers.items() if items]
    if reasons:
        raise ValueError("直達路徑被家具擋住，不符合擺位要求；" + "；".join(reasons))


def plan_unchecked_capability(materials_by_wall: Mapping[Wall, SurfaceMaterial],
                              corner_materials: Sequence[SurfaceMaterial] = (),
                              room: PlanRoom | None = None) -> report.ReportCapability:
    """沒查能力表時的回報（同長方體那一路的 ``_unchecked_capability``），房型寫 plan；斜牆自己給的材料與牆面上每一區的材料
    一起分類（``materials_by_wall`` 分了區的牆只放得下一種，第二區以後的構造會漏掉，#1454 回頭審）。"""
    zones = () if room is None else tuple(cell.material for _, cells in room.zones for cell in cells)
    return replace(report._unchecked_capability(materials_by_wall), room="plan",
                   materials=report_materials_code(materials_by_wall, extra_materials=(*corner_materials, *zones)))


def _pair_report(shared: _Shared, source: Point, receiver: Point, fem_energy: tuple[float, ...]) -> report.ThreeLaneReport:
    """每一對：路徑表（含可見性）算一次，細軸與密軸各求一次，接合與組表跟長方體那一路同一段程式。"""
    room = shared.room
    paths = shell_path_table(room.faces, source.as_tuple(), receiver.as_tuple(),
                             max_order=room.reflection_order_k, tol_m=SHELL_GEOMETRY_TOL_M)
    lanes = shared.furniture
    # 直達被家具擋就拒收；牆面路徑不刪，兩軸共用同一份路徑表、各自乘逐頻遮擋倍率（同長方體那一路）。
    paths, _ = unblocked_paths(paths, None if lanes is None else lanes.fine,
                               direct_message="直達路徑被家具擋住，不符合擺位要求：")
    prepared = ShellAcoustics(room.faces, paths, room.late_geometry)
    absolute = None if lanes is None else lanes.fine.absolute_furniture

    def furniture_hook(lane: FurnitureLaneInputs | None, frequencies_hz: tuple[float, ...]) -> ReflectedHook | None:
        if lane is None:
            return None
        return lambda reflected: _add_furniture_pressure(reflected, lane, source, receiver, frequencies_hz,
                                                         room.rho_c_pa_s_per_m, room.sound_speed_m_s, shared.source_model)

    def transmission(lane: FurnitureLaneInputs | None, frequencies_hz: tuple[float, ...]) -> FloatArray | None:
        return path_transmission(paths, lane, frequencies_hz, c=room.sound_speed_m_s)

    geometric = solve_shell_geometric_lane(
        prepared=prepared, source_model=shared.source_model, sound_speed_m_s=room.sound_speed_m_s,
        rho_c_pa_s_per_m=room.rho_c_pa_s_per_m, frequencies_hz=room.report_frequencies_hz, impedance_by_layer=room.impedance_fine,
        tables=shared.fine_tables, bounces=room.bounces, late_result=room.late_result, retention="room",
        added_reflected=furniture_hook(None if lanes is None else lanes.fine, room.report_frequencies_hz),
        furniture=absolute,
        path_factors=transmission(None if lanes is None else lanes.fine, room.report_frequencies_hz))
    dense_early = solve_shell_early_lane(
        prepared=prepared, source_model=shared.source_model, sound_speed_m_s=room.sound_speed_m_s,
        rho_c_pa_s_per_m=room.rho_c_pa_s_per_m, frequencies_hz=GEOMETRIC_BAND_FREQUENCIES_HZ, impedance_by_layer=room.impedance_dense,
        tables=shared.dense_tables, bounces=room.bounces, retention="room",
        added_reflected=furniture_hook(None if lanes is None else lanes.dense, GEOMETRIC_BAND_FREQUENCIES_HZ),
        furniture=absolute,
        path_factors=transmission(None if lanes is None else lanes.dense, GEOMETRIC_BAND_FREQUENCIES_HZ))
    if len(fem_energy) != len(room.fem_frequencies_hz):
        raise ValueError("有限元素能量數量必須等於當次有限元素頻率軸")
    fem_by_frequency = dict(zip(room.fem_frequencies_hz, fem_energy, strict=True))
    fem_pressure_by_frequency = report._fem_pressures_by_frequency(
        fem_energy, room.fem_frequencies_hz
    )
    points = report.stitch_energy_points(
        frequencies_hz=room.report_frequencies_hz, fem_energy_by_frequency=fem_by_frequency,
        geometric_lane=geometric, geometric_indices=tuple(range(len(room.report_frequencies_hz))),
        weights=room.full_weights,
        fem_pressure_by_frequency=fem_pressure_by_frequency)
    raw = report._report_result(
        capability=shared.capability, low_frequency_axis=room.low_frequency_axis,
        f_s_hz=room.f_s_hz, t60=room.t60, fem_frequencies=room.fem_frequencies_hz,
        fem_energy=fem_energy, full_weights=room.full_weights, geometric=geometric, dense_early=dense_early,
        dense_weights=room.dense_weights, late_decay=room.decay.result,
        decay_unavailable_by_center_hz=room.decay.unavailable_by_center_hz,
        points=points, fem_by_frequency=fem_by_frequency)
    return replace(raw, construction_notes_by_wall=dict(room.construction_notes) or None)


def _lane_tables(room: _Room, scattering_by_wall: Mapping[Wall, WallScattering] | None) -> tuple[ShellLaneTables, ShellLaneTables]:
    """（細軸, 密軸）的阻抗表與散射表：只看房間與材料，整批喇叭與座位轉一次。"""
    def tables(frequencies_hz: tuple[float, ...], impedance: Mapping[str, float | tuple[complex, ...]]) -> ShellLaneTables:
        return shell_lane_tables(room.faces, frequencies_hz=frequencies_hz, impedance_by_layer=impedance,
                                 scattering_by_layer=room.layer_materials.scattering_on_axis(scattering_by_wall, frequencies_hz))

    return tables(room.report_frequencies_hz, room.impedance_fine), tables(GEOMETRIC_BAND_FREQUENCIES_HZ, room.impedance_dense)


def solve_plan_reports(
    *, room: PlanRoom, source_model: SourceModelSpec, sources: Mapping[str, Point], receivers: Mapping[str, Point],
    sound_speed_m_s: float, density_kg_m3: float, materials_by_wall: Mapping[Wall, SurfaceMaterial],
    scattering_by_wall: Mapping[Wall, WallScattering] | None, capability: report.ReportCapability | None,
    reflection_order_k: int, low_frequency_axis: LowFrequencyAxis,
    fem_energies: Mapping[tuple[str, str], Sequence[float]] | None = None,
    corner_materials: CornerMaterials | None = None,
    furniture: tuple[AbsoluteFurniture, ...] | None = None, contact_rel: float | None = None,
    preparation: RoomPreparation | None = None,
) -> dict[tuple[str, str], report.ThreeLaneReport]:
    """非長方形房間每一組喇叭與座位的三路報表；有限元素整批一次（或用注入的能量）。
    ``preparation`` 是 :func:`prepare_plan_room` 已經算好的同一間房，鑰匙不符就拒收。

    家具與天雲（第四刀 b）跟長方體那一路同一套：牆面路徑照頻率扣掉家具擋的、加家具一次反射、整件吸音量進晚期，不進有限元素；
    有家具時要明給 ``contact_rel``，接觸界線照外框最長邊換算。"""
    if furniture and contact_rel is None:
        raise ValueError("有家具時必須提供 contact_rel（家具幾何接觸界線）")
    if not sources or not receivers:
        raise ValueError("sources 與 receivers 都不能是空的")
    directivity = directivity_to_apply(source_model)
    if directivity is not None:
        for name, source in sources.items():
            if directivity[1] == source:
                raise ValueError(f"source_model.aim_m 與聲源 {name} 重合")
    case = _room_case(room, materials_by_wall, corner_materials, sound_speed_m_s=sound_speed_m_s,
                      density_kg_m3=density_kg_m3, reflection_order_k=reflection_order_k,
                      low_frequency_axis=low_frequency_axis, furniture=furniture)
    prepared = _shared_room(case, scattering_by_wall, preparation)
    box = room.frame.room
    lanes = furniture_report_inputs(furniture or None, (box.Lx, box.Ly, box.Lz), prepared.report_frequencies_hz,
                                    GEOMETRIC_BAND_FREQUENCIES_HZ, prepared.rho_c_pa_s_per_m, contact_rel=contact_rel,
                                    rows=prepared.furniture_rows)
    if lanes is not None:
        _check_direct_paths(lanes.fine, sources, receivers)
    if fem_energies is not None:
        from aosr.physics.three_lane_report_batch import _injected_energies
        energies = _injected_energies(fem_energies, sources, receivers, len(prepared.fem_frequencies_hz))
    else:
        energies = solve_plan_fem_energies_many(
            plan=room.plan, frame=room.frame, limits=room.limits, candidates={"case": (dict(sources), dict(receivers))},
            wall_impedances=prepared.fem_wall_impedances, frequencies_hz=prepared.fem_frequencies_hz,
            density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
            layer_impedances=prepared.fem_corner_impedances, zones=room.zone_map() or None,
            **corner_zone_arguments(room.corner_zone_map()),
            **lining_arguments(plan_linings(
                walls={wall.wall_name(): material for wall, material in case.materials}, zones=room.zone_map(),
                corner_materials=dict(case.corners), corner_zones=room.corner_zone_map(),
                frequencies_hz=prepared.fem_frequencies_hz, density_kg_m3=density_kg_m3,
                sound_speed_m_s=sound_speed_m_s)))["case"]
    shared = _Shared(prepared, capability if capability is not None else plan_unchecked_capability(
        materials_by_wall, tuple(item.material for _, item in case.corners), room),
        source_model, *_lane_tables(prepared, scattering_by_wall), lanes)
    return {(source_name, receiver_name): _pair_report(shared, source, receiver, energies[(source_name, receiver_name)])
            for source_name, source in sources.items() for receiver_name, receiver in receivers.items()}
