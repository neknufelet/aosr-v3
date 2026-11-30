"""非長方形房間（平面描出的直立牆房間殼，票 #1403）的三路報表：跟長方體那一路同一型的 :class:`ThreeLaneReport`。

長方體那一路（:mod:`aosr.physics.three_lane_report_batch`）的每一段，在這裡換成房間殼那一支：

- 有限元素：:func:`~aosr.physics.fem_batch.solve_plan_fem_energies_many`（第一階段已在用）。
- 鏡像法細軸與早期密軸：:mod:`aosr.physics.shell_geometric_lane`（路徑表照凸多面體逐面鏡射、逐條核可見）。
- 晚期能量與 T20／T30：:mod:`aosr.physics.shell_late_energy` 的分格與形狀因子，衰減用長方體那一路同一段
  :func:`~aosr.physics.late_decay.late_decay_from_transfer`。
- Eyring T60、Schroeder 頻率、空氣吸收的平均自由路徑 ``4V/S``：用平面算出的體積與表面積。

材料照「每面外框牆一個材料」那種輸入：每個圖層（平面牆名）照 :meth:`PlanFrame.box_wall` 取外框那一面的材料；
切出來的斜牆可以自己給（``corner_materials``，第四刀 a2，見 :mod:`aosr.physics.plan_layer_materials`），沒給的跟它那一側的側牆一樣。

跟長方體那一路的差別（照實寫進能力表那一列）：

- 鏡像法每條路徑用垂直入射阻抗 ``Z(f,0°)`` 乘入射角餘弦（局部反應）；長方體那一路的構造是按入射角取 ``Z(f,θ)``。
  固定阻抗兩路一樣。鏡面留存跟長方體一樣用房間合成散射（``retention="room"``）。
- 晚期分格照房間殼那一支的格邊長，不是長方體那一路的每面 n×n。
- 還不收：家具、天雲、牆面上的矩形分區、剛性牆（材料是 None）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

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
from aosr.geometry.shell_faces import ShellFaces, shell_faces
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstructionNote, SurfaceMaterial
from aosr.physics import three_lane_report as report
from aosr.physics.air_absorption import air_absorption_fraction, air_adjusted_absorption
from aosr.physics.crossover import CrossoverWeights, crossover_weights
from aosr.physics.fem_batch import solve_plan_fem_energies_many
from aosr.physics.late_decay import LateDecayResult, late_decay_from_transfer
from aosr.physics.late_energy import LateEnergyOrderResult
from aosr.physics.plan_layer_materials import PlanLayerMaterials
from aosr.physics.report_plan import CornerMaterials, CornerName, PlanCornerMaterial, RoomPlan, plan_limits
from aosr.physics.report_source import SourceModelSpec, directivity_to_apply
from aosr.physics.report_surfaces import WallScattering, report_materials_code
from aosr.physics.shell_geometric_lane import ShellAcoustics, solve_shell_early_lane, solve_shell_geometric_lane
from aosr.physics.shell_late_energy import ShellLateGeometry, shell_late_geometry, solve_shell_late_energy_by_order
from aosr.physics.shell_paths import shell_path_table
from aosr.physics.wall_surfaces import merge_construction_notes, wall_normal_impedances


@dataclass(frozen=True)
class PlanRoom:
    """一間非長方形房間：平面、它在外框裡的座標框，與平面界線（最短牆長、長度容差）。"""

    plan: PlanWalls
    frame: PlanFrame
    limits: PlanLimits

    @classmethod
    def of(cls, plan: RoomPlan, room: Room) -> PlanRoom:
        """報表輸入那一格平面（外框是 ``room``）換成這一型；界線用產品設定那一份。"""
        return cls(plan.plan_walls(room), plan.frame(room), plan_limits())

    @property
    def height_m(self) -> float:
        return self.frame.room.Lz

    def floor_area_m2(self) -> float:
        return self.plan.area_m2(self.limits)

    def volume_m3(self) -> float:
        return self.floor_area_m2() * self.height_m

    def layer_areas_m2(self) -> dict[str, float]:
        """每個圖層（平面牆名、地板、天花）的面積。"""
        areas: dict[str, float] = {}
        for edge in self.plan.edges(self.limits):
            areas[edge.wall] = areas.get(edge.wall, 0.0) + edge.length_m() * self.height_m
        areas[FLOOR] = areas[CEILING] = self.floor_area_m2()
        return areas

    def surface_area_m2(self) -> float:
        return sum(self.layer_areas_m2().values())


@dataclass(frozen=True)
class _Room:
    """只看房間與材料的那幾段（同一次搜尋的候選共用，每個行程記最近幾間）。"""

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
    construction_notes: dict[str, tuple[ConstructionNote, ...]]


@dataclass(frozen=True)
class _Shared:
    room: _Room
    scattering_by_wall: Mapping[Wall, WallScattering] | None
    capability: report.ReportCapability
    source_model: SourceModelSpec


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


@lru_cache(maxsize=8)
def plan_faces(room: PlanRoom) -> ShellFaces:
    """平面描出來的房間殼的面（鏡像法用）；同一間房在行程裡只建一次，回傳的東西不准改。"""
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    shell = room.plan.room_shell(room.height_m, room.limits, frame=room.frame)
    return shell_faces(shell, settings.coplanar_angle_deg, settings.coplanar_offset_m, SHELL_GEOMETRY_TOL_M,
                       planes_by_layer=True)


def report_wall_name(room: PlanRoom, layer: str) -> str:
    """報表上的牆名：前後左右四面與地板天花用外框那一面的名字（跟長方體同一套），四個角的斜牆用平面的名字。"""
    return layer if layer in CORNERS else room.frame.box_wall(layer)


def layer_impedance_rows(room: PlanRoom, layers: Sequence[str], materials_by_wall: Mapping[Wall, SurfaceMaterial],
                         frequencies_hz: tuple[float, ...], *, density_kg_m3: float, sound_speed_m_s: float,
                         corner_materials: CornerMaterials | None = None,
                         ) -> dict[str, float | tuple[complex, ...]]:
    """每個圖層的垂直入射阻抗（外框那一面的材料，或斜牆自己給的）；剛性牆照實拒收。"""
    materials = PlanLayerMaterials.of(room.frame, layers, corner_materials)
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


@lru_cache(maxsize=4)
def _prepare_room(room: PlanRoom, materials: tuple[tuple[Wall, SurfaceMaterial], ...],
                  corners: tuple[tuple[CornerName, PlanCornerMaterial], ...], sound_speed_m_s: float,
                  density_kg_m3: float, reflection_order_k: int, low_frequency_axis: LowFrequencyAxis) -> _Room:
    """只看房間的那幾段各算一次：面、晚期分格、各軸阻抗、晚期能量、衰減、Eyring 與交接權重。

    同一次搜尋（同一間房、同一組材料）的候選只差喇叭與座位，這一份在行程裡記下來重用；回傳的東西不准改。
    """
    materials_by_wall = dict(materials)
    faces = plan_faces(room)
    late_geometry = shell_late_geometry(faces, patch_edge_m=SHELL_PATCH_EDGE_M, splits=SHELL_FORM_FACTOR_SPLITS,
                                        tol_m=SHELL_GEOMETRY_TOL_M)
    layer_materials = PlanLayerMaterials.of(room.frame, faces.layers, dict(corners))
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
        merge_construction_notes(notes, wall.wall_name(), items)
    fem_corners = layer_materials.own_normal_impedances(fem_frequencies, density_kg_m3=density_kg_m3,
                                                        sound_speed_m_s=sound_speed_m_s, notes=notes)
    impedance_fine = normal(report_frequencies)
    impedance_dense = normal(GEOMETRIC_BAND_FREQUENCIES_HZ)
    # 晚期一族：無規入射吸音（Paris）逐圖層取，再乘同一個空氣存活率（平均自由路徑用平面的 4V/S）。
    axis = tuple(sorted(set(report_frequencies) | set(LATE_DECAY_FREQUENCIES_HZ) | set(SCHROEDER_T60_BANDS_HZ)))
    rows = layer_materials.random_absorption(materials_by_wall, axis, density_kg_m3=density_kg_m3,
                                             sound_speed_m_s=sound_speed_m_s, notes=notes)
    temperature, humidity, pressure = air_absorption_environment()
    epsilon = air_absorption_fraction(axis, 4.0 * room.volume_m3() / room.surface_area_m2(),
                                      temperature_c=temperature, relative_humidity_percent=humidity, pressure_pa=pressure)
    absorption = {layer: tuple(float(value) for value in air_adjusted_absorption(row, epsilon))
                  for layer, row in rows.items()}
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

    return _Room(
        room=room, faces=faces, late_geometry=late_geometry, layer_materials=layer_materials,
        fem_wall_impedances=fem_walls, fem_corner_impedances=fem_corners, sound_speed_m_s=sound_speed_m_s, rho_c_pa_s_per_m=rho_c,
        reflection_order_k=reflection_order_k, low_frequency_axis=low_frequency_axis,
        fem_frequencies_hz=fem_frequencies, report_frequencies_hz=report_frequencies,
        t60=t60, f_s_hz=f_s_hz,
        full_weights=crossover_weights(report_frequencies, f_s_hz),
        dense_weights=crossover_weights(GEOMETRIC_BAND_FREQUENCIES_HZ, f_s_hz),
        late_result=late, decay=report.report_late_decay_by_band(solve_decay),
        impedance_fine=impedance_fine, impedance_dense=impedance_dense, construction_notes=notes,
    )


def plan_unchecked_capability(materials_by_wall: Mapping[Wall, SurfaceMaterial],
                              corner_materials: Sequence[SurfaceMaterial] = ()) -> report.ReportCapability:
    """沒查能力表時的回報（同長方體那一路的 ``_unchecked_capability``），房型寫 plan；斜牆自己給的材料一起分類。"""
    return replace(report._unchecked_capability(materials_by_wall), room="plan",
                   materials=report_materials_code(materials_by_wall, extra_materials=tuple(corner_materials)))


def _pair_report(shared: _Shared, source: Point, receiver: Point, fem_energy: tuple[float, ...]) -> report.ThreeLaneReport:
    """每一對：路徑表（含可見性）算一次，細軸與密軸各求一次，接合與組表跟長方體那一路同一段程式。"""
    room = shared.room
    paths = shell_path_table(room.faces, source.as_tuple(), receiver.as_tuple(),
                             max_order=room.reflection_order_k, tol_m=SHELL_GEOMETRY_TOL_M)
    prepared = ShellAcoustics(room.faces, paths, room.late_geometry)
    geometric = solve_shell_geometric_lane(
        prepared=prepared, source_model=shared.source_model, sound_speed_m_s=room.sound_speed_m_s,
        rho_c_pa_s_per_m=room.rho_c_pa_s_per_m, frequencies_hz=room.report_frequencies_hz, impedance_by_layer=room.impedance_fine,
        scattering_by_layer=room.layer_materials.scattering_on_axis(shared.scattering_by_wall, room.report_frequencies_hz),
        late_result=room.late_result, retention="room")
    dense_early = solve_shell_early_lane(
        prepared=prepared, source_model=shared.source_model, sound_speed_m_s=room.sound_speed_m_s,
        rho_c_pa_s_per_m=room.rho_c_pa_s_per_m, frequencies_hz=GEOMETRIC_BAND_FREQUENCIES_HZ, impedance_by_layer=room.impedance_dense,
        scattering_by_layer=room.layer_materials.scattering_on_axis(shared.scattering_by_wall, GEOMETRIC_BAND_FREQUENCIES_HZ),
        retention="room")
    if len(fem_energy) != len(room.fem_frequencies_hz):
        raise ValueError("有限元素能量數量必須等於當次有限元素頻率軸")
    fem_by_frequency = dict(zip(room.fem_frequencies_hz, fem_energy, strict=True))
    points = report.stitch_energy_points(
        frequencies_hz=room.report_frequencies_hz, fem_energy_by_frequency=fem_by_frequency,
        geometric_lane=geometric, geometric_indices=tuple(range(len(room.report_frequencies_hz))),
        weights=room.full_weights)
    raw = report._report_result(
        capability=shared.capability, low_frequency_axis=room.low_frequency_axis,
        f_s_hz=room.f_s_hz, t60=room.t60, fem_frequencies=room.fem_frequencies_hz,
        fem_energy=fem_energy, full_weights=room.full_weights, geometric=geometric, dense_early=dense_early,
        dense_weights=room.dense_weights, late_decay=room.decay.result,
        decay_unavailable_by_center_hz=room.decay.unavailable_by_center_hz,
        points=points, fem_by_frequency=fem_by_frequency)
    return replace(raw, construction_notes_by_wall=dict(room.construction_notes) or None)


def solve_plan_reports(
    *, room: PlanRoom, source_model: SourceModelSpec, sources: Mapping[str, Point], receivers: Mapping[str, Point],
    sound_speed_m_s: float, density_kg_m3: float, materials_by_wall: Mapping[Wall, SurfaceMaterial],
    scattering_by_wall: Mapping[Wall, WallScattering] | None, capability: report.ReportCapability | None,
    reflection_order_k: int, low_frequency_axis: LowFrequencyAxis,
    fem_energies: Mapping[tuple[str, str], Sequence[float]] | None = None,
    corner_materials: CornerMaterials | None = None,
) -> dict[tuple[str, str], report.ThreeLaneReport]:
    """非長方形房間每一組喇叭與座位的三路報表；有限元素整批一次（或用注入的能量）。"""
    if not sources or not receivers:
        raise ValueError("sources 與 receivers 都不能是空的")
    directivity = directivity_to_apply(source_model)
    if directivity is not None:
        for name, source in sources.items():
            if directivity[1] == source:
                raise ValueError(f"source_model.aim_m 與聲源 {name} 重合")
    if set(materials_by_wall) != set(Wall.all()):
        raise ValueError("materials_by_wall 必須恰好包含六面牆")
    prepared = _prepare_room(room, tuple((wall, materials_by_wall[wall]) for wall in Wall.all()),
                             tuple(sorted((corner_materials or {}).items())), sound_speed_m_s,
                             density_kg_m3, reflection_order_k, low_frequency_axis)
    shared = _Shared(prepared, scattering_by_wall,
                     capability if capability is not None else plan_unchecked_capability(
                         materials_by_wall, tuple(item.material for _, item in sorted((corner_materials or {}).items()))),
                     source_model)
    if fem_energies is not None:
        from aosr.physics.three_lane_report_batch import _injected_energies
        energies = _injected_energies(fem_energies, sources, receivers, len(prepared.fem_frequencies_hz))
    else:
        energies = solve_plan_fem_energies_many(
            plan=room.plan, frame=room.frame, limits=room.limits, candidates={"case": (dict(sources), dict(receivers))},
            wall_impedances=prepared.fem_wall_impedances, frequencies_hz=prepared.fem_frequencies_hz,
            density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
            layer_impedances=prepared.fem_corner_impedances)["case"]
    return {(source_name, receiver_name): _pair_report(shared, source, receiver, energies[(source_name, receiver_name)])
            for source_name, source in sources.items() for receiver_name, receiver in receivers.items()}
