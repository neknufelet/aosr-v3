"""單份與候選報表共用的房間準備、逐位置接合流程。"""

from __future__ import annotations

from aosr.physics import three_lane_report_geometry as report_geometry

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from aosr.config.frequency_axis import (
    GEOMETRIC_BAND_FREQUENCIES_HZ,
    LATE_DECAY_FREQUENCIES_HZ,
    LowFrequencyAxis,
    low_frequency_axis_frequencies,
)
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.config.three_lane_crossover import SCHROEDER_T60_BANDS_HZ
from aosr.materials.construction_models import ConstantImpedance, ConstructionNote, SurfaceMaterial
from aosr.physics.wall_surfaces import WallSurfaceResponse, wall_surface_response, wall_normal_impedances, merge_construction_notes
from aosr.physics.fem_helmholtz import FrequencyWallImpedances
from aosr.physics import three_lane_report as report
from aosr.physics.crossover import CrossoverWeights, crossover_weights
from aosr.physics.air_absorption import air_adjusted_absorption, room_air_absorption_fraction
from aosr.physics.geometric_lane import GeometricEarlyResult, solve_geometric_late_energy
from aosr.physics.furniture_paths import direct_path_blockers
from aosr.physics.furniture_scene import (
    FurnitureReportInputs, furniture_report_inputs, furniture_absorption_area_m2, furniture_adjusted_absorption, furniture_rows,
)
from aosr.geometry.report_furniture import AbsoluteFurniture, FurnitureRecord
from aosr.physics.late_energy import LateEnergyOrderResult
from aosr.physics.plan_linings import PlanLining, room_linings
from aosr.geometry.report_source import SourceModelSpec, directivity_to_apply
from aosr.physics.room_preparation import BoxSolved, RoomPreparation, checked_solved, furniture_records, room_key
from aosr.physics.shared_normal_rows import SharedNormalRows
from aosr.physics.wall_reflections import lane_reflection_sources
from aosr.geometry.report_surfaces import (
    WallScattering, ZonesByWall, mesh_partitions, validate_surface_partition, wall_scattering_by_wall)
from aosr.physics.wall_surfaces import zoned_wall_normal_impedances
from aosr.physics.fem_batch import lining_arguments, solve_fem_energies_many


@dataclass(frozen=True)
class _Shared:
    room: Room
    materials_by_wall: Mapping[Wall, SurfaceMaterial]
    fem_wall_impedances: FrequencyWallImpedances
    scattering_by_wall: Mapping[Wall, WallScattering] | None
    sound_speed_m_s: float
    density_kg_m3: float
    rho_c_pa_s_per_m: float
    capability: report.ReportCapability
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
    source_model: SourceModelSpec
    surfaces: WallSurfaceResponse
    construction_notes: dict[Wall, tuple[ConstructionNote, ...]]
    furniture: FurnitureReportInputs | None = None
    surface_zones_by_wall: ZonesByWall | None = None
    normal_rows: SharedNormalRows | None = None


def _solve_room(
    *, room: Room, sound_speed_m_s: float, density_kg_m3: float, materials_by_wall: Mapping[Wall, SurfaceMaterial],
    reflection_order_k: int, low_frequency_axis: LowFrequencyAxis,
    furniture: tuple[FurnitureRecord, ...] | None, surface_zones_by_wall: ZonesByWall | None,
) -> BoxSolved:
    """只依賴房間、材料與家具規格的材料求值、晚期混響及衰減各做一次；跟擺位無關，同一次搜尋的候選可以共用。"""
    fem_frequencies, report_frequencies = low_frequency_axis_frequencies(low_frequency_axis)
    notes: dict[Wall, tuple[ConstructionNote, ...]] = {}
    fem_walls = (zoned_wall_normal_impedances(room, surface_zones_by_wall, fem_frequencies,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, notes_by_wall=notes)[0]
        if surface_zones_by_wall else _prepare_fem_impedances(materials_by_wall, fem_frequencies,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, notes_by_wall=notes))
    surfaces, t60, f_s_hz, late_result, decay = _prepare_late_family(
        room=room, materials_by_wall=materials_by_wall,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
        report_frequencies_hz=report_frequencies, reflection_order_k=reflection_order_k,
        furniture=furniture, surface_zones_by_wall=surface_zones_by_wall,
    )
    for wall, items in surfaces.notes_by_wall.items():
        merge_construction_notes(notes, wall, items)
    return BoxSolved(
        fem_wall_impedances=fem_walls, surfaces=surfaces, construction_notes=notes, t60=t60, f_s_hz=f_s_hz,
        late_result=late_result, decay=decay,
        furniture_rows=furniture_rows(furniture, report_frequencies, GEOMETRIC_BAND_FREQUENCIES_HZ,
                                      density_kg_m3 * sound_speed_m_s))


def _box_key(
    *, room: Room, sound_speed_m_s: float, density_kg_m3: float, materials_by_wall: Mapping[Wall, SurfaceMaterial],
    scattering_by_wall: Mapping[Wall, WallScattering] | None, reflection_order_k: int, low_frequency_axis: LowFrequencyAxis,
    furniture: tuple[FurnitureRecord, ...] | None, surface_zones_by_wall: ZonesByWall | None,
) -> str:
    return room_key("box", room=room, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3,
                    materials_by_wall=materials_by_wall, scattering_by_wall=scattering_by_wall,
                    reflection_order_k=reflection_order_k, low_frequency_axis=low_frequency_axis,
                    furniture=furniture, surface_zones_by_wall=surface_zones_by_wall)


def prepare_box_room(
    *, room: Room, sound_speed_m_s: float, density_kg_m3: float, materials_by_wall: Mapping[Wall, SurfaceMaterial],
    scattering_by_wall: Mapping[Wall, WallScattering] | None, reflection_order_k: int, low_frequency_axis: LowFrequencyAxis,
    furniture: tuple[AbsoluteFurniture, ...] | None, surface_zones_by_wall: ZonesByWall | None,
) -> RoomPreparation:
    """長方形房間只看房間與材料的那一段先算好，連同鑰匙交給同一間房的候選（:func:`solve_reports` 的 ``preparation``）。"""
    _checked_walls(room, materials_by_wall, surface_zones_by_wall)
    records = furniture_records(furniture)
    return RoomPreparation(
        _box_key(room=room, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3, materials_by_wall=materials_by_wall,
                 scattering_by_wall=scattering_by_wall, reflection_order_k=reflection_order_k,
                 low_frequency_axis=low_frequency_axis, furniture=records, surface_zones_by_wall=surface_zones_by_wall),
        _solve_room(room=room, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3,
                    materials_by_wall=materials_by_wall, reflection_order_k=reflection_order_k,
                    low_frequency_axis=low_frequency_axis, furniture=records, surface_zones_by_wall=surface_zones_by_wall))


def _checked_walls(room: Room, materials_by_wall: Mapping[Wall, SurfaceMaterial],
                   surface_zones_by_wall: ZonesByWall | None) -> None:
    if surface_zones_by_wall is None:
        _checked_material_walls(materials_by_wall)
    else:
        validate_surface_partition(room, surface_zones_by_wall)


def _prepare(
    *, source_model: SourceModelSpec, room: Room, sound_speed_m_s: float, density_kg_m3: float,
    impedance_by_wall: Mapping[Wall, object] | None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial],
    scattering_by_wall: Mapping[Wall, WallScattering] | None,
    capability: report.ReportCapability | None,
    reflection_order_k: int, low_frequency_axis: LowFrequencyAxis,
    furniture: tuple[AbsoluteFurniture, ...] | None = None, contact_rel: float | None = None,
    surface_zones_by_wall: ZonesByWall | None = None, preparation: RoomPreparation | None = None,
) -> _Shared:
    """只依賴房間的材料、權重、晚期混響及衰減各做一次；``preparation`` 是同一間房已經算好的那一份，鑰匙不符就拒收。"""
    if furniture and contact_rel is None:
        raise ValueError("有家具時必須提供 contact_rel（家具幾何接觸界線）")
    # 舊實數格只守已驗輸入的契約；物理求值一律從材料取。
    if impedance_by_wall is not None:
        report._wall_impedances(impedance_by_wall)
    _checked_walls(room, materials_by_wall, surface_zones_by_wall)
    fem_frequencies, report_frequencies = low_frequency_axis_frequencies(low_frequency_axis)
    rho_c = density_kg_m3 * sound_speed_m_s
    records = furniture_records(furniture)
    if preparation is None:
        solved = _solve_room(room=room, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3,
                             materials_by_wall=materials_by_wall, reflection_order_k=reflection_order_k,
                             low_frequency_axis=low_frequency_axis, furniture=records,
                             surface_zones_by_wall=surface_zones_by_wall)
    else:
        given = checked_solved(preparation, _box_key(
            room=room, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3, materials_by_wall=materials_by_wall,
            scattering_by_wall=scattering_by_wall, reflection_order_k=reflection_order_k,
            low_frequency_axis=low_frequency_axis, furniture=records, surface_zones_by_wall=surface_zones_by_wall))
        if not isinstance(given, BoxSolved):
            raise ValueError("共用的房間預備不是長方形房間的")
        solved = given
    return _Shared(
        source_model=source_model, room=room, fem_wall_impedances=solved.fem_wall_impedances,
        surface_zones_by_wall=surface_zones_by_wall,
        materials_by_wall=materials_by_wall,
        scattering_by_wall=wall_scattering_by_wall(scattering_by_wall, surface_zones_by_wall),
        sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3,
        rho_c_pa_s_per_m=rho_c,
        capability=capability if capability is not None else report._unchecked_capability(materials_by_wall, surface_zones_by_wall),
        reflection_order_k=reflection_order_k, low_frequency_axis=low_frequency_axis,
        fem_frequencies_hz=fem_frequencies, report_frequencies_hz=report_frequencies,
        t60=solved.t60, f_s_hz=solved.f_s_hz,
        full_weights=crossover_weights(report_frequencies, solved.f_s_hz),
        dense_weights=crossover_weights(GEOMETRIC_BAND_FREQUENCIES_HZ, solved.f_s_hz),
        late_result=solved.late_result, decay=solved.decay, surfaces=solved.surfaces,
        construction_notes=solved.construction_notes,
        furniture=furniture_report_inputs(furniture, (room.Lx, room.Ly, room.Lz),
            report_frequencies, GEOMETRIC_BAND_FREQUENCIES_HZ, rho_c, contact_rel=contact_rel, rows=solved.furniture_rows),
    )


def _prepare_fem_impedances(
    materials_by_wall: Mapping[Wall, SurfaceMaterial | None], frequencies_hz: tuple[float, ...],
    *, density_kg_m3: float, sound_speed_m_s: float,
    notes_by_wall: dict[Wall, tuple[ConstructionNote, ...]] | None = None,
) -> FrequencyWallImpedances:
    """正式有限元素準備：六面材料只從垂直入射單一來源取值。"""
    return wall_normal_impedances(materials_by_wall, frequencies_hz,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, notes_by_wall=notes_by_wall)


def _prepare_late_family(
    *, room: Room, materials_by_wall: Mapping[Wall, SurfaceMaterial],
    density_kg_m3: float, sound_speed_m_s: float,
    report_frequencies_hz: tuple[float, ...], reflection_order_k: int,
    furniture: Sequence[FurnitureRecord] | None = None,
    surface_zones_by_wall: ZonesByWall | None = None,
) -> tuple[WallSurfaceResponse, dict[float, float], float, LateEnergyOrderResult, report._ReportLateDecay]:
    """每場景一次求聯集軸；各消費者只取自己的精確頻點，註記留在響應裡。"""
    if surface_zones_by_wall:
        from aosr.physics.three_lane_report_zones import prepare_zoned_late_family
        return prepare_zoned_late_family(room=room, zones=surface_zones_by_wall,
            density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
            report_frequencies_hz=report_frequencies_hz, reflection_order_k=reflection_order_k, furniture=furniture)
    axis = tuple(sorted(set(report_frequencies_hz) | set(LATE_DECAY_FREQUENCIES_HZ)
                        | set(SCHROEDER_T60_BANDS_HZ)))
    surfaces = wall_surface_response(materials_by_wall, axis,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    rho_c = density_kg_m3 * sound_speed_m_s
    late_surfaces = surfaces
    if furniture:
        af = furniture_absorption_area_m2(furniture, axis, rho_c)
        late_surfaces = replace(surfaces, absorption_by_wall=furniture_adjusted_absorption(
            room, axis, surfaces.absorption_by_wall, af))
    epsilon = room_air_absorption_fraction(room, axis)
    late_surfaces = replace(late_surfaces, absorption_by_wall={wall: tuple(air_adjusted_absorption(row, epsilon))
        for wall, row in late_surfaces.absorption_by_wall.items()})
    t60, f_s_hz = report._eyring_t60_and_schroeder(room, late_surfaces.band_rows(SCHROEDER_T60_BANDS_HZ))
    late = solve_geometric_late_energy(room=room, rho_c_pa_s_per_m=rho_c,
        frequencies_hz=report_frequencies_hz, absorption_by_wall=late_surfaces.named_rows(report_frequencies_hz),
        reflection_order_k=reflection_order_k)
    decay = report._solve_report_late_decay(room=room,
        absorption_by_wall=late_surfaces.named_rows(LATE_DECAY_FREQUENCIES_HZ),
        rho_c_pa_s_per_m=rho_c, sound_speed_m_s=sound_speed_m_s)
    return surfaces, t60, f_s_hz, late, decay


def _dense_early(
    shared: _Shared, sources: Mapping[str, Point], receivers: Mapping[str, Point],
) -> tuple[dict[tuple[str, str], GeometricEarlyResult], dict[Wall, tuple[ConstructionNote, ...]]]:
    """0.5 Hz 密軸早期路全部組一次求（老闆 12-04 高頻改整批算），連同構造牆說明。"""
    notes: dict[Wall, tuple[ConstructionNote, ...]] = {}
    dense = report_geometry.solve_dense_report_lanes(
        source_model=shared.source_model, room=shared.room, sources=sources, receivers=receivers,
        scattering_by_wall=shared.scattering_by_wall, rho_c_pa_s_per_m=shared.rho_c_pa_s_per_m,
        sound_speed_m_s=shared.sound_speed_m_s, reflection_order_k=shared.reflection_order_k,
        furniture_inputs=None if shared.furniture is None else shared.furniture.dense,
        materials_by_wall=shared.materials_by_wall, density_kg_m3=shared.density_kg_m3, notes_by_wall=notes,
        surface_zones_by_wall=shared.surface_zones_by_wall)
    return dense, notes


def _with_normal_rows(shared: _Shared) -> _Shared:
    """細軸的垂直入射列只看房間與材料：整批喇叭與座位求一次，註記由每一對自己併（#1974）。"""
    sources = lane_reflection_sources(shared.materials_by_wall, shared.report_frequencies_hz,
        rho_c_pa_s_per_m=shared.rho_c_pa_s_per_m, sound_speed_m_s=shared.sound_speed_m_s,
        density_kg_m3=shared.density_kg_m3, surface_zones_by_wall=shared.surface_zones_by_wall, room=shared.room)
    return replace(shared, normal_rows=SharedNormalRows.of(sources))


def _pair_report(
    shared: _Shared, source: Point, receiver: Point, fem_energy: tuple[float, ...],
    dense_early: GeometricEarlyResult, dense_notes: Mapping[Wall, tuple[ConstructionNote, ...]],
) -> report.ThreeLaneReport:
    """每一對只求細軸鏡像法（密軸早期路已整批求好），並以同一段接合、組表程式產生報表。"""
    notes = dict(shared.construction_notes)
    for wall, items in dense_notes.items():
        merge_construction_notes(notes, wall, items)
    geometric, dense_early = report_geometry._solve_both_geometric_report_lanes(
        source_model=shared.source_model,
        room=shared.room, source=source, receiver=receiver,
        materials_by_wall=shared.materials_by_wall, surface_zones_by_wall=shared.surface_zones_by_wall,
        density_kg_m3=shared.density_kg_m3, notes_by_wall=notes,
        scattering_by_wall=shared.scattering_by_wall,
        rho_c_pa_s_per_m=shared.rho_c_pa_s_per_m,
        sound_speed_m_s=shared.sound_speed_m_s,
        reflection_order_k=shared.reflection_order_k,
        report_frequencies_hz=shared.report_frequencies_hz,
        late_result=shared.late_result,
        furniture=None if shared.furniture is None else shared.furniture.fine.absolute_furniture,
        contact_rel=None if shared.furniture is None else shared.furniture.contact_rel,
        furniture_inputs=shared.furniture,
        dense_early=dense_early, normal_rows=shared.normal_rows,
    )
    if len(fem_energy) != len(shared.fem_frequencies_hz):
        raise ValueError("有限元素能量數量必須等於當次有限元素頻率軸")
    fem_by_frequency = dict(zip(shared.fem_frequencies_hz, fem_energy, strict=True))
    fem_pressure_by_frequency = report._fem_pressures_by_frequency(
        fem_energy, shared.fem_frequencies_hz
    )
    points = report.stitch_energy_points(
        frequencies_hz=shared.report_frequencies_hz,
        fem_energy_by_frequency=fem_by_frequency,
        geometric_lane=geometric,
        geometric_indices=tuple(range(len(shared.report_frequencies_hz))),
        weights=shared.full_weights,
        fem_pressure_by_frequency=fem_pressure_by_frequency,
    )
    raw = report._report_result(
        capability=shared.capability,
        low_frequency_axis=shared.low_frequency_axis,
        f_s_hz=shared.f_s_hz, t60=shared.t60,
        fem_frequencies=shared.fem_frequencies_hz,
        fem_energy=fem_energy, full_weights=shared.full_weights,
        geometric=geometric, dense_early=dense_early,
        dense_weights=shared.dense_weights,
        late_decay=shared.decay.result,
        decay_unavailable_by_center_hz=shared.decay.unavailable_by_center_hz,
        points=points, fem_by_frequency=fem_by_frequency,
    )

    return replace(raw, construction_notes_by_wall={wall.wall_name(): items for wall, items in notes.items()} or None)


def _injected_energies(
    energies: Mapping[tuple[str, str], Sequence[float]],
    sources: Mapping[str, Point], receivers: Mapping[str, Point], n: int,
) -> dict[tuple[str, str], tuple[float, ...]]:
    """完整注入才可接合，正規化為純 float tuple；缺項不自行求解。"""
    if set(energies) != {(source, receiver) for source in sources for receiver in receivers}:
        raise ValueError("fem_energies 鍵集合必須恰好等於所有喇叭與座位組合")
    if any(not isinstance(values, Sequence) or isinstance(values, (str, bytes))
           for values in energies.values()):
        raise ValueError("fem_energies 必須是數值序列，不能是 str 或 bytes")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           for values in energies.values() for value in values):
        raise ValueError("fem_energies 每個值必須是 int 或 float，不能是 bool")
    try:
        normalized: dict[tuple[str, str], tuple[float, ...]] = {}
        for pair, values in energies.items():
            floats = tuple(float(value) for value in values)
            pressures = getattr(values, "pressures", None)
            normalized[pair] = (
                floats
                if not pressures
                else report.FemEnergyValues(
                    floats,
                    tuple(complex(value) for value in pressures),
                )
            )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("fem_energies 必須是有限非負數值序列") from exc
    if any(len(values) != n for values in normalized.values()):
        raise ValueError("fem_energies 長度必須等於有限元素頻率軸")
    if any(
        len(getattr(values, "pressures", ())) not in (0, len(values))
        for values in normalized.values()
    ):
        raise ValueError("fem_energies 的聲壓數量必須等於有限元素頻率軸")
    if any(not math.isfinite(value) or math.copysign(1.0, value) < 0.0
           for values in normalized.values() for value in values):
        raise ValueError("fem_energies 必須是有限非負能量")
    return normalized


def _check_direct_paths(shared: _Shared, sources: Mapping[str, Point], receivers: Mapping[str, Point]) -> None:
    """有限元素前逐對拒收所有被擋直達，列齊喇叭、座位與家具代號。"""
    if shared.furniture is None:
        return
    lane = shared.furniture.fine
    blockers = direct_path_blockers({name: point.as_tuple() for name, point in sources.items()},
        {name: point.as_tuple() for name, point in receivers.items()}, lane.furniture, margin_m=lane.margin_m)
    reasons = [f"喇叭 {source} → 座位 {receiver}：家具 {'、'.join(items)}"
               for (source, receiver), items in blockers.items() if items]
    if reasons:
        raise ValueError("直達路徑被家具擋住，不符合擺位要求；" + "；".join(reasons))


def _one_by_one_energies(shared: _Shared, sources: Mapping[str, Point], receivers: Mapping[str, Point],
                         linings: Mapping[str, PlanLining]) -> dict[tuple[str, str], tuple[float, ...]]:
    """單份入口：每一對各解一次有限元素。"""
    return {
        (source_name, receiver_name): report._solve_fem_energy(
            room=shared.room, source=source, receiver=receiver, wall_impedances=shared.fem_wall_impedances,
            frequencies_hz=shared.fem_frequencies_hz, density_kg_m3=shared.density_kg_m3,
            sound_speed_m_s=shared.sound_speed_m_s, **lining_arguments(linings))
        for source_name, source in sources.items() for receiver_name, receiver in receivers.items()}


def solve_reports(
    *, source_model: SourceModelSpec, room: Room, sources: Mapping[str, Point], receivers: Mapping[str, Point],
    sound_speed_m_s: float, density_kg_m3: float,
    impedance_by_wall: Mapping[Wall, object] | None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial],
    scattering_by_wall: Mapping[Wall, WallScattering] | None,
    capability: report.ReportCapability | None,
    reflection_order_k: int, low_frequency_axis: LowFrequencyAxis,
    batch_fem: bool,
    fem_energies: Mapping[tuple[str, str], Sequence[float]] | None = None,
    furniture: tuple[AbsoluteFurniture, ...] | None = None, contact_rel: float | None = None,
    surface_zones_by_wall: ZonesByWall | None = None, preparation: RoomPreparation | None = None,
) -> dict[tuple[str, str], report.ThreeLaneReport]:
    """單份與候選共用同一份材料、準備和逐對接合，僅有限元素入口依模式選擇。"""
    if fem_energies is not None and not batch_fem:
        raise ValueError("注入 fem_energies 必須使用 batch_fem=True")
    if not sources or not receivers:
        raise ValueError("sources 與 receivers 都不能是空的")
    injected = (None if fem_energies is None else _injected_energies(
        fem_energies, sources, receivers, len(low_frequency_axis_frequencies(low_frequency_axis)[0])))
    directivity = directivity_to_apply(source_model)
    if directivity is not None:
        for name, source in sources.items():
            if directivity[1] == source:
                raise ValueError(f"source_model.aim_m 與聲源 {name} 重合")
    shared = _prepare(
        source_model=source_model, room=room, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3,
        impedance_by_wall=impedance_by_wall, materials_by_wall=materials_by_wall, scattering_by_wall=scattering_by_wall,
        capability=capability, reflection_order_k=reflection_order_k,
        low_frequency_axis=low_frequency_axis,
        furniture=furniture, contact_rel=contact_rel, surface_zones_by_wall=surface_zones_by_wall, preparation=preparation,
    )
    _check_direct_paths(shared, sources, receivers)
    # 貼在原牆上的材料佔真的體積（#2168），三個有限元素入口讀同一份；能量由外面給時只用表面阻抗，不算這一格。
    linings = {} if injected is not None else room_linings(
        materials_by_wall, surface_zones_by_wall, frequencies_hz=shared.fem_frequencies_hz,
        density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    if injected is not None:
        energies = injected
    elif surface_zones_by_wall:
        walls, zones = zoned_wall_normal_impedances(room, surface_zones_by_wall, shared.fem_frequencies_hz,
            density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
        energies = solve_fem_energies_many(room=room, candidates={"case": (sources, receivers)},
            wall_impedances=walls, zone_impedances=zones, partitions=mesh_partitions(room, surface_zones_by_wall),
            frequencies_hz=shared.fem_frequencies_hz, density_kg_m3=density_kg_m3,
            sound_speed_m_s=sound_speed_m_s, **lining_arguments(linings))["case"]
    elif batch_fem:
        energies = report._solve_fem_energies(
            room=room, sources=sources, receivers=receivers,
            wall_impedances=shared.fem_wall_impedances,
            frequencies_hz=shared.fem_frequencies_hz,
            density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s, **lining_arguments(linings),
        )
    else:
        energies = _one_by_one_energies(shared, sources, receivers, linings)
    dense, dense_notes = _dense_early(shared, sources, receivers)
    shared = _with_normal_rows(shared)
    return {
        (source_name, receiver_name): _pair_report(
            shared, source, receiver, energies[(source_name, receiver_name)],
            dense[(source_name, receiver_name)], dense_notes,
        )
        for source_name, source in sources.items()
        for receiver_name, receiver in receivers.items()
    }


def _checked_material_walls(materials_by_wall: Mapping[Wall, SurfaceMaterial]) -> None:
    """構造場景沒有六個固定浮點數；守六面材料及固定面的正有限阻抗。"""
    if set(materials_by_wall) != set(Wall.all()):
        raise ValueError("materials_by_wall 必須恰好包含六面牆")
    for wall, material in materials_by_wall.items():
        if isinstance(material, ConstantImpedance):
            value = material.impedance_pa_s_m
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{wall.wall_name()} 必須是正有限實數阻抗")
