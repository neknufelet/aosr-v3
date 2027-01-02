"""三路報表的細軸與密軸幾何路包裝；共用材料、散射與家具輸入。"""
from __future__ import annotations

from collections.abc import Mapping

from aosr.config.frequency_axis import GEOMETRIC_LANE_FREQUENCIES_HZ, GEOMETRIC_BAND_FREQUENCIES_HZ
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstructionNote, SurfaceMaterial
from aosr.physics.wall_reflections import lane_reflection_sources
from aosr.physics.wall_surfaces import ZoneAbsorption, zoned_wall_surface_response
from aosr.geometry.report_surfaces import WallScattering, ZonesByWall
from aosr.physics.geometric_lane import (
    GeometricEarlyResult, GeometricLaneResult, solve_geometric_early_lane, solve_geometric_lane,
)
from aosr.physics.furniture_scene import FurnitureLaneInputs, FurnitureReportInputs, furniture_lane_inputs
from aosr.geometry.report_furniture import AbsoluteFurniture
from aosr.physics.late_energy import LateEnergyOrderResult
from aosr.physics.shared_normal_rows import SharedNormalRows, share_normal_rows
from aosr.geometry.report_source import SourceModelSpec
from aosr.physics.three_lane_report_materials import _scattering_by_name


def _solve_geometric_report_lane(
    *,
    source_model: SourceModelSpec,
    room: Room,
    source: Point,
    receiver: Point,
    scattering_by_wall: Mapping[Wall, WallScattering] | None,
    rho_c_pa_s_per_m: float,
    sound_speed_m_s: float,
    reflection_order_k: int,
    frequencies_hz: tuple[float, ...] = GEOMETRIC_LANE_FREQUENCIES_HZ,
    late_result: LateEnergyOrderResult | None = None,
    furniture: tuple[AbsoluteFurniture, ...] | None = None,
    contact_rel: float | None = None,
    furniture_inputs: FurnitureLaneInputs | None = None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial],
    density_kg_m3: float | None = None,
    notes_by_wall: dict[Wall, tuple[ConstructionNote, ...]] | None = None,
    surface_zones_by_wall: ZonesByWall | None = None,
    normal_rows: SharedNormalRows | None = None,
) -> GeometricLaneResult:
    if furniture and contact_rel is None:
        raise ValueError("有家具時必須提供 contact_rel（家具幾何接觸界線）")
    sources = share_normal_rows(lane_reflection_sources(materials_by_wall, frequencies_hz,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3,
        notes_by_wall=notes_by_wall, surface_zones_by_wall=surface_zones_by_wall, room=room), normal_rows)
    absorption_by_wall: Mapping[str, tuple[float, ...]] | None = None
    absorption_by_zone: ZoneAbsorption | None = None
    if surface_zones_by_wall and late_result is None:
        surfaces = zoned_wall_surface_response(room, surface_zones_by_wall, frequencies_hz,
            density_kg_m3=sources.density_kg_m3, sound_speed_m_s=sound_speed_m_s)
        absorption_by_wall = surfaces.named_rows(frequencies_hz)
        absorption_by_zone = surfaces.named_zone_rows(frequencies_hz)
    return solve_geometric_lane(
        absorption_by_wall=absorption_by_wall, absorption_by_zone=absorption_by_zone,
        source_model=source_model,
        room=room,
        source=source,
        receiver=receiver,
        sound_speed_m_s=sound_speed_m_s,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m,
        frequencies_hz=frequencies_hz,
        impedance_by_wall={} if sources.has_rectangle_zones else sources.normal_rows(), reflection_sources=sources,
        scattering_by_wall=_scattering_by_name(scattering_by_wall, frequencies_hz),
        reflection_order_k=reflection_order_k,
        late_result=late_result,
        furniture=furniture_inputs if furniture_inputs is not None else furniture_lane_inputs(
            furniture, (room.Lx, room.Ly, room.Lz), frequencies_hz, rho_c_pa_s_per_m, contact_rel=contact_rel),
    )



def _solve_dense_geometric_report_lane(
    *,
    source_model: SourceModelSpec,
    room: Room,
    source: Point,
    receiver: Point,
    scattering_by_wall: Mapping[Wall, WallScattering] | None,
    rho_c_pa_s_per_m: float,
    sound_speed_m_s: float,
    reflection_order_k: int,
    furniture: tuple[AbsoluteFurniture, ...] | None = None,
    contact_rel: float | None = None,
    furniture_inputs: FurnitureLaneInputs | None = None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial],
    density_kg_m3: float | None = None,
    notes_by_wall: dict[Wall, tuple[ConstructionNote, ...]] | None = None,
    surface_zones_by_wall: ZonesByWall | None = None,
) -> GeometricEarlyResult:
    if furniture and contact_rel is None:
        raise ValueError("有家具時必須提供 contact_rel（家具幾何接觸界線）")
    sources = lane_reflection_sources(materials_by_wall, GEOMETRIC_BAND_FREQUENCIES_HZ,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3,
        notes_by_wall=notes_by_wall, surface_zones_by_wall=surface_zones_by_wall, room=room)
    return solve_geometric_early_lane(
        source_model=source_model,
        room=room,
        source=source,
        receiver=receiver,
        sound_speed_m_s=sound_speed_m_s,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m,
        frequencies_hz=GEOMETRIC_BAND_FREQUENCIES_HZ,
        impedance_by_wall={} if sources.has_rectangle_zones else sources.normal_rows(), reflection_sources=sources,
        scattering_by_wall=_scattering_by_name(scattering_by_wall, GEOMETRIC_BAND_FREQUENCIES_HZ),
        reflection_order_k=reflection_order_k,
        furniture=furniture_inputs if furniture_inputs is not None else furniture_lane_inputs(
            furniture, (room.Lx, room.Ly, room.Lz), GEOMETRIC_BAND_FREQUENCIES_HZ,
            rho_c_pa_s_per_m, contact_rel=contact_rel),
    )



def solve_dense_report_lanes(
    *,
    source_model: SourceModelSpec,
    room: Room,
    sources: Mapping[str, Point],
    receivers: Mapping[str, Point],
    scattering_by_wall: Mapping[Wall, WallScattering] | None,
    rho_c_pa_s_per_m: float,
    sound_speed_m_s: float,
    reflection_order_k: int,
    furniture_inputs: FurnitureLaneInputs | None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial],
    density_kg_m3: float | None,
    notes_by_wall: dict[Wall, tuple[ConstructionNote, ...]],
    surface_zones_by_wall: ZonesByWall | None = None,
) -> dict[tuple[str, str], GeometricEarlyResult]:
    """0.5 Hz 密軸早期路：一間房全部聲源×座位一次建常數、一次求值（:func:`solve_dense_early_lanes`，老闆 12-04）。

    逐組那一支 :func:`_solve_dense_geometric_report_lane` 留給單組考卷與對照；報表一律走這一支。
    構造牆的說明併進 ``notes_by_wall``（全部組實際打到的角一起求一次）。
    陣列核心要 JAX：求解時才載入，物理那一層載入時不帶 JAX（行程的 JAX 設定要在第一次載入前寫好）。"""
    from aosr.physics.geometric_early_dense import solve_dense_early_lanes

    reflection = lane_reflection_sources(materials_by_wall, GEOMETRIC_BAND_FREQUENCIES_HZ,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m, sound_speed_m_s=sound_speed_m_s, density_kg_m3=density_kg_m3,
        notes_by_wall=notes_by_wall, surface_zones_by_wall=surface_zones_by_wall, room=room)
    return solve_dense_early_lanes(
        source_model=source_model, room=room, sources=sources, receivers=receivers,
        sound_speed_m_s=sound_speed_m_s, rho_c_pa_s_per_m=rho_c_pa_s_per_m, reflection_sources=reflection,
        scattering_by_wall=_scattering_by_name(scattering_by_wall, GEOMETRIC_BAND_FREQUENCIES_HZ),
        reflection_order_k=reflection_order_k, furniture=furniture_inputs)


def _solve_both_geometric_report_lanes(
    *,
    source_model: SourceModelSpec,
    room: Room,
    source: Point,
    receiver: Point,
    scattering_by_wall: Mapping[Wall, WallScattering] | None,
    rho_c_pa_s_per_m: float,
    sound_speed_m_s: float,
    reflection_order_k: int,
    report_frequencies_hz: tuple[float, ...] = GEOMETRIC_LANE_FREQUENCIES_HZ,
    late_result: LateEnergyOrderResult | None = None,
    furniture: tuple[AbsoluteFurniture, ...] | None = None,
    contact_rel: float | None = None,
    furniture_inputs: FurnitureReportInputs | None = None,
    materials_by_wall: Mapping[Wall, SurfaceMaterial],
    density_kg_m3: float | None = None,
    notes_by_wall: dict[Wall, tuple[ConstructionNote, ...]] | None = None,
    surface_zones_by_wall: ZonesByWall | None = None,
    dense_early: GeometricEarlyResult | None = None,
    normal_rows: SharedNormalRows | None = None,
) -> tuple[GeometricLaneResult, GeometricEarlyResult]:
    """細軸幾何路與 0.5 Hz 密軸早期路各解一次，回傳兩者。

    兩路吃的是**同一個** ``reflection_order_k``；頻帶平均那一支再比一次三者相等
    （:func:`~aosr.physics.geometric_lane.average_geometric_lane_to_bands_with_dense_early`）。
    ``normal_rows`` 是同一個候選共用的細軸垂直入射列（:mod:`aosr.physics.shared_normal_rows`）；沒給就這一對自己求。
    """
    geometric = _solve_geometric_report_lane(
        source_model=source_model,
        room=room,
        source=source,
        receiver=receiver,
        materials_by_wall=materials_by_wall, density_kg_m3=density_kg_m3, notes_by_wall=notes_by_wall,
        surface_zones_by_wall=surface_zones_by_wall,
        scattering_by_wall=scattering_by_wall,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m,
        sound_speed_m_s=sound_speed_m_s,
        reflection_order_k=reflection_order_k,
        frequencies_hz=report_frequencies_hz,
        late_result=late_result,
        furniture=furniture, contact_rel=contact_rel,
        furniture_inputs=None if furniture_inputs is None else furniture_inputs.fine,
        normal_rows=normal_rows,
    )
    if dense_early is not None:
        return geometric, dense_early
    dense_early = _solve_dense_geometric_report_lane(
        source_model=source_model,
        room=room,
        source=source,
        receiver=receiver,
        materials_by_wall=materials_by_wall, density_kg_m3=density_kg_m3, notes_by_wall=notes_by_wall,
        surface_zones_by_wall=surface_zones_by_wall,
        scattering_by_wall=scattering_by_wall,
        rho_c_pa_s_per_m=rho_c_pa_s_per_m,
        sound_speed_m_s=sound_speed_m_s,
        reflection_order_k=reflection_order_k,
        furniture=furniture, contact_rel=contact_rel,
        furniture_inputs=None if furniture_inputs is None else furniture_inputs.dense,
    )
    return geometric, dense_early

