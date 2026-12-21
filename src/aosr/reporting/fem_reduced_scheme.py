"""從一份方案交出替身方程式要的完整模型算子（#561）。

方案先過 ``checked_scheme_inputs``（長方體同 ``checked_inputs``），房間與空氣取驗過的第一對輸入（跟 :mod:`aosr.reporting.fem_slices` 同一個取法），
喇叭取方案的兩支、座位取座位組的每一點；物理身分照現行入口算好一起交出去，存替身時記進 manifest。
網格上限預設是正式的有限元素交界頻率。
"""
from __future__ import annotations

from collections.abc import Sequence

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ, low_frequency_axis_frequencies
from aosr.geometry.plan_zones import ZoneCell, zone_layer
from aosr.geometry.shoebox import Point
from aosr.physics import report_io
from aosr.physics.fem_helmholtz import Impedance
from aosr.physics.report_plan import RoomPlan, ordered_corner_zones
from aosr.physics.report_surfaces import mesh_partitions
from aosr.physics.fem_reduced import FullOperators, export_plan_operators, export_room_operators
from aosr.physics.fem_reduced_boundary import boundary_patches
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.scheme import Scheme, effective_plan, plan_limits
from aosr.reporting.stage_three_plan import corner_rows
from aosr.reporting.validation import checked_scheme_inputs


def scheme_points(scheme: Scheme) -> tuple[dict[str, Point], dict[str, Point]]:
    """方案的喇叭與座位座標（名字 → 點，座位照座位組的順序）：匯出算子與核替身位置走同一個取法。"""
    return dict(scheme.speakers), {point.receiver_id: Point(*point.position_m) for point in scheme.receiver_set.points}


def export_operators(
    scheme: Scheme, *, capabilities: CapabilityTable, directivity: DirectivityDefaults,
    max_frequency_hz: float = FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
) -> FullOperators:
    """K、M、每面片 B、每支喇叭的點源右側、每個座位的取值列、網格雜湊與物理身分。

    非長方形房間（#1403 第四刀 e3）走房間殼網格（:func:`export_plan_operators`，跟第二階段同一張）：設計面片照舊是
    外框牆整面或分區，斜牆照它自己的材質當固定圖層，阻抗列在方案的低頻軸上；切了角卻沒給斜牆材質就停。
    斜牆分了區（#2026）的那一角，網格照分區切；每一區是一片設計面片（#2026 第二棒，面片代號「角名@區代號」），
    只有整面斜牆還是固定圖層。
    """
    checked, documents = checked_scheme_inputs(scheme, capabilities=capabilities, directivity=directivity)
    inputs = next(iter(documents.values()))[1]
    if effective_plan(checked.scene.plan, checked.scene.room_m) is not None:
        return _plan_operators(checked, inputs, capabilities=capabilities, directivity=directivity,
                               max_frequency_hz=max_frequency_hz)
    partitions = mesh_partitions(inputs.room_m, inputs.surface_zones_by_wall or {})
    if partitions:
        sources, receivers = scheme_points(checked)
        return export_room_operators(
            inputs.room_m, sources, receivers, density_kg_m3=inputs.density_kg_m3,
            sound_speed_m_s=inputs.sound_speed_m_s,
            physics_identity=physics_identity(capabilities=capabilities, directivity=directivity),
            max_frequency_hz=max_frequency_hz, partitions=partitions)
    solved = report_io.solver_inputs(inputs)
    sources, receivers = scheme_points(checked)
    return export_room_operators(
        solved.room, sources, receivers, density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s,
        physics_identity=physics_identity(capabilities=capabilities, directivity=directivity),
        max_frequency_hz=max_frequency_hz)


def _plan_operators(scheme: Scheme, inputs: report_io.ReportInput, *, capabilities: CapabilityTable,
                    directivity: DirectivityDefaults, max_frequency_hz: float) -> FullOperators:
    """房間殼的完整模型：分區照外框牆座標（跟第二階段那一路同一個取法），斜牆阻抗照第二階段那一支在低頻軸上求值。"""
    plan = effective_plan(scheme.scene.plan, scheme.scene.room_m)
    assert plan is not None
    solved = report_io.solver_inputs(inputs)
    corners = scheme_fixed_rows(scheme)
    partitions = mesh_partitions(solved.room, inputs.surface_zones_by_wall or {})
    sources, receivers = scheme_points(scheme)
    return export_plan_operators(
        plan.plan_walls(solved.room), plan.frame(solved.room), plan_limits(), sources, receivers,
        patch_keys=boundary_patches({wall: tuple(cell[0] for cell in cells) for wall, cells in partitions.items()},
                                    corner_zone_ids(plan)),
        zones={wall.wall_name(): tuple(ZoneCell(name, u, v) for name, u, v in cells)
               for wall, cells in partitions.items()} or None,
        fixed_impedances={name: dict(row) for name, row in corners.items()},
        density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s,
        physics_identity=physics_identity(capabilities=capabilities, directivity=directivity),
        max_frequency_hz=max_frequency_hz,
        corner_zones={corner: tuple(ZoneCell(cell.id, cell.u_m, cell.v_m) for cell in cells)
                      for corner, cells in ordered_corner_zones(plan.corner_zones)} or None)


def scheme_corner_rows(scheme: Scheme) -> dict[str, dict[float, Impedance | None]]:
    """非長方形房間每一面斜牆在方案低頻軸上的阻抗（頻率 → 阻抗，None＝硬牆），長方體回空的；斜牆分了區（#2026）的
    那一角改列每一區（「角名.區代號」）。

    匯出完整模型與核替身配不配這份方案走同一支（第二階段那一支求值），所以斜牆換了材質，舊替身一定對不上。
    切了角卻沒給斜牆材質就停：斜牆跟著側牆的話，搜尋換側牆時斜牆會偷偷跟著換。"""
    plan = effective_plan(scheme.scene.plan, scheme.scene.room_m)
    if plan is None:
        return {}
    if scheme.scene.low_frequency_axis is None:
        raise ValueError("非長方形房間的替身要方案的低頻軸（low_frequency_axis）：斜牆阻抗照它列")
    axis = tuple(low_frequency_axis_frequencies(scheme.scene.low_frequency_axis)[0])
    rows = corner_rows(plan, scheme.scene.room_m, axis, density_kg_m3=scheme.scene.density_kg_m3,
                       sound_speed_m_s=scheme.scene.sound_speed_m_s)
    return {name: dict(zip(axis, row, strict=True)) for name, row in rows.items()}


def corner_zone_ids(plan: RoomPlan | None) -> dict[str, tuple[str, ...]]:
    """斜牆分區的區代號（角照 CORNERS、區照方案的區序）：每一區是替身的一片設計面片（#2026 第二棒）。"""
    if plan is None:
        return {}
    return {corner: tuple(cell.id for cell in cells) for corner, cells in ordered_corner_zones(plan.corner_zones)}


def scheme_fixed_rows(scheme: Scheme) -> dict[str, dict[float, Impedance | None]]:
    """替身的固定圖層那幾列：:func:`scheme_corner_rows` 拿掉斜牆分區（設計面片，#2026 第二棒），只剩整面斜牆。"""
    design = {zone_layer(corner, zone) for corner, zones in corner_zone_ids(scheme.scene.plan).items() for zone in zones}
    return {name: row for name, row in scheme_corner_rows(scheme).items() if name not in design}


def scheme_fixed_fields(scheme: Scheme, frequencies_hz: Sequence[float],
                        ) -> tuple[tuple[str, ...], tuple[tuple[Impedance | None, ...], ...]]:
    """替身該記的固定圖層（名字照字母序、在替身頻率軸上的阻抗列），跟 :func:`~aosr.physics.fem_reduced.fixed_fields` 同形。
    斜牆分區是設計面片（#2026 第二棒），不在這裡。"""
    rows = scheme_fixed_rows(scheme)
    try:
        return tuple(sorted(rows)), tuple(tuple(rows[name][float(f)] for f in frequencies_hz) for name in sorted(rows))
    except KeyError:
        raise ValueError("替身的頻率不在方案的低頻軸上，斜牆阻抗對不起來") from None
