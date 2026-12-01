"""第三階段的非長方形房間（#1403 第四刀 e3）：斜牆照開跑那一刻的初始材質固定，寫進方案。

沒自己給材質的斜牆本來跟它那一側的側牆一樣；第三階段會換側牆的材料，斜牆不能跟著換（KKT 11-30：斜牆照初始材質），
所以開跑（建替身、開搜尋）前把那一側側牆此刻的材質與散射寫進 ``scene.plan.corner_materials``。寫進去之後每一路算出來的數
跟寫之前逐位相同（第二階段那一路沒給就是照側牆取同一份），只是之後換側牆，斜牆留在原地。
"""
from __future__ import annotations

from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shoebox import Room, Wall
from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.materials.scattering import MaterialScattering
from aosr.physics.fem_helmholtz import Impedance, checked_impedance_rows
from aosr.physics.plan_layer_materials import PlanLayerMaterials, plan_wall_materials
from aosr.physics.report_io import solver_inputs
from aosr.physics.report_plan import PlanCornerMaterial, RoomPlan
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme, plan_limits
from aosr.reporting.validation import checked_scheme_inputs

STAGE_THREE_CORNERS_TEXT = "第三階段的斜牆照固定材質，每一面切出來的斜牆都要自己給材質（不跟著側牆換）："

# 側牆那一格只填了一個散射數字（不是材料自己帶的）時，寫進斜牆用的出處。
SIDE_WALL_SCATTERING_SOURCE = "跟這一側的側牆一樣（第三階段開跑時照初始材質固定）"


def pinned_corner_materials(scheme: Scheme, *, capabilities: CapabilityTable, directivity: DirectivityDefaults) -> Scheme:
    """切了角卻沒自己給材質的斜牆，照那一側側牆的初始材質與散射寫進 ``corner_materials``；長方體或都給了原樣交回。

    材質與散射從驗過的求解輸入取（:func:`~aosr.physics.report_io.solver_inputs`，固定阻抗唯一的出生地；散射已併進整面
    分區材料自己帶的），跟第二階段那一路「斜牆照側牆」取的是同一份。側牆分了區的那一側，斜牆本來就要自己給
    （方案驗證那一關擋了）；側牆是實測表的，斜牆還不收實測表，照實拒收。
    """
    scene = scheme.scene
    plan = scene.plan
    if plan is None:
        return scheme
    missing = corners_without_material(plan, scene.room_m)
    if not missing:
        return scheme
    _, documents = checked_scheme_inputs(scheme, capabilities=capabilities, directivity=directivity)
    solved = solver_inputs(next(iter(documents.values()))[1])
    zones = solved.surface_zones_by_wall or {}
    materials = plan_wall_materials(solved.materials_by_wall, solved.surface_zones_by_wall)
    scattering = solved.scattering_by_wall or {}
    frame = plan.frame(scene.room_m)
    added: dict[str, PlanCornerMaterial] = {}
    for corner in missing:
        wall = Wall.from_name(frame.box_wall(corner))
        if any(isinstance(cell, RectangleZone) for cell in zones.get(wall.wall_name(), ())):
            raise ValueError(f"{corner} 那一側的側牆 {wall.wall_name()} 分了區，斜牆要自己給材質（corner_materials）")
        value = scattering.get(wall)
        given = (value if value is None or isinstance(value, MaterialScattering)
                 else MaterialScattering(value=float(value), source=SIDE_WALL_SCATTERING_SOURCE))
        try:
            added[corner] = PlanCornerMaterial(material=materials[wall], scattering=given)
        except ValueError as exc:
            raise ValueError(f"{corner} 的斜牆照側牆 {wall.wall_name()} 取初始材質，取不進來：{exc}") from exc
    pinned = plan.model_copy(update={"corner_materials": {**(plan.corner_materials or {}), **added}})
    document = scheme.model_dump(mode="json")
    document["scene"]["plan"] = pinned.model_dump(mode="json")
    return Scheme.model_validate(document)


def corners_without_material(plan: RoomPlan, room: Room) -> tuple[str, ...]:
    """切出來（夠長、算數）卻沒有自己材質的斜牆，照角名排序。"""
    cut = {edge.wall for edge in plan.plan_walls(room).edges(plan_limits())} & set(CORNERS)
    return tuple(sorted(cut - set(plan.corner_materials or {})))


def corner_rows(plan: RoomPlan, room: Room, frequencies_hz: tuple[float, ...], *, density_kg_m3: float,
                sound_speed_m_s: float) -> dict[str, tuple[Impedance | None, ...]]:
    """每一面斜牆自己給的材質在這條頻率軸上的阻抗列（None＝硬牆）；切了角卻沒給材質就停。

    求值跟第二階段有限元素那一路（``fem_slices`` 的斜牆阻抗）同一支：六面求值函式只算那一面、再借六面那一支驗。"""
    missing = corners_without_material(plan, room)
    if missing:
        raise ValueError(STAGE_THREE_CORNERS_TEXT + "、".join(missing))
    layers = tuple(edge.wall for edge in plan.plan_walls(room).edges(plan_limits()))
    own = PlanLayerMaterials.of(plan.frame(room), layers, plan.corner_materials).own_normal_impedances(
        frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    return {corner: checked_impedance_rows(dict.fromkeys(Wall.all(), value), frequencies_hz)[Wall.X0]
            for corner, value in sorted(own.items())}
