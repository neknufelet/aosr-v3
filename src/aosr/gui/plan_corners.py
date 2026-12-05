"""網頁存檔與預覽前，由伺服器補上真正切到的斜牆初始材質。"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import cast

from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shoebox import Room
from aosr.gui.construction_input import drop_optional_nulls
from aosr.gui.material_names import registered_entry
from aosr.gui.material_surfaces import placement
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries
from aosr.physics.report_plan import PlanCornerMaterial, RoomPlan, plan_limits
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.zone_fill import is_fill_id
from aosr.reporting.stage_one_walls import _base


def opening_matcher(library: Sequence[LibraryEntry]) -> Callable[[SurfaceMaterial, ZoneDesign | None], bool]:
    """照材料種類認門或窗（內建照名字、其餘含材料設計器存的 construction 照位置分組 door_window），絕不看分區代號。"""
    builtin = {entry.id for entry in builtin_entries()}
    by_id = {entry.id: entry for entry in library}

    def opening(entry: LibraryEntry | None) -> bool:
        if entry is None:
            return False
        if entry.id in builtin:
            return re.search("[門窗]", entry.label) is not None
        return placement(entry).group == "door_window"

    def check(material: SurfaceMaterial, setting: ZoneDesign | None) -> bool:
        if opening(registered_entry(material, library)):
            return True
        named = setting.picked_entry if setting is not None else None
        return named is not None and opening(by_id.get(named))

    return check


def is_wall_base_zone(
    material: SurfaceMaterial,
    setting: ZoneDesign | None,
    *,
    library: Sequence[LibraryEntry],
    is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
) -> bool:
    """這一區是不是 01 側牆的一般底材：排掉門窗、03 貼層（mounted_on_wall）、03 指定做法與非牆面本身板材。"""
    if is_opening(material, setting) or isinstance(material, MountedOnWall):
        return False
    if setting is not None and (
        setting.mode == "fixed"
        or setting.backing_entry is not None
        or setting.replaced_entry is not None
        or setting.mounted_wall_scattering is not None
        or setting.kept_wall
    ):
        return False
    by_id = {entry.id: entry for entry in library}
    matched = (
        registered_entry(material, library),
        by_id.get(setting.picked_entry) if setting is not None and setting.picked_entry is not None else None,
        by_id.get(setting.replaced_entry) if setting is not None and setting.replaced_entry is not None else None,
    )
    return all(entry is None or placement(entry).group == "surface_itself" for entry in matched)


def _side_base_material(
    side: str,
    cells: list[object],
    listed: Mapping[str, ZoneDesign],
    library: Sequence[LibraryEntry],
    is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
) -> PlanCornerMaterial | None:
    """從側牆矩形分區取 01 一般底材：排掉門窗與 03 板材／貼層後優先取一般補滿區，找不到或不合就回 None。"""
    rectangles = [cell for cell in cells if isinstance(cell, dict) and cell.get("area") == "rectangle"]
    if not rectangles:
        return None
    try:
        parsed = [RectangleZone.model_validate(cell) for cell in rectangles]
        base_zones = [
            zone for zone in parsed
            if is_wall_base_zone(zone.material, listed.get(zone.id), library=library, is_opening=is_opening)
        ]
        fills = [zone for zone in base_zones if is_fill_id(zone.id)] or base_zones
        material, scattering = _base(side, fills)
        return PlanCornerMaterial(material=material, scattering=scattering)
    except ValueError:
        return None


def fill_corner_materials(
    document: object,
    *,
    library: Sequence[LibraryEntry] | None = None,
    settings: DesignSettings | None = None,
) -> object:
    """在還沒驗的方案文件補斜牆材質；平面或房間尺寸驗不起來時原樣交回。

    已明寫的角不覆蓋；實際沒有切到的角一律拿掉。側牆有矩形分區時，只取 01 一般底材（先排除門窗與
    03 板材／貼層分區），找不到一般底材或材料不能成為斜牆材料（例如實測表）就不寫，交由驗證報問題。
    """
    if not isinstance(document, dict):
        return document
    scene = document.get("scene")
    if not isinstance(scene, dict) or not isinstance(scene.get("plan"), dict):
        return document
    room_data = scene.get("room_m")
    if not isinstance(room_data, dict):
        return document
    try:
        room = Room(float(room_data["Lx"]), float(room_data["Ly"]), float(room_data["Lz"]))
        plan = RoomPlan.model_validate(scene["plan"])
        if plan.left != plan.right or plan.front_left != plan.front_right or plan.back_left != plan.back_right:
            return document
        cut = {edge.wall for edge in plan.plan_walls(room).edges(plan_limits())} & set(CORNERS)
    except (ValueError, TypeError, KeyError):
        return document

    result = deepcopy(document)
    # 跟網頁驗證同一套先移掉選填 null（例如小松纖維層的 porosity: null），補滿區材料才驗得起來（sol 審 H6a 第三輪）。
    drop_optional_nulls(result)
    result_plan = cast(dict[str, object], cast(dict[str, object], result["scene"])["plan"])
    raw_materials = result_plan.get("corner_materials")
    materials = cast(dict[str, object], raw_materials) if isinstance(raw_materials, dict) else {}
    for corner in set(materials) - cut:
        del materials[corner]
    zones_by_wall = cast(dict[str, object], result["scene"]).get("surface_zones_by_wall")
    zones_by_wall = zones_by_wall if isinstance(zones_by_wall, dict) else {}
    active_library = builtin_entries() if library is None else library
    is_opening = opening_matcher(active_library)
    frame = plan.frame(room)
    for corner in sorted(cut):
        if corner in materials:
            continue
        side = frame.box_wall(corner)
        cells = zones_by_wall.get(side)
        if not isinstance(cells, list):
            continue
        listed = settings.zones.get(side, {}) if settings is not None else {}
        own = _side_base_material(side, cells, listed, active_library, is_opening)
        if own is not None:
            materials[corner] = own.model_dump(mode="json", exclude_none=True)
    if materials:
        result_plan["corner_materials"] = materials
    else:
        result_plan.pop("corner_materials", None)
    return result
