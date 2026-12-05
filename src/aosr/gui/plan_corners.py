"""網頁存檔與預覽前，由伺服器補上真正切到的斜牆初始材質。"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import cast

from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shoebox import Room
from aosr.gui.construction_input import drop_optional_nulls
from aosr.gui.material_names import registered_entry
from aosr.gui.material_surfaces import placement
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.materials.construction_models import SurfaceMaterial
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


def fill_corner_materials(
    document: object,
    *,
    library: Sequence[LibraryEntry] | None = None,
    settings: DesignSettings | None = None,
) -> object:
    """在還沒驗的方案文件補斜牆材質；平面或房間尺寸驗不起來時原樣交回。

    已明寫的角不覆蓋；實際沒有切到的角一律拿掉。側牆有矩形分區時，先照材料種類（含 construction
    自製門窗）排除門窗、絕不看代號名字，再沿用 ``stage_one_walls._base`` 的補滿區規則；補滿區
    不能成為斜牆材料（例如實測表）就不寫，讓後面的既有驗證照常報問題。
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
    is_opening = opening_matcher(builtin_entries() if library is None else library)
    frame = plan.frame(room)
    for corner in sorted(cut):
        if corner in materials:
            continue
        side = frame.box_wall(corner)
        cells = zones_by_wall.get(side)
        if not isinstance(cells, list):
            continue
        rectangles = [cell for cell in cells if isinstance(cell, dict) and cell.get("area") == "rectangle"]
        if not rectangles:
            continue
        listed = settings.zones.get(side, {}) if settings is not None else {}
        try:
            parsed = [RectangleZone.model_validate(cell) for cell in rectangles]
            non_openings = [zone for zone in parsed if not is_opening(zone.material, listed.get(zone.id))]
            fills = [zone for zone in non_openings if is_fill_id(zone.id)] or non_openings
            material, scattering = _base(side, fills)
            own = PlanCornerMaterial(material=material, scattering=scattering)
        except ValueError:
            continue
        materials[corner] = own.model_dump(mode="json", exclude_none=True)
    if materials:
        result_plan["corner_materials"] = materials
    else:
        result_plan.pop("corner_materials", None)
    return result
