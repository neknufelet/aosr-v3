"""網頁存檔與預覽前，由伺服器補上真正切到的斜牆初始材質。"""
from __future__ import annotations

from copy import deepcopy
from typing import cast

from aosr.geometry.plan_walls import CORNERS
from aosr.gui.construction_input import drop_optional_nulls
from aosr.geometry.shoebox import Room
from aosr.physics.report_plan import PlanCornerMaterial, RoomPlan, plan_limits
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.zone_fill import is_fill_id
from aosr.reporting.stage_one_walls import _base


def fill_corner_materials(document: object) -> object:
    """在還沒驗的方案文件補斜牆材質；平面或房間尺寸驗不起來時原樣交回。

    已明寫的角不覆蓋；實際沒有切到的角一律拿掉。側牆有矩形分區時，材料與散射沿用
    ``stage_one_walls._base`` 的補滿區規則；補滿區不能成為斜牆材料（例如實測表）就不寫，
    讓後面的既有驗證照常報問題。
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
    frame = plan.frame(room)
    for corner in sorted(cut):
        if corner in materials:
            continue
        cells = zones_by_wall.get(frame.box_wall(corner))
        if not isinstance(cells, list):
            continue
        rectangles = [cell for cell in cells if isinstance(cell, dict) and cell.get("area") == "rectangle"]
        if not rectangles:
            continue
        try:
            fills = [RectangleZone.model_validate(cell) for cell in rectangles
                     if isinstance(cell.get("id"), str) and is_fill_id(cell["id"])]
            material, scattering = _base(frame.box_wall(corner), fills)
            own = PlanCornerMaterial(material=material, scattering=scattering)
        except ValueError:
            continue
        materials[corner] = own.model_dump(mode="json", exclude_none=True)
    if materials:
        result_plan["corner_materials"] = materials
    else:
        result_plan.pop("corner_materials", None)
    return result
