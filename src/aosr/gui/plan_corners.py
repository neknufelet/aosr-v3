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
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries
from aosr.materials.scattering import MaterialScattering, ScatteringBand
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.report_plan import CornerMaterials, CornerName, PlanCornerMaterial, RoomPlan, plan_limits
from aosr.physics.report_surfaces import RectangleZone, WallScattering, WholeWallZone, wall_scattering
from aosr.physics.zone_fill import is_fill_id
from aosr.reporting.scheme import Scene, Scheme
from aosr.reporting.stage_one_walls import _base, pick_corner_message
from aosr.reporting.validation import SchemeProblem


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


def resolved_picks(
    scheme: Scheme | Mapping[str, object],
    settings: DesignSettings | None,
) -> frozenset[str]:
    """這份方案哪些斜牆角算使用者自己挑的：設計設定有 picked_corners 就是它；沒有（None 或沒有設計設定）就是方案裡現有 corner_materials 的角。"""
    if settings is not None and settings.picked_corners is not None:
        return frozenset(settings.picked_corners)
    if isinstance(scheme, Scheme):
        corners = scheme.scene.plan.corner_materials if scheme.scene.plan is not None else None
        return frozenset(corners or ())
    scene = scheme.get("scene")
    if not isinstance(scene, Mapping):
        return frozenset()
    plan = scene.get("plan")
    if not isinstance(plan, Mapping):
        return frozenset()
    raw = plan.get("corner_materials")
    return frozenset(str(name) for name in raw) if isinstance(raw, Mapping) else frozenset()


def picked_corner_materials(
    scheme: Scheme,
    settings: DesignSettings | None,
) -> dict[CornerName, PlanCornerMaterial]:
    """只留使用者挑的斜牆材質（一律透過 resolved_picks 決定哪些角算挑的）。"""
    corners = scheme.scene.plan.corner_materials if scheme.scene.plan is not None else None
    if not corners:
        return {}
    picked = resolved_picks(scheme, settings)
    return {name: item for name, item in corners.items() if name in picked}


def cut_corners(plan: RoomPlan | None, room: Room) -> frozenset[CornerName]:
    """平面上實際被切出斜牆的角名集合；沒有平面或有短牆驗不起來時回空集合。"""
    if plan is None:
        return frozenset()
    try:
        return frozenset(
            cast(CornerName, edge.wall)
            for edge in plan.plan_walls(room).edges(plan_limits())
            if edge.wall in CORNERS
        )
    except ValueError:
        return frozenset()


def plan_has_shape(plan: RoomPlan | None, room: Room) -> bool:
    """平面有沒有任何側牆內推或實際切角（六格全零或沒切角也沒有內推回 False）。"""
    if plan is None:
        return False
    no_inset = (
        plan.left.front_inset_m == 0.0
        and plan.left.back_inset_m == 0.0
        and plan.right.front_inset_m == 0.0
        and plan.right.back_inset_m == 0.0
    )
    return not (no_inset and not cut_corners(plan, room))


def candidate_corner_surface(
    candidate: Scheme,
    corner: CornerName,
    side: str,
) -> tuple[SurfaceMaterial | float, MaterialScattering | None] | None:
    """候選切到的斜牆在搜尋算分時實際用的材料：候選 corner_materials 有就取它，否則取候選那一側整面側牆。"""
    scored = candidate.scene.plan.corner_materials if candidate.scene.plan is not None else None
    if scored and corner in scored:
        return scored[corner].material, scored[corner].scattering
    side_zones = (candidate.scene.surface_zones_by_wall or {}).get(side)
    if side_zones and len(side_zones) == 1 and isinstance(side_zones[0], WholeWallZone):
        return side_zones[0].material, side_zones[0].scattering
    fixed = (candidate.scene.impedance_pa_s_per_m_by_wall or {}).get(side)
    return (fixed, None) if fixed is not None else None


def effective_corner_scattering(scene: Scene, corner: CornerName, side: str) -> WallScattering | None:
    """斜牆在引擎裡實際用到的散射（同 report_surfaces.wall_scattering 與 plan_layer_materials.scattering_on_axis）。"""
    corners = scene.plan.corner_materials if scene.plan is not None else None
    own = corners.get(corner) if corners else None
    if own is not None and own.scattering is not None:
        return own.scattering
    return (wall_scattering(scene.scattering_by_wall, scene.surface_zones_by_wall) or {}).get(side)


def _scattering_numbers(scattering: WallScattering | None) -> tuple[float | None, tuple[ScatteringBand, ...] | None]:
    if isinstance(scattering, MaterialScattering):
        return scattering.value, scattering.bands
    return (MATERIAL_SCATTERING_DEFAULT_S if scattering is None else float(scattering)), None


def same_corner_surface(scene: Scene, candidate: Scheme, corner: CornerName, side: str) -> bool:
    """採用後的切角斜牆與候選算分用的斜牆是否相同：材料與引擎實際散射（忽略出處文字）都要對得上。"""
    corners = scene.plan.corner_materials if scene.plan is not None else None
    item = corners.get(corner) if corners else None
    expected = None if item is None else candidate_corner_surface(candidate, corner, side)
    if item is None or expected is None:
        return True
    same_material = (
        isinstance(item.material, ConstantImpedance) and item.material.impedance_pa_s_m == expected[0]
        if isinstance(expected[0], float)
        else item.material == expected[0]
    )
    if not same_material:
        return False
    actual_s = effective_corner_scattering(scene, corner, side)
    expected_s = effective_corner_scattering(candidate.scene, corner, side)
    return _scattering_numbers(actual_s) == _scattering_numbers(expected_s)


def fill_corner_materials(
    document: object,
    *,
    library: Sequence[LibraryEntry] | None = None,
    settings: DesignSettings | None = None,
) -> object:
    """在還沒驗的方案文件補斜牆材質；平面或房間尺寸驗不起來時原樣交回。

    設計設定沒有 ``picked_corners``（舊檔）時，方案現有的 ``corner_materials`` 一律當挑的保留；有 ``picked_corners`` 時，
    只有列在裡面的角保留，切到又沒挑的角每次都照側牆現在的 01 一般底材重算（覆蓋舊自動值），沒切又沒挑的角拿掉。
    側牆有矩形分區時先排除門窗與 03 板材／貼層分區，找不到一般底材或材料不能成為斜牆材料（例如實測表）就不寫。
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
    picked = resolved_picks(result, settings)
    materials = {corner: value for corner, value in materials.items() if corner in picked}
    zones_by_wall = cast(dict[str, object], result["scene"]).get("surface_zones_by_wall")
    zones_by_wall = zones_by_wall if isinstance(zones_by_wall, dict) else {}
    active_library = builtin_entries() if library is None else library
    is_opening = opening_matcher(active_library)
    frame = plan.frame(room)
    for corner in sorted(cut):
        if corner in picked:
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


def _side_is_measured(
    side: str,
    cells: list[object],
    listed: Mapping[str, ZoneDesign],
    library: Sequence[LibraryEntry],
    is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
) -> bool:
    """分了區的側牆，01 一般底材是不是實測表（含貼在實測原牆上的構造；斜牆不收）。

    整面一區的側牆不需寫 ``corner_materials``（斜牆直接照側牆外框那一面算，引擎本來就收實測表，例如開新房間的
    ``hard_surface_average``），這裡回 False，與 ``fill_corner_materials`` 及 ``plan_zone_text`` 一致。"""
    rectangles = [cell for cell in cells if isinstance(cell, dict) and cell.get("area") == "rectangle"]
    if not rectangles:
        return False
    try:
        parsed = [RectangleZone.model_validate(cell) for cell in rectangles]
        base_zones = [
            zone for zone in parsed
            if is_wall_base_zone(zone.material, listed.get(zone.id), library=library, is_opening=is_opening)
        ]
        fills = [zone for zone in base_zones if is_fill_id(zone.id)] or base_zones
        material, scattering = _base(side, fills)
    except ValueError:
        return False
    try:
        PlanCornerMaterial(material=material, scattering=scattering)
    except ValueError:
        return True
    return False


def measured_corner_problems(
    document: object,
    *,
    library: Sequence[LibraryEntry] | None = None,
    settings: DesignSettings | None = None,
) -> tuple[SchemeProblem, ...]:
    """切到又還沒挑的斜牆，若那一側側牆 01 底材是實測表（斜牆不收），回白話問題清單。"""
    if not isinstance(document, dict):
        return ()
    scene = document.get("scene")
    if not isinstance(scene, dict) or not isinstance(scene.get("plan"), dict):
        return ()
    room_data = scene.get("room_m")
    zones_by_wall = scene.get("surface_zones_by_wall")
    if not isinstance(room_data, dict) or not isinstance(zones_by_wall, dict):
        return ()
    cleaned = deepcopy(document)
    drop_optional_nulls(cleaned)
    cleaned_scene = cast(dict[str, object], cleaned["scene"])
    try:
        room = Room(float(room_data["Lx"]), float(room_data["Ly"]), float(room_data["Lz"]))
        plan = RoomPlan.model_validate(cleaned_scene["plan"])
        cut = {edge.wall for edge in plan.plan_walls(room).edges(plan_limits())} & set(CORNERS)
    except (ValueError, TypeError, KeyError):
        return ()
    if not cut:
        return ()
    picked = resolved_picks(cleaned, settings) & set(plan.corner_materials or {})
    cleaned_zones = cast(dict[str, object], cleaned_scene["surface_zones_by_wall"])
    active_library = builtin_entries() if library is None else library
    is_opening = opening_matcher(active_library)
    frame = plan.frame(room)
    found: list[SchemeProblem] = []
    for corner in CORNERS:
        if corner not in cut or corner in picked:
            continue
        side = frame.box_wall(corner)
        cells = cleaned_zones.get(side)
        if not isinstance(cells, list):
            continue
        listed = settings.zones.get(side, {}) if settings is not None else {}
        if _side_is_measured(side, cells, listed, active_library, is_opening):
            found.append(SchemeProblem(f"scene.plan.corner_materials.{corner}", pick_corner_message(corner)))
    return tuple(found)


def zero_plan_document(
    front_wall: str,
    corner_materials: CornerMaterials | None = None,
) -> dict[str, object]:
    """六格全零的平面文件（有挑角時保留 ``corner_materials``，沒挑時省略該欄），跟網頁「多角形但六格全零」同一種存法。"""
    side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    corner = {"along_end_m": 0.0, "along_side_m": 0.0}
    doc: dict[str, object] = {
        "front_wall": front_wall,
        "left": dict(side), "right": dict(side),
        "front_left": dict(corner), "front_right": dict(corner),
        "back_left": dict(corner), "back_right": dict(corner),
    }
    if corner_materials:
        doc["corner_materials"] = {name: item.model_dump(mode="json") for name, item in corner_materials.items()}
    return doc


def merge_measured_corner_problems(
    problems: tuple[SchemeProblem, ...],
    measured: tuple[SchemeProblem, ...],
) -> tuple[SchemeProblem, ...]:
    """把實測側牆缺斜牆材質的白話問題併進驗證清單，並拿掉同一批角的舊技術提示避免重複。"""
    if not measured:
        return problems
    covered = {item.path.rsplit(".", 1)[-1] for item in measured}
    prefix = "側牆分了區，那一側切出來的斜牆要自己給材質（corner_materials）："
    kept: list[SchemeProblem] = []
    for item in problems:
        if item.message.startswith(prefix):
            remaining = [name for name in item.message.removeprefix(prefix).split("、") if name not in covered]
            if not remaining:
                continue
            item = SchemeProblem(item.path, prefix + "、".join(remaining))
        kept.append(item)
    return measured + tuple(kept)


def raw_corner_names(document: object) -> tuple[CornerName, ...]:
    """方案文件裡寫在 ``scene.plan.corner_materials`` 的合法角名（照 CORNERS 順序）。"""
    if not isinstance(document, dict):
        return ()
    scene = document.get("scene")
    if not isinstance(scene, dict) or not isinstance(scene.get("plan"), dict):
        return ()
    raw = cast(dict[str, object], scene["plan"]).get("corner_materials")
    if not isinstance(raw, dict):
        return ()
    return tuple(cast(CornerName, corner) for corner in CORNERS if corner in raw)


def fill_corners_with_auto(
    document: object,
    *,
    library: Sequence[LibraryEntry] | None = None,
    settings: DesignSettings | None = None,
) -> tuple[object, tuple[SchemeProblem, ...], tuple[CornerName, ...] | None]:
    """補斜牆並判實測側牆問題，同時回「這次要寫進設計設定的明確 picked_corners（或 None）」。

    設計設定沒有 ``picked_corners``（None，無設計檔或舊檔）且補完後方案帶有任一斜牆角材質（既有或自動補）時，
    回原本挑的角（透過 ``resolved_picks``，不含這次自動補的），供同一次存檔寫成明確清單；其餘回 None。"""
    filled = fill_corner_materials(document, library=library, settings=settings)
    problems = measured_corner_problems(filled, library=library, settings=settings)
    if (settings is not None and settings.picked_corners is not None) or not raw_corner_names(filled):
        return filled, problems, None
    picked_before = resolved_picks(document, settings) if isinstance(document, Mapping) else frozenset()
    explicit = tuple(cast(CornerName, corner) for corner in CORNERS if corner in picked_before)
    return filled, problems, explicit
