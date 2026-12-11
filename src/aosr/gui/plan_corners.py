"""網頁存檔與預覽前，由伺服器補上真正切到的斜牆初始材質。"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import cast

from aosr.config.frequency_axis import GEOMETRIC_BAND_FREQUENCIES_HZ, LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shoebox import Room
from aosr.gui.construction_input import drop_optional_nulls
from aosr.gui.material_names import registered_entry
from aosr.gui.material_surfaces import placement
from aosr.gui.plan_corner_rules import max_legal_corner_length
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.materials.construction_models import ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries
from aosr.materials.scattering import MaterialScattering
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.report_plan import CornerMaterials, CornerName, PlanCornerMaterial, RoomPlan, plan_limits
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone, WallScattering, WholeWallZone, wall_scattering
from aosr.physics.zone_fill import is_fill_id
from aosr.reporting.scheme import Scene, Scheme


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


def _fallback_wall_base(
    material: SurfaceMaterial,
    setting: ZoneDesign | None,
    library: Sequence[LibraryEntry],
    is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
    *,
    side: str | None = None,
) -> tuple[SurfaceMaterial, MaterialScattering | None] | None:
    """退回拆 03 貼層／換底材背後的原牆（與 initial_materials.js wallBase／room_search._under 一致）；門窗與非側牆本身材料不收。"""
    if setting is not None and setting.backing_entry is not None and setting.backing_wall is not None:
        base: SurfaceMaterial = setting.backing_wall
        scattering: MaterialScattering | None = setting.backing_scattering
    elif isinstance(material, MountedOnWall):
        base = material.wall
        scattering = setting.mounted_wall_scattering if setting is not None else None
    else:
        return None
    if is_opening(base, None):
        return None
    entry = registered_entry(base, library)
    if entry is not None:
        info = placement(entry)
        if info.group != "surface_itself" or (side is not None and side not in info.surfaces):
            return None
    return base, scattering


def wall_base_candidates(
    zones: Sequence[SurfaceZone],
    listed: Mapping[str, ZoneDesign],
    library: Sequence[LibraryEntry],
    is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
    *,
    side: str | None = None,
) -> list[tuple[SurfaceMaterial, MaterialScattering | None]]:
    """依三層優先序挑出一面牆的 01 底材候選：1) keep_original／search（未單獨取代），2) 一般底材優先 autoN，3) 回退拆層優先 autoN。"""
    eligible: list[tuple[SurfaceZone, ZoneDesign | None]] = []
    for zone in zones:
        key = zone.id if isinstance(zone, RectangleZone) else "whole_wall"
        setting = listed.get(key)
        if is_opening(zone.material, setting):
            continue
        if (
            setting is not None
            and setting.replaced_entry is not None
            and not (setting.backing_entry is not None and setting.backing_wall is not None)
        ):
            continue
        eligible.append((zone, setting))

    tier1: list[tuple[SurfaceMaterial, MaterialScattering | None]] = []
    for zone, setting in eligible:
        if setting is None or setting.mode not in ("keep_original", "search") or setting.replaced_entry is not None:
            continue
        if is_wall_base_zone(zone.material, setting, library=library, is_opening=is_opening):
            tier1.append((zone.material, zone.scattering))
        elif (unwrapped := _fallback_wall_base(zone.material, setting, library, is_opening, side=side)) is not None:
            tier1.append(unwrapped)
    if tier1:
        return tier1

    tier2 = [
        zone for zone, setting in eligible
        if is_wall_base_zone(zone.material, setting, library=library, is_opening=is_opening)
    ]
    if tier2:
        fills = [zone for zone in tier2 if isinstance(zone, RectangleZone) and is_fill_id(zone.id)] or tier2
        return [(zone.material, zone.scattering) for zone in fills]

    tier3: list[tuple[SurfaceZone, tuple[SurfaceMaterial, MaterialScattering | None]]] = []
    for zone, setting in eligible:
        if (unwrapped := _fallback_wall_base(zone.material, setting, library, is_opening, side=side)) is not None:
            tier3.append((zone, unwrapped))
    if not tier3:
        return []
    chosen = [item for zone, item in tier3 if isinstance(zone, RectangleZone) and is_fill_id(zone.id)]
    return chosen or [item for _zone, item in tier3]


def _consistent_corner(
    items: Sequence[tuple[SurfaceMaterial, MaterialScattering | None]],
) -> PlanCornerMaterial | None:
    if not items:
        return None
    first = items[0]
    if any(item != first for item in items[1:]):
        return None
    return PlanCornerMaterial(material=first[0], scattering=first[1])


def side_corner_material(
    side: str,
    zones: Sequence[SurfaceZone],
    listed: Mapping[str, ZoneDesign],
    library: Sequence[LibraryEntry],
    is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
) -> PlanCornerMaterial | None:
    """從已驗證的側牆分區依三層優先序取斜牆底材（無矩形分區、無底材或同層衝突回 None）。"""
    rectangles = [zone for zone in zones if isinstance(zone, RectangleZone)]
    if not rectangles:
        return None
    try:
        return _consistent_corner(wall_base_candidates(rectangles, listed, library, is_opening, side=side))
    except ValueError:
        return None


def _side_base_material(
    side: str,
    cells: list[object],
    listed: Mapping[str, ZoneDesign],
    library: Sequence[LibraryEntry],
    is_opening: Callable[[SurfaceMaterial, ZoneDesign | None], bool],
    wall_value: float | None = None,
) -> PlanCornerMaterial | None:
    """取 01 側牆底材；整面貼層也拆回原牆寫進斜牆，避免採用時跟著完整貼層走。"""
    if len(cells) == 1 and isinstance(cells[0], dict) and cells[0].get("area") == "whole_wall":
        try:
            zone = WholeWallZone.model_validate(cells[0])
            setting = listed.get("whole_wall")
            if setting is not None and setting.backing_entry is not None and setting.backing_wall is not None:
                scattering = setting.backing_scattering
                if scattering is None and zone.scattering is not None:
                    # 原牆沒帶散射時明寫牆面值／預設值，避免沿用換上去那一筆的散射。
                    scattering = MaterialScattering(
                        value=MATERIAL_SCATTERING_DEFAULT_S if wall_value is None else wall_value,
                        source="原牆未記材料散射，沿用牆面設定或產品預設值",
                    )
                return PlanCornerMaterial(material=setting.backing_wall, scattering=scattering)
            if isinstance(zone.material, MountedOnWall):
                scattering = setting.mounted_wall_scattering if setting is not None else None
                if scattering is None and zone.scattering is not None:
                    # 原牆沒帶散射時照牆面值／預設值，明寫才不會被整面貼層自己的散射蓋過。
                    scattering = MaterialScattering(
                        value=MATERIAL_SCATTERING_DEFAULT_S if wall_value is None else wall_value,
                        source="原牆未記材料散射，沿用牆面設定或產品預設值",
                    )
                return PlanCornerMaterial(material=zone.material.wall, scattering=scattering)
        except ValueError:
            return None
        return None
    rectangles = [cell for cell in cells if isinstance(cell, dict) and cell.get("area") == "rectangle"]
    if not rectangles:
        return None
    try:
        parsed = [RectangleZone.model_validate(cell) for cell in rectangles]
        return side_corner_material(side, parsed, listed, library, is_opening)
    except ValueError:
        return None


def missing_potential_corners(
    scheme: Scheme,
    plan_range: Mapping[str, object],
    front: str,
    fixed_plan: Mapping[str, float],
    plan_end_bounds: Callable[[object, float], tuple[float, float]],
    *,
    depth_low: float,
    depth_high: float | None = None,
    width_high: float | None = None,
    library: Sequence[LibraryEntry] | None = None,
    settings: DesignSettings | None = None,
) -> tuple[str, ...]:
    """切角範圍可能切出合法斜牆（斜邊不短於 min_wall_m）時，回傳未挑定又推不出一致側牆底材的斜牆角名。"""
    zones_by_wall = scheme.scene.surface_zones_by_wall
    if not zones_by_wall:
        return ()
    limits = plan_limits()
    resolved_depth_high = depth_low if depth_high is None else depth_high
    fixed_width = scheme.scene.room_m.Ly if front in ("x0", "xL") else scheme.scene.room_m.Lx
    resolved_width_high = fixed_width if width_high is None else width_high
    left_side, right_side = {"x0": ("y0", "yL"), "xL": ("yL", "y0"), "y0": ("xL", "x0"), "yL": ("x0", "xL")}[front]
    active_library = builtin_entries() if library is None else library
    is_opening = opening_matcher(active_library)
    own = set(scheme.scene.plan.corner_materials or ()) if scheme.scene.plan is not None else set()
    picked = resolved_picks(scheme, settings) & own
    sf_low, sf_high = plan_end_bounds(plan_range.get("side_front_inset_m"), fixed_plan["side_front_inset_m"])
    sb_low, sb_high = plan_end_bounds(plan_range.get("side_back_inset_m"), fixed_plan["side_back_inset_m"])
    insets = {"front": (sf_low, sf_high), "back": (sb_low, sb_high)}
    missing: list[str] = []
    for end in ("front", "back"):
        end_low, end_high = plan_end_bounds(plan_range.get(f"{end}_corner_end_m"), fixed_plan[f"{end}_corner_end_m"])
        side_low, side_high = plan_end_bounds(plan_range.get(f"{end}_corner_side_m"), fixed_plan[f"{end}_corner_side_m"])
        if end_high <= limits.tolerance_m or side_high <= limits.tolerance_m:
            continue
        if limits.too_short(max_legal_corner_length(
            (end_low, end_high), (side_low, side_high), (depth_low, resolved_depth_high),
            insets[end], insets["back" if end == "front" else "front"], resolved_width_high, limits,
        )):
            continue
        for corner, side in ((f"{end}_left", left_side), (f"{end}_right", right_side)):
            if corner in picked:
                continue
            cells = zones_by_wall.get(side, ())
            if not any(isinstance(zone, RectangleZone) for zone in cells):
                continue
            listed = settings.zones.get(side, {}) if settings is not None else {}
            if side_corner_material(side, cells, listed, active_library, is_opening) is None:
                missing.append(corner)
    return tuple(sorted(missing))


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
    return _scene_corner_surface(candidate.scene, corner, side)


def _scene_corner_surface(
    scene: Scene, corner: CornerName, side: str,
) -> tuple[SurfaceMaterial | float, MaterialScattering | None] | None:
    scored = scene.plan.corner_materials if scene.plan is not None else None
    if scored and corner in scored:
        return scored[corner].material, scored[corner].scattering
    side_zones = (scene.surface_zones_by_wall or {}).get(side)
    if side_zones and len(side_zones) == 1 and isinstance(side_zones[0], WholeWallZone):
        return side_zones[0].material, side_zones[0].scattering
    fixed = (scene.impedance_pa_s_per_m_by_wall or {}).get(side)
    return (fixed, None) if fixed is not None else None


def effective_corner_scattering(scene: Scene, corner: CornerName, side: str) -> WallScattering | None:
    """斜牆在引擎裡實際用到的散射（同 report_surfaces.wall_scattering 與 plan_layer_materials.scattering_on_axis）。"""
    corners = scene.plan.corner_materials if scene.plan is not None else None
    own = corners.get(corner) if corners else None
    if own is not None and own.scattering is not None:
        return own.scattering
    return (wall_scattering(scene.scattering_by_wall, scene.surface_zones_by_wall) or {}).get(side)


def _scattering_numbers(scattering: WallScattering | None, frequencies_hz: tuple[float, ...]) -> tuple[float, ...]:
    if isinstance(scattering, MaterialScattering):
        return scattering.on_axis(frequencies_hz)
    value = MATERIAL_SCATTERING_DEFAULT_S if scattering is None else float(scattering)
    return (value,) * len(frequencies_hz)


def same_scattering_on_axes(
    first: WallScattering | None,
    second: WallScattering | None,
    axis: LowFrequencyAxis | None = None,
) -> bool:
    """比較兩邊在逐點報表與頻帶鏡像法兩條頻率軸上的實際散射係數是否相等（忽略出處文字）。"""
    _, report_hz = low_frequency_axis_frequencies(axis or LowFrequencyAxis.SEARCH)
    return all(
        _scattering_numbers(first, frequencies_hz) == _scattering_numbers(second, frequencies_hz)
        for frequencies_hz in (report_hz, GEOMETRIC_BAND_FREQUENCIES_HZ)
    )


def same_corner_surface(scene: Scene, candidate: Scheme, corner: CornerName, side: str) -> bool:
    """採用後的切角斜牆與候選算分用的斜牆是否相同：材料與引擎實際散射（忽略出處文字）都要對得上。"""
    actual = _scene_corner_surface(scene, corner, side)
    expected = candidate_corner_surface(candidate, corner, side)
    if actual is None or expected is None:
        return False
    material = actual[0]
    same_material = (
        (material.impedance_pa_s_m if isinstance(material, ConstantImpedance) else material)
        == (expected[0].impedance_pa_s_m if isinstance(expected[0], ConstantImpedance) else expected[0])
    )
    if not same_material:
        return False
    actual_s = effective_corner_scattering(scene, corner, side)
    expected_s = effective_corner_scattering(candidate.scene, corner, side)
    # 逐點報表與頻帶鏡像法用不同取樣軸，兩條都要核對。
    return same_scattering_on_axes(actual_s, expected_s, candidate.scene.low_frequency_axis)


def fill_corner_materials(
    document: object,
    *,
    library: Sequence[LibraryEntry] | None = None,
    settings: DesignSettings | None = None,
) -> object:
    """在還沒驗的方案文件補斜牆材質；平面或房間尺寸驗不起來時原樣交回。

    設計設定沒有 ``picked_corners``（舊檔）時，方案現有的 ``corner_materials`` 一律當挑的保留；有 ``picked_corners`` 時，
    只有列在裡面的角保留，切到又沒挑的角每次都照側牆現在的 01 一般底材重算（覆蓋舊自動值），沒切又沒挑的角拿掉。
    側牆有矩形分區時先排除門窗與 03 板材／貼層分區，找不到一般底材就不寫（實測表也照寫，#1446 第 1 條）。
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
        wall_values = scene.get("scattering_by_wall")
        wall_value = wall_values.get(side) if isinstance(wall_values, dict) else None
        own = _side_base_material(side, cells, listed, active_library, is_opening, wall_value)
        if own is not None:
            materials[corner] = own.model_dump(mode="json", exclude_none=True)
    if materials:
        result_plan["corner_materials"] = materials
    else:
        result_plan.pop("corner_materials", None)
    return result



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
) -> tuple[object, tuple[CornerName, ...] | None]:
    """補斜牆，並回「這次要寫進設計設定的明確 picked_corners（或 None）」。

    設計設定沒有 ``picked_corners``（None，無設計檔或舊檔）且補完後方案帶有任一斜牆角材質（既有或自動補）時，
    回原本挑的角（透過 ``resolved_picks``，不含這次自動補的），供同一次存檔寫成明確清單；其餘回 None。"""
    filled = fill_corner_materials(document, library=library, settings=settings)
    if (settings is not None and settings.picked_corners is not None) or not raw_corner_names(filled):
        return filled, None
    picked_before = resolved_picks(document, settings) if isinstance(document, Mapping) else frozenset()
    explicit = tuple(cast(CornerName, corner) for corner in CORNERS if corner in picked_before)
    return filled, explicit
