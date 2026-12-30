"""把方案翻成計算要的東西：喇叭與座位座標、面片清單與每一片存的材料；也把選定的材料寫回一份完整方案
（#2208 K1、M1，從各自的舊檔抽出來的正本）。

搜尋、終點、網頁與直解走同一個取法。只讀方案；不算數、不碰替身，也不載入 JAX（網頁行程會用）。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple, cast

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.paths import config_path
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry.patch_keys import (
    FREQUENCY_UNIT, LENGTH_UNIT, BoundaryKey, CornerWall, PatchKey, PatchKeys, PointHex, SlabMeshSettings, SlabRoomInput,
    boundary_patches, points_hex, shell_patch_keys, slab_room_input, surface_id,
)
from aosr.geometry.plan_walls import PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.plan_zones import ZoneCell, zone_layer, zoned_room_shell, zones_too_narrow
from aosr.geometry.room_shell import RoomShell
from aosr.geometry.shoebox import Point, Wall
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_io import ReportInput, solver_inputs
from aosr.physics.report_plan import ordered_corner_zones, plan_limits
from aosr.physics.report_surfaces import (
    OLD_WALL_FIELD, ZONE_WALL_FIELD, RectangleZone, SurfaceZone, WholeWallZone, validation_content, whole_wall_materials,
)
from aosr.reporting.scheme import Scene, Scheme
from aosr.reporting.validation import checked_scheme_inputs

# 每一對喇叭座位核過的輸入：（喇叭、座位）→（原文、讀進來的輸入）。
PairInputs = dict[tuple[str, str], tuple[dict[str, object], ReportInput]]


def scheme_points(scheme: Scheme) -> tuple[dict[str, Point], dict[str, Point]]:
    """方案的喇叭與座位座標（名字 → 點，座位照座位組的順序）：匯出算子與核替身位置走同一個取法。"""
    return dict(scheme.speakers), {point.receiver_id: Point(*point.position_m) for point in scheme.receiver_set.points}


class SchemePoints(NamedTuple):
    """方案的喇叭與座位座標：名字 → 三個 ``float.hex()``。"""

    sources: dict[str, PointHex]
    receivers: dict[str, PointHex]


def scheme_points_hex(scheme: Scheme) -> SchemePoints:
    """方案的喇叭與座位座標（跟匯出完整模型算子同一個取法）。"""
    sources, receivers = scheme_points(scheme)
    return SchemePoints(points_hex(sources), points_hex(receivers))


def check_same_points(given: SchemePoints, scheme: SchemePoints, what: str) -> None:
    """逐名逐座標比，第一個不同的就點名是哪一支喇叭或哪一個座位。"""
    for label, recorded, wanted in (("喇叭", given.sources, scheme.sources), ("座位", given.receivers, scheme.receivers)):
        for name in sorted(set(recorded) | set(wanted)):
            if recorded.get(name) != wanted.get(name):
                raise ValueError(f"{label} {name} 的座標：{what}是 {recorded.get(name)}，方案是 {wanted.get(name)}，拒收")


def scheme_patch_keys(scheme: Scheme) -> PatchKeys:
    """方案的面片清單：外框牆（與分區）照牆序，斜牆分區（``scene.plan.corner_zones``）接在後面、角照 CORNERS、區照方案。"""
    zones = scheme.scene.surface_zones_by_wall or {}
    plan = scheme.scene.plan
    corners = {} if plan is None else {corner: tuple(cell.id for cell in cells)
                                       for corner, cells in ordered_corner_zones(plan.corner_zones)}
    return boundary_patches({wall: tuple(z.id for z in zones.get(wall.wall_name(), ()) if isinstance(z, RectangleZone))
                             for wall in Wall.all() if any(isinstance(z, RectangleZone) for z in zones.get(wall.wall_name(), ()))},
                            corners)


def scheme_corner_walls(scheme: Scheme) -> dict[str, str]:
    """斜牆分區那幾角各對到哪一面外框側牆（角名 → 牆名）：斜牆分區換了材料又沒帶散射時，照那一面的整面散射
    （同 :meth:`~aosr.physics.plan_layer_materials.PlanLayerMaterials.scattering_on_axis` 的斜牆繼承，#2026 第二棒）。
    沒有斜牆分區是空的。"""
    plan = scheme.scene.plan
    if plan is None or not plan.corner_zones:
        return {}
    frame = plan.frame(scheme.scene.room_m)
    return {corner: frame.box_wall(corner) for corner, _ in ordered_corner_zones(plan.corner_zones)}


class CornerScattering(NamedTuple):
    """斜牆分區散射的繼承來源（#2026 第二棒 R1）：``walls`` 同 :func:`scheme_corner_walls`；``inherited`` 是方案裡
    沒自帶散射的斜牆分區（面片代號），它們跟著側牆整面的散射走，側牆換了材料也跟著換。"""

    walls: dict[str, str]
    inherited: frozenset[str]


def scheme_corner_scattering(scheme: Scheme) -> CornerScattering:
    """方案的斜牆分區散射繼承來源；搜尋、終點、留出三條評分路徑都用這一支，兩份表一起給。"""
    plan = scheme.scene.plan
    cells = () if plan is None else ordered_corner_zones(plan.corner_zones)
    return CornerScattering(scheme_corner_walls(scheme), frozenset(
        f"{corner}@{cell.id}" for corner, zones in cells for cell in zones if cell.scattering is None))


def scene_wall_materials(scheme: Scheme, *, capabilities: CapabilityTable,
                         directivity: DirectivityDefaults) -> dict[BoundaryKey, SurfaceMaterial]:
    """沿 ``export_operators`` 的驗證（非長方形房間走單一方案那一關）第一對輸入取材料；分區直接取每片的 material。

    整面仍交 solver_inputs 取 materials_by_wall，不另轉固定阻抗；分區鍵與序由 boundary_patches 共用。
    """
    _, documents = checked_scheme_inputs(scheme, capabilities=capabilities, directivity=directivity)
    return wall_materials_from_inputs(scheme, next(iter(documents.values()))[1])


def wall_materials_from_inputs(scheme: Scheme, inputs: ReportInput) -> dict[BoundaryKey, SurfaceMaterial]:
    """共用已驗過的逐對輸入；材料與面片序維持 scene_wall_materials 的讀法。斜牆分區（#2026 第二棒）取方案
    ``scene.plan.corner_zones`` 那一區的 material（方案驗證已核過）。外框六面是六個固定阻抗（沒有分區清單，
    #2026 第二棒 R1）時外框照整面那一路，取 solver_inputs 的 materials_by_wall。"""
    keys = scheme_patch_keys(scheme)
    if keys != boundary_patches():
        zones = inputs.surface_zones_by_wall
        whole = solver_inputs(inputs).materials_by_wall if zones is None else {}
        plan = scheme.scene.plan
        corners = {} if plan is None else dict(ordered_corner_zones(plan.corner_zones))
        return {key: _patch_material(key, zones, whole, corners) for key in keys}
    return cast(dict[BoundaryKey, SurfaceMaterial], dict(solver_inputs(inputs).materials_by_wall))


def _patch_material(key: PatchKey, zones: Mapping[str, Sequence[SurfaceZone]] | None, whole: Mapping[Wall, SurfaceMaterial],
                    corners: Mapping[str, Sequence[RectangleZone]]) -> SurfaceMaterial:
    surface, zone = key
    if isinstance(surface, CornerWall):
        return next(cell.material for cell in corners[surface.name] if cell.id == zone)
    if zones is None:
        return whole[surface]
    return next(z.material for z in zones[surface.wall_name()]
                if (isinstance(z, RectangleZone) and z.id == zone) or (not isinstance(z, RectangleZone) and not zone))


def _weld_m() -> float:
    """焊接距離：比它短的邊併進隔壁。"""
    return load_room_shell_import_settings(config_path("room_shell_import.toml")).weld_m


class _Outline(NamedTuple):
    """造房間殼要的平面、房高、界線、外框牆的矩形分區與焊接距離；長方形與切角的平面都收，跟正式 04 組有限元素時同一份。"""

    walls: PlanWalls
    height_m: float
    limits: PlanLimits
    frame: PlanFrame
    zones: dict[str, tuple[ZoneCell, ...]]
    weld_m: float


def _outline(scheme: Scheme) -> _Outline:
    scene, plan, weld = scheme.scene, scheme.scene.plan, _weld_m()
    if plan is None:
        frame = PlanFrame(Wall.X0.wall_name(), scene.room_m)
        walls, limits = PlanWalls.rectangle(*frame.depth_width()), replace(plan_limits(), min_wall_m=weld)
    else:
        frame, walls, limits = plan.frame(scene.room_m), plan.plan_walls(scene.room_m), plan_limits()
    cells = {wall: tuple(ZoneCell(zone.id, zone.u_m, zone.v_m) for zone in zones if isinstance(zone, RectangleZone))
             for wall, zones in (scene.surface_zones_by_wall or {}).items()}
    return _Outline(walls, scene.room_m.Lz, limits, frame, {wall: zones for wall, zones in cells.items() if zones}, weld)


def scheme_room_shell(scheme: Scheme) -> RoomShell:
    """方案 → 直解用的房間殼，長方形與切角的平面都收；牆、分區、斜牆分區與焊接距離都跟正式 04 組有限元素時同一份。"""
    room, plan = _outline(scheme), scheme.scene.plan
    corners = {corner: tuple(ZoneCell(zone.id, zone.u_m, zone.v_m) for zone in zones)
               for corner, zones in ordered_corner_zones(None if plan is None else plan.corner_zones)}
    return zoned_room_shell(room.walls, room.height_m, room.limits, room.frame, room.zones, snap_m=room.weld_m, corner_zones=corners)


def scheme_absent_patches(scheme: Scheme) -> frozenset[PatchKey]:
    """方案寫了、房間裡卻沒有牆面的面片：整塊落在切角外，或窄到併進隔壁。照 :func:`scheme_slab_room` 用的同一個房間殼認，
    不另外比面積或座標。"""
    return frozenset(scheme_patch_keys(scheme)) - shell_patch_keys(scheme_room_shell(scheme))


def scheme_narrow_patches(scheme: Scheme) -> frozenset[PatchKey]:
    """房間裡看得到、卻窄到撐不起貼材體積的面片：正式 04 用同一支判（:func:`~aosr.geometry.plan_zones.zones_too_narrow`），上面貼了
    有厚度的材料它就拒收。併進隔壁的與併完還留在房間殼裡的都算；整塊落在切角外的不算。斜牆分區太窄，方案驗證自己會擋。"""
    room, layers = _outline(scheme), {triangle.layer for triangle in scheme_room_shell(scheme).shell}
    found = set(zones_too_narrow(room.walls, room.height_m, room.limits, room.frame, room.zones, layers, snap_m=room.weld_m))
    return frozenset(key for key in scheme_patch_keys(scheme) if key[1] and zone_layer(key[0].wall_name(), key[1]) in found)


def scheme_slab_room(scheme: Scheme, slabs: Mapping[PatchKey, tuple[Sequence[float], float]], *, frequencies_hz: Sequence[float],
                     source_version: str, mesh: SlabMeshSettings | None = None) -> SlabRoomInput:
    """方案 → 直解的幾何輸入（``SlabRoomInput.v1``）；``slabs`` 每一片給（切面離牆幾公尺, 深度上限），沒有薄層的給空的。

    房間殼見 :func:`scheme_room_shell`；網格的頻率上限、每波長格數、亂數種子與焊接距離都跟正式 04 組有限元素時同一份；
    ``mesh`` 只給考卷換粗一點的網格用。"""
    sources, receivers = scheme_points(scheme)
    return slab_room_input(
        scheme_room_shell(scheme), source_version=source_version, keys=scheme_patch_keys(scheme), slabs=slabs, sources=sources, receivers=receivers,
        frequencies_hz=frequencies_hz, length_unit=LENGTH_UNIT, frequency_unit=FREQUENCY_UNIT,
        mesh=mesh or SlabMeshSettings(FEM_GEOMETRIC_CROSSOVER_CAP_HZ, FEM_ELEMENTS_PER_WAVELENGTH, scheme.scene.sound_speed_m_s,
                                      FEM_MESH_RANDOM_SEED, _weld_m()))


def _patch_names[K: BoundaryKey](materials: Mapping[K, object]) -> tuple[str, ...]:
    """轉成以面片名為鍵的字典之前，照原始鍵逐筆取面片名：同一片給了兩次（例如 ``Wall.FLOOR`` 與 ``(Wall.FLOOR, "")``
    兩種合法寫法）一律拒收，不讓後一筆靜默蓋掉前一筆（#2026 第二棒 R2）。"""
    names = tuple(surface_id(key) for key in materials)
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"匯出材料同一面片給了兩次：{repeated}")
    return names


def _zoned_scene[K: BoundaryKey](scene: Scene, materials: Mapping[K, SurfaceMaterial | None],
                                 replaced: dict[str, MaterialScattering | None]) -> Scene:
    """有分區的那一路：外框牆每一區照方案的區序寫回 ``surface_zones_by_wall``；斜牆分區（#2026 第二棒）每一區寫回
    ``scene.plan.corner_zones``（區的座標、代號照留，只換材料與點名的散射）。面片名要跟方案逐一同序（外框在前、斜牆在後）。
    外框六面是六個固定阻抗（沒有分區清單，#2026 第二棒 R1）時每面當整面一區寫（材料一律換成傳進來的那一份，
    用不到原本的數字），寫完照方案格式自己折回六個數字。"""
    names = _patch_names(materials)
    given_by_name = dict(zip(names, materials.values(), strict=True))
    expected: list[str] = []

    def row(zone: Mapping[str, object], name: str) -> dict[str, object]:
        expected.append(name)
        material = given_by_name.get(name)
        if material is None:
            raise ValueError(f"方案牆面要每個面片都有構造；缺或剛性：{name}")
        written = {**zone, "material": material.model_dump()}
        if name in replaced:
            item = replaced.pop(name)
            written.pop("scattering", None)
            if item is not None:
                written["scattering"] = item.model_dump()
        return written

    original = scene.surface_zones_by_wall
    frame: dict[str, list[tuple[dict[str, object], str]]] = {
        wall.wall_name(): [({"area": "whole_wall"}, wall.wall_name())] if original is None else
        [(zone.model_dump(), wall.wall_name() + ("@" + zone.id if isinstance(zone, RectangleZone) else ""))
         for zone in original[wall.wall_name()]] for wall in Wall.all()}
    zones_by_wall = {wall: [row(zone, name) for zone, name in cells] for wall, cells in frame.items()}
    corner_zones = {corner: [row(cell.model_dump(), f"{corner}@{cell.id}") for cell in cells]
                    for corner, cells in ordered_corner_zones(None if scene.plan is None else scene.plan.corner_zones)}
    if names != tuple(expected) or replaced:
        raise ValueError("匯出材料的面片清單與輸入方案不同")
    content = validation_content(scene)
    if not isinstance(content, dict):
        raise TypeError("場景內容必須是欄位字典")
    document = {name: value for name, value in content.items() if name not in (OLD_WALL_FIELD, ZONE_WALL_FIELD)}
    if corner_zones:
        plan = document["plan"]
        if not isinstance(plan, dict):
            raise TypeError("場景的平面內容必須是欄位字典")
        document["plan"] = {**plan, "corner_zones": corner_zones}
    return Scene.model_validate({**document, ZONE_WALL_FIELD: zones_by_wall})


def scene_with_materials[K: BoundaryKey](scene: Scene, materials: Mapping[K, SurfaceMaterial | None], *,
                                         scattering: Mapping[str, MaterialScattering | None] | None = None) -> Scene:
    """把六面材料寫進方案場景的牆面欄位：每面一區（``whole_wall``，#309 構造牆進方案的格式），舊的固定阻抗欄拿掉；
    「不貼」面寫回保留的原牆材料（六面全是固定阻抗時，方案格式自己折回舊欄）。

    方案格式沒有「剛性」的寫法（表面分區每面必須是一種材料，固定阻抗欄只收正數），所以真剛性面（None）拒收：
    替身與完整模型都把那一面當剛性算過，寫成任何別的材料，匯出的方案就不再是剛才驗過的那一組。其餘場景欄位不動。
    ``scattering``（鍵是面片名，整面就是牆名）點名的片連散射一起換，None 拿掉舊值；沒點名的片照留。
    斜牆分區（「角名@區代號」，#2026 第二棒）寫回 ``scene.plan.corner_zones``（見 :func:`_zoned_scene`）：場景切了斜牆分區
    就照場景核完整面片清單（外框在前、斜牆分區在後），只給六面外框、漏了斜牆分區一律拒收（#2026 第二棒 R1）。
    同一面片給了兩次（``Wall.FLOOR`` 與 ``(Wall.FLOOR, "")`` 兩種寫法並用）不論哪一路都拒收（#2026 第二棒 R2）。
    """
    replaced = dict(scattering or {})
    _patch_names(materials)
    corner_zoned = scene.plan is not None and bool(scene.plan.corner_zones)
    if corner_zoned or any(isinstance(key, tuple) and key[1] for key in materials):
        return _zoned_scene(scene, materials, replaced)
    whole_wall_materials(scene.surface_zones_by_wall or {})
    by_key = cast(Mapping[BoundaryKey, SurfaceMaterial | None], materials)
    given = {wall: material for wall in Wall.all() if (material := by_key.get(wall)) is not None}
    absent = [wall.wall_name() for wall in Wall.all() if wall not in given]
    if absent:
        raise ValueError(f"方案牆面要六面都有構造；缺或剛性：{absent}（方案格式沒有剛性的寫法）")
    # 沒點名的整面一區照留；換材料而沒帶散射的那面用 None 清掉，退回場景原有的牆值或產品預設。
    kept = {name: cells[0].scattering for name, cells in (scene.surface_zones_by_wall or {}).items()} | replaced
    if not set(replaced) <= {wall.wall_name() for wall in Wall.all()}:
        raise ValueError("匯出材料的面片清單與輸入方案不同")
    zones = {wall.wall_name(): (WholeWallZone(area="whole_wall", material=given[wall], scattering=kept.get(wall.wall_name())),)
             for wall in Wall.all()}
    content = validation_content(scene)
    if not isinstance(content, dict):
        raise TypeError("場景內容必須是欄位字典")
    document = {name: value for name, value in content.items() if name not in (OLD_WALL_FIELD, ZONE_WALL_FIELD)}
    return Scene.model_validate({**document, ZONE_WALL_FIELD: zones})


def exported_scheme(scheme: Scheme, scene: Scene, gradient_id: str, *, purpose: str | None = None) -> Scheme:
    """原方案換場景、方案代號與本次評分用途；沒另給用途時沿用原方案。"""
    content = validation_content(scheme)
    if not isinstance(content, dict):
        raise TypeError("方案內容必須是欄位字典")
    return Scheme.model_validate({**content, "scene": scene, "scheme_id": f"{scheme.scheme_id}-gradient-{gradient_id[:8]}",
                                  "purpose": scheme.purpose if purpose is None else purpose})
