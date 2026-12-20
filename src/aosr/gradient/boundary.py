"""搜尋面片共用座標：@ 不在區代號字集，也不占變數的點或命令列的等號。

斜牆分區（#2026 第二棒）的面片代號是「角名@區代號」（例 ``front_left@a``），鍵是 ``(CornerWall(角名), 區代號)``，
排在六面外框牆之後；整面斜牆不是設計面片，沒有面片代號。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple, TypeAlias

from aosr.geometry.shoebox import Wall
from aosr.physics.fem_reduced_boundary import (
    CornerWall, PatchKey, PatchKeys, WallPatchKey, boundary_patches, checked_patch_keys, surface_of,
)
from aosr.physics.report_plan import ordered_corner_zones
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import Scheme

BoundaryKey: TypeAlias = Wall | PatchKey
# 只有外框牆的鍵（長方體與舊呼叫端的寫法）；Mapping 的鍵型別不變（invariant），收材料表的型別另外列它一格。
WallBoundaryKey: TypeAlias = Wall | WallPatchKey


def surface_id(key: BoundaryKey) -> str:
    wall, zone = key if isinstance(key, tuple) else (key, "")
    return wall.wall_name() + ("@" + zone if zone else "")


def patch_key(name: str) -> PatchKey:
    """面片代號 → 面片鍵：外框牆「牆名」或「牆名@區代號」、斜牆分區「角名@區代號」（整面斜牆不是設計面片，不收）。"""
    wall, separator, zone = name.partition("@")
    found = surface_of(wall)
    if (found is None or (separator and (not zone or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in zone)))
            or (isinstance(found, CornerWall) and not zone)):
        raise ValueError(f"面片代號不認識：{name!r}")
    return found, zone


def is_corner_surface(name: str) -> bool:
    """面片代號是不是斜牆分區（「角名@區代號」）。"""
    return isinstance(surface_of(name.partition("@")[0]), CornerWall)


def surface_ids(keys: PatchKeys) -> tuple[str, ...]:
    return tuple(surface_id(key) for key in keys)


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


def design_patch_keys(names: Sequence[str]) -> PatchKeys:
    return checked_patch_keys(tuple(patch_key(name) for name in names))


def named_materials[K: BoundaryKey, V](materials: Mapping[K, V]) -> dict[str, V]:
    return {surface_id(key): value for key, value in materials.items()}


def material_keys[K: BoundaryKey, V](materials: Mapping[K, V]) -> PatchKeys:
    names = named_materials(materials)
    if all(isinstance(key, Wall) for key in materials):
        return boundary_patches()
    # 方案建立的字典已照 boundary_patches 排好；不要排序抹掉區序。
    return design_patch_keys(tuple(names))


def partition_identity(keys: PatchKeys) -> tuple[tuple[str, str], ...]:
    return tuple((w.wall_name(), z) for w, z in keys) if keys != boundary_patches() else ()
