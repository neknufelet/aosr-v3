"""04 結果頁與施工清單的斜牆分區（#2026 第三棒）：每一面切了分區的斜牆，每一區換回原牆、列一列。

跟六面的區同一套規則（``zone_result.derive_baseline``）：指了原方案照原方案那一角（那一角也分了區就照蓋住這一區的那一區，
整面一種材質或跟著側牆就整面那一種）；沒指時背後換過的區照設計設定記的換之前那一面、貼在原牆上的拆掉加貼層、其餘當成沒動。
座標、面積與地板上兩端都從 04 逐區列那一支取（``corner_surface_rows``），每一面斜牆各區面積加總正好是斜牆寬×房高。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from aosr.geometry.plan_walls import Vec2
from aosr.geometry.shoebox import Room
from aosr.gui.wall_words import CORNER_WORDS
from aosr.gui.zone_design import DesignSettings
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_plan import CornerName, PlanCornerMaterial, RoomPlan, corner_widths, plan_limits
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone, WholeWallZone
from aosr.reporting.corner_zone_rows import CornerSurfaceRow, corner_surface_rows, snapped_span
from aosr.reporting.scheme import Scheme


class CornerBaselineRefused(ValueError):
    """原方案的斜牆鋪不上設計這一區；訊息是給人看的一句話。"""


@dataclass(frozen=True)
class CornerZoneBaseline:
    """一面斜牆的一區：設計與基準的材料、散射、斜牆座標（u 從前牆或後牆那一端量起、v 是離地高度）、面積與地板上兩端。"""

    corner: str
    zone_id: str
    u_m: tuple[float, float]
    v_m: tuple[float, float]
    design: SurfaceMaterial
    baseline: SurfaceMaterial
    design_scattering: MaterialScattering | None
    baseline_scattering: MaterialScattering | None
    area_m2: float
    ends_m: tuple[Vec2, Vec2]


def _point(row: CornerSurfaceRow, u: float) -> Vec2:
    """斜牆上離 u=0 那一端 ``u`` 公尺的地板點（房間座標）。"""
    t = u / row.width_m if row.width_m > 0 else 0.0
    (ax, ay), (bx, by) = row.u0_xy_m, row.u1_xy_m
    return ax + (bx - ax) * t, ay + (by - ay) * t


def original_corner_surface(original_plan: RoomPlan | None, corner: str, zone_id: str, span: tuple[tuple[float, float], tuple[float, float]],
                            size: tuple[float, float], filled: Mapping[CornerName, PlanCornerMaterial] | None,
                            scheme_id: str) -> tuple[SurfaceMaterial, MaterialScattering | None]:
    """原方案在這一面斜牆這一區（``span`` 是斜牆座標 u、v，``size`` 是斜牆寬與房高）的材料與散射：那一角分了區就要有一區
    整個蓋住它（差不到平面長度容差算蓋住）；整面一種材質或跟著側牆（``filled``）就是整面那一種。"""
    tol = plan_limits().tolerance_m
    cells = dict((str(name), tuple(items)) for name, items in ((original_plan.corner_zones if original_plan is not None else None) or {}).items())
    if corner in cells:
        (u0, u1), (v0, v1) = span
        for cell in cells[corner]:
            (a0, a1), (b0, b1) = snapped_span(cell.u_m, size[0]), snapped_span(cell.v_m, size[1])
            if a0 - tol <= u0 and u1 <= a1 + tol and b0 - tol <= v0 and v1 <= b1 + tol:
                return cell.material, cell.scattering
        raise CornerBaselineRefused(f"原方案「{scheme_id}」在{CORNER_WORDS[corner]}的切線劃過設計的「{zone_id}」這一區，"
                                    "原牆鋪不上去；把設計這一區沿原方案的切線切開，或改設計設定指的原方案")
    item = {str(name): value for name, value in (filled or {}).items()}.get(corner)
    if item is None:
        raise CornerBaselineRefused(f"原方案「{scheme_id}」的{CORNER_WORDS[corner]}看不出原本是什麼（跟著分了區的側牆），原牆鋪不上去")
    return item.material, item.scattering


def overlapping_corner_zones(original_plan: RoomPlan | None, room: Room, corner: str,
                             box: tuple[tuple[float, float], tuple[float, float]],
                             filled: Mapping[CornerName, PlanCornerMaterial] | None) -> tuple[SurfaceZone, ...]:
    """原方案在這一面斜牆跟這一區有重疊面積的每一區（同六面的 ``zone_result.overlapping_zones``，邊相接不算）：那一角
    分了區照分區（座標照斜牆兩端貼齊）；整面一種材質或跟著側牆（``filled``）就是整面那一區；原方案沒有這面斜牆回空的。
    修前斜牆走六面那一支，角名送進只認六面的 ``wall_size_m``，限制檢查與開跑預覽一起 500（#2063 R1 第 2 項）。"""
    width = corner_widths(original_plan, room).get(corner) if original_plan is not None else None
    if original_plan is None or width is None:
        return ()
    cells = {str(name): items for name, items in (original_plan.corner_zones or {}).items()}.get(corner)
    if cells:
        (u0, u1), (v0, v1) = box
        found: list[SurfaceZone] = []
        for cell in cells:
            (a0, a1), (b0, b1) = snapped_span(cell.u_m, width), snapped_span(cell.v_m, room.Lz)
            if min(u1, a1) > max(u0, a0) and min(v1, b1) > max(v0, b0):
                found.append(cell)
        return tuple(found)
    item = {str(name): value for name, value in (filled or {}).items()}.get(corner)
    return () if item is None else (WholeWallZone(area="whole_wall", material=item.material, scattering=item.scattering),)


def whole_face_originals(original_plan: RoomPlan, room: Room, design_plan: RoomPlan | None,
                         scheme_id: str) -> dict[CornerName, PlanCornerMaterial]:
    """原方案分了區、設計沒分區（整面一種材質或跟著側牆）的每一面斜牆的基準：原方案要有一區蓋滿整面才換得回去，那一區
    就是整面的原牆；劃過就照六面「切線劃過設計的整面這一區」那一句拒收（:class:`CornerBaselineRefused`）。
    修前這一角被略過、基準改跟側牆，原方案貼的東西不見了，04 誤報「每一區都跟原牆基準一樣」（#2063 R1 第 3 項）。"""
    widths = corner_widths(original_plan, room)
    zoned = {str(name) for name in ((design_plan.corner_zones if design_plan is not None else None) or {})}
    found: dict[CornerName, PlanCornerMaterial] = {}
    for name in (original_plan.corner_zones or {}):
        width = widths.get(name)
        if str(name) in zoned or width is None:
            continue
        material, scattering = original_corner_surface(original_plan, str(name), "整面", ((0.0, width), (0.0, room.Lz)),
                                                       (width, room.Lz), None, scheme_id)
        try:
            found[name] = PlanCornerMaterial(material=material, scattering=scattering)
        except ValueError as error:
            raise CornerBaselineRefused(f"原方案「{scheme_id}」的{CORNER_WORDS[str(name)]}那一區當不了整面斜牆的材料，"
                                        "原牆鋪不上去") from error
    return found


def corner_zone_baselines(design: Scheme, settings: DesignSettings | None, *, original_plan: RoomPlan | None = None,
                          original_filled: Mapping[CornerName, PlanCornerMaterial] | None = None,
                          original_id: str | None = None) -> tuple[CornerZoneBaseline, ...]:
    """設計每一面切了分區的斜牆每一區的基準（照 CORNERS、區照方案）；沒有斜牆分區是空的。
    ``original_id`` 給了就照原方案（``original_plan`` 與它補好跟側牆走的斜牆 ``original_filled``）。"""
    plan = design.scene.plan
    if plan is None or not plan.corner_zones:
        return ()
    cells = {(str(corner), cell.id): cell for corner, items in plan.corner_zones.items() for cell in items}
    found: list[CornerZoneBaseline] = []
    for row in corner_surface_rows(plan, design.scene.room_m):
        if row.zone_id is None:
            continue
        cell = cells[(row.corner, row.zone_id)]
        item = settings.zones.get(row.corner, {}).get(row.zone_id) if settings is not None else None
        material: SurfaceMaterial
        if original_id is not None:
            material, scattering = original_corner_surface(original_plan, row.corner, row.zone_id, (row.u_m, row.v_m),
                                                           (row.width_m, row.height_m), original_filled, original_id)
        elif item is not None and item.backing_wall is not None:
            material, scattering = item.backing_wall, item.backing_scattering
        elif isinstance(cell.material, MountedOnWall):
            material, scattering = cell.material.wall, (item.mounted_wall_scattering if item is not None else None)
        else:
            material = cell.material
            scattering = item.mounted_wall_scattering if item is not None and item.kept_wall else cell.scattering
        found.append(CornerZoneBaseline(row.corner, row.zone_id, row.u_m, row.v_m, cell.material, material, cell.scattering,
                                        scattering, row.area_m2, (_point(row, row.u_m[0]), _point(row, row.u_m[1]))))
    return tuple(found)


def laid_corner_zones(rows: tuple[CornerZoneBaseline, ...], plan: RoomPlan) -> dict[str, tuple[RectangleZone, ...]] | None:
    """基準方案的斜牆分區：同一套切法（位置照方案原值），每一區換成基準那一份材料與散射；沒有斜牆分區回 None。"""
    if not plan.corner_zones:
        return None
    by_key = {(row.corner, row.zone_id): row for row in rows}
    return {str(corner): tuple(cell.model_copy(update={"material": by_key[(str(corner), cell.id)].baseline,
                                                        "scattering": by_key[(str(corner), cell.id)].baseline_scattering})
                               for cell in items)
            for corner, items in plan.corner_zones.items()}
