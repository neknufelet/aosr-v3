"""每一區真的在房間殼上的面積（Astra 補審第九批 #1140 r2-N1）。

非長方形房間的分區照舊用外框那一面的座標，平面外面的那一截不存在、算的時候裁掉（``geometry.plan_zones``）。
結果頁的摘要、逐區面積與施工清單照裁過的面積算：整塊被裁掉的區不算貼了東西，也不進施工清單。
長方形房間（沒有平面）就是矩形本身的面積。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from pydantic import ValidationError

from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.plan_zones import plan_wall_of, zone_of
from aosr.geometry.room_shell import Vec3
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces
from aosr.geometry.zone_fill import wall_size_m
from aosr.reporting.scheme import Scheme

Triangle = tuple[Vec3, Vec3, Vec3]
ZoneKey = tuple[str, str]


class ZoneAreas(dict[tuple[str, str], float]):
    """面積與可用狀態；known 為假時沒有任何可拿來顯示或比較的面積。"""

    def __init__(self, values: Mapping[ZoneKey, float] | None = None, *, known: bool = True,
                 shapes: Mapping[ZoneKey, tuple[Triangle, ...]] | None = None) -> None:
        super().__init__(values or {})
        self.known = known
        self.shapes = dict(shapes or {})


def zone_areas(scheme: Scheme) -> ZoneAreas:
    """（外框牆名, 區代號）對真的在房間殼上的面積（平方公尺）；整面一區的代號是 :data:`WHOLE_WALL_KEY`。
    整塊被平面裁掉的區不在裡面（面積當 0）。切出來的斜牆自己給了材質就不算哪一面外框牆的區；切了分區的斜牆每一區記在
    （角名, 區代號）下；都沒給的跟它那一側的外框牆同一種材料（``PlanLayerMaterials``），面積算進那一面的整面一區。
    房間殼建不起來時回 known=False，呼叫端要明說面積算不出來，不能當成零或拿矩形框補。"""
    scene = scheme.scene
    zones = scene.surface_zones_by_wall or {}
    if scene.plan is not None:
        try:
            return _plan_areas(scheme)
        except ValueError:
            return ZoneAreas(known=False)
    found = ZoneAreas()
    for wall, cells in zones.items():
        width, height = wall_size_m(scene.room_m, wall)
        for cell in cells:
            if isinstance(cell, RectangleZone):
                (u0, u1), (v0, v1) = cell.u_m, cell.v_m
                found[(wall, cell.id)] = (u1 - u0) * (v1 - v0)
            else:
                found[(wall, WHOLE_WALL_KEY)] = width * height
    return found


def _plan_areas(scheme: Scheme) -> ZoneAreas:
    scene = scheme.scene
    assert scene.plan is not None
    own = set(scene.plan.corner_materials or {})
    zoned = set(scene.plan.corner_zones or {})
    room = PlanRoom.of(scene.plan, scene.room_m, scene.surface_zones_by_wall or {})
    faces = plan_faces(room)
    found: dict[ZoneKey, float] = {}
    shapes: dict[ZoneKey, list[Triangle]] = {}
    for index, area in enumerate(faces.triangle_areas()[:faces.shell_triangles]):
        layer = faces.layers[int(faces.layer_of[index])]
        wall = plan_wall_of(layer)
        if wall in CORNERS and wall in own:
            continue
        # 斜牆分區（#2026 第三棒）：面積記在（角名, 區代號）下，不跟側牆同代號的區撞在一起。
        owner = wall if wall in zoned else room.frame.box_wall(wall)
        key = (owner, zone_of(layer) or WHOLE_WALL_KEY)
        found[key] = found.get(key, 0.0) + float(area)
        points = tuple((float(point[0]), float(point[1]), float(point[2])) for point in faces.corners[index])
        shapes.setdefault(key, []).append(cast(Triangle, points))
    return ZoneAreas(found, shapes={key: tuple(triangles) for key, triangles in shapes.items()})


def draft_zone_areas(document: Mapping[str, object]) -> dict[str, dict[str, float | None]]:
    """分區頁草稿每一區真的在房間殼上的面積（牆 → 區代號 → 平方公尺；整塊被平面裁掉的區寫 0）：分區頁結果列與逐區面積照它，
    不照矩形框算（逐塊審主線第五步 Astra 高 H3：修前推牆或切角裁掉的那一截也算進去，報 0.6 m²、實際 0）。草稿讀不成方案回空的，
    頁面照舊用框的面積；方案讀得進但殼建不起來時，每區回 None，頁面要顯示面積算不出來。"""
    try:
        scheme = Scheme.model_validate(document)
    except ValidationError:
        return {}
    areas = zone_areas(scheme)
    found = {wall: {(zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY):
                    (areas.get((wall, zone.id if isinstance(zone, RectangleZone) else WHOLE_WALL_KEY), 0.0)
                     if areas.known else None) for zone in zones}
             for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items()}
    plan = scheme.scene.plan
    for corner, cells in ((plan.corner_zones if plan is not None else None) or {}).items():
        found[corner] = {cell.id: areas.get((corner, cell.id), 0.0) if areas.known else None for cell in cells}
    return found


def zone_has_area(areas: ZoneAreas | Mapping[str, Mapping[str, float | None]], wall: str, zone: str) -> bool:
    """這一區是不是還算有面積：算不出時照常檢查／照常算，只有確認面積為零才略過。

    同時收 :class:`ZoneAreas`（方案面積，``known`` 為假時一律回真）與 :func:`draft_zone_areas` 的巢狀對照
    （值缺席或為 ``None`` 表示算不出，一律回真；已確認不超過零才回假）。"""
    if isinstance(areas, ZoneAreas):
        return not areas.known or areas.get((wall, zone), 0.0) > 0.0
    area = areas.get(wall, {}).get(zone)
    return area is None or area > 0.0
