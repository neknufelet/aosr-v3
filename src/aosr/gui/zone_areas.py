"""每一區真的在房間殼上的面積（Astra 補審第九批 #1140 r2-N1）。

非長方形房間的分區照舊用外框那一面的座標，平面外面的那一截不存在、算的時候裁掉（``geometry.plan_zones``）。
結果頁的摘要、逐區面積與施工清單照裁過的面積算：整塊被裁掉的區不算貼了東西，也不進施工清單。
長方形房間（沒有平面）就是矩形本身的面積。
"""
from __future__ import annotations

from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.plan_zones import plan_wall_of, zone_of
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.physics.report_surfaces import RectangleZone
from aosr.physics.three_lane_report_plan import PlanRoom, layer_areas
from aosr.physics.zone_fill import wall_size_m
from aosr.reporting.scheme import Scheme


def zone_areas(scheme: Scheme) -> dict[tuple[str, str], float]:
    """（外框牆名, 區代號）對真的在房間殼上的面積（平方公尺）；整面一區的代號是 :data:`WHOLE_WALL_KEY`。
    整塊被平面裁掉的區不在裡面（面積當 0）。切出來的斜牆自己給了材質就不算哪一面外框牆的區；沒給的跟它那一側的
    外框牆同一種材料（``PlanLayerMaterials``），面積算進那一面的整面一區。
    房間殼建不起來（還沒算過、分區切得太細的方案）就照矩形本身的面積，不讓首頁或結果頁整頁失敗。"""
    scene = scheme.scene
    zones = scene.surface_zones_by_wall or {}
    if scene.plan is not None:
        try:
            return _plan_areas(scheme)
        except ValueError:
            pass
    found: dict[tuple[str, str], float] = {}
    for wall, cells in zones.items():
        width, height = wall_size_m(scene.room_m, wall)
        for cell in cells:
            if isinstance(cell, RectangleZone):
                (u0, u1), (v0, v1) = cell.u_m, cell.v_m
                found[(wall, cell.id)] = (u1 - u0) * (v1 - v0)
            else:
                found[(wall, WHOLE_WALL_KEY)] = width * height
    return found


def _plan_areas(scheme: Scheme) -> dict[tuple[str, str], float]:
    scene = scheme.scene
    assert scene.plan is not None
    own = set(scene.plan.corner_materials or {})
    room = PlanRoom.of(scene.plan, scene.room_m, scene.surface_zones_by_wall or {})
    found: dict[tuple[str, str], float] = {}
    for layer, area in layer_areas(room).items():
        wall = plan_wall_of(layer)
        if wall in CORNERS and wall in own:
            continue
        key = (room.frame.box_wall(wall), zone_of(layer) or WHOLE_WALL_KEY)
        found[key] = found.get(key, 0.0) + area
    return found
