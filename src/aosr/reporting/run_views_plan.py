"""結果頁反射圖在非長方形房間（#1403、#1450）要的幾何：每條牆面路徑的反彈點，與地板輪廓。

路徑表（:func:`aosr.physics.plan_report_paths.plan_path_table`）那一列沒有存反彈點；這裡用同一份房間殼路徑、
同一個家具過濾再走一次，所以一列對一列、次序相同。放在結果頁這一側而不改路徑表那一支：那一支在物理身分的閉包裡，
改一個字已存結果全要重算；這一支只有 :mod:`aosr.reporting.run_views` 載入，不在閉包裡。
"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.plan_zones import zone_of
from aosr.geometry.shoebox import Point, Room
from aosr.physics.furniture_scene import FurnitureLaneInputs
from aosr.physics.plan_furniture import unblocked_paths
from aosr.physics.plan_report_paths import _FIXED_ORDER
from aosr.geometry.report_plan import RoomPlan, plan_limits
from aosr.geometry.report_surfaces import ZonesByWall
from aosr.physics.shell_paths import ShellPathTable, shell_path_table
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces, report_wall_name

Vec3 = tuple[float, float, float]
# 一個反彈點：（同一點連撞的幾面，每一面是報表牆名與求解實際命中的分區，照牆的固定排列；那一點）。
Bounce = tuple[tuple[tuple[str, str | None], ...], Vec3]


class OutlineWall(BaseModel):
    """地板輪廓的一段牆：報表上的牆名（外框那一面，或四個角的斜牆名）與它的起點（房間座標 x, y），逆時針。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    wall: str
    start: tuple[float, float]


def _point(values: np.ndarray[tuple[int], np.dtype[np.float64]]) -> Vec3:
    return (float(values[0]), float(values[1]), float(values[2]))


def _bounces(room: PlanRoom, paths: ShellPathTable, index: int) -> tuple[Bounce, ...]:
    """從聲源那一側數起的每一個反彈點；同一點（交線、角落）連撞的幾面併成一點。

    「同一點」跟路徑表排牆名那一支同一個判法：差在外框最長邊的 64 個機器 ε 以內才算（房間殼兩次反射各自算交點，
    正好過交線時只差浮點捨入）。"""
    order = int(paths.order[index])
    # 分區照求解命中的那個圖層帶過去，不拿反彈點回分區清單重猜：點正好在區界上時浮點進位會猜到隔壁或猜不到（#1454 回頭審）。
    hits = [(report_wall_name(room, paths.layers[int(layer)]), zone_of(paths.layers[int(layer)]))
            for layer in paths.bounce_layer[index, :order]]
    points = paths.bounce_points[index, :order]
    box = room.frame.room
    same_point_m = 64.0 * float(np.finfo(np.float64).eps) * max(box.Lx, box.Ly, box.Lz)
    out: list[Bounce] = []
    group: list[tuple[str, str | None]] = []
    for position, hit in enumerate(hits):
        if group and float(np.linalg.norm(points[position] - points[position - 1])) > same_point_m:
            out.append((tuple(sorted(group, key=lambda item: _FIXED_ORDER.index(item[0]))), _point(points[position - 1])))
            group = []
        group.append(hit)
    if group:
        out.append((tuple(sorted(group, key=lambda item: _FIXED_ORDER.index(item[0]))), _point(points[order - 1])))
    return tuple(out)


def plan_path_bounces(*, plan: RoomPlan, room_m: Room, source: Point, receiver: Point, reflection_order_k: int,
                      furniture: FurnitureLaneInputs | None, zones_by_wall: ZonesByWall | None = None,
                      ) -> tuple[tuple[Bounce, ...], ...]:
    """路徑表每一列牆面列的反彈點，一列對一列（第 0 列是直達、沒有反彈點）；家具列自己帶反射點，不在這裡。
    有矩形分區時用同一個照分區切開的房間殼（跟路徑表那一支同一份）。"""
    room = PlanRoom.of(plan, room_m, zones_by_wall)
    every = shell_path_table(plan_faces(room), source.as_tuple(), receiver.as_tuple(), max_order=reflection_order_k,
                             tol_m=SHELL_GEOMETRY_TOL_M)
    paths, _ = unblocked_paths(every, furniture, direct_message="直達路徑不存在或被家具擋住，不符合擺位要求：")
    return tuple(_bounces(room, paths, index) for index in range(paths.path_count))


def plan_outline(plan: RoomPlan, room_m: Room) -> tuple[OutlineWall, ...]:
    """地板輪廓：逆時針每一段牆（沒切的角不出現），牆名跟反射路徑的 ``via`` 同一套。"""
    room = PlanRoom.of(plan, room_m)
    frame = plan.frame(room_m)
    out = []
    for edge in plan.plan_walls(room_m).edges(plan_limits()):
        x, y = frame.to_room(edge.start)
        out.append(OutlineWall(wall=report_wall_name(room, edge.wall), start=(round(x, 4), round(y, 4))))
    return tuple(out)
