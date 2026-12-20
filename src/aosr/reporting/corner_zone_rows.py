"""斜牆逐區列（#2026 第一棒，給 04 結果頁）：每一面切出來的斜牆每一區一列，處理材、斜牆座標、面積，純函式。

整面一種材質（``corner_materials``）的斜牆一列（``zone_id`` 是 None）；分了區（``corner_zones``）的每一區一列；切了角卻
沒自己給材質的斜牆也一列（``material`` 是 None＝跟著那一側的側牆），所以一面斜牆各列面積加總正好是斜牆寬×房高。
沒切出來的角不出列（全零平面帶著挑好的材質那種也不出）。

斜牆座標：u 從落在前牆或後牆上的那一端（u=0）量到落在側牆上的那一端（u=斜牆寬），v 是離地高度。兩端在房間座標的
平面位置照列附上（``u0_xy_m``、``u1_xy_m``），畫面不必自己推方向。區界跟兩端差不到平面長度容差就貼齊（同方案驗證）。
這一支只交資料、不畫畫面；畫面接線是後續的 GUI 棒。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from aosr.geometry.plan_walls import CORNERS, Vec2
from aosr.geometry.plan_zones import corner_u_ends, zone_layer
from aosr.geometry.shoebox import Room
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.physics.report_plan import RoomPlan, corner_zone_text, ordered_corner_zones
from aosr.reporting.scheme import plan_limits


@dataclass(frozen=True)
class CornerSurfaceRow:
    """一面斜牆的一區（或整面）。``layer`` 是房間殼與有限元素裡的圖層名：整面是角名，分區是「角名.區代號」。

    ``material`` 是 None＝這面斜牆沒自己給材質，跟著那一側的側牆。``width_m`` 是整面斜牆寬、``height_m`` 是房高；
    ``u0_xy_m``、``u1_xy_m`` 是 u=0 與 u=斜牆寬兩端在房間座標的 (x, y)。"""

    corner: str
    zone_id: str | None
    layer: str
    material: SurfaceMaterial | None
    scattering: MaterialScattering | None
    u_m: tuple[float, float]
    v_m: tuple[float, float]
    width_m: float
    height_m: float
    u0_xy_m: Vec2
    u1_xy_m: Vec2

    @property
    def area_m2(self) -> float:
        return (self.u_m[1] - self.u_m[0]) * (self.v_m[1] - self.v_m[0])


def snapped_span(span: tuple[float, float], end: float) -> tuple[float, float]:
    """斜牆座標一個方向的範圍：跟 0 或 ``end`` 差不到平面長度容差的那一端改成正好 0 或 ``end``（同方案驗證的貼齊）。"""
    tol = plan_limits().tolerance_m

    def snap(value: float) -> float:
        return 0.0 if abs(value) <= tol else end if abs(value - end) <= tol else value

    return snap(span[0]), snap(span[1])


def corner_surface_rows(plan: RoomPlan, room: Room) -> tuple[CornerSurfaceRow, ...]:
    """切出來的每一面斜牆照 CORNERS 排（前左、前右、後左、後右），分了區的每一區照方案寫的次序；分區不合法就停。"""
    problem = corner_zone_text(plan, room)
    if problem is not None:
        raise ValueError(problem)
    frame = plan.frame(room)
    edges = {edge.wall: edge for edge in plan.plan_walls(room).edges(plan_limits()) if edge.wall in CORNERS}
    zones = dict(ordered_corner_zones(plan.corner_zones))
    whole = {str(name): item for name, item in (plan.corner_materials or {}).items()}
    height = room.Lz
    rows: list[CornerSurfaceRow] = []
    for corner in CORNERS:
        edge = edges.get(corner)
        if edge is None:
            continue
        width = edge.length_m()
        start, end = (frame.to_room(point) for point in corner_u_ends(edge))
        if corner in zones:
            rows.extend(CornerSurfaceRow(
                corner=corner, zone_id=cell.id, layer=zone_layer(corner, cell.id), material=cell.material,
                scattering=cell.scattering, u_m=snapped_span(cell.u_m, width), v_m=snapped_span(cell.v_m, height),
                width_m=width, height_m=height, u0_xy_m=start, u1_xy_m=end) for cell in zones[corner])
            continue
        item = whole.get(corner)
        rows.append(CornerSurfaceRow(
            corner=corner, zone_id=None, layer=corner, material=None if item is None else item.material,
            scattering=None if item is None else item.scattering, u_m=(0.0, width), v_m=(0.0, height),
            width_m=width, height_m=height, u0_xy_m=start, u1_xy_m=end))
    return tuple(rows)


def corner_areas(rows: Sequence[CornerSurfaceRow]) -> dict[str, float]:
    """每一面斜牆各列面積加總（照列的先後）；蓋滿的斜牆等於斜牆寬×房高（浮點加總的捨入除外）。"""
    totals: dict[str, float] = {}
    for row in rows:
        totals[row.corner] = totals.get(row.corner, 0.0) + row.area_m2
    return totals


def corner_wall_areas(rows: Sequence[CornerSurfaceRow]) -> Mapping[str, float]:
    """每一面斜牆的整面面積（斜牆寬×房高），給畫面跟 :func:`corner_areas` 對帳。"""
    return {row.corner: row.width_m * row.height_m for row in rows}
