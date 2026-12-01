"""非長方形房間牆面上的矩形分區（票 #1403 第四刀 d）：把平面描出的房間殼照分區切成子圖層。

**座標不換。** 分區照舊用外框那一面的座標（直立牆 u 是沿牆那一軸、v 是高；地板天花 u 是 x、v 是 y），
而且照舊蓋滿外框那一面；平面外面的那一截不存在，切的時候裁掉。長方形房間就是零切角的平面。

**子圖層。** 平面的每一面（直立牆一個四邊形、地板天花各一個凸多邊形）用它那一面外框牆的分區切開，
每一塊一個圖層，名字是「平面牆名.區代號」（區代號不收句點，正好當分隔）。斜牆不切分區（它的材質是
整面一種）。鏡像法、晚期分格與有限元素網格本來就逐圖層，同一面牆的幾塊共用一個平面。

**接縫不留 T 字。** 一塊的邊上若有別塊的頂點（相鄰兩面在交線上的切點、同一面上相鄰兩區的角），補進
這一塊的頂點列，網格才封閉；補過點或切過的塊從形心扇形切三角形（凸多邊形，三角形一定不退化）。沒有分區
也沒被補點的面照 :meth:`PlanWalls.room_shell` 原本的切法，逐位不變。

**這一支只做純幾何**：不讀設定、不碰物理；分區只看代號與兩軸範圍。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from aosr.geometry.plan_walls import CEILING, CORNERS, FLOOR, PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.room_shell import LayerTriangle, Placement, RoomShell, Vec3

ZONE_SEPARATOR = "."


class ZoneBox(Protocol):
    """只看位置的分區：代號與兩軸公尺座標（外框那一面的座標）。"""

    @property
    def id(self) -> str: ...
    @property
    def u_m(self) -> tuple[float, float]: ...
    @property
    def v_m(self) -> tuple[float, float]: ...


@dataclass(frozen=True)
class ZoneCell:
    """只看位置的一區（有限元素分片那一路從鑰匙讀回來的分界用它）。"""

    id: str
    u_m: tuple[float, float]
    v_m: tuple[float, float]


def zone_layer(wall: str, zone: str) -> str:
    """子圖層名：平面牆名接句點接區代號。"""
    if ZONE_SEPARATOR in zone:
        raise ValueError(f"區代號不收句點：{zone!r}")
    return f"{wall}{ZONE_SEPARATOR}{zone}"


def plan_wall_of(layer: str) -> str:
    """子圖層名回到平面牆名（沒有分區的圖層原樣）。"""
    return layer.split(ZONE_SEPARATOR, 1)[0]


def zone_of(layer: str) -> str | None:
    """子圖層名裡的區代號；沒有分區的圖層回 None。"""
    parts = layer.split(ZONE_SEPARATOR, 1)
    return parts[1] if len(parts) == 2 else None


@dataclass(frozen=True)
class _Face:
    layer: str
    points: tuple[Vec3, ...]  # 從房內看逆時針（右手定則法線朝房內）
    plain: tuple[LayerTriangle, ...] | None  # 沒切也沒補點時沿用原本的三角形


def zoned_room_shell(plan: PlanWalls, height_m: float, limits: PlanLimits, frame: PlanFrame,
                     zones: Mapping[str, Sequence[ZoneBox]], *, speakers: Sequence[Placement] = (),
                     seats: Sequence[Placement] = (), snap_m: float = 0.0) -> RoomShell:
    """照分區切開的房間殼；``zones`` 的鍵是外框牆名（``x0``…``ceiling``），只放有矩形分區的那幾面。

    區界離牆端（地板天花是離平面頂點）不到 ``snap_m`` 與平面長度容差兩者較大的那個，就貼過去；比它窄的細條不留。
    房間殼與有限元素都傳網格的焊接距離：比焊接距離還窄的細條，網格會焊成重疊的面（#1455）。"""
    tol_m = max(limits.tolerance_m, snap_m)
    base = plan.room_shell(height_m, limits, frame=frame, speakers=speakers, seats=seats)
    if not zones:
        return base
    edges = plan.edges(limits)
    by_layer: dict[str, list[LayerTriangle]] = {}
    for triangle in base.shell:
        by_layer.setdefault(triangle.layer, []).append(triangle)
    corners = [frame.to_room(edge.start) for edge in edges]
    faces: list[_Face] = []
    for index, edge in enumerate(edges):
        start, end = corners[index], corners[(index + 1) % len(edges)]
        quad = ((start[0], start[1], 0.0), (start[0], start[1], height_m), (end[0], end[1], height_m),
                (end[0], end[1], 0.0))
        box = frame.box_wall(edge.wall)
        if box in zones and edge.wall not in CORNERS:  # 斜牆不切分區
            faces.extend(_wall_cells(edge.wall, box, quad, zones[box], height_m, tol_m))
        else:
            faces.append(_Face(edge.wall, quad, tuple(by_layer[edge.wall])))
    floor = tuple((x, y, 0.0) for x, y in corners)
    ceiling = tuple((x, y, height_m) for x, y in reversed(corners))
    for name, polygon in ((FLOOR, floor), (CEILING, ceiling)):
        if name in zones:
            faces.extend(_flat_cells(name, polygon, zones[name], tol_m))
        else:
            faces.append(_Face(name, polygon, tuple(by_layer[name])))
    triangles = _conforming(faces, _scale(base.shell))
    return RoomShell(base.units, triangles, base.solids, base.speakers, base.seats)


def _snap(value: float, targets: Sequence[float], tol_m: float) -> float:
    """離某個端點不到 ``tol_m`` 就當成最近的那個端點：平面的牆端是算出來的（差一個進位），人寫的區界常常正好對著切角。"""
    return min((target for target in targets if abs(value - target) <= tol_m), key=lambda target: abs(value - target),
               default=value)


def _wall_cells(wall: str, box: str, quad: tuple[Vec3, ...], cells: Sequence[ZoneBox], height_m: float,
                tol_m: float) -> list[_Face]:
    """一面直立牆照外框那一面的分區切：u 是外框牆沿牆那一軸（x0／xL 是 y，y0／yL 是 x），v 是高。

    區界離牆端不到一個長度容差就貼到牆端；裁完窄於容差的區不留（不然會留下寬 1e-16 m 的假圖層）。"""
    axis = 1 if box in ("x0", "xL") else 0
    start, end = quad[0], quad[3]
    span = end[axis] - start[axis]
    if span == 0.0:
        raise ValueError(f"{wall} 這面牆垂直於外框 {box} 的 u 軸，分區切不出來")
    low_u, high_u = sorted((start[axis], end[axis]))
    faces = []
    for cell in cells:
        ends = (low_u, high_u)
        u0, u1 = max(_snap(cell.u_m[0], ends, tol_m), low_u), min(_snap(cell.u_m[1], ends, tol_m), high_u)
        z0, z1 = max(cell.v_m[0], 0.0), min(cell.v_m[1], height_m)
        if u1 - u0 <= tol_m or z1 - z0 <= tol_m:
            continue
        a, b = sorted(((u0 - start[axis]) / span, (u1 - start[axis]) / span))
        p, q = _along(start, end, axis, a, u0 if span > 0 else u1), _along(start, end, axis, b, u1 if span > 0 else u0)
        faces.append(_Face(zone_layer(wall, cell.id), ((p[0], p[1], z0), (p[0], p[1], z1), (q[0], q[1], z1),
                                                       (q[0], q[1], z0)), None))
    return faces


def _along(start: Vec3, end: Vec3, axis: int, t: float, u: float) -> tuple[float, float]:
    """牆線上 u 座標是 ``u`` 的那一點；兩端照原值（接縫要對得上），沿軸那一格直接用 u。"""
    if t == 0.0:
        return start[0], start[1]
    if t == 1.0:
        return end[0], end[1]
    other = 1 - axis
    value = start[other] + t * (end[other] - start[other])
    return (u, value) if axis == 0 else (value, u)


def _flat_cells(name: str, polygon: tuple[Vec3, ...], cells: Sequence[ZoneBox], tol_m: float) -> list[_Face]:
    """地板或天花照分區（x、y 兩軸的矩形）裁出凸多邊形。

    區界離多邊形某個頂點的那一軸座標不到一個長度容差就貼過去（同 :func:`_wall_cells`）；裁完在任一軸窄於容差的不留。"""
    faces = []
    for cell in cells:
        clipped = list(polygon)
        for axis, bound, keep_above in ((0, cell.u_m[0], True), (0, cell.u_m[1], False),
                                        (1, cell.v_m[0], True), (1, cell.v_m[1], False)):
            clipped = _clip(clipped, axis, _snap(bound, [point[axis] for point in polygon], tol_m), keep_above)
            if len(clipped) < 3:
                break
        if len(clipped) >= 3 and all(max(p[k] for p in clipped) - min(p[k] for p in clipped) > tol_m for k in (0, 1)):
            faces.append(_Face(zone_layer(name, cell.id), tuple(clipped), None))
    return faces


def _clip(points: list[Vec3], axis: int, bound: float, keep_above: bool) -> list[Vec3]:
    """凸多邊形對一條軸向直線裁（Sutherland–Hodgman），交點的那一軸直接寫成界線值。"""
    def inside(point: Vec3) -> bool:
        return point[axis] >= bound if keep_above else point[axis] <= bound

    result: list[Vec3] = []
    for index, here in enumerate(points):
        before = points[index - 1]
        if inside(here) != inside(before):
            t = (bound - before[axis]) / (here[axis] - before[axis])
            cut = [before[k] + t * (here[k] - before[k]) for k in range(3)]
            cut[axis] = bound
            result.append((cut[0], cut[1], cut[2]))
        if inside(here):
            result.append(here)
    return [point for index, point in enumerate(result) if point != result[index - 1]]


def _scale(triangles: Sequence[LayerTriangle]) -> float:
    return max(abs(value) for t in triangles for point in (t.a, t.b, t.c) for value in point) or 1.0


def _conforming(faces: Sequence[_Face], scale: float) -> tuple[LayerTriangle, ...]:
    """補上落在別塊邊上的頂點，再切三角形；沒切也沒補點的面沿用原本的三角形。"""
    tol = 1e-9 * scale
    vertices = sorted({point for face in faces for point in face.points})
    triangles: list[LayerTriangle] = []
    for face in faces:
        ring: list[Vec3] = []
        inserted = False
        for index, here in enumerate(face.points):
            after = face.points[(index + 1) % len(face.points)]
            ring.append(here)
            extra = _on_segment(here, after, vertices, tol)
            inserted = inserted or bool(extra)
            ring.extend(extra)
        if face.plain is not None and not inserted:
            triangles.extend(face.plain)
            continue
        triangles.extend(_fan(face.layer, ring))
    return tuple(triangles)


def _on_segment(a: Vec3, b: Vec3, vertices: Sequence[Vec3], tol: float) -> list[Vec3]:
    """嚴格落在 a→b 線段內（不含兩端）的頂點，照離 a 的遠近排。"""
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    length2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
    found: list[tuple[float, Vec3]] = []
    for point in vertices:
        w = (point[0] - a[0], point[1] - a[1], point[2] - a[2])
        t = (w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / length2
        if t <= 0.0 or t >= 1.0:
            continue
        gap = math.dist(point, (a[0] + t * d[0], a[1] + t * d[1], a[2] + t * d[2]))
        if gap <= tol and math.dist(point, a) > tol and math.dist(point, b) > tol:
            found.append((t, point))
    return [point for _t, point in sorted(found)]


def _fan(layer: str, ring: Sequence[Vec3]) -> list[LayerTriangle]:
    """凸多邊形從形心扇形切；三點的直接一個三角形。頂點順序照多邊形，法線方向不變。"""
    if len(ring) == 3:
        return [LayerTriangle(layer, ring[0], ring[1], ring[2])]
    center = tuple(sum(point[k] for point in ring) / len(ring) for k in range(3))
    middle: Vec3 = (center[0], center[1], center[2])
    return [LayerTriangle(layer, middle, ring[index], ring[(index + 1) % len(ring)]) for index in range(len(ring))]
