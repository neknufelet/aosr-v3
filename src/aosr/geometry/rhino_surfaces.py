"""Rhino 平面曲面與多重曲面（Brep）讀成平面多邊形，再拆成三角形（老闆 12-05：我們給的範本 .3dm 自己讀不了）。

**讀什麼。** 牆、地、天花、天雲、側板這類東西在 Rhino 直接畫，存成的是曲面（NurbsSurface、PlaneSurface）、
多重曲面（Brep）或擠出物件（Extrusion），不是網格。聲學模型每一面都是平的、邊都是直的，所以每一個面讀成一個
平面多邊形就夠了：面要是平的、外圈每一條邊要是直線、面上不准有洞（有洞的面請拆成幾塊）。做不到的回一句白話
原因，跟讀不了的網格一樣收進「讀不了」清單一次列出，不會靜靜跳過。

**T 字接縫。** 直接畫的面常常一長邊對好幾塊短邊（後牆切出一塊吸音區，地板那一條邊對著三塊牆），網格檢查要
每一條邊剛好接兩個面，所以拆好三角形後把別的面落在邊上的頂點插進來、那一塊沿這一點拆成兩塊（:func:`split_at_points`）。

**朝向。** 直接畫的面正反沒人管：外殼與造型照「相鄰兩面走同一條邊方向要相反」整塊翻成一致，外殼再照體積翻成
朝房內、造型朝外（:func:`orient_pieces`）。網格物件（SketchUp 轉出來的）照它自己的方向，不翻。
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import rhino3dm
from numpy.typing import NDArray

from aosr.geometry.room_shell import LayerTriangle, Vec3, signed_volume, welded_vertex_ids

Polygon = tuple[Vec3, ...]


def _point(location: rhino3dm.Point3d) -> Vec3:
    return (float(location.X), float(location.Y), float(location.Z))


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def newell_normal(points: Sequence[Vec3]) -> Vec3:
    """多邊形的面積法線（Newell 法）：方向照頂點繞的方向，長度是兩倍面積；凹多邊形也對。"""
    nx = ny = nz = 0.0
    for index, (x0, y0, z0) in enumerate(points):
        x1, y1, z1 = points[(index + 1) % len(points)]
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
    return (nx, ny, nz)


def as_brep(geometry: object) -> rhino3dm.Brep | None:
    """曲面、擠出物件換成多重曲面；換不了（不是這幾種）回 None。"""
    if isinstance(geometry, rhino3dm.Brep):
        return geometry
    if isinstance(geometry, rhino3dm.Extrusion):
        return geometry.ToBrep(True)
    if isinstance(geometry, rhino3dm.Surface):
        return rhino3dm.Brep.CreateFromSurface(geometry)
    return None


def _face_polygon(brep: rhino3dm.Brep, index: int, tolerance_m: float) -> Polygon | str:
    face = brep.Faces[index]
    if len(face.Loops) != 1:
        return "面上有洞，這一版讀不了有洞的面，請在 Rhino 把這個面拆成幾塊沒有洞的面"
    if not face.IsPlanar(tolerance_m):
        return "有彎曲的面，這一版只讀平面，請在 Rhino 用 Mesh 指令轉成網格再存"
    loop = face.OuterLoop
    points: list[Vec3] = []
    for trim_index in range(loop.TrimCount):
        trim = loop.Trims[trim_index]
        if trim.EdgeIndex < 0:
            continue  # 縮成一點的邊（球頂那種），平面上不會有
        if not brep.Edges[trim.EdgeIndex].IsLinear(tolerance_m):
            return "面的邊是彎的，這一版只讀直邊的平面，請在 Rhino 用 Mesh 指令轉成網格再存"
        points.append(_point(brep.Vertices[trim.StartVertexIndex].Location))
    if len(points) < 3:
        return "這個面的邊不到三條，請在 Rhino 重畫這個面"
    surface = face.UnderlyingSurface()
    u, v = surface.Domain(0), surface.Domain(1)
    normal = surface.NormalAt((u.T0 + u.T1) / 2, (v.T0 + v.T1) / 2)
    facing = (float(normal.X), float(normal.Y), float(normal.Z))
    if face.OrientationIsReversed:
        facing = (-facing[0], -facing[1], -facing[2])
    # 頂點照面朝的方向繞（右手定則），三角形的法線才跟面一致。
    return tuple(points) if _dot(newell_normal(points), facing) >= 0.0 else tuple(reversed(points))


def planar_polygons(geometry: object, tolerance_m: float) -> tuple[Polygon, ...] | str:
    """一個物件的每一個面讀成一個平面多邊形；讀不了就回一句白話原因。"""
    brep = as_brep(geometry)
    if brep is None:
        return f"{type(geometry).__name__}，這一版只讀網格、平面曲面與多重曲面，請在 Rhino 用 Mesh 指令轉成網格再存"
    polygons = []
    for index in range(len(brep.Faces)):
        polygon = _face_polygon(brep, index, tolerance_m)
        if isinstance(polygon, str):
            return polygon
        polygons.append(polygon)
    if not polygons:
        return "這個物件沒有面，請在 Rhino 補上面"
    return tuple(polygons)


def _on_edge(point: Vec3, start: Vec3, end: Vec3, tolerance_m: float) -> bool:
    """這一點落在 start–end 這條邊的中間（離兩端都超過容差、離邊不到容差）嗎。"""
    edge, offset = _sub(end, start), _sub(point, start)
    length2 = _dot(edge, edge)
    if length2 <= tolerance_m * tolerance_m:
        return False
    along = _dot(offset, edge) / length2 * math.sqrt(length2)
    if along <= tolerance_m or along >= math.sqrt(length2) - tolerance_m:
        return False
    away = _cross(offset, edge)
    return _dot(away, away) <= tolerance_m * tolerance_m * length2


def without_collinear(polygon: Polygon, tolerance_m: float) -> Polygon:
    """拿掉落在前後兩點連線上的頂點（拆三角形前；拆完再由 :func:`split_at_points` 插回邊上）。"""
    points = list(polygon)
    changed = True
    while changed and len(points) > 3:
        changed = False
        for index, point in enumerate(points):
            if _on_edge(point, points[index - 1], points[(index + 1) % len(points)], tolerance_m):
                points.pop(index)
                changed = True
                break
    return tuple(points)


def split_at_points(triangles: Sequence[LayerTriangle], points: Sequence[Vec3],
                    tolerance_m: float) -> tuple[LayerTriangle, ...]:
    """別的面（或自己拿掉的共線頂點）落在三角形邊中間的頂點，把那一個三角形沿這一點拆成兩個，T 字接縫才接得上；
    對角那一點不在這條邊上，拆出來的兩塊都不會是零面積。每一條邊一次跟全部的點比（陣列），網格大也不會慢到分鐘。"""
    cloud = np.unique(np.asarray(points, dtype=np.float64).reshape(-1, 3), axis=0)
    cloud = cloud[np.all(np.isfinite(cloud), axis=1)]
    done: list[LayerTriangle] = []
    queue = list(triangles)
    while queue:
        triangle = queue.pop()
        corners = (triangle.a, triangle.b, triangle.c)
        low = np.min(corners, axis=0) - tolerance_m
        high = np.max(corners, axis=0) + tolerance_m
        near = cloud[np.all((cloud >= low) & (cloud <= high), axis=1)]
        for index in range(3):
            start, end, opposite = corners[index], corners[(index + 1) % 3], corners[(index + 2) % 3]
            hit = _first_on_edge(near, start, end, tolerance_m)
            if hit is not None:
                queue.append(LayerTriangle(triangle.layer, start, hit, opposite))
                queue.append(LayerTriangle(triangle.layer, hit, end, opposite))
                break
        else:
            done.append(triangle)
    return tuple(done)


def _first_on_edge(points: NDArray[np.float64], start: Vec3, end: Vec3, tolerance_m: float) -> Vec3 | None:
    """這一群點裡落在 start–end 邊中間的第一個（判法同 :func:`_on_edge`）；沒有就是 None。"""
    if not len(points):
        return None
    edge = np.subtract(end, start)
    length2 = float(edge @ edge)
    if length2 <= tolerance_m * tolerance_m:
        return None
    offset = points - np.asarray(start)
    along = offset @ edge / math.sqrt(length2)
    away = np.cross(offset, edge)
    hits = np.nonzero((along > tolerance_m) & (along < math.sqrt(length2) - tolerance_m)
                      & (np.einsum("ij,ij->i", away, away) <= tolerance_m * tolerance_m * length2))[0]
    if not len(hits):
        return None
    x, y, z = (float(value) for value in points[hits[0]])
    return (x, y, z)


def triangulate(polygon: Polygon, layer: str) -> tuple[LayerTriangle, ...]:
    """平面多邊形（凸凹都可、邊上可以有共線的點）拆成三角形，法線跟多邊形繞的方向一致（剪耳法）。"""
    normal = newell_normal(polygon)
    drop = max(range(3), key=lambda axis: abs(normal[axis]))
    keep = [axis for axis in range(3) if axis != drop]
    flip = normal[drop] < 0.0
    flat = [(p[keep[0]], p[keep[1]]) for p in polygon]

    def turn(a: int, b: int, c: int) -> float:
        (ax, ay), (bx, by), (cx, cy) = flat[a], flat[b], flat[c]
        value = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        return -value if flip else value

    def inside(point: int, a: int, b: int, c: int) -> bool:
        return turn(a, b, point) >= 0.0 and turn(b, c, point) >= 0.0 and turn(c, a, point) >= 0.0

    left = list(range(len(polygon)))
    triangles = []
    scale = max(abs(value) for xy in flat for value in xy) or 1.0
    eps = 1e-12 * scale * scale
    while len(left) > 3:
        for position, middle in enumerate(left):
            before, after = left[position - 1], left[(position + 1) % len(left)]
            if turn(before, middle, after) <= eps:
                continue  # 凹進去或共線的角不是耳朵
            others = [p for p in left if p not in (before, middle, after) and flat[p] not in (flat[before], flat[middle], flat[after])]
            if any(inside(p, before, middle, after) for p in others):
                continue
            triangles.append((before, middle, after))
            left.pop(position)
            break
        else:
            break  # 剪不下去（自交的多邊形）：剩下的照扇形拆，交給匯入檢查擋
    for index in range(1, len(left) - 1):
        triangles.append((left[0], left[index], left[index + 1]))
    return tuple(LayerTriangle(layer, polygon[a], polygon[b], polygon[c]) for a, b, c in triangles)


def orient_pieces(units: Sequence[tuple[LayerTriangle, ...]], fixed: Sequence[bool], inward: bool,
                  weld_m: float) -> list[tuple[LayerTriangle, ...]]:
    """每一組三角形（一個直接畫的面，或一整個網格物件）整組翻正：相鄰兩組走同一條邊的方向要相反；
    沒有網格物件可以當基準時，整塊再照體積翻成外殼朝內（``inward``）或造型朝外。``fixed`` 標的那幾組（網格）不翻。"""
    every = [triangle for unit in units for triangle in unit]
    # 有壞座標（非有限值）就不翻：焊點分群算不了，照原樣交給匯入檢查列「無效的頂點座標」（Fable 審第 3 條）。
    if not every or not np.all(np.isfinite([(t.a, t.b, t.c) for t in every])):
        return list(units)
    ids = welded_vertex_ids(every, weld_m)
    owner = [index for index, unit in enumerate(units) for _ in unit]
    directed: dict[tuple[int, int], list[int]] = {}
    for row, triangle_ids in enumerate(ids):
        a, b, c = (int(value) for value in triangle_ids)
        for edge in ((a, b), (b, c), (c, a)):
            directed.setdefault(edge, []).append(owner[row])
    neighbours: dict[int, list[tuple[int, bool]]] = {index: [] for index in range(len(units))}
    for (a, b), owners in directed.items():
        for first in owners:
            for second in directed.get((b, a), []):
                if first != second:
                    neighbours[first].append((second, False))  # 反向走：方向一致
            for second in owners:
                if first != second:
                    neighbours[first].append((second, True))  # 同向走：其中一組要翻
    flipped: dict[int, bool] = {}
    for start in sorted(range(len(units)), key=lambda index: not fixed[index]):
        if start in flipped:
            continue
        flipped[start] = False
        group, queue, anchored = [start], [start], fixed[start]
        while queue:
            current = queue.pop()
            for other, differ in neighbours[current]:
                if other not in flipped:
                    # 網格照它自己的方向，一律不翻（Fable 審第 1 條）；跟它不一致的交給匯入檢查擋。
                    flipped[other] = False if fixed[other] else flipped[current] != differ
                    anchored = anchored or fixed[other]
                    group.append(other)
                    queue.append(other)
        if not anchored:
            volume = signed_volume([t if not flipped[i] else LayerTriangle(t.layer, t.a, t.c, t.b)
                                    for i in group for t in units[i]])
            if (volume < 0.0) != inward:
                for index in group:
                    flipped[index] = not flipped[index]
    return [tuple(LayerTriangle(t.layer, t.a, t.c, t.b) for t in unit) if flipped[index] else unit
            for index, unit in enumerate(units)]
