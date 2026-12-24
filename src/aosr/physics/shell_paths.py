"""自訂房間（房間殼）的逐面鏡像法：路徑表每間房算一次，每個候選只換材料重算。

**路徑表（只看幾何）。** 從聲源開始對每一個平面鏡射，鏡像源還在那個平面朝空氣一側才往下鏡射
（背面的鏡像不可能有反射）；每一個鏡像源從接收點往回追：反射點要落在那個平面的某個三角形裡，
每一段線段都不能被造型（天雲、側板）或外殼擋住，最後一段要回得到聲源。過得了的才進路徑表，
擋住的不算（計畫第 9 條）。表裡每條路徑記：階數、總長、每一次反彈的材料圖層與入射角餘弦、
離開聲源的方向（給指向性用）、反射點。

**每個候選（只換材料）。** 反射係數 ``R = (Z·cosθ − ρc)/(Z·cosθ + ρc)`` 跟長方體那一路
（:func:`aosr.physics.amplitude.reflection_coefficient`）同一條公式；入射角是那一次反彈真正的
入射角——長方體裡它就等於舊程式「攤開直線那一軸」的定義。Z 也照那一次反彈的入射角取（#2077，
:mod:`aosr.physics.shell_bounce_impedance`）；這一支只收求好的 :class:`BounceImpedance`，不認材料。
路徑壓力 ``(1/d)·ΠR·exp(−iωd/c)``。

長方體的 :mod:`aosr.physics.room_paths` 完全不碰這一支；這一支也不收長方體。
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from aosr.config.shell_lane import SHELL_MAX_IMAGE_SOURCES
from aosr.geometry.shell_faces import (
    _BARYCENTRIC_SLACK, BoolArray, FloatArray, IntArray, ShellFaces, locate_on_planes, points_inside_shell, segments_blocked,
)


ComplexArray = NDArray[np.complex128]

# 鏡射前數鏡像源時一次算幾格「鏡像源 × 平面」的高度；只管記憶體，不影響答案。
_HEIGHT_CELLS_PER_CHUNK = 4_000_000


@dataclass(frozen=True)
class ShellPathTable:
    """一組聲源、接收點在一間房裡的全部有效路徑（直達排第一，其餘照階數、再照平面序列）。

    ``bounce_layer`` 與 ``bounce_cos`` 是 (路徑數, 最高階數)，從聲源那一側數起；沒有那一次
    反彈的格子 layer 是 -1、cos 是 0。``layers`` 是材料圖層名，序號對 ``bounce_layer``。
    """

    layers: tuple[str, ...]
    max_order: int
    source: tuple[float, float, float]
    receiver: tuple[float, float, float]
    order: IntArray
    dist_m: FloatArray
    bounce_layer: IntArray
    bounce_plane: IntArray
    bounce_cos: FloatArray
    bounce_points: FloatArray
    departure: FloatArray
    blocked_count: int

    @property
    def path_count(self) -> int:
        """有效路徑數（含直達）。"""
        return int(self.order.shape[0])


@dataclass(frozen=True)
class _Level:
    """同一階的全部候選鏡像源：每一個的平面序列（聲源側先）與每一層的鏡像源座標。

    ``parent`` 是 :func:`_mirror` 鏡射出來時每一個鏡像源在上一階的列號（光束窗要接上一階的窗）；自己組的沒有。
    """

    chains: IntArray
    images: FloatArray
    parent: IntArray | None = None


def _mirror(level: _Level, faces: ShellFaces, room: int) -> _Level | None:
    """對每一個平面鏡射一次；同一平面連續兩次、或鏡像源不在平面朝空氣那一側的都不鏡射。

    新的鏡像源超過 ``room`` 個就回 None、什麼都不配置：第一趟一段一段只數（每段只配置「這段鏡像源 × 平面數」
    那麼大，數完就丟），整階沒超過，第二趟才建。整階先建好再數，面多的房一階就是幾百萬個、還沒數到就記憶體
    不夠（Astra 補審 #1311-5；第二輪第 6 條：第一趟不准留著前幾段的結果）。
    """
    last = level.images[:, -1, :]
    step = max(1, _HEIGHT_CELLS_PER_CHUNK // max(1, faces.plane_count))

    def allowed_in(begin: int) -> tuple[FloatArray, BoolArray]:
        heights = last[begin:begin + step] @ faces.plane_normals.T - faces.plane_offsets[None, :]
        # 正高度就能反射，擦牆的鏡像源也交給 _trace 按原本的幾何容差驗證。
        allowed = heights > 0.0
        if level.chains.shape[1]:
            allowed[np.arange(len(heights)), level.chains[begin:begin + step, -1]] = False
        return heights, allowed

    found = 0
    for begin in range(0, len(last), step):
        found += int(np.count_nonzero(allowed_in(begin)[1]))
        if found > room:
            return None
    parent = np.empty(found, dtype=np.int64)
    plane = np.empty(found, dtype=np.int64)
    height = np.empty(found, dtype=np.float64)
    filled = 0
    for begin in range(0, len(last), step):
        heights, allowed = allowed_in(begin)
        chunk_parent, chunk_plane = np.nonzero(allowed)
        stop = filled + len(chunk_parent)
        parent[filled:stop] = chunk_parent + begin
        plane[filled:stop] = chunk_plane
        height[filled:stop] = heights[chunk_parent, chunk_plane]
        filled = stop
    mirrored = last[parent] - 2.0 * height[:, None] * faces.plane_normals[plane]
    chains = np.concatenate((level.chains[parent], plane[:, None]), axis=1)
    images = np.concatenate((level.images[parent], mirrored[:, None, :]), axis=1)
    return _Level(np.asarray(chains, dtype=np.int64), np.asarray(images, dtype=np.float64), parent)


@dataclass(frozen=True)
class _Traced:
    valid: BoolArray
    triangles: IntArray
    cos: FloatArray
    points: FloatArray
    blocked: BoolArray


def _trace(level: _Level, receiver: FloatArray, source: FloatArray, faces: ShellFaces, tol_m: float) -> _Traced:
    """從接收點往回追每一個鏡像源：反射點在面裡、每段不被擋，才是一條有效路徑。"""
    count, order = level.chains.shape
    point = np.repeat(receiver[None, :], count, axis=0)
    valid = np.ones(count, dtype=np.bool_)
    blocked = np.zeros(count, dtype=np.bool_)
    triangles = np.full((count, order), -1, dtype=np.int64)
    cos = np.zeros((count, order), dtype=np.float64)
    points = np.zeros((count, order, 3), dtype=np.float64)
    previous = np.full(count, -1, dtype=np.int64)
    for bounce in range(order - 1, -1, -1):
        plane = level.chains[:, bounce]
        image = level.images[:, bounce + 1, :]
        normal = faces.plane_normals[plane]
        toward = image - point
        along = np.einsum("ij,ij->i", normal, toward)
        safe = np.where(np.abs(along) > 0.0, along, 1.0)
        t = (faces.plane_offsets[plane] - np.einsum("ij,ij->i", normal, point)) / safe
        # 反射點剛好落在上一個反射點（兩面牆的交線上，t≈0）也算：那是撞在牆角、同一點連撞兩面，
        # 長方體那一路一樣收（票 #305）。容差換成長度，跟「落在面裡」同一把。
        reach = t * np.linalg.norm(toward, axis=1)
        valid &= (np.abs(along) > 0.0) & (reach > -tol_m) & (t < 1.0)
        hit = point + t[:, None] * toward
        live = np.flatnonzero(valid)
        found = locate_on_planes(hit[live], plane[live], faces, tol_m)
        triangles[live, bounce] = found
        valid[live[found < 0]] = False
        live = np.flatnonzero(valid)
        stopped = segments_blocked(point[live], hit[live], faces.occluders, tol_m, previous[live], plane[live])
        blocked[live[stopped]] = True
        valid[live[stopped]] = False
        cos[:, bounce] = np.abs(along) / np.linalg.norm(toward, axis=1)
        points[:, bounce, :] = hit
        point = np.where(valid[:, None], hit, point)
        previous = plane
    live = np.flatnonzero(valid)
    stopped = segments_blocked(point[live], np.repeat(source[None, :], len(live), axis=0), faces.occluders, tol_m,
                               previous[live], None)
    blocked[live[stopped]] = True
    valid[live[stopped]] = False
    return _Traced(valid, triangles, cos, points, blocked)


def _distinct(level: _Level, traced: _Traced, tol_m: float) -> IntArray:
    """有效路徑照平面序列排好；同一階裡最後鏡像源重合的只留序列最小的那一條。

    兩條序列不同、鏡像源卻同一點又都有效，就是同一條光線在牆角同一點連撞幾面、只差先記哪一面
    （長方體那一路把它算成一條，票 #305）；凸房間殼裡兩條真的不同的光線不會有同一個鏡像源。
    """
    keep = np.flatnonzero(traced.valid)
    keep = keep[np.lexsort(level.chains[keep].T[::-1])]
    if len(keep) < 2:
        return keep
    images = level.images[keep, -1, :]
    pairs = cKDTree(images).query_pairs(tol_m, output_type="ndarray")
    graph = csr_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(keep), len(keep)))
    count, labels = connected_components(graph, directed=False)
    # 容差內相連的整群只留 keep 裡位置最小的列，維持平面序列的代表與輸出順序。
    first = np.full(count, len(keep), dtype=np.int64)
    np.minimum.at(first, labels, np.arange(len(keep)))
    return np.asarray(keep[np.sort(first)], dtype=np.int64)


def _check_point(name: str, point: tuple[float, float, float], faces: ShellFaces, tol_m: float) -> FloatArray:
    values = np.asarray(point, dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"{name}座標必須是三個有限數")
    if not bool(points_inside_shell(values[None, :], faces, tol_m)[0]):
        raise ValueError(f"{name}不在房間裡面（貼在牆上或在牆外）")
    return values


def shell_path_table(
    faces: ShellFaces,
    source: tuple[float, float, float],
    receiver: tuple[float, float, float],
    *,
    max_order: int,
    tol_m: float,
    max_images: int = SHELL_MAX_IMAGE_SOURCES,
) -> ShellPathTable:
    """算一組聲源、接收點的路徑表（直達＋ ``max_order`` 階以內）；直達被擋就說人話停下來。"""
    if max_order < 1:
        raise ValueError(f"反射階數至少要 1，收到 {max_order}")
    src = _check_point("聲源", source, faces, tol_m)
    rcv = _check_point("接收點", receiver, faces, tol_m)
    if bool(segments_blocked(src[None, :], rcv[None, :], faces.occluders, tol_m)[0]):
        raise ValueError("喇叭到聽位的直線被擋住了（房內造型或凹進去的牆），請挪喇叭或聽位")
    level = _Level(np.zeros((1, 0), dtype=np.int64), src[None, None, :].copy())
    rows: list[tuple[int, IntArray, IntArray, FloatArray, FloatArray, FloatArray]] = []
    blocked_count = 0
    total = 0
    for order in range(1, max_order + 1):
        mirrored = _mirror(level, faces, max_images - total)
        if mirrored is None:
            raise ValueError(f"鏡像源超過 {max_images} 個（{faces.plane_count} 個面、{max_order} 階）："
                             "面多或階數高：自訂上傳的模型可在 Rhino 合併小面；切角房請把方案的反射階數調低")
        level = mirrored
        total += len(level.chains)
        traced = _trace(level, rcv, src, faces, tol_m)
        blocked_count += int(traced.blocked.sum())
        keep = _distinct(level, traced, tol_m)
        rows.append((order, level.chains[keep], traced.triangles[keep], traced.cos[keep], traced.points[keep],
                     level.images[keep, -1, :]))
    return _assemble(faces, src, rcv, max_order, rows, blocked_count)


def _assemble(faces: ShellFaces, src: FloatArray, rcv: FloatArray, max_order: int,
              rows: list[tuple[int, IntArray, IntArray, FloatArray, FloatArray, FloatArray]],
              blocked_count: int) -> ShellPathTable:
    """直達加各階有效路徑，補齊成 (路徑數, 最高階數) 的表。"""
    total = 1 + sum(len(chains) for _order, chains, *_rest in rows)
    order = np.zeros(total, dtype=np.int64)
    dist = np.zeros(total, dtype=np.float64)
    layer = np.full((total, max_order), -1, dtype=np.int64)
    plane = np.full((total, max_order), -1, dtype=np.int64)
    cos = np.zeros((total, max_order), dtype=np.float64)
    points = np.zeros((total, max_order, 3), dtype=np.float64)
    departure = np.zeros((total, 3), dtype=np.float64)
    dist[0] = float(np.linalg.norm(rcv - src))
    departure[0] = (rcv - src) / dist[0]
    start = 1
    for k, chains, triangles, cosines, hits, images in rows:
        stop = start + len(chains)
        order[start:stop] = k
        plane[start:stop, :k] = chains
        layer[start:stop, :k] = faces.layer_of[triangles]
        cos[start:stop, :k] = cosines
        points[start:stop, :k] = hits
        # 總長取最後一個鏡像源到接收點的直線距離（同長方體那一路），等於各段相加。
        dist[start:stop] = np.linalg.norm(rcv[None, :] - images, axis=1)
        first = hits[:, 0, :] - src[None, :]
        departure[start:stop] = first / np.linalg.norm(first, axis=1)[:, None]
        start = stop
    return ShellPathTable(faces.layers, max_order, _vec(src), _vec(rcv), order, dist, layer, plane, cos,
                          points, departure, blocked_count)


def kept_paths(table: ShellPathTable, keep: BoolArray) -> ShellPathTable:
    """只留 ``keep`` 為真的那幾列（例如被家具擋住的刪掉，#1403 第四刀 b）；直達一定要留，刪掉的算進 ``blocked_count``。"""
    if keep.shape != (table.path_count,) or not bool(keep[0]):
        raise ValueError("留哪幾列要一列一個，而且直達那一列一定要留")
    if bool(keep.all()):
        return table
    return ShellPathTable(table.layers, table.max_order, table.source, table.receiver, table.order[keep],
                          table.dist_m[keep], table.bounce_layer[keep], table.bounce_plane[keep], table.bounce_cos[keep],
                          table.bounce_points[keep], table.departure[keep],
                          table.blocked_count + int((~keep).sum()))


def _vec(values: FloatArray) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


@dataclass(frozen=True)
class BounceImpedance:
    """每一次反彈用哪一列阻抗：``values`` 是（列數, 頻點數），``row`` 跟路徑表的反彈格同形、沒有那一次反彈是 -1。

    Z 隨入射角變的材料一個角一列；這一型讓呼叫端非先決定「每一次反彈用哪一個 Z」不可，不能把垂直入射的表直接丟進來。"""

    values: ComplexArray
    row: IntArray

    @classmethod
    def by_layer(cls, table: ShellPathTable, impedance: ComplexArray) -> BounceImpedance:
        """每個圖層一列、哪個角度都用它：只給阻抗不隨角度變的材料（``impedance`` 是圖層數 × 頻點數）。"""
        if impedance.ndim != 2 or impedance.shape[0] != len(table.layers):
            raise ValueError("阻抗表的列數要等於材料圖層數")
        return cls(impedance, table.bounce_layer)


def reflection_products(table: ShellPathTable, impedance: BounceImpedance, rho_c: float) -> ComplexArray:
    """每條路徑每個頻點的反射乘積 ΠR；每一次反彈用自己那一列阻抗。"""
    values, row = impedance.values, impedance.row
    if row.shape != table.bounce_layer.shape or bool(((row >= 0) != (table.bounce_layer >= 0)).any()):
        raise ValueError("逐反彈的阻抗跟這張路徑表的反彈格對不上")
    product = np.ones((table.path_count, values.shape[1]), dtype=np.complex128)
    for bounce in range(table.max_order):
        hit = table.bounce_layer[:, bounce] >= 0
        z_cos = values[row[hit, bounce]] * table.bounce_cos[hit, bounce][:, None]
        product[hit] *= (z_cos - rho_c) / (z_cos + rho_c)
    return product


def path_pressures(table: ShellPathTable, impedance: BounceImpedance, rho_c: float, sound_speed_m_s: float,
                   frequencies_hz: FloatArray) -> ComplexArray:
    """每條路徑每個頻點的壓力 ``(1/d)·ΠR·exp(−i·2πf·d/c)``（同長方體那一路的寫法）。"""
    product = reflection_products(table, impedance, rho_c)
    tau = table.dist_m / sound_speed_m_s
    phase = np.exp(-1j * (2.0 * np.pi * frequencies_hz)[None, :] * tau[:, None])
    return np.asarray(product * phase / table.dist_m[:, None], dtype=np.complex128)


def save_path_table(table: ShellPathTable, path: Path) -> None:
    """路徑表存成 numpy 壓縮檔；只存幾何，材料不在裡面。"""
    with path.open("wb") as handle:
        np.savez_compressed(
            handle, layers=np.array(table.layers), max_order=table.max_order,
            source=np.array(table.source), receiver=np.array(table.receiver), order=table.order,
            dist_m=table.dist_m, bounce_layer=table.bounce_layer, bounce_plane=table.bounce_plane,
            bounce_cos=table.bounce_cos, bounce_points=table.bounce_points, departure=table.departure,
            blocked_count=table.blocked_count,
        )


def load_path_table(path: Path) -> ShellPathTable:
    """讀回 :func:`save_path_table` 存的路徑表。"""
    with path.open("rb") as handle, np.load(handle, allow_pickle=False) as data:
        source, receiver = data["source"], data["receiver"]
        return ShellPathTable(
            tuple(str(name) for name in data["layers"]), int(data["max_order"]), _vec(source), _vec(receiver),
            data["order"], data["dist_m"], data["bounce_layer"], data["bounce_plane"], data["bounce_cos"],
            data["bounce_points"], data["departure"], int(data["blocked_count"]),
        )


# 光束窗一批最多幾格頂點（列數 × 那一批最多頂點數）；只管記憶體，不影響答案。
_CELLS_PER_CHUNK = 16_384
# 平面凸包的角比這個尖（1 + 兩邊外法線內積）就不照角平分線往外推，改用整個外接矩形；只會讓窗更大、剪得更少。
_SHARP_CORNER = 0.1


def _ranges(start: IntArray, count: IntArray) -> IntArray:
    """每一段 ``[start, start + count)`` 依序接成一串索引。"""
    return np.repeat(start - (np.cumsum(count) - count), count) + np.arange(int(count.sum()))


@dataclass(frozen=True)
class _Windows:
    """每一個鏡像源的光束窗：它最後撞的那個平面上，有效路徑的反射點只可能落在這個凸多邊形裡。

    頂點逐窗接在 ``flat``（總頂點數, 3）裡，第 ``i`` 個窗是 ``flat[start[i]:start[i] + count[i]]``，照那個平面的法線
    （朝空氣）逆時針排。不補齊到最多頂點數：多面房殼的地板、天花有上百個頂點，每個窗都補齊，配置量跟著翻好幾十倍
    （第 1 輪審查第 1 項）。``count`` 是 0 就是空窗：那一支（不管再撞幾次）一條有效路徑都沒有。
    """

    flat: FloatArray
    start: IntArray
    count: IntArray

    @classmethod
    def packed(cls, points: FloatArray, count: IntArray) -> _Windows:
        """(個數, 寬, 3) 補齊的陣列收成接在一起的（多出來的格子丟掉）。"""
        live = np.arange(points.shape[1])[None, :] < count[:, None]
        return cls(np.asarray(points[live], dtype=np.float64).reshape(-1, 3), np.cumsum(count) - count, count)

    def polygon(self, row: int) -> FloatArray:
        begin = int(self.start[row])
        return self.flat[begin:begin + int(self.count[row])]

    def take(self, rows: IntArray | BoolArray) -> _Windows:
        start, count = self.start[rows], self.count[rows]
        return _Windows(self.flat[_ranges(start, count)], np.cumsum(count) - count, count)

    def padded(self, rows: IntArray) -> tuple[FloatArray, IntArray]:
        """選出來的那幾個窗補齊到它們之中最多的頂點數，(個數, 寬, 3)；多出來的格子是 0、不看。"""
        start, count = self.start[rows], self.count[rows]
        points = np.zeros((len(count), max(1, int(count.max(initial=0))), 3), dtype=np.float64)
        points[np.arange(points.shape[1])[None, :] < count[:, None]] = self.flat[_ranges(start, count)]
        return points, count.copy()


def _joined(parts: list[_Windows]) -> _Windows:
    """依序接起來（每一份都是接在一起的）。"""
    count = np.concatenate([part.count for part in parts]).astype(np.int64)
    return _Windows(np.concatenate([part.flat for part in parts]).reshape(-1, 3), np.cumsum(count) - count, count)


def _chunks(width: IntArray) -> Iterator[slice]:
    """``width`` 由小到大排好：切成一段一段，每段列數 × 那段最寬不超過 ``_CELLS_PER_CHUNK``（單一列就超過的自己一段）。"""
    begin = 0
    while begin < len(width):
        reach = min(len(width) - begin, max(1, _CELLS_PER_CHUNK // max(1, int(width[begin]))))
        fits = np.arange(1, reach + 1) * np.maximum(width[begin:begin + reach], 1) <= _CELLS_PER_CHUNK
        stop = begin + max(1, int(np.count_nonzero(fits)))
        yield slice(begin, stop)
        begin = stop


def _hull_2d(points: FloatArray) -> FloatArray:
    """平面上一組點的凸包，逆時針、共線的點不留（Andrew 單調鏈）。"""
    unique = sorted({(float(x), float(y)) for x, y in points})
    if len(unique) < 3:
        return np.array(unique, dtype=np.float64).reshape(-1, 2)

    def chain(ordered: list[tuple[float, float]]) -> list[tuple[float, float]]:
        kept: list[tuple[float, float]] = []
        for x, y in ordered:
            while len(kept) >= 2 and ((kept[-1][0] - kept[-2][0]) * (y - kept[-2][1])
                                      - (kept[-1][1] - kept[-2][1]) * (x - kept[-2][0])) <= 0.0:
                kept.pop()
            kept.append((x, y))
        return kept

    return np.array(chain(unique)[:-1] + chain(unique[::-1])[:-1], dtype=np.float64)


def _pushed_out(hull: FloatArray, flat: FloatArray, margin_m: float) -> FloatArray:
    """凸包每一邊往外平移 ``margin_m``（新頂點在相鄰兩邊平移線的交點，包得住離凸包 ``margin_m`` 以內的每一點）；
    凸包退化或有尖角就改用外接矩形往外推，一樣包得住。"""
    if len(hull) >= 3:
        edges = np.roll(hull, -1, axis=0) - hull
        outward = np.stack((edges[:, 1], -edges[:, 0]), axis=1) / np.linalg.norm(edges, axis=1)[:, None]
        before = np.roll(outward, 1, axis=0)
        bend = 1.0 + np.einsum("ij,ij->i", before, outward)
        if bool((bend > _SHARP_CORNER).all()):
            return np.asarray(hull + margin_m * (before + outward) / bend[:, None], dtype=np.float64)
    low, high = flat.min(axis=0) - margin_m, flat.max(axis=0) + margin_m
    return np.array([(low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])], dtype=np.float64)


def _plane_hulls(faces: ShellFaces, tol_m: float) -> _Windows:
    """每個平面上 :func:`locate_on_planes` 收得下的點都在裡面的凸多邊形：成員三角形投影到擬合平面的凸包往外推。

    往外推多少：``locate_on_planes`` 收點 ``P``（在擬合平面上），是 ``P`` 正投影到某個成員三角形 ``T`` 自己的平面得 ``X``，
    重心座標放寬 ``σ = _BARYCENTRIC_SLACK + tol/ℓ``（``ℓ`` 是 ``T`` 從第一個頂點出發的較長邊）：放寬後的三角形是 ``T``
    以重心為中心放大，每個頂點最多移 ``3σℓ``，所以 ``X`` 離 ``T`` 最近點 ``Y`` 不超過 ``r = 3(_BARYCENTRIC_SLACK·ℓ + tol)``。
    ``T`` 的頂點離擬合平面最多 ``h``，``Y`` 也是；``X − P`` 沿 ``T`` 的法線，跟擬合平面法線夾角餘弦至少 ``c``，所以
    ``|X − P| ≤ (h + r)/c``。``Y`` 投影到擬合平面落在凸包裡、移動不超過 ``h``：``P`` 離凸包不超過 ``(h + r)/c + r + h``，
    再加一個長度容差蓋捨入。只會讓窗更大，不是門檻。
    """
    corners, plane_of = faces.corners, faces.plane_of
    normals, offsets = faces.plane_normals[plane_of], faces.plane_offsets[plane_of]
    heights = np.einsum("tvk,tk->tv", corners, normals) - offsets[:, None]
    own = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    tilt = np.full(faces.plane_count, np.inf)
    np.minimum.at(tilt, plane_of, np.abs(np.einsum("tk,tk->t", own, normals)) / np.linalg.norm(own, axis=1))
    longest = np.zeros(faces.plane_count)
    np.maximum.at(longest, plane_of, np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1))
    drift = np.zeros(faces.plane_count)
    np.maximum.at(drift, plane_of, np.abs(heights).max(axis=1))
    reach = 3.0 * (_BARYCENTRIC_SLACK * longest + tol_m)
    margin = (drift + reach) / tilt + reach + drift + tol_m
    flat_all = corners - heights[..., None] * normals[:, None, :]
    polygons: list[FloatArray] = []
    for plane in range(faces.plane_count):
        normal = faces.plane_normals[plane]
        axis_u = np.cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.5 else (0.0, 1.0, 0.0))
        axis_u /= np.linalg.norm(axis_u)
        axis_w = np.cross(normal, axis_u)  # axis_u × axis_w = 法線：(u, w) 座標逆時針就是照法線逆時針
        uv = flat_all[plane_of == plane].reshape(-1, 3) @ np.stack((axis_u, axis_w), axis=1)
        ring = _pushed_out(_hull_2d(uv), uv, float(margin[plane]))
        polygons.append(faces.plane_offsets[plane] * normal + ring[:, :1] * axis_u + ring[:, 1:] * axis_w)
    count = np.array([len(polygon) for polygon in polygons], dtype=np.int64)
    return _Windows(np.concatenate(polygons).reshape(-1, 3), np.cumsum(count) - count, count)


def _clip(points: FloatArray, count: IntArray, normal: FloatArray, offset: FloatArray,
          slack_m: float) -> tuple[FloatArray, IntArray]:
    """每一列的凸多邊形只留 ``normal·x ≥ offset − slack_m`` 那一側（Sutherland–Hodgman，一列一刀）；切光了 count 是 0。"""
    rows, width = points.shape[0], points.shape[1]
    index = np.arange(width)
    live = index[None, :] < count[:, None]
    side = np.einsum("rvk,rk->rv", points, normal) - offset[:, None] + slack_m
    inside = side >= 0.0
    if bool((inside | ~live).all()):
        return points, count
    row = np.arange(rows)[:, None]
    after = (index[None, :] + 1) % np.maximum(count, 1)[:, None]
    crossing = live & (inside != inside[row, after])
    side_after = side[row, after]
    t = np.divide(side, side - side_after, out=np.zeros_like(side), where=crossing)
    candidates = np.stack((points, points + t[:, :, None] * (points[row, after] - points)), axis=2).reshape(rows, 2 * width, 3)
    emitted = np.stack((live & inside, crossing), axis=2).reshape(rows, 2 * width)
    new_count = emitted.sum(axis=1).astype(np.int64)
    order = np.argsort(~emitted, axis=1, kind="stable")[:, :max(1, int(new_count.max(initial=0)))]
    return candidates[row, order], new_count


def _cut_scale(tol_m: float, span_m: float) -> float | None:
    """叉積下限的係數 ``8ε·span²/tol``（理由見 :func:`_child_windows`）。

    光束窗每一刀、窗內距離都靠長度容差蓋捨入：容差不是正的有限數（給 0 就一點捨入都蓋不住）、座標大到平方接近溢位
    （求距離時平方相加會變無限大），或係數本身不是有限數，就回 None，整個不用光束窗，只剩距離剪枝（跟舊版一樣）。
    """
    if not (math.isfinite(tol_m) and tol_m > 0.0 and math.isfinite(span_m)):
        return None
    scale = max(span_m, 1.0)
    if not math.isfinite(16.0 * scale * scale):
        return None
    sure = 8.0 * float(np.finfo(np.float64).eps) * scale * scale / tol_m
    return sure if math.isfinite(sure) else None


def _cut_windows(hull: tuple[FloatArray, IntArray], image: FloatArray, plane: IntArray,
                 outer: tuple[FloatArray, IntArray], faces: ShellFaces, tol_m: float, sure: float) -> _Windows:
    """新平面的凸包，切掉上一個平面背面（多讓 2 倍容差）與「上一個鏡像源穿過上一個窗」那個角錐外面（多讓 1 倍容差）。

    ``hull``、``outer`` 是補齊的（頂點, 個數）：這一批每一列新平面的凸包、上一階的窗；``image``、``plane`` 是上一階的
    鏡像源與它撞的平面。角錐每一面是過鏡像源與窗的一條邊的平面；窗照那個平面的法線逆時針、鏡像源在那個平面背面，
    所以 ``(a − I) × (b − I)`` 朝角錐裡面。叉積太小（那一條邊從鏡像源看過去太短，單位法線的捨入可能超過容差）的
    那一刀不切，只讓窗更大。``sure`` 是叉積的下限係數（見 :func:`_child_windows`）。每一刀只切那一條邊有用、窗還沒
    切空的那幾列（其他列切了也不變）。
    """
    points, count = _clip(hull[0], hull[1], faces.plane_normals[plane], faces.plane_offsets[plane], 2.0 * tol_m)
    points, count = points.copy(), count.copy()
    outer_points, outer_count = outer
    after = (np.arange(outer_points.shape[1])[None, :] + 1) % np.maximum(outer_count, 1)[:, None]
    start = outer_points - image[:, None, :]
    end = np.take_along_axis(outer_points, after[:, :, None], axis=1) - image[:, None, :]
    normal = np.cross(start, end)
    length = np.linalg.norm(normal, axis=2)
    long_start, long_end = np.linalg.norm(start, axis=2), np.linalg.norm(end, axis=2)
    usable = (np.arange(start.shape[1])[None, :] < outer_count[:, None]) & (
        length > sure * (long_start + long_end + long_start * long_end))
    unit = np.divide(normal, length[:, :, None], out=np.zeros_like(normal), where=usable[:, :, None])
    offset = np.einsum("rek,rk->re", unit, image)
    for edge in np.flatnonzero(usable.any(axis=0)):
        rows = np.flatnonzero(usable[:, edge] & (count > 0))
        if not len(rows):
            continue
        cut, cut_count = _clip(points[rows], count[rows], unit[rows, edge], offset[rows, edge], tol_m)
        if cut.shape[1] > points.shape[1]:
            points = np.pad(points, ((0, 0), (0, cut.shape[1] - points.shape[1]), (0, 0)))
        points[rows, :cut.shape[1]] = cut
        count[rows] = cut_count
    return _Windows.packed(points, count)


def _child_windows(level: _Level, windows: _Windows | None, hulls: _Windows, faces: ShellFaces, *,
                   tol_m: float, span_m: float) -> _Windows:
    """``level`` 每一個鏡像源的光束窗；``windows`` 是上一階的窗（第一階從聲源出發、沒有窗，就是整個平面的凸包）。

    叉積的下限：窗頂點與鏡像源的座標都不超過 ``span_m``、被切的點離鏡像源也不超過 ``span_m``。兩條邊向量各有約
    ``4ε·span`` 的捨入，叉積的誤差約 ``4ε·span·(|s| + |e|) + 2ε·|s||e|``；除以叉積長度是單位法線的誤差，再乘
    ``span_m`` 是切面位置的誤差。叉積大於 ``(8ε·span²/tol)·(|s| + |e| + |s||e|)`` 時誤差不到半個容差，才切。

    一批一批切（:func:`_chunks`）：照「凸包頂點數 + 上一階窗頂點數 + 1」（切完最多這麼多個頂點）由小到大分組，
    每批列數 × 寬不超過 ``_CELLS_PER_CHUNK``，切完再照原本的列序放回去（列序不准變：去重挑代表、逐位比對都看列序）。
    """
    planes = level.chains[:, -1]
    if windows is None or not len(planes):
        return hulls.take(planes)
    assert level.parent is not None
    sure = _cut_scale(tol_m, span_m)
    assert sure is not None, "容差或座標算不了光束窗，呼叫端要先用 _cut_scale 擋掉"
    width = hulls.count[planes] + windows.count[level.parent] + 1
    order = np.argsort(width, kind="stable")
    parts = [_cut_windows(hulls.padded(planes[rows]), level.images[rows, -2, :], level.chains[rows, -2],
                          windows.padded(level.parent[rows]), faces, tol_m, sure)
             for rows in (order[chunk] for chunk in _chunks(width[order]))]
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return _joined(parts).take(back)


def _edge_reach_m(points: FloatArray, count: IntArray, image: FloatArray, receiver: FloatArray, normal: FloatArray,
                  behind: FloatArray, front: FloatArray, straight: FloatArray, tol_m: float) -> FloatArray:
    """一批窗（補齊的）的窗內距離；理由見 :func:`_window_reach_m`。"""
    cross_at = image + (receiver[None, :] - image) * (behind / np.maximum(behind + front, 1e-300))[:, None]
    after = (np.arange(points.shape[1])[None, :] + 1) % np.maximum(count, 1)[:, None]
    start, stop = points, np.take_along_axis(points, after[:, :, None], axis=1)
    live = np.arange(start.shape[1])[None, :] < count[:, None]
    along = stop - start
    length = np.linalg.norm(along, axis=2)
    turn = np.einsum("rek,rk->re", np.cross(along, cross_at[:, None, :] - start), normal)
    inside = (~live | (turn >= -tol_m * length)).all(axis=1)
    unit = np.divide(along, length[:, :, None], out=np.zeros_like(along), where=length[:, :, None] > 0.0)
    to_image, to_receiver = image[:, None, :] - start, receiver[None, None, :] - start
    t_image = np.einsum("rek,rek->re", to_image, unit)
    t_receiver = np.einsum("rek,rek->re", to_receiver, unit)
    d_image = np.linalg.norm(to_image - t_image[:, :, None] * unit, axis=2)
    d_receiver = np.linalg.norm(to_receiver - t_receiver[:, :, None] * unit, axis=2)
    share = np.divide(d_image, d_image + d_receiver, out=np.zeros_like(d_image), where=d_image + d_receiver > 0.0)
    point = start + np.clip(t_image + (t_receiver - t_image) * share, 0.0, length)[:, :, None] * unit
    value = np.linalg.norm(image[:, None, :] - point, axis=2) + np.linalg.norm(receiver[None, None, :] - point, axis=2)
    edge_low = np.where(live, value, np.inf).min(axis=1, initial=np.inf)
    usable = (front > 0.0) & ~inside & np.isfinite(edge_low)
    return np.asarray(np.where(usable, np.maximum(edge_low, straight), straight), dtype=np.float64)


def _window_reach_m(level: _Level, windows: _Windows, faces: ShellFaces, receiver: FloatArray,
                    tol_m: float) -> FloatArray:
    """窗裡的點 ``P`` 讓 ``|I P| + |P R|`` 最小的那個值（``I`` 是那一個鏡像源）；扣多少容差由呼叫端算（見 :func:`shell_window_paths`）。

    ``I`` 在平面背面、``R`` 在正面時，
    這個凸函數在整個平面上只在 ``IR`` 線段穿過平面那一點 ``X`` 最小（值 ``|IR|``）；``X`` 在窗裡（多讓一個容差）就取
    ``|IR|``，不在窗裡最小值一定在窗的邊上，每一條邊照「把 ``R`` 繞那條邊的直線轉到 ``I`` 對面」的攤平求精確最小值。
    ``R`` 不在平面正面（房內造型的平面才會）或窗是空的就只用 ``|IR|``。一律不小於 ``|IR|``，只會剪得更多、不會剪錯。
    分批算（同 :func:`_child_windows`，照窗的頂點數分組），結果照原本的列序放回去。
    """
    image = level.images[:, -1, :]
    planes = level.chains[:, -1]
    normal, offset = faces.plane_normals[planes], faces.plane_offsets[planes]
    behind = offset - np.einsum("ij,ij->i", normal, image)
    front = np.einsum("ij,j->i", normal, receiver) - offset
    reach = np.linalg.norm(receiver[None, :] - image, axis=1)
    rows = np.flatnonzero((front > 0.0) & (windows.count > 0))
    rows = rows[np.argsort(windows.count[rows], kind="stable")]
    for chunk in _chunks(windows.count[rows]):
        part = rows[chunk]
        points, count = windows.padded(part)
        reach[part] = _edge_reach_m(points, count, image[part], receiver, normal[part], behind[part], front[part],
                                    reach[part], tol_m)
    return np.asarray(reach, dtype=np.float64)


def _pruned(mirrored: _Level, windows: _Windows | None, hulls: _Windows | None, faces: ShellFaces,
            receiver: FloatArray, *, limit_m: float, straight_give_m: float, window_give_m: float, tol_m: float,
            span_m: float) -> tuple[_Level, _Windows | None, float]:
    """一階的三種剪枝（見 :func:`shell_window_paths`）：回留下來的鏡像源、它們的窗（不用光束窗就是 None），與這一階
    被距離剪掉的那些扣完容差後最小的值（一個都沒有就是無限大）。"""
    assert mirrored.parent is not None
    low = math.inf
    distance = np.linalg.norm(mirrored.images[:, -1, :] - receiver[None, :], axis=1) - straight_give_m
    over = distance > limit_m
    if over.any():
        low = float(distance[over].min())
    level = _Level(mirrored.chains[~over], mirrored.images[~over], mirrored.parent[~over])
    if hulls is None:
        return level, None, low
    assert level.parent is not None
    windows = _child_windows(level, windows, hulls, faces, tol_m=tol_m, span_m=span_m)
    reach = _window_reach_m(level, windows, faces, receiver, tol_m) - window_give_m
    far = (windows.count > 0) & (reach > limit_m)
    if far.any():
        low = min(low, float(reach[far].min()))
    lit = (windows.count > 0) & ~far
    return _Level(level.chains[lit], level.images[lit], level.parent[lit]), windows.take(lit), low


@dataclass(frozen=True)
class ShellWindowPaths:
    """反射時間窗補算（:func:`shell_window_paths`）的結果。

    ``table`` 只收 ``from_order`` 階以上、``reached_order`` 階以內、總長不超過 ``max_length_m`` 的有效路徑（直達仍排第一）。
    ``bound_m`` 是比 ``reached_order`` 高階的每一條路徑總長的下界；補到 ``max_order`` 還有沒剪掉的鏡像源就是 None（證明不了）。
    """

    table: ShellPathTable
    reached_order: int
    bound_m: float | None


def shell_window_paths(faces: ShellFaces, source: tuple[float, float, float], receiver: tuple[float, float, float], *,
                       from_order: int, max_length_m: float, max_order: int, tol_m: float,
                       max_images: int = SHELL_MAX_IMAGE_SOURCES) -> ShellWindowPaths:
    """逐階鏡射，一定沒有窗內有效路徑的鏡像源連同它往下的整支一起剪掉，剪到某一階一個都不剩為止。三種剪法：

    **距離（給下界）。** 一條有效路徑依序撞平面 ``f_1…f_m``，``I_j`` 是聲源對前 ``j`` 個平面依序鏡射的鏡像源。前 ``j`` 段
    的長度等於 ``|I_{j−1}P_j| = |I_jP_j|``（``P_j`` 在第 ``j`` 個平面上），剩下的路至少 ``|P_jR|``，所以總長 ≥
    ``|I_jP_j| + |P_jR|`` ≥ ``|I_jR|``——**對每一個 j 都成立**。某一個鏡像源離接收點已超過上限，以它為前綴的每一條路徑
    （不管再撞幾次）都超過上限。這是長方體「每一軸最近鏡像距離隨撞牆次數不減」那條性質在凸多面體上的版本
    （:mod:`aosr.physics.reflection_window` 模組說明要求重新證明的那一條）。

    **光束窗（#2020）。** 距離剪不掉在切角、斜牆之間來回鏡射的鏡像源：它們繞著牆角轉，離接收點一直在上限內，
    但真的光線走不出那種序列。每個鏡像源另記一個窗 ``W_j``（第 ``j`` 個平面上的凸多邊形），證明以它為前綴的每一條
    有效路徑（:func:`_trace` 收的那一種，含它的容差）的反射點 ``P_j`` 都在 ``W_j`` 裡：

    - ``P_1`` 在第 1 個平面上 :func:`locate_on_planes` 收得下，就在那個平面的凸包往外推的多邊形裡（:func:`_plane_hulls`）。
    - :func:`_trace` 的 ``P_j`` 是 ``P_{j+1}`` 往 ``I_j`` 的直線跟第 ``j`` 個平面的交點，所以 ``P_{j+1}`` 在「從 ``I_j``
      穿過 ``P_j``」的射線上，也就在 ``I_j`` 穿過 ``W_j`` 的角錐裡；它收 ``t < 1``、``reach > −tol``，``P_{j+1}`` 最多落到
      第 ``j`` 個平面背面 ``tol``。``P_{j+1}`` 自己也要在第 ``j+1`` 個平面的凸包裡。三個條件都是凸的，切出來還是凸多邊形
      （:func:`_child_windows`；每一刀多讓一個長度容差蓋捨入，只讓窗更大）。

    窗切空了，以它為前綴的有效路徑一條都沒有，整支剪掉不影響任何一階的列，也不必算進下界。

    **窗內距離（給更緊的下界）。** 窗不空時，``P_j`` 在窗裡，總長 ≥ ``min_{P∈W_j}(|I_jP| + |PR|)``
    （:func:`_window_reach_m` 精確求，一定不小於 ``|I_jR|``）。

    **容差帳。** 路徑表記的總長是 ``|I_mR|``（鏡像源到接收點的直線距離，跟剪枝算的是同一個數）。兩種情形：

    - 接收點在每一個平面正面（沒有房內造型的凸房殼都是；逐面實算 ``n·R − d ≥ 0``）：鏡像源 ``I`` 對平面鏡射成
      ``I' = I − 2hn``（``h = n·I − d > 0``，:func:`_mirror` 只鏡射正高度的），``|I'R|² = |IR|² + 4·h·(n·R − d)``，
      所以鏡像源離接收點的距離沿著任何一串鏡射都不會變小，跟路徑有不有效、``_trace`` 收多少容差都無關。直線距離
      剪枝只扣捨入（下面那一項），任何一階都一樣，補得到的每一階與更高階都蓋到。
    - 否則（房內造型的平面、凹進去的牆）：``_trace`` 每一次反彈都收 ``reach > −tol``（牆角同一點連撞兩面、接收點在
      最後那一面背面一點點時，反射點可以往回退一點），攤平後 ``|I_{k+1}P_{k+1}| = |I_kP_k| ± |P_kP_{k+1}|``，退的那一次
      是減、而且 ``|P_kP_{k+1}| < tol``，所以 ``|I_mR| ≥ |I_jP_j| + |P_jR| − 2·(m − j + 1)·tol``（``m > j``）。直線距離
      剪枝每一階都先扣 ``tol·(2·(max_order − j + 1) + 1)``（多一個蓋捨入），補到 ``max_order`` 的每一階都蓋到；
      比 ``max_order`` 高的路徑這樣扣蓋不到（往回退的次數沒有上限），所以這種情形**不給下界**：某一階提前剪空也
      只照實收到那一階的列，回 ``reached_order = max_order``、``bound_m = None``（第 2 輪審查第 1 項：只在最後一階
      少扣那一版，高一階往回退的有效路徑比宣稱的下界短）。
    - 窗內距離剪枝靠的是有效路徑的反射點在窗裡，兩種情形都扣 ``tol·(2·(max_order − j + 1) + 1)``（``m = j`` 那條也
      可能往回退一次）。
    - 捨入：每一次鏡射的座標捨入不超過約 ``8ε·span``（``span`` 是座標與上限的尺度），補到 ``max_order`` 階再加求距離的
      ``2ε·span``；取 ``16·(max_order + 1)·ε·span``（幾 m 的房間約 1e-12 m，比長度容差小六個數量級）。

    扣完再跟上限比、再當下界。接收點在每一個平面正面時直線距離只扣捨入，是為了跟舊版一樣：第 8 階最短的那一條只比
    上限長幾微米時，舊版剪得掉、證得出完整，這裡也要（第 1 輪審查第 3 項；扣整個容差帳那一版會退回證不出來）。
    正式產品的非長方形房間（``PlanRoom``，凸、聽位在房裡）都是這一種。

    所以補算列跟不剪枝的完整路徑表一樣（上限內）；接收點在每一個平面正面時，某一階剪完一個都不剩，更高階的每一條
    有效路徑都經過一個被距離剪掉的前綴（被窗剪空的前綴底下沒有路徑），下界取所有被距離剪掉的前綴扣完容差後最小的
    那一個。整棵樹從頭到尾沒有一支是被距離剪掉的（封閉的房間不會：每一階總有真的光線走得到的窗），就照實回 None、
    不拿無限大當下界。

    容差不是正的有限數、或座標大到平方會溢位（:func:`_cut_scale`），光束窗算不了，整個不用、只剩距離剪枝（跟舊版
    一樣的答案）；光束窗一批一批算，配置量照每一批實際的頂點格數走（第 1 輪審查第 1、2 項）。
    """
    if not 1 <= from_order <= max_order:
        raise ValueError(f"from_order 要在 1 到 {max_order} 之間，收到 {from_order}")
    src = _check_point("聲源", source, faces, tol_m)
    rcv = _check_point("接收點", receiver, faces, tol_m)
    span = max_length_m + float(np.abs(faces.corners).max()) * 4.0 + float(np.abs(rcv).max())
    hulls = _plane_hulls(faces, tol_m) if _cut_scale(tol_m, span) is not None else None
    rising = bool((faces.plane_normals @ rcv - faces.plane_offsets >= 0.0).all())
    rounding = 16.0 * (max_order + 1) * float(np.finfo(np.float64).eps) * span
    level = _Level(np.zeros((1, 0), dtype=np.int64), src[None, None, :].copy())
    windows: _Windows | None = None
    rows: list[tuple[int, IntArray, IntArray, FloatArray, FloatArray, FloatArray]] = []
    blocked_count = 0
    total = 0
    pruned = math.inf
    for order in range(1, max_order + 1):
        mirrored = _mirror(level, faces, max_images - total)
        if mirrored is None:
            raise ValueError(f"鏡像源超過 {max_images} 個（{faces.plane_count} 個面、{order} 階），反射時間窗補算時碰到上限；"
                             "面多或階數高：自訂上傳的模型可在 Rhino 合併小面；切角房請把方案的反射階數調低")
        total += len(mirrored.chains)
        give = tol_m * (2.0 * (max_order - order + 1) + 1.0)
        straight = rounding if rising else give + rounding
        level, windows, low = _pruned(mirrored, windows, hulls, faces, rcv, limit_m=max_length_m, straight_give_m=straight,
                                      window_give_m=give + rounding, tol_m=tol_m, span_m=span)
        pruned = min(pruned, low)
        if not len(level.chains):
            if not rising or not math.isfinite(pruned):
                break  # 接收點在某一面背面：比 max_order 高的沒有下界證明（見說明「容差帳」）
            reached = max(order - 1, from_order)
            return ShellWindowPaths(_assemble(faces, src, rcv, reached, rows, blocked_count), reached, pruned)
        if order > from_order:
            # 扣了容差才剪，留下來的可能比上限長一點點：只追上限內的那幾個（表只收上限內的）。
            near = np.linalg.norm(level.images[:, -1, :] - rcv[None, :], axis=1) <= max_length_m
            inside = _Level(level.chains[near], level.images[near])
            traced = _trace(inside, rcv, src, faces, tol_m)
            blocked_count += int(traced.blocked.sum())
            keep = _distinct(inside, traced, tol_m)
            rows.append((order, inside.chains[keep], traced.triangles[keep], traced.cos[keep], traced.points[keep],
                         inside.images[keep, -1, :]))
    return ShellWindowPaths(_assemble(faces, src, rcv, max_order, rows, blocked_count), max_order, None)


def shell_order_lower_bound_m(faces: ShellFaces, source: tuple[float, float, float],
                              receiver: tuple[float, float, float], *, order: int, tol_m: float,
                              max_images: int = SHELL_MAX_IMAGE_SOURCES) -> float | None:
    """``order`` 階以上每一條路徑總長的下界：第 ``order`` 階全部鏡像源離接收點最近的那一個（理由同
    :func:`shell_window_paths`）；那一階一個鏡像源都沒有就是 None。"""
    src = _check_point("聲源", source, faces, tol_m)
    rcv = _check_point("接收點", receiver, faces, tol_m)
    level = _Level(np.zeros((1, 0), dtype=np.int64), src[None, None, :].copy())
    total = 0
    for step in range(1, order + 1):
        mirrored = _mirror(level, faces, max_images - total)
        if mirrored is None:
            raise ValueError(f"鏡像源超過 {max_images} 個（{faces.plane_count} 個面、{step} 階），篩檢要算到第 K+1 階（第 {order} 階）；"
                             "面多或階數高：自訂上傳的模型可在 Rhino 合併小面；切角房請把方案的反射階數調低")
        level = mirrored
        total += len(level.chains)
    if not len(level.chains):
        return None
    return float(np.linalg.norm(level.images[:, -1, :] - rcv[None, :], axis=1).min())
