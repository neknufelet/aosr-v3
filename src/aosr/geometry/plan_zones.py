"""非長方形房間牆面上的矩形分區（票 #1403 第四刀 d）：把平面描出的房間殼照分區切成子圖層。

**座標不換。** 分區照舊用外框那一面的座標（直立牆 u 是沿牆那一軸、v 是高；地板天花 u 是 x、v 是 y），
而且照舊蓋滿外框那一面；平面外面的那一截不存在，切的時候裁掉。長方形房間就是零切角的平面。

**子圖層。** 平面的每一面（直立牆一個四邊形、地板天花各一個凸多邊形）用它那一面外框牆的分區切開，
每一塊一個圖層，名字是「平面牆名.區代號」（區代號不收句點，正好當分隔）。鏡像法、晚期分格與有限元素網格本來就
逐圖層，同一面牆的幾塊共用一個平面。

**斜牆分區（#2026）。** 斜牆沒有外框那一面可借座標，外框牆的分區切不到它；它自己的分區用斜牆自己的座標：
u 從前牆或後牆那一端（:func:`corner_u_ends` 的第一點）沿斜牆量到側牆那一端（0 到斜牆寬），v 是離地高（0 到房高）。
左右兩面斜牆的 u 都從前（後）牆那一端量起，所以左右鏡射的兩區座標相同。子圖層名照樣是「角名.區代號」。

**接縫不留 T 字。** 一塊的邊上若有別塊的頂點（相鄰兩面在交線上的切點、同一面上相鄰兩區的角），補進
這一塊的頂點列，網格才封閉；補過點或切過的塊從形心扇形切三角形（凸多邊形，三角形一定不退化）。沒有分區
也沒被補點的面照 :meth:`PlanWalls.room_shell` 原本的切法，逐位不變。

**這一支只做純幾何**：不讀設定、不碰物理；分區只看代號與兩軸範圍。
"""
from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from aosr.geometry.plan_walls import (
    BACK_RIGHT, CEILING, CORNERS, FLOOR, FRONT_LEFT, PlanEdge, PlanFrame, PlanLimits, PlanWalls, Vec2,
)
from aosr.geometry.room_shell import LayerTriangle, Placement, RoomShell, Vec3

ZONE_SEPARATOR = "."
# 區代號的字元（ASCII 英數、底線、連字號，不收句點）：矩形分區的方案欄位、子圖層名與報表輸出的鍵都照這一份（#2026 R1）。
ZONE_ID_CHARS = "[A-Za-z0-9_-]+"
ZONE_ID_PATTERN = f"^{ZONE_ID_CHARS}$"
# 逆時針牆段從前（後）牆那一端出發的兩面斜牆：前左（前牆→左側牆）、後右（後牆→右側牆）；
# 另外兩面（前右：右側牆→前牆、後左：左側牆→後牆）的牆段從側牆出發，u 要倒過來量。
_U_ALONG_EDGE = frozenset({FRONT_LEFT, BACK_RIGHT})
# 直立牆、地板與天花併線時讓出的浮點捨入（公尺）：同一個寬度在牆的這一端跟鏡像的那一端相減會差 1e-16 的量級，剛好等於併線
# 距離的那一條（0.2 毫米）不讓這一點，左右就一邊併掉、一邊留著（#2168 審查）。讓了之後剛好等於的一律併。
_MERGE_ROUNDING_M = 1e-9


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
    """子圖層名：平面牆名接句點接區代號；區代號照 :data:`ZONE_ID_PATTERN`（外來分片鑰匙讀回的也一樣，#2026 R1）。"""
    if re.fullmatch(ZONE_ID_PATTERN, zone) is None:
        raise ValueError(f"區代號只收 ASCII 英數、底線、連字號（不收句點）：{zone!r}")
    return f"{wall}{ZONE_SEPARATOR}{zone}"


def plan_wall_of(layer: str) -> str:
    """子圖層名回到平面牆名（沒有分區的圖層原樣）。"""
    return layer.split(ZONE_SEPARATOR, 1)[0]


def zone_of(layer: str) -> str | None:
    """子圖層名裡的區代號；沒有分區的圖層回 None。"""
    parts = layer.split(ZONE_SEPARATOR, 1)
    return parts[1] if len(parts) == 2 else None


def corner_u_ends(edge: PlanEdge) -> tuple[Vec2, Vec2]:
    """一面斜牆 u=0 與 u=斜牆寬的兩端（平面框座標，x 從前牆量、y 從左側牆量）：u=0 是落在前牆或後牆上的那一端，
    u=寬 是落在側牆上的那一端。"""
    if edge.wall not in CORNERS:
        raise ValueError(f"只有斜牆有斜牆座標，拿到 {edge.wall!r}")
    return (edge.start, edge.end) if edge.wall in _U_ALONG_EDGE else (edge.end, edge.start)


def corner_partition_problem(corner: str, cells: Sequence[ZoneBox], width_m: float, height_m: float,
                             tol_m: float) -> str | None:
    """斜牆分區要剛好蓋滿 0 到 ``width_m`` × 0 到 ``height_m``、互不重疊、不越界；有問題回一句人話，沒事回 None。

    斜牆寬是平面算出來的浮點數，使用者寫不出逐位同一個值：區界跟兩端（0、寬；0、高）差不到 ``tol_m`` 就當貼齊
    （呼叫端傳平面長度容差）；其餘區界照寫的值逐位比，不加容差。貼齊後變成零寬或零高的區照越界擋。"""
    label = f"斜牆 {corner} 分區 {'、'.join(cell.id for cell in cells)}"

    def snapped(value: float, end: float) -> float:
        return 0.0 if abs(value) <= tol_m else end if abs(value - end) <= tol_m else value

    boxes: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    ids: set[str] = set()
    for cell in cells:
        if cell.id in ids:
            return f"斜牆 {corner} 分區 {cell.id}：代號重複"
        ids.add(cell.id)
        u = (snapped(cell.u_m[0], width_m), snapped(cell.u_m[1], width_m))
        v = (snapped(cell.v_m[0], height_m), snapped(cell.v_m[1], height_m))
        if not (0.0 <= u[0] < u[1] <= width_m and 0.0 <= v[0] < v[1] <= height_m):
            return (f"斜牆 {corner} 分區 {cell.id}：座標超出斜牆範圍（u 要在 0 到斜牆寬 {width_m:.6f} m、"
                    f"v 要在 0 到房高 {height_m:g} m 之間，而且不能是零寬或零高）")
        boxes.append((cell.id, u, v))
    u_edges = sorted({edge for _id, u, _v in boxes for edge in u})
    v_edges = sorted({edge for _id, _u, v in boxes for edge in v})
    if u_edges[0] != 0.0 or u_edges[-1] != width_m or v_edges[0] != 0.0 or v_edges[-1] != height_m:
        return f"{label}：外框必須正好蓋滿整面斜牆"
    for u0, u1 in zip(u_edges, u_edges[1:]):
        for v0, v1 in zip(v_edges, v_edges[1:]):
            owners = [name for name, u, v in boxes if u[0] <= u0 and u1 <= u[1] and v[0] <= v0 and v1 <= v[1]]
            if len(owners) > 1:
                return f"斜牆 {corner} 分區 {'、'.join(owners)}：矩形重疊"
            if not owners:
                return f"{label}：有留縫，必須蓋滿整面斜牆"
    return None


def corner_zone_spans(cells: Sequence[ZoneBox], width_m: float, height_m: float,
                      tol_m: float) -> dict[str, tuple[float, float, float, float] | None]:
    """一面斜牆每一區併線後的範圍 (u0, u1, z0, z1)；併完窄於 ``tol_m`` 的那一區回 None（房間殼裡不會有它）。

    區界照 :func:`_merged_bounds`：彼此或離兩端（0、寬；0、高）不到兩個 ``tol_m`` 的併成同一條。造殼
    （:func:`_corner_cells`）與方案驗證（:func:`corner_weld_problem`）同一支，收下的區一定進得了殼；``width_m``
    一律傳平面邊長（:meth:`PlanEdge.length_m`），不傳房間座標重算的。"""
    u_line = _merged_bounds([value for cell in cells for value in cell.u_m], (0.0, width_m), tol_m)
    v_line = _merged_bounds([value for cell in cells for value in cell.v_m], (0.0, height_m), tol_m)
    spans: dict[str, tuple[float, float, float, float] | None] = {}
    for cell in cells:
        u0, u1 = max(u_line[cell.u_m[0]], 0.0), min(u_line[cell.u_m[1]], width_m)
        z0, z1 = max(v_line[cell.v_m[0]], 0.0), min(v_line[cell.v_m[1]], height_m)
        spans[cell.id] = None if u1 - u0 <= tol_m or z1 - z0 <= tol_m else (u0, u1, z0, z1)
    return spans


def corner_weld_problem(corner: str, cells: Sequence[ZoneBox], width_m: float, height_m: float,
                        tol_m: float) -> str | None:
    """造殼會併掉的斜牆分區（#2026 R1 第 3 條）：有就回一句人話，沒有回 None。

    ``tol_m`` 傳造殼那一個（網格焊接距離與平面長度容差較大的那個，見 :func:`zoned_room_shell`）；判定照
    :func:`corner_zone_spans`，跟造殼逐位同一套，方案、04、房間殼與替身固定列才會是同一組區。"""
    lost = [name for name, span in corner_zone_spans(cells, width_m, height_m, tol_m).items() if span is None]
    return _weld_text(corner, lost, tol_m) if lost else None


def _weld_text(corner: str, lost: Sequence[str], tol_m: float) -> str:
    return (f"斜牆 {corner} 分區 {'、'.join(lost)}：區界彼此或離斜牆兩端不到網格焊接距離的兩倍（{2.0 * tol_m:g} m）"
            "就併成同一條，這一區併完沒有寬度或高度，房間殼裡不會有它；請加寬或併進隔壁區")


@dataclass(frozen=True)
class _Face:
    layer: str
    points: tuple[Vec3, ...]  # 從房內看逆時針（右手定則法線朝房內）
    plain: tuple[LayerTriangle, ...] | None  # 沒切也沒補點時沿用原本的三角形


def zoned_room_shell(plan: PlanWalls, height_m: float, limits: PlanLimits, frame: PlanFrame,
                     zones: Mapping[str, Sequence[ZoneBox]], *, speakers: Sequence[Placement] = (),
                     seats: Sequence[Placement] = (), snap_m: float = 0.0,
                     corner_zones: Mapping[str, Sequence[ZoneBox]] | None = None) -> RoomShell:
    """照分區切開的房間殼；``zones`` 的鍵是外框牆名（``x0``…``ceiling``），只放有矩形分區的那幾面；
    ``corner_zones``（#2026）的鍵是角名，放有自己分區的那幾面斜牆，座標見模組說明。

    區界離牆端（地板天花是離平面頂點）不到 ``snap_m`` 與平面長度容差兩者較大的那個，就貼過去；比它窄的細條不留。
    房間殼與有限元素都傳網格的焊接距離：比焊接距離還窄的細條，網格會焊成重疊的面（#1455）。
    兩種分區都沒有時照 :meth:`PlanWalls.room_shell` 原本的切法，逐位不變。"""
    tol_m = max(limits.tolerance_m, snap_m)
    base = plan.room_shell(height_m, limits, frame=frame, speakers=speakers, seats=seats)
    corner_zones = corner_zones or {}
    if not zones and not corner_zones:
        return base
    edges = plan.edges(limits)
    cut = {edge.wall for edge in edges}
    stray = sorted(set(corner_zones) - (cut & set(CORNERS)))
    if stray:
        raise ValueError(f"這幾面斜牆沒有切出來，不能分區：{'、'.join(stray)}")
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
        if edge.wall in corner_zones:  # 斜牆照自己的座標切（外框牆的分區切不到它）；寬用平面邊長，跟方案驗證同一個
            faces.extend(_corner_cells(edge.wall, quad, edge.length_m(), corner_zones[edge.wall], height_m, tol_m))
        elif box in zones and edge.wall not in CORNERS:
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


def zones_too_narrow(plan: PlanWalls, height_m: float, limits: PlanLimits, frame: PlanFrame,
                     zones: Mapping[str, Sequence[ZoneBox]], layers: Collection[str], *, snap_m: float) -> list[str]:
    """在這間房裡看得到、卻窄到撐不起體積的分區，回「外框牆名.區代號」：宣告的寬或高不超過併線距離（兩個焊接距離），
    或併線之後在房間殼（``layers`` 是它的圖層）裡沒有面。整塊在平面外、房裡本來就沒有它的不算。

    宣告的寬高直接比，不看併線結果：併線由小到大一條條來，窄帶旁邊還有別條界線時，原本與鏡像可能一邊剩下、一邊併掉。
    沒有貼材的窄區照舊無聲併進隔壁（#1470），貼了有厚度的材料才由呼叫端擋（#2168 審查）；斜牆分區另有 :func:`corner_weld_problem`。"""
    reach = 2.0 * max(limits.tolerance_m, snap_m) + _MERGE_ROUNDING_M
    edges = plan.edges(limits)
    corners = [frame.to_room(edge.start) for edge in edges]
    faces: list[tuple[str, str, tuple[Vec3, ...]]] = [(name, name, tuple((x, y, 0.0) for x, y in corners)) for name in (FLOOR, CEILING)]
    for index, edge in enumerate(edges):
        box = frame.box_wall(edge.wall)
        if edge.wall not in CORNERS:  # 直立牆換成（沿牆，高）的長方形，跟地板天花同一種裁法
            axis = 1 if box in ("x0", "xL") else 0
            low, high = sorted((corners[index][axis], corners[(index + 1) % len(edges)][axis]))
            faces.append((edge.wall, box, ((low, 0.0, 0.0), (high, 0.0, 0.0), (high, height_m, 0.0), (low, height_m, 0.0))))
    found = []
    for wall, box, polygon in faces:
        for cell in zones.get(box, ()):
            seen = list(polygon)
            for direction, bound, keep_above in ((0, cell.u_m[0], True), (0, cell.u_m[1], False),
                                                 (1, cell.v_m[0], True), (1, cell.v_m[1], False)):
                seen = _clip(seen, direction, bound, keep_above)
            if len(seen) < 3 or _area(seen) <= _rounding(polygon) * _perimeter(seen):
                continue
            narrow = min(cell.u_m[1] - cell.u_m[0], cell.v_m[1] - cell.v_m[0]) <= reach
            if narrow or zone_layer(wall, cell.id) not in layers:
                found.append(zone_layer(box, cell.id))
    return found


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
    # 區界彼此或離牆端不到一個容差的併成同一條（牆端優先）：細條兩邊的區接在同一條線上，細條本身變成零寬不留，牆面不留洞。
    u_line = _merged_bounds([value for cell in cells for value in cell.u_m], (low_u, high_u), tol_m, rounding_m=_MERGE_ROUNDING_M)
    v_line = _merged_bounds([value for cell in cells for value in cell.v_m], (0.0, height_m), tol_m, rounding_m=_MERGE_ROUNDING_M)
    faces = []
    for cell in cells:
        u0, u1 = max(u_line[cell.u_m[0]], low_u), min(u_line[cell.u_m[1]], high_u)
        z0, z1 = max(v_line[cell.v_m[0]], 0.0), min(v_line[cell.v_m[1]], height_m)
        if u1 - u0 <= tol_m or z1 - z0 <= tol_m:
            continue
        a, b = sorted(((u0 - start[axis]) / span, (u1 - start[axis]) / span))
        p, q = _along(start, end, axis, a, u0 if span > 0 else u1), _along(start, end, axis, b, u1 if span > 0 else u0)
        faces.append(_Face(zone_layer(wall, cell.id), ((p[0], p[1], z0), (p[0], p[1], z1), (q[0], q[1], z1),
                                                       (q[0], q[1], z0)), None))
    _check_covered(wall, quad, faces)
    return faces


def _corner_cells(corner: str, quad: tuple[Vec3, ...], width: float, cells: Sequence[ZoneBox], height_m: float,
                  tol_m: float) -> list[_Face]:
    """一面斜牆照它自己的分區切：u 從前（後）牆那一端量起（見 :func:`corner_u_ends`），v 是高。

    ``width`` 是平面邊長（:meth:`PlanEdge.length_m`），併線與內插比例都只用它；轉到房間座標再重算的斜邊長會差末位
    （前牆 xL 要從房間長寬扣回去），臨界的尾區就跨過兩倍焊接距離、方案收了這裡卻拒（#2026 R2）。房間座標只當內插的
    兩個端點。區界併線照 :func:`corner_zone_spans`；併完窄於容差的區不默默丟（直立牆那一路丟，這裡不一樣）：方案驗證
    （:func:`corner_weld_problem`）本來就擋，直接叫到這裡的照樣報錯（#2026 R1 第 3 條）。頂點沿牆段照比例內插，
    兩端照原值，跟相鄰的牆與地板天花接得上。"""
    start, end = quad[0], quad[3]
    if width == 0.0:
        raise ValueError(f"斜牆 {corner} 長度為零，分區切不出來")
    spans = corner_zone_spans(cells, width, height_m, tol_m)
    kept = {name: span for name, span in spans.items() if span is not None}
    if len(kept) != len(spans):
        raise ValueError(_weld_text(corner, [name for name in spans if name not in kept], tol_m))
    along_edge = corner in _U_ALONG_EDGE
    faces = []
    for cell in cells:
        u0, u1, z0, z1 = kept[cell.id]
        # 牆段方向（逆時針，從 start 到 end）上的位置：u 沿牆段量的兩角照用，另外兩角從牆段終點倒著量。
        s0, s1 = (u0, u1) if along_edge else (width - u1, width - u0)
        p, q = _on_edge(start, end, s0, width), _on_edge(start, end, s1, width)
        faces.append(_Face(zone_layer(corner, cell.id), ((p[0], p[1], z0), (p[0], p[1], z1), (q[0], q[1], z1),
                                                         (q[0], q[1], z0)), None))
    _check_covered(corner, quad, faces)
    return faces


def _on_edge(start: Vec3, end: Vec3, distance: float, width: float) -> tuple[float, float]:
    """牆段上離起點 ``distance`` 的那一點；兩端照原值（接縫要對得上），中間照比例內插。"""
    if distance <= 0.0:
        return start[0], start[1]
    if distance >= width:
        return end[0], end[1]
    t = distance / width
    return start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])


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
    lines = _flat_lines(polygon, cells, tol_m)
    faces = []
    for cell in cells:
        clipped = list(polygon)
        for axis, bound, keep_above in ((0, cell.u_m[0], True), (0, cell.u_m[1], False),
                                        (1, cell.v_m[0], True), (1, cell.v_m[1], False)):
            clipped = _clip(clipped, axis, lines[axis][bound], keep_above)
            if len(clipped) < 3:
                break
        if len(clipped) >= 3 and _area(clipped) > _rounding(polygon) * _perimeter(clipped):
            faces.append(_Face(zone_layer(name, cell.id), tuple(clipped), None))
    _check_covered(name, polygon, faces)
    return faces


def _rounding(polygon: Sequence[Vec3]) -> float:
    """這一面座標的捨入量級：比它還小的寬度只是浮點捨入。"""
    return 1e-9 * max(abs(value) for point in polygon for value in point)


def _perimeter(ring: Sequence[Vec3]) -> float:
    return sum(math.dist(ring[index - 1], ring[index]) for index in range(len(ring)))


def _check_covered(name: str, polygon: Sequence[Vec3], faces: Sequence[_Face]) -> None:
    """各區裁完的面積加起來要等於整面（差不超過捨入）：區界併線把外緣往內拉、或細條被捨掉，殼上就留洞（#1458 回頭審）。"""
    whole, parts = _area(polygon), sum(_area(face.points) for face in faces)
    if abs(whole - parts) > _rounding(polygon) * _perimeter(polygon) * (len(faces) + 1):
        raise ValueError(f"{name} 的分區沒有剛好蓋滿整面（差 {whole - parts!r} m²）")


def _merged_bounds(values: Sequence[float], anchors: Sequence[float], tol_m: float,
                   weak: Sequence[float] = (), *, rounding_m: float = 0.0) -> dict[float, float]:
    """一軸上的區界併線：每個區界值貼到離它不超過兩個 ``tol_m`` 的落點，落點彼此相距都超過兩個 ``tol_m``。回每個區界值
    併到哪裡；結果只看值，跟區的順序無關。

    落點的先後：錨點（牆端、平面頂點）優先、而且錨點本身不動；其次是已經有人貼過去的落點；再其次是弱錨點（另一軸界線
    跟平面邊的交點，而且它離已有的落點都超過兩個 ``tol_m``）；都沒有就自己當一個落點。照值由小到大排，所以同一組值
    永遠得到同一組落點。

    錨點優先：平面頂點是面的外緣，交點只差一點點就貼過去，外緣那一條就往內縮，留下沒有區蓋到的細條
    （#1458 回頭審的審查：天花 x 外緣 6 被拉到陡斜牆的交點 5.999925）。
    每個值最多移兩個 ``tol_m``：第一版把彼此相距不到 ``tol_m`` 的值連鎖成一串、整串貼到最小的那個，3、3.00009、
    3.00018、3.00027 四條互不相接的天花界線被拉到 3，最遠的移了 0.27 mm（焊接距離 0.1 mm），反射點落在原本那一區、
    殼上卻換到隔壁區，能量差 4.77 倍（Astra 再審 #1470 r1-2）。
    落點相距超過兩個 ``tol_m``：只隔一個 ``tol_m`` 的話，兩軸都這樣切出來的小方格（0.12 mm 見方）扇形中心離四個角都
    不到焊接距離，網格一焊就塌掉、整個方案在求解前被拒（修補審查第 1 條）。

    ``rounding_m`` 加在兩個 ``tol_m`` 上（:data:`_MERGE_ROUNDING_M`）；斜牆分區不讓，方案驗證與造殼逐位同一套（#2026 R2）。"""
    strong = sorted({float(value) for value in anchors})
    soft = sorted({float(value) for value in weak} - set(strong))
    merged: dict[float, float] = {value: value for value in strong}
    landed: list[float] = []  # 錨點以外、已經有人貼過去的落點

    reach = 2.0 * tol_m + rounding_m

    def near(value: float, pool: Sequence[float]) -> list[float]:
        return [target for target in pool if abs(target - value) <= reach]

    for value in sorted({*(float(item) for item in values), *soft} - set(strong)):
        pick = near(value, strong) or near(value, landed)
        if not pick:
            pick = [item for item in near(value, soft) if not near(item, [*strong, *landed])]
        target = min(pick, key=lambda item: (abs(item - value), item)) if pick else value
        merged[value] = target
        if target not in strong and target not in landed:
            landed.append(target)
    return merged


def _flat_lines(polygon: Sequence[Vec3], cells: Sequence[ZoneBox], tol_m: float) -> tuple[dict[float, float], dict[float, float]]:
    """地板天花兩軸的區界併線（同 :func:`_merged_bounds`）。錨點是平面頂點；弱錨點是另一軸區界跟平面邊的交點：
    區界寫得離切角跟另一條區界的交點只差一點點（0.40005 對 0.4），不貼過去就裁出比焊接距離還小的三角形、
    捨掉又在殼上留洞（#1458 回頭審）。"""
    us, vs = [v for cell in cells for v in cell.u_m], [v for cell in cells for v in cell.v_m]
    # 先 x 貼頂點，y 再貼頂點與「已定的 x 界線」跟平面邊的交點，最後 x 照「已定的 y 界線」的交點再貼一次；
    # 兩軸同時互貼會互相追（x 去貼 y 還沒貼過去的交點），所以固定先後。
    vertex_x, vertex_y = [point[0] for point in polygon], [point[1] for point in polygon]
    xs = _merged_bounds(us, vertex_x, tol_m, rounding_m=_MERGE_ROUNDING_M)
    ys = _merged_bounds(vs, vertex_y, tol_m,
                        [v for value in sorted(set(xs.values())) for v in _crossings(polygon, 0, value)], rounding_m=_MERGE_ROUNDING_M)
    xs = _merged_bounds(us, vertex_x, tol_m,
                        [v for value in sorted(set(ys.values())) for v in _crossings(polygon, 1, value)], rounding_m=_MERGE_ROUNDING_M)
    return xs, ys


def _crossings(polygon: Sequence[Vec3], axis: int, value: float) -> list[float]:
    """平面邊跨過 ``axis`` 那一軸 = ``value`` 的地方，另一軸的座標（端點剛好在線上的不算，那是頂點，已經是錨點）。"""
    other = 1 - axis
    found = []
    for index, here in enumerate(polygon):
        before = polygon[index - 1]
        if (before[axis] - value) * (here[axis] - value) < 0.0:
            t = (value - before[axis]) / (here[axis] - before[axis])
            found.append(before[other] + t * (here[other] - before[other]))
    return found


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
    faces = _welded(faces, tol)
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


def _welded(faces: Sequence[_Face], tol: float) -> list[_Face]:
    """相距不到 ``tol`` 的頂點併成同一點（各面分別裁切的交點只差浮點捨入），再把併完退化的面拿掉。

    代表點先取沒切的面（照原本三角形的那幾面）的頂點，所以它們逐位不變；併完少於三個點或面積只剩捨入的面不留
    （它們本來就是零面積，留著會在接縫補出零面積三角形，反射命中判斷挑錯區，#1454 回頭審）。"""
    canonical: dict[Vec3, Vec3] = {}
    buckets: dict[tuple[int, int, int], list[Vec3]] = {}
    ordered = [face for face in faces if face.plain is not None] + [face for face in faces if face.plain is None]
    for face in ordered:
        for point in face.points:
            if point in canonical:
                continue
            cell = tuple(math.floor(value / tol) for value in point)
            near = [other for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                    for other in buckets.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ())
                    if math.dist(other, point) <= tol]
            canonical[point] = near[0] if near else point
            if not near:
                buckets.setdefault((cell[0], cell[1], cell[2]), []).append(point)
    result = []
    for face in faces:
        points = [canonical[point] for point in face.points]
        ring = [point for index, point in enumerate(points) if point != points[index - 1]]
        if points == list(face.points):
            result.append(face)
        elif len(ring) >= 3 and _area(ring) > tol * sum(math.dist(ring[k - 1], ring[k]) for k in range(len(ring))):
            result.append(_Face(face.layer, tuple(ring), None))
    return result


def _area(ring: Sequence[Vec3]) -> float:
    """平面多邊形面積（Newell 法向量長度的一半）。"""
    nx = ny = nz = 0.0
    for index, here in enumerate(ring):
        after = ring[(index + 1) % len(ring)]
        nx += (here[1] - after[1]) * (here[2] + after[2])
        ny += (here[2] - after[2]) * (here[0] + after[0])
        nz += (here[0] - after[0]) * (here[1] + after[1])
    return math.hypot(nx, ny, nz) / 2.0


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
