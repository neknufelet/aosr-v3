"""讀 Rhino 標準檔（.3dm）成房間殼（票 #1299）。

**標準檔長什麼樣。** 上層圖層名固定：``ROOM`` 放外殼的面、``TREAT`` 放房內造型（每個
物件一個封閉實體）、``SPEAKER`` 與 ``SEAT`` 放喇叭與座位元件（Rhino 的 block 插入）、
``REF`` 與 ``00_NOTES`` 不讀。``ROOM`` 與 ``TREAT`` 底下一個子圖層＝一種材料，子圖層名
就是材料圖層名。元件的原點是聲學中心（喇叭）或雙耳中間（座位），元件的 +Y 軸是朝向。

**網格與平面曲面都讀。** SketchUp 轉檔出來的標準檔全部是網格；直接在 Rhino 畫的平面曲面、多重曲面、擠出物件
（每一面是平的、邊是直的、沒有洞）照 :mod:`aosr.geometry.rhino_surfaces` 讀成三角形，正反自動翻成一致（老闆 12-05：
我們給的範本自己讀不了）。彎曲的面、有洞的面讀不了，會列成「讀不了」擋下來並講怎麼轉，不會靜靜跳過。

讀檔失敗（檔案太大、不是 .3dm、讀不出來）丟 :class:`RhinoRoomError`，訊息是白話。
"""
from __future__ import annotations

import math
from pathlib import Path

import rhino3dm

from aosr.geometry.rhino_surfaces import (
    Polygon, orient_pieces, planar_polygons, split_at_points, triangulate, without_collinear,
)
from aosr.geometry.room_shell import (
    SEAT_KINDS, SPEAKER_KINDS, LayerTriangle, Placement, RoomShell, Solid, Vec3,
)

# 一個外殼或造型物件讀出來的：網格的三角形（照它自己的方向）、直接畫的平面多邊形、材料圖層。
Piece = tuple[tuple[LayerTriangle, ...], tuple[Polygon, ...], str]


SHELL_LAYER = "ROOM"
SOLID_LAYER = "TREAT"
SPEAKER_LAYER = "SPEAKER"
SEAT_LAYER = "SEAT"
UNREAD_LAYERS: tuple[str, ...] = ("REF", "00_NOTES")


class RhinoRoomError(ValueError):
    """整份檔讀不了；訊息是給人看的白話。"""


class SelfIntersectingQuadError(RhinoRoomError):
    """網格裡有自交（四個角交叉成蝴蝶結）的四邊形；讀整份檔時收進「讀不了」清單，不中止。"""


def _point(vertex: rhino3dm.Point3d) -> Vec3:
    return (float(vertex.X), float(vertex.Y), float(vertex.Z))


def _normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def _dot(first: Vec3, second: Vec3) -> float:
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]


def _same_plane(first: Vec3, second: Vec3, cos_limit: float) -> bool:
    """兩個三角形（給法線、不必單位長）朝同一邊、夾角在共平面界線內嗎；零面積的一律不算。"""
    size = math.sqrt(_dot(first, first) * _dot(second, second))
    return size > 0.0 and _dot(first, second) >= cos_limit * size


def _sub(first: Vec3, second: Vec3) -> Vec3:
    return (first[0] - second[0], first[1] - second[1], first[2] - second[2])


def mesh_triangles(mesh: rhino3dm.Mesh, layer: str, coplanar_angle_deg: float, *,
                   object_label: str | None = None) -> tuple[LayerTriangle, ...]:
    """網格的每個面拆成三角形，頂點順序保留法線方向。

    四邊形照 0-1-2、0-2-3 拆；這樣拆出來的兩塊不在同一個平面（凹在頂點 1 或 3 時一正一反、前三點共線時一塊
    零面積），另一條對角線拆出來的 0-1-3、1-2-3 卻在同一個平面（夾角在 ``coplanar_angle_deg`` 內），就改照
    後者拆。固定沿 0–2 拆，凹四邊形會多出一塊不存在的面、材料面積多算（Astra 補審 #1301-1）。

    同不同平面用夾角判、界線跟匯入檢查併平面同一格：第一版用「第四點離前三點平面的距離」配雙精度捨入量級的
    餘裕，存檔時頂點取成單精度（房間轉 20° 就有）或某一點高出 2⁻²⁸ m 就判成不共平面、照舊沿 0–2 拆，面積又多
    1 m²；前三點共線時前三點定不出平面，也走錯邊（Astra 再審 #1479 r1-1、r1-2、r2-N1）。
    兩條對角線拆出來都不在同一個平面（不共平面的屋頂）就說不清哪一條才是那個面，照舊沿 0–2 拆——換邊會把整個
    屋頂的形狀換掉（審查第二輪第 1 條：體積 5.5 變 8.0 m³）。只有 0–2 那一折超過界線、1–3 那一折在界線內的微翹
    四邊形會換邊：匯入檢查本來就把它當一個平面，換邊拆出來的才是那個平面。
    兩種拆法的法線都在共平面夾角內朝相反方向時，這個四邊形自交，丟 :class:`SelfIntersectingQuadError`
    （:func:`read_rhino_room` 把這個物件收進「讀不了」清單，匯入檢查擋下）。
    """
    cos_limit = math.cos(math.radians(coplanar_angle_deg))
    # 用雙精度取點：``Vertices[i]`` 回的是單精度，離原點遠時會差到焊點距離的量級。
    points = [_point(mesh.Vertices.Point3dAt(i)) for i in range(len(mesh.Vertices))]
    triangles = []
    for index in range(len(mesh.Faces)):
        a, b, c, d = mesh.Faces[index]
        if c == d:
            triangles.append(LayerTriangle(layer, points[a], points[b], points[c]))
            continue
        pa, pb, pc, pd = points[a], points[b], points[c], points[d]
        ac = (_normal(pa, pb, pc), _normal(pa, pc, pd))
        if not _same_plane(*ac, cos_limit):
            bd = (_normal(pa, pb, pd), _normal(pb, pc, pd))
            if _same_plane(*bd, cos_limit):
                triangles.extend((LayerTriangle(layer, pa, pb, pd), LayerTriangle(layer, pb, pc, pd)))
                continue
            if (_same_plane(ac[0], _normal(pa, pd, pc), cos_limit)
                    and _same_plane(bd[0], _normal(pb, pd, pc), cos_limit)):
                raise SelfIntersectingQuadError(f"物件「{object_label or layer}」的四邊形自交")
        triangles.extend((LayerTriangle(layer, pa, pb, pc), LayerTriangle(layer, pa, pc, pd)))
    return tuple(triangles)


def _split_layer(full_path: str) -> tuple[str, str]:
    """``ROOM::Wall_乳膠漆`` → (``ROOM``, ``Wall_乳膠漆``)；沒有子圖層時材料圖層是空字串。"""
    top, _, rest = full_path.partition("::")
    return top, rest


def _placement(model: rhino3dm.File3dm, item: rhino3dm.InstanceReference,
               kinds: tuple[str, ...]) -> Placement | None:
    definition = model.InstanceDefinitions.FindId(item.ParentIdefId)
    name = "" if definition is None else definition.Name
    kind = next((k for k in kinds if name == k or name.startswith(f"{k}_")), None)
    if kind is None:
        return None
    x = item.Xform
    return Placement(kind, (x.M03, x.M13, x.M23), (x.M01, x.M11, x.M21))


def _os_error_text(exc: OSError) -> str:
    """讀檔時作業系統拒絕的原因，換成一句白話中文（不帶作業系統的英文原文）。"""
    if isinstance(exc, FileNotFoundError):
        return "檔案不存在，請確認檔案還在、名字沒打錯"
    if isinstance(exc, PermissionError):
        return "沒有權限讀這份檔，請確認檔案的讀取權限"
    return "系統讀這份檔時出錯，請重新存檔後再試一次"


def _object_label(obj: rhino3dm.File3dmObject, full_path: str) -> str:
    return obj.Attributes.Name or full_path


def _piece_or_reason(geometry: object, material: str, coplanar_angle_deg: float, label: str,
                     weld_m: float) -> Piece | str:
    """外殼或造型圖層上的一個物件：網格拆成三角形，平面曲面、多重曲面讀成多邊形；讀不了就回一句白話原因。"""
    if isinstance(geometry, rhino3dm.Mesh):
        triangles = _mesh_or_reason(geometry, material, coplanar_angle_deg, label)
        return triangles if isinstance(triangles, str) else (triangles, (), material)
    polygons = planar_polygons(geometry, weld_m)
    return polygons if isinstance(polygons, str) else ((), polygons, material)


def assemble(pieces: list[Piece], inward: bool, weld_m: float) -> tuple[LayerTriangle, ...]:
    """一組物件（整個外殼，或一個造型）合成三角形：多邊形拆成三角形、在 T 字接縫插點，正反照相鄰一致、整塊照體積翻正。
    全部是網格時照舊，一個三角形都不動。"""
    if not any(polygons for _, polygons, _ in pieces):
        return tuple(triangle for mesh, _, _ in pieces for triangle in mesh)
    points = [point for mesh, polygons, _ in pieces
              for point in [*(p for polygon in polygons for p in polygon), *(p for t in mesh for p in (t.a, t.b, t.c))]]
    units: list[tuple[LayerTriangle, ...]] = []
    fixed: list[bool] = []
    for mesh, polygons, layer in pieces:
        if mesh:
            units.append(mesh)
            fixed.append(True)
        for polygon in polygons:
            units.append(split_at_points(triangulate(without_collinear(polygon, weld_m), layer), points, weld_m))
            fixed.append(False)
    return tuple(triangle for unit in orient_pieces(units, fixed, inward, weld_m) for triangle in unit)


def _mesh_or_reason(geometry: rhino3dm.Mesh, material: str, coplanar_angle_deg: float,
                    label: str) -> tuple[LayerTriangle, ...] | str:
    """外殼或造型圖層上的一個網格拆成三角形；讀不了就回一句白話原因（收進「讀不了」清單，一次列出）。"""
    if len(geometry.Faces) == 0:
        # 零面的網格也能存進 .3dm；拆成三角形前先記下物件，外殼或造型才不會靜靜消失。
        return "這個網格沒有面，請在 Rhino 補上網格面"
    try:
        return mesh_triangles(geometry, material, coplanar_angle_deg, object_label=label)
    except SelfIntersectingQuadError:
        # 跟其他讀不了的物件一樣收起來一次列出，不在第一個就中止（#1468 L5）。
        return "網格裡有四個角交叉成蝴蝶結的四邊形，請在 Rhino 重畫這個面"


def read_rhino_room(path: Path, max_file_bytes: int, coplanar_angle_deg: float, weld_m: float) -> RoomShell:
    """讀一份 Rhino 標準檔；讀不了的物件記進 ``skipped`` 或擋下來的說明裡。

    ``coplanar_angle_deg`` 是匯入設定的共平面夾角，四邊形拆對角線時判同不同平面用（見 :func:`mesh_triangles`）；
    ``weld_m`` 是焊點距離，直接畫的面判平不平、邊直不直、T 字接縫插點與正反一致都用它。"""
    try:
        size = path.stat().st_size
        if size > max_file_bytes:
            raise RhinoRoomError(f"檔案 {size / 1e6:.1f} MB，超過上限 {max_file_bytes / 1e6:.0f} MB")
        model = rhino3dm.File3dm.Read(str(path))
    except OSError as exc:
        # 作業系統給的錯誤說明（strerror）是英文，不接進給人看的句子；照錯誤種類各給一句中文。
        raise RhinoRoomError(f"讀不到檔案 {path.name}：{_os_error_text(exc)}") from exc
    if model is None:
        raise RhinoRoomError("讀不出這份檔，請確認是 Rhino 的 .3dm 檔")
    shell: list[Piece] = []
    solids: list[tuple[str, Piece]] = []
    speakers: list[Placement] = []
    seats: list[Placement] = []
    skipped: list[str] = []
    unreadable: list[str] = []
    for obj in model.Objects:
        if obj.Attributes.Mode == rhino3dm.ObjectMode.InstanceDefinitionObject:
            # 元件定義裡面的物件（喇叭外形、標示線）不是場景裡的東西，座標也是元件自己的局部座標。
            continue
        if obj.Attributes.ActiveSpace != rhino3dm.ActiveSpace.ModelSpace:
            # 只收模型空間：圖紙空間（出圖的版面配置）、UV 編輯器、元件編輯器裡的東西都不在房間裡，座標也不是房間的；
            # 當成主聽位或牆就錯了（Astra 補審 #1301-2）。先篩再查圖層：那些物件的圖層序號可能是 -1。
            skipped.append(f"不在模型空間裡的物件（{obj.Attributes.Name or type(obj.Geometry).__name__}）")
            continue
        full_path = model.Layers[obj.Attributes.LayerIndex].FullPath
        top, material = _split_layer(full_path)
        geometry = obj.Geometry
        if top in (SHELL_LAYER, SOLID_LAYER):
            label = _object_label(obj, full_path)
            piece = _piece_or_reason(geometry, material, coplanar_angle_deg, label, weld_m)
            if isinstance(piece, str):
                unreadable.append(f"{label}（{piece}）")
            elif top == SHELL_LAYER:
                shell.append(piece)
            else:
                solids.append((label, piece))
        elif top in (SPEAKER_LAYER, SEAT_LAYER) and isinstance(geometry, rhino3dm.InstanceReference):
            kinds = SPEAKER_KINDS if top == SPEAKER_LAYER else SEAT_KINDS
            found = _placement(model, geometry, kinds)
            if found is None:
                unreadable.append(f"{full_path} 圖層裡認不出種類的元件（元件名要用 "
                                  f"{'、'.join(kinds)} 開頭）")
            elif top == SPEAKER_LAYER:
                speakers.append(found)
            else:
                seats.append(found)
        elif top in (SPEAKER_LAYER, SEAT_LAYER):
            unreadable.append(f"{full_path} 圖層上不是元件的物件（{type(geometry).__name__}），"
                              "喇叭與座位要用元件放")
        elif top not in UNREAD_LAYERS:
            skipped.append(f"不在固定圖層裡的物件（{full_path}）")
    units = "m" if model.Settings.ModelUnitSystem == rhino3dm.UnitSystem.Meters else model.Settings.ModelUnitSystem.name
    return RoomShell(units, assemble(shell, True, weld_m),
                     tuple(Solid(label, assemble([piece], False, weld_m)) for label, piece in solids),
                     tuple(speakers), tuple(seats), tuple(skipped), tuple(unreadable))
