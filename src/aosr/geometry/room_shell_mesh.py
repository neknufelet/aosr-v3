"""把房間殼切成四面體網格（票 #1310，任意形狀房間第二刀：低頻有限元素接上）。

**切的是空氣。** 外殼圍出來的空間扣掉每個房內造型（天雲、凸出的板子）就是要算的那塊空氣；
造型是空氣裡的洞，它的表面跟外殼一樣是邊界。每個邊界三角形記得自己來自哪個材料圖層，
之後套阻抗靠的就是這個編號。

**怎麼切。** 焊點後的頂點、邊、三角形逐一變成 gmsh 內建幾何的點、線、平面，相鄰三角形共用
同一條線，所以整個邊界拓樸是封閉而且相合的；再用外殼一個面圈、每個造型一個面圈圍成體，
由 gmsh 切四面體。輸入的大三角形（一面牆常常只有兩個）會被切成目標大小的小三角形，
每個小三角形繼承原面的圖層。

**還沒做的：** 造型貼著外殼（凸出牆面的板子與牆共面）、造型彼此重疊或套在一起時，空氣不再是
「殼扣掉洞」，這一版不收：gmsh 可能切失敗（錯誤原樣往上拋），也可能安靜切出一張不對的網格
（例如零個四面體），所以切完一律核對空氣體積等於「外殼體積扣掉每個造型的體積」，對不上就擋。
「應有體積」用焊點後的代表點算（gmsh 拿到的就是這組點），所以兩邊理論上只差浮點誤差；容差是
「四面體數 × 焊點距離的立方」，每個四面體最多容一個焊點大小的小方塊，不另立門檻數字。這道核對只抓
整塊切錯（巢狀造型、零個四面體、造型被當成空氣），不保證抓得到單一一個很扁的四面體。
切之前整間房搬到外殼外框中心附近（切完搬回），遠座標不吃有效位數；
容差另加一項隨座標大小走的浮點捨入，只在極端尺寸時才比焊點那一項大。
點音源剛好在造型裡由求解那一層擋。

呼叫端傳入焊點距離、最高頻率、每波長格數與聲速；網格大小固定為
``聲速 / 最高頻率 / 每波長格數``，跟長方體那一支同一個定義。gmsh 錯誤不攔、不退回。

**牆上貼了材料的房間（#2167）走另一支** :func:`generate_lined_room_mesh`：貼材照真實厚度從牆面沿那面牆自己的法線
往房間裡長出來，每一層各一塊體積（空腔也自己一塊），側邊直接露在房間空氣裡，跟房間空氣共用節點。沒有體積模型的貼材
從房間裡真的挖掉，露出的前表面當那面牆的新牆面、側邊是硬的。原牆自己的構造不佔房間體積，外殼還是原牆的牆面。
沒貼材的房間照舊走 :func:`generate_room_shell_mesh`，一行都沒動，逐位不變。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass

import gmsh
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from aosr.geometry.room_shell import LayerTriangle, RoomShell, Vec3, welded_vertex_ids
from aosr.geometry.shoebox_mesh import gmsh_mesh_session


_GMSH_TRIANGLE_3_TYPE = 2
_GMSH_TETRAHEDRON_4_TYPE = 4
# 貼材網格每個四面體的品質下限（正四面體是 1、壓扁成一片是 0，算法見 :func:`tetrahedron_quality`）。
# 貼材邊角一定有薄片，切完先過 Netgen 優化；還有比這更扁的就停，不拿去算。
LINED_MESH_MIN_QUALITY = 0.01
# 外殼上被「別塊」貼材蓋住的那一片，圖層名寫成「原圖層@蓋住它的那塊貼材的圖層」。圖層名與區代號都不收這個字元。
COVERED_SEPARATOR = "@"
# 挖掉的貼材露出來的側邊（不進聲）全部歸這一個圖層。
HARD_SIDE_LAYER = COVERED_SEPARATOR
# 牆角不是剛好直角時，貼材垂直於牆的側邊跟隔壁那面牆會夾出一條楔形縫。最寬處不超過這個寬度（m，剛好等於也算）就貼到
# 隔壁牆為止、不留縫：現場不會留這種縫，網格也會被它夾出很扁的四面體（側牆只歪一兩公分的房間就會）。更寬的照實留著，側邊照樣裸露。
CORNER_GAP_M = 0.01
# 比縫寬時容許的座標捨入（m）：左右對稱的兩條縫算出來只差末位，要一起補或一起留。遠小於任何量得到的尺寸，不是放寬 1 公分。
_GAP_ROUNDING_M = 1e-9
# 一點剛好在四面體的面上時，重心座標會差一點點捨入，負到這麼多仍算在裡面。
_ON_BOUNDARY = 1e-9
# 取樣點剛好在網格邊界上時，往所在四面體的形心挪這個比例，找元素才不會因為捨入算成在外面。
_INTO_CELL = 1e-6


@dataclass(frozen=True)
class ShellMesh:
    """線性四面體網格與帶圖層編號的邊界。

    ``nodes`` (N, 3) float64；``tetrahedra`` (M, 4) int64、0 起算、一律正向；
    ``boundary_triangles`` (K, 3) int64、0 起算；``boundary_layers`` 逐列對齊，
    是 ``layer_names`` 的位置。``layer_names`` 依第一次出現的次序排，外殼在前、造型在後。
    """

    nodes: NDArray[np.float64]
    tetrahedra: NDArray[np.int64]
    boundary_triangles: NDArray[np.int64]
    boundary_layers: NDArray[np.int64]
    layer_names: tuple[str, ...]

    def volume_m3(self) -> float:
        corners = self.nodes[self.tetrahedra]
        return float(np.linalg.det(corners[:, 1:] - corners[:, :1]).sum() / 6.0)

    def layer_area_m2(self, name: str) -> float:
        index = self.layer_names.index(name)
        corners = self.nodes[self.boundary_triangles[self.boundary_layers == index]]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        return float(np.linalg.norm(cross, axis=1).sum() / 2.0)


def _local_points(triangles: Sequence[LayerTriangle], origin: NDArray[np.float64]) -> NDArray[np.float64]:
    """全部角點攤平、搬到以 ``origin`` 為原點的局部座標。"""
    return np.array([c for t in triangles for c in (t.a, t.b, t.c)], dtype=np.float64).reshape((-1, 3)) - origin


def _add_closed_surface(triangles: Sequence[LayerTriangle], weld_m: float, origin: NDArray[np.float64]) -> list[int]:
    """一個封閉網格變成共用點線的平面；回傳逐三角形對齊的面編號，退化（焊成同點）的三角形不收。"""
    ids = welded_vertex_ids(triangles, weld_m)
    points = _local_points(triangles, origin)
    point_tags = {int(i): gmsh.model.geo.addPoint(float(points[i, 0]), float(points[i, 1]), float(points[i, 2]))
                  for i in np.unique(ids)}
    line_tags: dict[tuple[int, int], int] = {}
    surfaces: list[int] = []
    for row in ids:
        if len({int(v) for v in row}) < 3:
            surfaces.append(-1)
            continue
        loop = []
        for k in range(3):
            a, b = int(row[k]), int(row[(k + 1) % 3])
            key = (min(a, b), max(a, b))
            if key not in line_tags:
                line_tags[key] = gmsh.model.geo.addLine(point_tags[key[0]], point_tags[key[1]])
            loop.append(line_tags[key] if a < b else -line_tags[key])
        surfaces.append(gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(loop)]))
    return surfaces


def _welded_volume(triangles: Sequence[LayerTriangle], weld_m: float,
                   origin: NDArray[np.float64]) -> tuple[float, float]:
    """焊點後（gmsh 實際拿到的點、同一組局部座標）的帶號體積與面積；法線朝外為正。"""
    if not triangles:
        return 0.0, 0.0
    corners = _local_points(triangles, origin)[welded_vertex_ids(triangles, weld_m)]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    volume = float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0)
    return volume, float(np.linalg.norm(cross, axis=1).sum() / 2.0)


def _sorted_nodes() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    raw_tags, raw_coordinates, _ = gmsh.model.mesh.getNodes(returnParametricCoord=False)
    tags = np.asarray(raw_tags, dtype=np.int64)
    order = np.argsort(tags, kind="stable")
    return np.asarray(raw_coordinates, dtype=np.float64).reshape((-1, 3))[order], tags[order]


def _elements(dimension: int, tag: int, element_type: int, width: int,
              sorted_tags: NDArray[np.int64]) -> NDArray[np.int64]:
    types, _, node_tags = gmsh.model.mesh.getElements(dimension, tag)
    rows = [np.asarray(nodes, dtype=np.int64).reshape((-1, width))
            for kind, nodes in zip(types, node_tags, strict=True) if int(kind) == element_type]
    raw = np.concatenate(rows) if rows else np.zeros((0, width), dtype=np.int64)
    indices = np.searchsorted(sorted_tags, raw)
    if raw.size and (int(indices.max()) >= len(sorted_tags) or not np.array_equal(sorted_tags[indices], raw)):
        raise RuntimeError("gmsh 元素指到不存在的節點")
    return np.asarray(indices, dtype=np.int64)


def _positive(nodes: NDArray[np.float64], tetrahedra: NDArray[np.int64]) -> NDArray[np.int64]:
    oriented = tetrahedra.copy()
    corners = nodes[oriented]
    negative = np.linalg.det(corners[:, 1:] - corners[:, :1]) < 0.0
    oriented[negative, 0], oriented[negative, 1] = tetrahedra[negative, 1], tetrahedra[negative, 0]
    return oriented


def generate_room_shell_mesh(
    room: RoomShell, *, weld_m: float, max_frequency_hz: float, elements_per_wavelength: int,
    sound_speed_m_s: float, random_seed: int,
) -> ShellMesh:
    """單緒、固定亂數種子切一張房間殼的空氣網格；呼叫前應先過 :func:`check_room_shell`。"""
    size = sound_speed_m_s / max_frequency_hz / elements_per_wavelength
    pieces: list[Sequence[LayerTriangle]] = [room.shell, *(solid.triangles for solid in room.solids)]
    # 整間房先搬到外殼外框的中心附近再切，切完搬回去：遠離原點的座標（例如測量座標）不讓
    # gmsh 與體積核對吃掉有效位數。同號、相差不到兩倍的浮點數相減是精確的，所以搬過去不失真。
    shell_points = _local_points(room.shell, np.zeros(3))
    origin = (shell_points.min(axis=0) + shell_points.max(axis=0)) / 2.0 if len(shell_points) else np.zeros(3)
    with gmsh_mesh_session():
        for name, value in (("General.Terminal", 0.0), ("General.NumThreads", 1.0),
                            ("Mesh.MaxNumThreads3D", 1.0), ("Mesh.RandomSeed", float(random_seed)),
                            ("Mesh.MeshSizeMin", size), ("Mesh.MeshSizeMax", size),
                            ("Mesh.MeshSizeFromPoints", 0.0), ("Mesh.MeshSizeFromCurvature", 0.0),
                            ("Mesh.MeshSizeExtendFromBoundary", 0.0)):
            gmsh.option.setNumber(name, value)
        gmsh.model.add("room_shell")
        layer_names: list[str] = []
        surface_layer: dict[int, int] = {}
        loops = []
        for triangles in pieces:
            surfaces = _add_closed_surface(triangles, weld_m, origin)
            for surface, triangle in zip(surfaces, triangles, strict=True):
                if surface < 0:
                    continue
                if triangle.layer not in layer_names:
                    layer_names.append(triangle.layer)
                surface_layer[surface] = layer_names.index(triangle.layer)
            loops.append(gmsh.model.geo.addSurfaceLoop([s for s in surfaces if s >= 0]))
        gmsh.model.geo.addVolume(loops)
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.generate(3)
        nodes, sorted_tags = _sorted_nodes()
        tetrahedra = _elements(3, -1, _GMSH_TETRAHEDRON_4_TYPE, 4, sorted_tags)
        blocks = [(_elements(2, surface, _GMSH_TRIANGLE_3_TYPE, 3, sorted_tags), layer)
                  for surface, layer in sorted(surface_layer.items())]
    measured = [_welded_volume(piece, weld_m, origin) for piece in pieces]
    expected = -measured[0][0] - sum(volume for volume, _ in measured[1:])
    actual = float(np.abs(np.linalg.det(nodes[tetrahedra][:, 1:] - nodes[tetrahedra][:, :1])).sum() / 6.0)
    # 浮點那一項：每個邊界面積元素的體積貢獻帶「最大局部座標 × 機器精度」的捨入，乘上四面體數
    # 給求和次數留餘地；搬到局部座標後它遠小於焊點那一項，只在極端尺寸時接手。
    extent = float(np.abs(nodes).max()) if len(nodes) else 0.0
    rounding = len(tetrahedra) * float(np.finfo(np.float64).eps) * extent * sum(area for _, area in measured)
    if not len(tetrahedra) or abs(actual - expected) > len(tetrahedra) * weld_m**3 + rounding:
        raise ValueError(f"切出來的空氣體積 {actual:.3f} m³ 對不上外殼扣掉造型的 {expected:.3f} m³；"
                         "造型彼此重疊、套在一起或貼著外殼，這一版的低頻網格還不支援")
    boundary = np.concatenate([block for block, _ in blocks])
    layers = np.concatenate([np.full(len(block), layer, dtype=np.int64) for block, layer in blocks])
    oriented = _positive(nodes, tetrahedra)
    return ShellMesh(nodes + origin, oriented, boundary, layers, tuple(layer_names))


@dataclass(frozen=True)
class LiningDomain:
    """一塊貼材的一層：貼在哪個圖層、由牆往房間數第幾層（0 起算）、離牆多深到多深、那面牆朝房內的單位法線與牆上的一點。"""

    layer: str
    index: int
    start_m: float
    end_m: float
    normal: Vec3
    base: Vec3


@dataclass(frozen=True)
class LinedRoomMesh:
    """牆上貼了材料的房間網格：貼材是裡面的子域，挖掉的那幾塊（``carved``）不在網格裡。

    ``tetrahedron_domain`` 逐四面體寫它屬於 ``domains`` 的第幾塊，-1 是房間空氣。``mesh.layer_names`` 是原牆圖層；
    那一片外殼前面是別塊貼材時（角落），名字是「原圖層@那塊貼材的圖層」。挖掉的貼材露出來的前表面用它貼的那個圖層名，
    側邊是 :data:`HARD_SIDE_LAYER`。``depths_m`` 是切的時候宣告的每一層外緣；整層被更厚的貼材佔走時 ``domains`` 沒有它。
    """

    mesh: ShellMesh
    domains: tuple[LiningDomain, ...]
    tetrahedron_domain: NDArray[np.int64]
    depths_m: Mapping[str, tuple[float, ...]]


@dataclass(frozen=True)
class DomainInterface:
    """某一塊貼材在某個深度的一整片介面：三角形的節點，與兩側各是 ``domains`` 的第幾塊（-1 是房間空氣）。"""

    triangles: NDArray[np.int64]
    wall_side: NDArray[np.int64]
    room_side: NDArray[np.int64]


@dataclass(frozen=True)
class _LayerFace:
    """外殼一個圖層的凸多邊形（照法線逆時針）與朝房內的單位法線。"""

    points: NDArray[np.float64]
    normal: NDArray[np.float64]


@dataclass(frozen=True)
class LiningSpace:
    """貼材在房間裡佔的空間：切網格與檢查喇叭座位都讀這一份，座標與補縫只在 :func:`lining_space` 算一次。

    座標以 ``origin``（外殼外框中心）為原點。``faces`` 是原牆，``slabs`` 是補過牆角窄縫、貼材真的從那裡長出來的多邊形。
    """

    origin: NDArray[np.float64]
    faces: dict[str, _LayerFace]
    slabs: dict[str, _LayerFace]
    depths_m: dict[str, tuple[float, ...]]


def covered_layer(layer: str) -> tuple[str, str | None]:
    """貼材網格的外殼圖層名拆成（原圖層, 蓋住它的別塊貼材的圖層）；沒被別塊蓋住的第二格是 None。"""
    name, _, owner = layer.partition(COVERED_SEPARATOR)
    return name, owner or None


def lining_priority(depths_m: Mapping[str, Sequence[float]]) -> list[str]:
    """兩塊貼材在角落搶同一塊空間時的先後：較厚的佔走，一樣厚照圖層名順序。"""
    return sorted(depths_m, key=lambda name: (-round(depths_m[name][-1], 9), name))


def _layer_faces(shell: Sequence[LayerTriangle]) -> dict[str, _LayerFace]:
    """每個圖層的三角形併回一個多邊形：相鄰三角形共用的邊方向相反、互相抵銷，剩下的繞成一圈。"""
    grouped: dict[str, list[LayerTriangle]] = {}
    for triangle in shell:
        grouped.setdefault(triangle.layer, []).append(triangle)
    faces = {}
    for layer, triangles in grouped.items():
        edges = {edge for t in triangles for edge in ((t.a, t.b), (t.b, t.c), (t.c, t.a))}
        following = {a: b for a, b in edges if (b, a) not in edges}
        start = min(following)
        ring = [start]
        while (after := following.pop(ring[-1], start)) != start:
            ring.append(after)
        if following or len(ring) < 3:
            raise ValueError(f"圖層 {layer} 不是一整片多邊形，貼材長不出來")
        points = np.asarray(ring, dtype=np.float64)
        normal = np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)
        faces[layer] = _LayerFace(_without_collinear(points), normal / np.linalg.norm(normal))
    return faces


def _without_collinear(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """拿掉落在前後兩點連線上的頂點（分區接縫補的點），只留真的轉角。"""
    scale = float(np.ptp(points, axis=0).max())
    kept = [point for index, point in enumerate(points) if np.linalg.norm(np.cross(
        point - points[index - 1], points[(index + 1) % len(points)] - points[index - 1])) > 1e-9 * scale ** 2]
    return np.asarray(kept, dtype=np.float64)


def _closed_corners(faces: Mapping[str, _LayerFace], depths_m: Mapping[str, Sequence[float]],
                    weld_m: float) -> dict[str, _LayerFace]:
    """貼材用的牆面多邊形：整條邊都落在同一面隔壁牆上、側邊到前表面跟那面牆夾出的縫不超過 :data:`CORNER_GAP_M` 的
    （直角與更尖的牆角都算）往外推過那面牆，超出房間的部分切網格時裁掉；其餘（分區的邊、夠寬的縫）跟原牆一樣。
    分區的邊兩端可以各自碰到一面不同的牆，那不是牆角。只有貼了材料的圖層。"""
    planes = [(face.points[0], face.normal) for face in faces.values()]
    grown = {}
    for layer, ends_m in depths_m.items():
        face = faces[layer]
        count = len(face.points)
        outward = np.cross(np.roll(face.points, -1, axis=0) - face.points, face.normal)
        outward /= np.linalg.norm(outward, axis=1)[:, None]

        def touches_and_nearly_closes(edge: int) -> bool:
            start, end = face.points[edge], face.points[(edge + 1) % count]
            for base, normal in planes:
                against = -float(normal @ outward[edge])  # 往外走會撞上這面牆才大於零
                if against <= 1e-9 or max(abs(float((p - base) @ normal)) for p in (start, (start + end) / 2.0, end)) > weld_m:
                    continue
                front = max(float((p + face.normal * ends_m[-1] - base) @ normal) for p in (start, end))
                if front / against <= CORNER_GAP_M + _GAP_ROUNDING_M:
                    return True
            return False

        push = np.array([2.0 * CORNER_GAP_M if touches_and_nearly_closes(edge) else 0.0 for edge in range(count)])
        moved = [face.points[i] + np.linalg.solve(np.array([outward[i - 1], outward[i], face.normal]),
                                                  np.array([push[i - 1], push[i], 0.0])) for i in range(count)]
        grown[layer] = _LayerFace(np.asarray(moved, dtype=np.float64), face.normal)
    return grown


def lining_space(room: RoomShell, depths_m: Mapping[str, Sequence[float]], *, weld_m: float) -> LiningSpace:
    """貼材佔哪裡只有這一支說了算。``depths_m`` 是圖層名對「由牆往房間每一層的外緣離牆多遠」。"""
    if room.solids:
        raise ValueError("房內有造型（天雲、板子）的房間殼還不收貼材體積")
    points = _local_points(room.shell, np.zeros(3))
    origin = np.asarray((points.min(axis=0) + points.max(axis=0)) / 2.0, dtype=np.float64)
    faces = {name: _LayerFace(face.points - origin, face.normal) for name, face in _layer_faces(room.shell).items()}
    _checked_depths(faces, depths_m)
    return LiningSpace(origin, faces, _closed_corners(faces, depths_m, weld_m),
                       {layer: tuple(float(end) for end in ends) for layer, ends in depths_m.items()})


def points_in_linings(space: LiningSpace, points: Mapping[str, Vec3], *, tol_m: float) -> list[tuple[str, str]]:
    """哪些點落在貼材的深度範圍裡（含剛好碰到貼材表面）；回（點的名字, 貼材圖層）。"""
    return [(name, layer) for name, point in points.items() for layer, ends in space.depths_m.items()
            if _in_slab(space.slabs[layer], ends[-1], np.asarray(point, dtype=np.float64) - space.origin, tol_m)]


def points_out_of_carved(space: LiningSpace, carved: Collection[str], points: NDArray[np.float64], mesh: ShellMesh, *,
                         inset_m: float) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """(N, 3) 的取樣點裡，落在挖掉的貼材裡的沿那塊貼材的法線推到前表面外 ``inset_m``（那裡才有聲壓，看起來就是換了新牆面）；
    其餘一格不動。角落重疊的地方屬於誰照 :func:`lining_priority`；推出來又落進另一塊挖掉的貼材就再推一次。

    前面沒有空氣的推不出來：相對的兩塊相碰或重疊，每次都推進對面那塊；一塊頂到對牆，推到房間外。這種點在第二個回傳值標成真
    （封死，那裡沒有聲壓），位置沒有意義。例外是剛好落在貼材側邊上的點：它貼著旁邊的空氣，取那裡的。
    推出來了、照幾何該在網格裡的點不在這裡核，真的不在就由取值那一步停下，不當成封死。本來就在房間外的點也一樣原樣交回：
    牆角的貼材為了裁切往牆外多長了一截（:func:`_closed_corners`），落在那一截裡不算封死。剛好在牆面上的算房間裡。"""
    moved, sealed = np.array(points, dtype=np.float64), np.zeros(len(points), dtype=np.bool_)
    order = lining_priority(space.depths_m)

    def carver(point: NDArray[np.float64]) -> str | None:
        owner = next((layer for layer in order if _in_slab(space.slabs[layer], space.depths_m[layer][-1], point, 0.0)), None)
        return owner if owner in carved else None

    def outside(point: NDArray[np.float64]) -> bool:
        return any(float((point - face.points[0]) @ face.normal) < -_GAP_ROUNDING_M for face in space.faces.values())

    for row, point in enumerate(moved - space.origin):
        owner = carver(point)
        if owner is None or outside(point):
            continue
        for _ in space.depths_m:
            face = space.slabs[owner]
            point = point + face.normal * (space.depths_m[owner][-1] + inset_m - float((point - face.points[0]) @ face.normal))
            owner = carver(point)
            if owner is None:
                break
        moved[row] = point + space.origin
        sealed[row] = owner is not None or outside(point)
    if sealed.any():
        inside_by = _barycentric_margin(mesh)
        for row in np.flatnonzero(sealed).tolist():
            margin = inside_by(points[row])
            cell = int(np.argmax(margin))
            if margin[cell] >= -_ON_BOUNDARY:
                centre = mesh.nodes[mesh.tetrahedra[cell]].mean(axis=0)
                moved[row], sealed[row] = points[row] + _INTO_CELL * (centre - points[row]), False
    return moved, sealed


def _barycentric_margin(mesh: ShellMesh) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """一點對每個四面體最小的那個重心座標：不小於零就在裡面。"""
    corners = mesh.nodes[mesh.tetrahedra]
    inverse = np.linalg.inv(np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2))

    def margin(point: NDArray[np.float64]) -> NDArray[np.float64]:
        weights = np.einsum("tij,tj->ti", inverse, point - corners[:, 0])
        return np.asarray(np.minimum(weights.min(axis=1), 1.0 - weights.sum(axis=1)), dtype=np.float64)

    return margin


def points_off_air(mesh: LinedRoomMesh, points: Mapping[str, Vec3]) -> dict[str, str | None]:
    """用切好的網格覆核：不在房間空氣裡的點，值是它落在哪塊貼材的圖層，不在任何四面體裡（挖掉的貼材或房間外）是 None。"""
    margin = _barycentric_margin(mesh.mesh)
    found: dict[str, str | None] = {}
    for name, point in points.items():
        holding = mesh.tetrahedron_domain[margin(np.asarray(point, dtype=np.float64)) >= -_ON_BOUNDARY]
        if not len(holding):
            found[name] = None
        elif holding.max() >= 0:
            found[name] = mesh.domains[int(holding.max())].layer
    return found


def _in_slab(face: _LayerFace, depth_m: float, point: NDArray[np.float64], tol_m: float) -> bool:
    """這一點在不在牆面多邊形沿法線長 ``depth_m`` 的那一塊裡（邊界往外讓 ``tol_m``）。"""
    offset = point - face.points
    height = float(offset[0] @ face.normal)
    sides = np.cross(face.normal, np.roll(face.points, -1, axis=0) - face.points)
    inside = np.einsum("ij,ij->i", offset, sides) / np.linalg.norm(sides, axis=1)
    return -tol_m <= height <= depth_m + tol_m and bool(np.all(inside >= -tol_m))


def tetrahedron_quality(nodes: NDArray[np.float64], tetrahedra: NDArray[np.int64]) -> NDArray[np.float64]:
    """每個四面體的品質 ``12·(3V)^(2/3) / Σ邊長²``：正四面體是 1，越扁越接近 0；反過來的（體積不為正）給 0。"""
    corners = nodes[tetrahedra]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    edges = sum(((corners[:, i] - corners[:, j]) ** 2).sum(axis=1) for i in range(4) for j in range(i))
    return np.asarray(12.0 * np.cbrt(3.0 * np.clip(volume, 0.0, None)) ** 2 / edges, dtype=np.float64)


def _plane_loop(points: NDArray[np.float64]) -> int:
    occ = gmsh.model.occ
    tags = [occ.addPoint(float(point[0]), float(point[1]), float(point[2])) for point in points]
    lines = [occ.addLine(tag, tags[(index + 1) % len(tags)]) for index, tag in enumerate(tags)]
    return int(occ.addPlaneSurface([occ.addCurveLoop(lines)]))


def _slab(face: _LayerFace, start_m: float, end_m: float) -> list[tuple[int, int]]:
    """牆面多邊形沿自己的法線，從離牆 ``start_m`` 長到 ``end_m`` 的一塊實體。"""
    base = _plane_loop(face.points + face.normal * start_m)
    dx, dy, dz = (float(value) for value in face.normal * (end_m - start_m))
    extruded = gmsh.model.occ.extrude([(2, base)], dx, dy, dz)
    return [item for item in extruded if item[0] == 3]


def _slab_box(face: _LayerFace, depth_m: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    points = np.concatenate([face.points, face.points + face.normal * depth_m])
    return points.min(axis=0), points.max(axis=0)


def _slabs_meet(faces: Mapping[str, _LayerFace], depths_m: Mapping[str, Sequence[float]], one: str, other: str,
                weld_m: float) -> bool:
    """兩塊貼材的外框盒有沒有重疊（比焊點距離多）；沒有就不必動幾何核心去切。"""
    low, high = _slab_box(faces[one], depths_m[one][-1])
    other_low, other_high = _slab_box(faces[other], depths_m[other][-1])
    return bool(np.all(np.minimum(high, other_high) - np.maximum(low, other_low) > weld_m))


def _lining_solids(space: LiningSpace, room: list[tuple[int, int]],
                   weld_m: float) -> list[tuple[tuple[int, int], LiningDomain]]:
    """每塊貼材的每一層長成實體：先讓給順位在前的（整個厚度都讓），再裁到房間裡。"""
    occ, faces, depths_m = gmsh.model.occ, space.slabs, space.depths_m
    solids: list[tuple[tuple[int, int], LiningDomain]] = []
    before: list[str] = []
    for layer in lining_priority(depths_m):
        face, start = faces[layer], 0.0
        normal, base = ((float(v[0]), float(v[1]), float(v[2])) for v in (face.normal, space.faces[layer].points[0] + space.origin))
        rivals = [other for other in before if _slabs_meet(faces, depths_m, layer, other, weld_m)]
        for index, end in enumerate(depths_m[layer]):
            piece = _slab(face, start, end)
            if rivals:
                tools = [item for other in rivals for item in _slab(faces[other], 0.0, depths_m[other][-1])]
                piece = occ.cut(piece, tools)[0]
            if piece:
                piece = occ.intersect(piece, room, removeTool=False)[0]
            solids.extend((item, LiningDomain(layer, index, start, end, normal, base)) for item in piece if item[0] == 3)
            start = end
        before.append(layer)
    return solids


def _room_solid(shell: Sequence[LayerTriangle], origin: NDArray[np.float64]) -> list[tuple[int, int]]:
    """直立牆、凸平面的房間實體：外殼頂點從上往下看的凸包，從地板長到天花。"""
    points = _local_points(shell, origin)
    low, high = float(points[:, 2].min()), float(points[:, 2].max())
    plan = np.unique(points[:, :2], axis=0)
    ring = plan[ConvexHull(plan).vertices]
    outline = _without_collinear(np.column_stack([ring, np.full(len(ring), low)]))
    extruded = gmsh.model.occ.extrude([(2, _plane_loop(outline))], 0.0, 0.0, high - low)
    return [item for item in extruded if item[0] == 3]


def _checked_depths(faces: Mapping[str, _LayerFace], depths_m: Mapping[str, Sequence[float]]) -> None:
    unknown = sorted(set(depths_m) - set(faces))
    if unknown:
        raise ValueError(f"貼材貼在房間殼裡沒有的圖層：{unknown}")
    for layer, ends in depths_m.items():
        if not len(ends) or any(not math.isfinite(end) for end in ends) or any(
                b <= a for a, b in zip((0.0, *ends), ends, strict=False)):
            raise ValueError(f"圖層 {layer} 的貼材深度必須是由牆往房間遞增的正公尺數，拿到 {tuple(ends)}")


def _mesh_options(size_m: float, random_seed: int) -> None:
    """貼材網格的 gmsh 設定，跟 :func:`generate_room_shell_mesh` 同一組：單緒、固定種子、整間同一個大小。"""
    for name, value in (("General.Terminal", 0.0), ("General.NumThreads", 1.0),
                        ("Mesh.MaxNumThreads3D", 1.0), ("Mesh.RandomSeed", float(random_seed)),
                        ("Mesh.MeshSizeMin", size_m), ("Mesh.MeshSizeMax", size_m),
                        ("Mesh.MeshSizeFromPoints", 0.0), ("Mesh.MeshSizeFromCurvature", 0.0),
                        ("Mesh.MeshSizeExtendFromBoundary", 0.0)):
        gmsh.option.setNumber(name, value)


def _mesh_lined_volumes() -> None:
    """切四面體再用 Netgen 優化；gmsh 切不出來就停（不退回別的切法），把它的原文接在看得懂的說明後面。"""
    try:
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize("Netgen")
    except Exception as exc:  # gmsh 的錯誤只有這一型
        raise ValueError(f"貼材的低頻網格切不出來：{exc}。通常是貼材的邊離別塊貼材或牆角只差一點點，請對齊或拉開") from exc


def _height_above(face: _LayerFace, surface: int) -> float:
    """一片平面的面積中心離那面牆多高。貼材的一片面，中心剛好在前表面的高度就整片都在前表面上（貼材不會更高）。"""
    return float((np.array(gmsh.model.occ.getCenterOfMass(2, surface)) - face.points[0]) @ face.normal)


def _surface_names(space: LiningSpace, owner: Mapping[int, LiningDomain], volumes: Sequence[int], carved: Collection[str],
                   wall_pieces: Mapping[int, str]) -> dict[int, str]:
    """留下來的體積（房間空氣、棉、空腔）露在外面的每一片，叫什麼圖層名。

    ``owner`` 是體積屬於哪塊貼材（沒有就是房間空氣），``wall_pieces`` 是外殼每一片屬於原牆的哪個圖層。全部照實體的
    相鄰關係判：一片面的另一側是挖掉的貼材，它不是那塊的前表面就是側邊。"""
    beside: dict[int, list[int]] = {}
    for tag in volumes:
        for _, surface in gmsh.model.getBoundary([(3, tag)], oriented=False):
            beside.setdefault(surface, []).append(tag)
    names: dict[int, str] = {}
    for surface, neighbours in sorted(beside.items()):
        gone = [tag for tag in neighbours if tag in owner and owner[tag].layer in carved]
        kept = [tag for tag in neighbours if tag not in gone]
        if len(kept) != 1:
            continue  # 兩側都留著（裡面的介面）或兩側都挖掉
        if gone:
            layer = owner[gone[0]].layer
            front = abs(_height_above(space.slabs[layer], surface) - space.depths_m[layer][-1]) < 1e-7
            names[surface] = layer if front else HARD_SIDE_LAYER
            continue
        name, lining = wall_pieces[surface], owner.get(kept[0])
        if lining is None and name in space.depths_m:
            raise ValueError(f"圖層 {name} 貼了材料，網格上它前面卻有一片是房間空氣")
        names[surface] = name if lining is None or lining.layer == name else f"{name}{COVERED_SEPARATOR}{lining.layer}"
    return names


def _read_lined_mesh(domain_of: Mapping[int, int], layer_of: Mapping[int, int]) -> tuple[
        NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """從 gmsh 讀回節點、（正向的）四面體與它屬於第幾塊、邊界三角形與它屬於第幾個圖層。"""
    nodes, sorted_tags = _sorted_nodes()
    blocks = [(_elements(3, tag, _GMSH_TETRAHEDRON_4_TYPE, 4, sorted_tags), domain) for tag, domain in domain_of.items()]
    skins = [(_elements(2, tag, _GMSH_TRIANGLE_3_TYPE, 3, sorted_tags), layer) for tag, layer in layer_of.items()]
    tetrahedra, triangles = (np.concatenate([block for block, _ in rows]) for rows in (blocks, skins))
    where, layers = (np.concatenate([np.full(len(block), index, dtype=np.int64) for block, index in rows])
                     for rows in (blocks, skins))
    # 幾何核心可能留下沒有四面體用到的節點（例如被切掉的角點）；只留用到的。
    used = np.unique(tetrahedra)
    nodes = nodes[used]
    return nodes, _positive(nodes, np.searchsorted(used, tetrahedra)), where, np.searchsorted(used, triangles), layers


def generate_lined_room_mesh(
    room: RoomShell, *, depths_m: Mapping[str, Sequence[float]], weld_m: float, max_frequency_hz: float,
    elements_per_wavelength: int, sound_speed_m_s: float, random_seed: int,
    min_quality: float = LINED_MESH_MIN_QUALITY, carved: Collection[str] = (),
) -> LinedRoomMesh:
    """直立牆的凸房間（平面描出來的房間殼）加上貼材，切成一張相合的四面體網格。

    ``depths_m`` 是圖層名對「由牆往房間每一層的外緣離牆多遠」（例：5 公分空腔加 10 公分棉是 ``(0.05, 0.15)``）。
    角落兩塊貼材搶同一塊空間時照 :func:`lining_priority`。``carved`` 是沒有體積模型、要從房間裡挖掉的那幾塊：先跟其他
    貼材一起照順位分好空間，再把它們的體積整個拿掉才切四面體，兩塊相接或跟棉相接的界線都是實體切出來的。

    切完逐項核對，對不上就停、不退回別的切法：每個四面體體積為正、品質不低於 ``min_quality``；留下的加挖掉的體積等於
    整間房，每一塊貼材的體積、每一片外殼的面積等於實體幾何的。
    """
    size = sound_speed_m_s / max_frequency_hz / elements_per_wavelength
    space = lining_space(room, depths_m, weld_m=weld_m)
    layer_names = list(space.faces)
    with gmsh_mesh_session():
        _mesh_options(size, random_seed)
        gmsh.model.add("lined_room")
        occ = gmsh.model.occ
        body = _room_solid(room.shell, space.origin)
        solids = _lining_solids(space, body, weld_m)
        outlines = [(2, _plane_loop(face.points)) for face in space.faces.values()]  # 每個原牆圖層的界線印在外殼上
        _, mapping = occ.fragment(body, [item for item, _ in solids] + outlines)
        occ.synchronize()
        volumes = sorted(tag for dimension, tag in mapping[0] if dimension == 3)
        owner: dict[int, LiningDomain] = {}
        for (_, domain), pieces in zip(solids, mapping[len(body):len(body) + len(solids)], strict=True):
            for _, tag in pieces:
                if tag in owner or tag not in volumes:
                    raise ValueError("貼材的體積彼此重疊或跑到房間外面")
                owner[tag] = domain
        if sorted(tag for _, tag in gmsh.model.getEntities(3)) != volumes:
            raise ValueError("貼材切出不屬於房間的體積")
        wall_pieces: dict[int, str] = {}
        for name, pieces in zip(layer_names, mapping[len(body) + len(solids):], strict=True):
            for _, tag in pieces:
                if wall_pieces.setdefault(tag, name) != name:
                    raise ValueError(f"外殼有一片同時屬於 {name} 與 {wall_pieces[tag]}")
        _check_wall_areas(space, wall_pieces, weld_m)
        surfaces = _surface_names(space, owner, volumes, carved, wall_pieces)
        gone = [tag for tag in volumes if tag in owner and owner[tag].layer in carved]
        kept = [tag for tag in volumes if tag not in gone]
        if not any(tag not in owner for tag in kept):
            raise ValueError("貼材把整間房都佔滿了，沒有剩下的空氣")
        domains = tuple(dict.fromkeys(domain for _, domain in solids if domain.layer not in carved))
        index_of = {tag: domains.index(owner[tag]) if tag in owner else -1 for tag in kept}
        solid_volume = np.zeros(len(domains) + 1, dtype=np.float64)  # 最後一格是房間空氣
        for tag in kept:
            solid_volume[index_of[tag]] += occ.getMass(3, tag)
        carved_volume = math.fsum(occ.getMass(3, tag) for tag in gone)
        names = tuple(dict.fromkeys(surfaces.values()))
        solid_area = {name: math.fsum(occ.getMass(2, tag) for tag, own in surfaces.items() if own == name) for name in names}
        if gone:
            occ.remove([(3, tag) for tag in gone], recursive=True)
            occ.synchronize()
        _mesh_lined_volumes()
        nodes, tetrahedra, where, triangles, layers = _read_lined_mesh(
            index_of, {tag: names.index(name) for tag, name in surfaces.items()})
    mesh = LinedRoomMesh(ShellMesh(nodes + space.origin, tetrahedra, triangles, layers, names), domains, where,
                         space.depths_m)
    _check_lined_mesh(mesh, nodes, solid_volume, solid_area, expected_m3=-_welded_volume(room.shell, weld_m, space.origin)[0],
                      carved_m3=carved_volume, weld_m=weld_m, min_quality=min_quality)
    return mesh


def _check_wall_areas(space: LiningSpace, wall_pieces: Mapping[int, str], weld_m: float) -> None:
    """外殼切碎之後，每個原牆圖層的面積還是那一面（挖掉貼材之前核，被挖掉的那幾片也在內）。"""
    for name, face in space.faces.items():
        spokes = face.points[1:] - face.points[0]
        whole = float(np.linalg.norm(np.cross(spokes[:-1], spokes[1:]).sum(axis=0))) / 2.0
        found = math.fsum(gmsh.model.occ.getMass(2, tag) for tag, own in wall_pieces.items() if own == name)
        if abs(found - whole) > (len(wall_pieces) + 1) * weld_m ** 2 + 1e-9 * whole:
            raise ValueError(f"圖層 {name} 切出來的面積 {found:.6f} m² 對不上原牆的 {whole:.6f} m²")


def _check_lined_mesh(mesh: LinedRoomMesh, nodes: NDArray[np.float64], solid_volume: NDArray[np.float64],
                      solid_area: Mapping[str, float], *, expected_m3: float, carved_m3: float, weld_m: float,
                      min_quality: float) -> None:
    """切完逐項核對：體積為正、品質、整間房（加上挖掉的）與每塊貼材的體積、每個圖層的面積。``nodes`` 是置中的節點。"""
    tetrahedra, where, domains = mesh.mesh.tetrahedra, mesh.tetrahedron_domain, mesh.domains
    quality = tetrahedron_quality(nodes, tetrahedra)
    worst = int(np.argmin(quality))
    if not quality[worst] >= min_quality:
        place = "房間空氣" if where[worst] < 0 else f"{domains[int(where[worst])].layer} 的貼材"
        x, y, z = mesh.mesh.nodes[tetrahedra[worst]].mean(axis=0)
        raise ValueError(f"貼材的低頻網格品質不夠：最扁的四面體品質 {quality[worst]:.2g}，下限 {min_quality:g}，"
                         f"在{place}、座標約 ({x:.2f}, {y:.2f}, {z:.2f})；通常是貼材的邊離別塊貼材或牆角只差一點點，"
                         "請對齊或拉開")
    corners = nodes[tetrahedra]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    tolerance = len(tetrahedra) * weld_m ** 3 + 1e-9 * expected_m3
    if abs(float(volume.sum()) + carved_m3 - expected_m3) > tolerance:
        raise ValueError(f"切出來的房間體積 {float(volume.sum()):.6f} m³ 加上挖掉的貼材 {carved_m3:.6f} m³ "
                         f"對不上外殼的 {expected_m3:.6f} m³")
    measured = np.bincount(np.where(where < 0, len(domains), where), weights=volume, minlength=len(domains) + 1)
    for index, name in enumerate([*(f"{domain.layer} 第 {domain.index + 1} 層" for domain in domains), "房間空氣"]):
        if abs(float(measured[index] - solid_volume[index])) > tolerance:
            raise ValueError(f"{name}切出來的體積 {float(measured[index]):.6f} m³ 對不上實體的 {float(solid_volume[index]):.6f} m³")
    for name, area in solid_area.items():
        found = mesh.mesh.layer_area_m2(name)
        if abs(found - area) > (len(mesh.mesh.boundary_triangles) + 1) * weld_m ** 2 + 1e-9 * area:
            raise ValueError(f"圖層 {name} 切出來的面積 {found:.6f} m² 對不上實體的 {area:.6f} m²")


def lining_interfaces(mesh: LinedRoomMesh, depths_m: Mapping[str, Sequence[float]]) -> dict[tuple[str, int], DomainInterface]:
    """每塊貼材（圖層名）在指定深度的介面，鍵是（圖層名, 第幾個深度）。深度一定是切網格時宣告過的某一層的外緣，不是就停；
    兩側都還在網格裡才算，頂在挖掉的貼材上的那幾片只有一側，不是介面。那一層整塊被更厚的貼材佔走時是空的介面。"""
    tetrahedra, where = mesh.mesh.tetrahedra, mesh.tetrahedron_domain
    sides = np.sort(np.concatenate([np.delete(tetrahedra, k, axis=1) for k in range(4)]), axis=1)
    order = np.lexsort(sides.T)
    twins = np.flatnonzero(np.all(sides[order[1:]] == sides[order[:-1]], axis=1))
    first, second = order[twins], order[twins + 1]
    one, two = where[first % len(tetrahedra)], where[second % len(tetrahedra)]
    triangles = sides[first]
    found = {}
    for layer, ends in depths_m.items():
        for index, depth in enumerate(ends):
            inner = [k for k, domain in enumerate(mesh.domains) if domain.layer == layer and domain.end_m == depth]
            if depth not in mesh.depths_m.get(layer, ()):
                raise ValueError(f"圖層 {layer} 的貼材沒有一層的外緣剛好離牆 {depth:g} m")
            if not inner:
                nothing = np.zeros(0, dtype=np.int64)
                found[layer, index] = DomainInterface(np.zeros((0, 3), dtype=np.int64), nothing, nothing)
                continue
            domain = mesh.domains[inner[0]]
            height = (mesh.mesh.nodes[triangles] - np.array(domain.base)) @ np.array(domain.normal)
            here = (one != two) & ((one == inner[0]) | (two == inner[0])) & np.all(np.abs(height - depth) < 1e-7, axis=1)
            found[layer, index] = DomainInterface(
                triangles[here], np.full(int(here.sum()), inner[0], dtype=np.int64),
                np.where(one[here] == inner[0], two[here], one[here]).astype(np.int64))
    return found
