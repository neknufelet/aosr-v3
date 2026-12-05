"""直接在 Rhino 畫的平面曲面、多重曲面讀成房間殼（老闆 12-05：我們給的範本 .3dm 上傳被擋，「這一版只讀網格」）。

考卷自己用 rhino3dm 畫：拿考卷房（``room_shell_test_room.3dm``）的喇叭與座位，外殼與造型全部換成直接畫的面——
六面各一塊曲面、正反故意亂放，後牆切出一塊吸音區（四塊框成 T 字接縫），一片天雲是一個方盒多重曲面。不是哪一間真的房間。"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import rhino3dm

from aosr.config.room_shell_import import RoomShellImportSettings
from aosr.geometry.rhino_room import read_rhino_room
from aosr.geometry.rhino_surfaces import orient_pieces, planar_polygons, split_at_points, triangulate, without_collinear
from aosr.geometry.room_shell import LayerTriangle, check_room_shell, signed_volume
from tests.engine.test_room_shell import TEST_ROOM, _layer_index, assert_blocked, settings as settings

Point = tuple[float, float, float]


def _quad(p00: Point, p10: Point, p01: Point, p11: Point) -> rhino3dm.NurbsSurface:
    """四個角的平面曲面（一次、不加權）；角的順序決定曲面的正面朝哪邊。"""
    surface = rhino3dm.NurbsSurface.Create(3, False, 2, 2, 2, 2)
    for (i, j), point in {(0, 0): p00, (1, 0): p10, (0, 1): p01, (1, 1): p11}.items():
        surface.Points[i, j] = rhino3dm.Point4d(*point, 1.0)
    surface.KnotsU.CreateUniformKnots(1.0)
    surface.KnotsV.CreateUniformKnots(1.0)
    return surface


def _area(triangles: tuple[LayerTriangle, ...], layer: str | None = None) -> float:
    corners = np.array([(t.a, t.b, t.c) for t in triangles if layer is None or t.layer == layer], dtype=np.float64)
    return float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2)


def _surface_room(tmp_path: Path, extra: tuple[str, rhino3dm.Brep] | None = None) -> tuple[Path, tuple[float, float, float]]:
    """考卷房換成直接畫的面；回傳檔案與房間的長寬高（照原本外殼的外框）。"""
    model = rhino3dm.File3dm.Read(str(TEST_ROOM))
    assert model is not None
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for obj in list(model.Objects):
        top = model.Layers[obj.Attributes.LayerIndex].FullPath.split("::")[0]
        if top in ("ROOM", "TREAT") and obj.Attributes.Mode == rhino3dm.ObjectMode.Normal:
            if top == "ROOM":
                box = obj.Geometry.GetBoundingBox()
                low = np.minimum(low, (box.Min.X, box.Min.Y, box.Min.Z))
                high = np.maximum(high, (box.Max.X, box.Max.Y, box.Max.Z))
            model.Objects.Delete(obj.Attributes.Id)
    (x0, y0, z0), (x1, y1, z1) = low.tolist(), high.tolist()

    def add(layer: str, geometry: rhino3dm.Surface | rhino3dm.Brep, name: str) -> None:
        attributes = rhino3dm.ObjectAttributes()
        attributes.LayerIndex = _layer_index(model, layer)
        attributes.Name = name
        if isinstance(geometry, rhino3dm.Brep):
            model.Objects.AddBrep(geometry, attributes)
        else:
            model.Objects.AddSurface(geometry, attributes)

    wall, floor, ceiling, zone = "ROOM::Wall_乳膠漆", "ROOM::Floor_木地板", "ROOM::Ceiling_石膏板", "ROOM::Wall_吸音區A"
    # 正反故意亂放：地板朝上（朝房內）、天花也朝上（朝房外）、牆一半朝內一半朝外。
    add(floor, _quad((x0, y0, z0), (x1, y0, z0), (x0, y1, z0), (x1, y1, z0)), "floor")
    add(ceiling, _quad((x0, y0, z1), (x1, y0, z1), (x0, y1, z1), (x1, y1, z1)), "ceiling")
    add(wall, _quad((x0, y0, z0), (x1, y0, z0), (x0, y0, z1), (x1, y0, z1)), "y0")
    add(wall, _quad((x0, y1, z0), (x0, y1, z1), (x1, y1, z0), (x1, y1, z1)), "y1")
    add(wall, _quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z0), (x0, y1, z1)), "x0")
    # x1 那一面中間切一塊吸音區，四周四塊框：上下兩條整面寬、左右兩塊夾在中間（T 字接縫）。
    ya, yb, za, zb = y0 + (y1 - y0) * 0.3, y0 + (y1 - y0) * 0.7, z0 + (z1 - z0) * 0.25, z0 + (z1 - z0) * 0.65
    add(wall, _quad((x1, y0, z0), (x1, y1, z0), (x1, y0, za), (x1, y1, za)), "x1 bottom")
    add(wall, _quad((x1, y0, zb), (x1, y0, z1), (x1, y1, zb), (x1, y1, z1)), "x1 top")
    add(wall, _quad((x1, y0, za), (x1, ya, za), (x1, y0, zb), (x1, ya, zb)), "x1 left")
    add(wall, _quad((x1, yb, za), (x1, yb, zb), (x1, y1, za), (x1, y1, zb)), "x1 right")
    add(zone, _quad((x1, ya, za), (x1, ya, zb), (x1, yb, za), (x1, yb, zb)), "zone A")
    # 天雲：天花下 0.3 公尺、5 公分厚的方盒（多重曲面，Rhino 存的實體一律朝外）。
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cloud = rhino3dm.Brep.CreateFromBox(rhino3dm.Box(rhino3dm.BoundingBox(cx - 0.6, cy - 0.5, z1 - 0.35, cx + 0.6, cy + 0.5, z1 - 0.3)))
    add("TREAT::Cloud_木板", cloud, "cloud")
    if extra is not None:
        add(*extra, "extra")
    path = tmp_path / "surfaces.3dm"
    assert model.Write(str(path), 8)
    return path, (x1 - x0, y1 - y0, z1 - z0)


def test_a_room_drawn_as_rhino_surfaces_reads_and_passes(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """修前：每一塊都列成「這一版只讀網格」、外殼一片都沒讀到（老闆上傳範本看到的那一頁）。
    修後：讀得到、檢查全過；外殼面積與體積照手算的盒子，正反整塊翻成朝房內，天雲朝外，吸音區照它自己的圖層。"""
    path, (lx, ly, lz) = _surface_room(tmp_path)
    room = read_rhino_room(path, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert room.unreadable == ()
    report = check_room_shell(room, settings)
    assert report.ok, report.problems
    assert math.isclose(_area(room.shell), 2 * (lx * ly + lx * lz + ly * lz), rel_tol=1e-9)
    assert math.isclose(signed_volume(room.shell), -lx * ly * lz, rel_tol=1e-9)
    zone = (ly * 0.4) * (lz * 0.4)
    assert math.isclose(_area(room.shell, "Wall_吸音區A"), zone, rel_tol=1e-9)
    cloud, = room.solids
    assert math.isclose(signed_volume(cloud.triangles), 1.2 * 1.0 * 0.05, rel_tol=1e-6)


def test_a_curved_surface_is_listed_unreadable_with_what_to_do(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    """彎曲的面這一版還是讀不了：列進「讀不了」、講怎麼轉，擋下來，不會靜靜跳過。"""
    sphere = rhino3dm.Brep.CreateFromSphere(rhino3dm.Sphere(rhino3dm.Point3d(1.0, 1.0, 1.0), 0.2))
    path, _ = _surface_room(tmp_path, ("TREAT::Cloud_木板", sphere))
    room = read_rhino_room(path, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    assert len(room.unreadable) == 1
    assert room.unreadable[0].startswith("extra（") and "彎曲" in room.unreadable[0] and "Mesh" in room.unreadable[0]
    assert_blocked(check_room_shell(room, settings), "unreadable")


def test_collinear_corners_never_make_zero_area_triangles() -> None:
    """一長邊上插了兩點（T 字接縫）的長方形：拆出來沒有零面積的三角形，面積照舊、法線都朝同一邊。
    修前（直接拿帶共線點的多邊形剪耳）拆出兩塊零面積的三角形，匯入檢查列「小於 1 平方公分的面」。"""
    rectangle = ((0.0, 4.0, 1.8), (1.5, 4.0, 1.8), (3.5, 4.0, 1.8), (5.0, 4.0, 1.8), (5.0, 4.0, 2.8), (0.0, 4.0, 2.8))
    for start in range(len(rectangle)):
        polygon = rectangle[start:] + rectangle[:start]
        triangles = split_at_points(triangulate(without_collinear(polygon, 1e-4), "w"), polygon, 1e-4)
        corners = np.array([(t.a, t.b, t.c) for t in triangles])
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        assert np.all(np.linalg.norm(normals, axis=1) > 1e-6)
        assert math.isclose(float(np.linalg.norm(normals, axis=1).sum() / 2), 5.0, rel_tol=1e-12)
        assert np.all(normals[:, 1] < 0) or np.all(normals[:, 1] > 0)
        # 插回去的兩點都在：每一條邊都對得上隔壁三塊牆的短邊。
        used = {point for triangle in triangles for point in (triangle.a, triangle.b, triangle.c)}
        assert {(1.5, 4.0, 1.8), (3.5, 4.0, 1.8)} <= used


def test_a_concave_floor_is_cut_into_triangles_inside_it() -> None:
    """L 形的地板（凹多邊形）：拆出來的三角形面積加起來等於 L 形面積，每一塊都朝同一邊（不會跨出凹角）。"""
    shape = ((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 2.0, 0.0), (2.0, 2.0, 0.0), (2.0, 3.0, 0.0), (0.0, 3.0, 0.0))
    for start, flip in itertools.product(range(len(shape)), (False, True)):
        polygon = shape[start:] + shape[:start]
        polygon = tuple(reversed(polygon)) if flip else polygon
        triangles = triangulate(polygon, "f")
        corners = np.array([(t.a, t.b, t.c) for t in triangles])
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        assert math.isclose(float(np.abs(normals[:, 2]).sum() / 2), 10.0, rel_tol=1e-12)
        assert np.all(normals[:, 2] < 0) if flip else np.all(normals[:, 2] > 0)


def test_a_trimmed_l_shaped_face_reads_as_one_polygon_facing_its_side() -> None:
    """修剪過的 L 形平面（多重曲面，外圈六條直邊）：讀成一個六邊形，頂點照面朝的方向繞；翻面之後照翻過的方向繞。"""
    corners = ((0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 3.0), (0.0, 3.0), (0.0, 0.0))
    outline = rhino3dm.PolylineCurve([rhino3dm.Point3d(x, y, 0.0) for x, y in corners])
    face = rhino3dm.Brep.CreateTrimmedPlane(rhino3dm.Plane.WorldXY(), outline)
    polygons = planar_polygons(face, 1e-4)
    assert not isinstance(polygons, str)
    polygon, = polygons
    assert len(polygon) == 6
    assert _area(triangulate(polygon, "f")) == 10.0
    normal = np.cross(np.subtract(polygon[1], polygon[0]), np.subtract(polygon[2], polygon[0]))
    assert normal[2] > 0


def test_mesh_pieces_keep_their_own_direction_even_when_a_surface_disagrees() -> None:
    """網格（SketchUp 轉出來的）照它自己的方向，不翻（Fable 審第 1 條）：兩塊網格彼此方向不一致時，
    兩塊都照原樣交出去（交給匯入檢查擋），中間直接畫的那一塊跟著第一塊翻。"""
    def tri(a: Point, b: Point, c: Point) -> LayerTriangle:
        return LayerTriangle("w", a, b, c)
    first = (tri((0, 0, 0), (1, 0, 0), (0, 1, 0)),)
    middle = (tri((1, 0, 0), (0, 1, 0), (1, 1, 0)),)  # 跟 first 同向走 (1,0,0)–(0,1,0)：要翻
    second = (tri((1, 0, 0), (2, 0, 0), (1, 1, 0)),)  # 跟翻過的 middle 同向走 (1,0,0)–(1,1,0)：不一致，但它是網格
    out = orient_pieces([first, middle, second], [True, False, True], True, 1e-4)
    assert out[0] == first and out[2] == second
    assert out[1] == (tri((1, 0, 0), (1, 1, 0), (0, 1, 0)),)
