"""票 #1444：鏡像源在下一面牆的空氣側時，擦牆路徑仍可往下鏡射。"""
from __future__ import annotations

import numpy as np

from aosr.config.room_shell_import import RoomShellImportSettings
from aosr.geometry.room_shell import LayerTriangle, RoomShell
from aosr.geometry.shoebox import Point, Room
from aosr.physics.room_paths import image_source_paths
from aosr.physics.shell_paths import shell_path_table
from tests.engine.test_shell_lane import C, H, L, TOL, W, Corner, _faces, _shoebox_shell
from tests.engine.test_shell_lane import settings as settings


def _shoebox_grazing_path_count() -> int:
    source = Point(0.5, 2 * TOL, 1.0)
    receiver = Point(4.5, 4 * TOL, 1.0)
    paths = image_source_paths(Room(L, W, H), source, receiver, C, max_order=2)
    grazing = [
        path for path in paths
        if tuple(bounce.walls for bounce in reversed(path.bounces)) == (("x0",), ("y0",))
    ]

    return len(grazing)


def _tilt_bottom_wall(point: Corner) -> Corner:
    x, y, z = point
    return x, y - x / 4 if y == 0 else y, z


def test_shell_keeps_grazing_bounce_from_sub_tolerance_image(settings: RoomShellImportSettings) -> None:
    box = _shoebox_shell(n=1)
    shell = RoomShell("m", tuple(
        LayerTriangle(triangle.layer, _tilt_bottom_wall(triangle.a),
                      _tilt_bottom_wall(triangle.b), _tilt_bottom_wall(triangle.c))
        for triangle in box.shell
    ), (), (), ())
    faces = _faces(shell, settings)

    # 從兩個反射點反推聲源與接收點：先撞 x0，再擦過斜牆 y0。
    clearance = TOL / 4
    first = np.array((0.0, clearance, 1.0))
    second = np.array((0.5, -0.125, 1.0))
    along = second - first
    normal = np.array((1.0, 4.0, 0.0))
    outgoing = along - 2 * (along @ normal) / (normal @ normal) * normal
    source = (0.5, float(first[1] - along[1]), 1.0)
    end = second + 8 * outgoing
    receiver = (float(end[0]), float(end[1]), float(end[2]))
    image = np.array((-source[0], source[1], source[2]))
    assert 0 < image @ normal / np.linalg.norm(normal) < TOL

    paths = shell_path_table(faces, source, receiver, max_order=2, tol_m=TOL)
    grazing = [
        hits for order, layers, hits in zip(paths.order, paths.bounce_layer, paths.bounce_points)
        if order == 2 and tuple(paths.layers[index] for index in layers) == ("x0", "y0")
    ]

    assert len(grazing) == _shoebox_grazing_path_count() == 1
    assert (np.linalg.norm(grazing[0] - (first, second), axis=1) < TOL).all()
    assert grazing[0][0, 1] > 0
