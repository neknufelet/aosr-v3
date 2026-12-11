"""斜天雲（#1416）：接觸帶 0 的捨入、斜面反射點到角的邊距。

#695 複查留下的兩條邊角；正式接觸帶比這兩個尺度大很多個數量級，所以搜尋時看不到。
這裡各用一個會紅的例子釘住：反射點被嚴格內點判定吃進盒子、以及兩條邊同時超出時
只回單一條邊的距離而不是到角的距離。
"""
from __future__ import annotations

import pytest

from aosr.geometry.furniture import (
    FaceDirection, FurnitureBox, FurnitureFace, point_inside_box, segment_blocked_by_box, single_bounce_point,
)
from aosr.search.placement_stability_events import FurniturePath, PathAngles, _edge_distance

# 與 test_cloud_tilt.py 同一顆參考天雲：6×4×3 房、yaw 90（本地 +深度＝房間 −x）。
def _cloud(tilt: float) -> FurnitureBox:
    return FurnitureBox(kind="ceiling_cloud", width_m=1.35, depth_m=1.8, height_m=0.05,
                        bottom_center_m=(2.0, 2.0, 2.4), yaw_deg=90.0, tilt_deg=tilt, margin_m=0.0)


def _bottom_face(box: FurnitureBox) -> FurnitureFace:
    return next(face for face in box.faces if face.direction == FaceDirection.BOTTOM)


def test_zero_contact_margin_does_not_swallow_its_own_reflection_point() -> None:
    """margin=0 時斜面反射點會捨入進盒子幾個 ulp；它仍在面上，不得判成盒內或遮擋。"""
    box = _cloud(5.0)
    source, receiver = (0.8, 1.2, 1.0), (2.5, 2.2, 0.8)
    hit = single_bounce_point(source, receiver, _bottom_face(box), margin_m=0.0)
    assert hit is not None
    # 修好前這個點在本地高度軸上比底面高 9.7e-17 公尺，嚴格內點判定會說它在盒子裡。
    assert point_inside_box(hit, box, margin_m=0.0) is False
    assert segment_blocked_by_box(source, hit, box, margin_m=0.0) is False
    assert segment_blocked_by_box(hit, receiver, box, margin_m=0.0) is False


def test_slanted_reflection_point_beyond_two_edges_uses_the_corner_distance() -> None:
    """同時超出兩條相鄰邊 1 pm、4 pm：到角是 √(1²+4²)=4.123 pm，不是單邊的 1 pm。"""
    box = _cloud(12.0)
    face = _bottom_face(box)
    first, second = face.edge_units
    center = face.center_m
    along_width = face.edge_lengths_m[0] / 2.0 + 1e-12
    along_depth = face.edge_lengths_m[1] / 2.0 + 4e-12
    point = (center[0] + along_width * first[0] + along_depth * second[0],
             center[1] + along_width * first[1] + along_depth * second[1],
             center[2] + along_width * first[2] + along_depth * second[2])
    row = FurniturePath(wall_sequence=("furniture",), furniture_id="cloud",
                        furniture_face=FaceDirection.BOTTOM, reflection_point_m=point,
                        direction_angles=PathAngles(elevation_deg=-25.0))
    # 修好前回 1.000e-12（只看到比較近的那一條邊）；座標回算的誤差在 0.001 pm 以下。
    assert _edge_distance(row, box) == pytest.approx(4.123105625617661e-12, abs=1e-15)
