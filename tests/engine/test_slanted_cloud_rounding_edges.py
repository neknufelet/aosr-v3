"""斜天雲（#1416）：接觸帶 0 的捨入、斜面反射點到角的邊距。

#695 複查留下的兩條邊角；正式接觸帶比這兩個尺度大很多個數量級，所以搜尋時看不到。
這裡各用一個會紅的例子釘住：反射點被嚴格內點判定吃進盒子、以及兩條邊同時超出時
只回單一條邊的距離而不是到角的距離。
"""
from __future__ import annotations

import math

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.furniture import (
    FaceDirection, FurnitureBox, FurnitureFace, contact_margin_m, point_inside_box, segment_blocked_by_box,
    segment_blocked_by_reflection, segment_interval, single_bounce_point,
)
from aosr.physics.furniture_paths import Furniture, direct_path_blockers, single_bounce_furniture_paths
from aosr.reporting.scheme import absolute_furniture
from aosr.search.placement_stability_events import (
    FurniturePath, PathAngles, _edge_distance, baseline_boundary_distances,
)
from tests.engine._placement_stability_cases import scheme
from tests.engine._precision_contracts import contract_value
from tests.engine.test_search_placement_stability_events import document, path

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
    assert segment_blocked_by_reflection(
        source, hit, box, margin_m=0.0, reflection_point=hit, reflection_face=_bottom_face(box),
    ) is False
    assert segment_blocked_by_reflection(
        hit, receiver, box, margin_m=0.0, reflection_point=hit, reflection_face=_bottom_face(box),
    ) is False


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
                        direction_angles=PathAngles(elevation_deg=-25.0), relative_direct_energy=(0.1,))
    # 修好前回 1.000e-12（只看到比較近的那一條邊）；座標回算的誤差在 0.001 pm 以下。
    assert _edge_distance(row, box) == pytest.approx(4.123105625617661e-12, abs=1e-15)


def test_axis_aligned_positive_contact_margin_preserves_origin_main_boundary() -> None:
    """正放盒與正值接觸帶不得被四個 ulp 捨入寬限放寬，結果須與 origin/main 一致。"""
    margin = contact_margin_m((6.0, 4.0, 3.0), contact_rel=contract_value("furniture_geometry_contact"))
    box = FurnitureBox(kind="desk", width_m=2.0, depth_m=2.0, height_m=0.5,
                       bottom_center_m=(2.0, 2.0, 1.0), margin_m=margin)
    inside = (1.0000000000054572, 2.0, 1.25)
    assert point_inside_box(inside, box, margin_m=margin) is True
    with pytest.raises(ValueError, match="端點.*內部"):
        segment_blocked_by_box(inside, (0.5, 2.0, 1.25), box, margin_m=margin)
    tiny_margin = math.ulp(1.0)
    assert segment_blocked_by_box((0.5, 1.0000000000000004, 1.25),
                                  (3.5, 1.0000000000000004, 1.25), box, margin_m=tiny_margin) is True


def test_axis_aligned_table_corner_distance_is_the_same_rule_as_slanted() -> None:
    """正放桌頂角外的反射點也量到角。#702 起反射點可以離板子很遠，只看較近那一條邊的延長線會把遠處說成貼邊。"""
    base = scheme()
    purpose = load_quality_targets(config_path("quality_targets.toml")).purpose(base.purpose)
    contact_rel = contract_value("furniture_geometry_contact")
    margin = contact_margin_m((base.scene.room_m.Lx, base.scene.room_m.Ly, base.scene.room_m.Lz),
                              contact_rel=contact_rel)
    item = next(entry for entry in (absolute_furniture(base) or ()) if entry.furniture_id == "table")
    desk = FurnitureBox(kind=item.kind, width_m=item.width_m, depth_m=item.depth_m, height_m=item.height_m,
                        bottom_center_m=item.bottom_center_m, yaw_deg=item.yaw_deg, tilt_deg=item.tilt_deg,
                        margin_m=margin)
    top = next(face for face in desk.faces if face.direction == FaceDirection.TOP)
    source = (3.250000000001, 5.000000000004, 1.23)
    receiver = (3.750000000001, 5.000000000004, 1.23)
    hit = single_bounce_point(source, receiver, top, margin_m=margin)
    assert hit == (3.500000000001, 5.000000000004, 0.73)
    assert math.dist(source, hit) + math.dist(hit, receiver) == 1.118033988749895
    result = document(base, {("left", "main"): (path("table", point=hit),)})
    (distance,) = baseline_boundary_distances(result, purpose=purpose, contact_rel=contact_rel)
    # 桌角在 (3.5, 5.0)：兩軸各超出約 1 pm、4 pm。以前回較近那一軸的 1.000088900582341e-12。
    assert hit[0] - 3.5 == 1.000088900582341e-12
    assert distance.edge_distance_m == pytest.approx(math.hypot(hit[0] - 3.5, hit[1] - 5.0), abs=1e-15)


def test_zero_contact_margin_direct_line_crossing_slanted_cloud_is_blocked() -> None:
    """零接觸帶的一般直達線不得貼回斜面；實穿斜天雲約 5.02 cm 時須判遮擋（對齊 origin/main）。"""
    box = _cloud(5.0)
    start = (2.0, 2.6749999999999994, 2.3999999999999995)
    end = (2.0, 2.6750000000000003, 3.2)
    interval = segment_interval(start, end, box, shrink_m=0.0)
    assert interval is not None
    assert (interval[1] - interval[0]) * math.dist(start, end) == pytest.approx(0.05019099187716737, abs=1e-12)
    assert segment_blocked_by_box(start, end, box, margin_m=0.0) is True
    assert direct_path_blockers(
        {"source": start}, {"receiver": end}, (Furniture("cloud", box),), margin_m=0.0,
    ) == {("source", "receiver"): ("cloud",)}
    formal_margin = contact_margin_m((6.0, 4.0, 3.0), contact_rel=contract_value("furniture_geometry_contact"))
    assert direct_path_blockers(
        {"source": start}, {"receiver": end}, (Furniture("cloud", box),), margin_m=formal_margin,
    ) == {("source", "receiver"): ()}


def test_tilted_zero_margin_snap_is_scoped_to_reflection_point_and_face() -> None:
    """貼面僅限正在查遮擋的反射點與該反射面；一般直達線與其他端點／家具不貼面。"""
    box = _cloud(5.0)
    # 1) 一般直達線起點落在底面內 1 ulp 時，direct_path_blockers 須與 origin/main 一致拒收（不得貼面成暢通）。
    with pytest.raises(ValueError, match="端點.*內部"):
        direct_path_blockers(
            {"source": (2.0, 2.0, 2.4000000000000004)},
            {"receiver": (2.0, 2.0, 1.0)},
            (Furniture("cloud", box),),
            margin_m=0.0,
        )
    # 2) 反射路徑的聲源端點不是反射點、另一件家具也不是反射面，入射段穿過斜天雲約 5.02 cm 仍須被擋。
    reflector = FurnitureBox(kind="ceiling_cloud", width_m=3.0, depth_m=3.0, height_m=0.05,
                             bottom_center_m=(2.0, 2.0, 4.0), yaw_deg=90.0, tilt_deg=0.0, margin_m=0.0)
    source = (2.0, 2.6749999999999994, 2.3999999999999995)
    receiver = (2.0, 2.675000000000001, 2.3999999999999995)
    paths = single_bounce_furniture_paths(
        source, receiver, (Furniture("cloud", box), Furniture("reflector", reflector)), c=343.0, margin_m=0.0,
    )
    # #702 起被擋的家具反射不刪、改照頻率減弱：斜天雲要在那條路徑的遮擋名單裡，遮擋判定本身照舊說入射段被擋。
    reflected = [item for item in paths if item.furniture_id == "reflector"]
    assert reflected and all(item.occluders == (box,) for item in reflected)
    assert all(segment_blocked_by_box(source, item.hit, box, margin_m=0.0) for item in reflected)
    # 3) 斜天雲自己的合法底部反射點仍可完成一次反射路徑，不因捨入進底面幾個 ulp 而遺失。
    kept = single_bounce_furniture_paths((0.8, 1.2, 1.0), (2.5, 2.2, 0.8), (Furniture("cloud", box),),
                                         c=343.0, margin_m=0.0)
    assert any(item.furniture_id == "cloud" and item.face_direction == FaceDirection.BOTTOM for item in kept)
