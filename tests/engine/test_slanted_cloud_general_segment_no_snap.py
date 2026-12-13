"""斜天雲零接觸帶（#1850）：通用線段遮擋與直達線不貼面，僅反射入口貼面。

#1850 接續 #1416：42bc9ec8 雖已修好直達線入口，但通用遮擋入口
``segment_blocked_by_box`` 仍對斜天雲零接觸帶端點執行單面貼面，導致起點落在底面、
寬度分量距側邊數個 ulp 的線段被貼到側邊而漏判約 5.02 公分實穿遮擋。
"""
from __future__ import annotations

import math

import pytest

from aosr.geometry.furniture import (
    FaceDirection,
    FurnitureBox,
    FurnitureFace,
    contact_margin_m,
    segment_blocked_by_box,
    segment_blocked_by_box_direct,
    segment_blocked_by_reflection,
    segment_interval,
    single_bounce_point,
)
from aosr.physics.furniture_paths import Furniture, direct_path_blockers, single_bounce_furniture_paths
from tests.engine._precision_contracts import contract_value


def _cloud(tilt: float = 5.0) -> FurnitureBox:
    return FurnitureBox(
        kind="ceiling_cloud",
        width_m=1.35,
        depth_m=1.8,
        height_m=0.05,
        bottom_center_m=(2.0, 2.0, 2.4),
        yaw_deg=90.0,
        tilt_deg=tilt,
        margin_m=0.0,
    )


def _face(box: FurnitureBox, direction: FaceDirection) -> FurnitureFace:
    return next(face for face in box.faces if face.direction == direction)


def test_1850_slanted_cloud_bottom_start_crossing_is_blocked_by_general_entry() -> None:
    """#1850 反例：起點恰在斜天雲底面、實穿約 5.02 cm，通用線段遮擋須判遮擋。"""
    box = _cloud(5.0)
    start = (2.0, 2.6749999999999994, 2.4)
    end = (2.0, 2.6750000000000003, 3.2)
    interval = segment_interval(start, end, box, shrink_m=0.0)
    assert interval is not None
    assert interval[0] == 0.0
    assert interval[1] == pytest.approx(0.0627387398464592, abs=1e-12)
    assert (interval[1] - interval[0]) * math.dist(start, end) == pytest.approx(0.05019099187716737, abs=1e-12)

    assert segment_blocked_by_box(start, end, box, margin_m=0.0) is True
    assert segment_blocked_by_box(end, start, box, margin_m=0.0) is True
    assert segment_blocked_by_box_direct(start, end, box, margin_m=0.0) is True
    assert direct_path_blockers(
        {"source": start}, {"receiver": end}, (Furniture("cloud", box),), margin_m=0.0,
    ) == {("source", "receiver"): ("cloud",)}


def test_general_and_direct_entries_do_not_snap_arbitrary_tilted_endpoints() -> None:
    """沒有反射點與反射面身分時，通用入口與直達入口一律不貼面、不放寬深內部界線。"""
    box = _cloud(5.0)
    inside = (2.0, 2.0, 2.4000000000000004)
    outside = (2.0, 2.0, 1.0)
    with pytest.raises(ValueError, match="端點.*內部"):
        segment_blocked_by_box(inside, outside, box, margin_m=0.0)
    with pytest.raises(ValueError, match="端點.*內部"):
        segment_blocked_by_box_direct(inside, outside, box, margin_m=0.0)

    bottom = _face(box, FaceDirection.BOTTOM)
    source, receiver = (0.8, 1.2, 1.0), (2.5, 2.2, 0.8)
    hit = single_bounce_point(source, receiver, bottom, margin_m=0.0)
    assert hit is not None
    with pytest.raises(ValueError, match="端點.*內部"):
        segment_blocked_by_box(source, hit, box, margin_m=0.0)
    with pytest.raises(ValueError, match="端點.*內部"):
        segment_blocked_by_box(hit, receiver, box, margin_m=0.0)


def test_reflection_entry_snaps_only_the_named_reflection_point_and_face() -> None:
    """只有帶反射點與反射面身分的遮擋入口才貼回該面；錯面、非反射點與實穿線段不吃掉。"""
    box = _cloud(5.0)
    bottom = _face(box, FaceDirection.BOTTOM)
    top = _face(box, FaceDirection.TOP)
    source, receiver = (0.8, 1.2, 1.0), (2.5, 2.2, 0.8)
    hit = single_bounce_point(source, receiver, bottom, margin_m=0.0)
    assert hit is not None

    assert segment_blocked_by_reflection(
        source, hit, box, margin_m=0.0, reflection_point=hit, reflection_face=bottom,
    ) is False
    assert segment_blocked_by_reflection(
        hit, receiver, box, margin_m=0.0, reflection_point=hit, reflection_face=bottom,
    ) is False

    with pytest.raises(ValueError, match="端點.*內部"):
        segment_blocked_by_reflection(
            hit, receiver, box, margin_m=0.0, reflection_point=hit, reflection_face=top,
        )
    with pytest.raises(ValueError, match="端點.*內部"):
        segment_blocked_by_reflection(
            hit, receiver, box, margin_m=0.0, reflection_point=source, reflection_face=bottom,
        )

    # 即便傳入底面作為反射面，起點在底面邊角實穿 5.02 cm 的線段仍不被貼到側面。
    start = (2.0, 2.6749999999999994, 2.4)
    end = (2.0, 2.6750000000000003, 3.2)
    assert segment_blocked_by_reflection(
        start, end, box, margin_m=0.0, reflection_point=start, reflection_face=bottom,
    ) is True

    kept = single_bounce_furniture_paths(source, receiver, (Furniture("cloud", box),), c=343.0, margin_m=0.0)
    assert any(item.furniture_id == "cloud" and item.face_direction == FaceDirection.BOTTOM for item in kept)


def test_formal_contact_margin_and_axis_aligned_boxes_are_preserved() -> None:
    """正常接觸帶與正放盒子不受影響。"""
    box = _cloud(5.0)
    formal_margin = contact_margin_m((6.0, 4.0, 3.0), contact_rel=contract_value("furniture_geometry_contact"))
    start = (2.0, 2.6749999999999994, 2.4)
    end = (2.0, 2.6750000000000003, 3.2)
    assert segment_blocked_by_box(start, end, box, margin_m=formal_margin) is False
    assert segment_blocked_by_box_direct(start, end, box, margin_m=formal_margin) is False

    desk = FurnitureBox(kind="desk", width_m=2.0, depth_m=2.0, height_m=0.5,
                        bottom_center_m=(2.0, 2.0, 1.0), margin_m=formal_margin)
    assert segment_blocked_by_box((0.5, 2.0, 1.25), (3.5, 2.0, 1.25), desk, margin_m=formal_margin) is True
    assert segment_blocked_by_box((0.5, 1.0, 1.25), (3.5, 1.0, 1.25), desk, margin_m=formal_margin) is False
