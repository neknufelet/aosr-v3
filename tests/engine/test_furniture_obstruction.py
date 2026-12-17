"""手算折線遮擋；中段方向無關，另設外段控制組咬反彈點反序。

票 #702 起牆面與家具路徑不再整條刪除：中心線被擋的照列 identity，聲壓乘板邊倍率；倍率對獨立數值積分。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from aosr.geometry.furniture import FaceDirection, FurnitureBox, Vec3
from aosr.geometry.shoebox import Point, Room
from aosr.physics.furniture_paths import (
    Furniture, attenuate_room_paths, direct_path_blockers, furniture_path_amplitude, occluded_room_paths,
    single_bounce_furniture_paths,
)
from aosr.physics.room_paths import RoomPath, image_source_paths
from tests.engine._fresnel_edge_cases import integrated_occlusion
from tests.engine.test_furniture_paths import TABLE_EXAMPLE_C, table, table_path


FREQUENCIES = (125.0, 1000.0, 8000.0)


def factors(paths: tuple[RoomPath, ...], source: Vec3, receiver: Vec3, furniture: tuple[Furniture, ...]) -> np.ndarray:
    """每條路徑逐頻的家具遮擋倍率；順便核路徑一條不少、順序與身分照舊。"""
    loud = [replace(path, path_pressure=(2.0 + 0.0j,) * len(FREQUENCIES)) for path in paths]
    kept, rows = attenuate_room_paths(loud, source, receiver, furniture, FREQUENCIES, c=TABLE_EXAMPLE_C, margin_m=0.0)
    assert tuple(path.identity for path in kept) == tuple(path.identity for path in paths)
    assert [path.path_pressure for path in kept] == [tuple(2.0 * row) for row in rows]
    return rows


def by_hand(points: tuple[Vec3, ...], blocker: Furniture) -> list[float]:
    low, high = blocker.box.minimum_m, blocker.box.maximum_m
    return [integrated_occlusion(points, low, high, frequency) for frequency in FREQUENCIES]


def table_reflection(*others: Furniture) -> np.ndarray:
    """桌面反射的逐頻聲壓（絕對值）；others 是同場的其他家具。"""
    path = next(path for path in single_bounce_furniture_paths(
        (-0.6, 0.0, 1.05), (0.6, 0.0, 1.05), (table(), *others), c=TABLE_EXAMPLE_C, margin_m=0.0)
        if path.furniture_id == "table" and path.face_direction == FaceDirection.TOP)
    _, pressure = furniture_path_amplitude(path, FREQUENCIES, (4000.0,) * 3, rho_c=415.0, c=TABLE_EXAMPLE_C)
    return np.asarray(np.abs(np.asarray(pressure)), dtype=np.float64)


def second_order_wall_path() -> RoomPath:
    # 手算：S(1,1,1) → x0(0,2,1) → yL(2,4,1) → E(3,3,1)。
    # 鏡像 (-1,7,1)，身分 x0 一次、yL 一次；bounces 從 E 往 S 排。
    paths = image_source_paths(Room(4.0, 4.0, 3.0), Point(1.0, 1.0, 1.0), Point(3.0, 3.0, 1.0),
                               TABLE_EXAMPLE_C, max_order=2)
    return next(path for path in paths if path.identity == (0, -1, 1, -1, 0, 1))


def test_direct_pairs_identify_all_blocking_furniture() -> None:
    sources: dict[str, Vec3] = {"left": (-2.0, 0.0, 1.0), "right": (-2.0, 2.0, 1.0)}
    receivers: dict[str, Vec3] = {"main": (2.0, 0.0, 1.0), "surround": (2.0, 2.0, 1.0)}
    furniture = (table("b", center=(1.0, 0.0, 0.8), width=0.2, depth=0.2, height=0.4),
                 table("a", center=(-1.0, 0.0, 0.8), width=0.2, depth=0.2, height=0.4))
    got = direct_path_blockers(sources, receivers, furniture, margin_m=0.0)
    assert got == {("left", "main"): ("a", "b"), ("left", "surround"): (),
                   ("right", "main"): (), ("right", "surround"): ()}
    assert got == direct_path_blockers(sources, receivers, tuple(reversed(furniture)), margin_m=0.0)


def test_only_reflected_leg_is_blocked() -> None:
    source, receiver = (-0.6, 0.0, 1.05), (0.6, 0.0, 1.05)
    # 第二段在 x=.3 時 z=.825；第一段 x≤0，直達 z=1.05，都不穿這顆盒子。
    blocker = table("blocker", center=(0.3, 0.0, 0.775), width=0.1, depth=0.4, height=0.1)
    hit = table_path().hit
    expected = by_hand((source, hit, receiver), blocker)
    assert min(expected) < 0.7
    assert np.allclose(table_reflection(blocker) / table_reflection(), expected, rtol=0.0, atol=1e-9)
    assert direct_path_blockers({"speaker": source}, {"main": receiver}, (blocker,), margin_m=0.0) == {
        ("speaker", "main"): ()}


def test_only_incident_leg_is_blocked() -> None:
    blocker = table("blocker", center=(-0.3, 0.0, 0.775), width=0.1, depth=0.4, height=0.1)
    expected = by_hand(((-0.6, 0.0, 1.05), table_path().hit, (0.6, 0.0, 1.05)), blocker)
    assert min(expected) < 0.7
    assert np.allclose(table_reflection(blocker) / table_reflection(), expected, rtol=0.0, atol=1e-9)


def test_second_order_middle_segment_is_checked() -> None:
    path = second_order_wall_path()
    assert tuple(bounce.point for bounce in path.bounces) == ((2.0, 4.0, 1.0), (0.0, 2.0, 1.0))
    # 0.4 m 見方：中段 45° 擦過它的稜角，逐次入射合成後 8 kHz 要夠大才真的擋得到（PR #2002 起不跨段相加）。
    blocker = table("middle", center=(1.0, 3.0, 0.8), width=0.4, depth=0.4, height=0.4)
    source, receiver = (1.0, 1.0, 1.0), (3.0, 3.0, 1.0)
    assert occluded_room_paths((path,), source, receiver, (blocker,), margin_m=0.0) == (path.identity,)
    expected = by_hand((source, (0.0, 2.0, 1.0), (2.0, 4.0, 1.0), receiver), blocker)
    assert min(expected) < 0.7
    assert np.allclose(factors((path,), source, receiver, (blocker,))[0], expected, rtol=0.0, atol=1e-9)


def test_receiver_order_is_reversed_before_attaching_outer_segments() -> None:
    path = second_order_wall_path()
    # 誤用 bounces 原序時 S→(2,4) 與 (0,2)→E 都穿 (1.5,2.5)；實際三段都不穿。
    blocker = table("wrong-polyline", center=(1.5, 2.5, 0.8), width=0.2, depth=0.2, height=0.4)
    source, receiver = (1.0, 1.0, 1.0), (3.0, 3.0, 1.0)
    assert occluded_room_paths((path,), source, receiver, (blocker,), margin_m=0.0) == ()
    real, wrong = (by_hand((source, *middle, receiver), blocker) for middle in (
        ((0.0, 2.0, 1.0), (2.0, 4.0, 1.0)), ((2.0, 4.0, 1.0), (0.0, 2.0, 1.0))))
    assert max(abs(a - b) for a, b in zip(real, wrong, strict=True)) > 0.1
    assert np.allclose(factors((path,), source, receiver, (blocker,))[0], real, rtol=0.0, atol=1e-9)


def test_direct_room_path_is_listed_but_never_faded() -> None:
    """直達只有被擋就整份剔除那一種判法（direct_path_blockers），不乘板邊倍率。"""
    source, receiver = Point(1.0, 2.0, 1.0), Point(3.0, 2.0, 1.0)
    direct = next(path for path in image_source_paths(Room(4.0, 4.0, 3.0), source, receiver,
                                                      TABLE_EXAMPLE_C) if not path.bounces)
    blocker = table("solid", center=(2.0, 2.0, 0.8), width=0.2, depth=0.2, height=0.4)
    points = source.as_tuple(), receiver.as_tuple()
    assert occluded_room_paths((direct,), *points, (blocker,), margin_m=0.0) == (direct.identity,)
    assert np.all(factors((direct,), *points, (blocker,)) == 1.0)
    assert direct_path_blockers({"s": points[0]}, {"e": points[1]}, (blocker,), margin_m=0.0) == {("s", "e"): ("solid",)}


def test_cloud_flush_ceiling_contact_is_clear_but_penetration_blocks() -> None:
    cloud = Furniture("cloud", FurnitureBox(kind="ceiling_cloud", bottom_center_m=(2.0, 2.0, 2.8),
                                            width_m=0.4, depth_m=0.4, height_m=0.2, margin_m=0.0))
    # 面上接觸不擋；頂面端點往下穿實體則擋，不能把整件反射家具跳過。
    assert direct_path_blockers({"speaker": (1.0, 2.0, 3.0)}, {"hit": (2.0, 2.0, 3.0)},
                                (cloud,), margin_m=0.0) == {("speaker", "hit"): ()}
    assert direct_path_blockers({"hit": (2.0, 2.0, 3.0)}, {"main": (3.0, 2.0, 2.0)},
                                (cloud,), margin_m=0.0) == {("hit", "main"): ("cloud",)}
    source, receiver = Point(1.0, 2.0, 2.0), Point(3.0, 2.0, 2.0)
    ceiling = next(path for path in image_source_paths(Room(4.0, 4.0, 3.0), source, receiver,
                                                       TABLE_EXAMPLE_C) if path.identity == (0, 1, 0, 1, 1, -1))
    assert ceiling.bounces[0].point == (2.0, 2.0, 3.0)
    points = source.as_tuple(), receiver.as_tuple()
    assert occluded_room_paths((ceiling,), *points, (cloud,), margin_m=0.0) == (ceiling.identity,)
    assert factors((ceiling,), *points, (cloud,))[0][-1] < 0.5


def _first_order_scene() -> tuple[tuple[RoomPath, ...], Vec3, Vec3]:
    source, receiver = Point(1.0, 2.0, 1.0), Point(3.0, 2.0, 1.0)
    paths = tuple(image_source_paths(Room(4.0, 4.0, 3.0), source, receiver, TABLE_EXAMPLE_C))
    return paths, source.as_tuple(), receiver.as_tuple()


def _walls(path: RoomPath) -> tuple[str, ...]:
    return tuple(wall for bounce in path.bounces for wall in bounce.walls)


@pytest.mark.parametrize("extra", [(), ("a-far",), ("z-far",), ("a-far", "z-far")])
def test_exactly_the_hand_computed_paths_are_occluded_with_several_pieces(extra: tuple[str, ...]) -> None:
    # 手算：實心塊 x、y∈[1.9,2.1]、z∈[0.8,1.2] 擋直達 S→E、x0 一階的第二段 (0,2,1)→E、
    # xL 一階的第一段 S→(4,2,1)；地板、天花板、y0、yL 一階都繞過它。遠處那件不擋任何一條，
    # 代號排在實心塊前面或後面都一樣（只查第一件或最後一件會漏判）。
    paths, source, receiver = _first_order_scene()
    solid = table("solid", center=(2.0, 2.0, 0.8), width=0.2, depth=0.2, height=0.4)
    far = tuple(table(name, center=(3.5, 3.5, 0.1), width=0.2, depth=0.2, height=0.2) for name in extra)
    blocked = occluded_room_paths(paths, source, receiver, (*far, solid), margin_m=0.0)
    expected_blocked = tuple(path.identity for path in paths if _walls(path) in ((), ("x0",), ("xL",)))
    assert {_walls(path) for path in paths if path.identity in expected_blocked} == {(), ("x0",), ("xL",)}
    assert blocked == expected_blocked
    # 幾件一起的倍率是各件相乘，跟代號排序無關；被擋的牆面路徑高頻都變弱。
    together = factors(paths, source, receiver, (*far, solid))
    alone = [factors(paths, source, receiver, (item,)) for item in (*far, solid)]
    assert np.allclose(together, np.prod(alone, axis=0), rtol=1e-12, atol=0.0)
    for path, row in zip(paths, alone[-1], strict=True):
        if path.order > 0 and path.identity in expected_blocked:
            assert row[-1] < 0.9


@pytest.mark.parametrize(("blocker_x", "blocked_leg"), [(1.5, "source-to-ceiling"), (2.5, "ceiling-to-receiver")])
def test_each_outer_segment_of_a_wall_path_is_checked(blocker_x: float, blocked_leg: str) -> None:
    # 天花板一階：S(1,2,1)→(2,2,3)→E(3,2,1)。x=1.5 只在第一段（z=2）、x=2.5 只在第二段（z=2）。
    paths, source, receiver = _first_order_scene()
    ceiling = next(path for path in paths if _walls(path) == ("ceiling",))
    direct = next(path for path in paths if not path.bounces)
    assert ceiling.bounces[0].point == (2.0, 2.0, 3.0), blocked_leg
    # 0.4 m 見方（z 1.8～2.2）：只在那一段上；逐次入射合成後要夠大才真的擋得到（PR #2002 起不跨段相加）。
    blocker = table("small", center=(blocker_x, 2.0, 1.8), width=0.4, depth=0.4, height=0.4)
    assert occluded_room_paths((direct, ceiling), source, receiver, (blocker,), margin_m=0.0) == (ceiling.identity,)
    expected = by_hand((source, (2.0, 2.0, 3.0), receiver), blocker)
    rows = factors((direct, ceiling), source, receiver, (blocker,))
    assert np.all(rows[0] == 1.0) and min(expected) < 0.75
    assert np.allclose(rows[1], expected, rtol=0.0, atol=1e-9)


# 呼叫端給的接觸界線要真的傳進每一個遮擋入口：線段只穿進盒頂半份界線不擋、一份半就擋。
# 界線取 2^-30，座標 0.5＋0.5＋f·m 都能精確表示。
_MARGIN = 2.0**-30


def _block_under(x: float, y: float, depth_factor: float) -> Furniture:
    return table("grazed", center=(x, y, 0.5), width=0.2, depth=0.2, height=0.5 + depth_factor * _MARGIN)


@pytest.mark.parametrize(("depth_factor", "blocked"), [(0.5, False), (1.5, True)])
def test_direct_check_uses_callers_margin(depth_factor: float, blocked: bool) -> None:
    got = direct_path_blockers({"s": (1.0, 2.0, 1.0)}, {"e": (3.0, 2.0, 1.0)},
                               (_block_under(2.0, 2.0, depth_factor),), margin_m=_MARGIN)
    assert got == {("s", "e"): ("grazed",) if blocked else ()}


@pytest.mark.parametrize(("depth_factor", "blocked"), [(0.5, False), (1.5, True)])
def test_wall_path_listing_uses_callers_margin(depth_factor: float, blocked: bool) -> None:
    paths, source, receiver = _first_order_scene()
    direct = next(path for path in paths if not path.bounces)
    listed = occluded_room_paths((direct,), source, receiver, (_block_under(2.0, 2.0, depth_factor),),
                                 margin_m=_MARGIN)
    assert listed == ((direct.identity,) if blocked else ())


@pytest.mark.parametrize("leg_y", [1.5, 2.5])
def test_furniture_path_legs_do_not_switch_at_the_margin(leg_y: float) -> None:
    # 側面反射：S(4,1,1)→+x 面 (2,2,1)→E(4,3,1)，兩段都水平在 z=1。x=3 時入射段在 y=1.5、
    # 反射段在 y=2.5；擦邊塊放在其中一段底下，只碰那一段。半份界線與一份半之間以前整條開關，現在連續。
    side = Furniture("side", FurnitureBox(kind="desk", width_m=1.0, depth_m=2.0, height_m=1.0,
                                          bottom_center_m=(1.5, 2.0, 0.5), margin_m=0.0))
    rows = []
    for others in ((), (_block_under(3.0, leg_y, 0.5),), (_block_under(3.0, leg_y, 1.5),)):
        path = next(path for path in single_bounce_furniture_paths(
            (4.0, 1.0, 1.0), (4.0, 3.0, 1.0), (side, *others), c=TABLE_EXAMPLE_C, margin_m=_MARGIN)
            if path.furniture_id == "side" and path.hit == (2.0, 2.0, 1.0))
        _, pressure = furniture_path_amplitude(path, FREQUENCIES, (4000.0,) * 3, rho_c=415.0, c=TABLE_EXAMPLE_C)
        rows.append(np.abs(np.asarray(pressure)))
    clear, half, deeper = rows
    assert np.allclose(half, deeper, rtol=1e-6, atol=0.0)
    assert float(np.max(np.abs(half / clear - 1.0))) > 0.05  # 擦邊塊真的有影響


def test_no_furniture_leaves_wall_paths_and_pairs_alone() -> None:
    source, receiver = Point(1.0, 1.0, 1.0), Point(3.0, 3.0, 1.0)
    paths = tuple(replace(path, path_pressure=(2.0 + 1.0j,) * len(FREQUENCIES)) for path in image_source_paths(
        Room(4.0, 4.0, 3.0), source, receiver, TABLE_EXAMPLE_C, max_order=2))
    kept, rows = attenuate_room_paths(paths, source.as_tuple(), receiver.as_tuple(), (), FREQUENCIES,
                                      c=TABLE_EXAMPLE_C, margin_m=0.0)
    assert tuple(kept) == paths and np.all(rows == 1.0)
    assert occluded_room_paths(paths, source.as_tuple(), receiver.as_tuple(), (), margin_m=0.0) == ()
    assert direct_path_blockers({"speaker": source.as_tuple()}, {"main": receiver.as_tuple()}, (), margin_m=0.0) == {
        ("speaker", "main"): ()}
