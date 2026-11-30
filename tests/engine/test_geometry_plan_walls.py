"""第一階段房型的平面描法：外框裡每面牆可推、可轉（老闆 2026-11-30 選的描法 ②）。

答案全部手算（梯形面積公式、切角扣掉的直角三角形、斜邊長），不從被測程式反推。
最後一道把房間殼交給既有的匯入檢查與切網格那一路，確認描出來的房間拿得去算。
"""
from __future__ import annotations

import math

import pytest

from aosr.config.paths import config_path
from aosr.config.physics_constants import load_physics_constants
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry.plan_walls import (
    BACK, CEILING, CORNERS, FLOOR, FRONT, FRONT_LEFT, LEFT, RIGHT, WALLS, CornerCut, PlanFrame, PlanLimits, PlanWalls,
    SideWall,
)
from aosr.geometry.room_shell import Placement, check_room_shell, signed_volume
from aosr.geometry.room_shell_mesh import generate_room_shell_mesh
from aosr.geometry.shoebox import Room

MIN_WALL = 0.5
LIMITS = PlanLimits(MIN_WALL, 1e-9)
DEPTH, WIDTH, HEIGHT = 6.0, 4.5, 3.0


def _walls(plan: PlanWalls) -> list[str]:
    return [edge.wall for edge in plan.edges(LIMITS)]


def test_rectangle_is_the_frame() -> None:
    plan = PlanWalls.rectangle(DEPTH, WIDTH)
    assert _walls(plan) == [LEFT, BACK, RIGHT, FRONT]
    assert plan.area_m2(LIMITS) == pytest.approx(DEPTH * WIDTH)
    assert plan.shortfalls(LIMITS) == ()


def test_front_narrow_trapezoid() -> None:
    """側牆前端各推 0.6 m、後端不推：前牆 3.3 m、後牆 4.5 m，梯形面積＝深 ×（上底＋下底）／2。"""
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.6, 0.0))
    edges = {edge.wall: edge for edge in plan.edges(LIMITS)}
    assert edges[FRONT].length_m() == pytest.approx(3.3)
    assert edges[BACK].length_m() == pytest.approx(4.5)
    assert edges[LEFT].length_m() == pytest.approx(math.hypot(DEPTH, 0.6))
    assert plan.area_m2(LIMITS) == pytest.approx(DEPTH * (3.3 + 4.5) / 2)


def test_octagon_cuts_four_right_triangles() -> None:
    """外框不斜、四角各切 0.9 m × 0.9 m：八面牆，面積扣四個直角三角形，斜牆長 0.9√2。"""
    cut = CornerCut(0.9, 0.9)
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.0, 0.0), front_corner=cut, back_corner=cut)
    edges = plan.edges(LIMITS)
    assert sorted(edge.wall for edge in edges) == sorted(WALLS)
    assert plan.area_m2(LIMITS) == pytest.approx(DEPTH * WIDTH - 4 * 0.9 * 0.9 / 2)
    corner = next(edge for edge in edges if edge.wall == FRONT_LEFT)
    assert corner.length_m() == pytest.approx(0.9 * math.sqrt(2))


def test_uneven_legs_turn_the_corner_wall() -> None:
    """沿前牆 1.2、沿側牆 0.6：斜牆跟前牆夾 atan(0.6 ÷ 1.2)，不是 45°。"""
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.0, 0.0), front_corner=CornerCut(1.2, 0.6))
    corner = next(edge for edge in plan.edges(LIMITS) if edge.wall == FRONT_LEFT)
    dx, dy = corner.end[0] - corner.start[0], corner.end[1] - corner.start[1]
    assert math.degrees(math.atan2(abs(dx), abs(dy))) == pytest.approx(math.degrees(math.atan(0.6 / 1.2)))


@pytest.mark.parametrize("cut", [CornerCut(0.0, 1.5), CornerCut(1.5, 0.0), CornerCut(0.3, 0.3)])
def test_degenerate_or_too_short_corner_is_no_cut(cut: CornerCut) -> None:
    """一邊是零（斜牆躺在另一面牆上）或斜牆短於最短牆長（0.3√2 ≈ 0.42 < 0.5）：當沒切，還是長方形。"""
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.0, 0.0), front_corner=cut, back_corner=cut)
    assert _walls(plan) == [LEFT, BACK, RIGHT, FRONT]
    assert plan.area_m2(LIMITS) == pytest.approx(DEPTH * WIDTH)


def test_corner_length_is_measured_on_the_real_slanted_wall() -> None:
    """側牆前端推 1 m、後端不推，前角各切 0.5：兩條腿不垂直，真斜牆長手算約 0.763 m。

    最短牆長取 0.72：用畢氏定理會算成 0.707、當沒切；照真的兩點量要保留這一刀。
    """
    side_dir = (6.0, -1.0)
    norm = math.hypot(*side_dir)
    on_side = (0.5 * side_dir[0] / norm, 1.0 + 0.5 * side_dir[1] / norm)
    expected = math.dist((0.0, 1.5), on_side)
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(1.0, 0.0), front_corner=CornerCut(0.5, 0.5))
    corner = next(edge for edge in plan.edges(PlanLimits(0.72, 1e-9)) if edge.wall == FRONT_LEFT)
    assert corner.length_m() == pytest.approx(expected)
    assert expected == pytest.approx(0.763, abs=1e-3)


def test_eaten_front_wall_is_a_shortfall_not_a_silent_fix() -> None:
    """側牆前端各推 0.2、前角沿前牆各切 1.9：前牆剩 4.1 − 3.8 = 0.3 m，差 0.2 m 才合法。"""
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.2, 0.0), front_corner=CornerCut(1.9, 0.9))
    (short,) = plan.shortfalls(LIMITS)
    assert short.wall == FRONT
    assert short.length_m == pytest.approx(0.3)
    assert short.violation_m() == pytest.approx(0.2)
    with pytest.raises(ValueError, match="牆太短"):
        plan.edges(LIMITS)


def test_side_walls_crossing_at_the_front_is_negative_length() -> None:
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(2.5, 0.0))
    (short,) = plan.shortfalls(LIMITS)
    assert short.wall == FRONT
    assert short.length_m == pytest.approx(-0.5)
    assert short.violation_m() == pytest.approx(1.0)


def test_left_and_right_can_differ() -> None:
    """不對稱：只推左側牆前端 1 m；面積＝長方形扣掉左邊一個直角三角形。"""
    plan = PlanWalls(DEPTH, WIDTH, SideWall(1.0, 0.0), SideWall(0.0, 0.0), (CornerCut(0.0, 0.0),) * 4)
    assert plan.area_m2(LIMITS) == pytest.approx(DEPTH * WIDTH - DEPTH * 1.0 / 2)


def test_scaled_keeps_shape_and_scales_area() -> None:
    cut = CornerCut(0.9, 0.7)
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.4, 0.1), front_corner=cut, back_corner=cut)
    factor = 1.1
    assert plan.scaled(factor).area_m2(LIMITS) == pytest.approx(plan.area_m2(LIMITS) * factor**2)
    assert _walls(plan.scaled(factor)) == _walls(plan)


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf])
def test_inputs_must_be_finite_and_nonnegative(bad: float) -> None:
    with pytest.raises(ValueError):
        SideWall(bad, 0.0)
    with pytest.raises(ValueError):
        CornerCut(0.0, bad)
    with pytest.raises(ValueError):
        PlanWalls.rectangle(bad if bad != -0.1 else 0.0, WIDTH)


def test_room_shell_passes_import_check_and_meshes() -> None:
    """梯形加四角切的房間殼：過匯入檢查、體積＝−面積×高、每面牆都是一個圖層、切得出網格。"""
    cut = CornerCut(0.9, 0.9)
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.5, 0.0), front_corner=cut, back_corner=cut)
    speakers = tuple(Placement("SPK_BOOKSHELF", (0.9, WIDTH / 2 + dy, 1.1), (1.0, 0.0, 0.0)) for dy in (-1.0, 1.0))
    seat = Placement("SEAT_MAIN", (3.0, WIDTH / 2, 1.2), (-1.0, 0.0, 0.0))
    room = plan.room_shell(HEIGHT, LIMITS, speakers=speakers, seats=(seat,))
    settings = load_room_shell_import_settings(config_path("room_shell_import.toml"))
    report = check_room_shell(room, settings)
    assert report.ok, report.problems
    area = plan.area_m2(LIMITS)
    assert signed_volume(room.shell) == pytest.approx(-area * HEIGHT)
    assert {name for name, _ in report.area_by_layer} == {*WALLS, FLOOR, CEILING}
    air = load_physics_constants(config_path("physics_constants.toml"))
    mesh = generate_room_shell_mesh(room, weld_m=settings.weld_m, max_frequency_hz=80.0, elements_per_wavelength=6,
                                    sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    assert mesh.volume_m3() == pytest.approx(area * HEIGHT)
    assert set(mesh.layer_names) == {*WALLS, FLOOR, CEILING}
    # 側牆從 (0, 0.5) 斜到 (6, 0)，四個角的兩條腿都不垂直，照真的兩點量（左右對稱，只算左邊）。
    norm = math.hypot(6.0, 0.5)
    front_corner = math.dist((0.0, 0.5 + 0.9), (0.9 * 6.0 / norm, 0.5 - 0.9 * 0.5 / norm))
    back_corner = math.dist((6.0, 0.9), (6.0 - 0.9 * 6.0 / norm, 0.9 * 0.5 / norm))
    expected = {"front_left": front_corner, "front_right": front_corner,
                "back_left": back_corner, "back_right": back_corner}
    for corner in CORNERS:
        assert mesh.layer_area_m2(corner) == pytest.approx(expected[corner] * HEIGHT, rel=1e-9)


def test_corner_exactly_at_min_wall_is_cut_on_every_corner() -> None:
    """四角都切 0.3／0.4：斜牆剛好 0.5 m（浮點算出來可能是 0.4999…），四個角都要切、房間左右對稱。"""
    cut = CornerCut(0.3, 0.4)
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.0, 0.0), front_corner=cut, back_corner=cut)
    assert sorted(_walls(plan)) == sorted(WALLS)
    assert plan.area_m2(LIMITS) == pytest.approx(DEPTH * WIDTH - 4 * 0.3 * 0.4 / 2)


def test_front_wall_left_exactly_at_min_wall_is_legal() -> None:
    """側牆前端各推 0.1、前角沿前牆各切 1.9：前牆剩 4.3 − 3.8 = 0.5 m，剛好等於最短牆長，算合法。"""
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.1, 0.0), front_corner=CornerCut(1.9, 0.9))
    assert plan.shortfalls(LIMITS) == ()
    front = next(edge for edge in plan.edges(LIMITS) if edge.wall == FRONT)
    assert front.length_m() == pytest.approx(0.5)


def test_leg_within_tolerance_is_no_cut_and_leaves_no_zero_area_floor() -> None:
    """一條腿 1e-16（遠小於容差）：當沒切，地板扇形切出來的每個三角形面積都大於零。"""
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.0, 0.0), front_corner=CornerCut(1e-16, 2.0))
    assert _walls(plan) == [LEFT, BACK, RIGHT, FRONT]
    room = plan.room_shell(HEIGHT, LIMITS)
    for triangle in room.shell:
        ab = [b - a for a, b in zip(triangle.a, triangle.b, strict=True)]
        ac = [c - a for a, c in zip(triangle.a, triangle.c, strict=True)]
        cross = (ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0])
        assert math.hypot(*cross) > 0.0


def test_collapsed_front_wall_counts_the_corner_legs() -> None:
    """側牆前端各推 2.25：前牆兩端剛好碰在一起（長 0）。前角沿前牆各切 0.6 量不出斜牆，照給的腿算有切，
    前牆剩 0 − 1.2 = −1.2 m，差 1.7 m；跟前端各推 2.2499（前牆長 0.0002）時的差額一樣量級，不忽大忽小。"""
    cut = CornerCut(0.6, 0.6)
    collapsed = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(2.25, 0.0), front_corner=cut)
    nearly = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(2.2499, 0.0), front_corner=cut)
    (short,) = (item for item in collapsed.shortfalls(LIMITS) if item.wall == FRONT)
    (near,) = (item for item in nearly.shortfalls(LIMITS) if item.wall == FRONT)
    assert short.length_m == pytest.approx(-1.2)
    assert short.violation_m() == pytest.approx(1.7)
    assert near.violation_m() == pytest.approx(short.violation_m(), abs=1e-3)


@pytest.mark.parametrize(("min_wall", "tolerance"), [(0.5, 0.0), (0.5, 0.5), (0.0, 1e-9), (math.nan, 1e-9)])
def test_limits_must_be_sane(min_wall: float, tolerance: float) -> None:
    with pytest.raises(ValueError):
        PlanLimits(min_wall, tolerance)


@pytest.mark.parametrize("front", ["x0", "xL", "y0", "yL"])
def test_frame_round_trip_and_left_hand(front: str) -> None:
    """四種前牆：平面框來回換算回到原點；前牆中點落在外框那一面上；左側牆落在聆聽者左手那一面。

    聆聽者面向前牆，左手方向照擺位程式：面向 (fx, fy) 的左手是 (−fy, fx)。
    """
    room = Room(6.0, 4.5, 3.0)
    frame = PlanFrame(front, room)
    depth, width = frame.depth_width()
    for point in ((0.3, 0.7), (depth, width), (1.9, 2.2)):
        assert frame.to_plan(frame.to_room(point)) == pytest.approx(point)
    plane = {"x0": (0, 0.0), "xL": (0, room.Lx), "y0": (1, 0.0), "yL": (1, room.Ly)}
    axis, value = plane[front]
    assert frame.to_room((0.0, width / 2))[axis] == pytest.approx(value)
    facing = {"x0": (-1.0, 0.0), "xL": (1.0, 0.0), "y0": (0.0, -1.0), "yL": (0.0, 1.0)}[front]
    left_dir = (-facing[1], facing[0])
    center = frame.to_room((depth / 2, width / 2))
    on_left = frame.to_room((depth / 2, 0.0))
    assert (on_left[0] - center[0]) * left_dir[0] + (on_left[1] - center[1]) * left_dir[1] == pytest.approx(width / 2)
    left_box = frame.box_wall(LEFT)
    left_axis, left_value = plane[left_box]
    assert on_left[left_axis] == pytest.approx(left_value)
    assert frame.box_wall(FRONT) == front and frame.box_wall(FRONT_LEFT) == left_box


def test_room_shell_in_room_coordinates_keeps_volume_and_orientation() -> None:
    """前牆是 yL 的外框：頂點換到房間座標，體積照舊是 −面積×高（法線還是朝房內）。"""
    room = Room(4.5, 6.0, HEIGHT)
    cut = CornerCut(0.9, 0.9)
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.5, 0.0), front_corner=cut)
    shell = plan.room_shell(HEIGHT, LIMITS, frame=PlanFrame("yL", room))
    assert signed_volume(shell.shell) == pytest.approx(-plan.area_m2(LIMITS) * HEIGHT)
    xs = [v[0] for t in shell.shell for v in (t.a, t.b, t.c)]
    ys = [v[1] for t in shell.shell for v in (t.a, t.b, t.c)]
    assert min(xs) >= 0.0 and max(xs) <= room.Lx and min(ys) >= 0.0 and max(ys) <= room.Ly
    with pytest.raises(ValueError, match="外框"):
        plan.room_shell(HEIGHT, LIMITS, frame=PlanFrame("x0", room))


def test_inside_distance_is_signed_distance_to_nearest_wall() -> None:
    """八角（四角各切 0.9）：中心離側牆 2.25；角上斜牆外那一點是負的；側牆上那一點是零。"""
    cut = CornerCut(0.9, 0.9)
    plan = PlanWalls.symmetric(DEPTH, WIDTH, side=SideWall(0.0, 0.0), front_corner=cut, back_corner=cut)
    assert plan.inside_distance((DEPTH / 2, WIDTH / 2), LIMITS) == pytest.approx(WIDTH / 2)
    assert plan.inside_distance((0.2, 0.2), LIMITS) == pytest.approx((0.4 - 0.9) / math.sqrt(2))
    assert plan.inside_distance((3.0, 0.0), LIMITS) == pytest.approx(0.0)
