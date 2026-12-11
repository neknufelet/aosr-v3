"""#1408 房型描法的邊界：長度為零的牆、相鄰端牆、容差邊界判定（第二輪補齊同一把尺與重現案）。

每一題都先用修補前的程式跑過（紅），再拿修補後的程式跑（綠）。答案手算，不從被測程式反推。
"""
from __future__ import annotations

import pytest

from aosr.geometry.plan_walls import (
    BACK, FRONT, LEFT, NO_CUT, RIGHT, CornerCut, PlanLimits, PlanWalls, SideWall,
)

LIMITS = PlanLimits(0.5, 1e-9)


def _limits_without_validation(min_wall_m: float, tolerance_m: float) -> PlanLimits:
    """刻意繞過 ``__post_init__`` 的界線，只為了單獨釘住 ``edges()`` 自己的零長度牆防線。"""
    limits = PlanLimits.__new__(PlanLimits)
    object.__setattr__(limits, "min_wall_m", min_wall_m)
    object.__setattr__(limits, "tolerance_m", tolerance_m)
    return limits


def test_edges_rejects_a_zero_length_wall_by_itself() -> None:
    """界線若被人為繞過、``shortfalls()`` 放行，``edges()`` 仍要自己擋下長度為零的牆。"""
    limits = _limits_without_validation(0.5, 0.5)
    plan = PlanWalls.symmetric(6.0, 0.5, side=SideWall(0.25, 0.0))
    assert plan.shortfalls(limits) == ()
    with pytest.raises(ValueError, match="長度為零"):
        plan.edges(limits)


def test_front_wall_just_under_tolerance_does_not_report_a_side_wall() -> None:
    """前牆兩端只差 2⁻²⁹ 或 2⁻³⁰ m：都只該報前牆，不能跨過容差就多報左側牆。"""
    def plan_with_front(front_m: float) -> PlanWalls:
        return PlanWalls(0.5, 0.5, SideWall(0.0, 0.0), SideWall(0.5 - front_m, 0.0),
                         (CornerCut(0.01, 0.01), NO_CUT, NO_CUT, NO_CUT))

    wider = plan_with_front(2.0**-29)
    narrower = plan_with_front(2.0**-30)
    assert [item.wall for item in wider.shortfalls(LIMITS)] == [FRONT]
    assert [item.wall for item in narrower.shortfalls(LIMITS)] == [FRONT]


def _slanted_left_wall_plan(back_left_side_leg_m: float) -> PlanWalls:
    return PlanWalls(
        0.986358105296921,
        3.6338608048191157,
        SideWall(0.31280758842259804, 0.34695472271092087),
        SideWall(0.0, 0.0),
        (CornerCut(0.5, 0.19453049320909022), NO_CUT,
         CornerCut(0.5, back_left_side_leg_m), NO_CUT),
    )


def test_wall_at_the_tolerance_boundary_is_legal_by_both_measures() -> None:
    """一面左側牆剛好落在容差界線內側：``shortfalls()`` 與輸出牆段用同一把尺判合法，放大 10 倍也一樣。"""
    plan = _slanted_left_wall_plan(0.29241851288946935)
    assert plan.shortfalls(LIMITS) == ()
    left = next(edge for edge in plan.edges(LIMITS) if edge.wall == LEFT)
    assert not LIMITS.too_short(left.length_m())

    scaled_limits = PlanLimits(5.0, 1e-8)
    scaled = plan.scaled(10.0)
    assert scaled.shortfalls(scaled_limits) == ()
    scaled_left = next(edge for edge in scaled.edges(scaled_limits) if edge.wall == LEFT)
    assert not scaled_limits.too_short(scaled_left.length_m())


@pytest.mark.parametrize(
    ("tolerance_m", "back_left_side_leg_m"),
    [
        (1e-9, 0.29241851288946946),
        (1e-9, 0.29241851288947124),
        (1e-18, 0.2924185118894712),
    ],
)
def test_shortfalls_and_edges_use_the_same_ruler_near_boundary(
    tolerance_m: float, back_left_side_leg_m: float
) -> None:
    """容差邊界外側的重現值：``shortfalls()``、``edges()`` 與放大 10 倍三者必須一致擋下。"""
    limits = PlanLimits(0.5, tolerance_m)
    plan = _slanted_left_wall_plan(back_left_side_leg_m)
    assert [item.wall for item in plan.shortfalls(limits)] == [LEFT]
    with pytest.raises(ValueError, match="牆太短"):
        plan.edges(limits)

    scaled_limits = PlanLimits(limits.min_wall_m * 10.0, limits.tolerance_m * 10.0)
    scaled = plan.scaled(10.0)
    assert [item.wall for item in scaled.shortfalls(scaled_limits)] == [LEFT]
    with pytest.raises(ValueError, match="牆太短"):
        scaled.edges(scaled_limits)


@pytest.mark.parametrize(
    ("wall", "plan"),
    [
        (
            FRONT,
            PlanWalls(
                1.0, 2e-162, SideWall(0.0, 0.0), SideWall(0.0, 0.0),
                (CornerCut(2.2e-162, 0.5), NO_CUT, NO_CUT, NO_CUT),
            ),
        ),
        (
            BACK,
            PlanWalls(
                1.0, 2e-162, SideWall(0.0, 0.0), SideWall(0.0, 0.0),
                (NO_CUT, NO_CUT, CornerCut(2.2e-162, 0.5), NO_CUT),
            ),
        ),
        (
            LEFT,
            PlanWalls(
                2e-162, 1.0, SideWall(0.0, 0.0), SideWall(0.0, 0.0),
                (CornerCut(0.5, 2.2e-162), NO_CUT, NO_CUT, NO_CUT),
            ),
        ),
        (
            RIGHT,
            PlanWalls(
                2e-162, 1.0, SideWall(0.0, 0.0), SideWall(0.0, 0.0),
                (NO_CUT, CornerCut(0.5, 2.2e-162), NO_CUT, NO_CUT),
            ),
        ),
    ],
)
def test_crossed_wall_at_tiny_scale_does_not_underflow_direction(wall: str, plan: PlanWalls) -> None:
    """極小尺寸（2e-162 m）切穿對邊時，方向判定不能因乘積下溢把反向牆放行成正長度。"""
    limits = PlanLimits(1e-163, 1e-170)
    shortfalls = plan.shortfalls(limits)
    assert [item.wall for item in shortfalls] == [wall]
    assert shortfalls[0].length_m < 0.0
    with pytest.raises(ValueError, match="牆太短"):
        plan.edges(limits)
