"""#1848 房型外框極端尺寸與非有限值防線：中間座標、長度或面積不是有限值就拒收。

涵蓋 #1848 的 1e160 m 對穿案（先乘後除溢位成 inf 導致方向內積成 nan），
以及實質溢位成 inf／nan 的極端座標、跨距、面積、點距與邊界型別防線。
"""
from __future__ import annotations

import math

import pytest

from aosr.geometry.plan_walls import (
    BACK,
    FRONT,
    LEFT,
    NO_CUT,
    RIGHT,
    CornerCut,
    PlanEdge,
    PlanFrame,
    PlanLimits,
    PlanWalls,
    Shortfall,
    SideWall,
)
from aosr.geometry.shoebox import Room

LIMITS = PlanLimits(0.5, 1e-9)


@pytest.mark.parametrize(
    ("wall", "plan", "expected_remaining"),
    [
        (
            FRONT,
            PlanWalls(
                1.0,
                1e160,
                SideWall(0.0, 0.0),
                SideWall(0.0, 0.0),
                (CornerCut(1.1e160, 0.5), NO_CUT, NO_CUT, NO_CUT),
            ),
            -1e159,
        ),
        (
            BACK,
            PlanWalls(
                1.0,
                1e160,
                SideWall(0.0, 0.0),
                SideWall(0.0, 0.0),
                (NO_CUT, NO_CUT, CornerCut(1.1e160, 0.5), NO_CUT),
            ),
            -1e159,
        ),
        (
            LEFT,
            PlanWalls(
                1e160,
                1.0,
                SideWall(0.0, 0.0),
                SideWall(0.0, 0.0),
                (CornerCut(0.5, 1.1e160), NO_CUT, NO_CUT, NO_CUT),
            ),
            -1e159,
        ),
        (
            RIGHT,
            PlanWalls(
                1e160,
                1.0,
                SideWall(0.0, 0.0),
                SideWall(0.0, 0.0),
                (NO_CUT, CornerCut(0.5, 1.1e160), NO_CUT, NO_CUT),
            ),
            -1e159,
        ),
    ],
)
def test_extreme_crossed_wall_does_not_overflow_to_inf_or_nan(
    wall: str, plan: PlanWalls, expected_remaining: float
) -> None:
    """#1848：1e160 m 外框搭 1.1e160 m 切角，不能因先乘後除溢位成 inf／nan 而放行對穿牆。"""
    shortfalls = plan.shortfalls(LIMITS)
    assert [item.wall for item in shortfalls] == [wall]
    assert math.isfinite(shortfalls[0].length_m)
    assert shortfalls[0].length_m == pytest.approx(expected_remaining)
    assert math.isfinite(shortfalls[0].violation_m())
    with pytest.raises(ValueError, match="牆太短"):
        plan.edges(LIMITS)
    with pytest.raises(ValueError, match="牆太短"):
        plan.area_m2(LIMITS)
    with pytest.raises(ValueError, match="牆太短"):
        plan.room_shell(3.0, LIMITS)


def test_valid_1e160_corner_cut_produces_finite_edges_and_area() -> None:
    """合法的 1e160 m 房間加 0.5e160 m 切角，不能因中間乘積溢位把合法幾何變 inf／nan。"""
    plan = PlanWalls(
        1.0,
        1e160,
        SideWall(0.0, 0.0),
        SideWall(0.0, 0.0),
        (CornerCut(0.5e160, 0.5), NO_CUT, NO_CUT, NO_CUT),
    )
    assert plan.shortfalls(LIMITS) == ()
    edges = plan.edges(LIMITS)
    for edge in edges:
        assert math.isfinite(edge.start[0]) and math.isfinite(edge.start[1])
        assert math.isfinite(edge.end[0]) and math.isfinite(edge.end[1])
        assert math.isfinite(edge.length_m())
    area = plan.area_m2(LIMITS)
    assert math.isfinite(area)
    assert area == pytest.approx(0.875e160)


def test_nonfinite_intermediate_corner_point_is_rejected() -> None:
    """切角步長真的把頂點推過浮點上限（1e308 + 1.6e308 -> inf）時，直接拒收。"""
    plan = PlanWalls(
        1.0,
        1.5e308,
        SideWall(1e308, 0.0),
        SideWall(0.0, 0.0),
        (CornerCut(1.6e308, 0.5), NO_CUT, NO_CUT, NO_CUT),
    )
    with pytest.raises(ValueError, match="有限"):
        plan.shortfalls(LIMITS)
    with pytest.raises(ValueError, match="有限"):
        plan.edges(LIMITS)
    with pytest.raises(ValueError, match="有限"):
        plan.area_m2(LIMITS)


def test_nonfinite_span_and_dist_are_rejected() -> None:
    """極端內推使前牆跨距溢位成 -inf 或對角距離成 inf 時，直接拒收。"""
    overflow_span = PlanWalls(
        1.0,
        1e308,
        SideWall(1.5e308, 0.0),
        SideWall(1.5e308, 0.0),
        (NO_CUT, NO_CUT, NO_CUT, NO_CUT),
    )
    with pytest.raises(ValueError, match="有限"):
        overflow_span.shortfalls(LIMITS)
    with pytest.raises(ValueError, match="有限"):
        overflow_span.edges(LIMITS)

    overflow_dist = PlanWalls(
        1.5e308,
        1.5e308,
        SideWall(1.5e308, 0.0),
        SideWall(0.0, 0.0),
        (CornerCut(1.0, 1.0), NO_CUT, NO_CUT, NO_CUT),
    )
    with pytest.raises(ValueError, match="有限"):
        overflow_dist.shortfalls(LIMITS)
    with pytest.raises(ValueError, match="有限"):
        overflow_dist.edges(LIMITS)


def test_nonfinite_area_and_inside_distance_are_rejected() -> None:
    """邊長本身有限（1e200 m），但面積或點到牆距離計算溢位時，拒收不回傳 inf／nan。"""
    huge_rect = PlanWalls.rectangle(1e200, 1e200)
    assert huge_rect.shortfalls(LIMITS) == ()
    assert len(huge_rect.edges(LIMITS)) == 4
    with pytest.raises(ValueError, match="有限"):
        huge_rect.area_m2(LIMITS)
    with pytest.raises(ValueError, match="有限"):
        huge_rect.inside_distance((0.5e200, 0.5e200), LIMITS)

    normal_rect = PlanWalls.rectangle(6.0, 4.5)
    with pytest.raises(ValueError, match="有限"):
        normal_rect.inside_distance((math.nan, 1.0), LIMITS)


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_edge_shortfall_limits_and_frame_reject_nonfinite_values(bad: float) -> None:
    """PlanEdge、Shortfall、PlanLimits.too_short 與 PlanFrame 不收也不回傳非有限值。"""
    with pytest.raises(ValueError, match="有限"):
        PlanEdge(FRONT, (0.0, bad), (0.0, 1.0))
    with pytest.raises(ValueError, match="有限"):
        Shortfall(FRONT, bad, 0.5)
    with pytest.raises(ValueError, match="有限"):
        LIMITS.too_short(bad)
    frame = PlanFrame("x0", Room(6.0, 4.5, 3.0))
    with pytest.raises(ValueError, match="有限"):
        frame.to_room((bad, 1.0))
    with pytest.raises(ValueError, match="有限"):
        frame.to_plan((1.0, bad))


def test_edge_length_overflow_is_rejected() -> None:
    """端點本身有限，但相減溢位成 inf 時，length_m() 必須拒收。"""
    edge = PlanEdge(FRONT, (0.0, -1e308), (0.0, 1e308))
    with pytest.raises(ValueError, match="有限"):
        edge.length_m()
