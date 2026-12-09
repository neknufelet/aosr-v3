"""斜牆預檢的幾何上界；沿用平面引擎的最短牆與容差，不改搜尋範圍。"""
from __future__ import annotations

import math

from aosr.geometry.plan_walls import PlanLimits


def max_legal_corner_length(
    end_bounds: tuple[float, float],
    side_bounds: tuple[float, float],
    depth_bounds: tuple[float, float],
    near_insets: tuple[float, float],
    far_insets: tuple[float, float],
    width_high: float,
    limits: PlanLimits,
) -> float:
    """合法對稱房型的斜邊長上界：兩端切完後，端牆與側牆都必須至少剩引擎規定的直牆長。

    先用最寬外框與最小內推限制端腿，再用最長側牆限制側腿；這些都是上界，不拿不合法的大腿長誤擋無切角房。
    兩腿與傾角取各自最有利的值，可能高估，但不會漏掉合法斜牆；銳角仍比四組腿長端點。
    """
    end_low, end_high = end_bounds
    side_low, side_high = side_bounds
    depth_low, depth_high = depth_bounds
    near_low, near_high = near_insets
    far_low, far_high = far_insets
    end_high = min(end_high, (width_high - 2.0 * near_low - limits.min_wall_m + limits.tolerance_m) / 2.0)
    largest_tilt = max(abs(near_high - far_low), abs(near_low - far_high))
    side_high = min(side_high, math.hypot(depth_high, largest_tilt) - limits.min_wall_m + limits.tolerance_m)
    if end_high < end_low or side_high < side_low or min(end_high, side_high) <= limits.tolerance_m:
        return 0.0
    dy_max = near_high - far_low
    if dy_max >= 0.0:
        sin_tilt = 1.0 if depth_low <= 0.0 else dy_max / math.hypot(depth_low, dy_max)
    else:
        sin_tilt = -1.0 if depth_high <= 0.0 else dy_max / math.hypot(depth_high, dy_max)
    return max(
        math.sqrt(max(0.0, a * a + b * b + 2.0 * a * b * sin_tilt))
        for a in (max(end_low, limits.tolerance_m), end_high)
        for b in (max(side_low, limits.tolerance_m), side_high)
    )
