"""細算與備選共用的擺位距離（#1874）。"""
from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal

from aosr.reporting.scheme import Scheme

type PointCm = tuple[Decimal, ...]
type PlacementCm = tuple[PointCm, ...]

MIN_DISTANCE_CM = 20


def placement_cm(scheme: Scheme, *, seat_locked: bool) -> PlacementCm:
    """讀方案的房間座標，依左右聲道對應實際喇叭。"""
    speakers = {channel.role: scheme.speakers[channel.speaker_id] for channel in scheme.channel_group.channels}
    pair, = scheme.channel_group.comparisons
    points: tuple[tuple[float, float, float], ...] = (
        speakers[pair.left_role].as_tuple(), speakers[pair.right_role].as_tuple(),
    )
    if not seat_locked:
        points += (scheme.receiver_set.primary.position_m,)
    # 用座標的十進位值比公分邊界，避免 1.20 − 1.00 被二進位浮點算到 20 公分以下。
    return tuple(tuple(Decimal(str(value)) * 100 for value in point) for point in points)


def is_distinct(placement: PlacementCm, selected: Iterable[PlacementCm]) -> bool:
    """對每個已選擺位，至少有一個對應的點移動 20 公分。"""
    minimum_squared = MIN_DISTANCE_CM ** 2
    return all(
        any(sum((a - b) ** 2 for a, b in zip(point, other, strict=True)) >= minimum_squared
            for point, other in zip(placement, previous, strict=True))
        for previous in selected
    )
