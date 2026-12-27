"""方案的喇叭與座位座標（#2208 K1，從 ``fem_reduced_scheme`` 抽出來的正本）：匯出算子與核位置走同一個取法。

只讀方案、交公尺座標；不驗方案、不算材料，也不碰替身。
"""
from __future__ import annotations

from aosr.geometry.shoebox import Point
from aosr.reporting.scheme import Scheme


def scheme_points(scheme: Scheme) -> tuple[dict[str, Point], dict[str, Point]]:
    """方案的喇叭與座位座標（名字 → 點，座位照座位組的順序）：匯出算子與核替身位置走同一個取法。"""
    return dict(scheme.speakers), {point.receiver_id: Point(*point.position_m) for point in scheme.receiver_set.points}
