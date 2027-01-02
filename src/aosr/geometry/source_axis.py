"""聲源模型種類、版本與喇叭軸線（#2000 從 :mod:`aosr.physics.source_directivity` 搬出；#2206 第二批下移到幾何，那一支不再轉手）。

報表輸入關只要種類名、版本字與「喇叭指向對準點」那條軸；指向性套到每條鏡像路徑的那一半留在 ``source_directivity``。
分開住，有限元素分片身分 ``fem-v1`` 的閉包才不會經過指向性收進整個幾何路徑一族。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum

from aosr.geometry.shoebox import Point


class SourceModel(StrEnum):
    OMNIDIRECTIONAL = "omnidirectional"
    TWO_PARAMETER = "analytic_axisymmetric_two_parameter_v1"
    V2_COMPAT = "v2_compat_baffled_piston"


MODEL_VERSION = "analytic_axisymmetric_two_parameter_v1"


def unit_vector(v: Sequence[float]) -> tuple[float, float, float]:
    """軸向與路徑出發方向共用的唯一三維單位化函式。"""
    if len(v) != 3 or not all(math.isfinite(float(x)) for x in v):
        raise ValueError("方向向量必須是三個有限數")
    norm = math.hypot(*v)
    if norm == 0.0:
        raise ValueError("零向量沒有方向")
    return (v[0] / norm, v[1] / norm, v[2] / norm)


def speaker_axis(speaker: Point, aim: Point) -> tuple[float, float, float]:
    """從聲源指向對準點；重合點由 unit_vector 拒收。"""
    return unit_vector(tuple(b - a for a, b in zip(speaker.as_tuple(), aim.as_tuple(), strict=True)))
