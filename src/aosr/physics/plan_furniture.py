"""非長方形房間的家具與天雲（票 #1403 第四刀 b）：跟長方體那一路同一套家具算法，只把牆面路徑換成房間殼的。

- 牆面鏡面路徑：一條都不刪，逐頻乘家具遮擋的板邊係數（同長方體那一路的
  :func:`~aosr.physics.fresnel_edge.transmission_factors`，票 #702），只減不補；直達被擋照實拒收並說出是哪幾件。
- 家具一次反射與它的聲壓：直接用長方體那一路的零件（呼叫端接），不乘整房散射。
- 晚期一族：整件吸音量 A_f 用同一個 ε 乘各面剩下的反射率（同 :func:`~aosr.physics.furniture_scene.furniture_absorption_fraction`），
  分母的各面面積用平面算的；之後才乘空氣。
- 有限元素不收家具（同長方體）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from aosr.geometry.furniture import Vec3
from aosr.geometry.shell_faces import BoolArray, FloatArray
from aosr.physics.fresnel_edge import is_dense_axis, transmission_factors
from aosr.physics.furniture_paths import _ordered_furniture, _segment_blockers, direct_path_blockers
from aosr.physics.furniture_scene import FurnitureLaneInputs
from aosr.physics.shell_paths import ShellPathTable


def _vertices(table: ShellPathTable, index: int) -> tuple[Vec3, ...]:
    """折線的頂點：聲源、各次反射點（聲源那一側先）、接收點。"""
    bounces = tuple((float(point[0]), float(point[1]), float(point[2]))
                    for point in table.bounce_points[index, :int(table.order[index])])
    return (table.source, *bounces, table.receiver)


def blocked_rows(table: ShellPathTable, furniture: FurnitureLaneInputs) -> BoolArray:
    """每一列的中心線有沒有真的穿過任何一件家具（每件都查、代號重複照擋）；只供說明，不刪路徑。"""
    ordered = _ordered_furniture(furniture.furniture)
    blocked = np.zeros(table.path_count, dtype=bool)
    for index in range(table.path_count):
        vertices = _vertices(table, index)
        hits = tuple(_segment_blockers(start, end, ordered, furniture.margin_m)
                     for start, end in zip(vertices[:-1], vertices[1:], strict=True))
        blocked[index] = any(hits)
    return blocked


def direct_blockers(table: ShellPathTable, furniture: FurnitureLaneInputs) -> tuple[str, ...]:
    """擋住直達的家具代號（固定排序）；暢通回空。"""
    return direct_path_blockers({"聲源": table.source}, {"接收點": table.receiver}, furniture.furniture,
                                margin_m=furniture.margin_m)[("聲源", "接收點")]


def unblocked_paths(table: ShellPathTable, furniture: FurnitureLaneInputs | None, *,
                    direct_message: str) -> tuple[ShellPathTable, BoolArray]:
    """（原樣的路徑表, 每一列的中心線有沒有被擋）；直達被擋就丟 ``direct_message`` 加擋住它的家具代號。

    票 #702 起牆面路徑不再刪：逐頻減弱多少由 :func:`path_transmission` 給，這裡只核直達並回報哪幾列被擋。"""
    if furniture is None or not furniture.furniture:
        return table, np.zeros(table.path_count, dtype=bool)
    blocked = blocked_rows(table, furniture)
    if bool(blocked[0]):
        raise ValueError(direct_message + "、".join(direct_blockers(table, furniture)))
    return table, blocked


def path_transmission(table: ShellPathTable, furniture: FurnitureLaneInputs | None, frequencies_hz: Sequence[float], *,
                      c: float) -> FloatArray | None:
    """每一列逐頻的家具遮擋聲壓倍率（路徑數, 頻點數），直達恆是 1；沒有家具回 None（不乘，逐位照舊）。"""
    if furniture is None or not furniture.furniture:
        return None
    factors = np.ones((table.path_count, len(frequencies_hz)), dtype=np.float64)
    walls = np.flatnonzero(table.order > 0)
    if len(walls):
        factors[walls] = transmission_factors([_vertices(table, int(index)) for index in walls],
                                              [item.box for item in _ordered_furniture(furniture.furniture)],
                                              frequencies_hz, c=c, margin_m=furniture.margin_m,
                                              dense_axis=is_dense_axis(frequencies_hz))
    return factors


def furniture_adjusted_layers(areas_m2: Mapping[str, float], frequencies_hz: Sequence[float],
                              absorption_by_layer: Mapping[str, Sequence[float]], absorption_area_m2: Sequence[float],
                              ) -> dict[str, tuple[float, ...]]:
    """同一個 ε 乘每一面剩下的反射率：總吸音多 A_f，面積與體積不改（長方體那一路逐面換成逐圖層）。"""
    epsilon = []
    for i, (frequency, af) in enumerate(zip(frequencies_hz, absorption_area_m2, strict=True)):
        denom = sum(areas_m2[layer] * (1.0 - absorption_by_layer[layer][i]) for layer in areas_m2)
        extra = af / denom if denom > 0.0 else math.nan
        if not math.isfinite(extra) or not 0.0 <= extra < 1.0:
            raise ValueError(f"{frequency:g} Hz 家具吸音量無法分配：A_f={af!r}, denom={denom!r}")
        epsilon.append(extra)
    return {layer: tuple(alpha + (1.0 - alpha) * extra for alpha, extra in zip(row, epsilon, strict=True))
            for layer, row in absorption_by_layer.items()}
