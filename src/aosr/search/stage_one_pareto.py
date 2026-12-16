"""第一階段三項低頻尺的帕累托分層與確定性排序（#1966，老闆 2026-12-16 第 2 波第 1 題）；不讀檔、不求解、不打總分。

三項都是越小越好。甲支配乙＝甲三項都不比較差、至少一項比較好。沒有人支配的那幾間是第 1 層（帕累托前緣），拿掉之後
再剝出第 2 層，依此類推。

同一層裡誰先誰後（決策紙 ``docs/decisions/low-frequency-three-axis-ruler-wave-two.md`` 第一節，施工規則、不是聲學判斷）：

1. 先放三個極值：超低頻最好、中低頻最好、座位穩定度最好；同一間拿到兩項就只佔一席。
2. 其餘照「離同層鄰居多遠」由大到小：每一項把同層的值排好，量左右兩個鄰居隔多遠、除以這一層那一項的全距，三項相加；
   在那一項排頭或排尾的只算有鄰居的那一側，不給無限大，免得「某一項全層最差」的那間總是先進榜。
3. 還是平手就試算編號小的先。

第 2 步量的是跟別人差多少，不是好壞；它不存檔、不給人看，也不拿去跨層比。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeAlias

from aosr.reporting.stage_one_result import StageOneResult
from aosr.search import ledger
from aosr.search.run import SearchStatus, _progress
from aosr.search.sampler import Outcome, Scored

AXIS_COUNT = 3
Axes: TypeAlias = tuple[float, float, float]
AXES_TEXT = "超低頻／中低頻／座位穩定度"


def axes_text(values: Sequence[float] | None) -> str:
    """三項並排印出來，順序同 :data:`AXES_TEXT`。"""
    return "無" if values is None else "／".join(f"{value:.6f}" for value in values)


def layer_text(layer: int | None) -> str:
    """第 1 層就是帕累托前緣；越後面的層，被越多層的房間全面贏過。"""
    return "無" if layer is None else "前緣" if layer == 1 else f"第 {layer} 層"


def checked_axes(values: Sequence[float]) -> tuple[float, ...]:
    """三項低頻尺剛好三個有限數字；少一項或壞數字都不排。"""
    if len(values) != AXIS_COUNT or not all(math.isfinite(value) for value in values):
        raise ValueError(f"三項低頻尺要剛好三個有限數字，收到 {tuple(values)}")
    return tuple(values)


def stage_one_axes(result: StageOneResult) -> Axes | None:
    """一份結果的三項（超低頻、中低頻、座位穩定度），左右各自量那一份；不可估回 None，整份沒有三項尺就報錯。"""
    score = result.three_axis
    if score is None:
        raise ValueError("結果檔沒有三項低頻尺，不能排")
    if score.axis_low is None or score.axis_mid is None or score.axis_seat is None:
        return None
    return score.axis_low, score.axis_mid, score.axis_seat


def dominates(one: Sequence[float], other: Sequence[float]) -> bool:
    """一間支配另一間：每一項都不比較差、至少一項比較好；三項全同互不支配。"""
    return all(a <= b for a, b in zip(one, other, strict=True)) and any(a < b for a, b in zip(one, other, strict=True))


def pareto_layers(points: Mapping[int, Sequence[float]]) -> dict[int, int]:
    """試算編號 → 第幾層（1＝帕累托前緣）。"""
    left = {number: checked_axes(values) for number, values in points.items()}
    layers: dict[int, int] = {}
    depth = 0
    while left:
        depth += 1
        front = [number for number, mine in left.items() if not any(dominates(other, mine) for other in left.values())]
        for number in front:
            layers[number] = depth
            del left[number]
    return {number: layers[number] for number in points}


def _spread(members: Mapping[int, tuple[float, ...]]) -> dict[int, float]:
    """每一間離同層左右鄰居多遠（三項各除以全距再相加）；全距是零的那一項不算。"""
    gaps: dict[int, list[float]] = {number: [] for number in members}
    for axis in range(AXIS_COUNT):
        line = sorted(members, key=lambda number: (members[number][axis], number))
        values = [members[number][axis] for number in line]
        width = values[-1] - values[0]
        if width <= 0.0:
            continue
        for index, number in enumerate(line):
            gaps[number].append((values[min(index + 1, len(line) - 1)] - values[max(index - 1, 0)]) / width)
    return {number: math.fsum(parts) for number, parts in gaps.items()}


def _layer_order(members: Mapping[int, tuple[float, ...]]) -> list[int]:
    anchors: list[int] = []
    for axis in range(AXIS_COUNT):
        # 那一項平手時依序看其餘兩項，再看試算編號。
        best = min(members, key=lambda number: (members[number][axis], *members[number], number))
        if best not in anchors:
            anchors.append(best)
    spread = _spread(members)
    return anchors + sorted((number for number in members if number not in anchors),
                            key=lambda number: (-spread[number], number))


def pareto_order(points: Mapping[int, Sequence[float]]) -> tuple[int, ...]:
    """由前到後的確定性順序；跟傳進來的先後無關。"""
    layers = pareto_layers(points)
    by_layer: dict[int, dict[int, tuple[float, ...]]] = {}
    for number in sorted(points):
        by_layer.setdefault(layers[number], {})[number] = checked_axes(points[number])
    return tuple(number for depth in sorted(by_layer) for number in _layer_order(by_layer[depth]))


@dataclass
class _FrontSoFar:
    """照編號走時手上的前緣；新的一間進得來才算有進展（被支配、或跟前緣某一間三項全同都不算）。"""

    front: dict[int, tuple[float, ...]] = field(default_factory=dict)

    def offer(self, number: int, outcome: Outcome) -> bool:
        if not isinstance(outcome, Scored):
            return False
        mine = checked_axes(outcome.objectives)
        kept = self.front.values()
        if any(dominates(other, mine) for other in kept):
            return False
        new = mine not in kept
        self.front = {key: value for key, value in self.front.items() if not dominates(mine, value)} | {number: mine}
        return new

    def fields(self) -> dict[str, object]:
        order = pareto_order(self.front)
        # best_trial 是搜尋中 01 先畫哪一間的代表（前緣排序的第一間），不是總分第一名；沒有總分，best_score 留空。
        return {"pareto_front": order, "best_trial": order[0] if order else None, "best_score": None}


def pareto_progress(status: SearchStatus, rows: Sequence[ledger.LedgerRow]) -> SearchStatus:
    """第一階段的進度重建：各種計數照共用那一支，「有沒有進展」換成前緣有沒有新人。"""
    return _progress(status, rows, _FrontSoFar())
