"""手寫的分段直線目標（#2208 §5）：代替求解與評分，交給找法那一側的東西跟真的一模一樣——值、六類分項、梯度、殘差。

曲線用折點表寫（位置, 值），折點之間是直線；剛好落在折點上時，斜率照 ``kink`` 取左邊或右邊那一段。全部可以用手算核對。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import jax
import jax.numpy as jnp

from aosr.gradient.descent import SolvedAux, SolveNote
from aosr.scoring.six_category_jax import SixCategoryArrays

Side = Literal["left", "right"]


def arrays(value: float, *, timbre: float | None = None) -> SixCategoryArrays:
    """一份六類分項：總分是 ``value``，全部記在音色那一類；``timbre`` 可以換成非數字。"""
    zero, yes = jnp.asarray(0.0), jnp.asarray(True)
    total = jnp.asarray(value)
    return SixCategoryArrays(
        timbre_cost=jnp.asarray(value if timbre is None else timbre), listening_cost=zero, reflections_cost=zero, reverberation_cost=zero,
        matching_cost=zero, low_frequency_cost=zero, timbre_valid=yes, listening_valid=yes, reflections_valid=yes, reverberation_valid=yes,
        matching_valid=yes, low_frequency_valid=yes, low_frequency_axes=jnp.zeros(3), product_total=total, objective_total=total,
        reverberation_band_count=zero, reverberation_pair_count=zero, schroeder_frequency_hz=zero, capped_by_upper_limit=jnp.asarray(False),
        matching_floor_breached=jnp.asarray(False))


def slopes_at(curve: Sequence[Sequence[float]], place: float) -> tuple[float, float]:
    """左、右兩側的斜率；不在折點上兩個相同。"""
    pieces = [(low[0], high[0], (high[1] - low[1]) / (high[0] - low[0])) for low, high in zip(curve, curve[1:], strict=False)]
    left = next(slope for low, high, slope in pieces if place <= high)
    right = next((slope for low, high, slope in reversed(pieces) if place >= low), left)
    return left, right


def value_at(curve: Sequence[Sequence[float]], place: float) -> float:
    for low, high in zip(curve, curve[1:], strict=False):
        if place <= high[0]:
            return low[1] + (high[1] - low[1]) / (high[0] - low[0]) * (place - low[0])
    raise ValueError(f"{place} 在曲線外")


class HandObjective:
    """每一格各一條曲線、相加；找法那一側認 ``aosr_compiled_evaluator``，跟真的直接求解同一個入口。

    ``blank`` 那一段（位置, 位置）裡音色算不出來；``flipped`` 把梯度正負號弄反（錯號的反例）。"""

    def __init__(self, curves: Mapping[int, Sequence[Sequence[float]]], *, kink: Side = "right", blank: tuple[float, float] | None = None,
                 flipped: bool = False, notes: Mapping[float, SolveNote] | None = None) -> None:
        self._curves, self._kink, self._blank, self._flipped = curves, kink, blank, flipped
        self._notes = notes or {}
        self.asked: list[tuple[float, ...]] = []

    def __call__(self, theta: jax.Array) -> tuple[jax.Array, SolvedAux]:
        return self.aosr_compiled_evaluator(theta)[0]

    def aosr_compiled_evaluator(self, theta: jax.Array) -> tuple[tuple[jax.Array, SolvedAux], jax.Array]:
        places = tuple(float(value) for value in theta)
        self.asked.append(places)
        value, gradient = 0.0, [0.0] * len(places)
        for index, curve in self._curves.items():
            value += value_at(curve, places[index])
            gradient[index] = slopes_at(curve, places[index])[self._kink == "right"]
        first = places[min(self._curves)]
        lost = self._blank is not None and self._blank[0] <= first <= self._blank[1]
        found = arrays(value, timbre=float("nan") if lost else None)
        aux = SolvedAux(found, found.objective_total, found.product_total, self._notes.get(first, SolveNote(1e-13, 1)))
        return (found.objective_total, aux), jnp.asarray([-slope if self._flipped else slope for slope in gradient])
