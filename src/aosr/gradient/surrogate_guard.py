"""搜尋與終點共用的替身輸入檢查（面片、聲源、頻率軸）。"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.geometry.patch_keys import PointHex as PointHex, design_patch_keys, points_hex as points_hex
from aosr.physics.fem_reduced import FullOperators, ReducedModel
from aosr.physics.fem_reduced_boundary import PatchKeys, checked_patch_keys
from aosr.reporting.scheme_coordinates import (
    SchemePoints as SchemePoints, check_same_points as check_same_points, scheme_points_hex as scheme_points_hex,
)
from aosr.scoring.stage_one_low_frequency import axis_reason_not_measurable

if TYPE_CHECKING:
    from aosr.reporting.scheme import Scheme
    from aosr.scoring.stage_one_score import StageOneScoreSettings


def require_matching_sources(model: ReducedModel, source_ids: NDArray[np.str_]) -> None:
    """六類幾何的有序聲源識別碼必須與替身 RHS（右端聲源列）完全相同。"""
    if not np.array_equal(source_ids, np.asarray(model.source_names, dtype=np.str_)):
        raise ValueError(f'六類常數的聲源識別碼與替身不同（含順序）：常數 {source_ids.tolist()}，替身 {model.source_names}')


def require_matching_frequencies(model: ReducedModel, frequencies: Sequence[float] | NDArray[np.float64],
                                  expected: NDArray[np.float64]) -> None:
    """整條頻率軸必須逐點相同，不能只核點數或搜尋計分範圍。"""
    axis = np.asarray(frequencies, dtype=np.float64)
    if not np.array_equal(axis, model.frequencies_hz) or not np.array_equal(axis, expected):
        raise ValueError('頻率軸必須等於替身與六類常數的 FEM 頻率軸')


def require_matching_patches(model: ReducedModel | FullOperators, names: Sequence[str] | None = None, *,
                             keys: PatchKeys | None = None) -> None:
    try:
        wanted = keys if keys is not None else design_patch_keys(names) if names is not None else model.patch_keys
    except ValueError as error:
        raise ValueError(f"搜尋的面片清單必須等於替身的面片清單（含順序；整面照 Wall.all()）：{error}") from error
    count = len(model.boundary if isinstance(model, FullOperators) else model.matrices.boundary)
    if checked_patch_keys(model.patch_keys) != wanted or count != len(wanted):
        raise ValueError("搜尋的面片清單必須等於替身的面片清單（含順序；整面照 Wall.all()）")


def check_surrogate_axis_covers_scoring(model: ReducedModel, scheme: Scheme, score: StageOneScoreSettings) -> None:
    """開跑前先照低頻評估器核計分，再核整條宣告頻率軸（#984、3a 替-22）。"""
    require_matching_patches(model)
    axis = scheme.scene.low_frequency_axis
    if axis is None:
        raise ValueError("方案場景沒有 low_frequency_axis（低頻軸）：搜尋跑完之後終點量大峰要它，開始前就拒收")
    bounds = score.scored_range_hz
    reason = axis_reason_not_measurable(model.frequencies_hz, axis, bounds)
    if reason is not None:
        inside = sum(1 for frequency in model.frequencies_hz if bounds[0] <= frequency <= bounds[1])
        raise ValueError(f"替身的頻率軸算不了這一次的計分（{reason.value}）：宣告軸 {axis.value}、"
                         f"計分範圍 {bounds[0]!r} 到 {bounds[1]!r} Hz；替身共 {len(model.frequencies_hz)} 點、"
                         f"範圍內 {inside} 點，拒收")
    expected = np.asarray(low_frequency_axis_frequencies(axis)[0], dtype=np.float64)
    require_matching_frequencies(model, model.frequencies_hz, expected)
