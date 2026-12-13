"""搜尋與終點共用的替身輸入檢查（面片、聲源、頻率軸）。"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.gradient.boundary import design_patch_keys
from aosr.physics.fem_reduced import FullOperators, ReducedModel
from aosr.physics.fem_reduced_boundary import PatchKeys, checked_patch_keys
from aosr.physics.fem_reduced_check import PointHex, points_hex
from aosr.reporting.fem_reduced_scheme import scheme_points
from aosr.scoring.stage_one_low_frequency import axis_reason_not_measurable

if TYPE_CHECKING:
    from aosr.reporting.scheme import Scheme
    from aosr.scoring.stage_one_score import StageOneScoreSettings


class SchemePoints(NamedTuple):
    """方案的喇叭與座位座標：名字 → 三個 ``float.hex()``。"""

    sources: dict[str, PointHex]
    receivers: dict[str, PointHex]


def scheme_points_hex(scheme: Scheme) -> SchemePoints:
    """方案的喇叭與座位座標（跟匯出完整模型算子同一個取法）。"""
    sources, receivers = scheme_points(scheme)
    return SchemePoints(points_hex(sources), points_hex(receivers))


def check_same_points(given: SchemePoints, scheme: SchemePoints, what: str) -> None:
    """逐名逐座標比，第一個不同的就點名是哪一支喇叭或哪一個座位。"""
    for label, recorded, wanted in (("喇叭", given.sources, scheme.sources), ("座位", given.receivers, scheme.receivers)):
        for name in sorted(set(recorded) | set(wanted)):
            if recorded.get(name) != wanted.get(name):
                raise ValueError(f"{label} {name} 的座標：{what}是 {recorded.get(name)}，方案是 {wanted.get(name)}，拒收")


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
