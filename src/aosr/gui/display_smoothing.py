"""頻響圖的顯示平滑（#2263，老闆「這個有沒有 smooth 的選項」）：只換圖上畫的線，不進任何分數、排名、存檔與匯出的 CSV。

算法跟計分那一支 ``scoring.timbre._smooth_energy`` 一樣：能量域、對數頻率上的移動平均，視窗碰到資料邊就截短；每點的權重與
視窗半寬直接唯讀拿計分那兩支。差別只在先後：這裡每個視窗先扣掉自己最大的那一點再取次方，收得下的曲線不管高低差多少，
畫出來的都是有限的數字（一整條一起扣，低的那幾點會變成 0、取對數就是負無限大）。
「原始」不經過這裡：頁面直接畫伺服器原本給的那一條，逐點一致。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np

from aosr.scoring.timbre import _octave_weights, _smoothing_half_width_octave
from aosr.scoring.timbre_settings import FloatArray

# 選單上的寬度 → 幾個八度。
WIDTHS: Final = {"1/24": 1.0 / 24.0, "1/12": 1.0 / 12.0, "1/6": 1.0 / 6.0, "1/3": 1.0 / 3.0}
MAX_POINTS: Final = 20_000
MAX_CURVES: Final = 200


def _point_weights(octaves: FloatArray) -> FloatArray:
    """每點代表幾個八度；整條擠在同一個對數頻率上（頻率只差最後一位）就沒有寬度可分，一點一票。"""
    if len(octaves) > 1 and octaves[-1] == octaves[0]:
        return np.ones_like(octaves)
    return _octave_weights(octaves)


def _window_level(levels: FloatArray, weights: FloatArray) -> float:
    """一個視窗的加權功率平均（dB）。沒有寬度的點本來就不算數，所以也不拿它當基準；全都沒有寬度就一點一票。"""
    counted = weights > 0.0
    if not counted.any():
        weights = np.ones_like(levels)
    elif not counted.all():
        levels, weights = levels[counted], weights[counted]
    top = levels.max()  # 扣掉它之後最大的那一點是 1：不會溢位，也不會整窗都變成 0
    return float(top + 10.0 * np.log10(np.sum(weights * 10.0 ** ((levels - top) / 10.0)) / np.sum(weights)))


def smooth_levels(frequencies_hz: Sequence[float], levels_db: Sequence[float | None], width: str) -> list[float | None]:
    """一條曲線（dB）平滑後的 dB。沒有值的點照樣沒有值，也不參加平均：幾條線併在同一個頻率軸上時，
    空格是「這一條在這個頻率沒有取樣」，不是缺口。"""
    present = [index for index, level in enumerate(levels_db) if level is not None]
    found: list[float | None] = [None] * len(levels_db)
    if not present:
        return found
    octaves = np.log2(np.asarray([frequencies_hz[index] for index in present], dtype=np.float64))
    levels = np.asarray([levels_db[index] for index in present], dtype=np.float64)
    weights, half = _point_weights(octaves), _smoothing_half_width_octave(WIDTHS[width])
    lower = np.searchsorted(octaves, octaves - half, side="left")
    upper = np.searchsorted(octaves, octaves + half, side="right")
    for index, start, stop in zip(present, lower, upper, strict=True):
        found[index] = _window_level(levels[start:stop], weights[start:stop])
    return found


def _numbers(values: object, what: str, *, gaps: bool = False) -> list[float | None]:
    if not isinstance(values, list) or len(values) > MAX_POINTS:
        raise ValueError(f"平滑的{what}要是一串數字，最多 {MAX_POINTS} 個")
    found: list[float | None] = []
    for value in values:
        if value is None and gaps:
            found.append(None)
        elif isinstance(value, int | float) and not isinstance(value, bool) and abs(value) < 1e6:
            found.append(float(value))
        else:
            raise ValueError(f"平滑的{what}裡有不是數字的東西")
    return found


def smoothed_document(document: object) -> list[list[float | None]]:
    """頁面送來的 ``{width, frequencies_hz, curves}`` → 每一條平滑後的 dB；格式不對丟 ``ValueError`` 講原因。"""
    if not isinstance(document, dict) or set(document) != {"width", "frequencies_hz", "curves"}:
        raise ValueError("平滑只收寬度、頻率與曲線三格")
    width, curves = document["width"], document["curves"]
    if not isinstance(width, str) or width not in WIDTHS:
        raise ValueError(f"平滑寬度只有 {'、'.join(WIDTHS)} 八度")
    frequencies = [value for value in _numbers(document["frequencies_hz"], "頻率") if value is not None]
    if any(value <= 0.0 for value in frequencies) or any(a >= b for a, b in zip(frequencies, frequencies[1:], strict=False)):
        raise ValueError("平滑的頻率要大於 0、由小到大")
    if not isinstance(curves, list) or len(curves) > MAX_CURVES:
        raise ValueError(f"平滑一次最多 {MAX_CURVES} 條曲線")
    levels = [_numbers(curve, "曲線", gaps=True) for curve in curves]
    if any(len(curve) != len(frequencies) for curve in levels):
        raise ValueError("平滑的曲線跟頻率點數不一樣")
    return [smooth_levels(frequencies, curve, width) for curve in levels]
