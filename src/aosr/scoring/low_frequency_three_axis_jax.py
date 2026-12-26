"""三項低頻尺的 JAX 可微版（#2142）：第三階段搜尋材料用的低頻分數，跟正式評分同一把尺。

Florian 2026-12-24 回「改成一樣 (recommended)」：最佳化材料要用跟 02、04 一樣的低頻分數。算式的正本是
:mod:`aosr.scoring.low_frequency_three_axis`（numpy 雙精度），這裡逐項照它，不做任何平滑近似：頻段、權重、較差參考一律由登記簿
（:class:`~aosr.scoring.low_frequency_three_axis_settings.ThreeAxisSettings`）來，每一點的權重與窗也由正式那把尺
（``_Ruler``）準備，這裡不另寫一次。

哪些地方不平滑（都是連續、分段可微；值不變，只決定梯度取哪一邊）：
- 截尾平均要把窗內的 dB 排序：名次互換的那一點有折角，梯度照現在的名次走（同值照頻率先後，跟正式那支的穩定排序一樣）。
- 凹洞與窄峰截零：折角在零，兩邊各取一半。
- 均方根與缺低頻在零點：不到地板（輸入精度的捨入量級，沿用第一階段那個倍率；雙精度 71 dB 時約 1e-12 dB）時值與梯度一起歸零，
  不把捨入渣當成分數或放大成假梯度。這是捨入處理，不是評分門檻；代價是左右或座位幾乎相同、差不到地板的輸入，正式還讀得到、這裡是零。

精度跟輸入走；常數在運算前轉成輸入的精度，不改全域設定。任一支喇叭在讀得到的頻點上有非正或非有限能量，整把尺是 NaN（不可估）。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.scoring import timbre
from aosr.scoring.low_frequency_three_axis import _read_range, _Ruler
from aosr.scoring.low_frequency_three_axis_contract import AXIS_COMPONENTS, AxisName, ComponentName
from aosr.scoring.low_frequency_three_axis_settings import ThreeAxisSettings
from aosr.scoring.receiver_set import ReceiverSet
from aosr.scoring.stage_one_objective_jax import _weighted_rms, rms_floor_factor, seat_indices

# 三軸與七個細項的順序：:class:`ThreeAxisObjectiveArrays` 與常數裡的權重都照這一份排。
AXIS_NAMES: Final[tuple[AxisName, ...]] = tuple(AXIS_COMPONENTS)
COMPONENTS: Final[tuple[ComponentName, ...]] = tuple(name for names in AXIS_COMPONENTS.values() for name in names)
_BANDS: Final = ("low_band_hz", "mid_band_hz", "bass_range_hz", "bass_reference_range_hz", "seat_range_hz")
_LOW, _MID, _BASS, _REFERENCE, _SEAT = range(len(_BANDS))


class ThreeAxisObjectiveConstants(NamedTuple):
    """雙精度準備一次的常數，沒有巢狀；``R`` 是平滑讀得到的頻點數、``W`` 是最寬那個窗的點數。

    ``frequency_indices`` 是 R 點在整條有限元素軸上的位置；``window_indices``／``window_mask``／``window_shares`` 每一列是一個
    平滑窗（窗內的位置、是不是真的點、佔窗內的份量，補位的格份量是 0）；``band_weights`` 每一列是一段頻率（低、中、低頻多寡、
    它的對照、座位）的權重，總和 1。``component_weights``、``worse_references`` 照 :data:`COMPONENTS`，``axis_weights`` 照三軸。
    """

    frequency_count: NDArray[np.int64]
    frequency_indices: NDArray[np.int64]
    window_indices: NDArray[np.int64]
    window_mask: NDArray[np.bool_]
    window_shares: NDArray[np.float64]
    trim_per_end: NDArray[np.float64]
    centered_octaves: NDArray[np.float64]
    line_weights: NDArray[np.float64]
    slope_weights: NDArray[np.float64]
    band_weights: NDArray[np.float64]
    component_weights: NDArray[np.float64]
    worse_references: NDArray[np.float64]
    axis_weights: NDArray[np.float64]
    primary_index: NDArray[np.int64]
    surrounding_indices: NDArray[np.int64]
    speaker_indices: NDArray[np.int64]


class ThreeAxisObjectiveArrays(NamedTuple):
    """七個細項（dB，照 :data:`COMPONENTS`，已跨喇叭合好）、三軸（已含細項權重）與三軸相加的 ``sum3``（越小越好）。"""

    components_db: jax.Array
    axes: jax.Array
    sum3: jax.Array


def _windows(ruler: _Ruler) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.float64]]:
    """每一點的平滑窗：收哪幾點跟 ``trimmed_smooth_db`` 同一句判斷，不足最寬的補位、份量 0。"""
    half = timbre._smoothing_half_width_octave(ruler.measure.smoothing_width_octave)
    rows = [np.flatnonzero(np.abs(ruler.octaves - centre) <= half) for centre in ruler.octaves]
    width = max(len(row) for row in rows)
    indices, mask = np.zeros((len(rows), width), dtype=np.int64), np.zeros((len(rows), width), dtype=np.bool_)
    shares = np.zeros((len(rows), width), dtype=np.float64)
    for position, row in enumerate(rows):
        indices[position, :len(row)], mask[position, :len(row)] = row, True
        shares[position, :len(row)] = ruler.point_weights[row] / np.sum(ruler.point_weights[row])
    return indices, mask, shares


def three_axis_objective_constants(
    frequencies_hz: Sequence[float] | NDArray[np.float64], settings: ThreeAxisSettings, receiver_set: ReceiverSet,
    speaker_count: int, *, frequency_axis: LowFrequencyAxis,
) -> ThreeAxisObjectiveConstants:
    """頻率軸必須逐點等於宣告的那一條（正式那把尺的點權重在整條宣告軸上算）；剛好兩支喇叭才有左右差。"""
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    declared = np.asarray(low_frequency_axis_frequencies(frequency_axis)[0], dtype=np.float64)
    if not np.array_equal(frequencies, declared):
        raise ValueError(f"有限元素的頻率軸跟宣告的 {frequency_axis.value} 不是同一條，三項低頻尺不可估")
    if isinstance(speaker_count, bool) or speaker_count != 2:
        raise ValueError("三項低頻尺要剛好左右兩支喇叭，才有左右差可量")
    ruler = _Ruler.on(frequency_axis, settings.measure)
    problem = ruler.axis_problem()
    if problem is not None:
        raise ValueError(f"三項低頻尺的頻率軸不可估（{problem.value}）")
    primary, surrounding = seat_indices(receiver_set)
    lower, upper = _read_range(settings.measure)

    def weights(bounds: tuple[float, float]) -> NDArray[np.float64]:
        row, mask = np.zeros(len(ruler.frequencies), dtype=np.float64), ruler.inside(bounds)
        inside = timbre._weights_in_range(ruler.octaves, mask, bounds)
        row[mask] = inside / np.sum(inside)
        return row

    line = weights(settings.measure.line_fit_range_hz)
    centered = ruler.octaves - np.sum(line * ruler.octaves)
    indices, mask, shares = _windows(ruler)
    return ThreeAxisObjectiveConstants(
        frequency_count=np.asarray(len(declared), dtype=np.int64),
        frequency_indices=np.asarray(np.flatnonzero((declared >= lower) & (declared <= upper)), dtype=np.int64),
        window_indices=indices, window_mask=mask, window_shares=shares,
        trim_per_end=np.asarray(settings.measure.trim_per_end, dtype=np.float64),
        centered_octaves=centered, line_weights=line, slope_weights=line * centered / np.sum(line * centered * centered),
        band_weights=np.stack([weights(getattr(settings.measure, name)) for name in _BANDS]),
        component_weights=np.asarray([settings.weight(name) for name in COMPONENTS], dtype=np.float64),
        worse_references=np.asarray([settings.target(name).worse_reference for name in COMPONENTS], dtype=np.float64),
        axis_weights=np.asarray([settings.axis_weight(name) for name in AXIS_NAMES], dtype=np.float64),
        primary_index=np.asarray(primary, dtype=np.int64), surrounding_indices=np.asarray(surrounding, dtype=np.int64),
        speaker_indices=np.arange(speaker_count, dtype=np.int64))


def _trimmed_smooth(c: ThreeAxisObjectiveConstants, level_db: jax.Array) -> jax.Array:
    """``(喇叭, R)`` 的 dB → 每一點窗內去頭去尾的平均。份量照現在的名次切，對數值是常數；只有 dB 值帶梯度。"""
    mask = jnp.asarray(c.window_mask)
    # 補位的格值給 0、份量也是 0；排序另給無限大，永遠排在真的點後面，不佔名次。
    values = jnp.where(mask, level_db[..., jnp.asarray(c.window_indices)], 0.0)
    order = jnp.argsort(jax.lax.stop_gradient(jnp.where(mask, values, jnp.inf)), axis=-1, stable=True)
    share = jnp.take_along_axis(jnp.broadcast_to(jnp.asarray(c.window_shares, dtype=level_db.dtype), values.shape), order, axis=-1)
    done, trim = jnp.cumsum(share, axis=-1), jnp.asarray(c.trim_per_end, dtype=level_db.dtype)
    kept = jnp.maximum(jnp.minimum(done, 1 - trim) - jnp.maximum(done - share, trim), 0.0)
    return jnp.sum(jnp.take_along_axis(values, order, axis=-1) * kept, axis=-1) / jnp.sum(kept, axis=-1)


def _off_own_line(c: ThreeAxisObjectiveConstants, level_db: jax.Array) -> jax.Array:
    """扣掉它自己在擬合範圍裡每八度等權的最小平方直線（斜率、平均都是固定權重的加權和）。"""
    line, slope = (jnp.asarray(item, dtype=level_db.dtype) for item in (c.line_weights, c.slope_weights))
    mean = jnp.sum(line * level_db, axis=-1, keepdims=True)
    steep = jnp.sum(slope * (level_db - mean), axis=-1, keepdims=True)
    return level_db - mean - steep * jnp.asarray(c.centered_octaves, dtype=level_db.dtype)


def _components(c: ThreeAxisObjectiveConstants, levels: jax.Array) -> jax.Array:
    """``(喇叭, 座位, R)`` 的 dB → 七個細項（跨喇叭平均；缺低頻先平均再截零；左右差是兩支主位各自平滑後逐頻相減）。"""
    bands = jnp.asarray(c.band_weights, dtype=levels.dtype)
    primary = jnp.take(levels, jnp.asarray(c.primary_index), axis=1)
    surrounding = jnp.take(levels, jnp.asarray(c.surrounding_indices), axis=1)
    floor = rms_floor_factor(levels.dtype) * jnp.maximum(jnp.max(jnp.abs(levels), axis=(1, 2)), 1.0)
    shape = primary - primary[:, :1]
    dip = jnp.maximum(-_off_own_line(c, _trimmed_smooth(c, shape)), 0.0)
    peak = jnp.maximum(_off_own_line(c, shape), 0.0)
    # 左右差（#2161）：平滑吃原始 dB。不能拿上面那條平滑過的形狀線相減，它各扣自己的第一點，會少掉兩支之間的常數差。
    smoothed = _trimmed_smooth(c, primary)
    deficit = -jnp.mean(jnp.sum((bands[_BASS] - bands[_REFERENCE]) * shape, axis=-1))
    seats = jnp.mean(_weighted_rms(surrounding - primary[:, None, :], bands[_SEAT], floor[:, None]), axis=-1)
    found: dict[ComponentName, jax.Array] = {
        "wide_dip_rms_low_db": jnp.mean(_weighted_rms(dip, bands[_LOW], floor)),
        "raw_peak_rms_low_db": jnp.mean(_weighted_rms(peak, bands[_LOW], floor)),
        "bass_deficit_db": jnp.where(deficit > jnp.max(floor), deficit, 0.0),
        "wide_dip_rms_mid_db": jnp.mean(_weighted_rms(dip, bands[_MID], floor)),
        "raw_peak_rms_mid_db": jnp.mean(_weighted_rms(peak, bands[_MID], floor)),
        "lr_diff_rms_mid_db": _weighted_rms(smoothed[0] - smoothed[1], bands[_MID], jnp.max(floor)),
        "seat_rms_db": jnp.mean(seats),
    }
    return jnp.stack([found[name] for name in COMPONENTS])


def three_axis_from_energies(c: ThreeAxisObjectiveConstants, energies: jax.Array) -> ThreeAxisObjectiveArrays:
    """``(喇叭, 座位, F)`` 浮點能量 → 七細項、三軸與 ``sum3``；讀得到的頻點有非正或非有限能量就全是 NaN。"""
    values = jnp.asarray(energies)
    if not jnp.issubdtype(values.dtype, jnp.floating):
        raise TypeError(f"能量必須是浮點陣列，收到 {values.dtype}")
    expected = (c.speaker_indices.shape[0], 1 + c.surrounding_indices.shape[0], int(c.frequency_count))
    if values.shape != expected:
        raise ValueError(f"能量形狀必須是 {expected}（喇叭, 座位, F），收到 {values.shape}")
    read = jnp.take(values, jnp.asarray(c.frequency_indices), axis=-1)
    measurable = jnp.all(jnp.isfinite(read) & (read > 0.0))
    # 不可估時先換成 1 再取對數：值標 NaN，反向傳播不經過對數的無限大。
    components = _components(c, 10.0 * jnp.log10(jnp.where(measurable, read, 1.0)))
    components = jnp.where(measurable, components, jnp.nan)
    costs = jnp.asarray(c.component_weights, dtype=values.dtype) * (components / jnp.asarray(c.worse_references, dtype=values.dtype))
    ends = np.cumsum([0, *(len(names) for names in AXIS_COMPONENTS.values())])
    axes = jnp.stack([jnp.sum(costs[start:end]) for start, end in zip(ends[:-1], ends[1:], strict=True)])
    return ThreeAxisObjectiveArrays(components, axes, jnp.sum(jnp.asarray(c.axis_weights, dtype=values.dtype) * axes))


def three_axis_from_pressures(c: ThreeAxisObjectiveConstants, pressures: jax.Array) -> ThreeAxisObjectiveArrays:
    """複數聲壓 ``(F, 喇叭, 座位)`` 取 ``abs(p)**2`` 再轉軸，跟正式評分吃的能量同一個定義。"""
    values = jnp.asarray(pressures)
    if not jnp.issubdtype(values.dtype, jnp.complexfloating) or values.ndim != 3:
        raise TypeError(f"聲壓必須是複數的三維陣列（F, 喇叭, 座位），收到 {values.dtype}、{values.shape}")
    return three_axis_from_energies(c, jnp.transpose(jnp.abs(values) ** 2, (1, 2, 0)))
