"""低頻瀑布圖：主位上每支喇叭的「頻率 × 時間」拖尾（cumulative spectral decay，累積頻譜衰減）。

做法：在一條每 :data:`STEP_HZ` 一點的細頻率軸上取主位的複數聲壓（有限元素多解一遍，見
:func:`solve_waterfall_pressures`），反轉成脈衝響應，再從每一個起點 t 往後截、做一次頻譜：
第 0 列就是頻率響應本身，往後每一列是「t 秒之後還剩下的聲音」在各頻率的大小，共振拖得越久、那一條越長。

只給人看，不進任何分數與排名；這一支不在物理身分的閉包裡（主管線不載入它），改它不會讓已存結果要重算。
"""
from __future__ import annotations

import base64
import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

WATERFALL_SCHEMA_VERSION: Literal["aosr.decay_waterfall.v1"] = "aosr.decay_waterfall.v1"
# 細頻率軸的間距：反轉成時間後一圈是 1/STEP_HZ = 2 秒，畫到 TIME_MAX_S 還留半秒，長拖尾繞回來的量夠小。
STEP_HZ = 0.5
# 畫出來的頻率範圍；兩端各多算 TAPER_HZ 當收邊（半個漢寧窗慢慢收到零），反轉時邊上才不會生出假的振鈴。
BAND_HZ = (20.0, 200.0)
TAPER_HZ = 5.0
# 時間軸：0 到 TIME_MAX_S，每 TIME_STEP_S 一列。
TIME_STEP_S = 0.02
TIME_MAX_S = 1.5
# 每一列的起點用半個漢寧窗在 RISE_S 內淡入；硬切會把整條頻帶都灑上假的能量，蓋掉衰減快的共振。
RISE_S = 0.05
# 存法跟低頻聲壓場同一套：整張圖的最大值為 0 dB，每格 0～255 的整數、一格 LEVEL_STEP_DB。
LEVEL_STEP_DB = 0.25
LEVELS = 255
FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


class SpeakerWaterfall(BaseModel):
    """一支喇叭到主位：``levels`` 是 base64 的 uint8，排列 [時間][頻率]。

    相對整張最大值的 dB = −LEVEL_STEP_DB × 值（255 代表 −63.75 dB 以下）；絕對 dB = ``max_db`` − LEVEL_STEP_DB × 值，
    跟結果頁資料 ``seat_energy`` 同一個基準（第 0 列就是低頻曲線，只差有限元素網格做到的頻率不同）。
    """

    model_config = FROZEN
    max_db: float
    levels: str


class DecayWaterfall(BaseModel):
    model_config = FROZEN
    schema_version: Literal["aosr.decay_waterfall.v1"]
    scheme_id: str
    receiver_id: str
    frequencies_hz: tuple[float, ...]
    times_s: tuple[float, ...]
    rise_s: float
    step_db: float
    speakers: dict[str, SpeakerWaterfall] = Field(min_length=1)


def solve_axis_hz() -> tuple[float, ...]:
    """有限元素要解的細軸：畫的範圍加兩端收邊，每 :data:`STEP_HZ` 一點、都是它的整數倍。"""
    start = round((BAND_HZ[0] - TAPER_HZ) / STEP_HZ)
    stop = round((BAND_HZ[1] + TAPER_HZ) / STEP_HZ)
    return tuple(index * STEP_HZ for index in range(start, stop + 1))


def times_s() -> tuple[float, ...]:
    return tuple(round(index * TIME_STEP_S, 6) for index in range(round(TIME_MAX_S / TIME_STEP_S) + 1))


def _band_taper(frequencies: FloatArray) -> FloatArray:
    taper = np.ones_like(frequencies)
    low = frequencies < BAND_HZ[0]
    high = frequencies > BAND_HZ[1]
    taper[low] = 0.5 - 0.5 * np.cos(np.pi * (frequencies[low] - (BAND_HZ[0] - TAPER_HZ)) / TAPER_HZ)
    taper[high] = 0.5 + 0.5 * np.cos(np.pi * (frequencies[high] - BAND_HZ[1]) / TAPER_HZ)
    return taper


def _transform_size() -> int:
    """一圈的取樣數：取樣率要蓋過收邊上緣兩倍，取 2 的次方。"""
    period = round(1.0 / STEP_HZ)
    size = 2
    while size / period / 2 <= BAND_HZ[1] + TAPER_HZ:
        size *= 2
    return size


def cumulative_decay(frequencies_hz: Sequence[float], pressure: Sequence[complex] | ComplexArray) -> FloatArray:
    """細軸上的複數聲壓 → 每一列起點、畫的範圍內每個頻點的 |p|²（形狀：時間 × 頻率）。

    第 0 列直接用 |p|²（不經反轉，反轉時兩端收邊會讓深谷差幾 dB）；其餘列：脈衝響應在起點前歸零、
    起點後 :data:`RISE_S` 淡入，到一圈最後 :data:`TAPER_HZ` 的倒數那一段淡出（那裡是收邊造成的負時間振鈴繞回來的地方）。
    """
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    values = np.asarray(pressure, dtype=np.complex128)
    if frequencies.shape != (len(solve_axis_hz()),) or values.shape != frequencies.shape:
        raise ValueError("頻率與聲壓必須正好在 solve_axis_hz() 那條細軸上")
    if not np.allclose(frequencies, solve_axis_hz(), rtol=0, atol=1e-9):
        raise ValueError("頻率必須正好是 solve_axis_hz() 那條細軸")
    if not np.all(np.isfinite(values)):
        raise ValueError("聲壓必須全是有限值")
    size = _transform_size()
    rate = size * STEP_HZ
    bins = np.rint(frequencies / STEP_HZ).astype(np.int64)
    spectrum = np.zeros(size // 2 + 1, dtype=np.complex128)
    spectrum[bins] = values * _band_taper(frequencies)
    response = np.fft.irfft(spectrum, n=size)
    t = np.arange(size) / rate
    period = size / rate
    fade_start = period - 1.0 / TAPER_HZ
    tail = np.ones(size)
    fading = t > fade_start
    tail[fading] = 0.5 + 0.5 * np.cos(np.pi * (t[fading] - fade_start) / (period - fade_start))
    shown = (frequencies >= BAND_HZ[0] - 1e-9) & (frequencies <= BAND_HZ[1] + 1e-9)
    rows = [np.abs(values[shown]) ** 2]
    for start in times_s()[1:]:
        ramp = np.clip((t - start) / RISE_S, 0.0, 1.0)
        window = np.where(t < start, 0.0, 0.5 - 0.5 * np.cos(np.pi * ramp)) * tail
        rows.append(np.abs(np.fft.rfft(response * window)[bins[shown]]) ** 2)
    return np.asarray(rows, dtype=np.float64)


def shown_frequencies_hz() -> tuple[float, ...]:
    return tuple(f for f in solve_axis_hz() if BAND_HZ[0] - 1e-9 <= f <= BAND_HZ[1] + 1e-9)


def _db(value: float) -> float:
    return round(10.0 * math.log10(max(value, 1e-30)), 2)


def speaker_waterfall(energy: FloatArray) -> SpeakerWaterfall:
    """整張最大值為 0 dB，往下每 :data:`LEVEL_STEP_DB` 一格，夾在 :data:`LEVELS`。"""
    peak = float(energy.max())
    relative = 10.0 * np.log10(np.maximum(energy, 1e-30) / max(peak, 1e-30))
    levels = np.clip(np.rint(-relative / LEVEL_STEP_DB), 0, LEVELS).astype(np.uint8)
    return SpeakerWaterfall(max_db=_db(peak), levels=base64.b64encode(levels.tobytes()).decode("ascii"))


def build_waterfall(*, scheme_id: str, receiver_id: str,
                    pressures_by_speaker: Mapping[str, Sequence[complex] | ComplexArray]) -> DecayWaterfall:
    """每支喇叭到主位的細軸聲壓 → 結果頁要畫的那一份。"""
    axis = solve_axis_hz()
    return DecayWaterfall(
        schema_version=WATERFALL_SCHEMA_VERSION, scheme_id=scheme_id, receiver_id=receiver_id,
        frequencies_hz=shown_frequencies_hz(), times_s=times_s(), rise_s=RISE_S, step_db=LEVEL_STEP_DB,
        speakers={name: speaker_waterfall(cumulative_decay(axis, values))
                  for name, values in pressures_by_speaker.items()})


def decode_levels(waterfall: DecayWaterfall, speaker_id: str) -> FloatArray:
    """還原成絕對 dB（時間 × 頻率）；畫圖與考卷共用。"""
    entry = waterfall.speakers[speaker_id]
    raw = np.frombuffer(base64.b64decode(entry.levels), dtype=np.uint8)
    shape = (len(waterfall.times_s), len(waterfall.frequencies_hz))
    if raw.size != shape[0] * shape[1]:
        raise ValueError("瀑布圖格數跟時間 × 頻率對不上")
    return entry.max_db - waterfall.step_db * raw.reshape(shape).astype(np.float64)
