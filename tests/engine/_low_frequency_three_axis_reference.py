"""三項低頻尺（#1977）考卷用的獨立答案與造曲線工具：每個量照決策紙的文字逐點硬算，不呼叫產品的任何權重、擬合或平滑函式。

頻段、平滑寬度、截尾與權重在這裡另寫一次（照 2026-12-16 定案抄），登記簿哪一格抄錯，對照就會紅。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.scoring.stage_one_low_frequency_contract import StageOneLowFrequencyInput
from tests.engine._stage_one_low_frequency_curves import DIRECTIONS, candidate, speaker

Curve = NDArray[np.float64]
Seats = Mapping[str, Curve]  # 鍵 main 是主位，其餘是六個方向
Band = tuple[float, float]

FIT: Band = (30.0, 300.0)
LOW: Band = (30.0, 100.0)
MID: Band = (100.0, 250.0)
BASS: Band = (30.0, 60.0)
SEAT: Band = (30.0, 250.0)
WIDTH_OCTAVE = 1.0 / 6.0
TRIM = 0.25
WIDE_DIP_WEIGHT = 2.5


def axis_hz(axis: LowFrequencyAxis = LowFrequencyAxis.SEARCH_48) -> Curve:
    return np.asarray(low_frequency_axis_frequencies(axis)[0], dtype=np.float64)


def slow_trimmed(frequencies: Sequence[float] | Curve, level_db: Curve, width: float = WIDTH_OCTAVE, trim: float = TRIM) -> Curve:
    """逐窗硬算：窗內的 dB 由小到大排成階梯函式 Q(p)，取 p 在 trim～1−trim 那一段的平均；每點的份量是它代表的八度寬。"""
    x = [math.log2(value) for value in frequencies]
    last = len(x) - 1
    cells = [x[1] - x[0] if j == 0 else x[last] - x[last - 1] if j == last else (x[j + 1] - x[j - 1]) / 2 for j in range(last + 1)]
    out: list[float] = []
    for centre in x:
        # 視窗邊緣剛好落在格點上：另用一個遠大於捨入、遠小於格距的容差收進來。
        window = sorted((float(level_db[j]), cells[j]) for j in range(last + 1) if abs(x[j] - centre) <= width / 2 + 1e-12)
        whole, done, kept = math.fsum(cell for _, cell in window), 0.0, []
        for value, cell in window:
            start, stop = done / whole, (done + cell) / whole
            kept.append(max(0.0, min(stop, 1 - trim) - max(start, trim)) * value)
            done += cell
        out.append(math.fsum(kept) / (1 - 2 * trim))
    return np.asarray(out, dtype=np.float64)


def band_cells(frequencies: Curve, band: Band) -> tuple[list[int], list[float]]:
    """頻段裡有哪幾點、每點佔幾分之幾：格子以 log2 鄰點中點為界、兩端切到頻段上下界，總和 1。"""
    inside = [j for j, value in enumerate(frequencies) if band[0] <= value <= band[1]]
    x = [math.log2(float(frequencies[j])) for j in inside]
    edges = [math.log2(band[0]), *((a + b) / 2 for a, b in zip(x, x[1:], strict=False)), math.log2(band[1])]
    widths = [b - a for a, b in zip(edges, edges[1:], strict=False)]
    return inside, [width / math.fsum(widths) for width in widths]


def band_mean(frequencies: Curve, values: Curve, band: Band) -> float:
    inside, cells = band_cells(frequencies, band)
    return math.fsum(cell * float(values[j]) for j, cell in zip(inside, cells, strict=True))


def band_rms(frequencies: Curve, values: Curve, band: Band) -> float:
    return math.sqrt(band_mean(frequencies, values**2, band))


def off_own_line(frequencies: Curve, level_db: Curve) -> Curve:
    """扣掉它自己在擬合範圍裡每八度等權的最小平方直線。"""
    x = np.log2(frequencies)
    x_mean, y_mean = band_mean(frequencies, x, FIT), band_mean(frequencies, level_db, FIT)
    slope = (band_mean(frequencies, (x - x_mean) * (level_db - y_mean), FIT)
             / band_mean(frequencies, (x - x_mean) ** 2, FIT))
    return np.asarray(level_db - (y_mean + slope * (x - x_mean)), dtype=np.float64)


def curve_numbers(frequencies: Curve, seats: Seats) -> dict[str, float]:
    """一條主位加六個周圍點（dB）：寬凹洞、窄峰、低頻多寡（正＝多）、座位差。"""
    main = seats["main"]
    dip = np.maximum(-off_own_line(frequencies, slow_trimmed(frequencies, main)), 0.0)
    peak = np.maximum(off_own_line(frequencies, main), 0.0)
    return {
        "wide_dip_rms_low_db": band_rms(frequencies, dip, LOW), "wide_dip_rms_mid_db": band_rms(frequencies, dip, MID),
        "raw_peak_rms_low_db": band_rms(frequencies, peak, LOW), "raw_peak_rms_mid_db": band_rms(frequencies, peak, MID),
        "bass_balance_db": band_mean(frequencies, main, BASS) - band_mean(frequencies, main, MID),
        "seat_rms_db": math.fsum(band_rms(frequencies, seats[name] - main, SEAT) for name in DIRECTIONS) / len(DIRECTIONS),
    }


def expected(frequencies: Curve, speakers: Sequence[Seats]) -> dict[str, float]:
    """整把尺的答案：兩條（左右）取平均再加左右差；一條（相干疊加）沒有左右差這一項。"""
    each = [curve_numbers(frequencies, seats) for seats in speakers]
    out = {name: math.fsum(item[name] for item in each) / len(each) for name in each[0]}
    out["bass_deficit_db"] = max(0.0, -out.pop("bass_balance_db"))  # 先左右平均、再截零
    difference = 0.0
    if len(speakers) == 2:
        # 左右各自先去頭去尾平滑、再相減（#2161，Florian 2026-12-25）；不是先相減再平滑，兩種排序不同、答案不同。
        smoothed = [slow_trimmed(frequencies, seats["main"]) for seats in speakers]
        difference = out["lr_diff_rms_mid_db"] = band_rms(frequencies, smoothed[0] - smoothed[1], MID)
    out["axis_low"] = WIDE_DIP_WEIGHT * out["wide_dip_rms_low_db"] + out["raw_peak_rms_low_db"] + out["bass_deficit_db"]
    out["axis_mid"] = WIDE_DIP_WEIGHT * out["wide_dip_rms_mid_db"] + out["raw_peak_rms_mid_db"] + difference
    out["axis_seat"] = out["seat_rms_db"]
    out["sum3"] = out["axis_low"] + out["axis_mid"] + out["axis_seat"]
    return out


def comb_curve(frequencies: Curve, higher_octaves: float = 0.0) -> Curve:
    """直達聲加五條反射的干涉曲線（dB）：每隔幾十赫茲一個窄洞，像房間裡的頻響，但延遲與大小都是編的。

    ``higher_octaves`` 是整條往高頻挪幾個八度：洞的形狀一樣，只是位置沒對準。"""
    hz = np.asarray(frequencies, dtype=np.float64) / 2.0**higher_octaves
    paths = ((0.007, 0.8), (0.012, -0.7), (0.019, 0.6), (0.027, 0.55), (0.036, -0.5))  # （晚幾秒、相對直達的大小）
    return np.asarray(70.0 + 20.0 * np.log10(np.abs(1.0 + sum(size * np.exp(-2j * math.pi * hz * late) for late, size in paths))))


def flat_seats(frequencies: Curve, level_db: float = 0.0) -> dict[str, Curve]:
    return {name: np.full(len(frequencies), level_db) for name in ("main", *DIRECTIONS)}


def rough_seats(frequencies: Curve, seed: int) -> dict[str, Curve]:
    """一支喇叭七個位置的合成曲線：寬凹洞、30–100 Hz 尖峰、單點針洞、30–60 Hz 缺低頻，周圍六點各自不同；每顆種子位置不同。"""
    x = np.log2(frequencies)
    rng = np.random.default_rng(seed)

    def bump(centre_hz: float, height: float, width: float) -> Curve:
        return np.asarray(height * np.exp(-0.5 * ((x - math.log2(centre_hz)) / width) ** 2))

    shift = 1.0 + 0.08 * float(rng.uniform(-1, 1))
    main = (-1.2 * (x - math.log2(100.0)) + bump(74.0 * shift, -11.0, 0.14) + bump(160.0 * shift, -8.0, 0.12)
            + bump(47.0 * shift, 13.0, 0.02) + bump(205.0 * shift, 7.0, 0.03)
            - 5.0 / (1.0 + np.exp(14.0 * (x - math.log2(58.0)))) + rng.normal(0.0, 0.8, len(frequencies)))
    main[int(np.argmin(np.abs(frequencies - 131.0 * shift)))] -= 32.0  # 單點針洞
    seats = {"main": np.asarray(main, dtype=np.float64)}
    for index, name in enumerate(DIRECTIONS):
        seats[name] = np.asarray(main + bump(60.0 + 30.0 * index, 1.5 + index, 0.2) + rng.normal(0.0, 0.5, len(frequencies)))
    return seats


def energies(left: Seats, right: Seats, axis: LowFrequencyAxis = LowFrequencyAxis.SEARCH_48) -> StageOneLowFrequencyInput:
    """兩支喇叭的 dB 曲線換成產品吃的能量輸入。"""
    return candidate(*(speaker(seats["main"], {name: seats[name] for name in DIRECTIONS}, frequencies=axis_hz(axis), speaker_id=side)
                       for side, seats in (("left", left), ("right", right))), axis=axis)
