"""低頻分頁圖上方那兩格與圖上的淡底：扣最多的那一項在哪個頻率、左右差主要在哪一段。

只讀存下的評估、照登記簿合好的分數與計分用的曲線，不改也不重訂任何分數：
- 寬凹洞、窄峰：評估存下的最差那一點，左右各伸半個平滑窗（那一點的值就是從這麼寬的一窗來的）。
- 缺低頻：登記簿的低音那一段。
- 左右差、座位差：這兩項是一整段的均方根、沒有存最差點，所以找計分那一段裡「裝得下一半以上」的最短一段，
  頻率權重同量法（每八度等權、格子切到上下界）。一半是「主要」兩個字的意思，不是另訂的分貝門檻。
  左右差跟計分一樣，左右各自先去頭去尾平滑再相減（#2161），用的就是計分那把尺；座位差計分沒平滑，這裡也不平滑。

圖上最多標兩處：扣最多的那一項一定標；左右差只在它是中低頻那幾項裡扣最多的時候標，兩支本來就很貼的房間不會被標一段。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from aosr.gui.labels import LABELS
from aosr.scoring.contract_base import FrequencyRange
from aosr.scoring.low_frequency_three_axis import _Ruler
from aosr.scoring.low_frequency_three_axis_contract import (
    LR_DIFFERENCE, CurveExtreme, ThreeAxisComponent, ThreeAxisEvaluation, ThreeAxisPayload, ThreeAxisScore)

# 每種細項：上面那一格的第一行、圖上淡底的標註。
_WORDS = {
    "wide_dip": ("扣最多的是寬凹洞，最深在", "寬凹洞最深"),
    "raw_peak": ("扣最多的是窄峰，最高在", "窄峰最高"),
    "bass_deficit": ("扣最多的是低頻不夠", "這段低頻不夠"),
    "seat_rms": ("扣最多的是座位差，主要在", "座位差主要在這段"),
    "lr_diff": ("扣最多的是左右差，主要在", "左右差主要在這段"),
}


class ScoredCurve(BaseModel):
    """低頻計分用的那一條：存檔逐點的有限元素能量換成 dB；沒有那個能量的頻率點不在裡面。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    role: str
    receiver_id: str
    receiver_role: str
    frequencies_hz: tuple[float, ...]
    level_db: tuple[float | None, ...]


class LowFrequencyPlace(BaseModel):
    """一格：第一行、大字（頻率）、小字；``marked`` 才在圖上標淡底，``roles`` 那幾支都看得到時才標。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    component: str
    title_text: str
    place_text: str
    note_text: str
    mark_text: str
    low_hz: float
    high_hz: float
    marked: bool
    roles: tuple[str, ...]


def scored_range_text(evaluation: ThreeAxisEvaluation) -> str:
    """三項低頻尺看的頻率範圍（超低頻、中低頻、座位三段合起來）。"""
    measure = evaluation.measure
    bands = (measure.low_band_hz, measure.mid_band_hz, measure.seat_range_hz)
    return f"{min(low for low, _ in bands):g}–{max(high for _, high in bands):g} Hz"


def main_stretch(frequencies: Sequence[float], squares: Sequence[float], bounds: FrequencyRange) -> FrequencyRange | None:
    """``bounds`` 裡連續、裝得下一半以上的最短一段（以八度量寬；一樣短取低的）；整段都是零就沒有。"""
    rows = [(math.log2(hz), square) for hz, square in zip(frequencies, squares, strict=True) if bounds[0] <= hz <= bounds[1]]
    if not rows:
        return None
    middles = [(left + right) / 2 for (left, _), (right, _) in zip(rows, rows[1:], strict=False)]
    edges = [math.log2(bounds[0]), *middles, math.log2(bounds[1])]
    shares = [square * (edges[at + 1] - edges[at]) for at, (_, square) in enumerate(rows)]
    total = math.fsum(shares)
    if total <= 0:
        return None
    best: tuple[float, float] | None = None
    for start in range(len(rows)):
        held = 0.0
        for stop in range(start, len(rows)):
            held += shares[stop]
            if held + held >= total:
                if best is None or edges[stop + 1] - edges[start] < best[1] - best[0]:
                    best = (edges[start], edges[stop + 1])
                break
    return None if best is None else (2.0 ** best[0], 2.0 ** best[1])


def _squares(first: ScoredCurve, second: ScoredCurve) -> list[float] | None:
    """兩條逐點 dB 差的平方；頻率點不同或有缺值就不比。"""
    if first.frequencies_hz != second.frequencies_hz:
        return None
    gaps = [None if a is None or b is None else (a - b) ** 2 for a, b in zip(first.level_db, second.level_db, strict=True)]
    return [gap for gap in gaps if gap is not None] if None not in gaps else None


def _left_right_stretch(curves: Sequence[ScoredCurve], evaluation: ThreeAxisEvaluation) -> FrequencyRange | None:
    """左右差主要在哪一段：兩支主位各自用計分那把尺平滑再相減；只有一個頻點的尖針進不了分數，也不會被標出來。

    不是剛好兩支，或宣告軸上計分讀得到的頻率點有缺，就不指。"""
    ruler = _Ruler.on(evaluation.low_frequency_axis, evaluation.measure)
    axis = [float(hz) for hz in ruler.frequencies]
    mains = [dict(zip(curve.frequencies_hz, curve.level_db, strict=True)) for curve in curves if curve.receiver_role == "primary"]
    levels = [[level for hz in axis if (level := main.get(hz)) is not None] for main in mains]
    if len(levels) != 2 or any(len(level) != len(axis) for level in levels):
        return None
    left, right = (ruler.smooth(np.asarray(level, dtype=np.float64)) for level in levels)
    return main_stretch(axis, [float(gap) ** 2 for gap in left - right], evaluation.measure.mid_band_hz)


def _seat_stretch(curves: Sequence[ScoredCurve], bounds: FrequencyRange) -> FrequencyRange | None:
    mains = {curve.role: curve for curve in curves if curve.receiver_role == "primary"}
    rows = [_squares(curve, mains[curve.role]) for curve in curves
            if curve.receiver_role == "surrounding" and curve.role in mains]
    whole = [row for row in rows if row is not None]
    if not whole or len(whole) != len(rows) or len({len(row) for row in whole}) != 1:
        return None
    axis = next(iter(mains.values())).frequencies_hz
    return main_stretch(axis, [math.fsum(column) for column in zip(*whole, strict=True)], bounds)


def _stretch(name: str, evaluation: ThreeAxisEvaluation, payload: ThreeAxisPayload, curves: Sequence[ScoredCurve],
             roles: Mapping[str, str]) -> tuple[FrequencyRange | None, tuple[str, ...]]:
    """這一項的位置，與要看得到哪幾支才標（最差那一點只屬於一支；其餘每一支都要在）。"""
    measure, worst = evaluation.measure, dict[str, CurveExtreme]({
        "wide_dip_rms_low_db": payload.worst_wide_dip_low, "wide_dip_rms_mid_db": payload.worst_wide_dip_mid,
        "raw_peak_rms_low_db": payload.worst_raw_peak_low, "raw_peak_rms_mid_db": payload.worst_raw_peak_mid})
    if name in worst:
        point, reach = worst[name], 2.0 ** (measure.smoothing_width_octave / 2)
        return (point.frequency_hz / reach, point.frequency_hz * reach), (roles[point.speaker_id],)
    both = tuple(roles[curve.speaker_id] for curve in payload.curves)
    if name == LR_DIFFERENCE:
        return _left_right_stretch(curves, evaluation), both
    return (_seat_stretch(curves, measure.seat_range_hz) if name == "seat_rms_db" else measure.bass_range_hz), both


def _round_hz(value: float) -> str:
    """給人看的頻率：兩位有效數字（201.6 寫 200、71.3 寫 71）。"""
    return f"{float(f'{value:.2g}'):g}"


def _place_text(stretch: FrequencyRange, *, one_point: bool) -> str:
    """最差點寫一個頻率；一段寫頭尾，窄到頭尾寫出來一樣就也只寫一個。"""
    low, high = (_round_hz(value) for value in stretch)
    return f"約 {_round_hz(math.sqrt(stretch[0] * stretch[1]))} Hz" if one_point or low == high else f"{low}–{high} Hz"


def low_frequency_places(evaluation: ThreeAxisEvaluation, score: ThreeAxisScore | None, curves: Sequence[ScoredCurve],
                         roles: Mapping[str, str]) -> tuple[LowFrequencyPlace, ...]:
    """扣最多的那一項，再加左右差（它就是扣最多的那一項時只有一格）；合不了分或不是左右各自量的，一格都沒有。

    ``roles`` 是喇叭代號 → 聲道角色。扣幾分是細項的份量乘上那一軸的權重，同「變差最多」那一格，加起來就是低頻扣分。
    """
    payload = evaluation.payload
    if score is None or score.sum3 is None or payload is None or evaluation.basis != "speaker_pair":
        return ()
    weights, whole = dict(score.axis_weights), score.sum3

    def cost(item: ThreeAxisComponent) -> float:
        return weights[item.axis] * item.weighted_cost

    top = max(score.components, key=cost)
    side = next(item for item in score.components if item.name == LR_DIFFERENCE)
    side_leads = all(cost(side) >= cost(item) for item in score.components if item.axis == side.axis)
    out = []
    for item in (top,) if top is side else (top, side):
        stretch, needed = _stretch(item.name, evaluation, payload, curves, roles)
        if stretch is None or float(f"{cost(item):.1f}") <= 0:  # 寫出來是 0.0 就不指位置
            continue
        title, mark = next(words for key, words in _WORDS.items() if item.name.startswith(key))
        note = (f"{LABELS[item.name]}扣 {cost(item):.1f}，低頻總共扣 {whole:.1f}" if item is top
                else f"左右相差 {item.value_db:.1f} dB，扣 {cost(item):.1f}")
        out.append(LowFrequencyPlace(
            component=item.name, title_text=title if item is top else "左右差主要在",
            place_text=_place_text(stretch, one_point=item.name.startswith(("wide_dip", "raw_peak"))), note_text=note,
            mark_text=mark, low_hz=stretch[0], high_hz=stretch[1], marked=item is top or side_leads, roles=needed))
    return tuple(out)
