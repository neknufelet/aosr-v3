"""三項低頻尺的凍結契約（票 #1977，老闆 2026-12-16 第 2 波第 1、4 題）：量法設定、複數聲壓輸入、量測結果與分數。

能量輸入沿用第一階段那一份（``StageOneLowFrequencyInput``：每支喇叭 × 主位＋前後左右上下六點）；這裡只另加
「補存複數聲壓」要用的輸入。頻段、平滑寬度與截尾比例跟著結果存（``ThreeAxisMeasureSettings``），數字的唯一住處是
品質登記簿。欄位名用角色字（low＝超低頻那一段、mid＝中低頻那一段），不把頻率寫進名字：登記簿改了頻段，名字不會說謊。
"""
from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.quality_targets import EntryStatus
from aosr.scoring.contract_base import FrequencyRange
from aosr.scoring.contract_base import FrozenModel as _FrozenModel
from aosr.scoring.stage_one_low_frequency_contract import (
    STAGE_ONE_SURROUNDING_DIRECTIONS,
    IdealSourceAssumption,
    IdealSourceAssumptionText,
    StageOneLowFrequencyInput,
    StageOneSeatCurve,
    StageOneSpeakerCurves,
)


# v2（#2161，Florian 2026-12-25）：左右差改成兩支主位各自去頭去尾平滑再相減；v1 是沒平滑直接相減，其餘每一項逐位相同。
# v1 只供讀回與查證：准讀、准照當時的版本核分數，不准拿去跟 v2 一起合分或排名。
THREE_AXIS_EVALUATOR_VERSION: Final = "aosr.scoring.low_frequency_three_axis.v2"
THREE_AXIS_SCORE_VERSION: Final = "aosr.scoring.low_frequency_three_axis_score.v2"
ThreeAxisEvaluatorVersion = Literal["aosr.scoring.low_frequency_three_axis.v1", "aosr.scoring.low_frequency_three_axis.v2"]
ThreeAxisScoreVersion = Literal["aosr.scoring.low_frequency_three_axis_score.v1", "aosr.scoring.low_frequency_three_axis_score.v2"]
# 哪一版量法配哪一版分數；存檔兩格對不上就是壞檔。
SCORE_VERSIONS: Final[dict[ThreeAxisEvaluatorVersion, ThreeAxisScoreVersion]] = {
    "aosr.scoring.low_frequency_three_axis.v1": "aosr.scoring.low_frequency_three_axis_score.v1",
    THREE_AXIS_EVALUATOR_VERSION: THREE_AXIS_SCORE_VERSION,
}
ComponentName = Literal[
    "wide_dip_rms_low_db", "raw_peak_rms_low_db", "bass_deficit_db",
    "wide_dip_rms_mid_db", "raw_peak_rms_mid_db", "lr_diff_rms_mid_db", "seat_rms_db",
]
AxisName = Literal["axis_low", "axis_mid", "axis_seat"]
LR_DIFFERENCE: Final[ComponentName] = "lr_diff_rms_mid_db"
# 哪一項進哪一軸：老闆定的結構，登記簿的權重表必須剛好是這幾列。
AXIS_COMPONENTS: Final[dict[AxisName, tuple[ComponentName, ...]]] = {
    "axis_low": ("wide_dip_rms_low_db", "raw_peak_rms_low_db", "bass_deficit_db"),
    "axis_mid": ("wide_dip_rms_mid_db", "raw_peak_rms_mid_db", LR_DIFFERENCE),
    "axis_seat": ("seat_rms_db",),
}
# speaker_pair＝左右兩支各自量、取平均再加左右差；coherent_sum＝兩支複數聲壓相加後的那一條，沒有左右差。
# 兩種的軸 2 少一項，分數不能互相比。
Basis = Literal["speaker_pair", "coherent_sum"]
COHERENT_SUM_ID: Final = "coherent_sum"
# 每種量法剛好幾條曲線：左右各一條；相干疊加是兩支相加後的那一條，不是只有一支喇叭。
_CURVE_COUNT: Final[dict[Basis, int]] = {"speaker_pair": 2, "coherent_sum": 1}
_NonNegative = Annotated[float, Field(ge=0.0)]
_CurveInputConfig = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=True)


class ThreeAxisReasonCode(StrEnum):
    """不可估的原因；不填零、不內插、不外插。前五個跟第一階段低音量測同字面值、同意思。"""

    FREQUENCY_AXIS_MISMATCH = "frequency_axis_mismatch"
    MISSING_DECLARED_POINT = "missing_declared_point"
    NON_POSITIVE_ENERGY = "non_positive_energy"
    INSUFFICIENT_POINTS = "insufficient_points"
    SCORING_RANGE_GAP = "scoring_range_gap"
    # 不是剛好兩支喇叭：沒有左右差可量。
    SPEAKER_PAIR_REQUIRED = "speaker_pair_required"


class ThreeAxisMeasureSettings(_FrozenModel):
    """怎麼量：各頻段（Hz，含端點）、平滑窗寬（八度）、窗內由小到大排好後每端截掉的權重。"""

    line_fit_range_hz: FrequencyRange
    low_band_hz: FrequencyRange
    mid_band_hz: FrequencyRange
    bass_range_hz: FrequencyRange
    bass_reference_range_hz: FrequencyRange
    seat_range_hz: FrequencyRange
    smoothing_width_octave: Annotated[float, Field(gt=0.0)]
    trim_per_end: _NonNegative

    @property
    def ranges(self) -> tuple[FrequencyRange, ...]:
        return (self.line_fit_range_hz, self.low_band_hz, self.mid_band_hz,
                self.bass_range_hz, self.bass_reference_range_hz, self.seat_range_hz)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if any(lower >= upper for lower, upper in self.ranges):
            raise ValueError("三項低頻尺的每一段頻率範圍都必須遞增")
        if self.trim_per_end + self.trim_per_end >= 1:
            raise ValueError("兩端截掉的權重加起來必須小於 1，不然窗內沒有東西可平均")
        return self


class PressureSeatCurve(BaseModel):
    """一支喇叭在一個座位的複數聲壓；None 是那個頻點沒有值。"""

    model_config = _CurveInputConfig

    receiver_id: str = Field(min_length=1)
    direction_relative_to_primary: str | None
    report_id: str = Field(min_length=1)
    frequencies_hz: tuple[float, ...] = Field(min_length=1)
    pressure: tuple[complex | None, ...]

    def energy(self) -> StageOneSeatCurve:
        """|p|²：第一階段那份能量輸入的一條；頻率軸與方向的檢查由那一型守。"""
        return StageOneSeatCurve(
            receiver_id=self.receiver_id, direction_relative_to_primary=self.direction_relative_to_primary,
            report_id=self.report_id, frequencies_hz=self.frequencies_hz,
            fem_energy=tuple(None if value is None else _energy(value) for value in self.pressure),
        )


def _energy(pressure: complex) -> float:
    """|p|²；大到溢位就是無限大，由評估器回不可估。"""
    size = math.hypot(pressure.real, pressure.imag)
    return size * size


class SpeakerPressures(BaseModel):
    """一支喇叭在主位與六個周圍點的複數聲壓。"""

    model_config = _CurveInputConfig

    speaker_id: str = Field(min_length=1)
    primary: PressureSeatCurve
    surrounding: tuple[PressureSeatCurve, ...] = Field(min_length=1)

    def energies(self) -> StageOneSpeakerCurves:
        return StageOneSpeakerCurves(speaker_id=self.speaker_id, primary=self.primary.energy(),
                                     surrounding=tuple(seat.energy() for seat in self.surrounding))


class ThreeAxisPressureInput(BaseModel):
    """一個候選兩支喇叭的複數聲壓：同一個聲源強度與相位基準，才可以直接相加。"""

    model_config = _CurveInputConfig

    candidate_id: str = Field(min_length=1)
    low_frequency_axis: LowFrequencyAxis
    speakers: tuple[SpeakerPressures, ...] = Field(min_length=1)

    def speaker_energies(self) -> StageOneLowFrequencyInput:
        """左右各自量那一版要的能量輸入。"""
        return StageOneLowFrequencyInput(
            candidate_id=self.candidate_id, low_frequency_axis=self.low_frequency_axis,
            speakers=tuple(speaker.energies() for speaker in self.speakers),
        )

    @model_validator(mode="after")
    def _seats_follow_the_energy_contract(self) -> Self:
        """座位組、方向、代號與頻率軸的規矩只住能量那一份：照它建一次，過不了就在這裡拒收。"""
        self.speaker_energies()
        return self


class CurveExtreme(_FrozenModel):
    """一段頻率裡最差的那一點：多少 dB、在哪個頻率、哪一支喇叭；只列出、不計分。"""

    speaker_id: str = Field(min_length=1)
    frequency_hz: Annotated[float, Field(gt=0.0)]
    value_db: _NonNegative


class ThreeAxisSeatDifference(_FrozenModel):
    """一個周圍點對主位逐頻 dB 差的均方根；不扣直線、不扣平均。"""

    speaker_id: str = Field(min_length=1)
    receiver_id: str = Field(min_length=1)
    direction_relative_to_primary: str = Field(min_length=1)
    difference_rms_db: _NonNegative


class ThreeAxisCurveMeasures(_FrozenModel):
    """一條主位曲線（一支喇叭，或兩支相干疊加）自己的量。"""

    speaker_id: str = Field(min_length=1)
    primary_report_id: str = Field(min_length=1)
    wide_dip_rms_low_db: _NonNegative
    wide_dip_rms_mid_db: _NonNegative
    raw_peak_rms_low_db: _NonNegative
    raw_peak_rms_mid_db: _NonNegative
    # 低頻那一段的平均 dB 減對照那一段：正＝多、負＝缺。缺多少要先跨喇叭平均再截零，所以這裡留正負號。
    bass_balance_db: float
    seat_rms_db: _NonNegative
    seats: tuple[ThreeAxisSeatDifference, ...] = Field(min_length=1)

    @property
    def seat_group(self) -> frozenset[tuple[str, str]]:
        """周圍點的（代號、方向）；同一份量測的每條曲線要一樣。"""
        return frozenset((seat.receiver_id, seat.direction_relative_to_primary) for seat in self.seats)

    @model_validator(mode="after")
    def _seats_add_up(self) -> Self:
        """周圍點剛好六個方向各一次、都是這條曲線的；平均跟六點逐位對得上（評估器同一條算式，JSON 來回不掉位數）。"""
        directions = [seat.direction_relative_to_primary for seat in self.seats]
        if len(directions) != len(STAGE_ONE_SURROUNDING_DIRECTIONS) or set(directions) != STAGE_ONE_SURROUNDING_DIRECTIONS:
            raise ValueError(f"量測的周圍方向必須剛好是 {sorted(STAGE_ONE_SURROUNDING_DIRECTIONS)} 各一次，收到 {sorted(directions)}")
        if len({seat.receiver_id for seat in self.seats}) != len(self.seats):
            raise ValueError("量測的周圍座位代號不可重複")
        if any(seat.speaker_id != self.speaker_id for seat in self.seats):
            raise ValueError("量測的周圍座位記的喇叭不是這條曲線的喇叭")
        if self.seat_rms_db != math.fsum(seat.difference_rms_db for seat in self.seats) / len(self.seats):
            raise ValueError("座位差必須等於周圍六點的平均")
        return self


class ThreeAxisPayload(_FrozenModel):
    """每條曲線各自的量、左右差，與四個最差點、最差座位。"""

    curves: tuple[ThreeAxisCurveMeasures, ...] = Field(min_length=1)
    # 相干疊加那一版沒有這一項，是 None、不是 0。
    lr_diff_rms_mid_db: _NonNegative | None
    worst_wide_dip_low: CurveExtreme
    worst_wide_dip_mid: CurveExtreme
    worst_raw_peak_low: CurveExtreme
    worst_raw_peak_mid: CurveExtreme
    worst_seat: ThreeAxisSeatDifference

    @model_validator(mode="after")
    def _points_belong_to_the_curves(self) -> Self:
        """每條曲線同一組周圍點（一條缺件不准被另一條遮住）；最差點與最差座位都指得回這幾條曲線。"""
        if len({curve.seat_group for curve in self.curves}) != 1:
            raise ValueError("每條曲線必須是同一組周圍點（代號、方向）")
        names = {curve.speaker_id for curve in self.curves}
        worst = (self.worst_wide_dip_low, self.worst_wide_dip_mid, self.worst_raw_peak_low, self.worst_raw_peak_mid)
        if any(point.speaker_id not in names for point in worst) or not any(self.worst_seat in curve.seats for curve in self.curves):
            raise ValueError("最差點的喇叭或最差座位不在量到的曲線裡")
        return self


class ThreeAxisUnavailable(_FrozenModel):
    """哪一支喇叭為什麼不可估；整個候選的問題（不是兩支喇叭）沒有喇叭代號。"""

    speaker_id: str | None
    reason_code: ThreeAxisReasonCode


class ThreeAxisEvaluation(_FrozenModel):
    """一個候選的量測：只有量到的東西與怎麼量的，不含權重；任一支不可估整個候選不可估。"""

    evaluator_version: ThreeAxisEvaluatorVersion
    candidate_id: str = Field(min_length=1)
    basis: Basis
    low_frequency_axis: LowFrequencyAxis
    measure: ThreeAxisMeasureSettings
    state: Literal["measured", "unavailable"]
    payload: ThreeAxisPayload | None
    unavailable: tuple[ThreeAxisUnavailable, ...]
    assumption: IdealSourceAssumption
    assumption_text: IdealSourceAssumptionText

    @property
    def reason_codes(self) -> tuple[ThreeAxisReasonCode, ...]:
        found = {item.reason_code for item in self.unavailable}
        return tuple(code for code in ThreeAxisReasonCode if code in found)

    @model_validator(mode="after")
    def _state_matches_content(self) -> Self:
        measured = self.state == "measured"
        if measured != (self.payload is not None) or measured == bool(self.unavailable):
            raise ValueError("measured 必帶 payload 且無原因；unavailable 無 payload 且必帶原因")
        if self.payload is not None and (self.payload.lr_diff_rms_mid_db is None) != (self.basis == "coherent_sum"):
            raise ValueError("左右各自量必帶左右差；相干疊加沒有左右差")
        return self

    @model_validator(mode="after")
    def _curves_fit_the_basis(self) -> Self:
        """左右各自量剛好兩支不同的喇叭各一條；相干疊加剛好一條，代號是疊加那一條自己的。"""
        if self.payload is None:
            return self
        names = [curve.speaker_id for curve in self.payload.curves]
        if len(names) != _CURVE_COUNT[self.basis]:
            raise ValueError(f"{self.basis} 必須剛好 {_CURVE_COUNT[self.basis]} 條曲線，收到 {len(names)} 條")
        if len(set(names)) != len(names):
            raise ValueError("左右各自量必須是兩支不同的喇叭")
        if self.basis == "coherent_sum" and names != [COHERENT_SUM_ID]:
            raise ValueError(f"相干疊加那一條的代號必須是 {COHERENT_SUM_ID}，收到 {names}")
        return self


class ThreeAxisComponent(_FrozenModel):
    """一個細項：原始 dB、較差參考、權重與它在那一軸裡的份量（權重 × dB ÷ 較差參考）。"""

    name: ComponentName
    axis: AxisName
    value_db: _NonNegative
    worse_reference_db: Annotated[float, Field(gt=0.0)]
    weight: Annotated[float, Field(gt=0.0)]
    weighted_cost: _NonNegative

    @model_validator(mode="after")
    def _cost_follows_the_parts(self) -> Self:
        """份量跟合分那一步同一條算式（先除較差參考、再乘權重），逐位相等。"""
        if self.weighted_cost != self.weight * (self.value_db / self.worse_reference_db):
            raise ValueError(f"{self.name} 的份量跟它的權重、dB 與較差參考對不上")
        return self


class ThreeAxisScore(_FrozenModel):
    """三軸與三項和（都是越小越好）。第一階段看三軸、不看 ``sum3``；``sum3`` 給第二階段低頻頻響那一類用。"""

    score_version: ThreeAxisScoreVersion
    candidate_id: str = Field(min_length=1)
    basis: Basis
    state: Literal["scored", "unavailable"]
    components: tuple[ThreeAxisComponent, ...]
    axis_low: _NonNegative | None
    axis_mid: _NonNegative | None
    axis_seat: _NonNegative | None
    # 三軸相加時各軸的權重：少了它，單獨一份分數核不出 ``sum3`` 有沒有被改過。
    axis_weights: tuple[tuple[AxisName, _NonNegative], ...]
    sum3: _NonNegative | None
    reason_codes: tuple[ThreeAxisReasonCode, ...]
    settings_status: EntryStatus
    settings_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    assumption: IdealSourceAssumption
    assumption_text: IdealSourceAssumptionText

    @model_validator(mode="after")
    def _state_matches_content(self) -> Self:
        scored = self.state == "scored"
        filled = (bool(self.components), *(value is not None for value in (self.axis_low, self.axis_mid, self.axis_seat, self.sum3)))
        if any(item != scored for item in filled) or scored == bool(self.reason_codes):
            raise ValueError("scored 必帶細項、三軸與三項和且無原因；unavailable 反過來")
        return self

    @model_validator(mode="after")
    def _components_fit_the_basis(self) -> Self:
        """細項剛好是這一種量法該有的那幾個、各一次、歸對軸：左右各自量有左右差，相干疊加沒有。"""
        want = [(name, axis) for axis, names in AXIS_COMPONENTS.items() for name in names
                if self.basis == "speaker_pair" or name != LR_DIFFERENCE]
        if self.state == "scored" and [(item.name, item.axis) for item in self.components] != want:
            raise ValueError(f"{self.basis} 的細項必須剛好是 {[name for name, _ in want]} 各一次，而且歸對軸")
        return self

    @model_validator(mode="after")
    def _totals_add_up(self) -> Self:
        """軸分是那一軸細項份量的加總，三項和是三軸乘軸權重的加總；跟合分同一條算式、逐位相等。

        只守得住自己前後一致：整份一起改成另一套數字，要拿存下的量測與設定重算才看得出來（第一階段結果檔就是這樣核）。
        """
        if tuple(name for name, _ in self.axis_weights) != tuple(AXIS_COMPONENTS):
            raise ValueError("三軸相加的權重必須剛好是三軸各一次")
        totals = {"axis_low": self.axis_low, "axis_mid": self.axis_mid, "axis_seat": self.axis_seat}
        parts: list[float] = []
        for axis, weight in self.axis_weights:
            total = totals[axis]
            if total is None:
                return self
            if total != math.fsum(item.weighted_cost for item in self.components if item.axis == axis):
                raise ValueError(f"{axis} 的軸分跟它的細項加起來不同")
            parts.append(weight * total)
        if self.sum3 != math.fsum(parts):
            raise ValueError("三項和跟三軸乘軸權重加起來不同")
        return self
