"""第一階段低音量測的凍結契約（票 #558）：輸入曲線、每支喇叭的兩個分項與列出不計分的量。

照 ``contract.py`` 開頭「新的類別 payload 住自己的模組」的做法另開一支；這一份不進七類候選包
（category payload，七類評估的數字那一塊），也不走排名層，是第一階段另外交給搜尋的篩選量。
原因碼用本模組自己的列舉，不往 ``contract_base`` 的共用列舉加——那份彙整照宣告順序排。
"""
from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.scoring.contract_base import Feature
from aosr.scoring.contract_base import FrequencyRange
from aosr.scoring.contract_base import FrozenModel as _FrozenModel


STAGE_ONE_LOW_FREQUENCY_EVALUATOR_VERSION: Final = "aosr.scoring.stage_one_low_frequency.v1"
# 機器讀的假設標示（assumption label，固定字面值）與給人看的那一句；後一句照老闆 2026-10-19 原話逐字
# （#558 第 ② 塊第 3 題之二，三階段紙第一階段那條收錄），不改寫、不縮短。
IDEAL_SOURCE_ASSUMPTION: Final = "ideal_source_no_loudspeaker_low_frequency_rolloff"
IDEAL_SOURCE_ASSUMPTION_TEXT: Final = (
    "未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同"
)
IdealSourceAssumption = Literal["ideal_source_no_loudspeaker_low_frequency_rolloff"]
IdealSourceAssumptionText = Literal[
    "未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同"
]
# 吃哪一欄：報表逐點表的有限元素能量（FEM energy，有限元素那一路的能量），不吃三路接合的總能量
# ——總能量在交接帶混進幾何路，聲源用解析指向性時還帶指向性，跟「理想聲源、沒有額外聲源修正」衝突。
EnergyColumn = Literal["fem_energy"]
# 主位四周的周圍點方向（direction，相對主位的方向字）：老闆定「沿用七點、各方向 10 公分」，前後左右上下
# 六個都要在、不多不少，方向字照座位組 ``receiver_set.primary_cross`` 的寫法。
STAGE_ONE_SURROUNDING_DIRECTIONS: Final[frozenset[str]] = frozenset(
    {"front", "back", "left", "right", "up", "down"}
)
_CurveInputConfig = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=True)


class StageOneReasonCode(StrEnum):
    """一支喇叭第一階段低音不可估的原因；不填零、不內插、不外插。"""

    # 曲線在計分範圍裡出現宣告軸上沒有的頻率（不內插去對齊）。
    FREQUENCY_AXIS_MISMATCH = "frequency_axis_mismatch"
    # 宣告軸在計分範圍裡的某個點，有座位沒交那一列或有限元素值是 None（少交的頻率不補成假資料）。
    MISSING_DECLARED_POINT = "missing_declared_point"
    # 計分範圍裡的能量有非有限或非正的值（取不了 dB）。
    NON_POSITIVE_ENERGY = "non_positive_energy"
    # 計分範圍裡的點少到定不出一條直線。
    INSUFFICIENT_POINTS = "insufficient_points"
    # 宣告軸本身蓋不住計分範圍（上下界當虛擬點判出缺段）：不外插。
    SCORING_RANGE_GAP = "scoring_range_gap"


def _pressure_energy(pressure: complex) -> float:
    """跟有限元素那一路同一條純量公式；大到溢位時回無限大，跟任何有限的能量都對不上，不讓溢位錯誤穿出驗證。"""
    try:
        return float(abs(pressure) ** 2)
    except OverflowError:
        return math.inf


class StageOneSeatCurve(BaseModel):
    """一支喇叭在一個座位的低頻能量曲線；``fem_energy`` 的 None 是那個頻點沒有有限元素值。

    能量准收非有限與非正值，那是評估器要回「不可估」的情形，不在建構時就把證據擋掉；
    頻率軸必須有限、為正、嚴格遞增，而且與能量等長。

    複數聲壓（#1982）選配：有的話實部虛部一起給、每點有限，而且 ``float(abs(p) ** 2)`` 跟那一點的能量逐位相等
    （有限元素那一路算能量的同一條純量公式）；沒有就是舊分片或別的來源，序列化時整格不寫，舊檔逐字不變。
    帶聲壓時能量也必須每點有限：平方溢位成無限大的那一點寫成 JSON 會變 null、讀不回來，所以在這裡就拒收。
    """

    model_config = _CurveInputConfig

    receiver_id: str = Field(min_length=1)
    # 主位是 None；周圍點寫相對主位的方向（direction，例如 front、up），照座位組的寫法。
    direction_relative_to_primary: str | None
    report_id: str = Field(min_length=1)
    frequencies_hz: tuple[float, ...] = Field(min_length=1)
    fem_energy: tuple[float | None, ...]
    fem_pressure_real: tuple[float, ...] | None = Field(default=None, exclude_if=lambda v: v is None)
    fem_pressure_imag: tuple[float, ...] | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def pressures(self) -> tuple[complex, ...] | None:
        """這條曲線的複數聲壓；沒存就是 None。"""
        if self.fem_pressure_real is None or self.fem_pressure_imag is None:
            return None
        return tuple(complex(real, imag) for real, imag in zip(self.fem_pressure_real, self.fem_pressure_imag, strict=True))

    @model_validator(mode="after")
    def _pressures_are_the_source_of_the_energy(self) -> Self:
        real, imag = self.fem_pressure_real, self.fem_pressure_imag
        if real is None and imag is None:
            return self
        if real is None or imag is None:
            raise ValueError("複數聲壓的實部與虛部必須同時存在或同時省略")
        if len(real) != len(self.fem_energy) or len(imag) != len(self.fem_energy):
            raise ValueError("複數聲壓必須與 fem_energy 等長")
        if not all(math.isfinite(value) for value in (*real, *imag)):
            raise ValueError("複數聲壓的實部與虛部必須都是有限值")
        energies = [energy for energy in self.fem_energy if energy is not None and math.isfinite(energy)]
        if len(energies) != len(self.fem_energy):
            raise ValueError("帶複數聲壓時，每一點的 fem_energy 都必須是有限值")
        if any(_pressure_energy(complex(a, b)).hex() != energy.hex()
               for a, b, energy in zip(real, imag, energies, strict=True)):
            raise ValueError("複數聲壓的大小平方必須與 fem_energy 逐位相等")
        return self

    @model_validator(mode="after")
    def _axis_is_finite_and_ascending(self) -> Self:
        if len(self.fem_energy) != len(self.frequencies_hz):
            raise ValueError("fem_energy 必須與 frequencies_hz 等長")
        axis = self.frequencies_hz
        if not all(math.isfinite(value) and value > 0.0 for value in axis):
            raise ValueError("frequencies_hz 必須是有限的正頻率")
        if any(upper <= lower for lower, upper in zip(axis, axis[1:], strict=False)):
            raise ValueError("frequencies_hz 必須嚴格遞增")
        if self.direction_relative_to_primary is not None and not self.direction_relative_to_primary.strip():
            raise ValueError("周圍點的方向不可為空白")
        return self


class StageOneSpeakerCurves(BaseModel):
    """一支喇叭在主位與周圍點的曲線；周圍點的方向必須剛好是前後左右上下，代號不可重複。

    周圍方向缺或多一律拒收（建構就丟錯），不回不可估：座位組是第一階段量法本身的定義，
    交錯了是呼叫端接錯座位組，不是這一份資料缺；某一點真的沒算出來，用 ``fem_energy`` 的 None 表達，
    評估器回不可估。
    """

    model_config = _CurveInputConfig

    speaker_id: str = Field(min_length=1)
    primary: StageOneSeatCurve
    surrounding: tuple[StageOneSeatCurve, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _seats_are_unambiguous(self) -> Self:
        if self.primary.direction_relative_to_primary is not None:
            raise ValueError("主位不帶相對主位方向")
        if any(seat.direction_relative_to_primary is None for seat in self.surrounding):
            raise ValueError("周圍點必須帶相對主位方向")
        ids = [self.primary.receiver_id, *(seat.receiver_id for seat in self.surrounding)]
        directions = [seat.direction_relative_to_primary for seat in self.surrounding]
        if len(ids) != len(set(ids)) or len(directions) != len(set(directions)):
            raise ValueError("座位代號與周圍方向都不可重複")
        if set(directions) != STAGE_ONE_SURROUNDING_DIRECTIONS:
            raise ValueError(
                f"周圍方向必須剛好是 {sorted(STAGE_ONE_SURROUNDING_DIRECTIONS)}，收到 {sorted(map(str, directions))}"
            )
        return self

    @property
    def seat_layout(self) -> tuple[str, tuple[tuple[str, str | None], ...]]:
        """主位代號與周圍點（代號、方向）的排序清單；同一份輸入的每支喇叭要一樣。"""
        return self.primary.receiver_id, tuple(sorted(
            (seat.receiver_id, seat.direction_relative_to_primary) for seat in self.surrounding
        ))


class StageOneLowFrequencyInput(BaseModel):
    """一個候選每支喇叭 × 主位＋周圍點的低頻能量；每支喇叭用同一組座位。

    ``low_frequency_axis`` 是報表宣告的低頻軸身分（axis identity，哪一條取樣軸）：評估器由它現算
    有限元素那一段的宣告頻率，計分範圍裡每個宣告點每個座位都要有正值，少一列或是 None 就不可估——
    不靠相鄰間距互相參照判洞（連刪兩列會互相當參考逃過）。
    """

    model_config = _CurveInputConfig

    candidate_id: str = Field(min_length=1)
    low_frequency_axis: LowFrequencyAxis
    speakers: tuple[StageOneSpeakerCurves, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _speakers_share_one_seat_group(self) -> Self:
        speaker_ids = [item.speaker_id for item in self.speakers]
        if len(speaker_ids) != len(set(speaker_ids)):
            raise ValueError("speaker_id 不可重複")
        if len({item.seat_layout for item in self.speakers}) != 1:
            raise ValueError("每支喇叭的主位與周圍點（代號、方向）必須相同")
        return self


class SeatDirectionDifference(_FrozenModel):
    """一個周圍點對主位的逐頻 dB 差與它的加權均方根；兩邊同一個聲源與音量基準、不各自調平。"""

    receiver_id: str = Field(min_length=1)
    direction_relative_to_primary: str = Field(min_length=1)
    report_id: str = Field(min_length=1)
    difference_rms_db: Annotated[float, Field(ge=0.0)]
    # (頻率 Hz, 這一點減主位的 dB)，只含計分範圍裡的軸點。
    difference_curve_db: tuple[tuple[float, float], ...] = Field(min_length=1)


class WorstSeatDirection(_FrozenModel):
    """曲線差均方根最大的那個周圍點；只提醒，不淘汰、不改可估狀態。"""

    receiver_id: str = Field(min_length=1)
    direction_relative_to_primary: str = Field(min_length=1)
    difference_rms_db: Annotated[float, Field(ge=0.0)]


class StageOneSpeakerPayload(_FrozenModel):
    """一支喇叭的兩個計分項（principal，進分數的主項）與列出不計分（reported，只印）的量。"""

    primary_report_id: str = Field(min_length=1)
    # 計分：主位曲線扣自己的最小平方直線後的加權均方根（dB），與六點曲線差均方根的等權平均（dB）。
    own_line_ripple_rms_db: Annotated[float, Field(ge=0.0)]
    seat_robustness_rms_db: Annotated[float, Field(ge=0.0)]
    directions: tuple[SeatDirectionDifference, ...] = Field(min_length=1)
    worst_direction: WorstSeatDirection
    # 列出不計分：自己那條直線（dB 對 log2 f）的斜率與截距、主位殘差的峰谷清單與摘要索引。
    own_line_slope_db_per_octave: float
    own_line_intercept_db: float
    features: tuple[Feature, ...]
    strongest_peak_index: Annotated[int, Field(ge=0)] | None
    deepest_dip_index: Annotated[int, Field(ge=0)] | None
    # 資料在計分範圍裡真正蓋到的頻率（首末兩個軸點）；不外插到範圍上下界。
    data_range_hz: FrequencyRange

    @model_validator(mode="after")
    def _worst_is_one_of_the_directions(self) -> Self:
        named = {(item.receiver_id, item.difference_rms_db) for item in self.directions}
        if (self.worst_direction.receiver_id, self.worst_direction.difference_rms_db) not in named:
            raise ValueError("最差方向必須是 directions 裡的一筆")
        return self


class StageOneSpeakerEvaluation(_FrozenModel):
    """一支喇叭的結果：measured（已量）帶 payload、不帶原因；unavailable（不可估）反過來。"""

    speaker_id: str = Field(min_length=1)
    state: Literal["measured", "unavailable"]
    payload: StageOneSpeakerPayload | None
    reason_codes: tuple[StageOneReasonCode, ...]

    @model_validator(mode="after")
    def _state_matches_payload(self) -> Self:
        measured = self.state == "measured"
        if measured != (self.payload is not None) or measured == bool(self.reason_codes):
            raise ValueError("measured 必帶 payload 且無原因；unavailable 無 payload 且必帶原因")
        return self


class StageOneLowFrequencyEvaluation(_FrozenModel):
    """一個候選的第一階段低音量測：每支喇叭各一組，左右兩支不在這一層合成一個數。

    假設標示兩格是固定字面值，每份結果必帶；計分範圍照呼叫端給的抄，不在這裡寫預設。
    原始能量不另存，只記每條曲線的報表代號（report id，指回存原始曲線的那份報表）。
    """

    evaluator_version: Literal["aosr.scoring.stage_one_low_frequency.v1"]
    candidate_id: str = Field(min_length=1)
    energy_column: EnergyColumn
    low_frequency_axis: LowFrequencyAxis
    scoring_range_hz: FrequencyRange
    primary_receiver_id: str = Field(min_length=1)
    assumption: IdealSourceAssumption
    assumption_text: IdealSourceAssumptionText
    speakers: tuple[StageOneSpeakerEvaluation, ...] = Field(min_length=1)
