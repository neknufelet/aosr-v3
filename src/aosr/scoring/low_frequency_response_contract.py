"""第二階段低頻頻響的酬載：現行是三項低頻尺（#1986）；改尺之前存下的兩項合分那一份只供讀回查證。

兩種酬載的 ``category`` 一樣，靠 ``score_version`` 分辨。舊的那一份留著能讀，是因為嚴格讀整份結果檔的地方很多
（結果清單、搜尋報告、分區結果頁），舊檔不能因為這一類換了尺就整份讀不回；但它不准再算代價、不跟新的混排。
"""
from __future__ import annotations

from typing import Annotated, Final, Literal, Self

from pydantic import Field, model_validator

from aosr.scoring.contract_base import FrequencyRange, FrozenModel, WorstChannel
from aosr.scoring.low_frequency_three_axis_contract import SCORE_VERSIONS, Basis, ThreeAxisEvaluation, ThreeAxisScoreVersion
from aosr.scoring.stage_one_low_frequency_contract import StageOneLowFrequencyEvaluation

# 兩支喇叭怎麼合：代號與給人看的那一句，照量法種類取。
CHANNEL_SUMMATION: Final[dict[Basis, tuple[str, str]]] = {
    "speaker_pair": ("left_right_coherent_sum_not_evaluated",
                     "左右相干疊加未評估：報表只存能量，左右兩支各自量、取平均，再另計左右差"),
    "coherent_sum": ("left_right_coherent_sum", "左右兩支的聲壓直接相加後量一次，沒有左右差這一項"),
}


class LowFrequencyResponsePayload(FrozenModel):
    """三項低頻尺的量測與它是怎麼量的；不存任何乘過權重的數，只改權重時量到的內容就不變。"""

    category: Literal["low_frequency_response"]
    evaluation: ThreeAxisEvaluation
    basis: Basis
    # 含左右差還沒平滑的 v1（#2161 之前）：讀得回、照存檔顯示，代價那一支不收。
    score_version: ThreeAxisScoreVersion
    settings_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    primary_receiver_id: str = Field(min_length=1)
    # 量的時候交進來的喇叭；相干疊加那一版的曲線只剩一條，喇叭是誰只有這裡記得。
    speaker_ids: tuple[Annotated[str, Field(min_length=1)], ...]
    # 每支喇叭的主位原始線離它自己那條直線多少（均方根，擬合範圍內）：畫面的「主位低頻起伏」，只列出、不計分。
    primary_ripple_rms_db: tuple[Annotated[float, Field(ge=0.0)], ...] = Field(min_length=1)
    channel_summation: str
    channel_summation_text: str

    @model_validator(mode="after")
    def _matches_the_evaluation(self) -> Self:
        if self.evaluation.payload is None:
            raise ValueError("低頻頻響的酬載只裝量得到的評估")
        if self.score_version != SCORE_VERSIONS[self.evaluation.evaluator_version]:
            raise ValueError(f"量測與分數的版本對不上：{self.evaluation.evaluator_version} 配 {self.score_version}")
        if self.basis != self.evaluation.basis:
            raise ValueError(f"basis 寫 {self.basis}，裡面的評估是 {self.evaluation.basis}")
        if (self.channel_summation, self.channel_summation_text) != CHANNEL_SUMMATION[self.basis]:
            raise ValueError("兩支喇叭怎麼合的說明跟 basis 對不上")
        # 兩種量法放聲音的都是左右兩支；相干疊加只剩一條曲線，所以喇叭清單要在這裡自己守。
        if len(self.speaker_ids) != 2 or len(set(self.speaker_ids)) != 2:
            raise ValueError("喇叭清單必須剛好是兩支不同的喇叭")
        if any(self.primary_receiver_id == seat.receiver_id for curve in self.evaluation.payload.curves for seat in curve.seats):
            raise ValueError("主位不可以同時是周圍點")
        if len(self.primary_ripple_rms_db) != len(self.speaker_ids):
            raise ValueError("主位起伏要每支喇叭剛好一個數")
        if self.basis == "speaker_pair" and self.speaker_ids != tuple(
                curve.speaker_id for curve in self.evaluation.payload.curves):
            raise ValueError("喇叭清單跟量到的曲線對不上")
        return self

    @property
    def ripple_range_hz(self) -> FrequencyRange:
        return self.evaluation.measure.line_fit_range_hz

    @property
    def ripples_db(self) -> dict[str, float]:
        """喇叭代號 → 主位低頻起伏。"""
        return dict(zip(self.speaker_ids, self.primary_ripple_rms_db, strict=True))

    @property
    def seat_differences_db(self) -> dict[str, float]:
        """喇叭代號 → 周圍六點對主位的差（六點平均）。"""
        measured = self.evaluation.payload
        return {} if measured is None else {curve.speaker_id: curve.seat_rms_db for curve in measured.curves}


class LegacyLowFrequencyResponsePayload(FrozenModel):
    """#1986 之前的酬載（主位起伏＋座位差異兩項合分）：只讀不寫，也不准再算代價。"""

    category: Literal["low_frequency_response"]
    evaluation: StageOneLowFrequencyEvaluation
    scored_range_hz: FrequencyRange
    score_version: Literal["aosr.scoring.stage_one_score.v1"]
    settings_fingerprint: str
    worst_channel: WorstChannel
    channel_summation: str
    channel_summation_text: str

    @property
    def ripples_db(self) -> dict[str, float]:
        return {item.speaker_id: item.payload.own_line_ripple_rms_db
                for item in self.evaluation.speakers if item.payload is not None}

    @property
    def seat_differences_db(self) -> dict[str, float]:
        return {item.speaker_id: item.payload.seat_robustness_rms_db
                for item in self.evaluation.speakers if item.payload is not None}


StoredLowFrequencyResponsePayload = Annotated[
    LowFrequencyResponsePayload | LegacyLowFrequencyResponsePayload, Field(discriminator="score_version")]
