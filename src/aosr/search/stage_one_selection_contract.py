"""選席可序列化契約與搜尋軸大峰量法；不讀檔、不依賴報告。"""
from __future__ import annotations
from typing import Literal, Self
from pydantic import BaseModel, ConfigDict, Field, model_validator
from aosr.reporting.stage_one_result import StageOneResult

FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
Role = Literal["top_n", "big_peak_control", "far_control", "area_control"]
CONTROLS: tuple[Role, ...] = ("big_peak_control", "far_control", "area_control")
CONTROL_TEXT = {"big_peak_control": "大峰對照", "far_control": "較遠對照", "area_control": "面積對照"}


def role_text(role: Role, search_rank: int) -> str:
    """細算報告、入選清單與入選後檢查共用的角色字樣。"""
    return f"前 N（搜尋第 {search_rank} 名）" if role == "top_n" else CONTROL_TEXT[role]


def percent(value: float) -> str:
    return f"{value * 100:g}%"


class SelectionSeat(BaseModel):
    """同一試算共用所有角色；讀不回的前段名次保留位置與原因。"""

    model_config = FROZEN
    trial_number: int
    roles: tuple[Role, ...]
    search_rank: int
    # #1966 以前的挑席只有單一合分；現在五格三項與層次必齊、不再有合分。兩種只能有一種。
    search_score: float | None = Field(default=None, exclude_if=lambda value: value is None)
    big_peak_db: float | None
    peak_reason: str | None
    params_m: dict[str, float]
    error: str | None
    axis_low: float | None = Field(default=None, exclude_if=lambda value: value is None)
    axis_mid: float | None = Field(default=None, exclude_if=lambda value: value is None)
    axis_seat: float | None = Field(default=None, exclude_if=lambda value: value is None)
    pareto_layer: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    pareto_front: bool | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _one_kind_of_rank(self) -> Self:
        new = [value is not None for value in (self.axis_low, self.axis_mid, self.axis_seat, self.pareto_layer, self.pareto_front)]
        if any(item == (self.search_score is not None) for item in new):
            raise ValueError("挑席要嘛是舊的單一合分，要嘛三項分數、第幾層、在不在前緣五格都齊")
        if self.pareto_layer is not None and self.pareto_front != (self.pareto_layer == 1):
            raise ValueError("在前緣就是第 1 層，兩格對不上")
        return self

    @property
    def axes(self) -> tuple[float, float, float] | None:
        if self.axis_low is None or self.axis_mid is None or self.axis_seat is None:
            return None
        return self.axis_low, self.axis_mid, self.axis_seat


class StageOneSelection(BaseModel):
    """挑席的完整可重播輸入、門檻與空缺。"""

    model_config = FROZEN
    top_n: int
    actual_top_n: int
    far_control_min_front_distance_m: float
    big_peak_control_margin_db: float
    big_peak_threshold_db: float | None
    candidates: tuple[SelectionSeat, ...]
    missing: dict[str, str]
    unreadable: dict[int, str]
    # 舊設定沒有面積門檻：三格都不寫，舊挑席讀回、重挑都跟原本逐位相同。
    area_control_max_spread: float | None = Field(default=None, exclude_if=lambda value: value is None)
    area_control_min_difference: float | None = Field(default=None, exclude_if=lambda value: value is None)
    top_n_area_spread: float | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def single_score(self) -> bool:
        """改成三項並排以前留下的挑席。"""
        return any(seat.search_score is not None for seat in self.candidates)

    @model_validator(mode="after")
    def _each_control_is_chosen_or_explained(self) -> Self:
        # 摘要是要給報告與接續讀回的：一席沒取到卻沒寫原因，報告就只能當機或亂印，讀回時就拒收。
        if (self.area_control_max_spread is None) != (self.area_control_min_difference is None):
            raise ValueError("面積對照的兩個比例要一起記")
        for role in CONTROLS:
            chosen = sum(role in seat.roles for seat in self.candidates)
            if role == "area_control" and self.area_control_max_spread is None:
                if chosen or role in self.missing:
                    raise ValueError("沒有面積門檻就不開面積對照，也不寫原因")
            elif chosen > 1 or (chosen == 1) == (role in self.missing):
                raise ValueError(f"{role} 必須剛好取到一席、或寫明沒取到的原因")
        if set(self.missing) - set(CONTROLS):
            raise ValueError("missing 只收三席對照的原因")
        return self


def big_peak(result: StageOneResult) -> float | None:
    """每支自己的最強峰，兩支取較差；任一支量不到就不產生數值。

    先核完每一支的索引才判量不到：前一支量不到就提早回，後一支壞掉的索引會被放過。
    """
    payloads = [speaker.payload for speaker in result.evaluation.speakers]
    for speaker, payload in zip(result.evaluation.speakers, payloads, strict=True):
        if payload is None or payload.strongest_peak_index is None:
            continue
        index = payload.strongest_peak_index
        if index >= len(payload.features):
            raise ValueError(f"{speaker.speaker_id} 的最強峰索引超出峰谷清單")
        # 索引指到的那一筆必須是峰，而且是所有峰裡最強的；否則讀回會把谷值或較弱的峰當成最強峰。
        chosen = payload.features[index]
        if chosen.kind != "peak":
            raise ValueError(f"{speaker.speaker_id} 的最強峰索引指到谷值、不是峰：索引 {index} 的深度是 {chosen.depth_db} dB")
        strongest = max((item.depth_db for item in payload.features if item.kind == "peak"), default=None)
        if strongest is not None and chosen.depth_db < strongest:
            raise ValueError(f"{speaker.speaker_id} 的最強峰索引不是所有峰裡最強的："
                             f"索引 {index} 是 {chosen.depth_db} dB，最強的峰是 {strongest} dB")
    values = []
    for payload in payloads:
        if payload is None or payload.strongest_peak_index is None:
            return None
        values.append(payload.features[payload.strongest_peak_index].depth_db)
    return max(values)
