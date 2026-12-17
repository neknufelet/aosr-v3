"""決賽附近 3 組擺位的存檔契約（#1991）：只提醒、不計分、不淘汰；只有原始三項數字與差值，不合成一個分數、不判穩不穩。

不讀檔、不求解。摘要與狀態一律由三組擺位推得出來，存檔說的跟推出來的不同就拒收。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.search.stage_one_pareto import Axes

NEARBY_SCHEMA_VERSION: Final = "aosr.stage_one_nearby.v1"
NOTICE: Final = "只提醒、不計分、不淘汰"
POINT_COUNT: Final = 3
NearbyDirection = Literal["front_distance", "spacing", "listening_distance", "front_and_spacing"]
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ThreeAxes(BaseModel):
    """三項低頻尺的三個數字或差值，順序同搜尋；越小越好，差值正的是變差。"""

    model_config = _FROZEN
    low: float
    mid: float
    seat: float

    @classmethod
    def of(cls, values: Axes) -> Self:
        return cls(low=values[0], mid=values[1], seat=values[2])

    def values(self) -> Axes:
        return self.low, self.mid, self.seat

    def minus(self, other: ThreeAxes) -> ThreeAxes:
        return ThreeAxes(low=self.low - other.low, mid=self.mid - other.mid, seat=self.seat - other.seat)


def _largest(items: Sequence[ThreeAxes]) -> ThreeAxes | None:
    """三項各自取最大（可能來自不同的擺位）；一組都沒有回 None。"""
    if not items:
        return None
    return ThreeAxes(low=max(item.low for item in items), mid=max(item.mid for item in items), seat=max(item.seat for item in items))


class NearbyPoint(BaseModel):
    """一組附近擺位：擺不擺得了、三項多少、比原擺位差多少；沒有數字就一定寫明原因。"""

    model_config = _FROZEN
    name: NearbyDirection
    label: str = Field(min_length=1, description="動的是哪一個距離")
    offset_m: float | None = Field(description="實際動了幾公尺；擺不了是 None")
    offset_text: str = Field(min_length=1)
    outside_search: bool = Field(default=False, description="這一步落在這次搜尋的距離範圍外（沒有違反硬限制）")
    state: Literal["scored", "illegal", "unassessed", "failed"]
    result_file: str | None = Field(description="自己那一份驗證軸結果檔；擺不了就沒有")
    axis_low: float | None = Field(default=None, ge=0.0)
    axis_mid: float | None = Field(default=None, ge=0.0)
    axis_seat: float | None = Field(default=None, ge=0.0)
    change: ThreeAxes | None = Field(default=None, description="三項減同一間原擺位換回真牆的三項；原擺位沒有數字就是 None")
    reason_codes: tuple[str, ...] = ()
    reason: str = ""
    seconds: float | None = Field(default=None, ge=0.0, description="這一組第二波的牆鐘秒數，不含三組共用的房間求解；中途被砍、查不回來就是 None")

    @model_validator(mode="after")
    def _numbers_or_reason(self) -> Self:
        filled = [value is not None for value in (self.axis_low, self.axis_mid, self.axis_seat)]
        if any(item != (self.state == "scored") for item in filled):
            raise ValueError("附近擺位：算出來才有三項數字，而且三項要齊")
        if (self.state != "scored") != bool(self.reason):
            raise ValueError("附近擺位：沒有三項數字要寫原因，其餘不寫")
        if any((self.state == "illegal") != (value is None) for value in (self.offset_m, self.result_file)):
            raise ValueError("附近擺位：擺不了才沒有位移與結果檔")
        if self.change is not None and self.state != "scored":
            raise ValueError("附近擺位：沒有三項數字就沒有差值")
        return self

    @property
    def axes(self) -> ThreeAxes | None:
        if self.axis_low is None or self.axis_mid is None or self.axis_seat is None:
            return None
        return ThreeAxes(low=self.axis_low, mid=self.axis_mid, seat=self.axis_seat)


class NearbySummary(BaseModel):
    """可估的那幾組裡，三項各自最差多少、比原擺位最多變差多少（負的是每一組都變好）；三項分開看，不相加。"""

    model_config = _FROZEN
    assessed_count: int = Field(ge=0, le=POINT_COUNT)
    worst: ThreeAxes | None
    worst_change: ThreeAxes | None


def summarize(points: Sequence[NearbyPoint]) -> NearbySummary:
    axes = [point.axes for point in points if point.axes is not None]
    return NearbySummary(assessed_count=len(axes), worst=_largest(axes),
                         worst_change=_largest([point.change for point in points if point.change is not None]))


def total_seconds(points: Sequence[NearbyPoint]) -> float | None:
    timed = [point.seconds for point in points if point.seconds is not None]
    return sum(timed) if timed else None


def state_of(points: Sequence[NearbyPoint]) -> Literal["done", "partial", "failed"]:
    """三組都有數字是 done、有幾組沒有是 partial、一組都沒有是 failed。"""
    count = sum(point.state == "scored" for point in points)
    return "done" if count == POINT_COUNT else "partial" if count else "failed"


class NearbyPlacements(BaseModel):
    """一間決賽房的附近擺位附件。``pending`` 還沒有任何一組；整件沒算成時只有原因、沒有三組。"""

    model_config = _FROZEN
    schema_version: Literal["aosr.stage_one_nearby.v1"] = NEARBY_SCHEMA_VERSION
    notice: Literal["只提醒、不計分、不淘汰"] = NOTICE
    trial_number: int
    state: Literal["pending", "done", "partial", "failed"] = "pending"
    record_file: str = Field(description="這一份附件自己的存檔")
    seat_locked: bool = False
    physics_identity: str | None = None
    program_fingerprint: str | None = None
    ruler_fingerprint: str | None = Field(default=None, description="三項低頻尺的設定指紋，跟這一席的空殼驗證結果同一把")
    baseline: ThreeAxes | None = Field(default=None, description="原擺位換回真牆、驗證軸的三項；沒有就沒有差值")
    baseline_reason: str = ""
    points: tuple[NearbyPoint, ...] = ()
    summary: NearbySummary | None = None
    reason: str = ""
    seconds: float | None = Field(default=None, ge=0.0, description="各組秒數加總（口徑同各組）；一組都沒有就是 None")

    @model_validator(mode="after")
    def _derived_parts(self) -> Self:
        if not self.points:
            if self.state not in ("pending", "failed") or (self.state == "failed") != bool(self.reason) or self.summary is not None:
                raise ValueError("附近擺位：沒有任何一組時，只能是還沒算、或整件沒算成並寫原因")
            return self
        if len(self.points) != POINT_COUNT or len({point.name for point in self.points}) != POINT_COUNT:
            raise ValueError("附近擺位要剛好三組、各自不同的方向")
        if self.state != state_of(self.points) or (self.summary, self.seconds) != (
                summarize(self.points), total_seconds(self.points)):
            raise ValueError("附近擺位的狀態、摘要或秒數跟三組擺位對不上")
        if (self.state == "failed") != bool(self.reason):
            raise ValueError("附近擺位：一組都沒有數字要寫原因，其餘不寫")
        if self.physics_identity is None or self.program_fingerprint is None or self.ruler_fingerprint is None:
            raise ValueError("附近擺位要記物理身分、程式指紋與三項尺的設定指紋")
        if (self.baseline is None) != bool(self.baseline_reason):
            raise ValueError("附近擺位：沒有原擺位的三項要寫原因，其餘不寫")
        for point in self.points:
            axes = point.axes
            expected = None if axes is None or self.baseline is None else axes.minus(self.baseline)
            if point.change != expected:
                raise ValueError(f"附近擺位 {point.name} 的差值不是三項減原擺位")
        return self
