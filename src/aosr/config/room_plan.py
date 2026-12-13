"""第一階段房型平面描法的界線表（票 #1403）；十進位字串精確載入成浮點，不補預設值。"""
from __future__ import annotations

import re
import tomllib
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

from aosr.config.paths import config_path


class RoomPlanSettings(BaseModel):
    """平面描法用的界線；全部必填。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_wall_m: float
    length_tolerance_m: float

    @field_validator("min_wall_m", "length_tolerance_m", mode="before")
    @classmethod
    def _positive_decimal(cls, value: object) -> float:
        if not isinstance(value, str) or re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", value) is None:
            raise ValueError("界線必須是十進位字串")
        number = float(value)
        if number <= 0:
            raise ValueError("界線必須大於零")
        return number


def load_room_plan_settings(path: str | Path) -> RoomPlanSettings:
    """載入呼叫端指定的 TOML（設定表）。"""
    with Path(path).open("rb") as config_file:
        return RoomPlanSettings.model_validate(tomllib.load(config_file))


@cache
def room_plan_settings() -> RoomPlanSettings:
    """產品那一份（``src/aosr/config/data/room_plan.toml``），整個行程只讀一次。"""
    return load_room_plan_settings(config_path("room_plan.toml"))


class RoomInputBounds(BaseModel):
    """房型輸入的尺寸範圍，與平面幾何的長度容差分開。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    min_dimension_m: float
    max_length_m: float


@cache
def room_input_bounds() -> RoomInputBounds:
    """載入產品房型輸入的長度界線。"""
    with config_path("room_input_bounds.toml").open("rb") as config_file:
        return RoomInputBounds.model_validate(tomllib.load(config_file))
