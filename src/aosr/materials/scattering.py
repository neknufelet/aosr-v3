"""材料的散射係數（#1399、#1400）：一個數或逐頻帶幾列、要寫出處；材料庫的一筆與牆面分區都用這一個格式。

只依賴產品預設值，不載入材料庫或物理，所以分區的輸入格式（物理層）也能直接用。
"""
from __future__ import annotations

import math
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, model_validator

from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S

_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class ScatteringBand(BaseModel):
    """散射係數的一列：頻率（Hz）與那一點的散射係數（0 到 1）。"""

    model_config = _FROZEN

    frequency_hz: StrictFloat = Field(gt=0.0, description="frequency_hz（頻率，Hz）")
    value: StrictFloat = Field(ge=0.0, le=1.0, description="value（散射係數，0 到 1）")


class MaterialScattering(BaseModel):
    """材料自己的散射係數：``value`` 一個數（每個頻率都一樣），或 ``bands`` 逐頻帶幾列（兩者恰好一個）；``source`` 寫出處。

    逐頻帶的在頻率軸上取值：相鄰兩列之間照頻率取對數後線性內插，最低一列以下、最高一列以上平延伸最近那一列
    （同文獻吸音率表外的做法）。
    """

    model_config = _FROZEN

    value: StrictFloat | None = Field(default=None, ge=0.0, le=1.0, exclude_if=lambda item: item is None, description="value（散射係數，每個頻率同一個，0 到 1）")
    bands: tuple[ScatteringBand, ...] | None = Field(default=None, min_length=2, exclude_if=lambda item: item is None,
                                                     description="bands（逐頻帶的散射係數，至少兩列、由低頻到高頻）")
    source: str = Field(min_length=1, description="source（散射係數的出處與條件）")

    @model_validator(mode="after")
    def _one_form(self) -> Self:
        if not any(char.isprintable() and not char.isspace() for char in self.source):
            raise ValueError("散射係數的出處要寫看得見的字")
        if (self.value is None) == (self.bands is None):
            raise ValueError("散射係數給一個數（value）或逐頻帶幾列（bands），恰好一種")
        if self.bands is not None:
            frequencies = [band.frequency_hz for band in self.bands]
            # 內插照對數算：只差最後一位的兩個頻率取對數會變成同一個數，要在對數上也分得開才收。
            logs = [math.log(frequency) for frequency in frequencies]
            if any(later <= earlier for earlier, later in zip(logs, logs[1:])):
                raise ValueError(f"散射係數的頻帶要由低到高、不重複，收到 {frequencies}")
        return self

    def on_axis(self, frequencies_hz: tuple[float, ...]) -> tuple[float, ...]:
        """頻率軸上每一點的散射係數；正好落在某一列的頻率就是那一列的值。"""
        _check_axis(frequencies_hz)
        if self.bands is None:
            assert self.value is not None
            return (self.value,) * len(frequencies_hz)
        logs = [math.log(band.frequency_hz) for band in self.bands]
        values = [band.value for band in self.bands]
        out = []
        for frequency in frequencies_hz:
            x = math.log(frequency)
            if x <= logs[0]:
                out.append(values[0])
                continue
            if x >= logs[-1]:
                out.append(values[-1])
                continue
            high = next(index for index, item in enumerate(logs) if item >= x)
            if logs[high] == x:
                out.append(values[high])
                continue
            share = (x - logs[high - 1]) / (logs[high] - logs[high - 1])
            out.append(values[high - 1] + share * (values[high] - values[high - 1]))
        return tuple(out)


def _check_axis(frequencies_hz: tuple[float, ...]) -> None:
    """頻率軸每一點要是有限正數；不管材料帶不帶散射係數都一樣擋。"""
    for frequency in frequencies_hz:
        if not math.isfinite(frequency) or frequency <= 0.0:
            raise ValueError(f"頻率要是有限正數，收到 {frequency}")


def scattering_row(material: MaterialScattering | None, wall_value: float | None,
                   frequencies_hz: tuple[float, ...]) -> tuple[float, ...]:
    """頻率軸上每一點的散射係數：材料自己帶的優先；沒帶就用整面牆填的那個數；都沒有就是產品預設值。"""
    if material is not None:
        return material.on_axis(frequencies_hz)
    _check_axis(frequencies_hz)
    return (MATERIAL_SCATTERING_DEFAULT_S if wall_value is None else wall_value,) * len(frequencies_hz)
