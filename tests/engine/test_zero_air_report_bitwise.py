"""#1061：numpy 接線的常設題——ε_air＝0 時三路報表逐位不變（對齊 JAX 那邊既有的常設題）。

#1057 把空氣接進晚期一族時只做過一次性的零空氣重播；這一支把它變成常設題：
同一份報表，一邊把空氣那一步整個拿掉、一邊把 ε_air 全部餵 0，兩邊逐位（含 -0.0）相同。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from aosr.config.frequency_axis import FEM_LANE_FREQUENCIES_HZ
from aosr.geometry.shoebox import Room, Wall
from aosr.physics import three_lane_report as report
from aosr.physics import three_lane_report_batch as batch
from aosr.physics import three_lane_report_zones as zoned
from aosr.physics.three_lane_report import ThreeLaneReport
from tests.engine import _furniture_energy_cases as case
from tests.engine._furniture_absorption_cases import late_kwargs
from tests.engine.test_late_energy_zones import zones


def _no_air(absorption: ArrayLike, fraction: ArrayLike) -> NDArray[np.float64]:
    """「沒接空氣」的那一邊：吸音率原樣回傳，空氣那一步不存在。"""
    del fraction
    return np.asarray(absorption, dtype=np.float64)


def _zero_air(room: Room, frequencies_hz: ArrayLike) -> NDArray[np.float64]:
    """「ε_air＝0」的那一邊：每一格都是零，空氣那一步照跑。"""
    del room
    return np.zeros(len(np.asarray(frequencies_hz)), dtype=np.float64)


def _cells(value: object, label: str) -> list[tuple[str, str]]:
    """把一份結構攤成（欄位路徑, 逐位表示）；浮點數用十六進位，+0.0 與 -0.0 也就分得開。"""
    if isinstance(value, float):
        return [(label, value.hex())]
    if value is None or isinstance(value, bool | int | str):
        return [(label, repr(value))]
    if is_dataclass(value) and not isinstance(value, type):
        return [cell for field in fields(value)
                for cell in _cells(getattr(value, field.name), f"{label}.{field.name}")]
    if isinstance(value, Mapping):
        return [cell for key, item in value.items() for cell in _cells(item, f"{label}[{key!r}]")]
    if isinstance(value, tuple | list):
        return [cell for index, item in enumerate(value) for cell in _cells(item, f"{label}[{index}]")]
    return [(label, repr(value))]


def _solve(zoned_walls: bool) -> ThreeLaneReport:
    """正式公開入口跑一份報表；有限元素那一路換成固定能量，只驗晚期與接線。"""
    partition = zones(Wall.FLOOR, split_u=1.0 / 3.0) if zoned_walls else None
    if partition is not None:
        material = late_kwargs()["materials_by_wall"][Wall.FLOOR]
        partition = {wall: tuple(cell.model_copy(update={"material": material}) for cell in cells)
                     for wall, cells in partition.items()}
    return report.solve_three_lane_reports(
        source_model=case.OMNI, room=case.ROOM,
        sources={"s": case.SOURCE}, receivers={"r": case.RECEIVER}, sound_speed_m_s=case.SPEED,
        density_kg_m3=case.DENSITY, impedance_by_wall=None if zoned_walls else case.WALLS,
        materials_by_wall={} if zoned_walls else late_kwargs()["materials_by_wall"],
        surface_zones_by_wall=partition, reflection_order_k=1,
        fem_energies={("s", "r"): (1.0,) * len(FEM_LANE_FREQUENCIES_HZ)})["s", "r"]


@pytest.mark.parametrize("zoned_walls", (False, True), ids=("whole", "zoned"))
def test_zero_air_keeps_the_numpy_report_bitwise_identical(
    monkeypatch: pytest.MonkeyPatch, zoned_walls: bool,
) -> None:
    """ε_air＝0 不得繞道別的算法、也不得改成單精度：拿掉空氣那一步與餵 0 必須逐位相同。"""
    with monkeypatch.context() as omitted_patch:
        for module in (batch, zoned):
            omitted_patch.setattr(module, "air_adjusted_absorption", _no_air)
        omitted = _solve(zoned_walls)
    # 另一邊讓真函式收 0：兩次不能共用「跳過」那個替身，否則等於自己比自己。
    with monkeypatch.context() as zero_patch:
        for module in (batch, zoned):
            zero_patch.setattr(module, "room_air_absorption_fraction", _zero_air)
        zero = _solve(zoned_walls)
    assert _cells(zero, "report") == _cells(omitted, "report")
