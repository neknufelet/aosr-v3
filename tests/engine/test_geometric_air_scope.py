"""#1061：幾何路空氣的考卷缺口——直達聲與鏡像法路徑目前不套空氣吸收。

能力表把空氣吸收限定在晚期一族（晚期能量、T20／T30、Eyring 與交接頻率），直達聲與
鏡像法路徑沒有；#1061 把幾何路空氣的物理實裝與 ISO 9613-1 原文核對各列另票。這一支
先把缺口釘成可量的契約：8 kHz、15 m 的直達路徑照 ISO 9613-1 會少約 2.5 dB，但幾何路
早期三欄（直達、反射與干涉）在這一版必須仍是無空氣值。另票把空氣接進早期路徑時，
這三題會紅，提醒一起換物理身分與凍結答案，而不是悄悄改掉逐位契約。
"""
from __future__ import annotations

import cmath
import math
import sys

from aosr.config.air_absorption_environment import air_absorption_environment
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics.air_absorption import air_absorption_fraction, air_attenuation_db_per_m
from aosr.physics.amplitude import Materials
from aosr.physics.geometric_lane import GeometricEarlyResult, solve_geometric_early_lane
from aosr.geometry.report_source import SourceModelKind, SourceModelSpec
from aosr.physics.room_paths import image_source_paths
from tests.engine._precision_contracts import contract_value


_ROOM = Room(20.0, 3.0, 3.0)
_SOURCE = Point(1.0, 1.5, 1.5)
_RECEIVER = Point(16.0, 1.5, 1.5)
_SOUND_SPEED_M_S = 343.0
_RHO_C_PA_S_PER_M = 411.6
_FREQUENCIES_HZ = (1000.0, 8000.0)
_EIGHT_KHZ_INDEX = 1
_DIRECT_DISTANCE_M = 15.0
_IMPEDANCE_MULTIPLE = 4.0


def _impedance() -> complex:
    return complex(_IMPEDANCE_MULTIPLE * _RHO_C_PA_S_PER_M, 0.0)


def _wall_rows() -> dict[str, tuple[complex, ...]]:
    value = _impedance()
    return {
        wall: tuple(value for _frequency in _FREQUENCIES_HZ)
        for wall in Wall.wall_names()
    }


def _materials() -> Materials:
    return Materials(_RHO_C_PA_S_PER_M, _FREQUENCIES_HZ, _wall_rows())


def _early_lane() -> GeometricEarlyResult:
    return solve_geometric_early_lane(
        source_model=SourceModelSpec(kind=SourceModelKind.OMNIDIRECTIONAL),
        room=_ROOM,
        source=_SOURCE,
        receiver=_RECEIVER,
        sound_speed_m_s=_SOUND_SPEED_M_S,
        rho_c_pa_s_per_m=_RHO_C_PA_S_PER_M,
        frequencies_hz=_FREQUENCIES_HZ,
        impedance_by_wall={wall: _impedance() for wall in Wall.wall_names()},
        scattering_by_wall={wall: 0.0 for wall in Wall.wall_names()},
        reflection_order_k=1,
    )


def _air_loss_db_per_m(frequency_hz: float) -> float:
    temperature, humidity, pressure = air_absorption_environment()
    return float(
        air_attenuation_db_per_m(
            (frequency_hz,),
            temperature_c=temperature,
            relative_humidity_percent=humidity,
            pressure_pa=pressure,
        )[0]
    )


def _path_pressures(frequency_index: int, *, with_air: bool) -> tuple[complex, complex]:
    """考卷側自己把直達與一階鏡像路徑加起來；空氣那一邊按逐條路徑長度乘 ISO 衰減。"""
    frequency_hz = _FREQUENCIES_HZ[frequency_index]
    loss_db_per_m = _air_loss_db_per_m(frequency_hz) if with_air else 0.0
    direct_pressure = complex(0.0, 0.0)
    reflected_pressure = complex(0.0, 0.0)
    for path in image_source_paths(
        _ROOM,
        _SOURCE,
        _RECEIVER,
        _SOUND_SPEED_M_S,
        max_order=1,
        materials=_materials(),
    ):
        pressure = (
            1.0
            / path.dist_m
            * path.reflection_product[frequency_index]
            * 10.0 ** (-loss_db_per_m * path.dist_m / 20.0)
            * cmath.exp(complex(0.0, -2.0 * math.pi * frequency_hz * path.dist_m / _SOUND_SPEED_M_S))
        )
        if path.order == 0:
            direct_pressure += pressure
        else:
            reflected_pressure += pressure
    return direct_pressure, reflected_pressure


def test_direct_path_has_no_air_absorption_until_the_separate_ticket() -> None:
    """8 kHz、15 m 的直達聲若被偷接空氣，這裡會看到它低於無空氣值。"""
    early = _early_lane()
    no_air_energy = 1.0 / _DIRECT_DISTANCE_M**2
    ruler = contract_value("direct_energy_vs_legacy")
    for energy in early.direct_energy:
        assert abs(energy - no_air_energy) <= ruler * no_air_energy
    assert early.direct_energy[0] == early.direct_energy[_EIGHT_KHZ_INDEX]

    temperature, humidity, pressure = air_absorption_environment()
    reference_loss_db = (
        float(
            air_attenuation_db_per_m(
                (_FREQUENCIES_HZ[_EIGHT_KHZ_INDEX],),
                temperature_c=temperature,
                relative_humidity_percent=humidity,
                pressure_pa=pressure,
            )[0]
        )
        * _DIRECT_DISTANCE_M
    )
    air_loss_db = _air_loss_db_per_m(_FREQUENCIES_HZ[_EIGHT_KHZ_INDEX]) * _DIRECT_DISTANCE_M
    air_energy = no_air_energy * 10.0 ** (-air_loss_db / 10.0)
    expected_air_energy = no_air_energy * (
        1.0
        - float(
            air_absorption_fraction(
                (_FREQUENCIES_HZ[_EIGHT_KHZ_INDEX],),
                _DIRECT_DISTANCE_M,
                temperature_c=temperature,
                relative_humidity_percent=humidity,
                pressure_pa=pressure,
            )[0]
        )
    )
    assert air_loss_db == reference_loss_db
    assert abs(air_energy - expected_air_energy) <= (
        contract_value("late_energy_physical_property") * expected_air_energy
    )
    assert early.direct_energy[_EIGHT_KHZ_INDEX] > air_energy
    sys.stdout.write(
        f"幾何路直達：8 kHz／15 m 的 ISO 9613-1 空氣衰減 {air_loss_db:.6f} dB；"
        f"產品直達能量 {early.direct_energy[_EIGHT_KHZ_INDEX]:.12g}（無空氣 {no_air_energy:.12g}）\n"
    )


def test_image_source_path_has_no_air_absorption_until_the_separate_ticket() -> None:
    """一階鏡像路徑若按路徑長度接到空氣，這裡的無空氣和會對不上產品反射能量。"""
    early = _early_lane()
    index = _EIGHT_KHZ_INDEX
    _, no_air_pr = _path_pressures(index, with_air=False)
    _, with_air_pr = _path_pressures(index, with_air=True)
    no_air_energy = float(abs(no_air_pr) ** 2)
    with_air_energy = float(abs(with_air_pr) ** 2)
    ruler = contract_value("direct_energy_vs_legacy")
    assert abs(early.reflected_energy[index] - no_air_energy) <= ruler * no_air_energy
    assert with_air_energy < no_air_energy
    sys.stdout.write(
        f"幾何路鏡像（8 kHz）：無空氣反射能量 {no_air_energy:.12g}；"
        f"若按路徑長度加 ISO 空氣 {with_air_energy:.12g}；"
        f"產品反射能量 {early.reflected_energy[index]:.12g}\n"
    )


def test_interference_energy_has_no_air_absorption_until_the_separate_ticket() -> None:
    """直達與一階鏡像的第三欄干涉能量若單獨接到空氣，無空氣交叉項會對不上產品值。"""
    early = _early_lane()
    index = _EIGHT_KHZ_INDEX
    no_air_pd, no_air_pr = _path_pressures(index, with_air=False)
    with_air_pd, with_air_pr = _path_pressures(index, with_air=True)
    no_air_interference = float(2.0 * (no_air_pd * no_air_pr.conjugate()).real)
    with_air_interference = float(2.0 * (with_air_pd * with_air_pr.conjugate()).real)
    ruler = contract_value("direct_energy_vs_legacy")
    assert abs(early.interference_energy[index] - no_air_interference) <= ruler * abs(no_air_interference)
    assert abs(with_air_interference - no_air_interference) > ruler * abs(no_air_interference)
    sys.stdout.write(
        f"幾何路干涉（8 kHz）：無空氣干涉能量 {no_air_interference:.12g}；"
        f"若按路徑長度加 ISO 空氣 {with_air_interference:.12g}；"
        f"產品干涉能量 {early.interference_energy[index]:.12g}\n"
    )
