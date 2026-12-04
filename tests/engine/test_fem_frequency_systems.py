"""#1672：逐頻系統矩陣改成固定非零位置只填數值（``fem_sweep_systems``），要跟原本逐項 scipy 相加那兩支逐位一樣。

答案是原本的 :func:`assemble_helmholtz_system`／:func:`assemble_zoned_helmholtz_system`（照舊留在 fem_helmholtz）：
非零位置、每一格實部與虛部的位元都要一樣（連 -0.0 與 +0.0 也分）。整面牆（含剛性那面）、逐頻複數阻抗、
部分牆分區三種都考；閘門照舊報同一句；照抄的掃描迴圈算出來的聲壓也跟 fem_helmholtz 那一支逐位相同。
"""
from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from aosr.config.paths import config_path
from aosr.config.physics_constants import load_physics_constants
from aosr.geometry.shoebox import Room, Wall
from aosr.geometry.shoebox_mesh import MeshRectangle, generate_shoebox_mesh
from aosr.physics import fem_helmholtz as fem
from aosr.physics import fem_sweep_systems as sweep_systems
from aosr.geometry.shoebox import Point

ROOM = Room(3.0, 2.0, 1.5)
PHYSICS = load_physics_constants(config_path("physics_constants.toml"))
FREQUENCIES = (20.0, 31.5, 44.4, 63.0, 79.9)
ZONED = (Wall.X0, Wall.CEILING)
DENSITY, SPEED = PHYSICS.air_density_kg_m3, PHYSICS.sound_speed_m_s


def _partitions() -> dict[Wall, tuple[MeshRectangle, ...]]:
    result = {}
    for wall in ZONED:
        u_axis, v_axis = [axis for axis in range(3) if axis != wall.axis()]
        width, height = ROOM.length(u_axis), ROOM.length(v_axis)
        result[wall] = tuple((f"r{j}c{i}", (u0, u1), (v0, v1))
                             for j, (v0, v1) in enumerate(((0.0, height / 2.0), (height / 2.0, height)))
                             for i, (u0, u1) in enumerate(((0.0, width / 3.0), (width / 3.0, width))))
    return result


def _operators(zoned: bool) -> fem.P2Operators:
    mesh = generate_shoebox_mesh(ROOM, max_frequency_hz=80.0, elements_per_wavelength=5,
                                 sound_speed_m_s=PHYSICS.sound_speed_m_s, random_seed=1,
                                 partitions=_partitions() if zoned else None)
    return fem.assemble_p2_operators(mesh)


@pytest.fixture(scope="module")
def plain() -> fem.P2Operators:
    return _operators(False)


@pytest.fixture(scope="module")
def zoned() -> fem.P2Operators:
    return _operators(True)


def _impedance(k: int, frequency: float) -> complex:
    rho_c = PHYSICS.air_density_kg_m3 * PHYSICS.sound_speed_m_s
    return complex(rho_c * (3.0 + k + frequency / 37.0), rho_c * math.sin(frequency / (7.0 + k)))


def _same_bits(new: csr_matrix[np.complex128], old: csr_matrix[np.complex128]) -> None:
    assert new.shape == old.shape
    assert np.array_equal(new.indptr, old.indptr) and np.array_equal(new.indices, old.indices)
    assert new.data.dtype == old.data.dtype == np.complex128
    differ = int(np.count_nonzero(new.data.view(np.uint64) != old.data.view(np.uint64)))
    assert differ == 0, f"{differ} 格的位元跟原本那一條不同"


def _arguments() -> dict[str, float]:
    return {"density_kg_m3": PHYSICS.air_density_kg_m3, "sound_speed_m_s": PHYSICS.sound_speed_m_s}


@pytest.mark.parametrize("rigid", (False, True))
def test_whole_walls_match_the_old_sum_bit_for_bit(plain: fem.P2Operators, rigid: bool) -> None:
    walls: fem.FrequencyWallImpedances = {
        wall: None if rigid and wall == Wall.FLOOR else tuple(_impedance(k, f) for f in FREQUENCIES)
        for k, wall in enumerate(Wall.all())}
    rows = fem.checked_impedance_rows(walls, FREQUENCIES)
    systems = sweep_systems.FrequencySystems(plain, FREQUENCIES, rows, {}, **_arguments())
    for index, frequency in enumerate(FREQUENCIES):
        old = fem.assemble_helmholtz_system(plain, frequency_hz=frequency,
                                            wall_impedances={wall: row[index] for wall, row in rows.items()},
                                            **_arguments())
        _same_bits(systems(index), old)


def test_partly_zoned_walls_match_the_old_sum_bit_for_bit(zoned: fem.P2Operators) -> None:
    assert set(zoned.zone_boundary_mass) == set(ZONED)
    walls: fem.FrequencyWallImpedances = {
        wall: None if wall in ZONED else tuple(_impedance(k, f) for f in FREQUENCIES)
        for k, wall in enumerate(Wall.all())}
    zones: fem.FrequencyZoneImpedances = {
        wall: {name: tuple(_impedance(k + 3 * w, f) for f in FREQUENCIES)
               for k, name in enumerate(zoned.zone_boundary_mass[wall])}
        for w, wall in enumerate(ZONED)}
    rows = fem.checked_impedance_rows(walls, FREQUENCIES)
    zone_rows = fem.checked_zone_impedance_rows(zones, FREQUENCIES)
    systems = sweep_systems.FrequencySystems(zoned, FREQUENCIES, rows, zone_rows, **_arguments())
    for index, frequency in enumerate(FREQUENCIES):
        old = fem.assemble_zoned_helmholtz_system(
            zoned, frequency_hz=frequency,
            wall_impedances={wall: row[index] for wall, row in rows.items() if wall not in ZONED},
            zone_impedances={wall: {name: row[index] for name, row in cells.items()}
                             for wall, cells in zone_rows.items()},
            **_arguments())
        _same_bits(systems(index), old)


def test_gates_report_the_same_messages(plain: fem.P2Operators, zoned: fem.P2Operators) -> None:
    bad = {wall: (complex(-1.0, 0.0),) * len(FREQUENCIES) for wall in Wall.all()}
    rows = {wall: tuple(row) for wall, row in bad.items()}
    with pytest.raises(ValueError) as old:
        fem.assemble_helmholtz_system(plain, frequency_hz=FREQUENCIES[0],
                                      wall_impedances={wall: row[0] for wall, row in rows.items()}, **_arguments())
    with pytest.raises(ValueError) as new:
        sweep_systems.FrequencySystems(plain, FREQUENCIES, rows, {}, **_arguments())(0)
    assert str(new.value) == str(old.value)
    good = {wall: (_impedance(1, 40.0),) * len(FREQUENCIES) for wall in Wall.all()}
    with pytest.raises(ValueError, match="^分區牆不可同時提供整面阻抗$"):
        sweep_systems.FrequencySystems(zoned, FREQUENCIES, good,
                             {Wall.X0: {name: good[Wall.X0] for name in zoned.zone_boundary_mass[Wall.X0]}},
                             **_arguments())(0)


def _zoned_case(zoned: fem.P2Operators, broken: str
                ) -> tuple[dict[Wall, tuple[fem.Impedance | None, ...]], dict[Wall, dict[str, tuple[fem.Impedance, ...]]]]:
    rows: dict[Wall, tuple[fem.Impedance | None, ...]] = {
        wall: (None,) * len(FREQUENCIES) if wall in ZONED else tuple(_impedance(k, f) for f in FREQUENCIES)
        for k, wall in enumerate(Wall.all())}
    zones = {wall: {name: tuple(_impedance(k, f) for f in FREQUENCIES)
                    for k, name in enumerate(zoned.zone_boundary_mass[wall])} for wall in ZONED}
    first = next(iter(zones[Wall.X0]))
    if broken == "missing_wall":
        del zones[Wall.CEILING]
        rows[Wall.CEILING] = tuple(_impedance(9, f) for f in FREQUENCIES)
    elif broken == "missing_name":
        del zones[Wall.X0][first]
    elif broken == "none_zone":
        zones[Wall.X0][first] = cast(tuple[fem.Impedance, ...], (None,) * len(FREQUENCIES))
    else:
        zones[Wall.X0][first] = (complex(-1.0, 0.0),) * len(FREQUENCIES)
    return rows, zones


@pytest.mark.parametrize(("broken", "message"), (
    ("missing_wall", "恰好覆蓋各自的牆面"), ("missing_name", "分區阻抗代號必須完整"),
    ("none_zone", "不能給 None"), ("active_zone", "阻抗")))
def test_zoned_gates_report_the_same_messages(zoned: fem.P2Operators, broken: str, message: str) -> None:
    """分區那一段閘門（照抄的 :func:`sweep_systems._checked_zoned`）報的每一句都跟原本那一支一樣。"""
    rows, zones = _zoned_case(zoned, broken)
    with pytest.raises(ValueError) as old:
        fem.assemble_zoned_helmholtz_system(
            zoned, frequency_hz=FREQUENCIES[0],
            wall_impedances={wall: row[0] for wall, row in rows.items() if wall not in zones},
            zone_impedances={wall: {name: row[0] for name, row in cells.items()} for wall, cells in zones.items()},
            **_arguments())
    with pytest.raises(ValueError) as new:
        sweep_systems.FrequencySystems(zoned, FREQUENCIES, rows, zones, **_arguments())(0)
    assert str(new.value) == str(old.value) and message in str(new.value)


@pytest.mark.parametrize("zoned_room", (False, True))
def test_sweep_pressures_match_the_old_sweep_bit_for_bit(plain: fem.P2Operators, zoned: fem.P2Operators,
                                                         zoned_room: bool) -> None:
    operators = zoned if zoned_room else plain
    walls: fem.FrequencyWallImpedances = {
        wall: None if wall == Wall.FLOOR or (zoned_room and wall in ZONED)
        else tuple(_impedance(k, f) for f in FREQUENCIES) for k, wall in enumerate(Wall.all())}
    zones: fem.FrequencyZoneImpedances | None = {
        wall: {name: tuple(_impedance(k, f) for f in FREQUENCIES) for k, name in enumerate(zoned.zone_boundary_mass[wall])}
        for wall in ZONED} if zoned_room else None
    sources = {"L": Point(0.7, 0.6, 0.5), "R": Point(2.2, 0.5, 0.9)}
    loads = {name: fem.point_source_load(operators, point) for name, point in sources.items()}
    receivers = {"a": Point(1.5, 1.3, 0.8), "b": Point(2.6, 1.7, 1.1)}
    old = fem.solve_frequency_responses_many(
        operators, right_hand_sides=loads, receivers=receivers, frequencies_hz=FREQUENCIES, wall_impedances=walls,
        zone_impedances=zones, frequency_indices=(0, 2, 4), density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
    new = sweep_systems.solve_frequency_responses_many(
        operators, right_hand_sides=loads, receivers=receivers, frequencies_hz=FREQUENCIES, wall_impedances=walls,
        zone_impedances=zones, frequency_indices=(0, 2, 4), density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
    assert old.keys() == new.keys()
    for pair, values in old.items():
        assert np.array_equal(values.view(np.uint64), new[pair].view(np.uint64)), pair


def test_sweep_still_guards_the_anchor_positions(plain: fem.P2Operators, monkeypatch: pytest.MonkeyPatch) -> None:
    real = sweep_systems.FrequencySystems.__call__

    def shifted(self: sweep_systems.FrequencySystems, index: int) -> csr_matrix[np.complex128]:
        system = real(self, index)
        if index:
            system.indices = np.roll(system.indices, 1)
        return system

    monkeypatch.setattr(sweep_systems.FrequencySystems, "__call__", shifted)
    walls = {wall: _impedance(k, 40.0) for k, wall in enumerate(Wall.all())}
    with pytest.raises(ValueError, match="^有限元素矩陣非零位置與錨定矩陣不同$"):
        sweep_systems.solve_frequency_responses_many(
            plain, right_hand_sides={"L": fem.point_source_load(plain, Point(0.7, 0.6, 0.5))},
            receivers={"a": Point(1.5, 1.3, 0.8)}, frequencies_hz=FREQUENCIES, wall_impedances=walls,
            frequency_indices=(0, 1), density_kg_m3=DENSITY, sound_speed_m_s=SPEED)
