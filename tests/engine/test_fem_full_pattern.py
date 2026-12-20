"""#1612：長方體（含分區）完整模型矩陣改成固定非零位置組裝，數值與非零位置要跟原本的 scipy 相加逐位一樣。

原本那一條（:func:`assemble_helmholtz_system`、:func:`assemble_zoned_helmholtz_system`）照舊留在有限元素模組，
這裡拿它當答案逐位比：非零位置、每一格的實部與虛部的位元都要一樣（連 -0.0 與 +0.0 也分）。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from aosr.geometry.shoebox import Wall
from aosr.physics.fem_full_pattern import ShoeboxPattern
from aosr.physics.fem_helmholtz import Impedance, assemble_helmholtz_system, assemble_zoned_helmholtz_system
from aosr.physics.fem_reduced import FullOperators, FullSolver
from aosr.physics import fem_full_batch
from aosr.physics.fem_helmholtz import _complex_csr
from aosr.physics.fem_reduced_boundary import BoundaryImpedances, PatchKey, WallPatchKey
from aosr.reporting.fem_reduced_scheme import export_operators
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._material_gradient_zones_case import scheme
from tests.engine._parallel_full_solves_probe import _operators

FREQUENCIES = (31.5, 40.0, 50.0, 63.0, 79.37)
LIMIT = 1e-9  # 完整解殘差上限：這裡只組矩陣、不解，給多少都不影響


@pytest.fixture(scope="module")
def room() -> FullOperators:
    return _operators()


@pytest.fixture(scope="module")
def zoned() -> FullOperators:
    return export_operators(scheme(), capabilities=CAPABILITIES, directivity=DIRECTIVITY, max_frequency_hz=80)


def _same_bits(new: csr_matrix[np.complex128], old: csr_matrix[np.complex128]) -> None:
    assert new.shape == old.shape
    assert np.array_equal(new.indptr, old.indptr) and np.array_equal(new.indices, old.indices)
    assert new.data.dtype == old.data.dtype == np.complex128
    differ = int(np.count_nonzero(new.data.view(np.uint64) != old.data.view(np.uint64)))
    assert differ == 0, f"{differ} 格的位元跟原本那一條不同"


def _old_zoned(operators: FullOperators, frequency_hz: float,
               values: dict[PatchKey, Impedance | None]) -> csr_matrix[np.complex128]:
    """#1612 之前 ``FullSolver.system`` 分區那一條，原樣抄來當答案。"""
    # 長方體只有外框牆鍵：只收窄型別給型別檢查器看（#2026 第二棒面片鍵多了斜牆），執行時什麼都不做。
    walls = cast(Mapping[WallPatchKey, Impedance | None], values)
    zones: dict[Wall, dict[str, Impedance]] = {}
    for (wall, zone), value in walls.items():
        if zone:
            assert value is not None
            zones.setdefault(wall, {})[zone] = value
    ordered_p2 = replace(operators.p2, zone_boundary_mass={
        wall: {zone: operators.p2.zone_boundary_mass[wall][zone] for zone in named}
        for wall, named in zones.items()})
    return assemble_zoned_helmholtz_system(
        ordered_p2, frequency_hz=frequency_hz,
        wall_impedances={wall: value for (wall, zone), value in walls.items() if not zone},
        zone_impedances=zones, density_kg_m3=operators.density_kg_m3, sound_speed_m_s=operators.sound_speed_m_s)


def _six_walls(rigid: tuple[Wall, ...] = ()) -> dict[Wall, Impedance | None]:
    """複數、純實數（float）、剛性三種都有：係數與乘法的每一種型別都要跟原本那一條一樣。"""
    walls: dict[Wall, Impedance | None] = {}
    for index, wall in enumerate(Wall.all()):
        walls[wall] = None if wall in rigid else (1650.0 + 37.5 * index if index % 2 else
                                                   complex(1400.0 + 113.0 * index, -97.0 - 41.0 * index))
    return walls


@pytest.mark.parametrize("rigid", [(), (Wall.all()[1],), (Wall.all()[0], Wall.all()[3], Wall.all()[5])])
def test_six_wall_room_matches_the_scipy_assembly_bit_for_bit(room: FullOperators, rigid: tuple[Wall, ...]) -> None:
    solver = FullSolver(room, max_relative_residual=LIMIT)
    walls = _six_walls(rigid)
    for frequency in FREQUENCIES:
        old = assemble_helmholtz_system(room.p2, frequency_hz=frequency, wall_impedances=walls,
                                        density_kg_m3=room.density_kg_m3, sound_speed_m_s=room.sound_speed_m_s)
        _same_bits(solver.system(frequency, walls), old)


def _zoned_values(operators: FullOperators, rigid_whole: bool) -> dict[PatchKey, Impedance | None]:
    values: dict[PatchKey, Impedance | None] = {}
    rigid_done = False
    for index, (wall, zone) in enumerate(operators.patch_keys):
        if not zone and rigid_whole and not rigid_done:
            values[(wall, zone)], rigid_done = None, True
        else:
            values[(wall, zone)] = (900.0 + 61.0 * index if index % 3 == 0 else
                                    complex(1200.0 + 73.0 * index, 55.0 - 29.0 * index))
    return values


@pytest.mark.parametrize("rigid_whole", [False, True])
def test_zoned_room_matches_the_scipy_assembly_bit_for_bit(zoned: FullOperators, rigid_whole: bool) -> None:
    assert any(zone for _, zone in zoned.patch_keys) and any(not zone for _, zone in zoned.patch_keys)
    solver = FullSolver(zoned, max_relative_residual=LIMIT)
    values = _zoned_values(zoned, rigid_whole)
    for frequency in FREQUENCIES:
        _same_bits(solver.system(frequency, values), _old_zoned(zoned, frequency, values))
    # 換一組材料（同樣的剛性面）：沿用同一份非零位置，照樣逐位一樣。
    other = {key: (None if value is None else complex(value) * (1.3 - 0.2j)) for key, value in values.items()}
    _same_bits(solver.system(50.0, other), _old_zoned(zoned, 50.0, other))
    assert len(solver._shoebox_patterns) == 1


def test_the_pattern_is_built_once_and_every_system_shares_its_positions(room: FullOperators) -> None:
    solver = FullSolver(room, max_relative_residual=LIMIT)
    walls = _six_walls()
    first = solver.system(40.0, walls)
    second = solver.system(63.0, walls)
    assert len(solver._shoebox_patterns) == 1
    assert np.array_equal(first.indptr, second.indptr) and np.array_equal(first.indices, second.indices)
    # 每一份都是自己的陣列：解法器或呼叫端改了這一份，不准改到下一份。
    assert not np.shares_memory(first.indices, second.indices) and not np.shares_memory(first.data, second.data)
    first.data[:] = 0
    _same_bits(solver.system(63.0, walls), second)


@pytest.mark.parametrize(("bad", "words"), [(complex(-1.0, 5.0), "實部"), (0.0, "非零"), (complex(float("nan"), 1.0), "有限")])
def test_impedance_checks_are_kept(room: FullOperators, zoned: FullOperators, bad: complex, words: str) -> None:
    walls = _six_walls()
    walls[Wall.all()[2]] = bad
    with pytest.raises(ValueError, match=words):
        FullSolver(room, max_relative_residual=LIMIT).system(50.0, walls)
    values = _zoned_values(zoned, False)
    zone_key = next(key for key in zoned.patch_keys if key[1])
    with pytest.raises(ValueError, match=words):
        FullSolver(zoned, max_relative_residual=LIMIT).system(50.0, {**values, zone_key: bad})


def test_a_zone_without_material_is_refused(zoned: FullOperators) -> None:
    values = _zoned_values(zoned, False)
    zone_key = next(key for key in zoned.patch_keys if key[1])
    with pytest.raises(ValueError, match="分區"):
        FullSolver(zoned, max_relative_residual=LIMIT).system(50.0, {**values, zone_key: None})


def test_pattern_refuses_a_wrong_number_of_coefficients(room: FullOperators) -> None:
    pattern = ShoeboxPattern(room.stiffness, room.mass, [room.p2.boundary_mass[Wall.all()[0]]])
    with pytest.raises(ValueError, match="係數要 1 個"):
        pattern.system(1.0, [])


def test_zero_entries_are_dropped_like_scipy_and_duplicates_are_refused() -> None:
    """存了 0 的格子跟 scipy 相加一樣丟掉；同一格存兩次就拒收（先加再乘 k² 跟原本逐筆乘再加，末位可能不同）。"""
    stiffness = csr_matrix((np.array([3.0, 0.0, 4.0]), np.array([0, 1, 1]), np.array([0, 2, 3])), shape=(2, 2))
    mass = csr_matrix((np.array([0.5, 0.25]), np.array([0, 1]), np.array([0, 1, 2])), shape=(2, 2))
    term = csr_matrix((np.array([3.0]), np.array([1]), np.array([0, 0, 1])), shape=(2, 2))
    new = ShoeboxPattern(stiffness, mass, [term]).system(4.0, [2.0j])
    old = (stiffness - 4.0 * mass).astype(np.complex128)
    added = term.astype(np.complex128)
    added.data *= 2.0j
    _same_bits(new, _complex_csr((old + added).tocsr()))
    doubled = csr_matrix((np.array([0.25, 0.25, 0.25]), np.array([0, 0, 1]), np.array([0, 2, 3])), shape=(2, 2))
    with pytest.raises(ValueError, match="同一格存兩次"):
        ShoeboxPattern(stiffness, doubled, [term])


def _drifted(matrix: csr_matrix[np.complex128], solves: int) -> csr_matrix[np.complex128]:
    """第二題起非零位置少一格：錨定核對一定要擋下來，不准悄悄重排。"""
    if solves == 0:
        return matrix
    coo = matrix.tocoo()
    keep = np.arange(coo.nnz) != coo.nnz // 2
    return _complex_csr(csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=matrix.shape))


class _Drifting(FullSolver):
    def system(self, frequency_hz: float, walls: BoundaryImpedances) -> csr_matrix[np.complex128]:
        return _drifted(super().system(frequency_hz, walls), self.solves)


def test_the_cpu_anchor_check_still_refuses_a_changed_pattern(room: FullOperators) -> None:
    solver = _Drifting(room, max_relative_residual=1e-8)
    walls = _six_walls()
    solver.solve(40.0, walls)
    with pytest.raises(ValueError, match="有限元素矩陣非零位置與錨定矩陣不同"):
        solver.solve(50.0, walls)
    assert solver.solves == 1


def test_a_worker_anchors_on_its_first_job_and_refuses_a_changed_pattern(room: FullOperators) -> None:
    """平行工人的錨定是第一題的矩陣：之後非零位置不同照樣擋。"""
    walls = _six_walls()

    class Worker(fem_full_batch._WorkerSolver):
        def system(self, frequency_hz: float, walls: BoundaryImpedances) -> csr_matrix[np.complex128]:
            return _drifted(super().system(frequency_hz, walls), self.solves)

    worker = Worker(room, 1e-8, (40.0, walls))
    worker.solve(40.0, walls)
    with pytest.raises(ValueError, match="有限元素矩陣非零位置與錨定矩陣不同"):
        worker.solve(50.0, walls)
