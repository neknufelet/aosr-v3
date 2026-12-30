"""#561 第五步：面片排序、非均勻快照、舊檔、存讀與可微求值。

控制答案：2026-11-04 在 c6f5138a286de8a1c73cebd21a536de18759af53 的產品程式單緒實量，只留輸入雜湊；矩陣經有限元素
直接解（PARDISO），跨處理器不逐位，不錄（verification-split-stand-in-wiring-and-cross-cpu-tolerance 第 2 條；雲端 Xeon 6975P 實紅過）。
舊檔由 ``_zone_rom_case.write_v1`` 照起點 ``save_reduced`` 的寫法現產（第 1 版格式）。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from aosr.geometry.shoebox import Room, Wall
from aosr.geometry.shoebox_mesh import ShoeboxMesh, WallPartitions, generate_shoebox_mesh
from aosr.physics import fem_reduced as reduced
from tests.engine._zone_rom_case import AXIS, PARTITIONS, ROOM, SETTINGS, operators

EXPECTED_PATCHES = ((Wall.FLOOR, ""), (Wall.CEILING, ""), (Wall.X0, "right"), (Wall.X0, "left"),
                    (Wall.XL, ""), (Wall.Y0, ""), (Wall.YL, ""))


def _zoned_operators(reverse: bool = False) -> reduced.FullOperators:
    whole = operators()
    partitions = {wall: tuple(reversed(rectangles)) if reverse else rectangles for wall, rectangles in PARTITIONS.items()}
    return reduced.export_room_operators(ROOM, whole.source_points, whole.receiver_points,
        density_kg_m3=whole.density_kg_m3, sound_speed_m_s=whole.sound_speed_m_s,
        physics_identity=whole.physics_identity, max_frequency_hz=80.0, partitions=partitions)


def _zoned_materials(seed: int, count: int) -> list[reduced.FrequencyPatchImpedances]:
    # 每區獨立抽樣；同面兩區刻意不同，不能用整面均勻快照冒充。
    rng = np.random.default_rng(seed)
    return [{patch: tuple(complex(z) for z in 411.6 * (rng.uniform(2, 12) - 1j * rng.uniform(0.5, 2) * 100 / np.asarray(AXIS)))
             for patch in EXPECTED_PATCHES} for _ in range(count)]


@pytest.fixture(scope="module")
def zoned_operators() -> reduced.FullOperators:
    return _zoned_operators()


def test_patch_order_follows_scheme_not_triangle_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    zoned_operators = _zoned_operators()
    assert zoned_operators.patch_keys == EXPECTED_PATCHES
    assert _zoned_operators().patch_keys == EXPECTED_PATCHES
    swapped = _zoned_operators(reverse=True)
    assert swapped.patch_keys == (*EXPECTED_PATCHES[:2], EXPECTED_PATCHES[3], EXPECTED_PATCHES[2], *EXPECTED_PATCHES[4:])

    def permuted(room: Room, *, max_frequency_hz: float, elements_per_wavelength: int,
                 sound_speed_m_s: float, random_seed: int, partitions: WallPartitions | None = None) -> ShoeboxMesh:
        mesh = generate_shoebox_mesh(room, max_frequency_hz=max_frequency_hz, elements_per_wavelength=elements_per_wavelength,
                        sound_speed_m_s=sound_speed_m_s, random_seed=random_seed, partitions=partitions)
        assert mesh.boundary_zone_ids is not None
        return replace(mesh, boundary_triangles=mesh.boundary_triangles[::-1].copy(),
                       boundary_wall_indices=mesh.boundary_wall_indices[::-1].copy(),
                       boundary_zone_ids=mesh.boundary_zone_ids[::-1].copy())

    monkeypatch.setattr(reduced, "generate_shoebox_mesh", permuted)
    shuffled = _zoned_operators()
    assert shuffled.patch_keys == EXPECTED_PATCHES
    assert tuple(shuffled.p2.zone_boundary_mass[Wall.X0]) != tuple(zoned_operators.p2.zone_boundary_mass[Wall.X0])
    # 用反向首現的 P2 映射，邊界列仍須按方案指定的順序取矩陣。
    matrices = zoned_operators.p2.zone_boundary_mass[Wall.X0]
    p2 = replace(zoned_operators.p2, zone_boundary_mass={Wall.X0: dict(reversed(tuple(matrices.items())))})
    reordered = replace(zoned_operators, p2=p2)
    assert reordered.patch_keys == EXPECTED_PATCHES
    for actual, (wall, zone) in zip(reordered.boundary, EXPECTED_PATCHES, strict=True):
        expected = p2.zone_boundary_mass[wall][zone] if zone else p2.boundary_mass[wall]
        assert actual is expected


def test_scheme_exports_partitioned_operators_and_preserves_solver_zones() -> None:
    from aosr.physics import report_io
    from aosr.reporting.fem_reduced_scheme import export_operators
    from aosr.reporting.scheme import Scheme
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine._furniture_cases import CAPABILITIES, pair
    from tests.engine._surface_zone_cases import rectangle_document

    scheme = Scheme.model_validate(rectangle_document())
    first = export_operators(scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY, max_frequency_hz=40)
    assert len(first.patch_keys) == 21
    assert first.patch_keys[:5] == ((Wall.FLOOR, ""), (Wall.CEILING, "r0_c0"), (Wall.CEILING, "r0_c1"),
                                   (Wall.CEILING, "r1_c0"), (Wall.CEILING, "r1_c1"))
    zones = dict(scheme.scene.surface_zones_by_wall or {})
    zones["ceiling"] = tuple(reversed(zones["ceiling"]))
    swapped = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"surface_zones_by_wall": zones})})
    second = export_operators(swapped, capabilities=CAPABILITIES, directivity=DIRECTIVITY, max_frequency_hz=40)
    assert second.patch_keys[:5] == (first.patch_keys[0], *reversed(first.patch_keys[1:5]))
    inputs = report_io.load_input_document(pair(scheme), CAPABILITIES, DIRECTIVITY)
    solved = report_io.solver_inputs(inputs)
    assert solved.surface_zones_by_wall == scheme.scene.surface_zones_by_wall
    assert solved.materials_by_wall == {}


def test_input_hash_binds_patch_order_with_identical_zone_impedances(zoned_operators: reduced.FullOperators) -> None:
    values = dict(_zoned_materials(1, 1)[0])
    values[(Wall.X0, "left")] = values[(Wall.X0, "right")]
    swapped = (*EXPECTED_PATCHES[:2], EXPECTED_PATCHES[3], EXPECTED_PATCHES[2], *EXPECTED_PATCHES[4:])
    training = reduced.impedance_rows([values], AXIS, patch_keys=EXPECTED_PATCHES)
    assert training[0][EXPECTED_PATCHES[2]] == training[0][EXPECTED_PATCHES[3]]
    original = reduced.input_hash(zoned_operators, AXIS, training, SETTINGS)
    reordered = reduced.input_hash(replace(zoned_operators, patch_keys=swapped), AXIS, training, SETTINGS)
    assert reordered != original


def test_full_system_is_independent_of_zone_matrix_discovery(zoned_operators: reduced.FullOperators) -> None:
    matrices = zoned_operators.p2.zone_boundary_mass[Wall.X0]
    reversed_p2 = replace(zoned_operators.p2, zone_boundary_mass={Wall.X0: dict(reversed(tuple(matrices.items())))})
    reordered = replace(zoned_operators, p2=reversed_p2)
    values = reduced.walls_at(reduced.impedance_rows(_zoned_materials(99, 1), AXIS,
                                                    patch_keys=EXPECTED_PATCHES)[0], 0)
    systems = [reduced.FullSolver(op, max_relative_residual=SETTINGS.full_solve_max_relative_residual).system(AXIS[0], values)
               for op in (zoned_operators, reordered)]
    assert systems[0].data.tobytes() == systems[1].data.tobytes()


def test_input_hash_ignores_material_mapping_insertion_order(zoned_operators: reduced.FullOperators) -> None:
    training = reduced.impedance_rows(_zoned_materials(1, 8), AXIS, patch_keys=EXPECTED_PATCHES)
    reordered = tuple(dict(reversed(tuple(rows.items()))) for rows in training)
    assert reduced.input_hash(zoned_operators, AXIS, training, SETTINGS) == reduced.input_hash(
        zoned_operators, AXIS, reordered, SETTINGS)
