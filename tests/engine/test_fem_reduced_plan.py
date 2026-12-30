"""非長方形房間的完整算子（票 #1403 第四刀 e1）：房間殼網格的完整模型、斜牆照固定材質。

完整模型跟第二階段那一路（``fem_batch``）同一張網格、同一個逐圖層組裝，所以同一組阻抗兩邊的座位能量對得上；
斜牆不是設計面片，換它的材質輸入雜湊與聲壓都變。
"""
from __future__ import annotations

import numpy as np
import pytest

from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import ZoneCell
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import fem_reduced as reduced
from aosr.physics.fem_batch import solve_plan_fem_energies_many
from aosr.geometry.patch_keys import boundary_patches
from tests.engine._zone_rom_case import SETTINGS

AXIS = (40.0, 50.0, 63.0, 80.0)
ROOM = Room(2.0, 1.6, 1.1)
FRAME = PlanFrame("x0", ROOM)
LIMITS = PlanLimits(0.5, 1e-9)
CUT = CornerCut(0.4, 0.4)
NO_CUT = CornerCut(0.0, 0.0)
SOURCES = {"source": Point(0.4, 0.5, 0.5)}
SEATS = {"seat": Point(1.3, 0.9, 0.6)}
ZONES = {"x0": (ZoneCell("a", (0.0, 0.7), (0.0, 1.1)), ZoneCell("b", (0.7, 1.6), (0.0, 1.1)))}
PATCHES = boundary_patches({Wall.X0: ("a", "b")})
CORNER_Z = {"back_left": 900.0, "back_right": 1500.0}
IDENTITY = "phys-v1:" + "0" * 64


def _plan() -> PlanWalls:
    depth, width = FRAME.depth_width()
    return PlanWalls(depth, width, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (NO_CUT, NO_CUT, CUT, CUT))


def _operators(corners: dict[str, float] = CORNER_Z) -> reduced.FullOperators:
    return reduced.export_plan_operators(
        _plan(), FRAME, LIMITS, SOURCES, SEATS, patch_keys=PATCHES, zones=ZONES,
        fixed_impedances={name: dict.fromkeys(AXIS, value) for name, value in corners.items()},
        density_kg_m3=1.2, sound_speed_m_s=343.0, physics_identity=IDENTITY,
        max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ)


def _materials(seed: int, count: int) -> list[reduced.FrequencyPatchImpedances]:
    rng = np.random.default_rng(seed)
    return [{patch: tuple(complex(z) for z in 411.6 * (rng.uniform(2, 12) - 1j * rng.uniform(0.5, 2) * 100 / np.asarray(AXIS)))
             for patch in PATCHES} for _ in range(count)]


@pytest.fixture(scope="module")
def operators() -> reduced.FullOperators:
    return _operators()


def test_plan_operators_map_layers_to_patches(operators: reduced.FullOperators) -> None:
    """前牆兩區各對前牆一個子圖層，其餘外框牆對同名的平面牆；兩面斜牆是固定圖層，不是設計面片。"""
    shell = operators.shell
    assert shell is not None and operators.patch_keys == PATCHES
    assert shell.patch_layers[(Wall.X0, "a")] == "front.a" and shell.patch_layers[(Wall.XL, "")] == "back"
    assert shell.fixed_layers() == ("back_left", "back_right")
    assert len(operators.fixed_boundary) == 2 and all(matrix.nnz for matrix in operators.fixed_boundary)


def test_full_solve_matches_stage_two_fem(operators: reduced.FullOperators) -> None:
    """同一組阻抗：替身的完整解跟第二階段那一路的座位能量相同（同一張網格、同一個組裝，只差取值的加法次序）。"""
    values = _materials(3, 1)[0]
    rows = reduced.impedance_rows([values], AXIS, patch_keys=PATCHES)[0]
    solver = reduced.FullSolver(operators, max_relative_residual=1e-8)
    full = [float(abs(solver.solve(f, reduced.walls_at(rows, i))[0] @ operators.receivers["seat"]) ** 2)
            for i, f in enumerate(AXIS)]
    stage_two = solve_plan_fem_energies_many(
        plan=_plan(), frame=FRAME, limits=LIMITS, candidates={"c": (SOURCES, SEATS)},
        wall_impedances={wall: rows[(wall, "")] for wall in Wall.all() if (wall, "") in rows} | {Wall.X0: 1.0},
        frequencies_hz=AXIS, density_kg_m3=1.2, sound_speed_m_s=343.0, layer_impedances=dict(CORNER_Z),
        zones=ZONES, zone_impedances={Wall.X0: {zone: tuple(complex(z) for z in rows[(Wall.X0, zone)] if z is not None)
                                                for zone in ("a", "b")}},
    )["c"][("source", "seat")]
    assert np.allclose(full, stage_two, rtol=1e-11, atol=0.0)


def test_corner_material_changes_the_model(operators: reduced.FullOperators) -> None:
    """斜牆換材質：輸入雜湊、完整模型指紋都不同；完整解的座位聲壓跟著變。"""
    other = _operators({"back_left": 900.0, "back_right": 400.0})
    rows = reduced.impedance_rows(_materials(1, 1), AXIS, patch_keys=PATCHES)
    assert reduced.input_hash(other, AXIS, rows, SETTINGS) != reduced.input_hash(operators, AXIS, rows, SETTINGS)
    assert reduced.operators_digest(other) != reduced.operators_digest(operators)
    walls = reduced.walls_at(rows[0], 0)
    first = reduced.FullSolver(operators, max_relative_residual=1e-8).solve(AXIS[0], walls)
    second = reduced.FullSolver(other, max_relative_residual=1e-8).solve(AXIS[0], walls)
    assert not np.allclose(first, second, rtol=1e-3)


def test_fixed_layers_must_cover_every_corner_and_frequency() -> None:
    """網格裡的斜牆少給一面就停；固定圖層沒有那個頻率的阻抗也停。"""
    with pytest.raises(ValueError, match="恰好一次"):
        _operators({"back_left": 900.0})
    shell = _operators().shell
    assert shell is not None
    with pytest.raises(ValueError, match="沒有 41.0 Hz"):
        shell.fixed_at(41.0)


def test_zone_clipped_away_has_zero_boundary_and_still_hashes() -> None:
    """左牆（外框 y0）到 x 1.6 就轉成斜牆：寫在 1.65–2.0 的那一區整塊在平面外，沒有圖層，B 是零，指紋照算（審查）。"""
    zones = {"y0": tuple(ZoneCell(n, u, (0.0, 1.1)) for n, u in (("a", (0.0, 1.0)), ("b", (1.0, 1.65)), ("c", (1.65, 2.0))))}
    patches = boundary_patches({Wall.Y0: ("a", "b", "c")})
    clipped = reduced.export_plan_operators(
        _plan(), FRAME, LIMITS, SOURCES, SEATS, patch_keys=patches, zones=zones,
        fixed_impedances={name: dict.fromkeys(AXIS, value) for name, value in CORNER_Z.items()},
        density_kg_m3=1.2, sound_speed_m_s=343.0, physics_identity=IDENTITY,
        max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ)
    assert clipped.shell is not None and (Wall.Y0, "c") not in clipped.shell.patch_layers
    assert clipped.boundary[patches.index((Wall.Y0, "c"))].nnz == 0
    assert len(reduced.operators_digest(clipped)) == 64


# ---- 補審（#1462 回頭審）：每一題都先在合併版上紅過 ----


@pytest.mark.parametrize("row", ((-400.0,) * 4, (0.0,) * 4, (None, 1500.0, 1500.0, 1500.0)),
                         ids=("negative", "zero", "rigid-mixed"))
def test_corner_impedances_pass_the_stage_two_gate(row: tuple[float | None, ...]) -> None:
    """抓：斜牆阻抗負的、零（組裝才除以零）、硬牆跟有值混用，第二階段拒收、替身入口照算。"""
    with pytest.raises(ValueError, match="back_left"):
        reduced.export_plan_operators(
            _plan(), FRAME, LIMITS, SOURCES, SEATS, patch_keys=PATCHES, zones=ZONES,
            fixed_impedances={"back_left": dict(zip(AXIS, row, strict=True)), "back_right": dict.fromkeys(AXIS, 1500.0)},
            density_kg_m3=1.2, sound_speed_m_s=343.0, physics_identity=IDENTITY,
            max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ)


def test_plan_mesh_is_the_stage_two_mesh() -> None:
    """抓：網格上限給 80 Hz 就切出比第二階段（固定 300 Hz 上限）粗得多的網格，數字差好幾個百分點也不報錯。"""
    with pytest.raises(ValueError, match="網格"):
        reduced.export_plan_operators(
            _plan(), FRAME, LIMITS, SOURCES, SEATS, patch_keys=PATCHES, zones=ZONES,
            fixed_impedances={name: dict.fromkeys(AXIS, value) for name, value in CORNER_Z.items()},
            density_kg_m3=1.2, sound_speed_m_s=343.0, physics_identity=IDENTITY, max_frequency_hz=80.0)


def test_integer_frequency_keys_hash_like_float_keys(operators: reduced.FullOperators) -> None:
    """抓：斜牆頻率鍵給整數時查值正常，完整模型指紋卻在 int.hex 那裡崩潰。"""
    integers = reduced.export_plan_operators(
        _plan(), FRAME, LIMITS, SOURCES, SEATS, patch_keys=PATCHES, zones=ZONES,
        fixed_impedances={name: {int(f): value for f in AXIS} for name, value in CORNER_Z.items()},
        density_kg_m3=1.2, sound_speed_m_s=343.0, physics_identity=IDENTITY,
        max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ)
    assert reduced.operators_digest(integers) == reduced.operators_digest(operators)


def test_undeclared_patch_key_is_refused() -> None:
    """抓：面片清單多一個沒宣告的區（打錯字），被當成裁掉的區補零，改它的阻抗解逐位不變。"""
    with pytest.raises(ValueError, match="typo"):
        reduced.export_plan_operators(
            _plan(), FRAME, LIMITS, SOURCES, SEATS, patch_keys=boundary_patches({Wall.X0: ("a", "b", "typo")}),
            zones=ZONES, fixed_impedances={name: dict.fromkeys(AXIS, value) for name, value in CORNER_Z.items()},
            density_kg_m3=1.2, sound_speed_m_s=343.0, physics_identity=IDENTITY,
            max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ)
