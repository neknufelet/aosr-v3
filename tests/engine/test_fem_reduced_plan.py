"""非長方形房間的有限元素替身（票 #1403 第四刀 e1）：房間殼網格的完整模型、斜牆照固定材質、替身存讀與可微求值。

完整模型跟第二階段那一路（``fem_batch``）同一張網格、同一個逐圖層組裝，所以同一組阻抗兩邊的座位能量對得上；
替身照長方體那一路的留出材料與登記尺核；斜牆不是設計面片，換它的材質替身就不同（輸入雜湊、聲壓都變）。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.paths import config_path
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import ZoneCell
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import fem_reduced as reduced
from aosr.physics.fem_batch import solve_plan_fem_energies_many
from aosr.physics.fem_reduced_boundary import boundary_patches
from aosr.physics.fem_reduced_build import build_reduced_model
from aosr.physics.fem_reduced_check import validate_reduced, within_reduced_contract
from aosr.physics.fem_reduced_store import computation_digest, load_reduced, save_reduced
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._precision_contracts import contract_value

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
SETTINGS = load_reduced_model_settings(config_path("fem_reduced.toml")).model_copy(update={
    "initial_impedance_count": 8, "initial_frequency_count": 4, "max_full_solves": 32})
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


@pytest.fixture(scope="module")
def model(operators: reduced.FullOperators) -> reduced.ReducedModel:
    return build_reduced_model(operators, AXIS, _materials(1, 8), settings=SETTINGS)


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


def test_plan_reduced_model_holds_out_and_round_trips(model: reduced.ReducedModel, operators: reduced.FullOperators,
                                                       tmp_path: Path) -> None:
    """留出材料過登記的兩把尺；存讀一圈固定圖層與計算指紋不變。"""
    report = validate_reduced(model, operators, _materials(99, 2))
    assert within_reduced_contract(report, frequency_db=contract_value("fem_reduced_holdout_frequency_db"),
                                   band_db=contract_value("fem_reduced_holdout_band_db")), report
    assert model.fixed_layers == ("back_left", "back_right")
    assert model.fixed_impedances == ((900.0,) * len(AXIS), (1500.0,) * len(AXIS))
    save_reduced(model, tmp_path / "plan.npz")
    loaded = load_reduced(tmp_path / "plan.npz")
    assert loaded.matrices.fixed_boundary is not None and model.matrices.fixed_boundary is not None
    assert np.array_equal(loaded.matrices.fixed_boundary, model.matrices.fixed_boundary)
    assert (loaded.fixed_layers, loaded.fixed_impedances) == (model.fixed_layers, model.fixed_impedances)
    assert computation_digest(loaded) == computation_digest(model)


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


def test_jax_matches_numpy_with_fixed_layers(model: reduced.ReducedModel, tmp_path: Path) -> None:
    """可微求值（JAX，子行程雙精度）跟 numpy 同一個算式，斜牆照固定係數疊進去。"""
    rows = reduced.impedance_rows(_materials(7, 1), AXIS, patch_keys=PATCHES)[0]
    values = np.asarray([rows[key] for key in PATCHES], dtype=np.complex128)
    expected = []
    for index, frequency in enumerate(AXIS):
        k2, coefficients = reduced.system_coefficients(frequency, reduced.walls_at(rows, index), density_kg_m3=1.2,
                                                       sound_speed_m_s=343.0, patch_keys=PATCHES)
        expected.append(reduced.evaluate_reduced(model.matrices, k2, coefficients, model.fixed_coefficients(index)))
    save_reduced(model, tmp_path / "model.npz")
    np.save(tmp_path / "z.npy", values, allow_pickle=False)
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    probe = Path(__file__).with_name("_plan_rom_jax_probe.py")
    process = subprocess.run([sys.executable, str(probe), str(tmp_path)], cwd=tmp_path, env=env,
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr
    reference = np.asarray(expected)
    for name in ("pressure.npy", "batched.npy"):
        pressure = np.load(tmp_path / name, allow_pickle=False)
        assert np.all(np.abs(pressure - reference) <= contract_value("fem_reduced_jax_vs_numpy") * np.abs(reference))
    without = reduced.evaluate_reduced(model.matrices, *reduced.system_coefficients(
        AXIS[0], reduced.walls_at(rows, 0), density_kg_m3=1.2, sound_speed_m_s=343.0, patch_keys=PATCHES),
        np.zeros(2, dtype=np.complex128))
    assert not np.allclose(without, reference[0], rtol=1e-6)  # 斜牆真的有進算式
    with pytest.raises(ValueError, match="固定圖層係數"):
        reduced.evaluate_reduced(model.matrices, 1.0, np.zeros(len(PATCHES), dtype=np.complex128))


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


def test_validation_refuses_other_corner_materials(model: reduced.ReducedModel) -> None:
    """斜牆換材質網格雜湊不變，替身跟完整模型配對時另比固定圖層，不同就停（審查）。"""
    other = _operators({"back_left": 900.0, "back_right": 400.0})
    assert other.mesh_hash == model.mesh_hash
    with pytest.raises(ValueError, match="斜牆"):
        validate_reduced(model, other, _materials(99, 1))
