"""非長方形房間的有限元素替身（票 #1403 第四刀 e1）：房間殼網格的完整模型、斜牆照固定材質、替身存讀與可微求值。

完整模型跟第二階段那一路（``fem_batch``）同一張網格、同一個逐圖層組裝，所以同一組阻抗兩邊的座位能量對得上；
替身照長方體那一路的留出材料與登記尺核；斜牆不是設計面片，換它的材質替身就不同（輸入雜湊、聲壓都變）。
"""
from __future__ import annotations

import hashlib
import math
import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.paths import config_path
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import ZoneCell
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import fem_reduced as reduced
from aosr.physics.fem_batch import solve_plan_fem_energies_many
from aosr.physics.fem_helmholtz import Impedance, P2Operators
from aosr.physics.fem_reduced_boundary import PatchKey, boundary_patches
from aosr.physics.fem_reduced_build import STOP_CANDIDATES_EXHAUSTED, STOP_RESIDUAL_MET, _Build, build_reduced_model
from aosr.physics.fem_reduced_check import validate_reduced, within_reduced_contract
from aosr.physics.fem_reduced_receipt import (
    HoldoutRulers, ReducedModelNotValidated, Ruler, load_validated_reduced, save_validation_receipt,
)
from aosr.physics.fem_reduced_store import (
    FIXED_LAYERS_FORMAT_VERSION, FORMAT_VERSION, computation_digest, load_reduced, manifest_path, operators_path,
    save_operators_stamp, save_reduced,
)
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._precision_contracts import contract_value

if TYPE_CHECKING:
    from skfem import Basis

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


# ---- 補審（#1462 回頭審）：每一題都先在合併版上紅過 ----

RULERS = HoldoutRulers(frequency=Ruler("fem_reduced_holdout_frequency_db", contract_value("fem_reduced_holdout_frequency_db")),
                       band=Ruler("fem_reduced_holdout_band_db", contract_value("fem_reduced_holdout_band_db")))
OTHER_CORNERS = {"back_left": 900.0, "back_right": 400.0}


def _validated(model: reduced.ReducedModel, operators: reduced.FullOperators, path: Path) -> Path:
    npz = path / "plan.npz"
    save_reduced(model, npz)
    save_validation_receipt(npz, validate_reduced(model, operators, _materials(99, 2)), rulers=RULERS, seconds=1.0)
    return npz


def test_stamp_refuses_operators_with_other_corner_materials(model: reduced.ReducedModel,
                                                             operators: reduced.FullOperators, tmp_path: Path) -> None:
    """抓：斜牆 1500 的替身收下斜牆 400 的完整模型指紋，之後拿 400 的指紋就載入 1500 的替身（網格、面片都一樣）。"""
    npz = _validated(model, operators, tmp_path)
    with pytest.raises(ValueError, match="斜牆"):
        save_operators_stamp(npz, _operators(OTHER_CORNERS), rulers=RULERS)
    assert not operators_path(npz).exists()


def test_carryover_refuses_a_stamp_without_the_corner_materials(model: reduced.ReducedModel,
                                                                operators: reduced.FullOperators, tmp_path: Path) -> None:
    """抓：舊程式寫的指紋小檔沒記斜牆材質；身分換了要靠指紋沿用時，有斜牆的替身不能憑它沿用。"""
    npz = _validated(model, operators, tmp_path)
    other = _operators(OTHER_CORNERS)
    stamp = save_operators_stamp(npz, operators, rulers=RULERS)
    document = json.loads(stamp.read_text(encoding="utf-8"))
    document = {key: value for key, value in document.items() if key in _OLD_STAMP_FIELDS}
    document["operators_digest"] = reduced.operators_digest(other)  # 舊程式照收的那一份
    stamp.write_text(json.dumps(document, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    with pytest.raises(ReducedModelNotValidated, match="斜牆"):
        load_validated_reduced(npz, rulers=RULERS, expected_mesh_hash=other.mesh_hash,
                               expected_physics_identity="phys-v1:" + "1" * 64,
                               current_operators_digest=reduced.operators_digest(other))


_OLD_STAMP_FIELDS = ("format_version", "manifest_sha256", "npz_sha256", "physics_identity", "stamped_physics_identity",
                     "operators_digest")


def test_surrogate_with_fixed_layers_has_its_own_format_version(model: reduced.ReducedModel, tmp_path: Path) -> None:
    """抓：帶斜牆的存檔仍標版本 2，合併前的讀檔程式讀得進、雜湊也過，卻漏算斜牆。版本 2 的檔帶斜牆也拒收。"""
    save_reduced(model, tmp_path / "plan.npz")
    manifest = json.loads(manifest_path(tmp_path / "plan.npz").read_text(encoding="utf-8"))
    assert manifest["format_version"] == FIXED_LAYERS_FORMAT_VERSION > FORMAT_VERSION
    manifest.pop("manifest_sha256")
    manifest["format_version"] = FORMAT_VERSION
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    manifest_path(tmp_path / "plan.npz").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1),
                                                    encoding="utf-8")
    with pytest.raises(ValueError, match="版本"):
        load_reduced(tmp_path / "plan.npz")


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


def test_fixed_coefficients_and_rows_must_cover_every_corner(model: reduced.ReducedModel, tmp_path: Path) -> None:
    """抓：係數陣列空的時求值跳過兩面斜牆、回錯的聲壓；固定阻抗列是空的也存得進去，要到讀檔才拒收。"""
    with pytest.raises(ValueError, match="固定圖層"):
        reduced.evaluate_reduced(model.matrices, 1.0, np.zeros(len(PATCHES), dtype=np.complex128),
                                 np.zeros(0, dtype=np.complex128))
    with pytest.raises(ValueError, match="固定圖層"):
        save_reduced(replace(model, fixed_impedances=()), tmp_path / "empty.npz")
    with pytest.raises(ValueError, match="固定圖層"):
        save_reduced(replace(model, fixed_impedances=((900.0,), (1500.0,))), tmp_path / "short.npz")
    assert not (tmp_path / "empty.npz").exists() and not (tmp_path / "short.npz").exists()


def test_greedy_rounds_measure_residuals_on_unsolved_points(operators: reduced.FullOperators) -> None:
    """抓（#1462 回頭審第 8 條）：上面那個模型 8 種材料 ×4 頻點全是起點快照，貪婪那一步一個候選都沒有，殘差換成丟錯照過。

    這裡多兩種材料（預算只夠起點快照）：第一輪一定要在那 8 個沒解過的點量殘差，量到的是有限的正數。"""
    model = build_reduced_model(operators, AXIS, _materials(1, 8) + _materials(5, 2), settings=SETTINGS)
    first = model.ledger.rounds[0]
    assert first.candidates == 2 * len(AXIS)
    assert math.isfinite(first.max_residual) and 0.0 < first.median_residual <= first.max_residual


def _direct_residual(solver: reduced.FullSolver, operators: reduced.FullOperators, basis: NDArray[np.float64],
                     frequency_hz: float, walls: dict[PatchKey, Impedance | None]) -> float:
    """不經過建模那一路：完整解那一路組出整個系統矩陣 A（含斜牆），在同一份基底上解 Galerkin 投影 VᵀAV y = Vᵀb，
    直接算 ‖b−A V y‖/‖b‖，逐支喇叭取最大。"""
    system = solver.system(frequency_hz, walls)
    projected = basis.T @ (system @ basis)
    return max(reduced.relative_residual(system, basis @ np.linalg.solve(projected, basis.T @ load), load)
               for load in operators.sources.values())


def test_greedy_residuals_equal_the_full_system_residual(operators: reduced.FullOperators) -> None:
    """抓（#1462 回頭審第 8 條後半）：上一題只斷言首輪殘差有限且為正，建模量殘差那一路漏掉斜牆（固定圖層）也照過。
    預算只夠起點快照，第一輪的基底就是起點快照的基底：照同一套挑法自己完整解一次、取同一份基底，對每個沒解過的點
    用完整系統矩陣直接算 ‖b−Au‖/‖b‖，最大值與中位數要等於建模帳第一輪記的。兩條路量的是同一個相對殘差，
    差不准超過完整解本身容許的相對殘差（設定檔 ``full_solve_max_relative_residual``）。"""
    training = _materials(1, 8) + _materials(5, 2)
    first = build_reduced_model(operators, AXIS, training, settings=SETTINGS).ledger.rounds[0]
    rows = reduced.impedance_rows(training, AXIS, patch_keys=operators.patch_keys)
    solver = reduced.FullSolver(operators, max_relative_residual=SETTINGS.full_solve_max_relative_residual)
    started = [(material, index)
               for material in reduced.even_indices(SETTINGS.initial_impedance_count, len(rows))
               for index in reduced.even_indices(SETTINGS.initial_frequency_count, len(AXIS))]
    snapshots = [row for material, index in started for row in solver.solve(AXIS[index], reduced.walls_at(rows[material], index))]
    basis = reduced.snapshot_basis(snapshots, SETTINGS.svd_relative_cutoff)
    unsolved = [(material, index) for material in range(len(rows)) for index in range(len(AXIS))
                if (material, index) not in started]
    assert first.candidates == len(unsolved) and first.rank == basis.shape[1]
    values = [_direct_residual(solver, operators, basis, AXIS[index], reduced.walls_at(rows[material], index))
              for material, index in unsolved]
    tolerance = SETTINGS.full_solve_max_relative_residual
    assert abs(max(values) - first.max_residual) <= tolerance, (max(values), first.max_residual)
    assert abs(float(np.median(values)) - first.median_residual) <= tolerance, (np.median(values), first.median_residual)


def _two_unknown_operators() -> reduced.FullOperators:
    """兩個未知數的小算子：25 Hz 的完整解恰為 [1, 0]（起點快照得一階基底），50 Hz 時 k = 1、降階的 K − k²M 恰為 0
    （奇異），邊界層只在第二個未知數上、投影到這個基底是 0。"""
    walls = Wall.all()
    layer = {wall: csr_matrix(np.diag([0.0, 1.0])) for wall in walls}
    shell = reduced.ShellLayers({wall.wall_name(): mass for wall, mass in layer.items()},
                                {(wall, ""): wall.wall_name() for wall in walls}, {})
    return reduced.FullOperators(
        P2Operators(cast("Basis", None), csr_matrix([[1.0, -0.25], [-0.25, 1.0]]), csr_matrix(np.eye(2)), layer),
        {"source": Point(0.5, 0.5, 0.5)}, {"seat": Point(0.1, 0.5, 0.5)},
        {"source": np.array([0.75, -0.25], dtype=np.complex128)}, {"seat": np.array([1.0, 0.0])},
        1.2, 2 * np.pi * 50.0, "mesh", IDENTITY, shell=shell)


def test_singular_reduced_candidate_is_solved_instead_of_aborting(tmp_path: Path) -> None:
    """3c 8：貪婪選點量候選殘差時，候選那一點的降階系統剛好奇異（25 Hz 快照得一階基底 [1, 0]，50 Hz 落在它的共振點），
    同一點的完整系統其實解得出來，也還有預算補快照。現在的替身在那一點解不出來，正是最該補的點，不能讓整次建模中止；
    補完要建得成、存得進去（建模帳寫進 manifest 不准有非有限數）。"""
    operators = _two_unknown_operators()
    settings = SETTINGS.model_copy(update={"initial_impedance_count": 1, "initial_frequency_count": 1,
                                           "candidates_per_round": 1, "batch": 1})
    walls = dict.fromkeys(Wall.all(), 800.0)
    model = build_reduced_model(operators, (25.0, 50.0), [walls], settings=settings, dense_threads=1)
    ledger = model.ledger
    assert ledger.full_solves == 2 and ledger.rounds[0].solved == 1, ledger
    assert ledger.stop_reason == STOP_CANDIDATES_EXHAUSTED
    assert all(np.isfinite(item.max_residual) and np.isfinite(item.median_residual) for item in ledger.rounds)
    save_reduced(model, tmp_path / "singular.npz")
    assert load_reduced(tmp_path / "singular.npz").ledger.rounds == ledger.rounds


def test_singular_candidate_ranks_ahead_of_larger_residuals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """3c 8 補：奇異的候選點改量最小平方解的殘差（有限數、帳本存得進去），但它是替身在那一點根本解不出來的點，
    要排在殘差比它大的候選前面先補。49 Hz 接近降階共振、殘差遠大於 1；50 Hz 奇異、最小平方解是零、殘差恰為 1。
    每輪只補一點：第一輪要補的是 50 Hz，不是 49 Hz；那一輪帳本記「有奇異候選」，最大殘差照實記 49 Hz 那個，存讀不丟這一格。"""
    solved: list[list[tuple[int, int]]] = []
    original = _Build.solve

    def spy(build: _Build, pending: Sequence[tuple[int, int]]) -> None:
        solved.append(list(pending))
        original(build, pending)

    monkeypatch.setattr(_Build, "solve", spy)
    settings = SETTINGS.model_copy(update={"initial_impedance_count": 1, "initial_frequency_count": 1,
                                           "candidates_per_round": 2, "batch": 1, "max_full_solves": 2})
    model = build_reduced_model(_two_unknown_operators(), (25.0, 49.0, 50.0), [dict.fromkeys(Wall.all(), 800.0)],
                                settings=settings, dense_threads=1)
    assert solved[:2] == [[(0, 0)], [(0, 2)]], solved  # 起點 25 Hz；第一輪補奇異的 50 Hz
    first = model.ledger.rounds[0]
    assert first.candidates == 2 and first.singular, first
    assert first.max_residual > 1.0, first  # 最大殘差是 49 Hz 那點，不是排第一的奇異點
    save_reduced(model, tmp_path / "singular.npz")
    assert load_reduced(tmp_path / "singular.npz").ledger.rounds == model.ledger.rounds


def test_ledger_rounds_without_singular_flag_read_as_not_singular(tmp_path: Path) -> None:
    """3c 8 補的相容：舊的建模帳每輪沒有 ``singular`` 這一格。沒遇到奇異候選的建模照舊不寫這一格（manifest 跟舊版同形），
    讀回來一律當成「沒有奇異」；舊檔因此照讀、不用重建。"""
    settings = SETTINGS.model_copy(update={"initial_impedance_count": 1, "initial_frequency_count": 1,
                                           "candidates_per_round": 1, "batch": 1})
    model = build_reduced_model(_two_unknown_operators(), (25.0, 49.0), [dict.fromkeys(Wall.all(), 800.0)],
                                settings=settings, dense_threads=1)
    assert model.ledger.rounds and not any(item.singular for item in model.ledger.rounds), model.ledger
    path = tmp_path / "plain.npz"
    save_reduced(model, path)
    document = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    assert all("singular" not in item for item in document["ledger"]["rounds"]), document["ledger"]
    assert load_reduced(path).ledger.rounds == model.ledger.rounds


def test_round_with_singular_candidate_does_not_stop_as_residual_met(monkeypatch: pytest.MonkeyPatch) -> None:
    """G戊 Fable L1：候選點的降階系統奇異、但載重剛好相容時，最小平方解的殘差可以落在停止值內；這時記「殘差達標」收尾，
    替身在那個訓練點照樣解不出來（執行時 np.linalg.solve 拋 LinAlgError）。有奇異候選的那一輪不准以殘差達標收尾，
    照其他出口走：還有預算就把奇異那點補進快照。這裡在量殘差那一層手造「50 Hz 奇異、殘差 0」，其餘候選殘差也是 0。"""
    singular_point = (0, 2)

    def compatible(build: _Build, basis: NDArray[np.float64], matrices: reduced.ReducedMatrices,
                   point: tuple[int, int]) -> float:
        if point == singular_point:
            build.singular.add(point)
        return 0.0

    monkeypatch.setattr(_Build, "residual", compatible)
    settings = SETTINGS.model_copy(update={"initial_impedance_count": 1, "initial_frequency_count": 1,
                                           "candidates_per_round": 2, "batch": 1, "max_full_solves": 3})
    ledger = build_reduced_model(_two_unknown_operators(), (25.0, 49.0, 50.0), [dict.fromkeys(Wall.all(), 800.0)],
                                 settings=settings, dense_threads=1).ledger
    first = ledger.rounds[0]
    assert first.singular and first.max_residual <= settings.stop_residual, first
    assert first.solved == 1 and ledger.full_solves == 2, ledger  # 第一輪不准收尾，奇異那點要補
    assert ledger.stop_reason == STOP_RESIDUAL_MET and not ledger.rounds[-1].singular, ledger
