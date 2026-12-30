"""梯度搜尋終點雙精度子行程（#561 辛二）：只叫公開入口、存原始數值，比對與判決在父行程。

完整模型算子在這裡用小房間 fixture 同一組參數重建（網格種子固定、網格雜湊要等於替身的），座位列照
``test_material_gradient._chain_model`` 同一組七個線性組合換掉——父行程交進來的替身就是那一份衍生替身。
唯一的例外是 :func:`_surrogate_order`（#990 終點記憶體）：暫時換掉終點模組裡的鏈與完整解入口，只記順序與編譯，
其餘各段在它之前、用真的入口算完。
"""
from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NoReturn, cast
from unittest.mock import patch

from pydantic import TypeAdapter
from scipy.sparse import csr_matrix

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.construction_presets import ConstructionPreset, load_construction_presets
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ, LowFrequencyAxis
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.physics_constants import PhysicsConstants, load_physics_constants
from aosr.config.porous_model_ranges import PorousModelRanges, load_porous_model_ranges
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.shoebox import Wall
from aosr.gradient.boundary import BoundaryKey
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_models import Assembly, SurfaceMaterial
from aosr.materials.construction_diff import build_template, surface_impedance_from_parameters
from aosr.physics import fem_full_gpu
from aosr.physics.fem_reduced import FullOperators, ReducedModel, export_room_operators
from aosr.physics.fem_reduced_jax import reduced_constants, reduced_pressures, wall_impedances_from_templates
from aosr.physics.fem_reduced_check import validate_reduced
from aosr.physics.fem_reduced_store import load_reduced
from aosr.scoring.receiver_set import ReceiverSet
from aosr.scoring.gradient_objective_settings import GradientObjectiveSettings
from aosr.scoring.gradient_objective_jax import (
    GradientObjectiveArrays, GradientObjectiveConstants, gradient_objective_constants, gradient_objective_from_pressures,
)
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from aosr.scoring.stage_one_objective_jax import objective_from_pressures
from aosr.gradient import endpoint
from aosr.gradient import material_gradient as gradient_search
from tests.engine._full_gpu_fake import SingleFactor
from tests.engine._small_room_cases import DENSITY, ROOM, SEATS, SOUND_SPEED, SOURCES
from tests.engine.test_material_gradient_endpoint import chain_operators, floor_case_pressures


Record = dict[str, object]


def _hex(values: object) -> list[str]:
    return [float(value).hex() for value in np.asarray(values).ravel()]


def _complex(values: object) -> Record:
    array = np.asarray(values)
    return {"real": _hex(array.real), "imag": _hex(array.imag), "shape": list(array.shape)}


def _theta(values: object) -> np.ndarray:
    return np.asarray([float.fromhex(value) for value in cast(list[str], values)], dtype=np.float64)


def _zero_cavity(case: Record, model: ReducedModel, constants: GradientObjectiveConstants,
                 settings: MaterialGradientSettings, presets: tuple[ConstructionPreset, ...],
                 air: PhysicsConstants, ranges: PorousModelRanges) -> Record:
    """空腔 0：替身樣板（厚度 0 的空氣層）對「拿掉空氣層」的構造；阻抗層級與整條鏈層級各一份。"""
    axis = np.asarray(model.frequencies_hz, dtype=np.float64)
    with_gap = gradient_search.wall_designs_from_presets(cast(list[str | None], case["with_gap"]), settings, presets)
    without_gap = gradient_search.wall_designs_from_presets(cast(list[str | None], case["without_gap"]), settings,
                                                            presets)
    theta_gap, theta_plain = _theta(case["theta_with_gap"]), _theta(case["theta_without_gap"])
    design = with_gap[0]
    assert design.material is not None and design.thickness_variable and design.cavity_variable
    template = build_template(design.material, jnp.asarray(axis), air=air, ranges=ranges, variables=design.variables)
    parameters = {design.thickness_variable: jnp.asarray(theta_gap[0]), design.cavity_variable: jnp.asarray(0.0)}
    chain_impedance = surface_impedance_from_parameters(template, parameters, jnp.asarray(axis), air=air)
    materials = endpoint.materials_from_surfaces(with_gap, theta_gap, settings)
    exported = materials[Wall.all()[0]]
    assert isinstance(exported, Assembly)
    exported_impedance, _ = surface_impedance(exported, jnp.asarray(axis), air=air, ranges=ranges)
    gap_value, _ = gradient_search.chain_objective(model, with_gap, constants, air=air, ranges=ranges,
                                                   frequencies=axis)(jnp.asarray(theta_gap))
    plain_value, _ = gradient_search.chain_objective(model, without_gap, constants, air=air, ranges=ranges,
                                                     frequencies=axis)(jnp.asarray(theta_plain))
    return {"chain_impedance": _complex(chain_impedance), "exported_impedance": _complex(exported_impedance),
            "exported_layers": [layer.kind for layer in exported.layers],
            "chain_value_with_gap": float(gap_value).hex(), "chain_value_without_gap": float(plain_value).hex()}


def _kept(case: Record, model: ReducedModel, constants: GradientObjectiveConstants,
          settings: MaterialGradientSettings, presets: tuple[ConstructionPreset, ...],
          air: PhysicsConstants, ranges: PorousModelRanges) -> Record:
    """不貼（保留原牆）：鏈的值、同兩面剛性的鏈值、控制組（樣板阻抗換進原牆那幾列、遮罩放開，直接交求值與目標）；
    終點 ``material_impedances`` 與鏈建目標時那幾列各一份。"""
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    kept = {name: adapter.validate_python(material) for name, material in cast(Record, case["materials"]).items()}
    preset_ids = cast(list[str | None], case["presets"])
    kept_designs = gradient_search.wall_designs_from_presets(preset_ids, settings, presets, kept=kept)
    rigid_designs = gradient_search.wall_designs_from_presets(preset_ids, settings, presets)
    theta = jnp.asarray(_theta(case["theta"]))
    axis = np.asarray(model.frequencies_hz, dtype=np.float64)

    def chain(designs: tuple[gradient_search.SurfaceDesign, ...]) -> str:
        _, aux = gradient_search.chain_objective(model, designs, constants, air=air, ranges=ranges,
                                                 frequencies=axis)(theta)
        return float(aux.screening_total).hex()

    reduced = reduced_constants(model)
    double_axis = jnp.asarray(axis)
    templates = tuple(None if design.material is None else build_template(
        design.material, double_axis, air=air, ranges=ranges, variables=design.variables) for design in rigid_designs)
    impedances = wall_impedances_from_templates(
        templates, gradient_search.surface_parameters(rigid_designs, theta),
        jnp.asarray(reduced.frequencies_hz, dtype=theta.dtype), air=air)
    walls, mask = impedances.values, impedances.rigid_mask
    for index, wall in enumerate(Wall.all()):
        material = kept.get(wall.wall_name())
        if material is not None:
            row, _ = surface_impedance(material, double_axis, air=air, ranges=ranges)
            walls, mask = walls.at[index].set(row), mask.at[index].set(False)
    control = objective_from_pressures(constants.stage_one(), reduced_pressures(reduced, walls, rigid_mask=mask)).screening_total
    materials = endpoint.materials_from_surfaces(kept_designs, _theta(case["theta"]), settings)
    endpoint_rows = endpoint.material_impedances(materials, tuple(model.frequencies_hz), air=air, ranges=ranges)
    chain_rows = gradient_search.kept_impedance_rows(kept_designs, axis, air=air, ranges=ranges)
    by_wall = {wall.wall_name(): (wall, index) for index, wall in enumerate(Wall.all())}
    return {"chain_value": chain(kept_designs), "rigid_value": chain(rigid_designs),
            "control_value": float(control).hex(),
            "endpoint_rows": {name: _complex(cast(Mapping[Wall, object], endpoint_rows)[by_wall[name][0]]) for name in kept},
            "chain_rows": {name: _complex(chain_rows[by_wall[name][1]]) for name in kept}}


class _FullSolveReached(Exception):
    """替身求值檢查走到完整解就停（不真解）。"""


def _surrogate_order(operators: FullOperators, model: ReducedModel, designs: tuple[gradient_search.SurfaceDesign, ...],
                     theta: np.ndarray, score: GradientObjectiveSettings, receivers: ReceiverSet, axis_id: LowFrequencyAxis,
                     settings: MaterialGradientSettings, presets: tuple[ConstructionPreset, ...],
                     air: PhysicsConstants, ranges: PorousModelRanges) -> Record:
    """終點替身那一次求值（#990 終點記憶體）：終點模組的鏈包一層，記下目標函式收到的 θ 是不是追蹤值（``jax.jit`` 編譯時
    是追蹤值）；完整解入口換成記下「那時替身求值做了幾次」就停。只換終點模組裡的兩個名字，結束就換回。"""
    traced: list[bool] = []
    at_full_solve: list[int] = []

    def recording_chain(chain_model: ReducedModel, chain_designs: Sequence[gradient_search.SurfaceDesign],
                        constants: GradientObjectiveConstants, *, air: PhysicsConstants, ranges: PorousModelRanges,
                        frequencies: Sequence[float], frequency_batch: int | None = None) -> gradient_search.ChainObjective:
        real = gradient_search.chain_objective(chain_model, chain_designs, constants, air=air, ranges=ranges,
                                               frequencies=frequencies, frequency_batch=frequency_batch)

        def objective(value: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
            traced.append(isinstance(value, jax.core.Tracer))
            return real(value)
        return objective

    def stopped_full_solve(*args: object, **kwargs: object) -> NoReturn:
        at_full_solve.append(len(traced))
        raise _FullSolveReached

    stopped = False
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(endpoint, "chain_objective", recording_chain)
        patch.setattr(endpoint, "validate_reduced", stopped_full_solve)
        try:
            endpoint.endpoint_check(operators, designs, theta, model=model, objective_settings=score,
                                    receiver_set=receivers, low_frequency_axis=axis_id, presets=presets,
                                    settings=settings, air=air, ranges=ranges)
        except _FullSolveReached:
            stopped = True
    return {"stopped_at_full_solve": stopped, "surrogate_calls_at_full_solve": at_full_solve, "traced": traced}


def _gpu_sections(operators: FullOperators, designs: tuple[gradient_search.SurfaceDesign, ...], theta: np.ndarray,
                  materials: Mapping[BoundaryKey, SurfaceMaterial | None], *, model: ReducedModel,
                  score: GradientObjectiveSettings, receivers: ReceiverSet, axis_id: LowFrequencyAxis,
                  presets: tuple[ConstructionPreset, ...], settings: MaterialGradientSettings, air: PhysicsConstants,
                  ranges: PorousModelRanges) -> Record:
    """終點與原牆兩段各走一次 GPU 完整解（注入的 scipy complex64 分解器真算，不代答）；記兩段的分解器與逐解修正次數。"""
    factors: list[SingleFactor] = []
    steps: list[int] = []

    def factor(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        made = SingleFactor(a, b)
        factors.append(made)
        return made

    with patch.object(fem_full_gpu, "nvmath_factor", factor):
        checked = endpoint.endpoint_check(
            operators, designs, theta, model=model, objective_settings=score, receiver_set=receivers,
            low_frequency_axis=axis_id, presets=presets, settings=settings, air=air, ranges=ranges, device="gpu",
            refinement_steps=steps)
        baseline = endpoint.full_model_pressures(
            operators, materials, tuple(model.frequencies_hz), air=air, ranges=ranges,
            max_relative_residual=model.ledger.settings.full_solve_max_relative_residual, device="gpu",
            refinement_steps=steps)
    return {"full_solves": checked.report.full_solves, "baseline_solves": int(baseline.shape[0]), "steps": steps,
            "factors": [{"freed": made.freed, "factorizations": made.factorizations, "calls": made.calls}
                        for made in factors]}


def main(directory: Path) -> None:
    problem = cast(Record, json.loads((directory / "problem.json").read_text(encoding="utf-8")))
    model = load_reduced(directory / "model.npz")
    operators = chain_operators(export_room_operators(
        ROOM, SOURCES, SEATS, density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED,
        physics_identity=model.physics_identity, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ))
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    presets = load_construction_presets(config_path("construction_presets.toml"))
    air = load_physics_constants(config_path("physics_constants.toml"))
    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    receivers = ReceiverSet.model_validate(problem["receivers"])
    score = gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), str(problem["purpose"]))
    axis = tuple(model.frequencies_hz)
    constants = gradient_objective_constants(axis, score, receivers, len(model.source_names))
    case = cast(Record, problem["endpoint"])
    designs = gradient_search.wall_designs_from_presets(cast(list[str | None], case["presets"]), settings, presets)
    theta = _theta(case["theta"])
    result = endpoint.endpoint_check(
        operators, designs, theta, model=model, objective_settings=score, receiver_set=receivers,
        low_frequency_axis=LowFrequencyAxis(str(problem["axis"])), presets=presets, settings=settings, air=air,
        ranges=ranges)
    materials = endpoint.materials_from_surfaces(designs, theta, settings)
    direct = endpoint.full_model_pressures(
        operators, materials, axis, air=air, ranges=ranges,
        max_relative_residual=model.ledger.settings.full_solve_max_relative_residual)
    reference = validate_reduced(model, operators, [endpoint.material_impedances(materials, axis, air=air,
                                                                                  ranges=ranges)])
    objective = gradient_search.chain_objective(model, designs, constants, air=air, ranges=ranges, frequencies=axis)
    # 跟終點同一條編譯路徑（#990：終點的替身求值先 jax.jit 再算），報告的替身值才逐位等於這一份。
    at_export = jax.jit(objective)(jnp.asarray(_theta(case["expected_export"])))[1]
    direct_objective = gradient_objective_from_pressures(constants, jnp.asarray(direct))
    output: Record = {
        "chain_at_search": float(objective(jnp.asarray(theta))[1].screening_total).hex(),
        "chain_at_expected_export": float(at_export.screening_total).hex(),
        "chain_objective_at_expected_export": [float(at_export.objective_total).hex(),
                                               float(at_export.big_peak_proxy_db).hex(),
                                               float(at_export.interior_max_residual_db).hex()],
        "direct_objective": [float(direct_objective.objective_total).hex(),
                             float(direct_objective.big_peak_proxy_db).hex(),
                             float(direct_objective.interior_max_residual_db).hex()],
        "mesh_hash_equal": operators.mesh_hash == model.mesh_hash,
        "report": json.loads(result.report.to_json()),
        "full": _complex(result.full_pressure), "reduced": _complex(result.reduced_pressure),
        "direct": _complex(direct), "reference": _complex(reference.full_pressure[0]),
        "direct_total": float(objective_from_pressures(constants.stage_one(), jnp.asarray(direct)).screening_total).hex(),
        "floor_case": [float(objective_from_pressures(constants.stage_one(), jnp.asarray(values)).screening_total).hex()
                       for values in floor_case_pressures(axis, receivers)],
        "zero_cavity": _zero_cavity(cast(Record, problem["zero_cavity"]), model, constants, settings, presets,
                                    air, ranges),
        "kept": _kept(cast(Record, problem["kept"]), model, constants, settings, presets, air, ranges),
        "surrogate_order": _surrogate_order(operators, model, designs, theta, score, receivers,
                                            LowFrequencyAxis(str(problem["axis"])), settings, presets, air, ranges),
        # 放最後：前面各格都在注入分解器之前算完。
        "gpu": _gpu_sections(operators, designs, theta, materials, model=model, score=score, receivers=receivers,
                             axis_id=LowFrequencyAxis(str(problem["axis"])), presets=presets, settings=settings,
                             air=air, ranges=ranges),
    }
    (directory / "output.json").write_text(json.dumps(output), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
