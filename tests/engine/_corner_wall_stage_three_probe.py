"""#2026 第二棒冷行程雙精度探針：斜牆分區當第三階段可調面片，替身、梯度、步進、合併、綁定、散射與寫回走一遍。

兩段，各自收錯誤原文（舊程式缺新介面時那一段記下錯誤，考卷逐題紅）：
- ``fem``：小房真的完整模型與替身（前兩角分區可調、後兩角整面固定、側牆 y0 同代號兩區），存讀、低頻鏈的值與梯度、
  綁定與不綁定的兩步下降、終點寫回與完整模型聲壓。
- ``six``：六類房合成替身矩陣（同 #2024 探針的作法），真的走 ``run.load_problem``：顯卡那條的合併分組、合併對不合併的
  目標與梯度、散射照側牆、綁定進標頭與下降要平均的格、不對稱拒收（六類鏈一次求值約 10 秒，下降放在 fem 那段的低頻鏈）。

合成房與合成替身，不用任何真實房間資料；容差只用既有梯度尺，不另立門檻。
"""
from __future__ import annotations

import json
import sys
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from aosr.config.construction_environment import construction_environment
from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.material_gradient import MOUNT_ON_WALL, SCHEME_MATERIAL, MaterialGradientSettings
from aosr.config.paths import config_path
from aosr.gradient import endpoint, material_gradient as g, run, six_category_chain as chain
from aosr.gradient.boundary import patch_key, scheme_patch_keys, surface_ids
from aosr.gradient.patch_merge import PatchGroups
from aosr.gradient.ties import tied_cells
from aosr.materials.construction_models import MountedOnWall
from aosr.physics.fem_reduced import BuildLedger, ReducedMatrices, ReducedModel
from aosr.physics.fem_reduced_build import build_reduced_model
from aosr.physics.fem_reduced_store import load_reduced, manifest_path, save_reduced
from aosr.reporting.fem_reduced_scheme import export_operators
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring.gradient_objective_jax import gradient_objective_constants
from aosr.scoring.six_category_jax import SixCategoryConstants, build_constants
from tests.engine import _corner_stage_three_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._zone_rom_case import SETTINGS
from tests.engine._material_gradient_cases import DIFFERENCE_STEP, _gradient_settings, _settings
from tests.engine.test_material_gradient_mount import _project
from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL

type Record = dict[str, object]

WOOL = "glass_wool_48k_50mm_gap50"
# 小房可調的片：兩面前斜牆的 a 區（左右成對）與同代號的側牆 y0@a；其餘片固定在方案材料或不貼。
FEM_TUNED = ("y0@a", "front_left@a", "front_right@a")
FEM_FROZEN = ("floor", "ceiling", "x0@a", "x0@b", "xL", "yL", "front_left@b")
FEM_TIE = ("front_left@a", "front_right@a")
RANK = 20


def _short(settings: MaterialGradientSettings) -> MaterialGradientSettings:
    """兩步下降、一步重調、一族：只看步進跑得動與綁定，不看收斂。"""
    return settings.model_copy(update={
        "descent": settings.descent.model_copy(update={"max_steps": 2}),
        "retune": settings.retune.model_copy(update={"steps": 1}),
        "candidates": settings.candidates.model_copy(update={"max_rounds": 1, "max_per_round": 1}),
        "templates": settings.templates.model_copy(update={"max_rounds": 1, "max_per_round": 1}),
        "family": settings.family[:1]})


def _gradient_margin(actual: np.ndarray, expected: np.ndarray) -> float:
    """梯度差÷（GRADIENT_ABS＋GRADIENT_REL·|參考|）的最大值；≤1 就在既有梯度尺內。"""
    return float(np.max(np.abs(actual - expected) / (GRADIENT_ABS + GRADIENT_REL * np.abs(expected))))


# ---- fem：小房真的完整模型 ----

def _fem_designs(item: Scheme, settings: MaterialGradientSettings) -> tuple[g.SurfaceDesign, ...]:
    kept = run.scene_wall_materials(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    presets = tuple(WOOL if name in FEM_TUNED else None for name in surface_ids(scheme_patch_keys(item)))
    return run.designs_for(presets, settings, kept=kept, mount=MOUNT_ON_WALL,
                           fixed_surfaces=dict.fromkeys(FEM_FROZEN, SCHEME_MATERIAL))


def fem(directory: Path) -> Record:
    """建替身（版本 4、帶固定圖層）、讀回核方案；低頻鏈的值與梯度（中央差分對自動微分）；終點寫回與完整模型聲壓。"""
    item = cases.mixed()
    operators = export_operators(item, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    assert item.scene.low_frequency_axis is not None
    axis = tuple(low_frequency_axis_frequencies(item.scene.low_frequency_axis)[0])
    rng = np.random.default_rng(2026)
    training = [{key: tuple(complex(z) for z in 411.6 * (rng.uniform(2, 12) - 1j * rng.uniform(0.5, 2) * 100 / np.asarray(axis)))
                 for key in operators.patch_keys} for _ in range(8)]
    model = build_reduced_model(operators, axis, training, settings=SETTINGS)
    path = directory / "mixed.npz"
    save_reduced(model, path, bind_training_note=False)
    manifest = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    loaded = load_reduced(path, expected_patch_keys=scheme_patch_keys(item))
    run.check_surrogate_matches_scheme(loaded, item, run.scheme_points_hex(item))
    settings = _settings()
    designs = _fem_designs(item, settings)
    air, ranges = construction_environment(density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s)
    constants = gradient_objective_constants(np.asarray(axis), _gradient_settings(), item.receiver_set, len(model.source_names))
    raw = g.chain_objective(loaded, designs, constants, air=air, ranges=ranges, frequencies=axis)
    objective = jax.jit(raw)
    theta = np.asarray(g.baseline_theta(designs), dtype=np.float64)
    (value, _), automatic = jax.jit(jax.value_and_grad(lambda t: objective(t), has_aux=True))(jnp.asarray(theta))
    names = g.design_names(designs)
    central = []
    for index, step in enumerate(DIFFERENCE_STEP * theta):
        upper, lower = theta.copy(), theta.copy()
        upper[index] += step
        lower[index] -= step
        central.append((float(objective(jnp.asarray(upper))[0]) - float(objective(jnp.asarray(lower))[0])) / (2 * step))
    scaled = np.asarray(automatic) * theta
    tied = _descent(raw, designs, _short(settings), (FEM_TIE,))
    free = _descent(raw, designs, _short(settings), ())
    # 終點：匯出的方案把斜牆分區寫回 corner_zones，固定與不貼的區照留；貼原牆的區背後是那一區原本的材料。
    materials = endpoint.materials_from_surfaces(designs, theta, settings)
    scene = endpoint.exported_scene(item.scene, designs, theta, settings)
    exported = Scheme.model_validate({**item.model_dump(mode="json"), "scene": scene.model_dump(mode="json")})
    assert exported.scene.plan is not None and item.scene.plan is not None
    before, after = item.scene.plan.corner_zones or {}, exported.scene.plan.corner_zones or {}
    full = endpoint.full_model_pressures(operators, materials, axis, air=air, ranges=ranges,
                                             max_relative_residual=SETTINGS.full_solve_max_relative_residual)
    return dict(
        format_version=manifest["format_version"], manifest_patches=manifest["patches"], manifest_fixed=manifest["fixed"]["layers"],
        loaded_keys_equal=loaded.patch_keys == model.patch_keys, fixed_layers=list(model.fixed_layers),
        surfaces=list(surface_ids(model.patch_keys)), variables=list(names), value=float(value),
        gradient=[float(x) for x in np.asarray(automatic)],
        gradient_margin=_gradient_margin(scaled, np.asarray(central) * theta),
        corner_zones={corner: [{"id": cell.id, "u_m": list(cell.u_m), "v_m": list(cell.v_m),
                                "same_geometry": cell.model_dump(exclude={"material", "scattering"}) ==
                                original.model_dump(exclude={"material", "scattering"}),
                                "same_material": cell.material == original.material,
                                "mounted_on_original": isinstance(cell.material, MountedOnWall) and cell.material.wall == original.material}
                               for cell, original in zip(after[corner], before[corner], strict=True)] for corner in after},
        corner_materials_kept=exported.scene.plan.corner_materials == item.scene.plan.corner_materials,
        frame_zones_kept=[zone.model_dump(exclude={"material"}) for zone in (exported.scene.surface_zones_by_wall or {})["y0"]]
        == [zone.model_dump(exclude={"material"}) for zone in (item.scene.surface_zones_by_wall or {})["y0"]],
        full_finite=bool(np.isfinite(full).all()), full_shape=list(full.shape), tied_rows=tied, free_rows=free)


# ---- six：六類房合成替身 ----

def six_constants(right_split_m: float = cases.SIX_SPLIT_M) -> SixCategoryConstants:
    chosen = cases.six_scheme(right_split_m)
    _, pairs = checked_scheme_inputs(chosen, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    return build_constants(chosen, pair_inputs={key: value[1] for key, value in pairs.items()})


def six_model(c: SixCategoryConstants, chosen: Scheme, *, seed: int = 2026) -> ReducedModel:
    """跟六類常數同序的合成替身：面片（含斜牆分區）、喇叭、座位、頻率軸照常數；沒有整面斜牆，沒有固定圖層。"""
    rng = np.random.default_rng(seed)

    def positive(count: int) -> np.ndarray:
        basis = rng.normal(size=(count, RANK, RANK))
        return np.asarray(np.einsum("pij,pkj->pik", basis, basis) / RANK)

    matrices = ReducedMatrices(stiffness=np.diag(np.linspace(30.0, 60.0, RANK)), mass=np.eye(RANK),
        boundary=positive(len(c.patch_ids)), sources=rng.normal(size=(len(c.source_ids), RANK)).astype(np.complex128),
        receivers=rng.normal(size=(len(chosen.receiver_set.points), RANK)))
    frequencies = tuple(float(f) for f in c.fem_frequencies_hz)
    return ReducedModel(matrices=matrices, source_names=tuple(str(x) for x in c.source_ids),
        receiver_names=tuple(point.receiver_id for point in chosen.receiver_set.points), frequencies_hz=frequencies,
        density_kg_m3=float(chosen.scene.density_kg_m3), sound_speed_m_s=float(chosen.scene.sound_speed_m_s),
        mesh_hash="synthetic", physics_identity="synthetic", input_hash="synthetic",
        ledger=BuildLedger(0, 0, RANK, (), "synthetic", {}, load_reduced_model_settings(config_path("fem_reduced.toml"))),
        patch_keys=tuple(patch_key(str(name)) for name in c.patch_ids))


def six_project(c: SixCategoryConstants, device: str, ties: tuple[tuple[str, str], ...]) -> run.GradientProject:
    names = tuple(str(x) for x in c.patch_ids)
    return _project().model_copy(update={
        "device": device, "presets": tuple(WOOL if name in cases.SIX_TUNED else None for name in names),
        "capabilities_path": str(config_path("capabilities.toml")), "ties": ties,
        "fixed_surfaces": dict.fromkeys(cases.SIX_FROZEN, SCHEME_MATERIAL)})


type Calls = list[tuple[tuple[object, ...], dict[str, object]]]


def _forward(function: object, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
    """旁聽用：把收到的參數原樣交給真的那一支。"""
    return cast(Callable[..., object], function)(*args, **kwargs)


def six_loaded(device: str, ties: tuple[tuple[str, str], ...], *,
               right_split_m: float = cases.SIX_SPLIT_M) -> tuple[run.GradientProblem, Calls, ReducedModel]:
    """真的走 ``run.load_problem``（只替掉讀檔與准用閘門那一段 ``check_inputs``）；記下工廠收到的參數。"""
    chosen, c = cases.six_scheme(right_split_m), six_constants(right_split_m)
    room = six_model(c, chosen)
    calls: Calls = []
    real = chain.six_category_chain_objective

    def factory(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        return _forward(real, args, kwargs)

    with (patch.object(run, "check_inputs", return_value=(chosen, room, _short(_settings()))),
          patch.object(run, "six_category_chain_objective", factory)):
        problem = run.load_problem(six_project(c, device, ties))
    return problem, calls, room


def _evaluate(objective: g.ChainObjective, theta: jax.Array) -> tuple[float, np.ndarray]:
    (value, _aux), gradient = g.compiled_evaluator(objective)(theta)
    return float(value), np.asarray(gradient, dtype=np.float64)


def _descent(objective: g.ChainObjective, designs: tuple[g.SurfaceDesign, ...], settings: MaterialGradientSettings,
             ties: tuple[tuple[str, ...], ...]) -> list[list[str]]:
    """照 ``run._pre_loop`` 的連續下降那一段（同一個起點、界、深度上限與 ``tied_cells``）跑兩步，回每一步成對兩片的 θ（hex）。
    綁定與不綁定用同一個目標函式物件，共用一份編譯（目標本身不看綁定，綁定只在下降裡平均成對格的梯度）。"""
    descent = g.projected_descent(objective, g.baseline_theta(designs), g.design_bounds(designs), settings.descent,
                                  limits=g.depth_limits(designs), tied_cells=tied_cells(designs, ties))
    names = list(g.design_names(designs))
    cells = [index for index, name in enumerate(names) if name.split(".")[0] in FEM_TIE]
    return [[float(step.theta[index]).hex() for index in cells] for step in descent.steps]


def _tied_names(problem: run.GradientProblem) -> list[list[str]]:
    """載入那一份標頭記的綁定，換成下降要平均的 θ 格（照 ``run._pre_loop`` 的 ``tied_cells(designs, header.ties)``）。"""
    names = list(g.design_names(problem.designs))
    return [[names[first], names[second]] for first, second in tied_cells(problem.designs, problem.header.ties)]


def six(directory: Path) -> Record:
    """顯卡那條載入：合併分組、工廠收到的斜牆側牆、散射；合併（雙精度）對處理器那條（不合併）的值與梯度；
    處理器那條綁定與不綁定載入後標頭記的綁定與下降要平均的格、不對稱拒收。"""
    from aosr.gradient.boundary import scheme_corner_walls
    from aosr.gradient.six_category_gpu import SixCategorySinglePrecisionObjective

    del directory
    chosen = cases.six_scheme()
    problem, calls, room = six_loaded("gpu", (cases.SIX_TIE,))
    single = problem.objective
    assert isinstance(single, SixCategorySinglePrecisionObjective)
    args, kwargs = calls[0]
    groups = kwargs["patch_groups"]
    assert isinstance(groups, PatchGroups)
    theta = jnp.asarray(g.baseline_theta(problem.designs), dtype=jnp.float64)
    merged = {**kwargs, "single_precision": False, "device_constants": None, "score_arrays": None}
    merged_value, merged_gradient = _evaluate(cast(g.ChainObjective, _forward(chain.six_category_chain_objective, args, merged)), theta)
    cpu, cpu_calls, _ = six_loaded("cpu", (cases.SIX_TIE,))
    unmerged_value, unmerged_gradient = _evaluate(cpu.objective, theta)
    names = [design.surface_id for design in problem.designs]
    c = args[2]
    assert isinstance(c, SixCategoryConstants)
    scattering = np.asarray(dict(zip(single.dynamic_names, single.score_arrays, strict=True))["scattering_by_patch"])
    walls = chosen.scene.scattering_by_wall or {}
    corner_walls = scheme_corner_walls(chosen)
    expected = np.asarray(chain.design_scattering(problem.designs, c, scattering_by_wall=walls,
                                                  corner_walls=corner_walls).scattering_by_patch)
    free_problem = six_loaded("cpu", ())[0]
    try:
        six_loaded("cpu", (cases.SIX_TIE,), right_split_m=0.5)
        uneven = ""
    except ValueError as error:
        uneven = str(error)
    uneven_free = six_loaded("cpu", (), right_split_m=0.5)[0].designs is not None
    return dict(
        surfaces=names, groups=[[names[index] for index in group] for group in groups.patches],
        corner_walls=cast(dict[str, str], kwargs["corner_walls"]), expected_corner_walls=corner_walls,
        cpu_corner_walls=cast(dict[str, str], cpu_calls[0][1]["corner_walls"]), cpu_groups=cpu_calls[0][1]["patch_groups"] is None,
        unmerged_value=unmerged_value, merged_value=merged_value,
        merged_value_relative=abs(merged_value - unmerged_value) / abs(unmerged_value),
        merged_gradient_margin=_gradient_margin(merged_gradient, unmerged_gradient),
        unmerged_gradient=unmerged_gradient.tolist(), variables=list(g.design_names(problem.designs)),
        scattering=scattering.tolist(), expected_scattering=expected.tolist(),
        side_scattering={corner: walls[wall] for corner, wall in corner_walls.items()},
        tied_header=[list(pair) for pair in cpu.header.ties], free_header=[list(pair) for pair in free_problem.header.ties],
        tied_cells=_tied_names(cpu), free_cells=_tied_names(free_problem),
        uneven=uneven, uneven_free=uneven_free, fixed_layers=len(room.fixed_layers))


SECTIONS: dict[str, Callable[[Path], Record]] = {"fem": fem, "six": six}


def main(output: Path) -> None:
    result: dict[str, Record] = {}
    for name, section in SECTIONS.items():
        folder = output.parent / name
        folder.mkdir(parents=True, exist_ok=True)
        try:
            result[name] = section(folder)
        # 舊程式缺新介面時這一段記下錯誤原文，考卷逐題紅（不讓一段的錯蓋掉另一段）。
        except Exception as error:
            result[name] = {"error": f"{type(error).__name__}: {error}\n{traceback.format_exc()}"}
    output.write_text(json.dumps(result, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
