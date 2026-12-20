"""#2024 顯卡省記憶體的冷行程雙精度實量：同材質固定面片與斜牆載入期合併、晚期衰減逐頻最大根、舊替身檔相容。

合成小房（六類考卷那間 4.5×3.5×2.6 加後兩角斜切）與合成替身矩陣，不建完整模型、不用任何真實房間資料；
只考接線與捨入一致性，不宣稱替身精度。每一段各自收錯誤原文：舊程式缺新介面時那一段記下錯誤，考卷逐題紅。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import traceback
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from aosr.config.capabilities import load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.material_gradient import SCHEME_MATERIAL
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Room, Wall
from aosr.gradient import material_gradient as g, run, six_category_chain as chain
from aosr.gradient import frequency_batch
from aosr.gradient.boundary import patch_key
from aosr.gradient.six_category_gpu import SixCategorySinglePrecisionObjective
from aosr.materials.construction_models import ConstantImpedance
from aosr.physics import fem_reduced as reduced, late_decay_jax, late_energy_jax, late_family_jax
from aosr.physics.fem_reduced import BuildLedger, ReducedMatrices, ReducedModel
from aosr.physics.fem_reduced_jax import reduced_pressures
from aosr.physics.fem_reduced_store import load_reduced, manifest_path, save_reduced
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring.six_category_jax import SixCategoryConstants, build_constants
from tests.engine import _six_category_jax_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._zone_rom_case import write_v1
from tests.engine.test_material_gradient import _settings
from tests.engine.test_material_gradient_mount import _project

if TYPE_CHECKING:
    from aosr.gradient.patch_merge import PatchGroups

type Record = dict[str, object]

SAME = 411.6 * 130.0
"""同一種固定原牆（Pa·s/m）；考卷自編。"""
OTHER = 411.6 * 150.0
"""另一種固定材料。"""
CORNERS = (411.6 * 140.0, 411.6 * 140.0)
"""兩面斜牆同材質。"""
SPLIT_CORNERS = (411.6 * 140.0, 411.6 * 160.0)
"""兩面斜牆不同材質。"""
FROZEN = ("floor", "ceiling", "x0@a", "xL", "yL")
"""開跑固定的面片：x0@a、floor、xL、yL 同材質；ceiling 另一種；y0 同材質但不固定（換樣板會換它）；x0@b 可調。"""
PRESET = "glass_wool_48k_50mm_gap50"
RANK = 20
CUT = {"along_end_m": 0.8, "along_side_m": 0.8}
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}


def _constant(value: float) -> dict[str, object]:
    return {"kind": "constant_impedance", "impedance_pa_s_m": value}


@cache
def scheme(corners: tuple[float, float]) -> Scheme:
    """六類考卷的分區房，原牆換成兩種固定阻抗，後兩角斜切、斜牆給 ``corners`` 兩個固定阻抗。"""
    document = cases.scheme_case("zoned").model_dump(mode="json")
    zones = document["scene"]["surface_zones_by_wall"]
    for wall in ("floor", "xL", "y0", "yL"):
        zones[wall][0]["material"] = _constant(SAME)
    zones["ceiling"][0]["material"] = _constant(OTHER)
    for cell in zones["x0"]:
        if cell["id"] == "a":
            cell["material"] = _constant(SAME)
    document["scene"]["plan"] = RoomPlan.model_validate({
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": CUT, "back_right": CUT,
        "corner_materials": {"back_left": {"material": _constant(corners[0])},
                             "back_right": {"material": _constant(corners[1])}}}).model_dump(mode="json")
    return Scheme.model_validate(document)


@cache
def constants(corners: tuple[float, float]) -> SixCategoryConstants:
    """平面房的六類常數；輸入核對走帶平面的 ``checked_scheme_inputs``（同 #1403 平面考卷）。"""
    chosen = scheme(corners)
    _, pairs = checked_scheme_inputs(chosen, capabilities=load_capabilities(config_path("capabilities.toml")), directivity=DIRECTIVITY)
    return build_constants(chosen, pair_inputs={key: value[1] for key, value in pairs.items()})


def model(corners: tuple[float, float], *, seed: int = 2024) -> ReducedModel:
    """跟六類常數同序的合成替身：面片、喇叭、座位、頻率軸照常數，兩面斜牆的阻抗照方案斜牆材質。"""
    c, chosen = constants(corners), scheme(corners)
    rng = np.random.default_rng(seed)

    def positive(count: int) -> np.ndarray:
        basis = rng.normal(size=(count, RANK, RANK))
        return np.asarray(np.einsum("pij,pkj->pik", basis, basis) / RANK)

    matrices = ReducedMatrices(stiffness=np.diag(np.linspace(30.0, 60.0, RANK)), mass=np.eye(RANK),
        boundary=positive(len(c.patch_ids)), sources=rng.normal(size=(len(c.source_ids), RANK)).astype(np.complex128),
        receivers=rng.normal(size=(len(chosen.receiver_set.points), RANK)), fixed_boundary=positive(2))
    frequencies = tuple(float(f) for f in c.fem_frequencies_hz)
    return ReducedModel(matrices=matrices, source_names=tuple(str(x) for x in c.source_ids),
        receiver_names=tuple(point.receiver_id for point in chosen.receiver_set.points), frequencies_hz=frequencies,
        density_kg_m3=float(chosen.scene.density_kg_m3), sound_speed_m_s=float(chosen.scene.sound_speed_m_s),
        mesh_hash="synthetic", physics_identity="synthetic", input_hash="synthetic",
        ledger=BuildLedger(0, 0, RANK, (), "synthetic", {}, load_reduced_model_settings(config_path("fem_reduced.toml"))),
        patch_keys=tuple(patch_key(str(name)) for name in c.patch_ids), fixed_layers=("back_left", "back_right"),
        fixed_impedances=tuple(tuple(complex(value) for _ in frequencies) for value in corners))


def project(corners: tuple[float, float], device: str) -> run.GradientProject:
    names = tuple(str(x) for x in constants(corners).patch_ids)
    return _project().model_copy(update={
        "device": device, "presets": tuple(PRESET if name == "x0@b" else None for name in names),
        "capabilities_path": str(config_path("capabilities.toml")),
        "fixed_surfaces": {name: SCHEME_MATERIAL for name in FROZEN}})


type Calls = list[tuple[tuple[object, ...], dict[str, object]]]


def _forward(function: object, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
    """旁聽用：把收到的參數原樣交給真的那一支（產品函式的參數型別在這裡不重寫一次）。"""
    return cast(Callable[..., object], function)(*args, **kwargs)


def loaded(room: ReducedModel, corners: tuple[float, float], device: str) -> tuple[run.GradientProblem, Calls, Calls]:
    """真的走 ``run.load_problem``（只替掉讀檔與准用閘門那一段 ``check_inputs``）；記下工廠與自動分批收到的參數。"""
    factory_calls: Calls = []
    batch_calls: Calls = []
    real_factory, real_batch = chain.six_category_chain_objective, frequency_batch.frequency_batch_for

    def factory(*args: object, **kwargs: object) -> object:
        factory_calls.append((args, kwargs))
        return _forward(real_factory, args, kwargs)

    def batch(*args: object, **kwargs: object) -> int | None:
        batch_calls.append((args, kwargs))
        return cast("int | None", _forward(real_batch, args, kwargs))

    with (patch.object(run, "check_inputs", return_value=(scheme(corners), room, _settings())),
          patch.object(run, "six_category_chain_objective", factory), patch.object(run, "frequency_batch_for", batch)):
        problem = run.load_problem(project(corners, device))
    return problem, factory_calls, batch_calls


def _groups(kwargs: Mapping[str, object]) -> PatchGroups:
    """工廠收到的合併分組；顯卡那條一定要有。"""
    groups = kwargs["patch_groups"]
    assert groups is not None, "顯卡那條沒有交合併分組"
    return cast("PatchGroups", groups)


def _relative(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = np.abs(expected)
    if np.any((scale == 0.0) & (actual != expected)):
        return float("inf")
    return float(np.max(np.where(scale == 0.0, 0.0, np.abs(actual - expected) / np.where(scale == 0.0, 1.0, scale))))


def _gradient_margin(actual: np.ndarray, expected: np.ndarray) -> float:
    """梯度差÷（GRADIENT_ABS＋GRADIENT_REL·|參考|）的最大值；≤1 就在既有梯度尺內。"""
    from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL
    return float(np.max(np.abs(actual - expected) / (GRADIENT_ABS + GRADIENT_REL * np.abs(expected))))


def _names(designs: tuple[g.SurfaceDesign, ...], groups: tuple[tuple[int, ...], ...]) -> list[list[str]]:
    return [[designs[index].surface_id for index in group] for group in groups]


def _evaluate(objective: g.ChainObjective, theta: jax.Array) -> tuple[float, np.ndarray, bool]:
    (value, _aux), gradient = g.compiled_evaluator(objective)(theta)
    array = np.asarray(gradient, dtype=np.float64)
    return float(value), array, bool(np.isfinite(float(value)) and np.all(np.isfinite(array)))


def gpu_load() -> Record:
    """顯卡路徑：分組、裝置常數份數、自動分批收到的份數、合併單精度對沒合併雙精度、合併雙精度對沒合併雙精度與 numpy。"""
    from aosr.gradient.patch_merge import merged_constants

    room = model(CORNERS)
    problem, calls, batches = loaded(room, CORNERS, "gpu")
    single = problem.objective
    assert isinstance(single, SixCategorySinglePrecisionObjective)
    args, kwargs = calls[0]
    groups = _groups(kwargs)
    theta = jnp.asarray(g.baseline_theta(problem.designs), dtype=jnp.float64)
    single_value, single_gradient, single_finite = _evaluate(single, theta)
    base = {**kwargs, "single_precision": False, "device_constants": None, "score_arrays": None}
    unmerged = real_factory_call(args, {**base, "patch_groups": None})
    merged = real_factory_call(args, {**base, "patch_groups": groups})
    double_value, double_gradient, double_finite = _evaluate(unmerged, theta)
    merged_value, merged_gradient, merged_finite = _evaluate(merged, theta)
    separate = real_factory_call(args, {**kwargs, "device_constants": None, "score_arrays": None, "patch_groups": None})
    separate_value, _, _ = _evaluate(separate, theta)
    six = args[3]
    assert isinstance(six, SixCategoryConstants)
    air, ranges = construction_environment(density_kg_m3=room.density_kg_m3, sound_speed_m_s=room.sound_speed_m_s)
    fem = np.asarray(chain._impedance_function(problem.designs, six, air=air, ranges=ranges)(theta, six)[0])
    representatives = np.asarray(groups.representatives())
    jax_merged = np.asarray(reduced_pressures(merged_constants(room, groups), jnp.asarray(fem[representatives]),
                                              rigid_mask=jnp.zeros(len(representatives), dtype=bool)))
    reference = []
    for index, frequency in enumerate(room.frequencies_hz):
        k2, coefficients = reduced.system_coefficients(frequency, {key: complex(fem[p, index]) for p, key in enumerate(room.patch_keys)},
            density_kg_m3=room.density_kg_m3, sound_speed_m_s=room.sound_speed_m_s, patch_keys=room.patch_keys)
        m = room.matrices
        reference.append(reduced.reduced_pressure(m.stiffness, m.mass, m.boundary, m.sources, m.receivers, k2, coefficients,
                                                  m.fixed_boundary, room.fixed_coefficients(index)))
    rows_equal = all(fem[group[0]].tobytes() == fem[index].tobytes() for group in groups.patches for index in group)
    return dict(groups=_names(problem.designs, groups.patches), fixed_groups=[list(group) for group in groups.fixed_layers],
        patches=len(problem.designs), fixed_layers=len(room.fixed_layers),
        device_boundary=int(single.constants.boundary.shape[0]), device_fixed=int(single.constants.fixed_boundary.shape[0]),
        device_dtype=str(single.constants.boundary.dtype),
        batch_patches=batches[0][1].get("patches"), matrix_count=groups.matrix_count(),
        single_value=single_value, double_value=double_value, merged_double_value=merged_value, separate_single_value=separate_value,
        single_finite=single_finite, double_finite=double_finite, merged_finite=merged_finite,
        single_gradient=single_gradient.tolist(), double_gradient=double_gradient.tolist(), merged_gradient=merged_gradient.tolist(),
        merged_value_relative=abs(merged_value - double_value) / abs(double_value),
        merged_gradient_margin=_gradient_margin(merged_gradient, double_gradient),
        pressure_relative=_relative(jax_merged, np.asarray(reference)), group_rows_bitwise=rows_equal,
        candidates=candidates(problem, single), rejections=rejections(problem, room, args, kwargs))


def real_factory_call(args: tuple[object, ...], kwargs: Mapping[str, object]) -> g.ChainObjective:
    return cast(g.ChainObjective, _forward(chain.six_category_chain_objective, args, kwargs))


def candidates(problem: run.GradientProblem, initial: g.ChainObjective) -> Record:
    """換樣板候選：沒固定的同材質片 y0 換成可調構造，照舊共用合併後的裝置常數；固定片材料被改了就拒收。"""
    names = [design.surface_id for design in problem.designs]
    presets = tuple(PRESET if name in ("x0@b", "y0") else None for name in names)
    swapped = run.designs_for(presets, problem.settings, kept=problem.kept,
                              fixed_surfaces=dict.fromkeys(FROZEN, SCHEME_MATERIAL), table=run.presets_table())
    candidate = problem.templates.objective_for(swapped)
    assert isinstance(candidate, SixCategorySinglePrecisionObjective) and isinstance(initial, SixCategorySinglePrecisionObjective)
    value, _, finite = _evaluate(candidate, jnp.asarray(g.baseline_theta(swapped), dtype=jnp.float64))
    floor = names.index("floor")
    changed = tuple(dataclasses.replace(design, kept_material=ConstantImpedance(impedance_pa_s_m=OTHER)) if index == floor else design
                    for index, design in enumerate(problem.designs))
    try:
        problem.templates.objective_for(changed)
    except ValueError as error:
        refused = str(error)
    else:
        refused = ""
    return dict(shared=candidate.constants is initial.constants, finite=finite, value=value, changed_refused=refused)


def _refusal(call: Callable[[], object]) -> str:
    try:
        call()
    except ValueError as error:
        return str(error)
    return ""


def rejections(problem: run.GradientProblem, room: ReducedModel, args: tuple[object, ...], kwargs: Mapping[str, object]) -> Record:
    """分組核對：可調片、不同材料、漏片都拒收；斜牆係數不同不准相加；裝置常數份數跟分組不同拒收。"""
    from aosr.gradient.gpu import single_precision_constants
    from aosr.gradient.patch_merge import PatchGroups, check_patch_groups
    from aosr.physics.fem_reduced_jax import merged_reduced_constants, reduced_constants

    designs = problem.designs
    names = [design.surface_id for design in designs]
    index = {name: names.index(name) for name in names}
    rest = [(i,) for i in range(len(designs))]

    def grouping(*members: str) -> PatchGroups:
        chosen = tuple(sorted(index[name] for name in members))
        groups = sorted([chosen, *(single for single in rest if single[0] not in chosen)])
        return PatchGroups(tuple(groups), ((0, 1),))

    split = model(SPLIT_CORNERS)
    return dict(
        adjustable=_refusal(lambda: check_patch_groups(grouping("x0@a", "x0@b"), designs, fixed_layer_count=2)),
        different=_refusal(lambda: check_patch_groups(grouping("floor", "ceiling"), designs, fixed_layer_count=2)),
        missing=_refusal(lambda: check_patch_groups(PatchGroups(tuple(rest[:-1]), ((0, 1),)), designs, fixed_layer_count=2)),
        layers=_refusal(lambda: merged_reduced_constants(reduced_constants(split), [(i,) for i in range(len(designs))], [(0, 1)])),
        device=_refusal(lambda: real_factory_call(args, {**kwargs, "device_constants": single_precision_constants(reduced_constants(room))})))


def split_corners() -> Record:
    """兩面斜牆材質不同：斜牆不併，面片照併。"""
    problem, calls, _ = loaded(model(SPLIT_CORNERS), SPLIT_CORNERS, "gpu")
    groups = _groups(calls[0][1])
    return dict(fixed_groups=[list(group) for group in groups.fixed_layers], groups=_names(problem.designs, groups.patches))


def cpu_load() -> Record:
    """處理器雙精度那條（開跑精度閘門的參考也走它）不合併：分組是 None、自動分批照替身原數、沒呼叫相加。"""
    import aosr.gradient.patch_merge as merge

    merged: list[int] = []
    real = merge.merged_constants

    def spy(*args: object, **kwargs: object) -> object:
        merged.append(1)
        return _forward(real, args, kwargs)

    with patch.object(run, "merged_constants", spy):
        problem, calls, batches = loaded(model(CORNERS), CORNERS, "cpu")
    theta = jnp.asarray(g.baseline_theta(problem.designs), dtype=jnp.float64)
    value, _, finite = _evaluate(problem.objective, theta)
    return dict(patch_groups=[kwargs.get("patch_groups") is None for _, kwargs in calls], batch_patches=batches[0][1].get("patches"),
                merged_calls=len(merged), finite=finite, value=value)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stored_files(directory: Path) -> Record:
    """替身檔不重建：存一份（含斜牆的現行格式）與一份第 1 版舊檔（六面整面），讀回後在載入期合併，檔案逐位不動。"""
    from aosr.gradient.patch_merge import merged_constants, patch_groups

    room = model(CORNERS)
    current = directory / "current.npz"
    save_reduced(room, current, bind_training_note=False)
    before = (_digest(current), _digest(manifest_path(current)))
    problem, calls, _ = loaded(load_reduced(current), CORNERS, "gpu")
    groups = _groups(calls[0][1])
    from_file = merged_constants(load_reduced(current), groups)
    in_memory = merged_constants(room, groups)
    current_same = all(np.asarray(a).tobytes() == np.asarray(b).tobytes() for a, b in zip(from_file, in_memory, strict=True))
    after = (_digest(current), _digest(manifest_path(current)))
    current_value, _, current_finite = _evaluate(problem.objective, jnp.asarray(g.baseline_theta(problem.designs), dtype=jnp.float64))

    rng = np.random.default_rng(1)
    basis = rng.normal(size=(6, RANK, RANK))
    whole = ReducedModel(matrices=ReducedMatrices(stiffness=np.diag(np.linspace(30.0, 60.0, RANK)), mass=np.eye(RANK),
        boundary=np.einsum("pij,pkj->pik", basis, basis) / RANK, sources=rng.normal(size=(1, RANK)).astype(np.complex128),
        receivers=rng.normal(size=(2, RANK))), source_names=("L",), receiver_names=("a", "b"),
        frequencies_hz=(40.0, 50.0, 63.0, 80.0), density_kg_m3=1.2, sound_speed_m_s=343.0, mesh_hash="synthetic",
        physics_identity="synthetic", input_hash="synthetic",
        ledger=BuildLedger(0, 0, RANK, (), "synthetic", {}, load_reduced_model_settings(config_path("fem_reduced.toml"))))
    legacy = directory / "legacy.npz"
    write_v1(whole, legacy)
    legacy_before = (_digest(legacy), _digest(manifest_path(legacy)))
    old = load_reduced(legacy)
    kept = {wall: ConstantImpedance(impedance_pa_s_m=SAME) for wall in Wall.all()}
    fixed = {"floor": SCHEME_MATERIAL, "ceiling": SCHEME_MATERIAL, "y0": SCHEME_MATERIAL, "yL": SCHEME_MATERIAL}
    presets = tuple(PRESET if wall == Wall.X0 else None for wall in Wall.all())
    designs = run.designs_for(presets, _settings(), kept=kept, fixed_surfaces=fixed, table=run.presets_table())
    air, ranges = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)
    groups_v1 = patch_groups(designs, old, frozen=fixed, air=air, ranges=ranges)
    rows = np.asarray([[complex(SAME * (1.0 + 0.1 * j), -SAME * 0.2) for j in range(4)] for _ in range(6)])
    rows[[wall.value for wall in Wall.all()].index(Wall.X0.value)] = [complex(800.0 + 90.0 * j, -300.0) for j in range(4)]
    representatives = np.asarray(groups_v1.representatives())
    merged = np.asarray(reduced_pressures(merged_constants(old, groups_v1), jnp.asarray(rows[representatives]),
                                          rigid_mask=jnp.zeros(len(representatives), dtype=bool)))
    reference = []
    for index, frequency in enumerate(old.frequencies_hz):
        k2, coefficients = reduced.system_coefficients(frequency, {key: complex(rows[p, index]) for p, key in enumerate(old.patch_keys)},
            density_kg_m3=old.density_kg_m3, sound_speed_m_s=old.sound_speed_m_s, patch_keys=old.patch_keys)
        m = old.matrices
        reference.append(reduced.reduced_pressure(m.stiffness, m.mass, m.boundary, m.sources, m.receivers, k2, coefficients))
    return dict(current_unchanged=before == after, current_same=current_same, current_finite=current_finite, current_value=current_value,
        current_device_boundary=int(cast(SixCategorySinglePrecisionObjective, problem.objective).constants.boundary.shape[0]),
        legacy_unchanged=legacy_before == (_digest(legacy), _digest(manifest_path(legacy))),
        legacy_groups=_names(designs, groups_v1.patches), legacy_pressure_relative=_relative(merged, np.asarray(reference)))


def _old_roots(form: jax.Array, areas: jax.Array, reflectivity: jax.Array) -> jax.Array:
    """合併前（9459e7fe）一次全部的寫法，逐行抄來當對照。"""
    exchange = areas[:, None] * form
    exchange = (exchange + exchange.T) / 2.0
    root_w = jnp.sqrt(reflectivity / areas[:, None]).T
    symmetric = root_w[:, :, None] * exchange * root_w[:, None, :]
    return jnp.asarray(jnp.linalg.eigvalsh(symmetric)[:, -1])


def _roots_run(function: Callable[[jax.Array, jax.Array, jax.Array], jax.Array], form: np.ndarray, areas: np.ndarray,
               reflectivity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """值與 Σ_f w_f·最大根_f 對逐格反射率的梯度；每次新包一層，不吃到別支函式的編譯快取。"""
    weights = jnp.asarray(np.linspace(0.5, 1.5, reflectivity.shape[1]))
    arguments = (jnp.asarray(form), jnp.asarray(areas))

    def value(r: jax.Array) -> jax.Array:
        return function(*arguments, r)

    def total(r: jax.Array) -> jax.Array:
        return jnp.sum(weights * function(*arguments, r))

    values = jnp.asarray(reflectivity)
    return np.asarray(jax.jit(value)(values)), np.asarray(jax.jit(jax.grad(total))(values))


def _roots_case(form: np.ndarray, areas: np.ndarray, reflectivity: np.ndarray) -> Record:
    value, gradient = _roots_run(late_decay_jax._exact_roots, form, areas, reflectivity)
    expected, expected_gradient = _roots_run(_old_roots, form, areas, reflectivity)
    return dict(value_relative=_relative(value, expected), gradient_margin=_gradient_margin(gradient, expected_gradient),
                bitwise=value.tobytes() == expected.tobytes(), finite=bool(np.all(np.isfinite(gradient))))


def _repeated_case(form: np.ndarray, areas: np.ndarray, reflectivity: np.ndarray) -> Record:
    """兩塊互不相通、一模一樣的子系統：最大根是重根，特徵向量在兩塊之間怎麼分都對，逐格梯度沒有唯一答案
    （新舊兩種解法各自挑一個，逐格比不起來）。不變的是兩塊對應格的梯度相加＝單獨一塊的梯度：新舊都要對得上單獨一塊。"""
    patches = form.shape[0]
    block = np.zeros((2 * patches, 2 * patches))
    block[:patches, :patches] = form
    block[patches:, patches:] = form
    twice = np.concatenate((areas, areas))
    doubled = np.concatenate((reflectivity, reflectivity), axis=0)
    value, gradient = _roots_run(late_decay_jax._exact_roots, block, twice, doubled)
    expected, expected_gradient = _roots_run(_old_roots, block, twice, doubled)
    single, single_gradient = _roots_run(late_decay_jax._exact_roots, form, areas, reflectivity)
    summed, expected_summed = gradient[:patches] + gradient[patches:], expected_gradient[:patches] + expected_gradient[patches:]
    return dict(value_relative=_relative(value, expected), single_value_relative=_relative(value, single),
                summed_margin=_gradient_margin(summed, expected_summed), single_margin=_gradient_margin(summed, single_gradient),
                finite=bool(np.all(np.isfinite(gradient))))


def late_decay() -> Record:
    """逐頻最大根對一次全部：一般、整個房間吸音均勻（多重特徵值）、兩塊互不相通的相同子系統（最大根重根）與
    擾動 1e-9 的近重根；再比整條晚期 T20 與它對逐格吸音率的梯度（舊版要真的換進去：數換進去後追蹤了幾次）。"""
    geometry = late_decay_jax.late_decay_geometry(Room(4.5, 3.5, 2.6), 2, sound_speed_m_s=343.0)
    form, areas = np.asarray(geometry.form_factors), np.asarray(geometry.patch_areas)
    rng = np.random.default_rng(2024)
    alpha = rng.uniform(0.02, 0.4, (form.shape[0], 30))
    cube = late_decay_jax.late_decay_geometry(Room(4.0, 4.0, 4.0), 2, sound_speed_m_s=343.0)
    uniform = np.full((cube.form_factors.shape[0], 12), 0.1)
    patches = form.shape[0]
    block = np.zeros((2 * patches, 2 * patches))
    block[:patches, :patches] = form
    block[patches:, patches:] = form
    near = np.concatenate((1.0 - alpha[:, :12], 1.0 - alpha[:, :12]), axis=0)
    near[0] *= 1.0 + 1e-9
    records: Record = dict(general=_roots_case(form, areas, 1.0 - alpha), uniform_cube=_roots_case(
        np.asarray(cube.form_factors), np.asarray(cube.patch_areas), 1.0 - uniform),
        repeated_top=_repeated_case(form, areas, 1.0 - alpha[:, :12]),
        near_repeated_top=_roots_case(block, np.concatenate((areas, areas)), near))
    values = jnp.asarray(alpha)
    weights = jnp.asarray(np.linspace(0.5, 1.5, alpha.shape[1]))
    traced: list[int] = []

    def counted(form: jax.Array, areas: jax.Array, reflectivity: jax.Array) -> jax.Array:
        traced.append(1)
        return _old_roots(form, areas, reflectivity)

    def current_t20(arrays: jax.Array) -> jax.Array:
        return late_decay_jax.late_decay_arrays(geometry, arrays).t20_s

    def old_t20(arrays: jax.Array) -> jax.Array:
        return late_decay_jax.late_decay_arrays(geometry, arrays).t20_s

    current = np.asarray(jax.jit(current_t20)(values))
    current_gradient = np.asarray(jax.jit(jax.grad(lambda a: jnp.nansum(weights * current_t20(a))))(values))
    with patch.object(late_decay_jax, "_exact_roots", counted):
        expected = np.asarray(jax.jit(old_t20)(values))
        expected_gradient = np.asarray(jax.jit(jax.grad(lambda a: jnp.nansum(weights * old_t20(a))))(values))
    valid = np.isfinite(expected)
    records["t20"] = dict(valid_bands=int(np.sum(valid)), same_valid=bool(np.array_equal(valid, np.isfinite(current))),
        value_relative=_relative(current[valid], expected[valid]), gradient_margin=_gradient_margin(current_gradient, expected_gradient),
        old_traced=len(traced), finite=bool(np.all(np.isfinite(current_gradient))))
    return records


def _old_reflected(form_factors: jax.Array, reflectance: jax.Array, source: jax.Array) -> jax.Array:
    """合併前（9459e7fe）late_energy_arrays 一次疊成 (F,P,P) 的那幾行，逐行抄來當對照。"""
    transfer = reflectance[:, :, None] * form_factors[None, :, :]
    system = jnp.eye(form_factors.shape[0], dtype=form_factors.dtype)[None, :, :] - transfer
    field = jnp.linalg.solve(system, source[:, :, None])[:, :, 0]
    return jnp.einsum("fij,fj->fi", transfer, field, precision=jax.lax.Precision.HIGHEST)


def _old_order_terms(form_factors: jax.Array, reflectance: jax.Array, start: jax.Array, *, max_order: int) -> jax.Array:
    """合併前（9459e7fe）late_energy_by_order_arrays 一次疊成 (F,P,P) 的逐階乘法，逐行抄來當對照，回 (F,K,P)。"""
    operator = reflectance[:, :, None] * form_factors[None, :, :]
    term = start
    stacked = []
    for _ in range(max_order):
        term = jnp.einsum("fij,fj->fi", operator, term, precision=jax.lax.Precision.HIGHEST)
        stacked.append(term)
    return jnp.stack(stacked, axis=1)


def _late_energy_run(geometry: late_energy_jax.LateEnergyGeometry, alpha: np.ndarray,
                     patches: np.ndarray | None) -> dict[str, np.ndarray]:
    """晚期能量與逐階能量、尾巴，以及兩個純量對 α 的梯度；每次新包一層，不吃到別次的編譯快取。"""
    values = jnp.asarray(alpha)
    by_patch = None if patches is None else jnp.asarray(patches)
    weights = jnp.asarray(np.linspace(0.5, 1.5, alpha.shape[1]))

    def energy(a: jax.Array) -> late_energy_jax.LateEnergyArrays:
        return late_energy_jax.late_energy_arrays(geometry, a, alpha_by_patch=by_patch)

    def orders(a: jax.Array) -> late_family_jax.LateOrderArrays:
        return late_family_jax.late_energy_by_order_arrays(geometry, a, alpha_by_patch=by_patch)

    def energy_total(a: jax.Array) -> jax.Array:
        return jnp.sum(weights * energy(a).late_reverberant_energy)

    def orders_total(a: jax.Array) -> jax.Array:
        result = orders(a)
        return jnp.sum(weights[:, None] * result.energy_by_order) + jnp.sum(weights * result.tail_energy)

    first, second = jax.jit(energy)(values), jax.jit(orders)(values)
    return dict(raw=np.asarray(first.raw_reverberant_energy), late=np.asarray(first.late_reverberant_energy),
                total=np.asarray(second.total_energy), by_order=np.asarray(second.energy_by_order),
                tail=np.asarray(second.tail_energy), energy_gradient=np.asarray(jax.jit(jax.grad(energy_total))(values)),
                orders_gradient=np.asarray(jax.jit(jax.grad(orders_total))(values)))


def late_energy() -> Record:
    """晚期能量穩態解與逐階轉移逐頻對一次疊起來（舊寫法）：整面列與逐格吸音率兩種輸入，值與梯度；舊版要真的換進去。"""
    geometry = late_energy_jax.late_energy_geometry(Room(4.5, 3.5, 2.6), 2)
    rng = np.random.default_rng(2024)
    alpha = rng.uniform(0.02, 0.4, (6, 30))
    patches = rng.uniform(0.02, 0.4, (np.asarray(geometry.patch_areas).shape[0], 30))
    traced: list[int] = []

    def counted_reflected(*args: jax.Array) -> jax.Array:
        traced.append(1)
        return _old_reflected(*args)

    def counted_terms(*args: jax.Array, max_order: int) -> jax.Array:
        traced.append(1)
        return _old_order_terms(*args, max_order=max_order)

    records: Record = {}
    for name, by_patch in (("walls", None), ("patches", patches)):
        current = _late_energy_run(geometry, alpha, by_patch)
        with (patch.object(late_energy_jax, "_reflected_fields", counted_reflected),
              patch.object(late_family_jax, "_order_terms", counted_terms)):
            expected = _late_energy_run(geometry, alpha, by_patch)
        records[name] = dict(
            value_relative={key: _relative(current[key], expected[key]) for key in ("raw", "late", "total", "by_order", "tail")},
            gradient_margin={key: _gradient_margin(current[key], expected[key]) for key in ("energy_gradient", "orders_gradient")},
            finite=bool(all(np.all(np.isfinite(value)) for value in current.values())))
    records["old_traced"] = len(traced)
    return records


def section(name: str, call: Callable[[], Record]) -> Record:
    try:
        return call()
    except Exception:
        return {"error": f"{name}: {traceback.format_exc()}"}


def main(output: Path) -> None:
    directory = output.parent / "stored"
    directory.mkdir()
    result = dict(gpu=section("gpu", gpu_load), split=section("split", split_corners), cpu=section("cpu", cpu_load),
                  stored=section("stored", lambda: stored_files(directory)), late=section("late", late_decay),
                  late_energy=section("late_energy", late_energy))
    output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
