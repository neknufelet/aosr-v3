"""#2024 顯卡省記憶體的冷行程雙精度實量：同材質固定面片與斜牆載入期合併、晚期衰減逐頻最大根、舊替身檔相容。

合成小房（六類考卷那間 4.5×3.5×2.6 加後兩角斜切）與合成替身矩陣，不建完整模型、不用任何真實房間資料；
只考接線與捨入一致性，不宣稱替身精度。每一段各自收錯誤原文：舊程式缺新介面時那一段記下錯誤，考卷逐題紅。
審查第 1 輪補的三段：高吸音尾巴對正式 Python、份數相同組員不同（或別份替身）的合併裝置常數、各種壞分組序號。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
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
from aosr.config.source_reference import DIFFUSE_MONOPOLE_4PI
from aosr.config.three_lane_crossover import REFLECTION_ORDER_K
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
from aosr.physics.late_energy import LateEnergyInputs, solve_late_energy_by_order
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring.six_category_jax import SixCategoryConstants, build_constants
from tests.engine import _six_category_jax_cases as cases
from tests.engine._directivity import DIRECTIVITY
from tests.engine._precision_contracts import contract_value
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
    six = args[2]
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


@cache
def _gpu_loaded() -> tuple[ReducedModel, run.GradientProblem, tuple[tuple[object, ...], dict[str, object]]]:
    """顯卡那條載入一次，下面兩段共用：替身、問題、工廠第一次收到的參數。"""
    room = model(CORNERS)
    problem, calls, _ = loaded(room, CORNERS, "gpu")
    return room, problem, calls[0]


def _attempt(make: Callable[[], g.ChainObjective], theta: jax.Array) -> Record:
    """建目標：拒收記錯誤種類與原文；收下就求一次 J（舊程式靜默收下時看得到算錯多少）。"""
    try:
        objective = make()
    except (ValueError, TypeError) as error:
        return dict(outcome="refused", type=type(error).__name__, message=str(error))
    except Exception as error:
        return dict(outcome="error", type=type(error).__name__, message=str(error))
    value, _, finite = _evaluate(objective, theta)
    return dict(outcome="accepted", value=value if finite else None, finite=finite)


def stale_constants() -> Record:
    """審查第 1 輪擋項 2：份數相同、組員不同的合併裝置常數不准沿用；別份替身建的、沒帶分組的也不准。

    兩份分組都合法（組內全是同一種固定材料）、都是 5 片加 1 斜牆：A＝(floor,x0@a)(xL,yL)，B＝(floor,xL)(x0@a,yL)。"""
    import aosr.gradient.patch_merge as merge
    from aosr.gradient.gpu import single_precision_constants

    room, problem, (args, kwargs) = _gpu_loaded()
    names = [design.surface_id for design in problem.designs]

    def grouping(*pairs: tuple[str, str]) -> PatchGroups:
        joined = [tuple(sorted(names.index(name) for name in pair)) for pair in pairs]
        used = {index for group in joined for index in group}
        return merge.PatchGroups(tuple(sorted([*joined, *((index,) for index in range(len(names)) if index not in used)])), ((0, 1),))

    first, second = grouping(("floor", "x0@a"), ("xL", "yL")), grouping(("floor", "xL"), ("x0@a", "yL"))
    theta = jnp.asarray(g.baseline_theta(problem.designs), dtype=jnp.float64)

    def build(device: object, groups: PatchGroups | None) -> g.ChainObjective:
        return real_factory_call(args, {**kwargs, "device_constants": device, "patch_groups": groups})

    good_value, _, good_finite = _evaluate(build(None, second), theta)
    plain = single_precision_constants(merge.merged_constants(room, first))
    return dict(counts=[first.matrix_count(), second.matrix_count()], good_value=good_value, good_finite=good_finite,
        plain_same_count=_attempt(lambda: build(plain, second), theta),
        bound_other_grouping=_attempt(lambda: build(merge.merged_device_constants(room, first), second), theta),
        bound_other_surrogate=_attempt(lambda: build(merge.merged_device_constants(model(CORNERS, seed=7), second), second), theta),
        bound_without_groups=_attempt(lambda: build(merge.merged_device_constants(room, second), None), theta),
        bound_matching=_attempt(lambda: build(merge.merged_device_constants(room, second), second), theta))


def _outcome(call: Callable[[], object]) -> dict[str, str]:
    try:
        call()
    except (ValueError, TypeError) as error:
        return dict(outcome="refused", type=type(error).__name__, message=str(error))
    except Exception as error:
        return dict(outcome="error", type=type(error).__name__, message=str(error))
    return dict(outcome="accepted", type="", message="")


def bad_indices() -> Record:
    """審查第 1 輪防呆：兩條分組檢查（設計那邊的 check_patch_groups、相加那邊的 merged_reduced_constants）共用同一套嚴格規則：
    空組、重複、漏片、超界、組內或組間錯序、布林與非整數序號（0.9、1.2 不准被 int() 截成 0、1）一律拒收；numpy 整數照收。"""
    from aosr.gradient.patch_merge import PatchGroups, check_patch_groups
    from aosr.physics.fem_reduced_jax import merged_reduced_constants, reduced_constants

    room, problem, _ = _gpu_loaded()
    designs = problem.designs
    names = [design.surface_id for design in designs]
    first, second = sorted((names.index("floor"), names.index("xL")))
    count = len(designs)
    singles: list[tuple[object, ...]] = [(index,) for index in range(count)]
    paired: list[tuple[object, ...]] = sorted([(first, second), *((index,) for index in range(count) if index not in (first, second))],
                                              key=lambda group: cast(int, group[0]))
    layers: list[tuple[object, ...]] = [(0, 1)]

    def typed(*heads: object) -> list[tuple[object, ...]]:
        return [(value,) for value in heads] + singles[len(heads):]

    cases: dict[str, tuple[list[tuple[object, ...]], list[tuple[object, ...]]]] = {
        "valid": (paired, layers), "numpy_int": (typed(np.int64(0), np.int64(1)), layers),
        "empty_group": ([*paired, ()], layers), "duplicate": ([*singles, (count - 1,)], layers),
        "missing": (singles[:-1], layers), "out_of_range": ([*singles[:-1], (count,)], layers),
        "unordered_inside": ([(second, first) if group == (first, second) else group for group in paired], layers),
        "unordered_groups": (list(reversed(singles)), layers),
        "bool": (typed(False, True), layers), "float_whole": (typed(0.0, 1.0), layers),
        "float_truncated": (typed(0.9, 1.2), layers), "numpy_float": (typed(np.float64(0.0), np.float64(1.0)), layers),
        "layers_empty": (paired, [(0, 1), ()]), "layers_unordered": (paired, [(1, 0)]), "layers_bool": (paired, [(False, True)]),
        "layers_float": (paired, [(0.0, 1.0)])}
    constants_room = reduced_constants(room)

    def grouped(groups: list[tuple[object, ...]]) -> tuple[tuple[int, ...], ...]:
        return cast("tuple[tuple[int, ...], ...]", tuple(groups))

    return {name: dict(check=_outcome(lambda: check_patch_groups(PatchGroups(grouped(patches), grouped(fixed)), designs,
                                                                 fixed_layer_count=len(room.fixed_layers))),
                       merge=_outcome(lambda: merged_reduced_constants(constants_room, grouped(patches), grouped(fixed))))
            for name, (patches, fixed) in cases.items()}


def split_corners() -> Record:
    """兩面斜牆材質不同：斜牆不併，面片照併。"""
    problem, calls, _ = loaded(model(SPLIT_CORNERS), SPLIT_CORNERS, "gpu")
    groups = _groups(calls[0][1])
    return dict(fixed_groups=[list(group) for group in groups.fixed_layers], groups=_names(problem.designs, groups.patches))


def cpu_load() -> Record:
    """處理器雙精度那條（開跑精度閘門的參考也走它）不合併：分組是 None、自動分批照替身原數、沒呼叫相加。"""
    import aosr.gradient.patch_merge as merge
    from aosr.physics.fem_reduced_jax import merged_reduced_constants as real

    merged: list[int] = []

    def spy(*args: object, **kwargs: object) -> object:
        merged.append(1)
        return _forward(real, args, kwargs)

    # 旁聽合併模組裡真正相加的那一支：載入那條不論經哪個包裝合併，最後都走到它。
    with patch.object(merge, "merged_reduced_constants", spy):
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


type RootsPairRunner = Callable[[jax.Array], tuple[jax.Array, jax.Array]]
type RootsRunner = Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]
type EnergyRunner = Callable[[jax.Array, jax.Array | None, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]
type OrdersRunner = Callable[
    [jax.Array, jax.Array | None, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, ...], jax.Array],
]
type TailOrdersRunner = Callable[[jax.Array], late_family_jax.LateOrderArrays]


def _make_roots_runner(function: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
                       form: np.ndarray, areas: np.ndarray, freq_count: int) -> RootsPairRunner:
    # form／areas／weights 留在閉包當編譯期常數，且值與梯度分開編譯（比照 #2012 經驗）：
    # 改動態入參或合併成單一 VJP 會讓 XLA 重排運算，造成 late.general.bitwise 或 single_value_relative 末位偏移。
    form_array, areas_array = jnp.asarray(form), jnp.asarray(areas)
    weights = jnp.asarray(np.linspace(0.5, 1.5, freq_count))
    value_fn = jax.jit(lambda r: function(form_array, areas_array, r))
    grad_fn = jax.jit(jax.grad(lambda r: jnp.sum(weights * function(form_array, areas_array, r))))

    def run_values_and_grad(reflectivity: jax.Array) -> tuple[jax.Array, jax.Array]:
        return value_fn(reflectivity), grad_fn(reflectivity)

    return run_values_and_grad


@cache
def _cached_roots_runner(use_old: bool, form_shape: tuple[int, ...], form_bytes: bytes,
                         areas_shape: tuple[int, ...], areas_bytes: bytes, freq_count: int) -> RootsPairRunner:
    form = np.frombuffer(form_bytes, dtype=np.float64).reshape(form_shape).copy()
    areas = np.frombuffer(areas_bytes, dtype=np.float64).reshape(areas_shape).copy()
    return _make_roots_runner(_old_roots if use_old else late_decay_jax._exact_roots, form, areas, freq_count)


def _make_t20_runner(geometry: late_decay_jax.LateDecayGeometry) -> RootsRunner:
    def run_t20_and_grad(values: jax.Array, weights: jax.Array) -> tuple[jax.Array, jax.Array]:
        def total(arrays: jax.Array) -> tuple[jax.Array, jax.Array]:
            t20 = late_decay_jax.late_decay_arrays(geometry, arrays).t20_s
            return jnp.nansum(weights * t20), t20

        (_loss, t20), gradient = jax.value_and_grad(total, has_aux=True)(values)
        return t20, gradient

    return cast(RootsRunner, jax.jit(run_t20_and_grad))


@cache
def _late_decay_t20_runners(room: Room, n_per_wall: int,
                            sound_speed_m_s: float) -> tuple[late_decay_jax.LateDecayGeometry, RootsRunner, RootsRunner]:
    geometry = late_decay_jax.late_decay_geometry(room, n_per_wall, sound_speed_m_s=sound_speed_m_s)
    return geometry, _make_t20_runner(geometry), _make_t20_runner(geometry)


def _roots_run(function: Callable[[jax.Array, jax.Array, jax.Array], jax.Array], form: np.ndarray, areas: np.ndarray,
               reflectivity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """值與 Σ_f w_f·最大根_f 對逐格反射率的梯度；新舊各自模組層編譯快取，不互相吃到快取。"""
    form_f64, areas_f64 = np.asarray(form, dtype=np.float64), np.asarray(areas, dtype=np.float64)
    runner = _cached_roots_runner(function is _old_roots, form_f64.shape, form_f64.tobytes(),
                                  areas_f64.shape, areas_f64.tobytes(), reflectivity.shape[1])
    values, gradient = runner(jnp.asarray(reflectivity))
    return np.asarray(values), np.asarray(gradient)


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
    geometry, t20_new, t20_old = _late_decay_t20_runners(Room(4.5, 3.5, 2.6), 2, 343.0)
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

    current_arr, current_grad_arr = t20_new(values, weights)
    current, current_gradient = np.asarray(current_arr), np.asarray(current_grad_arr)
    with patch.object(late_decay_jax, "_exact_roots", counted):
        expected_arr, expected_grad_arr = t20_old(values, weights)
    expected, expected_gradient = np.asarray(expected_arr), np.asarray(expected_grad_arr)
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


def _old_by_order_arrays(geometry: late_energy_jax.LateEnergyGeometry, alpha: jax.Array, *,
                         alpha_by_patch: jax.Array | None = None,
                         max_order: int = REFLECTION_ORDER_K) -> late_family_jax.LateOrderArrays:
    """合併前（9459e7fe）整支 late_energy_by_order_arrays 逐行抄來當對照：逐階一次疊成 (F,P,P)、總量走 late_energy_arrays
    （換進 :func:`_old_reflected` 後就是舊版總量）。整支換掉、不碰現行的內部函式，同一份探針在修補前後的程式上都跑得動。"""
    if max_order < 1:
        raise ValueError("max_order 必須至少是一階")
    highest = jax.lax.Precision.HIGHEST
    patches = alpha[jnp.asarray(geometry.wall_index)] if alpha_by_patch is None else alpha_by_patch
    valid = jnp.all(jnp.isfinite(alpha) & (alpha >= 0.0) & (alpha <= 1.0), axis=0)
    valid = valid & jnp.all(jnp.isfinite(patches) & (patches >= 0.0) & (patches <= 1.0), axis=0)
    valid = valid & jnp.any(patches > 0.0, axis=0) & ~jnp.any((patches > 0.0) & ((1.0 - patches) >= 1.0), axis=0)
    safe_alpha, safe_patches = jnp.where(valid[None, :], alpha, 0.5), jnp.where(valid[None, :], patches, 0.5)
    total = late_energy_jax.late_energy_arrays(geometry, safe_alpha, alpha_by_patch=safe_patches)
    areas = jnp.asarray(geometry.patch_areas, dtype=alpha.dtype)
    surface = jnp.sum(areas)
    operator = (1.0 - safe_patches.T)[:, :, None] * jnp.asarray(geometry.form_factors, dtype=alpha.dtype)[None, :, :]
    term = jnp.broadcast_to(jnp.ones_like(areas) / surface, safe_patches.T.shape)
    orders = []
    for _ in range(max_order):
        term = jnp.einsum("fij,fj->fi", operator, term, precision=highest)
        raw = DIFFUSE_MONOPOLE_4PI * 4.0 * jnp.matmul(term, areas, precision=highest) / surface
        orders.append(raw * total.eyring_ratio)
    by_order = jnp.stack(orders, axis=-1)
    tail = total.late_reverberant_energy - sum(orders)
    magnitude = jax.lax.stop_gradient(jnp.abs(total.late_reverberant_energy))
    rounding = (jnp.nextafter(magnitude, jnp.inf) - magnitude) * (max_order + 1)
    valid = valid & jnp.isfinite(total.late_reverberant_energy) & (total.late_reverberant_energy >= 0.0) & (tail >= -rounding)
    return late_family_jax.LateOrderArrays(jnp.where(valid, total.late_reverberant_energy, jnp.nan),
        jnp.where(valid[:, None], by_order, jnp.nan), jnp.where(valid, jnp.maximum(tail, 0.0), jnp.nan), ~valid)


@contextmanager
def _old_version(traced: list[int]) -> Iterator[None]:
    """把晚期能量穩態解與逐階族都換成合併前寫法；每次真的追蹤到舊版就記一筆，考卷據此確認對照有換進去。"""
    def reflected(*args: jax.Array) -> jax.Array:
        traced.append(1)
        return _old_reflected(*args)

    with (patch.object(late_energy_jax, "_reflected_fields", reflected),
          patch.object(late_family_jax, "late_energy_by_order_arrays", _old_by_order_arrays)):
        yield


def _make_energy_and_grad(geometry: late_energy_jax.LateEnergyGeometry) -> EnergyRunner:
    # geometry 留在閉包當編譯期常數（比照 #2012 經驗），避免改動態入參引起末位偏移。
    def run_energy(values: jax.Array, by_patch: jax.Array | None, weights: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        def total(a: jax.Array) -> tuple[jax.Array, late_energy_jax.LateEnergyArrays]:
            result = late_energy_jax.late_energy_arrays(geometry, a, alpha_by_patch=by_patch)
            return jnp.sum(weights * result.late_reverberant_energy), result

        (_loss, result), gradient = jax.value_and_grad(total, has_aux=True)(values)
        return result.raw_reverberant_energy, result.late_reverberant_energy, gradient

    return cast(EnergyRunner, jax.jit(run_energy))


def _make_orders_and_grads(geometry: late_energy_jax.LateEnergyGeometry) -> OrdersRunner:
    # 每一階與尾巴各自一個純量、各自求梯度（審查第 1 輪）：全部同權重加起來就等於總量，逐階怎麼分的梯度變化會被抵消掉。
    def run_orders(
        values: jax.Array, by_patch: jax.Array | None, weights: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, ...], jax.Array]:
        def forward(a: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            result = late_family_jax.late_energy_by_order_arrays(geometry, a, alpha_by_patch=by_patch)
            return result.total_energy, result.energy_by_order, result.tail_energy

        (total, by_order, tail), pullback = jax.vjp(forward, values)
        zeros_total = jnp.zeros_like(total)
        zeros_orders = jnp.zeros_like(by_order)
        zeros_tail = jnp.zeros_like(tail)
        order_grads = tuple(
            pullback((zeros_total, zeros_orders.at[:, order].set(weights), zeros_tail))[0]
            for order in range(REFLECTION_ORDER_K)
        )
        tail_grad = pullback((zeros_total, zeros_orders, weights))[0]
        return total, by_order, tail, order_grads, tail_grad

    return cast(OrdersRunner, jax.jit(run_orders))


@cache
def _late_energy_runners(
    room: Room, n_per_wall: int,
) -> tuple[late_energy_jax.LateEnergyGeometry, EnergyRunner, EnergyRunner, OrdersRunner, OrdersRunner]:
    geometry = late_energy_jax.late_energy_geometry(room, n_per_wall)
    return (
        geometry,
        _make_energy_and_grad(geometry),
        _make_energy_and_grad(geometry),
        _make_orders_and_grads(geometry),
        _make_orders_and_grads(geometry),
    )


def _late_energy_run(geometry: late_energy_jax.LateEnergyGeometry, alpha: np.ndarray,
                     patches: np.ndarray | None, *, energy_runner: EnergyRunner,
                     orders_runner: OrdersRunner) -> dict[str, np.ndarray]:
    """晚期能量與逐階能量、尾巴，以及各純量對 α 的梯度；新舊各自編譯快取，不互相吃到快取。"""
    del geometry
    values = jnp.asarray(alpha)
    by_patch = None if patches is None else jnp.asarray(patches)
    weights = jnp.asarray(np.linspace(0.5, 1.5, alpha.shape[1]))
    raw, late, energy_gradient = energy_runner(values, by_patch, weights)
    total, by_order, tail, order_grads, tail_gradient = orders_runner(values, by_patch, weights)
    gradients = {f"order_{order + 1}_gradient": np.asarray(order_grads[order])
                 for order in range(REFLECTION_ORDER_K)}
    return dict(raw=np.asarray(raw), late=np.asarray(late), total=np.asarray(total), by_order=np.asarray(by_order),
                tail=np.asarray(tail), energy_gradient=np.asarray(energy_gradient),
                tail_gradient=np.asarray(tail_gradient), **gradients)


GRADIENT_KEYS = ("energy_gradient", *(f"order_{order + 1}_gradient" for order in range(REFLECTION_ORDER_K)), "tail_gradient")


def late_energy() -> Record:
    """晚期能量穩態解與逐階轉移逐頻對一次疊起來（舊寫法）：整面列與逐格吸音率兩種輸入，值與梯度；舊版要真的換進去。"""
    geometry, energy_new, energy_old, orders_new, orders_old = _late_energy_runners(Room(4.5, 3.5, 2.6), 2)
    rng = np.random.default_rng(2024)
    alpha = rng.uniform(0.02, 0.4, (6, 30))
    patches = rng.uniform(0.02, 0.4, (np.asarray(geometry.patch_areas).shape[0], 30))
    traced: list[int] = []
    records: Record = {}
    # 奇數頻點（逐頻分步最後一步要回頭重疊）與單一頻點也要跟舊版比值與梯度（審查第 1 輪）。
    for name, values, by_patch in (("walls", alpha, None), ("patches", alpha, patches), ("walls_odd", alpha[:, :7], None),
                                   ("patches_odd", alpha[:, :7], patches[:, :7]), ("walls_single", alpha[:, :1], None)):
        current = _late_energy_run(geometry, values, by_patch, energy_runner=energy_new, orders_runner=orders_new)
        with _old_version(traced):
            expected = _late_energy_run(geometry, values, by_patch, energy_runner=energy_old, orders_runner=orders_old)
        records[name] = dict(
            value_relative={key: _relative(current[key], expected[key]) for key in ("raw", "late", "total", "by_order", "tail")},
            gradient_margin={key: _gradient_margin(current[key], expected[key]) for key in GRADIENT_KEYS},
            finite=bool(all(np.all(np.isfinite(value)) for value in current.values())))
    records["old_traced"] = len(traced)
    return records


TAIL_ROOM = Room(5.3, 3.8, 2.73)
"""審查第 1 輪重現腳本的房間：每面 2×2 格（24 格）、K=3，頻率從 100 Hz 逐一加 1 Hz；吸音率考卷自編。"""
TAIL_ORDER = 3
TAIL_VALUES = (0.9, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.999, 0.9999)
TAIL_COUNTS = (2, 3, 7, 16, 32)


def _rng_alpha(count: int) -> np.ndarray:
    return np.random.default_rng(2028).uniform(0.13, 0.67, (6, count)) * 0.04 + 0.943


def _python_orders(alpha: np.ndarray) -> np.ndarray:
    """正式 ``solve_late_energy_by_order``：逐頻（總量, 前 K 階…, 尾巴），形狀 (F, K+2)。"""
    inputs = LateEnergyInputs(TAIL_ROOM, 411.6, tuple(100.0 + np.arange(alpha.shape[1])),
                              {name: tuple(row) for name, row in zip(Wall.wall_names(), alpha, strict=True)}, 2, 1.0)
    bands = solve_late_energy_by_order(inputs, max_order=TAIL_ORDER).bands
    return np.asarray([[band.late_reverberant_energy, *band.energy_by_order, band.tail_energy] for band in bands])


def _reference_orders(alpha: np.ndarray) -> np.ndarray:
    """判卷用的參考：總量與每一階照舊是正式 Python；尾巴換成直接解 ``(I−R)q=R^(K+1)E`` 的真值（#2220）。

    正式 Python 的尾巴也是「總量減前三階」，高吸音時自己就差到 4e-5（80 位元核過），不能拿來判 2^-39。"""
    table = _python_orders(alpha)
    geometry = late_energy_jax.late_energy_geometry(TAIL_ROOM, 2)
    form, areas, walls = geometry.form_factors, geometry.patch_areas, geometry.wall_areas
    for band in range(alpha.shape[1]):
        reflectance = 1.0 - alpha[geometry.wall_index, band]
        field = np.full(len(areas), 1.0 / float(np.sum(areas)))
        for _ in range(TAIL_ORDER + 1):
            field = reflectance * (form @ field)
        beyond = np.linalg.solve(np.eye(len(areas)) - reflectance[:, None] * form, field)
        mean = float(walls @ alpha[:, band] / np.sum(walls))
        table[band, -1] = DIFFUSE_MONOPOLE_4PI * 4.0 * float(areas @ beyond) / float(np.sum(areas)) * mean / -np.log1p(-mean)
    return table


def _make_tail_orders_runner(geometry: late_energy_jax.LateEnergyGeometry) -> TailOrdersRunner:
    # geometry 留在閉包當編譯期常數（比照 #2012 經驗）：尾巴用減的舊寫法改動態入參，rng_2028 第一頻會從 3.95e-16 跳成 2.06e-12，
    # 對照就不是當年那一份了。新寫法（#2220）兩種傳法一樣準，照同一套跑只是為了同場比。
    return cast(
        TailOrdersRunner,
        jax.jit(lambda values: late_family_jax.late_energy_by_order_arrays(geometry, values, max_order=TAIL_ORDER)),
    )


@cache
def _tail_orders_runners() -> tuple[TailOrdersRunner, TailOrdersRunner]:
    geometry = late_energy_jax.late_energy_geometry(TAIL_ROOM, 2)
    return _make_tail_orders_runner(geometry), _make_tail_orders_runner(geometry)


def _jax_orders(alpha: np.ndarray, *, runner: TailOrdersRunner) -> tuple[np.ndarray, bool]:
    """JAX 逐階族，同上排法；第二個值是任一頻點的求解失效旗標。新舊各自編譯快取，不互相吃到快取。"""
    result = runner(jnp.asarray(alpha))
    table = np.column_stack([np.asarray(result.total_energy), np.asarray(result.energy_by_order), np.asarray(result.tail_energy)])
    return table, bool(np.any(np.asarray(result.invalid)))


def _finite(value: float) -> float | None:
    """JSON 不收無限大與 NaN：不是有限數就記 None（考卷當不合格）。"""
    return value if np.isfinite(value) else None


def _errors(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """逐格相對差；零參考要恰為零（契約原文），不是就記無限大。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.abs(actual - expected) / np.abs(expected)
    return np.where(expected == 0.0, np.where(actual == 0.0, 0.0, np.inf), relative)


def high_absorption() -> Record:
    """審查第 1 輪擋項 1：高吸音時尾巴薄到只剩總量的末幾位，對 :func:`_reference_orders` 守 ``late_family_jax_vs_python``（2^-39）。

    兩個審查反例要過；另掃 110 個樣本（審查 minimal 那一套：五種頻點數 × 十個均勻吸音率取第一頻，加每種頻點數一組
    亂數吸音率的每一頻），新寫法（尾巴直接解，#2220）110 個都要合格。一次疊成 (F,P,P)、尾巴用減的舊寫法同場當對照：
    它要有合格也有不合格的（兩邊都有才分得出兩種算法），舊合格而新不合格的另外列名，要是 0。"""
    new_runner, old_runner = _tail_orders_runners()
    ruler = contract_value("late_family_jax_vs_python")
    traced: list[int] = []

    def old_orders(alpha: np.ndarray) -> np.ndarray:
        with _old_version(traced):
            return _jax_orders(alpha, runner=old_runner)[0]

    # 兩個反例照審查重現腳本比第一頻（總量、每一階、尾巴）；其餘頻點由下面 110 個樣本逐一守。舊寫法每一頻的差只記下來當對照。
    cases: Record = {}
    for name, alpha in (("uniform_0.9999", np.full((6, 2), 0.9999)), ("rng_2028", _rng_alpha(3))):
        expected, (current, invalid), old = _reference_orders(alpha), _jax_orders(alpha, runner=new_runner), old_orders(alpha)
        cases[name] = dict(expected_tail=_finite(float(expected[0, -1])), current_tail=_finite(float(current[0, -1])),
                           old_tail=_finite(float(old[0, -1])), current_error=_finite(float(np.max(_errors(current[:1], expected[:1])))),
                           old_error=_finite(float(np.max(_errors(old[:1], expected[:1])))), invalid=invalid,
                           old_band_errors=[_finite(float(np.max(_errors(old[band:band + 1], expected[band:band + 1]))))
                                            for band in range(alpha.shape[1])])
    samples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for count in TAIL_COUNTS:
        for value in TAIL_VALUES:
            alpha = np.full((6, count), value)
            samples.append((f"F={count} α={value} 第一頻", _reference_orders(alpha)[:1],
                            _jax_orders(alpha, runner=new_runner)[0][:1], old_orders(alpha)[:1]))
        alpha = _rng_alpha(count)
        expected, current, old = _reference_orders(alpha), _jax_orders(alpha, runner=new_runner)[0], old_orders(alpha)
        samples.extend((f"F={count} 亂數 第 {band} 頻", expected[band:band + 1], current[band:band + 1], old[band:band + 1])
                       for band in range(count))
    current_ok = [bool(np.all(_errors(current, expected) <= ruler)) for _, expected, current, _ in samples]
    old_ok = [bool(np.all(_errors(old, expected) <= ruler)) for _, expected, _, old in samples]
    regressed = [f"{label}：舊 {float(np.max(_errors(old, expected))):.3e}、新 {float(np.max(_errors(current, expected))):.3e}"
                 for (label, expected, current, old), now, before in zip(samples, current_ok, old_ok, strict=True) if before and not now]
    same_bits = sum(current.tobytes() == old.tobytes() for _, _, current, old in samples)
    return dict(ruler=ruler, cases=cases, samples=len(samples), old_within=sum(old_ok), current_within=sum(current_ok),
                regressed=regressed, same_bits=same_bits, old_traced=len(traced))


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
                  late_energy=section("late_energy", late_energy), high_absorption=section("high_absorption", high_absorption),
                  stale=section("stale", stale_constants), indices=section("indices", bad_indices))
    output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
