"""直接求解的一次材料搜尋：方案翻成固定模型、θ 的目標函式、開跑時的輸入紀錄、開始與接續（#2208 M1）。

骨架，限公開合成小房各向同性範例，待波 2 A1／A2 擴充與 3 級審查。收哪一種方案、哪一片可調、從哪一種規格開始都在
:mod:`aosr.gradient.material_reach`；收不下的丟 :class:`~aosr.gradient.material_reach.UnsupportedDirectScheme`，不改走別的算法。

**怎麼算**　方案 → ``SlabRoomInput.v1`` → 網格 → ``FixedModel.v1``（一場只做一次）；θ → 材料係數 → 整條頻軸直接求解
（聲壓與伴隨導數）→ 六類評分與對 θ 的梯度。找法、帳本與結果檔都用搜尋那一套（:mod:`aosr.gradient.search_steps`），
這裡只交目標函式。同一個 θ 只解一次。

**步長**　流阻率的單位是 Pa·s/m²（數千到數萬），產品設定檔那幾個步長是照公尺調的。骨架另組一份只給這一種變數用的下降設定
（:func:`_descent`），不改產品設定檔；各種變數怎麼共用一把步長，留波 2 定。
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import DirectivityDefaults, load_directivity_defaults
from aosr.config.full_solve import load_full_solve_settings
from aosr.config.material_gradient import (
    MOUNT_ON_WALL, SCHEME_MATERIAL, DescentSettings, FamilySettings, MaterialGradientSettings, WoolVariableSettings,
    load_material_gradient_settings, with_max_steps,
)
from aosr.config.paths import config_path
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.patch_keys import BoundaryKey, SlabRoomInput, named_materials, partition_identity, points_hex, surface_id
from aosr.geometry.slab_room_mesh import slab_room_mesh
from aosr.gradient.descent import SolvedAux, SolveNote, StopCheck, design_names
from aosr.gradient.direct_objective import DirectObjective, FourRoutes, MaterialState, ParameterMap
from aosr.gradient.export_materials import materials_from_surfaces
from aosr.gradient.impedance_angles import design_materials, design_scattering, design_scattering_overrides, four_route_impedances, route_evaluator
from aosr.gradient.material_gradient_ledger import DirectModel, MaterialGradientHeader, header_for
from aosr.gradient.result_documents import (
    DIRECT_PROJECT_VERSION, DirectProject, GradientResult, StartCheck, direct_gradient_id, file_sha256, now_text, read_direct_project,
    read_result,
)
from aosr.gradient.search_steps import (
    GradientProblem, continue_search, final_designs, result_from_ledger, start_search, template_header_for,
)
from aosr.gradient.folder_files import LEDGER_FILE, RESULT_FILE
from aosr.gradient.material_reach import (
    SKELETON_FAMILY, SKELETON_PRESET, START_SPEC, WOOL_SPECS, SearchRoom, checked_room, wool_and_gap,
)
from aosr.gradient.start_config import start_configuration
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gradient.template_rounds import TemplateContext
from aosr.materials.construction_models import Assembly, MountedOnWall, SurfaceMaterial
from aosr.materials.search_library import LibraryPreset
from aosr.materials.slab_coefficients import FLOW_RESISTIVITY_FIELD, UnsupportedSlabMaterial, slab_coefficients, surface_coefficients
from aosr.physics.direct_api import (
    BackendSettings, CoefficientKind, DirectSolver, FixedModel, SolverBackend, SweepInput, SweepResult, slab_coefficient, slab_room_model,
    wall_coefficient,
)
from aosr.physics.full_operators import shell_mesh_hash
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.reporting.scheme_coordinates import (
    exported_scheme, scene_with_materials, scheme_points, scheme_slab_room,
)
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from aosr.scoring.six_category_jax import SixCategoryConstants, build_constants, constant_absorption_mask

# 流阻率整段範圍乘這個斜率，總分差不到百萬分之一，就當作平了。
_FLAT_OVER_RANGE: Final = 1e-6
# 線搜尋最多把第一步縮幾次。
_BACKTRACKS: Final = 20
# 開跑前試解的頻點：頻軸的頭、中、尾。
_CHECKED_POINTS: Final = 3


# ---- 搜尋設定：一個家族、一種構造、只調流阻率 ----

def _descent(product: DescentSettings) -> DescentSettings:
    """流阻率用的步長：第一步就跨得過整段範圍（之後靠投影與回溯縮回來），斜率平到整段差不到百萬分之一才算到底。

    照範圍寬度換算，跟單位無關；步數、回溯比例與 Armijo 常數照產品設定。"""
    span = WOOL_SPECS[-1] - WOOL_SPECS[0]
    flat = _FLAT_OVER_RANGE / span
    first = span / flat
    return DescentSettings.model_validate({**product.model_dump(), "gradient_norm_stop": flat, "initial_step": first,
                                           "min_step": first * product.backtrack_ratio**_BACKTRACKS})


def skeleton_settings(product: MaterialGradientSettings, room: SearchRoom) -> tuple[MaterialGradientSettings, tuple[LibraryPreset, ...]]:
    """這一場的搜尋設定與構造清單：厚度、空腔釘在方案的值，只有流阻率在兩個規格之間走；其餘（重調、候選、匯出）照產品設定。"""
    wool, gap = wool_and_gap(room.slab)
    family = FamilySettings(
        id=SKELETON_FAMILY, presets=(SKELETON_PRESET,), thicknesses_m=(wool.thickness_m,), cavity_range_m=(gap.thickness_m, gap.thickness_m),
        max_total_depth_m=wool.thickness_m + gap.thickness_m, template_preset=SKELETON_PRESET, initial_thickness_m=wool.thickness_m,
        initial_cavity_m=gap.thickness_m,
        extra=(WoolVariableSettings(layer=1, field=FLOW_RESISTIVITY_FIELD, range_m=(WOOL_SPECS[0], WOOL_SPECS[-1]), choices_m=WOOL_SPECS,
                                    initial_m=START_SPEC),))
    settings = MaterialGradientSettings(descent=_descent(product.descent), retune=product.retune, candidates=product.candidates,
                                        templates=product.templates, export=product.export, family=(family,))
    template = Assembly(layers=(wool.model_copy(update={"flow_resistivity_pa_s_m2": START_SPEC}), gap), backing="rigid")
    return settings, (LibraryPreset(id=SKELETON_PRESET, material=template.model_dump(), scattering=room.scattering),)


# ---- 一場搜尋不隨求解變的部分 ----

class SearchPlan(NamedTuple):
    """方案、設定與六類評分常數；還沒切網格、也沒解任何東西。"""

    room: SearchRoom
    settings: MaterialGradientSettings
    table: tuple[LibraryPreset, ...]
    presets: tuple[str | None, ...]
    fixed: dict[str, str]
    allowed: dict[str, tuple[str, ...]]
    expanded: dict[str, tuple[str, ...]]
    designs: tuple[SurfaceDesign, ...]
    six: SixCategoryConstants
    air: PhysicsConstants
    ranges: PorousModelRanges


def _product_tables(capabilities_path: Path) -> tuple[CapabilityTable, DirectivityDefaults]:
    return load_capabilities(capabilities_path), load_directivity_defaults(config_path("directivity_defaults.toml"))


def search_plan(scheme: Scheme, *, settings_path: Path, capabilities_path: Path, purpose: str, max_steps: int | None) -> SearchPlan:
    """方案 → 這一場的設計清單、搜尋設定與六類評分常數。要在雙精度已開的行程裡叫。"""
    capabilities, directivity = _product_tables(capabilities_path)
    scored, pairs, room = checked_room(scheme, capabilities=capabilities, directivity=directivity, purpose=purpose)
    settings, table = skeleton_settings(load_material_gradient_settings(settings_path), room)
    if max_steps is not None:
        settings = with_max_steps(settings, max_steps)
    names = tuple(room.names.values())
    presets = tuple(SKELETON_PRESET if name == room.searched_name else None for name in names)
    fixed = {name: SCHEME_MATERIAL for name in sorted(names) if name != room.searched_name}
    allowed: dict[str, tuple[str, ...]] = {room.searched_name: (SKELETON_FAMILY,)}
    designs, expanded = start_configuration(room.kept, settings, table, presets, mount=MOUNT_ON_WALL, fixed=fixed, caps={}, allowed=allowed)
    air, ranges = construction_environment(density_kg_m3=scheme.scene.density_kg_m3, sound_speed_m_s=scheme.scene.sound_speed_m_s)
    six = build_constants(scored, pair_inputs={key: item[1] for key, item in pairs.items()},
                          quality_targets_path=config_path("quality_targets.toml"))
    return SearchPlan(room, settings, table, presets, fixed, allowed, expanded, designs, six, air, ranges)


# ---- 固定模型與目標函式 ----

class DirectEngine:
    """一間房開好的固定模型：同一場所有求值共用一份網格與矩陣。用完要 :meth:`close`。"""

    def __init__(self, plan: SearchPlan, *, source_version: str, cpu_threads: int) -> None:
        room, axis = plan.room, tuple(float(value) for value in plan.six.fem_frequencies_hz)
        slabs = {key: (room.cuts_m, room.cuts_m[-1]) if key == room.searched else ((), 0.0) for key in room.names}
        self.plan, self.frequencies_hz = plan, axis
        self.geometry: SlabRoomInput = scheme_slab_room(room.scheme, slabs, frequencies_hz=axis, source_version=source_version)
        mesh = slab_room_mesh(self.geometry)
        self.mesh_hash = shell_mesh_hash(mesh.mesh)
        self.fixed: FixedModel = slab_room_model(self.geometry, mesh, names=room.names, density_kg_m3=room.scheme.scene.density_kg_m3)
        self.residual_limit = load_full_solve_settings(config_path("full_solve.toml")).full_solve_max_relative_residual
        self._backend = BackendSettings(backend=SolverBackend.CPU_PYDISO, max_relative_residual=self.residual_limit, cpu_threads=cpu_threads)
        self._solver = DirectSolver()
        self._model_id = self._solver.open_model(self.fixed)
        self._walls = {name: surface_coefficients(named_materials(room.kept)[name], np.asarray(axis), air=plan.air, ranges=plan.ranges).admittance
                       for name in room.names.values()}
        self.score = DirectObjective(plan.six, receivers=self.fixed.receiver_keys)

    @property
    def model_digest(self) -> str:
        """固定模型的摘要（只留 64 個十六進位字）。"""
        return self.fixed.digest.rpartition(":")[2]

    def close(self) -> None:
        self._solver.close()

    def coefficients(self, material: SurfaceMaterial) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """薄層換成 ``material`` 時整條頻軸的係數 ``[F,K]`` 與對流阻率的導數；係數的鍵與次序照固定模型。"""
        plan, name = self.plan, self.plan.room.searched_name
        if not isinstance(material, MountedOnWall) or [layer.thickness_m for layer in wool_and_gap(material)] != [
                layer.thickness_m for layer in wool_and_gap(plan.room.slab)]:
            raise UnsupportedSlabMaterial("這一版直接求解的幾何固定，薄層的厚度與空腔要跟開跑時逐位相同")
        found = slab_coefficients(material, np.asarray(self.frequencies_hz), air=plan.air, ranges=plan.ranges)
        columns = {wall_coefficient(wall): admittance for wall, admittance in self._walls.items()}
        slopes: dict[str, NDArray[np.complex128]] = {}
        for index in range(found.stiffness.shape[1]):
            for kind, values, varied in ((CoefficientKind.STIFFNESS, found.stiffness, found.d_stiffness), (CoefficientKind.MASS, found.mass, found.d_mass)):
                key = slab_coefficient(name, index, kind)
                columns[key], slopes[key] = values[:, index], varied[:, index, 0]
        flat = np.zeros(len(self.frequencies_hz), dtype=np.complex128)
        keys = self.fixed.coefficient_keys
        return np.stack([columns[key] for key in keys], axis=1), np.stack([slopes.get(key, flat) for key in keys], axis=1)

    def sweep(self, coefficients: NDArray[np.complex128], *, rows: Sequence[int] | None = None) -> SweepResult:
        """整條頻軸（或 ``rows`` 那幾個頻點）的聲壓與伴隨導數。"""
        picked = range(len(self.frequencies_hz)) if rows is None else rows
        fixed = self.fixed
        return self._solver.solve(SweepInput(
            model_id=self._model_id, frequencies_hz=tuple(self.frequencies_hz[row] for row in picked), frequency_unit="Hz",
            sources=fixed.source_keys, receivers=fixed.receiver_keys, coefficient_keys=fixed.coefficient_keys,
            coefficient_units=fixed.coefficient_units, coefficients=coefficients[list(picked)], need_derivative=True, backend=self._backend))


class DirectChainObjective:
    """θ → （總分, 六類分項與殘差）與梯度；整條頻軸直接求解。同一個 θ 只解一次，之後直接回上次的數字。

    厚度與空腔的上下界相同（幾何釘死），不是真的變數，那兩格梯度回 0。算不出分數時梯度回非數字，不給假方向。"""

    def __init__(self, engine: DirectEngine, designs: tuple[SurfaceDesign, ...]) -> None:
        plan = engine.plan
        scene = plan.room.scheme.scene
        self._engine, self._designs, self._names = engine, designs, design_names(designs)
        self._pinned = np.concatenate([np.asarray(design.lower) == np.asarray(design.upper) for design in designs])
        self._routes = route_evaluator(four_route_impedances(designs, plan.six, air=plan.air, ranges=plan.ranges), plan.six)
        six = design_scattering(designs, plan.six, scattering_by_wall=scene.scattering_by_wall)
        self._scattering = np.asarray(six.scattering_by_patch, dtype=np.float64)
        self._mask = np.asarray(constant_absorption_mask(design_materials(designs), plan.six.union_frequencies_hz))
        self._solved: dict[bytes, tuple[tuple[jax.Array, SolvedAux], jax.Array]] = {}
        self.solves = 0

    def __call__(self, theta: jax.Array) -> tuple[jax.Array, SolvedAux]:
        return self.aosr_compiled_evaluator(theta)[0]

    def aosr_compiled_evaluator(self, theta: jax.Array) -> tuple[tuple[jax.Array, SolvedAux], jax.Array]:
        """找法那一側認這個名字：一次交回值、分項與梯度。"""
        key = np.asarray(theta, dtype=np.float64).tobytes()
        if key not in self._solved:
            self._solved[key] = self._evaluate(jnp.asarray(theta, dtype=jnp.float64))
        return self._solved[key]

    def _evaluate(self, theta: jax.Array) -> tuple[tuple[jax.Array, SolvedAux], jax.Array]:
        engine = self._engine
        plan = engine.plan
        material = _placed(materials_from_surfaces(self._designs, theta, plan.settings), plan.room)
        coefficients, slopes = engine.coefficients(material)
        found = engine.sweep(coefficients)
        self.solves += 1
        routes, pullback = self._routes(theta)
        state = MaterialState(tuple(plan.room.names.values()), FourRoutes(*routes), self._scattering, self._mask)
        score = engine.score.evaluate(found, state, need_derivative=True)
        note = SolveNote(found.worst_residual, max(found.refinement_steps))
        aux = SolvedAux(score.aux.categories, score.aux.objective_total, score.aux.product_total, note)
        gradient = np.full(len(self._names), np.nan)
        if score.partials is not None:
            varied = np.zeros((*slopes.shape, len(self._names)), dtype=np.complex128)
            varied[:, :, _wool_column(self._names, plan.room)] = slopes
            mapping = ParameterMap(engine.frequencies_hz, engine.fixed.coefficient_keys, self._names, varied,
                                   lambda partials: pullback([np.asarray(part) for part in partials]))
            gradient = np.where(self._pinned, 0.0, score.partials.gradient(mapping).total)
        return (score.aux.objective_total, aux), jnp.asarray(gradient)


def _placed(materials: Mapping[BoundaryKey, SurfaceMaterial | None], room: SearchRoom) -> SurfaceMaterial:
    """這一組設計在可調那一片放的材料。"""
    found = {surface_id(key): material for key, material in materials.items()}[room.searched_name]
    if found is None:
        raise UnsupportedSlabMaterial("可調的那一片沒有材料")
    return found


def _wool_column(names: Sequence[str], room: SearchRoom) -> int:
    """θ 裡哪一格是流阻率。"""
    matches = [index for index, name in enumerate(names)
               if name.startswith(f"{room.searched_name}.") and name.endswith(f".{FLOW_RESISTIVITY_FIELD}")]
    if len(matches) != 1:
        raise UnsupportedSlabMaterial(f"設計變數裡要剛好一格 {room.searched_name} 的流阻率，現在是 {list(names)}")
    return matches[0]


# ---- 開跑時的輸入紀錄 ----

def _identity(plan: SearchPlan, project: DirectProject) -> DirectModel:
    return DirectModel(project.direct_model_digest, project.input_version, project.residual_limit, project.mesh_hash,
                       project.physics_identity, tuple(plan.room.names))


def _header(plan: SearchPlan, project: DirectProject) -> MaterialGradientHeader:
    return header_for(_identity(plan, project), plan.designs, plan.settings, objective_constants=plan.six, table=plan.table,
                      program_fingerprint=project.program_fingerprint)


def _objective_fingerprint(purpose: str) -> str:
    return gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), purpose).fingerprint


def _engine_record(plan: SearchPlan, engine: DirectEngine) -> dict[str, object]:
    """專案檔裡跟固定模型有關的幾格；開跑與接續走同一份，接續時逐格比。"""
    return {"direct_model_digest": engine.model_digest, "mesh_hash": engine.mesh_hash, "residual_limit": engine.residual_limit,
            "slab_cuts": {plan.room.searched_name: plan.room.cuts_m}}


def _start_check(engine: DirectEngine, objective: DirectChainObjective, plan: SearchPlan) -> StartCheck:
    """開跑前拿方案現在的材料試解頭、中、尾三個頻點（聲壓與導數都解）；殘差不過求解那一層就會丟錯。"""
    clock, count = time.perf_counter(), len(engine.frequencies_hz)
    rows = sorted({0, count // 2, count - 1})[:_CHECKED_POINTS]
    found = engine.sweep(engine.coefficients(plan.room.slab)[0], rows=rows)
    return StartCheck(frequencies=len(rows), max_residual=found.worst_residual, max_refinement_steps=max(found.refinement_steps),
                      seconds=time.perf_counter() - clock)


def new_project(scheme_path: Path, content: bytes, *, settings_path: Path, capabilities_path: Path, purpose: str, input_version: str,
                engine_commit: str | None, max_steps: int | None, cpu_threads: int) -> DirectProject:
    """方案檔 → 這一場的 ``project.json``：切網格、組固定模型、試解過才交得出來。不寫任何檔。"""
    scheme = scheme_from_document(json.loads(content))
    plan = search_plan(scheme, settings_path=settings_path, capabilities_path=capabilities_path, purpose=purpose, max_steps=max_steps)
    engine = DirectEngine(plan, source_version=hashlib.sha256(content).hexdigest(), cpu_threads=cpu_threads)
    try:
        check = _start_check(engine, DirectChainObjective(engine, plan.designs), plan)
        record = _engine_record(plan, engine)
    finally:
        engine.close()
    capabilities, directivity = _product_tables(capabilities_path)
    sources, receivers = scheme_points(scheme)
    fields: dict[str, object] = {
        **record, "format_version": DIRECT_PROJECT_VERSION, "solver": "direct", "input_version": input_version,
        # 處理器求解沒有另設修正目標，記收解上限。
        "refinement_target": engine.residual_limit, "start_check": check, "scheme_path": str(scheme_path),
        "scheme_sha256": hashlib.sha256(content).hexdigest(), "presets": plan.presets, "purpose": purpose, "settings_path": str(settings_path),
        "settings_fingerprint": plan.settings.fingerprint, "template_settings_fingerprint": plan.settings.full_fingerprint,
        "objective_settings_fingerprint": _objective_fingerprint(purpose),
        "program_fingerprint": calculation_fingerprint(capabilities_path=capabilities_path), "capabilities_path": str(capabilities_path),
        "physics_identity": physics_identity(capabilities=capabilities, directivity=directivity),
        "source_points": points_hex(sources), "receiver_points": points_hex(receivers),
        "boundary_patches": partition_identity(tuple(plan.room.names)), "engine_commit": engine_commit, "started_at": now_text(), "mount": MOUNT_ON_WALL,
        "fixed_surfaces": plan.fixed, "device": "cpu", "max_steps": max_steps, "allowed_targets": plan.allowed}
    draft = DirectProject.model_construct(None, **{"gradient_id": "0" * 32, **fields})
    return DirectProject.model_validate({**fields, "gradient_id": direct_gradient_id(draft)})


# ---- 接續與終點共用的核對 ----

def check_inputs(project: DirectProject) -> SearchPlan:
    """方案、設定、評分程式都要跟開跑時同一份才往下走；回重建的計畫。只讀，不切網格也不求解。"""
    path, content = Path(project.scheme_path), Path(project.scheme_path).read_bytes()
    if hashlib.sha256(content).hexdigest() != project.scheme_sha256:
        raise ValueError(f"方案檔 {path} 跟開始時不同（scheme_sha256 變了），不接續")
    if calculation_fingerprint(capabilities_path=Path(project.capabilities_path)) != project.program_fingerprint:
        raise ValueError("搜尋用的評分程式跟開始時不同，要從頭重跑")
    if _objective_fingerprint(project.purpose) != project.objective_settings_fingerprint:
        raise ValueError("評分的目標設定跟開始時不同，要從頭重跑")
    plan = search_plan(scheme_from_document(json.loads(content)), settings_path=Path(project.settings_path),
                       capabilities_path=Path(project.capabilities_path), purpose=project.purpose, max_steps=project.max_steps)
    if plan.settings.fingerprint != project.settings_fingerprint:
        raise ValueError("搜尋設定跟開始時不同（設定指紋變了），不接續")
    if plan.settings.full_fingerprint != project.template_settings_fingerprint:
        raise ValueError("換樣板設定跟開始時不同，要從頭重跑")
    if (plan.presets, plan.fixed, plan.allowed) != (project.presets, project.fixed_surfaces, project.allowed_targets):
        raise ValueError("每一片的做法跟開始時不同，不接續")
    return plan


@contextmanager
def opened_problem(project: DirectProject, *, cpu_threads: int) -> Iterator[GradientProblem]:
    """核過輸入、重建固定模型，交出搜尋要的整包；離開時放掉分解資源。模型跟專案檔記的不同就拒收。"""
    plan = check_inputs(project)
    engine = DirectEngine(plan, source_version=project.scheme_sha256, cpu_threads=cpu_threads)
    try:
        record = project.model_dump()
        if changed := [name for name, value in _engine_record(plan, engine).items() if record[name] != value]:
            raise ValueError(f"固定模型跟開始時不同（{'、'.join(changed)}），不接續")
        objective = DirectChainObjective(engine, plan.designs)

        def objective_for(designs: tuple[SurfaceDesign, ...]) -> DirectChainObjective:
            return objective if designs == plan.designs else DirectChainObjective(engine, designs)

        context = TemplateContext(plan.settings, plan.table, named_materials(plan.room.kept), objective_for, MOUNT_ON_WALL, plan.fixed,
                                  allowed=plan.expanded)
        yield GradientProblem(plan.designs, plan.settings, objective, _header(plan, project), plan.room.kept, context, project.gradient_id)
    finally:
        engine.close()


def run_search(folder: Path, *, cpu_threads: int, should_stop: StopCheck | None) -> GradientResult:
    """從頭跑一場。"""
    with opened_problem(read_direct_project(folder), cpu_threads=cpu_threads) as problem:
        return start_search(folder, problem, should_stop=should_stop)


def resume_search(folder: Path, *, cpu_threads: int, should_stop: StopCheck | None) -> GradientResult:
    """接著跑：兩本帳寫到哪就從哪接。"""
    with opened_problem(read_direct_project(folder), cpu_threads=cpu_threads) as problem:
        return continue_search(folder, problem, should_stop=should_stop)


# ---- 終點要的兩份方案 ----

class FinalSchemes(NamedTuple):
    """搜尋選定的那一份方案，與開跑時的原方案；兩份用同一個評分用途。"""

    project: DirectProject
    result: GradientResult
    chosen: Scheme
    original: Scheme


def final_schemes(folder: Path) -> FinalSchemes:
    """從兩本帳重建結果、跟 ``result.json`` 整份相同才收，再照它寫回方案。只讀，不求解。"""
    project, result = read_direct_project(folder), read_result(folder)
    plan = check_inputs(project)
    header = _header(plan, project)
    template_header = template_header_for(header, plan.settings, plan.room.kept, base_ledger_sha256=file_sha256(folder / LEDGER_FILE),
                                          allowed=plan.expanded, table=plan.table)
    rebuilt = result_from_ledger(folder, plan.settings, plan.room.kept, gradient_id=project.gradient_id, expected_header=header,
                                 expected_template_header=template_header, table=plan.table)
    if rebuilt != result:
        raise ValueError(f"{RESULT_FILE} 跟帳本對不上：結果檔要由帳本重建，先把搜尋跑完再跑終點")
    designs = final_designs([(spec.surface_id, spec.preset_id) for spec in result.surfaces], plan.settings, plan.room.kept,
                            mount=MOUNT_ON_WALL, fixed_surfaces=plan.fixed, table=plan.table)
    theta = np.asarray([float.fromhex(value) for value in result.theta_hex], dtype=np.float64)
    scheme = plan.room.scheme
    scattering = {designs[index].surface_id: item for index, item in design_scattering_overrides(designs).items()}
    scene = scene_with_materials(scheme.scene, materials_from_surfaces(designs, theta, plan.settings), scattering=scattering)
    return FinalSchemes(project, result, exported_scheme(scheme, scene, project.gradient_id, purpose=project.purpose),
                        scheme.model_copy(update={"purpose": project.purpose}))
