"""直接求解的一次材料搜尋：設定翻成固定模型、θ 的目標函式、開跑前檢與輸入紀錄、開始與接續（#2208 M2）。

**怎麼算**　方案與每一片換得到的材料（:mod:`aosr.gradient.direct_plan`）→ 切面（:mod:`aosr.gradient.direct_cuts`）→
``SlabRoomInput.v1`` → 網格 → ``FixedModel.v1``（一場只做一次，可以從快取拿）；θ → 薄層係數 → 整條頻軸直接求解（聲壓與伴隨
導數）→ 六類評分與對 θ 的左右斜率。找法、帳本與結果檔都用搜尋那一套（:mod:`aosr.gradient.search_steps`），這裡只交目標函式。

**裝置**　明選處理器才走處理器；顯卡壞了、忙著或看不到就停，不改用別的裝置。顯卡那一條整次求值（求解加評分）拿著整張卡的
外鎖；材料四路阻抗用單精度，聲壓與六類評分一律雙精度——跟開跑前第 5 項核的是同一條。

**不能連續調的格**　板材、會讓布離開切面的厚度、只能整塊換的成品：那幾格的值照常進材料，梯度當零，只有換規格、換材料種類會動它們。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.construction_environment import construction_environment
from aosr.config.full_solve import load_full_solve_settings
from aosr.config.material_gradient import EXTRA_LABELS, WOOL_FIELDS
from aosr.config.paths import config_path
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.patch_keys import SlabRoomInput, named_materials, partition_identity, patch_key, points_hex, surface_id
from aosr.geometry.slab_room_mesh import SlabMeshRules, build_slab_room_topology, zone_cuts, zone_key
from aosr.gradient.descent import (
    KinkedObjective, SearchStopped, SolvedAux, SolveNote, StopCheck, baseline_theta, depth_limits, descent_start, design_bounds, design_names,
)
from aosr.gradient.direct_cache import HeldModel, ManagedRoot, cache_key, hold_fixed_model
from aosr.gradient.direct_checks import StartCheck as FullStartCheck
from aosr.gradient.direct_checks import (
    GradientQuestion, RoomScorer, SizeSlopes, StartJob, StartSweep, gradient_question, require_start_check, run_start_checks, sample_frequencies,
)
from aosr.gradient.direct_cuts import layers_at, wall_cuts
from aosr.gradient.direct_objective import DirectScore, FourRoutes, MaterialState
from aosr.gradient.direct_plan import SearchInputs, SearchSetup, planned, reachable_targets
from aosr.gradient.direct_reach import MaterialReach, scheme_reach
from aosr.gradient.export_materials import checked_design_identity, materials_from_surfaces
from aosr.gradient.extra_depth import DepthSpan, InterfaceSlopes, KinkedGradient
from aosr.gradient.fixed_surfaces import ranged_starts
from aosr.gradient.folder_files import LEDGER_FILE, PREFLIGHT_FILE, RESULT_FILE
from aosr.gradient.gpu import Device
from aosr.gradient.impedance_angles import (
    Pullback, design_materials, design_scattering, design_scattering_overrides,
)
from aosr.gradient.material_gradient_ledger import DirectModel, MaterialGradientHeader, header_for
from aosr.gradient.result_documents import (
    DIRECT_PROJECT_VERSION, DirectProject, GradientResult, StartCheck, StartRequest, direct_gradient_id, file_sha256, now_text,
    read_direct_project, read_result,
)
from aosr.gradient.search_steps import (
    GradientProblem, continue_search, final_designs, result_from_ledger, start_search, template_header_for,
)
from aosr.gradient.surface_design import SurfaceDesign, design_template_material
from aosr.gradient.template_rounds import TemplateContext
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.search_library import SNAPSHOT_FILE
from aosr.materials.slab_coefficients import DepthWindow, SlabCoefficients, SlabDesign, SlabLayout, SweepCoefficients, frozen_variables
from aosr.physics.direct_api import (
    BackendSettings, DirectSolver, FixedModel, SolverBackend, SweepInput, SweepResult, formal_gpu_factor, slab_room_model, try_gpu_factor,
)
from aosr.reporting.calculation_fingerprint import calculation_fingerprint
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.reporting.scheme_coordinates import (
    exported_scheme, scene_with_materials, scheme_corner_scattering, scheme_points, scheme_slab_room,
)
from aosr.scoring.gradient_objective_settings import gradient_objective_settings
from aosr.scoring.six_category_jax import SixCategoryConstants, build_constants, constant_absorption_mask

# 不能連續調的格換一組值就是另一份材料；同一組設計留最近幾份，來回換規格時不必重編導數。
_KEPT_MATERIALS: Final = 4
# 牆的名字照方案輸入頁那一排；這一側不知道哪一面是前牆，不改叫前後左右。
_WALL_WORDS: Final = {
    "floor": "地板", "ceiling": "天花", "x0": "x 起點牆", "xL": "x 終點牆", "y0": "y 起點牆", "yL": "y 終點牆",
    "front_left": "左前斜牆", "front_right": "右前斜牆", "back_left": "左後斜牆", "back_right": "右後斜牆"}

type Lease = Callable[[], AbstractContextManager[None]]


# ---- 一場搜尋不隨求解變的部分 ----

class SearchPlan(NamedTuple):
    """設定、切面、六類評分常數與空氣；還沒切網格、也沒解任何東西。``geometry``、``rules`` 就是交給網格那一支的輸入。"""

    setup: SearchSetup
    geometry: SlabRoomInput
    rules: SlabMeshRules
    six: SixCategoryConstants
    air: PhysicsConstants
    ranges: PorousModelRanges

    @property
    def designs(self) -> tuple[SurfaceDesign, ...]:
        return self.setup.designs

    @property
    def cuts_m(self) -> dict[str, tuple[float, ...]]:
        """每一片真的切在哪裡（面片代號 → 離牆公尺）；沒有薄層的片不在裡面。"""
        return {surface_id(item.patch_key): item.cuts_m for item in zone_cuts(self.geometry, self.rules)}

    @property
    def zones(self) -> dict[str, str]:
        """面片代號 → 薄層那一側的區名；整塊落在切角外的片在房間裡沒有牆，不在裡面。"""
        return {surface_id(patch.key): zone_key(patch.key) for patch in self.geometry.patches if patch.layer is not None}

    def reach(self) -> MaterialReach:
        """每一片換得到的全部材料，第 2、3 項前檢拿它核。"""
        setup = self.setup
        return scheme_reach(setup.room.scheme, kept=named_materials(setup.room.kept), materials=setup.materials, starts=setup.starts,
                            allowed=reachable_targets(setup), caps_m={name: cap for name, cap in setup.caps.items() if name in setup.starts},
                            frequencies_hz=self.geometry.frequencies_hz, mount=setup.mount,
                            ranges={name: item for name, item in setup.ranges.items() if name in setup.starts}, placed=setup.placed)


def search_plan(scheme: Scheme, inputs: SearchInputs, *, source_version: str) -> SearchPlan:
    """方案與輸入 → 這一場的計畫。要在雙精度已開的行程裡叫；``source_version`` 是方案檔的摘要。"""
    setup = planned(scheme, inputs)
    cuts, scene = wall_cuts(setup), setup.room.scheme.scene
    air, ranges = construction_environment(density_kg_m3=scene.density_kg_m3, sound_speed_m_s=scene.sound_speed_m_s)
    six = build_constants(setup.room.scored, pair_inputs={key: item[1] for key, item in setup.room.pairs.items()},
                          quality_targets_path=config_path("quality_targets.toml"))
    geometry = scheme_slab_room(setup.room.scheme, cuts.slabs, frequencies_hz=tuple(float(value) for value in six.fem_frequencies_hz),
                                source_version=source_version)
    return SearchPlan(setup, geometry, SlabMeshRules(cloth_zones=cuts.cloth, cavity_zones=cuts.cavity), six, air, ranges)


def _build(plan: SearchPlan) -> FixedModel:
    topology = build_slab_room_topology(plan.geometry, plan.rules)
    return slab_room_model(plan.geometry, topology, density_kg_m3=plan.air.air_density_kg_m3)


# ---- 裝置 ----

@dataclass(frozen=True, eq=False)
class Compute:
    """這一場用什麼算：處理器那一套（顯卡工作拿它當對照）、顯卡那一套、整張卡的外鎖。"""

    device: Device
    cpu: BackendSettings
    gpu: BackendSettings | None
    lease: Lease

    @property
    def backend(self) -> BackendSettings:
        return self.cpu if self.gpu is None else self.gpu

    @property
    def residual_limit(self) -> float:
        return self.backend.max_relative_residual

    @property
    def refinement_target(self) -> float:
        """處理器求解沒有另設修正目標，記收解上限。"""
        return self.backend.refinement_target or self.residual_limit


def cpu_compute(threads: int) -> Compute:
    limit = load_full_solve_settings(config_path("full_solve.toml")).full_solve_max_relative_residual
    return Compute("cpu", BackendSettings(backend=SolverBackend.CPU_PYDISO, max_relative_residual=limit, cpu_threads=threads), None, nullcontext)


def gpu_compute(threads: int, *, should_stop: StopCheck | None) -> Compute:
    """真的顯卡：先問出是哪一張、試分解一題，再把整張卡的外鎖包成每一次求值用一次的樣子。等卡時按停止會停。"""
    from aosr.reporting import gpu_lease
    from aosr.reporting.fem_devices import current_gpu_target

    cpu, card = cpu_compute(threads).cpu, gpu_lease.physical_card()

    @contextmanager
    def lease() -> Iterator[None]:
        try:
            with gpu_lease.whole_card(card, should_stop=should_stop):
                yield
        except gpu_lease.LeaseStopped as error:
            raise SearchStopped(str(error)) from error

    with lease():
        try_gpu_factor()
    gpu = BackendSettings(backend=SolverBackend.GPU_CUDSS, max_relative_residual=cpu.max_relative_residual, factor_factory=formal_gpu_factor(),
                          refinement_target=current_gpu_target())
    return Compute("gpu", cpu, gpu, lease)


# ---- 目標函式 ----

class DirectEngine:
    """一間房開好的固定模型：同一場所有求值共用一份網格、矩陣，與逐片阻抗、六類評分的編譯（``scorer``）。用完要 :meth:`close`。

    ``solved`` 是解過的點；開跑前第 5 項已經把起點整條頻軸解好的，先放著求解結果，第一次問到那一點才評分。"""

    def __init__(self, plan: SearchPlan, held: HeldModel, solver: DirectSolver, model_id: str, compute: Compute,
                 scorer: Callable[[FixedModel], RoomScorer] | None = None) -> None:
        self.plan, self.compute, self.fixed = plan, compute, held.model
        self.frequencies_hz = plan.geometry.frequencies_hz
        self._held, self._solver, self._model_id = held, solver, model_id
        self.solved: dict[tuple[tuple[SurfaceDesign, ...], bytes], _Solved | StartSweep] = {}
        self.layout = slab_layout(plan, held.model)
        self.scorer = room_scorer(plan, held.model, compute.device) if scorer is None else scorer(held.model)

    @property
    def model_digest(self) -> str:
        """固定模型的摘要（只留 64 個十六進位字）。"""
        return self.fixed.digest.rpartition(":")[2]

    @property
    def mesh_hash(self) -> str:
        """網格節點與四面體的摘要；從固定模型讀，快取命中時不必重切。"""
        content = hashlib.sha256()
        for array in (self.fixed.mesh_points, self.fixed.mesh_cells):
            content.update(f"{array.dtype.str}{array.shape}".encode() + array.tobytes())
        return content.hexdigest()

    def close(self) -> None:
        self._solver.close()
        self._held.close()

    def sweep(self, coefficients: NDArray[np.complex128], *, need_derivative: bool, active: NDArray[np.bool_] | None = None) -> SweepResult:
        """整條頻軸的聲壓；要斜率時連伴隨導數一起解，``active`` 是只算哪幾個係數的導數（不給就是全部）。"""
        fixed = self.fixed
        return self._solver.solve(SweepInput(
            model_id=self._model_id, frequencies_hz=self.frequencies_hz, frequency_unit="Hz", sources=fixed.source_keys,
            receivers=fixed.receiver_keys, coefficient_keys=fixed.coefficient_keys, coefficient_units=fixed.coefficient_units,
            coefficients=coefficients, need_derivative=need_derivative, backend=self.compute.backend, active_coefficients=active))


def room_scorer(plan: SearchPlan, fixed: FixedModel, device: Device) -> RoomScorer:
    """這一場的評分編譯：顯卡工作的材料四路阻抗用單精度，六類評分一律雙精度。"""
    return RoomScorer(plan.six, receivers=fixed.receiver_keys, air=plan.air, ranges=plan.ranges, single_precision=device == "gpu")


def slab_layout(plan: SearchPlan, fixed: FixedModel) -> SlabLayout:
    """每一區切在哪裡、要哪些係數；沒有薄層的牆、整面固定的斜牆也各是一區。"""
    cuts = {item.zone_key: item.cuts_m for item in zone_cuts(plan.geometry, plan.rules)}
    return SlabLayout({zone: cuts.get(zone, ()) for zone in (*plan.zones.values(), *plan.geometry.fixed_layers)}, fixed.coefficient_keys)


class _Zones(NamedTuple):
    """一組設計在固定版面上的材料：係數那一支，與它每一格參數排在 θ 的第幾格。"""

    coefficients: SlabCoefficients
    columns: tuple[int, ...]


def size_words(designs: Sequence[SurfaceDesign]) -> tuple[str, ...]:
    """θ 每一格給人看的名字，次序同 :func:`~aosr.gradient.descent.design_names`：哪一面、哪一區、哪一個尺寸，不寫代號。"""
    found = []
    for design in designs:
        surface, zone = patch_key(design.surface_id)
        where = _WALL_WORDS[surface.wall_name()] + (f"（{zone} 區）" if zone else "")
        for name in design.variables:
            layer, _, field = name.removeprefix("layer").partition(".")
            what = ("棉厚" if name == design.thickness_variable else "空腔" if name == design.cavity_variable
                    else "棉的流阻率" if field in WOOL_FIELDS else f"第 {layer} 層的{EXTRA_LABELS[field]}")
            found.append(f"{where}的{what}")
    return tuple(found)


def _locked(designs: Sequence[SurfaceDesign]) -> NDArray[np.bool_]:
    """θ 每一格的上下界是不是設成相同：那幾格這一場不准動，搜尋的斜率當零，開跑前的梯度也不比它。"""
    return np.concatenate([np.asarray(design.lower) == np.asarray(design.upper) for design in designs] or [np.zeros(0, dtype=bool)])


class DirectMaterials:
    """一組設計：θ → 薄層係數。不能連續調的那幾格先把值寫進材料，剩下的才是參數。"""

    def __init__(self, plan: SearchPlan, layout: SlabLayout, designs: tuple[SurfaceDesign, ...]) -> None:
        self._plan, self._layout, self._designs = plan, layout, designs
        self.names, self.words, self._locked = design_names(designs), size_words(designs), _locked(designs)
        self.frozen: dict[int, str] = {}
        offset = 0
        self._offsets = []
        for design in designs:
            template = design_template_material(design)
            if template is not None:
                stuck = frozen_variables(template, design.variables)
                self.frozen |= {offset + index: stuck[name] for index, name in enumerate(design.variables) if name in stuck}
            self._offsets.append(offset)
            offset += len(design.variables)
        self._made: OrderedDict[tuple[float, ...], _Zones] = OrderedDict()

    def evaluate(self, theta: NDArray[np.float64], *, derivative: bool) -> tuple[SweepCoefficients, tuple[int, ...]]:
        """這一點的係數，與係數那一支每一格參數在 θ 的位置。"""
        zones = self._zones(theta)
        return zones.coefficients.evaluate([float(theta[column]) for column in zones.columns], derivative=derivative), zones.columns

    def slopes(self, theta: NDArray[np.float64], rows: Sequence[int]) -> SizeSlopes:
        """這一點、這幾個頻點上每一個能連續調的尺寸，往大往小兩側都給；不能連續調的、上下界相同的格不在裡面。"""
        found, columns = self.evaluate(theta, derivative=True)
        moving = [place for place, column in enumerate(columns) if not self._locked[column]]
        larger, smaller = (found.dc_dtheta(side)[list(rows)][:, :, moving] for side in ("right", "left"))
        return SizeSlopes(tuple(self.words[columns[place]] for place in moving), larger, smaller)

    def _zones(self, theta: NDArray[np.float64]) -> _Zones:
        key = tuple(float(theta[column]) for column in self.frozen)
        if key not in self._made:
            self._made[key] = self._make(theta)
        self._made.move_to_end(key)
        while len(self._made) > _KEPT_MATERIALS:
            self._made.popitem(last=False)
        return self._made[key]

    def _make(self, theta: NDArray[np.float64]) -> _Zones:
        plan, made, columns = self._plan, dict[str, SlabDesign](), list[int]()
        for design, offset in zip(self._designs, self._offsets, strict=True):
            zone = plan.zones.get(design.surface_id)
            if zone is None:
                continue
            places = {name: offset + index for index, name in enumerate(design.variables)}
            free = tuple(name for name, place in places.items() if place not in self.frozen)
            stuck = {name: float(theta[place]) for name, place in places.items() if place in self.frozen}
            made[zone] = SlabDesign(_material(design, stuck), design.surface_id, free)
            columns += [places[name] for name in free]
        scene_plan = plan.setup.room.scheme.scene.plan
        whole = {} if scene_plan is None else {str(name): item for name, item in (scene_plan.corner_materials or {}).items()}
        made |= {corner: SlabDesign(whole[corner].material, corner) for corner in plan.geometry.fixed_layers}
        return _Zones(SlabCoefficients(self._layout, made, plan.geometry.frequencies_hz, air=plan.air, ranges=plan.ranges), tuple(columns))


def _material(design: SurfaceDesign, stuck: Mapping[str, float]) -> SurfaceMaterial:
    """這一片的材料；不能連續調的格換成現在的值。"""
    template = design_template_material(design)
    if template is None:
        if design.kept_material is None:
            raise ValueError(f"{design.surface_id} 沒有材料：不貼的片要帶方案原本的牆")
        return design.kept_material
    return template.model_copy(update={"layers": layers_at(design, stuck)}) if stuck else template


class _Looks(NamedTuple):
    """一組設計評分時另外要的兩張表：散射與實測遮罩。"""

    scattering: NDArray[np.float64]
    constant_material: NDArray[np.bool_]


def _looks(plan: SearchPlan, designs: tuple[SurfaceDesign, ...]) -> _Looks:
    """換過材料的片用新材料的散射，沒帶就退回場景那面牆；斜牆分區跟它的側牆走。"""
    scheme = plan.setup.room.scheme
    corners = scheme_corner_scattering(scheme)
    six = design_scattering(designs, plan.six, scattering_by_wall=scheme.scene.scattering_by_wall, corner_walls=corners.walls,
                            inherited_corners=corners.inherited)
    return _Looks(np.asarray(six.scattering_by_patch, dtype=np.float64),
                  np.asarray(constant_absorption_mask(design_materials(designs), plan.six.union_frequencies_hz)))


class _Solved(NamedTuple):
    score: tuple[jax.Array, SolvedAux]
    slope: KinkedGradient | None


def _with_slope(first: _Solved, again: _Solved) -> _Solved:
    """分數用先算的，斜率用後算的；殘差與修正步數記兩次裡較差的。"""
    value, aux = first.score
    notes = aux.solve, again.score[1].solve
    worst = SolveNote(max(note.max_residual for note in notes), max(note.refinement_steps for note in notes))
    return _Solved((value, aux._replace(solve=worst)), again.slope)


class DirectChainObjective:
    """θ → （總分, 六類分項與殘差），要的話連左右斜率；整條頻軸直接求解。

    同一間房同一組設計的同一個 θ 只解一次，換一個物件來問也一樣；先只算過分數、後來才要斜率的那一點再解一次，分數仍是先算的
    那一個（顯卡一次解幾個右側不同，末位就會不同，帳本裡同一點不能有兩個分數）。算不出分數時斜率是非數字，不給假方向。
    上下界相同、不能連續調、離切面太近被釘住的格，斜率是零。"""

    def __init__(self, engine: DirectEngine, designs: tuple[SurfaceDesign, ...]) -> None:
        plan, self.engine, self.designs = engine.plan, engine, designs
        self.materials = DirectMaterials(plan, engine.layout, designs)
        self._still = _locked(designs)
        self._still[list(self.materials.frozen)] = True
        self._routes = engine.scorer.routes.of(designs)
        self._looks = _looks(plan, designs)
        self.solves = 0

    def kinked(self) -> KinkedObjective:
        """找法認的樣子：一支連斜率、一支只算分數。"""
        return KinkedObjective(self.evaluate, self.value)

    def value(self, theta: NDArray[np.float32] | NDArray[np.float64]) -> tuple[jax.Array, SolvedAux]:
        return self._at(theta, need=False).score

    def evaluate(self, theta: NDArray[np.float32] | NDArray[np.float64]) -> tuple[tuple[jax.Array, SolvedAux], KinkedGradient]:
        found = self._at(theta, need=True)
        assert found.slope is not None
        return found.score, found.slope

    def _at(self, theta: NDArray[np.float32] | NDArray[np.float64], *, need: bool) -> _Solved:
        values, solved = np.asarray(theta, dtype=np.float64), self.engine.solved
        key = self.designs, values.tobytes()
        found = solved.get(key)
        if isinstance(found, StartSweep):
            with self.engine.compute.lease():
                found = solved[key] = self._from_start(values, found)
        if found is None or (need and found.slope is None):
            with self.engine.compute.lease():
                again = self._solve(values, need=need)
            found = solved[key] = again if found is None else _with_slope(found, again)
        return found

    def _solve(self, theta: NDArray[np.float64], *, need: bool) -> _Solved:
        engine = self.engine
        coefficients, columns = self.materials.evaluate(theta, derivative=need)
        # 只算這一點真的會動的係數；每一點重看一次，換樣板、換材料之後會動的就不同，不沿用起點那一份。
        found = engine.sweep(coefficients.coefficients, need_derivative=need, active=coefficients.moving_coefficients if need else None)
        self.solves += 1
        return self._scored(theta, found, coefficients, columns, need=need)

    def _from_start(self, theta: NDArray[np.float64], start: StartSweep) -> _Solved:
        """起點在開跑前第 5 項已經整條頻軸解過（連伴隨）：只評分，不再解。送進去的係數與算了哪幾個導數要跟這裡會送的逐位相同。"""
        coefficients, columns = self.materials.evaluate(theta, derivative=True)
        derivatives = start.sweep.active_derivatives
        if (start.coefficients.tobytes() != coefficients.coefficients.tobytes() or derivatives is None
                or not np.array_equal(derivatives.mask, coefficients.moving_coefficients)):
            raise ValueError("開跑前解好的起點跟搜尋第 0 步要解的不是同一題，不沿用")
        return self._scored(theta, start.sweep, coefficients, columns, need=True)

    def _scored(self, theta: NDArray[np.float64], found: SweepResult, coefficients: SweepCoefficients, columns: tuple[int, ...], *,
                need: bool) -> _Solved:
        with jax.default_matmul_precision("highest"):
            routes, pullback = self._routes(theta, need=need)
            state = MaterialState(tuple(design.surface_id for design in self.designs), FourRoutes(*routes), *self._looks)
            score = self.engine.scorer.objective.evaluate(found, state, need_derivative=need)
            slope = None if pullback is None else self._slope(score, coefficients, columns, pullback)
        note = SolveNote(found.worst_residual, max(found.refinement_steps))
        aux = SolvedAux(score.aux.categories, score.aux.objective_total, score.aux.product_total, note)
        return _Solved((score.aux.objective_total, aux), slope)

    def _slope(self, score: DirectScore, coefficients: SweepCoefficients, columns: tuple[int, ...],
               pullback: Pullback) -> KinkedGradient:
        """兩條路加起來：係數那一條分成平滑的與材料面左右各一格，阻抗那一條都是平滑的。

        係數那一支算出的總深範圍（``depth_windows``）與不准連續動的格一起交出去，找法每一次試走都守。"""
        size = len(self._still)
        if score.partials is None:
            return KinkedGradient(np.full(size, np.nan))
        direct = np.asarray(pullback([np.asarray(part) for part in score.partials.d_routes]), dtype=np.float64).copy()
        parts = coefficients.contributions(score.partials.for_slopes(coefficients.moving_coefficients))
        np.add.at(direct, np.asarray(columns, dtype=np.int64), parts.direct)
        held = {column for column, name in zip(columns, coefficients.parameter_keys, strict=True) if name in coefficients.held_parameters}
        direct[self._still | np.isin(np.arange(size), sorted(held))] = 0.0
        return KinkedGradient(direct, tuple(
            InterfaceSlopes(item.name, tuple((columns[place], weight) for place, weight in item.mapping), item.cuts_m, item.slopes, item.offset_m)
            for item in parts.interfaces), tuple(_span(window, coefficients, columns) for window in coefficients.depth_windows),
            tuple(int(index) for index in np.flatnonzero(self._still)))


def _span(window: DepthWindow, coefficients: SweepCoefficients, columns: tuple[int, ...]) -> DepthSpan:
    """一區的總深範圍改寫成 θ 的格號；不在參數裡的層（不調的、不能連續調的）算進 ``offset_m``。"""
    own = [coefficients.parameter_keys.index(item.key) for item in window.parameter_limits]
    return DepthSpan(window.zone, tuple(columns[place] for place in own),
                     window.depth_m - math.fsum(coefficients.theta[place] for place in own), window.low_m, window.high_m)


def start_theta(setup: SearchSetup) -> NDArray[np.float64]:
    """起跑那一點：樣板的尺寸，有可調範圍的投影進範圍，再收進上下界與總深上限（跟找法起步同一把）。"""
    designs = setup.designs
    ranged = ranged_starts(designs, setup.ranges)
    return np.asarray(descent_start(baseline_theta(designs, ranged), design_bounds(designs), depth_limits(designs)), dtype=np.float64)


# ---- 開跑時的輸入紀錄 ----

def _identity(plan: SearchPlan, project: DirectProject) -> DirectModel:
    return DirectModel(project.direct_model_digest, project.input_version, project.residual_limit, project.mesh_hash,
                       project.physics_identity, tuple(plan.setup.room.names))


def _header(plan: SearchPlan, project: DirectProject) -> MaterialGradientHeader:
    setup = plan.setup
    return header_for(_identity(plan, project), setup.designs, setup.settings, objective_constants=plan.six, table=setup.table,
                      ties=setup.ties, ranges=setup.ranges, program_fingerprint=project.program_fingerprint)


def _objective_fingerprint(purpose: str) -> str:
    return gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), purpose).fingerprint


def _engine_record(plan: SearchPlan, engine: DirectEngine) -> dict[str, object]:
    """專案檔裡跟固定模型有關的幾格；開跑與接續走同一份，接續時逐格比。"""
    return {"direct_model_digest": engine.model_digest, "mesh_hash": engine.mesh_hash, "residual_limit": engine.compute.residual_limit,
            "refinement_target": engine.compute.refinement_target, "slab_cuts": plan.cuts_m}


def _short_check(check: FullStartCheck, seconds: float) -> StartCheck:
    """完整證據（:data:`PREFLIGHT_FILE`）裡抽出專案檔記的那一格。"""
    found = check.cpu_verification or check.checks[3].values
    comparison = cast("dict[str, list[float]]", found.get("comparison") or found)
    return StartCheck(frequencies=len(comparison["frequencies_hz"]), max_residual=cast(float, found.get("gpu_worst_residual", found.get("worst_residual"))),
                      max_refinement_steps=cast(int, found["refinement_steps"]), seconds=seconds)


def _settings_seen(setup: SearchSetup, purpose: str) -> tuple[tuple[str, str], ...]:
    return ("search", setup.settings.full_fingerprint), ("objective", _objective_fingerprint(purpose))


class Prepared(NamedTuple):
    """六項前檢都過的一場：專案檔、完整證據，與前檢時開好、接著就拿來搜尋的那個模型。"""

    project: DirectProject
    check: FullStartCheck
    engine: DirectEngine


def once[T](make: Callable[[FixedModel], T]) -> Callable[[FixedModel], T]:
    """同一場只有一個固定模型：第一次問到才建，之後都交同一份（前檢各項與搜尋不各編各的）。"""
    made: list[T] = []

    def get(fixed: FixedModel) -> T:
        if not made:
            made.append(make(fixed))
        return made[0]

    return get


@contextmanager
def prepared(request: StartRequest, compute: Compute, *, root: Path, on_step: Callable[[int], None]) -> Iterator[Prepared]:
    """開跑請求 → 前檢過了的一場；離開時放掉分解資源與快取的使用登記。任何一項不過都不會有專案檔。``root`` 是搜尋資料夾要放的地方。"""
    if request.physics_identity is None:
        raise ValueError("開跑請求沒帶正式 04 的物理身分：搜完接不到 04，不開跑")
    content, clock = Path(request.scheme_path).read_bytes(), time.perf_counter()
    source, program = hashlib.sha256(content).hexdigest(), calculation_fingerprint(capabilities_path=Path(request.capabilities_path))
    plan = search_plan(scheme_from_document(json.loads(content)), request, source_version=source)
    theta, solver, looks = start_theta(plan.setup), DirectSolver(), _looks(plan, plan.designs)

    @once
    def materials(fixed: FixedModel) -> DirectMaterials:
        return DirectMaterials(plan, slab_layout(plan, fixed), plan.designs)

    @once
    def scorer(fixed: FixedModel) -> RoomScorer:
        return room_scorer(plan, fixed, compute.device)

    def moving(fixed: FixedModel) -> NDArray[np.bool_]:
        return materials(fixed).evaluate(theta, derivative=True)[0].moving_coefficients

    def coefficients(fixed: FixedModel) -> NDArray[np.complex128]:
        return materials(fixed).evaluate(theta, derivative=False)[0].coefficients

    def slopes(fixed: FixedModel, rows: Sequence[int]) -> SizeSlopes:
        return materials(fixed).slopes(theta, rows)

    job = StartJob(
        device=compute.device, room=plan.geometry, rules=plan.rules, reach=plan.reach(), density_kg_m3=plan.air.air_density_kg_m3,
        program_fingerprint=program, settings=_settings_seen(plan.setup, request.purpose), constants=plan.six, designs=plan.designs,
        theta=tuple(theta.tolist()), coefficients=coefficients, slopes=slopes, scattering=looks.scattering,
        constant_material=looks.constant_material, cpu=compute.cpu, gpu=compute.gpu, moving=moving, scorer=scorer)
    cache = None if request.model_cache is None else ManagedRoot(Path(request.model_cache), request.may_clean_cache)
    try:
        found = run_start_checks(job, build=lambda: _build(plan), root=cache, solver=solver, lease=compute.lease, on_step=on_step)
        engine = DirectEngine(plan, found.held, solver, found.model_id, compute, scorer)
        if found.start is not None:
            engine.solved[plan.designs, theta.tobytes()] = found.start
        try:
            project = _project(request, plan, engine, root=root, source=source, program=program,
                               check=_short_check(found.check, time.perf_counter() - clock))
            yield Prepared(project, found.check, engine)
        finally:
            engine.close()
    finally:
        solver.close()


# 開跑請求裡專案檔另外記、或不記的幾格。
_NOT_IN_PROJECT: Final = frozenset(("format_version", "settings_fingerprint", "materials_path", "model_cache", "may_clean_cache"))


def _project(request: StartRequest, plan: SearchPlan, engine: DirectEngine, *, root: Path, source: str, program: str,
             check: StartCheck) -> DirectProject:
    sources, receivers = scheme_points(plan.setup.room.scheme)
    fields: dict[str, object] = {
        **{name: getattr(request, name) for name in type(request).model_fields if name not in _NOT_IN_PROJECT},
        **_engine_record(plan, engine), "format_version": DIRECT_PROJECT_VERSION, "solver": "direct", "start_check": check, "scheme_sha256": source,
        "settings_fingerprint": plan.setup.settings.fingerprint, "template_settings_fingerprint": plan.setup.settings.full_fingerprint,
        "objective_settings_fingerprint": _objective_fingerprint(request.purpose), "program_fingerprint": program,
        "source_points": points_hex(sources), "receiver_points": points_hex(receivers),
        "boundary_patches": partition_identity(tuple(plan.setup.room.names)), "started_at": now_text()}
    draft = DirectProject.model_construct(None, **{"gradient_id": "0" * 32, **fields, "materials_path": None})
    name = direct_gradient_id(draft)
    snapshot = None if request.materials_path is None else str(root / name / SNAPSHOT_FILE)
    return DirectProject.model_validate({**fields, "gradient_id": name, "materials_path": snapshot})


# ---- 接續與終點共用的核對 ----

def check_inputs(project: DirectProject) -> SearchPlan:
    """方案、設定、材料快照與評分程式都要跟開跑時同一份才往下走；回重建的計畫。只讀，不切網格也不求解。"""
    path, content = Path(project.scheme_path), Path(project.scheme_path).read_bytes()
    if hashlib.sha256(content).hexdigest() != project.scheme_sha256:
        raise ValueError(f"方案檔 {path} 跟開始時不同（scheme_sha256 變了），不接續")
    if calculation_fingerprint(capabilities_path=Path(project.capabilities_path)) != project.program_fingerprint:
        raise ValueError("搜尋用的評分程式跟開始時不同，要從頭重跑")
    if _objective_fingerprint(project.purpose) != project.objective_settings_fingerprint:
        raise ValueError("評分的目標設定跟開始時不同，要從頭重跑")
    plan = search_plan(scheme_from_document(json.loads(content)), project, source_version=project.scheme_sha256)
    if plan.setup.settings.fingerprint != project.settings_fingerprint:
        raise ValueError("搜尋設定跟開始時不同（設定指紋變了），不接續")
    if plan.setup.settings.full_fingerprint != project.template_settings_fingerprint:
        raise ValueError("換樣板設定跟開始時不同，要從頭重跑")
    if direct_gradient_id(project) != project.gradient_id:
        raise ValueError("每一片的做法跟開始時不同（專案檔跟搜尋代號對不上），不接續")
    if plan.cuts_m != project.slab_cuts:
        raise ValueError("薄層的切面跟開始時不同，不接續")
    return plan


def _gradient_asked(plan: SearchPlan, engine: DirectEngine) -> GradientQuestion | None:
    """開跑前第 4 項的梯度在這個起點該怎麼比：從重建的計畫重推，跟開跑時走同一支。明選處理器的沒有這一項。

    顯卡工作的材料導數也在卡上算，所以跟開跑時一樣拿著整張卡的外鎖。"""
    if engine.compute.device == "cpu":
        return None
    axis, materials = plan.geometry.frequencies_hz, DirectMaterials(plan, engine.layout, plan.designs)
    rows = sample_frequencies(axis)
    with engine.compute.lease():
        slopes = materials.slopes(start_theta(plan.setup), rows)
    return gradient_question(slopes, frequencies_hz=[axis[row] for row in rows], coefficient_keys=engine.fixed.coefficient_keys)


@contextmanager
def reopened(folder: Path, project: DirectProject, compute: Compute, *, cache: ManagedRoot | None) -> Iterator[DirectEngine]:
    """核過輸入、把固定模型開回來（快取有就用快取的）；模型或開跑前檢的證據對不上就拒收。"""
    plan = check_inputs(project)
    check = FullStartCheck.model_validate_json((folder / PREFLIGHT_FILE).read_bytes())
    key = cache_key(plan.geometry, plan.rules, density_kg_m3=plan.air.air_density_kg_m3, program_fingerprint=project.program_fingerprint)
    held, solver = hold_fixed_model(key, lambda: _build(plan), cache), DirectSolver()
    engine = DirectEngine(plan, held, solver, solver.open_model(held.model), compute)
    try:
        record = project.model_dump()
        if changed := [name for name, value in _engine_record(plan, engine).items() if record[name] != value]:
            raise ValueError(f"固定模型跟開始時不同（{'、'.join(changed)}），不接續")
        require_start_check(check, room_digest=held.model.input_digest, model_digest=held.model.digest, device=compute.device,
                            asked=_gradient_asked(plan, engine))
        yield engine
    finally:
        engine.close()


def problem_for(project: DirectProject, engine: DirectEngine) -> GradientProblem:
    """搜尋那一套要的整包；換材料種類時同一個固定模型接著用。"""
    plan, setup = engine.plan, engine.plan.setup
    objective = DirectChainObjective(engine, setup.designs).kinked()

    def objective_for(designs: tuple[SurfaceDesign, ...]) -> KinkedObjective:
        return objective if designs == setup.designs else DirectChainObjective(engine, designs).kinked()

    context = TemplateContext(setup.settings, setup.table, named_materials(setup.room.kept), objective_for, setup.mount, setup.fixed,
                              max_depths=setup.caps, allowed=setup.allowed, ties=setup.ties, ranges=setup.ranges or None)
    return GradientProblem(setup.designs, setup.settings, objective, _header(plan, project), setup.room.kept, context, project.gradient_id)


def run_search(folder: Path, project: DirectProject, engine: DirectEngine, *, should_stop: StopCheck | None) -> GradientResult:
    """從頭跑一場。"""
    return start_search(folder, problem_for(project, engine), should_stop=should_stop)


def resume_search(folder: Path, project: DirectProject, engine: DirectEngine, *, should_stop: StopCheck | None) -> GradientResult:
    """接著跑：兩本帳寫到哪就從哪接。"""
    return continue_search(folder, problem_for(project, engine), should_stop=should_stop)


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
    setup, header = plan.setup, _header(plan, project)
    template_header = template_header_for(header, setup.settings, setup.room.kept, base_ledger_sha256=file_sha256(folder / LEDGER_FILE),
                                          allowed=setup.allowed, table=setup.table)
    rebuilt = result_from_ledger(folder, setup.settings, setup.room.kept, gradient_id=project.gradient_id, expected_header=header,
                                 expected_template_header=template_header, table=setup.table)
    if rebuilt != result:
        raise ValueError(f"{RESULT_FILE} 跟帳本對不上：結果檔要由帳本重建，先把搜尋跑完再跑終點")
    designs = final_designs([(spec.surface_id, spec.preset_id) for spec in result.surfaces], setup.settings, setup.room.kept,
                            mount=setup.mount, fixed_surfaces=project.fixed_surfaces, max_depths=project.max_depths, table=setup.table,
                            ranges=project.ranges)
    checked_design_identity(designs, setup.table)  # 匯出的材料要真的是結果檔寫的那個代號（#2216）
    theta = np.asarray([float.fromhex(value) for value in result.theta_hex], dtype=np.float64)
    scheme = setup.room.scheme
    scattering = {designs[index].surface_id: item for index, item in design_scattering_overrides(designs).items()}
    scene = scene_with_materials(scheme.scene, materials_from_surfaces(designs, theta, setup.settings), scattering=scattering)
    return FinalSchemes(project, result, exported_scheme(scheme, scene, project.gradient_id, purpose=project.purpose),
                        scheme.model_copy(update={"purpose": project.purpose}))
