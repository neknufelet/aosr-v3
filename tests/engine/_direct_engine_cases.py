"""直解引擎考卷共用的合成夾具（#2216）：帳本、迴圈、換樣板都是產品真的那一套，只有「分數怎麼來」換成手算得出的二次式。

目標走直解交給找法的同一個介面（:class:`~aosr.gradient.descent.KinkedObjective`：值、六類分項、殘差、帶左右斜率的偏導），
純 numpy、不編譯，一場幾十毫秒。標頭是直解的兩本帳（主帳本 v8、換樣板帳本 v5），模型摘要與輸入版本是編的。
牆是固定阻抗的假牆，沒有任何真實案子的資料。
"""
from __future__ import annotations

import hashlib
import json
import os
import runpy
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Final, NamedTuple, cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.construction_environment import construction_environment
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, MaterialGradientSettings, Mount
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.patch_keys import BoundaryKey, named_materials
from aosr.geometry.shoebox import Room, Wall
from aosr.gradient import direct_start
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient import template_segment as segment
from aosr.gradient.descent import (
    KinkedObjective, SolvedAux, SolveNote, StopCheck, baseline_theta, design_names, objective_reading, snap_to_specs, solve_note,
)
from aosr.gradient.direct_objective import DirectObjective, DirectScore, FourRoutes, MaterialState
from aosr.gradient.direct_plan import SearchInputs
from aosr.gradient.export_materials import material_digest, materials_from_surfaces
from aosr.gradient.extra_depth import KinkedGradient
from aosr.gradient.folder_files import PROJECT_FILE, REQUEST_FILE, SEARCH_PROGRESS_FILE, STATUS_FILE, GradientStatus, SearchProgress
from aosr.gradient.impedance_angles import ImpedanceFunction, design_materials, design_scattering_overrides, four_route_impedances, route_evaluator
from aosr.gradient.matching_floor import floor_state
from aosr.gradient.result_documents import DIRECT_PROJECT_VERSION, DirectProject, GradientResult, StartCheck, StartRequest, write_json_atomic
from aosr.gradient.search_steps import GradientProblem, continue_search, start_search, template_header_for
from aosr.gradient.six_category_gpu import SixCategoryChainAux
from aosr.gradient.start_config import designs_for, presets_table
from aosr.gradient.surface_design import SurfaceDesign, design_template_material, designs_from_presets, fixed_candidate_design
from aosr.materials.construction import surface_impedance, surface_impedance_at_angles
from aosr.materials.construction_models import Assembly, ConstantImpedance, MeasuredImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.library import FixedEntry, MeasuredTable
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import SNAPSHOT_FILE, FixedCandidate, PresetMaterial, SearchEntry, snapshot_bytes
from aosr.physics import geometric_lane, three_lane_report
from aosr.physics.report_surfaces import RectangleZone, SurfaceZone, WholeWallZone
from aosr.reporting.scheme import Scheme, scheme_from_document
from aosr.reporting.scheme_coordinates import exported_scheme, scene_with_materials
from aosr.runtime import child_process_env
from aosr.scoring import _six_category_build
from aosr.scoring.ranking import read_ranking_rules
from aosr.scoring.six_category_jax import SixCategoryArrays, SixCategoryConstants, constant_absorption_mask, six_category_costs
from tests.engine import _six_category_jax_cases as six_cases
from tests.engine import _formal_case
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_case import NAMES, scheme_document
from tests.engine._direct_search_case import SIGMA, SPECS, hand_problem, one_plan
from tests.engine._direct_start_probe import SHORTER
from tests.engine._hand_objective import HandObjective
from tests.engine._material_gradient_cases import KEPT, OFFSETS, PURPOSE, START, _presets, _settings
from tests.engine._precision_contracts import contract_value

type Record = dict[str, object]
type Surfaces = tuple[tuple[str, str | None], ...]
type Vector = NDArray[np.floating]
type Routes = tuple[NDArray[np.complexfloating], ...]
type Override = Mapping[str, Mapping[str, object]]

CATEGORIES = ("timbre_balance", "listening_area_stability", "reflections_and_echo", "reverberation", "channel_matching", "low_frequency_response")
MODEL_DIGEST, INPUT_VERSION, PROGRAM = "4" * 64, "v-synthetic", "program-synthetic"
RESIDUAL_LIMIT, NOTE = 1e-9, SolveNote(1e-13, 1)
MAIN_AXES, TEMPLATE_AXES = (0.5, 0.5, 0.5), (0.125, 0.25, 6.0)  # 配 (v, v, 0) 與 (v, v/2, v/8)，加權起來都恰是 v
LINED = ("glass_wool_48k_50mm_gap50", None, "glass_wool_48k_50mm_gap50", "glass_wool_48k_50mm_gap50", None, "glass_wool_24k_50mm")
FOUR_SURFACES: Surfaces = (("a", "glass_wool_48k_50mm_gap50"), ("b", "glass_wool_48k_50mm_gap50"),
                           ("c", "glass_wool_48k_50mm_gap50"), ("d", "glass_wool_24k_50mm"))


@contextmanager
def doubles() -> Iterator[None]:
    """這一段開雙精度，離開還原；搜尋與帳本都要在裡面跑。"""
    with jax.enable_x64(True):
        yield


@cache
def weights() -> tuple[float, ...]:
    """正式六類權重，照帳本的類別次序。"""
    found = read_ranking_rules(load_quality_targets(config_path("quality_targets.toml")), PURPOSE).category_weights
    return tuple(float(found[name]) for name in CATEGORIES)


def hexes(values: object) -> tuple[str, ...]:
    return tuple(float(value).hex() for value in np.asarray(values).ravel())


def solved(value: float, axes: Sequence[float], *, breached: bool = False, note: SolveNote = NOTE) -> SolvedAux:
    """一份六類分項：低頻那一類就是 ``value``、其餘記在音色，六類加權加起來仍是 ``value``。"""
    zero, yes = jnp.asarray(0.0), jnp.asarray(True)
    total = jnp.asarray(value)
    found = SixCategoryArrays(
        timbre_cost=jnp.asarray((value - weights()[5] * value) / weights()[0]), listening_cost=zero, reflections_cost=zero,
        reverberation_cost=zero, matching_cost=zero, low_frequency_cost=total, timbre_valid=yes, listening_valid=yes,
        reflections_valid=yes, reverberation_valid=yes, matching_valid=yes, low_frequency_valid=yes,
        low_frequency_axes=jnp.asarray(axes), product_total=total, objective_total=total, reverberation_band_count=zero,
        reverberation_pair_count=zero, schroeder_frequency_hz=zero, capped_by_upper_limit=jnp.asarray(False),
        matching_floor_breached=jnp.asarray(breached))
    return SolvedAux(found, total, total, note)


class Bowl:
    """``Σ w·(θ − 目標)² ＋ 偏移``。``counter`` 數真的求值幾次；``breached`` 回答這一點左右聲道有沒有超線；
    ``blank`` 為真的點算不出來。``low_weight`` 是標頭記的低段權重（產品那組三軸權重），給了就把整份低頻記在低段。"""

    def __init__(self, weight: Sequence[float], target: Sequence[float], *, offset: float = 0.0, counter: list[int] | None = None,
                 template: bool = False, low_weight: float | None = None, breached: Callable[[Vector], bool] | None = None,
                 blank: Callable[[Vector], bool] | None = None) -> None:
        self.weight, self.target, self.offset = np.asarray(weight, dtype=np.float64), np.asarray(target, dtype=np.float64), offset
        self.counter = [0] if counter is None else counter
        self.asked: list[tuple[float, ...]] = []
        self._template, self._low_weight, self._breached, self._blank = template, low_weight, breached, blank

    def _reading(self, theta: Vector) -> tuple[jax.Array, SolvedAux]:
        self.counter[0] += 1
        self.asked.append(tuple(float(value) for value in theta))
        shift = theta - self.target
        value = float(np.sum(self.weight * shift * shift)) + self.offset
        if self._blank is not None and self._blank(theta):
            value = float("nan")
        axes = (value, value * 0.5, value * 0.125) if self._template else (value, value, 0.0)
        if self._low_weight is not None:
            axes = (value / self._low_weight, 0.0, 0.0)
        aux = solved(value, axes, breached=self._breached is not None and self._breached(theta))
        return aux.objective_total, aux

    def evaluate(self, theta: Vector) -> tuple[tuple[jax.Array, SolvedAux], KinkedGradient]:
        return self._reading(theta), KinkedGradient(2.0 * self.weight * (theta - self.target))

    def objective(self) -> KinkedObjective:
        return KinkedObjective(self.evaluate, self._reading)


def template_value(design: SurfaceDesign, name: str) -> float:
    """樣板那一格寫的數字（``layer2.thickness_m`` 就是第二層的厚度）。"""
    assert design.material is not None
    layer, field = name.split(".", 1)
    return float(getattr(design.material.layers[int(layer.removeprefix("layer")) - 1], field))


def bowl_for(designs: Sequence[SurfaceDesign], *, wool: float = 0.1, cavity: float = 0.03, offset: float = 0.0,
             counter: list[int] | None = None, template: bool = False, low_weight: float | None = None,
             breached: Callable[[Vector], bool] | None = None, blank: Callable[[Vector], bool] | None = None) -> Bowl:
    """一面一個目標：棉板 ``wool``（權重照面序 100、200…）、空腔 ``cavity``（權重 10）；其他可調參數停在自己的初值。"""
    weight, target = [], []
    for index, design in enumerate(designs):
        extras = {extra.name for extra in design.extras}
        for name in design.variables:
            hollow = name == design.cavity_variable
            weight.append(10.0 if hollow else 100.0 * (index + 1))
            target.append(cavity if hollow else template_value(design, name) if name in extras else wool)
    return Bowl(weight, target, offset=offset, counter=counter, template=template, low_weight=low_weight, breached=breached, blank=blank)


# ---- 設定 ----

def settings_with(override: Override | None = None, base: MaterialGradientSettings | None = None) -> MaterialGradientSettings:
    """``{"表名": {"鍵": 值}}`` 換掉那幾格、重新驗證（指紋跟著變）；沒給就是正式設定。"""
    document = (_settings() if base is None else base).model_dump()
    for section, changes in (override or {}).items():
        document[section] = {**document[section], **changes}
    return MaterialGradientSettings.model_validate(document)


def single_thickness(settings: MaterialGradientSettings) -> MaterialGradientSettings:
    """每一族只剩一種厚度：迴圈沒有相鄰規格可跳，就是「沒有候選」那一題。"""
    document = settings.model_dump()
    for family in document["family"]:
        family["thicknesses_m"] = (0.05,)
    return MaterialGradientSettings.model_validate(document)


def retune_rule(settings: MaterialGradientSettings) -> Record:
    """標頭記的重調停止規則兩格；設定沒有早停就兩格都不寫。"""
    stop = settings.retune.improvement_stop
    return {} if stop is None else {"retune_improvement_stop": stop, "retune_max_steps": settings.retune.steps}


def direct_fields(model_digest: str = MODEL_DIGEST, input_version: str = INPUT_VERSION) -> Record:
    """兩本帳標頭共用的直解身分；``input_hash`` 照產品那一支算。"""
    return {"solver": "direct", "direct_model_digest": model_digest, "input_version": input_version, "residual_limit": RESIDUAL_LIMIT,
            "program_fingerprint": PROGRAM, "mesh_hash": "mesh-synthetic", "physics_identity": "physics-synthetic",
            "input_hash": ledger.direct_input_hash(solver="direct", model_digest=model_digest, input_version=input_version),
            "objective_fingerprint": hashlib.sha256(b"synthetic").hexdigest()}


# ---- 主帳本 v8 ----

def main_header(designs: Sequence[SurfaceDesign], settings: MaterialGradientSettings, changes: Mapping[str, object] | None = None,
                ) -> ledger.MaterialGradientHeader:
    fields: Record = direct_fields() | retune_rule(settings) | {
        "ledger_version": ledger.DIRECT_LEDGER_VERSION, "surfaces": tuple((item.surface_id, item.preset_id) for item in designs),
        "variable_names": design_names(designs), "settings_fingerprint": settings.fingerprint, "kept_digests": {},
        "score_constants": ledger.ScoreConstants(low_frequency_axis_weights=MAIN_AXES, category_weights=weights())}
    return ledger.MaterialGradientHeader.model_validate({**fields, **(changes or {})})


class LoopCase:
    """一題候選確認迴圈：設計、設定、計數的目標與標頭。``objective`` 給了就用那一份，不用合成的。"""

    def __init__(self, override: Override | None = None, *, surfaces: Surfaces = FOUR_SURFACES, only_one_thickness: bool = False,
                 settings: MaterialGradientSettings | None = None, designs: Sequence[SurfaceDesign] | None = None,
                 header: Mapping[str, object] | None = None, breached: Callable[[Vector], bool] | None = None,
                 blank: Callable[[Vector], bool] | None = None, wool: float = 0.1) -> None:
        base = settings_with(override, settings)
        self.settings = single_thickness(base) if only_one_thickness else base
        self.designs = designs_from_presets(surfaces, self.settings, _presets()) if designs is None else tuple(designs)
        self.bowl = bowl_for(self.designs, wool=wool, breached=breached, blank=blank)
        self.objective = self.bowl.objective()
        self.header = main_header(self.designs, self.settings, header)
        self.start: Vector = np.asarray(snap_to_specs(baseline_theta(self.designs), self.designs).theta, dtype=np.float64)

    @property
    def calls(self) -> int:
        return self.bowl.counter[0]

    def open(self, path: Path) -> None:
        """前段只有一列：起點取規格的那一點。"""
        direct_folder(path.parent)
        snapped = snap_to_specs(baseline_theta(self.designs), self.designs)
        value, aux = self.objective(snapped.theta)
        reading = objective_reading(aux)
        ledger.write_ledger(path, self.header, (ledger.snap_row(
            snapped, float(value), reading.screening_total, reading.components, 0.0, 0, breached=floor_state(aux), solve=solve_note(aux)),))

    def run(self, path: Path, should_stop: StopCheck | None = None) -> loop.LoopResult:
        self.open(path)
        return loop.run_rounds(self.objective, self.start, self.designs, self.settings, path, self.header, should_stop=should_stop)

    def resume(self, path: Path, should_stop: StopCheck | None = None) -> loop.LoopResult:
        return loop.resume_rounds(self.objective, self.designs, self.settings, path, self.header, should_stop=should_stop)

    def one_round(self, *, budget_left: int = 10**6) -> loop.RoundResult:
        return loop.confirmation_round(self.objective, self.start, self.designs, self.settings, budget_left=budget_left)

    def problem(self) -> GradientProblem:
        """只給前段（下降、取規格、重調）用的整包；換樣板那一格不會走到。"""
        return GradientProblem(self.designs, self.settings, self.objective, self.header, {},
                               rounds.TemplateContext(self.settings, _presets(), {}, lambda designs: self.objective), "5" * 32)

    def read(self, path: Path) -> tuple[ledger.MaterialGradientRow, ...]:
        return tuple(ledger.read_ledger(path, expected_header=self.header)[1])


# ---- 換樣板帳本 v5 ----

def kept_walls(values: Sequence[float] = KEPT) -> dict[str, SurfaceMaterial]:
    """方案原本六面的牆：照 ``Wall.all()`` 給固定阻抗（Pa·s/m）。"""
    return {wall.wall_name(): ConstantImpedance(impedance_pa_s_m=value) for wall, value in zip(Wall.all(), values, strict=True)}


def template_header(settings: MaterialGradientSettings, surfaces: Surfaces, kept: Mapping[str, SurfaceMaterial],
                    changes: Mapping[str, object] | None = None) -> templates.TemplateHeader:
    fields: Record = direct_fields() | retune_rule(settings) | {
        "ledger_version": templates.DIRECT_TEMPLATE_LEDGER_VERSION, "settings_fingerprint": settings.full_fingerprint,
        "base_ledger_sha256": hashlib.sha256(b"synthetic-base").hexdigest(), "initial_surfaces": surfaces,
        "kept_digests": {name: material_digest(material) for name, material in kept.items()},
        "score_constants": ledger.ScoreConstants(low_frequency_axis_weights=TEMPLATE_AXES, category_weights=weights())}
    return templates.TemplateHeader.model_validate({**fields, **(changes or {})})


class TemplateCase:
    """一題換樣板：``offsets`` 是「面->目標」成立時加多少分；同一個配置重用同一份目標。

    ``context`` 換 :class:`~aosr.gradient.template_rounds.TemplateContext` 其餘的格（准用清單、綁定、深度上限…），
    ``header`` 是標頭要跟著改的格；``breached``、``blank`` 照配置與 θ 回答這一點有沒有超線、是不是算不出來。"""

    def __init__(self, override: Override | None = None, *, settings: MaterialGradientSettings | None = None,
                 surfaces: Sequence[Sequence[str | None]] = START, offsets: Mapping[str, float] = OFFSETS,
                 presets: Sequence[PresetMaterial] | None = None, kept: Mapping[str, SurfaceMaterial] | None = None,
                 context: Mapping[str, object] | None = None, header: Mapping[str, object] | None = None,
                 breached: Callable[[Surfaces, Vector], bool] | None = None, blank: Callable[[Surfaces, Vector], bool] | None = None) -> None:
        self.settings = settings_with(override, settings)
        self.counter, self.offsets, self._breached, self._blank = [0], dict(offsets), breached, blank
        self.made: dict[Surfaces, KinkedObjective] = {}
        self.surfaces: Surfaces = tuple((str(name), preset) for name, preset in surfaces)
        self.kept = dict(kept_walls() if kept is None else kept)
        plain = rounds.TemplateContext(self.settings, tuple(_presets() if presets is None else presets), self.kept, self.factory)
        changes = dict(context or {})
        self.context = rounds.TemplateContext._make(changes.pop(name, value) for name, value in plain._asdict().items())
        assert not changes, f"換樣板沒有這幾格：{sorted(changes)}"
        self.start = self._start()
        self.header = template_header(self.settings, self.surfaces, self.kept, header)

    def factory(self, designs: tuple[SurfaceDesign, ...]) -> KinkedObjective:
        surfaces = rounds.surfaces_of(designs)
        if surfaces not in self.made:
            offset = sum(self.offsets.get(rounds.candidate_id(name, rounds.target_of(preset, self.settings)), 0.0)
                         for name, preset in surfaces)
            asked, blank = self._breached, self._blank
            self.made[surfaces] = bowl_for(
                designs, wool=0.05, offset=offset, counter=self.counter, template=True,
                breached=None if asked is None else lambda theta: asked(surfaces, theta),
                blank=None if blank is None else lambda theta: blank(surfaces, theta)).objective()
        return self.made[surfaces]

    def _start(self) -> templates.TemplateStart:
        designs = rounds.designs_for_surfaces(self.surfaces, self.context)
        theta = snap_to_specs(baseline_theta(designs, tuple(self.context.ranges or ())), designs).theta
        value, aux = self.factory(designs)(theta)
        reading = objective_reading(aux)
        return templates.TemplateStart(self.surfaces, hexes(theta), float(value), reading.screening_total, reading.components,
                                       floor_state(aux), solve_note(aux))

    def point(self) -> rounds.TemplatePoint:
        designs = rounds.designs_for_surfaces(self.surfaces, self.context)
        theta = np.asarray([float.fromhex(value) for value in self.start.theta_hex])
        return rounds.TemplatePoint(designs, theta, self.start.value, self.start.screening_total, self.start.components,
                                    self.start.matching_floor_breached, self.start.solve)

    def one_round(self, context: rounds.TemplateContext | None = None, *, budget_left: int = 10**6) -> rounds.TemplateRoundResult:
        point = self.point()
        return rounds.template_round(self.factory(point.designs), point, context or self.context, budget_left=budget_left)

    def run(self, path: Path, should_stop: StopCheck | None = None) -> segment.TemplateResult:
        direct_folder(path.parent)
        return segment.run_template_rounds(self.context, path, self.header, self.start, should_stop=should_stop)

    def resume(self, path: Path, should_stop: StopCheck | None = None,
               before_write: Callable[[], None] | None = None) -> segment.TemplateResult:
        return segment.resume_template_rounds(self.context, path, self.header, self.start, should_stop=should_stop, before_write=before_write)

    def read(self, path: Path) -> tuple[templates.TemplateRow, ...]:
        return tuple(templates.read_template_ledger(path, expected_header=self.header, settings=self.settings, start=self.start)[1])


# ---- 整場：兩本帳加結果檔 ----

class FolderCase:
    """一整場搜尋的資料夾：六面整牆從 ``presets`` 起跑，走產品的 ``start_search``／``continue_search``。

    ``allowed`` 是換樣板准用清單（少換幾面就快）；兩本帳用同一組分數常數，``offsets`` 同 :class:`TemplateCase`。"""

    def __init__(self, override: Override | None = None, *, presets: Sequence[str | None] = LINED, allowed: Mapping[str, tuple[str, ...]] | None = None,
                 offsets: Mapping[str, float] = OFFSETS, kept: Mapping[Wall, SurfaceMaterial] | None = None,
                 settings: MaterialGradientSettings | None = None, mount: Mount = MOUNT_RIGID) -> None:
        self.settings, self.offsets, self.counter = settings_with(override, settings), dict(offsets), [0]
        walls = dict(zip(Wall.all(), kept_walls().values(), strict=True)) if kept is None else kept
        self.kept: dict[BoundaryKey, SurfaceMaterial] = {wall: material for wall, material in walls.items()}
        self.designs = designs_for(tuple(presets), self.settings, kept=self.kept, mount=mount)
        self.allowed = dict(allowed or {})
        self.header = main_header(self.designs, self.settings, {"kept_digests": ledger._kept_digests(self.designs), "mount": mount})

    def objective(self, designs: tuple[SurfaceDesign, ...]) -> KinkedObjective:
        offset = sum(self.offsets.get(rounds.candidate_id(item.surface_id, rounds.target_of(item.preset_id, self.settings)), 0.0) for item in designs)
        return bowl_for(designs, offset=offset, counter=self.counter).objective()

    def problem(self, settings: MaterialGradientSettings | None = None) -> GradientProblem:
        """交給搜尋的整包；``settings`` 給了就只換設定（設定跟帳本記的不同那幾題）。"""
        used = self.settings if settings is None else settings
        context = rounds.TemplateContext(used, presets_table(), named_materials(self.kept), self.objective, self.header.mount, allowed=self.allowed or None)
        return GradientProblem(self.designs, used, self.objective(self.designs), self.header, self.kept, context, "5" * 32)

    def start(self, folder: Path, should_stop: StopCheck | None = None) -> GradientResult:
        return start_search(direct_folder(folder), self.problem(), should_stop=should_stop)

    def resume(self, folder: Path, should_stop: StopCheck | None = None) -> GradientResult:
        return continue_search(folder, self.problem(), should_stop=should_stop)


# ---- 帳本檔 ----

def direct_folder(folder: Path) -> Path:
    """產品動一個資料夾之前先看它是不是直解的搜尋：放一份只有版本與求解方式的專案檔，判權就認得出來。已經有就不動。"""
    project = folder / PROJECT_FILE
    if not project.exists():
        project.write_text(json.dumps({"format_version": DIRECT_PROJECT_VERSION, "solver": "direct"}), encoding="utf-8")
    return folder


def documents(path: Path) -> list[Record]:
    """帳本逐行（第一行是標頭）。"""
    return [cast(Record, json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def write_documents(path: Path, items: Sequence[object]) -> Path:
    direct_folder(path.parent)
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    return path


def without_seconds(path: Path) -> list[Record]:
    """逐行、拿掉秒數（重跑時只有它會變）。"""
    return [{key: value for key, value in item.items() if key != "seconds"} for item in documents(path)]


def cut_copy(source: Path, target: Path, rows: int) -> Path:
    """留標頭與前 ``rows`` 列，另存一份給接續。"""
    direct_folder(target.parent)
    target.write_bytes(b"".join(source.read_bytes().splitlines(keepends=True)[:rows + 1]))
    return target


# ---- 命令列：計算行程換成假的 ----

START_PRESET = "glass_wool_48k_50mm_gap50"
PRESETS = ("--presets", f"none,none,none,{START_PRESET},none,none,none", "--mount", "on_wall")
FIXED = tuple(item for name in NAMES if name != "x0@a" for item in ("--fixed-surface", f"{name}=scheme-material"))


class Spawned(NamedTuple):
    """假的計算行程看到的：命令（模組之後的參數）、環境、那一刻資料夾裡的檔。"""

    arguments: list[str]
    env: dict[str, str]
    files: dict[str, bytes]


def fake_worker(monkeypatch: pytest.MonkeyPatch, code: int = 0) -> list[Spawned]:
    """命令列起的計算行程換成假的：只記它拿到什麼，回離開碼 ``code``。"""
    seen: list[Spawned] = []

    def popen(command: Sequence[str], *, env: dict[str, str], **options: object) -> SimpleNamespace:
        assert list(command[:3]) == [sys.executable, "-m", "aosr.gradient.worker"]
        folder = Path(command[3])
        seen.append(Spawned(list(command[3:]), dict(env), {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}))
        return SimpleNamespace(pid=0, wait=lambda timeout=None: code)
    monkeypatch.setattr(subprocess, "Popen", popen)
    return seen


def start_arguments(folder: Path, *extra: str) -> list[str]:
    """``cli start`` 的參數：公開的自編小方案放在 ``folder``，資料夾根是 ``folder/root``。"""
    path = folder / "scheme.json"
    path.write_text(json.dumps(scheme_document(bare=True)), encoding="utf-8")
    return ["start", "--scheme", str(path), "--purpose", PURPOSE, "--root", str(folder / "root"), "--input-version", "v-a", *PRESETS, *FIXED, *extra]


# ---- 計算行程：前檢與求解換成手寫的，其餘（定名、狀態檔、進度、停止、離開碼）都是產品那一份 ----

HAND_CURVE = tuple((sigma, 13.0 + abs(sigma - SPECS[-1]) / 8000.0) for sigma in SPECS)


@contextmanager
def hand_engine(problem: Callable[[DirectProject], GradientProblem], module: ModuleType, before_named: Callable[[], None] = lambda: None) -> Iterator[None]:
    """計算行程不切網格、不求解：六項前檢當場都過，搜尋用 ``problem`` 那一包。方案怎麼讀、摘要怎麼算、資料夾怎麼定名照產品。

    ``module`` 是接續時去哪裡拿 ``reopened``：已經載入計算行程就是它，還沒載入就是 ``direct_start``。
    ``before_named`` 在前檢期間（讀過方案之後、定名之前）叫一次。"""
    short = StartCheck(frequencies=3, max_residual=1e-14, max_refinement_steps=1, seconds=0.5)

    def checks(job: object, *, on_step: Callable[[int], None], **rest: object) -> SimpleNamespace:
        before_named()
        for place in range(1, 7):
            on_step(place)
        return SimpleNamespace(held=None, model_id="hand", check=short, start=None)

    def engine(plan: direct_start.SearchPlan, held: object, solver: object, model_id: str, compute: direct_start.Compute,
               scorer: object) -> SimpleNamespace:
        return SimpleNamespace(plan=plan, model_digest="4" * 64, mesh_hash="mesh-hand", compute=compute, close=lambda: None)

    @contextmanager
    def reopened(folder: Path, project: DirectProject, compute: object, *, cache: object) -> Iterator[None]:
        yield

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_start, "run_start_checks", checks)
        patch.setattr(direct_start, "DirectEngine", engine)
        patch.setattr(direct_start, "_short_check", lambda check, seconds: short)
        patch.setattr(direct_start, "problem_for", lambda project, engine: problem(project))
        patch.setattr(module, "reopened", reopened)
        yield


# ---- 整間房：產品的材料家族、真的方案與開跑請求，只有分數是二次式 ----

@contextmanager
def shared_plans() -> Iterator[None]:
    """同一份方案、同一組輸入、同一份設定內容的計畫只真的算一次（一次約一秒）；核對與指紋照跑。要在雙精度已開時用。"""
    real, kept = direct_start.search_plan, dict[tuple[object, ...], direct_start.SearchPlan]()

    def shared(scheme: Scheme, inputs: SearchInputs, *, source_version: str) -> direct_start.SearchPlan:
        names = (name for name in vars(SearchInputs) if not name.startswith("_") and name != "materials_path")
        key = (scheme.model_dump_json(), Path(inputs.settings_path).read_bytes(), *(repr(getattr(inputs, name)) for name in names))
        if key not in kept or inputs.materials_path is not None:  # 有材料快照的每次現讀，快照壞了才擋得到
            kept[key] = real(scheme, inputs, source_version=source_version)
        return kept[key]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_start, "search_plan", shared)
        yield


def house_problem(project: DirectProject, offsets: Mapping[str, float]) -> GradientProblem:
    """照專案檔重建的整包，跟產品交給搜尋的同一份；目標換成二次式，``offsets`` 是「面片->目標」成立時加多少分。"""
    plan = direct_start.check_inputs(project)
    setup, header = plan.setup, direct_start._header(plan, project)
    assert header.score_constants is not None and header.score_constants.low_frequency_axis_weights is not None
    low_weight = header.score_constants.low_frequency_axis_weights[0]

    def objective(designs: tuple[SurfaceDesign, ...]) -> KinkedObjective:
        asked = (rounds.candidate_id(item.surface_id, rounds.target_of(item.preset_id, setup.settings)) for item in designs)
        return bowl_for(designs, wool=0.05, offset=20.0 + sum(offsets.get(name, 0.0) for name in asked), low_weight=low_weight).objective()

    context = rounds.TemplateContext(setup.settings, setup.table, named_materials(setup.room.kept), objective, setup.mount, setup.fixed,
                                     max_depths=setup.caps, allowed=setup.allowed, ties=setup.ties, ranges=setup.ranges or None)
    return GradientProblem(setup.designs, setup.settings, objective(setup.designs), header, setup.room.kept,
                           context, project.gradient_id)


def small_settings(path: Path, *more: tuple[str, str]) -> Path:
    """產品設定只把輪數與步數改少；``more`` 再換幾段文字。"""
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    for old, new in (*SHORTER, *more):
        assert old in text, old
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    return path


def staged_house(root: Path, starts: Mapping[str, str | None], allowed: Mapping[str, tuple[str, ...]], *, settings: Path,
                 entries: Sequence[SearchEntry] = (), fixed: Sequence[FixedEntry] = (), document: Record | None = None, **changes: object) -> Path:
    """命令列交給計算行程的樣子：點開頭的資料夾，裡面一份開跑請求與材料快照。``starts`` 是要搜的片與起跑構造，其餘的片照方案不動。"""
    staging = root / ".start-house"
    staging.mkdir(parents=True)
    scheme = root / "scheme.json"
    scheme.write_text(json.dumps(scheme_document(bare=True) if document is None else document, ensure_ascii=False), encoding="utf-8")
    fields: Record = {
        "input_version": "v-house", "scheme_path": str(scheme), "purpose": PURPOSE, "settings_path": str(settings),
        "capabilities_path": str(config_path("capabilities.toml")), "presets": tuple(starts.get(name) for name in NAMES), "mount": "on_wall",
        "fixed_surfaces": {name: "scheme-material" for name in NAMES if name not in starts}, "max_steps": 2, "allowed_targets": dict(allowed),
        "physics_identity": "phys-v1:" + "0" * 64}
    if entries or fixed:
        content = snapshot_bytes(entries, fixed)
        (staging / SNAPSHOT_FILE).write_bytes(content)
        fields |= {"materials_path": str(staging / SNAPSHOT_FILE), "materials_sha256": hashlib.sha256(content).hexdigest()}
    write_json_atomic(staging / REQUEST_FILE, StartRequest.model_validate(fields | changes))
    return staging


def searched_house(staging: Path, offsets: Mapping[str, float]) -> Path:
    """計算行程從那份請求跑完一場，回定了名的資料夾。"""
    from aosr.gradient import worker

    with hand_engine(lambda project: house_problem(project, offsets), worker):
        assert worker.run_worker(staging, "start") == worker.EXIT_DONE
    (folder,) = (path for path in staging.parent.iterdir() if path.is_dir() and not path.name.startswith("."))
    return folder


class PlannedHouse(NamedTuple):
    request: StartRequest
    plan: direct_start.SearchPlan
    main: ledger.MaterialGradientHeader
    template: templates.TemplateHeader


def planned_header(plan: direct_start.SearchPlan) -> ledger.MaterialGradientHeader:
    """一份計畫的主帳本標頭，走產品組標頭那一支；模型那幾格是編的。"""
    setup = plan.setup
    model = ledger.DirectModel(MODEL_DIGEST, INPUT_VERSION, RESIDUAL_LIMIT, "mesh-hand", "physics-hand", tuple(setup.room.names))
    return ledger.header_for(model, setup.designs, setup.settings, objective_constants=plan.six, table=setup.table, ties=setup.ties,
                             ranges=setup.ranges, program_fingerprint=PROGRAM)


def planned_house(root: Path, starts: Mapping[str, str | None], *, document: Record | None = None, **changes: object) -> PlannedHouse:
    """開跑請求 → 計畫與兩本帳的標頭，走產品組標頭那一支；模型那幾格是編的。"""
    staging = staged_house(root, starts, {}, settings=config_path("material_gradient.toml"), document=document)
    asked = json.loads((staging / REQUEST_FILE).read_bytes())
    request = StartRequest.model_validate(asked | changes)
    plan = direct_start.search_plan(scheme_from_document(json.loads(Path(request.scheme_path).read_bytes())), request, source_version="0" * 64)
    main = planned_header(plan)
    template = template_header_for(main, plan.setup.settings, plan.setup.room.kept, base_ledger_sha256="e" * 64, allowed=plan.setup.allowed,
                                   table=plan.setup.table)
    return PlannedHouse(request, plan, main, template)


@contextmanager
def in_process_command(offsets: Mapping[str, float] | None = None, *,
                       problem: Callable[[DirectProject], GradientProblem] | None = None) -> Iterator[Callable[..., int]]:
    """跑一次命令列；它起的計算行程換成在這裡跑同一支 ``run_worker``，拿到什麼資料夾與模式照傳。要在雙精度已開時用。
    搜尋用 ``problem`` 那一包，沒給就是 :func:`house_problem`。"""
    from aosr.gradient import cli, worker

    def popen(command: Sequence[str], **options: object) -> SimpleNamespace:
        assert command[2] == "aosr.gradient.worker" and command[4] in ("start", "resume")
        code = worker.run_worker(Path(command[3]), "start" if command[4] == "start" else "resume")
        return SimpleNamespace(pid=0, wait=lambda timeout=None: code)

    with pytest.MonkeyPatch.context() as patch, hand_engine(problem or (lambda project: house_problem(project, offsets or {})), worker):
        patch.setattr(subprocess, "Popen", popen)
        yield lambda *arguments: cli.main(list(arguments))


def search_folders(root: Path) -> list[Path]:
    return [path for path in root.iterdir() if path.is_dir()] if root.exists() else []


class _Held(HandObjective):
    """第 ``at`` 次求值時講一聲「停在這裡」，等到放行才往下；``at`` 是 0 就不停。"""

    def __init__(self, control: Path) -> None:
        super().__init__({SIGMA: HAND_CURVE})
        self._control, held = control, control / "hold"
        self._at = int(held.read_text(encoding="utf-8")) if held.exists() else 0

    def aosr_compiled_evaluator(self, theta: jax.Array) -> tuple[tuple[jax.Array, SolvedAux], jax.Array]:
        found = super().aosr_compiled_evaluator(theta)
        if len(self.asked) == self._at:
            (self._control / "held").write_text(str(os.getpid()), encoding="utf-8")
            while not (self._control / "go").exists():
                time.sleep(0.02)
        return found


def real_command(control: Path, arguments: Sequence[str], env: dict[str, str]) -> subprocess.Popen[str]:
    """真的另起一個行程跑命令列，它再真的起計算行程；``control`` 是考卷叫計算行程停下、放行的地方。"""
    control.mkdir(exist_ok=True)
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "cli", str(control), *arguments], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _as_module(name: str, arguments: Sequence[str]) -> None:
    """照 ``python -m`` 跑：訊號怎麼接、離開碼怎麼回都是模組自己那一段。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", [name, *arguments])
        runpy.run_module(name, run_name="__main__")


def _command(control: str, arguments: Sequence[str]) -> None:
    real = subprocess.Popen

    def popen(command: Sequence[str], *, env: dict[str, str], **options: object) -> object:
        assert list(command[:3]) == [sys.executable, "-m", "aosr.gradient.worker"]
        mine = [sys.executable, str(Path(__file__).resolve()), "worker", control, *command[3:]]
        return cast("Callable[..., object]", real)(mine, env=forward_cpu_pins(with_tests(env)), **options)

    with pytest.MonkeyPatch.context() as patch, one_plan():
        patch.setattr(subprocess, "Popen", popen)
        _as_module("aosr.gradient.cli", arguments)


def _worker(control: str, arguments: Sequence[str]) -> None:
    held = _Held(Path(control))
    with one_plan(), hand_engine(lambda project: hand_problem(project, held), direct_start):
        _as_module("aosr.gradient.worker", arguments)


def with_tests(env: dict[str, str]) -> dict[str, str]:
    """子行程找得到這一棵樹的考卷。"""
    return env | {"PYTHONPATH": os.pathsep.join(part for part in (env.get("PYTHONPATH", ""), str(Path(__file__).resolve().parents[2])) if part)}


if __name__ == "__main__":
    {"cli": _command, "worker": _worker}[sys.argv[1]](sys.argv[2], sys.argv[3:])


class TableRoutes(NamedTuple):
    """六面都是同一張實測表、x0 那一格換成貼在表上的棉與空腔：單精度搜尋的三路阻抗，跟雙精度正式入口的答案。

    鍵是「哪一路:哪一面」；低頻、垂直、無規入射三路各走自己的頻軸；面 0 是貼在表上的那一面，面 1 是保留的表。"""

    found: Mapping[str, NDArray[np.complexfloating]]
    expected: Mapping[str, NDArray[np.complexfloating]]


def single_table_routes(table: MeasuredImpedance, axis: NDArray[np.float64], report: slice = slice(None), *, compiled: bool = False) -> TableRoutes:
    """單精度的四路阻抗（:func:`~aosr.gradient.impedance_angles.four_route_impedances`）；``report`` 是報表軸取 ``axis`` 的哪一段。要在雙精度裡呼叫。"""
    air, ranges, names = HOUSE_AIR, HOUSE_RANGES, Wall.wall_names()
    designs = designs_from_presets(tuple((name, LINED[0] if index == 0 else None) for index, name in enumerate(names)), _settings(), _presets(),
                                   kept=dict.fromkeys(names, table), mount=MOUNT_ON_WALL)
    mounted, paris = design_template_material(designs[0]), np.asarray([45.0])
    assert isinstance(mounted, MountedOnWall) and mounted.wall == table and designs[1].kept_material == table
    # 四路阻抗只讀常數的頻軸與角度這幾格；逐角那一路這裡沒有反彈，給空的。
    fields = SimpleNamespace(fem_frequencies_hz=axis, frequencies_hz=axis[report], union_frequencies_hz=axis,
                             angle_offsets=np.zeros(len(names) + 1, dtype=int), angles_deg=np.zeros(0), paris_angles_deg=paris)
    arrays = cast(SixCategoryConstants, fields)
    routes = four_route_impedances(designs, arrays, air=air, ranges=ranges, single_precision=True)

    def evaluate(theta: jax.Array) -> tuple[jax.Array, ...]:
        return tuple(routes(theta, arrays))

    fem, normal, _, diffuse = (jax.jit(evaluate) if compiled else evaluate)(jnp.asarray(baseline_theta(designs), dtype=jnp.float32))
    assert {route.dtype for route in (fem, normal, diffuse)} == {jnp.dtype(jnp.complex64)}
    found: dict[str, NDArray[np.complexfloating]] = {}
    expected: dict[str, NDArray[np.complexfloating]] = {}
    for index, material in ((0, mounted), (1, table)):
        whole = np.asarray(surface_impedance(material, jnp.asarray(axis), air=air, ranges=ranges)[0])
        slanted = np.asarray(surface_impedance_at_angles(material, jnp.asarray(axis), jnp.asarray(paris), air=air, ranges=ranges)[0])[:, 0]
        found |= {f"fem:{index}": np.asarray(fem[index]), f"normal:{index}": np.asarray(normal[index]), f"paris:{index}": np.asarray(diffuse[index][:, 0])}
        expected |= {f"fem:{index}": whole, f"normal:{index}": whole[report], f"paris:{index}": slanted}
    return TableRoutes(found, expected)


def hand_pressure(c: SixCategoryConstants) -> NDArray[np.complex128]:
    """手寫的聲壓 [頻, 喇叭, 座位]：每一格都不同、有起伏、含虛部。"""
    speakers, seats = c.direct_distances_m.shape
    x, s, r = np.meshgrid(np.log2(c.fem_frequencies_hz), np.arange(speakers), np.arange(seats), indexing="ij")
    level = 2.4 * np.sin((1.3 + 0.07 * r) * x + 0.23 * s) + 0.3 * r * x
    return np.asarray((1.0 + 0.4 * s + 0.25 * r) * 10.0 ** (level / 20.0) * np.exp(1j * (0.11 * r * x + 0.7 * s)), dtype=np.complex128)


class ScoringRoom(NamedTuple):
    """一間公開小房的六類評分：常數是正式建的（晚期聲場分格取粗）、聲壓是手寫的，只有 x0 的棉與空腔可調。"""

    constants: SixCategoryConstants
    designs: tuple[SurfaceDesign, ...]
    objective: DirectObjective
    theta: jax.Array

    def routes(self, *, single_precision: bool) -> ImpedanceFunction:
        return four_route_impedances(self.designs, self.constants, air=HOUSE_AIR, ranges=HOUSE_RANGES, single_precision=single_precision)

    @property
    def mask(self) -> NDArray[np.bool_]:
        return np.asarray(constant_absorption_mask(design_materials(self.designs), self.constants.union_frequencies_hz))

    def score(self) -> DirectScore:
        """直解每一點的那一段：θ → 四路阻抗 → 跟聲壓一起進六類。"""
        routes, _ = route_evaluator(self.routes(single_precision=False), self.constants)(self.theta)
        sweep = hand_sweep(self.constants, self.objective)
        material = MaterialState(tuple(design.surface_id for design in self.designs), FourRoutes(*(np.asarray(route) for route in routes)),
                                 self.constants.scattering_by_patch, self.mask)
        return self.objective.evaluate(sweep, material, need_derivative=False)

    def kernel(self, *, single_precision: bool) -> Callable[..., tuple[jax.Array, SixCategoryChainAux]]:
        """θ → 總分整條寫成一個可編譯的函式（六類單精度包裝收的那種）；求解常數不用，聲壓是固定的。"""
        impedances, pressure, mask = self.routes(single_precision=single_precision), np.moveaxis(hand_pressure(self.constants), 0, -1), self.mask

        def total(theta: jax.Array, _solver: object, scoring: SixCategoryConstants) -> tuple[jax.Array, SixCategoryChainAux]:
            fem, normal, early, paris = (route.astype(jnp.complex128) for route in impedances(theta, scoring))
            found = six_category_costs(scoring, fem, normal, early, paris, jnp.asarray(pressure), jnp.asarray(mask))
            return found.objective_total, SixCategoryChainAux(found, found.objective_total, found.product_total)

        return total


class HandSweep(NamedTuple):
    """合成的求解結果：欄位照 ``SweepResult`` 契約那幾格。"""

    frequencies_hz: tuple[float, ...]
    sources: tuple[str, ...]
    receivers: tuple[str, ...]
    pressure: NDArray[np.complex128]
    coefficient_keys: tuple[str, ...] = ()
    dp_dc: NDArray[np.complex128] | None = None
    model_id: str = "room-1"
    model_digest: str = "digest-1"
    version: str = "SweepResult.v1"


def hand_sweep(c: SixCategoryConstants, objective: DirectObjective) -> HandSweep:
    return HandSweep(tuple(c.fem_frequencies_hz.tolist()), tuple(str(name) for name in c.source_ids), objective._receivers, hand_pressure(c))


def scoring_room() -> ScoringRoom:
    whole = six_cases.scheme_case("whole")
    scene = whole.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})
    scheme = Scheme.model_validate(whole.model_copy(update={"scene": scene}).model_dump())
    with patch.object(_six_category_build, "ART_N_PER_WALL_DEFAULT", 2):
        constants = six_cases.constants(scheme)
    kept: dict[BoundaryKey, SurfaceMaterial] = {wall: ConstantImpedance(impedance_pa_s_m=9000.0 + 100.0 * index) for index, wall in enumerate(Wall.all())}
    designs = designs_for(tuple(LINED[0] if wall is Wall.X0 else None for wall in Wall.all()), _settings(), kept=kept)
    objective = DirectObjective(constants, receivers=tuple(point.receiver_id for point in scheme.receiver_set.points))
    return ScoringRoom(constants, designs, objective, jnp.asarray(baseline_theta(designs), dtype=jnp.float64))


# ---- 有實測表、有換材散射的那一間房 ----

SIX_RULERS: Final = ("timbre_cost_jax_vs_python", "listening_area_cost_jax_vs_python", "reflections_cost_jax_vs_python",
                     "reverberation_cost_jax_vs_python", "channel_matching_cost_jax_vs_python", "stage_one_objective_jax_vs_python")
TARGET, SWAPPED, TUNED, KEPT_TABLE = "fixed:measured_no_imag", "x0@a", "x0@b", "y0"
UNHIT: Final = ("x0@n", "x0@m")  # 沒有任何反射打到的兩小片：前一片可調、後一片保留分層原牆
ORIGINAL = MaterialScattering(value=0.12, source="合成考卷：原方案這一區明填的散射")
CARRIED: Final[Mapping[str, MaterialScattering | None]] = {
    "value": MaterialScattering(value=0.85, source="合成考卷：材料庫那一筆帶的散射"),
    "bands": MaterialScattering.model_validate({"source": "合成考卷：逐頻帶", "bands": [
        {"frequency_hz": 250.0, "value": 0.2}, {"frequency_hz": 2000.0, "value": 0.9}]}),
    "none": None}
HOUSE_AIR, HOUSE_RANGES = construction_environment(density_kg_m3=1.2, sound_speed_m_s=343.0)


@contextmanager
def coarse_scoring() -> Iterator[None]:
    """雙精度；晚期反射每面牆都分 2 格：搜尋用的常數與正式管線的兩處（中高頻混合、殘響）要同一個數，兩頭才對得起來。"""
    with (doubles(), shared_plans(), patch.object(_six_category_build, "ART_N_PER_WALL_DEFAULT", 2),
          patch.object(geometric_lane, "ART_N_PER_WALL_DEFAULT", 2), patch.object(three_lane_report, "ART_N_PER_WALL_DEFAULT", 2)):
        yield


def impedance_table(source: str, knots: Sequence[float], real: Sequence[float], imag: Sequence[float] | None, base: Assembly) -> Record:
    points: list[Record] = [{"frequency_hz": f, "real_pa_s_m": 411.6 * r} for f, r in zip(knots, real, strict=True)]
    for point, value in zip(points, imag or (), strict=imag is not None):
        point["imag_pa_s_m"] = 411.6 * value
    return {"kind": "measured_impedance", "base_assembly": base.model_dump(mode="json"), "source_and_conditions": source, "points": points}


def written_back(scheme: Scheme, designs: Sequence[SurfaceDesign], theta: NDArray[np.floating]) -> Scheme:
    """照搜尋的設計寫回方案（跟 ``final_schemes`` 同一條），寫成檔案再讀回來。"""
    scattering = {designs[index].surface_id: item for index, item in design_scattering_overrides(designs).items()}
    scene = scene_with_materials(scheme.scene, materials_from_surfaces(designs, theta, _settings()), scattering=scattering)
    return scheme_from_document(json.loads(exported_scheme(scheme, scene, "0" * 32).model_dump_json()))


def scheme_cells(scheme: Scheme) -> dict[str, SurfaceZone]:
    """方案裡每一片（面片代號 → 那一格）。"""
    return {f"{wall}@{zone.id}" if isinstance(zone, RectangleZone) else wall: zone
            for wall, zones in (scheme.scene.surface_zones_by_wall or {}).items() for zone in zones}


def scoring_looks(scheme: Scheme, c: SixCategoryConstants, designs: tuple[SurfaceDesign, ...]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """搜尋打分時真的用的散射與實測遮罩：``DirectChainObjective`` 開頭叫的那一支。"""
    plan = cast(direct_start.SearchPlan, SimpleNamespace(six=c, setup=SimpleNamespace(room=SimpleNamespace(scheme=scheme))))
    found = direct_start._looks(plan, designs)
    return found.scattering, found.constant_material


def six_rulers(expected: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray([contract_value(name) for name in SIX_RULERS])
    values[-1] *= max(abs(float(expected[-1])), 1.0)  # 低頻那把是相對的，近零用 1 當分母
    return values


class TableHouse(NamedTuple):
    """那一間房（:func:`table_house`）與算過一次就留著的四路阻抗、搜尋分數、正式重評。"""

    scheme: Scheme
    six: SixCategoryConstants
    objective: DirectObjective
    theta: NDArray[np.float64]
    kept: dict[str, SurfaceMaterial]
    listed: MeasuredImpedance
    compiled: dict[bool, Routes]
    scored: dict[tuple[str, bool], DirectScore]
    formal: dict[str, tuple[NDArray[np.float64], float]]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(str(name) for name in self.six.patch_ids)

    def designs(self, form: str = "none", mount: Mount = "rigid") -> tuple[SurfaceDesign, ...]:
        """``x0@b``、``x0@n`` 貼可調的棉；剛背時 ``x0@a`` 整塊換成無虛部實測表（自帶 ``form`` 那種散射），其餘保留原牆。"""
        found = designs_from_presets(tuple((name, START_PRESET if name in (TUNED, UNHIT[0]) else None) for name in self.names), _settings(), _presets(),
                                     kept=self.kept, mount=mount)
        listed = {TARGET: FixedCandidate(id=TARGET, material=self.listed.model_dump(mode="json"), scattering=CARRIED[form])}
        return tuple(fixed_candidate_design(SWAPPED, TARGET, listed, mount) if item.surface_id == SWAPPED else item for item in found)

    def routes(self, *, single: bool = False) -> Routes:
        """整條頻軸的四路阻抗（編譯過的那一條）；散射不影響它，一種精度只算一次。"""
        if single not in self.compiled:
            impedances = four_route_impedances(self.designs(), self.six, air=HOUSE_AIR, ranges=HOUSE_RANGES, single_precision=single)
            with jax.default_matmul_precision("highest"):
                found = jax.jit(lambda theta: impedances(theta, self.six))(jnp.asarray(self.theta, dtype=jnp.float32 if single else jnp.float64))
            self.compiled[single] = tuple(np.asarray(route) for route in found)
        return self.compiled[single]

    def state(self, form: str, *, single: bool = False) -> MaterialState:
        return MaterialState(self.names, FourRoutes(*self.routes(single=single)), *scoring_looks(self.scheme, self.six, self.designs(form)))

    def score(self, form: str, *, single: bool = False) -> DirectScore:
        """搜尋那一邊的分數：直解每一點的評分那一段，聲壓換成手寫的。"""
        if (form, single) not in self.scored:
            self.scored[form, single] = self.objective.evaluate(hand_sweep(self.six, self.objective), self.state(form, single=single), need_derivative=False)
        return self.scored[form, single]

    def reference(self, form: str) -> tuple[NDArray[np.float64], float]:
        """匯出方案用同一份聲壓走正式 numpy 管線重評的六類與總分。"""
        if form not in self.formal:
            exported = written_back(self.scheme, self.designs(form), self.theta)
            self.formal[form] = six_cases.numpy_costs(six_cases.numpy_result(exported, np.transpose(hand_pressure(self.six), (1, 2, 0))))
        return self.formal[form]

    def agrees(self, costs: NDArray[np.float64], total: float, form: str) -> None:
        """六類各在自己的尺內、總分在加權和內，都對匯出方案的正式重評。"""
        expected, formal_total = self.reference(form)
        rulers = six_rulers(expected)
        assert np.all(np.isfinite(costs) & (np.abs(costs - expected) <= rulers)), (form, costs - expected, rulers)
        assert abs(total - formal_total) <= float(np.dot(self.six.category_weights, rulers))


def table_house() -> TableHouse:
    """8×6×4 公尺的自編房：可調的棉、保留的分層原牆、帶虛部的實測原牆、待換上無虛部實測表的那一片，和兩小片沒有反射打到的牆。"""
    base, size = six_cases.scheme_case("zoned"), Room(8.0, 6.0, 4.0)
    zones = dict(base.scene.surface_zones_by_wall or {})
    hard, wool = zones["x0"][1].material, zones["x0"][0].material
    assert isinstance(hard, ConstantImpedance) and isinstance(wool, Assembly)
    corners = {"a": ((0.0, 4.0), (0.0, 4.0)), "b": ((4.0, 6.0), (0.0, 3.8)), "n": ((4.0, 5.0), (3.8, 4.0)), "m": ((5.0, 6.0), (3.8, 4.0))}
    zones["x0"] = tuple(RectangleZone(area="rectangle", id=name, u_m=u, v_m=v, material=hard if name == "a" else wool,
                                      scattering=ORIGINAL if name == "a" else None) for name, (u, v) in corners.items())
    zones["xL"] = (WholeWallZone(area="whole_wall", material=wool),)

    def scheme_with(cells: Mapping[str, tuple[SurfaceZone, ...]]) -> Scheme:
        return Scheme.model_validate(base.model_copy(update={"scene": base.scene.model_copy(update={
            "room_m": size, "surface_zones_by_wall": dict(cells), "reflection_order_k": 1, "low_frequency_axis": LowFrequencyAxis.SEARCH})}).model_dump())

    # 表的頻點：兩端剛好落在求值軸上（最低那一點低頻那一路也有），中間兩點不在任何軸上（考內插）。
    axes = six_cases.constants(scheme_with(zones))
    shared, union = np.intersect1d(axes.fem_frequencies_hz, axes.union_frequencies_hz), np.asarray(axes.union_frequencies_hz)
    low, high = float(shared[len(shared) // 2]), float(union[3 * len(union) // 5])
    middle = np.geomspace(low, high, 4)[1:3] * 1.013
    assert not np.isin(middle, union).any()
    knots = (low, float(middle[0]), float(middle[1]), high)
    zones[KEPT_TABLE] = (WholeWallZone(area="whole_wall", material=MeasuredImpedance.model_validate(
        impedance_table("合成考卷用表（非真實量測），有虛部", knots, (3.0, 5.5, 8.0, 4.0), (-2.0, -0.7, 0.4, 1.1), wool))),)
    library = MeasuredTable.model_validate(impedance_table("合成考卷用表（非真實量測），沒有虛部", knots, (2.5, 6.0, 9.0, 3.5), None, wool))
    assert library.imaginary_missing
    scheme = scheme_with(zones)
    c, kept = six_cases.constants(scheme), {name: zone.material for name, zone in scheme_cells(scheme).items()}
    objective = DirectObjective(c, receivers=tuple(point.receiver_id for point in scheme.receiver_set.points))
    found = TableHouse(scheme, c, objective, np.empty(0), kept, library.to_physics(), {}, {}, {})
    return found._replace(theta=np.asarray(baseline_theta(found.designs()), dtype=np.float64))


# ---- 真的命令列（慢卷）：不換任何一段 ----

WAIT_S = 3600.0


def scored_room(name: str) -> Scheme:
    """真的跑完整條時用的長方小房（3.6 × 2.7 × 1.8 m，公開合成）：再小，反射窗就補不滿、六類缺一類，起點就不可估。"""
    with patch.object(_formal_case, "ROOM", (3.6, 2.7, 1.8)):
        return _formal_case.room(name, cut=False)


class Finished(NamedTuple):
    code: int
    said: str
    seconds: float


class CommandLine:
    """真的命令列：每一段一個子行程（``python -m aosr.gradient.cli``），它再自己起計算行程。輸出寫檔，不用管線；
    編譯快取放這一輪的暫存，接續與終點不用整份重編譯。"""

    def __init__(self, directory: Path) -> None:
        self.directory, self.done = directory, dict[str, Finished]()
        self.environment = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=directory / "jax-compile"))
        self.environment |= {"TMPDIR": str(directory), "PYTHONDONTWRITEBYTECODE": "1"}

    @contextmanager
    def segment(self, name: str, *arguments: str) -> Iterator[subprocess.Popen[str]]:
        """開一段，離開區塊時等它跑完、記下離開碼與輸出；中途出錯就請它收掉自己的計算行程。"""
        log, clock = self.directory / f"{name}.log", time.monotonic()
        with log.open("w", encoding="utf-8") as output:
            process = subprocess.Popen([sys.executable, "-m", "aosr.gradient.cli", *arguments], cwd=self.directory, env=self.environment, text=True,
                                       stdout=output, stderr=subprocess.STDOUT)
            try:
                yield process
                process.wait(timeout=WAIT_S)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=WAIT_S)
        self.done[name] = Finished(process.returncode, log.read_text(encoding="utf-8"), time.monotonic() - clock)

    def run(self, name: str, *arguments: str) -> Finished:
        with self.segment(name, *arguments):
            pass
        return self.done[name]

    def stopped_at_rounds(self, root: Path, *arguments: str) -> tuple[Path, list[SearchProgress]]:
        """開跑，走到調厚度那一輪就把計算行程整群暫停、下 ``stop``、再放它走：下一次求值之前一定看得到停止記號。
        回搜尋資料夾與一路看到的進度。"""
        with self.segment("start", *arguments) as process:
            seen: list[SearchProgress] = []
            deadline = time.monotonic() + WAIT_S
            while not (seen and seen[-1].phase == "rounds"):
                assert process.poll() is None and time.monotonic() < deadline, \
                    f"等不到調厚度那一輪；離開碼 {process.poll()}；看到的進度 {seen}；命令列說 {(self.directory / 'start.log').read_text(encoding='utf-8')[-2000:]}"
                time.sleep(0.02)
                for path in search_folders(root):
                    if not path.name.startswith(".") and (path / SEARCH_PROGRESS_FILE).is_file():
                        now = SearchProgress.model_validate_json((path / SEARCH_PROGRESS_FILE).read_text(encoding="utf-8"))
                        seen += [now] if not seen or now != seen[-1] else []
            (folder,) = (path for path in search_folders(root) if not path.name.startswith("."))
            group = GradientStatus.model_validate_json((folder / STATUS_FILE).read_text(encoding="utf-8")).pid
            assert group is not None
            os.killpg(group, signal.SIGSTOP)
            try:
                self.run("stop", "stop", str(folder))
            finally:
                os.killpg(group, signal.SIGCONT)
        return folder, seen
