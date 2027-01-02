"""#2208 GPU-M1：產品的一場搜尋只算會隨參數動的係數，梯度跟全部都算逐位相同；開跑前第 4 項照舊算齊每一個。

走產品自己的入口（:func:`prepared`）：前牆兩區都在找、真的切網格、真的材料導數與六類評分。「顯卡」是真算 complex64 的假分解器、
第 5 項的兩份分數寫成相同，所以只證明接線與拒收，不算顯卡過尺。
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.physics_constants import PhysicsConstants
from aosr.gradient import direct_checks, direct_start, impedance_angles
from aosr.gradient.descent import SolvedAux, SolveNote
from aosr.gradient.direct_checks import ScoreReading, SharedScoreInput
from aosr.gradient.direct_objective import DirectInputError
from aosr.gradient.direct_start import DirectChainObjective, DirectEngine, prepared, problem_for, reopened, start_theta
from aosr.gradient.extra_depth import KinkedGradient
from aosr.gradient.folder_files import PREFLIGHT_FILE, REQUEST_FILE
from aosr.gradient.result_documents import StartRequest
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gradient.template_rounds import swap
from aosr.materials.construction_diff import ConstructionTemplate
from aosr.materials.slab_coefficients import SweepCoefficients
from aosr.physics import direct_api
from aosr.physics.direct_api import DirectSolver, SolverBackend, SweepInput, SweepResult
from tests.engine import _direct_case as case
from tests.engine._direct_start_probe import START, coarse_rooms, staged
from tests.engine._old_job_case import Record
from tests.engine.test_direct_active_coefficients import bits, moving_by_hand
from tests.engine.test_direct_gradient_question import FREE, _compute, _same_score
from tests.engine.test_direct_gradient_question import no_registered_card as no_registered_card

if TYPE_CHECKING:
    from aosr.gradient.direct_start import Prepared

type Mask = NDArray[np.bool_]
type Real = NDArray[np.float64]


@pytest.fixture(autouse=True, scope="module")
def coarse() -> Iterator[None]:
    with coarse_rooms():
        yield


FAMILIES = ("glass_wool_48k", "glass_wool_24k", "none")


class _Search(NamedTuple):
    ready: Prepared
    asked: tuple[tuple[SweepInput, SweepResult], ...]  # 六項前檢裡每一次求解
    root: Path
    left: Mapping[tuple[tuple[SurfaceDesign, ...], bytes], object]  # 前檢過後、第 0 步之前，引擎手上已經有的點
    first: tuple[tuple[jax.Array, SolvedAux], KinkedGradient]  # 接著問的第 0 步
    solves: int  # 第 0 步另外解了幾次
    traced: int  # 第 5 項加第 0 步，材料阻抗一共編了幾片


@contextmanager
def _counting_patches() -> Iterator[list[int]]:
    """每編譯（追蹤）一次材料阻抗，記這一次編了幾片。"""
    given, counted = impedance_angles._fem_rows, list[int]()

    def rows(templates: Sequence[ConstructionTemplate | None], parameters: Sequence[Mapping[str, jax.Array]], axis: jax.Array, *,
             air: PhysicsConstants) -> jax.Array:
        counted.append(len(templates))
        return given(templates, parameters, axis, air=air)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(impedance_angles, "_fem_rows", rows)
        yield counted


@pytest.fixture(scope="module")
def search(tmp_path_factory: pytest.TempPathFactory, no_registered_card: None, coarse: None) -> Iterator[_Search]:
    root, searched = tmp_path_factory.mktemp("active") / "root", ("x0@b", "x0@a")
    staging = staged(root, case.scheme_document(bare=True), device="gpu", presets=tuple(START if name in searched else None for name in case.NAMES),
                     fixed_surfaces={name: "scheme-material" for name in case.NAMES if name not in searched},
                     allowed_targets={name: FAMILIES for name in searched}, ranges={name: {"glass_wool_48k": FREE} for name in searched})
    asked: list[tuple[SweepInput, SweepResult]] = []

    class Watched(DirectSolver):
        def solve(self, request: SweepInput) -> SweepResult:
            asked.append((request, super().solve(request)))
            return asked[-1][1]

    def scored(shared: SharedScoreInput) -> ScoreReading:
        """「顯卡」那一份真的評一次（要看它編了什麼），交出去的讀數照舊寫死。"""
        direct_checks.score_shared_input(shared, single_precision=True)
        return _same_score(shared, "gpu")

    with pytest.MonkeyPatch.context() as patch, _counting_patches() as traced:
        patch.setattr(direct_start, "DirectSolver", Watched)
        patch.setattr(direct_start, "run_start_checks", functools.partial(
            direct_checks.run_start_checks, gpu_score=scored, cpu_score=lambda shared: _same_score(shared, "cpu")))
        request = StartRequest.model_validate_json((staging / REQUEST_FILE).read_bytes())
        with prepared(request, _compute(), root=root, on_step=lambda done: None) as ready:
            checks, left, plan = tuple(asked), dict(ready.engine.solved), ready.engine.plan
            first = DirectChainObjective(ready.engine, plan.designs).evaluate(start_theta(plan.setup))
            yield _Search(ready, checks, root, left, first, len(asked) - len(checks), sum(traced))


def test_the_start_check_still_computes_every_coefficient_on_both_devices(search: _Search) -> None:
    """第 4 項：兩種裝置各算齊每一個係數；照列的固定係數加上尺寸裡的那些，剛好是「係數 × 8 頻」全部，一格不少。"""
    sloped = [(request, result) for request, result in search.asked if request.need_derivative and len(request.frequencies_hz) == 8]
    count, fourth = len(search.ready.engine.fixed.coefficient_keys), search.ready.check.checks[3].values
    assert [result.backend for _, result in sloped] == [SolverBackend.CPU_PYDISO, SolverBackend.GPU_CUDSS]
    for request, result in sloped:
        assert request.active_coefficients is None and result.active_derivatives is None
        assert result.dp_dc is not None and result.dp_dc.shape[::3] == (8, count)
    fixed, inside = cast(Record, fourth["fixed_coefficients"]), cast(Record, fourth["coefficients_inside_sizes"])
    assert cast(int, fixed["cells"]) + cast(int, inside["cells"]) == 8 * count and cast(int, fixed["cells"]) > 0
    assert {"over_limit", "largest", "key", "frequency_hz"} <= set(fixed)


def test_the_start_point_is_solved_over_the_whole_axis_once(search: _Search) -> None:
    """起點的全頻求解只有第 5 項那一次（#2286）：連伴隨一起、只算會動的係數；第 0 步拿它評分，不再解，答案跟另外解一次的逐位相同。"""
    engine, theta = search.ready.engine, start_theta(search.ready.engine.plan.setup)
    whole = [request for request, _ in search.asked if request.frequencies_hz == engine.frequencies_hz]
    assert len(whole) == 1 and search.solves == 0 and whole[0].need_derivative
    assert cast(Mask, whole[0].active_coefficients).tolist() == moving_by_hand(
        DirectChainObjective(engine, engine.plan.designs).materials.evaluate(theta, derivative=True)[0]).tolist()
    (value, aux), slope = search.first
    fresh = _evaluated(DirectChainObjective(engine, engine.plan.designs), theta)
    assert tuple(float(item) for item in (value, aux.product_total, *aux.categories[:6])) == fresh.score
    assert aux.solve == SolveNote(fresh.solved.worst_residual, max(fresh.solved.refinement_steps))
    assert bits(slope.direct) == bits(fresh.slope.direct) and slope.interfaces == fresh.slope.interfaces and slope[2:] == fresh.slope[2:]


def test_the_start_check_and_the_search_share_one_compile(search: _Search) -> None:
    """第 5 項與第 0 步加起來，每一片的材料阻抗只編一次。"""
    assert search.traced == len(search.ready.engine.plan.designs)


def test_a_start_solved_for_another_question_is_not_reused(search: _Search) -> None:
    """前檢留下的起點跟第 0 步要解的差一點點（係數差末位、少算一個會動的）就報錯，不拿來評分；別的點照常自己解。"""
    from aosr.gradient.direct_checks import StartSweep

    engine, ((key, kept),) = search.ready.engine, search.left.items()
    assert isinstance(kept, StartSweep) and kept.sweep.active_derivatives is not None
    off, mask = kept.coefficients.copy(), kept.sweep.active_derivatives.mask.copy()
    off.real[0, 0] = np.nextafter(off.real[0, 0], np.inf)
    mask[np.flatnonzero(mask)[0]] = False
    fewer = direct_api.ActiveDerivatives(coefficient_keys=kept.sweep.coefficient_keys, mask=mask, values=kept.sweep.active_derivatives.values[..., 1:])
    objective, theta = DirectChainObjective(engine, engine.plan.designs), start_theta(engine.plan.setup)
    for other in (StartSweep(off, kept.sweep), StartSweep(kept.coefficients, dataclasses.replace(kept.sweep, active_derivatives=fewer))):
        engine.solved.clear()
        engine.solved[key] = other
        with pytest.raises(ValueError, match="不是同一題"):
            objective.evaluate(theta)
    objective.evaluate(np.asarray((0.062, 0.031, 0.093, 0.0)))
    assert objective.solves == 1
    engine.solved.clear()


def test_a_reopened_search_solves_the_start_itself(search: _Search) -> None:
    """接續不重跑前檢，手上沒有解好的起點：問到第 0 步就自己解一次，分數與斜率跟開跑那一次逐位相同。"""
    (search.root / PREFLIGHT_FILE).write_text(search.ready.check.model_dump_json(), encoding="utf-8")
    with reopened(search.root, search.ready.project, _compute(), cache=None) as engine:
        assert not engine.solved
        objective = DirectChainObjective(engine, engine.plan.designs)
        (value, aux), slope = objective.evaluate(start_theta(engine.plan.setup))
    assert objective.solves == 1 and (float(value), aux.solve) == (float(search.first[0][0]), search.first[0][1].solve)
    assert bits(slope.direct) == bits(search.first[1].direct) and slope.interfaces == search.first[1].interfaces


def test_a_quick_score_compiles_only_what_changed_and_no_derivative(search: _Search, monkeypatch: pytest.MonkeyPatch) -> None:
    """換樣板的快速評分只要分數：不建反傳（``jax.vjp`` 一次都不叫）；一次只編換掉的那一片，成對的兩片，換回編過的就不編。"""
    given, setup = search.ready.engine, search.ready.engine.plan.setup
    engine = DirectEngine(given.plan, given._held, given._solver, given._model_id, given.compute)
    context, here, start = problem_for(search.ready.project, engine).templates, setup.designs, start_theta(setup)
    wool24 = swap(here, start, "x0@a", "glass_wool_24k", context)
    both = swap(here, start, "x0@b", "glass_wool_24k", context._replace(ties=(("x0@b", "x0@a"),)))
    monkeypatch.setattr(jax, "vjp", lambda *args, **more: pytest.fail("只要分數卻建了反傳"))
    counts = list[int]()
    for designs, theta in ((here, start), swap(here, start, "x0@b", "none", context), swap(here, start, "x0@a", "none", context), wool24, wool24, both):
        with _counting_patches() as traced:
            engine.solved.clear()
            DirectChainObjective(engine, designs).value(np.asarray(theta, dtype=np.float64))
        counts.append(sum(traced))
    assert counts == [len(here), 1, 1, 1, 0, 1]  # 成對那一次兩片都換成 24K，其中一片前面編過了


class _Point(NamedTuple):
    """一點的分數、斜率，與那一次求解的結果。"""

    score: tuple[float, ...]
    slope: KinkedGradient
    solved: SweepResult
    coefficients: SweepCoefficients


def _evaluated(objective: DirectChainObjective, theta: Real, *, every: bool = False) -> _Point:
    """走產品那一支算一點；``every`` 把「只算哪幾個」拿掉，全部都算。先前算過的不沿用。"""
    given, solved = DirectEngine.sweep, list[SweepResult]()

    def sweep(self: DirectEngine, coefficients: NDArray[np.complex128], *, need_derivative: bool, active: Mask | None = None) -> SweepResult:
        solved.append(given(self, coefficients, need_derivative=need_derivative, active=None if every else active))
        return solved[-1]

    objective.engine.solved.clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(DirectEngine, "sweep", sweep)
        (value, aux), slope = objective.evaluate(theta)
    (result,) = solved
    values = (value, aux.product_total, *aux.categories[:6])
    return _Point(tuple(float(item) for item in values), slope, result, objective.materials.evaluate(theta, derivative=True)[0])


def _same_answer(objective: DirectChainObjective, theta: Real) -> _Point:
    """只算會動的，跟全部都算的逐位相同：總分、分項、直接項、每個材料面每一段的斜率（不只目前這一段）；少算的只有恰好不動的那些。"""
    part, whole = (_evaluated(objective, theta, every=every) for every in (False, True))
    assert np.isfinite(whole.score).all() and part.score == whole.score and bits(part.solved.pressure) == bits(whole.solved.pressure)
    assert bits(part.slope.direct) == bits(whole.slope.direct) and np.isfinite(whole.slope.direct).all()
    assert len(whole.slope.interfaces) > 0 and all(np.any(item.slopes) for item in whole.slope.interfaces)
    assert [[number.hex() for number in item.slopes] for item in part.slope.interfaces] == [
        [number.hex() for number in item.slopes] for item in whole.slope.interfaces]
    assert part.slope[1:] == whole.slope[1:]
    moving = moving_by_hand(part.coefficients)
    held = part.solved.active_derivatives
    assert part.solved.dp_dc is None and held is not None and held.mask.tolist() == moving.tolist()
    assert whole.solved.active_derivatives is None and whole.solved.dp_dc is not None and not moving.all()
    assert bits(held.values) == bits(whole.solved.dp_dc[..., moving])
    return part


def test_the_search_gradient_is_the_same_with_only_the_moving_coefficients(search: _Search) -> None:
    """兩區四個尺寸，起點正好在刀上（往大往小走進不同的兩片）。遠處那幾段現在不動，試走跨過去就會用到，所以也要算。"""
    engine = search.ready.engine
    part = _same_answer(DirectChainObjective(engine, engine.plan.designs), start_theta(engine.plan.setup))
    moving, sides = moving_by_hand(part.coefficients), [part.coefficients.dc_dtheta(side) for side in ("left", "right")]
    assert np.any(sides[0] != sides[1])
    here = np.any([side != 0 for side in sides], axis=(0, 1, 3))
    assert not np.any(here & ~moving) and np.sum(moving) > np.sum(here)
    names = [key for key, moves in zip(part.solved.coefficient_keys, moving.tolist(), strict=True) if moves]
    assert all(any(zone in key for key in names) for zone in ("x0.a", "x0.b")) and not any(key.startswith("wall:") for key in names)


class _Asked(Exception):
    """已經問到「只算哪幾個」，不必真的解。"""


def _asked_for(objective: DirectChainObjective, theta: Real) -> list[bool]:
    """這一點產品向求解那一側要了哪幾個係數。"""
    asked = list[Mask | None]()

    def sweep(self: DirectEngine, coefficients: NDArray[np.complex128], *, need_derivative: bool, active: Mask | None = None) -> SweepResult:
        asked.append(active)
        raise _Asked

    objective.engine.solved.clear()
    with pytest.MonkeyPatch.context() as patch, pytest.raises(_Asked):
        patch.setattr(DirectEngine, "sweep", sweep)
        objective.evaluate(theta)
    (active,) = asked
    assert active is not None
    return cast("list[bool]", active.tolist())


def test_the_moving_set_follows_the_materials_of_each_evaluation(search: _Search) -> None:
    """同一個開好的模型一路換材料：兩區都不貼、貼一區、兩區都貼（停在刀與刀之間）、換一種棉。每一次都照當次的材料重看，不沿用前一次。"""
    engine, setup = search.ready.engine, search.ready.engine.plan.setup
    context, here, start = problem_for(search.ready.project, engine).templates, setup.designs, start_theta(setup)
    only_a = swap(here, start, "x0@b", "none", context)
    nothing, other = swap(*only_a, "x0@a", "none", context), swap(here, start, "x0@a", "glass_wool_24k", context)
    bare = _evaluated(DirectChainObjective(engine, nothing[0]), np.asarray(nothing[1], dtype=np.float64))
    held = bare.solved.active_derivatives
    assert np.isfinite(bare.score).all() and bare.solved.dp_dc is None and held is not None and held.values.shape[-1] == 0  # 沒有東西可調，照樣算得完
    _same_answer(DirectChainObjective(engine, here), np.asarray((0.062, 0.031, 0.093, 0.0)))
    sets = list[set[str]]()
    for designs, theta in (nothing, only_a, (here, start), other):
        objective, values = DirectChainObjective(engine, designs), np.asarray(theta, dtype=np.float64)
        moving = moving_by_hand(objective.materials.evaluate(values, derivative=True)[0]).tolist()
        assert _asked_for(objective, values) == moving
        sets.append({key for key, moves in zip(engine.fixed.coefficient_keys, moving, strict=True) if moves})
    none, one, two, changed = sets
    assert not none and one and one < two and changed and all("x0.a" in key for key in one)


def test_one_moving_coefficient_left_out_stops_the_search(search: _Search, monkeypatch: pytest.MonkeyPatch) -> None:
    """會動的係數少算任何一個，這一點就報錯：不給少了一塊的斜率，也不留下這一點的答案。"""
    engine, given = search.ready.engine, DirectEngine.sweep
    objective, theta = DirectChainObjective(engine, engine.plan.designs), start_theta(engine.plan.setup)
    coefficients = objective.materials.evaluate(theta, derivative=True)[0]
    moving, whole = moving_by_hand(coefficients), given(engine, coefficients.coefficients, need_derivative=True)
    assert whole.dp_dc is not None
    for gone in np.flatnonzero(moving)[[0, moving.sum() // 2, -1]].tolist():
        mask = moving & (np.arange(moving.size) != gone)
        left = direct_api.ActiveDerivatives(coefficient_keys=whole.coefficient_keys, mask=mask, values=whole.dp_dc[..., mask])
        short = dataclasses.replace(whole, dp_dc=None, active_derivatives=left)
        monkeypatch.setattr(DirectEngine, "sweep", lambda self, values, short=short, **asked: short)
        engine.solved.clear()
        with pytest.raises(DirectInputError, match="不當成零"):
            objective.evaluate(theta)
        assert not engine.solved


def test_only_scoring_a_point_asks_for_no_coefficient(search: _Search, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, given, seen = search.ready.engine, DirectSolver.solve, list[SweepInput]()

    def watched(self: DirectSolver, request: SweepInput) -> SweepResult:
        seen.append(request)
        return given(self, request)

    monkeypatch.setattr(DirectSolver, "solve", watched)
    engine.solved.clear()
    DirectChainObjective(engine, engine.plan.designs).value(start_theta(engine.plan.setup))
    assert [(request.need_derivative, request.active_coefficients) for request in seen] == [(False, None)]
