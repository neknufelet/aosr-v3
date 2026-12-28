"""#2208 GPU-M1：搜尋的伴隨只算會隨參數動的係數；沒算的不當成零，開跑前第 4 項照舊算齊每一個。

答案一律跟「全部都算」的那一次逐位比。產品鏈那幾題走產品自己的入口（:func:`prepared`）：前牆兩區都在找、真的切網格、真的材料導數與六類評分；
「顯卡」是真算 complex64 的假分解器、第 5 項的兩份分數寫成相同，所以只證明接線與拒收。
"""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.gradient import direct_checks, direct_start
from aosr.gradient.direct_objective import DirectInputError
from aosr.gradient.direct_start import DirectChainObjective, DirectEngine, prepared, problem_for, start_theta
from aosr.gradient.extra_depth import KinkedGradient
from aosr.gradient.folder_files import REQUEST_FILE
from aosr.gradient.result_documents import StartRequest
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gradient.template_rounds import swap
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.slab_coefficients import SweepCoefficients
from aosr.physics import direct_api
from aosr.physics.direct_api import (
    BackendSettings, DirectContractError, DirectSolver, SolverBackend, SweepInput, SweepResult, compare_along_sizes, compare_sweeps,
)
from aosr.physics.fem_adjoint import BasisBlock, coefficient_sensitivity
from tests.engine import _direct_case as case
from tests.engine import test_direct_objective as scoring
from tests.engine import test_fem_adjoint as adjoint
from tests.engine import test_slab_coefficients as slabs
from tests.engine._direct_start_probe import START, coarse_rooms, staged
from tests.engine._old_job_case import Record
from tests.engine.test_direct_gradient_question import FREE, _compute, _same_score
from tests.engine.test_direct_gradient_question import no_registered_card as no_registered_card
from tests.engine.test_direct_objective import case as scored_room

if TYPE_CHECKING:
    from aosr.gradient.direct_start import Prepared

type Mask = NDArray[np.bool_]
type Real = NDArray[np.float64]
scored_room = scored_room  # 評分那一題的底座：同一間公開小房的正式常數


@pytest.fixture(autouse=True, scope="module")
def coarse() -> Iterator[None]:
    with coarse_rooms():
        yield


def _bits(array: NDArray[np.generic]) -> bytes:
    return np.ascontiguousarray(array).tobytes()


# ---- 求解那一側 ----

BACKENDS: dict[str, Callable[[], BackendSettings]] = {"處理器": lambda: adjoint.CPU, "顯卡替身": lambda: adjoint._gpu(adjoint._factory()[1])}


def _masks(count: int) -> list[Mask]:
    rng = np.random.default_rng(2208)
    lone = np.zeros(count, dtype=np.bool_)
    lone[count // 2] = True
    return [rng.random(count) < 0.4, rng.random(count) < 0.8, lone, ~lone, np.zeros(count, dtype=np.bool_)]


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_the_coefficients_asked_for_equal_the_full_answer_bit_for_bit(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """只算一部分：真的只乘了那幾個係數的矩陣，而且那幾格逐位同拿同一組解把每一個係數都算一遍。

    聲壓、殘差、步數也逐位不變，但這一句只看顯卡替身：處理器的求解器自己跑兩次，末位就可能不同。"""
    room, solutions, worked = adjoint._room("cloth"), list[tuple[adjoint.Complex, adjoint.Complex]](), list[int]()
    slabs_of_room = adjoint._slab_system(room)

    def counted(forward: adjoint.Complex, back: adjoint.Complex, blocks: Sequence[BasisBlock], scales: adjoint.Complex) -> adjoint.Complex:
        worked.append(len(blocks))
        solutions.append((forward.copy(), back.copy()))
        return coefficient_sensitivity(forward, back, blocks, scales)

    monkeypatch.setattr(direct_api, "coefficient_sensitivity", counted)
    with DirectSolver() as solver:
        request = adjoint._request(room, solver.open_model(room.fixed), need=True, backend=BACKENDS[backend]())
        whole = solver.solve(request)
        assert whole.dp_dc is not None and whole.every_coefficient and set(worked) == {len(room.keys)}
        for mask in _masks(len(room.keys)):
            worked.clear()
            solutions.clear()
            found = solver.solve(dataclasses.replace(request, active_coefficients=mask))
            assert found.dp_dc is not None and found.computed_coefficients is not None and not found.every_coefficient
            assert found.computed_coefficients.tolist() == mask.tolist() and not found.computed_coefficients.flags.writeable
            assert found.dp_dc.shape == (*whole.dp_dc.shape[:3], int(mask.sum())) and set(worked) == {int(mask.sum())}
            for row, (frequency, (forward, back)) in enumerate(zip(request.frequencies_hz, solutions, strict=True)):
                every = coefficient_sensitivity(forward, back, slabs_of_room.blocks(), slabs_of_room.scales(frequency))
                assert _bits(found.dp_dc[row]) == _bits(every[..., mask])
            if backend == "顯卡替身":
                assert _bits(found.dp_dc) == _bits(whole.dp_dc[..., mask]) and _bits(found.pressure) == _bits(whole.pressure)
                assert _bits(found.residual) == _bits(whole.residual) and found.refinement_steps == whole.refinement_steps


def test_a_result_without_derivatives_names_no_computed_coefficients() -> None:
    result = adjoint._solve(adjoint._room("volume"), need=False)
    assert result.dp_dc is None and result.computed_coefficients is None and not result.every_coefficient


@pytest.mark.parametrize(("change", "words"), [
    ({"active_coefficients": np.ones(3, dtype=np.bool_)}, "布林陣列"), ({"active_coefficients": np.ones(24, dtype=np.int64)}, "布林陣列"),
    ({"active_coefficients": np.ones(24, dtype=np.bool_), "need_derivative": False}, "沒有要導數")], ids=["長度不對", "不是布林", "沒要導數"])
def test_a_malformed_choice_of_coefficients_is_refused(change: Record, words: str) -> None:
    room = adjoint._room("cloth")
    assert len(room.keys) == 24
    with pytest.raises(DirectContractError, match=words):
        dataclasses.replace(adjoint._request(room, "m", need=True), **change)  # type: ignore[arg-type]  # expires=2027-12-31 reason=故意給壞的一格


def test_the_two_devices_are_only_compared_with_every_coefficient_computed() -> None:
    """裝置對照的兩支比較都不收只算一部分的結果，不管少算的在哪一邊；兩邊少算同一批也不收。"""
    room = adjoint._room("volume")
    with DirectSolver() as solver:
        request = adjoint._request(room, solver.open_model(room.fixed), need=True)
        whole = solver.solve(request)
        part = solver.solve(dataclasses.replace(request, active_coefficients=np.arange(len(room.keys)) != 1))
    slope = np.ones((len(room.frequencies), len(room.keys), 2), dtype=np.complex128)
    assert compare_along_sizes(whole, whole, slope).tolist() == [[0.0, 0.0]] * len(room.frequencies)
    for ours, theirs in ((part, whole), (whole, part), (part, part)):
        for compare in (compare_sweeps, functools.partial(compare_along_sizes, dc_dsize=slope)):
            with pytest.raises(DirectContractError, match="只算了一部分"):
                compare(ours, theirs)


# ---- 評分的轉接點：沒算的不是零 ----

def _partly(whole: scoring.Sweep, mask: Mask) -> scoring.Sweep:
    assert whole.dp_dc is not None
    return dataclasses.replace(whole, dp_dc=whole.dp_dc[..., mask], computed_coefficients=mask)


def test_scoring_marks_what_was_not_computed_and_refuses_to_use_it(scored_room: scoring.Case) -> None:
    """算過的那幾格逐位同全算；沒算的是非數字，不是零。材料導數碰到沒算的係數，只要有一格不是零就拒收；全是零才逐位同全算。"""
    whole, material, mask = scoring.sweep_at(scored_room), scoring.material_at(scored_room), np.asarray([True, False, True])
    full = scored_room.objective.evaluate(whole, material, need_derivative=True)
    part = scored_room.objective.evaluate(_partly(whole, mask), material, need_derivative=True)
    assert full.partials is not None and part.partials is not None and part.objective_total == full.objective_total
    assert _bits(part.partials.d_coefficient[:, mask]) == _bits(full.partials.d_coefficient[:, mask])
    assert np.isnan(part.partials.d_coefficient[:, ~mask]).all() and part.partials.computed.tolist() == [mask.tolist()] * len(whole.frequencies_hz)

    mapping = scoring.mapping_at(scored_room)
    still = mapping.dc_dtheta.copy()
    still[:, 1] = 0.0
    frozen = dataclasses.replace(mapping, dc_dtheta=still)
    for ours, theirs in zip(part.partials.gradient(frozen), full.partials.gradient(frozen), strict=True):
        assert _bits(np.asarray(ours)) == _bits(np.asarray(theirs))
    still = still.copy()
    still[7, 1, 2] = 1e-300  # 一頻、一個參數、再小也算會動
    with pytest.raises(DirectInputError, match="wool/b"):
        part.partials.gradient(dataclasses.replace(mapping, dc_dtheta=still))


def test_a_derivative_that_does_not_say_what_was_computed_is_refused(scored_room: scoring.Case) -> None:
    whole, material = scoring.sweep_at(scored_room), scoring.material_at(scored_room)
    assert whole.dp_dc is not None
    for bad in (None, np.ones(2, dtype=np.bool_), cast(Mask, np.ones(3))):
        with pytest.raises(DirectInputError, match="哪幾個係數"):
            scored_room.objective.evaluate(dataclasses.replace(whole, computed_coefficients=bad), material, need_derivative=True)
    with pytest.raises(DirectInputError, match="聲壓導數"):  # 標明算了兩個，卻交來三個的格子
        scored_room.objective.evaluate(
            dataclasses.replace(whole, computed_coefficients=np.asarray([True, False, True])), material, need_derivative=True)


@pytest.mark.parametrize("moving", [np.ones(2, dtype=np.bool_), np.ones(3)], ids=["長度不對", "不是布林"])
def test_a_malformed_moving_mask_is_refused(scored_room: scoring.Case, moving: Mask) -> None:
    score = scored_room.objective.evaluate(scoring.sweep_at(scored_room), scoring.material_at(scored_room), need_derivative=True)
    assert score.partials is not None
    with pytest.raises(DirectInputError, match="會動的係數"):
        score.partials.for_slopes(moving)


# ---- 哪幾個係數會動 ----

def _moving(coefficients: SweepCoefficients) -> Mask:
    """考卷自己數：直接項，或任何一個材料面的任何一段，有一格不是零。"""
    direct = coefficients.direct_derivatives
    assert direct is not None
    found = np.any(direct != 0, axis=(0, 2))
    for item in coefficients.interfaces:
        for columns, values in item.segments:
            for place, column in enumerate(columns):
                found[column] |= bool(np.any(values[:, place] != 0))
    return np.asarray(found)


KINDS: dict[str, tuple[SurfaceMaterial, tuple[str, ...]]] = {
    "棉厚": (slabs._mounted(slabs._wool(0.075)), ("layer1.thickness_m",)),
    "孔徑": (slabs._perforated(0.125), ("layer1.hole_diameter_m",)),
    "空腔與孔徑": (slabs._perforated(0.125), ("layer3.thickness_m", "layer1.hole_diameter_m")),
}


def test_moving_coefficients_cover_both_kinds_of_slope() -> None:
    """會動的係數兩種來源都算：棉厚只走材料面那一份（而且每一段都算），板材的孔徑只走直接項。"""
    found = {name: slabs._model(*kind).evaluate(slabs._model(*kind).baseline, derivative=True) for name, kind in KINDS.items()}
    for name, item in found.items():
        assert item.moving_coefficients.tolist() == _moving(item).tolist() and item.moving_coefficients.any(), name
        assert not item.moving_coefficients.all(), name
    assert not np.any(found["棉厚"].direct_derivatives) and len(found["棉厚"].interfaces[0].segments) > 1
    assert not found["孔徑"].interfaces
    with pytest.raises(ValueError, match="沒有導數"):
        _ = slabs._model(*KINDS["棉厚"]).evaluate([0.075], derivative=False).moving_coefficients


# ---- 產品鏈：前牆兩區都在找 ----

FAMILIES = ("glass_wool_48k", "glass_wool_24k", "none")


class _Search(NamedTuple):
    ready: Prepared
    asked: tuple[tuple[SweepInput, SweepResult], ...]  # 六項前檢裡每一次求解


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

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct_start, "DirectSolver", Watched)
        patch.setattr(direct_start, "run_start_checks", functools.partial(
            direct_checks.run_start_checks, gpu_score=lambda shared: _same_score(shared, "gpu"), cpu_score=lambda shared: _same_score(shared, "cpu")))
        request = StartRequest.model_validate_json((staging / REQUEST_FILE).read_bytes())
        with prepared(request, _compute(), root=root, on_step=lambda done: None) as ready:
            yield _Search(ready, tuple(asked))


def test_the_start_check_still_computes_every_coefficient_on_both_devices(search: _Search) -> None:
    """第 4 項：兩種裝置各算齊每一個係數；照列的固定係數加上尺寸裡的那些，剛好是「係數 × 8 頻」全部，一格不少。"""
    sloped = [(request, result) for request, result in search.asked if request.need_derivative]
    count, fourth = len(search.ready.engine.fixed.coefficient_keys), search.ready.check.checks[3].values
    assert [result.backend for _, result in sloped] == [SolverBackend.CPU_PYDISO, SolverBackend.GPU_CUDSS]
    for request, result in sloped:
        assert request.active_coefficients is None and result.every_coefficient
        assert result.dp_dc is not None and result.dp_dc.shape[::3] == (8, count)
    fixed, inside = cast(Record, fourth["fixed_coefficients"]), cast(Record, fourth["coefficients_inside_sizes"])
    assert cast(int, fixed["cells"]) + cast(int, inside["cells"]) == 8 * count and cast(int, fixed["cells"]) > 0
    assert {"over_limit", "largest", "key", "frequency_hz"} <= set(fixed)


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
    assert np.isfinite(whole.score).all() and part.score == whole.score and _bits(part.solved.pressure) == _bits(whole.solved.pressure)
    assert _bits(part.slope.direct) == _bits(whole.slope.direct) and np.isfinite(whole.slope.direct).all()
    assert len(part.slope.interfaces) == len(whole.slope.interfaces) > 0 and all(np.any(item.slopes) for item in whole.slope.interfaces)
    assert part.slope[1:] == whole.slope[1:]
    moving = _moving(part.coefficients)
    assert part.solved.computed_coefficients is not None and part.solved.computed_coefficients.tolist() == moving.tolist()
    assert whole.solved.every_coefficient and not moving.all()
    return part


def test_the_search_gradient_is_the_same_with_only_the_moving_coefficients(search: _Search) -> None:
    """兩區四個尺寸，起點正好在刀上（往大往小走進不同的兩片）。遠處那幾段現在不動，試走跨過去就會用到，所以也要算。"""
    engine = search.ready.engine
    part = _same_answer(DirectChainObjective(engine, engine.plan.designs), start_theta(engine.plan.setup))
    moving, sides = _moving(part.coefficients), [part.coefficients.dc_dtheta(side) for side in ("left", "right")]
    assert np.any(sides[0] != sides[1])
    here = np.any([side != 0 for side in sides], axis=(0, 1, 3))
    assert not np.any(here & ~moving) and np.sum(moving) > np.sum(here)
    names = [key for key, moves in zip(part.solved.coefficient_keys, moving.tolist(), strict=True) if moves]
    assert all(any(zone in key for key in names) for zone in ("x0.a", "x0.b")) and not any(key.startswith("wall:") for key in names)


def test_the_moving_set_follows_the_materials_of_each_evaluation(search: _Search) -> None:
    """同一個開好的模型一路換材料：兩區都不貼、貼一區、兩區都貼（停在刀與刀之間）、換一種棉。每一次都照當次的材料重看，不沿用前一次。"""
    engine, setup = search.ready.engine, search.ready.engine.plan.setup
    context = problem_for(search.ready.project, engine).templates
    here, at = setup.designs, np.asarray((0.062, 0.031, 0.093, 0.0))
    only_a, other = swap(here, start_theta(setup), "x0@b", "none", context), swap(here, start_theta(setup), "x0@a", "glass_wool_24k", context)
    points = [_evaluated(DirectChainObjective(engine, designs), np.asarray(theta, dtype=np.float64))
              for designs, theta in (swap(*only_a, "x0@a", "none", context), only_a)]
    points += [_same_answer(DirectChainObjective(engine, here), at), _evaluated(DirectChainObjective(engine, other[0]), np.asarray(other[1]))]
    sets = list[set[str]]()
    for point in points:
        moving = _moving(point.coefficients).tolist()
        assert np.isfinite(point.score).all() and point.solved.computed_coefficients is not None
        assert point.solved.computed_coefficients.tolist() == moving
        sets.append({key for key, moves in zip(engine.fixed.coefficient_keys, moving, strict=True) if moves})
    none, one, two, changed = sets
    assert not none and one and one < two and changed and all("x0.a" in key for key in one)


def test_one_moving_coefficient_left_out_stops_the_search(search: _Search, monkeypatch: pytest.MonkeyPatch) -> None:
    """會動的係數少算任何一個，這一點就報錯：不給少了一塊的斜率，也不留下這一點的答案。"""
    engine, given = search.ready.engine, DirectEngine.sweep
    objective, theta = DirectChainObjective(engine, engine.plan.designs), start_theta(engine.plan.setup)
    coefficients = objective.materials.evaluate(theta, derivative=True)[0]
    moving, whole = _moving(coefficients), given(engine, coefficients.coefficients, need_derivative=True)
    assert whole.dp_dc is not None
    for gone in np.flatnonzero(moving)[[0, moving.sum() // 2, -1]].tolist():
        mask = moving & (np.arange(moving.size) != gone)
        short = dataclasses.replace(whole, dp_dc=whole.dp_dc[..., mask], computed_coefficients=mask)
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

