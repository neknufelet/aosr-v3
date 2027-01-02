"""直解的往下走與候選確認迴圈（#2216）：每一步守上下界與總深、一輪怎麼收候選、停在哪、斷了怎麼接。

目標是手算得出的二次式，走直解交給找法的同一個介面；帳本是直解那兩版（主帳本 v8、換樣板帳本 v5）。
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.material_gradient import DescentSettings, MaterialGradientSettings
from aosr.gradient import descent, folder_files, search_steps
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import template_ledger as templates
from aosr.gradient.extra_depth import DepthSpan, InterfaceSlopes, KinkedGradient
from tests.engine import _direct_engine_cases as case

type Floats = NDArray[np.float64]
type Phase = tuple[str, int | None, str | None]

GAP50, PLAIN24, WOOL, WOOL24 = "glass_wool_48k_50mm_gap50", "glass_wool_24k_50mm", "glass_wool_48k", "glass_wool_24k"
# 梯度那把尺：相對 5e-8 加絕對 2e-9。
GRADIENT_REL, GRADIENT_ABS = 5e-8, 2e-9
UNSCORABLE_JUMP = "候選跳點不可估"
D_THICK = 6  # 四面題 θ 的次序：a、b、c 各棉厚與空腔，d 只有棉厚


@pytest.fixture(autouse=True, scope="module")
def doubles() -> Iterator[None]:
    with case.doubles():
        yield


# ---- 往下走：上下界、總深、投影梯度、停止原因 ----

class _Walk(NamedTuple):
    """一段往下走：目標、上下界、總深上限（棉厚格、空腔格、上限）、設定與走出來的結果。"""

    bowl: case.Bowl
    lower: Floats
    upper: Floats
    pairs: tuple[tuple[int, int, float], ...]
    settings: DescentSettings
    found: descent.DescentResult

    def slope(self, theta: Floats) -> Floats:
        return np.asarray(2.0 * self.bowl.weight * (theta - self.bowl.target), dtype=np.float64)

    @property
    def points(self) -> list[Floats]:
        return [np.asarray(step.theta) for step in self.found.steps]


def _walk(weight: Sequence[float], target: Sequence[float], *, slanted: bool, max_steps: int | None = None) -> _Walk:
    """兩面 48K（棉厚、空腔各兩格）從樣板的 5／5 公分起步；``slanted`` 為假就只守上下界，不管總深。"""
    case_ = case.LoopCase(surfaces=(("a", GAP50), ("b", GAP50)))
    settings = case_.settings.descent if max_steps is None else case_.settings.descent.model_copy(update={"max_steps": max_steps})
    lower, upper = descent.design_bounds(case_.designs)
    limits, bowl = descent.depth_limits(case_.designs) if slanted else (), case.Bowl(weight, target)
    found = descent.projected_descent(bowl.objective(), descent.baseline_theta(case_.designs), (lower, upper), settings, limits=limits)
    pairs = tuple((limit.thickness_index, limit.cavity_index, limit.max_total_m) for limit in limits if limit.cavity_index is not None)
    return _Walk(bowl, np.asarray(lower), np.asarray(upper), pairs, settings, found)


WALKS: Final[Mapping[str, Callable[[], _Walk]]] = {
    # a 面想要棉 25＋空腔 20 公分：放不下，停在總深 30 公分那條斜邊上；b 面在裡面就停。
    "slanted": lambda: _walk((10.0, 14.0, 12.0, 10.0), (0.16, 0.20, 0.12, 0.08), slanted=True),
    # 只守上下界：a 面的空腔想到 40 公分，貼在 25 公分的上界。
    "box_only": lambda: _walk((10.0, 10.0, 12.0, 10.0), (0.12, 0.40, 0.12, 0.08), slanted=False),
    "capped": lambda: _walk((10.0, 14.0, 12.0, 10.0), (0.16, 0.20, 0.12, 0.08), slanted=True, max_steps=2),
}


@pytest.fixture(scope="module")
def walks() -> dict[str, _Walk]:
    return {name: build() for name, build in WALKS.items()}


def _masked(walk: _Walk, theta: Floats, slope: Floats) -> Floats:
    """貼著上下界還往外推的那幾格歸零。"""
    return np.where(((theta <= walk.lower) & (slope > 0.0)) | ((theta >= walk.upper) & (slope < 0.0)), 0.0, slope)


def _on_slant(theta: Floats, pair: tuple[int, int, float]) -> bool:
    wool, cavity, top = pair
    return bool(theta[wool] + theta[cavity] >= top - descent.DEPTH_EDGE_ULPS * np.spacing(top))


def _cone_norm(direction: Floats, normals: Sequence[Floats]) -> float:
    """方向投到「每條法向都不往外」那個錐裡的長度：在不受限的方向與每條邊上的兩個方向裡逐一試，取推得最多的那個。

    跟產品「逐條邊投影取最近」是兩種算法。"""
    size = float(np.linalg.norm(direction))
    trials = [direction / size] if size > 0.0 else []
    for normal in normals:
        tangent = np.asarray([-normal[1], normal[0]]) / np.linalg.norm(normal)
        trials += [tangent, -tangent]
    return max([0.0, *(float(direction @ unit) for unit in trials if all(float(normal @ unit) <= 1e-12 for normal in normals))])


def _tangent_norm(walk: _Walk, theta: Floats, slope: Floats) -> float:
    """考卷自己算的投影梯度大小：先逐格遮上下界；貼在總深斜邊上的那一面，整面的方向投到上下界與斜邊圍成的錐上再量。"""
    masked = _masked(walk, theta, slope)
    total = float(masked @ masked)
    for pair in walk.pairs:
        if not _on_slant(theta, pair):
            continue
        cells, normals = pair[:2], [np.asarray([1.0, 1.0])]
        for axis, index in enumerate(cells):
            normals += [-np.eye(2)[axis]] if theta[index] <= walk.lower[index] else []
            normals += [np.eye(2)[axis]] if theta[index] >= walk.upper[index] else []
        total += _cone_norm(-slope[list(cells)], normals) ** 2 - float(np.sum(masked[list(cells)] ** 2))
    return float(np.sqrt(total))


@pytest.mark.parametrize("name", list(WALKS))
def test_every_step_goes_down_inside_the_limits_and_the_stop_is_what_the_numbers_say(walks: dict[str, _Walk], name: str) -> None:
    """分數只准變好、不出上下界與總深、每一步都真的降得夠多（Armijo）；停止原因跟記下的數字對得上，求值次數不少於走過的步。"""
    walk = walks[name]
    steps, settings, points = walk.found.steps, walk.settings, walk.points
    values, norms = [step.value for step in steps], [step.gradient_norm for step in steps]
    assert len(steps) >= 3 and all(after <= before for before, after in zip(values, values[1:], strict=False)) and values[-1] < values[0]
    assert all(bool(np.all((walk.lower <= theta) & (theta <= walk.upper))) for theta in points)
    assert all(theta[wool] + theta[cavity] <= top for theta in points for wool, cavity, top in walk.pairs)
    assert walk.found.evaluations == walk.bowl.counter[0] >= len(steps)
    assert all(settings.min_step <= step.step_size <= settings.initial_step for step in steps[1:])
    for theta, after, value, value_after in zip(points, points[1:], values, values[1:], strict=False):
        assert value_after <= value + settings.armijo_constant * float(walk.slope(theta) @ (after - theta))
    assert walk.found.theta.tobytes() == points[-1].tobytes() and len(steps) - 1 <= settings.max_steps
    if name == "capped":
        assert walk.found.stop_reason == descent.STOP_MAX_STEPS and len(steps) - 1 == settings.max_steps and norms[-1] >= settings.gradient_norm_stop
    else:
        assert walk.found.stop_reason == descent.STOP_GRADIENT and norms[-1] < settings.gradient_norm_stop
    assert all(norm >= settings.gradient_norm_stop for norm in norms[:-1])


def test_the_recorded_slope_leaves_out_the_push_against_the_depth_limit(walks: dict[str, _Walk]) -> None:
    """每一步記的梯度大小都是投影過的：停下那一點貼在「棉厚＋空腔＝上限」的斜邊、還想往外走，扣掉往外推的那部分才停得下來。"""
    walk = walks["slanted"]
    for theta, step in zip(walk.points, walk.found.steps, strict=True):
        expected = _tangent_norm(walk, theta, walk.slope(theta))
        assert abs(step.gradient_norm - expected) <= GRADIENT_REL * expected + GRADIENT_ABS, step.step
    last, slope = walk.points[-1], walk.slope(walk.points[-1])
    pushed = [pair for pair in walk.pairs if _on_slant(last, pair) and slope[pair[0]] + slope[pair[1]] < 0.0]
    assert [pair[:2] for pair in pushed] == [(0, 1)]
    raw, boxed = float(np.linalg.norm(slope)), float(np.linalg.norm(_masked(walk, last, slope)))
    assert min(raw, boxed) >= walk.settings.gradient_norm_stop > walk.found.steps[-1].gradient_norm


def test_the_recorded_slope_leaves_out_the_push_against_the_upper_bound(walks: dict[str, _Walk]) -> None:
    """只守上下界：空腔貼在上界還想再深，那一格不算；沒扣掉的話梯度還在門檻之上，永遠不會判收斂。"""
    walk = walks["box_only"]
    for theta, step in zip(walk.points, walk.found.steps, strict=True):
        expected = float(np.linalg.norm(_masked(walk, theta, walk.slope(theta))))
        assert abs(step.gradient_norm - expected) <= GRADIENT_REL * expected + GRADIENT_ABS, step.step
    last, slope = walk.points[-1], walk.slope(walk.points[-1])
    assert [index for index in range(4) if last[index] >= walk.upper[index] and slope[index] < 0.0] == [1]
    assert walk.found.steps[-1].gradient_norm < walk.settings.gradient_norm_stop <= float(np.linalg.norm(slope))


# ---- 候選確認迴圈：整場各跑一次，考卷只讀 ----

def _hand_bound(settings: MaterialGradientSettings, candidates: int) -> int:
    """自己數的一輪最壞求值次數：梯度 1 次；基準與每個候選各一段重調，起點 1 次＋K 步 × 每步最多試幾次。"""
    walk = settings.descent
    trials = sum(1 for power in range(200) if walk.initial_step * walk.backtrack_ratio ** power >= walk.min_step)
    return 1 + (candidates + 1) * (1 + settings.retune.steps * trials)


BOUND: Final = _hand_bound(case.settings_with(), 3)


class _Run(NamedTuple):
    made: case.LoopCase
    path: Path
    result: loop.LoopResult
    calls: int
    rows: tuple[ledger.MaterialGradientRow, ...]

    @property
    def decisions(self) -> list[ledger.MaterialGradientRow]:
        return [row for row in self.rows if row.phase == "round_decision"]


def _run(made: case.LoopCase, path: Path) -> _Run:
    made.open(path)
    before = made.calls
    result = loop.run_rounds(made.objective, made.start, made.designs, made.settings, path, made.header)
    return _Run(made, path, result, made.calls - before, made.read(path))


LOOPS: Final[Mapping[str, Callable[[], case.LoopCase]]] = {
    "main": case.LoopCase, "again": case.LoopCase,
    "strict": lambda: case.LoopCase({"candidates": {"improvement_threshold": 1.0e6}}),
    "no_candidates": lambda: case.LoopCase(only_one_thickness=True),
    "max_rounds": lambda: case.LoopCase({"candidates": {"max_rounds": 1}}),
    "budget_fit": lambda: case.LoopCase({"candidates": {"max_evaluations": BOUND}}),
    "budget_closed": lambda: case.LoopCase({"candidates": {"max_evaluations": BOUND - 1}}),
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, _Run]:
    folder = tmp_path_factory.mktemp("loops")
    return {name: _run(build(), folder / f"{name}.jsonl") for name, build in LOOPS.items()}


def _decision(row: ledger.MaterialGradientRow) -> ledger.RoundDecision:
    assert row.decision is not None
    return row.decision


def _segments(rows: Sequence[ledger.MaterialGradientRow]) -> dict[tuple[int | None, str | None], list[ledger.MaterialGradientRow]]:
    """（輪號、候選，基準是 None）→ 那一段重調的列。"""
    found: dict[tuple[int | None, str | None], list[ledger.MaterialGradientRow]] = {}
    for row in rows:
        if row.phase in ("baseline_retune", "candidate_retune"):
            found.setdefault((row.round, row.candidate if row.phase == "candidate_retune" else None), []).append(row)
    return found


def _handed(rows: Sequence[ledger.MaterialGradientRow], round_index: int) -> ledger.MaterialGradientRow:
    """這一輪從哪一點起：上一輪決定交出去的；第 0 輪是前段最後一列。"""
    if round_index == 0:
        return [row for row in rows if row.round is None][-1]
    return next(row for row in rows if row.phase == "round_decision" and row.round == round_index - 1)


def test_each_branch_retunes_only_the_cavities_for_at_most_k_steps(runs: dict[str, _Run]) -> None:
    """基準從這一輪的起點、候選從自己的跳點起，各自最多 K 步、棉厚一格不動；跳點只動一面；停止原因跟步數、改善、步長對得上。"""
    run = runs["main"]
    settings, names = run.made.settings, run.made.header.variable_names
    wool = np.asarray([name.endswith("layer1.thickness_m") for name in names])
    segments = _segments(run.rows)
    assert len(segments) >= 8
    for (round_index, candidate), rows in segments.items():
        assert round_index is not None and len(rows) - 1 <= settings.retune.steps
        assert len({np.asarray(row.theta())[wool].tobytes() for row in rows}) == 1
        last, taken = rows[-1], len(rows) - 1
        if last.stop_reason == descent.STOP_MAX_STEPS:
            assert taken == settings.retune.steps
        elif last.stop_reason == descent.STOP_SMALL_GAIN:
            assert 1 <= taken < settings.retune.steps and settings.retune.improvement_stop is not None
            assert rows[-2].value - last.value <= settings.retune.improvement_stop
        else:
            assert last.stop_reason == descent.STOP_STEP and last.final_trial_step is not None and last.final_trial_step < settings.descent.min_step
        start = _handed(run.rows, round_index)
        if candidate is None:
            assert rows[0].theta_hex == start.theta_hex
            continue
        jump = next(row for row in run.rows if row.phase == "candidate_jump" and row.round == round_index and row.candidate == candidate)
        assert jump.theta_hex == rows[0].theta_hex and jump.jump is not None
        before, after = np.asarray(start.theta()), np.asarray(jump.theta())
        assert (after - before).tolist() == [float.fromhex(value) for value in jump.jump.delta_hex]
        assert {name.split(".")[0] for name, one, other in zip(names, before, after, strict=True) if one != other} == {candidate.split(":")[0]}


@pytest.mark.parametrize("name", ["main", "strict"])
def test_only_the_best_above_the_threshold_is_accepted_and_handed_over_retuned(runs: dict[str, _Run], name: str) -> None:
    """改善超過門檻的裡面收最好的、交出它重調過的那一點；都沒過就交出重調過的基準；分數一輪比一輪不差。"""
    run = runs[name]
    segments, threshold = _segments(run.rows), run.made.settings.candidates.improvement_threshold
    for row in run.decisions:
        decision, previous = _decision(row), _handed(run.rows, int(row.round or 0))
        baseline = segments[row.round, None]
        tried = {candidate: rows for (number, candidate), rows in segments.items() if number == row.round and candidate is not None}
        improvements = {candidate: baseline[-1].value - rows[-1].value for candidate, rows in tried.items()}
        best = max(improvements, key=lambda item: improvements[item])
        chosen = tried[best][-1] if improvements[best] > threshold else baseline[-1]
        assert decision.threshold == threshold and decision.accepted == (best if improvements[best] > threshold else None)
        assert row.theta_hex == chosen.theta_hex and row.value <= baseline[0].value and row.value <= previous.value
    if name == "strict":
        assert [row.round for row in run.decisions] == [0] and run.rows[-1].stop_reason == descent.LOOP_STOP_NO_IMPROVEMENT


def test_an_improvement_equal_to_the_threshold_is_not_accepted() -> None:
    """門檻設成這一輪真的改善了多少：不接受；小一個浮點數就接受。兩次量到的改善逐位相同。"""
    def best_of(threshold: float) -> tuple[float, loop.RoundResult]:
        found = case.LoopCase({"candidates": {"improvement_threshold": threshold}}).one_round()
        return max(item.improvement for item in found.confirmed if item.improvement is not None), found

    measured, _ = best_of(case.settings_with().candidates.improvement_threshold)
    assert measured > case.settings_with().candidates.improvement_threshold
    same, equal = best_of(measured)
    assert same == measured and equal.accepted is None and equal.stop_reason == descent.LOOP_STOP_NO_IMPROVEMENT
    again, below = best_of(float(np.nextafter(measured, -np.inf)))
    assert again == measured and below.accepted is not None and below.stop_reason is None


def test_the_counted_evaluations_are_the_ones_really_made(runs: dict[str, _Run]) -> None:
    """帳上的求值次數等於目標真的被叫了幾次；每一輪是梯度一次加各段重調；一輪的最壞值等於自己數的。"""
    run = runs["main"]
    assert run.result.evaluations == run.calls == _decision(run.rows[-1]).total_evaluations
    for row in run.decisions:
        assert _decision(row).round_evaluations == 1 + sum(item.evaluations or 0 for item in run.rows if item.round == row.round)
    made = case.LoopCase()
    before = made.calls
    found = made.one_round()
    assert found.evaluations == made.calls - before > 5 and found.bound == _hand_bound(made.settings, len(found.candidates)) == BOUND


def test_a_round_without_improvement_ends_the_loop_and_a_rerun_is_identical(runs: dict[str, _Run]) -> None:
    """最後一輪沒有一個過門檻就停、寫對原因，前面每輪都收了一個；同一題再跑一次，帳本除了秒數逐格相同。"""
    run = runs["main"]
    assert case.without_seconds(run.path) == case.without_seconds(runs["again"].path)
    assert run.rows[-1].stop_reason == run.result.stop_reason == descent.LOOP_STOP_NO_IMPROVEMENT
    assert len(run.decisions) >= 3 and _decision(run.rows[-1]).accepted is None
    assert all(_decision(row).accepted is not None for row in run.decisions[:-1])
    assert len(run.result.rounds) == len(run.decisions) and case.hexes(run.result.theta) == run.rows[-1].theta_hex


def test_without_a_neighbouring_size_the_loop_stops_at_once(runs: dict[str, _Run]) -> None:
    """每一族只剩一種厚度：沒有東西可跳，只算一次梯度就停、那一點原樣交回。"""
    run = runs["no_candidates"]
    (row,) = run.decisions
    assert row is run.rows[-1] and row.stop_reason == descent.LOOP_STOP_NO_CANDIDATES
    assert _decision(row).outcomes == () and _decision(row).round_evaluations == _decision(row).total_evaluations == run.calls == 1
    assert row.theta_hex == run.rows[0].theta_hex


def test_the_round_limit_ends_the_loop(runs: dict[str, _Run]) -> None:
    """上限一輪：那一輪收了一個、還有得改也停，原因是輪數到上限。"""
    (row,) = runs["max_rounds"].decisions
    assert row.stop_reason == descent.LOOP_STOP_MAX_ROUNDS and _decision(row).accepted is not None


@pytest.mark.parametrize(("name", "limit"), [("budget_fit", BOUND), ("budget_closed", BOUND - 1)])
def test_the_evaluation_limit_ends_the_loop_with_matching_numbers(runs: dict[str, _Run], name: str, limit: int) -> None:
    """上限剛好一輪最壞值：第一輪開得了、第二輪放不下；再少一次就連第一輪都不開。帳上的累計加下一輪最壞值真的超過上限。"""
    run = runs[name]
    (row,) = run.decisions
    decision = _decision(row)
    assert row.stop_reason == descent.LOOP_STOP_MAX_EVALUATIONS and decision.next_round_bound == BOUND
    assert decision.total_evaluations + BOUND > limit >= decision.total_evaluations == run.calls
    if name == "budget_closed":
        assert (run.calls, decision.round_evaluations, decision.outcomes) == (0, 0, ()) and row.theta_hex == run.rows[0].theta_hex
    else:
        assert decision.accepted is not None and decision.round_evaluations > 0


# ---- 斷了再接 ----

def _boundary_class(phases: Sequence[Phase], keep: int) -> tuple[int, str, str]:
    """留前 ``keep`` 列時斷在哪一種地方：（輪號，前段是 -1；段別；在同一段裡的位置：只一列／段首／段中／段尾／決定前）。"""
    index = keep - 1
    phase, round_index, _ = phases[index]
    before = index > 0 and phases[index - 1] == phases[index]
    after = index + 1 < len(phases) and phases[index + 1] == phases[index]
    place = {(False, False): "只一列", (False, True): "段首", (True, True): "段中", (True, False): "段尾"}[(before, after)]
    if index + 1 < len(phases) and phases[index + 1][0] == "round_decision":
        place = "決定前"
    return (-1 if round_index is None else round_index, phase, place)


def _resume_boundaries(phases: Sequence[Phase]) -> list[int]:
    """每一種斷法取第一個列界，不抽樣。"""
    first: dict[tuple[int, str, str], int] = {}
    for keep in range(1, len(phases) + 1):
        first.setdefault(_boundary_class(phases, keep), keep)
    return sorted(first.values())


def test_resuming_at_every_kind_of_boundary_matches_one_run(runs: dict[str, _Run], tmp_path: Path) -> None:
    """斷在每一種地方（哪一輪、哪一段、段首段中段尾、決定之前）再接，帳本除了秒數都跟一口氣跑完相同。"""
    run = runs["main"]
    phases = [(row.phase, row.round, row.candidate) for row in run.rows]
    keeps = _resume_boundaries(phases)
    assert {_boundary_class(phases, keep) for keep in keeps} == {_boundary_class(phases, keep) for keep in range(1, len(phases) + 1)}
    assert {index for index, row in enumerate(run.rows) if row.phase == "round_decision"} <= set(keeps)
    whole = case.without_seconds(run.path)
    for keep in keeps:
        cut = case.cut_copy(run.path, tmp_path / f"cut{keep:04d}.jsonl", keep)
        case.LoopCase().resume(cut)
        assert case.without_seconds(cut) == whole, keep


def test_a_finished_ledger_is_handed_back_without_a_single_evaluation(runs: dict[str, _Run], tmp_path: Path) -> None:
    """已經收尾的帳本再接續：恰好零次求值、檔案一個位元都不變、交回同一個結果；設定換過就拒收。整場的資料夾也一樣。"""
    run, made = runs["main"], case.LoopCase()
    copy = case.cut_copy(run.path, tmp_path / "finished.jsonl", len(run.rows))
    before = made.calls
    found = made.resume(copy)
    assert made.calls - before == 0
    assert copy.read_bytes() == run.path.read_bytes()
    assert case.hexes(found.theta) == case.hexes(run.result.theta) and found.stop_reason == run.result.stop_reason
    with pytest.raises(ValueError, match="settings_fingerprint"):
        loop.resume_rounds(made.objective, made.designs, made.settings, copy, made.header.model_copy(update={"settings_fingerprint": "f" * 64}))
    whole = case.FolderCase({"templates": {"max_rounds": 1}, "candidates": {"max_rounds": 1}}, allowed={
        "x0": (WOOL, WOOL24), "floor": (WOOL,), "ceiling": ("none",), "xL": (WOOL,), "y0": ("none",), "yL": (WOOL24,)})
    folder = tmp_path / "whole"
    folder.mkdir()
    first = whole.start(folder)
    books = [(folder / name).read_bytes() for name in (folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE)]
    whole.counter[0] = 0
    assert whole.resume(folder) == first and whole.counter[0] == 0
    assert [(folder / name).read_bytes() for name in (folder_files.LEDGER_FILE, folder_files.TEMPLATES_FILE)] == books


def test_the_loop_only_starts_from_the_point_the_ledger_ends_at(runs: dict[str, _Run], tmp_path: Path) -> None:
    """起點不是帳本前段最後那一點、或帳本已經有迴圈的列：都在求值之前拒收；照帳本那一點就開得了。"""
    made = case.LoopCase()
    path = tmp_path / "pre.jsonl"
    made.open(path)
    moved, before = made.start.copy(), made.calls
    moved[1] /= 2.0
    with pytest.raises(ValueError, match="逐位"):
        loop.run_rounds(made.objective, moved, made.designs, made.settings, path, made.header)
    with pytest.raises(ValueError, match="resume_rounds"):
        loop.run_rounds(made.objective, made.start, made.designs, made.settings, runs["main"].path, made.header)
    assert made.calls == before and len(made.read(path)) == 1
    loop.run_rounds(made.objective, made.start, made.designs, made.settings, path, made.header)
    assert case.without_seconds(path) == case.without_seconds(runs["main"].path)


# ---- 左右聲道的硬底線：看重調之後那一點 ----

type Breach = Callable[[case.Vector], bool]


def _d_thick(theta: case.Vector) -> bool:
    """分數最好的那個候選（d 加厚，好 1.0 分）會超線；次好的 c 加厚（好 0.75 分）不會。"""
    return bool(theta[D_THICK] > 0.075)


def _leaves_after_retune(theta: case.Vector) -> bool:
    """起點空腔 5 公分本來就超線、重調一步到 4.6 公分就走出來；d 加厚那一個重調完仍超線。"""
    return bool(theta[1] > 0.048) or _d_thick(theta)


def _breached_run(path: Path, breach: Breach, override: Mapping[str, object] | None = None) -> tuple[ledger.MaterialGradientRow, ...]:
    """整場換厚度；截在第一輪第一段候選重調之後再接，要重算出同一本。"""
    def made() -> case.LoopCase:
        return case.LoopCase({"candidates": dict(override or {})}, breached=breach)

    run = _run(made(), path)
    keep = next(index for index, row in enumerate(run.rows) if row.phase == "candidate_retune") + 1
    cut = case.cut_copy(path, path.with_suffix(".cut.jsonl"), keep)
    made().resume(cut)
    assert case.without_seconds(cut) == case.without_seconds(path)
    return run.rows


def test_a_thickness_round_takes_the_next_best_that_stays_clean(tmp_path: Path) -> None:
    """最好的候選會讓左右聲道超線：改收次好、沒超線的，一路到停都不超線；帳本記得出每個候選有沒有超線。"""
    rows = _breached_run(tmp_path / "ledger.jsonl", _d_thick)
    first = next(row.decision for row in rows if row.decision is not None)
    assert first.accepted == "c:thicker" and first.baseline_floor_breached is False
    assert {item.candidate: item.matching_floor_breached for item in first.outcomes} == {"d:thicker": True, "c:thicker": False, "b:thicker": False}
    assert max(first.outcomes, key=lambda item: item.improvement or 0.0).candidate == "d:thicker"
    assert rows[-1].theta()[D_THICK] == 0.05 and rows[-1].matching_floor_breached is False
    assert all(_decision(row).accepted != "d:thicker" for row in rows if row.decision is not None)


@pytest.mark.parametrize(("breach", "threshold", "accepted"), [
    (_d_thick, 0.8, None), (lambda theta: True, 0.05, "d:thicker"), (lambda theta: False, 0.05, "d:thicker"), (_leaves_after_retune, 0.05, "c:thicker"),
], ids=["next_best_below_threshold", "already_breached", "never_breached", "retuned_out_of_breach"])
def test_a_thickness_round_judges_the_breach_after_the_retune(breach: Breach, threshold: float, accepted: str | None, tmp_path: Path) -> None:
    """超不超線看重調之後那一點：次好的不到門檻就都不收、門檻不放寬；本來就超線的不擋；重調走得出來的算沒超線。"""
    rows = _breached_run(tmp_path / "ledger.jsonl", breach, {"max_rounds": 1, "improvement_threshold": threshold})
    decision = next(row.decision for row in rows if row.decision is not None)
    assert decision.accepted == accepted and decision.threshold == threshold
    assert [item.improvement for item in decision.outcomes] == pytest.approx([1.0, 0.75, 0.5])


SWAPS: Final = {"floor": ("none",), "ceiling": (WOOL, "none"), "x0": (WOOL, WOOL24), "xL": (WOOL,), "y0": (WOOL,), "yL": (WOOL,)}

type SurfaceBreach = Callable[[case.Surfaces, case.Vector], bool]


def _swapping(breached: SurfaceBreach | None = None, blank: SurfaceBreach | None = None, **override: Mapping[str, object]) -> case.TemplateCase:
    """六面只准前牆換 24K（好 1.0 分）與天花板不貼（好 0.6 分）。"""
    return case.TemplateCase(override, context={"allowed": SWAPS}, header={"allowed_targets": SWAPS}, breached=breached, blank=blank)


def _swapped_front(surfaces: case.Surfaces, theta: case.Vector) -> bool:
    return dict(surfaces)["x0"] == PLAIN24


def _swapped_front_or_wide(surfaces: case.Surfaces, theta: case.Vector) -> bool:
    """起點（天花板那一面空腔 5 公分）本來就超線、重調一步走出來；前牆換 24K 的重調完仍超線。"""
    return _swapped_front(surfaces, theta) or (dict(surfaces)["ceiling"] is not None and bool(theta[1] > 0.048))


def test_a_template_round_takes_the_next_best_that_stays_clean(tmp_path: Path) -> None:
    """換材料最好的會超線：先收次好的（天花板不貼），下一輪前牆仍不收、停下；斷在半途再接是同一本；把超線旗標改掉就讀不回來。"""
    path = tmp_path / "templates.jsonl"
    made = _swapping(_swapped_front)
    made.run(path)
    rows = made.read(path)
    keep = next(index for index, row in enumerate(rows) if row.phase == "candidate_retune") + 1
    cut = case.cut_copy(path, tmp_path / "cut.jsonl", keep)
    _swapping(_swapped_front).resume(cut)
    assert case.without_seconds(cut) == case.without_seconds(path)
    decisions = [row.decision for row in rows if row.decision is not None]
    assert [item.accepted for item in decisions] == ["ceiling->none", None]
    assert {item.candidate: item.matching_floor_breached for item in decisions[0].outcomes} == {f"x0->{WOOL24}": True, "ceiling->none": False}
    assert dict(rows[-1].surfaces)["x0"] == GAP50 and rows[-1].matching_floor_breached is False
    documents = case.documents(path)
    outcomes = cast(dict[str, list[case.Record]], documents[-1]["decision"])["outcomes"]
    assert outcomes[0]["matching_floor_breached"] is True
    outcomes[0]["matching_floor_breached"] = False
    with pytest.raises(ValueError, match="超線|決定|候選"):
        templates.read_template_ledger(case.write_documents(cut, documents))


@pytest.mark.parametrize(("breached", "threshold", "accepted"), [
    (_swapped_front, 0.8, None), (lambda surfaces, theta: True, 0.05, f"x0->{WOOL24}"), (lambda surfaces, theta: False, 0.05, f"x0->{WOOL24}"),
    (_swapped_front_or_wide, 0.05, "ceiling->none"),
], ids=["next_best_below_threshold", "already_breached", "never_breached", "retuned_out_of_breach"])
def test_a_template_round_judges_the_breach_after_the_retune(breached: SurfaceBreach, threshold: float, accepted: str | None) -> None:
    """換材料也看重調之後那一點，四種情形跟換厚度同一條規則；分數最好的照排在前面，只是不收。"""
    found = _swapping(breached, candidates={"improvement_threshold": threshold}).one_round()
    assert (None if found.accepted is None else found.accepted.quick.candidate_id) == accepted
    assert [item.quick.candidate_id for item in found.retuned][:2] == [f"x0->{WOOL24}", "ceiling->none"]


# ---- 算不出分數的候選 ----

def _finite(rows: Sequence[ledger.MaterialGradientRow] | Sequence[templates.TemplateRow]) -> bool:
    return all(np.isfinite(row.value) and all(item is not None and np.isfinite(item) for item in row.components) for row in rows)


def test_a_candidate_without_a_score_is_listed_as_rejected_and_never_chosen(tmp_path: Path) -> None:
    """每個跳到別的厚度的候選都算不出分數：決定裡記淘汰原因、不被選上，帳本沒有一格不是數字。"""
    made = case.LoopCase(blank=lambda theta: bool(np.any(theta[::2] != 0.05)))
    run = _run(made, tmp_path / "ledger.jsonl")
    (row,) = run.decisions
    outcomes = _decision(row).outcomes
    assert len(outcomes) == 3 and _decision(row).accepted is None and _finite(run.rows)
    assert {item.rejection for item in outcomes} == {UNSCORABLE_JUMP} and all(item.value is None and item.improvement is None for item in outcomes)
    assert row.stop_reason == descent.LOOP_STOP_NO_IMPROVEMENT and not any(item.phase == "candidate_retune" for item in run.rows)


def _after_the_quick_look(surfaces: case.Surfaces) -> SurfaceBreach:
    """每種換法快速評分那一次算得出來、開始重調就算不出來；``surfaces`` 是起點，永遠算得出來。"""
    seen: dict[case.Surfaces, int] = {}

    def blank(found: case.Surfaces, theta: case.Vector) -> bool:
        seen[found] = seen.get(found, 0) + 1
        return found != surfaces and seen[found] > 1
    return blank


@pytest.mark.parametrize("when", ["every_quick", "one_quick", "at_retune"])
def test_a_batch_with_unscorable_swaps_resumes_to_the_same_ledger(tmp_path: Path, when: str) -> None:
    """換材料那一批裡有算不出來的（全部、只有一個、評得出來但重調算不出來）：列名淘汰、不選它；在每一個列界斷掉再接都是同一本、同一個結果。"""
    start: case.Surfaces = _swapping().surfaces
    first = "ceiling->none"

    def made() -> case.TemplateCase:
        looks: dict[str, SurfaceBreach] = {
            "every_quick": lambda surfaces, theta: surfaces != start,
            "one_quick": lambda surfaces, theta: dict(surfaces)["ceiling"] is None,
            "at_retune": _after_the_quick_look(start)}
        return _swapping(blank=looks[when], templates={"max_rounds": 1, "max_per_round": 2}, retune={"steps": 1})

    path = tmp_path / "templates.jsonl"
    whole, reader = made().run(path), made()
    rows = reader.read(path)
    decision = rows[-1].decision
    assert decision is not None and _finite(rows)
    refused = [item.candidate for item in decision.outcomes if item.rejection is not None]
    assert tuple(decision.rejected_quick) == tuple(rows[0].rejected_quick) and tuple(refused) == tuple(rows[0].rejected_candidates)
    assert (set(decision.rejected_quick), set(refused), decision.accepted) == {
        "every_quick": ({f"x0->{WOOL24}", first}, set(), None), "one_quick": ({first}, set(), f"x0->{WOOL24}"),
        "at_retune": (set(), {f"x0->{WOOL24}", first}, None)}[when]
    for keep in range(len(rows) + 1):
        cut = case.cut_copy(path, tmp_path / f"cut{keep}.jsonl", keep)
        again = made().resume(cut)
        assert case.without_seconds(cut) == case.without_seconds(path), keep
        assert (again.surfaces, case.hexes(again.theta), again.value) == (whole.surfaces, case.hexes(whole.theta), whole.value), keep


@pytest.mark.parametrize("book", ["material", "template"])
def test_the_second_candidate_survives_when_the_first_is_unscorable(tmp_path: Path, book: str) -> None:
    """第一個候選算不出來、第二個有效：收第二個；斷在它重調寫了一半的地方再接，第二個不會跟著丟掉。"""
    path, cut, phases = tmp_path / "book.jsonl", tmp_path / "cut.jsonl", list[str]()
    if book == "material":
        def loops() -> case.LoopCase:
            return case.LoopCase({"candidates": {"max_rounds": 1}}, blank=_d_thick)

        run = _run(loops(), path)
        decision = _decision(run.rows[-1])
        phases += (row.phase for row in run.rows)
        assert decision.outcomes[0].candidate == "d:thicker" and decision.outcomes[0].rejection == UNSCORABLE_JUMP
        assert decision.accepted == decision.outcomes[1].candidate == "c:thicker"
        keep = phases.index("candidate_retune") + 1
        loops().resume(case.cut_copy(path, cut, keep))
    else:
        def swaps() -> case.TemplateCase:
            seen = _after_the_quick_look(_swapping().surfaces)
            return _swapping(blank=lambda surfaces, theta: seen(surfaces, theta) and _swapped_front(surfaces, theta), templates={"max_rounds": 1})

        made = swaps()
        made.run(path)
        rows = made.read(path)
        chosen = rows[-1].decision
        phases += (row.phase for row in rows)
        assert chosen is not None and chosen.outcomes[0].candidate == f"x0->{WOOL24}" and chosen.outcomes[0].rejection is not None
        assert chosen.accepted == chosen.outcomes[1].candidate == "ceiling->none"
        keep = phases.index("candidate_retune") + 1
        swaps().resume(case.cut_copy(path, cut, keep))
    assert phases[keep - 1] == "candidate_retune" and keep < len(phases)
    assert case.without_seconds(cut) == case.without_seconds(path)


# ---- 前段停在半路：每一步落帳，從最後一步接著走（#2217） ----

class _Opening(NamedTuple):
    """四面題從頭跑到候選確認收尾：真的求過的點、兩種問法（只要分數／連斜率）、帳本與最後那一點（叫停的是 None）。"""

    asked: list[tuple[str, tuple[float, ...]]]
    path: Path
    made: case.LoopCase
    theta: Floats | None

    @property
    def rows(self) -> tuple[ledger.MaterialGradientRow, ...]:
        return self.made.read(self.path)


def _opening(path: Path, *, stop_at: int | None = None, wool: float = 0.1,
             change: Callable[[descent.KinkedObjective], descent.KinkedObjective] = lambda objective: objective) -> _Opening:
    """走產品的接續入口：沒有帳本就從頭、有就接著跑；``stop_at`` 是帳本剛好有幾列時叫停（在下一次求值之前）。

    目標帶一個真的界面：總深過 11 公分之後斜率換一段，接著走少記一邊就走到別的地方去。"""
    made, asked = case.LoopCase(wool=wool), list[tuple[str, tuple[float, ...]]]()
    given = made.objective

    def noted(theta: case.Vector) -> tuple[tuple[jax.Array, descent.ObjectiveAux], KinkedGradient]:
        asked.append(("slope", tuple(float(value) for value in theta)))
        found, slope = given.evaluate(theta)
        face = InterfaceSlopes("a.棉面", ((0, 1.0), (1, 1.0)), (0.11,), (0.0, 1e-3))
        room = DepthSpan("a", (0, 1), 0.0, 0.05, 0.3)
        return found, KinkedGradient(slope.direct, (face,), (room,), ())

    def scored(theta: case.Vector) -> tuple[jax.Array, descent.ObjectiveAux]:
        asked.append(("score", tuple(float(value) for value in theta)))
        return given(theta)

    made.objective = change(descent.KinkedObjective(noted, scored))
    case.direct_folder(path.parent)

    def stopping() -> bool:
        return stop_at is not None and path.read_bytes().count(b"\n") - 1 == stop_at

    try:
        theta: Floats | None = np.asarray(search_steps._resume(made.problem(), path, stopping).theta, dtype=np.float64)
    except descent.SearchStopped:
        theta = None
    return _Opening(asked, path, made, theta)


@pytest.fixture(scope="module")
def opening(tmp_path_factory: pytest.TempPathFactory) -> _Opening:
    """一氣呵成的那一場。"""
    return _opening(tmp_path_factory.mktemp("opening") / "ledger.jsonl")


def _downhill(rows: Sequence[ledger.MaterialGradientRow]) -> list[ledger.MaterialGradientRow]:
    return [row for row in rows if row.phase == "descent"]


def test_a_finished_opening_solves_the_snapped_point_once(opening: _Opening) -> None:
    """收好的前段帳本沒有「走到一半」那一格；取規格那一點一開始就連斜率一起算，重調第 0 步是同一點，帳本兩列分數相同（#2286）。"""
    rows, asked = opening.rows, opening.asked
    walked, snap = _downhill(rows), next(row for row in rows if row.phase == "snap")
    assert len(walked) >= 4 and [row.stop_reason is not None for row in walked] == [False] * (len(walked) - 1) + [True]
    assert all("walk" not in item for item in case.documents(opening.path))
    assert {kind for kind, _ in asked} == {"slope"} and asked[walked[-1].evaluations or 0][1] == snap.theta()
    first = rows[snap.step + 1]
    assert (first.phase, first.theta_hex, first.value, first.components) == ("retune", snap.theta_hex, snap.value, snap.components)


@pytest.mark.parametrize(("broken", "words"), [("score", "取規格不可估"), ("slope", "重調不可估"), ("refused", "超出材料範圍")])
def test_a_snapped_point_that_cannot_be_used_stops_where_it_always_did(opening: _Opening, tmp_path: Path, broken: str, words: str) -> None:
    """取規格那一點改成連斜率一起算之後，壞掉時停的地方不變：估不出分數與材料算不了都不寫那一列；只有斜率壞掉就記下那一列、停在重調。"""
    place = next(row for row in opening.rows if row.phase == "snap").theta()

    def spoiled(objective: descent.KinkedObjective) -> descent.KinkedObjective:
        def score(theta: case.Vector, found: tuple[jax.Array, descent.ObjectiveAux]) -> tuple[jax.Array, descent.ObjectiveAux]:
            if tuple(theta.tolist()) != place or broken == "slope":
                return found
            if broken == "refused":
                raise ValueError("超出材料範圍")
            return jnp.asarray(np.nan), found[1]

        def slope(theta: case.Vector) -> tuple[tuple[jax.Array, descent.ObjectiveAux], KinkedGradient]:
            found, given = objective.evaluate(theta)
            return score(theta, found), given._replace(direct=np.full_like(given.direct, np.nan)) if tuple(theta.tolist()) == place else given

        return descent.KinkedObjective(slope, lambda theta: score(theta, objective(theta)))

    path = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError, match=words):
        _opening(path, change=spoiled)
    left = [(row.phase, row.theta_hex, row.value) for row in case.LoopCase(wool=0.1).read(path)]
    assert left == [(row.phase, row.theta_hex, row.value) for row in opening.rows if row.phase in ("descent", *(["snap"] if broken == "slope" else []))]


@pytest.mark.parametrize("done", [1, 2, 3])
def test_a_stopped_descent_goes_on_from_its_last_recorded_step(opening: _Opening, tmp_path: Path, done: int) -> None:
    """走完第 k 步按停：帳本讀得回、剛好記了前 k 步。再開從第 k 步往下算：前面求過的點一個都不再求，兩次加起來的求值逐點等於
    一氣呵成那一場，帳本（秒數除外）與最後那一點也逐位相同。"""
    path = tmp_path / "ledger.jsonl"
    stopped = _opening(path, stop_at=done)
    kept = stopped.rows
    assert stopped.theta is None and [row.phase for row in kept] == ["descent"] * done and kept[-1].stop_reason is None
    assert [(row.theta_hex, row.value, row.step_size) for row in kept] == [(row.theta_hex, row.value, row.step_size) for row in opening.rows[:done]]
    again = _opening(path)
    assert stopped.asked and again.asked and [*stopped.asked, *again.asked] == opening.asked
    assert not {point for _, point in again.asked[:1]} & {row.theta() for row in kept}
    assert case.without_seconds(path) == case.without_seconds(opening.path)
    assert again.theta is not None and opening.theta is not None and again.theta.tobytes() == opening.theta.tobytes()


@pytest.mark.parametrize("tail", [b'{"step": 2, "phase": "desc', b"\x00\xff", b'{"step": 2, "phase": "descent", "round": null}'])
def test_a_half_written_step_is_not_counted(opening: _Opening, tmp_path: Path, tail: bytes) -> None:
    """斷電留下沒換行的半列：切掉另存，從前面完整的那一步接著走，結果跟沒斷過一樣；半列一定不當成走過的一步。"""
    path = tmp_path / "ledger.jsonl"
    _opening(path, stop_at=2)
    path.write_bytes(path.read_bytes() + tail)
    again = _opening(path)
    assert (tmp_path / "ledger.jsonl.partial-tail").read_bytes() == tail + b"\n"
    assert again.asked[0][1] not in {row.theta() for row in opening.rows[:2]}
    assert case.without_seconds(path) == case.without_seconds(opening.path)


# 「走到一半」那一格裡的格號：負的會從尾巴數、超過的續算才爆、真假值會被當成 0 或 1、重複的不是程式寫得出來的。
BAD_CELLS: Mapping[str, case.Record] = {
    "pinned_negative": {"pinned": [-1]}, "pinned_beyond": {"pinned": [999]}, "pinned_bool": {"pinned": [True]}, "pinned_twice": {"pinned": [1, 1]},
    "span_bool": {"spans": [["a", [0, True], 0.0, 0.05, 0.3]]},
    "interface_bool": {"interfaces": [["a.棉面", [[0, 1.0], [True, 1.0]], [0.11], [0.0, 1e-3], 0.0]]}}


@pytest.mark.parametrize("damage", ["broken_json", "short_slope", "too_few_evaluations", "on_a_closed_row", *BAD_CELLS])
def test_a_whole_but_wrong_step_stops_the_resume(tmp_path: Path, damage: str) -> None:
    """有換行卻讀不懂、或「走到一半」那一格對不上的列：讀回來就拒收、不等到續算，檔案一格不動，不當成有效的一步。"""
    path = tmp_path / "ledger.jsonl"
    _opening(path, stop_at=2)
    items = case.documents(path)
    walk = cast(case.Record, items[-1]["walk"])
    if damage == "broken_json":
        path.write_bytes(path.read_bytes() + b'{"step": 2, "phase": "desc\n')
    else:
        if damage == "short_slope":
            walk["direct"] = cast("list[float]", walk["direct"])[:-1]
        elif damage == "too_few_evaluations":
            walk["evaluations"] = 1
        elif damage in BAD_CELLS:
            walk |= BAD_CELLS[damage]
        else:
            items[-1] |= {"stop_reason": descent.STOP_MAX_STEPS, "final_trial_step": 0.1, "evaluations": 3}
        case.write_documents(path, items)
    before = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    with pytest.raises(ValueError):
        case.LoopCase(wool=0.1).read(path)
    with pytest.raises(ValueError):
        _opening(path)
    assert {file.name: file.read_bytes() for file in tmp_path.iterdir()} == before


def test_a_half_descent_without_slopes_is_walked_again(opening: _Opening, tmp_path: Path) -> None:
    """加這一格之前斷電留下的半段沒記偏導：照舊讀得回，從起點重走，結果相同。"""
    path = tmp_path / "ledger.jsonl"
    _opening(path, stop_at=2)
    case.write_documents(path, [{key: value for key, value in item.items() if key != "walk"} for item in case.documents(path)])
    assert len(case.LoopCase().read(path)) == 2
    again = _opening(path)
    assert again.asked == opening.asked and case.without_seconds(path) == case.without_seconds(opening.path)


def test_closing_the_descent_never_loses_a_step(opening: _Opening, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """收好這一段那一下斷掉：一步一步記的那一本原樣還在、沒有留下別的檔；再開不必再求任何一步就收好，接著取規格。"""
    path, steps = tmp_path / "ledger.jsonl", len(_downhill(opening.rows))

    def broken(self: Path, target: Path) -> Path:
        raise OSError("斷電")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="斷電"):
        patch.setattr(Path, "replace", broken)
        _opening(path)
    left = case.LoopCase().read(path)
    assert [row.theta_hex for row in left] == [row.theta_hex for row in opening.rows[:steps]] and left[-1].stop_reason is None
    assert sorted(item.name for item in tmp_path.iterdir()) == ["ledger.jsonl", "project.json"]
    again = _opening(path)
    assert again.asked == opening.asked[_downhill(opening.rows)[-1].evaluations or 0:]
    assert case.without_seconds(path) == case.without_seconds(opening.path)


def _last_digits_off(objective: descent.KinkedObjective) -> descent.KinkedObjective:
    """同一點的分數差最後幾位：顯卡換一個行程重算就是這樣。"""
    def nudged(found: tuple[jax.Array, descent.ObjectiveAux]) -> tuple[jax.Array, descent.ObjectiveAux]:
        value = float(found[0]) * (1.0 + 2.0**-40) + 2.0**-60
        aux = case.solved(value, (value, value, 0.0))
        return jnp.asarray(value), aux

    def evaluate(theta: case.Vector) -> tuple[tuple[jax.Array, descent.ObjectiveAux], KinkedGradient]:
        found, slope = objective.evaluate(theta)
        return nudged(found), slope

    return descent.KinkedObjective(evaluate, lambda theta: nudged(objective(theta)))


@pytest.mark.parametrize("phase", ["descent", "snap"])
def test_a_recorded_point_keeps_its_score_on_another_machine(tmp_path: Path, phase: str) -> None:
    """棉厚一開始就是最好的合法厚度，下降只動空腔：下降最後一步、取規格、重調第 0 步是同一點。換行程重算末幾位不同時，這一點的
    分數照帳本記的，帳本讀得回、前段做得完。"""
    path, still = tmp_path / "ledger.jsonl", 0.05
    (tmp_path / "whole").mkdir()
    whole = _opening(tmp_path / "whole" / "ledger.jsonl", wool=still)
    count = max(row.step for row in whole.rows if row.phase == phase) + 1
    case.cut_copy(whole.path, path, count)
    again = _opening(path, wool=still, change=_last_digits_off)
    rows = again.rows
    snap = next(row for row in rows if row.phase == "snap")
    here = [row for row in rows if row.theta_hex == snap.theta_hex]
    assert [row.phase for row in here[:3]] == ["descent", "snap", "retune"] and len({(row.value, row.components) for row in here}) == 1
    assert rows[:count] == whole.rows[:count] and rows[-1].stop_reason is not None
    assert rows[snap.step + 2].value != whole.rows[snap.step + 2].value  # 新算的點真的用新行程的數字
