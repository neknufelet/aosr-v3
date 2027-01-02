"""直解搜尋的折點選邊、步進與換樣板時間上限（#2208 C1）。純合成數字：不開顯卡、不解方程、不開瀏覽器。

固定薄層的斜率在切面上左右不同。左右看「界面淨位移」，不看單一變數：棉加厚 h、空腔減 h 時「棉厚＋空腔」那個面沒動，
幾何貢獻是 0；照變數各拆一邊會算成 2h。答案全部手算或用另一條路獨立算，不拿產品自己的輸出當答案。
"""
from __future__ import annotations

import ast
import itertools
import json
import math
import shutil
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import DescentSettings, MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import descent as search
from aosr.gradient import descent_stop, extra_depth, template_ledger, template_segment
from aosr.gradient import export_materials
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import template_rounds as rounds
from aosr.gradient.export_materials import checked_wall_designs
from aosr.gradient.folder_files import PROJECT_FILE
from aosr.gradient.result_documents import DIRECT_PROJECT_VERSION
from aosr.gradient.six_category_gpu import SixCategoryChainAux
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
from tests.engine import _material_gradient_templates_probe as probe
from tests.engine._six_search_helpers import six_aux
from tests.engine._material_gradient_cases import KEPT, OFFSETS, START

type Vector = NDArray[np.floating]
type Score = Callable[[Vector], float]
type Slopes = Callable[[Vector], extra_depth.KinkedGradient]

SURFACES: rounds.Surfaces = tuple((str(name), preset) for name, preset in START)
HALF_CM = 2.0 ** -8  # 二的次方：加減都沒有捨入，手算的 0 就是 0
DESCENT = DescentSettings(max_steps=40, initial_step=0.01, backtrack_ratio=0.5, armijo_constant=1e-4,
                          gradient_norm_stop=1e-6, min_step=1e-7, warm_start=True)
WIDE = (np.zeros(2), np.full(2, 0.3))
NOTE = search.SolveNote(1e-13, 1)


def _settings() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def _aux(value: jax.Array, breached: bool = False) -> SixCategoryChainAux:
    low = GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)
    aux = six_aux(value, low)
    return aux._replace(categories=aux.categories._replace(matching_floor_breached=jnp.asarray(breached)))


class _Direct:
    """合成的直解求值：真分數 ``score`` 與它的斜率 ``slopes``，記下每一次求值與只求值的 θ。"""

    def __init__(self, score: Score, slopes: Slopes, breached: Callable[[Vector], bool] = lambda theta: False) -> None:
        self.score, self.slopes, self.breached = score, slopes, breached
        self.full: list[Vector] = []
        self.values: list[Vector] = []

    def objective(self) -> search.KinkedObjective:
        return search.KinkedObjective(self._evaluate, self._value)

    def _evaluate(self, theta: Vector) -> tuple[tuple[jax.Array, search.ObjectiveAux], extra_depth.KinkedGradient]:
        self.full.append(np.array(theta))
        value = jnp.asarray(self.score(theta))
        return (value, _aux(value, self.breached(theta))), self.slopes(theta)

    def _value(self, theta: Vector) -> tuple[jax.Array, search.ObjectiveAux]:
        self.values.append(np.array(theta))
        value = jnp.asarray(self.score(theta))
        return value, _aux(value, self.breached(theta))


def _depth(cuts: Sequence[float], slopes: Sequence[float], cells: tuple[int, int] = (0, 1), name: str = "x0.前面") -> extra_depth.InterfaceSlopes:
    return extra_depth.InterfaceSlopes(name, tuple((cell, 1.0) for cell in cells), tuple(cuts), tuple(slopes))


def _free(size: int) -> NDArray[np.bool_]:
    return np.ones(size, dtype=bool)


def _box(low: float = 0.0, high: float = 0.3) -> Callable[[Vector], Vector]:
    return lambda values: np.clip(values, low, high)


# ---- 手算折點 ----

def _assert_trade_is_free() -> None:
    """J＝|t＋c−d₀|，站在折上（t＋c＝d₀）：厚加 h、腔減 h 界面沒動，J 沒變，幾何貢獻一定是 0。"""
    old = np.asarray([0.125, 0.0625])
    new = old + np.asarray([HALF_CM, -HALF_CM])
    face = _depth((0.1875,), (-1.0, 1.0))
    assert abs(float(new.sum()) - 0.1875) == 0.0
    assert face.change(old, new) == 0.0
    direct = np.asarray([3.0, 1.0])  # 只留直接參數項：3h − 1h
    assert extra_depth.KinkedGradient(direct, (face,)).predicted(old, new) == 2.0 * HALF_CM


def test_trading_wool_for_cavity_has_no_geometry_term() -> None:
    _assert_trade_is_free()


def test_splitting_the_trade_per_variable_turns_the_answer_red(monkeypatch: pytest.MonkeyPatch) -> None:
    """反證：照單一變數各拆一邊（厚取右、腔取左）會算出 2h，上一題的手算答案一定要紅。"""
    def per_variable(self: extra_depth.InterfaceSlopes, old: Vector, new: Vector) -> float:
        total = 0.0
        for cell, scale in self.mapping:
            step = scale * float(new[cell] - old[cell])
            total += step * (self.slopes[-1] if step > 0.0 else self.slopes[0])
        return total

    old = np.asarray([0.125, 0.0625])
    monkeypatch.setattr(extra_depth.InterfaceSlopes, "change", per_variable)
    assert _depth((0.1875,), (-1.0, 1.0)).change(old, old + np.asarray([HALF_CM, -HALF_CM])) == 2.0 * HALF_CM
    with pytest.raises(AssertionError):
        _assert_trade_is_free()


@pytest.mark.parametrize("move, expected", [
    ((HALF_CM, 0.0), 7.0 * HALF_CM),                  # 只加厚：Δd＝+h，取右
    ((-HALF_CM, 0.0), -5.0 * HALF_CM),                # 只減厚：Δd＝−h，取左
    ((2.0 * HALF_CM, -HALF_CM), 7.0 * HALF_CM),       # 厚加 2h、腔減 h：淨 +h，還是取右
    ((HALF_CM, -2.0 * HALF_CM), -5.0 * HALF_CM),      # 淨 −h，取左
])
def test_side_follows_the_net_shift(move: tuple[float, float], expected: float) -> None:
    old = np.asarray([0.125, 0.0625])
    face = extra_depth.two_sided("x0.前面", ((0, 1.0), (1, 1.0)), old, 5.0, 7.0)
    assert face.sides(old) == (5.0, 7.0)
    assert face.change(old, old + np.asarray(move)) == expected


def test_crossing_several_cuts_uses_each_real_segment() -> None:
    """跨三段：0.125 起、走到 0.4375，三段各長 0.0625、0.125、0.125，斜率 2、−3、5；倒著走是相反數。"""
    face = _depth((0.0625, 0.1875, 0.3125), (100.0, 2.0, -3.0, 5.0))
    old, new = np.asarray([0.125, 0.0]), np.asarray([0.25, 0.1875])
    assert face.change(old, new) == 0.0625 * 2.0 + 0.125 * -3.0 + 0.125 * 5.0
    assert face.change(new, old) == -face.change(old, new)


def test_rounding_next_to_a_cut_still_sees_both_sides() -> None:
    """0.1＋0.05 比 0.15 多一格浮點尾數：仍算剛好在切面上，左右兩個斜率都看得到。"""
    theta = np.asarray([0.1, 0.05])
    assert float(theta.sum()) != 0.15
    assert _depth((0.05, 0.15), (9.0, -2.0, 4.0)).sides(theta) == (-2.0, 4.0)


@pytest.mark.parametrize("mapping, cuts, slopes", [
    (((2, 1.0),), (), (1.0,)), (((0, 1.0),), (0.2, 0.1), (1.0, 2.0, 3.0)), (((0, 1.0),), (0.1,), (1.0,)), (((0, math.nan),), (), (1.0,)),
], ids=["格號超出", "切面沒排好", "斜率少一格", "映射非有限"])
def test_malformed_interfaces_are_refused(mapping: tuple[tuple[int, float], ...], cuts: tuple[float, ...],
                                          slopes: tuple[float, ...]) -> None:
    face = extra_depth.InterfaceSlopes("x", mapping, cuts, slopes)
    with pytest.raises(ValueError, match="界面 x"):
        extra_depth.checked_kinks(extra_depth.KinkedGradient(np.zeros(2), (face,)), 2)


# ---- 一次試探：先投影、再選邊 ----

def test_better_side_wins_when_both_go_down() -> None:
    """山頂：往左每公尺降 5、往右每公尺降 7，兩邊都可行就取降得多的右邊；左右對調就取左邊。"""
    theta = np.asarray([0.1])
    for left, right, side in ((5.0, -7.0, "right"), (7.0, -5.0, "left")):
        face = extra_depth.InterfaceSlopes("x0.棉面", ((0, 1.0),), (0.1,), (left, right))
        step = extra_depth.kink_step(theta, extra_depth.KinkedGradient(np.zeros(1), (face,)), 0.001, _box(), free=_free(1))
        assert step.moves[0].side == side
        assert step.predicted == pytest.approx(-0.001 * 49.0, rel=1e-12)


def test_no_better_side_freezes_only_that_cell() -> None:
    """第 0 格兩邊都變差就凍住；第 1 格照走，不被拖住。"""
    face = extra_depth.InterfaceSlopes("x0.棉面", ((0, 1.0),), (0.1,), (-5.0, 7.0))
    step = extra_depth.kink_step(np.asarray([0.1, 0.1]), extra_depth.KinkedGradient(np.asarray([0.0, 2.0]), (face,)), 0.01,
                                 _box(), free=_free(2))
    assert step.frozen == (0,) and step.theta[0] == 0.1
    assert step.theta[1] == pytest.approx(0.08, abs=1e-15)


def test_valley_still_trades_wool_for_cavity() -> None:
    """谷底：外推內縮都變差，但棉比空腔划算；沿著折走（厚加多少、腔減多少）要走得動，而且界面不動。"""
    theta = np.asarray([0.125, 0.0625])
    gradient = extra_depth.KinkedGradient(np.asarray([-1.0, 0.0]), (_depth((0.1875,), (-4.0, 4.0)),))
    step = extra_depth.kink_step(theta, gradient, 0.01, _box(), free=_free(2))
    assert step.theta.tolist() == pytest.approx([0.13, 0.0575], abs=1e-15)
    assert abs(step.moves[0].shift_m) < 1e-16 and step.predicted == pytest.approx(-0.005, rel=1e-9)


def test_projection_that_reverses_the_shift_reselects_the_side() -> None:
    """投影把方向翻過來：沒投影時界面往外（取右、看起來會降），投影後其實往內（取左、變差）。要照投影後的實際位移算。"""
    theta = np.asarray([0.125, 0.0625])
    face = _depth((0.1875,), (-6.0, -2.0))

    def reversing(values: Vector) -> Vector:
        return np.where(values != theta, theta - np.abs(values - theta), theta)

    step = extra_depth.kink_step(theta, extra_depth.KinkedGradient(np.zeros(2), (face,)), 0.001, reversing, free=_free(2))
    assert step.theta.tolist() == theta.tolist() and step.predicted == 0.0 and step.frozen == (0, 1)


def test_total_depth_projection_leaves_the_outer_face_still() -> None:
    """總深已到上限：棉想加厚，投影把空腔擠掉同樣多，外面那個界面沒動，不准收它的斜率。"""
    theta = np.asarray([0.125, 0.125])
    limit = search.DepthLimit(0, 1, 0.25)
    gradient = extra_depth.KinkedGradient(np.asarray([-2.0, 0.0]), (_depth((0.25,), (-3.0, -3.0)),))
    step = extra_depth.kink_step(theta, gradient, 0.001, lambda values: search.project_to_limits(values, *WIDE, (limit,)),
                                 free=_free(2), links=((0, 1),))
    assert step.theta[0] > theta[0] and step.theta.sum() <= 0.25
    assert abs(step.moves[0].change) < 1e-15
    assert step.predicted == pytest.approx(-2.0 * (step.theta[0] - 0.125), rel=1e-9)


def test_tied_faces_choose_one_side_together() -> None:
    """綁定的兩片：一片單看想往左、另一片想往右，合起來右邊降得多，兩片逐位一起往右，步長用平均不是相加。"""
    theta = np.asarray([0.1, 0.1])
    first = extra_depth.InterfaceSlopes("y0.棉面", ((0, 1.0),), (0.1,), (3.0, 1.0))
    second = extra_depth.InterfaceSlopes("yL.棉面", ((1, 1.0),), (0.1,), (1.0, -9.0))
    step = extra_depth.kink_step(theta, extra_depth.KinkedGradient(np.zeros(2), (first, second)), 0.001, _box(), free=_free(2),
                                 tied=((0, 1),))
    assert step.theta[0].tobytes() == step.theta[1].tobytes()
    assert step.theta[0] == pytest.approx(0.1 + 0.001 * 4.0, abs=1e-15)
    assert [move.side for move in step.moves] == ["right", "right"]


# ---- 整段下降 ----

def _kinked_cavity() -> _Direct:
    """J＝2·|t＋c−0.15| ＋ 40·(t−0.1)²：外面那個界面在 0.15 有折。"""
    def slopes(theta: Vector) -> extra_depth.KinkedGradient:
        return extra_depth.KinkedGradient(np.asarray([80.0 * (theta[0] - 0.1), 0.0]), (_depth((0.15,), (-2.0, 2.0)),))
    return _Direct(lambda theta: 2.0 * abs(float(theta.sum()) - 0.15) + 40.0 * (float(theta[0]) - 0.1) ** 2, slopes)


def _values(result: search.DescentResult) -> list[float]:
    return [step.value for step in result.steps]


def test_descent_walks_into_the_valley_and_never_gets_worse() -> None:
    with jax.enable_x64():
        direct = _kinked_cavity()
        result = search.projected_descent(direct.objective(), np.asarray([0.06, 0.03]), WIDE, DESCENT, limits=())
    values = _values(result)
    assert all(after < before for before, after in itertools.pairwise(values))
    assert result.theta.tolist() == pytest.approx([0.1, 0.05], abs=1e-5) and values[-1] < 1e-6
    assert result.evaluations == len(direct.full) and not direct.values


def test_backtracking_reselects_the_branch() -> None:
    """大步時右邊看起來降很多（跨過第二刀之後那一段斜率很陡），真分數退回；縮到走不到第二刀，兩側重算、改取左邊才收下。
    左邊每公尺降 5、右邊第一段每公尺降 4：步長 α 的預測是 −25α 對 −16α。"""
    face = extra_depth.InterfaceSlopes("x0.棉面", ((0, 1.0),), (0.1, 0.104), (5.0, -4.0, -100.0))

    def score(theta: Vector) -> float:
        move = float(theta[0]) - 0.1
        return 5.0 * move if move < 0.0 else -4.0 * move if move <= 0.004 else -0.016 + 50.0 * (move - 0.004)

    with jax.enable_x64():
        direct = _Direct(score, lambda theta: extra_depth.KinkedGradient(np.zeros(1), (face,)))
        one = DESCENT.model_copy(update={"max_steps": 1})
        result = search.projected_descent(direct.objective(), np.asarray([0.1]), (np.zeros(1), np.full(1, 0.3)), one, limits=())
    first, last = result.decisions[0], result.decisions[-1]
    # α＝0.01 往右走 0.04：第一段 0.004 降 0.016，第二段 0.036 預測再降 3.6。
    assert (first.moves[0].side, first.outcome) == ("right", search.TRIAL_TOO_SMALL)
    assert first.predicted == pytest.approx(-0.016 - 3.6, rel=1e-9)
    assert (last.moves[0].side, last.outcome) == ("left", search.TRIAL_ACCEPTED)
    assert last.predicted == pytest.approx(-25.0 * last.trial, rel=1e-9) and result.steps[-1].value < 0.0


def test_wrong_slope_cannot_buy_a_worse_score() -> None:
    """斜率說會降、真分數其實變差：一步都不收，θ 原封不動，停在步長到下限。"""
    with jax.enable_x64():
        direct = _Direct(lambda theta: float(np.sum(theta)), lambda theta: extra_depth.KinkedGradient(np.full(2, -1.0)))
        start = np.asarray([0.1, 0.05])
        result = search.projected_descent(direct.objective(), start, WIDE, DESCENT, limits=())
    assert result.theta.tobytes() == start.tobytes() and len(result.steps) == 1
    assert result.stop_reason == search.STOP_STEP
    assert {item.outcome for item in result.decisions} == {search.TRIAL_TOO_SMALL}


def test_matching_floor_refuses_a_better_score() -> None:
    """分數一路變好，但過了 0.12 左右聲道會超線：不准走進去，擋下的那幾次有記原因。"""
    with jax.enable_x64():
        direct = _Direct(lambda theta: -float(theta[0]), lambda theta: extra_depth.KinkedGradient(np.asarray([-1.0, 0.0])),
                         breached=lambda theta: bool(theta[0] > 0.12))
        result = search.projected_descent(direct.objective(), np.asarray([0.1, 0.05]), WIDE, DESCENT, limits=())
    assert 0.119 < result.theta[0] <= 0.12
    assert any(theta[0] > 0.12 for theta in direct.full)
    assert search.TRIAL_CROSSES_FLOOR in {item.outcome for item in result.decisions}


def test_unestimable_trials_step_back_and_an_unestimable_start_stops() -> None:
    def slopes(theta: Vector) -> extra_depth.KinkedGradient:
        return extra_depth.KinkedGradient(np.asarray([math.nan if theta[0] > 0.105 else -1.0]))
    box = (np.zeros(1), np.full(1, 0.3))
    with jax.enable_x64():
        direct = _Direct(lambda theta: -float(theta[0]), slopes)
        walked = search.projected_descent(direct.objective(), np.asarray([0.1]), box, DESCENT, limits=())
        stuck = search.projected_descent(direct.objective(), np.asarray([0.2]), box, DESCENT, limits=())
    assert walked.theta[0] <= 0.105 and walked.unestimable_trials > 0
    assert search.TRIAL_UNESTIMABLE in {item.outcome for item in walked.decisions}
    assert (stuck.stop_reason, stuck.steps, stuck.evaluations) == (search.STOP_UNESTIMABLE, (), 1)


def test_frozen_everywhere_spends_no_solve() -> None:
    """唯一的格在谷底：沒有方向可試，只求起點那一次。"""
    face = extra_depth.InterfaceSlopes("x0.棉面", ((0, 1.0),), (0.1,), (-5.0, 7.0))
    with jax.enable_x64():
        direct = _Direct(lambda theta: abs(float(theta[0]) - 0.1), lambda theta: extra_depth.KinkedGradient(np.zeros(1), (face,)))
        result = search.projected_descent(direct.objective(), np.asarray([0.1]), (np.zeros(1), np.full(1, 0.3)), DESCENT, limits=())
    assert len(direct.full) == result.evaluations == 1 and result.stop_reason == search.STOP_GRADIENT


def test_without_interfaces_it_walks_exactly_like_the_old_descent() -> None:
    """沒有界面時直解入口要跟原本的平滑下降走同一條路：θ、值、步長、求值次數逐位相同。"""
    weights, centre = np.asarray([30.0, 4.0, 11.0]), np.asarray([0.07, 0.21, 0.02])
    bounds, start = (np.asarray([0.05, 0.0, 0.03]), np.asarray([0.1, 0.25, 0.2])), np.asarray([0.1, 0.02, 0.15])
    limits = (search.DepthLimit(0, 1, 0.2),)

    def smooth(theta: jax.Array) -> tuple[jax.Array, SixCategoryChainAux]:
        value = jnp.sum(weights * (theta - centre) ** 2)
        return value, _aux(value)

    settings = DESCENT.model_copy(update={"gradient_norm_stop": 1e-3})
    with jax.enable_x64():
        value_and_slope = jax.jit(jax.value_and_grad(smooth, has_aux=True))

        def evaluate(theta: Vector) -> tuple[tuple[jax.Array, search.ObjectiveAux], extra_depth.KinkedGradient]:
            output, slope = value_and_slope(jnp.asarray(theta))
            return output, extra_depth.KinkedGradient(np.asarray(slope))

        old = search.projected_descent(smooth, start, bounds, settings, limits=limits)
        new = search.projected_descent(search.KinkedObjective(evaluate), start, bounds, settings, limits=limits)
    assert len(old.steps) > 5
    assert [(s.theta, s.value, s.step_size) for s in new.steps] == [(s.theta, s.value, s.step_size) for s in old.steps]
    assert [s.gradient_norm for s in new.steps] == pytest.approx([s.gradient_norm for s in old.steps], rel=1e-6)
    assert new.stop_reason == old.stop_reason == search.STOP_GRADIENT and new.evaluations == old.evaluations
    assert not old.decisions and new.decisions


def test_stop_check_and_rerun_give_the_same_decisions() -> None:
    """叫停後從同一個起點重跑：θ、值、決策事件逐筆相同，不多不少；叫停那一段不交出半套結果。"""
    calls = [0]

    def stop_at_third() -> bool:
        calls[0] += 1
        return calls[0] == 3

    start = np.asarray([0.06, 0.03])
    with jax.enable_x64():
        with pytest.raises(search.SearchStopped):
            search.projected_descent(_kinked_cavity().objective(), start, WIDE, DESCENT, limits=(), should_stop=stop_at_third)
        first, second = (search.projected_descent(_kinked_cavity().objective(), start, WIDE, DESCENT, limits=()) for _ in range(2))
    assert first.decisions == second.decisions and first.theta.tobytes() == second.theta.tobytes()
    accepted = [item for item in first.decisions if item.outcome == search.TRIAL_ACCEPTED]
    assert [item.theta for item in accepted] == [step.theta for step in first.steps[1:]]
    assert [item.step for item in accepted] == [step.step for step in first.steps[1:]]
    assert sum(item.outcome != search.TRIAL_NO_DIRECTION for item in first.decisions) == first.evaluations - 1


@pytest.mark.parametrize("kinked", [True, False])
def test_any_step_can_be_picked_up_again(kinked: bool) -> None:
    """每走完一步交出的那一包，從哪一步接都跟沒停過逐位相同，求值次數接著數、前面的點一個都不再求；平滑目標也接得起來。"""
    start, kept = np.asarray([0.06, 0.03]), list[search.DescentProgress]()
    with jax.enable_x64():
        direct = _kinked_cavity()

        def smooth(theta: jax.Array) -> tuple[jax.Array, SixCategoryChainAux]:
            value = 30.0 * (theta[0] - 0.1) ** 2 + 4.0 * (theta[1] - 0.05) ** 2
            return value, _aux(value)

        objective = direct.objective() if kinked else smooth
        whole = search.projected_descent(objective, start, WIDE, DESCENT, limits=(), on_step=kept.append)
        assert len(kept) == len(whole.steps) > 3 and kept[-1].steps == whole.steps
        for progress in kept:
            before = len(direct.full)
            again = search.projected_descent(objective, start, WIDE, DESCENT, limits=(), resume=progress)
            timeless = [[step._replace(seconds=0.0) for step in found.steps] for found in (again, whole)]
            assert timeless[0] == timeless[1] and again[2:6] == whole[2:6] and again.theta.tobytes() == whole.theta.tobytes()
            assert not kinked or len(direct.full) - before == whole.evaluations - progress.evaluations
        with pytest.raises(ValueError, match="起點"):
            search.projected_descent(objective, start + 0.001, WIDE, DESCENT, limits=(), resume=kept[1])


def test_smooth_only_callers_refuse_the_direct_objective() -> None:
    """帶左右斜率的回值不能被當成平滑梯度編譯下去。"""
    with pytest.raises(TypeError, match="左右斜率"):
        search.compiled_evaluator(_kinked_cavity().objective())


# ---- 空腔重調：#2176 早停 ----

def _wall_designs(settings: MaterialGradientSettings, target: str | None = "glass_wool_48k_50mm_gap50") -> tuple[search.SurfaceDesign, ...]:
    surfaces = tuple((name, target if name == "x0" else None) for name, _ in SURFACES)
    return rounds.designs_for_surfaces(surfaces, _context(settings, lambda designs: pytest.fail("不應求值")))


def _context(settings: MaterialGradientSettings, factory: rounds.ObjectiveFactory) -> rounds.TemplateContext:
    presets = load_construction_presets(config_path("construction_presets.toml"))
    return rounds.TemplateContext(settings, presets, probe.kept_walls(KEPT), factory)


def _linear(slope: float) -> _Direct:
    """只有空腔算分：每往深走一公尺降 ``slope``；預測跟真分數一致。"""
    return _Direct(lambda theta: 10.0 - slope * float(theta[1]), lambda theta: extra_depth.KinkedGradient(np.asarray([0.0, -slope])))


@pytest.mark.parametrize("gain, steps, reason", [
    (0.004, 1, "單步改善早停"),   # 一步只降 0.004（≤ 0.005）：照收那一步、停
    (0.006, 5, "步數到上限"),     # 每步都超過 0.005：走滿五步
])
def test_small_gain_stop_only_governs_the_retune(gain: float, steps: int, reason: str) -> None:
    settings = _settings()
    assert settings.retune.improvement_stop == 0.005 and settings.retune.steps == 5
    slope = math.sqrt(gain / settings.descent.initial_step)  # 一步走 0.01·slope，降 0.01·slope²
    designs, theta = _wall_designs(settings), np.asarray([0.05, 0.05])
    with jax.enable_x64():
        retuned = search.retune_cavities(_linear(slope).objective(), theta, designs, settings)
        front = search.projected_descent(_linear(slope).objective(), theta, search.design_bounds(designs), settings.descent.model_copy(
            update={"max_steps": 7}), limits=search.depth_limits(designs))
    assert (len(retuned.steps) - 1, retuned.stop_reason) == (steps, reason)
    assert retuned.theta[0] == 0.05
    assert (len(front.steps) - 1, front.stop_reason) == (7, "步數到上限")  # 前半下降不套早停
    rule = SimpleNamespace(retune_improvement_stop=0.005, retune_max_steps=5)
    names = search.design_names(designs)
    main = ledger.descent_rows(retuned, "baseline_retune", 0, round=0)
    swaps = template_ledger.segment_rows(retuned, "baseline_retune", 0, round=0, surfaces=rounds.surfaces_of(designs), variable_names=names)
    for rows, where in ((main, "主帳本"), (swaps, "換樣板帳本")):
        descent_stop.check_retune_stops(rows, rule, where)


def test_step_cap_is_named_before_the_small_gain() -> None:
    """第五步同時走滿上限又改善太小：記步數到上限。"""
    settings = _settings()
    drops = [0.02, 0.02, 0.02, 0.02, 0.001]
    reached: list[float] = [0.05]

    def score(theta: Vector) -> float:
        if theta[1] > reached[-1]:
            reached.append(float(theta[1]))
        return 10.0 - sum(drops[:reached.index(float(theta[1]))])

    direct = _Direct(score, lambda theta: extra_depth.KinkedGradient(np.asarray([0.0, -0.1])))
    with jax.enable_x64():
        result = search.retune_cavities(direct.objective(), np.asarray([0.05, 0.05]), _wall_designs(settings), settings)
    assert (len(result.steps) - 1, result.stop_reason) == (5, "步數到上限")


# ---- 換相鄰規格：預測照淨位移選邊，確認用真分數 ----

def test_neighbour_specs_are_predicted_with_the_side_they_land_on() -> None:
    """棉 100 mm＋空腔 25 mm，外面剛好在 125 mm 的切面上（左斜率 −2、右斜率 3）：換厚 50 mm 時空腔放不下、縮掉一些，外面照淨位移
    走右邊；換薄走左邊，兩個都變差。拿左右平均的一條梯度去乘，換薄會被算成變好——反例就是那一條。"""
    settings = _settings()
    designs, theta = _wall_designs(settings), np.asarray([0.1, 0.025])
    kinked = extra_depth.KinkedGradient(np.zeros(2), (_depth((float(theta.sum()),), (-2.0, 3.0)),))
    found = {item.direction: item for item in loop.candidates_from_gradient(theta, kinked, designs, settings)}
    assert set(found) == {"thinner", "thicker"} and {item.surface_id for item in found.values()} == {"x0"}
    for item, slope in ((found["thicker"], 3.0), (found["thinner"], -2.0)):
        assert item.cavity_m is not None
        net = item.thickness_m + item.cavity_m - float(theta.sum())
        assert (net > 0.0) == (slope > 0.0) and item.predicted_change == pytest.approx(slope * net, rel=1e-12) and slope * net > 0.0
    averaged = {item.direction: item.predicted_change for item in loop.candidates_from_gradient(theta, np.asarray([0.5, 0.5]), designs, settings)}
    assert averaged["thinner"] < 0.0


def test_a_round_confirms_with_true_scores_from_the_direct_objective() -> None:
    """一輪候選確認整段只叫直解的求值：起點一次、基準與每個候選各自重調；預測說會變好、真分數沒變好的那個不收。"""
    settings = _settings()
    designs, theta = _wall_designs(settings), np.asarray([0.1, 0.025])
    direct = _Direct(lambda value: 9.0 if value[0] > 0.1 else 10.0 + abs(float(value[0]) - 0.1),
                     lambda value: extra_depth.KinkedGradient(np.asarray([1.0, 0.0])))  # 梯度說換薄會變好，其實不會
    with jax.enable_x64():
        result = loop.confirmation_round(direct.objective(), theta, designs, settings, budget_left=10**6)
    assert [item.candidate.direction for item in result.confirmed] == ["thinner", "thicker"]
    assert result.accepted is not None and result.accepted.direction == "thicker" and result.value == 9.0
    assert result.evaluations == len(direct.full) and not direct.values


# ---- 換樣板：只靠注入的求值函式 ----

FORBIDDEN = {name: f"aosr.gradient.{name}" for name in (
    "endpoint", "gpu", "gpu_cards", "gpu_preflight", "six_category_gpu", "material_gradient_loop", "material_gradient_ledger",
    "template_ledger", "template_segment", "run", "boundary", "worker")}


def _imports(path: Path) -> set[str]:
    """整支檔（含函式裡的延遲匯入與字串匯入）提到的模組。"""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            found |= {str(node.module), *(f"{node.module}.{alias.name}" for alias in node.names)}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("aosr."):
            found.add(node.value)
    return found


@pytest.mark.parametrize("module", ["template_rounds", "extra_depth"])
def test_strategy_files_do_not_import_work_or_device_modules(module: str) -> None:
    path = Path(rounds.__file__).with_name(f"{module}.py")
    assert sorted(_imports(path) & set(FORBIDDEN.values())) == []


ZONED = ("floor", "ceiling", "x0@a", "x0@b", "xL", "y0", "yL", "front_left@a")


@pytest.mark.parametrize("names", [
    tuple(name for name, _ in SURFACES), ZONED, ZONED[:-1], tuple(name for name, _ in SURFACES)[::-1], (),
    ("floor", "ceiling", "x0@a", "x0", "xL", "y0", "yL"), ("floor", "ceiling", "x0@a", "x0@a", "xL", "y0", "yL"),
    ("floor", "x0@a", "xL", "y0", "yL"), (*ZONED[:-1], "front_left"), ("front_left@a", *ZONED[:-1]), (*ZONED[:-1], "roof@a"),
    (*ZONED[:-1], "front_left@"), (*ZONED[:-1], "front_left@a.b"), (*ZONED[:-1], "front_right@a", "front_left@a"),
], ids=lambda names: "+".join(str(name) for name in names) or "空的")
def test_wall_order_check_matches_the_endpoint(names: tuple[str, ...]) -> None:
    """找法這一側收什麼、拒什麼、錯誤怎麼說都要跟終點那一支一樣；只有前三份（六面照序、分區照序，有沒有斜牆分區都行）收。"""
    designs = cast(tuple[search.SurfaceDesign, ...], tuple(SimpleNamespace(surface_id=name) for name in names))

    def outcome(check: Callable[[Sequence[search.SurfaceDesign]], object]) -> object:
        try:
            return check(designs)
        except ValueError as error:
            return str(error)
    found = outcome(checked_wall_designs)
    assert found == outcome(export_materials.checked_wall_designs)
    assert isinstance(found, str) != (names in (tuple(name for name, _ in SURFACES), ZONED, ZONED[:-1]))


def test_retune_budget_matches_the_work_layer() -> None:
    """一段重調最壞求幾次：找法這一份與工作層那一份在整合席收成一份之前要一直相同。"""
    for steps, ratio, floor in itertools.product((1, 5, 9), (0.5, 0.3), (1e-6, 1e-3)):
        raw = _settings().model_dump()
        raw["retune"]["steps"], raw["descent"]["backtrack_ratio"], raw["descent"]["min_step"] = steps, ratio, floor
        settings = MaterialGradientSettings.model_validate(raw)
        assert search.retune_evaluation_bound(settings) == loop.retune_evaluation_bound(settings)


def test_one_template_round_runs_on_injected_direct_evaluations() -> None:
    """一整輪換樣板只吃注入的直解求值：快速評分只求值不求導，保留原牆在候選裡，基準與每個候選同一個重調上限；
    勝出的留著、淘汰的目標放掉。"""
    settings, made = _settings(), list[_Direct]()

    def factory(designs: tuple[search.SurfaceDesign, ...]) -> search.ChainObjective:
        surfaces = rounds.surfaces_of(designs)
        offset = {None: 1.0, "glass_wool_96k_50mm": 0.0}.get(dict(surfaces)["x0"], 2.0)
        count = len(search.design_names(designs))
        made.append(_Direct(lambda theta: offset, lambda theta: extra_depth.KinkedGradient(np.zeros(count))))
        return made[-1].objective()

    context = _context(settings, factory)._replace(fixed_surfaces=None, allowed={
        name: () for name, _ in SURFACES if name != "x0"})
    with jax.enable_x64():
        designs, theta = _wall_designs(settings), np.asarray([0.05, 0.05])
        point = rounds.TemplatePoint(designs, theta, 2.0, 2.0, ())
        start = factory(designs)
        result = rounds.template_round(start, point, context, budget_left=settings.templates.max_evaluations)
    assert {score.target for score in result.quick} == {"none", "glass_wool_24k", "glass_wool_96k"}
    assert result.accepted is not None and result.accepted.quick.target == "glass_wool_96k"
    assert sum(len(direct.values) for direct in made) == len(result.quick)       # 快速評分：每個一次、不求導
    assert sum(len(direct.full) for direct in made) == 1 + len(result.retuned)   # 重調：斜率是 0，各只求起點那一次
    assert [item.objective is None for item in result.retuned] == [item is not result.accepted for item in result.retuned]
    assert result.evaluations == len(result.quick) + 1 + len(result.retuned) <= result.bound


# ---- 換樣板時間上限 ----

def test_template_clock_is_five_hours_and_nothing_else_moved() -> None:
    settings = _settings()
    assert settings.templates.max_seconds == 18000
    assert (settings.templates.max_per_round, settings.templates.max_rounds, settings.templates.max_evaluations) == (3, 6, 1500)
    assert settings.retune.improvement_stop == 0.005


@pytest.mark.parametrize("seconds, stops", [(7200.5, False), (18000.0, False), (math.nextafter(18000.0, math.inf), True)])
def test_both_judges_stop_only_past_the_limit(seconds: float, stops: bool) -> None:
    """跑的時候（segment）與讀帳的時候（ledger）同一條線：剛好 18000 秒不停，多一格浮點就停。"""
    settings, surfaces = _settings(), SURFACES
    context = _context(settings, lambda designs: pytest.fail("不應求值"))
    designs = rounds.designs_for_surfaces(surfaces, context)
    result = SimpleNamespace(opened=True, stop_reason=None, point=SimpleNamespace(designs=designs))
    reason, bound = template_segment._stop(cast(rounds.TemplateRoundResult, result), 0, 40, seconds, context)
    assert reason == (rounds.TEMPLATE_STOP_MAX_SECONDS if stops else None)
    decision = SimpleNamespace(threshold=settings.candidates.improvement_threshold, quick_count=1, accepted="x0->none",
                               total_evaluations=40, next_round_bound=bound)
    for recorded in (rounds.TEMPLATE_STOP_MAX_SECONDS, None):
        row = cast(template_ledger.TemplateRow, SimpleNamespace(stop_reason=recorded, surfaces=surfaces, round=0))
        with nullcontext() if recorded == reason else pytest.raises(ValueError, match="帳本與設定矛盾"):
            template_ledger._check_settings("第 0 輪", row, cast(template_ledger.TemplateDecision, decision), 0, seconds, settings, {})


def _direct_case() -> probe._Case:
    """同一題合成換樣板，照直解的寫法：目標帶左右斜率（這一題沒有折）、每列帶殘差與修正步數、標頭是直解那一版。"""
    case = probe._Case(_settings(), load_construction_presets(config_path("construction_presets.toml")),
                       {"surfaces": START, "kept": KEPT, "offsets": OFFSETS}, {})
    smooth = case.context.objective_for

    def solved(designs: tuple[search.SurfaceDesign, ...]) -> search.ChainObjective:
        score = jax.value_and_grad(smooth(designs), has_aux=True)

        def evaluate(theta: Vector) -> tuple[tuple[jax.Array, search.ObjectiveAux], extra_depth.KinkedGradient]:
            (value, aux), slope = score(jnp.asarray(theta))
            return (value, search.SolvedAux(aux.categories, value, value, NOTE)), extra_depth.KinkedGradient(np.asarray(slope))
        return search.KinkedObjective(evaluate)

    case.context = case.context._replace(objective_for=solved)
    case.start = case.start._replace(solve=NOTE)
    case.header = template_ledger.TemplateHeader.model_validate(case.header.model_dump(mode="json") | {
        "ledger_version": template_ledger.DIRECT_TEMPLATE_LEDGER_VERSION, "solver": "direct", "direct_model_digest": "4" * 64, "input_version": "v-a",
        "input_hash": ledger.direct_input_hash(solver="direct", model_digest="4" * 64, input_version="v-a"),
        "program_fingerprint": "program", "residual_limit": 1e-9})
    return case


def test_resume_at_the_limit_continues_and_both_ledgers_agree(tmp_path: Path) -> None:
    """斷在第 1 輪半途、第 0 輪記了剛好 18000 秒：接續照開第 1 輪，做完加總超過才停；接兩次的結果相同，讀帳也收。
    第 0 輪改成超過 18000 秒卻沒記停：接續拒收，帳本一個位元都不動。"""
    (tmp_path / PROJECT_FILE).write_text(json.dumps({"format_version": DIRECT_PROJECT_VERSION, "solver": "direct"}), encoding="utf-8")
    with jax.enable_x64():
        case = _direct_case()
        whole = tmp_path / "whole.jsonl"
        case.run(whole)
        rows = template_ledger.read_template_ledger(whole)[1]
        first = next(index for index, row in enumerate(rows) if row.decision is not None)
        assert rows[first].stop_reason is None
        cut = probe._with_seconds(whole, tmp_path / "cut.jsonl", first + 2, 0, 18000.0)
        again = Path(shutil.copyfile(cut, tmp_path / "again.jsonl"))
        results = [case.resume(path) for path in (cut, again)]
        over = probe._with_seconds(whole, tmp_path / "over.jsonl", first + 2, 0, math.nextafter(18000.0, math.inf))
        before = over.read_bytes()
        with pytest.raises(ValueError, match="帳本與設定矛盾"):
            case.resume(over)
        assert over.read_bytes() == before
        books = [template_ledger.read_template_ledger(path, expected_header=case.header, settings=case.settings, start=case.start)[1]
                 for path in (cut, again)]
    assert [result.stop_reason for result in results] == [rounds.TEMPLATE_STOP_MAX_SECONDS] * 2
    assert results[0].theta.tobytes() == results[1].theta.tobytes()
    plain = [[row.model_dump(mode="json", exclude={"seconds"}) for row in book] for book in books]
    assert plain[0] == plain[1]
    assert [row.round for row in books[0] if row.decision is not None] == [0, 1]
