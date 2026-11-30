"""第三階段線搜尋暖啟動（#1050）：每一步第一個試探步長＝上一步接受的步長 ÷ backtrack_ratio、以 initial_step 封頂。

合成目標（不走替身、父行程單精度）：二維二次式，一個方向曲率大到只收得下 initial_step 的十六分之一附近、另一個方向
曲率小，走滿步數上限都不會碰到「梯度夠小」。每一步試了幾次由接受的步長反推（第一個試探一路乘 backtrack_ratio 到
接受的那一個），加總必須等於下降交回的求值次數——試探序列錯一格，次數就對不上。
"""
from __future__ import annotations

import math

import jax
import numpy as np
import pytest

from aosr.config.material_gradient import DescentSettings, MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import material_gradient as gradient_search
from aosr.gradient.material_gradient_loop import line_search_trials
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays

# 大曲率方向：Armijo 只收 α ≲ 2(1−c)/曲率 ≈ 1e-3，從 initial_step 0.01 起要回溯四次（收 0.01/16）。
STEEP = 2000.0
# 小曲率方向：每步只降一點點，走滿步數上限前投影梯度範數都遠大於下面的停止值。
SHALLOW = 1.0
STEPS = 12


def _product() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def _descent(*, warm_start: bool) -> DescentSettings:
    base = _product().descent.model_dump()
    return DescentSettings.model_validate({**base, "max_steps": STEPS, "gradient_norm_stop": 1.0e-9, "warm_start": warm_start})


def _aux(value: jax.Array) -> GradientObjectiveArrays:
    return GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)


def _objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
    value = 0.5 * (STEEP * theta[0] * theta[0] + SHALLOW * theta[1] * theta[1])
    return value, _aux(value)


def _run(settings: DescentSettings) -> gradient_search.DescentResult:
    start = np.asarray([0.5, 0.5], dtype=np.float32)
    bounds = (np.asarray([-10.0, -10.0]), np.asarray([10.0, 10.0]))
    return gradient_search.projected_descent(_objective, start, bounds, settings, limits=())


def _trials(first: float, accepted: float, ratio: float) -> int:
    """從 ``first`` 一路乘 ``ratio`` 到 ``accepted`` 共試了幾次；不在這條序列上就拋錯。"""
    trial, count = first, 1
    while trial != accepted:
        if trial < accepted:
            raise AssertionError(f"接受的步長 {accepted!r} 不在從 {first!r} 起乘 {ratio} 的序列上")
        trial *= ratio
        count += 1
    return count


def test_first_trial_rule() -> None:
    """抓忘了封頂、忘了除以比例、或關著也暖啟動：四種情況各給第一個試探。"""
    warm, cold = _descent(warm_start=True), _descent(warm_start=False)
    ratio, top = warm.backtrack_ratio, warm.initial_step
    assert gradient_search.first_trial(warm, None) == top
    assert gradient_search.first_trial(warm, top) == top
    assert gradient_search.first_trial(warm, top * ratio ** 3) == top * ratio ** 2
    assert gradient_search.first_trial(cold, top * ratio ** 3) == top


@pytest.mark.parametrize("warm_start", (True, False))
def test_trial_sequence_matches_evaluation_count(warm_start: bool) -> None:
    """抓試探序列錯位：每一步的試探數由「該從哪裡起試」與接受的步長反推，加總加起點那一次要等於求值次數；
    每一步不超過 :func:`line_search_trials` 的上界（暖啟動開著上界照舊成立）。"""
    settings = _descent(warm_start=warm_start)
    result = _run(settings)
    assert result.stop_reason == gradient_search.STOP_MAX_STEPS
    assert len(result.steps) == STEPS + 1
    bound = line_search_trials(settings)
    total, previous = 1, None
    for step in result.steps[1:]:
        first = gradient_search.first_trial(settings, previous)
        assert step.step_size <= settings.initial_step
        count = _trials(first, step.step_size, settings.backtrack_ratio)
        assert count <= bound
        total += count
        previous = step.step_size
    assert result.evaluations == total


def test_warm_start_saves_rejected_trials_and_keeps_descending() -> None:
    """抓暖啟動沒生效：同一個目標、同步數，開著的求值次數不到關著的一半（關著每步都從 0.01 起回溯三到四次），值照樣單調不增、
    而且不比關著的差太多（兩邊走的是同一個大小的步，只差前段）。"""
    warm, cold = _run(_descent(warm_start=True)), _run(_descent(warm_start=False))
    # 施工時量（2026-11-30）：開著 27 次、關著 54 次。
    assert 2 * warm.evaluations <= cold.evaluations
    values = [step.value for step in warm.steps]
    assert all(later <= earlier for earlier, later in zip(values, values[1:]))
    assert math.isclose(warm.steps[-1].value, cold.steps[-1].value, rel_tol=0.05)


def test_warm_start_rerun_is_bitwise_identical() -> None:
    """抓暖啟動帶進非決定性：同一起點重跑，θ、值、步長、停止原因、求值次數逐位相同（秒數除外）。"""
    settings = _descent(warm_start=True)
    first, again = _run(settings), _run(settings)
    strip = [(step.theta, step.value, step.step_size, step.gradient_norm) for step in first.steps]
    assert strip == [(step.theta, step.value, step.step_size, step.gradient_norm) for step in again.steps]
    assert (first.stop_reason, first.evaluations) == (again.stop_reason, again.evaluations)
    assert np.array_equal(np.asarray(first.theta), np.asarray(again.theta))


def test_warm_start_switch_moves_fingerprints_only_when_on() -> None:
    """抓開關沒進指紋：產品檔開著；關掉兩個指紋都變。關著的指紋跟加欄之前逐位相同，由
    ``test_material_gradient_max_depth.py`` 舊標頭那幾個釘住的雜湊守。"""
    product = _product()
    assert product.descent.warm_start is True
    off = product.model_copy(update={"descent": product.descent.model_copy(update={"warm_start": False})})
    assert off.fingerprint != product.fingerprint
    assert off.full_fingerprint != product.full_fingerprint
