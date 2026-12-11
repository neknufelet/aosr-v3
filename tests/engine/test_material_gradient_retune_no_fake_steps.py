"""#995：重調段的投影位移為 0 時不准記假步到步數上限。

投影把試探點投回現在的 θ 時，Armijo 的「≤」會把「沒有動」當成通過；重調段又不因梯度小停，
於是同一點被記成一步、一路重複到 ``[retune].steps``。這裡用合成目標直接考
:func:`retune_cavities` 的記步與停止原因：不動的試探不求值、不記步，走過的實步留著；
正常有空間時步數與結果照舊。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.gradient import material_gradient as gradient_search
from tests.engine.test_material_gradient import DESCENT_CASE, _aux, _designs, _settings


def _snapped_start() -> tuple[NDArray[np.floating], tuple[gradient_search.SurfaceDesign, ...]]:
    """取規格後的可行起點（厚度釘在規格、只有空腔有重調空間）與那組設計。"""
    designs = _designs(DESCENT_CASE)
    start = gradient_search.snap_to_specs(gradient_search.baseline_theta(designs).astype(np.float32), designs).theta
    return start, designs


def test_retune_with_zero_projected_displacement_records_only_the_start() -> None:
    """抓「投影位移 0 仍照 Armijo 的 ≤ 收下」：目標整片平的，重調要只留起點那一列、
    求值恰一次、θ 逐位不變、停在「步長到下限」，不是記假步到步數上限。"""
    start, designs = _snapped_start()
    settings = _settings()

    def objective(theta: jax.Array) -> tuple[jax.Array, gradient_search.ObjectiveAux]:
        value = jnp.asarray(0.0)
        return value, _aux(value)

    result = gradient_search.retune_cavities(objective, start, designs, settings)
    assert result.stop_reason == gradient_search.STOP_STEP
    assert len(result.steps) == 1 and result.evaluations == 1
    assert result.final_trial_step < settings.descent.min_step
    assert result.theta.tobytes() == np.asarray(start).tobytes()


def test_retune_keeps_real_steps_before_zero_displacement_stops_it() -> None:
    """抓「走不動還硬湊到上限」：起點離下界兩步，目標把它往下拉；真的走兩步到界之後，
    第三步投影回原點，不能再記成一步。只准留起點與兩步實步，求值次數等於列數。"""
    start, designs = _snapped_start()
    settings = _settings()
    lower, upper = gradient_search.retune_bounds(start, designs)
    free = lower < upper
    start = np.where(free, lower + 2 * settings.descent.initial_step, start).astype(start.dtype)
    target = np.where(free, lower - 1.0, start)

    def objective(theta: jax.Array) -> tuple[jax.Array, gradient_search.ObjectiveAux]:
        value = jnp.asarray(0.5 * jnp.sum((theta - jnp.asarray(target, dtype=theta.dtype)) ** 2))
        return value, _aux(value)

    result = gradient_search.retune_cavities(objective, start, designs, settings)
    moved = [np.asarray(step.theta) for step in result.steps]
    assert result.stop_reason == gradient_search.STOP_STEP
    assert len(result.steps) == 3 and result.evaluations == 3
    assert result.final_trial_step < settings.descent.min_step
    assert all(np.any(now != before) for before, now in zip(moved, moved[1:]))
    assert np.array_equal(moved[-1][free], lower[free])


def test_retune_with_room_still_moves_and_stops_by_step_limit() -> None:
    """正常有空腔空間時照舊走滿上限：每列都真的在動、值不升、求值次數與列數一致。"""
    start, designs = _snapped_start()
    settings = _settings()
    lower, upper = gradient_search.retune_bounds(start, designs)
    free = lower < upper
    start = np.where(free, (lower + upper) / 2.0, start).astype(start.dtype)
    target = np.where(free, lower - 1.0, start)

    def objective(theta: jax.Array) -> tuple[jax.Array, gradient_search.ObjectiveAux]:
        value = jnp.asarray(0.5 * jnp.sum((theta - jnp.asarray(target, dtype=theta.dtype)) ** 2))
        return value, _aux(value)

    result = gradient_search.retune_cavities(objective, start, designs, settings)
    values = [step.value for step in result.steps]
    assert result.stop_reason == gradient_search.STOP_MAX_STEPS
    assert len(result.steps) == settings.retune.steps + 1
    assert result.evaluations == len(result.steps)
    assert np.all(np.diff(values) <= 0.0)
    assert not np.array_equal(result.theta, start)
