"""第三階段線搜尋暖啟動（#1050）：每一步第一個試探步長＝上一步接受的步長 ÷ backtrack_ratio、以 initial_step 封頂。

合成目標（不走替身、父行程單精度）：二維二次式，一個方向曲率大到只收得下 initial_step 的十六分之一附近、另一個方向
曲率小，走滿步數上限都不會碰到「梯度夠小」。目標裡記下每一次求值的 θ，按順序跟這裡獨立推出來的試探點逐一比對。

後半（#2176）是空腔重調的單步改善早停：同樣是合成目標、不走替身，併在這一支共用底座（#2072）。
"""
from __future__ import annotations

import math
import signal
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from types import FrameType

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import DescentSettings, MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import descent
from aosr.gradient import surface_design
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


def _run(settings: DescentSettings) -> descent.DescentResult:
    start = np.asarray([0.5, 0.5], dtype=np.float32)
    bounds = (np.asarray([-10.0, -10.0]), np.asarray([10.0, 10.0]))
    return descent.projected_descent(_objective, start, bounds, settings, limits=())


def test_first_trial_rule() -> None:
    """抓忘了封頂、忘了除以比例、或關著也暖啟動：四種情況各給第一個試探。"""
    warm, cold = _descent(warm_start=True), _descent(warm_start=False)
    ratio, top = warm.backtrack_ratio, warm.initial_step
    assert descent.first_trial(warm, None) == top
    assert descent.first_trial(warm, top) == top
    assert descent.first_trial(warm, top * ratio ** 3) == top * ratio ** 2
    assert descent.first_trial(cold, top * ratio ** 3) == top


def _recorded_run(settings: DescentSettings) -> tuple[descent.DescentResult, list[NDArray[np.float32]]]:
    """跑一次下降，順手記下每一次求值的 θ（依實際求值順序）。"""
    seen: list[NDArray[np.float32]] = []

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        jax.debug.callback(lambda value: seen.append(np.array(value)), theta)
        return _objective(theta)

    start = np.asarray([0.5, 0.5], dtype=np.float32)
    bounds = (np.asarray([-10.0, -10.0]), np.asarray([10.0, 10.0]))
    return descent.projected_descent(objective, start, bounds, settings, limits=()), seen


@pytest.mark.parametrize("warm_start", (True, False))
def test_evaluated_points_follow_the_trial_sequence(warm_start: bool) -> None:
    """抓試探序列錯位或換序：實際求值的每一個 θ，按順序要等於「上一步的點 − 試探步長 × 那一點的梯度」，試探步長
    由這裡獨立照設定推（第一步與關著從 initial_step 起，開著從上一步接受的 ÷ 比例、最多 initial_step 起，沒過就乘
    比例），推到接受的那一步為止；每一步不超過 :func:`line_search_trials` 的上界，總數等於求值次數。
    相鄰兩個試探差兩倍，容許的相對誤差 1e-4 只吸收單精度捨入，換序或從錯的地方起試都會紅。"""
    settings = _descent(warm_start=warm_start)
    result, seen = _recorded_run(settings)
    assert result.stop_reason == descent.STOP_MAX_STEPS
    assert len(result.steps) == STEPS + 1
    assert len(seen) == result.evaluations
    np.testing.assert_array_equal(seen[0], np.asarray(result.steps[0].theta, dtype=np.float32))
    top, ratio, bound = settings.initial_step, settings.backtrack_ratio, line_search_trials(settings)
    curvature = np.asarray([STEEP, SHALLOW])
    cursor, accepted = 1, None
    for before, step in zip(result.steps, result.steps[1:]):
        point = np.asarray(before.theta, dtype=np.float64)
        trial = top if not warm_start or accepted is None else min(top, accepted / ratio)
        count = 0
        while True:
            expected = point - trial * curvature * point
            np.testing.assert_allclose(seen[cursor], expected, rtol=1e-4, err_msg=f"第 {step.step} 步第 {count + 1} 個試探")
            cursor, count = cursor + 1, count + 1
            if trial == step.step_size:
                break
            assert trial > step.step_size, f"第 {step.step} 步試過頭了還沒碰到接受的步長"
            trial *= ratio
        assert count <= bound
        accepted = step.step_size
    assert cursor == result.evaluations


def test_warm_start_saves_rejected_trials_and_keeps_descending() -> None:
    """抓暖啟動沒生效：同一個目標、同步數，開著的求值次數不到關著的一半（關著每步都從 0.01 起回溯三到四次），值照樣單調不增、
    而且不比關著的差太多（兩邊走的是同一個大小的步，只差前段）。"""
    warm, cold = _run(_descent(warm_start=True)), _run(_descent(warm_start=False))
    # 施工時量（2026-11-30）：開著 27 次、關著 54 次。
    assert 2 * warm.evaluations <= cold.evaluations
    values = [step.value for step in warm.steps]
    assert all(later <= earlier for earlier, later in zip(values, values[1:]))
    assert math.isclose(warm.steps[-1].value, cold.steps[-1].value, rel_tol=0.05)


def test_warm_start_switch_moves_fingerprints_only_when_on() -> None:
    """抓開關沒進指紋：產品檔開著；關掉兩個指紋都變。關著的指紋跟加欄之前逐位相同，由
    ``test_material_gradient_max_depth.py`` 舊標頭那幾個釘住的雜湊守。"""
    product = _product()
    assert product.descent.warm_start is True
    off = product.model_copy(update={"descent": product.descent.model_copy(update={"warm_start": False})})
    assert off.fingerprint != product.fingerprint
    assert off.full_fingerprint != product.full_fingerprint


# 試探計數迴圈的時限（秒）：修後一下就回來；修前乘了不變小、迴圈出不來，時限到就判紅，不讓整套卡死。
_TRIAL_COUNT_SECONDS = 5.0


def test_subnormal_steps_that_do_not_shrink_still_end_the_trial_count() -> None:
    """抓 #1468 第三步 3b 13：合法載入的次正規數步長（起始 1e-323、下限 5e-324、每次乘 0.75），浮點乘完仍是原值，
    既不變小也不到下限，求值預算的試探計數迴圈出不來。修後步長沒有嚴格變小就停：只有 1e-323 一個試探。"""
    settings = DescentSettings.model_validate({**_product().descent.model_dump(), "initial_step": 1e-323,
                                               "min_step": 5e-324, "backtrack_ratio": 0.75})

    def expired(signum: int, frame: FrameType | None) -> None:
        raise TimeoutError("試探計數超過時限")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, _TRIAL_COUNT_SECONDS)
    trials: int | None = None
    try:
        trials = line_search_trials(settings)
    except TimeoutError:
        trials = None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)
    assert trials == 1, f"{_TRIAL_COUNT_SECONDS} 秒內沒數完（步長乘了不變小、迴圈出不來）" if trials is None else trials


# ---- #2176（Florian 2026-12-25）：重調某一步改善不超過 [retune].improvement_stop 就提早停 ----

# 一面、棉厚與空腔兩格；目標只看空腔：曲率越小每步改善越小。空腔從 0.05 起、最低點 0.2 在盒界內。
ONE_SURFACE = (("a", "glass_wool_48k_50mm_gap50"),)
CAVITY_BEST = 0.2
EARLY_STOP = "單步改善早停"


def _with_retune(base: MaterialGradientSettings, **changes: object) -> MaterialGradientSettings:
    """照設定檔的檢查換 [retune] 的格子；值給 None 是拿掉那一格（沒有這條規則，加欄之前的樣子）。"""
    document = base.model_dump()
    document["retune"] = {key: value for key, value in {**document["retune"], **changes}.items() if value is not None}
    return MaterialGradientSettings.model_validate(document)


def _surface(settings: MaterialGradientSettings, surfaces: Sequence[tuple[str, str]] = ONE_SURFACE,
             ) -> tuple[tuple[surface_design.SurfaceDesign, ...], NDArray[np.float32]]:
    presets = load_construction_presets(config_path("construction_presets.toml"))
    designs = surface_design.designs_from_presets(tuple(surfaces), settings, presets)
    start = descent.snap_to_specs(descent.baseline_theta(designs), designs).theta
    return designs, start.astype(np.float32)


def _bowl(weight: float) -> descent.ChainObjective:
    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        shift = theta[1] - CAVITY_BEST
        value = weight * shift * shift
        return value, _aux(value)
    return objective


def _retune(weight: float, settings: MaterialGradientSettings) -> descent.DescentResult:
    designs, start = _surface(settings)
    return descent.retune_cavities(_bowl(weight), start, designs, settings)


def _gains(steps: Sequence[descent.DescentStep]) -> list[float]:
    return [before.value - after.value for before, after in pairwise(steps)]


def test_gain_equal_to_the_limit_stops_and_one_float_above_does_not() -> None:
    """抓「≤」寫成「<」：先量第二步的改善 X，門檻設成 X 就停在第二步；門檻比 X 小一個浮點數，第二步不停、停在第三步
    （曲率固定，每步改善逐步變小）。"""
    settings = _product()
    gains = _gains(_retune(10.0, _with_retune(settings, improvement_stop=None)).steps)
    assert gains == sorted(gains, reverse=True) and gains[1] > gains[2]
    for limit, taken in ((gains[1], 2), (math.nextafter(gains[1], 0.0), 3)):
        result = _retune(10.0, _with_retune(settings, improvement_stop=limit))
        assert (len(result.steps) - 1, result.stop_reason) == (taken, EARLY_STOP)


def test_no_gain_or_a_loss_counts_as_too_little() -> None:
    """抓只認正的小改善：剛好等於門檻、沒有改善、變差（浮點捨入才會出現，線搜尋不收變差的步）都算太小；
    大一個浮點數不算；沒有這條規則時永遠不算。"""
    small = descent.gains_too_little
    assert [small(before, after, 0.005) for before, after in (
        (0.005, 0.0), (1.0, 1.0), (1.0, 1.25), (1.004, 1.0), (math.nextafter(0.005, 1.0), 0.0), (1.01, 1.0))] == [
        True, True, True, True, False, False]
    assert not small(1.0, 1.0, None)


def test_limit_lives_in_the_settings_file_and_moves_both_fingerprints(tmp_path: Path) -> None:
    """抓門檻寫死在程式、壞值照收、或沒進設定指紋：正式檔是 0.005；負的、零、非有限、整數、字串都拒收；拿掉那一格讀成
    「沒有這條規則」，內容跟加欄之前一樣；換值或拿掉，兩個指紋都變。"""
    text = config_path("material_gradient.toml").read_text(encoding="utf-8")
    line = "improvement_stop = 0.005"
    assert text.count(f"\n{line}\n") == 1

    def load(replacement: str) -> MaterialGradientSettings:
        path = tmp_path / "settings.toml"
        path.write_text(text.replace(f"\n{line}\n", f"\n{replacement}\n"), encoding="utf-8")
        return load_material_gradient_settings(path)

    product = _product()
    assert product.retune.improvement_stop == 0.005
    for bad in ("-0.005", "0.0", "nan", "inf", "-inf", "1", '"0.005"', "true"):
        with pytest.raises(ValueError, match="improvement_stop"):
            load(f"improvement_stop = {bad}")
    before, other = load(""), load("improvement_stop = 0.006")
    assert before.retune.improvement_stop is None
    assert before.model_dump(mode="json")["retune"] == {"steps": 5}
    assert len({item.fingerprint for item in (product, before, other)}) == 3
    assert len({item.full_fingerprint for item in (product, before, other)}) == 3
