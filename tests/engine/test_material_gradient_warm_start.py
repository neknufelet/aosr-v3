"""第三階段線搜尋暖啟動（#1050）：每一步第一個試探步長＝上一步接受的步長 ÷ backtrack_ratio、以 initial_step 封頂。

合成目標（不走替身、父行程單精度）：二維二次式，一個方向曲率大到只收得下 initial_step 的十六分之一附近、另一個方向
曲率小，走滿步數上限都不會碰到「梯度夠小」。目標裡記下每一次求值的 θ，按順序跟這裡獨立推出來的試探點逐一比對。

後半（#2176）是空腔重調的單步改善早停：同樣是合成目標、不走替身，併在這一支共用底座（#2072）。
"""
from __future__ import annotations

import json
import math
import shutil
import signal
from collections.abc import Callable, Iterator, Sequence
from itertools import pairwise
from pathlib import Path
from types import FrameType
from typing import cast

import jax
import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import DescentSettings, MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import material_gradient as gradient_search
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import cli, endpoint_run, report, run, worker
from aosr.gradient import template_ledger as templates
from aosr.gradient.material_gradient_loop import line_search_trials
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
from tests.engine import _material_gradient_ties_probe as house
from tests.engine._material_gradient_loop_probe import _start_ledger as start_ledger
from tests.engine._material_gradient_loop_probe import synthetic_header, synthetic_objective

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


def test_first_trial_rule() -> None:
    """抓忘了封頂、忘了除以比例、或關著也暖啟動：四種情況各給第一個試探。"""
    warm, cold = _descent(warm_start=True), _descent(warm_start=False)
    ratio, top = warm.backtrack_ratio, warm.initial_step
    assert gradient_search.first_trial(warm, None) == top
    assert gradient_search.first_trial(warm, top) == top
    assert gradient_search.first_trial(warm, top * ratio ** 3) == top * ratio ** 2
    assert gradient_search.first_trial(cold, top * ratio ** 3) == top


def _recorded_run(settings: DescentSettings) -> tuple[gradient_search.DescentResult, list[NDArray[np.float32]]]:
    """跑一次下降，順手記下每一次求值的 θ（依實際求值順序）。"""
    seen: list[NDArray[np.float32]] = []

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        jax.debug.callback(lambda value: seen.append(np.array(value)), theta)
        return _objective(theta)

    start = np.asarray([0.5, 0.5], dtype=np.float32)
    bounds = (np.asarray([-10.0, -10.0]), np.asarray([10.0, 10.0]))
    return gradient_search.projected_descent(objective, start, bounds, settings, limits=()), seen


@pytest.mark.parametrize("warm_start", (True, False))
def test_evaluated_points_follow_the_trial_sequence(warm_start: bool) -> None:
    """抓試探序列錯位或換序：實際求值的每一個 θ，按順序要等於「上一步的點 − 試探步長 × 那一點的梯度」，試探步長
    由這裡獨立照設定推（第一步與關著從 initial_step 起，開著從上一步接受的 ÷ 比例、最多 initial_step 起，沒過就乘
    比例），推到接受的那一步為止；每一步不超過 :func:`line_search_trials` 的上界，總數等於求值次數。
    相鄰兩個試探差兩倍，容許的相對誤差 1e-4 只吸收單精度捨入，換序或從錯的地方起試都會紅。"""
    settings = _descent(warm_start=warm_start)
    result, seen = _recorded_run(settings)
    assert result.stop_reason == gradient_search.STOP_MAX_STEPS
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


def _record_bytes(result: gradient_search.DescentResult) -> list[object]:
    """逐位比對用：每一步的數都寫成 ``float.hex``（分得出 +0.0 與 −0.0），秒數拿掉；最後的 θ 帶 dtype 與位元組。"""
    steps = [(step.step, [value.hex() for value in step.theta], step.value.hex(), step.screening_total.hex(),
              [value.hex() for value in step.components], step.gradient_norm.hex(), step.step_size.hex())
             for step in result.steps]
    theta = np.asarray(result.theta)
    return [steps, result.stop_reason, result.final_trial_step.hex(), result.evaluations, result.unestimable_trials,
            theta.dtype.str, theta.tobytes()]


def test_warm_start_rerun_is_bitwise_identical() -> None:
    """抓暖啟動帶進非決定性：同一起點重跑，每一步的 θ、值、分項、範數、步長、停止原因、最後試的步長（帳本最後一列記它）、
    求值次數與最後 θ 的位元組逐位相同（秒數除外）。"""
    settings = _descent(warm_start=True)
    assert _record_bytes(_run(settings)) == _record_bytes(_run(settings))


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
             ) -> tuple[tuple[gradient_search.SurfaceDesign, ...], NDArray[np.float32]]:
    presets = load_construction_presets(config_path("construction_presets.toml"))
    designs = gradient_search.designs_from_presets(tuple(surfaces), settings, presets)
    start = gradient_search.snap_to_specs(gradient_search.baseline_theta(designs), designs).theta
    return designs, start.astype(np.float32)


def _bowl(weight: float) -> gradient_search.ChainObjective:
    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        shift = theta[1] - CAVITY_BEST
        value = weight * shift * shift
        return value, _aux(value)
    return objective


def _retune(weight: float, settings: MaterialGradientSettings) -> gradient_search.DescentResult:
    designs, start = _surface(settings)
    return gradient_search.retune_cavities(_bowl(weight), start, designs, settings)


def _gains(steps: Sequence[gradient_search.DescentStep]) -> list[float]:
    return [before.value - after.value for before, after in pairwise(steps)]


@pytest.mark.parametrize(("weight", "taken"), ((1.0, 1), (40.0, 3)), ids=("第一步就太小", "前兩步明顯、第三步太小"))
def test_retune_stops_at_the_first_step_that_gains_too_little(weight: float, taken: int) -> None:
    """抓改善太小還一路走滿：正式設定（0.005 分、最多 5 步），第一個改善不超過 0.005 的那一步照收、之後不再求值，
    停止原因記「單步改善早停」；前面每一步的改善都超過 0.005。每一步都一次就過，所以求值次數恰是起點加步數。"""
    settings = _product()
    result = _retune(weight, settings)
    gains = _gains(result.steps)
    assert (len(gains), result.stop_reason) == (taken, EARLY_STOP)
    assert gains[-1] <= 0.005 < min(gains[:-1], default=math.inf)
    assert result.evaluations == 1 + taken
    assert result.theta.tobytes() == np.asarray(result.steps[-1].theta, dtype=np.float32).tobytes()


def test_retune_with_clear_gains_still_walks_every_step() -> None:
    """抓改善明顯也被早停：每步都賺超過 0.005 就照舊走滿 5 步、記「步數到上限」，跟沒有這條規則時逐位相同。"""
    settings = _product()
    result = _retune(10.0, settings)
    assert min(_gains(result.steps)) > 0.005
    assert (len(result.steps) - 1, result.stop_reason) == (settings.retune.steps, gradient_search.STOP_MAX_STEPS)
    assert _record_bytes(result) == _record_bytes(_retune(10.0, _with_retune(settings, improvement_stop=None)))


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
    small = gradient_search.gains_too_little
    assert [small(before, after, 0.005) for before, after in (
        (0.005, 0.0), (1.0, 1.0), (1.0, 1.25), (1.004, 1.0), (math.nextafter(0.005, 1.0), 0.0), (1.01, 1.0))] == [
        True, True, True, True, False, False]
    assert not small(1.0, 1.0, None)


def test_other_stop_reasons_keep_their_own_words() -> None:
    """抓停止原因混在一起：走到步數上限的那一步就算改善太小，記的仍是「步數到上限」（沒有提早）；一步都走不動
    （起點就在最低點）記「步長到下限」，不冒充早停。"""
    settings = _product()
    last = _retune(1.0, _with_retune(settings, steps=1))
    assert (len(last.steps) - 1, last.stop_reason) == (1, gradient_search.STOP_MAX_STEPS)
    assert _gains(last.steps)[0] <= 0.005
    designs, start = _surface(settings)
    start[1] = np.float32(CAVITY_BEST)
    stuck = gradient_search.retune_cavities(_bowl(1.0), start, designs, settings)
    assert (len(stuck.steps) - 1, stuck.stop_reason) == (0, gradient_search.STOP_STEP)
    # 前半的連續下降沒有這條規則：每步改善都不超過 0.005 照樣往下走。
    assert EARLY_STOP in gradient_search.STOP_REASONS
    descent = gradient_search.projected_descent(_bowl(1.0), _surface(settings)[1], gradient_search.design_bounds(designs),
                                                settings.descent.model_copy(update={"max_steps": 4}), limits=())
    assert max(_gains(descent.steps)) <= 0.005 and (len(descent.steps) - 1, descent.stop_reason) == (
        4, gradient_search.STOP_MAX_STEPS)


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


# 兩面：a 換規格賺得多、空腔也要調。帳本要核分數恆等式，所以這幾題用雙精度（跟產品一樣）。
TWO_SURFACES = (("a", "glass_wool_48k_50mm_gap50"), ("b", "glass_wool_48k_50mm_gap50"))


@pytest.fixture
def double_precision() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _searched(folder: Path, settings: MaterialGradientSettings, name: str) -> tuple[
        Path, ledger.MaterialGradientHeader, tuple[gradient_search.SurfaceDesign, ...], gradient_search.ChainObjective]:
    """候選確認整場（合成目標）寫一本帳。"""
    designs, _ = _surface(settings, TWO_SURFACES)
    header, objective = synthetic_header(designs, settings), synthetic_objective(designs, [0])
    path = folder / name
    theta = start_ledger(path, header, designs, objective, gradient_search.baseline_theta(designs))
    loop.run_rounds(objective, theta, designs, settings, path, header)
    return path, header, designs, objective


def _segments(rows: Sequence[ledger.MaterialGradientRow]) -> list[list[ledger.MaterialGradientRow]]:
    found: dict[tuple[str, int | None, str | None], list[ledger.MaterialGradientRow]] = {}
    for row in rows:
        if row.phase in ("baseline_retune", "candidate_retune"):
            found.setdefault((row.phase, row.round, row.candidate), []).append(row)
    return list(found.values())


@pytest.mark.usefixtures("double_precision")
def test_early_stop_is_written_read_back_resumed_and_reported(tmp_path: Path) -> None:
    """抓早停只活在記憶體：整場跑完的帳本，每一段重調記的停止原因都跟讀回的數字對得上，基準與候選都有早停的；從每一輪的
    決定列之後截斷再接續，逐列相同（秒數除外）；報告在基準與候選那兩行寫出走幾步、停在哪一個原因。"""
    settings = _product()
    path, header, designs, objective = _searched(tmp_path, settings, "ledger.jsonl")
    _, rows = ledger.read_ledger(path, expected_header=header)
    early = set()
    for segment in _segments(rows):
        gains = [before.value - after.value for before, after in pairwise(segment)]
        assert all(gain > 0.005 for gain in gains[:-1])
        if segment[-1].stop_reason == EARLY_STOP:
            assert gains[-1] <= 0.005 and len(gains) < settings.retune.steps
            early.add(segment[0].phase)
    assert early == {"baseline_retune", "candidate_retune"}
    whole = [row.model_dump(mode="json", exclude={"seconds"}) for row in rows]
    lines = path.read_bytes().splitlines(keepends=True)
    decisions = [index for index, row in enumerate(rows) if row.phase == "round_decision"]
    assert len(decisions) >= 2
    for keep in (decisions[0] + 1, decisions[0] + 2):
        cut = tmp_path / f"cut{keep}.jsonl"
        cut.write_bytes(b"".join(lines[:keep + 1]))
        loop.resume_rounds(objective, designs, settings, cut, header)
        assert [row.model_dump(mode="json", exclude={"seconds"}) for row in ledger.read_ledger(cut)[1]] == whole
    said = report._round_lines(rows, True)
    for word in ("基準重調後", "候選 "):
        assert any(word in line and f"停止原因「{EARLY_STOP}」" in line for line in said)


@pytest.mark.usefixtures("double_precision")
def test_ledger_refuses_a_stop_reason_its_own_numbers_deny(tmp_path: Path) -> None:
    """抓帳本亂記照收：早停那一段改記別的原因、標頭沒記門檻卻有早停、門檻改小讓那一步不算太小、門檻改大讓該停的沒停、
    前半連續下降記早停，讀回都拒收。門檻用 0.001，讓一段走好幾步才停。"""
    path, _, _, _ = _searched(tmp_path, _with_retune(_product(), improvement_stop=0.001), "ledger.jsonl")
    assert max(len(segment) for segment in _segments(ledger.read_ledger(path)[1])) >= 3
    documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    early = next(index for index, item in enumerate(documents) if item.get("stop_reason") == EARLY_STOP)
    assert documents[0]["retune_improvement_stop"] == 0.001

    def refuse(match: str, index: int, **changes: object) -> None:
        changed = [{**item, **changes} if at == index else item for at, item in enumerate(documents)]
        target = tmp_path / "changed.jsonl"
        target.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in changed), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            ledger.read_ledger(target)

    refuse("停止原因", early, stop_reason=gradient_search.STOP_STEP)
    refuse("停止原因", 0, retune_improvement_stop=1.0e-12)
    refuse("停止原因", 0, retune_improvement_stop=1.0e6)
    documents[0] = {key: value for key, value in documents[0].items() if not key.startswith("retune_")}
    refuse("早停", 0)
    row = {**documents[early], "phase": "descent", "round": None, "candidate": None}
    with pytest.raises(ValueError, match="連續下降"):
        ledger.MaterialGradientRow.model_validate(row)


@pytest.mark.usefixtures("double_precision")
def test_ledger_from_before_the_rule_reads_back_but_cannot_be_continued(tmp_path: Path) -> None:
    """抓舊資料夾打不開、或悄悄用新規則接下去：沒有這條規則時寫的帳本（標頭沒有那一格、改善很小照樣走滿步數）讀得回、
    報告照印；拿新設定接續就拒收、講明是設定指紋不同，帳本一個位元組都沒動。用舊設定接續照舊。"""
    old_settings = _with_retune(_product(), improvement_stop=None)
    path, old_header, designs, objective = _searched(tmp_path, old_settings, "old.jsonl")
    before = path.read_bytes()
    assert b"improvement_stop" not in before and b"retune_max_steps" not in before
    read, rows = ledger.read_ledger(path)
    assert read == old_header
    assert any(len(segment) - 1 == old_settings.retune.steps and min(
        first.value - second.value for first, second in pairwise(segment)) <= 0.005 for segment in _segments(rows))
    assert any(f"停止原因「{gradient_search.STOP_MAX_STEPS}」" in line for line in report._round_lines(rows, True))
    assert report._early_stop_lines(read) == []
    header = synthetic_header(designs, _product())
    with pytest.raises(ValueError, match="settings_fingerprint"):
        loop.resume_rounds(objective, designs, _product(), path, header)
    assert path.read_bytes() == before
    assert loop.resume_rounds(objective, designs, old_settings, path, old_header).stop_reason == rows[-1].stop_reason


# ---- 「單步改善早停」與「步數到上限」不准互換，兩本新帳都是（#2176 第一輪審查） ----

STEP_CAP = "步數到上限"
Documents = list[dict[str, object]]


def _documents(path: Path) -> Documents:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_documents(path: Path, documents: Documents) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in documents), encoding="utf-8")


def _swapped(documents: Documents, written: str) -> Documents:
    """把一段空腔重調的停止原因換成 ``written``，其他一格不動：寫「步數到上限」是找沒走滿就早停的那一段；寫「單步改善早停」是找
    走滿步數、而且最後一步的改善也不超過門檻的那一段（所以只看改善看不出來）。"""
    limit = cast(float, documents[0]["retune_improvement_stop"])
    for index, row in enumerate(documents[1:], start=1):
        if "retune" not in str(row["phase"]) or row["stop_reason"] not in (EARLY_STOP, STEP_CAP):
            continue
        gain = cast(float, documents[index - 1]["value"]) - cast(float, row["value"])
        if gain <= limit and row["stop_reason"] != written:
            return [{**item, "stop_reason": written} if at == index else item for at, item in enumerate(documents)]
    raise AssertionError(f"這本帳沒有能改記成「{written}」的那一段")


@pytest.mark.parametrize(("limit", "written"), ((0.005, STEP_CAP), (0.0005, EARLY_STOP)), ids=("假上限", "假早停"))
@pytest.mark.usefixtures("double_precision")
def test_search_ledger_refuses_early_stop_and_step_cap_swapped(tmp_path: Path, limit: float, written: str) -> None:
    """抓主帳本把沒走滿 5 步的早停改記「步數到上限」、或走滿 5 步的改記「單步改善早停」（最後一步也不超過門檻）照收：
    讀回與接續都要拒收、講明那是第幾步、該記什麼，檔案一個位元組都不動。沒改過的那本照收。"""
    settings = _with_retune(_product(), improvement_stop=limit)
    path, header, designs, objective = _searched(tmp_path, settings, "ledger.jsonl")
    ledger.read_ledger(path, expected_header=header)
    _write_documents(path, _swapped(_documents(path), written))
    before = path.read_bytes()
    right = EARLY_STOP if written == STEP_CAP else STEP_CAP
    with pytest.raises(ValueError, match=f"停止原因該是「{right}」，記的是「{written}」"):
        ledger.read_ledger(path)
    with pytest.raises(ValueError, match=f"停止原因該是「{right}」，記的是「{written}」"):
        loop.resume_rounds(objective, designs, settings, path, header)
    assert path.read_bytes() == before


# 八片小場景（``_material_gradient_ties_probe`` 的 ``bowl``）整條產品路徑，重調最多 3 步。門檻 4e-5 讓主帳本、3e-6 讓換樣板帳本
# 同時有「沒走滿就早停」與「走滿、最後一步也不超過門檻」兩種段。
HOUSE_LIMITS = {run.LEDGER_FILE: 4.0e-5, run.TEMPLATES_FILE: 3.0e-6}


def _house_settings(monkeypatch: pytest.MonkeyPatch, limit: float) -> None:
    monkeypatch.setitem(house.SETTINGS, "retune", {"steps": 3, "improvement_stop": limit})


@pytest.fixture(scope="module")
def houses(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """兩個門檻各跑一場（鍵是要改的那本帳）；整份資料夾只讀，考卷各自複製一份再改。"""
    found = {}
    for name, limit in HOUSE_LIMITS.items():
        folder = tmp_path_factory.mktemp("house") / "search"
        with pytest.MonkeyPatch.context() as patch, jax.enable_x64(True):
            _house_settings(patch, limit)
            house._search(folder, house.problem("bowl"), ())
        project = run.read_project(folder).model_copy(update={"template_settings_fingerprint": "e" * 64,
                                                             "program_fingerprint": "f" * 64})
        run.write_json_atomic(folder / run.PROJECT_FILE, project)
        found[name] = folder
    return found


def _resume_command(folder: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    """產品命令列 ``resume`` 一路走到工作行程的入口與離開碼；只換掉方案與替身（合成目標）、身分核對與起行程那一步。"""
    def spawned(target: Path, mode: str, descriptor: int, **options: object) -> int:
        return worker.main([str(target), mode])

    monkeypatch.setattr("aosr.runtime.configure_calculation_jax", lambda: None)
    monkeypatch.setattr("aosr.runtime.jax_settings", lambda: ("cpu", True))
    monkeypatch.setattr("aosr.config.capabilities.load_capabilities", lambda path: None)
    monkeypatch.setattr("aosr.reporting.physics_identity.physics_identity", lambda **given: "synthetic")
    monkeypatch.setattr(run, "check_inputs", lambda project: None)
    monkeypatch.setattr(run, "load_problem", lambda *given, **options: house.problem("bowl"))
    monkeypatch.setattr(cli, "_spawn_and_wait", spawned)
    return cli.main(["resume", str(folder)])


BOOKS = (run.LEDGER_FILE, run.TEMPLATES_FILE, run.RESULT_FILE)


@pytest.mark.parametrize("written", (STEP_CAP, EARLY_STOP), ids=("假上限", "假早停"))
@pytest.mark.parametrize("name", (run.LEDGER_FILE, run.TEMPLATES_FILE))
@pytest.mark.usefixtures("double_precision")
def test_resume_command_refuses_a_swapped_stop_reason_and_keeps_the_result(
        houses: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        name: str, written: str) -> None:
    """抓竄改過的帳本接續後 ``result.json`` 改綁成新摘要：改一格停止原因（兩本之間的摘要也照改後的檔補好），產品 ``resume`` 要回
    非零、講明該記什麼，兩本帳與結果檔一個位元組都不動。沒改過的同一份資料夾回 0、三個檔逐位不變。"""
    folder = tmp_path / "search"
    shutil.copytree(houses[name], folder)
    _house_settings(monkeypatch, HOUSE_LIMITS[name])
    untouched = {item: (folder / item).read_bytes() for item in BOOKS}
    assert _resume_command(folder, monkeypatch) == cli.main(["report", "--folder", str(folder)]) == 0
    assert {item: (folder / item).read_bytes() for item in BOOKS} == untouched
    _write_documents(folder / name, _swapped(_documents(folder / name), written))
    if name == run.LEDGER_FILE:
        first, *rest = _documents(folder / run.TEMPLATES_FILE)
        _write_documents(folder / run.TEMPLATES_FILE, [{**first, "base_ledger_sha256": run.file_sha256(folder / name)}, *rest])
    before = {item: (folder / item).read_bytes() for item in BOOKS}
    capsys.readouterr()
    code = _resume_command(folder, monkeypatch)
    said = capsys.readouterr().err
    assert {item: (folder / item).read_bytes() for item in BOOKS} == before
    right = EARLY_STOP if written == STEP_CAP else STEP_CAP
    assert code != 0 and f"停止原因該是「{right}」，記的是「{written}」" in said
    readers: dict[str, Callable[[Path], object]] = {run.LEDGER_FILE: ledger.read_ledger,
                                                    run.TEMPLATES_FILE: templates.read_template_ledger}
    with pytest.raises(ValueError, match="停止原因該是"):
        readers[name](folder / name)


# ---- 標頭那兩格只收真正的數值 ----

def _read_header_only(houses: dict[str, Path], folder: Path, name: str, **changes: object) -> object:
    """只留標頭那一行（沒有列）、換幾格（給 None 是拿掉），走正式讀檔；沒有列，所以擋的只可能是標頭自己。"""
    head = {key: value for key, value in {**_documents(houses[name] / name)[0], **changes}.items()
            if value is not None or key not in changes}
    path = folder / name
    _write_documents(path, [head])
    if name == run.LEDGER_FILE:
        return ledger.read_ledger(path)[0]
    return templates.read_template_ledger(path)[0]


@pytest.mark.parametrize("bad", ("0.005", True, 0.0, -0.005, math.nan, math.inf, -math.inf), ids=repr)
@pytest.mark.parametrize("name", (run.LEDGER_FILE, run.TEMPLATES_FILE))
def test_header_limit_is_a_real_positive_finite_number(houses: dict[str, Path], tmp_path: Path, name: str, bad: object) -> None:
    """抓早停門檻把字串 "0.005"、布林 true 轉型成數字照收，或收了零、負數、非有限值；真的數值（含整數寫法）照收。"""
    for good in (0.005, 1):
        header = _read_header_only(houses, tmp_path, name, retune_improvement_stop=good)
        assert getattr(header, "retune_improvement_stop") == good
    with pytest.raises(ValueError, match="retune_improvement_stop"):
        _read_header_only(houses, tmp_path, name, retune_improvement_stop=bad)


@pytest.mark.parametrize("bad", ("5", True, 0, -5, 5.0, 5.5, math.nan, math.inf), ids=repr)
@pytest.mark.parametrize("name", (run.LEDGER_FILE, run.TEMPLATES_FILE))
def test_header_step_cap_is_a_real_positive_integer(houses: dict[str, Path], tmp_path: Path, name: str, bad: object) -> None:
    """抓步數上限把字串、布林、浮點數轉型照收，或收了零、負數；也抓兩格只記一格照收（少了上限就分不出早停與步數到上限）。"""
    header = _read_header_only(houses, tmp_path, name, retune_max_steps=5)
    assert getattr(header, "retune_max_steps") == 5
    with pytest.raises(ValueError, match="retune_max_steps"):
        _read_header_only(houses, tmp_path, name, retune_max_steps=bad)
    for missing in ("retune_max_steps", "retune_improvement_stop"):
        with pytest.raises(ValueError, match="標頭只記了一格"):
            _read_header_only(houses, tmp_path, name, **{missing: None})


# ---- 明寫 null 不是舊檔（#2176 第二輪複審） ----

NULL_RULES = ({"retune_improvement_stop": None, "retune_max_steps": None}, {"retune_improvement_stop": None},
              {"retune_max_steps": None})


def _ruled(documents: Documents, rule: dict[str, object]) -> Documents:
    """標頭那兩格整組換成 ``rule`` 寫的（沒寫的就沒有那個鍵），列不動。"""
    head = {key: value for key, value in documents[0].items() if not key.startswith("retune_")}
    return [{**head, **rule}, *documents[1:]]


@pytest.mark.parametrize("rule", NULL_RULES, ids=("兩格都是", "只寫門檻", "只寫步數上限"))
@pytest.mark.parametrize("name", (run.LEDGER_FILE, run.TEMPLATES_FILE))
def test_header_that_writes_null_is_not_an_old_ledger(houses: dict[str, Path], tmp_path: Path, name: str,
                                                      rule: dict[str, object]) -> None:
    """抓標頭明寫 null 被當成舊檔放行（只寫一格 null 也是）：讀回要拒收、點名是哪一格。兩個鍵都沒有的真舊檔照收、讀成沒有這條規則。"""
    path = tmp_path / name
    readers: dict[str, Callable[[Path], tuple[object, object]]] = {
        run.LEDGER_FILE: ledger.read_ledger, run.TEMPLATES_FILE: templates.read_template_ledger}
    head = _documents(houses[name] / name)[:1]
    _write_documents(path, _ruled(head, {}))
    old = readers[name](path)[0]
    assert (getattr(old, "retune_improvement_stop"), getattr(old, "retune_max_steps")) == (None, None)
    _write_documents(path, _ruled(head, rule))
    with pytest.raises(ValueError, match=f"{next(iter(rule))}.*明寫 null"):
        readers[name](path)


@pytest.mark.parametrize("rule", NULL_RULES, ids=("兩格都是", "只寫門檻", "只寫步數上限"))
@pytest.mark.usefixtures("double_precision")
def test_null_rule_cannot_carry_false_step_caps_into_a_finished_search(houses: dict[str, Path], tmp_path: Path,
                                                                       rule: dict[str, object]) -> None:
    """抓整份資料夾的繞法：兩本帳的早停全改記「步數到上限」、標頭明寫 null、摘要全部補好，完成判斷與報告不准採信。
    同一份資料夾拿掉那兩個鍵（舊檔的樣子）照常當完成、報告照印。"""
    folder = tmp_path / "search"
    shutil.copytree(houses[run.LEDGER_FILE], folder)

    def rewrite(written: dict[str, object]) -> None:
        for name in (run.LEDGER_FILE, run.TEMPLATES_FILE):
            documents = _ruled(_documents(folder / name), written)
            if name == run.TEMPLATES_FILE:
                documents[0]["base_ledger_sha256"] = run.file_sha256(folder / run.LEDGER_FILE)
            _write_documents(folder / name, [{**row, "stop_reason": STEP_CAP} if row.get("stop_reason") == EARLY_STOP else row
                                             for row in documents])
        result = json.loads((folder / run.RESULT_FILE).read_bytes())
        result.update(ledger_sha256=run.file_sha256(folder / run.LEDGER_FILE),
                      template_ledger_sha256=run.file_sha256(folder / run.TEMPLATES_FILE))
        (folder / run.RESULT_FILE).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    rewrite({})
    assert endpoint_run.completed_files(folder, endpoint=False) and "換樣板停止原因" in report.render_report(folder)
    rewrite(rule)
    assert not endpoint_run.completed_files(folder, endpoint=False)
    with pytest.raises(ValueError, match="明寫 null"):
        report.render_report(folder)


# ---- 接續先核設定，再決定收尾或截檔 ----

@pytest.mark.parametrize("changes", ({"steps": 4}, {"improvement_stop": 0.004}, {"improvement_stop": None}),
                         ids=("步數上限", "門檻", "設定沒有這條規則"))
@pytest.mark.parametrize("cut", (False, True), ids=("已收尾", "半輪"))
@pytest.mark.usefixtures("double_precision")
def test_resume_checks_the_settings_before_it_returns_or_cuts_the_ledger(tmp_path: Path, cut: bool,
                                                                         changes: dict[str, object]) -> None:
    """抓直接呼叫接續時只核呼叫端給的標頭：帳本與標頭記 5 步、0.005 分，設定卻不同，已收尾的照樣交回、半輪的先截檔才停。
    要在原地拒收，檔案一個位元組都不動；設定相同的照舊接得下去。"""
    settings = _product()
    path, header, designs, objective = _searched(tmp_path, settings, "ledger.jsonl")
    finished = loop.resume_rounds(objective, designs, settings, path, header)
    whole = path.read_bytes()
    if cut:
        # 第 0 輪做到一半（前段之後多留一列）：還沒有決定列，下一輪求值數那一道核對輪不到，截檔前只剩設定這一道。
        first = next(index for index, row in enumerate(ledger.read_ledger(path)[1]) if row.round is not None)
        path.write_bytes(b"".join(whole.splitlines(keepends=True)[:first + 2]))
    before = path.read_bytes()
    caught: Exception | None = None
    try:
        loop.resume_rounds(objective, designs, _with_retune(settings, **changes), path, header, should_stop=lambda: True)
    except Exception as error:
        caught = error
    assert len(path.read_bytes().splitlines()) == len(before.splitlines())
    assert path.read_bytes() == before
    assert isinstance(caught, ValueError) and "重調停止規則" in str(caught) and "設定是" in str(caught)
    assert loop.resume_rounds(objective, designs, settings, path, header).stop_reason == finished.stop_reason
