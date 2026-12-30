"""三項低頻尺的 JAX 版（#2142）在冷行程實量：同一份能量交正式 numpy 與 JAX，另量梯度與不平滑點；只求值，判決在考卷。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.scoring.low_frequency_three_axis import evaluate_three_axis, score_three_axis
from aosr.scoring.low_frequency_three_axis_jax import (
    COMPONENTS, ThreeAxisObjectiveArrays, three_axis_from_energies, three_axis_from_pressures, three_axis_objective_constants,
)
from aosr.scoring.low_frequency_three_axis_settings import three_axis_settings
from aosr.scoring.receiver_set import ReceiverRole, ReceiverSet, primary_cross
from aosr.scoring.stage_one_objective_jax import rms_floor_factor
from tests.engine import _low_frequency_three_axis_reference as ref
from tests.engine._material_gradient_cases import DIFFERENCE_STEP

PURPOSE = "dedicated_two_channel_listening_room"
SETTINGS = three_axis_settings(load_quality_targets(config_path("quality_targets.toml")), PURPOSE)
AXIS = ref.axis_hz()
RECEIVERS = primary_cross(primary_position_m=(3.0, 2.0, 1.2), offset_m=0.1)
Pair = tuple[dict[str, ref.Curve], dict[str, ref.Curve]]


def _bump(centre_hz: float, height_db: float, width_octave: float) -> ref.Curve:
    return np.asarray(height_db * np.exp(-0.5 * (np.log2(AXIS / centre_hz) / width_octave) ** 2))


def _raised(seats: dict[str, ref.Curve], change: ref.Curve) -> dict[str, ref.Curve]:
    return {name: values + change for name, values in seats.items()}


def curves(name: str) -> Pair:
    """每一題左右兩支、七個位置的 dB 曲線；名字就是那一題要考的形狀。"""
    left, right = ref.rough_seats(AXIS, 1), ref.rough_seats(AXIS, 2)
    if name in ("rough", "reordered"):
        return left, right
    if name == "one_sided_dip":
        return _raised(left, _bump(140.0, -30.0, 0.16)), right
    if name == "far_apart":
        return _raised(left, _bump(120.0, 18.0, 0.3)), _raised(right, _bump(180.0, -18.0, 0.3))
    if name == "symmetric":
        return left, left
    if name == "missing_bass":  # 30～60 Hz 整段壓低：缺低頻觸發；其餘各題都不觸發
        drop = -20.0 / (1.0 + np.exp(14.0 * np.log2(AXIS / 70.0)))
        return _raised(left, drop), _raised(right, drop)
    if name == "flat":
        return ref.flat_seats(AXIS, 71.3), ref.flat_seats(AXIS, 71.3)
    if name in ("shifted_one_point", "one_sided_needle"):  # 左右差要先各自平滑才對得上的兩題（#2161）；周圍點跟自己的主位一樣
        comb, needled = ref.comb_curve(AXIS), ref.comb_curve(AXIS)
        needled[int(np.argmin(np.abs(AXIS - 160.0)))] -= 15.0
        other = needled if name == "one_sided_needle" else ref.comb_curve(AXIS, 1.0 / 48.0)
        return {seat: comb for seat in left}, {seat: other for seat in left}
    raise ValueError(name)


CASES = ("rough", "reordered", "one_sided_dip", "far_apart", "symmetric", "missing_bass", "flat", "shifted_one_point", "one_sided_needle")


def _receivers(name: str) -> ReceiverSet:
    return ReceiverSet(points=tuple(RECEIVERS.points[index] for index in (4, 2, 0, 6, 1, 5, 3))) if name == "reordered" else RECEIVERS


def _array(pair: Pair, receivers: ReceiverSet) -> NDArray[np.float64]:
    def key(role: ReceiverRole, receiver_id: str) -> str:
        return "main" if role == ReceiverRole.PRIMARY else receiver_id
    return np.asarray([[10.0 ** (seats[key(point.role, point.receiver_id)] / 10.0) for point in receivers.points] for seats in pair])


def _numbers(arrays: ThreeAxisObjectiveArrays) -> dict[str, list[str]]:
    return {name: [float(value).hex() for value in np.atleast_1d(np.asarray(getattr(arrays, name), dtype=np.float64))]
            for name in ("components_db", "axes", "sum3")}


def _formal(pair: Pair) -> dict[str, list[str]]:
    score = score_three_axis(evaluate_three_axis(ref.energies(*pair, LowFrequencyAxis.SEARCH_48), SETTINGS.measure), SETTINGS)
    assert score.state == "scored" and score.sum3 is not None
    axes = (score.axis_low, score.axis_mid, score.axis_seat)
    assert None not in axes
    found = {item.name: item.value_db for item in score.components}
    return dict(components_db=[float(found[name]).hex() for name in COMPONENTS],
                axes=[float(value).hex() for value in axes if value is not None], sum3=[float(score.sum3).hex()])


def measure(name: str) -> dict[str, object]:
    pair, receivers = curves(name), _receivers(name)
    constants = three_axis_objective_constants(AXIS, SETTINGS, receivers, 2, frequency_axis=LowFrequencyAxis.SEARCH_48)
    energies = _array(pair, receivers)

    def total(values: jax.Array) -> jax.Array:
        return three_axis_from_energies(constants, values).sum3

    compiled = jax.jit(lambda values: three_axis_from_energies(constants, values))
    gradient = jax.jit(jax.grad(total))
    phase = np.exp(1j * np.linspace(0.0, 9.0, energies.size)).reshape(energies.shape)
    pressures = np.transpose(np.sqrt(energies) * phase, (2, 0, 1))
    single = three_axis_from_pressures(constants, jnp.asarray(pressures, dtype=jnp.complex64))
    slope = np.asarray(gradient(jnp.asarray(energies))) * energies  # 對每一格能量的相對變化
    rng = np.random.default_rng(2142)
    directions = rng.uniform(-1.0, 1.0, (6, *energies.shape))
    central = [(float(compiled(jnp.asarray(energies * np.exp(DIFFERENCE_STEP * way))).sum3)
                - float(compiled(jnp.asarray(energies * np.exp(-DIFFERENCE_STEP * way))).sum3)) / (2.0 * DIFFERENCE_STEP)
               for way in directions]
    single_gradient = np.asarray(gradient(jnp.asarray(energies, dtype=jnp.float32)))
    return dict(formal=_formal(pair), eager=_numbers(three_axis_from_energies(constants, jnp.asarray(energies))),
                jit=_numbers(compiled(jnp.asarray(energies))), pressure=_numbers(three_axis_from_pressures(constants, jnp.asarray(pressures))),
                single=_numbers(single), single_dtype=str(single.sum3.dtype),
                automatic=[float(np.sum(slope * way)) for way in directions], central=central,
                gradient_finite=bool(np.all(np.isfinite(slope)) and np.all(np.isfinite(single_gradient))),
                gradient_largest=float(np.max(np.abs(slope))), common_gain=float(np.sum(slope)))


def near_equal_sides() -> dict[str, dict[str, float]]:
    """左右只差一點點（審查 A）：兩個約 70 dB 的數相減，正式與 JAX 各自留下捨入渣；差到地板以下 JAX 當零。"""
    constants = three_axis_objective_constants(AXIS, SETTINGS, RECEIVERS, 2, frequency_axis=LowFrequencyAxis.SEARCH_48)
    index, found = COMPONENTS.index("lr_diff_rms_mid_db"), {}
    for name, apart_db in (("1e-4", 1e-4), ("5e-13", 5e-13)):
        pair = ref.flat_seats(AXIS, 70.0), ref.flat_seats(AXIS, 70.0 - apart_db)
        arrays = three_axis_from_energies(constants, jnp.asarray(_array(pair, RECEIVERS)))
        found[name] = dict(formal=float.fromhex(_formal(pair)["components_db"][index]), jax=float(arrays.components_db[index]))
    return found


def bass_floor_sides() -> list[dict[str, object]]:
    """缺低頻的捨入地板上下各一點：全平曲線只把低頻那一段壓低幾個地板；地板照產品同一個倍率算。"""
    constants = three_axis_objective_constants(AXIS, SETTINGS, RECEIVERS, 2, frequency_axis=LowFrequencyAxis.SEARCH_48)
    index, level = COMPONENTS.index("bass_deficit_db"), 71.3
    evaluate = jax.jit(jax.value_and_grad(lambda values: three_axis_from_energies(constants, values).components_db[index]))
    low, high = SETTINGS.measure.bass_range_hz
    rows: list[dict[str, object]] = []
    for dtype in (jnp.float64, jnp.float32):
        floor = rms_floor_factor(dtype) * level
        for floors in (0.0, 0.25, 4.0):
            drop = np.where((AXIS >= low) & (AXIS <= high), floors * floor, 0.0)
            seats = _raised(ref.flat_seats(AXIS, level), -drop)
            energies = _array((seats, seats), RECEIVERS)
            value, slope = evaluate(jnp.asarray(energies, dtype=dtype))
            steps = np.asarray(slope, dtype=np.float64) * energies
            rows.append(dict(dtype=str(value.dtype), floors=floors, floor_db=floor, value=float(value),
                             finite=bool(np.all(np.isfinite(steps))), largest=float(np.max(np.abs(steps)))))
    return rows


def kinks() -> dict[str, object]:
    """不平滑的點：窗內排序平手、缺低頻剛好在零、座位與左右剛好相同；在點上與兩側各推一點點，梯度都要有限而且一樣大小。"""
    constants = three_axis_objective_constants(AXIS, SETTINGS, RECEIVERS, 2, frequency_axis=LowFrequencyAxis.SEARCH_48)
    gradient = jax.jit(jax.value_and_grad(lambda values: three_axis_from_energies(constants, values).sum3))
    left, _ = curves("rough")
    x = np.log2(AXIS)
    # 台階曲線：同一窗裡一大串 dB 完全相同，名次全靠頻率先後。
    stairs = {name: np.round(values / 3.0) * 3.0 for name, values in left.items()}
    # 低頻多寡剛好是零：加一條斜線把 30～60 與 100～250 的差抵掉，再減掉剩下的捨入。
    level = left
    for _ in range(3):
        need = ref.curve_numbers(AXIS, level)["bass_balance_db"]
        spread = ref.band_mean(AXIS, x, ref.BASS) - ref.band_mean(AXIS, x, ref.MID)
        level = _raised(level, -need / spread * x)
    points: dict[str, Pair] = {"sorted_ties": (stairs, stairs), "sorted_ties_on_one_side": (stairs, left), "bass_exactly_even": (level, level),
                               "all_equal": (ref.flat_seats(AXIS, 71.3), ref.flat_seats(AXIS, 71.3)), "same_sides": (left, left)}
    out: dict[str, object] = {}
    for name, pair in points.items():
        energies = _array(pair, RECEIVERS)
        rows = []
        for push_db in (-1e-3, -1e-9, 0.0, 1e-9, 1e-3):
            nudged = energies.copy()
            nudged[0, 0] *= 10.0 ** (push_db * np.sin(5.0 * x) / 10.0)
            for dtype in (jnp.float64, jnp.float32):
                value, slope = gradient(jnp.asarray(nudged, dtype=dtype))
                rows.append(dict(push_db=push_db, dtype=str(value.dtype), value=float(value), finite=bool(np.all(np.isfinite(np.asarray(slope)))),
                                 largest=float(np.max(np.abs(np.asarray(slope, dtype=np.float64) * nudged)))))
        out[name] = rows
    return out


def unusable() -> dict[str, dict[str, bool]]:
    """有一格能量是零或無限：讀得到的頻點整把尺不可估、梯度仍有限；讀不到的頻點沒影響。"""
    constants = three_axis_objective_constants(AXIS, SETTINGS, RECEIVERS, 2, frequency_axis=LowFrequencyAxis.SEARCH_48)
    gradient = jax.jit(jax.value_and_grad(lambda values: three_axis_from_energies(constants, values).sum3))
    out: dict[str, dict[str, bool]] = {}
    broken = _array(curves("rough"), RECEIVERS)
    inside, outside = int(np.argmin(np.abs(AXIS - 90.0))), 0
    for name, where, bad in (("silent_inside", inside, 0.0), ("infinite_inside", inside, np.inf), ("silent_outside", outside, 0.0)):
        values = broken.copy()
        values[1, 3, where] = bad
        value, slope = gradient(jnp.asarray(values))
        out[name] = dict(nan=bool(np.isnan(float(value))), finite=bool(np.all(np.isfinite(np.asarray(slope)))))
    return out


def main(output: Path) -> None:
    output.write_text(json.dumps(dict(cases={name: measure(name) for name in CASES}, kinks=kinks(), unusable=unusable(),
                                      near_equal_sides=near_equal_sides(), bass_floor_sides=bass_floor_sides()), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
