"""三項低頻尺（#1977，老闆 2026-12-16）：寬凹洞、窄峰、缺低頻、左右差、座位差對獨立硬算；缺資料不可估；設定只住登記簿。

曲線全用程式造，不跑整房求解，不含任何真實房間。
"""
from __future__ import annotations

import ast
import copy
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import pytest
from pydantic import BaseModel

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityPurpose, load_quality_targets
from aosr.gui.low_frequency_places import LowFrequencyPlace, ScoredCurve, low_frequency_places
from aosr.scoring import (
    low_frequency_three_axis, low_frequency_three_axis_contract, low_frequency_three_axis_jax, low_frequency_three_axis_settings, timbre,
)
from aosr.scoring.gradient_objective_settings import gradient_objective_settings, old_ruler_objective_fingerprint
from aosr.scoring.low_frequency_three_axis import (
    evaluate_coherent_sum, evaluate_three_axis, score_three_axis, trimmed_smooth_db,
)
from aosr.scoring.low_frequency_three_axis_contract import (
    PressureSeatCurve, SpeakerPressures, ThreeAxisEvaluation, ThreeAxisPressureInput, ThreeAxisReasonCode, ThreeAxisScore,
)
from aosr.scoring.low_frequency_three_axis_settings import (
    SETTING_KEYS, ThreeAxisSettings, three_axis_settings, three_axis_settings_from_section,
)
from aosr.scoring.stage_one_low_frequency_contract import StageOneLowFrequencyInput, StageOneSeatCurve
from aosr.runtime import child_process_env, configure_jax
from tests.engine import _low_frequency_three_axis_reference as ref
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._precision_contracts import contract_value
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json
from tests.engine._stage_one_low_frequency_curves import DIRECTIONS
from tests.engine.test_stage_one_objective_jax import _within_contract
from tests.engine.test_transfer_matrix_reference import GRADIENT_ABS, GRADIENT_REL

PURPOSE = "dedicated_two_channel_listening_room"
TOLERANCE_DB = 1e-12
COMPONENTS = ("wide_dip_rms_low_db", "raw_peak_rms_low_db", "bass_deficit_db", "wide_dip_rms_mid_db",
              "raw_peak_rms_mid_db", "lr_diff_rms_mid_db", "seat_rms_db")
AXES = ("axis_low", "axis_mid", "axis_seat")


def _section() -> QualityPurpose:
    return load_quality_targets(config_path("quality_targets.toml")).stage_one(PURPOSE)


@pytest.fixture(scope="module")
def settings() -> ThreeAxisSettings:
    return three_axis_settings(load_quality_targets(config_path("quality_targets.toml")), PURPOSE)


def _score(data: StageOneLowFrequencyInput, settings: ThreeAxisSettings) -> ThreeAxisScore:
    score = score_three_axis(evaluate_three_axis(data, settings.measure), settings)
    assert score.state == "scored", score.reason_codes
    return score


def _numbers(score: ThreeAxisScore) -> dict[str, float]:
    totals = {"axis_low": score.axis_low, "axis_mid": score.axis_mid, "axis_seat": score.axis_seat, "sum3": score.sum3}
    out: dict[str, float] = {item.name: item.value_db for item in score.components}
    return {**out, **{name: value for name, value in totals.items() if value is not None}}


def _largest_gap(got: dict[str, float], want: dict[str, float]) -> float:
    assert set(got) == set(want)
    return max(abs(got[name] - want[name]) for name in want)


# ---- 截尾平滑 ----

@pytest.mark.parametrize("frequencies", [
    ref.axis_hz(LowFrequencyAxis.SEARCH_48), ref.axis_hz(LowFrequencyAxis.SEARCH), ref.axis_hz(LowFrequencyAxis.VERIFICATION),
    np.sort(np.random.default_rng(5).uniform(20.0, 300.0, 160)),
], ids=["48 points", "24 points", "1 Hz", "uneven"])
def test_trimmed_smoothing_matches_a_window_by_window_answer(frequencies: ref.Curve) -> None:
    octaves = np.log2(frequencies)
    for level in np.random.default_rng(11).normal(0.0, 9.0, (6, len(frequencies))):
        got = trimmed_smooth_db(octaves, timbre._octave_weights(octaves), level, width_octave=ref.WIDTH_OCTAVE, trim_per_end=ref.TRIM)
        assert float(np.abs(got - ref.slow_trimmed(frequencies, level)).max()) < TOLERANCE_DB


def test_one_point_needle_leaves_the_smoothed_line_alone_and_a_wide_dip_stays() -> None:
    """48 點搜尋軸一窗 9 點、單點佔九分之一，小於每端截掉的四分之一：再深的針洞都進不了平滑線；17 點寬的凹洞中央原深度留著。"""
    frequencies = ref.axis_hz()
    octaves, at = np.log2(frequencies), int(np.argmin(np.abs(frequencies - 160.0)))
    weights = timbre._octave_weights(octaves)

    def smooth(level: ref.Curve) -> ref.Curve:
        return np.asarray(trimmed_smooth_db(octaves, weights, level, width_octave=ref.WIDTH_OCTAVE, trim_per_end=ref.TRIM))

    needle = np.zeros(len(frequencies))
    needle[at] = -60.0
    assert float(np.abs(smooth(needle)).max()) < TOLERANCE_DB
    wide = np.zeros(len(frequencies))
    wide[at - 8:at + 9] = -10.0
    assert abs(float(smooth(wide)[at]) + 10.0) < TOLERANCE_DB
    assert float(np.abs(smooth(wide + needle) - smooth(wide)).max()) < TOLERANCE_DB


def test_a_needle_does_not_reach_the_wide_dip_component(settings: ThreeAxisSettings) -> None:
    frequencies = ref.axis_hz()
    flat, needled = ref.flat_seats(frequencies), ref.flat_seats(frequencies)
    for name in needled:
        needled[name][int(np.argmin(np.abs(frequencies - 160.0)))] = -60.0
    assert _numbers(_score(ref.energies(flat, flat), settings))["wide_dip_rms_mid_db"] == 0.0
    assert _numbers(_score(ref.energies(needled, needled), settings))["wide_dip_rms_mid_db"] < TOLERANCE_DB


# ---- 三軸與細項 ----

@pytest.mark.parametrize("axis", [LowFrequencyAxis.SEARCH_48, LowFrequencyAxis.VERIFICATION])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_component_and_axis_matches_the_independent_answer(
        axis: LowFrequencyAxis, seed: int, settings: ThreeAxisSettings) -> None:
    frequencies = ref.axis_hz(axis)
    left, right = ref.rough_seats(frequencies, seed), ref.rough_seats(frequencies, seed + 100)
    want = ref.expected(frequencies, (left, right))
    # 七個細項都真的有東西可比，不是零對零。
    assert min(want[name] for name in COMPONENTS if name != "bass_deficit_db") > 0.1
    assert _largest_gap(_numbers(_score(ref.energies(left, right, axis), settings)), want) < TOLERANCE_DB


def test_bass_shortfall_is_averaged_over_both_speakers_before_it_is_cut_at_zero(settings: ThreeAxisSettings) -> None:
    """左支 30–60 Hz 少 4 dB、右支多 2 dB：平均少 1 dB 就是 1，不是各自截零再平均的 2；手算答案。"""
    frequencies = ref.axis_hz()
    left, right = ref.flat_seats(frequencies), ref.flat_seats(frequencies)
    for name in left:
        left[name][frequencies <= 60.0] = -4.0
        right[name][frequencies <= 60.0] = 2.0
    evaluation = evaluate_three_axis(ref.energies(left, right), settings.measure)
    assert evaluation.payload is not None
    assert [round(curve.bass_balance_db, 9) for curve in evaluation.payload.curves] == [-4.0, 2.0]
    assert abs(_numbers(_score(ref.energies(left, right), settings))["bass_deficit_db"] - 1.0) < TOLERANCE_DB
    # 低頻比中低頻多：不算缺，也不倒扣。
    assert _numbers(_score(ref.energies(right, right), settings))["bass_deficit_db"] == 0.0


def test_level_offsets_between_speakers_and_seats_are_read_as_they_are(settings: ThreeAxisSettings) -> None:
    """左支整條大 3 dB、周圍點整條大 2 dB：左右差 3、座位差 2，不扣平均；其餘都是零。"""
    frequencies = ref.axis_hz()
    left, right = ref.flat_seats(frequencies, 3.0), ref.flat_seats(frequencies)
    for seats in (left, right):
        for name in DIRECTIONS:
            seats[name] = seats[name] + 2.0
    got = _numbers(_score(ref.energies(left, right), settings))
    assert abs(got["lr_diff_rms_mid_db"] - 3.0) < TOLERANCE_DB and abs(got["seat_rms_db"] - 2.0) < TOLERANCE_DB
    assert abs(got["axis_mid"] - 3.0) < TOLERANCE_DB and got["axis_low"] < TOLERANCE_DB
    assert abs(got["sum3"] - 5.0) < TOLERANCE_DB


def test_identical_speakers_have_exactly_no_left_right_difference(settings: ThreeAxisSettings) -> None:
    seats = ref.rough_seats(ref.axis_hz(), 4)
    assert _numbers(_score(ref.energies(seats, seats), settings))["lr_diff_rms_mid_db"] == 0.0


def _only_left_right(left: ref.Curve, right: ref.Curve, settings: ThreeAxisSettings) -> float:
    """兩條主位曲線（周圍點跟自己的主位相同）的中低頻左右差。"""
    left_seats, right_seats = ({name: level for name in ("main", *DIRECTIONS)} for level in (left, right))
    return _numbers(_score(ref.energies(left_seats, right_seats), settings))["lr_diff_rms_mid_db"]


@pytest.mark.parametrize(("base", "change", "unsmoothed", "expected"), [
    # 真的不對稱要留住：整段差 3 dB 一分不少，1/3 八度寬、6 dB 的凹洞留九成以上。
    ("flat", "three_db_everywhere", 3.000, 3.000), ("comb", "three_db_everywhere", 3.000, 3.000),
    ("flat", "third_octave_dip", 3.106, 2.965), ("comb", "third_octave_dip", 3.106, 2.911),
    # 只有一個頻點的針洞：平的底完全看不到，起伏的底會牽動窗內名次、留一點點。
    ("flat", "one_point_needle", 1.883, 0.000), ("comb", "one_point_needle", 1.883, 0.675),
    # 同一條曲線只差一個頻點沒對準（1/48 八度）：舊量法把沒對準的窄洞當成左右不同。
    ("comb", "shifted_one_point", 2.679, 0.923),
])
def test_left_right_difference_keeps_wide_differences_and_lets_go_of_narrow_ones(
        base: str, change: str, unsmoothed: float, expected: float, settings: ThreeAxisSettings) -> None:
    """#2161（Florian 2026-12-25）：左右各自先 1/6 八度去頭去尾平滑再相減。數字是這兩條編的底曲線自己的。

    ``unsmoothed`` 是改之前的量法（直接逐頻相減），當場另算一次，證明這一題真的分得出新舊。"""
    frequencies = ref.axis_hz()
    octaves, at = np.log2(frequencies), int(np.argmin(np.abs(frequencies - 160.0)))
    left = ref.comb_curve(frequencies) if base == "comb" else np.full(len(frequencies), 70.0)
    right = left.copy()
    if change == "three_db_everywhere":
        right += 3.0
    elif change == "third_octave_dip":
        right[np.abs(octaves - octaves[at]) <= 1.0 / 6.0 + 1e-9] -= 6.0
    elif change == "one_point_needle":
        right[at] -= 15.0
    else:
        right = ref.comb_curve(frequencies, 1.0 / 48.0)
    assert ref.band_rms(frequencies, left - right, ref.MID) == pytest.approx(unsmoothed, abs=5e-4)
    got = _only_left_right(left, right, settings)
    assert got == pytest.approx(expected, abs=5e-4)
    by_hand = ref.band_rms(frequencies, ref.slow_trimmed(frequencies, left) - ref.slow_trimmed(frequencies, right), ref.MID)
    assert abs(got - by_hand) < TOLERANCE_DB
    assert _only_left_right(right, left, settings) == got  # 左右對調不變


def test_each_side_is_smoothed_before_the_subtraction_not_after(settings: ThreeAxisSettings) -> None:
    """先平滑再相減，不是相減完再平滑：兩邊各自排名次，答案不同；接反了這一題紅。"""
    frequencies = ref.axis_hz()
    left, right = ref.comb_curve(frequencies), ref.comb_curve(frequencies, 1.0 / 48.0)
    after = ref.band_rms(frequencies, ref.slow_trimmed(frequencies, left - right), ref.MID)
    assert abs(_only_left_right(left, right, settings) - after) > 0.05


@pytest.mark.parametrize("level_db", [0.0, 83.7, -41.3])
def test_flat_curves_score_exactly_zero_at_any_loudness(level_db: float, settings: ThreeAxisSettings) -> None:
    seats = ref.flat_seats(ref.axis_hz(), level_db)
    assert set(_numbers(_score(ref.energies(seats, seats), settings)).values()) == {0.0}


def test_worst_points_name_the_speaker_frequency_and_seat(settings: ThreeAxisSettings) -> None:
    frequencies = ref.axis_hz()
    left, right = ref.flat_seats(frequencies), ref.flat_seats(frequencies)
    peak_at, dip_at = int(np.argmin(np.abs(frequencies - 47.0))), int(np.argmin(np.abs(frequencies - 160.0)))
    for name in left:
        left[name][peak_at] += 20.0
        right[name][dip_at - 8:dip_at + 9] -= 12.0
    right["up"] = right["up"] + 5.0
    payload = evaluate_three_axis(ref.energies(left, right), settings.measure).payload
    assert payload is not None
    peak, dip, seat = payload.worst_raw_peak_low, payload.worst_wide_dip_mid, payload.worst_seat
    assert (peak.speaker_id, peak.frequency_hz) == ("left", float(frequencies[peak_at]))
    assert peak.value_db == pytest.approx(float(ref.off_own_line(frequencies, left["main"])[peak_at]), abs=TOLERANCE_DB)
    smoothed = ref.off_own_line(frequencies, ref.slow_trimmed(frequencies, right["main"]))
    inside = (frequencies >= ref.MID[0]) & (frequencies <= ref.MID[1])
    assert dip.speaker_id == "right" and dip.value_db == pytest.approx(float(-smoothed[inside].min()), abs=TOLERANCE_DB)
    assert (seat.speaker_id, seat.direction_relative_to_primary) == ("right", "up")
    assert seat.difference_rms_db == pytest.approx(5.0, abs=TOLERANCE_DB)


# ---- 低頻分頁指出來的位置（網頁上方那兩格與圖上的淡底）----

def _places(left: dict[str, ref.Curve], right: dict[str, ref.Curve], settings: ThreeAxisSettings) -> dict[str, LowFrequencyPlace]:
    """照網頁那條路：評估、合分，加上計分用的曲線，問要指哪裡；細項代號 → 那一格。"""
    data = ref.energies(left, right)
    evaluation = evaluate_three_axis(data, settings.measure)
    curves = [ScoredCurve(role=f"role-{speaker.speaker_id}", receiver_id=seat.receiver_id,
                          receiver_role="primary" if seat is speaker.primary else "surrounding", frequencies_hz=seat.frequencies_hz,
                          level_db=tuple(None if value is None else 10 * math.log10(value) for value in seat.fem_energy))
              for speaker in data.speakers for seat in (speaker.primary, *speaker.surrounding)]
    found = low_frequency_places(evaluation, score_three_axis(evaluation, settings), curves,
                                 {speaker.speaker_id: f"role-{speaker.speaker_id}" for speaker in data.speakers})
    return {item.component: item for item in found}


def _raised(seats: dict[str, ref.Curve], *bumps: tuple[float, float, float]) -> dict[str, ref.Curve]:
    """整支喇叭（主位與周圍一起）在 low～high Hz 加 gain dB：座位差不變，只動左右差與形狀。"""
    hz = ref.axis_hz()
    gain = sum((np.where((hz >= low) & (hz <= high), db, 0.0) for low, high, db in bumps), np.zeros(len(hz)))
    return {name: curve + gain for name, curve in seats.items()}


def _assert_shortest_half(place: LowFrequencyPlace, gap: ref.Curve) -> None:
    """標的那一段裝得下中低頻左右差的一半以上，少任何一端的一點就不到一半：是最短的一段，不是隨便一段夠大的。

    ``gap`` 由獨立硬算的平滑相減而來，跟計分扣的是同一個差。"""
    hz = ref.axis_hz()
    cells = dict(zip(*ref.band_cells(hz, ref.MID), strict=True))
    whole = math.fsum(cell * gap[at] ** 2 for at, cell in cells.items())
    held = [at for at in cells if place.low_hz <= hz[at] <= place.high_hz]
    assert math.sqrt(whole) == pytest.approx(ref.band_rms(hz, gap, ref.MID))
    assert math.fsum(cells[at] * gap[at] ** 2 for at in held) >= whole / 2
    for shorter in (held[1:], held[:-1]):
        assert math.fsum(cells[at] * gap[at] ** 2 for at in shorter) < whole / 2


def test_left_right_place_is_the_shortest_scored_stretch_holding_half_of_the_difference(settings: ThreeAxisSettings) -> None:
    """130 Hz 一帶差 3 dB、210 Hz 一帶差 9 dB，計分範圍外的 270 Hz 差 20 dB：指 210 那一段，不被範圍外拉走。"""
    hz, flat = ref.axis_hz(), ref.flat_seats(ref.axis_hz())
    right = _raised(flat, (120.0, 140.0, 3.0), (196.0, 225.0, 9.0), (260.0, 290.0, 20.0))
    place = _places(flat, right, settings)["lr_diff_rms_mid_db"]
    assert 190.0 < place.low_hz < place.high_hz < 230.0
    assert place.roles == ("role-left", "role-right")
    _assert_shortest_half(place, ref.slow_trimmed(hz, right["main"]) - ref.slow_trimmed(hz, flat["main"]))


def test_left_right_place_skips_a_needle_the_score_does_not_count(settings: ThreeAxisSettings) -> None:
    """132 Hz 只有一個頻點差 40 dB、196–225 Hz 整段差 3 dB：計分先平滑、尖針進不了分數，標的也要是整段那一處（#2161、#2178）。"""
    hz, flat = ref.axis_hz(), ref.flat_seats(ref.axis_hz())
    needle = int(np.argmin(np.abs(hz - 132.0)))
    right = _raised(flat, (196.0, 225.0, 3.0), (float(hz[needle]), float(hz[needle]), -40.0))
    raw = right["main"] - flat["main"]
    smoothed = ref.slow_trimmed(hz, right["main"]) - ref.slow_trimmed(hz, flat["main"])
    # 這一題真的分得出新舊：沒平滑時那一個頻點自己就超過一半，平滑後它那裡一點差都不剩。
    cells = dict(zip(*ref.band_cells(hz, ref.MID), strict=True))
    assert cells[needle] * raw[needle] ** 2 > math.fsum(cell * raw[at] ** 2 for at, cell in cells.items()) / 2
    assert np.count_nonzero(raw == -40.0) == 1 and abs(smoothed[needle]) < TOLERANCE_DB
    place = _places(flat, right, settings)["lr_diff_rms_mid_db"]
    assert 190.0 < place.low_hz < place.high_hz < 230.0, place.place_text
    _assert_shortest_half(place, smoothed)


def test_a_difference_only_outside_the_scored_range_points_nowhere(settings: ThreeAxisSettings) -> None:
    flat = ref.flat_seats(ref.axis_hz())
    assert "lr_diff_rms_mid_db" not in _places(flat, _raised(flat, (260.0, 290.0, 20.0)), settings)


def test_the_costliest_dip_is_pointed_at_its_stored_worst_frequency_and_speaker(settings: ThreeAxisSettings) -> None:
    """兩支都在 70 Hz 凹 12 dB、右邊再深一點：第一格指右邊那一點；左右差是零就沒有第二格。"""
    hz, flat = ref.axis_hz(), ref.flat_seats(ref.axis_hz())
    left, right = _raised(flat, (65.0, 76.0, -12.0)), _raised(flat, (65.0, 76.0, -13.0))
    data = ref.energies(left, right)
    payload = evaluate_three_axis(data, settings.measure).payload
    assert payload is not None
    found = _places(left, right, settings)
    assert list(found) == ["wide_dip_rms_low_db"]
    place, worst = found["wide_dip_rms_low_db"], payload.worst_wide_dip_low
    assert place.low_hz < worst.frequency_hz < place.high_hz
    assert math.log2(place.high_hz / place.low_hz) == pytest.approx(ref.WIDTH_OCTAVE)
    assert (worst.speaker_id, place.roles, place.marked) == ("right", ("role-right",), True)
    assert place.place_text == f"約 {float(f'{worst.frequency_hz:.2g}'):g} Hz"
    score = _score(data, settings)
    cost = next(item.weighted_cost for item in score.components if item.name == "wide_dip_rms_low_db")
    assert score.sum3 is not None
    assert place.note_text == f"超低頻寬凹洞扣 {cost:.1f}，低頻總共扣 {score.sum3:.1f}"
    assert hz[0] < place.low_hz


def test_a_small_left_right_difference_is_written_but_not_marked_on_the_chart(settings: ThreeAxisSettings) -> None:
    """左右差不是中低頻裡扣最多的：上面照寫在哪一段，圖上不標；它變成扣最多的就只剩一格、圖上有標。"""
    rough = ref.rough_seats(ref.axis_hz(), 1)
    small = _places(rough, _raised(rough, (196.0, 225.0, 1.0)), settings)
    side = small["lr_diff_rms_mid_db"]
    assert len(small) == 2 and not side.marked and side.title_text == "左右差主要在"
    assert [item.marked for name, item in small.items() if name != "lr_diff_rms_mid_db"] == [True]
    flat = ref.flat_seats(ref.axis_hz())
    alone = _places(flat, _raised(flat, (20.0, 300.0, 6.0)), settings)
    assert list(alone) == ["lr_diff_rms_mid_db"]
    assert alone["lr_diff_rms_mid_db"].marked and alone["lr_diff_rms_mid_db"].title_text.startswith("扣最多的是左右差")


def test_seat_difference_and_missing_bass_point_at_their_own_ranges(settings: ThreeAxisSettings) -> None:
    hz, flat = ref.axis_hz(), ref.flat_seats(ref.axis_hz())
    uneven = {name: curve if name == "main" else _raised({name: curve}, (150.0, 170.0, 8.0))[name] for name, curve in flat.items()}
    seat = _places(uneven, uneven, settings)
    assert list(seat) == ["seat_rms_db"] and 145.0 < seat["seat_rms_db"].low_hz < seat["seat_rms_db"].high_hz < 175.0
    # 低頻一路往下掉的直線：凹洞與窄峰都量不到，只剩缺低頻。
    thin = {name: curve + 6.0 * np.log2(hz) for name, curve in flat.items()}
    bass = _places(thin, thin, settings)
    assert [(name, item.place_text) for name, item in bass.items()] == [("bass_deficit_db", "30–60 Hz")]


def test_a_flat_or_unmeasurable_room_points_nowhere(settings: ThreeAxisSettings) -> None:
    flat = ref.flat_seats(ref.axis_hz())
    assert _places(flat, flat, settings) == {}
    evaluation = evaluate_three_axis(ref.energies(flat, flat), settings.measure)
    assert low_frequency_places(evaluation, None, (), {}) == ()


# ---- 左右相干疊加 ----

def _pressures(left: dict[str, np.ndarray], right: dict[str, np.ndarray],
               axis: LowFrequencyAxis = LowFrequencyAxis.SEARCH_48) -> ThreeAxisPressureInput:
    frequencies = tuple(float(value) for value in ref.axis_hz(axis))

    def seat(name: str, values: np.ndarray) -> PressureSeatCurve:
        return PressureSeatCurve(receiver_id=name, direction_relative_to_primary=None if name == "main" else name,
                                 report_id=f"report-{name}", frequencies_hz=frequencies,
                                 pressure=tuple(complex(value) for value in values))

    return ThreeAxisPressureInput(candidate_id="candidate-a", low_frequency_axis=axis, speakers=tuple(
        SpeakerPressures(speaker_id=side, primary=seat("main", seats["main"]),
                         surrounding=tuple(seat(name, seats[name]) for name in DIRECTIONS))
        for side, seats in (("left", left), ("right", right))))


def _with_phase(seats: dict[str, ref.Curve], delay_s: float) -> dict[str, np.ndarray]:
    phase = np.exp(-2j * math.pi * ref.axis_hz() * delay_s)
    return {name: 10.0 ** (level / 20.0) * phase for name, level in seats.items()}


def test_in_phase_sum_is_six_db_up_and_keeps_the_single_speaker_shape(settings: ThreeAxisSettings) -> None:
    seats = ref.rough_seats(ref.axis_hz(), 6)
    data = _pressures(_with_phase(seats, 0.0), _with_phase(seats, 0.0))
    evaluation = evaluate_coherent_sum(data, settings.measure)
    score = score_three_axis(evaluation, settings)
    assert (score.basis, evaluation.basis) == ("coherent_sum", "coherent_sum")
    # 同一條曲線整條大 6.02 dB：形狀不變，所以等於單支的答案；沒有左右差這一項（不是填零）。
    want = ref.expected(ref.axis_hz(), (seats,))
    assert "lr_diff_rms_mid_db" not in want and _largest_gap(_numbers(score), want) < TOLERANCE_DB
    assert evaluation.payload is not None and evaluation.payload.lr_diff_rms_mid_db is None


def test_delayed_sum_follows_the_complex_pressures_not_the_energies(settings: ThreeAxisSettings) -> None:
    """右支晚 2.6 ms：約 190 Hz 反相。答案用考卷自己相加的複數聲壓算，跟能量相加的答案差得看得見。"""
    frequencies = ref.axis_hz()
    left, right = ref.rough_seats(frequencies, 7), ref.rough_seats(frequencies, 8)
    one, two = _with_phase(left, 0.0), _with_phase(right, 0.0026)
    summed = {name: np.asarray(20.0 * np.log10(np.abs(one[name] + two[name]))) for name in one}
    got = _numbers(score_three_axis(evaluate_coherent_sum(_pressures(one, two), settings.measure), settings))
    assert _largest_gap(got, ref.expected(frequencies, (summed,))) < TOLERANCE_DB
    by_energy = {name: np.asarray(10.0 * np.log10(np.abs(one[name]) ** 2 + np.abs(two[name]) ** 2)) for name in one}
    assert abs(got["axis_mid"] - ref.expected(frequencies, (by_energy,))["axis_mid"]) > 1.0


def test_full_cancellation_is_not_measurable(settings: ThreeAxisSettings) -> None:
    seats = _with_phase(ref.rough_seats(ref.axis_hz(), 9), 0.0)
    evaluation = evaluate_coherent_sum(_pressures(seats, {name: -value for name, value in seats.items()}), settings.measure)
    assert evaluation.state == "unavailable" and evaluation.reason_codes == (ThreeAxisReasonCode.NON_POSITIVE_ENERGY,)


def test_pressure_input_also_gives_the_per_speaker_energies(settings: ThreeAxisSettings) -> None:
    """同一份複數聲壓：|p|² 就是左右各算那一版要的能量，跟直接交能量的答案一樣。"""
    frequencies = ref.axis_hz()
    left, right = ref.rough_seats(frequencies, 10), ref.rough_seats(frequencies, 11)
    data = _pressures(_with_phase(left, 0.001), _with_phase(right, 0.003)).speaker_energies()
    assert _largest_gap(_numbers(_score(data, settings)), ref.expected(frequencies, (left, right))) < TOLERANCE_DB


def test_one_speaker_missing_a_pressure_is_not_filled_by_the_other(settings: ThreeAxisSettings) -> None:
    seats = _with_phase(ref.rough_seats(ref.axis_hz(), 12), 0.0)
    data = _pressures(seats, seats)
    right = data.speakers[1]
    hole = tuple(None if index == 90 else value for index, value in enumerate(right.primary.pressure))
    broken = data.model_copy(update={"speakers": (data.speakers[0], right.model_copy(update={
        "primary": right.primary.model_copy(update={"pressure": hole})}))})
    assert evaluate_coherent_sum(broken, settings.measure).reason_codes == (ThreeAxisReasonCode.MISSING_DECLARED_POINT,)


def test_pressure_input_refuses_a_wrong_seat_group() -> None:
    seats = _with_phase(ref.flat_seats(ref.axis_hz()), 0.0)
    raw = _pressures(seats, seats).model_dump()
    raw["speakers"][1]["surrounding"] = raw["speakers"][1]["surrounding"][:5]
    with pytest.raises(ValueError, match="周圍方向"):
        ThreeAxisPressureInput.model_validate(raw)


# ---- 缺資料一律不可估 ----

def _edited(change: Callable[[StageOneSeatCurve], StageOneSeatCurve], *, seat: str = "main") -> StageOneLowFrequencyInput:
    """右支某一個座位動手腳，其餘照舊。"""
    seats = ref.rough_seats(ref.axis_hz(), 13)
    data = ref.energies(seats, seats)
    right = data.speakers[1]
    if seat == "main":
        broken = right.model_copy(update={"primary": change(right.primary)})
    else:
        broken = right.model_copy(update={"surrounding": tuple(
            change(item) if item.receiver_id == seat else item for item in right.surrounding)})
    return data.model_copy(update={"speakers": (data.speakers[0], broken)})


def _index(frequency_hz: float) -> int:
    return int(np.argmin(np.abs(ref.axis_hz() - frequency_hz)))


def _valued(frequency_hz: float, value: float | None) -> Callable[[StageOneSeatCurve], StageOneSeatCurve]:
    def change(curve: StageOneSeatCurve) -> StageOneSeatCurve:
        energy = tuple(value if index == _index(frequency_hz) else old for index, old in enumerate(curve.fem_energy))
        return curve.model_copy(update={"fem_energy": energy})
    return change


def _without(frequency_hz: float) -> Callable[[StageOneSeatCurve], StageOneSeatCurve]:
    def change(curve: StageOneSeatCurve) -> StageOneSeatCurve:
        at = _index(frequency_hz)
        return curve.model_copy(update={"frequencies_hz": curve.frequencies_hz[:at] + curve.frequencies_hz[at + 1:],
                                        "fem_energy": curve.fem_energy[:at] + curve.fem_energy[at + 1:]})
    return change


def _extra(frequency_hz: float) -> Callable[[StageOneSeatCurve], StageOneSeatCurve]:
    def change(curve: StageOneSeatCurve) -> StageOneSeatCurve:
        rows = sorted([*zip(curve.frequencies_hz, curve.fem_energy, strict=True), (frequency_hz, 1.0)], key=lambda row: row[0])
        return curve.model_copy(update={"frequencies_hz": tuple(row[0] for row in rows), "fem_energy": tuple(row[1] for row in rows)})
    return change


@pytest.mark.parametrize("seat", ["main", "up"])
@pytest.mark.parametrize(("change", "reason"), [
    (_without(120.0), "missing_declared_point"),
    (_valued(120.0, None), "missing_declared_point"),
    (_without(29.0), "missing_declared_point"),  # 計分範圍外，但 30 Hz 的平滑窗讀得到它
    (_valued(120.0, 0.0), "non_positive_energy"),
    (_valued(120.0, -1.0), "non_positive_energy"),
    (_valued(120.0, math.nan), "non_positive_energy"),
    (_valued(120.0, math.inf), "non_positive_energy"),
    (_extra(120.5), "frequency_axis_mismatch"),
])
def test_bad_points_are_reported_and_never_filled(
        change: Callable[[StageOneSeatCurve], StageOneSeatCurve], reason: str, seat: str, settings: ThreeAxisSettings) -> None:
    evaluation = evaluate_three_axis(_edited(change, seat=seat), settings.measure)
    assert evaluation.state == "unavailable" and evaluation.payload is None
    assert [(item.speaker_id, item.reason_code.value) for item in evaluation.unavailable] == [("right", reason)]
    score = score_three_axis(evaluation, settings)
    assert score.state == "unavailable" and [code.value for code in score.reason_codes] == [reason]
    assert (score.axis_low, score.axis_mid, score.axis_seat, score.sum3, score.components) == (None, None, None, None, ())


def test_points_no_window_reads_do_not_matter(settings: ThreeAxisSettings) -> None:
    """28.3 Hz 以下沒有任何一窗讀得到：缺了或寫壞了都不影響，答案跟完整的逐位相同。"""
    seats = ref.rough_seats(ref.axis_hz(), 13)
    whole = evaluate_three_axis(ref.energies(seats, seats), settings.measure)
    for change in (_without(22.0), _valued(22.0, math.nan), _extra(21.7)):
        assert evaluate_three_axis(_edited(change), settings.measure) == whole


def test_a_single_speaker_is_not_measurable(settings: ThreeAxisSettings) -> None:
    seats = ref.rough_seats(ref.axis_hz(), 14)
    data = ref.energies(seats, seats)
    evaluation = evaluate_three_axis(data.model_copy(update={"speakers": data.speakers[:1]}), settings.measure)
    assert evaluation.reason_codes == (ThreeAxisReasonCode.SPEAKER_PAIR_REQUIRED,)


@pytest.mark.parametrize(("bounds", "field", "reason"), [
    ((30.0, 500.0), "line_fit_range_hz", "scoring_range_gap"),   # 宣告軸只到 300 Hz：不外插
    ((10.0, 250.0), "seat_range_hz", "scoring_range_gap"),
    ((100.1, 100.2), "mid_band_hz", "insufficient_points"),      # 兩個軸點中間，一點都沒有
    ((100.1, 100.2), "bass_range_hz", "insufficient_points"),
])
def test_ranges_the_axis_cannot_cover_are_reported(
        bounds: tuple[float, float], field: str, reason: str, settings: ThreeAxisSettings) -> None:
    seats = ref.rough_seats(ref.axis_hz(), 15)
    measure = settings.measure.model_copy(update={field: bounds})
    evaluation = evaluate_three_axis(ref.energies(seats, seats), measure)
    assert [code.value for code in evaluation.reason_codes] == [reason]


# ---- 設定與身分 ----

def test_formal_registry_holds_the_numbers_decided_on_2026_12_16(settings: ThreeAxisSettings) -> None:
    measure = settings.measure
    assert (measure.line_fit_range_hz, measure.low_band_hz, measure.mid_band_hz) == (ref.FIT, ref.LOW, ref.MID)
    assert (measure.bass_range_hz, measure.bass_reference_range_hz, measure.seat_range_hz) == (ref.BASS, ref.MID, ref.SEAT)
    assert (measure.smoothing_width_octave, measure.trim_per_end) == (ref.WIDTH_OCTAVE, ref.TRIM)
    assert dict(settings.weights) == {name: ref.WIDE_DIP_WEIGHT if name.startswith("wide_dip") else 1.0 for name in COMPONENTS}
    assert dict(settings.axis_weights) == dict.fromkeys(AXES, 1.0)
    assert settings.status == "baseline"
    records = [record for entry in _section().entries if entry.key in SETTING_KEYS
               for record in (entry.item if hasattr(entry, "item") else (entry,))]
    assert {(record.status, record.source_kind) for record in records} == {("baseline", "product_choice")}
    assert all("#1977" in record.source and "2026-12-16" in record.source for record in records)


def _changed(key: str) -> QualityPurpose:
    """把一格換成另一個合法值：頻段上界縮 10%，其餘乘 0.9；權重表每列乘 0.9，目標的較差參考不動、目標值加 0.1。"""
    section = _section()

    def edit(entry: BaseModel) -> BaseModel:
        raw = entry.model_dump()
        if raw["key"] != key:
            return entry
        if "item" in raw:
            raw["item"] = [{**row, "value": row["value"] * 0.9} for row in raw["item"]]
        elif isinstance(raw["value"], (tuple, list)):
            raw["value"] = (raw["value"][0], raw["value"][1] * 0.9)
        elif "cost_shape" in raw:
            raw["value"] = raw["value"] + 0.1
        else:
            raw["value"] = raw["value"] * 0.9
        return type(entry).model_validate(raw)

    return section.model_copy(update={part: tuple(edit(entry) for entry in getattr(section, part))
                                      for part in ("setting", "target", "weight")})


@pytest.mark.parametrize("key", SETTING_KEYS)
def test_every_registry_cell_is_really_read(key: str, settings: ThreeAxisSettings) -> None:
    """每一格改了指紋都換；會影響答案的那幾格（目標值只是零點宣告，不進算式）改了答案也換。"""
    changed = three_axis_settings_from_section(_changed(key))
    assert changed.fingerprint != settings.fingerprint
    seats = ref.rough_seats(ref.axis_hz(), 1), ref.rough_seats(ref.axis_hz(), 101)
    for low in seats[0].values(), seats[1].values():
        for curve in low:
            curve[ref.axis_hz() <= 60.0] -= 6.0  # 讓缺低頻那一項不是零，兩格頻段才看得出來
    before, after = (_numbers(_score(ref.energies(*seats), item)) for item in (settings, changed))
    is_target = key.rsplit(".", 1)[-1] in COMPONENTS
    assert (before == after) is is_target


def test_missing_or_mismatched_settings_are_named() -> None:
    section = _section()
    for key in SETTING_KEYS:
        without = section.model_copy(update={part: tuple(entry for entry in getattr(section, part) if entry.key != key)
                                             for part in ("setting", "target", "weight")})
        with pytest.raises(ValueError, match=key.replace(".", r"\.")):
            three_axis_settings_from_section(without)
    uneven = section.model_copy(update={"target": tuple(
        entry.model_copy(update={"worse_reference": 2.0}) if entry.key.endswith(".lr_diff_rms_mid_db") else entry
        for entry in section.target)})
    with pytest.raises(ValueError, match="較差參考"):
        three_axis_settings_from_section(uneven)


def test_scoring_refuses_an_evaluation_made_with_other_ranges(settings: ThreeAxisSettings) -> None:
    seats = ref.rough_seats(ref.axis_hz(), 16)
    other = evaluate_three_axis(ref.energies(seats, seats), settings.measure.model_copy(update={"trim_per_end": 0.1}))
    with pytest.raises(ValueError, match="量法設定"):
        score_three_axis(other, settings)


def test_smoothing_the_difference_is_a_new_version_and_the_old_measurement_is_not_rescored(settings: ThreeAxisSettings) -> None:
    """量法與分數各升一版（#2161）。舊版量的左右差沒平滑，頻段設定卻一字不差：只比設定會放過，要認版本。"""
    seats = ref.rough_seats(ref.axis_hz(), 16)
    evaluation = evaluate_three_axis(ref.energies(seats, ref.rough_seats(ref.axis_hz(), 116)), settings.measure)
    score = score_three_axis(evaluation, settings)
    assert evaluation.evaluator_version == "aosr.scoring.low_frequency_three_axis.v2"
    assert score.score_version == "aosr.scoring.low_frequency_three_axis_score.v2"
    old = ThreeAxisEvaluation.model_validate({**evaluation.model_dump(), "evaluator_version": "aosr.scoring.low_frequency_three_axis.v1"})
    assert old.measure == settings.measure
    with pytest.raises(ValueError, match="舊版"):
        score_three_axis(old, settings)
    for document, model in ((evaluation, ThreeAxisEvaluation), (score, ThreeAxisScore)):
        name = "evaluator_version" if model is ThreeAxisEvaluation else "score_version"
        with pytest.raises(ValueError, match=name):
            model.model_validate({**document.model_dump(), name: "aosr.scoring.low_frequency_three_axis.v3"})


def test_results_survive_a_json_round_trip(settings: ThreeAxisSettings) -> None:
    seats = _with_phase(ref.rough_seats(ref.axis_hz(), 17), 0.002)
    data = _pressures(seats, seats)
    assert ThreeAxisPressureInput.model_validate_json(data.model_dump_json()) == data
    for evaluation in (evaluate_three_axis(data.speaker_energies(), settings.measure), evaluate_coherent_sum(data, settings.measure)):
        assert ThreeAxisEvaluation.model_validate_json(evaluation.model_dump_json()) == evaluation
        score = score_three_axis(evaluation, settings)
        assert ThreeAxisScore.model_validate_json(score.model_dump_json()) == score


# ---- 存檔被動過手腳：單獨一份量測、單獨一份分數都拒收（PR #1990 第 1 輪審查） ----

Json = dict[str, Any]


def _documents(settings: ThreeAxisSettings, basis: str) -> tuple[Json, Json]:
    """一份真的算出來的量測與分數（JSON 型）；座位差六點各不相同、缺低頻也不是零。"""
    left, right = ref.rough_seats(ref.axis_hz(), 21), ref.rough_seats(ref.axis_hz(), 22)
    for seats in (left, right):
        for level in seats.values():
            level[ref.axis_hz() <= 60.0] -= 6.0
    data = _pressures(_with_phase(left, 0.0), _with_phase(right, 0.001))
    evaluation = (evaluate_three_axis(data.speaker_energies(), settings.measure) if basis == "speaker_pair"
                  else evaluate_coherent_sum(data, settings.measure))
    return evaluation.model_dump(mode="json"), score_three_axis(evaluation, settings).model_dump(mode="json")


def _curve(document: Json, at: int = 0) -> Json:
    curve = document["payload"]["curves"][at]
    assert isinstance(curve, dict)
    return curve


def _rename(curve: Json, name: str) -> None:
    """整條改名：座位裡記的喇叭一起換，單看這一條沒有矛盾。"""
    for item in (curve, *curve["seats"]):
        item["speaker_id"] = name


def _rename_worst(document: Json, name: str) -> None:
    for key, point in document["payload"].items():
        if key.startswith("worst_"):
            point["speaker_id"] = name


def _remean(curve: Json) -> None:
    """平均照剩下的座位重算：只剩座位本身不對，不讓平均那一條先擋。"""
    values = [seat["difference_rms_db"] for seat in curve["seats"]]
    curve["seat_rms_db"] = math.fsum(values) / len(values)


def _one_curve(document: Json) -> None:
    """拿掉第二條，最差點與最差座位都改指剩下那一條：只剩條數不對。"""
    document["payload"]["curves"].pop()
    _rename_worst(document, _curve(document)["speaker_id"])
    document["payload"]["worst_seat"] = _curve(document)["seats"][0]


def _extra_curve(document: Json) -> None:
    document["payload"]["curves"].append(copy.deepcopy(_curve(document)))
    _rename(_curve(document, -1), "center")


def _same_name(document: Json) -> None:
    _rename(_curve(document, 1), _curve(document)["speaker_id"])
    _rename_worst(document, _curve(document)["speaker_id"])


def _summed_named_left(document: Json) -> None:
    _rename(_curve(document), "left")
    _rename_worst(document, "left")


def _five_seats(document: Json) -> None:
    _curve(document)["seats"].pop()
    _remean(_curve(document))


def _seven_seats(document: Json) -> None:
    _curve(document)["seats"].append({**_curve(document)["seats"][0], "receiver_id": "seventh"})
    _remean(_curve(document))


def _seat_edit(key: str, value: str) -> Callable[[Json], None]:
    def change(document: Json) -> None:
        assert _curve(document)["seats"][5][key] != value
        _curve(document)["seats"][5][key] = value
    return change


def _other_seat_group(document: Json) -> None:
    """第二條自己六點齊全，只是有一點不是同一個座位：兩條聯集起來會變七點。"""
    _curve(document, 1)["seats"][0]["receiver_id"] = "other"


def _mean_edit(change: Callable[[float], float]) -> Callable[[Json], None]:
    def damage(document: Json) -> None:
        _curve(document)["seat_rms_db"] = change(_curve(document)["seat_rms_db"])
    return damage


def _one_seat_louder(document: Json) -> None:
    _curve(document)["seats"][2]["difference_rms_db"] += 1.0


def _worst_of_nobody(document: Json) -> None:
    document["payload"]["worst_raw_peak_low"]["speaker_id"] = "center"


def _worst_seat_not_listed(document: Json) -> None:
    document["payload"]["worst_seat"]["difference_rms_db"] += 1.0


@pytest.mark.parametrize(("basis", "damage", "reason"), [
    ("speaker_pair", _one_curve, "剛好 2 條"), ("speaker_pair", _extra_curve, "剛好 2 條"),
    ("speaker_pair", _same_name, "兩支不同的喇叭"),
    ("coherent_sum", _extra_curve, "剛好 1 條"), ("coherent_sum", _summed_named_left, "疊加那一條"),
    ("speaker_pair", _five_seats, "周圍方向"), ("coherent_sum", _five_seats, "周圍方向"),
    ("speaker_pair", _seven_seats, "周圍方向"),
    ("speaker_pair", _seat_edit("direction_relative_to_primary", "front"), "周圍方向"),
    ("speaker_pair", _seat_edit("direction_relative_to_primary", "sideways"), "周圍方向"),
    ("speaker_pair", _seat_edit("receiver_id", "front"), "座位代號"),
    ("speaker_pair", _seat_edit("speaker_id", "right"), "不是這條曲線的喇叭"),
    ("speaker_pair", _other_seat_group, "同一組周圍點"),
    ("speaker_pair", _mean_edit(lambda value: value + 100.0), "六點的平均"),
    ("coherent_sum", _mean_edit(lambda value: value + 100.0), "六點的平均"),
    ("speaker_pair", _mean_edit(lambda value: math.nextafter(value, math.inf)), "六點的平均"),
    ("speaker_pair", _one_seat_louder, "六點的平均"),
    ("speaker_pair", _worst_of_nobody, "最差"), ("coherent_sum", _worst_seat_not_listed, "最差"),
])
def test_tampered_evaluation_is_refused(
        settings: ThreeAxisSettings, basis: str, damage: Callable[[Json], None], reason: str) -> None:
    document, _ = _documents(settings, basis)
    ThreeAxisEvaluation.model_validate_json(json.dumps(document))
    damage(document)
    with pytest.raises(ValueError, match=reason):
        ThreeAxisEvaluation.model_validate_json(json.dumps(document))


def _component_edit(key: str, change: Callable[[float], float]) -> Callable[[Json], None]:
    def damage(score: Json) -> None:
        score["components"][0][key] = change(score["components"][0][key])
    return damage


def _total_edit(change: Callable[[float], float], *names: str) -> Callable[[Json], None]:
    def damage(score: Json) -> None:
        for name in names:
            score[name] = change(score[name])
    return damage


def _zero_weight(score: Json) -> None:
    """權重歸零、後面的份量與合計全部跟著重算：只剩「權重必須大於零」擋得住。"""
    score["components"][0].update(weight=0.0, weighted_cost=0.0)
    score["axis_low"] = math.fsum(item["weighted_cost"] for item in score["components"] if item["axis"] == "axis_low")
    score["sum3"] = math.fsum((score["axis_low"], score["axis_mid"], score["axis_seat"]))


def _without_axis_weights(score: Json) -> None:
    score.pop("axis_weights", None)


def _two_axis_weights(score: Json) -> None:
    score["axis_weights"] = [["axis_low", 1.0], ["axis_mid", 1.0]]


@pytest.mark.parametrize("basis", ["speaker_pair", "coherent_sum"])
@pytest.mark.parametrize(("damage", "reason"), [
    (_total_edit(lambda value: value + 1.0, "sum3"), "三項和"),
    (_total_edit(lambda value: math.nextafter(value, math.inf), "sum3"), "三項和"),
    (_total_edit(lambda value: value + 1.0, "axis_low"), "軸分"),
    (_total_edit(lambda value: value + 1.0, "axis_seat", "sum3"), "軸分"),
    (_total_edit(lambda value: value + 1.0, "axis_low", "sum3"), "軸分"),
    (_component_edit("weight", lambda value: value + 3.0), "份量"),
    (_component_edit("value_db", lambda value: value + 3.0), "份量"),
    (_component_edit("worse_reference_db", lambda value: value * 2.0), "份量"),
    (_component_edit("weighted_cost", lambda value: value + 1.0), "份量"),
    (_zero_weight, "greater than 0"),
    (_without_axis_weights, "axis_weights"), (_two_axis_weights, "三軸各一次"),
])
def test_tampered_bare_score_is_refused(
        settings: ThreeAxisSettings, basis: str, damage: Callable[[Json], None], reason: str) -> None:
    """只有一份分數、手上沒有量測也沒有設定：細項到軸分、軸分到三項和都要自己加得起來。"""
    _, score = _documents(settings, basis)
    ThreeAxisScore.model_validate_json(json.dumps(score))
    damage(score)
    with pytest.raises(ValueError, match=reason):
        ThreeAxisScore.model_validate_json(json.dumps(score))


def test_modules_hold_no_decided_number() -> None:
    """頻段、平滑寬度、截尾與 2.5 倍只准住登記簿：四支模組裡找不到這些數字。"""
    decided = {30.0, 60.0, 100.0, 250.0, 300.0, ref.TRIM, ref.WIDE_DIP_WEIGHT, 6.0, ref.WIDTH_OCTAVE}
    for module in (low_frequency_three_axis, low_frequency_three_axis_jax, low_frequency_three_axis_contract, low_frequency_three_axis_settings):
        assert module.__file__ is not None
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        found = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and type(node.value) in (int, float)]
        assert not decided & set(found), module.__name__


def test_changing_this_ruler_changes_the_stage_three_objective_fingerprint() -> None:
    """#2142 起第三階段搜尋也用這把尺：改它任一格，搜尋的身分就變；認舊搜尋的那個指紋照舊不收它。"""
    registry = load_quality_targets(config_path("quality_targets.toml"))
    section = registry.stage_one(PURPOSE)

    def fingerprint(changed: QualityPurpose) -> str:
        return gradient_objective_settings(registry.model_copy(update={"stage_one_sections": (changed,)}), PURPOSE).fingerprint

    stripped = section.model_copy(update={part: tuple(entry for entry in getattr(section, part) if entry.key not in SETTING_KEYS)
                                          for part in ("setting", "target", "weight")})
    assert len(section.entries) - len(stripped.entries) == len(SETTING_KEYS)
    now = gradient_objective_settings(registry, PURPOSE).fingerprint
    assert len({now, fingerprint(stripped), *(fingerprint(_changed(key)) for key in SETTING_KEYS)}) == 2 + len(SETTING_KEYS)
    without = registry.model_copy(update={"stage_one_sections": (stripped,)})
    assert old_ruler_objective_fingerprint(without, PURPOSE) == old_ruler_objective_fingerprint(registry, PURPOSE) != now
    # 控制組：別的第一階段條目照舊會換它。
    assert fingerprint(section.model_copy(update={"setting": section.setting[1:]})) != now


# ---- 第三階段搜尋用的 JAX 版（#2142）：跟正式那把尺逐項一致、求得了梯度 ----

JAX_CASES = ("rough", "reordered", "one_sided_dip", "far_apart", "symmetric", "missing_bass", "flat", "shifted_one_point", "one_sided_needle")


class JaxCase(TypedDict):
    """探針一題的輸出：正式版與四種 JAX 求法各三欄（十六進位浮點）、單精度的型別、兩種梯度。"""

    formal: dict[str, list[str]]
    eager: dict[str, list[str]]
    jit: dict[str, list[str]]
    pressure: dict[str, list[str]]
    single: dict[str, list[str]]
    single_dtype: str
    automatic: list[float]
    central: list[float]
    gradient_finite: bool
    common_gain: float


class JaxMeasured(TypedDict):
    cases: dict[str, JaxCase]
    kinks: dict[str, list[dict[str, float | str | bool]]]
    unusable: dict[str, dict[str, bool]]
    near_equal_sides: dict[str, dict[str, float]]
    bass_floor_sides: list[dict[str, float | str | bool]]


@pytest.fixture(scope="module")
def jax_measured(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> JaxMeasured:
    def produce() -> str:
        directory = tmp_path_factory.mktemp("three-axis-jax")
        env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id)))
        configure_jax(platforms="cpu", enable_x64=True, env=env)
        env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
        run = subprocess.run([sys.executable, "-m", "tests.engine._low_frequency_three_axis_jax_probe", str(directory / "out.json")],
                             cwd=directory, env=env, capture_output=True, text=True, timeout=300)
        assert run.returncode == 0, run.stdout + run.stderr
        return (directory / "out.json").read_text(encoding="utf-8")
    return cast(JaxMeasured, json.loads(shared_json(tmp_path_factory, worker_id, "three-axis-jax", produce)))


def _values(row: dict[str, list[str]], name: str) -> np.ndarray:
    return np.asarray([float.fromhex(value) for value in row[name]])


@pytest.mark.parametrize("name", JAX_CASES)
def test_jax_ruler_matches_the_formal_ruler_item_by_item(
        jax_measured: JaxMeasured, name: str, record_property: Callable[[str, object], None]) -> None:
    """抓：少扣直線、截尾份量或平手次序不同、左右差漏算、缺低頻先截零再平均、座位取錯列。

    雙精度照登記的方法比：真值非零用相對差、恰零要恰零，不加下限（#2142 審查）。單精度登記的是「只量不登記」，沒有門檻，
    這裡只守型別與有限，實際差記在 junit 屬性；閘門只看顯卡那份考卷的搜尋總分絕對差。
    這幾題都不含左右幾乎相同的輸入，那一種見 test_nearly_equal_sides_are_rounding_and_outside_the_registered_ruler。"""
    record = jax_measured["cases"][name]
    ruler = contract_value("stage_one_objective_jax_vs_python")
    for part in ("components_db", "axes", "sum3"):
        want = _values(record["formal"], part)
        for mode, row in (("eager", record["eager"]), ("jit", record["jit"]), ("pressure", record["pressure"])):
            got = _values(row, part)
            assert got.shape == want.shape
            assert _within_contract(got, want, ruler), (mode, part, got, want)
        single = _values(record["single"], part)
        assert single.shape == want.shape and np.all(np.isfinite(single))
        record_property(f"single_{name}_{part}_largest_difference", float(np.max(np.abs(single - want))))
    assert record["single_dtype"] == "float32"


def test_registered_ruler_catches_a_wrong_small_component() -> None:
    """審查 A 的植錯：左右差 0.125 dB 錯了 2^-37，以前拿 1 dB 當分母的寫法放得過；照登記的相對差必須紅。"""
    want, ruler = np.asarray([0.125]), contract_value("stage_one_objective_jax_vs_python")
    assert _within_contract(want, want, ruler) and not _within_contract(want + 2.0**-37, want, ruler)
    assert not _within_contract(np.asarray([5.4e-31]), np.asarray([0.0]), ruler)  # 真值恰零只收恰零


def test_nearly_equal_sides_are_rounding_and_outside_the_registered_ruler(
        jax_measured: JaxMeasured, record_property: Callable[[str, object], None]) -> None:
    """照實記下的限制，不是合格證明：左右幾乎相同時，相對誤差會超過登記的尺，登記的比較範圍也沒有這種輸入。

    左右差是兩個約 70 dB 的數相減，兩邊各剩約 1e-14 dB 的捨入。審查 A 實測左 70、右 69.9999 dB：正式 0.00010000000000331966、
    JAX 0.0001000000000175305，絕對差 1.42e-14 dB，登記的尺只准 1.46e-15，超過約 9.8 倍。差到地板（70 dB 時約 1e-12 dB）以下，
    正式還讀得到、JAX 歸零。這一輪的決定是不改算式、不加例外；差的大小只記錄。"""
    rows = jax_measured["near_equal_sides"]
    for name, row in rows.items():
        assert math.isfinite(row["jax"]) and row["formal"] > 0.0
        record_property(f"near_equal_sides_{name}_difference", abs(row["jax"] - row["formal"]))
    assert rows["1e-4"]["jax"] > 0.0 and rows["5e-13"]["jax"] == 0.0


def test_bass_deficit_drops_only_what_is_below_the_rounding_floor(jax_measured: JaxMeasured) -> None:
    """抓：缺低頻沒套捨入地板（全平曲線編譯後剩 5.4e-31），或地板太高、把略高於地板的真實缺低頻也歸零、梯度斷掉。

    地板沿用第一階段既有的倍率（倍率 × 精度 × 該房間最大的 dB），是捨入處理，不是評分門檻；雙精度 71.3 dB 時約 1e-12 dB。"""
    rows = jax_measured["bass_floor_sides"]
    assert {(row["dtype"], row["floors"]) for row in rows} == {(kind, at) for kind in ("float64", "float32") for at in (0.0, 0.25, 4.0)}
    for row in rows:
        value, largest = float(row["value"]), float(row["largest"])
        assert row["finite"] and largest < 1.0
        if float(row["floors"]) < 1.0:
            assert value == 0.0 == largest, row
        else:
            assert value > float(row["floor_db"]) and largest > 0.0, row
    assert all(float(row["floor_db"]) < 1e-11 for row in rows if row["dtype"] == "float64")


def test_jax_cases_really_cover_what_they_are_named_for(jax_measured: JaxMeasured) -> None:
    """抓：題目換了曲線之後不再碰到缺低頻、左右差或單邊凹洞，考卷仍全綠。"""
    found = {name: dict(zip(COMPONENTS, _values(jax_measured["cases"][name]["formal"], "components_db"), strict=True)) for name in JAX_CASES}
    assert found["missing_bass"]["bass_deficit_db"] > 5.0
    assert found["rough"]["bass_deficit_db"] == 0.0 == found["symmetric"]["lr_diff_rms_mid_db"]
    assert found["far_apart"]["lr_diff_rms_mid_db"] > 15.0
    # 左右差要先平滑才對得上這兩題（#2161）：沒平滑的話是 2.68 與 1.88。
    assert found["shifted_one_point"]["lr_diff_rms_mid_db"] == pytest.approx(0.923, abs=5e-4)
    assert found["one_sided_needle"]["lr_diff_rms_mid_db"] == pytest.approx(0.675, abs=5e-4)
    assert found["one_sided_dip"]["wide_dip_rms_mid_db"] > 2.0 * found["rough"]["wide_dip_rms_mid_db"]
    assert all(value == 0.0 for value in found["flat"].values())


@pytest.mark.parametrize("name", [name for name in JAX_CASES if name != "flat"])  # 全平那一題整把尺在折角上，沒有唯一的導數
def test_jax_ruler_gradient_matches_central_difference(jax_measured: JaxMeasured, name: str) -> None:
    """抓：某一項的梯度斷掉或方向錯；七座位同乘一個倍率，分數不變、梯度加總是零。"""
    record = jax_measured["cases"][name]
    automatic, central = np.asarray(record["automatic"]), np.asarray(record["central"])
    assert np.all(np.abs(automatic - central) <= GRADIENT_ABS + GRADIENT_REL * np.abs(central)), (automatic, central)
    assert np.max(np.abs(central)) > 0.1 and record["gradient_finite"]
    assert abs(record["common_gain"]) <= GRADIENT_ABS


def test_jax_ruler_gradient_stays_finite_at_and_beside_its_kinks(jax_measured: JaxMeasured) -> None:
    """抓：排序平手、缺低頻剛好在零、左右或座位完全相同時梯度爆掉；點上與兩側各推一點，大小都不超過同一量級。"""
    kinks = jax_measured["kinks"]
    for name in ("sorted_ties", "sorted_ties_on_one_side", "bass_exactly_even", "all_equal", "same_sides"):
        rows = kinks[name]
        assert {row["dtype"] for row in rows} == {"float64", "float32"}
        assert all(row["finite"] and math.isfinite(float(row["value"])) and float(row["largest"]) < 1.0 for row in rows), (name, rows)
    unusable = jax_measured["unusable"]
    assert unusable["silent_inside"] == unusable["infinite_inside"] == {"nan": True, "finite": True}
    assert unusable["silent_outside"] == {"nan": False, "finite": True}
