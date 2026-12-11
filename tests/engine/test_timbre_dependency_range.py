"""音色計分依賴範圍的行為與三處頻率上限一致性考卷（票 #409）。

曲線直接走正式 1/24 八度細軸，不跑物理；登記簿改動只發生在 pytest 的暫存目錄。
"""
from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from aosr.config.capabilities import Capability, load_capabilities
from aosr.config.frequency_axis import (
    GEOMETRIC_LANE_FREQUENCIES_HZ,
    GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ,
)
from aosr.config.paths import config_path
from aosr.config.physics_constants import load_physics_constants
from aosr.config.quality_targets import SettingEntry, load_quality_targets
from aosr.scoring import timbre
from aosr.scoring.contract import (
    CategoryEvaluation,
    EvaluationState,
    Flag,
    InputProvenance,
    ModelValidationStatus,
    ReasonCode,
    TimbrePayload,
)
from tests.engine._source_model import OMNI_SOURCE_MODEL


_QUALITY_TARGETS = config_path("quality_targets.toml")
_CAPABILITIES = config_path("capabilities.toml")
_PURPOSE = "dedicated_two_channel_listening_room"
_PROVENANCE = InputProvenance(
    report_id="dependency-range-test",
    engine_commit="0123456789abcdef",
    speaker_id="left",
    receiver_id="seat-a",
)
DbCurve = Callable[[np.ndarray], np.ndarray]
# 造房間模態曲線用的鞋盒房（公尺）：品質登記簿起伏那幾條的量測條件寫的參考房 6×4×3。
# 聲源與接收點跟 ``_input_on_axis`` 帶的位置相同。
_ROOM_M = (6.0, 4.0, 3.0)
_SOURCE_M = (1.2, 1.3, 1.1)
_RECEIVER_M = (4.7, 2.8, 1.4)


def _setting(key: str, registry: Path = _QUALITY_TARGETS) -> SettingEntry:
    entry = load_quality_targets(registry).purpose(_PURPOSE).entry(key)
    assert isinstance(entry, SettingEntry)
    return entry


def _range_setting(
    key: str, registry: Path = _QUALITY_TARGETS
) -> tuple[float, float]:
    value = _setting(key, registry).value
    assert isinstance(value, tuple)
    return float(value[0]), float(value[1])


def _expected_dependency_range(
    range_key: str, width_key: str, registry: Path = _QUALITY_TARGETS
) -> tuple[float, float]:
    """從考卷側獨立算半窗期望值，抓把整窗當半窗的變形（捨入護欄小到比對界線量不出來，這裡守不到）。"""
    bounds = _range_setting(range_key, registry)
    width = _setting(width_key, registry).value
    assert isinstance(width, int | float)
    if float(width) <= 0.0:
        # 不平滑沒有視窗，也就沒有護欄：依賴範圍就是計分範圍本身。
        return bounds
    half_width = 0.5 * float(width) + timbre._WINDOW_ROUNDING_OCT
    factor = 2.0**half_width
    return bounds[0] / factor, bounds[1] * factor


def _input_on_axis(
    frequencies_hz: tuple[float, ...], db_at_frequency: DbCurve
) -> timbre.TimbreInput:
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    db_values = db_at_frequency(frequencies)
    return timbre.TimbreInput(
        candidate_id="candidate-a",
        scene_fingerprint="a" * 64,
        source_model=OMNI_SOURCE_MODEL,
        speaker_id="left",
        receiver_id="seat-a",
        source_position_m=(1.2, 1.3, 1.1),
        receiver_position_m=(4.7, 2.8, 1.4),
        frequencies_hz=frequencies_hz,
        total_energy=tuple(float(10.0 ** (value / 10.0)) for value in db_values),
        source_reference="共同聲源功率基準",
        report_flags=(),
        model_validation_status=ModelValidationStatus.VALIDATED,
        model_validation_frequency_range_hz=(frequencies_hz[0], frequencies_hz[-1]),
        provenance=_PROVENANCE,
    )


def _official_input(db_at_frequency: DbCurve) -> timbre.TimbreInput:
    return _input_on_axis(GEOMETRIC_LANE_FREQUENCIES_HZ, db_at_frequency)


def _evaluate(
    input_data: timbre.TimbreInput, registry: Path = _QUALITY_TARGETS
) -> CategoryEvaluation:
    return timbre.evaluate_timbre(
        input_data,
        purpose=_PURPOSE,
        quality_targets_path=registry,
    )


def _keep_frequencies(
    input_data: timbre.TimbreInput, predicate: Callable[[float], bool]
) -> timbre.TimbreInput:
    indices = tuple(
        index
        for index, frequency in enumerate(input_data.frequencies_hz)
        if predicate(frequency)
    )
    return input_data.model_copy(
        update={
            "frequencies_hz": tuple(input_data.frequencies_hz[index] for index in indices),
            "total_energy": tuple(input_data.total_energy[index] for index in indices),
        }
    )


def _payload(input_data: timbre.TimbreInput, registry: Path = _QUALITY_TARGETS) -> TimbrePayload:
    evaluation = _evaluate(input_data, registry)
    assert evaluation.state is EvaluationState.MEASURED
    assert isinstance(evaluation.payload, TimbrePayload)
    return evaluation.payload


def _outside_tilt_dependency_sample_pair() -> tuple[timbre.TimbreInput, timbre.TimbreInput, int, float]:
    """兩份合成輸入只有傾斜依賴上界外的單點座標不同。"""
    original = _official_input(
        lambda frequencies: -np.log2(frequencies / 1000.0)
        + 3.0 * np.exp(-np.log2(frequencies / 4000.0) ** 2)
    )
    _, upper_hz = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz", "timbre_balance.smoothing_width_octave_tilt"
    )
    index = int(np.searchsorted(original.frequencies_hz, upper_hz, side="right"))
    original_hz = original.frequencies_hz[index]
    moved_hz = 4575.09
    assert round(original_hz, 2) == 4561.40
    assert upper_hz < original_hz < moved_hz < original.frequencies_hz[index + 1]
    moved = original.model_copy(update={
        "frequencies_hz": (
            *original.frequencies_hz[:index], moved_hz, *original.frequencies_hz[index + 1:],
        ),
    })
    return original, moved, index, upper_hz


def test_moving_a_sample_outside_the_tilt_dependency_does_not_change_tilt() -> None:
    """#1784：窗內最後一點的權重若讀了範圍外鄰點，單搬那個鄰點就會改變傾斜。"""
    original, moved, index, upper_hz = _outside_tilt_dependency_sample_pair()
    before = _evaluate(original)
    after = _evaluate(moved)
    assert before.state is after.state is EvaluationState.MEASURED
    assert isinstance(before.payload, TimbrePayload)
    assert isinstance(after.payload, TimbrePayload)
    before_tilt = before.payload.tilt_db_per_octave
    after_tilt = after.payload.tilt_db_per_octave
    logging.getLogger(__name__).info(
        "傾斜依賴上界=%r Hz，單點位置索引=%d，該點能量=%r\n"
        "移動前 %r Hz，%s，傾斜=%r dB/oct\n"
        "移動後 %r Hz，%s，傾斜=%r dB/oct",
        upper_hz, index, original.total_energy[index],
        original.frequencies_hz[index], before.state.value, before_tilt,
        moved.frequencies_hz[index], after.state.value, after_tilt,
    )
    assert before_tilt == after_tilt


def _outside_lower_tilt_dependency_sample_pair() -> tuple[timbre.TimbreInput, timbre.TimbreInput, int, float]:
    """下界外最近樣點只移四分之一鄰距，保留原本跨界缺段檢查會接受的輸入。"""
    axis = np.asarray(GEOMETRIC_LANE_FREQUENCIES_HZ)
    lower_hz, _ = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz", "timbre_balance.smoothing_width_octave_tilt"
    )
    fit_lower_hz, _ = _range_setting("timbre_balance.tilt_fit_range_hz")
    index = int(np.searchsorted(axis, lower_hz, side="left")) - 1
    inside = index + 1
    assert lower_hz <= axis[inside] < fit_lower_hz
    db = np.zeros_like(axis)
    db[inside] = 15.0
    original = _input_on_axis(tuple(float(value) for value in axis), lambda _: db)
    moved_hz = float(axis[index] + (axis[index - 1] - axis[index]) / 4)
    assert axis[index - 1] < moved_hz < axis[index] < lower_hz
    moved_axis = (*original.frequencies_hz[:index], moved_hz, *original.frequencies_hz[index + 1:])
    moved = original.model_copy(update={"frequencies_hz": moved_axis})
    assert moved.total_energy == original.total_energy
    return original, moved, index, lower_hz


def test_moving_a_valid_sample_outside_lower_tilt_dependency_does_not_change_tilt() -> None:
    """#1784：下界外鄰距若漏裁，兩份仍可估的曲線會得到不同傾斜。"""
    original, moved, index, lower_hz = _outside_lower_tilt_dependency_sample_pair()
    before, after = _evaluate(original), _evaluate(moved)
    assert before.state is after.state is EvaluationState.MEASURED
    assert isinstance(before.payload, TimbrePayload)
    assert isinstance(after.payload, TimbrePayload)
    before_tilt = before.payload.tilt_db_per_octave
    after_tilt = after.payload.tilt_db_per_octave
    flat_tilt = _payload(_official_input(np.zeros_like)).tilt_db_per_octave
    logging.getLogger(__name__).info(
        "傾斜依賴下界=%r Hz，移點 %r→%r Hz，兩份狀態=%s/%s，傾斜=%r/%r dB/oct，平坦基準=%r",
        lower_hz, original.frequencies_hz[index], moved.frequencies_hz[index],
        before.state.value, after.state.value, before_tilt, after_tilt, flat_tilt,
    )
    assert before_tilt < flat_tilt  # 合法低側半窗內的 +15 dB 必須仍影響傾斜。
    assert before_tilt == after_tilt


def test_moving_a_valid_sample_outside_all_timbre_ranges_preserves_quantities() -> None:
    """#1784：三段依賴與診斷覆蓋以外的座標不該改變任何已量的音色量。"""
    axis = np.asarray(GEOMETRIC_LANE_FREQUENCIES_HZ)
    ripple = _range_setting("timbre_balance.ripple_range_hz")
    feature = _range_setting("timbre_balance.feature_range_hz")
    coverage = _range_setting("timbre_balance.coverage_range_hz")
    tilt_dependency = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz", "timbre_balance.smoothing_width_octave_tilt"
    )
    union_upper_hz = max(coverage[1], *(
        _expected_dependency_range(key, "timbre_balance.smoothing_width_octave_ripple")[1]
        for key in ("timbre_balance.ripple_range_hz", "timbre_balance.feature_range_hz")
    ), tilt_dependency[1])
    index = int(np.searchsorted(axis, union_upper_hz, side="right"))
    moved_hz = float(axis[index] + (axis[index + 1] - axis[index]) / 4)
    assert union_upper_hz < axis[index] < moved_hz < axis[index + 1]
    choices = np.flatnonzero((axis > max(ripple[0], feature[0])) & (axis < min(ripple[1], feature[1])))
    db = np.zeros_like(axis)
    db[choices[len(choices) // 3]] = 15.0
    db[choices[2 * len(choices) // 3]] = -15.0
    original = _input_on_axis(tuple(float(value) for value in axis), lambda _: db)
    moved = original.model_copy(update={
        "frequencies_hz": (*original.frequencies_hz[:index], moved_hz, *original.frequencies_hz[index + 1:]),
    })
    assert moved.total_energy == original.total_energy
    before, after = _evaluate(original), _evaluate(moved)
    assert before.state is after.state is EvaluationState.MEASURED
    assert isinstance(before.payload, TimbrePayload)
    assert isinstance(after.payload, TimbrePayload)
    logging.getLogger(__name__).info(
        "音色聯集上界=%r Hz，移點 %r→%r Hz，兩份狀態=%s/%s",
        union_upper_hz, original.frequencies_hz[index], moved_hz, before.state.value, after.state.value,
    )
    assert before.payload.residual_rms_db > 0.0
    assert before.payload.strongest_peak_index is not None
    assert before.payload.deepest_dip_index is not None
    assert before.payload.tilt_db_per_octave == after.payload.tilt_db_per_octave
    assert before.payload.residual_rms_db == after.payload.residual_rms_db
    assert before.payload.features == after.payload.features
    assert before.payload.strongest_peak_index == after.payload.strongest_peak_index
    assert before.payload.deepest_dip_index == after.payload.deepest_dip_index
    assert before.payload.target_deviation_rms_db == after.payload.target_deviation_rms_db
    assert before.payload.deviation_curve == after.payload.deviation_curve


def _registry_with_ripple_upper(tmp_path: Path, upper_hz: float) -> Path:
    """造一份起伏上緣較低的合法設定，單獨壓測傾斜平滑半窗。"""
    lower_hz, current_upper_hz = _range_setting("timbre_balance.ripple_range_hz")
    original = _QUALITY_TARGETS.read_text(encoding="utf-8")
    old = (
        'key = "timbre_balance.ripple_range_hz"\n'
        f"value = [{lower_hz:.1f}, {current_upper_hz:.1f}]"
    )
    new = (
        'key = "timbre_balance.ripple_range_hz"\n'
        f"value = [{lower_hz:.1f}, {upper_hz:.1f}]"
    )
    assert old in original
    changed_registry = tmp_path / "quality_targets.toml"
    changed_registry.write_text(original.replace(old, new, 1), encoding="utf-8")
    return changed_registry


def test_missing_upper_smoothing_half_window_rejects_the_measured_counterexample(
    tmp_path: Path,
) -> None:
    """若缺段只看名義計分範圍，刪掉傾斜上緣外資料會把真實傾斜洗淡後照樣進榜。"""
    _tilt_lower_hz, tilt_upper_hz = _range_setting(
        "timbre_balance.tilt_fit_range_hz"
    )
    registry = _registry_with_ripple_upper(tmp_path, tilt_upper_hz)
    _dependency_lower_hz, dependency_upper_hz = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz",
        "timbre_balance.smoothing_width_octave_tilt",
        registry,
    )
    full = _official_input(
        lambda frequencies: np.where(
            (frequencies >= tilt_upper_hz)
            & (frequencies <= dependency_upper_hz),
            15.0,
            0.0,
        )
    )

    complete = _evaluate(full, registry)
    truncated = _evaluate(
        _keep_frequencies(full, lambda frequency: frequency <= tilt_upper_hz),
        registry,
    )

    assert complete.state is EvaluationState.MEASURED
    assert isinstance(complete.payload, TimbrePayload)
    assert complete.payload.tilt_db_per_octave > 0.0
    assert truncated.state is EvaluationState.UNAVAILABLE
    assert truncated.reason_codes == (ReasonCode.TIMBRE_SCORING_RANGE_GAP,)


def test_data_ending_just_inside_the_upper_dependency_edge_is_unavailable(
    tmp_path: Path,
) -> None:
    """最後一點落在傾斜計分上界與依賴上界之間：離上界的距離小於缺段門檻，

    只靠「邊界當虛擬點」判不出來，要靠「資料必須完整包住依賴範圍」那半條才擋得住。
    """
    _tilt_lower_hz, tilt_upper_hz = _range_setting(
        "timbre_balance.tilt_fit_range_hz"
    )
    registry = _registry_with_ripple_upper(tmp_path, tilt_upper_hz)
    _dependency_lower_hz, dependency_upper_hz = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz",
        "timbre_balance.smoothing_width_octave_tilt",
        registry,
    )
    inside_upper_hz = (tilt_upper_hz + dependency_upper_hz) / 2.0
    full = _official_input(lambda frequencies: np.zeros_like(frequencies))
    kept = _keep_frequencies(full, lambda frequency: frequency <= inside_upper_hz)
    assert kept.frequencies_hz[-1] > tilt_upper_hz

    evaluation = _evaluate(kept, registry)

    assert evaluation.state is EvaluationState.UNAVAILABLE
    assert evaluation.reason_codes == (ReasonCode.TIMBRE_SCORING_RANGE_GAP,)


def test_missing_lower_smoothing_half_window_is_unavailable_without_losing_scored_points() -> None:
    """若下側依賴半窗沒守，刪掉傾斜名義下界以下全部資料仍會錯當成完整輸入。

    用傾斜那一段而不是起伏：起伏不平滑（寬度 0）沒有半窗，拿它當例子只會靠捨入護欄那根頭髮
    誤紅（票 #432 之後這題原本就是靠那根頭髮過的）。
    """
    tilt_lower_hz, _ = _range_setting("timbre_balance.tilt_fit_range_hz")
    tilt_width = _setting("timbre_balance.smoothing_width_octave_tilt").value
    assert isinstance(tilt_width, float) and tilt_width > 0.0
    full = _official_input(np.zeros_like)
    truncated = _keep_frequencies(full, lambda frequency: frequency >= tilt_lower_hz)

    evaluation = _evaluate(truncated)

    full_scored = tuple(frequency for frequency in full.frequencies_hz if frequency >= tilt_lower_hz)
    assert truncated.frequencies_hz == full_scored
    assert evaluation.state is EvaluationState.UNAVAILABLE
    assert evaluation.reason_codes == (ReasonCode.TIMBRE_SCORING_RANGE_GAP,)


def test_complete_official_axis_flat_curve_meets_the_registered_coverage() -> None:
    """正式細軸已包住診斷與計分依賴範圍，不得再掛覆蓋不足。"""
    evaluation = _evaluate(_official_input(np.zeros_like))

    assert evaluation.state is EvaluationState.MEASURED
    assert evaluation.reason_codes == ()
    assert Flag.DATA_COVERAGE_SHORT not in evaluation.flags
    assert Flag.UNVALIDATED not in evaluation.flags


def test_wider_registered_ripple_smoothing_widens_payload_and_rejects_old_data(
    tmp_path: Path,
) -> None:
    """若依賴範圍不是每次從登記簿現算，改寬起伏平滑後輸出與可估性都不會跟著動。"""
    original_payload = _payload(_official_input(np.zeros_like))
    dependency_ranges = (
        original_payload.tilt_dependency_range_hz,
        original_payload.ripple_dependency_range_hz,
        original_payload.feature_dependency_range_hz,
    )
    lower_hz = min(bounds[0] for bounds in dependency_ranges)
    upper_hz = max(bounds[1] for bounds in dependency_ranges)
    just_enough_axis = tuple(float(value) for value in np.geomspace(lower_hz, upper_hz, 241))
    just_enough = _input_on_axis(just_enough_axis, np.zeros_like)
    before = _payload(just_enough)

    original = _QUALITY_TARGETS.read_text(encoding="utf-8")
    old = (
        'key = "timbre_balance.smoothing_width_octave_ripple"\n'
        "value = 0.0\n"
        'unit = "oct"'
    )
    new = (
        'key = "timbre_balance.smoothing_width_octave_ripple"\n'
        "value = 1.0\n"
        'unit = "oct"'
    )
    assert old in original
    changed_registry = tmp_path / "quality_targets.toml"
    changed_registry.write_text(original.replace(old, new, 1), encoding="utf-8")

    widened = _evaluate(just_enough, changed_registry)

    assert before.ripple_dependency_range_hz == original_payload.ripple_dependency_range_hz
    assert widened.state is EvaluationState.UNAVAILABLE
    assert widened.reason_codes == (ReasonCode.TIMBRE_SCORING_RANGE_GAP,)
    expected_changed = _expected_dependency_range(
        "timbre_balance.ripple_range_hz",
        "timbre_balance.smoothing_width_octave_ripple",
        changed_registry,
    )
    feature_changed = _expected_dependency_range(
        "timbre_balance.feature_range_hz", "timbre_balance.smoothing_width_octave_ripple", changed_registry
    )
    tilt_changed = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz", "timbre_balance.smoothing_width_octave_tilt", changed_registry
    )
    expected_changed = (min(expected_changed[0], tilt_changed[0]), max(expected_changed[1], tilt_changed[1]))
    wider_axis = tuple(float(value) for value in np.geomspace(feature_changed[0], feature_changed[1], 481))
    changed_full = _payload(_input_on_axis(wider_axis, np.zeros_like), changed_registry)
    assert changed_full.feature_dependency_range_hz[0] < before.feature_dependency_range_hz[0]
    assert changed_full.ripple_dependency_range_hz[1] > before.ripple_dependency_range_hz[1]
    assert changed_full.ripple_dependency_range_hz == pytest.approx(expected_changed)


def test_validated_nominal_scoring_range_does_not_cover_dependency_ranges() -> None:
    """若能力判斷只看部分名義計分範圍，少了其餘依賴資料的報表會冒充已驗過。"""
    ripple_lower_hz, _ripple_upper_hz = _range_setting(
        "timbre_balance.ripple_range_hz"
    )
    _tilt_lower_hz, tilt_upper_hz = _range_setting(
        "timbre_balance.tilt_fit_range_hz"
    )
    input_data = _official_input(np.zeros_like).model_copy(
        update={
            "model_validation_frequency_range_hz": (
                ripple_lower_hz,
                tilt_upper_hz,
            )
        }
    )

    evaluation = _evaluate(input_data)

    assert evaluation.state is EvaluationState.MEASURED
    assert Flag.UNVALIDATED in evaluation.flags


def test_registered_dependency_ranges_fit_inside_the_official_frequency_axis() -> None:
    """品質登記簿若只拉高計分範圍、沒先拉正式細軸，完整報表會在合併前變紅。"""
    payload = _payload(_official_input(np.zeros_like))
    tilt = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz", "timbre_balance.smoothing_width_octave_tilt",
    )
    ripple = _expected_dependency_range(
        "timbre_balance.ripple_range_hz", "timbre_balance.smoothing_width_octave_ripple",
    )
    feature = _expected_dependency_range(
        "timbre_balance.feature_range_hz", "timbre_balance.smoothing_width_octave_ripple",
    )
    # 起伏還要讀擬線，酬載記外包；峰谷依賴自己外擴，三段都必須落在正式細軸裡。
    expected = (tilt, (min(tilt[0], ripple[0]), max(tilt[1], ripple[1])), feature)
    actual = (payload.tilt_dependency_range_hz, payload.ripple_dependency_range_hz,
              payload.feature_dependency_range_hz)
    for actual_bounds, expected_bounds in zip(actual, expected, strict=True):
        assert actual_bounds == pytest.approx(expected_bounds)
        lower_hz, upper_hz = actual_bounds
        assert GEOMETRIC_LANE_FREQUENCIES_HZ[0] <= lower_hz
        assert upper_hz <= GEOMETRIC_LANE_FREQUENCIES_HZ[-1]


def test_capability_rows_declaring_the_fine_axis_track_its_rounded_endpoints() -> None:
    """細軸條目的程式判準：宣告的上界越過最高那個報表八度帶中心的能力列。

    逐帶的入口最多宣告到最高的帶中心；宣告得比它高，就是在宣告整條細軸。這類能力列的下界
    要等於正式細軸第一點（寫 20.5 就紅）；表上上界是整數取整，所以不可超過軸末點，
    也不可比軸末點低一個完整 Hz。條目名稱與數量都不寫死。
    """
    table = load_capabilities(_CAPABILITIES)
    fine_axis_rows: tuple[Capability, ...] = tuple(
        capability
        for entry in table.entry
        for capability in entry.capability
        if capability.frequency_hz[1] > max(GEOMETRIC_REPORT_OCTAVE_CENTERS_HZ)
    )

    assert fine_axis_rows
    for capability in fine_axis_rows:
        lower_hz, upper_hz = capability.frequency_hz
        assert lower_hz == GEOMETRIC_LANE_FREQUENCIES_HZ[0]
        assert upper_hz <= GEOMETRIC_LANE_FREQUENCIES_HZ[-1]
        assert GEOMETRIC_LANE_FREQUENCIES_HZ[-1] - upper_hz < 1.0


def test_raw_ripple_data_ending_exactly_at_the_scoring_bounds_is_measured() -> None:
    """起伏不平滑（寬度 0）時，資料剛好量到計分範圍兩端就算完整。

    護欄若仍把依賴上界推高一根頭髮，量到 8000.0 Hz 整的曲線會被判「計分範圍有缺」而不可估——
    量測曲線常常就停在整數上限。
    """
    ripple_width = _setting("timbre_balance.smoothing_width_octave_ripple").value
    assert ripple_width == 0.0
    ripple_lower_hz, ripple_upper_hz = _range_setting("timbre_balance.feature_range_hz")
    tilt_lower_hz, tilt_upper_hz = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz",
        "timbre_balance.smoothing_width_octave_tilt",
    )
    assert ripple_lower_hz <= tilt_lower_hz
    assert tilt_upper_hz <= ripple_upper_hz
    axis = tuple(
        float(value) for value in np.geomspace(ripple_lower_hz, ripple_upper_hz, 481)
    )
    assert axis[0] == ripple_lower_hz
    assert axis[-1] == ripple_upper_hz

    evaluation = _evaluate(_input_on_axis(axis, np.zeros_like))

    assert evaluation.state is EvaluationState.MEASURED
    assert isinstance(evaluation.payload, TimbrePayload)
    assert evaluation.payload.feature_dependency_range_hz == (ripple_lower_hz, ripple_upper_hz)
    assert Flag.UNVALIDATED not in evaluation.flags


def test_validation_must_cover_the_tilt_dependency_even_when_ripple_range_hides_it(
    tmp_path: Path,
) -> None:
    """正式登記簿下傾斜依賴段整段落在起伏段裡，「只比起伏」或「只比名義計分範圍聯集」的壞改法量不出來。

    造一份起伏上緣等於傾斜上緣的登記簿：傾斜的半窗伸出去、起伏（寬度 0）沒伸；宣告範圍剛好等於名義
    聯集，包得住起伏依賴段、包不住傾斜依賴段，正確的判斷是「未驗證」。
    """
    ripple_lower_hz, _ripple_upper_hz = _range_setting("timbre_balance.ripple_range_hz")
    _tilt_lower_hz, tilt_upper_hz = _range_setting("timbre_balance.tilt_fit_range_hz")
    registry = _registry_with_ripple_upper(tmp_path, tilt_upper_hz)
    tilt_dependency = _expected_dependency_range(
        "timbre_balance.tilt_fit_range_hz",
        "timbre_balance.smoothing_width_octave_tilt",
        registry,
    )
    ripple_dependency = _expected_dependency_range(
        "timbre_balance.ripple_range_hz",
        "timbre_balance.smoothing_width_octave_ripple",
        registry,
    )
    declared = (ripple_lower_hz, tilt_upper_hz)
    assert declared[0] <= ripple_dependency[0] and ripple_dependency[1] <= declared[1]
    assert tilt_dependency[1] > declared[1]
    input_data = _official_input(np.zeros_like).model_copy(
        update={"model_validation_frequency_range_hz": declared}
    )

    evaluation = _evaluate(input_data, registry)

    assert evaluation.state is EvaluationState.MEASURED
    assert isinstance(evaluation.payload, TimbrePayload)
    assert evaluation.payload.model_validation_status is ModelValidationStatus.VALIDATED
    assert Flag.UNVALIDATED in evaluation.flags


def _room_mode_db(frequencies: np.ndarray) -> np.ndarray:
    """鞋盒房的模態疊加（每個模態一個二階共振、Q＝10），300 Hz 以上用一個平的擴散場墊底。

    不是物理求解，只是有房間形狀的曲線：最低那個軸向模態（6 公尺那一邊）落在 20～40 Hz，
    往上模態越來越密。Q 與 300 Hz 是造曲線的選擇，不是產品設定。
    """
    sound_speed = load_physics_constants(config_path("physics_constants.toml")).sound_speed_m_s
    upper_mode_hz = 300.0
    quality_factor = 10.0
    pressure = np.zeros_like(frequencies, dtype=np.complex128)
    orders = (range(int(2.0 * length * upper_mode_hz / sound_speed) + 1) for length in _ROOM_M)
    for order in itertools.product(*orders):
        if not any(order):
            continue
        mode_hz = 0.5 * sound_speed * float(
            np.sqrt(sum((n / length) ** 2 for n, length in zip(order, _ROOM_M, strict=True)))
        )
        if mode_hz > upper_mode_hz:
            continue
        shape = float(np.prod([
            np.cos(np.pi * n * source / length) * np.cos(np.pi * n * receiver / length)
            for n, source, receiver, length in zip(order, _SOURCE_M, _RECEIVER_M, _ROOM_M, strict=True)
        ]))
        pressure += shape / (mode_hz**2 - frequencies**2 + 1j * frequencies * mode_hz / quality_factor)
    energy = np.abs(pressure) ** 2
    diffuse = float(np.median(energy[(frequencies >= 100.0) & (frequencies <= upper_mode_hz)]))
    return np.asarray(10.0 * np.log10(energy + diffuse), dtype=np.float64)


def test_official_ripple_range_starts_at_the_axis_first_point_and_scores_a_room_curve() -> None:
    """票 #668（老闆 2026-10-20「音色改 傾斜不改」）：起伏從正式頻率軸第一點（20 Hz）起算。

    下限若還停在舊值，20～40 Hz 那一段（房間第一個共振常在這裡）的頻響峰沒有任何一類的代價看得到。
    起伏不平滑（寬度 0），依賴範圍就是計分範圍本身，要剛好落在正式細軸裡；有房間模態形狀的曲線
    要評得出來（不是未評估），而且最低那個軸向模態的峰要進峰谷清單。
    """
    ripple_lower_hz, ripple_upper_hz = _range_setting("timbre_balance.feature_range_hz")
    assert ripple_lower_hz == GEOMETRIC_LANE_FREQUENCIES_HZ[0]
    assert _setting("timbre_balance.smoothing_width_octave_ripple").value == 0.0

    evaluation = _evaluate(_official_input(_room_mode_db))

    assert evaluation.state is EvaluationState.MEASURED
    assert evaluation.reason_codes == ()
    assert isinstance(evaluation.payload, TimbrePayload)
    payload = evaluation.payload
    # #558：原 #668 的低頻峰谷保障留下；直接起伏範圍改由新考卷守。
    assert payload.feature_dependency_range_hz == (ripple_lower_hz, ripple_upper_hz)
    assert GEOMETRIC_LANE_FREQUENCIES_HZ[0] <= payload.ripple_dependency_range_hz[0]
    assert payload.ripple_dependency_range_hz[1] <= GEOMETRIC_LANE_FREQUENCIES_HZ[-1]
    sound_speed = load_physics_constants(config_path("physics_constants.toml")).sound_speed_m_s
    first_mode_hz = sound_speed / (2.0 * max(_ROOM_M))
    step = GEOMETRIC_LANE_FREQUENCIES_HZ[1] / GEOMETRIC_LANE_FREQUENCIES_HZ[0]
    assert ripple_lower_hz < first_mode_hz
    assert any(
        feature.kind == "peak"
        and first_mode_hz / step <= feature.center_frequency_hz <= first_mode_hz * step
        for feature in payload.features
    )
