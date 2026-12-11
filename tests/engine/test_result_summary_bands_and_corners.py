"""結果頁第一層兩格講錯話（逐塊審主線第六步 Astra 高 6-02、6-03）。

6-02：500 Hz 太短、1000 Hz 太長時，殘響卡只說「太短」、數字寫兩帶平均（可能落在目標內），照著減吸音會讓太長那帶更長；
只剩一帶量得到時，那一帶的值還標在「500–1000 Hz」底下。
6-03：切角房最強反射打在斜牆（front_left…）時，反射卡寫成「家具」。
"""
from __future__ import annotations

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.result_summary import NOTHING_OVER, _reflection, build_summary
from aosr.gui.result_view import ResultView, build_result_view
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory, ReverberationMetric, ReverberationPayload
from aosr.scoring.contract_base import MetricState, ReasonCode
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload
from tests.engine.test_scheme_pipeline import shared_control_result


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def _t20(metric: ReverberationMetric, value: float | None) -> ReverberationMetric:
    if value is not None:
        return ReverberationMetric(value=value, unit="s", state=MetricState.MEASURED, reason_codes=(), reason=None)
    return ReverberationMetric(value=None, unit="s", state=MetricState.UNAVAILABLE,
                               reason_codes=(ReasonCode.INSUFFICIENT_DECAY_RANGE,), reason="衰減不夠深")


def _bands(result: SchemeResult, view: ResultView, given: dict[float, tuple[float | None, str]]
           ) -> tuple[SchemeResult, ResultView]:
    """把 500／1000 Hz 兩帶的 T20 與逐帶判定換成指定的（其他帶不動）。"""
    evaluations = []
    for item in result.candidate.evaluations:
        payload = item.payload
        if item.category is QualityCategory.REVERBERATION and isinstance(payload, ReverberationPayload):
            bands = tuple(band.model_copy(update={"t20": _t20(band.t20, given[band.center_frequency_hz][0])})
                          if band.center_frequency_hz in given else band for band in payload.bands)
            item = item.model_copy(update={"payload": payload.model_copy(update={"bands": bands})})
        evaluations.append(item)
    changed = result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(evaluations)})})
    rows = tuple(band.model_copy(update={"verdict": given[band.center_frequency_hz][1]})
                 if band.center_frequency_hz in given else band for band in view.reverberation.bands)
    return changed, view.model_copy(update={"reverberation": view.reverberation.model_copy(update={"bands": rows})})


def test_one_band_short_and_the_other_long_says_both_and_does_not_average(result: SchemeResult) -> None:
    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    view = build_result_view(result, quality_targets_path=targets)
    changed, split = _bands(result, view, {500.0: (0.10, "below_range"), 1000.0: (0.70, "above_range")})
    summary = build_summary(changed, split, registry)
    card = summary.figures[0]
    assert card.verdict == "mixed", card
    assert card.value_text == "0.10 秒／0.70 秒" and card.detail_text == "500 Hz／1000 Hz", card
    parts = summary.issues_text.split("，")
    assert "500 Hz 殘響太短、1000 Hz 殘響太長" in parts and "殘響太短" not in parts, summary.issues_text
    assert summary.issues_text != NOTHING_OVER


def test_only_one_band_measured_names_that_band(result: SchemeResult) -> None:
    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    view = build_result_view(result, quality_targets_path=targets)
    changed, single = _bands(result, view, {500.0: (None, "unavailable"), 1000.0: (0.45, "within_range")})
    card = build_summary(changed, single, registry).figures[0]
    assert (card.value_text, card.detail_text) == ("0.45 秒", "1000 Hz"), card
    # 兩帶齊全、同一邊才寫平均，標「500–1000 Hz」。
    changed, both = _bands(result, view, {500.0: (0.10, "below_range"), 1000.0: (0.20, "below_range")})
    card = build_summary(changed, both, registry).figures[0]
    assert (card.value_text, card.detail_text, card.verdict) == ("0.15 秒", "500–1000 Hz", "below"), card


@pytest.mark.parametrize(("wall", "word"), [("front_left", "左前斜牆"), ("back_right", "右後斜牆"), ("furniture", "家具")])
def test_the_strongest_reflection_on_a_cut_corner_names_the_corner_not_furniture(
        result: SchemeResult, wall: str, word: str) -> None:
    evaluations = []
    for item in result.candidate.evaluations:
        payload = item.payload
        if item.category is QualityCategory.REFLECTIONS_AND_ECHO and isinstance(payload, ReflectionsAndEchoPayload):
            channels = []
            for channel in payload.channels:
                if channel.is_primary:
                    paths = tuple(path for path in channel.reflections
                                  if path.within_window and path.broadband_level_db is not None)
                    loudest = max(paths, key=lambda path: path.broadband_level_db or 0.0)
                    strong = loudest.model_copy(update={"order": 1, "wall_sequence": (wall,), "broadband_level_db": 0.0,
                                                        "relative_direct_delay_s": 0.005})
                    channel = channel.model_copy(update={"reflections": (strong, *channel.reflections)})
                channels.append(channel)
            item = item.model_copy(update={"payload": payload.model_copy(update={"channels": tuple(channels)})})
        evaluations.append(item)
    changed = result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(evaluations)})})
    assert _reflection(changed).detail_text == f"{word} · 晚 5.0 毫秒"


def test_b_6_08_all_flutter_bands_unmeasurable_says_so(result: SchemeResult) -> None:
    from aosr.gui.result_summary import _flutter
    from tests.engine.test_gui_placement_rows import _b_unmeasurable_flutter

    targets = config_path("quality_targets.toml")
    changed = _b_unmeasurable_flutter(result)
    view = build_result_view(result, quality_targets_path=targets).model_copy(
        update={"ranking_status": "rankable", "flutter_groups": ()})
    assert _flutter(changed, view).value_text == "量不到"


def test_b_6_26_unassessed_category_does_not_hide_primary_peak(result: SchemeResult) -> None:
    from aosr.config.quality_targets import TargetEntry
    from aosr.reporting.compare import compare_results
    from aosr.scoring.contract import Feature, TimbreChannelsPayload

    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    purpose = registry.purpose(result.scheme.purpose)
    qualifications = tuple(entry.model_copy(update={"value": (*entry.value, "low_frequency_response")})
        if entry.key == "ranking.mandatory_categories" and isinstance(entry.value, tuple)
        else entry.model_copy(update={"value": tuple(value for value in entry.value if value != "low_frequency_response")})
        if entry.key == "ranking.optional_categories" and isinstance(entry.value, tuple) else entry
        for entry in purpose.qualification)
    purpose = purpose.model_copy(update={"qualification": qualifications})
    registry = registry.model_copy(update={"purposes": (purpose,)})
    peak_entry = purpose.entry("timbre_balance.peak_depth_db")
    assert isinstance(peak_entry, TargetEntry)
    peak_limit = peak_entry.value
    assert isinstance(peak_limit, int | float)
    peak = Feature(kind="peak", center_frequency_hz=1000.0, depth_db=peak_limit + 1.0,
                   width_octave=1.0, flags=())
    evaluations = []
    for item in result.candidate.evaluations:
        if item.category is QualityCategory.LOW_FREQUENCY_RESPONSE:
            continue
        if isinstance(payload := item.payload, TimbreChannelsPayload):
            channels = tuple(channel.model_copy(update={"payload": channel.payload.model_copy(update={
                "features": (peak,), "strongest_peak_index": 0, "deepest_dip_index": None})})
                for channel in payload.channels)
            item = item.model_copy(update={"payload": payload.model_copy(update={"channels": channels})})
        evaluations.append(item)
    changed = result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(evaluations)})})
    view = build_result_view(changed, quality_targets_path=targets)
    view = view.model_copy(update={"flutter_groups": ()})
    changed, view = _bands(changed, view, {500.0: (0.45, "within_range"), 1000.0: (0.45, "within_range")})
    assert compare_results((changed,), quality_targets=registry, run_date=changed.run_date).not_evaluated
    summary = build_summary(changed, view, registry)
    assert summary.issues_text != NOTHING_OVER
    assert "1000 Hz" in summary.issues_text and "凸" in summary.issues_text


def test_fix_6_26_unassessed_without_any_peak_is_not_nothing_over(result: SchemeResult) -> None:
    from aosr.reporting.compare import compare_results

    targets = config_path("quality_targets.toml")
    registry = load_quality_targets(targets)
    evaluations = tuple(item for item in result.candidate.evaluations
                        if item.category is not QualityCategory.TIMBRE_BALANCE)
    changed = result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": evaluations})})
    view = build_result_view(changed, quality_targets_path=targets).model_copy(update={"flutter_groups": ()})
    changed, view = _bands(changed, view, {500.0: (0.45, "within_range"), 1000.0: (0.45, "within_range")})
    assert compare_results((changed,), quality_targets=registry, run_date=changed.run_date).not_evaluated
    summary = build_summary(changed, view, registry)
    assert not summary.issues_text.startswith(NOTHING_OVER)
    assert "還沒評估" in summary.issues_text
