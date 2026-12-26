"""#1986：第二階段「低頻頻響」改用三項低頻尺（``sum3``）；量法、代價、比較身分、讀回等級與舊檔。

曲線全用程式造；答案從 ``_low_frequency_three_axis_reference`` 獨立硬算。舊版存檔那一份
（``tests/engine/data/low_frequency_response_v1_evaluation.json``）是改尺前的程式對合成控制組 ``wall-1`` 實跑存下的，不是改字串假裝的。
"""
from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, NotRequired, TypedDict

import numpy as np
import pytest
from pydantic import TypeAdapter
from starlette.testclient import TestClient

from aosr.config.capabilities import load_capabilities
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityTargets, WeightTable, load_quality_targets
from aosr.gui.placement_figures import OTHER_MEASURE, three_axes
from aosr.gui.placement_rows import _low_frequency
from aosr.gui import result_choices
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.result_list import ResultList
from aosr.gui.jobs import ResultStatus
from aosr.gui.result_summary import ResultSummary, build_summary
from aosr.gui.result_view import build_result_view
from aosr.gui.zone_result import improvement
from aosr.reporting.evaluation import LoadedResult, ResultStanding, _shown_as_stored, load_result
from aosr.reporting.low_frequency_display import low_frequency_response_lines, low_frequency_response_note
from aosr.reporting.result import ResultOrigin, SchemeResult
from aosr.scoring.contract import CategoryEvaluation, EvaluationState, QualityCategory
from aosr.scoring.contract_base import ReasonCode
from aosr.scoring.gradient_objective_settings import gradient_objective_settings, old_ruler_objective_fingerprint
from aosr.scoring.low_frequency_response import evaluate_low_frequency_response, low_frequency_payload
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.low_frequency_response_cost import comparison_support, cost_evaluation
from aosr.scoring.low_frequency_three_axis import (
    evaluate_coherent_sum, evaluate_three_axis, recompute_stored_score, score_three_axis,
)
from aosr.scoring.low_frequency_three_axis_contract import AXIS_COMPONENTS, ThreeAxisReasonCode, ThreeAxisScore
from aosr.scoring.low_frequency_three_axis_settings import SETTING_KEYS, three_axis_settings
from aosr.scoring.ranking import category_identity, rank_candidates
from aosr.scoring.stage_one_low_frequency_contract import StageOneLowFrequencyInput
from aosr.search.placement_stability import SHIFT_NAMES, report_arithmetic
from aosr.search.placement_stability_attach import _read_refined, fresh_summary
from aosr.search.placement_stability_record import PointRecord, scheme_hash, summary_path, write_summary
from aosr.search.refine import RefineLedger, RefineRow
from aosr.search.refine_run import header_for
from aosr.search.report import build_report, render_text
from aosr.search.run import IdentityChanged, SearchStatus
from aosr.search.settings import SearchSettings
from aosr.search.store import SearchIdentity, SearchStore, refine_result_name, refine_scheme_id
from tests.engine import _low_frequency_three_axis_reference as ref
from tests.engine import _stage_one_cases as stage
from tests.engine import test_scheme_pipeline as pipeline
from tests.engine._gui_best_cases import search_origin
from tests.engine._search_run_cases import RUN_DATE as REPORT_DATE
from tests.engine._search_store_cases import settings_document
from tests.engine._stage_one_low_frequency_curves import AXIS_HZ, DIRECTIONS, candidate, speaker
from tests.engine._directivity import DIRECTIVITY
from tests.engine._placement import POINT_PLACEMENT
from tests.engine.test_gui_compare_view import _renamed
from tests.engine.test_low_frequency_response_reload import _context, saved as saved
from tests.engine.test_low_frequency_three_axis import _pressures, _with_phase
from tests.engine.test_ranking_recost import _PROVENANCE
from tests.engine.test_scoring_missing_key_report import _store_with_scored_baseline
from tests.engine.test_stage_one_score import _rewrite, _rewrite_many

TARGETS = config_path("quality_targets.toml")
PURPOSE = "dedicated_two_channel_listening_room"
LF = QualityCategory.LOW_FREQUENCY_RESPONSE
COMPONENTS = tuple(name for names in AXIS_COMPONENTS.values() for name in names)
V1 = Path(__file__).parent / "data" / "low_frequency_response_v1_evaluation.json"
# 左右差還沒平滑的那一版三項尺（#2161 之前）：改之前的程式對同一個合成控制組實跑存下的，不是改版號假裝的。
UNSMOOTHED = Path(__file__).parent / "data" / "low_frequency_three_axis_v1_unsmoothed_difference.json"
# 這個指紋收三項低頻尺與另外五類（早期反射在內）的設定：#2142 換尺後重錄。
# #2161 中低段左右差改成兩邊各自平滑後再相減、分數版本進到 v2：這個指紋跟著重錄。
GRADIENT_FINGERPRINT = "4f8d2bfde0a60071892c5da8907b3ca702a7f3f87908770206399ec44f861359"
# #2142 換尺之前的那一個：只拿來認出舊搜尋。
OLD_RULER_FINGERPRINT = "77fcd946c791b53b508dacceb5f1831794db6f868c8de66b9a872122abe2919a"
TOLERANCE = 1e-12


def _registry(path: Path = TARGETS) -> QualityTargets:
    return load_quality_targets(path)


def _curves(axis: LowFrequencyAxis = LowFrequencyAxis.SEARCH_48) -> StageOneLowFrequencyInput:
    return ref.energies(ref.rough_seats(ref.axis_hz(axis), 1), ref.rough_seats(ref.axis_hz(axis), 101), axis)


def _measured(data: StageOneLowFrequencyInput, registry: QualityTargets) -> CategoryEvaluation:
    return evaluate_low_frequency_response(data, registry=registry, purpose=PURPOSE, scene_fingerprint="a" * 64,
                                           placement=POINT_PLACEMENT, provenance=_PROVENANCE)


def _costed(data: StageOneLowFrequencyInput, registry: QualityTargets) -> CategoryEvaluation:
    return cost_evaluation(_measured(data, registry), registry.stage_one(PURPOSE), registry.fingerprint)


def _low(result: SchemeResult) -> CategoryEvaluation:
    found, = (item for item in result.candidate.evaluations if item.category is LF)
    return found


def _load(path: Path, registry: Path, original: SchemeResult) -> LoadedResult:
    return load_result(path, capabilities=load_capabilities(config_path("capabilities.toml")), directivity=DIRECTIVITY,
                       quality_targets_path=registry, physics_identity=original.physics_identity)


def _write(path: Path, result: SchemeResult) -> Path:
    path.write_text(result.model_dump_json(), encoding="utf-8")
    return path


def _worse_reference(tmp_path: Path) -> Path:
    """較差參考七格必須相等（不然權重的比例就不是登記的那個），所以七格一起從 1 改成 2。"""
    return _rewrite_many(tmp_path, [(f'key = "low_frequency_three_axis.{name}"', "worse_reference", 2.0) for name in COMPONENTS])


# ---- 量法與代價 ----

@pytest.mark.parametrize("axis", [LowFrequencyAxis.SEARCH_48, LowFrequencyAxis.VERIFICATION])
def test_category_cost_is_the_three_axis_sum(axis: LowFrequencyAxis) -> None:
    registry = _registry()
    settings = three_axis_settings(registry, PURPOSE)
    data = _curves(axis)
    costed = _costed(data, registry)
    assert costed.category_cost is not None and costed.state is EvaluationState.COSTED
    direct = score_three_axis(evaluate_three_axis(data, settings.measure), settings).sum3
    assert direct is not None and costed.category_cost.value == direct
    hz = ref.axis_hz(axis)
    want = ref.expected(hz, (ref.rough_seats(hz, 1), ref.rough_seats(hz, 101)))
    assert abs(costed.category_cost.value - want["sum3"]) < 1e-11
    # 原始量是七個細項的 dB；分項是沒乘權重的代價，乘「細項權重 × 那一軸的權重」加總才是類代價（跟別類同一個寫法）。
    raw = {item.name: (item.value, item.unit) for item in costed.raw_quantities}
    assert set(raw) == set(COMPONENTS) == set(costed.category_cost.components)
    for name in COMPONENTS:
        assert raw[name][1] == "dB" and abs(raw[name][0] - want[name]) < TOLERANCE
    weighted = math.fsum(costed.category_cost.components[name] * settings.weight(name) * settings.axis_weight(axis_name)
                         for axis_name, names in AXIS_COMPONENTS.items() for name in names)
    assert abs(weighted - costed.category_cost.value) < TOLERANCE


def _rebuilt_by_axis(costed: CategoryEvaluation, registry: QualityTargets) -> float:
    """照核准的層次重建：一軸裡的細項先加總，三軸再乘軸權重加總。"""
    assert costed.category_cost is not None
    settings, parts = three_axis_settings(registry, PURPOSE), costed.category_cost.components
    return math.fsum(settings.axis_weight(axis) * math.fsum(settings.weight(name) * parts[name] for name in names)
                     for axis, names in AXIS_COMPONENTS.items())


@pytest.mark.parametrize("seed", range(12))
def test_category_cost_rebuilds_exactly_axis_by_axis(seed: int, tmp_path: Path) -> None:
    """逐位相等、沒有容差：類代價就是三項和，也等於存下的分項照「先軸內、再三軸」重建。

    七項攤平一次加總不保證逐位相同（審查的種子 4 就差最後一位），所以攤平只在上面用容差比。
    """
    left, right = np.random.default_rng(seed).normal(size=(2, len(AXIS_HZ)))
    data = candidate(speaker(left, speaker_id="a"), speaker(right, speaker_id="b"))
    for registry in (_registry(), _registry(_rewrite(tmp_path, 'name = "axis_mid"', "value", 3.0))):
        settings = three_axis_settings(registry, PURPOSE)
        costed = _costed(data, registry)
        assert costed.category_cost is not None
        assert costed.category_cost.value == score_three_axis(evaluate_three_axis(data, settings.measure), settings).sum3
        assert costed.category_cost.value == _rebuilt_by_axis(costed, registry)


@pytest.mark.parametrize(("frequency_hz", "measured"), [(28.0, True), (29.0, False), (251.0, False), (300.0, False)])
def test_how_far_outside_the_scored_bands_a_bad_point_still_matters(frequency_hz: float, measured: bool) -> None:
    """壞點擋不擋看「讀不讀得到」，不是看計分頻段 30–250 Hz：直線擬合到 300 Hz，平滑窗再往外各讀半窗（下界約 28.3 Hz）。"""
    data, hz = _curves(LowFrequencyAxis.VERIFICATION), ref.axis_hz(LowFrequencyAxis.VERIFICATION)
    at, = np.flatnonzero(hz == frequency_hz)
    right = data.speakers[1]
    energy = tuple(0.0 if index == at else value for index, value in enumerate(right.primary.fem_energy))
    broken = right.model_copy(update={"primary": right.primary.model_copy(update={"fem_energy": energy})})
    result = _measured(data.model_copy(update={"speakers": (data.speakers[0], broken)}), _registry())
    assert (result.state is EvaluationState.MEASURED, result.payload is not None) == (measured, measured)
    assert [code.value for code in result.reason_codes] == ([] if measured else ["non_positive_energy"])


def test_outer_weight_stays_a_quarter_and_the_table_rows_add_up(saved: SchemeResult, tmp_path: Path) -> None:
    """軸權重改成不是 1 也要成立：排名表分項列的權重是「細項 × 軸」，乘代價加總等於類代價。"""
    path = _rewrite(tmp_path, 'name = "axis_mid"', "value", 3.0)
    for registry in (_registry(), _registry(path)):
        weights = registry.purpose(PURPOSE).entry("ranking.category_weights")
        assert isinstance(weights, WeightTable)
        assert next(item.value for item in weights.item if item.name == LF.value) == 0.25
        row, = rank_candidates([saved.candidate], registry, _context(saved)).rankable
        line, = (item for item in row.categories if item.identity.category is LF)
        assert line.category_weight == 0.25 and line.weighted_cost == 0.25 * line.category_cost
        settings = three_axis_settings(registry, PURPOSE)
        want = {name: settings.weight(name) * settings.axis_weight(axis) for axis, names in AXIS_COMPONENTS.items() for name in names}
        assert {item.name: item.weight for item in line.components} == want
        raw = {item.name: item.value for item in line.evaluation.raw_quantities}
        assert {item.name: (item.raw_value, item.raw_unit) for item in line.components} == {
            name: (raw[name], "dB") for name in COMPONENTS}
        assert abs(math.fsum(item.cost * (item.weight or 0.0) for item in line.components) - line.category_cost) < TOLERANCE


def test_ranking_header_lists_every_three_axis_entry_and_no_old_one(saved: SchemeResult) -> None:
    registry = _registry()
    sources = {item.key for item in rank_candidates([saved.candidate], registry, _context(saved)).header.calibration_sources}
    for key in SETTING_KEYS:
        assert any(source == key or source.startswith(key + ".") for source in sources), key
    assert not any(source.startswith("stage_one_low_frequency.") for source in sources)


def test_reason_codes_are_kept_and_a_single_speaker_is_not_estimable() -> None:
    registry, data = _registry(), _curves()
    assert {code.value for code in ThreeAxisReasonCode} <= {code.value for code in ReasonCode}
    right = data.speakers[1]
    hole = tuple(None if index == 90 else value for index, value in enumerate(right.primary.fem_energy))
    broken = right.model_copy(update={"primary": right.primary.model_copy(update={"fem_energy": hole})})
    for speakers, reason, words in (
            ((data.speakers[0], broken), "missing_declared_point", "低頻軸缺少有限元素點"),
            (data.speakers[:1], "speaker_pair_required", "左右各一支")):
        result = _measured(data.model_copy(update={"speakers": speakers}), registry)
        assert result.state is EvaluationState.UNAVAILABLE and result.payload is None and result.raw_quantities == ()
        assert [code.value for code in result.reason_codes] == [reason]
        assert words in low_frequency_response_note(result, registry, PURPOSE)


def test_score_refuses_components_that_do_not_fit_its_basis() -> None:
    registry = _registry()
    settings = three_axis_settings(registry, PURPOSE)
    score = score_three_axis(evaluate_three_axis(_curves(), settings.measure), settings)
    raw = score.model_dump()
    ThreeAxisScore.model_validate(raw)
    without = tuple(item for item in raw["components"] if item["name"] != "lr_diff_rms_mid_db")
    for broken in ({**raw, "basis": "coherent_sum"}, {**raw, "components": without}):
        with pytest.raises(ValueError, match="細項"):
            ThreeAxisScore.model_validate(broken)


# ---- 存檔被動過手腳：整份結果檔讀不回來，進不了排名（PR #1990 第 1 輪審查） ----

Json = dict[str, Any]


def _drop_a_speaker(payload: Json) -> None:
    for rows in (payload["speaker_ids"], payload["primary_ripple_rms_db"], payload["evaluation"]["payload"]["curves"]):
        rows.pop()


def _same_speaker_twice(payload: Json) -> None:
    payload["speaker_ids"][1] = payload["speaker_ids"][0]
    for curve in payload["evaluation"]["payload"]["curves"]:
        for item in (curve, *curve["seats"]):
            item["speaker_id"] = payload["speaker_ids"][0]


def _drop_a_seat(payload: Json) -> None:
    payload["evaluation"]["payload"]["curves"][0]["seats"].pop()


def _wrong_seat_mean(payload: Json) -> None:
    payload["evaluation"]["payload"]["curves"][0]["seat_rms_db"] += 100.0


def _primary_among_the_seats(payload: Json) -> None:
    payload["primary_receiver_id"] = payload["evaluation"]["payload"]["curves"][0]["seats"][0]["receiver_id"]


@pytest.mark.parametrize("damage", [_drop_a_speaker, _same_speaker_twice, _drop_a_seat, _wrong_seat_mean, _primary_among_the_seats])
def test_a_tampered_result_file_never_reaches_the_ranking(saved: SchemeResult, damage: Callable[[Json], None]) -> None:
    document = saved.model_dump(mode="json")
    SchemeResult.model_validate_json(json.dumps(document))
    low, = (item for item in document["candidate"]["evaluations"] if item["category"] == LF.value)
    damage(low["payload"])
    with pytest.raises(ValueError):
        SchemeResult.model_validate_json(json.dumps(document))


def _summed_payload() -> LowFrequencyResponsePayload:
    settings, hz = three_axis_settings(_registry(), PURPOSE), ref.axis_hz()
    data = _pressures(_with_phase(ref.rough_seats(hz, 1), 0.0), _with_phase(ref.rough_seats(hz, 101), 0.001))
    return low_frequency_payload(evaluate_coherent_sum(data, settings.measure), data.speaker_energies(), settings)


@pytest.mark.parametrize("names", [["left"], ["left", "left"], ["left", "right", "center"], ["left", ""]])
def test_summed_payload_still_names_both_real_speakers(names: list[str]) -> None:
    """左右相加後只剩一條曲線，但放聲音的還是兩支：喇叭清單少一支、多一支、同名、空名都拒收。"""
    document = _summed_payload().model_dump(mode="json")
    assert document["speaker_ids"] == ["left", "right"] and len(document["evaluation"]["payload"]["curves"]) == 1
    LowFrequencyResponsePayload.model_validate_json(json.dumps(document))
    ripple = document["primary_ripple_rms_db"][0]
    document |= {"speaker_ids": names, "primary_ripple_rms_db": [ripple] * len(names)}
    with pytest.raises(ValueError, match="兩支|at least 1 character"):
        LowFrequencyResponsePayload.model_validate_json(json.dumps(document))


# ---- 比較身分 ----

def test_comparison_support_carries_the_basis_and_how_it_was_measured() -> None:
    registry = _registry()
    costed = _costed(_curves(), registry)
    support = json.loads(comparison_support(costed))
    measure = three_axis_settings(registry, PURPOSE).measure.model_dump(mode="json")
    assert support["basis"] == "speaker_pair"
    assert support["low_frequency_axis"] == LowFrequencyAxis.SEARCH_48.value
    assert support["measure"] == measure and measure["trim_per_end"] == 0.25
    assert support["primary_receiver_id"] == "main"
    assert support["speakers"] == [["left", "measured"], ["right", "measured"]]
    assert sorted(direction for _, direction in support["seats"]) == sorted(DIRECTIONS)
    assert category_identity(costed).assessed_support == comparison_support(costed)
    # 同一條軸再量一次：身分一樣；換一條軸：不一樣。
    assert category_identity(_costed(_curves(), registry)) == category_identity(costed)
    assert category_identity(_costed(_curves(LowFrequencyAxis.VERIFICATION), registry)) != category_identity(costed)


def test_left_right_and_coherent_sum_never_share_one_table() -> None:
    """同一份複數聲壓量兩種：左右各自量、左右相加後量；後者少左右差那一項，不准同表。"""
    registry = _registry()
    settings = three_axis_settings(registry, PURPOSE)
    hz = ref.axis_hz()
    data = _pressures(_with_phase(ref.rough_seats(hz, 1), 0.0), _with_phase(ref.rough_seats(hz, 101), 0.001))
    pair = _costed(data.speaker_energies(), registry)
    evaluation = evaluate_coherent_sum(data, settings.measure)
    summed = cost_evaluation(_measured(data.speaker_energies(), registry).model_copy(update={
        "payload": low_frequency_payload(evaluation, data.speaker_energies(), settings)}),
        registry.stage_one(PURPOSE), registry.fingerprint)
    assert summed.category_cost is not None and "lr_diff_rms_mid_db" not in summed.category_cost.components
    assert json.loads(comparison_support(summed))["basis"] == "coherent_sum"
    assert category_identity(summed) != category_identity(pair)
    assert category_identity(summed).settings_fingerprint == category_identity(pair).settings_fingerprint


# ---- 指紋邊界與讀回等級 ----

def test_only_three_axis_entries_move_the_second_stage_low_frequency_fingerprint(tmp_path: Path) -> None:
    """登記簿整份指紋與用途指紋都不收第一階段那一段；低頻頻響自己的設定指紋只認三項尺的格子。"""
    base = _registry()
    old_key = _registry(_rewrite(tmp_path, 'name = "own_line_ripple_rms_db"', "value", 2.0))
    new_key = _registry(_rewrite(tmp_path, 'key = "low_frequency_three_axis.seat_range_hz"', "value", [40.0, 250.0]))
    for changed in (old_key, new_key):
        assert changed.fingerprint == base.fingerprint
        assert changed.purpose(PURPOSE).fingerprint == base.purpose(PURPOSE).fingerprint
    data = _curves()
    assert _costed(data, old_key) == _costed(data, base)
    assert _measured(data, new_key).settings_fingerprint != _measured(data, base).settings_fingerprint
    # 第三階段找牆面材料也讀同一把尺（#2142）：改三項尺，搜尋目標指紋跟著變。
    assert gradient_objective_settings(base, PURPOSE).fingerprint == GRADIENT_FINGERPRINT
    assert gradient_objective_settings(new_key, PURPOSE).fingerprint != GRADIENT_FINGERPRINT
    # 換尺之前的指紋只拿來認出舊搜尋：三項尺改了它不動，舊的兩分項改了才動。
    assert old_ruler_objective_fingerprint(base, PURPOSE) == OLD_RULER_FINGERPRINT != GRADIENT_FINGERPRINT
    assert old_ruler_objective_fingerprint(new_key, PURPOSE) == OLD_RULER_FINGERPRINT
    assert old_ruler_objective_fingerprint(old_key, PURPOSE) != OLD_RULER_FINGERPRINT


@pytest.mark.parametrize(("change", "standing", "moves"), [
    # 頻段、平滑、截尾：量出來的東西就不同，重新量過。
    (('key = "low_frequency_three_axis.low_band_hz"', [30.0, 90.0]), ResultStanding.REMEASURED, True),
    (('key = "low_frequency_three_axis.trim_per_end"', 0.2), ResultStanding.REMEASURED, True),
    # 權重與較差參考：量到的 dB 不變，只有分數變，重新排名。
    (('name = "wide_dip_rms_low_db"', 2.0), ResultStanding.RERANKED, True),
    (('name = "axis_low"', 2.0), ResultStanding.RERANKED, True),
    ("worse_reference", ResultStanding.RERANKED, True),
    # 舊的兩項分（第三階段還在讀）：跟第二階段低頻頻響無關。
    (('key = "stage_one_low_frequency.scored_range_hz"', [40.0, 250.0]), ResultStanding.CURRENT, False),
    (('name = "own_line_ripple_rms_db"', 2.0), ResultStanding.CURRENT, False),
])
def test_reading_back_a_saved_result_after_a_registry_change(
        saved: SchemeResult, tmp_path: Path, change: tuple[str, object] | str, standing: ResultStanding, moves: bool) -> None:
    changed = _worse_reference(tmp_path) if isinstance(change, str) else _rewrite(tmp_path, change[0], "value", change[1])
    loaded = _load(_write(tmp_path / "saved.json", saved), changed, saved)
    assert loaded.standing is standing
    before, = rank_candidates([saved.candidate], _registry(), _context(saved)).rankable
    after, = rank_candidates([loaded.result.candidate], _registry(changed), _context(saved)).rankable
    assert (before.total_cost != after.total_cost) is moves


def test_result_list_flags_the_same_changes_as_the_result_page(saved: SchemeResult, tmp_path: Path) -> None:
    path = _write(tmp_path / ("0" * 32 + ".json"), saved)

    def words(registry: Path) -> str:
        row, = ResultList(saved.physics_identity, registry).list([path], lambda _: ResultStatus("done"))
        return row.registry_text

    assert words(TARGETS) == "跟現在相同"
    assert words(_rewrite(tmp_path, 'key = "stage_one_low_frequency.scored_range_hz"', "value", [40.0, 250.0])) == "跟現在相同"
    assert words(_rewrite(tmp_path, 'name = "wide_dip_rms_low_db"', "value", 2.0)).startswith("改過")


# ---- 改尺之前存下的檔 ----

def _v1(result: SchemeResult) -> SchemeResult:
    old = CategoryEvaluation.model_validate_json(V1.read_text(encoding="utf-8"))
    assert old.evaluator_version == "aosr.scoring.low_frequency_response.v1" and old.candidate_id == result.scheme.scheme_id
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(
        old if item.category is LF else item for item in result.candidate.evaluations)})})


def test_a_result_saved_before_the_change_is_remeasured(saved: SchemeResult, tmp_path: Path) -> None:
    loaded = _load(_write(tmp_path / "old.json", _v1(saved)), TARGETS, saved)
    assert loaded.standing is ResultStanding.REMEASURED
    # 存檔那一份照樣讀得出來供查證，畫面與比較用的是現在量的。
    assert loaded.stored_candidate is not None
    stored, = (item for item in loaded.stored_candidate.evaluations if item.category is LF)
    assert {item.name for item in stored.raw_quantities} == {"own_line_ripple_rms_db", "seat_robustness_rms_db"}
    now = _low(loaded.result)
    assert now.evaluator_version != stored.evaluator_version and now == _low(saved)
    assert {item.name for item in now.raw_quantities} == set(COMPONENTS)


def test_an_old_payload_is_never_ranked_with_the_new_ruler(saved: SchemeResult) -> None:
    """沒重新量就直接送進排名：照實拒收，不拿舊的兩項分混排。"""
    with pytest.raises(ValueError, match="舊版"):
        rank_candidates([_v1(saved).candidate], _registry(), _context(saved))


def _summary(result: SchemeResult) -> ResultSummary:
    return build_summary(result, build_result_view(result, quality_targets_path=TARGETS), _registry())


def _figures(result: SchemeResult) -> dict[str, tuple[str, str, dict[str, str]]]:
    summary = _summary(result)
    return {item.key: (item.value_text, item.detail_text, item.channels)
            for item in (*summary.figures, *summary.low_frequency.figures)}


def _with_low(result: SchemeResult, curves: StageOneLowFrequencyInput) -> SchemeResult:
    low = _measured(curves, _registry()).model_copy(update={"candidate_id": result.scheme.scheme_id})
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(
        low if item.category is LF else item for item in result.candidate.evaluations)})})


def test_first_layer_shows_the_scored_low_frequency_cost_and_the_ripple_moves_to_the_low_tab(saved: SchemeResult) -> None:
    """#2163：第一層低頻那一格是正式的低頻扣分（跟分項表同一個數），不是不計分的起伏；左右差與起伏住低頻分頁。"""
    result = _with_low(saved, _curves())
    summary = _summary(result)
    cost = next(item.cost for item in build_result_view(result, quality_targets_path=TARGETS).categories
                if item.category == LF.value)
    assert cost is not None
    first = {item.key: item for item in summary.figures}
    assert list(first) == ["reverberation", "low_frequency", "seats", "reflection", "flutter"]
    assert (first["low_frequency"].label, first["low_frequency"].value_text) == ("低頻扣分", f"{cost:.1f}")
    assert not any("起伏" in item.label for item in summary.figures)
    side, ripple = summary.low_frequency.figures
    hz = ref.axis_hz(LowFrequencyAxis.SEARCH_48)
    left, right = (ref.slow_trimmed(hz, ref.rough_seats(hz, seed)["main"]) for seed in (1, 101))  # 計分的左右差先各自平滑再相減（#2161）
    assert (side.label, side.value_text, side.detail_text) == (
        "左右差", f"{ref.band_rms(hz, left - right, ref.MID):.1f} dB", "100–250 Hz")
    assert ripple.label == "主位低頻起伏" and "不計分" in ripple.detail_text
    assert "越小越好" not in summary.model_dump_json()
    assert summary.full_range_note == "150 Hz 以上含幾何聲學"


def test_low_tab_curves_are_the_stored_energy_the_score_reads(saved: SchemeResult) -> None:
    """#2163：低頻分頁畫的是存檔逐點的有限元素能量（計分用那一條），不是含幾何聲學的總能量；全頻圖不動、帶一句註解。"""
    summary, view = _summary(saved), build_result_view(saved, quality_targets_path=TARGETS)
    assert {(item.role, item.receiver_id) for item in summary.low_frequency.curves} == {
        (pair.role, pair.receiver_id) for pair in saved.pairs}
    differs = False
    for pair in saved.pairs:
        assert pair.report.points is not None
        rows = [(point.frequency_hz, point.fem_energy, point.total_energy) for point in pair.report.points
                if point.fem_energy is not None]
        curve, = (item for item in summary.low_frequency.curves
                  if (item.role, item.receiver_id) == (pair.role, pair.receiver_id))
        assert curve.frequencies_hz == tuple(frequency for frequency, _, _ in rows)
        assert curve.level_db == pytest.approx([10 * math.log10(scored) for _, scored, _ in rows])
        full, = (item for item in view.frequency_responses if (item.role, item.receiver_id) == (pair.role, pair.receiver_id))
        assert [point.level_db for point in full.points] == pytest.approx(
            [10 * math.log10(point.total_energy) for point in pair.report.points])
        differs = differs or any(scored != total for _, scored, total in rows)
    assert differs  # 兩條真的不同，畫錯哪一條分得出來
    assert summary.full_range_note == "150 Hz 以上含幾何聲學"


def test_the_low_frequency_item_that_got_worst_is_named_with_its_cost(saved: SchemeResult) -> None:
    """#2163：右邊整條比左邊大 3 dB 的貼法，只有左右差變差：點名它、寫多扣幾分；對調兩邊就沒有變差的項目。"""
    left = ref.rough_seats(ref.axis_hz(LowFrequencyAxis.SEARCH_48), 1)
    even, tilted = (_with_low(_renamed(saved, name), ref.energies(left, {seat: curve + gap for seat, curve in left.items()}))
                    for name, gap in (("even", 0.0), ("tilted", 3.0)))
    worst = improvement(tilted, even, _registry()).low_frequency_worst
    assert worst is not None
    assert (worst.label, worst.value_text, worst.detail_text) == ("變差最多", "中低頻左右差", "扣分多 3.0")
    assert improvement(even, tilted, _registry()).low_frequency_worst is None


@pytest.mark.parametrize(("gap_db", "words"), [(0.04, "扣分多不到 0.1"), (0.08, "扣分多 0.1"), (0.0, None)])
def test_a_small_step_back_is_still_named_and_a_tie_or_an_all_round_gain_is_not(
        saved: SchemeResult, gap_db: float, words: str | None) -> None:
    """#2163：左右差只多 0.04 dB 也是變差，照樣點名、寫不到 0.1；一樣大、或反過來每一項都沒變差，就沒有這一列。"""
    left = ref.rough_seats(ref.axis_hz(LowFrequencyAxis.SEARCH_48), 4)
    even, tilted = (_with_low(_renamed(saved, name), ref.energies(left, {seat: curve + gap for seat, curve in left.items()}))
                    for name, gap in (("even", 0.0), ("tilted", gap_db)))
    worst = improvement(tilted, even, _registry()).low_frequency_worst
    assert (worst and (worst.value_text, worst.detail_text)) == (words and ("中低頻左右差", words))
    assert improvement(even, tilted, _registry()).low_frequency_worst is None


def test_a_tiny_step_back_the_table_calls_worse_is_named_too(saved: SchemeResult) -> None:
    """#2163：左右差只多 5e-10 dB、剛好跨過 17.65：改善表說變差、卡片 17.6 → 17.7，就一定要點名是哪一項；反過來是全改善，沒有這一列。"""
    left = ref.rough_seats(ref.axis_hz(LowFrequencyAxis.SEARCH_48), 4)
    before, after = (_with_low(_renamed(saved, name), ref.energies(left, {seat: curve + gap for seat, curve in left.items()}))
                     for name, gap in (("before", 0.02789468965220456), ("after", 0.02789469015220456)))
    assert [_figures(item)["low_frequency"][0] for item in (before, after)] == ["17.6", "17.7"]
    found = improvement(after, before, _registry())
    assert [row.verdict for row in found.rows if row.category == "低頻頻響"] == ["worse"]
    worst = found.low_frequency_worst
    assert worst is not None and (worst.value_text, worst.detail_text) == ("中低頻左右差", "扣分多不到 0.1")
    assert improvement(before, after, _registry()).low_frequency_worst is None


def test_result_page_figures_keep_their_meaning_under_the_new_ruler(saved: SchemeResult) -> None:
    """主位低頻起伏仍是主位扣掉自己那條直線的均方根（30–300 Hz）、標明不計分；座位間差異是新尺的座位差。答案另外算。"""
    hz = ref.axis_hz(LowFrequencyAxis.SEARCH_48)
    seats = {"left": ref.rough_seats(hz, 1), "right": ref.rough_seats(hz, 101)}
    own = {side: ref.band_rms(hz, ref.off_own_line(hz, item["main"]), ref.FIT) for side, item in seats.items()}
    spread = {side: ref.curve_numbers(hz, item)["seat_rms_db"] for side, item in seats.items()}
    figures = _figures(_with_low(saved, _curves()))
    assert figures["low_ripple"] == (f"{sum(own.values()) / 2:.1f} dB", "30–300 Hz · 不計分",
                                     {side: f"{value:.1f} dB" for side, value in own.items()})
    assert figures["seats"] == (f"{sum(spread.values()) / 2:.1f} dB", "主位與周圍 6 點",
                                {side: f"{value:.1f} dB" for side, value in spread.items()})
    assert len(set(figures["low_ripple"][2].values())) == 2  # 左右不同，分得出「兩支都印同一支」


def test_placement_rows_of_an_old_search_keep_the_stored_numbers(saved: SchemeResult) -> None:
    """02 搜尋列表直接讀存檔、不重新量：舊搜尋照印存下的舊數字（兩支取較差），不空掉也不改寫。"""
    old = _v1(saved)
    speakers = json.loads(V1.read_text(encoding="utf-8"))["payload"]["evaluation"]["speakers"]
    want = tuple(max(item["payload"][name] for item in speakers) for name in ("own_line_ripple_rms_db", "seat_robustness_rms_db"))
    assert _low_frequency(old.model_dump(mode="json")) == want


def test_report_of_an_old_search_prints_and_says_it_is_not_reranked(saved: SchemeResult, tmp_path: Path) -> None:
    """改尺前開的搜尋：報告頁整份照印，講明評分設定變了、不重排，不拿舊的兩項分冒充新尺。"""
    for name, result, reranked in (("new", saved, True), ("old", _v1(saved), False)):
        store, path = _store_with_scored_baseline(result, tmp_path / name)
        text = render_text(build_report(store, quality_targets_path=path, run_date=REPORT_DATE))
        assert ("評分設定跟搜尋快照不同，這份報告不重排" not in text) is reranked
        assert ("原方案低頻頻響：" in text) is reranked
        assert "排名失敗" not in text


def test_an_old_result_shown_as_stored_still_opens(saved: SchemeResult) -> None:
    """物理過期、現在重新量不了、只能照存檔顯示的舊檔：低頻頻響那一類拿掉並講明，其餘照樣排得出來，不整頁打不開。"""
    old = _v1(saved)
    shown, note = _shown_as_stored(old.model_dump(mode="json"), old.candidate, TARGETS)
    assert {item.category for item in old.candidate.evaluations} - {item.category for item in shown.candidate.evaluations} == {LF}
    assert note.endswith("這幾類現在的評分不認得，先不顯示：低頻頻響")
    assert build_result_view(shown, quality_targets_path=TARGETS).ranking_status == "rankable"
    figures = _figures(shown)
    assert {figures[key][0] for key in ("low_frequency", "left_right", "low_ripple")} == {"量不到"}


# ---- 左右差改成先平滑再相減之前存下的檔（#2161） ----

def _unsmoothed(result: SchemeResult) -> SchemeResult:
    old = CategoryEvaluation.model_validate(json.loads(UNSMOOTHED.read_text(encoding="utf-8"))["category"])
    assert isinstance(old.payload, LowFrequencyResponsePayload) and old.candidate_id == result.scheme.scheme_id
    assert old.payload.evaluation.evaluator_version == "aosr.scoring.low_frequency_three_axis.v1"
    assert old.payload.score_version == "aosr.scoring.low_frequency_three_axis_score.v1"
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(
        old if item.category is LF else item for item in result.candidate.evaluations)})})


def test_a_result_with_the_unsmoothed_difference_reads_back_and_is_remeasured(saved: SchemeResult, tmp_path: Path) -> None:
    """整份嚴格讀得回（搜尋報告、分區頁都這樣讀）；打開結果頁時用現在的量法重新量，存檔那一份留著查證。"""
    old = _unsmoothed(saved)
    assert SchemeResult.model_validate_json(old.model_dump_json()) == old
    loaded = _load(_write(tmp_path / "old.json", old), TARGETS, saved)
    assert loaded.standing is ResultStanding.REMEASURED
    assert loaded.stored_candidate == old.candidate and _low(loaded.result) == _low(saved)


def test_the_unsmoothed_difference_is_never_ranked_with_the_new_ruler(saved: SchemeResult) -> None:
    """頻段、平滑、權重一格都沒變，只有左右差的量法變了：照樣不准混排，02 的三項拆項也不拿它合成。"""
    old = _unsmoothed(saved)
    assert _low(old).settings_fingerprint != _low(saved).settings_fingerprint
    with pytest.raises(ValueError, match="舊版"):
        rank_candidates([old.candidate], _registry(), _context(saved))
    assert three_axes(saved.candidate, PURPOSE)["state"] == "scored"
    assert three_axes(old.candidate, PURPOSE) == {"state": "none", "reason": OTHER_MEASURE}


def test_the_result_list_marks_the_unsmoothed_difference_as_changed(saved: SchemeResult, tmp_path: Path) -> None:
    path = _write(tmp_path / ("0" * 32 + ".json"), _unsmoothed(saved))
    row, = ResultList(saved.physics_identity, TARGETS).list([path], lambda _: ResultStatus("done"))
    assert row.registry_text.startswith("改過")


def test_each_version_says_how_its_left_right_difference_was_made(saved: SchemeResult) -> None:
    """現在的印「平滑後左右相減」；照存檔印舊的，不准冒充平滑過。"""
    now, before = low_frequency_response_lines(_low(saved)), low_frequency_response_lines(_low(_unsmoothed(saved)))
    assert [line for line in now if line.startswith("中低頻左右差")][0].endswith("（平滑後左右相減）")
    assert [line for line in before if line.startswith("中低頻左右差")][0].endswith("dB（左右相減）")


def test_payload_versions_must_agree_with_each_other(saved: SchemeResult) -> None:
    """量測寫一版、分數寫另一版：拒收，不猜是哪一把尺。"""
    payload = _low(saved).payload
    assert isinstance(payload, LowFrequencyResponsePayload)
    document = payload.model_dump(mode="json") | {"score_version": "aosr.scoring.low_frequency_three_axis_score.v1"}
    with pytest.raises(ValueError, match="版本"):
        LowFrequencyResponsePayload.model_validate_json(json.dumps(document))


# ---- 04 的推薦卡：原搜尋的名次不准配現在的分數（#2161 審查第一輪） ----

HOLE, WIDE = 0, 1  # 試算 0 只有右邊 160 Hz 附近一個頻點的深洞；試算 1 右邊整段小 0.7 dB


def _refined(number: int, search_id: str, monkeypatch: pytest.MonkeyPatch) -> SchemeResult:
    """一組細算過的擺位：低頻能量是編的，其餘照控制組算。"""
    scheme = stage.scheme().model_copy(update={"scheme_id": refine_scheme_id(search_id, number)})

    def energies(*, frequencies_hz: tuple[float, ...], sources: dict[str, object], receivers: dict[str, object],
                 **_rest: object) -> dict[tuple[str, str], tuple[float, ...]]:
        hole = min(frequencies_hz, key=lambda hz: abs(hz - 160.0))
        drop = {hz: (-15.0 if hz == hole else 0.0) if number == HOLE else -0.7 for hz in frequencies_hz}
        return {(source, seat): tuple(1e-4 * 10.0 ** ((0.0 if source == "left" else drop[hz]) / 10.0) for hz in frequencies_hz)
                for source in sources for seat in receivers}

    monkeypatch.setattr(pipeline, "_many_fem", energies)
    return pipeline._run_control(scheme).model_copy(update={"origin": search_origin(search_id, number)})


def _as_unsmoothed(result: SchemeResult) -> SchemeResult:
    """同一份聲壓照 #2161 之前的量法記：左右差沒平滑直接相減，其餘各項兩版逐位相同；設定指紋用那一版實跑存下的。"""
    old = json.loads(UNSMOOTHED.read_text(encoding="utf-8"))["category"]
    low = _low(result)
    assert isinstance(low.payload, LowFrequencyResponsePayload) and low.payload.evaluation.payload is not None
    evaluation, primary = low.payload.evaluation, {}
    for pair in result.pairs:
        if pair.receiver_id == result.scheme.receiver_set.primary.receiver_id:
            assert pair.report.points is not None
            points = [point for point in pair.report.points if point.fem_energy is not None and point.frequency_hz <= 300.0]
            primary[pair.role] = np.array([10.0 * math.log10(point.fem_energy or 0.0) for point in points])
            hz = np.array([point.frequency_hz for point in points])
    raw = ref.band_rms(hz, primary["left"] - primary["right"], ref.MID)
    smoothed = ref.band_rms(hz, ref.slow_trimmed(hz, primary["left"]) - ref.slow_trimmed(hz, primary["right"]), ref.MID)
    assert evaluation.payload is not None and evaluation.payload.lr_diff_rms_mid_db is not None
    assert abs(evaluation.payload.lr_diff_rms_mid_db - smoothed) < 1e-9  # 拿的就是產品量的那兩條線
    before = evaluation.model_copy(update={"evaluator_version": "aosr.scoring.low_frequency_three_axis.v1",
        "payload": evaluation.payload.model_copy(update={"lr_diff_rms_mid_db": raw})})
    payload = low.payload.model_copy(update={"evaluation": before, "settings_fingerprint": old["settings_fingerprint"],
                                             "score_version": "aosr.scoring.low_frequency_three_axis_score.v1"})
    changed = CategoryEvaluation.model_validate(low.model_copy(update={"payload": payload,
        "settings_fingerprint": old["settings_fingerprint"], "raw_quantities": tuple(
            item.model_copy(update={"value": raw}) if item.name == "lr_diff_rms_mid_db" else item
            for item in low.raw_quantities)}).model_dump())
    return _with_category(result, changed)


def _with_category(result: SchemeResult, low: CategoryEvaluation) -> SchemeResult:
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(
        low if item.category is LF else item for item in result.candidate.evaluations)})})


def _sum3(result: SchemeResult) -> float:
    payload = _low(result).payload
    assert isinstance(payload, LowFrequencyResponsePayload)
    found = recompute_stored_score(payload.evaluation, three_axis_settings(_registry(), PURPOSE)).sum3
    assert found is not None
    return found


@pytest.fixture(scope="module")
def two_refined() -> tuple[str, tuple[SchemeResult, SchemeResult]]:
    search_id = "5" * 32
    with pytest.MonkeyPatch.context() as patch:
        return search_id, (_refined(HOLE, search_id, patch), _refined(WIDE, search_id, patch))


def _searched(data_dir: Path, search_id: str, results: tuple[SchemeResult, SchemeResult],
              totals: tuple[float, float], monkeypatch: pytest.MonkeyPatch) -> None:
    """一場細算過兩組的擺位搜尋：表頭、方案、結果檔與細算帳都用產品自己的寫法。"""
    first = results[0]
    with monkeypatch.context() as patch:
        patch.setattr(uuid, "uuid4", lambda: uuid.UUID(hex=search_id))
        store = SearchStore.create(data_dir / "searches", project=stage.scheme(),
            settings=SearchSettings.model_validate(settings_document() | {"purpose": first.scheme.purpose}),
            identity=SearchIdentity(first.physics_identity, first.program_fingerprint, first.purpose_settings),
            versions={"python": "3.12", "optuna": "test", "numpy": "test"})
    assert store.search_id == search_id
    store.ensure_refine_dir()
    ledger = RefineLedger.create(store.refine_ledger_path, header_for(store))
    for number, (result, total) in enumerate(zip(results, totals, strict=True)):
        path = _write(store.refine_result_path(number), result)
        store.scheme_path_for(path).write_text(result.scheme.model_dump_json(), encoding="utf-8")
        ledger.append(RefineRow(round=1, trial_number=number, result_file=refine_result_name(number), outcome="scored",
                                total_cost=total, seconds=1.0))


class _Card(TypedDict):
    label: str
    current: bool
    recommended: bool
    top_score: bool
    note: str
    preview: dict[str, object] | None


class _Choices(TypedDict):
    cards: list[_Card]
    stability_note: str
    notice: NotRequired[str]


def _choice_fields(data_dir: Path, opened: SchemeResult) -> _Choices:
    fields = result_choices.result_summary_fields(
        data_dir, opened, build_result_view(opened, quality_targets_path=TARGETS), _registry())
    return TypeAdapter(_Choices).validate_python(fields["result_choices"])


@pytest.mark.parametrize("stale", [(HOLE,), (WIDE,), (HOLE, WIDE)], ids=["hole-old", "wide-old", "both-old"])
def test_an_old_searchs_winner_is_not_recommended_beside_the_new_score(
        two_refined: tuple[str, tuple[SchemeResult, SchemeResult]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        stale: tuple[int, ...]) -> None:
    """同樣兩組、同樣聲壓，左右差先平滑之後名次倒過來：舊搜尋的第一名不准再標「推薦」「分數最好」，也不講誰扣分多。

    只有一組是舊尺量的也一樣：兩個數字不是同一把尺，帳上的先後就不能用。"""
    search_id, now = two_refined
    old = (_as_unsmoothed(now[HOLE]), _as_unsmoothed(now[WIDE]))
    new_total = {row.candidate_id: row.total_cost for row in rank_candidates(
        [item.candidate for item in now], _registry(), _context(now[0])).rankable}
    totals = [new_total[item.candidate.candidate_id] for item in now]
    table = _registry().purpose(PURPOSE).entry("ranking.category_weights")
    assert isinstance(table, WeightTable)
    weight = next(item.value for item in table.item if item.name == LF.value)
    before = [total + weight * (_sum3(old[n]) - _sum3(now[n])) for n, total in enumerate(totals)]
    assert totals[HOLE] < totals[WIDE] and before[WIDE] < before[HOLE]  # 名次真的倒過來，這一題才有意義
    stored = (old[0] if HOLE in stale else now[0], old[1] if WIDE in stale else now[1])
    _searched(tmp_path, search_id, stored, (before[0], before[1]), monkeypatch)
    for number in stale:  # 打開舊尺那一組；兩組都舊就兩組都打開
        loaded = _load(_write(tmp_path / f"opened-{number}.json", stored[number]), TARGETS, stored[number])
        assert loaded.standing is ResultStanding.REMEASURED
        assert _low(loaded.result) == _low(now[number])  # 主結果照樣用現在的尺重量，看得到
        fields = _choice_fields(tmp_path, loaded.result)
        cards = fields["cards"]
        assert [card["current"] for card in cards].count(True) == 1 and len(cards) == 2
        assert not any(card["recommended"] or card["top_score"] for card in cards)
        said = " ".join([fields["stability_note"], *(card["note"] for card in cards)])
        assert not any(word in said for word in ("推薦", "最高", "最少", "最穩", "優點", "代價", "扣分"))
        assert "低頻評分條件和現在不同" in fields["notice"] and "只供查閱" in fields["notice"]


def _attached(data_dir: Path, search_id: str, points: tuple[SchemeResult, SchemeResult], totals: tuple[float, float]) -> None:
    """做完的 2 公分擺位檢查：移位點檔與摘要用產品自己的格式寫，讀回走 04 真的那條路；每個移位都用同一份合成結果。"""
    store = SearchStore.open(data_dir / "searches" / search_id)
    status = SearchStatus(state="budget_exhausted")
    store.status_path.write_text(status.model_dump_json(), encoding="utf-8")
    fresh, records = fresh_summary(store, status), []
    summary_path(store.path).parent.mkdir(exist_ok=True)
    for number, (result, total) in enumerate(zip(points, totals, strict=True)):
        for shift in SHIFT_NAMES:
            origin = ResultOrigin.model_validate({"kind": "search_placement_shift", "search_id": search_id,
                                                  "trial_number": number, "shift_name": shift})
            path = _write(summary_path(store.path).parent / f"point-{number}-{shift}.json", result.model_copy(update={"origin": origin}))
            records.append(PointRecord.model_validate({"trial_number": number, "shift_name": shift, "outcome": "scored",
                "scheme_hash": scheme_hash(result.scheme), "total_cost": total, "result_file": str(path.relative_to(store.path))}))
    arithmetic = report_arithmetic(fresh.selection.finalists, {number: {
        item.shift_name: item.as_outcome() for item in records if item.trial_number == number} for number in (HOLE, WIDE)})
    write_summary(store.path, fresh.model_copy(update={"state": "done", "completed": True, "points": tuple(records),
        "computed_points": len(records), "total_points": len(records), "arithmetic": arithmetic}))


def test_a_search_on_the_present_ruler_still_recommends(
        two_refined: tuple[str, tuple[SchemeResult, SchemeResult]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """控制組：兩組都是現在的尺，推薦、分數最好、比較句照舊；同尺的 2 公分檢查照舊把最穩的排到最前面。"""
    search_id, now = two_refined
    _searched(tmp_path / "now", search_id, now, (4.0, 5.0), monkeypatch)
    fields = _choice_fields(tmp_path / "now", now[WIDE])
    assert [(card["recommended"], card["top_score"]) for card in fields["cards"]] == [(True, True), (False, False)]
    assert "扣分較多" in fields["cards"][1]["note"] and "notice" not in fields
    assert fields["stability_note"] == "沒有存下可用的 2 公分擺位檢查。"
    blank = _with_category(now[HOLE], CategoryEvaluation.model_validate(_low(now[HOLE]).model_dump() | {
        "state": EvaluationState.UNAVAILABLE, "payload": None, "raw_quantities": (), "reason_codes": (ReasonCode.MISSING_POINTS,)}))
    _searched(tmp_path / "blank", search_id, (blank, now[WIDE]), (4.0, 5.0), monkeypatch)
    assert "notice" not in _choice_fields(tmp_path / "blank", now[WIDE])  # 低頻不可估＝沒有數字，不是舊尺
    _attached(tmp_path / "now", search_id, now, (7.0, 5.5))
    steady = _choice_fields(tmp_path / "now", now[WIDE])
    assert "A 組 最穩" in steady["stability_note"] and "notice" not in steady
    assert [(card["current"], card["recommended"], card["top_score"]) for card in steady["cards"]] == [
        (True, True, False), (False, False, True)]
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path / "now", startup_physics_identity=now[HOLE].physics_identity)
    with TestClient(create_app(settings), base_url="http://localhost") as client:
        _write(tmp_path / "now" / "results" / f"{'b' * 32}.json", now[HOLE])
        assert client.get("/api/results").json()["results"][0]["selected_label"] == "B 組"  # 清單的組名跟頁面照同一份檢查排


@pytest.fixture(scope="module")
def other_weights(two_refined: tuple[str, tuple[SchemeResult, SchemeResult]],
                  tmp_path_factory: pytest.TempPathFactory) -> tuple[SchemeResult, SchemeResult]:
    """同一版算法、同一份聲壓，照中低段權重改過的登記簿重評；用途快照與程式指紋都跟現在相同，只有低頻設定指紋不同。"""
    folder = tmp_path_factory.mktemp("weights")
    other = _rewrite(folder, 'name = "axis_mid"', "value", 3.0)
    first, second = (_load(_write(folder / f"{number}.json", item), other, item).result for number, item in enumerate(two_refined[1]))
    for item, now in zip((first, second), two_refined[1], strict=True):
        assert item.purpose_settings == now.purpose_settings and item.program_fingerprint == now.program_fingerprint
        assert _low(item).settings_fingerprint != _low(now).settings_fingerprint
    return first, second


@pytest.mark.parametrize("swapped", [(HOLE,), (WIDE,), (HOLE, WIDE)], ids=["hole", "wide", "both"])
def test_an_outer_fingerprint_alone_does_not_make_a_card_current(
        two_refined: tuple[str, tuple[SchemeResult, SchemeResult]], other_weights: tuple[SchemeResult, SchemeResult],
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swapped: tuple[int, ...]) -> None:
    """#2161 審查第二輪：類別外層的設定指紋是現在的、低頻資料裡記的還是另一套權重，兩層矛盾就不准推薦。"""
    search_id, now = two_refined
    stored = [_with_category(other_weights[n], _low(other_weights[n]).model_copy(update={
        "settings_fingerprint": _low(now[n]).settings_fingerprint})) if n in swapped else now[n] for n in (HOLE, WIDE)]
    _searched(tmp_path, search_id, (stored[0], stored[1]), (4.0, 5.0), monkeypatch)
    fields = _choice_fields(tmp_path, stored[HOLE])
    assert [(card["recommended"], card["top_score"]) for card in fields["cards"]] == [(False, False)] * 2
    assert "低頻評分條件和現在不同" in fields["notice"]


@pytest.mark.parametrize("kind", ["other-weights", "unsmoothed", "one-point"])
def test_an_attachment_on_another_ruler_never_reorders_present_cards(
        two_refined: tuple[str, tuple[SchemeResult, SchemeResult]], other_weights: tuple[SchemeResult, SchemeResult],
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """#2161 審查第二輪：兩張卡都是現在的尺，2 公分檢查卻是另一把尺算的（只混進一個點也算）：不准照它換推薦、不准講最穩。"""
    search_id, now = two_refined
    _searched(tmp_path, search_id, now, (4.0, 5.0), monkeypatch)
    foreign = other_weights if kind == "other-weights" else (_as_unsmoothed(now[HOLE]), _as_unsmoothed(now[WIDE]))
    _attached(tmp_path, search_id, now if kind == "one-point" else foreign, (7.0, 5.5))
    if kind == "one-point":
        path = summary_path(tmp_path / "searches" / search_id).parent / f"point-{WIDE}-{SHIFT_NAMES[-1]}.json"
        origin = SchemeResult.model_validate_json(path.read_bytes()).origin
        _write(path, foreign[WIDE].model_copy(update={"origin": origin}))
    fields = _choice_fields(tmp_path, now[WIDE])
    assert [(card["current"], card["recommended"], card["top_score"]) for card in fields["cards"]] == [
        (False, True, True), (True, False, False)]
    assert "最穩" not in fields["stability_note"] and "無法確認" in fields["stability_note"]
    assert "2 公分時最差" not in " ".join(card["note"] for card in fields["cards"]) and "notice" not in fields


@pytest.mark.parametrize("field", ["program_fingerprint", "physics_identity"])
def test_a_card_from_another_program_leaves_the_page_and_the_list_readable(
        two_refined: tuple[str, tuple[SchemeResult, SchemeResult]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        field: str) -> None:
    """#2161 審查第二輪：搜尋資料夾裡一組換成別版程式（或別份物理）算的，搜尋端照樣拒收；網頁主結果與清單照樣打得開，
    剩下的組只供查閱，不挑一組來推薦。"""
    search_id, now = two_refined
    _searched(tmp_path, search_id, now, (4.0, 5.0), monkeypatch)
    store, run_id = SearchStore.open(tmp_path / "searches" / search_id), "b" * 32
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, startup_physics_identity=now[HOLE].physics_identity)
    with TestClient(create_app(settings), base_url="http://localhost", raise_server_exceptions=False) as client:
        _write(tmp_path / "results" / f"{run_id}.json", now[HOLE])
        before = client.get(f"/api/results/{run_id}").json()["result_choices"]
        assert [card["recommended"] for card in before["cards"]] == [True, False] and "notice" not in before
        prefix = {"program_fingerprint": "calc-v1:", "physics_identity": "phys-v1:"}[field]
        _write(store.refine_result_path(WIDE), now[WIDE].model_copy(update={field: prefix + "1" * 64}))
        with pytest.raises(IdentityChanged):
            _read_refined(store, WIDE)
        detail, listed = client.get(f"/api/results/{run_id}"), client.get("/api/results")
        assert (detail.status_code, listed.status_code) == (200, 200)
        assert [row["run_id"] for row in listed.json()["results"]] == [run_id]
        choices = detail.json()["result_choices"]
        assert choices["cards"] and not any(card["recommended"] or card["top_score"] for card in choices["cards"])
        assert "只供查閱" in choices["notice"]
