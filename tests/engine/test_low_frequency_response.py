"""#558 第二段 A：漏接低頻、除以二或讀錯能量都要紅；答案獨立從造曲線求。"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualificationEntry, WeightTable, load_quality_targets
from aosr.scoring.contract import QualityCategory
from aosr.scoring.receiver_set import ReceiverPoint, ReceiverRole
from aosr.scoring.stage_one_low_frequency_contract import (
    StageOneLowFrequencyInput, StageOneSeatCurve, StageOneSpeakerCurves,
)
from aosr.scoring.low_frequency_three_axis import evaluate_three_axis, score_three_axis
from aosr.scoring.low_frequency_three_axis_contract import AXIS_COMPONENTS
from aosr.scoring.low_frequency_three_axis_settings import three_axis_settings
from tests.engine import _low_frequency_three_axis_reference as ref
from tests.engine._stage_one_low_frequency_curves import candidate, speaker, DIRECTIONS
from tests.engine._cross_cpu_tolerance import SCORING_ABS, SCORING_REL
from tests.engine._placement import POINT_PLACEMENT
from tests.engine.test_ranking_recost import _PROVENANCE
from tests.engine.test_low_frequency_response_reload import saved as saved
from aosr.reporting.result import SchemeResult

TARGETS = config_path("quality_targets.toml")
PURPOSE = "dedicated_two_channel_listening_room"
# 弄壞的那一點要落在三項低頻尺讀得到的範圍（30 Hz 往下再半個平滑窗以上）；20 幾 Hz 那幾點這把尺不看。
DAMAGED = 30


def test_new_category_is_registered_as_optional() -> None:
    registry = load_quality_targets(TARGETS)
    category = next((item for item in QualityCategory if item.value == "low_frequency_response"), None)
    assert category is not None, "第二階段尚未新增低頻頻響類別"
    optional = registry.purpose(PURPOSE).entry("ranking.optional_categories")
    assert isinstance(optional, QualificationEntry) and isinstance(optional.value, tuple)
    assert category.value in optional.value


@pytest.mark.parametrize("axis", (LowFrequencyAxis.SEARCH_48, LowFrequencyAxis.VERIFICATION))
def test_two_channels_independent_formula_and_three_axis_components(axis: LowFrequencyAxis) -> None:
    from aosr.scoring.low_frequency_response import evaluate_low_frequency_response
    from aosr.scoring.low_frequency_response_cost import cost_evaluation
    registry = load_quality_targets(TARGETS)
    settings = three_axis_settings(registry, PURPOSE)
    frequencies = np.array(low_frequency_axis_frequencies(axis)[0])
    primary = [3 * np.sin(np.log2(frequencies) * 4), 5 * np.cos(np.log2(frequencies) * 3)]
    seats = [{"main": y, **{d: y + (index + 1) * (channel + 1) / 3 for index, d in enumerate(DIRECTIONS)}}
             for channel, y in enumerate(primary)]
    speakers = [speaker(item["main"], {d: item[d] for d in DIRECTIONS}, frequencies=frequencies, speaker_id=name)
                for item, name in zip(seats, ("left", "right"), strict=True)]
    data = candidate(*speakers, axis=axis)
    measured = evaluate_low_frequency_response(data, registry=registry, purpose=PURPOSE,
        scene_fingerprint="a" * 64, placement=POINT_PLACEMENT, provenance=_PROVENANCE)
    costed = cost_evaluation(measured, registry.stage_one(PURPOSE), registry.fingerprint)
    # 答案照決策紙文字逐點硬算（頻段、平滑、截尾、權重都另寫一次），不呼叫產品的量法或合分。
    answers = ref.expected(frequencies, seats)
    expected = answers["sum3"]
    # 六方向固定 dB 偏移；每方向 RMS=|偏移|，六方向平均，再兩聲道等權平均。
    assert answers["seat_rms_db"] == pytest.approx(((1 + 2 + 3 + 4 + 5 + 6) / 6 / 3) * ((1 + 2) / 2))
    assert costed.category_cost is not None
    assert costed.category_cost.value == pytest.approx(expected, rel=SCORING_REL, abs=SCORING_ABS)
    weights = registry.purpose(PURPOSE).entry("ranking.category_weights")
    assert isinstance(weights, WeightTable)
    weight = next(row.value for row in weights.item if row.name == QualityCategory.LOW_FREQUENCY_RESPONSE.value)
    assert weight * costed.category_cost.value == pytest.approx(0.25 * expected, rel=SCORING_REL, abs=SCORING_ABS)
    payload = measured.payload
    from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
    assert isinstance(payload, LowFrequencyResponsePayload)
    first = score_three_axis(payload.evaluation, settings)
    # 分項是未乘權重的代價（原始 dB ÷ 較差參考），乘細項權重與軸權重加總才是類代價；跟別類同一個寫法。
    # 分項答案用上面獨立算的七個細項配登記簿的較差參考，不取被測合分的分項（審查補）。
    assert costed.category_cost.components == pytest.approx(
        {name: answers[name] / settings.target(name).worse_reference
         for names in AXIS_COMPONENTS.values() for name in names}, rel=SCORING_REL, abs=SCORING_ABS)
    assert math.fsum(costed.category_cost.components[name] * settings.weight(name) * settings.axis_weight(axis_name)
                     for axis_name, names in AXIS_COMPONENTS.items() for name in names) == (
        pytest.approx(costed.category_cost.value, rel=SCORING_REL, abs=SCORING_ABS))
    assert first.sum3 is not None
    assert costed.category_cost.value.hex() == first.sum3.hex()
    assert {q.name: q.value for q in costed.raw_quantities} == {
        item.name: item.value_db for item in first.components}


def test_pipeline_produces_low_frequency_without_stage_one_scene_prerequisites() -> None:
    from aosr.scoring.contract import EvaluationState
    from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
    from tests.engine._stage_one_cases import scheme
    from tests.engine.test_scheme_pipeline import _run_control
    item = scheme().model_copy(update={"source_model": "product_default"})
    result = _run_control(item)
    category = next((e for e in result.candidate.evaluations
                     if e.category is QualityCategory.LOW_FREQUENCY_RESPONSE), None)
    assert category is not None, "evaluate_parts 漏接低頻頻響"
    assert category.state is EvaluationState.MEASURED, category.reason_codes
    assert category.reason_codes == ()
    assert category.source_model_fingerprint is None
    assert isinstance(category.payload, LowFrequencyResponsePayload)
    curves: dict[tuple[str, str], tuple[float, ...]] = {}
    frequencies: dict[tuple[str, str], tuple[float, ...]] = {}
    for pair in result.pairs:
        assert pair.report.points is not None
        curves[pair.speaker_id, pair.receiver_id] = tuple(
            p.fem_energy for p in pair.report.points if p.fem_energy is not None)
        frequencies[pair.speaker_id, pair.receiver_id] = tuple(
            p.frequency_hz for p in pair.report.points if p.fem_energy is not None)
    settings = three_axis_settings(load_quality_targets(TARGETS), item.purpose)
    expected = evaluate_three_axis(_expected_input(result, curves, frequencies), settings.measure)
    assert category.payload.evaluation == expected
    first = score_three_axis(expected, settings)
    assert {q.name: q.value for q in category.raw_quantities} == {
        component.name: component.value_db for component in first.components}


def test_low_frequency_cost_flips_ranking_without_affecting_other_costs() -> None:
    from aosr.scoring.low_frequency_response import evaluate_low_frequency_response
    from tests.engine._ranking_fixtures import _candidate, _rank, _registry, _timbre
    registry = _registry()
    old = [_candidate(_timbre(name, tilt=0.5, residual=residual))
           for name, residual in (("a", 1.0), ("b", 2.0))]
    assert [r.candidate_id for r in _rank(*old).rankable] == ["a", "b"]
    # 舊總分甲=1/4=.25、乙=2/4=.5；左右兩支低頻主位平坦、六座固定偏移甲 2 dB、乙 0 dB。
    # 新總分甲=.25+.25*2=.75、乙=.5；翻轉點類權重=(.5-.25)/(2-0)=.125。
    enriched = []
    for base, offset in zip(old, (2.0, 0.0), strict=True):
        y = np.zeros(len(low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH_48)[0]))
        curves = candidate(*(speaker(y, {d: y + offset for d in DIRECTIONS}, speaker_id=side) for side in ("left", "right")))
        curves = curves.model_copy(update={"candidate_id": base.candidate_id})
        lf = evaluate_low_frequency_response(curves, registry=registry, purpose=PURPOSE,
            scene_fingerprint=base.scene_fingerprint, placement=POINT_PLACEMENT, provenance=_PROVENANCE)
        enriched.append(_candidate(*base.evaluations, lf))
    rows = _rank(*enriched, registry=registry).rankable
    assert [r.candidate_id for r in rows] == ["b", "a"]
    assert {r.candidate_id: r.total_cost for r in rows} == pytest.approx(
        {"b": 0.5, "a": 0.75}, rel=SCORING_REL, abs=SCORING_ABS)
    for row in rows:
        timbre, = (c for c in row.categories if c.identity.category is QualityCategory.TIMBRE_BALANCE)
        assert timbre.category_cost == {"a": 0.25, "b": 0.5}[row.candidate_id]


@pytest.mark.parametrize("damage,expected", [(None, None), ("missing_direction", "low_frequency_seat_layout_invalid"),
    ("nonpositive", "non_positive_energy"), ("hole", "missing_declared_point"),
    ("wrong_axis", "frequency_axis_mismatch")])
def test_report_adapter_preserves_unavailable_reasons_and_optional_ranking(
    saved: SchemeResult, damage: str | None, expected: str | None,
) -> None:
    from aosr.reporting.low_frequency_response import evaluate_result_low_frequency
    from aosr.scoring.contract import EvaluationState
    from aosr.scoring.ranking import rank_candidates
    from aosr.scoring.ranking_models import CandidateStatus
    from tests.engine.test_low_frequency_response_reload import _context
    item = saved
    if damage == "missing_direction":
        receiver_points = item.scheme.receiver_set.points[:-1]
        changed = item.scheme.model_copy(update={"receiver_set": item.scheme.receiver_set.model_copy(update={"points": receiver_points})})
        pairs = tuple(p for p in item.pairs if p.receiver_id in {x.receiver_id for x in receiver_points})
        item = item.model_copy(update={"scheme": changed, "pairs": pairs})
    elif damage is not None:
        pair = item.pairs[-1]
        assert pair.report.points is not None
        points = list(pair.report.points)
        point = points[DAMAGED]
        assert 30.0 < point.frequency_hz < 250.0
        update = ({"fem_energy": 0.0} if damage == "nonpositive" else
                  {"fem_energy": None} if damage == "hole" else {"frequency_hz": point.frequency_hz + 0.01})
        points[DAMAGED] = point.model_copy(update=update)
        pair = pair.model_copy(update={"report": pair.report.model_copy(update={"points": tuple(points)})})
        item = item.model_copy(update={"pairs": (*item.pairs[:-1], pair)})
    result = evaluate_result_low_frequency(item, TARGETS, item.candidate.scene_fingerprint)
    if expected is None:
        assert result.state is EvaluationState.MEASURED
    else:
        assert result.state is EvaluationState.UNAVAILABLE
        assert tuple(c.value for c in result.reason_codes) == (expected,)
        assert result.payload is None and not result.raw_quantities
        # 任一支不可估整類不湊數，作為選算類仍可排名、不淘汰。
        candidate_result = item.candidate.model_copy(update={"evaluations": tuple(
            result if e.category is QualityCategory.LOW_FREQUENCY_RESPONSE else e
            for e in item.candidate.evaluations)})
        ranked = rank_candidates([candidate_result], load_quality_targets(TARGETS), _context(item))
        assert ranked.status_of(item.scheme.scheme_id) is CandidateStatus.RANKABLE
        row, = ranked.rankable
        assert QualityCategory.LOW_FREQUENCY_RESPONSE in {u.category for u in row.uncovered}


def _expected_input(item: SchemeResult, curves: dict[tuple[str, str], tuple[float, ...]],
                    frequencies: dict[tuple[str, str], tuple[float, ...]]) -> StageOneLowFrequencyInput:
    receivers = item.scheme.receiver_set

    def seat(speaker: str, point: ReceiverPoint) -> StageOneSeatCurve:
        key = (speaker, point.receiver_id)
        return StageOneSeatCurve(receiver_id=point.receiver_id,
            direction_relative_to_primary=point.direction_relative_to_primary,
            report_id=f"fem-{speaker}-{point.receiver_id}", frequencies_hz=frequencies[key], fem_energy=curves[key])
    return StageOneLowFrequencyInput(candidate_id=item.scheme.scheme_id,
        low_frequency_axis=item.scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH,
        speakers=tuple(StageOneSpeakerCurves(speaker_id=speaker, primary=seat(speaker, receivers.primary),
            surrounding=tuple(seat(speaker, p) for p in receivers.points if p.role is ReceiverRole.SURROUNDING))
            for speaker in item.scheme.speakers))


def test_report_adapter_maps_every_curve_to_its_own_speaker_and_seat(saved: SchemeResult) -> None:
    from aosr.reporting.low_frequency_response import evaluate_result_low_frequency
    from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
    # 控制組左右主位曲線相同、上下對稱：每一對乘一條形狀不同的係數，接反任一對整份評估就不同。
    pairs = []
    for k, pair in enumerate(saved.pairs, start=1):
        assert pair.report.points is not None
        points = tuple(p if p.fem_energy is None else p.model_copy(update={
            "fem_energy": p.fem_energy * (1 + 0.1 * k * (1 + index % 5))})
            for index, p in enumerate(pair.report.points))
        pairs.append(pair.model_copy(update={"report": pair.report.model_copy(update={"points": points})}))
    item = saved.model_copy(update={"pairs": tuple(pairs)})
    # 答案按每一對自己記的喇叭代號與座位代號組，不經聲道角色對照。
    curves: dict[tuple[str, str], tuple[float, ...]] = {}
    frequencies: dict[tuple[str, str], tuple[float, ...]] = {}
    for pair in item.pairs:
        assert pair.report.points is not None
        curves[pair.speaker_id, pair.receiver_id] = tuple(
            p.fem_energy for p in pair.report.points if p.fem_energy is not None)
        frequencies[pair.speaker_id, pair.receiver_id] = tuple(
            p.frequency_hz for p in pair.report.points if p.fem_energy is not None)
    assert all(curves[a] != curves[b] for a, b in itertools.combinations(curves, 2))
    settings = three_axis_settings(load_quality_targets(TARGETS), item.scheme.purpose)
    result = evaluate_result_low_frequency(item, TARGETS, item.candidate.scene_fingerprint)
    assert isinstance(result.payload, LowFrequencyResponsePayload)
    expected = evaluate_three_axis(_expected_input(item, curves, frequencies), settings.measure)
    assert result.payload.evaluation == expected
    # 控制：左右兩支的曲線互換，整份評估必須不同（考卷真的分得出接反）。
    left, right = item.scheme.speakers
    other = {left: right, right: left}
    crossed = evaluate_three_axis(_expected_input(
        item, {(other[s], r): v for (s, r), v in curves.items()}, frequencies), settings.measure)
    assert result.payload.evaluation != crossed


def test_no_low_frequency_difference_keeps_head_control_costs_and_order() -> None:
    from aosr.scoring.ranking import rank_candidates
    from tests.engine.test_low_frequency_response_reload import _context
    from tests.engine.test_scheme_pipeline import _control_result
    # 改動前 HEAD 7d966858 實跑 _control_result + rank_candidates 的逐格原值。
    # 兩座控制組新類不可估，沒有低頻項差異；其他五類每格及名次必須保留。
    # #1984（早期反射時間權重、家用側牆 −6 dB）：只有反射與總代價兩格換新值，換回舊登記簿數字同跑舊值全過；
    # 手算：類代價＝八個分項平均，wall-1 (0.199455＋0.120930＋0.243980)÷8＝0.070546，wall-2 八項和 1.598062÷8＝0.199758。
    expected = {
        "wall-1": (1, 4.168398683985818, {
            "channel_matching": 0.07616984431420677, "listening_area_stability": 0.14832994797740873,
            "reflections_and_echo": 0.0705456643225376, "reverberation": 0.015514454510611286,
            "timbre_balance": 3.8578387728610535}),
        "wall-2": (2, 4.843374144552848, {
            "channel_matching": 0.05175671961131201, "listening_area_stability": 0.14380477030239736,
            "reflections_and_echo": 0.19975771656265126, "reverberation": 0.015514454510611286,
            "timbre_balance": 4.432540483565876})}
    results = [_control_result(name) for name in expected]
    ranked = rank_candidates([x.candidate for x in results], load_quality_targets(TARGETS), _context(results[0]))
    for row in ranked.rankable:
        rank, total, costs = expected[row.candidate_id]
        assert row.rank == rank
        assert row.total_cost == pytest.approx(total, rel=SCORING_REL, abs=SCORING_ABS)
        assert {c.identity.category.value: c.category_cost for c in row.categories} == pytest.approx(
            costs, rel=SCORING_REL, abs=SCORING_ABS)


def test_common_input_rejects_other_seat_beyond_the_six_directions() -> None:
    from aosr.scoring.low_frequency_input import low_frequency_input
    from tests.engine._stage_one_cases import scheme
    item = scheme()
    extra = item.receiver_set.points[-1].model_copy(update={
        "receiver_id": "other", "role": ReceiverRole.OTHER_SEAT, "direction_relative_to_primary": None})
    receivers = item.receiver_set.model_copy(update={"points": (*item.receiver_set.points, extra)})
    axis = LowFrequencyAxis.SEARCH_48
    frequencies = low_frequency_axis_frequencies(axis)[0]
    energies = {(s, p.receiver_id): tuple(1.0 for _ in frequencies)
                for s in item.speakers for p in receivers.points}
    with pytest.raises(ValueError, match="主位|座位"):
        low_frequency_input(candidate_id=item.scheme_id, speaker_ids=tuple(item.speakers), receiver_set=receivers,
            axis=axis, energies=energies, frequency_hex=tuple(float(f).hex() for f in frequencies))
