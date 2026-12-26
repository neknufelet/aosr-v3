"""#558 第二段 B：顯示答案從原始量與登記簿推，排名除分項展示外逐格不變。"""
from __future__ import annotations

import math
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest
from playwright.sync_api import Browser, Route, expect

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.config.quality_targets import (
    QualityPurpose, QualityTargets, SettingEntry, TargetEntry, WeightTable, load_quality_targets,
)
from aosr.gui.app import GuiHandlers
from aosr.gui.result_view import build_result_view
from aosr.reporting import scheme_cli
from aosr.reporting.compare import compare_results
from aosr.reporting.evaluation import LoadedResult, ResultStanding
from aosr.reporting.result import SchemeResult
from aosr.scoring import ranking
from aosr.scoring.contract import CategoryEvaluation, EvaluationState, QualityCategory
from aosr.scoring.contract_base import ReasonCode
from aosr.scoring.low_frequency_response import evaluate_low_frequency_response
from aosr.reporting.low_frequency_display import LOW_FREQUENCY_LABELS, low_frequency_response_description
from aosr.scoring.low_frequency_response_contract import LowFrequencyResponsePayload
from aosr.scoring.ranking_models import ComponentLine
from aosr.scoring.stage_one_low_frequency_contract import StageOneSpeakerCurves
from tests.engine._cross_cpu_tolerance import SCORING_ABS, SCORING_REL
from tests.engine._stage_one_low_frequency_curves import (
    DIRECTIONS, candidate, independent_own_line_answer, speaker,
)
from tests.engine.test_gui_browser import RUN_ID, _open, _save, _serve, browser as browser
from tests.engine.test_gui_compare_view import _renamed, _view
from tests.engine.test_low_frequency_response_reload import saved as saved

TARGETS = config_path("quality_targets.toml")
LF = QualityCategory.LOW_FREQUENCY_RESPONSE
PREFIX = "low_frequency_three_axis."
WIDE_DIP_LOW = "wide_dip_rms_low_db"
# 細項代號 → 畫面上的字，照軸分；權重是「細項權重 × 那一軸的權重」，兩張表都直接讀登記簿。
AXES: dict[str, dict[str, str]] = {
    "axis_low": {WIDE_DIP_LOW: "超低頻寬凹洞", "raw_peak_rms_low_db": "超低頻窄峰", "bass_deficit_db": "缺低頻"},
    "axis_mid": {"wide_dip_rms_mid_db": "中低頻寬凹洞", "raw_peak_rms_mid_db": "中低頻窄峰",
                 "lr_diff_rms_mid_db": "中低頻左右差"},
    "axis_seat": {"seat_rms_db": "座位穩定度"}}
NAMES: dict[str, str] = {name: text for items in AXES.values() for name, text in items.items()}
# 最差點照喇叭代號印中文；代號不在表裡就照印代號。
SPEAKER_NAMES: dict[str, str] = {"left": "左聲道喇叭", "right": "右聲道喇叭"}
ZEROS = np.zeros(len(low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH_48)[0]))


def low_frequency(result: SchemeResult) -> CategoryEvaluation:
    return next(item for item in result.candidate.evaluations if item.category is LF)


def measured(result: SchemeResult, *speakers: StageOneSpeakerCurves) -> SchemeResult:
    """換上用造好曲線量出的低頻評估；場景、擺位與出處照抄原評估，其他類不動。"""
    old = low_frequency(result)
    curves = candidate(*speakers, axis=LowFrequencyAxis.SEARCH_48).model_copy(
        update={"candidate_id": result.scheme.scheme_id})
    changed = evaluate_low_frequency_response(curves, registry=load_quality_targets(TARGETS),
        purpose=result.scheme.purpose, scene_fingerprint=old.scene_fingerprint,
        placement=old.placement, provenance=old.provenance)
    return result.model_copy(update={"candidate": result.candidate.model_copy(update={"evaluations": tuple(
        changed if item.category is LF else item for item in result.candidate.evaluations)})})


def _table(section: QualityPurpose, key: str) -> dict[str, float]:
    entry = section.entry(key)
    assert isinstance(entry, WeightTable)
    return {item.name: item.value for item in entry.item}


def _band(section: QualityPurpose, name: str) -> str:
    entry = section.entry(PREFIX + name)
    assert isinstance(entry, SettingEntry) and isinstance(entry.value, tuple)
    low, high = entry.value
    return f"{low:g}～{high:g} Hz"


def expected_description(registry: QualityTargets, purpose: str) -> str:
    """說明句的答案直接讀登記簿那幾格，不呼叫被測的說明函式。"""
    section = registry.stage_one(purpose)
    weight = _table(registry.purpose(purpose), "ranking.category_weights")[LF.value]
    return (f"超低頻 {_band(section, 'low_band_hz')}、中低頻 {_band(section, 'mid_band_hz')}、"
            f"座位穩定度 {_band(section, 'seat_range_hz')}，三項相加、越小越好；"
            f"類權重 {weight:g} 是暫定工程選擇，不宣稱聽感校準")


def test_shared_labels_and_description_read_registry(saved: SchemeResult, tmp_path: Path) -> None:
    from tests.engine.test_stage_one_score import _rewrite
    assert {key: LOW_FREQUENCY_LABELS[key] for key in NAMES} == NAMES
    paths = (TARGETS, _rewrite(tmp_path, f'key = "{PREFIX}seat_range_hz"', "value", [35.0, 240.0]))
    registries = [load_quality_targets(path) for path in paths]
    original = registries[0]
    purpose = original.purpose(saved.scheme.purpose)
    table = purpose.entry("ranking.category_weights")
    assert isinstance(table, WeightTable)
    changed_table = table.model_copy(update={"item": tuple(item.model_copy(update={"value": 0.375})
        if item.name == LF.value else item for item in table.item)})
    changed_purpose = purpose.model_copy(update={"weight": tuple(changed_table if item.key == table.key else item
        for item in purpose.weight)})
    registries.append(original.model_copy(update={"purposes": (changed_purpose,)}))
    for registry in registries:
        assert low_frequency_response_description(registry, saved.scheme.purpose) == expected_description(
            registry, saved.scheme.purpose)


@pytest.mark.parametrize("own_weight", (None, 2.0), ids=("registry", "own-weight-2"))
def test_component_values_weights_and_unchanged_ranking(saved: SchemeResult, monkeypatch: pytest.MonkeyPatch,
                                                         tmp_path: Path, own_weight: float | None) -> None:
    from tests.engine.test_stage_one_score import _rewrite
    path = TARGETS if own_weight is None else _rewrite(tmp_path, f'name = "{WIDE_DIP_LOW}"', "value", own_weight)
    registry = load_quality_targets(path)
    pair = (saved, _renamed(saved, "other"))
    after = compare_results(pair, quality_targets=registry, run_date=saved.run_date)
    section = registry.stage_one(saved.scheme.purpose)
    sums = _table(section, f"{PREFIX}sum3_weights")
    weights = {name: value * sums[axis] for axis in AXES for name, value in _table(section, f"{PREFIX}{axis}_weights").items()}
    assert weights[WIDE_DIP_LOW] == (2.5 if own_weight is None else own_weight)
    references: dict[str, float] = {}
    for name in NAMES:
        entry = section.entry(PREFIX + name)
        assert isinstance(entry, TargetEntry) and entry.cost_shape == "less_is_better" and entry.value == 0.0
        references[name] = entry.worse_reference
    for row in after.rankable:
        line = next(item for item in row.categories if item.identity.category is LF)
        raw = {item.name: item.value for item in line.evaluation.raw_quantities}
        assert {item.name: (item.raw_value, item.raw_unit, item.weight, item.role) for item in line.components} == {
            name: (value, "dB", weights[name], "principal") for name, value in raw.items()}
        # 分項代價未乘權重（原始 dB ÷ 較差參考），乘上權重加總才是類代價；跟別類同一個寫法，權重不是 1 也成立。
        assert {item.name: item.cost for item in line.components} == pytest.approx(
            {name: value / references[name] for name, value in raw.items()}, rel=SCORING_REL, abs=SCORING_ABS)
        assert math.fsum(item.cost * weights[item.name] for item in line.components) == pytest.approx(
            line.category_cost, rel=SCORING_REL, abs=SCORING_ABS)
    original = ranking._component_lines

    def before(evaluation: CategoryEvaluation, purpose: QualityPurpose) -> tuple[ComponentLine, ...]:
        if evaluation.category is not LF:
            return original(evaluation, purpose)
        assert evaluation.category_cost is not None
        return tuple(ComponentLine(name=name, role="reported", raw_value=None, raw_unit="1", cost=value, weight=None)
                     for name, value in sorted(evaluation.category_cost.components.items()))

    with monkeypatch.context() as patch:
        patch.setattr(ranking, "_component_lines", before)
        previous = compare_results(pair, quality_targets=registry, run_date=saved.run_date)
    # 把新增展示欄位還原成改前的通用列，其餘整份排名（含總分、類代價與名次）逐位相同。
    document = after.model_dump(mode="json")
    for row in document["rankable"]:
        for line in row["categories"]:
            if line["identity"]["category"] == LF.value:
                line["components"] = sorted([
                    {**item, "role": "reported", "raw_value": None, "raw_unit": "1", "weight": None}
                    for item in line["components"]], key=lambda item: item["name"])
    assert document == previous.model_dump(mode="json")


def assert_details(text: str, evaluation: CategoryEvaluation) -> None:
    """七個細項各印一次原始 dB，最差的座位指名是哪一支喇叭；最差的座位從存下的逐座位數字另外找。"""
    assert {item.name for item in evaluation.raw_quantities} == set(NAMES)
    for item in evaluation.raw_quantities:
        how = "平滑後左右相減" if item.name == "lr_diff_rms_mid_db" else "逐聲道平均"
        assert f"{NAMES[item.name]} {item.value:.3f} dB（{how}）" in text
    payload = evaluation.payload
    assert isinstance(payload, LowFrequencyResponsePayload) and payload.evaluation.payload is not None
    seats = [seat for curve in payload.evaluation.payload.curves for seat in curve.seats]
    worst = max(seats, key=lambda seat: seat.difference_rms_db)
    assert f"座位差最大 {worst.difference_rms_db:.3f} dB" in text
    assert f"（{SPEAKER_NAMES.get(worst.speaker_id, worst.speaker_id)}）" in text
    assert "寬凹洞最差 " in text and "窄峰最差 " in text
    assert payload.channel_summation_text in text


def test_result_and_comparison_details(saved: SchemeResult) -> None:
    result = build_result_view(saved, quality_targets_path=TARGETS)
    row = next(item for item in result.categories if item.category == LF.value)
    assert row.state_label == "已算代價"
    assert row.cost is not None
    assert_details(row.note, low_frequency(saved))
    description = expected_description(load_quality_targets(TARGETS), saved.scheme.purpose)
    assert row.note.split("\n")[0] == description
    view = _view((saved, _renamed(saved, "other")))
    compared = next(item for item in view.categories if item.category == LF.value)
    assert compared.better == "same" and compared.better_text == "相同"
    for side in (compared.a, compared.b):
        assert_details(side.note, low_frequency(saved))
    assert {line for line in compared.note_text.split("\n") if description in line} == {
        f"A：{description}", f"B：{description}"}


def test_worst_seat_names_the_right_speaker_when_it_is_worse(saved: SchemeResult) -> None:
    # 右聲道六方向偏得比左聲道多，座位差最大那一句就該指右聲道；只造左聲道最差的題分不出「永遠印左」（審查補）。
    changed = measured(saved, speaker(ZEROS, {name: ZEROS + 1.0 for name in DIRECTIONS}, speaker_id="left"),
                       speaker(ZEROS, {name: ZEROS + 6.0 for name in DIRECTIONS}, speaker_id="right"))
    payload = low_frequency(changed).payload
    assert isinstance(payload, LowFrequencyResponsePayload) and payload.evaluation.payload is not None
    assert payload.evaluation.payload.worst_seat.speaker_id == "right"
    row = next(item for item in build_result_view(changed, quality_targets_path=TARGETS).categories
               if item.category == LF.value)
    line, = (item for item in row.note.split("\n") if item.startswith("座位差最大"))
    assert line.startswith("座位差最大 6.000 dB") and line.endswith("（右聲道喇叭）")
    assert_details(row.note, low_frequency(changed))


def test_each_speaker_has_its_own_numbers_on_the_result_page(
        saved: SchemeResult, tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    """各聲道的畫面數字照自己的評估，舊資料只有整體數字時也標明是整體。"""
    from aosr.gui.result_summary import build_summary
    ripple = 3.0 * np.sin(np.arange(len(ZEROS)))
    changed = measured(saved, speaker(ZEROS, {name: ZEROS + 1.0 for name in DIRECTIONS}, speaker_id="left"),
                       speaker(ripple, {name: ripple + 6.0 for name in DIRECTIONS}, speaker_id="right"))
    # 答案另外算：主位起伏是扣掉自己那條直線（30–300 Hz）剩下的均方根，座位差異是造好的固定偏移。
    frequencies = np.asarray(low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH_48)[0])
    ripples = {side: independent_own_line_answer(frequencies, curve, (30.0, 300.0))[0]
               for side, curve in (("left", ZEROS), ("right", ripple))}
    offsets = {"left": 1.0, "right": 6.0}
    roles = {channel.speaker_id: channel.role for channel in changed.scheme.channel_group.channels}
    view = build_result_view(changed, quality_targets_path=TARGETS)
    summary = build_summary(changed, view, load_quality_targets(TARGETS))
    seats, (_, low) = summary.figures[2], summary.low_frequency.figures
    assert low.channels == {roles[key]: f"{value:.1f} dB" for key, value in ripples.items()}
    assert seats.channels == {roles[key]: f"{value:.1f} dB" for key, value in offsets.items()}
    assert len(set(low.channels.values())) == len(set(seats.channels.values())) == 2
    _save(tmp_path, changed)

    def load_current(_self: GuiHandlers, _path: Path, _targets: Path) -> LoadedResult:
        # 保留考卷刻意放進這次結果的逐聲道評估，頁面資料和畫圖仍走正式路徑。
        return LoadedResult(changed, ResultStanding.CURRENT, changed.candidate)

    def remove_channel_figures(route: Route) -> None:
        data = route.fetch().json()
        for figure in (*data["summary"]["figures"], *data["summary"]["low_frequency"]["figures"]):
            if figure["key"] in {"low_ripple", "seats"}:
                figure.pop("channels", None)
        route.fulfill(json=data)

    monkeypatch.setattr(GuiHandlers, "_load_result", load_current)
    with _serve(tmp_path) as base, _open(browser, f"{base}/results/{RUN_ID}") as watched:
        page = watched.page
        tab = page.get_by_role("tab", name="低頻", exact=True)
        tab.click()
        numbers = page.locator("#rs-pane .rs-big")
        expected = {letter: [low.channels[role], seats.channels[role]]
                    for letter, role in (("L", "left"), ("R", "right"))}
        for letter in expected:
            expect(numbers.locator(f'[data-channel="{letter}"] b')).to_have_text(expected[letter])
        for hidden, shown in (("R", "L"), ("L", "R")):
            toggle = page.locator("#result-channels").get_by_role("button", name=hidden, exact=True)
            toggle.click()
            expect(numbers.locator("b")).to_have_text(expected[shown])
            toggle.click()

        page.route(f"**/api/results/{RUN_ID}", remove_channel_figures)
        # 等頁面真的收到改過的那份結果才核畫面；domcontentloaded 回來時它還在路上，機器忙時光等回覆就會用完 expect 的時間（#1952）。
        with page.expect_response(lambda response: urlsplit(response.url).path == f"/api/results/{RUN_ID}"):
            page.reload(wait_until="domcontentloaded")
        expect(tab).to_have_attribute("aria-selected", "true")
        expect(numbers.locator("b")).to_have_text(["量不到"] * 4)
        expect(numbers.locator("small")).to_have_text(
            [f"整體起伏 {low.value_text}", f"整體座位差異 {seats.value_text}"])
        assert watched.page_errors == []


@pytest.mark.parametrize("reason,chinese", [
    (ReasonCode.MISSING_DECLARED_POINT, "低頻軸缺少有限元素點"),
    (ReasonCode.INSUFFICIENT_POINTS, "低頻資料點不足"),
    (ReasonCode.SCORING_RANGE_GAP, "低頻計分範圍有缺段"),
    (ReasonCode.LOW_FREQUENCY_SEAT_LAYOUT_INVALID, "低頻量法需要主位加前後左右上下六方向"),
    (ReasonCode.SPEAKER_PAIR_REQUIRED, "低頻量法需要左右各一支喇叭"),
])
def test_unavailable_reason_visible(saved: SchemeResult, reason: ReasonCode, chinese: str,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    unavailable = low_frequency(saved).model_copy(update={"state": EvaluationState.UNAVAILABLE,
        "payload": None, "raw_quantities": (), "category_cost": None, "reason_codes": (reason,)})
    changed = saved.model_copy(update={"candidate": saved.candidate.model_copy(update={"evaluations": tuple(
        unavailable if item.category is LF else item for item in saved.candidate.evaluations)})})
    row = next(item for item in build_result_view(changed, quality_targets_path=TARGETS).categories
               if item.category == LF.value)
    assert row.state_label == "不可估" and row.cost is None
    assert chinese in row.note and "不可估" in row.note
    compared = next(item for item in _view((changed, _renamed(saved, "other"))).categories
                    if item.category == LF.value)
    assert not compared.better and chinese in compared.note_text
    ranked = compare_results((changed,), quality_targets=load_quality_targets(TARGETS), run_date=saved.run_date)
    scheme_cli._print_result(changed, ranked)
    assert f"不可估：{chinese}" in capsys.readouterr().out


def test_cli_single_and_compare_details(saved: SchemeResult, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    registry = load_quality_targets(TARGETS)
    ranked = compare_results((saved,), quality_targets=registry, run_date=saved.run_date)
    scheme_cli._print_result(saved, ranked)
    text = capsys.readouterr().out
    assert "低頻頻響" in text
    assert_details(text, low_frequency(saved))
    assert expected_description(registry, saved.scheme.purpose) in text
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path, result in zip(paths, (saved, _renamed(saved, "other")), strict=True):
        path.write_text(result.model_dump_json(), encoding="utf-8")
    assert not scheme_cli.main(["compare", *map(str, paths), "--capabilities", str(config_path("capabilities.toml"))])
    text = capsys.readouterr().out
    assert_details(text, low_frequency(saved))
    assert "low_frequency_response |" in text


def test_comparison_uses_same_rule_for_low_frequency_costs_and_split_tables(saved: SchemeResult) -> None:
    # 兩份都用同一條 48 點軸、同兩支喇叭量（存檔那一份是 24 點軸：量法不同就分表，見下面最後一段；第六步 6-01）。
    flat = measured(saved, *(speaker(ZEROS, speaker_id=side) for side in ("left", "right")))
    other = measured(_renamed(saved, "other"),
                     *(speaker(ZEROS, {name: ZEROS + 6.0 for name in DIRECTIONS}, speaker_id=side) for side in ("left", "right")))
    changed = low_frequency(other)
    for pair, better in (((flat, other), "a"), ((other, flat), "b")):
        view = _view(pair)
        row = next(item for item in view.categories if item.category == LF.value)
        assert row.better == better
        assert_details(row.b.note if better == "a" else row.a.note, changed)
        # 合起來的說明欄：A 那段是第一份、B 那段是第二份；兩份數字不同，前綴對調就會紅（審查補）。
        a_part, b_part = row.note_text.split("\nB：")
        assert a_part.startswith("A：")
        assert_details(a_part, low_frequency(pair[0]))
        assert_details(b_part, low_frequency(pair[1]))
    versioned = changed.model_copy(update={"evaluator_version": changed.evaluator_version + ".other"})
    split = other.model_copy(update={"candidate": other.candidate.model_copy(update={"evaluations": tuple(
        versioned if item.category is LF else item for item in other.candidate.evaluations)})})
    view = _view((flat, split))
    row = next(item for item in view.categories if item.category == LF.value)
    assert not view.table.same_table
    assert not row.better and "評分條件不同" in row.comparison_text
    # 每八度 24 點（存檔那一份）對 48 點：量法不同，不准直接比（修前同一把尺，6-01）。
    view = _view((saved, other))
    row = next(item for item in view.categories if item.category == LF.value)
    assert not view.table.same_table
    assert not row.better and "評分條件不同" in row.comparison_text


def test_capability_description_and_outputs_include_low_frequency() -> None:
    from aosr.config.capabilities import load_capabilities
    entry = load_capabilities(config_path("capabilities.toml")).for_entry("scheme_pipeline")
    assert "六類評估（音色、聆聽區、反射、殘響、左右匹配、低頻頻響）" in entry.note
    expected = {QualityCategory.TIMBRE_BALANCE.value, QualityCategory.LISTENING_AREA_STABILITY.value,
        QualityCategory.REFLECTIONS_AND_ECHO.value, QualityCategory.REVERBERATION.value,
        QualityCategory.CHANNEL_MATCHING.value, LF.value}
    for row in entry.capability:
        assert set(row.outputs) == expected
        assert row.status == "experimental"
        assert "低頻拖尾不計分" in row.note
        assert "低頻頻響沿用第一階段量法與合分，以暫定類權重參與第二階段" in row.note


def test_missing_raw_quantity_leaves_the_component_raw_value_blank(saved: SchemeResult) -> None:
    # 原始量缺一項時分項列留空，不讓展示欄擋住整次排名；類代價照三項低頻尺合分（審查補）。
    evaluation = low_frequency(saved)
    partial = evaluation.model_copy(update={"raw_quantities": tuple(
        item for item in evaluation.raw_quantities if item.name == WIDE_DIP_LOW)})
    changed = saved.model_copy(update={"candidate": saved.candidate.model_copy(update={"evaluations": tuple(
        partial if item.category is LF else item for item in saved.candidate.evaluations)})})
    registry = load_quality_targets(TARGETS)
    full, cut = (next(line for line in compare_results((result,), quality_targets=registry,
                                                       run_date=saved.run_date).rankable[0].categories
                      if line.identity.category is LF) for result in (saved, changed))
    assert cut.category_cost == full.category_cost
    assert {item.name: item.raw_value for item in cut.components} == {
        **dict.fromkeys(NAMES),
        WIDE_DIP_LOW: next(item.value for item in evaluation.raw_quantities if item.name == WIDE_DIP_LOW)}
