"""結果頁第一層兩格講錯話（逐塊審主線第六步 Astra 高 6-02、6-03）。

6-02：500 Hz 太短、1000 Hz 太長時，殘響卡只說「太短」、數字寫兩帶平均（可能落在目標內），照著減吸音會讓太長那帶更長；
只剩一帶量得到時，那一帶的值還標在「500–1000 Hz」底下。
6-03：切角房最強反射打在斜牆（front_left…）時，反射卡寫成「家具」。
#1843：淘汰（同時缺測也算）時第一句說「沒有超過警戒線的地方」；顫動只有部分頻帶量得到時寫「沒有」；明細的警戒那一節跟它們同一份判斷。
"""
from __future__ import annotations

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.result_summary import NOTHING_OVER, LowFrequencyDetail, ResultSummary, _reflection, build_summary
from aosr.gui.result_view import ResultView, build_result_view
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract import QualityCategory, ReverberationMetric, ReverberationPayload
from aosr.scoring.contract_base import MetricState, ReasonCode
from aosr.scoring.reflections_contract import ReflectionsAndEchoPayload
from tests.engine._gui_best_cases import reevaluated, run_in_page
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


def _summary(changed: SchemeResult) -> tuple[str, ResultSummary]:
    targets = config_path("quality_targets.toml")
    view = build_result_view(changed, quality_targets_path=targets)
    return view.ranking_status, build_summary(changed, view, load_quality_targets(targets))


def test_1843_a_clean_scheme_keeps_the_same_first_sentence(result: SchemeResult) -> None:
    status, summary = _summary(reevaluated(result))
    flutter = summary.figures[-1]
    assert status == "rankable"
    assert summary.issues_text == "沒有超過警戒線的地方"
    assert (flutter.value_text, flutter.detail_text, flutter.verdict) == ("沒有", "", "within")


@pytest.mark.parametrize(("missing", "sentence"), [
    ((), "被淘汰（聲道音量差超線）"), ((125.0,), "被淘汰（聲道音量差超線），有項目還沒評估")])
def test_1843_an_eliminated_scheme_says_so_first(result: SchemeResult, missing: tuple[float, ...], sentence: str) -> None:
    from aosr.reporting.compare import compare_results

    changed = reevaluated(result, mismatch_db=8.0, missing_reverberation=missing)
    ranking = compare_results((changed,), quality_targets=load_quality_targets(config_path("quality_targets.toml")),
                              run_date=changed.run_date)
    # 淘汰優先：缺測留在淘汰那一列，「還沒評估」那一組是空的（#1843 漏讀的就是這裡）。
    assert ranking.not_evaluated == () and bool(ranking.eliminated[0].missing) is bool(missing)
    status, summary = _summary(changed)
    assert status == "eliminated"
    assert summary.issues_text == sentence


def test_1843_flutter_bands_not_judged_are_shown(result: SchemeResult) -> None:
    status, summary = _summary(reevaluated(result, missing_flutter=(1000,)))
    flutter = summary.figures[-1]
    assert status == "rankable"
    assert (flutter.value_text, flutter.detail_text, flutter.verdict) == ("部分未判", "還有 1 個頻帶量不到", "none")
    assert summary.issues_text == "顫動回音還有 1 個頻帶量不到"
    # 每一帶都量不到：卡片照舊「量不到」，第一句也不說沒有超線。
    _, summary = _summary(reevaluated(result, missing_flutter=None))
    flutter = summary.figures[-1]
    assert (flutter.value_text, flutter.detail_text, flutter.verdict) == ("量不到", "", "none")
    assert summary.issues_text == "顫動回音量不到"


@pytest.mark.parametrize("missing", [(), (125.0,)])
def test_1843_a_flutter_alert_keeps_its_walls_and_the_bands_not_judged(
        result: SchemeResult, missing: tuple[float, ...]) -> None:
    """有警報照舊列牆，另有沒判的頻帶一起寫；有類別還沒評的方案也一樣，不能把看得到的警報藏成「部分未判」。"""
    plain = _summary(reevaluated(result, third_octave_t20_s=0.001))[1].figures[-1]
    assert plain.verdict == "above" and plain.detail_text and "量不到" not in plain.detail_text
    status, summary = _summary(reevaluated(result, third_octave_t20_s=0.001, missing_flutter=(1000,),
                                           missing_reverberation=missing))
    flutter = summary.figures[-1]
    assert status == ("not_evaluated" if missing else "rankable")
    assert (flutter.value_text, flutter.verdict) == (plain.value_text, "above")
    assert flutter.detail_text == f"{plain.detail_text}（另有 1 個頻帶量不到）"
    assert f"{plain.value_text}有顫動回音" in summary.issues_text.split("，")


def test_1843_an_unevaluated_scheme_still_shows_the_flutter_bands_not_judged(result: SchemeResult) -> None:
    status, summary = _summary(reevaluated(result, missing_reverberation=(125.0,), missing_flutter=(1000,)))
    assert status == "not_evaluated"
    assert (summary.figures[-1].value_text, summary.figures[-1].detail_text) == ("部分未判", "還有 1 個頻帶量不到")
    assert summary.issues_text == "有項目還沒評估"  # 有別的話要講就不重複，量不到幾帶看那一格


def _headline(summary: ResultSummary, verdicts: tuple[tuple[str, str], ...], total: str = "", wall: str = "",
              ready: bool = True) -> object:
    """有原牆可比時頁面那一句（每一項是類別與改善判定）；``wall`` 是伺服器給的跟原牆比的結論（#2166），``ready`` 給 False 是原牆還沒算完。"""
    rows = [{"category": name, "verdict": verdict} for name, verdict in verdicts]
    return run_in_page(("result_summary.js",), "Object.assign(first, given); return headline();", {
        "view": {"summary": summary.model_dump(mode="json")}, "baseline": {} if ready else None,
        "zones": {"build": {}, "improvement": {"rows": rows, "total_text": total} if ready else None}
        | ({"verdict": {"text": wall}} if wall else {})})


@pytest.mark.parametrize(("verdicts", "clean", "bad"), [
    ((("低頻", "better"), ("殘響", "worse")), "低頻改善，殘響變差。", "被淘汰（聲道音量差超線），低頻改善，殘響變差，有項目還沒評估。"),
    ((("低頻", "same"), ("殘響", "same")), "可比的項目沒有變化，沒有超過警戒線的地方。",
     "被淘汰（聲道音量差超線），可比的項目沒有變化，有項目還沒評估。"),
])
def test_1843_the_sentence_with_an_original_wall_says_eliminated_first(
        result: SchemeResult, verdicts: tuple[tuple[str, str], ...], clean: str, bad: str) -> None:
    """分區方案有原牆可比時第一句改講改善多少，淘汰、還沒評估、顫動沒判一個字都沒帶（#1843）。"""
    assert _headline(_summary(reevaluated(result))[1], verdicts) == clean
    assert _headline(_summary(reevaluated(
        result, mismatch_db=8.0, missing_reverberation=(125.0,), missing_flutter=(1000,)))[1], verdicts) == bad


def test_2163_the_first_sentence_says_the_total_before_the_categories() -> None:
    """各類有好有壞時看不出整體輸贏：總分那一句放在各類前面，只有淘汰排在它前面。"""
    mixed, total = (("低頻", "better"), ("殘響", "worse")), "總分比原牆差 0.63"
    out = "被淘汰（聲道音量差超線）"  # 只考排列，摘要直接給字，不為這一題重評一次
    low = LowFrequencyDetail(figures=(), curves=(), places=(), scored_range_text="")
    clean, eliminated = (ResultSummary(issues_text=text or NOTHING_OVER, figures=(), low_frequency=low,
                                       eliminated_text=text) for text in ("", out))
    assert _headline(clean, mixed, total) == "總分比原牆差 0.63，低頻改善，殘響變差。"
    assert _headline(eliminated, mixed, total) == f"{out}，總分比原牆差 0.63，低頻改善，殘響變差。"


def test_2166_the_first_sentence_is_the_servers_words_then_the_categories() -> None:
    """跟原牆比的結論自己一句、照伺服器的字印在最前面，總分與淘汰都不再講第二次；各類改善接在後面。"""
    mixed, total, out = (("低頻", "better"), ("殘響", "worse")), "總分比原牆差 0.63", "被淘汰（聲道音量差超線）"
    low = LowFrequencyDetail(figures=(), curves=(), places=(), scored_range_text="")
    clean, eliminated = (ResultSummary(issues_text=text or NOTHING_OVER, figures=(), low_frequency=low,
                                       eliminated_text=text) for text in ("", out))
    assert _headline(clean, mixed, total, f"{total}，推薦維持原牆") == f"{total}，推薦維持原牆。低頻改善，殘響變差。"
    assert _headline(eliminated, mixed, "", f"{out}，推薦維持原牆") == f"{out}，推薦維持原牆。低頻改善，殘響變差。"
    waiting = "原牆還在算，先不推薦"
    assert _headline(clean, (), "", waiting, ready=False) == f"{waiting}。{NOTHING_OVER}。"
    # 原牆還沒算完時伺服器還沒重評，淘汰那一段由這一頁自己的摘要接在前面，不能不見。
    assert _headline(eliminated, (), "", waiting, ready=False) == f"{out}，{waiting}。"


@pytest.mark.parametrize(("missing_flutter", "mismatch_db", "missing", "room_t20_s", "sentence"), [
    ((1000,), 0.0, (), 10.0, "顫動回音還有 1 個頻帶量不到"),
    ((1000,), 8.0, (), 10.0, "被淘汰（聲道音量差超線）"),
    ((1000,), 8.0, (125.0,), 10.0, "被淘汰（聲道音量差超線），有項目還沒評估"),
    ((1000,), 0.0, (), 0.001, "3 對牆有顫動回音"),
    (None, 8.0, (125.0,), 10.0, "被淘汰（聲道音量差超線），有項目還沒評估，顫動回音量不到"),
])
def test_1843_the_first_sentence_counts_unjudged_bands_only_when_nothing_else_to_say(
        result: SchemeResult, missing_flutter: tuple[int, ...] | None, mismatch_db: float, missing: tuple[float, ...],
        room_t20_s: float, sentence: str) -> None:
    """第一句先縮短（Florian 2026-12-24）：有別的話要講就不寫還有幾帶量不到；沒別的話照寫，整個都量不到也照寫。"""
    changed = reevaluated(result, missing_flutter=missing_flutter, mismatch_db=mismatch_db,
                          missing_reverberation=missing, third_octave_t20_s=room_t20_s)
    assert _summary(changed)[1].issues_text == sentence


def test_1843_a_reverberation_problem_is_something_else_to_say(result: SchemeResult) -> None:
    targets = config_path("quality_targets.toml")
    changed = reevaluated(result, missing_flutter=(1000,))
    changed, view = _bands(changed, build_result_view(changed, quality_targets_path=targets),
                           {500.0: (0.9, "above_range"), 1000.0: (0.9, "above_range")})
    assert build_summary(changed, view, load_quality_targets(targets)).issues_text == "殘響太長"


@pytest.mark.parametrize(("rows", "bad", "sentence"), [
    ((("音色平衡", "better"), ("聆聽區穩定性", "better"), ("聲道匹配", "worse")), True,
     "被淘汰（聲道音量差超線），音色平衡、聆聽區穩定性改善，聲道匹配變差，有項目還沒評估。"),
    ((("音色平衡", "better"), ("聲道匹配", "worse")), False, "音色平衡改善，聲道匹配變差。"),
    ((("音色平衡", "same"), ("聲道匹配", "same")), False, "可比的項目沒有變化，顫動回音還有 1 個頻帶量不到。"),
])
def test_1843_the_sentence_with_an_original_wall_is_short_too(
        result: SchemeResult, rows: tuple[tuple[str, str], ...], bad: bool, sentence: str) -> None:
    """哪幾項改善或變差也算有別的話；可比的都沒變化就要把還有幾帶量不到講出來。"""
    changed = reevaluated(result, missing_flutter=(1000,), mismatch_db=8.0 if bad else 0.0,
                          missing_reverberation=(125.0,) if bad else ())
    assert _headline(_summary(changed)[1], rows) == sentence


def test_1843_an_unusable_reflection_category_says_flutter_is_not_measurable(result: SchemeResult) -> None:
    """反射整類不可估（有那一類、沒有內容）又不擋排名時，第一句照說「沒有超過警戒線的地方」（#1843 審查第 1 輪）。"""
    changed = reevaluated(result, reflections_usable=False)
    evaluation = next(item for item in changed.candidate.evaluations
                      if item.category is QualityCategory.REFLECTIONS_AND_ECHO)
    assert evaluation.payload is None and evaluation.reason_codes
    status, summary = _summary(changed)
    assert status == "rankable"
    assert (summary.figures[-1].value_text, summary.figures[-1].verdict) == ("量不到", "none")
    assert summary.issues_text == "顫動回音量不到"
    assert _headline(summary, (("低頻", "same"), ("殘響", "same"))) == "可比的項目沒有變化，顫動回音量不到。"
    assert _headline(summary, (("低頻", "better"), ("殘響", "worse"))) == "低頻改善，殘響變差，顫動回音量不到。"


def _alert_texts(changed: SchemeResult) -> list[str]:
    """全部明細「警戒明細」那一節頁面真的寫出來的字，照順序。"""
    view = build_result_view(changed, quality_targets_path=config_path("quality_targets.toml"))
    texts = run_in_page(("frequency_chart.js", "result_summary.js", "results.js"), """
        const texts = [];
        document.createElement = () => ({append() {}, set textContent(value) { texts.push(value); }});
        view = given; drawAlerts(); return texts;""", view.model_dump(mode="json"))
    assert isinstance(texts, list)
    return texts


@pytest.mark.parametrize("missing", [(), (1000,)])
def test_1843_the_details_of_an_unevaluated_scheme_list_the_same_walls(
        result: SchemeResult, missing: tuple[int, ...]) -> None:
    """還沒評完、已知有顫動警報：第一句與顫動那一格列得出牆，明細卻寫「沒有警戒」（#1843 審查第 1 輪）。"""
    changed = reevaluated(result, missing_reverberation=(125.0,), third_octave_t20_s=0.001, missing_flutter=missing)
    finished = reevaluated(result, third_octave_t20_s=0.001, missing_flutter=missing)
    status, summary = _summary(changed)
    texts = _alert_texts(changed)
    assert status == "not_evaluated"
    assert "沒有警戒" not in texts and texts == _alert_texts(finished)
    targets = config_path("quality_targets.toml")
    groups = build_result_view(changed, quality_targets_path=targets).flutter_groups
    assert summary.figures[-1].value_text == f"{len(groups)} 對牆" and groups
    assert all(group.heading_text in texts for group in groups)
    assert ("顫動回音還有 1 個頻帶量不到" in texts) is bool(missing)


@pytest.mark.parametrize(("missing_reverberation", "missing_flutter", "usable", "words"), [
    ((), (), True, "沒有警戒"),
    ((125.0,), (), True, "沒有警戒"),
    ((), (1000,), True, "顫動回音還有 1 個頻帶量不到，其餘沒有警戒"),
    ((125.0,), (1000,), True, "顫動回音還有 1 個頻帶量不到，其餘沒有警戒"),
    ((), None, True, "顫動回音量不到，其餘沒有警戒"),
    ((), (), False, "顫動回音量不到，其餘沒有警戒"),
])
def test_1843_the_details_say_which_flutter_bands_were_not_judged(
        result: SchemeResult, missing_reverberation: tuple[float, ...], missing_flutter: tuple[int, ...] | None,
        usable: bool, words: str) -> None:
    assert _alert_texts(reevaluated(result, missing_reverberation=missing_reverberation, missing_flutter=missing_flutter,
                                    reflections_usable=usable)) == [words]


def test_1843_many_elimination_reasons_stay_short() -> None:
    from aosr.gui.result_summary import _eliminated_text
    from aosr.scoring.category_registry import EliminationReason

    level, ripple = (EliminationReason.CHANNEL_MATCHING_LEVEL_WORST_BEYOND_LIMIT,
                     EliminationReason.CHANNEL_MATCHING_RIPPLE_WORST_BEYOND_LIMIT)
    assert _eliminated_text((level,)) == "被淘汰（聲道音量差超線）"
    assert _eliminated_text((ripple, level)) == "被淘汰（聲道起伏差超線等 2 項）"
    assert _eliminated_text(()) == ""
