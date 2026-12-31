"""結果頁的警語登記表（三層的第二層字源）：每個旗標一條、同一件事只一條、今天主表的整句逐字沒變。"""
from __future__ import annotations

import pytest

from aosr.config.paths import config_path
from aosr.gui.caveats import FLAG_CAVEATS, FLAG_TEXTS, KIND_ORDER, RESULT_CAVEATS, result_caveat, result_caveats
from aosr.gui.result_view import build_result_view
from aosr.reporting.result import SchemeResult
from aosr.scoring.contract_base import Flag
from tests.engine.test_scheme_pipeline import shared_control_result


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    return shared_control_result(tmp_path_factory, worker_id, "wall-1")


def test_every_flag_has_exactly_one_entry() -> None:
    assert set(FLAG_CAVEATS) == {flag.value for flag in Flag}


def test_short_lines_are_one_sentence_and_unique() -> None:
    shorts = [item.short for item in (*FLAG_CAVEATS.values(), *RESULT_CAVEATS.values())]
    assert len(shorts) == len(set(shorts))
    assert not [text for text in shorts if any(mark in text for mark in "；。，\n")]


def test_main_table_sentences_did_not_change() -> None:
    # 搬家前 labels.FLAG_TEXTS 的十句，逐字釘死（畫面不變）；不從登記表抄，兩邊一起改也量得出來。
    assert dict(FLAG_TEXTS) == {
        "unvalidated": "有一部分計算尚未驗證",
        "baseline_settings": "用的線是暫定的，尚未正式校準",
        "analytic_directivity_unvalidated": "喇叭指向性用解析近似，尚未獨立驗證",
        "feature_narrower_than_axis": "有峰谷比頻率取樣點的間距還窄",
        "feature_boundary_incomplete": "有峰谷找不到完整邊緣，寬度量不到",
        "feature_too_narrow": "有峰谷窄於設定的最小寬度",
        "data_coverage_short": "資料的頻率範圍不夠寬或中間有缺口",
        "window_only_delay_screen": "反射只看直達音後的時間窗",
        "geometry_material_conservative_screen": "反射用幾何與材料做保守篩選",
        "no_directivity": "沒有喇叭指向資料",
    }


def test_same_flag_in_many_categories_becomes_one_line() -> None:
    items = result_caveats(
        [("timbre_balance", ["unvalidated", "reflection_lateral_above_threshold"]),
         ("reverberation", ["window_only_delay_screen", "unvalidated"]),
         ("channel_matching", ["baseline_settings", "unvalidated"])],
        [result_caveat("vpr_low_frequency", ["timbre_balance"], band="300")])
    assert [item.code for item in items] == [
        "unvalidated", "baseline_settings", "vpr_low_frequency",
        "reflection_lateral_above_threshold", "window_only_delay_screen"]
    assert items[0].categories == ("timbre_balance", "reverberation", "channel_matching")
    assert items[2].short == "VPR 構造在 300 Hz 以下只能參考"


def test_extras_are_merged_and_follow_registry_order() -> None:
    items = result_caveats([], [result_caveat("construction_notes"), result_caveat("ideal_source"),
                                result_caveat("vpr_low_frequency", ["reverberation"], band="300"),
                                result_caveat("construction_notes"),
                                result_caveat("vpr_low_frequency", ["timbre_balance", "reverberation"], band="300")])
    assert [item.code for item in items] == ["ideal_source", "vpr_low_frequency", "construction_notes"]
    assert items[1].categories == ("reverberation", "timbre_balance")
    for pair in ([result_caveat("ideal_source"), result_caveat("ideal_source", ["reverberation"])],
                 [result_caveat("ideal_source", ["reverberation"]), result_caveat("ideal_source")]):
        assert result_caveats([], pair)[0].categories == ()


def test_unknown_flag_is_an_error_not_dropped() -> None:
    with pytest.raises(ValueError, match="not_a_flag"):
        result_caveats([("timbre_balance", ["not_a_flag"])])


def test_result_view_carries_merged_caveats(result: SchemeResult) -> None:
    view = build_result_view(result, quality_targets_path=config_path("quality_targets.toml"))
    codes = [item.code for item in view.caveats]
    assert len(codes) == len(set(codes))
    flagged = {flag for row in view.categories for flag in row.flags}
    assert set(codes) == flagged | {"ideal_source"}
    ranks = [KIND_ORDER.index(item.kind) for item in view.caveats]
    assert ranks == sorted(ranks) and len(set(ranks)) == len(KIND_ORDER)
    unvalidated = next(item for item in view.caveats if item.code == "unvalidated")
    assert unvalidated.categories == tuple(row.category for row in view.categories if "unvalidated" in row.flags)


# #2263 第 10 題：每一份都有的模型與設定假設收在「每次都適用的計算假設」，這一份自己觸發的才算進表頭。
ASSUMPTIONS = {"unvalidated", "baseline_settings", "analytic_directivity_unvalidated", "no_directivity",
               "furniture_model_approximate", "furniture_parallel_flutter_not_assessed", "ideal_source"}


def _every_uncertainty() -> list[dict[str, object]]:
    """登記表裡每一條「不確定」都出一次，照結果頁送出去的樣子。"""
    flags = [code for code, item in FLAG_CAVEATS.items() if item.kind == "uncertainty"]
    extra = [result_caveat(code, band="300", lower="200") for code in RESULT_CAVEATS]
    return [item.model_dump() for item in result_caveats([("timbre_balance", flags)], extra)]


def test_every_uncertainty_sits_in_one_layer_and_none_is_dropped() -> None:
    items = _every_uncertainty()
    assert {str(item["code"]) for item in items} == {
        code for code, entry in (*FLAG_CAVEATS.items(), *RESULT_CAVEATS.items()) if entry.kind == "uncertainty"}
    assert {item["code"] for item in items if item.get("layer") == "assumption"} == ASSUMPTIONS
    assert {item["code"] for item in items if item.get("layer") == "attention"} == {
        "data_coverage_short", "partial_frequency_overlap", "listening_area_peer_group_missing", "crossover_band",
        "feature_narrower_than_axis", "vpr_low_frequency", "komatsu_range", "construction_notes"}


def test_every_uncertainty_says_its_own_reason_impact_and_what_to_do() -> None:
    items = _every_uncertainty()
    for key in ("impact", "advice"):
        texts = [str(item.get(key) or "") for item in items]
        assert all(texts) and len(set(texts)) == len(texts), key
    # 整句由各段帶進來的三條，登記表不自己編原因；其餘每一條都要有。
    assert {item["code"] for item in items if not item.get("why")} == {"vpr_low_frequency", "komatsu_range", "construction_notes"}


def test_findings_and_details_carry_no_layer() -> None:
    items = result_caveats([("timbre_balance", ["reflection_front_above_threshold", "feature_too_narrow"])])
    assert [item.model_dump().get("layer", "沒有這一格") for item in items] == [None, None]


def test_the_full_sentences_are_carried_word_for_word(result: SchemeResult) -> None:
    """理想聲源那一句、VPR 300 Hz 那兩句、小松與牆面材料提醒：點開看到的跟原本各段印的一字不差。"""
    ideal = "未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同"
    view = build_result_view(result, quality_targets_path=config_path("quality_targets.toml"))
    assert view.ideal_source_note == ideal
    codes = {item.code: item.model_dump() for item in view.caveats}
    assert codes["ideal_source"].get("why") == (f"{ideal}。",)
    crossing = [band.center_text for band in view.reverberation.bands if band.schroeder_position == "crossing"]
    if "crossover_band" in codes:
        assert crossing and all(text in "".join(codes["crossover_band"].get("why", ())) for text in crossing)
