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
