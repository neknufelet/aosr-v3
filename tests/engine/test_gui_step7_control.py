"""動刀前在乾淨 bbc7d17075010a846956003691efe9eac34bfa5c 錄無家具控制組。

2026-10-08 用 uv run --no-sync python，_control_result('wall-1'／'wall-2')；
只將求解計時四格固定為 0，再 build_result_view 與 test_gui_compare_view._view。
model_dump(mode='json') 用 ensure_ascii=False、sort_keys=True、separators=(',', ':')
序列化後 SHA-256。完整原始 JSON 留在本次 /tmp 暫存目錄。
新顯示欄位與共用標籤表新增的名稱從對照投影排除；第 5 步指定的三句能力說明依下列對照還原，
其餘原欄位逐位守住；動刀前的整份雜湊與既有考卷答案當時沒有改。
第五步改用原投影文字骨架與逐格③級（相對 5e-13／絕對 5e-12）答案，不宣稱跨處理器逐位。
錄製 HEAD 5339182ca3fd1831a684a19ab5c03462eb5b7e1f：工作區 785-tolerance-step5/evidence（repo 外）的錄製腳本；
整份舊雜湊同跑核過後拿掉。新答案住 _gui_step7_answers.py。投影與原本排序序列化方式不變。
機器相關：categories 的 cost 經評分 numpy.log2 等陣列操作；listening_area.pairs.value 經同族評分；
frequency_responses.points.level_db、frequency_plot_data 非軸列、overlay.series.levels_db
承接 Paris 節點影響的交接總能量，另經 display.level_db 的 math.log10；整題照紙「為什麼」③那一列歸評分層，③級。
無關：frequency_hz／center_frequency_hz／frequency_plot_data 軸列是輸入軸；timings 固定零；
listening_area.pairs.limit 是登記簿輸入，全部留骨架。所有顯示的四捨五入字串逐字。
剛好落在進位邊界時顯示字串可能翻位，這個風險仍在。rank_margin 同跑另守兩候選總代價差。
"""
from __future__ import annotations

import json
import re
from functools import cache

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gui.result_view import build_result_view
from aosr.reporting.result import SchemeResult, Timings
from aosr.reporting.calculation_fingerprint import short_fingerprint
from aosr.reporting.physics_identity import physics_identity_parts
from aosr.reporting.compare import compare_results
from tests.engine._cross_cpu_tolerance import SCORING_ABS, SCORING_REL
from tests.engine._gui_step7_answers import ANSWERS
from tests.engine._json_control import assert_json_control
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_gui_compare_view import _view
from tests.engine.test_scheme_pipeline import shared_control_result


NEW_FIELDS = {"furniture", "furniture_reason", "furniture_notes", "furniture_flutter_text",
              "frequency_note", "ranking_approximation_text", "surface_text", "coverage_text",
              "validation_text", "a_state_text", "b_state_text", "overlay_note", "no_changes_text",
              "speaker_setup_line", "ideal_source_note", "room_line", "level_db_raw", "display_name", "vpr_text"}
# 三項低頻尺的七個細項與「要左右各一支」（#1986）。
THREE_AXIS_LABELS = {"wide_dip_rms_low_db", "raw_peak_rms_low_db", "bass_deficit_db", "wide_dip_rms_mid_db",
                     "raw_peak_rms_mid_db", "lr_diff_rms_mid_db", "seat_rms_db", "speaker_pair_required"}
NEW_LABELS = {"direction_zones", "ranking", "own_line_ripple_rms_db", "seat_robustness_rms_db"} | THREE_AXIS_LABELS

# 原答案在「非長方形房間」後面還有一行；那一行改寫成「牆面局部分區」之後又因方案入口收分區、搬出 not_modeled（只剩命令列不收）。
REMOVED_CAPABILITY_TEXT = ("非長方形房間", "隨頻率改變的牆面材料（這一版每面一個與頻率無關的阻抗）")
CAPABILITY_TEXT_CHANGES = {
    '桌面、沙發、天雲都不進有限元素網格；家具吸音只以整件吸音量計入整房殘響與交接頻率、不分位置；家具反射相位假設為零': '家具、桌面、沙發等大型物件（房間是空的六面盒）',
    '家具只算一次反射；家具與牆的混合反射未納入': '家具與桌面的反射',
}


# #1134 畫面上的牆名跟著方案排前後左右；這兩份控制組是參考房擺法（喇叭靠 x0、主位面向 x0），換回座標名再比原答案。
WALL_NAME_CHANGES = {"前牆": "x 起點牆", "後牆": "x 終點牆", "左牆": "y 起點牆", "右牆": "y 終點牆"}


def _old_wall_names(text: str) -> str:
    return re.sub("|".join(WALL_NAME_CHANGES), lambda match: WALL_NAME_CHANGES[match.group(0)], text)


@cache
def _physics_text_changes() -> dict[str, str]:
    """第八步換物理身分；只還原整格短指紋，原本兩份雜湊照舊。

    題內才量：整輪的 JAX 設定夾具（conftest.py::calculation_environment）晚於收集，匯入時量會跟結果記的身分不同（#309）。
    """
    identity = physics_identity_parts(capabilities=CAPABILITIES, directivity=DIRECTIVITY).identity
    return {short_fingerprint(identity): "00eca7eaa663"}


def _original_fields(value: object, root: bool = True, labels: bool = False) -> object:
    if isinstance(value, dict) and isinstance(value.get("not_modeled"), list):
        items = list(value["not_modeled"])
        after, removed = REMOVED_CAPABILITY_TEXT
        assert removed not in items
        items.insert(items.index(after) + 1, removed)
        value = value | {"not_modeled": items}
    if isinstance(value, dict):
        # #558 第二段 B 只投影掉低頻新說明；其餘七類每一格與原數值骨架照舊。
        # 新字句、原值與登記簿數字另由 test_low_frequency_response_display 獨立求答案。
        if value.get("category") == "low_frequency_response":
            value = {key: "" if key in {"note", "note_text"} else item for key, item in value.items()}
            # #1986 這一類換了尺、評估器版本跟著換；先認準是現在這一版，再換回原答案那一版，別的版本照樣紅。
            if "evaluator_version" in value:
                assert value["evaluator_version"] == "aosr.scoring.low_frequency_response.v2"
                value["evaluator_version"] = "aosr.scoring.low_frequency_response.v1"
        return {key: _original_fields(item, False, key == "labels") for key, item in value.items()
                if (key not in NEW_FIELDS or key == "furniture" and not root)
                and (not labels or key not in NEW_LABELS)}
    if isinstance(value, list):
        return [_original_fields(item, False) for item in value]
    if not isinstance(value, str):
        return value
    return {**CAPABILITY_TEXT_CHANGES, **_physics_text_changes()}.get(value, _old_wall_names(value))


def rank_margin(results: tuple[SchemeResult, SchemeResult]) -> tuple[float, float]:
    """各候選照正式排名算同跑總代價；分別算也讓同候選重複的突變在差值斷言紅。"""
    targets = load_quality_targets(config_path("quality_targets.toml"))
    totals = tuple(compare_results((result,), quality_targets=targets, run_date=result.run_date).rankable[0].total_cost
                   for result in results)
    return abs(totals[0] - totals[1]), max(SCORING_ABS, SCORING_REL * max(map(abs, totals)))


def test_no_furniture_original_view_json_hashes(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> None:
    def timed(name: str) -> SchemeResult:
        return shared_control_result(tmp_path_factory, worker_id, name).model_copy(
            update={"timings": Timings(solve_s=0, output_s=0, evaluate_s=0, total_s=0)})
    results = (timed("wall-1"), timed("wall-2"))
    gap, tolerance = rank_margin(results)
    assert gap > 1000 * tolerance, "兩候選總代價差沒有遠大於③級容差"
    views = {"result": build_result_view(results[0], quality_targets_path=config_path("quality_targets.toml")),
             "compare": _view(results)}
    for name, view in views.items():
        dumped = view.model_dump(mode="json")
        # 下面比對前會把新標籤投影掉，所以先在這裡確認它們真的送出去、而且有字。
        assert all(dumped["labels"].get(key, "").strip() for key in THREE_AXIS_LABELS), name
        # 看得懂的方案名（#2263）同理：只多這一格，底層代號 scheme_id 照舊在對照裡。
        named = [dumped] if name == "result" else [dumped["a"], dumped["b"]]
        assert [side["display_name"] for side in named] == [side["scheme_id"] for side in named], name
        if name == "compare":
            # 比較頁多的那一格 VPR 提醒（2027-01-01）同理：這兩份都沒貼，送出去就是空字串。
            assert dumped["vpr_text"] == ""
        if name == "result":
            # 結果頁回覆最上層多的警語那一格（#1388）只投影掉這一格；別處冒出同名的鍵照樣讓骨架紅。
            dumped.pop("caveats")
        original = _original_fields(dumped)
        text = json.dumps(original, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        assert_json_control(text, "gui", ANSWERS[name])
