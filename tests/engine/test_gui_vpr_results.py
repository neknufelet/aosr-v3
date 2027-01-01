"""結果頁標「含 300 Hz 以下」（#1208 第 2 支）函式層考卷：存的方案裡有「鋼板直接貼在棉上」的構造時，結果頁回覆多一格
（表上方那一句、為什麼、小標籤的字、要標的類別）；沒有時回覆跟原來一樣、不讀界線。

資料全是考卷自己的：結果是分區結果頁考卷那一份真算的小房間（``_zone_result_cases.real_design``，同一次 pytest 只算一次），
各題只把存的方案換成帶這類構造的版本再排字（結果頁排字不重算）；構造用 ``_bonded_backing_cases`` 的原始欄位。
"""
from __future__ import annotations

from datetime import date
from math import sqrt
from pathlib import Path
from typing import cast

import pytest

from aosr.config.frequency_axis import LATE_DECAY_FREQUENCIES_HZ
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityTargets, SettingEntry, load_quality_targets
from aosr.gui import reference_only
from aosr.gui.app import STATIC
from aosr.gui.compare_view import build_compare_view, summary_csv
from aosr.gui.result_view import ResultView, build_result_view
from aosr.reporting import evaluation as reporting_evaluation
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.scoring import channel_matching_settings, low_frequency_three_axis_settings, reflections, reverberation_cost, timbre
from aosr.scoring.contract import QualityCategory, TimbrePayload
from aosr.scoring.listening_area_cost import cost_listening_area_evaluation
from aosr.scoring.timbre_cost import cost_timbre_evaluation
from tests.engine._gui_best_cases import run_in_page
from tests.engine._bonded_backing_cases import BONDED_VPR, MELAMINE_50, MELAMINE_BONDED, STEEL_1MM
from tests.engine import _frequency_split_control as curves
from tests.engine._registry_text import purpose_count
from tests.engine._zone_result_cases import real_design

Doc = dict[str, object]
TARGETS = config_path("quality_targets.toml")
PURPOSE = "dedicated_two_channel_listening_room"
# 預期被標的五類（寫死，不拿規則跟自己比）；低頻拖尾不計分、空間感尚未評估、反射與回聲下界剛好等於界線，都不標。
MARKED = ["timbre_balance", "listening_area_stability", "low_frequency_response", "reverberation", "channel_matching"]
WHY = ("程式算這類構造用的是簡化算法（一維、鋼板當成整塊一起動）。跟 Fraunhofer 的實測比，算出來的共振偏高、頻寬偏窄。"
       "數字沒有改，照舊算。")
# 沒黏住的同一塊鋼板與棉（背襯沒填骨架兩格）：不是這一類。
LOOSE: Doc = {"kind": "assembly", "backing": "rigid", "layers": [STEEL_1MM, MELAMINE_50]}
PLAIN_WALL: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 1646.4}
# 主線（a4952bac）結果頁排字回覆的每一個鍵（選填的三格沒有內容時不出現）。
MAIN_KEYS = {
    "material_research_notice", "measured_walls", "speaker_setup_line", "room_line", "furniture", "furniture_reason", "furniture_notes", "construction_notes",
    "furniture_flutter_text", "frequency_note", "ranking_approximation_text", "not_modeled", "manual_checks", "scheme_id", "display_name",
    "engine_commit", "engine_commit_text", "run_date", "timings", "timing_texts", "labels", "speaker_names", "point_names",
    "frequency_responses", "frequency_plot_data", "ranking_status", "ranking_reasons", "missing_categories", "ranking_text",
    "ideal_source_note", "cost_note", "categories", "alerts", "flutter_groups", "reverberation", "reflections", "listening_area",
    "caveats"}


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> SchemeResult:
    """沒有這類構造的結果：前牆切兩區，一區在原牆上貼一層棉、一區不動，其餘五面整面固定阻抗。"""
    return SchemeResult.model_validate_json(real_design(tmp_path_factory, worker_id))


def _zone(material: Doc) -> list[Doc]:
    return [{"area": "whole_wall", "material": material}]


def _mounted(layers: list[Doc], wall: Doc) -> Doc:
    return {"kind": "mounted_on_wall", "layers": layers, "wall": wall}


def _saved(result: SchemeResult, walls: dict[str, list[Doc]] | None = None, front: dict[str, Doc] | None = None) -> SchemeResult:
    """同一份結果，存的方案換成：``walls`` 指名的面整面換一區、``front`` 指名的前牆矩形區換材料。"""
    document = result.scheme.model_dump(mode="json")
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    zones.update(walls or {})
    for zone in zones["x0"]:
        if zone.get("id") in (front or {}):
            zone["material"] = (front or {})[cast(str, zone["id"])]
    return result.model_copy(update={"scheme": Scheme.model_validate(document)})


def _block(result: SchemeResult, targets: Path = TARGETS) -> Doc | None:
    return cast("Doc | None", build_result_view(result, quality_targets_path=targets).model_dump(mode="json").get("reference_only"))


def _sentence(walls: str) -> str:
    return (f"{walls}有 VPR（鋼板共振吸音）這類「鋼板直接貼在棉上」的構造：300 Hz 以下的數字只能參考；"
            "下表標了「含 300 Hz 以下」的幾列，計分範圍涵蓋這段低頻。")


def test_a_whole_wall_of_such_a_construction_adds_the_block_with_every_word(plain: SchemeResult) -> None:
    """後牆整面是這類構造：多的那一格剛好五樣——那一句（點名後牆）、「為什麼」三個字與展開的原因、小標籤的字、
    要標的五類（照表上的順序）。"""
    assert _block(_saved(plain, {"xL": _zone(BONDED_VPR)})) == {
        "sentence": _sentence("後牆"), "why_label": "為什麼", "why": WHY, "tag": "含 300 Hz 以下", "categories": MARKED}
    assert reference_only.words()["why_only"] == WHY  # 展開的原因就是第 1 支那一句


@pytest.mark.parametrize(("saved", "walls"), [
    ({"front": {"b": BONDED_VPR}}, "前牆"),                                              # 分區裡一區
    ({"front": {"a": _mounted([MELAMINE_50], BONDED_VPR)}}, "前牆"),                     # 原牆是這一類，上面貼一般的棉
    ({"front": {"a": _mounted([STEEL_1MM, MELAMINE_BONDED], PLAIN_WALL)}}, "前牆"),      # 貼上去的那幾層是這一類
    ({"walls": {"ceiling": _zone(BONDED_VPR)}}, "天花"),
    ({"walls": {"floor": _zone(BONDED_VPR)}}, "地板"),
    ({"walls": {"y0": _zone(BONDED_VPR)}}, "左牆"),
    ({"walls": {"yL": _zone(BONDED_VPR)}}, "右牆"),
], ids=["one_zone", "original_wall_under_plain_layers", "pasted_layers", "ceiling", "floor", "left_wall", "right_wall"])
def test_wherever_the_saved_scheme_keeps_such_a_construction_the_sentence_names_that_face(
        plain: SchemeResult, saved: dict[str, dict[str, object]], walls: str) -> None:
    """存的方案裡材料的每一種放法：矩形分區的一區、貼在原牆上的（原牆是這一類／貼上去的是這一類）、天花、地板、左右牆整面。
    句子只寫牆名，要標的還是那五類。"""
    block = _block(_saved(plain, cast("dict[str, list[Doc]] | None", saved.get("walls")), cast("dict[str, Doc] | None", saved.get("front"))))
    assert block is not None and block["sentence"] == _sentence(walls) and block["categories"] == MARKED


def test_several_faces_are_named_once_each_in_the_order_of_the_opening_line(plain: SchemeResult) -> None:
    """地板、天花、右牆、前牆兩區都是這一類：一面只寫一次，面序同結果頁開頭「貼了吸音材料」那一句
    （前後左右、天花、地板），不照方案裡寫的先後。"""
    result = _saved(plain, {"floor": _zone(BONDED_VPR), "ceiling": _zone(BONDED_VPR), "yL": _zone(BONDED_VPR)},
                    {"a": BONDED_VPR, "b": BONDED_VPR})
    block = _block(result)
    assert block is not None and block["sentence"] == _sentence("前牆、右牆、天花、地板")
    view = build_result_view(result, quality_targets_path=TARGETS)
    assert view.room_line.endswith("貼了吸音材料：前牆 2 塊、右牆整面、天花整面、地板整面")


def _fixed_only(result: SchemeResult) -> SchemeResult:
    """六面只給固定阻抗、沒有分區那一格的方案。"""
    document = result.scheme.model_dump(mode="json")
    scene = cast(Doc, document["scene"])
    del scene["surface_zones_by_wall"]
    scene["impedance_pa_s_per_m_by_wall"] = dict.fromkeys(("floor", "ceiling", "x0", "xL", "y0", "yL"), 1646.4)
    return result.model_copy(update={"scheme": Scheme.model_validate(document)})


def test_without_such_a_construction_the_reply_is_the_ordinary_one_and_nothing_is_read(
        plain: SchemeResult, monkeypatch: pytest.MonkeyPatch) -> None:
    """控制組：沒有這類構造（貼一般的棉、同樣鋼板與棉但沒黏住、六面只有固定阻抗）——回覆沒有那一格、鍵就是主線那幾個；
    把界線與範圍換成讀不出來，回覆一模一樣（沒命中不靠登記簿那幾格）。對照：有命中的同樣植法會炸（真的植到了）。"""
    cases = (plain, _saved(plain, {"xL": _zone(LOOSE)}), _fixed_only(plain))
    before = [build_result_view(result, quality_targets_path=TARGETS).model_dump(mode="json") for result in cases]
    for reply in before:
        assert "reference_only" not in reply and set(reply) <= MAIN_KEYS
    # 平常不出現的欄位：這一格，與顫動有頻帶沒判時才有的那一句（#1843）；上面那行已經擋住它們混進一般回覆。
    assert MAIN_KEYS == set(ResultView.model_fields) - {"reference_only", "flutter_gap_text"}

    def broken(*args: object) -> float:
        raise ValueError("讀不出來（考卷植的）")
    monkeypatch.setattr(reference_only, "registry_band_hz", broken)
    monkeypatch.setattr(reference_only, "band_hz", broken)
    monkeypatch.setattr(reference_only, "marked_categories", broken)
    assert [build_result_view(result, quality_targets_path=TARGETS).model_dump(mode="json") for result in cases] == before
    with pytest.raises(ValueError, match="考卷植的"):
        build_result_view(_saved(plain, {"xL": _zone(BONDED_VPR)}), quality_targets_path=TARGETS)


def test_the_block_sits_beside_the_rows_and_changes_nothing_else(plain: SchemeResult, monkeypatch: pytest.MonkeyPatch) -> None:
    """有命中：回覆只多那一格。拿掉它，等於同一份結果把判斷換成「永遠不命中」的回覆——各類那幾列、數字都沒被動到。"""
    hit = _saved(plain, {"xL": _zone(BONDED_VPR)})
    real = build_result_view(hit, quality_targets_path=TARGETS).model_dump(mode="json")
    monkeypatch.setattr(reference_only, "reference_only", lambda material: False)
    off = build_result_view(hit, quality_targets_path=TARGETS).model_dump(mode="json")
    assert set(real) - set(off) == {"reference_only"}
    assert {key: value for key, value in real.items() if key not in {"reference_only", "caveats"}} == \
        {key: value for key, value in off.items() if key != "caveats"}
    # 警語登記表那一格只多一條 VPR，標的類別跟那一格要標的一樣；其他幾條一字不動。
    caveats = cast(list[Doc], real["caveats"])
    added = [item for item in caveats if item["code"] == "vpr_low_frequency"]
    assert [item for item in caveats if item["code"] != "vpr_low_frequency"] == off["caveats"]
    block = cast(Doc, real["reference_only"])
    assert len(added) == 1 and added[0]["categories"] == block["categories"]
    # 點開那一條看到的就是表上方那一句與「為什麼」，一字不差（#2263）；它是這一間自己觸發的，住第一層。
    assert (added[0].get("layer"), added[0].get("why")) == ("attention", [_sentence("後牆"), WHY])


def test_on_the_whole_page_a_category_the_saved_result_could_not_estimate_is_not_marked(plain: SchemeResult) -> None:
    """整頁：存的結果裡音色平衡是「不可估」（資料範圍不夠）——它有低於界線的計分範圍，但沒算出代價，所以不標；其他四類照標。"""
    document = plain.model_dump(mode="json")
    for item in cast(list[Doc], cast(Doc, document["candidate"])["evaluations"]):
        if item["category"] == "timbre_balance":
            item.update(state="unavailable", payload=None, category_cost=None, raw_quantities=[],
                        reason_codes=["insufficient_coverage"])
    hit = _saved(SchemeResult.model_validate(document), {"xL": _zone(BONDED_VPR)})
    view = build_result_view(hit, quality_targets_path=TARGETS).model_dump(mode="json")
    states = {row["category"]: row["state"] for row in view["categories"]}
    assert states["timbre_balance"] == "unavailable" and all(states[name] in ("measured", "costed") for name in MARKED[1:])
    assert view["reference_only"]["categories"] == MARKED[1:]


def test_the_compare_page_and_its_text_export_are_the_same_with_or_without_the_block(plain: SchemeResult) -> None:
    """比較頁不改：一邊有命中、一邊沒有，比較頁的回覆與文字匯出，跟把那一格拿掉的結果頁資料算出來的一模一樣。"""
    hit = _saved(plain, {"xL": _zone(BONDED_VPR)})
    view_hit = build_result_view(hit, quality_targets_path=TARGETS)
    view_plain = build_result_view(plain, quality_targets_path=TARGETS)
    assert view_hit.reference_only is not None

    def compared(view: ResultView) -> tuple[Doc, str]:
        page = build_compare_view(a_run_id="a" * 32, a=hit, view_a=view, b_run_id="b" * 32, b=plain, view_b=view_plain,
                                  quality_targets=load_quality_targets(TARGETS), run_date=date(2026, 11, 20))
        return page.model_dump(mode="json"), summary_csv(page)
    assert compared(view_hit) == compared(view_hit.model_copy(update={"reference_only": None}))


def test_the_compare_page_carries_the_same_vpr_line_as_the_result_page(plain: SchemeResult) -> None:
    """比較檢視自己帶著 VPR 那一句（老闆 2027-01-01 定案）：任一份貼了就有、只有一句，字就是結果頁那一條警語；
    兩份都沒貼是空字串。摘要 CSV、總代價與其他每一格都跟沒有這一格時一樣。四種左右配法共用兩份結果頁，只各讀一次。"""
    hit = _saved(plain, {"xL": _zone(BONDED_VPR)})
    read = {stuck: (item, build_result_view(item, quality_targets_path=TARGETS)) for stuck, item in ((True, hit), (False, plain))}

    def compared(left: tuple[SchemeResult, ResultView], right: tuple[SchemeResult, ResultView]) -> tuple[Doc, str]:
        page = build_compare_view(a_run_id="a" * 32, a=left[0], view_a=left[1], b_run_id="b" * 32, b=right[0], view_b=right[1],
                                  quality_targets=load_quality_targets(TARGETS), run_date=date(2027, 1, 1))
        return page.model_dump(mode="json"), summary_csv(page)
    for sides in ("a", "b", "ab", ""):
        pair = [read[side in sides] for side in "ab"]
        told = {item.short for _, view in pair for item in view.caveats if item.code == "vpr_low_frequency"}
        assert told == ({"VPR 構造在 300 Hz 以下只能參考"} if sides else set()), sides
        page, exported = compared(pair[0], pair[1])
        assert page.pop("vpr_text") == "".join(told), sides
        quiet = [(item, view.model_copy(update={"caveats": ()})) for item, view in pair]
        silent, same_export = compared(quiet[0], quiet[1])
        assert silent.pop("vpr_text") == "", sides
        assert (page, exported) == (silent, same_export) and "VPR 構造在" not in exported, sides


def test_the_unsure_tab_lists_every_item_once_and_folds_the_assumptions(plain: SchemeResult) -> None:
    """結果頁「不確定 N」自己一頁：N 只數這一份自己觸發的，每份都有的收進「計算假設（M）」，兩邊加起來一條都沒少，短句、原因、影響、
    做法照伺服器原字。VPR 300 Hz 那一條在 N 裡；喇叭低頻衰減那一句原文在計算假設裡，一字不差。沒有要注意的就只寫「不確定」、講明沒有。"""
    view = build_result_view(_saved(plain, {"xL": _zone(BONDED_VPR)}), quality_targets_path=TARGETS)
    items = [item for item in view.caveats if item.kind == "uncertainty"]
    here, assumed = ([item for item in items if (item.layer == "assumption") is folded] for folded in (False, True))

    def drawn(caveats: list[Doc]) -> list[object]:
        seen = run_in_page(("frequency_chart.js", "result_summary.js"), """
            const tab = document.createElement("button"); tab.dataset.tab = "unsure"; byId("result-tabs").append(tab);
            byId("unsure-section").append(byId("unsure-none"), byId("unsure-list"));
            first.view = given; drawUnsure();
            const rows = box => [...box.querySelectorAll("details")].map(row => [row.querySelector("summary").textContent, row.textContent]);
            return [tab.textContent, rows(byId("unsure-list")), byId("unsure-assumptions").firstElementChild.textContent, rows(byId("unsure-assumptions")),
              byId("unsure-none").hidden, byId("unsure-assumptions").hidden];
            """, {"caveats": caveats, "labels": view.labels}, page="/results/x", html="results.html")
        assert isinstance(seen, list)
        return seen
    tab, listed, title, folded, none_hidden, _ = drawn([item.model_dump(mode="json") for item in view.caveats])
    assert here and assumed and len({item.code for item in items}) == len(items)
    assert (tab, title, none_hidden) == (f"不確定 {len(here)}", f"計算假設（{len(assumed)}）", True)
    for rows, group in ((listed, here), (folded, assumed)):
        assert isinstance(rows, list) and [row[0] for row in rows] == [f"N{items.index(item) + 1}{item.short}" for item in group]
        for (_, text), item in zip(rows, group, strict=True):
            assert all(part in text for part in (*item.why, item.impact, item.advice) if part), item.code
    assert "VPR 構造在 300 Hz 以下只能參考" in str(listed)
    assert "未加入實際喇叭的低頻衰減，排名只適用於本次理想聲源基準；換播放系統後可能不同" in str(folded)
    assert drawn([item.model_dump(mode="json") for item in assumed])[0::4] == ["不確定", False]


# ---- 哪幾列要標 ----

ALL_COSTED = {category.value: "costed" for category in QualityCategory}


def _registry(tmp_path: Path, keys: str | tuple[str, ...], value: str, section: str = "[[purpose]]") -> QualityTargets:
    """登記簿複製一份到暫存資料夾，把指名那一種段（預設用途那一段）指名的那一格（或幾格）的值換掉；每個用途的同一格一起換。"""
    text = TARGETS.read_text(encoding="utf-8")
    for key in (keys,) if isinstance(keys, str) else keys:
        at = 0
        for _ in range(purpose_count(text)):
            at = text.index("value = ", text.index(f'key = "{key}"', text.index(f"\n{section}\n", at)))
            text = f"{text[:at]}value = {value}{text[text.index(chr(10), at):]}"
    changed = tmp_path / "quality_targets.toml"
    changed.write_text(text, encoding="utf-8")
    return load_quality_targets(changed)


def test_a_category_is_marked_only_when_it_has_a_cost(plain: SchemeResult) -> None:
    """有算出代價（已量、已算代價）才標；不可估、尚未評估的不標，就算它的範圍低於界線。這一份結果表上的狀態：
    低頻拖尾、空間感是尚未評估，其餘已算代價。"""
    registry = load_quality_targets(TARGETS)
    view = build_result_view(plain, quality_targets_path=TARGETS)
    assert {row.category: row.state for row in view.categories} == {
        **ALL_COSTED, "low_frequency_decay": "not_evaluated", "spatial_impression": "not_evaluated"}
    assert reference_only.marked_categories(ALL_COSTED, registry, PURPOSE, 300.0) == MARKED
    states = {**ALL_COSTED, "timbre_balance": "unavailable", "reverberation": "measured", "channel_matching": "not_evaluated"}
    assert reference_only.marked_categories(states, registry, PURPOSE, 300.0) == [
        "listening_area_stability", "low_frequency_response", "reverberation"]


def test_a_lower_edge_exactly_at_the_band_is_not_marked_and_one_just_below_is(tmp_path: Path) -> None:
    """反射與回聲的範圍下界現在剛好等於界線（300）：不標。登記簿複製一份、下界改成 250：多標反射與回聲。
    （這一題考的是決定標哪幾列的那一支：改過的登記簿拿去排整張結果頁，反射評估器會先因量法跟存檔不同而拒收。）"""
    registry = load_quality_targets(TARGETS)
    assert reference_only.registry_band_hz(registry) == 300.0
    assert "reflections_and_echo" not in reference_only.marked_categories(ALL_COSTED, registry, PURPOSE, 300.0)
    lowered = _registry(tmp_path, "reflections_and_echo.frequency_range_hz", "[250.0, 8000.0]")
    assert reference_only.marked_categories(ALL_COSTED, lowered, PURPOSE, 300.0) == [
        "timbre_balance", "listening_area_stability", "low_frequency_response", "reflections_and_echo", "reverberation",
        "channel_matching"]
    # 界線自己往下移到 250：下界剛好 250 的又不標了。
    assert "reflections_and_echo" not in reference_only.marked_categories(ALL_COSTED, lowered, PURPOSE, 250.0)


def test_any_one_span_below_the_band_is_enough_and_all_at_or_above_is_not(tmp_path: Path) -> None:
    """一類讀好幾段：任何一段下界低於界線就標。聲道匹配兩段都從 20 起；把起伏那一段改成 300 起，另一段還低於界線，照標；
    殘響的最低頻帶中心是 125，界線在 125 時已涵蓋八度帶內的低頻點。"""
    one_high = _registry(tmp_path, "channel_matching.ripple_range_hz", "[300.0, 8000.0]")
    assert "channel_matching" in reference_only.marked_categories(ALL_COSTED, one_high, PURPOSE, 300.0)
    registry = load_quality_targets(TARGETS)
    assert "reverberation" in reference_only.marked_categories(ALL_COSTED, registry, PURPOSE, 125.0)
    assert "reverberation" in reference_only.marked_categories(ALL_COSTED, registry, PURPOSE, 126.0)


def _raised_ranges(tmp_path: Path, **overrides: float) -> Path:
    """複製登記簿並改幾段的下界，保留各段原上界與平滑寬度。"""
    registry = load_quality_targets(TARGETS)
    document = TARGETS.read_text(encoding="utf-8")
    for key, lower in overrides.items():
        entry = registry.purpose(PURPOSE).entry(key)
        assert isinstance(entry, SettingEntry) and isinstance(entry.value, tuple)
        old = f'key = "{key}"\nvalue = {list(entry.value)}'
        replacement = f'key = "{key}"\nvalue = {[lower, entry.value[1]]}'
        assert document.count(old) == purpose_count(document)
        document = document.replace(old, replacement)
    path = tmp_path / "quality_targets.toml"
    path.write_text(document, encoding="utf-8")
    return path


def _boost_primary_left(monkeypatch: pytest.MonkeyPatch, low: float, high: float) -> None:
    """只改主位左聲道指定頻帶的能量，其他頻點與位置照原曲線。"""
    original = curves.curve_input

    def boosted(receiver: str = "main", role: str = "left") -> timbre.TimbreInput:
        data = original(receiver, role)
        if (receiver, role) != ("main", "left"):
            return data
        energy = tuple(value * 100 if low <= frequency <= high else value
                       for frequency, value in zip(data.frequencies_hz, data.total_energy, strict=True))
        assert energy != data.total_energy
        return data.model_copy(update={"total_energy": energy})

    monkeypatch.setattr(curves, "curve_input", boosted)


def test_channel_matching_marks_low_frequencies_used_by_the_timbre_slope(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _raised_ranges(tmp_path, **dict.fromkeys((channel_matching_settings.RIPPLE_KEY, channel_matching_settings.BROADBAND_KEY), 500.0))
    before = curves.channel(path).category_cost
    _boost_primary_left(monkeypatch, 100.0, 200.0)
    after = curves.channel(path).category_cost
    assert before is not None and after is not None and before.value != after.value
    registry = load_quality_targets(path)
    block = reference_only.result_block(["後牆"], {"channel_matching": "costed"}, registry, PURPOSE)
    assert block is not None and block["categories"] == ["channel_matching"]


def test_timbre_and_listening_area_mark_below_the_nominal_slope_fit_range(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys = ("timbre_balance.coverage_range_hz", "timbre_balance.ripple_range_hz", "timbre_balance.feature_range_hz",
            channel_matching_settings.BROADBAND_KEY)
    path = _raised_ranges(tmp_path, **dict.fromkeys(keys, 500.0), **{"timbre_balance.tilt_fit_range_hz": 300.0})
    registry = load_quality_targets(path)
    purpose = registry.purpose(PURPOSE)

    def costs() -> tuple[float, float]:
        tone = cost_timbre_evaluation(curves.measured(curves.curve_input(), path), purpose, registry.fingerprint).category_cost
        listening = cost_listening_area_evaluation(curves.listening(path), purpose, registry.fingerprint).category_cost
        assert tone is not None and listening is not None
        return tone.value, listening.value

    before = costs()
    _boost_primary_left(monkeypatch, 275.0, 295.0)
    assert all(a != b for a, b in zip(before, costs(), strict=True))
    states = dict.fromkeys(("timbre_balance", "listening_area_stability"), "costed")
    block = reference_only.result_block(["後牆"], states, registry, PURPOSE)
    assert block is not None and block["categories"] == list(states)


def test_reverberation_marks_the_octave_band_below_its_lowest_center(tmp_path: Path) -> None:
    registry = _registry(tmp_path, reference_only.SCORED_RANGE_KEY, "[20.0, 125.0]", "[[stage_one]]")
    band = reference_only.registry_band_hz(registry)
    assert band == min(reverberation_cost.target_intervals(registry.purpose(PURPOSE)))
    assert any(band / sqrt(2.0) <= point < band for point in LATE_DECAY_FREQUENCIES_HZ)
    block = reference_only.result_block(["後牆"], {"reverberation": "costed"}, registry, PURPOSE)
    assert block is not None and block["categories"] == ["reverberation"]
    assert reference_only.marked_categories({"reverberation": "costed"}, registry, PURPOSE, band / sqrt(2.0)) == []


def test_listening_area_does_not_mark_low_frequencies_used_only_by_peak_dip_tracking(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys = ("timbre_balance.coverage_range_hz", "timbre_balance.tilt_fit_range_hz", "timbre_balance.ripple_range_hz",
            channel_matching_settings.BROADBAND_KEY)
    path = _raised_ranges(tmp_path, **dict.fromkeys(keys, 500.0))
    registry = load_quality_targets(path)
    purpose = registry.purpose(PURPOSE)
    features = curves.measured(curves.curve_input(), path).payload
    before = cost_listening_area_evaluation(curves.listening(path), purpose, registry.fingerprint).category_cost
    _boost_primary_left(monkeypatch, 100.0, 200.0)
    changed = curves.measured(curves.curve_input(), path).payload
    after = cost_listening_area_evaluation(curves.listening(path), purpose, registry.fingerprint).category_cost
    assert isinstance(features, TimbrePayload) and isinstance(changed, TimbrePayload) and features.features != changed.features
    assert before is not None and after is not None and before == after
    states = dict.fromkeys(("timbre_balance", "listening_area_stability"), "costed")
    block = reference_only.result_block(["後牆"], states, registry, PURPOSE)
    assert block is not None and block["categories"] == ["timbre_balance"]


def test_result_tag_retains_the_precision_of_the_band_used_to_select_rows(tmp_path: Path) -> None:
    registry = _registry(tmp_path, reference_only.SCORED_RANGE_KEY, "[20.0, 300.0001]", "[[stage_one]]")
    block = reference_only.result_block(["後牆"], {"reflections_and_echo": "costed"}, registry, PURPOSE)
    assert block is not None and block["categories"] == ["reflections_and_echo"]
    assert block["tag"] == "含 300.0001 Hz 以下"
    assert "300.0001 Hz 以下" in cast(str, block["sentence"])


def test_the_band_and_the_tag_come_from_the_registry_the_result_page_was_given(tmp_path: Path) -> None:
    """界線讀的是結果頁手上那一份登記簿，不是另一份：第一階段計分範圍上界改成 250 的那一份，句子與小標籤都寫 250，
    下界 300 的音色起伏那一段不再算在界線以下（音色平衡另外幾段還是低於 250，照標）。"""
    lowered = _registry(tmp_path, "stage_one_low_frequency.scored_range_hz", "[20.0, 250.0]", "[[stage_one]]")
    block = reference_only.result_block(["後牆"], ALL_COSTED, lowered, PURPOSE)
    assert block is not None and block["tag"] == "含 250 Hz 以下" and block["categories"] == MARKED
    assert block["sentence"] == _sentence("後牆").replace("300", "250")
    assert reference_only.result_block([], ALL_COSTED, lowered, PURPOSE) is None


def test_the_table_names_the_keys_the_scoring_code_reads() -> None:
    """對照表每一類的鍵名，就是評分程式讀登記簿用的那幾個常數；每一類都在表上，不計分、尚未評估的兩類寫空的。"""
    table = {category: [(section, key) for section, key, _ in spans] for category, spans in reference_only.RESULT_RANGES.items()}
    timbre_ranges = [key for key in timbre.SETTING_KEYS if key.endswith("_range_hz")]
    assert len(timbre_ranges) == 4
    assert len([key for key in low_frequency_three_axis_settings.SETTING_KEYS if key.endswith("_hz")]) == 6
    assert table == {
        "timbre_balance": [("purpose", key) for key in timbre_ranges],
        "listening_area_stability": [("purpose", channel_matching_settings.BROADBAND_KEY),
                                     *(("purpose", key) for key in timbre_ranges if "coverage" not in key)],
        "low_frequency_response": [("stage_one", key) for key in low_frequency_three_axis_settings.SETTING_KEYS
                                   if key.endswith(("_range_hz", "_band_hz"))],
        "low_frequency_decay": [],
        "reflections_and_echo": [("purpose", reflections._FREQUENCY_KEY)],
        "reverberation": [("purpose", reverberation_cost._CENTERS_KEY)],
        "channel_matching": [("purpose", channel_matching_settings.RIPPLE_KEY), ("purpose", channel_matching_settings.BROADBAND_KEY)],
        "spatial_impression": [],
    }
    assert list(table) == [category.value for category in QualityCategory]
    # 聆聽區那一段寬頻範圍，報表層讀的就是聲道匹配設定檔那個常數（同一個物件）。
    assert vars(reporting_evaluation)["BROADBAND_KEY"] is channel_matching_settings.BROADBAND_KEY
    assert {read for spans in reference_only.RESULT_RANGES.values() for _, _, read in spans} == {"range", "centers"}


@pytest.mark.parametrize(("ranges", "error"), [
    ({"spatial_impression": None}, ValueError),                                                         # 少一類
    ({"made_up_category": ()}, ValueError),                                                             # 多一類
    ({"timbre_balance": (("purpose", "timbre_balance.no_such_range_hz", "range"),)}, KeyError),         # 登記簿沒有這一格
    ({"timbre_balance": (("stage_one", "timbre_balance.coverage_range_hz", "range"),)}, KeyError),      # 住錯段
    ({"timbre_balance": (("purpose", "reflections_and_echo.window_upper_ms", "range"),)}, TypeError),   # 是一個數，不是一段
    ({"timbre_balance": (("purpose", "reflections_and_echo.window_upper_ms", "centers"),)}, TypeError),
    ({"timbre_balance": (("purpose", "reverberation.target_band_centers_hz", "range"),)}, TypeError),   # 七個數，不是一段
    ({"timbre_balance": (("purpose", "timbre_balance.target_tilt_db_per_octave", "range"),)}, TypeError),  # 是目標，不是量法設定
    # 資格那一條的值剛好是兩個頻率，但它不是量法設定：兩種讀法都不收
    ({"timbre_balance": (("purpose", "ranking.eligibility.critical_bands", "range"),)}, TypeError),
    ({"timbre_balance": (("purpose", "ranking.eligibility.critical_bands", "centers"),)}, TypeError),
], ids=["one_category_missing", "one_category_extra", "no_such_key", "wrong_section", "a_number_read_as_range",
        "a_number_read_as_centers", "centers_read_as_range", "a_target_entry", "a_qualification_read_as_range",
        "a_qualification_read_as_centers"])
def test_a_table_that_does_not_fit_the_registry_is_an_error_and_not_a_silent_no_mark(
        monkeypatch: pytest.MonkeyPatch, ranges: dict[str, object], error: type[Exception]) -> None:
    """對照表少一類、多一類、鍵名在登記簿讀不到、讀不出一段頻率：一律報錯，不默默不標。就算那一類沒有算出代價也照查。"""
    changed = {**reference_only.RESULT_RANGES, **ranges}
    monkeypatch.setattr(reference_only, "RESULT_RANGES", {key: value for key, value in changed.items() if value is not None})
    states = {**ALL_COSTED, "timbre_balance": "unavailable"}
    match = {ValueError: "RESULT_RANGES 要剛好列出每一個品質類別", KeyError: "沒有這個品質鍵", TypeError: "讀不出一段頻率範圍"}[error]
    with pytest.raises(error, match=match):
        reference_only.marked_categories(states, load_quality_targets(TARGETS), PURPOSE, 300.0)


def test_the_result_page_script_writes_none_of_these_words_itself() -> None:
    """頁面只照那一格畫：腳本裡沒有那幾句字，也沒有界線數字的判斷。"""
    script = (STATIC / "results.js").read_text(encoding="utf-8")
    assert "view.reference_only" in script
    for words in ("以下", "為什麼", "只能參考", "鋼板"):
        assert words not in script.split("const reference = view.reference_only;")[1].split("// 評估器版本")[0].replace(
            "// 方案裡有「鋼板直接貼在棉上」的構造", "")
