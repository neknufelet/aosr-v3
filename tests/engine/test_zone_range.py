"""每一區自己的可調範圍（#1199 範圍第 1 支）——格式、對材料庫核、收窄後的深度判法。

數字全是考卷自己編的：房間是 ``_zone_symmetry_room`` 的假房間（5.0 × 4.0 × 2.7 m），材料是內建家族
（設定檔 ``material_gradient.toml``：48K 產品厚度 0.05／0.1／0.15／0.2、空腔 0～0.25、總深 0.3；24K 不調空腔）、
``_sample_material_library`` 那一筆可最佳化材料（棉厚不調 0.075、空腔 0～0.12、總深 0.18），加一筆這裡編的
（棉厚產品 0.03／0.05／0.08／0.12、空腔 0～0.1、總深 0.2）。「跟主線逐位相同」比的是改動前主線（46b1ea3d）
對同一份輸入算出來的雜湊（``_zone_range_control``），釘在這個檔裡。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pytest
from pydantic import TypeAdapter, ValidationError
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.config.material_gradient import MaterialGradientSettings
from aosr.gradient.depth_fit import ZoneRange, narrowed_family, range_problem, target_fit
from aosr.gradient.start_config import presets_table
from aosr.gui.gradient_plan import builtin_depth_targets, library_depth_targets
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.gui.zone_limits import DepthTargets, zone_limit_routes, zone_limits
from aosr.materials import library
from aosr.materials.search_library import with_user_materials
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._start_designs import start_designs
from tests.engine._zone_range_control import SETTINGS, WOOL, control_design, control_plan, control_scheme, limits_bytes, plan_bytes, sha

_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
EXPORT = SETTINGS.export
SAMPLE = "demo109_rockwool60k_capped"
STEPS = "demo_wool_steps"
# 改動前主線（46b1ea3d）對 ``_zone_range_control`` 那一份沒寫範圍的輸入算出來的（計畫存檔＋開跑參數＋建替身那一份參數、
# 起跑設計、兩份帳本標頭＋資料夾名＋project.json、網頁預覽回覆、分區頁限制檢查回覆），各自位元組的 SHA-256。
# #2162（Florian 2026-12-25）：三族多一格 150 mm 合法厚度，預覽、計畫與分區頁每一組放得下的材料多 ``thickest_m`` 一格，五個都重錄。
# 對照：拿掉 150 mm 那一格，designs、ledger 就等於舊值 9316a541…、ef794a25…；再拿掉 ``thickest_m``，plan、preview、limits 也
# 等於舊值 5ad63e32…、4e5ed6dc…、634c0333…——其餘逐位元組不變。
MAIN = {"plan": "5688155155310b1a063d2cd03a315518ce9d99aecd05ce93e7d80bf67747c418",
        # #1121 r2-N4：起跑設計（SurfaceDesign）多了 scattering 一格（固定材料自己帶的散射），repr 每面多「, scattering=None」；
        # 拿掉這一段重算等於 5e1e5973…，其餘逐位元組不變
        # #1564：再多其他可調參數與不調層深度兩格，repr 每面多「, extras=(), fixed_depth_m=0.0」；拿掉這一段重算等於 9befbeb6…
        # #1841：起跑設計多了換材散射旗標一格，repr 每面多「, replaced_scattering=False」；拿掉這一段重算等於 848a7e84…，
        # 其餘逐位元組不變
        "designs": "2b575913542c8c0dc4d9055d9ac78ac2ae73947c9ce71d1147e20c7a61e654aa",
        # #1050：搜尋設定多 descent.warm_start（產品檔開著）進設定指紋、帳本標頭跟著變；關著重算等於 baaf346e…，其餘逐位元組不變
        # 第六步 6-24：六類評分常數多了殘響三條排名資格（關鍵帶遮罩、不可估帶上限、可估帶下限），兩份標頭的
        # objective_fingerprint 跟著變；換回舊指紋重算等於 a93f4881…，其餘逐位元組不變
        # #1468 六乙：計分常數摘要換版（缺段照宣告軸核、聲道匹配下限等），兩份標頭的 objective_fingerprint 由 87a92f58… 換成
        # fd3402a1…；換回舊指紋重算等於 fbfe8774…，其餘逐位元組不變（老闆 2026-12-10 核准改）
        # #1984：計分常數多了反射時間權重、家用側牆 −6 dB，兩份標頭的 objective_fingerprint 由 fd3402a1… 換成 ffe63d52…；
        # 換回舊指紋重算等於 eabdd51d…，其餘逐位元組不變（Florian 2026-12-16）
        # #2142：低頻那一類換成跟正式評分同一把的三項低頻尺，兩份標頭的版本號、分數常數（舊分項與代理換成三軸權重）與
        # objective_fingerprint 跟著變；跟 30a1a33b7 逐欄比過，其餘逐位元組不變（Florian 2026-12-24「改成一樣」）
        # #2176：搜尋設定多單步改善早停的門檻，兩份標頭各多 retune_improvement_stop 與重調步數上限 retune_max_steps 兩格、設定指紋
        # 跟著變；只拿掉 retune_max_steps 等於 b709a80e…，拿掉早停設定重算等於
        # 4ff0c4de…，其餘逐位元組不變（Florian 2026-12-25）
        "ledger": "15a222540bb30992e922e210dff29a2d3977b76ff401340675f9336a4a216ce1",
        # #1323：labels 多了 12 筆文獻硬面的名字；#1330：再多擬合 VPR 一筆名字（拿掉它重算等於 727dec6c…，其餘逐位元組不變）
        # #1348：控制組方案的低頻軸由空的變成正式擺位搜尋軸（網頁搜尋讀到空的會補上），替身格子代號跟著換；
        # 逐欄比對改動前主線（caee5adb…）只差 surrogate.slot 那一格的格子代號，其餘逐位元組不變
        # #1373：預覽多了 zone_map（房間圖）與 original_scheme_id 兩格；拿掉這兩格重算等於 d3120314…，其餘逐位元組不變
        # #1108 r1-2（#1468 第十一批）：預覽多了 input_version（開跑時帶回來核的輸入版本）一格；拿掉這格重算等於 fafcbcaf…，其餘逐位元組不變
        # #2088：zone_map 多了 tally（每一區的分類與號碼）與 faces（每一面的字母，含斜牆）兩格；拿掉這兩格重算等於 69799afa…，其餘逐位元組不變
        # #2110：預覽多了 face_labels（每一面的字母、名字與在平面上的那一段，小俯視圖與可轉的 3D 用）一格；拿掉這格重算等於 199ceeb6…，其餘逐位元組不變
        "preview": "00b6dda02efb0eb50578d428ea0feb9ec8ca33f300230713c7d6ef2e818e5881",
        # #2162 退修：分區頁每一組放得下的可調材料再多 ``reach_m``、``own_reach_m`` 兩格（厚度尺畫的可達總深）；拿掉這兩格重算
        # 等於 9f348392…，其餘逐位元組不變
        "limits": "44ff86322ca4fc1501cbd55376710371af0ea97916a9a063a814b00f8e71ec42"}


def _steps_entry() -> library.LibraryEntry:
    """考卷自己編的一筆可最佳化材料：棉厚四個產品厚度、空腔 0～0.1、總深 0.2。"""
    return _ENTRY.validate_python({
        "kind": "optimizable", "id": STEPS, "label": "示範階梯棉（自編）", "provenance": "model", "source": "考卷自編",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 17500.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.03, 0.12], "choices_m": [0.03, 0.05, 0.08, 0.12], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.02}, "max_total_depth_m": 0.2})


def _entries() -> tuple[library.LibraryEntry, ...]:
    return (*(_ENTRY.validate_python(entry) for entry in SAMPLE_USER_ENTRIES), _steps_entry())


def _library_settings() -> MaterialGradientSettings:
    return with_user_materials(SETTINGS, presets_table(), _entries()).settings


def _targets() -> DepthTargets:
    return library_depth_targets(_library_settings(), _entries())


def _ranged(zone_fields: dict[str, dict[str, object]], *, base: dict[str, object] | None = None) -> dict[str, object]:
    """控制組那一份設計設定，再把 ``zone_fields``（"牆@區" → 那一區多的欄位）蓋上去。"""
    document = json.loads(json.dumps(base if base is not None else control_design()))
    zones = cast(dict[str, dict[str, dict[str, object]]], document["zones"])
    for key, fields in zone_fields.items():
        wall, _, zone = key.partition("@")
        zones.setdefault(wall, {}).setdefault(zone, {"mode": "search"}).update(fields)
    return cast(dict[str, object], document)


def _limits(document: dict[str, object], targets: DepthTargets | None = None) -> dict[str, object]:
    found = targets if targets is not None else builtin_depth_targets(SETTINGS)
    return zone_limits(control_scheme().model_dump(mode="json"), document, depth_targets=lambda: found)


def _red(reply: dict[str, object], wall: str, zone: str) -> list[dict[str, str]]:
    zones = cast(dict[str, dict[str, list[dict[str, str]]]], reply["zones"])
    return [line for line in zones.get(wall, {}).get(zone, []) if line["level"] == "red"]


_USER_LABEL = "示範棉（5 cm）：對照（8 cm）"


def _post_custom_range(given: dict[str, list[float]], cap: float) -> dict[str, object]:
    entry = _steps_entry().model_copy(update={"label": _USER_LABEL})
    entries = (entry,)
    settings = with_user_materials(SETTINGS, presets_table(), entries).settings
    targets = library_depth_targets(settings, entries)
    design = _ranged({"y0@s": {"ranges": {STEPS: given}, "allowed": [STEPS, "none"], "max_depth_m": cap}})
    with TestClient(Starlette(routes=zone_limit_routes(None, lambda: targets))) as client:
        response = client.post("/api/zone-limits", json={"scheme": control_scheme().model_dump(mode="json"), "design": design})
    assert response.status_code == 200, response.text
    return cast(dict[str, object], response.json())


def test_invalid_range_in_03_converts_thicknesses_and_preserves_the_user_material_name() -> None:
    result = _post_custom_range({"porous_m": [0.04, 0.08]}, 0.2)
    expected = (f"{_USER_LABEL}的可調範圍：棉厚的下、上要是產品厚度之一，40 mm 不是"
                "（材料頁的產品厚度是 30、50、80、120 mm）")
    assert _red(result, "y0", "s") == [{"code": "range_invalid", "level": "red", "text": expected}]
    assert any(line.endswith(f"：{expected}") for line in cast(list[str], result["refusals"]))


def test_ranged_depth_refusal_in_03_converts_depths_and_preserves_the_user_material_name() -> None:
    result = _post_custom_range({"porous_m": [0.05, 0.08], "cavity_m": [0.06, 0.09]}, 0.1)
    expected = (f"{_USER_LABEL}：不可用——深度上限 100 mm（這一塊的上限）比這一組最淺排法 110 mm 還淺"
                "（個案上限擋住）；這是照這一區的可調範圍收窄後的最淺排法（最薄棉加空腔下界），請調小範圍的下限或放寬上限")
    ranged = [line for line in _red(result, "y0", "s") if line["code"] == "range_depth"]
    assert ranged == [{"code": "range_depth", "level": "red", "text": expected}]
    assert any(line.endswith(f"：{expected}") for line in cast(list[str], result["refusals"]))


# ---- 格式（設計設定那一格） ----

def test_zone_range_is_written_only_when_given_and_old_design_files_keep_their_bytes(tmp_path: Path) -> None:
    """抓沒給範圍也寫一格（舊設計設定變了位元組）、或給了卻沒存下來。"""
    (tmp_path / "designs").mkdir()
    old = DesignSettings.model_validate(control_design())
    write_design(tmp_path, old, control_scheme())
    path = tmp_path / "designs" / f"{old.scheme_id}.json"
    written = path.read_bytes()
    assert b"ranges" not in written and written == old.model_dump_json().encode()
    assert DesignSettings.model_validate_json(written).model_dump_json().encode() == written
    given = {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.03]}
    ranged = DesignSettings.model_validate(_ranged({"x0@b": {"ranges": {WOOL: given}}}))
    write_design(tmp_path, ranged, control_scheme())
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["zones"]["x0"]["b"]["ranges"] == {WOOL: given}
    assert "ranges" not in saved["zones"]["x0"]["a"]
    only_porous = ZoneDesign.model_validate({"mode": "search", "ranges": {WOOL: {"porous_m": [0.05, 0.1]}}})
    assert only_porous.model_dump_json() == '{"mode":"search","ranges":{"glass_wool_48k":{"porous_m":[0.05,0.1]}}}'


@pytest.mark.parametrize("mode", ["fixed", "keep_original"])
def test_zone_range_only_on_zones_handed_to_search(mode: str) -> None:
    with pytest.raises(ValidationError, match="可調範圍只給交給搜尋的區"):
        ZoneDesign.model_validate({"mode": mode, "ranges": {WOOL: {"porous_m": [0.05, 0.1]}}})


def test_zone_range_key_must_be_in_the_allowed_list_when_one_is_given() -> None:
    with pytest.raises(ValidationError, match="不在這一區的准用清單"):
        ZoneDesign.model_validate({"mode": "search", "allowed": [WOOL, "none"],
                                   "ranges": {"glass_wool_24k": {"porous_m": [0.05, 0.1]}}})
    listed = ZoneDesign.model_validate({"mode": "search", "allowed": [WOOL, "none"], "ranges": {WOOL: {"porous_m": [0.05, 0.1]}}})
    assert listed.ranges == {WOOL: ZoneRange(porous_m=(0.05, 0.1))}


@pytest.mark.parametrize(("ranges", "message"), [
    ({WOOL: {"porous_m": [0.1, 0.05]}}, "下限要不大於上限"),
    ({WOOL: {"porous_m": [0.05, 0.1], "cavity_m": [0.03, 0.01]}}, "下限要不大於上限"),
    ({WOOL: {"porous_m": [-0.05, 0.1]}}, "不能是負的"),
    ({"none": {"porous_m": [0.05, 0.1]}}, "不貼"),
    ({}, "at least 1"),
    ({WOOL: {"porous_m": [0.05, 0.1], "extra": 1}}, "Extra inputs"),
])
def test_zone_range_shape_is_checked_before_the_library(ranges: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ZoneDesign.model_validate({"mode": "search", "ranges": ranges})


# ---- 對材料庫核（只准收窄、產品厚度、空腔） ----

def test_zone_range_wider_than_the_material_page_is_refused_and_says_where_to_widen() -> None:
    """抓「只准收窄」那條拿掉：棉厚或空腔超出材料頁的範圍都拒收，句子寫材料頁的範圍、叫人去材料頁改。"""
    family = SETTINGS.family_by_id(WOOL)
    porous = range_problem(family, ZoneRange(porous_m=(0.05, 0.4)), EXPORT)
    assert porous is not None and "要放寬請到材料頁改那份材料" in porous and "材料頁的產品厚度是 5、10、15、20 cm" in porous
    assert range_problem(family, ZoneRange(porous_m=(0.03, 0.1)), EXPORT) == porous.replace("棉厚 5～40 cm", "棉厚 3～10 cm")
    cavity = range_problem(family, ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.3)), EXPORT)
    assert cavity == "空腔 0～30 cm 超出材料頁的範圍（0～25 cm）；這裡只准收窄，要放寬請到材料頁改那份材料"
    sample = _library_settings().family_by_id(SAMPLE)
    over = range_problem(sample, ZoneRange(porous_m=(0.075, 0.075), cavity_m=(0.01, 0.13)), EXPORT)
    assert over is not None and "（0～12 cm）" in over and "材料頁" in over
    assert range_problem(sample, ZoneRange(porous_m=(0.075, 0.075), cavity_m=(0.01, 0.09)), EXPORT) is None
    reply = _limits(_ranged({"x0@b": {"ranges": {WOOL: {"porous_m": [0.05, 0.4]}}}}))
    lines = _red(reply, "x0", "b")
    assert [line["code"] for line in lines] == ["range_invalid"] and "材料頁" in lines[0]["text"]
    assert any("「b」" in text and "48K 玻璃棉" in text and "材料頁" in text for text in cast(list[str], reply["refusals"]))


@pytest.mark.parametrize("porous", [(0.05, 0.12), (0.06, 0.1), (0.1, 0.12)])
def test_zone_range_porous_ends_must_be_product_thicknesses(porous: tuple[float, float]) -> None:
    problem = range_problem(SETTINGS.family_by_id(WOOL), ZoneRange(porous_m=porous), EXPORT)
    assert problem is not None and "要是產品厚度之一" in problem and "材料頁" not in problem.split("（")[0]


def test_zone_range_legal_thicknesses_are_the_product_thicknesses_inside_the_range() -> None:
    """抓不切合法厚度：收窄後那一族的產品厚度只剩範圍裡那幾個（取原本那幾個數字本身）、空腔界換成這一區的。"""
    narrowed = narrowed_family(_library_settings().family_by_id(STEPS), ZoneRange(porous_m=(0.05, 0.08), cavity_m=(0.01, 0.04)))
    assert narrowed.thicknesses_m == (0.05, 0.08) and narrowed.cavity_range_m == (0.01, 0.04)
    assert narrowed.id == STEPS and narrowed.max_total_depth_m == 0.2
    keep_cavity = narrowed_family(SETTINGS.family_by_id(WOOL), ZoneRange(porous_m=(0.1, 0.2)))
    assert keep_cavity.thicknesses_m == (0.1, 0.15, 0.2) and keep_cavity.cavity_range_m == (0.0, 0.25)


def test_zone_range_cavity_is_refused_for_a_material_that_does_not_tune_its_cavity() -> None:
    problem = range_problem(SETTINGS.family_by_id("glass_wool_24k"), ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.03)), EXPORT)
    assert problem == "這種材料搜尋不調空腔（樣板沒有空氣層），不能給空腔範圍"
    assert range_problem(SETTINGS.family_by_id("glass_wool_24k"), ZoneRange(porous_m=(0.05, 0.1)), EXPORT) is None


def test_zone_range_on_a_fixed_product_or_an_unknown_code_is_red() -> None:
    document = _ranged({"y0@s": {"ranges": {"hall_door_hollow_core": {"porous_m": [0.05, 0.1]}}},
                        "yL@s": {"ranges": {"no_such_wool": {"porous_m": [0.05, 0.1]}}}})
    reply = _limits(document, _targets())
    fixed, unknown = _red(reply, "y0", "s"), _red(reply, "yL", "s")
    assert [line["code"] for line in fixed] == ["range_unknown"] and "固定成品" in fixed[0]["text"]
    assert [line["code"] for line in unknown] == ["range_unknown"] and "no_such_wool" in unknown[0]["text"]


def test_zone_range_on_a_user_material_is_checked_against_that_material() -> None:
    """使用者可最佳化材料的代號就是家族代號：範圍對它自己的產品厚度與空腔核，合的不紅。"""
    good = _ranged({"y0@s": {"ranges": {STEPS: {"porous_m": [0.05, 0.08], "cavity_m": [0.0, 0.04]}}}})
    assert _red(_limits(good, _targets()), "y0", "s") == []
    bad = _ranged({"y0@s": {"ranges": {STEPS: {"porous_m": [0.04, 0.08]}}}})
    lines = _red(_limits(bad, _targets()), "y0", "s")
    assert [line["code"] for line in lines] == ["range_invalid"] and lines[0]["text"] == (
        "示範階梯棉（自編）的可調範圍：棉厚的下、上要是產品厚度之一，4 cm 不是（材料頁的產品厚度是 3、5、8、12 cm）")


# ---- 深度：收窄後的最淺排法（分區頁與開跑同一把） ----

def test_zone_range_narrowed_shallowest_that_does_not_fit_the_cap_is_red_on_the_zone_page() -> None:
    """抓深度判斷用沒收窄的那一族：48K 不收窄時最淺 0.05 放得進這一塊的 0.2，收窄到棉 0.1～0.2、空腔 0.12 起
    最淺 0.22 放不下，標紅、點名材料；沒寫範圍的 24K 照舊只列「不可用」以外的判決。"""
    given = {"porous_m": [0.1, 0.2], "cavity_m": [0.12, 0.2]}
    reply = _limits(_ranged({"y0@s": {"ranges": {WOOL: given}}}))
    lines = _red(reply, "y0", "s")
    assert [line["code"] for line in lines] == ["range_depth"]
    assert lines[0]["text"] == ("48K 玻璃棉（可調厚度與空腔）：不可用——深度上限 20 cm（這一塊的上限）比這一組最淺排法 22 cm 還淺"
                                "（個案上限擋住）；這是照這一區的可調範圍收窄後的最淺排法（最薄棉加空腔下界），請調小範圍的下限或放寬上限")
    caps = cast(dict[str, dict[str, dict[str, list[dict[str, object]]]]], reply["caps"])
    usable = {line["target"]: line["usable"] for line in caps["y0"]["s"]["targets"]}
    assert usable[WOOL] is False and usable["glass_wool_24k"] is True
    plain = _limits(control_design())
    assert _red(plain, "y0", "s") == [] and caps["y0"]["s"]["targets"][1] == cast(
        dict[str, dict[str, dict[str, list[dict[str, object]]]]], plain["caps"])["y0"]["s"]["targets"][1]


def test_zone_range_depth_judgment_is_the_same_float_rule_as_the_search() -> None:
    """抓分區頁跟搜尋各用一把尺：分區頁照同一支 ``depth_fit.target_fit`` 判，跟搜尋取規格、可行判準同一條比法
    （設定層 ``exceeds_depth_cap``，#1202-1：只放過上限往上的下一個浮點數）。

    棉 0.1 加空腔 0.05 十進位剛好 0.15，相加得 0.15000000000000002，恰是 0.15 往上的下一個浮點數：搜尋現在收這一格，
    所以分區頁也收、不紅（舊期望是「0.15 紅」，那是搜尋還嚴格比時的答案；這題的原則是跟搜尋一樣，搜尋改了就跟著改）。
    明顯超過（上限 0.14）不收、紅；控制組：上限 0.15 往下一個浮點數，最淺排法比它多兩格浮點，是共用比法還一定要拒的
    最小那一格，不收、紅。"""
    given = ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.05, 0.2))
    edge = target_fit(WOOL, 0.15, SETTINGS, {}, {WOOL: given})
    assert edge.usable is True and edge.shallowest_m == pytest.approx(0.15)
    assert target_fit(WOOL, 0.15, SETTINGS, {}).usable is True
    under = math.nextafter(0.15, 0.0)
    for cap in (0.14, under):
        assert target_fit(WOOL, cap, SETTINGS, {}, {WOOL: given}).usable is False
    for cap, red in ((0.15, False), (0.14, True), (under, True)):
        document = _ranged({"y0@s": {"max_depth_m": cap, "ranges": {WOOL: {"porous_m": [0.1, 0.2], "cavity_m": [0.05, 0.2]}}}})
        assert bool(_red(_limits(document), "y0", "s")) is red


def test_zone_range_narrowed_shallowest_beyond_the_material_own_depth_is_red_without_a_cap() -> None:
    """沒有個案上限也要放得進材料自己的總深：48K 收窄到棉 0.2、空腔 0.15 起，最淺 0.35 超過 0.3。"""
    given = ZoneRange(porous_m=(0.2, 0.2), cavity_m=(0.15, 0.25))
    problem = range_problem(SETTINGS.family_by_id(WOOL), given, EXPORT)
    assert problem is not None and problem == ("收窄後的最淺排法 35 cm（最薄棉加空腔下界）放不進材料自己的總深度上限 30 cm；"
                                   "請把下限調小")
    lines = _red(_limits(_ranged({"ceiling@c": {"ranges": {WOOL: given.model_dump(mode="json")}}})), "ceiling", "c")
    assert [line["code"] for line in lines] == ["range_invalid"]


# ---- 控制組：沒寫範圍跟主線逐位相同 ----

def test_zone_range_absent_keeps_the_zone_page_reply_byte_for_byte() -> None:
    assert sha(limits_bytes()) == MAIN["limits"]


def test_zone_range_absent_keeps_plan_and_designs_byte_for_byte() -> None:
    """抓沒寫範圍時計畫、開跑參數或起跑設計多了東西。舊流程的帳本標頭、資料夾名、project.json 與預覽回覆在 test_old_flow_controls.py。"""
    plan = control_plan()
    designs = start_designs(control_scheme(), SETTINGS, presets_table(), plan.presets, mount=plan.request.mount, fixed=dict(plan.fixed_surfaces),
                            caps=dict(plan.max_depths), allowed=dict(plan.allowed), capabilities=CAPABILITIES, directivity=DIRECTIVITY,
                            ties=plan.ties)
    assert {"plan": sha(plan_bytes(plan)), "designs": sha(repr(designs).encode())} == {name: MAIN[name] for name in ("plan", "designs")}
