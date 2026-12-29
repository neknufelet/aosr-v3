"""深度上限太淺、一種材料都貼不上時，開搜尋前擋下的那一句（#2208 M2）：一兩句講完——哪一區、現在多少、至少要多少，
同一個原因的區合在一起，不把每一種材料各抄一遍。別種擋下的原因、以及不是「太淺」就講得完的（薄板沒填板厚）照舊整段講。
房間是考卷自己編的 109 號房尺寸。"""
from typing import cast

import pytest
from pydantic import TypeAdapter

from aosr.config.construction_presets import load_construction_presets
from aosr.config.paths import config_path
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, builtin_depth_targets, library_depth_targets, plan_search
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_limits import zone_limits
from aosr.materials.library import LibraryEntry
from aosr.materials.search_library import with_user_materials
from aosr.reporting.scheme import Scheme
from tests.engine.test_gui_zone_limits import PRESET, SETTINGS, _cut, _deep_user, _design

THIN = {"mode": "search", "max_depth_m": 0.03}
_ENTRY: TypeAdapter[LibraryEntry] = TypeAdapter(LibraryEntry)


def _refused(design: DesignSettings, *entries: LibraryEntry, fixed: str | None = PRESET) -> str:
    """這一份設計設定開搜尋時擋下的那一句（``entries`` 是另外自己填的材料）。"""
    settings, targets = SETTINGS, builtin_depth_targets(SETTINGS)
    if entries:
        settings = with_user_materials(SETTINGS, load_construction_presets(config_path("construction_presets.toml")), entries).settings
        targets = library_depth_targets(settings, entries)
    with pytest.raises(PlanRefused) as caught:
        plan_search(Scheme.model_validate(_cut(fixed)), design, GradientRequest(), settings, frozenset(targets.fixed), depth_targets=targets)
    return str(caught.value)


def test_one_zone_too_shallow_is_one_short_sentence() -> None:
    """一區太淺：一句講完區名、現在的上限、至少要多少，沒有一種一種材料重複，也沒有內部代號。"""
    said = _refused(_design(zones={"x0": {"auto1": THIN}}))
    assert said == "前牆「自動 auto1」深度上限 0.03 公尺太淺，至少要 0.05 公尺才貼得上材料"


def test_the_least_depth_named_is_really_enough() -> None:
    """句子上寫的「至少要」照著填就開得了；少一點點還是擋，兩個數字也看得出不一樣。"""
    scheme = Scheme.model_validate(_cut(PRESET))
    enough = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.05}}})
    assert plan_search(scheme, enough, GradientRequest(), SETTINGS).presets
    said = _refused(_design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.04999999}}}))
    assert said == "前牆「自動 auto1」深度上限 0.04999999 公尺太淺，至少要 0.05 公尺才貼得上材料"


def test_the_least_depth_follows_what_that_zone_may_use() -> None:
    """這一區只准一種較深的材料：至少要的是那一種的最淺排法（0.08），不是全部材料裡最淺的 0.05。"""
    only = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.06, "allowed": ["deep_rock_wool", "none"]}}})
    assert _refused(only, _deep_user()) == "前牆「自動 auto1」深度上限 0.06 公尺太淺，至少要 0.08 公尺才貼得上材料"
    fixed = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.06, "allowed": ["glass_wool_48k_50mm_gap100", "none"]}}})
    assert _refused(fixed) == "前牆「自動 auto1」深度上限 0.06 公尺太淺，至少要 0.15 公尺才貼得上材料"


def test_zones_with_the_same_reason_are_named_together() -> None:
    """幾區都太淺：上限一樣的合成一句、點名每一區；上限不一樣的分開講各自的數字，「才貼得上材料」只講一次。"""
    same = _design(room_max_depth_m=0.03, zones={"x0": {"auto1": {"mode": "search"}, "auto2": {"mode": "search"}}})
    assert _refused(same, fixed=None) == "前牆「自動 auto1」、前牆「自動 auto2」深度上限 0.03 公尺太淺，至少要 0.05 公尺才貼得上材料"
    apart = _design(zones={"x0": {"auto1": THIN, "auto2": {"mode": "search", "max_depth_m": 0.02}}})
    assert _refused(apart) == ("前牆「自動 auto1」深度上限 0.03 公尺太淺，至少要 0.05 公尺；"
                               "前牆「自動 auto2」深度上限 0.02 公尺太淺，至少要 0.05 公尺才貼得上材料")


def test_many_zones_stay_short() -> None:
    """整間都設太淺：點名前三區、講總共幾區，不把每一區都列出來。"""
    walls = {wall: {"whole_wall": {"mode": "search"}} for wall in ("ceiling", "xL", "y0", "yL")}
    said = _refused(_design(room_max_depth_m=0.03, zones={"x0": {"auto1": {"mode": "search"}}, **walls}), fixed=None)
    assert said.endswith("等 5 區深度上限 0.03 公尺太淺，至少要 0.05 公尺才貼得上材料") and said.count("「") == 3 and len(said) < 80, said


def test_many_different_limits_stay_short() -> None:
    """每一區上限都不一樣：講前三組，其餘只講還有幾區。"""
    walls = {wall: {"whole_wall": {"mode": "search", "max_depth_m": depth}} for wall, depth in (("xL", 0.02), ("y0", 0.025), ("yL", 0.035), ("ceiling", 0.04))}
    said = _refused(_design(zones={"x0": {"auto1": THIN}, **walls}))
    assert said.count("太淺，至少要 0.05 公尺") == 3 and said.endswith("才貼得上材料；另外還有 2 區也太淺"), said


def test_other_reasons_are_still_told_beside_it() -> None:
    """另一區是別的原因（固定的那一塊貼太深）：那一條照講、太淺的只加一句。"""
    design = _design(wall_max_depth_m={"x0": 0.03}, zones={"x0": {"z1": {"mode": "fixed"}, "auto1": {"mode": "search"}}})
    said = _refused(design)
    assert said.startswith("有超過限制的區（立面圖上標紅的），先改好再開：前牆「z1」：")
    assert said.endswith("；前牆「自動 auto1」深度上限 0.03 公尺太淺，至少要 0.05 公尺才貼得上材料")
    assert "玻璃棉（可調厚度與空腔）：不可用" not in said


def _board_of_unknown_thickness() -> LibraryEntry:
    layers = [{"kind": "board", "surface_mass_kg_m2": 7.5, "resistance_pa_s_m": 0.0},
              {"kind": "porous", "thickness_m": 0.02, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"}]
    return _ENTRY.validate_python({"kind": "fixed", "id": "own_board", "label": "自填板", "provenance": "model", "source": "自填",
                                   "material": {"kind": "assembly", "layers": layers, "backing": "rigid"}})


def test_a_reason_that_is_not_depth_keeps_its_own_words() -> None:
    """裡面有一種不是太淺（薄板沒填板厚、看不出多深）：放寬上限不是唯一的路，每一種的原因照舊列出來。"""
    design = _design(zones={"x0": {"auto1": THIN | {"allowed": ["glass_wool_48k", "own_board"]}}})
    said = _refused(design, _board_of_unknown_thickness())
    assert "沒有一種放得進深度上限" in said and "到材料設計補「板厚」" in said and "48K 玻璃棉" in said


def test_the_zone_page_keeps_its_own_detail() -> None:
    """03 分區頁自己那一格照舊逐種列（那一頁收成一句結論、點開才看細節）：這裡只改開搜尋前擋下的那一句。"""
    design = _design(zones={"x0": {"auto1": THIN}})
    result = zone_limits(_cut(PRESET), design.model_dump(mode="json"), depth_targets=lambda: builtin_depth_targets(SETTINGS))
    refusal, = cast(list[str], result["refusals"])
    assert refusal.startswith("前牆「自動 auto1」：程式能選的材料沒有一種放得進深度上限") and refusal.count("不可用——") == 3


def test_a_zone_backed_by_another_material_counts_that_material_too() -> None:
    """背後換成材料庫一筆的區：上限是從原牆量的，兩個數字都含背後那一筆，照著填就開得了。"""
    document = _cut(PRESET)
    zone = next(item for item in cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])["surface_zones_by_wall"])["x0"]
                if item["id"] == "auto1")
    wall = zone["material"]
    zone["material"] = {"kind": "assembly", "backing": "rigid",
                        "layers": [{"kind": "porous", "thickness_m": 0.1, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"}]}

    def design(depth: float) -> DesignSettings:
        item = ZoneDesign.model_validate({"mode": "search", "max_depth_m": depth, "backing_entry": "own", "backing_wall": wall,
                                          "allowed": ["glass_wool_48k", "none"]})
        return DesignSettings(scheme_id="room109", zones={"x0": {"auto1": item}})

    scheme = Scheme.model_validate(document)
    with pytest.raises(PlanRefused) as caught:
        plan_search(scheme, design(0.13), GradientRequest(), SETTINGS)
    assert str(caught.value) == "前牆「自動 auto1」深度上限 0.13 公尺太淺，至少要 0.15 公尺（含背後那一筆 0.1 公尺）才貼得上材料"
    assert plan_search(scheme, design(0.15), GradientRequest(), SETTINGS).presets
