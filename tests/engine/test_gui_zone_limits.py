"""超過限制的區塊標紅（#1111，#1082 第 1-4 段）：深度上限三層取最嚴並記是哪一層擋的、固定區貼太深是紅、
直接取代牆面的材料照實說比不了、位置（出界、太小、重疊、沒蓋滿）跟切牆面同一把判、可信範圍走材料頁同一條路
（物理拒算紅、醒目提醒只警告）；設計設定新欄位沒給時存檔逐位不變；開搜尋的參數照三層帶深度上限、請求只能更嚴、
有紅就不開。房間一律用 109 號房的長寬高。"""
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Literal, cast

import pytest
from pydantic import TypeAdapter, ValidationError
from starlette.testclient import TestClient
import httpx

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.product_air import product_air_environment
from aosr.gradient.fixed_surfaces import designs_with_max_depths
from aosr.gradient.run import designs_for, scene_wall_materials
from aosr.gui.app import GuiSettings, create_app
from aosr.config.construction_presets import load_construction_presets
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, builtin_depth_targets, fixed_depths, library_depth_targets, plan_search, start_arguments
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_edit import MIN_SIDE_M, CutBox, cut_wall
from aosr.gui.zone_limits import DepthCap, DepthTargets, added_depth, depth_cap, range_target, saved_refusals, zone_limits
from aosr.materials import library
from aosr.materials.construction_models import Assembly, MountedOnWall, SurfaceMaterial
from aosr.materials.library import FixedEntry, builtin_entries
from aosr.materials.search_library import with_user_materials
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._construction_gui_server import real_server
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._surface_zone_cases import NEW, ROOM_109, room109_document

PRESET = "glass_wool_48k_50mm"          # 50 mm 玻璃棉，貼在原牆上總深 0.05 m
DEEP = "glass_wool_48k_50mm_gap100"     # 50 mm 玻璃棉＋100 mm 空腔，總深 0.15 m
SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
TARGETS = builtin_depth_targets(SETTINGS)
_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
_SURFACE: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
Doc = dict[str, object]


def _zones(document: Doc) -> dict[str, list[dict[str, object]]]:
    return cast(dict[str, list[dict[str, object]]], cast(Doc, document["scene"])[NEW])


def _layers(material_id: str) -> list[object]:
    entry = next(item for item in builtin_entries() if item.id == material_id)
    assert isinstance(entry, FixedEntry) and isinstance(entry.material, Assembly)
    return cast(list[object], entry.material.model_dump(mode="json")["layers"])


def _cut(fixed: str | None = DEEP) -> Doc:
    """x0 牆左下畫 z1（1.0×1.2 m），其餘自動補滿；z1 貼一組固定材料（貼在原牆上）。"""
    document = room109_document()
    zones = cut_wall(document, "x0", [CutBox(id="z1", u_m=(0.0, 1.0), v_m=(0.0, 1.2))])["zones"]
    _zones(document)["x0"] = cast(list[dict[str, object]], zones)
    if fixed is not None:
        z1 = next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")
        z1["material"] = {"kind": "mounted_on_wall", "layers": _layers(fixed), "wall": z1["material"]}
    return document


def _design(**fields: object) -> DesignSettings:
    return DesignSettings.model_validate({"scheme_id": "room109", **fields})


def _lines(result: dict[str, object], wall: str, zone: str) -> list[dict[str, str]]:
    return cast(dict[str, dict[str, list[dict[str, str]]]], result["zones"]).get(wall, {}).get(zone, [])


def _codes(result: dict[str, object], wall: str, zone: str) -> list[str]:
    return [line["code"] for line in _lines(result, wall, zone)]


# ---- 深度上限三層 ----

def test_depth_cap_takes_the_smallest_of_three_and_names_the_level() -> None:
    zone = {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.12}}}
    assert depth_cap(None, "x0", "z1") is None
    assert depth_cap(_design(), "x0", "z1") is None
    assert depth_cap(_design(room_max_depth_m=0.2), "x0", "z1") == DepthCap(0.2, "room")
    assert depth_cap(_design(room_max_depth_m=0.2, wall_max_depth_m={"x0": 0.1}), "x0", "z1") == DepthCap(0.1, "wall")
    assert depth_cap(_design(room_max_depth_m=0.2, wall_max_depth_m={"x0": 0.1}, zones=zone), "x0", "z1") == DepthCap(0.1, "wall")
    assert depth_cap(_design(room_max_depth_m=0.2, wall_max_depth_m={"x0": 0.15}, zones=zone), "x0", "z1") == DepthCap(0.12, "zone")
    # 別面、別區不受這面這一塊的值影響；一樣小時取範圍最小的那一層
    assert depth_cap(_design(room_max_depth_m=0.2, wall_max_depth_m={"x0": 0.1}, zones=zone), "y0", "z1") == DepthCap(0.2, "room")
    assert depth_cap(_design(room_max_depth_m=0.12, wall_max_depth_m={"x0": 0.12}, zones=zone), "x0", "z1") == DepthCap(0.12, "zone")
    assert depth_cap(_design(room_max_depth_m=0.12, wall_max_depth_m={"x0": 0.12}), "x0", "z1") == DepthCap(0.12, "wall")


@pytest.mark.parametrize("fields", [{"room_max_depth_m": 0.0}, {"room_max_depth_m": -0.1}, {"wall_max_depth_m": {"x0": 0.0}},
                                    {"wall_max_depth_m": {"wall9": 0.1}}, {"room_max_depth_m": float("inf")},
                                    {"zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.0}}}}])
def test_depth_limits_must_be_positive_finite_and_on_a_real_wall(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _design(**fields)


def test_designs_without_depth_limits_save_byte_for_byte_as_before() -> None:
    """新欄位沒給時存檔不多一格：跟加欄位前那一版寫出來的字串一樣（逐字釘死）。"""
    design = _design(zones={"x0": {"z1": {"mode": "search", "allowed": ["glass_wool_48k", "none"]}, "auto1": {"mode": "keep_original"}}},
                     original_scheme_id="room109-original")
    assert design.model_dump_json() == ('{"schema_version":"aosr.zone_design.v1","scheme_id":"room109","zones":{"x0":{"z1":{"mode":"search",'
                                        '"allowed":["glass_wool_48k","none"]},"auto1":{"mode":"keep_original"}}},'
                                        '"original_scheme_id":"room109-original"}')
    limited = _design(room_max_depth_m=0.2, wall_max_depth_m={"x0": 0.1}, zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05}}})
    assert DesignSettings.model_validate_json(limited.model_dump_json()) == limited
    assert json.loads(limited.model_dump_json())["wall_max_depth_m"] == {"x0": 0.1}


# ---- 固定區的深度 ----

def test_added_depth_counts_only_layers_mounted_on_the_wall() -> None:
    document = _cut()
    z1 = next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")
    mounted = MountedOnWall.model_validate(z1["material"])
    assert added_depth(mounted) == pytest.approx(0.15)
    assert added_depth(MountedOnWall.model_validate({**cast(dict[str, object], z1["material"]), "layers": _layers(PRESET)})) == pytest.approx(0.05)
    # 直接取代牆面的（原牆本身、固定阻抗）看不出貼了多深
    assert added_depth(mounted.wall) is None


@pytest.mark.parametrize(("fields", "level", "word"), [
    ({"wall_max_depth_m": {"x0": 0.1}}, "wall", "這面牆"),
    ({"zones": {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.12}}}, "room_max_depth_m": 0.3}, "zone", "這一塊"),
    ({"room_max_depth_m": 0.1, "wall_max_depth_m": {"y0": 0.05}}, "room", "房間預設"),
])
def test_fixed_zone_mounted_deeper_than_its_cap_is_red_and_names_the_level(fields: dict[str, object], level: str, word: str) -> None:
    result = zone_limits(_cut(), _design(**fields).model_dump(mode="json"))
    assert _codes(result, "x0", "z1") == ["depth_over"]
    line = _lines(result, "x0", "z1")[0]
    assert line["level"] == "red" and "0.15 公尺" in line["text"] and f"{word}的上限" in line["text"]
    assert result["red"] == 1 and "前牆「z1」" in cast(list[str], result["refusals"])[0]
    assert cast(dict[str, dict[str, dict[str, object]]], result["caps"])["x0"]["z1"]["level"] == level


def test_an_uncut_wall_fixed_too_deep_is_red_on_the_page_and_at_the_search() -> None:
    """整面沒切（方案裡那一面只有一筆「整面」）：一樣比、一樣擋；示範最常見的就是這一種。"""
    document = room109_document()
    whole = _zones(document)["y0"][0]
    whole["material"] = {"kind": "mounted_on_wall", "layers": _layers(DEEP), "wall": whole["material"]}
    design = _design(room_max_depth_m=0.1, zones={"x0": {"whole_wall": {"mode": "search"}}})
    result = zone_limits(document, design.model_dump(mode="json"))
    assert [(line["code"], line["level"]) for line in _lines(result, "y0", "whole_wall")] == [("depth_over", "red")]
    assert result["refusals"] == ["左牆「整面」：" + _lines(result, "y0", "whole_wall")[0]["text"]]
    with pytest.raises(PlanRefused, match="左牆「整面」"):
        plan_search(_scheme(document), design, GradientRequest(), SETTINGS)


def test_fixed_zone_within_its_cap_and_zones_without_caps_pass() -> None:
    assert zone_limits(_cut(PRESET), _design(wall_max_depth_m={"x0": 0.1}).model_dump(mode="json"))["red"] == 0
    assert zone_limits(_cut(), _design().model_dump(mode="json"))["red"] == 0
    assert zone_limits(_cut(), None)["red"] == 0
    # 剛好等於上限不算超過（0.05+0.1 在浮點不是正好 0.15，也要過）
    assert zone_limits(_cut(), _design(wall_max_depth_m={"x0": 0.15}).model_dump(mode="json"))["red"] == 0


def test_replacing_materials_say_the_cap_cannot_be_compared_and_do_not_go_red() -> None:
    """自動補的兩塊是原牆（固定阻抗，直接取代牆面）：看不出貼了多深，照實寫比不了，不標紅、也不拿原牆厚度比。"""
    result = zone_limits(_cut(None), _design(room_max_depth_m=0.01).model_dump(mode="json"))
    assert result["red"] == 0
    for zone in ("z1", "auto1", "auto2"):
        assert [(line["code"], line["level"]) for line in _lines(result, "x0", zone)] == [("depth_not_comparable", "note")]
    assert "比不了" in _lines(result, "x0", "z1")[0]["text"]


def test_keep_original_zones_have_no_cap_and_search_zones_report_theirs() -> None:
    design = _design(room_max_depth_m=0.01, zones={"x0": {"auto1": {"mode": "search"}, "auto2": {"mode": "keep_original"}}})
    result = zone_limits(_cut(None), design.model_dump(mode="json"))
    caps = cast(dict[str, dict[str, dict[str, object]]], result["caps"])["x0"]
    assert caps["auto1"] == {"value_m": 0.01, "level": "room", "words": "0.01 公尺（房間預設的上限）"}
    assert "auto2" not in caps and _lines(result, "x0", "auto1") == [] and _lines(result, "x0", "auto2") == []


# ---- 位置：跟切牆面同一把 ----

def test_zones_outside_a_shrunk_wall_are_red() -> None:
    document = _cut(PRESET)
    cast(dict[str, float], cast(Doc, document["scene"])["room_m"])["Ly"] = 0.9   # x0 牆寬 4.42 → 0.9 公尺
    result = zone_limits(document)
    assert "outside" in _codes(result, "x0", "z1") and "outside" in _codes(result, "x0", "auto1")
    assert "現在寬 0.9" in _lines(result, "x0", "z1")[0]["text"]
    assert cast(int, result["red"]) >= 2


def test_too_small_and_overlapping_zones_are_red_and_gaps_red_the_wall() -> None:
    document = _cut(PRESET)
    zones = _zones(document)["x0"]
    z1 = next(zone for zone in zones if zone["id"] == "z1")
    z1["u_m"] = [0.0, MIN_SIDE_M - 0.01]                  # 太小（也留出一條縫）
    result = zone_limits(document)
    assert _codes(result, "x0", "z1") == ["too_small"]
    z1["u_m"] = [0.0, 1.0]
    overlapping = deepcopy(z1) | {"id": "z2", "u_m": [0.5, 1.5]}
    zones.append(overlapping)
    result = zone_limits(document)
    assert "overlap" in _codes(result, "x0", "z1") and "overlap" in _codes(result, "x0", "z2")
    assert "跟 z1 重疊" in [line["text"] for line in _lines(result, "x0", "z2")]
    zones.remove(overlapping)
    z1["v_m"] = [0.0, 1.0]                                  # 上緣往下：z1 跟自動補的那一塊之間留空
    result = zone_limits(document)
    assert [line["code"] for line in cast(dict[str, list[dict[str, str]]], result["walls"])["x0"]] == ["not_covered"]
    assert _lines(result, "x0", "z1") == []


def test_a_clean_cut_has_no_place_problems_and_bad_rooms_are_reported_not_raised() -> None:
    assert zone_limits(_cut(PRESET))["red"] == 0
    broken = room109_document()
    cast(dict[str, object], cast(Doc, broken["scene"])["room_m"])["Lx"] = None
    result = zone_limits(broken)
    assert result["status"] == "room" and result["red"] == 0


def test_a_malformed_design_is_red_not_an_error() -> None:
    result = zone_limits(_cut(), {"scheme_id": "room109", "room_max_depth_m": -1})
    assert result["red"] == 1 and "深度上限要填大於 0" in cast(list[str], result["refusals"])[0]




def _rebuilt_order(result: dict[str, object]) -> list[str]:
    """照回覆本身排出擋下的每一條（畫面 zone_limits.js 的 refusalSpans 同一個排法）：最上層（``design`` 每一條）、
    整面紅的（``walls`` 逐面）、各區紅的（``zones`` 逐面逐區），面與區照回覆裡的順序。"""
    design = cast(list[dict[str, str]], result["design"])
    walls = cast(dict[str, list[dict[str, str]]], result["walls"])
    zones = cast(dict[str, dict[str, list[dict[str, str]]]], result["zones"])
    return ([line["text"] for line in design]
            + [line["text"] for lines in walls.values() for line in lines if line["level"] == "red"]
            + [line["text"] for items in zones.values() for lines in items.values() for line in lines if line["level"] == "red"])


def _no_library() -> DepthTargets:
    raise ValueError("考卷編的：材料庫讀不進來")


def test_refusals_come_in_the_order_the_reply_itself_lays_out(tmp_path: Path) -> None:
    """#1265 單元 3 之二收尾第二趟 A：畫面不比對字串，照回覆本身認擋下的每一條屬於誰（哪幾條是最上層、哪一面整面、哪一面的區），
    靠的是 ``refusals`` 的排法：``design`` 每一條、``walls`` 逐面紅的、``zones`` 逐面逐區紅的，條數、順序都跟 ``refusals`` 一樣
    （每一條是「牆名：」「區名：」接原文，或最上層的原文本身）。四種都考：設計設定格式不對、材料庫讀不進來（逐區走到一半才加進
    最上層）、沒蓋滿（整面）、貼太深（一區），另加兩面都有紅的。"""
    document = _cut(PRESET)
    z1 = next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")
    z1["v_m"] = [0.0, 1.0]                                                       # x0：z1 與上面那塊之間留空 → 整面紅
    for wall in ("y0", "xL"):                                                    # 兩面整面貼 0.15
        whole = _zones(document)[wall][0]
        whole["material"] = {"kind": "mounted_on_wall", "layers": _layers(DEEP), "wall": whole["material"]}
    capped = _design(room_max_depth_m=0.1, zones={"yL": {"whole_wall": {"mode": "search"}}}).model_dump(mode="json")
    replies = [zone_limits(document, {"scheme_id": "room109", "room_max_depth_m": -1}),
               zone_limits(document, capped),
               zone_limits(document, capped, depth_targets=_no_library)]
    codes = [[line["code"] for line in cast(list[dict[str, str]], reply["design"])] for reply in replies]
    assert codes == [["design_invalid"], [], ["materials_unreadable"]]
    for reply in replies:
        refusals = cast(list[str], reply["refusals"])
        rebuilt = _rebuilt_order(reply)
        assert len(rebuilt) == len(refusals) == reply["red"], (rebuilt, refusals)
        assert all(refusal.endswith(text) for refusal, text in zip(refusals, rebuilt, strict=True)), (rebuilt, refusals)
    assert [refusal.split("：")[0] for refusal in cast(list[str], replies[1]["refusals"])] == ["前牆", "後牆「整面」", "左牆「整面」"]

# ---- 可信範圍：材料頁同一條路 ----

def _fake(status: str, calls: list[SurfaceMaterial], **extra: object) -> Callable[[SurfaceMaterial], dict[str, object]]:
    def check(material: SurfaceMaterial) -> dict[str, object]:
        calls.append(material)
        return {"status": status, **extra}
    return check


def test_range_check_sees_only_the_mounted_layers_once_per_material() -> None:
    document = _cut(PRESET)
    for zone in _zones(document)["x0"]:            # 三塊都貼同一組：只查一次
        if zone["id"] != "z1":
            zone["material"] = deepcopy(next(item for item in _zones(document)["x0"] if item["id"] == "z1")["material"])
    calls: list[SurfaceMaterial] = []
    result = zone_limits(document, None, _fake("drawn", calls, warnings=[]))
    assert result["red"] == 0 and len(calls) == 1
    assert calls[0] == Assembly(layers=MountedOnWall.model_validate(_zones(document)["x0"][0]["material"]).layers, backing="rigid")
    # 搜尋與保留原牆的區不查（那一區在方案裡放的是原牆）
    calls.clear()
    design = _design(zones={"x0": {"z1": {"mode": "search"}, "auto1": {"mode": "keep_original"}, "auto2": {"mode": "search"}}})
    zone_limits(document, design.model_dump(mode="json"), _fake("drawn", calls, warnings=[]))
    assert calls == []


def test_uncomputable_is_red_strong_warnings_only_warn_and_no_precision_is_said() -> None:
    document = _cut(PRESET)
    result = zone_limits(document, None, _fake("uncomputable", [], message="這組參數算不出吸音曲線：流阻超出手動試算範圍"))
    assert [(line["code"], line["level"]) for line in _lines(result, "x0", "z1")] == [("range_uncomputable", "red")]
    assert result["red"] == 1
    warnings = [{"level": "strong", "code": "komatsu_flow_below_samples", "text": "第 1 層：流阻低於原研究樣品範圍"},
                {"level": "note", "code": "komatsu_frequency_extrapolation", "text": "外推"}]
    result = zone_limits(document, None, _fake("drawn", [], warnings=warnings))
    assert [(line["code"], line["level"]) for line in _lines(result, "x0", "z1")] == [("komatsu_flow_below_samples", "warn")]
    assert result["red"] == 0 and "不擋" in _lines(result, "x0", "z1")[0]["text"]
    result = zone_limits(document, None, _fake("no_precision", []))
    assert [(line["code"], line["level"]) for line in _lines(result, "x0", "z1")] == [("range_unchecked", "note")]


def test_range_target_skips_materials_without_registered_ranges() -> None:
    wall = MountedOnWall.model_validate(next(zone for zone in _zones(_cut(PRESET))["x0"] if zone["id"] == "z1")["material"])
    assert range_target(wall) == Assembly(layers=wall.layers, backing="rigid")
    assert range_target(wall.wall) is None                   # 固定阻抗：沒有範圍可查
    fabric = MountedOnWall.model_validate({**wall.model_dump(mode="json"), "layers": _layers("fabric_pet_a_gap100")})
    assert range_target(fabric) is None                      # 布＋空腔：沒有小松層、沒登記範圍
    carpet = next(item for item in builtin_entries() if item.id == "carpet_on_concrete")
    assert isinstance(carpet, FixedEntry) and isinstance(carpet.material, Assembly)
    assert range_target(carpet.material) == carpet.material   # 直接取代的組合照原樣查


# ---- 開搜尋：三層帶進參數、請求只能更嚴、有紅不開 ----

def _scheme(document: Doc) -> Scheme:
    return Scheme.model_validate(document)


def test_plan_carries_design_caps_for_search_zones_and_requests_can_only_tighten() -> None:
    scheme = _scheme(_cut(PRESET))
    design = _design(room_max_depth_m=0.2, wall_max_depth_m={"x0": 0.1},
                     zones={"x0": {"auto1": {"mode": "search"}, "auto2": {"mode": "search", "max_depth_m": 0.08}}})
    plan = plan_search(scheme, design, GradientRequest(), SETTINGS)
    assert plan.max_depths == {"x0@auto1": 0.1, "x0@auto2": 0.08}
    assert plan.depth_sources == {"x0@auto1": "wall", "x0@auto2": "zone"}
    looser = plan_search(scheme, design, GradientRequest(max_depths={"x0": {"auto1": 0.3, "auto2": 0.05}}), SETTINGS)
    assert looser.max_depths == {"x0@auto1": 0.1, "x0@auto2": 0.05}
    assert looser.depth_sources == {"x0@auto1": "wall", "x0@auto2": "request"}


def test_plans_without_design_caps_are_written_as_before() -> None:
    scheme = _scheme(_cut(PRESET))
    design = _design(zones={"x0": {"auto1": {"mode": "search"}}})
    plan = plan_search(scheme, design, GradientRequest(max_depths={"x0": {"auto1": 0.1}}), SETTINGS)
    assert plan.max_depths == {"x0@auto1": 0.1} and plan.depth_sources == {}
    assert "depth_sources" not in json.loads(plan.model_dump_json())


def test_a_fixed_zone_over_its_cap_refuses_the_search() -> None:
    scheme = _scheme(_cut())
    design = _design(wall_max_depth_m={"x0": 0.1}, zones={"x0": {"auto1": {"mode": "search"}}})
    with pytest.raises(PlanRefused, match=r"有超過限制的區.*前牆「z1」.*0\.15 公尺"):
        plan_search(scheme, design, GradientRequest(), SETTINGS)


def test_caps_deeper_than_the_family_take_the_stricter_and_too_shallow_caps_are_red() -> None:
    """#1082 段 2-4（取代 1-4 那一題現況釘）：個案上限比家族自己的上限大，引擎取較嚴的那一個、不拒收；
    比每一組最淺排法都淺，頁面標紅、開跑擋，同一句講是哪一條擋住。"""
    scheme = _scheme(_cut(PRESET))
    kept = scene_wall_materials(scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    designs = designs_for((None,) * len(kept), SETTINGS, kept=kept)
    upper = max(family.max_total_depth_m for family in SETTINGS.family)
    assert designs_with_max_depths(designs, SETTINGS, {"x0@auto1": upper + 0.1})
    thinnest = min(family.thicknesses_m[0] for family in SETTINGS.family)
    design = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": thinnest / 2}}})
    assert zone_limits(_cut(PRESET), design.model_dump(mode="json"))["red"] == 0  # 沒給材料組：照 1-4 不判這一項
    result = zone_limits(_cut(PRESET), design.model_dump(mode="json"), depth_targets=lambda: TARGETS)
    assert result["red"] == 1 and _codes(result, "x0", "auto1") == ["depth_no_group"]
    refusal = cast(list[str], result["refusals"])[0]
    assert refusal.startswith("前牆「自動 auto1」：程式能選的材料沒有一種放得進深度上限")
    assert "0.025 公尺（這一塊的上限）比這一組最淺排法 0.05 公尺還淺（個案上限擋住）" in refusal
    with pytest.raises(PlanRefused, match="沒有一種放得進深度上限"):
        plan_search(scheme, design, GradientRequest(), SETTINGS)


def _deep_user() -> library.OptimizableEntry:
    """最淺排法 0.08 m（最薄 0.05 m＋空腔下界 0.03 m）、自己的上限 0.15 m 的使用者可最佳化材料。"""
    return cast(library.OptimizableEntry, _ENTRY.validate_python({
        "kind": "optimizable", "id": "deep_rock_wool", "label": "深背岩棉（自填）", "provenance": "model", "source": "自填",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.03, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15}))


def _user_targets() -> DepthTargets:
    chosen = with_user_materials(SETTINGS, load_construction_presets(config_path("construction_presets.toml")), (_deep_user(),))
    return library_depth_targets(chosen.settings, (_deep_user(),))


def test_each_group_gets_its_own_effective_cap_and_blocker() -> None:
    """抓生效上限沒有逐組取較嚴、沒寫哪一條擋住、部分放不下被當成紅。"""
    targets = _user_targets()
    design = _design(room_max_depth_m=0.2, zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.06},
                                                         "auto2": {"mode": "search"}}})
    result = zone_limits(_cut(PRESET), design.model_dump(mode="json"), depth_targets=lambda: targets)
    assert result["red"] == 0
    caps = cast(dict[str, dict[str, dict[str, object]]], result["caps"])["x0"]
    shallow = cast(list[dict[str, object]], caps["auto1"]["targets"])
    assert [(line["target"], line["usable"]) for line in shallow] == [
        ("glass_wool_48k", True), ("glass_wool_24k", True), ("glass_wool_96k", True), ("deep_rock_wool", False)]
    assert shallow[0]["text"] == "48K 玻璃棉（可調厚度與空腔）：生效 0.06 公尺（這一塊的上限擋住；材料組自己 0.3 公尺比較寬）"
    assert shallow[3]["text"] == ("深背岩棉（自填）：不可用——深度上限 0.06 公尺（這一塊的上限）比這一組最淺排法 0.08 公尺還淺"
                                  "（個案上限擋住）")
    room = cast(list[dict[str, object]], caps["auto2"]["targets"])
    assert (room[3]["effective_m"], room[3]["blocker"]) == (0.15, "material")
    assert room[3]["text"] == "深背岩棉（自填）：生效 0.15 公尺（材料組自己的上限擋住；0.2 公尺（房間預設的上限）比較寬）"
    assert (room[0]["effective_m"], room[0]["blocker"]) == (0.2, "case")


def test_plan_drops_groups_that_do_not_fit_and_skips_them_as_start() -> None:
    """抓放不下的組照樣進 --allowed、起點挑到放不下的那一組（命令列開跑前才拒收）、清單只剩不貼時照樣開。"""
    targets = _user_targets()
    scheme = _scheme(_cut(PRESET))
    fixed_ids = frozenset(targets.fixed)
    design = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.06,
                                             "allowed": ["deep_rock_wool", "glass_wool_24k", "glass_wool_48k_50mm_gap100", "none"]}}})
    plan = plan_search(scheme, design, GradientRequest(), targets.settings, fixed_ids, depth_targets=targets)
    assert plan.allowed == {"x0@auto1": ("glass_wool_24k", "none")}
    assert plan.presets[plan.surfaces.index("x0@auto1")] == "glass_wool_24k_50mm"
    lines = plan.depth_targets["x0@auto1"]
    assert [(line.target, line.usable) for line in lines] == [
        ("deep_rock_wool", False), ("glass_wool_24k", True), ("fixed:glass_wool_48k_50mm_gap100", False)]
    assert lines[2].text == "48K 玻璃棉 50 mm＋100 mm 空腔：不可用——總深 0.15 公尺超過深度上限 0.06 公尺（這一塊的上限）（個案上限擋住）"
    assert "--allowed" in start_arguments(plan) and "x0@auto1=glass_wool_24k,none" in start_arguments(plan)
    # 沒寫清單：選定家族放不下就挑設定檔順序第一個放得下的；清單照舊不寫（命令列換樣板時自己濾）
    free = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.06}}})
    plan = plan_search(scheme, free, GradientRequest(family="deep_rock_wool"), targets.settings, fixed_ids, depth_targets=targets)
    assert plan.presets[plan.surfaces.index("x0@auto1")] == "glass_wool_48k_50mm_gap50" and plan.allowed == {}
    # 清單只剩不貼：不貼不算救，紅
    only = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.06, "allowed": ["deep_rock_wool", "none"]}}})
    with pytest.raises(PlanRefused, match="前牆「自動 auto1」：程式能選的材料沒有一種放得進"):
        plan_search(scheme, only, GradientRequest(), targets.settings, fixed_ids, depth_targets=targets)


def test_a_tighter_request_cap_is_judged_too() -> None:
    """抓開跑頁另填的上限更嚴時，沒重判材料組放不放得下（命令列開跑前才拒收）。"""
    design = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.2}}})
    with pytest.raises(PlanRefused, match="0.01 公尺（這一跑另填的上限）比這一組最淺排法"):
        plan_search(_scheme(_cut(PRESET)), design, GradientRequest(max_depths={"x0": {"auto1": 0.01}}), SETTINGS)


def test_route_judges_groups_from_the_library_and_says_when_it_cannot(tmp_path: Path) -> None:
    """抓網址沒接材料庫（使用者材料放不下不標）、材料庫壞掉時回 500 或當成放得下。"""
    (tmp_path / "materials.json").write_text(library.dump_user_library((_deep_user(),)), encoding="utf-8")
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    design = _design(zones={"x0": {"auto1": {"mode": "search", "max_depth_m": 0.06}}}).model_dump(mode="json")
    body = client.post("/api/zone-limits", json={"scheme": _cut(PRESET), "design": design}).json()
    lines = body["caps"]["x0"]["auto1"]["targets"]
    assert body["red"] == 0 and lines[-1]["label"] == "深背岩棉（自填）" and lines[-1]["usable"] is False
    (tmp_path / "materials.json").write_text("{壞掉", encoding="utf-8")
    response = client.post("/api/zone-limits", json={"scheme": _cut(PRESET), "design": design})
    assert response.status_code == 200 and response.json()["red"] == 1
    assert "查不了最佳化材料的區放不放得下清單裡的材料、也認不出指定材料的區是不是選了材料庫的材料" in response.json()["refusals"][0]
    fixed_only = _design(zones={"x0": {"auto1": {"mode": "fixed"}}}).model_dump(mode="json")
    assert client.post("/api/zone-limits", json={"scheme": _cut(PRESET), "design": fixed_only}).json()["red"] == 0


# ---- 網址：內容有問題一律 200 照講 ----

def test_route_answers_drafts_with_200_and_refuses_non_json(tmp_path: Path) -> None:
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    response = client.post("/api/zone-limits", json={"scheme": _cut(), "design": _design(wall_max_depth_m={"x0": 0.1}).model_dump(mode="json")})
    assert response.status_code == 200 and response.json()["red"] == 1
    half = room109_document()
    cast(dict[str, object], cast(Doc, half["scene"])["room_m"])["Lz"] = "abc"
    assert client.post("/api/zone-limits", json={"scheme": half}).status_code == 200
    assert client.post("/api/zone-limits", content=b"nope", headers={"content-type": "application/json"}).status_code == 400
    assert client.post("/api/zone-limits", json={"design": {}}).status_code == 400
    assert ROOM_109["Ly"] > 1.0


def test_the_search_page_preview_refuses_a_saved_design_with_red_zones(tmp_path: Path) -> None:
    """存好的方案裡固定區貼太深：搜尋頁要開跑參數那一步就被擋（400、原文照講），不必等按開跑。"""
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    (tmp_path / "schemes" / "room109.json").write_text(_scheme(_cut()).model_dump_json(), encoding="utf-8")
    design = _design(wall_max_depth_m={"x0": 0.1}, zones={"x0": {"auto1": {"mode": "search"}}})
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())
    client = TestClient(create_app(settings), base_url="http://127.0.0.1")
    response = client.post("/api/gradient/schemes/room109/plan", json={})
    assert response.status_code == 400 and "有超過限制的區" in response.json()["error"]
    (tmp_path / "designs" / "room109.json").write_text(_design(wall_max_depth_m={"x0": 0.2}, zones={"x0": {"auto1": {"mode": "search"}}})
                                                     .model_dump_json(), encoding="utf-8")
    response = client.post("/api/gradient/schemes/room109/plan", json={})
    assert response.status_code == 200, response.text
    assert response.json()["plan"]["max_depths"] == {"x0@auto1": 0.2}
    assert response.json()["plan"]["depth_sources"] == {"x0@auto1": "wall"}


def test_the_real_entry_checks_the_trust_range_the_same_way_as_the_material_page(tmp_path: Path) -> None:
    """正式網頁入口開機就開雙精度：可信範圍真的算（材料頁那三個流阻值）。內建玻璃棉在範圍內、什麼都不說；
    流阻 5000 低於原研究樣品，警告不擋；3000 低於手動試算下限，物理拒算，紅。"""
    def flow(value: float) -> Doc:
        document = _cut(PRESET)
        z1 = next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")
        layers = cast(list[dict[str, object]], cast(Doc, z1["material"])["layers"])
        layers[0]["flow_resistivity_pa_s_m2"] = value
        return document

    with real_server(tmp_path) as base, httpx.Client(trust_env=False, timeout=60) as client:
        def ask(document: Doc) -> list[tuple[str, str]]:
            response = client.post(f"{base}/api/zone-limits", json={"scheme": document})
            assert response.status_code == 200, response.text
            return [(line["code"], line["level"]) for line in _lines(response.json(), "x0", "z1")]

        assert ask(_cut(PRESET)) == []
        assert ask(flow(5000.0)) == [("komatsu_flow_below_samples", "warn")]
        assert ask(flow(3000.0)) == [("range_uncomputable", "red")]


def test_building_a_surrogate_refuses_red_designs_too(tmp_path: Path) -> None:
    """建替身也走開跑同一份計畫：有紅照講、400，不是 500。"""
    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    scheme = _scheme(_cut())
    scheme = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})})
    (tmp_path / "schemes" / "room109.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    design = _design(wall_max_depth_m={"x0": 0.1}, zones={"x0": {"auto1": {"mode": "search"}}})
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    response = client.post("/api/gradient/schemes/room109/surrogate/plan", json={})
    assert response.status_code == 400 and "有超過限制的區" in response.json()["error"]


def test_the_real_entry_refuses_to_plan_a_search_over_an_uncomputable_fixed_material(tmp_path: Path) -> None:
    """頁面上物理拒算是紅：伺服器開跑那一步也擋（同一把，帶可信範圍）；在範圍內的照常回計畫。"""
    document = _cut(PRESET)
    z1 = next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")
    cast(list[dict[str, object]], cast(Doc, z1["material"])["layers"])[0]["flow_resistivity_pa_s_m2"] = 3000.0
    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    scheme = _scheme(document)    # 建替身要方案有低頻軸
    scheme = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH})})
    (tmp_path / "schemes" / "room109.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    design = _design(zones={"x0": {"auto1": {"mode": "search"}}})
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    with real_server(tmp_path) as base, httpx.Client(trust_env=False, timeout=60) as client:
        for path in ("plan", "surrogate/plan"):
            response = client.post(f"{base}/api/gradient/schemes/room109/{path}", json={})
            assert response.status_code == 400, (path, response.text)
            assert "前牆「z1」" in response.json()["error"] and "算不出吸音曲線" in response.json()["error"], path
        (tmp_path / "schemes" / "room109.json").write_text(_scheme(_cut(PRESET)).model_dump_json(), encoding="utf-8")
        # 在範圍內就過了限制這一關（考卷行程連不上使用者的服務匯流排，下一步查「現在有沒有一跑在算」會回 503，那不是這一段的事）
        again = client.post(f"{base}/api/gradient/schemes/room109/plan", json={})
        assert "有超過限制的區" not in again.text and "算不出吸音曲線" not in again.text, again.text


def test_sources_stay_when_requests_tighten_every_design_cap() -> None:
    """設計設定有給上限、請求把每一區都收得更嚴：照記「請求」，不當成沒給過（審查 #1111 抓到的）。"""
    plan = plan_search(_scheme(_cut(PRESET)), _design(room_max_depth_m=0.1, zones={"x0": {"auto1": {"mode": "search"}}}),
                       GradientRequest(max_depths={"x0": {"auto1": 0.05}}), SETTINGS)
    assert plan.max_depths == {"x0@auto1": 0.05} and plan.depth_sources == {"x0@auto1": "request"}


def test_a_zone_list_with_a_non_object_is_reported_not_raised() -> None:
    document = _cut(PRESET)
    _zones(document)["x0"].append(cast(dict[str, object], "z9"))
    result = zone_limits(document)
    assert [line["code"] for line in cast(dict[str, list[dict[str, str]]], result["walls"])["x0"]] == ["unreadable"]
    assert result["red"] == 1


def test_refusals_name_walls_and_zones_as_the_page_shows_them() -> None:
    """擋下的原文（表上方那行總述、開跑被擋的回覆）用畫面上的牆名與區名，不露 x0、whole_wall 這類內部代號。"""
    import re
    document = _cut()                                                  # x0：z1 貼太深
    whole = _zones(document)["y0"][0]                                  # y0 沒切：整面貼太深
    whole["material"] = {"kind": "mounted_on_wall", "layers": _layers(DEEP), "wall": whole["material"]}
    cast(dict[str, float], cast(Doc, document["scene"])["room_m"])["Ly"] = 0.9   # x 起點牆變窄：自動補的那塊出界
    result = zone_limits(document, _design(room_max_depth_m=0.1).model_dump(mode="json"))
    refusals = cast(list[str], result["refusals"])
    # 房間窄到喇叭出界：這份草稿驗不過方案、定不出前牆，牆名照座標名（#1134）。
    assert any(line.startswith("x 起點牆「z1」：") for line in refusals)
    assert any(line.startswith("y 起點牆「整面」：") for line in refusals)
    assert any(line.startswith("x 起點牆「自動 auto1」：超出牆面") for line in refusals)
    assert not [line for line in refusals if re.search(r"\b(x0|xL|y0|yL|floor|ceiling|whole_wall)\b", line)], refusals
    with pytest.raises(PlanRefused) as refused:
        plan_search(_scheme(_cut()), _design(wall_max_depth_m={"x0": 0.1}, zones={"x0": {"auto1": {"mode": "search"}}}),
                    GradientRequest(), SETTINGS)
    assert "前牆「z1」" in str(refused.value) and "x0" not in str(refused.value)


# ---- 固定區選了材料庫直接取代牆面的那一筆（#1082 段 2-7）----

def _picked(entry: FixedEntry) -> Doc:
    """x0 的 z1 固定成材料庫這一筆：方案裡放的是換材料那一支（``/api/zone-material``）寫進去的同一份
    （``FixedEntry.surface_material``，實測表是物理那一份）；其餘自動補的兩塊是原牆。"""
    document = _cut(None)
    z1 = next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")
    z1["material"] = _SURFACE.dump_python(entry.surface_material(), mode="json")
    return document


def _library_targets(*entries: library.LibraryEntry) -> DepthTargets:
    return library_depth_targets(SETTINGS, entries)


def test_a_fixed_zone_picking_a_library_table_is_judged_by_its_backing_depth() -> None:
    """抓固定區選了材料庫的實測表（底構造 0.05 m 空腔）只寫「比不了」、不標紅、開跑照放；放得進時沒講總深；
    沒傳材料組的舊呼叫端被改了判法。"""
    from tests.engine.test_material_gradient_allowed import _measured

    table = _measured(imaginary=False)
    targets = _library_targets(table)
    over = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.04}, "auto1": {"mode": "search"}}})
    result = zone_limits(_picked(table), over.model_dump(mode="json"), depth_targets=lambda: targets)
    assert [(line["code"], line["level"]) for line in _lines(result, "x0", "z1")] == [("depth_over", "red")]
    text = _lines(result, "x0", "z1")[0]["text"]
    assert text == "實測吸音板（自填）：不可用——總深 0.05 公尺超過深度上限 0.04 公尺（這一塊的上限）（個案上限擋住）"
    assert result["refusals"] == ["前牆「z1」：" + text]
    with pytest.raises(PlanRefused, match="有超過限制的區.*前牆「z1」：實測吸音板（自填）：不可用——總深 0.05 公尺"):
        plan_search(_scheme(_picked(table)), over, GradientRequest(), targets.settings, frozenset(targets.fixed),
                    depth_targets=targets)
    fits = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05}}})
    result = zone_limits(_picked(table), fits.model_dump(mode="json"), depth_targets=lambda: targets)
    assert result["red"] == 0
    assert _lines(result, "x0", "z1") == [{"code": "depth_fits", "level": "note",
                                           "text": "實測吸音板（自填）：總深 0.05 公尺，放得進深度上限 0.05 公尺（這一塊的上限）"}]
    assert _codes(zone_limits(_picked(table), over.model_dump(mode="json")), "x0", "z1") == ["depth_not_comparable"]


def test_a_fixed_zone_picking_a_library_impedance_is_red_and_original_walls_stay_notes() -> None:
    """抓固定區選了材料庫的固定阻抗（量不出多深）在有上限的區照樣放行；或反過來把方案原本的牆（固定阻抗、整面多層構造，
    不是材料庫那一筆）也當成選上去的標紅——保留原牆那幾區的判決不准變。"""
    from tests.engine.test_material_gradient_allowed import _measured
    from tests.engine.test_material_gradient_library import _fixed

    targets = _library_targets(_fixed(), _measured(imaginary=False))
    document = _picked(_fixed())
    document_scene = cast(dict[str, list[dict[str, object]]], cast(Doc, document["scene"])[NEW])
    document_scene["ceiling"][0]["material"] = {"kind": "assembly", "layers": _layers(DEEP), "backing": "rigid"}
    result = zone_limits(document, _design(room_max_depth_m=0.3).model_dump(mode="json"), depth_targets=lambda: targets)
    assert [(line["code"], line["level"]) for line in _lines(result, "x0", "z1")] == [("depth_unknown", "red")]
    assert _lines(result, "x0", "z1")[0]["text"] == ("固定吸音板（自填）：不可用——直接取代牆面、看不出多深，有深度上限的區不能用"
                                                     "（限制是硬的）；這一區的上限 0.3 公尺（房間預設的上限）")
    assert result["red"] == 1
    untouched = zone_limits(_cut(None), _design(room_max_depth_m=0.3).model_dump(mode="json"))
    for wall, zones in cast(dict[str, dict[str, list[dict[str, str]]]], untouched["zones"]).items():
        for zone, lines in zones.items():
            if (wall, zone) != ("x0", "z1"):
                assert _lines(result, wall, zone) == lines, (wall, zone)
                assert [line["code"] for line in lines] == ["depth_not_comparable"]
    assert [line["code"] for line in _lines(result, "ceiling", "whole_wall")] == ["depth_not_comparable"]


def test_the_page_and_the_search_preview_judge_picks_from_the_web_library(tmp_path: Path) -> None:
    """抓網頁的限制檢查與開跑預覽沒拿網頁那份材料庫認固定區選了什麼（頁面不紅、存好的方案照樣開得了搜尋）。"""
    from tests.engine.test_material_gradient_allowed import _measured

    table = _measured(imaginary=False)
    (tmp_path / "materials.json").write_text(library.dump_user_library((table,)), encoding="utf-8")
    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    document = _picked(table)
    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.04}, "auto1": {"mode": "search"}}})
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    body = client.post("/api/zone-limits", json={"scheme": document, "design": design.model_dump(mode="json")}).json()
    assert body["red"] == 1 and body["refusals"][0].startswith("前牆「z1」：實測吸音板（自填）：不可用——總深 0.05 公尺")
    (tmp_path / "schemes" / "room109.json").write_text(_scheme(document).model_dump_json(), encoding="utf-8")
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json(), encoding="utf-8")
    response = client.post("/api/gradient/schemes/room109/plan", json={})
    assert response.status_code == 400 and "前牆「z1」：實測吸音板（自填）：不可用" in response.json()["error"]


@pytest.mark.parametrize("backing", ["rigid", "air"])
def test_fixed_zone_uses_constructed_assembly_depth_only_while_registered(backing: str) -> None:
    entry = _ENTRY.validate_python(construction(backing))
    document = _cut(PRESET)
    chosen = library.fixed_surface(entry)
    assert chosen is not None
    next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")["material"] = chosen.model_dump(mode="json")
    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05}}}).model_dump(mode="json")
    loaded = zone_limits(document, design, depth_targets=lambda: library_depth_targets(SETTINGS, [entry]))
    assert _codes(loaded, "x0", "z1") == ["depth_origin_unknown"]
    old = FixedEntry.model_validate({**{key: getattr(entry, key) for key in ("id", "label", "source", "provenance")},
                                     "kind": "fixed", "material": chosen})
    removed = zone_limits(document, design, depth_targets=lambda: library_depth_targets(SETTINGS, [old]))
    assert [line["code"] for line in _lines(removed, "x0", "z1")] == ["depth_not_comparable"]
    for entries in ([], [_ENTRY.validate_python(construction(backing, layers=_layers(DEEP)))],
                    [_ENTRY.validate_python(construction("rigid" if backing == "air" else "air"))]):
        result = zone_limits(document, design, depth_targets=lambda: library_depth_targets(SETTINGS, entries))
        assert _codes(result, "x0", "z1") == ["depth_not_comparable"]


def test_copying_an_existing_wall_into_a_construction_does_not_turn_an_untouched_zone_red() -> None:
    layers = _layers(PRESET)
    document = _cut(None)
    next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")["material"] = {
        "kind": "assembly", "layers": layers, "backing": "rigid"}
    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.01}}}).model_dump(mode="json")
    copy = _ENTRY.validate_python(construction("rigid", id="my_copy", label="照抄的 48K 棉", layers=layers, product=True))
    before = zone_limits(document, design, depth_targets=lambda: library_depth_targets(SETTINGS, []))
    after = zone_limits(document, design, depth_targets=lambda: library_depth_targets(SETTINGS, [copy]))
    assert _codes(before, "x0", "z1") == ["depth_not_comparable"]
    assert _codes(after, "x0", "z1") == ["depth_origin_unknown"] and after["red"] == 0


def test_zone_wall_range_explains_wall_dependency() -> None:
    entry = _ENTRY.validate_python(construction("zone_wall"))
    design = _design(zones={"x0": {"z1": {"mode": "search", "ranges": {entry.id: {"porous_m": [0.05, 0.05]}}}}})
    result = zone_limits(_cut(None), design.model_dump(mode="json"), depth_targets=lambda: library_depth_targets(SETTINGS, [entry]))
    line, = _lines(result, "x0", "z1")
    assert line["code"] == "range_unknown" and entry.label in line["text"] and "不能整塊當候選" in line["text"]


@pytest.mark.parametrize("backing", ["rigid", "air"])
def test_same_construction_on_a_different_original_wall_still_checks_depth(tmp_path: Path, backing: str) -> None:
    material = {"kind": "assembly", "layers": _layers(PRESET), "backing": backing}
    original = room109_document("original")
    _zones(original)["x0"][0]["material"] = material
    current = deepcopy(original) | {"scheme_id": "draft"}
    doc = construction(backing, id="copied_panel", layers=material["layers"])
    design = DesignSettings(scheme_id="draft", original_scheme_id="original", room_max_depth_m=0.01)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        (tmp_path / "schemes" / "original.json").write_text(Scheme.model_validate(original).model_dump_json())
        assert client.put("/api/materials/copied_panel", json=doc).status_code == 200
        result = client.post("/api/zone-material", json={"scheme": current, "wall": "xL", "zone": "whole_wall",
                             "choice": "fixed", "material_id": doc["id"], "original_scheme_id": "original"})
        assert result.status_code == 200
        _zones(current)["xL"][0]["material"] = result.json()["material"]
        judged = client.post("/api/zone-limits", json={"scheme": current, "design": design.model_dump(mode="json")}).json()
    assert [code for code in _codes(judged, "x0", "whole_wall") if code.startswith("depth_")] == []
    assert [code for code in _codes(judged, "xL", "whole_wall") if code.startswith("depth_")] == ["depth_over"]
    assert judged["picked_constructions"] == {
        "x0": {"whole_wall": {"state": "original", "id": doc["id"], "label": doc["label"]}},
        "xL": {"whole_wall": {"state": "picked", "id": doc["id"], "label": doc["label"]}}}


def test_untreated_six_number_original_can_tell_a_picked_construction(tmp_path: Path) -> None:
    doc = construction("air", id="test_panel", label="試作面板")
    material = {"kind": "assembly", "layers": doc["layers"], "backing": "air"}
    current = _cut(None)
    next(zone for zone in _zones(current)["x0"] if zone["id"] == "z1")["material"] = material
    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05}}}, original_scheme_id="original")
    original = room109_document("original")
    wall = {"kind": "constant_impedance", "impedance_pa_s_m": 1731.0}
    _zones(original)["x0"][0]["material"] = wall
    untreated = _scheme(original)
    assert untreated.scene.surface_zones_by_wall is None
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        (tmp_path / "schemes" / "original.json").write_text(untreated.model_dump_json())
        assert client.put("/api/materials/test_panel", json=doc).status_code == 200
        page = client.post("/api/zone-limits", json={"scheme": current, "design": design.model_dump(mode="json")}).json()
        incomplete = {key: value for key, value in current.items() if key != "purpose"}
        gap = client.post("/api/zone-limits", json={"scheme": incomplete, "design": design.model_dump(mode="json")}).json()
        assert gap["picked_constructions"] == page["picked_constructions"] and gap["red"] == page["red"] == 1
        back = client.post("/api/zone-material", json={"scheme": current, "wall": "x0", "zone": "z1",
                                                       "choice": "original", "original_scheme_id": "original"}).json()
    seen = (page["picked_constructions"]["x0"]["z1"]["state"], page["red"], back["origin"], back["material"] != material)
    assert seen == ("picked", 1, "original_scheme", True)
    assert back["material"] == wall


def test_six_impedance_walls_still_identify_a_pick_with_unreadable_zone_bounds(tmp_path: Path) -> None:
    entry = construction("air", id="test_panel")
    current = _cut(None)
    zone = next(item for item in _zones(current)["x0"] if item["id"] == "z1")
    zone["material"] = {"kind": "assembly", "layers": entry["layers"], "backing": "air"}
    del zone["u_m"]
    original = _scheme(room109_document("original"))
    assert original.scene.surface_zones_by_wall is None
    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05}}}, original_scheme_id="original")
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        (tmp_path / "schemes" / "original.json").write_text(original.model_dump_json())
        assert client.put("/api/materials/test_panel", json=entry).status_code == 200
        page = client.post("/api/zone-limits", json={"scheme": current, "design": design.model_dump(mode="json")}).json()
    assert page["picked_constructions"]["x0"]["z1"] == {"state": "picked", "id": entry["id"], "label": entry["label"]}
    assert [(row["level"], row["code"]) for row in page["walls"]["x0"]] == [("red", "unreadable")]
    assert [(row["level"], row["code"]) for row in _lines(page, "x0", "z1")] == [("red", "depth_over")]


def _saved_original_for_comparison(case: str, material: Doc) -> str:
    original = room109_document("original")
    scene = cast(Doc, original["scene"])
    if case == "invalid_impedance":
        six = _scheme(original).model_dump(mode="json")
        six["scene"]["impedance_pa_s_per_m_by_wall"]["y0"] = -1.0
        return json.dumps(six)
    if case not in ("legacy", "explicit_walls"):
        _zones(original)["floor"][0]["material"] = {"kind": "assembly", "layers": _layers(PRESET), "backing": "rigid"}
    if case == "invalid_scheme":
        del original["purpose"]
    elif case == "same":
        _zones(original)["x0"][0]["material"] = material
    elif case == "resized":
        scene["room_m"] = {**ROOM_109, "Lx": 8.0}
    elif case in ("missing_face", "missing_other_face"):
        del _zones(original)["x0" if case == "missing_face" else "y0"]
    elif case == "crossed":
        _zones(original)["x0"] = cast(list[Doc], cut_wall(original, "x0", [CutBox(id="small", u_m=(0.0, 0.5), v_m=(0.0, 0.6))])["zones"])
    return _scheme(original).model_dump_json() if case == "legacy" else json.dumps(original)


@pytest.mark.parametrize(("case", "state", "reason"), [
    ("none", "unknown", "沒指原方案"), ("changed", "picked", ""), ("explicit_walls", "picked", ""), ("same", "original", ""),
    # 原方案的切線劃過這一區、蓋到的原牆每一區都跟現在不同：一定換過，照換過的判（Astra 再審 #1472 r2-N3；修前回「看不出」
    # 只給提醒）；換材料那一支還是找不到一整塊原牆可貼，照舊請使用者沿切線切開。
    ("crossed", "picked", "切線劃過"), ("resized", "unknown", "房間尺寸"), ("legacy", "picked", ""),
    ("missing_face", "unknown", "缺少牆面"), ("missing_other_face", "unknown", "缺少牆面"), ("gone", "unknown", "不在"),
    ("invalid_scheme", "unknown", "缺這一格"), ("invalid_impedance", "unknown", "阻抗"),
])
def test_saved_construction_verdict_agrees_across_page_launch_preview_and_material_change(
        tmp_path: Path, case: str, state: str, reason: str) -> None:
    from tests.engine.test_gui_gradient_jobs import FakeLauncher, _jobs

    doc = construction("air", id="test_panel", label="試作面板")
    material = {"kind": "assembly", "layers": doc["layers"], "backing": "air"}
    current = _cut(None)
    next(zone for zone in _zones(current)["x0"] if zone["id"] == "z1")["material"] = material
    original_id = None if case == "none" else "original"
    unusable = original_id is not None and (state == "unknown" or case == "crossed")
    modes = {"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.05}, "auto1": {"mode": "search"}}}
    design = _design(zones=modes, original_scheme_id=original_id)
    scheme = _scheme(current)
    # 預覽拿計畫列出哪些是固定區。先在沒有深度上限時建計畫，紅的案例也能直接考 fixed_depths。
    plan = plan_search(scheme, _design(zones={"x0": {"auto1": {"mode": "search"}}}), GradientRequest(), SETTINGS)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        if case not in ("none", "gone"):
            (tmp_path / "schemes" / "original.json").write_text(_saved_original_for_comparison(case, material))
        assert client.put("/api/materials/test_panel", json=doc).status_code == 200
        page = client.post("/api/zone-limits", json={"scheme": current, "design": design.model_dump(mode="json")}).json()
        request = {"scheme": current, "wall": "x0", "zone": "z1", "choice": "fixed", "material_id": doc["id"], "original_scheme_id": original_id}
        change = client.post("/api/zone-material", json=request)
        if unusable:
            ordinary = client.post("/api/zone-material", json={**request, "scheme": _cut(None)})
            assert ordinary.status_code == (404 if case == "gone" else 400)
            assert (change.status_code, change.json()) == (ordinary.status_code, ordinary.json())
            if case == "crossed":
                assert "把設計這一區沿原方案的切線切開" in change.json()["error"]
    targets = _jobs(tmp_path, FakeLauncher()).depth_targets()
    refused = saved_refusals(current, design, depth_targets=targets)
    preview = fixed_depths(plan, scheme, design, targets)
    red = {f"{wall}@{key}" for wall, zones in page["zones"].items() for key, lines in zones.items() if any(line["level"] == "red" for line in lines)}
    assert refused == page["refusals"]
    assert len(refused) == len(red) and all(line.startswith("前牆「z1」") for line in refused)
    assert red == {surface for surface, row in preview.items() if any(line["level"] == "red" for line in cast(list[Doc], row["lines"]))}
    assert red == ({"x0@z1"} if state == "picked" else set())
    lines = _lines(page, "x0", "z1")
    assert preview["x0@z1"]["lines"] == [{"level": line["level"], "text": line["text"]} for line in lines]
    if state == "unknown":
        line, = lines
        assert line["level"] == "note" and all(word in line["text"] for word in (reason, "試作面板", "0.063", "0.05", "超過"))
    elif state == "original":
        assert lines == []
    assert page["picked_constructions"]["x0"]["z1"] == {"state": state, "id": doc["id"], "label": doc["label"]}
    if not unusable:
        assert change.status_code == 200
        assert change.json()["origin"] == ("unknown" if reason else "original_scheme")
        assert change.json()["same_as_original"] == (state == "original")


@pytest.mark.parametrize(("case", "words"), [("invalid_scheme", "方案用途"), ("missing_other_face", "缺少牆面")])
def test_unreadable_original_has_a_plain_validation_reason(tmp_path: Path, case: str, words: str) -> None:
    from tests.engine.test_gui_gradient_jobs import FakeLauncher, _jobs
    from aosr.gui.zone_construction import OriginalProblem

    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "original.json").write_text(_saved_original_for_comparison(case, {}))
    problem = _jobs(tmp_path, FakeLauncher())._read_original("original")
    assert isinstance(problem, OriginalProblem)
    assert "讀不進來" in problem.reason and words in problem.reason
    assert all(raw not in problem.reason for raw in ("Field required", "purpose", "surface_zones_by_wall"))


@pytest.mark.parametrize(("cap", "words"), [(None, "沒設深度上限"), (0.08, "0.08 公尺")])
def test_uncertain_construction_explains_its_depth_even_when_it_fits(cap: float | None, words: str) -> None:
    entry = _ENTRY.validate_python(construction())
    material = library.fixed_surface(entry)
    assert material is not None
    document = _cut(None)
    next(zone for zone in _zones(document)["x0"] if zone["id"] == "z1")["material"] = material.model_dump(mode="json")
    design = _design(room_max_depth_m=cap)
    result = zone_limits(document, design.model_dump(mode="json"), depth_targets=lambda: library_depth_targets(SETTINGS, [entry]))
    line, = _lines(result, "x0", "z1")
    assert line["level"] == "note" and all(word in line["text"] for word in (words, entry.label, "0.063", "沒指原方案"))
    assert "超過" not in line["text"] and result["red"] == 0


def test_design_remembers_only_a_fixed_library_id_and_roundtrips_legacy_bytes() -> None:
    old = ('{"schema_version":"aosr.zone_design.v1","scheme_id":"old","zones":{"x0":{"sample":{"mode":"fixed",'
           '"max_depth_m":0.04}}},"original_scheme_id":null}')
    assert DesignSettings.model_validate_json(old).model_dump_json().encode() == old.encode()
    for mode, identifier in (("search", "my_panel"), ("keep_original", "my_panel"),
                             ("search", None), ("keep_original", None), ("fixed", "bad-id")):
        with pytest.raises(ValidationError):
            ZoneDesign.model_validate({"mode": mode, "picked_entry": identifier})
    remembered = old.replace('"mode":"fixed"', '"mode":"fixed","picked_entry":"my_panel"')
    assert DesignSettings.model_validate_json(remembered).zones["x0"]["sample"].picked_entry == "my_panel"


@pytest.mark.parametrize("case", ["none", "none_rigid", "gone", "same", "crossed", "resized", "wrong_backing", "deleted", "changed_surface"])
def test_recorded_pick_across_page_launch_and_preview(tmp_path: Path, case: str) -> None:
    from tests.engine.test_gui_gradient_jobs import FakeLauncher, _jobs

    current = _cut(None)
    backing = "rigid" if case == "none_rigid" else "air"
    entry = construction(backing, id="chosen", label="自編選中的面板")
    duplicate = construction(backing, id="another", label="自編同構面板")
    material = {"kind": "assembly", "layers": entry["layers"], "backing": backing}
    zone = next(item for item in _zones(current)["x0"] if item["id"] == "z1")
    if case != "changed_surface":
        zone["material"] = material
    prior = "original" if case in ("same", "gone", "crossed", "resized") else None
    plan_design = _design(zones={"x0": {"auto1": {"mode": "search"}}})
    scheme = _scheme(current)
    plan = plan_search(scheme, plan_design, GradientRequest(), SETTINGS)
    settings = plan_design.model_dump(mode="json")
    settings["original_scheme_id"] = prior
    settings["zones"]["x0"]["z1"] = {"mode": "fixed", "picked_entry": "chosen", "max_depth_m": 0.05}
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        if prior and case != "gone":
            (tmp_path / "schemes" / "original.json").write_text(_saved_original_for_comparison(case, material))
        assert client.put("/api/materials/another", json=duplicate).status_code == 200
        if case != "deleted":
            assert client.put("/api/materials/chosen", json=entry | ({"backing": "rigid"} if case == "wrong_backing" else {})).status_code == 200
        page = client.post("/api/zone-limits", json={"scheme": current, "design": settings}).json()
    (tmp_path / "schemes" / "room109.json").write_text(scheme.model_dump_json())
    (tmp_path / "designs" / "room109.json").write_text(json.dumps(settings))
    jobs = _jobs(tmp_path, FakeLauncher())
    _, scheme, design = jobs.inputs("room109")
    targets = jobs.depth_targets()
    assert page["refusals"] == saved_refusals(current, design, depth_targets=targets)
    lines = _lines(page, "x0", "z1")
    preview = fixed_depths(plan, scheme, design, targets)
    assert preview["x0@z1"]["lines"] == [{"text": line["text"], "level": line["level"]} for line in lines]
    if case in ("none", "none_rigid", "gone", "crossed", "resized"):
        assert page["picked_constructions"]["x0"]["z1"] == {"state": "picked", "id": "chosen", "label": entry["label"]}
        assert page["red"] == 1 and page["refusals"] == ["前牆「z1」：" + lines[0]["text"]]
        assert lines[0]["code"] == "depth_over"
        with pytest.raises(PlanRefused, match="前牆「z1」"):
            jobs.plan(scheme, design, GradientRequest())
    elif case == "same":
        assert page["picked_constructions"]["x0"]["z1"]["state"] == "original" and lines == []
    else:
        red, = [line for line in lines if line["level"] == "red"]
        assert page["red"] == 1 and page["refusals"] == ["前牆「z1」：" + red["text"]]
        assert red["code"] == ("depth_unknown" if case == "changed_surface" else "depth_over")
        label = entry["label"] if case != "deleted" else "chosen"
        assert any(f"設計設定記的那一筆「{label}」跟這一區現在的材料對不上" in line["text"] for line in lines)


def test_preview_refuses_an_unexpected_original_wall_conversion_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.gui import gradient_jobs
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    def refuse(scheme: Scheme) -> None:
        raise ValueError("自編原牆換算失敗\n後續細節")

    monkeypatch.setattr(gradient_jobs, "comparison_walls", refuse)
    entry = construction("rigid")
    current = _cut(None)
    zone = next(item for item in _zones(current)["x0"] if item["id"] == "z1")
    zone["material"] = {"kind": "assembly", "backing": "rigid", "layers": entry["layers"]}
    design = _design(original_scheme_id="before", zones={"x0": {
        "z1": {"mode": "fixed", "max_depth_m": 0.05}, "auto1": {"mode": "search"}}})
    settings = GuiSettings(engine_commit="a" * 40, data_dir=tmp_path, gradient_launcher=FakeLauncher())
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        schemes = tmp_path / "schemes"
        (schemes / "before.json").write_text(json.dumps(room109_document("before")))
        (schemes / "room109.json").write_text(_scheme(current).model_dump_json())
        (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json())
        assert client.put(f"/api/materials/{entry['id']}", json=entry).status_code == 200
        response = client.post("/api/gradient/schemes/room109/plan", json={})
    assert (response.status_code, response.json().get("error")) == (400, "自編原牆換算失敗\n後續細節")


def test_depth_and_material_pick_both_include_builtin_constructions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.engine.test_gui_gradient_jobs import FakeLauncher, _jobs

    entry = _ENTRY.validate_python(construction("rigid", id="builtin_sample"))
    builtins = (*library.builtin_entries(), entry)
    monkeypatch.setattr(library, "builtin_entries", lambda: builtins)
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        chosen = client.post("/api/zone-material", json={"scheme": _cut(None), "wall": "x0", "zone": "z1",
                                                         "choice": "fixed", "material_id": entry.id})
    assert chosen.json()["picked_entry"] == entry.id
    assert entry.id in _jobs(tmp_path, FakeLauncher()).depth_targets().standalone_constructions


def test_a_table_gone_from_the_library_is_still_judged_against_a_different_original(tmp_path: Path) -> None:
    """Astra 補審 #1285 第 2 條：固定區選了材料庫的實測表（底構造 0.05 m，上限 0.04 m），正常選不記選料代號；材料庫有那一筆時
    照底構造判超深擋下。只把那一筆從材料庫刪掉，修前就認不出是選上去的，降成「比不了」的提醒、超深的方案放行。
    現在指了原方案、比得出跟原牆不同，就照方案裡存的底構造量深度；跟原牆一樣的照舊不判。"""
    from tests.engine.test_material_gradient_allowed import _measured

    table = _measured(imaginary=False)
    current = _picked(table)
    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.04}}}, original_scheme_id="original")
    (tmp_path / "schemes").mkdir()
    (tmp_path / "schemes" / "original.json").write_text(_scheme(room109_document("original")).model_dump_json())
    with TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1") as client:
        page = client.post("/api/zone-limits", json={"scheme": current, "design": design.model_dump(mode="json")}).json()
        assert [(row["level"], row["code"]) for row in _lines(page, "x0", "z1")] == [("red", "depth_over")], page
        same = deepcopy(current) | {"scheme_id": "original"}
        (tmp_path / "schemes" / "original.json").write_text(json.dumps(same))
        kept = client.post("/api/zone-limits", json={"scheme": current, "design": design.model_dump(mode="json")}).json()
    assert [row["code"] for row in _lines(kept, "x0", "z1")] == ["depth_not_comparable"]


# ---- Astra 再審 #1472、往前補審 #1185：深度上限還漏的路 ----

def _verdict(document: Doc, design: DesignSettings, targets: DepthTargets) -> tuple[list[str], str]:
    """（z1 那一區的判決代號, 開跑計畫：REFUSED 或 z1 那一格放什麼）。"""
    codes = _codes(zone_limits(document, design.model_dump(), depth_targets=lambda: targets), "x0", "z1")
    try:
        plan = plan_search(_scheme(document), design, GradientRequest(), SETTINGS, depth_targets=targets, pair=False)
    except PlanRefused:
        return codes, "REFUSED"
    return codes, str(plan.fixed_surfaces["x0@z1"])


def test_an_unknown_bare_construction_stays_checked_after_a_layer_goes_on_and_comes_off() -> None:
    """#1472 r1-1：固定區存著 63 mm 的裸構造（之前選上去、材料庫那一筆已刪，沒指原方案），上限 50 mm。先選同層序的
    「貼在原牆上」那一筆再按「用初始材質」：修前第一步把選料紀錄清掉，第二步拆貼層回「拆出原牆」，網頁記成用初始材質，
    63 mm 就過了 50 mm 上限、開跑計畫照放。現在第二步照「看不出原牆」講、紀錄留著，網頁照舊留在指定材料，照擋。"""
    from aosr.gui.zone_modes import ZoneChoice, ZoneMaterialHandlers, ZoneScene

    document = _cut(None)
    z1 = next(zone for zone in _zones(document)["x0"] if zone.get("id") == "z1")
    entry = _ENTRY.validate_python(construction("zone_wall"))
    assert isinstance(entry, library.ConstructionEntry)
    z1["material"] = {"kind": "assembly", "backing": "air", "layers": [layer.model_dump() for layer in entry.layers]}
    setting: dict[str, object] = {"mode": "fixed", "max_depth_m": 0.05, "picked_entry": "gone_sample"}
    steps: tuple[tuple[Literal["fixed", "original"], str], ...] = (("fixed", "fixed"), ("original", "keep_original"))
    for choice, mode in steps:
        scheme = _scheme(document)
        scene = ZoneScene(scheme, scheme.scene.surface_zones_by_wall or {}, (entry,), (), {}, {}, None, {"x0": "前牆"})
        result = object.__new__(ZoneMaterialHandlers)._one(scene, ZoneChoice(
            wall="x0", zone="z1", choice=choice, picked_entry=cast(str | None, setting.get("picked_entry")),
            material_id=entry.id if choice == "fixed" else None))
        z1["material"] = result["material"]
        if mode == "keep_original" and result["origin"] == "unknown":
            continue  # 網頁照舊（zone_overview.js applyMethod）：看不出原牆就不改做法與紀錄
        setting = {**setting, "mode": mode}
        if result["picked_entry"]:
            setting["picked_entry"] = result["picked_entry"]
        else:
            setting.pop("picked_entry", None)
    assert setting["mode"] == "fixed"
    design = _design(zones={"x0": {"z1": setting, "auto1": {"mode": "search"}}})
    codes, plan = _verdict(document, design, TARGETS)
    assert "depth_over" in codes
    assert plan == "REFUSED"


@pytest.mark.parametrize("case", ["still-in-library", "thin-layer-left-on"])
def test_a_picked_bare_construction_still_counts_once_a_layer_goes_on(case: str) -> None:
    """第 4 包複審 H1、M1：固定區選了 63 mm 的裸構造「整塊面板」（沒指原方案），上限 50 mm，先是紅的。
    H1：那一筆還在材料庫，再貼上「貼在原牆上」的另一筆、再按「用初始材質」：修前貼上時回的選料代號是空的、紀錄丟了，
    拆貼層回「拆出原牆」，網頁記成用初始材質，63 mm 照過。M1：那一筆刪了，貼上 10 mm 的薄層就停：修前只量貼上的
    10 mm，紅變成一句「對不上」的提醒，開跑放行。兩條都要照擋：背後那一塊是選上去的，連它一起量。"""
    from aosr.gui.zone_modes import ZoneChoice, ZoneMaterialHandlers, ZoneScene
    from aosr.materials.library import fixed_surface

    document = _cut(None)
    z1 = next(zone for zone in _zones(document)["x0"] if zone.get("id") == "z1")
    bare = _ENTRY.validate_python(construction("air", id="bare_panel", label="整塊面板"))
    facing_doc = construction("zone_wall", id="facing", label="貼層")
    if case == "thin-layer-left-on":
        facing_doc["layers"] = [{"kind": "fabric", "surface_mass_kg_m2": 0.19, "flow_resistance_pa_s_m": 180.0},
                                {"kind": "air", "thickness_m": 0.01}]
    facing = _ENTRY.validate_python(facing_doc)
    assert isinstance(bare, library.ConstructionEntry) and isinstance(facing, library.ConstructionEntry)
    block = fixed_surface(bare)
    assert block is not None
    z1["material"] = _SURFACE.dump_python(block, mode="json")
    kept = case == "still-in-library"
    entries = (bare, facing) if kept else (facing,)
    standalone = {bare.id: block} if kept else {}
    targets = _library_targets(*entries)
    setting: dict[str, object] = {"mode": "fixed", "max_depth_m": 0.05, "picked_entry": bare.id}
    assert "depth_over" in _verdict(document, _design(zones={"x0": {"z1": setting, "auto1": {"mode": "search"}}}), targets)[0]
    steps: tuple[tuple[Literal["fixed", "original"], str], ...] = (
        (("fixed", "fixed"), ("original", "keep_original")) if kept else (("fixed", "fixed"),))
    for choice, mode in steps:
        scheme = _scheme(document)
        scene = ZoneScene(scheme, scheme.scene.surface_zones_by_wall or {}, entries, (), standalone, {}, None, {"x0": "前牆"})
        result = object.__new__(ZoneMaterialHandlers)._one(scene, ZoneChoice(
            wall="x0", zone="z1", choice=choice, picked_entry=cast(str | None, setting.get("picked_entry")),
            material_id=facing.id if choice == "fixed" else None))
        z1["material"] = result["material"]
        if mode == "keep_original" and result["origin"] == "unknown":
            continue  # 網頁照舊（zone_overview.js applyMethod）：看不出原牆就不改做法與紀錄
        setting = {**setting, "mode": mode}
        if result["picked_entry"]:
            setting["picked_entry"] = result["picked_entry"]
        else:
            setting.pop("picked_entry", None)
    assert setting["mode"] == "fixed"
    codes, plan = _verdict(document, _design(zones={"x0": {"z1": setting, "auto1": {"mode": "search"}}}), targets)
    assert "depth_over" in codes and "depth_pick_mismatch" not in codes
    assert plan == "REFUSED"


@pytest.mark.parametrize("case", ["deleted-impedance", "cut-across-the-zone"])
def test_a_changed_zone_is_still_judged_against_the_original_when_identity_is_lost(case: str) -> None:
    """#1472 r1-2：原牆 1646.4、固定區換成 5000 的固定阻抗（正常選不記選料代號），上限 40 mm。只把材料庫那一筆刪掉，
    修前就從紅的「看不出多深」降成提醒、開跑放行。#1472 r2-N3：固定區換成實測表（底構造 50 mm），原方案整面同一個
    阻抗、只多一條切線劃過這一區，修前原牆比對回「看不出」、一樣降成提醒放行。兩條都要照擋。"""
    from tests.engine.test_material_gradient_allowed import _measured
    from tests.engine.test_material_gradient_library import _fixed
    from aosr.gui.zone_construction import comparison_walls
    from dataclasses import replace

    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.04}, "auto1": {"mode": "search"}}},
                     original_scheme_id="original")
    if case == "deleted-impedance":
        current, original = _picked(_fixed()), _cut(None)
    else:
        current, original = _picked(_measured(imaginary=False)), room109_document()
        _zones(original)["x0"] = cast(list[dict[str, object]], cut_wall(
            original, "x0", [CutBox(id="half", u_m=(0.0, 0.5), v_m=(0.0, 1.2))])["zones"])
    walls = comparison_walls(_scheme(original))
    codes, plan = _verdict(current, design, replace(_library_targets(), read_original=lambda _: walls))
    assert codes == ["depth_unknown" if case == "deleted-impedance" else "depth_over"]
    assert plan == "REFUSED"
    same = _verdict(current, design, replace(_library_targets(), read_original=lambda _: comparison_walls(_scheme(current))))
    assert same[0] == ["depth_not_comparable"]


def test_a_rectangle_named_like_the_whole_wall_is_refused_before_its_cap_spreads() -> None:
    """#1185 r1-4、r2-N1：地板切四區都交給搜尋，只給第一區 0.16 m 上限。那一區代號剛好叫 whole_wall 時，開跑計畫把
    它當成整面，上限套到另外三區、預覽也找不到它。這個代號留給整面，矩形取這個名字就標紅、開跑照擋。"""
    from tests.engine._surface_zone_cases import room109_quarters

    for key, refused in (("tile", False), ("whole_wall", True)):
        document = room109_document("review")
        room109_quarters(document, "floor", (2400.0, 2700.0, 3100.0, 3400.0))
        cells = _zones(document)["floor"]
        cells[0]["id"] = key
        zones: dict[str, dict[str, object]] = {str(cell["id"]): {"mode": "search"} for cell in cells}
        zones[key]["max_depth_m"] = 0.16
        design = _design(scheme_id="review", zones={"floor": zones})
        codes = _codes(zone_limits(document, design.model_dump(), depth_targets=lambda: TARGETS), "floor", key)
        assert ("reserved_key" in codes) is refused
        if refused:
            with pytest.raises(PlanRefused, match="whole_wall 留給整面"):
                plan_search(_scheme(document), design, GradientRequest(), SETTINGS)
        else:
            assert plan_search(_scheme(document), design, GradientRequest(), SETTINGS).max_depths == {"floor@tile": 0.16}
