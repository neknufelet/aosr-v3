"""深度上限還漏的路（Astra 再審 #1472、往前補審 #1185）：從 test_gui_zone_limits.py 搬出來（原檔逼近寫法警衛的
1000 行上限），題目內容一字未改；共用小工具照舊從原檔引入。"""
from typing import Literal, cast

import pytest

from aosr.gui.gradient_plan import GradientRequest, PlanRefused, plan_search
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_edit import CutBox, cut_wall
from aosr.gui.zone_limits import DepthTargets, zone_limits
from aosr.materials import library
from tests.engine._construction_cases import construction
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_zone_limits import (
    SETTINGS,
    TARGETS,
    _ENTRY,
    _SURFACE,
    Doc,
    _codes,
    _cut,
    _design,
    _library_targets,
    _picked,
    _scheme,
    _zones,
)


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


@pytest.mark.parametrize("case", ["still-in-library", "thin-layer-left-on", "board-on-top"])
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
    if case == "board-on-top":
        # 四支物理修補併成一支時複審抓到（#1174 板厚 × #1472 這條路）：貼上去的有一層沒填板厚的薄板，
        # 修前加總深那一行對薄板的 None 板厚丟 TypeError；現在跟別把尺一樣沒填當 0。
        facing_doc["layers"] = [{"kind": "board", "surface_mass_kg_m2": 5.0, "resistance_pa_s_m": 0.0},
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


def test_a_rectangle_named_like_the_whole_wall_keeps_its_cap_on_its_own_patch() -> None:
    """#1185 r1-4、r2-N1：地板切四區都交給搜尋，只給第一區 0.16 m 上限。那一區代號剛好叫 whole_wall 時，修前開跑計畫
    把它當成整面，上限套到另外三區、預覽也找不到它。主線（#1224 補審、#1490）讓矩形照方案實際的面片代號走、
    不拒收這個名字：上限只落在那一塊，跟叫別的名字一樣。"""
    from tests.engine._surface_zone_cases import room109_quarters

    for key in ("tile", "whole_wall"):
        document = room109_document("review")
        room109_quarters(document, "floor", (2400.0, 2700.0, 3100.0, 3400.0))
        cells = _zones(document)["floor"]
        cells[0]["id"] = key
        zones: dict[str, dict[str, object]] = {str(cell["id"]): {"mode": "search"} for cell in cells}
        zones[key]["max_depth_m"] = 0.16
        design = _design(scheme_id="review", zones={"floor": zones})
        assert _codes(zone_limits(document, design.model_dump(), depth_targets=lambda: TARGETS), "floor", key) == []
        assert plan_search(_scheme(document), design, GradientRequest(), SETTINGS).max_depths == {f"floor@{key}": 0.16}


@pytest.mark.parametrize("route", ["library", "original"])
def test_a_library_impedance_on_a_whole_wall_is_judged_the_same_once_the_scheme_saves_six_numbers(route: str) -> None:
    """Astra 補審第十批 #1123 r1-3：六面都整面固定阻抗，方案存檔時正規化成六個數。前牆固定成材料庫 5000 Pa·s/m 那一筆、
    上限 40 mm：草稿（逐區材料）判「看不出多深」標紅，存好的方案（六個數）卻走「只記了阻抗值」的提醒，開跑照放。
    審查補：材料庫那一筆刪掉、改靠原方案（六面 1646.4）比出換過（#1472 r1-2 那一條），存好的一樣漏。兩條路草稿與存好的
    都要同一條判：標紅、開跑擋。"""
    from dataclasses import replace
    from aosr.gui.zone_construction import comparison_walls
    from tests.engine.test_material_gradient_library import _fixed

    zones: dict[str, dict[str, object]] = {"x0": {"whole_wall": {"mode": "fixed", "max_depth_m": 0.04}},
                                           "y0": {"whole_wall": {"mode": "search"}}}
    if route == "library":
        targets, design = _library_targets(_fixed()), _design(zones=zones)
    else:
        walls = comparison_walls(_scheme(room109_document()))
        targets = replace(_library_targets(), read_original=lambda _: walls)
        design = _design(zones=zones, original_scheme_id="original")
    draft = room109_document()
    _zones(draft)["x0"][0]["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}
    saved = _scheme(draft).model_dump(mode="json")
    scene = cast(Doc, saved["scene"])
    assert "surface_zones_by_wall" not in scene and cast(Doc, scene["impedance_pa_s_per_m_by_wall"])["x0"] == 5000.0
    for document in (draft, saved):
        codes = _codes(zone_limits(document, design.model_dump(), depth_targets=lambda: targets), "x0", "whole_wall")
        assert codes == ["depth_unknown"], document
    with pytest.raises(PlanRefused, match="前牆「整面」"):
        plan_search(_scheme(draft), design, GradientRequest(), SETTINGS, depth_targets=targets, pair=False)
