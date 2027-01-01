"""分區背材的可信範圍、原牆深度豁免與候選適用牆面。"""
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets, plan_search
from aosr.gui.zone_construction import ComparisonWalls
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import zone_limits
from aosr.materials import library
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.library import builtin_entries
from tests.engine._construction_cases import construction
from tests.engine._construction_preset_answers import FITTED_VPR_IDS
from tests.engine._surface_zone_cases import room109_document
from tests.engine.test_gui_zone_limits import (
    Doc, SETTINGS, _ENTRY, _SURFACE, _codes, _cut, _design, _fake, _lines, _scheme, _zones,
)


# ---- 新丙：深度上限、准用清單、開跑計畫（逐塊審主線第五步） ----

def test_a_search_zone_backing_is_range_checked_like_a_fixed_zone() -> None:
    """5b agy 5B-10：可信範圍檢查只跑固定區；搜尋區背後換上的材料庫多層構造不核，超界或拒算要到建替身、計算時才失敗。
    修前 range_check 一次都不會被叫、這一區也沒有紅。"""
    calls: list[SurfaceMaterial] = []
    document = room109_document()
    _zones(document)["x0"] = [{"area": "whole_wall", "material": {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "porous", "thickness_m": 0.05, "model": "komatsu", "material_class": "fibrous",
         "flow_resistivity_pa_s_m2": 1000.0, "flow_resistivity_source": "density_table"}]}}]
    design = _design(zones={"x0": {"whole_wall": {"mode": "search", "backing_entry": "my_back",
                                                  "backing_wall": {"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}}}})
    result = zone_limits(document, design.model_dump(mode="json"), _fake("uncomputable", calls, message="自編：算不出來"))
    assert len(calls) == 1, calls
    assert [line["code"] for line in _lines(result, "x0", "whole_wall")] == ["range_uncomputable"]
    assert cast(int, result["red"]) >= 1


_BAD_WALL: Doc = {"kind": "assembly", "backing": "rigid", "layers": [
    {"kind": "porous", "thickness_m": 0.05, "model": "komatsu", "material_class": "fibrous",
     "flow_resistivity_pa_s_m2": 1000.0, "flow_resistivity_source": "density_table"}]}


@pytest.mark.parametrize(("cap", "left"), [(0.3, 0.199), (0.13, 0.029)])
def test_a_lined_search_zone_shows_the_depth_left_in_front_of_its_backing(cap: float, left: float) -> None:
    """背後換過一筆（101 mm）、前面又已經貼著一層的搜尋區（#2260）：分區頁寫的可用深度、放不放得下，跟還沒貼時逐格一樣，
    都扣掉背後那一筆、不扣前面那一層；同一區設成固定，照舊量貼著的那一層。"""
    from tests.engine import _opening_cases as cases

    behind = cases.surface(FITTED_VPR_IDS[0])
    backed: Doc = {"mode": "search", "backing_entry": FITTED_VPR_IDS[0], "backing_wall": cases.PLAIN, "max_depth_m": cap,
                   "allowed": [cases.WOOL, "none"]}
    targets, settings = library_depth_targets(SETTINGS, []), DesignSettings.model_validate(cases.design(backed))
    lined, bare = cases.room(cases.mounted(cases.PANEL, behind)), cases.room(behind)
    found, same = (zone_limits(document, cases.design(backed), depth_targets=lambda: targets) for document in (lined, bare))
    shown = cast(dict[str, dict[str, dict[str, object]]], found["caps"])["x0"]["a"]
    assert found == same and shown["value_m"] == pytest.approx(left) and shown["backing_m"] == pytest.approx(0.101)
    assert _codes(found, "x0", "a") == ([] if left > 0.05 else ["depth_no_group"])
    if found["red"]:
        with pytest.raises(PlanRefused, match="太淺，至少要 0.151 公尺"):
            plan_search(_scheme(lined), settings, GradientRequest(), SETTINGS, frozenset(targets.fixed), depth_targets=targets, pair=False)
    else:
        plan = plan_search(_scheme(lined), settings, GradientRequest(), SETTINGS, frozenset(targets.fixed), depth_targets=targets, pair=False)
        assert plan.max_depths["x0@a"] == pytest.approx(cast(float, shown["value_m"]))
    fixed = zone_limits(lined, cases.design({"mode": "fixed", "max_depth_m": 0.04}), depth_targets=lambda: targets)
    assert _codes(fixed, "x0", "a") == ["depth_over"]


def _board(mass: float, resistance: float) -> Doc:
    return {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "board", "surface_mass_kg_m2": mass, "resistance_pa_s_m": resistance}]}


_THIN_BOARD = _board(2.0, 10.0)  # 硬底直接貼薄板，沒有纖維層：可信範圍表管不到它，阻抗卻算成無限大
_FINE_WOOL = deepcopy(_BAD_WALL)
cast(list[Doc], _FINE_WOOL["layers"])[0]["flow_resistivity_pa_s_m2"] = 4000.0  # 剛好在範圍邊上
_FINE_BOARD: Doc = {"kind": "assembly", "backing": "rigid", "layers": [
    *cast(list[Doc], _THIN_BOARD["layers"]), {"kind": "air", "thickness_m": 0.05}]}  # 同一塊板，後面留了空氣層就算得出來


@pytest.mark.parametrize("lined", [True, False])
@pytest.mark.parametrize(("bad", "good", "said"), [(_BAD_WALL, _FINE_WOOL, "4000"), (_THIN_BOARD, _FINE_BOARD, "面密度 2.0")],
                         ids=["low flow", "thin board on rigid"])
def test_a_search_zone_whose_own_wall_cannot_be_computed_is_refused_before_starting(
        tmp_path: Path, bad: Doc, good: Doc, said: str, lined: bool) -> None:
    """搜尋區原本的牆（拆掉貼著的那一層之後）算不出來、又沒有寫背後換過哪一筆（#2260）：分區頁標紅、預覽與開跑都用
    同一句拒收，不收下一定失敗的工作；流阻太低、硬底直接貼薄板都算，差一點就算得出來的照開。用材料頁那一支真的算。"""
    from tests.engine import _opening_cases as cases
    from tests.engine._direct_gui_cases import _direct_room, _direct_serve
    from tests.engine._zone_symmetry_room import NAME as ROOM

    good_room, bad_room = (cases.room(cases.mounted(cases.PANEL, wall) if lined else wall) for wall in (good, bad))
    settings = cases.design({"mode": "search"})
    with _direct_serve(_direct_room(tmp_path / "data", _scheme(good_room), DesignSettings.model_validate(settings))) as page:
        shown = page.shown(ROOM)
        fine = page.client.post("/api/zone-limits", json={"scheme": good_room, "design": settings}).json()
        assert fine["red"] == 0 and _lines(fine, "x0", "a") == [], fine["zones"]
        (page.data_dir / "schemes" / f"{ROOM}.json").write_text(_scheme(bad_room).model_dump_json(), encoding="utf-8")
        red = page.client.post("/api/zone-limits", json={"scheme": bad_room, "design": settings}).json()
        line, = _lines(red, "x0", "a")
        assert line["code"] == "range_uncomputable" and said in line["text"] and red["red"] == 1
        plan, start = page.plan(ROOM), page.start(shown)
        assert plan.status_code == 400 and line["text"] in plan.json()["error"]["message"], plan.text
        assert start.status_code in (400, 409) and not page.launcher.launched, start.text


@pytest.mark.parametrize("doubles", [True, False], ids=["double", "single"])
@pytest.mark.parametrize("wall", [_BAD_WALL, _THIN_BOARD], ids=["low flow", "thin board on rigid"])
def test_a_fixed_and_a_search_zone_of_one_material_do_not_answer_for_each_other(wall: Doc, doubles: bool) -> None:
    """同一份材料，一區固定、一區最佳化（#2260）：不管哪一區先查、行程開的是哪種精度，每一區的結論都跟旁邊那一區不在時一樣。
    固定區照原本的判法（只查登記過範圍的纖維層、用行程的精度），最佳化的區一律查得出算不出來。"""
    import jax
    from aosr.gui.material_curves import range_check
    from tests.engine import _opening_cases as cases

    def judged(a: str, b: str, *, b_first: bool = False, same: bool = True) -> dict[str, list[str]]:
        document = cases.room(wall)
        zones = _zones(document)["x0"]
        other = next(zone for zone in zones if zone["id"] == "b")
        if same:
            other["material"] = deepcopy(wall)
        zones.sort(key=lambda zone: str(zone["id"]), reverse=b_first)
        settings = cases.design({"mode": a})
        cast(dict[str, dict[str, Doc]], settings["zones"])["x0"]["b"]["mode"] = b
        found = zone_limits(document, settings, range_check)
        return {key: [code for code in _codes(found, "x0", key) if code.startswith("range_")] for key in ("a", "b")}

    with jax.enable_x64(doubles):
        alone = {mode: judged(mode, "search", same=False)["a"] for mode in ("fixed", "search")}
        assert alone["search"] == ["range_uncomputable"]
        assert alone["fixed"] == ([] if wall is _THIN_BOARD else ["range_uncomputable"] if doubles else ["range_unchecked"])
        for a, b in (("fixed", "search"), ("search", "fixed")):
            for b_first in (False, True):
                assert judged(a, b, b_first=b_first) == {"a": alone[a], "b": alone[b]}, (a, b, b_first)


def test_only_an_uncomputable_wall_speaks_up_in_a_search_zone() -> None:
    """搜尋區原本的牆只是超出研究樣品（照算、只提醒）：不紅，分區頁照舊一個字不多；固定區照舊講那一句。"""
    from tests.engine import _opening_cases as cases

    calls: list[SurfaceMaterial] = []
    check = _fake("drawn", calls, warnings=[{"level": "strong", "code": "komatsu_flow_below_samples", "text": "流阻低於原研究樣品範圍"}])
    document = cases.room(cases.mounted(cases.PANEL, _BAD_WALL))
    searched = zone_limits(document, cases.design({"mode": "search"}), check)
    assert _lines(searched, "x0", "a") == [] and [call.model_dump(mode="json")["layers"] for call in calls] == [
        _SURFACE.validate_python(_BAD_WALL).model_dump(mode="json")["layers"]]
    assert "komatsu_flow_below_samples" in _codes(zone_limits(document, cases.design({"mode": "fixed"}), check), "x0", "a")


def test_judging_a_search_zone_leaves_the_precision_of_the_process_alone() -> None:
    """搜尋區原本的牆一律用雙精度核，核完行程原本的精度不變：單精度進來就單精度出去，雙精度也是；查到一半炸掉、
    另一個請求同時在查都一樣。"""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import jax
    import jax.numpy as jnp
    from tests.engine import _opening_cases as cases

    def asked(doubles: bool, breaks: bool, meet: Barrier) -> list[str]:
        """這一個請求裡依序看到的精度：進去前、查的當下（等另一個也在查）、出來後。"""
        seen: list[str] = []

        def check(material: SurfaceMaterial) -> dict[str, object]:
            meet.wait(timeout=30)
            seen.append(str(jnp.asarray(0.0).dtype))
            meet.wait(timeout=30)
            if breaks:
                raise RuntimeError("模擬查到一半炸掉")
            return {"status": "drawn", "warnings": []}

        with jax.enable_x64(doubles):
            seen.append(str(jnp.asarray(0.0).dtype))
            try:
                zone_limits(cases.room(cases.mounted(cases.PANEL, _BAD_WALL)), cases.design({"mode": "search"}), check)
            except RuntimeError:
                assert breaks
            seen.append(str(jnp.asarray(0.0).dtype))
        return seen

    outside = str(jnp.asarray(0.0).dtype)
    for broken in (None, False, True):
        meet = Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            single, double = (pool.submit(asked, doubles, doubles is broken, meet) for doubles in (False, True))
            assert single.result() == ["float32", "float64", "float32"] and double.result() == ["float64"] * 3, broken
        assert str(jnp.asarray(0.0).dtype) == outside


def _same_as_original(document: Doc) -> ComparisonWalls:
    from aosr.gui.zone_construction import comparison_walls
    return comparison_walls(_scheme(deepcopy(document) | {"scheme_id": "original"}))


def _picked_against_itself(entry: library.LibraryEntry, material: object) -> dict[str, object]:
    current = _cut(None)
    next(zone for zone in _zones(current)["x0"] if zone["id"] == "z1")["material"] = material
    design = _design(zones={"x0": {"z1": {"mode": "fixed", "max_depth_m": 0.04}}}, original_scheme_id="original")
    return zone_limits(current, design.model_dump(mode="json"),
                       depth_targets=lambda: library_depth_targets(SETTINGS, [entry], read_original=lambda name: _same_as_original(current)))


def test_a_picked_table_that_is_also_the_original_wall_adds_no_depth() -> None:
    """5b 5-15：原方案與設計的固定區本來就是同一塊 50 mm 實測板（沒有新增），設 40 mm 上限仍被判超深。
    修前先拿材料庫那一筆量整塊；修後先判原牆：跟原牆一樣就不算新增深度。"""
    from tests.engine._library_entry_cases import _measured
    table = _measured(imaginary=False)
    result = _picked_against_itself(table, _SURFACE.dump_python(table.surface_material(), mode="json"))
    assert "depth_over" not in _codes(result, "x0", "z1"), _lines(result, "x0", "z1")


def test_a_catalog_surface_that_is_also_the_original_wall_is_still_blocked() -> None:
    """5b 5-15 的對照題（照協調方決定）：同一種情況換成型錄表面（門、窗、石膏板牆這類原有表面）當指定材料、有深度上限時照擋。"""
    entry, = [item for item in library.catalog_entries() if item.id == "gypsum_double_13mm_stud"]
    result = _picked_against_itself(entry, _SURFACE.dump_python(entry.surface_material(), mode="json"))
    assert cast(int, result["red"]) >= 1, _lines(result, "x0", "z1")
    assert any(line["level"] == "red" for line in _lines(result, "x0", "z1"))


def test_a_floor_only_construction_cannot_be_a_candidate_on_a_wall() -> None:
    """5b 5-06：准用清單只核代號在不在、不核能用在哪一面；地板專用構造進得了前牆的搜尋。
    修前開跑計畫照收（回 ('none', 'fixed:panel')）；修後開跑拒收並點名哪一面、哪一筆。"""
    entry = _ENTRY.validate_python(construction("rigid", "floor", id="panel", label="地板專用板"))
    document = _cut(None)
    design = _design(zones={"x0": {"z1": {"mode": "search", "allowed": ["none", "panel"]}, "auto1": {"mode": "search"}}})
    targets = library_depth_targets(SETTINGS, [entry])
    with pytest.raises(PlanRefused) as error:
        plan_search(_scheme(document), design, GradientRequest(), SETTINGS, frozenset({"panel"}),
                    depth_targets=targets, pair=False)
    assert "前牆" in str(error.value) and "地板專用板" in str(error.value), str(error.value)


def test_a_floor_zone_without_a_list_does_not_start_from_a_wall_only_wool() -> None:
    """沒寫准用清單的地板照常建計畫，起點與候選都能鋪地板；同樣沒寫清單的牆保留全部可用家族。"""
    from aosr.gui.gradient_plan import zone_of
    from aosr.gui.material_surfaces import placement

    document = room109_document()
    design = _design(zones={wall: {"whole_wall": {"mode": "search"}} for wall in ("floor", "x0")})
    plan = plan_search(_scheme(document), design, GradientRequest(), SETTINGS, pair=False)
    entries = {entry.id: entry for entry in builtin_entries()}
    index = next(i for i, surface in enumerate(plan.surfaces) if zone_of(surface) == ("floor", "whole_wall"))
    preset = plan.presets[index]
    assert preset is None or "floor" in placement(entries[preset]).surfaces, plan.presets
    families = {family.id for family in SETTINGS.family}
    floor_candidates = plan.allowed.get(plan.surfaces[index], (*families, "none"))
    assert floor_candidates, plan.allowed
    for candidate in floor_candidates:
        assert candidate == "none" or "floor" in placement(entries[candidate.removeprefix("fixed:")]).surfaces, plan.allowed
    wall = next(surface for surface in plan.surfaces if zone_of(surface) == ("x0", "whole_wall"))
    wall_candidates = set(plan.allowed.get(wall, (*families, "none")))
    usable_on_wall = {code for code in families if "x0" in placement(entries[code]).surfaces}
    assert usable_on_wall, SETTINGS.family
    assert usable_on_wall <= wall_candidates, plan.allowed
