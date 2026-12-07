"""縮小一個框，框外沒碰到的地方不准默默換材料或做法（逐塊審主線第五步 Astra 高 H1）。

4 × 3 m 的牆左上畫一個寬 2 m、底邊 2 m、頂邊貼天花的框；底下自動區阻抗 12000、右上自動區 15000。框底邊改到 2.1 m：
右側 u 2～4、v 2～2.1 那 0.2 m² 在新舊兩個框外面，修前從 15000 變成 12000（補滿時離新邊不到最小邊的舊分界不切，
再照中心認整塊）。只差做法（最佳化、最深 0.17 m）時一樣默默掉。修後這一刀拒收，點名那一塊、標出位置；
舊分界兩邊一樣的照切。數字是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import CutBox, ZoneCutError, _freed_source, cut_wall, zone_edit_routes
from aosr.physics.zone_fill import Box
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_symmetry_room import symmetry_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write

Doc = dict[str, object]


def _material(value: float) -> Doc:
    return {"kind": "constant_impedance", "impedance_pa_s_m": value}


def _room() -> Doc:
    return {"scene": {"room_m": {"Lx": 6, "Ly": 4, "Lz": 3},
                      "surface_zones_by_wall": {"x0": [{"area": "whole_wall", "material": _material(12000.0)}]}}}


def _zones(document: Doc) -> list[Doc]:
    return cast(dict[str, dict[str, list[Doc]]], document["scene"])["surface_zones_by_wall"]["x0"]


def _cut(document: Doc, bottom: float, settings: dict[str, dict[str, object]] | None = None) -> list[Doc]:
    box = CutBox(id="z1", u_m=(0.0, 2.0), v_m=(bottom, 3.0))
    return cast(list[Doc], cut_wall(document, "x0", [box], {"x0": settings} if settings else None)["zones"])


def _upper_right(zones: list[Doc]) -> Doc:
    def inside(zone: Doc) -> bool:
        (u0, u1), (v0, v1) = cast(list[float], zone["u_m"]), cast(list[float], zone["v_m"])
        return u0 < 3.0 < u1 and v0 < 2.05 < v1
    return next(zone for zone in zones if inside(zone))


def _first_cut() -> tuple[Doc, str]:
    document = _room()
    _zones(document)[:] = _cut(document, 2.0)
    zone = _upper_right(_zones(document))
    return document, str(zone["id"])


def test_moving_a_box_edge_does_not_change_the_material_outside_both_boxes() -> None:
    document, upper = _first_cut()
    _upper_right(_zones(document))["material"] = _material(15000.0)
    with pytest.raises(ZoneCutError, match="框外 u 2.000–4.000、v 2.000–2.100") as caught:
        _cut(document, 2.1)
    assert upper in str(caught.value)
    (marked,) = caught.value.outside
    assert caught.value.thin == (), "框外會被換掉的那一塊不是窄條：鏡像那一邊不准把它當成放不下（第五步複審 M6）"
    assert marked.u_m == pytest.approx((2.0, 4.0)) and marked.v_m == pytest.approx((2.0, 2.1))


def test_a_lost_search_setting_outside_the_box_is_refused_too() -> None:
    document, upper = _first_cut()
    with pytest.raises(ZoneCutError, match="框外"):
        _cut(document, 2.1, {upper: {"mode": "search", "max_depth_m": 0.17}})


def test_the_same_material_on_both_sides_of_the_old_boundary_still_cuts() -> None:
    """控制組：舊分界兩邊材料與做法都一樣，框外沒有東西被換掉，照切。"""
    document, _ = _first_cut()
    zones = _cut(document, 2.1)
    assert _upper_right(zones)["material"] == _material(12000.0)


def _painted(first: list[CutBox], paint: list[tuple[float, float, float]]) -> Doc:
    """4 × 3 m 的牆照 ``first`` 切一次，再把中心在 u 區間裡的每一區換成指定阻抗（u0, u1, 阻抗）。"""
    document = _room()
    zones = cast(list[Doc], cut_wall(document, "x0", first)["zones"])
    for zone in zones:
        middle = sum(cast(list[float], zone["u_m"])) / 2
        for low, high, value in paint:
            if low < middle < high:
                zone["material"] = _material(value)
    _zones(document)[:] = zones
    return document


def _impedance_at(zones: list[Doc], u: float, v: float) -> float:
    zone = next(zone for zone in zones if cast(list[float], zone["u_m"])[0] < u < cast(list[float], zone["u_m"])[1]
                and cast(list[float], zone["v_m"])[0] < v < cast(list[float], zone["v_m"])[1])
    return cast(float, cast(Doc, zone["material"])["impedance_pa_s_m"])


@pytest.mark.parametrize(("after", "kept"), [
    ([CutBox(id="z1", u_m=(2.5, 3.0), v_m=(0.0, 3.0))], {0.5: 12000.0, 3.5: 15000.0, 2.75: 20000.0}),
    ([CutBox(id="z1", u_m=(1.0, 1.5), v_m=(0.0, 3.0))], {0.5: 12000.0, 3.5: 15000.0, 1.25: 20000.0}),
    ([CutBox(id="z1", u_m=(3.1, 4.0), v_m=(0.0, 3.0))], {0.5: 12000.0, 3.05: 15000.0, 3.5: 20000.0}),
])
def test_shrinking_or_moving_a_box_leaves_the_areas_outside_alone(after: list[CutBox], kept: dict[float, float]) -> None:
    """第五步複審第三輪：框 u 1–3（20000）左右兩塊自動區 12000、15000。改小或搬走，空出來的地方跟旁邊自動區併成一塊時，
    那一塊照旁邊那一區認，從沒動過的地方不准換成舊框的材料（修前照中心認，u 0–1 整塊從 12000 變 20000）。"""
    document = _painted([CutBox(id="z1", u_m=(1.0, 3.0), v_m=(0.0, 3.0))], [(1.0, 3.0, 20000.0), (3.0, 4.0, 15000.0)])
    zones = cast(list[Doc], cut_wall(document, "x0", after)["zones"])
    assert {u: _impedance_at(zones, u, 1.5) for u in kept} == kept


def test_deleting_one_box_leaves_the_areas_outside_alone() -> None:
    """同上，刪掉 z1、留著 u 3.5–4 的 z2：空出來的地方接旁邊的自動區，u 0–1 照舊 12000（修前整塊變 20000）。"""
    first = [CutBox(id="z1", u_m=(1.0, 3.0), v_m=(0.0, 3.0)), CutBox(id="z2", u_m=(3.5, 4.0), v_m=(0.0, 3.0))]
    document = _painted(first, [(1.0, 3.0, 20000.0), (3.0, 3.5, 15000.0)])
    zones = cast(list[Doc], cut_wall(document, "x0", first[1:])["zones"])
    assert _impedance_at(zones, 0.5, 1.5) == 12000.0 and _impedance_at(zones, 3.25, 1.5) == 15000.0


def _two_unframed_auto_zones() -> Doc:
    document = _room()
    _zones(document)[:] = [
        {"area": "rectangle", "id": identifier, "u_m": [0.0, 4.0], "v_m": span, "material": _material(12000.0)}
        for identifier, span in (("auto1", [0.0, 2.0]), ("auto2", [2.0, 3.0]))]
    return document


def test_unset_and_explicit_default_method_are_the_same_for_the_outside_check() -> None:
    document = _two_unframed_auto_zones()
    outcome: list[Doc] | ZoneCutError
    try:
        outcome = _cut(document, 2.1, {"auto1": {"mode": "fixed"}})
    except ZoneCutError as exc:
        outcome = exc
    assert not isinstance(outcome, ZoneCutError), str(outcome)
    assert _upper_right(outcome)["material"] == _material(12000.0)


def test_keep_original_and_unset_default_method_still_differ() -> None:
    document = _two_unframed_auto_zones()
    with pytest.raises(ZoneCutError, match="框外"):
        _cut(document, 2.1, {"auto1": {"mode": "keep_original"}})


def test_deleting_the_last_box_returns_the_wall_to_its_own_default() -> None:
    document = _painted([CutBox(id="z1", u_m=(1.0, 3.0), v_m=(0.0, 3.0))], [(1.0, 3.0, 20000.0)])
    before = deepcopy(document)
    result = cut_wall(document, "x0", [])
    assert result["zones"] == [{"area": "whole_wall", "material": _material(12000.0)}]
    assert result["inherited"] == {"whole_wall": "auto1"}
    assert result["filled_ids"] == []
    assert document == before


def _freed_strip_example(wider: bool = False) -> tuple[Doc, list[CutBox]]:
    """原例刪右側 z2；成功例加寬 z2 到 1 m，並縮短中間 z3，讓中段併入舊自動區。"""
    start, middle_end = (3.0, 2.5) if wider else (3.5, 3.5)
    boxes = [CutBox(id="z1", u_m=(2.5, 4.0), v_m=(2.0, 2.5)),
             CutBox(id="z2", u_m=(start, 4.0), v_m=(0.5, 2.0)),
             CutBox(id="z3", u_m=(1.0, middle_end), v_m=(1.0, 1.5))]
    entries = [(box.id, box.u_m, box.v_m, value) for box, value in zip(boxes, (1001.0, 1002.0, 1003.0))]
    entries.extend([
        ("auto1", (0.0, 4.0), (0.0, 0.5), 100.0), ("auto2", (0.0, start), (0.5, 1.0), 300.0),
        ("auto3", (0.0, 1.0), (1.0, 3.0), 300.0), ("auto4", (1.0, start), (1.5, 2.0), 100.0),
        ("auto5", (1.0, 2.5), (2.0, 3.0), 300.0), ("auto6", (2.5, 4.0), (2.5, 3.0), 200.0)])
    if wider:
        entries.append(("auto7", (middle_end, start), (1.0, 1.5), 300.0))
    document = _room()
    _zones(document)[:] = [{"area": "rectangle", "id": identifier, "u_m": list(u), "v_m": list(v),
                            "material": _material(value)} for identifier, u, v, value in entries]
    return document, [boxes[0], boxes[2]]


@pytest.mark.parametrize("same_material", [False, True], ids=["different-material", "different-method"])
def test_freed_pieces_with_tied_different_neighbours_inherit_the_largest_surface_group(same_material: bool) -> None:
    document, boxes = _freed_strip_example()
    if same_material:
        next(zone for zone in _zones(document) if zone["id"] == "auto1")["material"] = _material(300.0)
    before = deepcopy(document)
    # 做法欄照舊；即使材料相同，保留原牆與預設固定做法並列也要告知選到誰。
    settings: dict[str, dict[str, object]] = {"x0": {"auto1": {"mode": "keep_original"}}} if same_material else {}
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={"scheme": document, "wall": "x0",
                               "boxes": [box.model_dump() for box in boxes], **({"zone_settings": settings} if settings else {})})
    assert response.status_code == 200
    result = cast(Doc, response.json())
    assert result["freed_from"] == [{"u_m": [3.5, 4.0], "v_m": [0.5, 1.0], "source": "auto1"}]
    assert set(result) == {"zones", "filled_ids", "inherited", "freed_from"}
    zones = cast(list[Doc], result["zones"])
    piece = next(zone for zone in zones if zone["u_m"] == [3.5, 4.0] and zone["v_m"] == [0.5, 1.0])
    assert piece["material"] == _material(300.0 if same_material else 100.0)
    assert cast(dict[str, str], result["inherited"])[str(piece["id"])] == "auto1"
    assert document == before


def test_freed_piece_note_uses_the_previous_wall_and_zone_display_name(tmp_path: Path, browser: Browser) -> None:
    document, boxes = _freed_strip_example()
    full = symmetry_document()
    scene = cast(Doc, full["scene"])
    scene["room_m"] = cast(Doc, document["scene"])["room_m"]
    cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])["x0"] = _zones(document)
    document = full
    before = deepcopy(document)
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "sym-sample")
        name = cast(str, page.evaluate("zoneCalled('x0', 'auto1')"))
        assert "前牆" in name and "靠地板那條" in name
        with page.expect_response("**/api/zone-cut") as response:
            assert page.evaluate("boxes => elevationCut.cutWall('x0', boxes)", [box.model_dump() for box in boxes])
        assert response.value.status == 200
        result = cast(Doc, response.value.json())
        assert set(cast(Doc, response.value.request.post_data_json)) == {"scheme", "wall", "boxes"}
        assert result["freed_from"] == [{"u_m": [3.5, 4.0], "v_m": [0.5, 1.0], "source": "auto1"}]
        expect(page.locator("#elevation-note")).to_contain_text(f"空出來那一塊接了{name}的材料")
        assert "auto" not in page.locator("#elevation-note").inner_text()
        assert watched.page_errors == [] and watched.console_errors == []
    zones = cast(list[Doc], result["zones"])
    piece = next(zone for zone in zones if zone["u_m"] == [3.5, 4.0] and zone["v_m"] == [0.5, 1.0])
    assert piece["material"] == _material(100.0)
    assert cast(dict[str, str], result["inherited"])[str(piece["id"])] == "auto1"
    assert document == before


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("different_setting", [False, True])
def test_tied_neighbours_compare_group_area_and_keep_the_selected_method(reverse: bool, different_setting: bool) -> None:
    """四邊各接 1 m；下方 4 m²，另三區同材合計 6 m²。上方做法不同時拆組，下方勝出。"""
    freed = Box("vacated", (1.0, 2.0), (1.0, 2.0))
    neighbours: list[tuple[Box, Doc]] = [(Box(identifier, u, v), {"material": _material(value)}) for identifier, u, v, value in (
        ("auto1", (0.0, 4.0), (0.0, 1.0), 100.0), ("auto2", (0.0, 1.0), (1.0, 2.0), 300.0),
        ("auto3", (2.0, 4.0), (1.0, 2.0), 300.0), ("auto4", (0.0, 3.0), (2.0, 3.0), 300.0))]
    settings: dict[str, object] = {"auto4": {"mode": "keep_original"}} if different_setting else {}
    if reverse:
        neighbours.reverse()
    selected = _freed_source(freed, neighbours, settings)
    assert selected is not None
    source, surface = selected
    assert source == ("auto1" if different_setting else "auto4")
    assert surface == {"material": _material(100.0 if different_setting else 300.0)}


@pytest.mark.parametrize("reverse", [False, True])
def test_equal_neighbour_groups_use_bottom_then_left_coordinates(reverse: bool) -> None:
    freed = Box("vacated", (1.0, 2.0), (1.0, 2.0))
    neighbours: list[tuple[Box, Doc]] = [(Box(identifier, u, v), {"material": _material(value)}) for identifier, u, v, value in (
        ("auto9", (1.0, 2.0), (0.0, 1.0), 100.0), ("auto1", (0.0, 1.0), (1.0, 2.0), 200.0),
        ("auto2", (2.0, 3.0), (1.0, 2.0), 300.0))]
    if reverse:
        neighbours.reverse()
    selected = _freed_source(freed, neighbours, None)
    assert selected == ("auto9", {"material": _material(100.0)})
    assert _freed_source(freed, neighbours[1:] if not reverse else neighbours[:-1], None) == (
        "auto1", {"material": _material(200.0)})


def test_a_freed_piece_takes_the_auto_zone_it_shares_the_longest_edge_with() -> None:
    """空塊 u 3–4、v .5–1 共底邊 1 m／左邊 .5 m；中、上段各併入原有自動區，維持 300、100。"""
    document, boxes = _freed_strip_example(wider=True)
    before = deepcopy(document)
    result = cut_wall(document, "x0", boxes)
    assert set(result) == {"zones", "filled_ids", "inherited"}
    zones = cast(list[Doc], result["zones"])
    inherited = cast(dict[str, str], result["inherited"])
    for u, v, value, source in (([3.0, 4.0], [0.5, 1.0], 100.0, "auto1"),
                                ([2.5, 4.0], [1.0, 1.5], 300.0, "auto7"),
                                ([2.5, 4.0], [1.5, 2.0], 100.0, "auto4")):
        piece = next(zone for zone in zones if zone["u_m"] == u and zone["v_m"] == v)
        assert piece["material"] == _material(value)
        assert inherited[str(piece["id"])] == source
    assert all(zone["material"] != _material(1002.0) for zone in zones)
    assert document == before


def test_equal_neighbour_materials_and_methods_do_not_add_reply_fields() -> None:
    document, boxes = _freed_strip_example()
    next(zone for zone in _zones(document) if zone["id"] == "auto1")["material"] = _material(300.0)
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={"scheme": document, "wall": "x0",
                               "boxes": [box.model_dump() for box in boxes]})
    assert response.status_code == 200
    assert set(response.json()) == {"zones", "filled_ids", "inherited"}


def test_a_freed_piece_with_only_corner_contact_keeps_the_old_box_material() -> None:
    document, boxes = _freed_strip_example()
    next(zone for zone in _zones(document) if zone["id"] == "auto1")["material"] = _material(300.0)
    before = deepcopy(document)
    result = cut_wall(document, "x0", boxes, {"x0": {"auto1": {"mode": "fixed"}}})
    zones = cast(list[Doc], result["zones"])
    assert _impedance_at(zones, 3.75, 0.75) == 300.0
    assert _impedance_at(zones, 3.75, 1.25) == 1002.0
    assert _impedance_at(zones, 3.75, 1.75) == 100.0
    middle = next(zone for zone in zones if zone["u_m"] == [3.5, 4.0] and zone["v_m"] == [1.0, 1.5])
    assert cast(dict[str, str], result["inherited"])[str(middle["id"])] == "z2"
    assert document == before


@pytest.mark.parametrize(("span", "source", "value"), [
    ((1.0, 3.0), "auto1", 12000.0),  # 中心在刪掉的框裡，兩側等距：照 #1104 取第一個最近區。
    ((0.5, 2.5), "auto2", 15000.0),  # 中心在刪掉的框裡，右側自動區較近。
    ((0.5, 1.0), "auto2", 15000.0),  # 中心就在右側自動區裡。
])
def test_deleting_the_last_box_with_different_outside_materials_uses_the_centre_auto_zone(
        span: tuple[float, float], source: str, value: float) -> None:
    document = _painted([CutBox(id="z1", u_m=span, v_m=(0.0, 3.0))],
                        [(span[0], span[1], 20000.0), (span[1], 4.0, 15000.0)])
    before = deepcopy(document)
    result = cut_wall(document, "x0", [])
    assert result["zones"] == [{"area": "whole_wall", "material": _material(value)}]
    assert result["inherited"] == {"whole_wall": source}
    assert cast(list[Doc], result["zones"])[0]["material"] != _material(20000.0)
    assert result["filled_ids"] == []
    assert document == before


@pytest.mark.parametrize("reverse", [False, True])
def test_clearing_different_auto_zones_uses_the_physical_owner_at_the_centre_boundary(reverse: bool) -> None:
    document = _room()
    _zones(document)[:] = [
        {"area": "rectangle", "id": identifier, "u_m": span, "v_m": [0.0, 3.0], "material": _material(value)}
        for identifier, span, value in (("auto1", [0.0, 2.0], 12000.0), ("auto2", [2.0, 3.0], 15000.0),
                                        ("z1", [3.0, 4.0], 20000.0))]
    if reverse:
        _zones(document).reverse()
    before = deepcopy(document)
    result = cut_wall(document, "x0", [])
    assert result["zones"] == [{"area": "whole_wall", "material": _material(15000.0)}]
    assert result["inherited"] == {"whole_wall": "auto2"}
    assert document == before


def test_deleting_a_box_that_covered_the_whole_wall_keeps_the_centre_material() -> None:
    document = _painted([CutBox(id="z1", u_m=(0.0, 4.0), v_m=(0.0, 3.0))], [(0.0, 4.0, 20000.0)])
    before = deepcopy(document)
    result = cut_wall(document, "x0", [])
    assert result["zones"] == [{"area": "whole_wall", "material": _material(20000.0)}]
    assert result["inherited"] == {"whole_wall": "z1"}
    assert document == before


@pytest.mark.parametrize(("settings", "scattering", "source"), [
    ({"auto2": {"mode": "fixed"}}, False, "auto1"),
    ({"auto2": {"mode": "keep_original"}}, False, "auto2"),
    ({"auto2": {"mode": "search", "max_depth_m": 0.17}}, False, "auto2"),
    ({}, True, "auto2"),
])
def test_last_box_accepts_different_methods_or_scattering_and_inherits_the_selected_auto_zone(
        settings: dict[str, object], scattering: bool, source: str) -> None:
    document = _painted([CutBox(id="z1", u_m=(0.5, 1.0), v_m=(0.0, 3.0))], [(0.5, 1.0, 20000.0)])
    if scattering:
        next(zone for zone in _zones(document) if zone["id"] == "auto2")["scattering"] = 0.3
    before = deepcopy(document)
    result = cut_wall(document, "x0", [], {"x0": settings})
    surface: Doc = {"area": "whole_wall", "material": _material(12000.0)}
    if scattering:
        surface["scattering"] = 0.3
    assert result["zones"] == [surface]
    assert result["inherited"] == {"whole_wall": source}
    assert document == before


@pytest.mark.parametrize("different_setting", [False, True])
def test_outside_change_names_the_narrow_strip_not_the_big_cells(different_setting: bool) -> None:
    """B／B′：新補滿塊 u .81–1.2、v 0–3；窄條占 .57 m²，另三格同材／同做法合計 .6 m²。"""
    document = _room()
    entries = [("z1", (1.2, 4.0), (0.0, 3.0), 20000.0),
               ("auto1", (0.0, 1.0), (0.0, 3.0), 12000.0),
               ("auto2", (1.0, 1.2), (0.0, 1.0), 15000.0),
               ("auto3", (1.0, 1.2), (1.0, 2.0), 15000.0),
               ("auto4", (1.0, 1.2), (2.0, 3.0), 15000.0)]
    _zones(document)[:] = [{"area": "rectangle", "id": identifier, "u_m": list(u), "v_m": list(v),
                            "material": _material(12000.0 if different_setting and identifier != "z1" else value)}
                           for identifier, u, v, value in entries]
    before = deepcopy(document)
    settings: dict[str, dict[str, object]] = {"x0": {"auto1": {"mode": "search"}}} if different_setting else {}
    with pytest.raises(ZoneCutError) as caught:
        cut_wall(document, "x0", [CutBox(id="z1", u_m=(1.2, 4.0), v_m=(0.0, 3.0)),
                                  CutBox(id="z2", u_m=(0.0, 0.81), v_m=(0.0, 3.0))], settings)
    assert [(box.u_m, box.v_m) for box in caught.value.outside] == [((0.81, 1.0), (0.0, 3.0))]
    assert "從「auto1」換成「auto2」" in str(caught.value)
    assert caught.value.thin == ()
    assert document == before
