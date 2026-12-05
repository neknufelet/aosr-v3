"""斜牆初始材質由伺服器在存檔、預覽前補齊；不開瀏覽器。"""
from __future__ import annotations

from copy import deepcopy
from typing import cast

from aosr.gui.plan_corners import fill_corner_materials
from tests.engine.test_gui_input_room_section_browser import _room

Doc = dict[str, object]
BASE = {"kind": "constant_impedance", "impedance_pa_s_m": 4567.0}
OWN = {"kind": "constant_impedance", "impedance_pa_s_m": 12345.0}


def _document() -> Doc:
    document = _room("plan-corners")
    scene = cast(Doc, document["scene"])
    scene["plan"] = {
        "front_wall": "x0",
        "left": {"front_inset_m": 0, "back_inset_m": 0},
        "right": {"front_inset_m": 0, "back_inset_m": 0},
        **{corner: {"along_end_m": 0, "along_side_m": 0}
           for corner in ("front_left", "front_right", "back_left", "back_right")},
    }
    # 01 只做左右對稱：兩個後角一起切；右側牆 yL 沒分區，所以只有後左角補材質。
    cast(Doc, scene["plan"])["back_left"] = {"along_end_m": 1, "along_side_m": 1}
    cast(Doc, scene["plan"])["back_right"] = {"along_end_m": 1, "along_side_m": 1}
    scene["surface_zones_by_wall"] = {"y0": [
        {"area": "rectangle", "id": "door", "u_m": [1.0, 2.0], "v_m": [0.0, 2.1],
         "material": {"kind": "constant_impedance", "impedance_pa_s_m": 100.0}},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 1.0], "v_m": [0.0, 3.2], "material": BASE},
    ]}
    return document


def _plan(document: object) -> Doc:
    return cast(Doc, cast(Doc, cast(Doc, document)["scene"])["plan"])


def test_cut_corner_gets_the_partitioned_side_walls_fill_material() -> None:
    result = fill_corner_materials(_document())
    materials = cast(Doc, _plan(result)["corner_materials"])
    assert cast(Doc, materials["back_left"])["material"] == BASE
    assert "back_right" not in materials


def test_an_explicit_corner_material_is_not_overwritten() -> None:
    document = _document()
    _plan(document)["corner_materials"] = {"back_left": {"material": OWN}}
    result = fill_corner_materials(document)
    assert cast(Doc, cast(Doc, _plan(result)["corner_materials"])["back_left"])["material"] == OWN


def test_material_is_removed_when_its_corner_is_no_longer_cut() -> None:
    document = _document()
    _plan(document)["back_left"] = _plan(document)["back_right"] = {"along_end_m": 0, "along_side_m": 0}
    _plan(document)["corner_materials"] = {"back_left": {"material": OWN}}
    result = fill_corner_materials(document)
    assert "corner_materials" not in _plan(result)


def test_an_asymmetric_plan_is_returned_unchanged() -> None:
    document = _document()
    cast(Doc, _plan(document)["right"])["front_inset_m"] = 0.4
    before = deepcopy(document)
    assert fill_corner_materials(document) == before


def test_a_measured_fill_material_is_not_written_to_a_corner() -> None:
    document = _document()
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])["y0"]
    zones[1]["material"] = {"kind": "measured_impedance", "points": [
        {"frequency_hz": 100.0, "real_pa_s_m": 1000.0, "imag_pa_s_m": 0.0},
        {"frequency_hz": 200.0, "real_pa_s_m": 1100.0, "imag_pa_s_m": 0.0},
    ]}
    assert "corner_materials" not in _plan(fill_corner_materials(document))


def test_a_fill_with_an_optional_null_still_gives_the_corner_its_material() -> None:
    """網頁送來的纖維層帶選填的 porosity: null（網頁驗證會先移掉）：補斜牆材質也要先移掉再驗，不然斜牆沒補、存檔被擋（sol 審 H6a 第三輪）。"""
    document = _document()
    fibrous = {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "porous", "material_class": "fibrous", "model": "komatsu", "thickness_m": 0.05,
         "flow_resistivity_pa_s_m2": 16000.0, "porosity": None}]}
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])["y0"]
    zones[1]["material"] = fibrous
    materials = cast(Doc, _plan(fill_corner_materials(document)).get("corner_materials"))
    assert materials is not None and "back_left" in materials
    layer = cast(list[Doc], cast(Doc, cast(Doc, materials["back_left"])["material"])["layers"])[0]
    assert "porosity" not in layer
