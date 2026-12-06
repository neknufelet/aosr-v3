"""斜牆初始材質由伺服器在存檔、預覽前補齊；不開瀏覽器。"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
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


def test_construction_door_window_is_treated_as_opening_not_fill() -> None:
    """考卷 ③ 後端：材料設計器存的 construction 自製門窗（就算叫 auto1）在 plan_corners 被當門窗，不是補滿區。"""
    from aosr.materials.construction_models import AirLayer, BoardLayer
    from aosr.materials.library import ConstructionEntry, builtin_entries

    custom_door = ConstructionEntry(
        id="custom_acoustic_door",
        label="自製隔音門",
        provenance="model",
        source="測試自製門",
        kind="construction",
        layers=(
            BoardLayer(kind="board", thickness_m=0.04, surface_mass_kg_m2=28.0, resistance_pa_s_m=20.0),
            AirLayer(kind="air", thickness_m=0.05),
        ),
        backing="rigid",
        product=True,
        placement="door_window",
    )
    door_mat = custom_door.preview_assembly().model_dump(mode="json")
    lib = (*builtin_entries(), custom_door)

    # (a) 自製門代號叫 auto1，補滿區叫 auto2（BASE）：排除門，斜牆拿到 BASE。
    doc_a = _document()
    cast(dict[str, list[Doc]], cast(Doc, doc_a["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "auto1", "u_m": [1.0, 2.0], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "auto2", "u_m": [0.0, 1.0], "v_m": [0.0, 3.2], "material": BASE},
    ]
    res_a = fill_corner_materials(doc_a, library=lib)
    assert cast(Doc, cast(Doc, _plan(res_a)["corner_materials"])["back_left"])["material"] == BASE

    # (b) 整面只有自製門（叫 auto1），沒有其他補滿區：絕不把自製門當補滿寫進斜牆。
    doc_b = _document()
    cast(dict[str, list[Doc]], cast(Doc, doc_b["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 6.0], "v_m": [0.0, 3.2], "material": door_mat},
    ]
    res_b = fill_corner_materials(doc_b, library=lib)
    assert "corner_materials" not in _plan(res_b)

    # (c) 自製門叫 auto1，補滿區叫 left／right（都不是 autoN）：照材料種類排掉門後仍補出 BASE。
    doc_c = _document()
    cast(dict[str, list[Doc]], cast(Doc, doc_c["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "auto1", "u_m": [1.0, 2.0], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "left", "u_m": [0.0, 1.0], "v_m": [0.0, 3.2], "material": BASE},
        {"area": "rectangle", "id": "right", "u_m": [2.0, 6.0], "v_m": [0.0, 3.2], "material": BASE},
    ]
    res_c = fill_corner_materials(doc_c, library=lib)
    assert cast(Doc, cast(Doc, _plan(res_c)["corner_materials"])["back_left"])["material"] == BASE


def test_saving_through_the_api_uses_the_user_library_to_recognise_a_custom_door(tmp_path: Path) -> None:
    """正式存檔（PUT /api/schemes）補斜牆材質時，認門窗要用使用者材料庫：材料庫裡的自製門（叫 auto1）不能被當補滿區，
    否則補滿材料判成不一致、斜牆沒補、存檔被擋（主對話，第五輪複查前補）。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.materials.construction_models import AirLayer, BoardLayer
    from aosr.materials.library import ConstructionEntry

    custom_door = ConstructionEntry(
        id="custom_acoustic_door", label="自製隔音門", provenance="model", source="測試自製門", kind="construction",
        layers=(BoardLayer(kind="board", thickness_m=0.04, surface_mass_kg_m2=28.0, resistance_pa_s_m=20.0),
                AirLayer(kind="air", thickness_m=0.05)),
        backing="rigid", product=True, placement="door_window")
    (tmp_path / "materials.json").write_text(json.dumps({"schema_version": "aosr.material_library.v1",
        "materials": [custom_door.model_dump(mode="json")]}, ensure_ascii=False), encoding="utf-8")
    document = _document()
    room = cast(dict[str, float], cast(Doc, document["scene"])["room_m"])
    length, height = room["Lx"], room["Lz"]  # 前牆 x0：左側牆 y0 沿 x、長＝Lx
    cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "auto1", "u_m": [1.0, 2.0], "v_m": [0.0, 2.1],
         "material": custom_door.preview_assembly().model_dump(mode="json")},
        {"area": "rectangle", "id": "auto2", "u_m": [0.0, 1.0], "v_m": [0.0, height], "material": BASE},
        {"area": "rectangle", "id": "auto3", "u_m": [2.0, length], "v_m": [0.0, height], "material": BASE},
        {"area": "rectangle", "id": "auto4", "u_m": [1.0, 2.0], "v_m": [2.1, height], "material": BASE},
    ]
    scene = cast(Doc, document["scene"])
    scene.pop("impedance_pa_s_per_m_by_wall", None)  # 一份方案的牆面只給分區清單一種寫法
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    for wall in ("floor", "ceiling", "x0", "xL", "yL"):
        zones[wall] = [{"area": "whole_wall", "material": BASE}]
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    reply = client.put(f"/api/schemes/{document['scheme_id']}", json=document, headers={"If-None-Match": "*"})
    assert reply.status_code in (200, 201), reply.text
    stored = json.loads((tmp_path / "schemes" / f"{document['scheme_id']}.json").read_text(encoding="utf-8"))
    scheme = cast(Doc, stored.get("scheme", stored))
    plan = cast(Doc, cast(Doc, scheme["scene"])["plan"])
    assert cast(Doc, cast(Doc, plan["corner_materials"])["back_left"])["material"] == BASE


def test_corner_filling_never_reads_a_design_file_named_by_the_request_body(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """補斜牆材質不准拿本文的方案代號去讀磁碟上的設計檔（代號還沒驗、讀到的也是舊版）：存檔與預覽都照樣成功（sol 審第五輪）。"""
    from starlette.testclient import TestClient

    from aosr.gui import zone_design
    from aosr.gui.app import GuiSettings, create_app

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("補斜牆材質讀了磁碟上的設計檔")

    from aosr.gui import app as app_module

    monkeypatch.setattr(zone_design, "read_design", refuse)
    monkeypatch.setattr(app_module, "read_design", refuse, raising=False)  # app 若自己匯入了這個名字也要擋到
    document = _document()
    scene = cast(Doc, document["scene"])
    scene.pop("impedance_pa_s_per_m_by_wall", None)
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    room = cast(dict[str, float], scene["room_m"])
    zones["y0"] = [{"area": "whole_wall", "material": BASE}]
    for wall in ("floor", "ceiling", "x0", "xL", "yL"):
        zones[wall] = [{"area": "whole_wall", "material": BASE}]
    assert room["Lx"] > 0
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    assert client.post("/api/plan", json=document).status_code == 200
    reply = client.put(f"/api/schemes/{document['scheme_id']}", json=document, headers={"If-None-Match": "*"})
    assert reply.status_code in (200, 201), reply.text


def test_mounted_or_panel_auto1_is_never_used_as_corner_base_material() -> None:
    """考卷 C（1a／1c）：底牆格叫 left／right、唯一 auto1 是 03 貼層或板材區 → 斜牆不取貼層／板材；找不到一般底材就不寫。"""
    from aosr.materials.library import FixedEntry, builtin_entries

    mounted_layer: Doc = {
        "kind": "mounted_on_wall",
        "layers": [{"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0,
                    "model": "komatsu", "material_class": "fibrous"}],
        "wall": BASE,
    }
    # (a) 底牆格叫 left／right，唯一 auto1 是 03 貼層（mounted_on_wall）→ 斜牆取 BASE，不是貼層。
    doc_a = _document()
    cast(dict[str, list[Doc]], cast(Doc, doc_a["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "left", "u_m": [0.0, 2.0], "v_m": [0.0, 3.2], "material": BASE},
        {"area": "rectangle", "id": "auto1", "u_m": [2.0, 4.0], "v_m": [0.0, 3.2], "material": mounted_layer},
        {"area": "rectangle", "id": "right", "u_m": [4.0, 6.0], "v_m": [0.0, 3.2], "material": BASE},
    ]
    res_a = fill_corner_materials(doc_a)
    back_left_a = cast(Doc, cast(Doc, _plan(res_a)["corner_materials"])["back_left"])["material"]
    assert back_left_a == BASE
    assert cast(Doc, back_left_a)["kind"] != "mounted_on_wall"

    # (b) 底牆格叫 left／right，唯一 auto1 是 03 材料庫牆面吸音板（group=wall）→ 斜牆取 BASE，不是板材。
    panel_entry = next(e for e in builtin_entries() if e.id == "glass_wool_48k_50mm")
    assert isinstance(panel_entry, FixedEntry)
    panel_mat = panel_entry.surface_material().model_dump(mode="json")
    doc_b = _document()
    cast(dict[str, list[Doc]], cast(Doc, doc_b["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "left", "u_m": [0.0, 2.0], "v_m": [0.0, 3.2], "material": BASE},
        {"area": "rectangle", "id": "auto1", "u_m": [2.0, 4.0], "v_m": [0.0, 3.2], "material": panel_mat},
        {"area": "rectangle", "id": "right", "u_m": [4.0, 6.0], "v_m": [0.0, 3.2], "material": BASE},
    ]
    res_b = fill_corner_materials(doc_b)
    assert cast(Doc, cast(Doc, _plan(res_b)["corner_materials"])["back_left"])["material"] == BASE

    # (c) 整面只有門與 03 貼層區 auto1（沒有任何一般底材）→ 什麼都不寫，交給驗證報。
    door_entry = next(e for e in builtin_entries() if e.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = door_entry.surface_material().model_dump(mode="json")
    doc_c = _document()
    cast(dict[str, list[Doc]], cast(Doc, doc_c["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [0.0, 1.0], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [1.0, 6.0], "v_m": [0.0, 3.2], "material": mounted_layer},
    ]
    res_c = fill_corner_materials(doc_c)
    assert "corner_materials" not in _plan(res_c)


def test_api_plan_and_put_ignore_03_replaced_auto1_and_use_general_base(tmp_path: Path) -> None:
    """考卷 C2（API）：left／right 是一般底材、唯一 auto1 是 03 取代原牆（replaced_entry）→ /api/plan 預覽與 PUT 存檔都取一般底材。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.zone_design import DesignSettings, ZoneDesign

    replaced_imp: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 7777.0}
    document = _document()
    scene = cast(Doc, document["scene"])
    scene.pop("impedance_pa_s_per_m_by_wall", None)
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    room = cast(dict[str, float], scene["room_m"])
    length, height = room["Lx"], room["Lz"]
    zones["y0"] = [
        {"area": "rectangle", "id": "left", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": BASE},
        {"area": "rectangle", "id": "auto1", "u_m": [2.0, 4.0], "v_m": [0.0, height], "material": replaced_imp},
        {"area": "rectangle", "id": "right", "u_m": [4.0, length], "v_m": [0.0, height], "material": BASE},
    ]
    for wall in ("floor", "ceiling", "x0", "xL", "yL"):
        zones[wall] = [{"area": "whole_wall", "material": BASE}]
    design = DesignSettings(
        scheme_id=str(document["scheme_id"]),
        zones={"y0": {"auto1": ZoneDesign(mode="fixed", replaced_entry="concrete_100")}},
    )
    payload = {**document, "zone_design": {"settings": design.model_dump(mode="json"), "version": None}}

    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    preview = client.post("/api/plan", json=payload)
    assert preview.status_code == 200, preview.text
    assert preview.json()["corner_materials"]["back_left"]["material"] == BASE

    saved = client.put(f"/api/schemes/{document['scheme_id']}", json=payload, headers={"If-None-Match": "*"})
    assert saved.status_code in (200, 201), saved.text
    stored = json.loads((tmp_path / "schemes" / f"{document['scheme_id']}.json").read_text(encoding="utf-8"))
    stored_scheme = cast(Doc, stored.get("scheme", stored))
    stored_plan = cast(Doc, cast(Doc, stored_scheme["scene"])["plan"])
    assert cast(Doc, cast(Doc, stored_plan["corner_materials"])["back_left"])["material"] == BASE
