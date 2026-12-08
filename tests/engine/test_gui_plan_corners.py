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


def test_material_is_kept_when_its_corner_is_not_cut() -> None:
    """H7 #1446：使用者先挑好的斜牆材質即使該角沒切，fill_corner_materials 也不再刪掉。"""
    document = _document()
    _plan(document)["back_left"] = _plan(document)["back_right"] = {"along_end_m": 0, "along_side_m": 0}
    _plan(document)["corner_materials"] = {"back_left": {"material": OWN}}
    result = fill_corner_materials(document)
    assert cast(Doc, cast(Doc, _plan(result)["corner_materials"])["back_left"])["material"] == OWN


def test_an_asymmetric_plan_is_returned_unchanged() -> None:
    document = _document()
    cast(Doc, _plan(document)["right"])["front_inset_m"] = 0.4
    before = deepcopy(document)
    assert fill_corner_materials(document) == before


def test_a_measured_fill_material_is_written_to_the_corner() -> None:
    """側牆補滿區是實測表：斜牆照樣拿到它（#1446 第 1 條）。"""
    document = _document()
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])["y0"]
    zones[1]["material"] = _measured_table()
    materials = cast(Doc, _plan(fill_corner_materials(document))["corner_materials"])
    assert cast(Doc, materials["back_left"])["material"] == _measured_table()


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
    """考卷 C（1a／1c）：底牆格叫 left／right、唯一 auto1 是 03 貼層或板材區 → 斜牆不取貼層／板材；
    整面只有門與貼層則拆出原牆、不回貼層本身；只有門與無原牆板材時什麼都不寫。"""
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

    # (c) 整面只有門與 03 貼層區 auto1（沒有未貼的底材）→ 拆出貼層背後的原牆 BASE（絕不寫貼層本身）。
    door_entry = next(e for e in builtin_entries() if e.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door_mat = door_entry.surface_material().model_dump(mode="json")
    doc_c = _document()
    cast(dict[str, list[Doc]], cast(Doc, doc_c["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [0.0, 1.0], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [1.0, 6.0], "v_m": [0.0, 3.2], "material": mounted_layer},
    ]
    res_c = fill_corner_materials(doc_c)
    back_left_c = cast(Doc, cast(Doc, _plan(res_c)["corner_materials"])["back_left"])["material"]
    assert back_left_c == BASE
    assert cast(Doc, back_left_c)["kind"] != "mounted_on_wall"

    # (d) 整面只有門與無原牆的 03 板材區（glass_wool_48k_50mm、無 backing_wall）→ 什麼都不寫。
    doc_d = _document()
    cast(dict[str, list[Doc]], cast(Doc, doc_d["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [0.0, 1.0], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [1.0, 6.0], "v_m": [0.0, 3.2], "material": panel_mat},
    ]
    res_d = fill_corner_materials(doc_d)
    assert "corner_materials" not in _plan(res_d)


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


def _measured_table() -> Doc:
    return {
        "kind": "measured_impedance",
        "points": [
            {"frequency_hz": 100.0, "real_pa_s_m": 900.0, "imag_pa_s_m": -300.0},
            {"frequency_hz": 1000.0, "real_pa_s_m": 700.0, "imag_pa_s_m": -100.0},
        ],
        "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.1}], "backing": "rigid"},
        "source_and_conditions": "考卷用",
        "fill_rule": "log_linear_table_base_assembly_outside_v1",
    }


def _api_front_cut_measured_document(*, with_door: bool, with_pick: bool) -> Doc:
    document = _document()
    scene = cast(Doc, document["scene"])
    scene.pop("impedance_pa_s_per_m_by_wall", None)
    room = cast(dict[str, float], scene["room_m"])
    length, height = room["Lx"], room["Lz"]
    plan = _plan(document)
    plan["back_left"] = plan["back_right"] = {"along_end_m": 0, "along_side_m": 0}
    plan["front_left"] = plan["front_right"] = {"along_end_m": 1, "along_side_m": 1}
    if with_pick:
        plan["corner_materials"] = {"front_left": {"material": OWN}}
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    if with_door:
        zones["y0"] = [
            {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1], "material": BASE},
            {"area": "rectangle", "id": "auto1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": _measured_table()},
            {"area": "rectangle", "id": "auto2", "u_m": [3.0, length], "v_m": [0.0, height], "material": _measured_table()},
            {"area": "rectangle", "id": "auto3", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": _measured_table()},
        ]
    else:
        zones["y0"] = [{"area": "whole_wall", "material": _measured_table()}]
    for wall in ("floor", "ceiling", "x0", "xL", "yL"):
        zones[wall] = [{"area": "whole_wall", "material": BASE}]
    return document


@pytest.mark.parametrize("with_door", [False, True], ids=["whole-measured", "partitioned-measured"])
def test_api_save_measured_side_wall_front_left_pick_succeeds_and_unpicked_follows(
    tmp_path: Path, with_door: bool,
) -> None:
    """H7 伺服器（#1446 第 1 條）：側牆是實測表時，沒挑前左斜牆→存檔成功（分區側牆把補滿區的實測表寫進斜牆；
    整面一區的側牆不寫 corner_materials，斜牆直接照側牆算）；挑了固定材料→存檔成功。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app

    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")

    unpicked = {**_api_front_cut_measured_document(with_door=with_door, with_pick=False),
                "scheme_id": f"measured-unpicked-{int(with_door)}"}
    assert client.post("/api/plan", json=unpicked).status_code == 200
    saved_unpicked = client.put(f"/api/schemes/{unpicked['scheme_id']}", json=unpicked, headers={"If-None-Match": "*"})
    assert saved_unpicked.status_code in (200, 201), saved_unpicked.text
    stored_unpicked = json.loads((tmp_path / "schemes" / f"{unpicked['scheme_id']}.json").read_text(encoding="utf-8"))
    plan_unpicked = _plan(cast(Doc, stored_unpicked.get("scheme", stored_unpicked)))
    if with_door:
        assert cast(Doc, cast(Doc, plan_unpicked["corner_materials"])["front_left"])["material"] == _measured_table()
    else:
        assert "corner_materials" not in plan_unpicked

    picked = {**_api_front_cut_measured_document(with_door=with_door, with_pick=True),
              "scheme_id": f"measured-picked-{int(with_door)}"}
    saved = client.put(f"/api/schemes/{picked['scheme_id']}", json=picked, headers={"If-None-Match": "*"})
    assert saved.status_code in (200, 201), saved.text
    stored = json.loads((tmp_path / "schemes" / f"{picked['scheme_id']}.json").read_text(encoding="utf-8"))
    stored_scheme = cast(Doc, stored.get("scheme", stored))
    stored_plan = cast(Doc, cast(Doc, stored_scheme["scene"])["plan"])
    assert cast(Doc, cast(Doc, stored_plan["corner_materials"])["front_left"])["material"] == OWN


def test_api_save_keeps_picked_material_for_an_uncut_corner(tmp_path: Path) -> None:
    """H7 伺服器：沒切的角挑了材料，存檔後還在。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app

    document = _document()
    scene = cast(Doc, document["scene"])
    scene.pop("impedance_pa_s_per_m_by_wall", None)
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    for wall in ("floor", "ceiling", "x0", "xL", "y0", "yL"):
        zones[wall] = [{"area": "whole_wall", "material": BASE}]
    plan = _plan(document)
    plan["back_left"] = plan["back_right"] = {"along_end_m": 0, "along_side_m": 0}
    plan["corner_materials"] = {"front_left": {"material": OWN}}

    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    saved = client.put(f"/api/schemes/{document['scheme_id']}", json=document, headers={"If-None-Match": "*"})
    assert saved.status_code in (200, 201), saved.text
    stored = json.loads((tmp_path / "schemes" / f"{document['scheme_id']}.json").read_text(encoding="utf-8"))
    stored_scheme = cast(Doc, stored.get("scheme", stored))
    stored_plan = cast(Doc, cast(Doc, stored_scheme["scene"])["plan"])
    assert cast(Doc, cast(Doc, stored_plan["corner_materials"])["front_left"])["material"] == OWN


BASE_B: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 6789.0}


def _api_partitioned_cut_document(scheme_id: str, side_material: Doc, *, back_left_material: Doc | None = None) -> Doc:
    from aosr.scoring.receiver_set import primary_cross

    document = _document()
    document["scheme_id"] = scheme_id
    document["receiver_set"] = primary_cross(primary_position_m=(3.0, 3.0, 1.2), offset_m=0.1).model_dump(mode="json")
    scene = cast(Doc, document["scene"])
    scene.pop("impedance_pa_s_per_m_by_wall", None)
    room = cast(dict[str, float], scene["room_m"])
    length, height = room["Lx"], room["Lz"]
    zones = cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])
    zones["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1],
         "material": {"kind": "constant_impedance", "impedance_pa_s_m": 100.0}},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": side_material},
        {"area": "rectangle", "id": "auto2", "u_m": [3.0, length], "v_m": [0.0, height], "material": side_material},
        {"area": "rectangle", "id": "auto3", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": side_material},
    ]
    for wall in ("floor", "ceiling", "x0", "xL", "yL"):
        zones[wall] = [{"area": "whole_wall", "material": BASE}]
    if back_left_material is not None:
        _plan(document)["corner_materials"] = {"back_left": {"material": back_left_material}}
    return document


def _search_snapshot_back_left(tmp_path: Path, scheme_id: str) -> Doc:
    import threading

    from aosr.config.paths import config_path
    from aosr.gui.search_jobs import SearchJobs
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    jobs = SearchJobs(tmp_path, launcher=FakeLauncher(), engine_commit="c" * 40,
                      capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    view = jobs.room_search(scheme_id, {"room_range": {"Lx": {"low": 6.5, "high": 7.5}}})
    snapshot = json.loads((jobs.root / str(view["job_id"]) / "scheme.json").read_text(encoding="utf-8"))
    corners = cast(Doc, cast(Doc, cast(Doc, snapshot["scene"])["plan"])["corner_materials"])
    return cast(Doc, cast(Doc, corners["back_left"])["material"])


def test_unpicked_corner_follows_side_wall_on_save_preview_and_search_start(tmp_path: Path) -> None:
    """H7 第三輪考卷 1（沒挑）：側牆 A 存檔→改成 B 再存→斜牆變 B；搜尋開始建的快照斜牆也是 B；沒切又沒挑會拿掉。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.zone_design import DesignSettings

    scheme_id = "unpicked-follow"
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    design_doc: Doc = {"schema_version": "aosr.zone_design.v1", "scheme_id": scheme_id, "zones": {}, "picked_corners": []}
    first = client.put(f"/api/schemes/{scheme_id}", headers={"If-None-Match": "*"},
                       json={**_api_partitioned_cut_document(scheme_id, BASE),
                             "zone_design": {"settings": design_doc, "version": None}})
    assert first.status_code in (200, 201), first.text
    stored_a = json.loads((tmp_path / "schemes" / f"{scheme_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, cast(Doc, _plan(stored_a)["corner_materials"])["back_left"])["material"] == BASE

    stale_b = _api_partitioned_cut_document(scheme_id, BASE_B, back_left_material=BASE)
    preview = client.post("/api/plan", json={**stale_b, "zone_design": {"settings": design_doc, "version": None}})
    assert preview.status_code == 200, preview.text
    assert preview.json()["corner_materials"]["back_left"]["material"] == BASE_B

    second = client.put(f"/api/schemes/{scheme_id}",
                        headers={"If-Match": str(first.json()["version"])},
                        json={**stale_b, "zone_design": {"settings": design_doc,
                                                          "version": first.json()["zone_design"]["version"]}})
    assert second.status_code == 200, second.text
    stored_b = json.loads((tmp_path / "schemes" / f"{scheme_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, cast(Doc, _plan(stored_b)["corner_materials"])["back_left"])["material"] == BASE_B

    # 磁碟方案還留著舊自動值 A、側牆已是 B、設計設定 picked_corners=[]：搜尋開始重算快照也要變 B。
    (tmp_path / "schemes" / f"{scheme_id}.json").write_text(json.dumps(stale_b), encoding="utf-8")
    assert _search_snapshot_back_left(tmp_path, scheme_id) == BASE_B

    uncut = _document()
    _plan(uncut)["back_left"] = _plan(uncut)["back_right"] = {"along_end_m": 0, "along_side_m": 0}
    _plan(uncut)["corner_materials"] = {"back_left": {"material": BASE}}
    cleaned = fill_corner_materials(uncut, settings=DesignSettings(scheme_id="plan-corners", picked_corners=()))
    assert "corner_materials" not in _plan(cleaned)


def test_picked_corner_and_legacy_design_stay_fixed_when_side_wall_changes(tmp_path: Path) -> None:
    """H7 第三輪考卷 1（挑了與舊檔）：picked_corners 有它→改側牆後斜牆不變；舊設計設定沒有這一格→現有斜牆當挑的、不變。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app

    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")

    picked_id = "picked-fixed"
    picked_design: Doc = {"schema_version": "aosr.zone_design.v1", "scheme_id": picked_id, "zones": {},
                          "picked_corners": ["back_left"]}
    r1 = client.put(f"/api/schemes/{picked_id}", headers={"If-None-Match": "*"},
                    json={**_api_partitioned_cut_document(picked_id, BASE, back_left_material=OWN),
                          "zone_design": {"settings": picked_design, "version": None}})
    assert r1.status_code in (200, 201), r1.text
    r2 = client.put(f"/api/schemes/{picked_id}", headers={"If-Match": str(r1.json()["version"])},
                    json={**_api_partitioned_cut_document(picked_id, BASE_B, back_left_material=OWN),
                          "zone_design": {"settings": picked_design, "version": r1.json()["zone_design"]["version"]}})
    assert r2.status_code == 200, r2.text
    stored_picked = json.loads((tmp_path / "schemes" / f"{picked_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, cast(Doc, _plan(stored_picked)["corner_materials"])["back_left"])["material"] == OWN
    assert _search_snapshot_back_left(tmp_path, picked_id) == OWN

    legacy_id = "legacy-design"
    legacy_design: Doc = {"schema_version": "aosr.zone_design.v1", "scheme_id": legacy_id, "zones": {}}
    l1 = client.put(f"/api/schemes/{legacy_id}", headers={"If-None-Match": "*"},
                    json={**_api_partitioned_cut_document(legacy_id, BASE, back_left_material=BASE),
                          "zone_design": {"settings": legacy_design, "version": None}})
    assert l1.status_code in (200, 201), l1.text
    assert json.loads((tmp_path / "designs" / f"{legacy_id}.json").read_text(encoding="utf-8"))["picked_corners"] == ["back_left"]
    l2 = client.put(f"/api/schemes/{legacy_id}", headers={"If-Match": str(l1.json()["version"])},
                    json={**_api_partitioned_cut_document(legacy_id, BASE_B, back_left_material=BASE),
                          "zone_design": {"settings": legacy_design, "version": l1.json()["zone_design"]["version"]}})
    assert l2.status_code == 200, l2.text
    stored_legacy = json.loads((tmp_path / "schemes" / f"{legacy_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, cast(Doc, _plan(stored_legacy)["corner_materials"])["back_left"])["material"] == BASE
    assert _search_snapshot_back_left(tmp_path, legacy_id) == BASE


def test_put_without_design_writes_explicit_picked_corners_so_auto_filled_follows_side_wall(tmp_path: Path) -> None:
    """H7 第四輪考卷 2（無設計設定檔的方案）：走真的 PUT 不帶設計設定，自動補後左角時同次存檔建只含 picked_corners=[] 的設計檔；
    改側牆底材再存（仍不帶設計設定）→ 後左斜牆跟著變新材料，搜尋開始建的快照也是新材料。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.zone_design import read_design

    scheme_id = "no-design-auto-fill"
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")

    first = client.put(f"/api/schemes/{scheme_id}", headers={"If-None-Match": "*"},
                       json=_api_partitioned_cut_document(scheme_id, BASE))
    assert first.status_code in (200, 201), first.text
    stored_a = json.loads((tmp_path / "schemes" / f"{scheme_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, cast(Doc, _plan(stored_a)["corner_materials"])["back_left"])["material"] == BASE

    design_path = tmp_path / "designs" / f"{scheme_id}.json"
    assert design_path.is_file()
    raw_design = json.loads(design_path.read_text(encoding="utf-8"))
    assert raw_design["picked_corners"] == []
    loaded_design = read_design(tmp_path, scheme_id)
    assert loaded_design is not None and loaded_design.picked_corners == ()

    stale_b = _api_partitioned_cut_document(scheme_id, BASE_B, back_left_material=BASE)
    second = client.put(f"/api/schemes/{scheme_id}", headers={"If-Match": str(first.json()["version"])}, json=stale_b)
    assert second.status_code == 200, second.text
    stored_b = json.loads((tmp_path / "schemes" / f"{scheme_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, cast(Doc, _plan(stored_b)["corner_materials"])["back_left"])["material"] == BASE_B

    (tmp_path / "schemes" / f"{scheme_id}.json").write_text(json.dumps(stale_b), encoding="utf-8")
    assert _search_snapshot_back_left(tmp_path, scheme_id) == BASE_B


def test_put_auto_fill_on_legacy_scheme_keeps_only_preexisting_corners_as_picked(tmp_path: Path) -> None:
    """H7 第四輪考卷 2（舊方案已有一角、又切一角自動補）：picked_corners 只記本來就存在的角，不含這次自動補的角。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.zone_design import read_design

    scheme_id = "legacy-preexisting-and-auto"
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")

    doc_a = _api_partitioned_cut_document(scheme_id, BASE)
    _plan(doc_a)["corner_materials"] = {"front_left": {"material": OWN}}
    first = client.put(f"/api/schemes/{scheme_id}", headers={"If-None-Match": "*"}, json=doc_a)
    assert first.status_code in (200, 201), first.text
    loaded = read_design(tmp_path, scheme_id)
    assert loaded is not None and loaded.picked_corners == ("front_left",)

    doc_b = _api_partitioned_cut_document(scheme_id, BASE_B, back_left_material=BASE)
    cast(Doc, _plan(doc_b)["corner_materials"])["front_left"] = {"material": OWN}
    second = client.put(f"/api/schemes/{scheme_id}", headers={"If-Match": str(first.json()["version"])}, json=doc_b)
    assert second.status_code == 200, second.text
    stored_b = json.loads((tmp_path / "schemes" / f"{scheme_id}.json").read_text(encoding="utf-8"))
    corners_b = cast(Doc, _plan(stored_b)["corner_materials"])
    assert cast(Doc, corners_b["front_left"])["material"] == OWN
    assert cast(Doc, corners_b["back_left"])["material"] == BASE_B


def test_put_legacy_scheme_with_back_left_writes_picked_corners_without_autofill(tmp_path: Path) -> None:
    """H7 第五輪紅考卷 4：舊方案已有後左材料、沒有 picked_corners，直接走 PUT 存回（無自動補角）→ 設計設定寫成 ["back_left"]。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.zone_design import read_design

    scheme_id = "legacy-back-left-put"
    legacy_doc = _api_partitioned_cut_document(scheme_id, BASE, back_left_material=OWN)
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{scheme_id}.json").write_text(json.dumps(legacy_doc), encoding="utf-8")
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")

    reply = client.put(f"/api/schemes/{scheme_id}", json=legacy_doc)
    assert reply.status_code == 200, reply.text
    design_path = tmp_path / "designs" / f"{scheme_id}.json"
    assert design_path.is_file()
    assert json.loads(design_path.read_text(encoding="utf-8"))["picked_corners"] == ["back_left"]
    loaded = read_design(tmp_path, scheme_id)
    assert loaded is not None and loaded.picked_corners == ("back_left",)


def _mounted_wall(wall_material: Doc) -> Doc:
    return {
        "kind": "mounted_on_wall",
        "layers": [{"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0,
                    "model": "komatsu", "material_class": "fibrous"}],
        "wall": wall_material,
    }


def _door_material() -> Doc:
    from aosr.materials.library import FixedEntry, builtin_entries

    door_entry = next(e for e in builtin_entries() if e.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    return door_entry.surface_material().model_dump(mode="json")


def _partitioned_side_with_door(scheme_id: str, fill_material: Doc) -> Doc:
    document = _api_partitioned_cut_document(scheme_id, fill_material)
    y0 = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])["y0"]
    y0[0]["material"] = _door_material()
    return document


def test_mounted_on_measured_wall_with_door_unwraps_for_preview_and_save(tmp_path: Path) -> None:
    """阻擋 1：側牆有實心木門、其餘矩形分區全貼在實測原牆（含 mounted_wall_scattering）或一般固定底材時，
    fill_corner_materials、/api/plan 預覽與 PUT 存檔都拆出原牆與散射（不再回 422），與 01「同側牆」一致。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.zone_design import DesignSettings, ZoneDesign

    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    wall_scat: Doc = {"value": 0.25, "source": "考卷實測原牆散射"}

    # (a) 全貼在實測原牆上，並帶 mounted_wall_scattering
    measured_id = "mounted-measured-door"
    measured_doc = _partitioned_side_with_door(measured_id, _mounted_wall(_measured_table()))
    design = DesignSettings(
        scheme_id=measured_id,
        zones={"y0": {
            zone_id: ZoneDesign.model_validate({"mode": "search", "mounted_wall_scattering": wall_scat})
            for zone_id in ("auto1", "auto2", "auto3")
        }},
    )
    filled = fill_corner_materials(measured_doc, settings=design)
    expected_corner: Doc = {"material": _measured_table(), "scattering": wall_scat}
    assert cast(Doc, _plan(filled)["corner_materials"])["back_left"] == expected_corner

    payload = {**measured_doc, "zone_design": {"settings": design.model_dump(mode="json"), "version": None}}
    preview = client.post("/api/plan", json=payload)
    assert preview.status_code == 200, preview.text
    assert preview.json()["corner_materials"]["back_left"] == expected_corner

    saved = client.put(f"/api/schemes/{measured_id}", json=payload, headers={"If-None-Match": "*"})
    assert saved.status_code in (200, 201), saved.text
    stored = json.loads((tmp_path / "schemes" / f"{measured_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, _plan(stored.get("scheme", stored))["corner_materials"])["back_left"] == expected_corner

    # (b) 實心木門 + MountedOnWall(wall=BASE) 預覽與存檔同樣拆出 BASE
    base_id = "mounted-base-door"
    base_doc = _partitioned_side_with_door(base_id, _mounted_wall(BASE))
    assert client.post("/api/plan", json=base_doc).status_code == 200
    saved_base = client.put(f"/api/schemes/{base_id}", json=base_doc, headers={"If-None-Match": "*"})
    assert saved_base.status_code in (200, 201), saved_base.text
    stored_base = json.loads((tmp_path / "schemes" / f"{base_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, cast(Doc, _plan(stored_base.get("scheme", stored_base))["corner_materials"])["back_left"])["material"] == BASE


def test_backing_entry_and_backing_wall_fallback_for_preview_and_save(tmp_path: Path) -> None:
    """阻擋 1：側牆有門、其餘矩形分區全都用 backing_entry＋backing_wall 換底材（帶 backing_scattering）時，
    fill_corner_materials、/api/plan 預覽與 PUT 存檔都拆出換之前的原牆與散射，不再回 422。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.zone_design import DesignSettings, ZoneDesign
    from aosr.materials.library import FixedEntry, builtin_entries

    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    brick = next(e for e in builtin_entries() if isinstance(e, FixedEntry) and e.id == "brick_painted")
    backing_scat: Doc = {"value": 0.35, "source": "考卷換底前散射"}

    scheme_id = "backing-wall-door"
    doc = _partitioned_side_with_door(scheme_id, _mounted_wall(brick.surface_material().model_dump(mode="json")))
    design = DesignSettings(
        scheme_id=scheme_id,
        zones={"y0": {
            zone_id: ZoneDesign.model_validate({
                "mode": "search",
                "backing_entry": brick.id,
                "backing_wall": _measured_table(),
                "backing_scattering": backing_scat,
            })
            for zone_id in ("auto1", "auto2", "auto3")
        }},
    )
    expected: Doc = {"material": _measured_table(), "scattering": backing_scat}
    filled = fill_corner_materials(doc, settings=design)
    assert cast(Doc, _plan(filled)["corner_materials"])["back_left"] == expected

    payload = {**doc, "zone_design": {"settings": design.model_dump(mode="json"), "version": None}}
    preview = client.post("/api/plan", json=payload)
    assert preview.status_code == 200, preview.text
    assert preview.json()["corner_materials"]["back_left"] == expected

    saved = client.put(f"/api/schemes/{scheme_id}", json=payload, headers={"If-None-Match": "*"})
    assert saved.status_code in (200, 201), saved.text
    stored = json.loads((tmp_path / "schemes" / f"{scheme_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, _plan(stored.get("scheme", stored))["corner_materials"])["back_left"] == expected


def test_fallback_rejects_inconsistent_or_non_surface_itself_unwrapped_wall() -> None:
    """回退拆層的兩道護欄：多個補滿區背後原牆或散射不一致時不填；貼在吊頂／門窗（非 surface_itself）上不誤當牆底材。"""
    from aosr.materials.library import FixedEntry, builtin_entries

    # (a) 兩塊 autoN 拆出來的原牆不同 → 不補 corner_materials
    inconsistent = _document()
    cast(dict[str, list[Doc]], cast(Doc, inconsistent["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [1.0, 2.0], "v_m": [0.0, 2.1], "material": _door_material()},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 1.0], "v_m": [0.0, 3.2], "material": _mounted_wall(BASE)},
        {"area": "rectangle", "id": "auto2", "u_m": [2.0, 6.0], "v_m": [0.0, 3.2], "material": _mounted_wall(BASE_B)},
    ]
    assert "corner_materials" not in _plan(fill_corner_materials(inconsistent))

    # (b) MountedOnWall 的背後是吊頂（ceiling_build 或只限天花的表面）或門窗 → 不當牆面底材
    for bad_id in ("perforated_gypsum_8_18r_backed_gw30_ceiling", "plasterboard_ceiling", "door_wood_solid"):
        bad_entry = next(e for e in builtin_entries() if isinstance(e, FixedEntry) and e.id == bad_id)
        bad_mat = bad_entry.surface_material().model_dump(mode="json")
        non_wall = _document()
        cast(dict[str, list[Doc]], cast(Doc, non_wall["scene"])["surface_zones_by_wall"])["y0"] = [
            {"area": "rectangle", "id": "door", "u_m": [1.0, 2.0], "v_m": [0.0, 2.1], "material": _door_material()},
            {"area": "rectangle", "id": "auto1", "u_m": [0.0, 6.0], "v_m": [0.0, 3.2], "material": _mounted_wall(bad_mat)},
        ]
        assert "corner_materials" not in _plan(fill_corner_materials(non_wall)), bad_id


def _search_zone_priority_doc(scheme_id: str, *, use_backing: bool) -> tuple[Doc, Doc, Doc, Doc]:
    """回傳 (document, zone_design, expected_corner, expected_wall_mat)：門＋z1（mode=search，一般硬牆）＋兩個油漆磚牆 autoN。"""
    from aosr.gui.zone_design import DesignSettings, ZoneDesign
    from aosr.materials.library import FixedEntry, builtin_entries

    hard_entry = next(e for e in builtin_entries() if isinstance(e, FixedEntry) and e.id == "hard_surface_average")
    brick_entry = next(e for e in builtin_entries() if isinstance(e, FixedEntry) and e.id == "brick_painted")
    hard_wall = hard_entry.surface_material().model_dump(mode="json")
    brick_wall = brick_entry.surface_material().model_dump(mode="json")
    wall_scat: Doc = {"value": 0.22, "source": "考卷優先序原牆散射"}

    doc = _partitioned_side_with_door(scheme_id, _mounted_wall(brick_wall))
    room = cast(dict[str, float], cast(Doc, doc["scene"])["room_m"])
    length, height = room["Lx"], room["Lz"]
    z1_mat = _mounted_wall(brick_wall) if use_backing else _mounted_wall(hard_wall)
    cast(dict[str, list[Doc]], cast(Doc, doc["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1], "material": _door_material()},
        {"area": "rectangle", "id": "z1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": z1_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [3.0, length], "v_m": [0.0, height], "material": _mounted_wall(brick_wall)},
        {"area": "rectangle", "id": "auto2", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": _mounted_wall(brick_wall)},
    ]
    z1_design = ({
        "mode": "search", "backing_entry": brick_entry.id, "backing_wall": hard_wall, "backing_scattering": wall_scat,
    } if use_backing else {"mode": "search", "mounted_wall_scattering": wall_scat})
    design = DesignSettings(
        scheme_id=scheme_id,
        zones={"y0": {
            "z1": ZoneDesign.model_validate(z1_design),
            "auto1": ZoneDesign(mode="fixed"),
            "auto2": ZoneDesign(mode="fixed"),
        }},
    )
    return doc, design.model_dump(mode="json"), {"material": hard_wall, "scattering": wall_scat}, hard_wall


@pytest.mark.parametrize("use_backing", [False, True], ids=["mounted-on-wall", "backing-wall"])
def test_search_zone_non_auto_beats_auto_fills_on_preview_save_and_room_search(
    tmp_path: Path, use_backing: bool,
) -> None:
    """殘留阻擋：有門、z1（mode=search）為一般硬牆、兩個 autoN 為油漆磚牆時，
    預覽、存檔與搜房型快照的斜牆及側牆補滿全用一般硬牆。"""
    import threading
    from starlette.testclient import TestClient

    from aosr.config.paths import config_path
    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.search_jobs import SearchJobs
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    scheme_id = f"priority-{'backing' if use_backing else 'mounted'}"
    doc, design_doc, expected_corner, expected_wall = _search_zone_priority_doc(scheme_id, use_backing=use_backing)
    payload = {**doc, "zone_design": {"settings": design_doc, "version": None}}

    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    preview = client.post("/api/plan", json=payload)
    assert preview.status_code == 200, preview.text
    assert preview.json()["corner_materials"]["back_left"] == expected_corner

    saved = client.put(f"/api/schemes/{scheme_id}", json=payload, headers={"If-None-Match": "*"})
    assert saved.status_code in (200, 201), saved.text
    stored = json.loads((tmp_path / "schemes" / f"{scheme_id}.json").read_text(encoding="utf-8"))
    assert cast(Doc, _plan(stored.get("scheme", stored))["corner_materials"])["back_left"] == expected_corner

    jobs = SearchJobs(tmp_path, launcher=FakeLauncher(), engine_commit="c" * 40,
                      capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    view = jobs.room_search(scheme_id, {"room_range": {"Lx": {"low": 6.5, "high": 7.5}}})
    snapshot = json.loads((jobs.root / str(view["job_id"]) / "scheme.json").read_text(encoding="utf-8"))
    assert snapshot["scene"]["plan"]["corner_materials"]["back_left"] == expected_corner
    y0_fills = [z for z in snapshot["scene"]["surface_zones_by_wall"]["y0"] if str(z.get("id", "")).startswith("auto")]
    assert y0_fills and all(z["material"] == expected_wall for z in y0_fills)


@pytest.mark.parametrize("conflict_kind", ["search", "plain_fills", "mounted_fills"])
def test_conflicting_zones_within_same_tier_refuse_preview_and_save(
    tmp_path: Path, conflict_kind: str,
) -> None:
    """同一優先層內兩區底材衝突（兩個 search 區不同、兩個一般 auto 不同、或兩個貼層 auto 不同）時，
    fill_corner_materials 不填，/api/plan 與 PUT 都回 422。"""
    from starlette.testclient import TestClient

    from aosr.gui.app import GuiSettings, create_app
    from aosr.gui.zone_design import DesignSettings, ZoneDesign

    scheme_id = f"conflict-{conflict_kind}"
    doc = _partitioned_side_with_door(scheme_id, BASE)
    room = cast(dict[str, float], cast(Doc, doc["scene"])["room_m"])
    length, height = room["Lx"], room["Lz"]
    zones_dict: dict[str, ZoneDesign] = {}
    y0_zones: list[Doc]
    if conflict_kind == "search":
        y0_zones = [
            {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1], "material": _door_material()},
            {"area": "rectangle", "id": "z1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": BASE},
            {"area": "rectangle", "id": "z2", "u_m": [3.0, length], "v_m": [0.0, height], "material": BASE_B},
            {"area": "rectangle", "id": "auto1", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": BASE},
        ]
        zones_dict = {"z1": ZoneDesign(mode="search"), "z2": ZoneDesign(mode="search")}
    else:
        mat_a = _mounted_wall(BASE) if conflict_kind == "mounted_fills" else BASE
        mat_b = _mounted_wall(BASE_B) if conflict_kind == "mounted_fills" else BASE_B
        y0_zones = [
            {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1], "material": _door_material()},
            {"area": "rectangle", "id": "auto1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": mat_a},
            {"area": "rectangle", "id": "auto2", "u_m": [3.0, length], "v_m": [0.0, height], "material": mat_b},
            {"area": "rectangle", "id": "auto3", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": mat_a},
        ]
    cast(dict[str, list[Doc]], cast(Doc, doc["scene"])["surface_zones_by_wall"])["y0"] = y0_zones
    design = DesignSettings(scheme_id=scheme_id, zones={"y0": zones_dict} if zones_dict else {})
    assert "corner_materials" not in _plan(fill_corner_materials(doc, settings=design))

    payload = {**doc, "zone_design": {"settings": design.model_dump(mode="json"), "version": None}}
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    assert client.post("/api/plan", json=payload).status_code == 422
    assert client.put(f"/api/schemes/{scheme_id}", json=payload, headers={"If-None-Match": "*"}).status_code == 422


def _zero_cut_conflict_setup(tmp_path: Path, scheme_id: str, *, picked: bool) -> tuple[Doc, Doc]:
    from aosr.gui.zone_design import DesignSettings, ZoneDesign

    doc = _partitioned_side_with_door(scheme_id, BASE)
    _plan(doc)["back_left"] = _plan(doc)["back_right"] = {"along_end_m": 0.0, "along_side_m": 0.0}
    if picked:
        _plan(doc)["corner_materials"] = {"back_left": {"material": OWN}}
    room = cast(dict[str, float], cast(Doc, doc["scene"])["room_m"])
    length, height = room["Lx"], room["Lz"]
    cast(dict[str, list[Doc]], cast(Doc, doc["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1], "material": _door_material()},
        {"area": "rectangle", "id": "z1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": BASE},
        {"area": "rectangle", "id": "z2", "u_m": [3.0, length], "v_m": [0.0, height], "material": BASE_B},
        {"area": "rectangle", "id": "auto1", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": BASE},
    ]
    design = DesignSettings(
        scheme_id=scheme_id,
        zones={"y0": {"z1": ZoneDesign(mode="search"), "z2": ZoneDesign(mode="search")}},
        picked_corners=("back_left",) if picked else (),
    )
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "designs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{scheme_id}.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "designs" / f"{scheme_id}.json").write_text(design.model_dump_json(), encoding="utf-8")
    return doc, design.model_dump(mode="json")


def test_zero_plan_search_with_corner_range_refuses_when_side_wall_conflicts_unless_picked(tmp_path: Path) -> None:
    """阻擋 2：側牆兩個 search 區底材衝突、目前切角全零但 room_range.plan 兩腿 0–1 m 會切斜角：
    沒挑該角時 room_search_request／SearchJobs.room_search 應拒絕；挑定該角時可正常建工作。"""
    import datetime
    import threading

    from aosr.config.paths import config_path
    from aosr.gui.room_search import RoomSearchRefused, room_search_request
    from aosr.gui.search_jobs import SearchJobs, SettingsRefused
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.library import builtin_entries
    from aosr.reporting.scheme import Scheme
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    body: Doc = {"room_range": {"plan": {
        "back_corner_end_m": {"low": 0.0, "high": 1.0},
        "back_corner_side_m": {"low": 0.0, "high": 1.0},
    }}}
    unpicked_id = "zero-conflict-unpicked"
    doc_u, design_u = _zero_cut_conflict_setup(tmp_path, unpicked_id, picked=False)
    scheme_u = Scheme.model_validate(doc_u)
    settings_u = DesignSettings.model_validate(design_u)
    with pytest.raises(RoomSearchRefused, match="後左角斜牆"):
        room_search_request(scheme_u, body, today=datetime.date(2026, 12, 8),
                            library=builtin_entries(), settings=settings_u)
    jobs = SearchJobs(tmp_path, launcher=FakeLauncher(), engine_commit="c" * 40,
                      capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    with pytest.raises(SettingsRefused, match="後左角斜牆"):
        jobs.room_search(unpicked_id, body)

    # 若僅搜 Lx（沒有可能切角），維持可通過
    assert jobs.room_search(unpicked_id, {"room_range": {"Lx": {"low": 6.5, "high": 7.5}}})["job_id"]

    picked_id = "zero-conflict-picked"
    picked_root = tmp_path / "picked"
    _zero_cut_conflict_setup(picked_root, picked_id, picked=True)
    picked_jobs = SearchJobs(picked_root, launcher=FakeLauncher(), engine_commit="c" * 40,
                             capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    assert picked_jobs.room_search(picked_id, body)["job_id"]


def test_zero_plan_search_ignores_tiny_corner_range_below_min_wall_and_blocks_obtuse_tilt(tmp_path: Path) -> None:
    """阻擋：側牆有衝突且未挑角時，切角範圍永遠短於 min_wall_m (0.5 m) 不誤擋；加傾角或大於 0.5 m 時照擋。"""
    import datetime
    import threading

    from aosr.config.paths import config_path
    from aosr.gui.room_search import RoomSearchRefused, room_search_request
    from aosr.gui.search_jobs import SearchJobs, SettingsRefused
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.library import builtin_entries
    from aosr.reporting.scheme import Scheme
    from tests.engine.test_gui_gradient_jobs import FakeLauncher

    doc, design_doc = _zero_cut_conflict_setup(tmp_path / "lx", "tiny-lx", picked=False)
    scheme = Scheme.model_validate(doc)
    settings = DesignSettings.model_validate(design_doc)
    today = datetime.date(2026, 12, 8)
    tiny_lx: Doc = {"room_range": {"Lx": {"low": 6.5, "high": 7.5}, "plan": {
        "back_corner_end_m": {"low": 0.0, "high": 0.1}, "back_corner_side_m": {"low": 0.0, "high": 0.1}}}}
    tiny_inset: Doc = {"room_range": {"plan": {
        "side_back_inset_m": {"low": 0.0, "high": 1.0},
        "back_corner_end_m": {"low": 0.0, "high": 0.1}, "back_corner_side_m": {"low": 0.0, "high": 0.1}}}}
    acute_front: Doc = {"room_range": {"Lx": {"low": 4.0, "high": 7.0}, "plan": {
        "side_back_inset_m": {"low": 0.0, "high": 2.1},
        "front_corner_end_m": {"low": 0.0, "high": 0.3}, "front_corner_side_m": {"low": 0.0, "high": 0.3}}}}

    for label, body in (("tiny-lx", tiny_lx), ("tiny-inset", tiny_inset), ("acute-front", acute_front)):
        root = tmp_path / label
        _zero_cut_conflict_setup(root, label, picked=False)
        jobs = SearchJobs(root, launcher=FakeLauncher(), engine_commit="c" * 40,
                          capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
        view = jobs.room_search(label, body)
        assert (jobs.root / str(view["job_id"]) / "scheme.json").is_file()

    obtuse_back: Doc = {"room_range": {"Lx": {"low": 4.0, "high": 7.0}, "plan": {
        "side_back_inset_m": {"low": 0.0, "high": 2.1},
        "back_corner_end_m": {"low": 0.0, "high": 0.3}, "back_corner_side_m": {"low": 0.0, "high": 0.3}}}}
    obtuse_front: Doc = {"room_range": {"Lx": {"low": 4.0, "high": 7.0}, "plan": {
        "side_front_inset_m": {"low": 0.0, "high": 2.1},
        "front_corner_end_m": {"low": 0.0, "high": 0.3}, "front_corner_side_m": {"low": 0.0, "high": 0.3}}}}
    leg_04: Doc = {"room_range": {"plan": {
        "back_corner_end_m": {"low": 0.0, "high": 0.4}, "back_corner_side_m": {"low": 0.0, "high": 0.4}}}}

    for body, corner_zh in ((obtuse_back, "後左角斜牆"), (leg_04, "後左角斜牆"), (obtuse_front, "前左角斜牆")):
        with pytest.raises(RoomSearchRefused, match=corner_zh):
            room_search_request(scheme, body, today=today, library=builtin_entries(), settings=settings)
    blocked_jobs = SearchJobs(tmp_path / "lx", launcher=FakeLauncher(), engine_commit="c" * 40,
                              capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    with pytest.raises(SettingsRefused, match="後左角斜牆"):
        blocked_jobs.room_search("tiny-lx", obtuse_back)
