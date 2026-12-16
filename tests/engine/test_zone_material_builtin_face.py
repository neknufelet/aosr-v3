"""換料與網頁共用材料位置；舊方案重套、空位置清單與背後保留各走原本的判法。"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import cast

import pytest
from starlette.testclient import TestClient

from aosr.gui.app import GuiSettings, create_app
from aosr.gui.material_surfaces import placement
from aosr.gui.zone_modes import ZoneMaterialBatch, ZoneMaterialHandlers, ZoneBatchError, already_on
from aosr.materials.construction_models import MountedOnWall
from aosr.materials.library import builtin_entries, fixed_surface
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._surface_zone_cases import NEW, zone_document

WOOL = "glass_wool_48k_50mm_gap50"
DEMO = "demo109_measured_pet35_synthetic_b7"
LEGACY = "vpr_alu2mm_foam85_sample"
Doc = dict[str, object]


def _handler(folder: Path) -> ZoneMaterialHandlers:
    return ZoneMaterialHandlers(folder, RLock(), capabilities=CAPABILITIES, directivity=DIRECTIVITY)


def _batch(handler: ZoneMaterialHandlers, document: Doc, *, wall: str = "floor", **choice: object) -> Doc:
    response = handler.batch(ZoneMaterialBatch.model_validate({"scheme": document, "changes": [
        {"wall": wall, "zone": "whole_wall", "choice": "fixed", "material_id": WOOL, **choice}]}))
    return cast(list[Doc], response["changes"])[0]


def _wool() -> Doc:
    entry = next(row for row in builtin_entries() if row.id == WOOL)
    assert "floor" not in placement(entry).surfaces and "x0" in placement(entry).surfaces
    material = fixed_surface(entry)
    assert material is not None
    return cast(Doc, material.model_dump(mode="json"))


def _floor(document: Doc) -> Doc:
    return cast(dict[str, list[Doc]], cast(Doc, document["scene"])[NEW])["floor"][0]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    entry = next(row for row in SAMPLE_USER_ENTRIES if row["id"] == LEGACY)
    (tmp_path / "materials.json").write_text(json.dumps({"schema_version": "aosr.material_library.v1",
                                                        "materials": [entry]}), encoding="utf-8")
    return TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")


def _post(client: TestClient, document: Doc, route: str, wall: str, material_id: str) -> tuple[int, Doc]:
    choice = {"wall": wall, "zone": "whole_wall", "choice": "fixed", "material_id": material_id}
    body = {"scheme": document, "changes": [choice]} if route.endswith("/batch") else {"scheme": document, **choice}
    response = client.post(route, json=body)
    data = cast(Doc, response.json())
    if response.status_code == 200 and route.endswith("/batch"):
        data = cast(list[Doc], data["changes"])[0]
    return response.status_code, data


def test_builtin_wool_is_refused_on_the_floor_but_allowed_on_a_wall(tmp_path: Path) -> None:
    handler = _handler(tmp_path)
    with pytest.raises(ZoneBatchError, match="地板"):
        _batch(handler, zone_document())
    allowed = _batch(handler, zone_document(), wall="x0")
    assert cast(Doc, allowed["material"])["kind"] == "mounted_on_wall"


@pytest.mark.parametrize("choice", ["fixed", "backing"])
def test_an_empty_placement_list_still_allows_the_floor(tmp_path: Path, choice: str) -> None:
    entry = next(row for row in SAMPLE_USER_ENTRIES if row["id"] == DEMO)
    (tmp_path / "materials.json").write_text(json.dumps({"schema_version": "aosr.material_library.v1",
                                                        "materials": [entry]}), encoding="utf-8")
    got = _batch(_handler(tmp_path), zone_document(), choice=choice, material_id=DEMO)
    assert cast(Doc, got["material"])["kind"] == "measured_impedance"


@pytest.mark.parametrize("route", ["/api/zone-material", "/api/zone-material/batch"])
@pytest.mark.parametrize("material_id", ["glass_wool_48k_50mm", WOOL, LEGACY])
def test_an_old_floor_already_using_the_same_builtin_material_can_be_reapplied(
        client: TestClient, route: str, material_id: str) -> None:
    document = zone_document()
    status, applied = _post(client, document, route, "x0", material_id)
    assert status == 200, applied
    material = cast(Doc, applied["material"])
    assert material["kind"] == "mounted_on_wall"
    _floor(document)["material"] = material
    status, got = _post(client, document, route, "floor", material_id)
    assert status == 200, got
    assert got["material"] == material


@pytest.mark.parametrize("route", ["/api/zone-material", "/api/zone-material/batch"])
@pytest.mark.parametrize("current_id", [None, LEGACY])
def test_a_different_floor_material_still_refuses_a_builtin_wall_preset(
        client: TestClient, route: str, current_id: str | None) -> None:
    document = zone_document()
    if current_id is not None:
        status, applied = _post(client, document, route, "x0", current_id)
        assert status == 200, applied
        _floor(document)["material"] = applied["material"]
    before = deepcopy(document)
    status, refused = _post(client, document, route, "floor", "glass_wool_48k_50mm")
    assert status == 400, refused
    assert "不能用在地板" in str(refused["error"])
    assert document == before


@pytest.mark.parametrize("material_id", ["glass_wool_48k_50mm", WOOL])
def test_recognizing_mounted_layers_ignores_flow_source_and_the_original_wall(
        tmp_path: Path, material_id: str) -> None:
    applied = _batch(_handler(tmp_path), zone_document(), wall="x0", material_id=material_id)
    material = cast(Doc, applied["material"])
    layers = cast(list[Doc], material["layers"])
    layers[0]["flow_resistivity_source"] = "measured"
    # 背後恰好也是同層構造，仍只比貼層，不能因寫入端的「跟原牆相同」捷徑而認不出。
    material["wall"] = _wool() if material_id == WOOL else {"kind": "assembly", "layers": deepcopy(layers), "backing": "rigid"}
    entry = next(row for row in builtin_entries() if row.id == material_id)
    assert already_on(MountedOnWall.model_validate(material), entry)


@pytest.mark.parametrize("route", ["/api/zone-material", "/api/zone-material/batch"])
def test_an_original_matching_a_builtin_except_the_flow_source_note_is_not_refused(
        client: TestClient, route: str) -> None:
    document = zone_document()
    material = _wool()
    cast(list[Doc], material["layers"])[0]["flow_resistivity_source"] = "measured"
    _floor(document)["material"] = material
    # 同一份原材料在適用的牆面，寫入端會保留原樣；地板重套也應得到相同結果。
    wall_document = deepcopy(document)
    cast(dict[str, list[Doc]], cast(Doc, wall_document["scene"])[NEW])["x0"][0]["material"] = material
    status, written = _post(client, wall_document, route, "x0", WOOL)
    assert status == 200, written
    assert written["same_as_original"] is True
    assert written["material"] == material
    status, got = _post(client, document, route, "floor", WOOL)
    assert status == 200, got
    assert got["same_as_original"] is True
    assert got["material"] == written["material"]
    status, refused = _post(client, zone_document(), route, "floor", WOOL)
    assert status == 400, refused
    assert "不能用在地板" in str(refused["error"])


def test_builtin_wool_cannot_be_newly_selected_as_a_floor_backing(tmp_path: Path) -> None:
    with pytest.raises(ZoneBatchError, match="地板"):
        _batch(_handler(tmp_path), zone_document(), choice="backing", keep_backing=False)


@pytest.mark.parametrize("keep_backing", [False, True])
def test_an_old_floor_backing_can_be_reselected_or_kept(tmp_path: Path, keep_backing: bool) -> None:
    document = zone_document()
    wall = _floor(document)["material"]
    _floor(document)["material"] = _wool()
    got = _batch(_handler(tmp_path), document, choice="backing", keep_backing=keep_backing, backing_wall=wall)
    assert got["material"] == _wool() and got["backing_entry"] == WOOL
    assert got["backing_wall"] == wall


@pytest.mark.parametrize("choice", ["fixed", "backing"])
def test_a_folded_scheme_still_checks_builtin_placement(tmp_path: Path, choice: str) -> None:
    document = cast(Doc, Scheme.model_validate(zone_document()).model_dump(mode="json"))
    assert NEW not in cast(Doc, document["scene"])
    with pytest.raises(ZoneBatchError, match="地板"):
        _batch(_handler(tmp_path), document, choice=choice)


# 指定材料不准帶 keep_backing（#1979，PR #1983 第一輪審查必改 1），那一組在請求格式就拒收，考在 test_opening_phase3_lock.py。
@pytest.mark.parametrize(("choice", "keep_backing"), [("fixed", False), ("backing", False), ("backing", True)])
@pytest.mark.parametrize("broken", ["bad_json", "unreadable"])
def test_a_broken_library_is_reported_even_when_keeping_a_backing(
        tmp_path: Path, choice: str, keep_backing: bool, broken: str) -> None:
    path = tmp_path / "materials.json"
    if broken == "bad_json":
        path.write_text("{broken", encoding="utf-8")
    else:
        path.mkdir()
    with pytest.raises(ZoneBatchError, match="使用者材料庫讀不進來"):
        _batch(_handler(tmp_path), zone_document(), choice=choice, keep_backing=keep_backing)
