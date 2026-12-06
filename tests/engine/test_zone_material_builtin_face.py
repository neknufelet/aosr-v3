"""換料與網頁共用材料位置；舊方案重套、空位置清單與背後保留各走原本的判法。"""
from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
from typing import cast

import pytest

from aosr.gui.material_surfaces import placement
from aosr.gui.zone_modes import ZoneMaterialBatch, ZoneMaterialHandlers, ZoneBatchError
from aosr.materials.library import builtin_entries, fixed_surface
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._surface_zone_cases import NEW, zone_document

WOOL = "glass_wool_48k_50mm_gap50"
DEMO = "demo109_measured_pet35_synthetic_b7"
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


def test_an_old_floor_already_using_the_same_builtin_material_can_be_reapplied(tmp_path: Path) -> None:
    document = zone_document()
    _floor(document)["material"] = _wool()
    got = _batch(_handler(tmp_path), document)
    assert got["material"] == _wool()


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


@pytest.mark.parametrize("choice", ["fixed", "backing"])
@pytest.mark.parametrize("keep_backing", [False, True])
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
