"""01 搬門時，原牆面補滿區的代號、共邊和設計設定由伺服器回覆延續到存檔。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import zone_edit_routes
from tests.engine._opening_partition import assert_fresh_partition
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import DOOR, _material, _open_openings, _pick
from tests.engine.test_gui_initial_openings_design_browser import _design, _room_with_front, _stored, _stored_front
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _save, _write
from tests.engine.test_gui_opening_wall_browser import _drag

# Florian 2026-12-13：「A 每次重新切（代號會重編）」「A 重新切（跟一開始放在那裡一樣）」。
# 取代 #1710 對全同做法牆保留補滿區代號的決定。

Doc = dict[str, object]
WALL = {"kind": "constant_impedance", "impedance_pa_s_m": 7654.0}
SETTINGS = {"auto7": {"mode": "search", "allowed": ["glass_wool_48k"]}, "auto2": {"mode": "keep_original"}}


def _partitioned_wall(seam: float = 2.0) -> Doc:
    document = _room_with_front({"material": WALL})
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    walls["x0"] = [
        {"area": "rectangle", "id": key, "u_m": [left, right], "v_m": [0.0, 3.2], "material": material}
        for key, left, right, material in (
            ("auto7", 0.0, seam, WALL), ("auto2", seam, 4.0, WALL), ("z1", 4.0, 5.0, _material(DOOR)), ("auto13", 5.0, 6.0, WALL),
        )
    ]
    return document


def _moved(document: Doc, left: float, settings: Doc) -> tuple[Doc, Doc]:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={"scheme": document, "wall": "x0", "keep_fill_ids": True,
                               "boxes": [{"id": "z1", "u_m": [left, left + 1.0], "v_m": [0.0, 3.2]}],
                               "zone_settings": settings})
    assert response.status_code == 200, response.text
    return cast(Doc, response.json()), cast(Doc, json.loads(response.request.content))


def _spans(zones: list[Doc]) -> dict[str, object]:
    assert all(zone["v_m"] == [0.0, 3.2] for zone in zones)
    return {str(zone["id"]): zone["u_m"] for zone in zones}


@pytest.mark.parametrize("settings", [
    {}, {"x0": dict.fromkeys(("auto7", "auto2", "auto13"), {"mode": "fixed"})}, {"x0": SETTINGS},
], ids=["no-design", "same-fixed-design", "different-designs"])
def test_opening_move_rebuilds_uniform_fill_and_keeps_mixed_seam_ids(settings: Doc) -> None:
    cut, request = _moved(_partitioned_wall(), 3.5, settings)
    if settings != {"x0": SETTINGS}:
        assert_fresh_partition(cut, request, width=6.0, height=3.2)
        assert cast(dict[str, str], cut["inherited"])["z1"] == "z1"
        assert _spans(cast(list[Doc], cut["zones"]))["z1"] == [3.5, 4.5]
        return
    assert _spans(cast(list[Doc], cut["zones"])) == {"auto7": [0.0, 2.0], "auto2": [2.0, 3.5], "z1": [3.5, 4.5], "auto13": [4.5, 6.0]}
    assert set(cast(list[str], cut["filled_ids"])) == {"auto7", "auto2", "auto13"}
    assert cut["inherited"] == {"auto7": "auto7", "auto2": "auto2", "z1": "z1", "auto13": "auto13"}


def test_opening_move_gives_only_the_extra_fragment_a_new_id() -> None:
    cut, _ = _moved(_partitioned_wall(seam=3.0), 0.5, {"x0": SETTINGS})
    spans = _spans(cast(list[Doc], cut["zones"]))
    assert spans["z1"] == [0.5, 1.5]
    assert spans["auto7"] == [1.5, 3.0]
    assert spans["auto2"] == [3.0, 5.0]
    assert spans["auto13"] == [5.0, 6.0]
    extra, = set(cast(list[str], cut["filled_ids"])) - {"auto7", "auto2", "auto13"}
    assert spans[extra] == [0.0, 0.5]
    assert cut["inherited"] == {"auto7": "auto7", "auto2": "auto2", "z1": "z1", "auto13": "auto13", extra: "auto7"}


@pytest.mark.parametrize("first", ["auto7", "auto2"])
def test_opening_move_preserves_the_only_explicitly_fixed_zone(first: str) -> None:
    document = _partitioned_wall()
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    walls["x0"].sort(key=lambda zone: zone["id"] != first)
    cut, _ = _moved(document, 3.5, {"x0": {"auto7": {"mode": "fixed"}}})
    assert cut["inherited"] == {"auto7": "auto7", "auto2": "auto2", "z1": "z1", "auto13": "auto13"}
    assert _spans(cast(list[Doc], cut["zones"])) == {
        "auto7": [0.0, 2.0], "auto2": [2.0, 3.5], "z1": [3.5, 4.5], "auto13": [4.5, 6.0],
    }


@pytest.mark.parametrize("settings", [{}, SETTINGS], ids=["no-design", "different-designs"])
def test_dragging_a_door_saves_the_partition_and_mixed_design_settings(tmp_path: Path, browser: Browser, settings: Doc) -> None:
    _write(tmp_path, _partitioned_wall())
    if settings:
        _design(tmp_path, {"x0": settings})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        _pick(page, 0)
        with page.expect_response("**/api/zone-cut") as response:
            _drag(page, (4.5, 1.6), (4.0, 1.6))
        assert response.value.ok, response.value.text()
        expect(page.locator(".initial-opening").get_by_label("離左")).to_have_value("3.5")
        _save(page, design=bool(settings))
        stored = _spans(_stored_front(tmp_path))
        if settings:
            assert stored == {"auto7": [0.0, 2.0], "auto2": [2.0, 3.5], "z1": [3.5, 4.5], "auto13": [4.5, 6.0]}
            assert _stored(tmp_path, "designs")["zones"] == {"x0": settings}
        else:
            cut = cast(Doc, response.value.json())
            assert_fresh_partition(cut, cast(Doc, response.value.request.post_data_json), width=6.0, height=3.2)
            assert stored == _spans(cast(list[Doc], cut["zones"]))
        _assert_quiet(watched)
