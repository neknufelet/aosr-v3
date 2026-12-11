"""搬門留下不足最小邊的舊補滿區時，整次搬動退回。恰好完全蓋住舊區則可以搬。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import zone_edit_routes
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import DOOR, _material, _open_openings, _pick
from tests.engine.test_gui_initial_openings_design_browser import _design, _room_with_front, _stored, _stored_front
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _save, _write
from tests.engine.test_gui_opening_drag_keeps_auto_ids import WALL, Doc, _spans
from tests.engine.test_gui_opening_wall_browser import _drag

BEFORE = {"auto7": [0.0, 2.0], "auto2": [2.0, 3.0], "auto9": [3.0, 4.0], "z1": [4.0, 5.0], "auto13": [5.0, 6.0]}
AUTOS = ("auto7", "auto2", "auto9", "auto13")


@pytest.fixture(params=[False, True], ids=["no-design", "same-design"])
def settings(request: pytest.FixtureRequest) -> Doc:
    setting = {"mode": "search", "allowed": ["glass_wool_48k"]}
    return {key: setting for key in AUTOS} if request.param else {}


def _room_with_old_seams() -> Doc:
    document = _room_with_front({"material": WALL})
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    walls["x0"] = [
        {"area": "rectangle", "id": key, "u_m": span, "v_m": [0.0, 3.2], "material": _material(DOOR) if key == "z1" else WALL}
        for key, span in BEFORE.items()
    ]
    return document


@pytest.mark.parametrize("left", [2.1, 2.0], ids=["visible-strip", "covered"])
def test_cutting_a_door_next_to_an_old_auto_seam(settings: Doc, left: float) -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={"scheme": _room_with_old_seams(), "wall": "x0", "keep_fill_ids": True,
                               "boxes": [{"id": "z1", "u_m": [left, left + 1.0], "v_m": [0.0, 3.2]}],
                               "zone_settings": {"x0": settings}})
    cut = cast(Doc, response.json())
    if left == 2.1:
        assert response.status_code == 400, cut
        assert cut["thin"] == [{"u_m": [2.0, 2.1], "v_m": [0.0, 3.2]}]
        assert "auto2" in str(cut["error"])
        return
    assert response.status_code == 200, cut
    assert _spans(cast(list[Doc], cut["zones"])) == {"auto7": [0.0, 2.0], "z1": [2.0, 3.0], "auto9": [3.0, 5.0], "auto13": [5.0, 6.0]}
    assert cut["inherited"] == {"auto7": "auto7", "z1": "z1", "auto9": "auto9", "auto13": "auto13"}


def test_drag_that_would_merge_a_thin_strip_leaves_the_saved_wall_as_it_was(tmp_path: Path, browser: Browser, settings: Doc) -> None:
    _write(tmp_path, _room_with_old_seams())
    if settings:
        _design(tmp_path, {"x0": settings})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        _pick(page, 0)
        with page.expect_response("**/api/zone-cut") as response:
            _drag(page, (4.5, 1.6), (2.6, 1.6))
        assert response.value.status == 400, response.value.text()
        expect(page.locator("#initial-openings-note")).to_contain_text("最小邊")
        expect(page.locator(".initial-opening").get_by_label("離左")).to_have_value("4")
        _save(page, design=bool(settings))
        assert _spans(_stored_front(tmp_path)) == BEFORE
        if settings:
            assert _stored(tmp_path, "designs")["zones"] == {"x0": settings}
        assert watched.page_errors == []
