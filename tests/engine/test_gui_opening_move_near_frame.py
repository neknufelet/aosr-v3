"""#1836：搬門窗經過先前的分界時，全同做法重切。異做法分界與最小邊仍把關。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import EDGE_MERGE_TOL, MIN_SIDE_M, zone_edit_routes
from tests.engine._opening_partition import assert_fresh_partition
from tests.engine._input_page_steps import wait_settled
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import DOOR, WINDOW, _material, _open_openings, _pick
from tests.engine.test_gui_initial_openings_design_browser import _design, _room_with_front, _stored, _stored_front
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _save, _write
from tests.engine.test_gui_opening_drag_keeps_auto_ids import WALL, Doc

# Florian 2026-12-13：「A 每次重新切（代號會重編）」「A 重新切（跟一開始放在那裡一樣）」。
# 取代 #1710 對全同做法牆保留補滿區代號的決定。

SAME_DESIGN = {"mode": "search", "allowed": ["glass_wool_48k"]}
WALL_SETTINGS: Doc = {key: SAME_DESIGN for key in ("auto7", "auto2", "auto9")}


def _door_wall() -> Doc:
    document = _room_with_front({"material": WALL})
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    walls["x0"] = [
        {"area": "rectangle", "id": key, "u_m": u, "v_m": v, "material": material}
        for key, u, v, material in (
            ("auto7", [0.0, 0.3], [0.0, 3.2], WALL),
            ("z1", [0.3, 1.2], [0.0, 2.1], _material(DOOR)),
            ("auto2", [1.2, 6.0], [0.0, 3.2], WALL),
            ("auto9", [0.3, 1.2], [2.1, 3.2], WALL),
        )
    ]
    return document


def _window_wall() -> Doc:
    document = _room_with_front({"material": WALL})
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    walls["x0"] = [
        {"area": "rectangle", "id": key, "u_m": u, "v_m": v, "material": material}
        for key, u, v, material in (
            ("auto1", [0.0, 6.0], [0.0, 1.0], WALL),
            ("auto2", [0.0, 1.0], [1.0, 3.2], WALL),
            ("z1", [1.0, 2.0], [1.0, 2.0], _material(WINDOW)),
            ("auto3", [2.0, 6.0], [1.0, 3.2], WALL),
            ("auto4", [1.0, 2.0], [2.0, 3.2], WALL),
        )
    ]
    return document


@pytest.mark.parametrize("left", [0.2, 0.4, 1.3])
@pytest.mark.parametrize("with_settings", [False, True], ids=["no-design", "same-design"])
def test_moving_a_door_past_its_old_frame_rebuilds_the_uniform_fill(left: float, with_settings: bool) -> None:
    payload: Doc = {"scheme": _door_wall(), "wall": "x0", "keep_fill_ids": True,
                    "boxes": [{"id": "z1", "u_m": [left, left + 0.9], "v_m": [0.0, 2.1]}]}
    if with_settings:
        payload["zone_settings"] = {"x0": WALL_SETTINGS}
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json=payload)
    assert response.status_code == 200, response.text
    cut = cast(Doc, response.json())
    inherited = cast(dict[str, str], cut["inherited"])
    assert inherited["z1"] == "z1"
    assert_fresh_partition(cut, payload, width=6.0, height=3.2)
    opening, = [zone for zone in cast(list[Doc], cut["zones"]) if zone["id"] == "z1"]
    assert opening["u_m"] == [left, left + 0.9]


def test_moving_a_door_across_an_old_frame_with_different_design_still_refuses() -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={"scheme": _door_wall(), "wall": "x0", "keep_fill_ids": True,
                               "boxes": [{"id": "z1", "u_m": [0.4, 1.3], "v_m": [0.0, 2.1]}],
                               "zone_settings": {"x0": {"auto9": SAME_DESIGN}}})
    assert response.status_code == 400, response.text
    assert "auto9" in str(response.json()["error"])


def test_moving_a_window_vertically_past_its_old_frame_rebuilds_the_uniform_fill() -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={"scheme": _window_wall(), "wall": "x0", "keep_fill_ids": True,
                               "boxes": [{"id": "z1", "u_m": [1.0, 2.0], "v_m": [1.1, 2.1]}]})
    assert response.status_code == 200, response.text
    cut = cast(Doc, response.json())
    inherited = cast(dict[str, str], cut["inherited"])
    assert inherited["z1"] == "z1"
    assert_fresh_partition(cut, cast(Doc, json.loads(response.request.content)), width=6.0, height=3.2)
    opening, = [zone for zone in cast(list[Doc], cut["zones"]) if zone["id"] == "z1"]
    assert opening["v_m"] == [1.1, 2.1]


def test_arrow_keys_move_the_door_left_and_right_keeping_design(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _door_wall())
    _design(tmp_path, {"x0": WALL_SETTINGS})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        _pick(page, 0)
        wall = page.locator("#opening-wall")
        settings = WALL_SETTINGS
        for key, expected in (("ArrowLeft", "0.2"), ("ArrowRight", "0.3"), ("ArrowRight", "0.4")):
            wall.focus()
            with page.expect_response("**/api/zone-cut") as response:
                wall.press(key)
            assert response.value.ok, response.value.text()
            cut = cast(Doc, response.value.json())
            assert_fresh_partition(cut, cast(Doc, response.value.request.post_data_json), width=6.0, height=3.2)
            settings = dict.fromkeys(cast(list[str], cut["filled_ids"]), SAME_DESIGN)
            page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
            wait_settled(page)
            expect(page.locator(".initial-opening").get_by_label("離左")).to_have_value(expected)
        _save(page, design=True)
        front = {str(zone["id"]): zone for zone in _stored_front(tmp_path)}
        assert set(front) == {"z1", *settings}
        assert front["z1"]["u_m"] == [0.4, 1.3]
        assert _stored(tmp_path, "designs")["zones"] == {"x0": settings}
        _assert_quiet(watched)


def _split_below_window_wall() -> Doc:
    document = _room_with_front({"material": WALL})
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    walls["x0"] = [
        {"area": "rectangle", "id": key, "u_m": u, "v_m": v, "material": material}
        for key, u, v, material in (
            ("auto1", [0.0, 3.0], [0.0, 1.0], WALL),
            ("auto8", [3.0, 6.0], [0.0, 1.0], WALL),
            ("auto2", [0.0, 1.0], [1.0, 3.2], WALL),
            ("z1", [1.0, 2.0], [1.0, 2.0], _material(WINDOW)),
            ("auto3", [2.0, 6.0], [1.0, 3.2], WALL),
            ("auto4", [1.0, 2.0], [2.0, 3.2], WALL),
        )
    ]
    return document


@pytest.mark.parametrize(("bottom", "top"), [(0.9, 1.9), (1.1, 2.1)], ids=["down", "up"])
@pytest.mark.parametrize("with_settings", [False, True], ids=["no-design", "same-design"])
def test_moving_a_window_vertically_rebuilds_fill_below_it(
        bottom: float, top: float, with_settings: bool) -> None:
    settings = dict.fromkeys(("auto1", "auto8", "auto2", "auto3", "auto4"), SAME_DESIGN) if with_settings else {}
    payload: Doc = {"scheme": _split_below_window_wall(), "wall": "x0", "keep_fill_ids": True,
                    "boxes": [{"id": "z1", "u_m": [1.0, 2.0], "v_m": [bottom, top]}],
                    "zone_settings": {"x0": settings}}
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json=payload)
    assert response.status_code == 200, response.text
    cut = cast(Doc, response.json())
    assert cast(dict[str, str], cut["inherited"])["z1"] == "z1"
    assert_fresh_partition(cut, payload, width=6.0, height=3.2)
    zones = cast(list[Doc], cut["zones"])
    window, = [zone for zone in zones if zone["id"] == "z1"]
    assert (window["u_m"], window["v_m"]) == ([1.0, 2.0], [bottom, top])
    for zone in zones:
        for axis in ("u_m", "v_m"):
            start, end = cast(list[float], zone[axis])
            assert end - start >= MIN_SIDE_M - EDGE_MERGE_TOL


@pytest.mark.parametrize(("bottom", "top"), [(0.9, 1.9), (1.1, 2.1)], ids=["down", "up"])
def test_moving_a_window_across_an_independent_seam_with_different_design_still_refuses(
        bottom: float, top: float) -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={
            "scheme": _split_below_window_wall(), "wall": "x0", "keep_fill_ids": True,
            "boxes": [{"id": "z1", "u_m": [1.0, 2.0], "v_m": [bottom, top]}],
            "zone_settings": {"x0": {"auto8": SAME_DESIGN}}})
    assert response.status_code == 400, response.text
    assert "auto8" in str(response.json()["error"])


@pytest.mark.parametrize(("left", "expected_status"), [(0.19, 400), (0.2, 200)])
def test_moving_a_door_near_wall_end_still_refuses_below_min_side(left: float, expected_status: int) -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={
            "scheme": _door_wall(), "wall": "x0", "keep_fill_ids": True,
            "boxes": [{"id": "z1", "u_m": [left, left + 0.9], "v_m": [0.0, 2.1]}]})
    assert response.status_code == expected_status, response.text
    cut = cast(Doc, response.json())
    if expected_status == 400:
        assert "補滿後剩一條" in str(cut["error"])
        assert cut["thin"] == [{"u_m": [0.0, left], "v_m": [0.0, 3.2]}]
        return
    assert cast(dict[str, str], cut["inherited"])["z1"] == "z1"
    assert_fresh_partition(cut, cast(Doc, json.loads(response.request.content)), width=6.0, height=3.2)
    for zone in cast(list[Doc], cut["zones"]):
        for axis in ("u_m", "v_m"):
            start, end = cast(list[float], zone[axis])
            assert end - start >= MIN_SIDE_M - EDGE_MERGE_TOL
