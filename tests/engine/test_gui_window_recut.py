"""右牆重播 repro2，起始舊分界取自重現錄影前的預覽快照。"""
import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Response
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import zone_edit_routes
from tests.engine._input_page_steps import autosave, wait_settled
from tests.engine._opening_partition import assert_fresh_partition
from tests.engine._zone_naming_room import write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import _open_openings
from tests.engine.test_gui_input_room_section_browser import _opened, _write
from tests.engine.test_gui_opening_drag_keeps_auto_ids import Doc, _moved, _partitioned_wall
from tests.engine.test_gui_opening_drag_thin_zone import _room_with_old_seams
from tests.engine.test_gui_opening_wall_browser import PLACE, _drag
from tests.engine.test_gui_search_door_narrow_merge import _right_wall

DATA = Path(__file__).with_name("data") / "window_recut"
WIDTH, HEIGHT = 5.5, 3.15
WALL = "xL"
DOOR_OPEN = ("door", 3.6)
RIGHT_STEPS = [("window", step / 10) for step in range(5, 15)]
LEFT_STEPS = [("window", step / 10) for step in range(13, 3, -1)]
TYPED = [("window", left) for left in (0.6, 2.0, 1.0, 0.4)]
INTERLEAVED = [("door", 2.4), ("window", 0.7), ("door", 2.9), ("window", 1.2), ("door", 3.9),
               ("window", 2.2), ("window", 1.7), DOOR_OPEN, ("window", 1.8)]


def _inputs(*, original_positions: bool = True) -> tuple[Doc, dict[str, Doc]]:
    scheme = cast(Doc, json.loads((DATA / "scheme.json").read_text(encoding="utf-8")))
    design = cast(dict[str, dict[str, dict[str, Doc]]], json.loads((DATA / "design.json").read_text(encoding="utf-8")))
    settings = design["zones"][WALL]
    if original_positions:
        _right_wall(scheme)[WALL] = cast(list[Doc], json.loads((DATA / "start-wall.json").read_text(encoding="utf-8")))
        shared, = {json.dumps(value, sort_keys=True) for value in settings.values()}
        settings = {str(zone["id"]): json.loads(shared) for zone in _right_wall(scheme)[WALL]
                    if str(zone["id"]).startswith("auto")}
    return scheme, settings


def _move(client: TestClient, scheme: Doc, settings: dict[str, Doc], identifier: str, left: float) -> tuple[Doc, Doc]:
    boxes = [{key: zone[key] for key in ("id", "u_m", "v_m")} for zone in _right_wall(scheme)[WALL]
             if zone["id"] in ("door", "window")]
    target, = [box for box in boxes if box["id"] == identifier]
    u0, u1 = cast(list[float], target["u_m"])
    target["u_m"] = [round(WIDTH - left - (u1 - u0), 3), round(WIDTH - left, 3)]
    reply = client.post("/api/zone-cut", json={"scheme": scheme, "wall": WALL, "keep_fill_ids": True,
                                              "zone_settings": {WALL: settings}, "boxes": boxes})
    assert reply.status_code == 200, (identifier, left, reply.text)
    cut = cast(Doc, reply.json())
    _right_wall(scheme)[WALL] = cast(list[Doc], cut["zones"])
    moved, = [zone for zone in _right_wall(scheme)[WALL] if zone["id"] == identifier]
    assert moved["u_m"] == pytest.approx(target["u_m"])
    return cut, cast(Doc, json.loads(reply.request.content))


@pytest.mark.parametrize("moves", [[DOOR_OPEN, *RIGHT_STEPS, *LEFT_STEPS], [DOOR_OPEN, *TYPED], INTERLEAVED],
                         ids=["there-and-back", "typed", "interleaved"])
def test_repeated_opening_moves_rebuild_the_right_wall(moves: list[tuple[str, float]]) -> None:
    scheme, settings = _inputs()
    wall_material = next(zone["material"] for zone in _right_wall(scheme)[WALL]
                         if str(zone["id"]).startswith("auto"))
    steps = []
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        for identifier, left in moves:
            cut, request = _move(client, scheme, settings, identifier, left)
            steps.append((cut, request))
            settings = {key: settings[source] for key, source in cast(dict[str, str], cut["inherited"]).items()
                        if source in settings}
    for cut, request in steps:
        assert_fresh_partition(cut, request, width=WIDTH, height=HEIGHT)
        ids = cast(list[str], cut["filled_ids"])
        assert all(zone["material"] == wall_material for zone in cast(list[Doc], cut["zones"]) if zone["id"] in ids)


def test_recut_saved_repro2_matches_fresh_placement() -> None:
    scheme, settings = _inputs(original_positions=False)
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        cut, request = _move(client, scheme, settings, "window", 1.8)
        zones = _right_wall(scheme)[WALL]
        boxes = [{key: zone[key] for key in ("id", "u_m", "v_m")} for zone in zones if zone["id"] in ("door", "window")]
        _right_wall(scheme)[WALL] = [{"area": "whole_wall", "material": zones[-1]["material"]}]
        fresh = client.post("/api/zone-cut", json={"scheme": scheme, "wall": WALL, "boxes": boxes})
    assert fresh.status_code == 200, fresh.text
    assert_fresh_partition(cut, request, width=WIDTH, height=HEIGHT)
    # 同一組門窗座標送進產品的全新放置入口，逐一比對補滿區的材料與幾何。
    fresh_zones = [zone for zone in fresh.json()["zones"] if zone["id"] in fresh.json()["filled_ids"]]
    rebuilt = [zone for zone in zones if zone["id"] in cast(list[str], cut["filled_ids"])]
    assert len(rebuilt) == len(fresh_zones)
    for after, initial in zip(rebuilt, fresh_zones, strict=True):
        assert {key: after[key] for key in ("u_m", "v_m", "material")} == {
            key: initial[key] for key in ("u_m", "v_m", "material")
        }


@pytest.mark.parametrize("corruption", ["missing-opening-source", "unknown-fill-source", "empty-fill-ids"])
def test_fresh_partition_rejects_an_invalid_reply(corruption: str) -> None:
    cut, request = _moved(_partitioned_wall(), 3.5, {})
    assert_fresh_partition(cut, request, width=6.0, height=3.2)
    inherited = cast(dict[str, str], cut["inherited"])
    if corruption == "missing-opening-source":
        del inherited["z1"]
    elif corruption == "unknown-fill-source":
        inherited[cast(list[str], cut["filled_ids"])[0]] = "auto999"
    else:
        cut["filled_ids"] = []
    with pytest.raises(AssertionError):
        assert_fresh_partition(cut, request, width=6.0, height=3.2)


def _check_browser_move(page: Page, response: Response, left: float, search: Doc) -> None:
    assert response.ok, (left, response.text())
    wait_settled(page)
    assert page.evaluate(PLACE)["left"] == pytest.approx(left)
    sent = cast(Doc, response.request.post_data_json)
    settings = cast(dict[str, dict[str, Doc]], sent["zone_settings"])[WALL]
    zones = _right_wall(cast(Doc, sent["scheme"]))[WALL]
    old_ids = {str(zone["id"]) for zone in zones if str(zone["id"]).startswith("auto")}
    assert {key: settings[key] for key in old_ids} == dict.fromkeys(old_ids, search)


def _drag_to(page: Page, identifier: str, left: float) -> Response:
    page.locator(f'#opening-wall g[data-opening="{identifier}"]').click()
    place = cast(dict[str, float], page.evaluate(PLACE))
    half = place["width"] / 2
    height = place["bottom"] + place["height"] / 2
    with page.expect_response("**/api/zone-cut") as move:
        _drag(page, (place["left"] + half, height), (left + half, height))
    return move.value


@pytest.mark.parametrize("action", ["keys", "typed", "interleaved"])
def test_repro2_opening_moves_in_the_browser(tmp_path: Path, browser: Browser, action: str) -> None:
    scheme, settings = _inputs()
    scheme_id = str(scheme["scheme_id"])
    _write(tmp_path, scheme)
    write_zone_naming_library(tmp_path)
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{scheme_id}.json").write_text(
        json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": scheme_id, "zones": {WALL: settings}}),
        encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, scheme_id)
        _open_openings(page)
        page.locator("#opening-wall-xL").click()
        search = next(iter(settings.values()))
        if action == "interleaved":
            for identifier, left in INTERLEAVED:
                _check_browser_move(page, _drag_to(page, identifier, left), left, search)
        else:
            _check_browser_move(page, _drag_to(page, *DOOR_OPEN), DOOR_OPEN[1], search)
            page.locator('#opening-wall g[data-opening="window"]').click()
            _move_window(page, action, search)
        autosave(page)
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{scheme_id}.json").read_text(encoding="utf-8")))
        saved_design = cast(dict[str, dict[str, dict[str, Doc]]], json.loads(
            (tmp_path / "designs" / f"{scheme_id}.json").read_text(encoding="utf-8")))
        ids = {str(zone["id"]) for zone in _right_wall(stored)[WALL] if str(zone["id"]).startswith("auto")}
        assert saved_design["zones"][WALL] == dict.fromkeys(ids, search)


def _move_window(page: Page, action: str, search: Doc) -> None:
    wall = page.locator("#opening-wall")
    left_field = page.locator(".initial-opening").get_by_label("離左")
    for _, left in RIGHT_STEPS if action == "keys" else TYPED:
        with page.expect_response("**/api/zone-cut") as move:
            if action == "keys":
                wall.focus()
                wall.press("ArrowRight")
            else:
                left_field.fill(str(left))
                left_field.press("Tab")
        _check_browser_move(page, move.value, left, search)


@pytest.mark.parametrize("difference", ["material", "scattering", "design"])
def test_mixed_wall_keeps_seam_and_ids_and_refuses_a_narrow_strip(difference: str) -> None:
    scheme = _room_with_old_seams()
    zones = _right_wall(scheme)["x0"]
    adjacent, = [zone for zone in zones if zone["id"] == "auto2"]
    settings = {}
    if difference == "material":
        adjacent["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 43000.0}
    elif difference == "scattering":
        adjacent["scattering"] = {"value": 0.35, "source": "考卷自編"}
    else:
        settings["auto2"] = {"mode": "search", "allowed": ["glass_wool_48k"]}
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        for left, status in ((3.5, 200), (2.1, 400)):
            reply = client.post("/api/zone-cut", json={
                "scheme": scheme, "wall": "x0", "keep_fill_ids": True,
                "zone_settings": {"x0": settings},
                "boxes": [{"id": "z1", "u_m": [left, left + 1.0], "v_m": [0.0, 3.2]}],
            })
            assert reply.status_code == status, reply.text
            cut = reply.json()
            if status == 200:
                assert set(cut["filled_ids"]) == {"auto7", "auto2", "auto9", "auto13"}
                assert cut["inherited"] == {str(zone["id"]): zone["id"] for zone in zones}
                assert next(zone for zone in cut["zones"] if zone["id"] == "auto2") == adjacent
            else:
                assert "auto2" in cut["error"]
                assert cut["thin"] == [{"u_m": [2.0, 2.1], "v_m": [0.0, 3.2]}]
