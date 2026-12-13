"""#1867：搜尋區在落地門旁只剩窄條時，讓門落位並把窄條併入隔壁。"""
import json
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import EDGE_MERGE_TOL, MIN_SIDE_M, zone_edit_routes
from tests.engine._input_page_steps import wait_settled
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME, write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_door_full_height_seam import DRAG_TARGETS, KEY_TARGETS, _boxes, _move
from tests.engine.test_gui_initial_openings_browser import _open_openings
from tests.engine.test_gui_input_room_section_browser import _opened, _write
from tests.engine.test_gui_opening_drag_keeps_auto_ids import Doc
from tests.engine.test_gui_opening_move_near_frame import SAME_DESIGN
from tests.engine.test_gui_opening_wall_browser import PLACE, SCREEN, _drag


def _right_wall(scheme: Doc) -> dict[str, list[Doc]]:
    return cast(dict[str, list[Doc]], cast(Doc, scheme["scene"])["surface_zones_by_wall"])


def _assert_partition(cut: Doc, u: float) -> dict[str, Doc]:
    zones = cast(list[Doc], cut["zones"])
    by_id = {str(zone["id"]): zone for zone in zones}
    assert len(by_id) == len(zones)
    filled = set(cast(list[str], cut["filled_ids"]))
    assert set(by_id) - filled == {"door", "window"}
    assert by_id["door"]["u_m"] == pytest.approx([u, u + 0.95])
    bounds = {key: (cast(list[float], zone["u_m"]), cast(list[float], zone["v_m"]))
              for key, zone in by_id.items()}
    areas = {}
    for key, ((u0, u1), (v0, v1)) in bounds.items():
        assert 0 <= u0 < u1 <= 5.5 and 0 <= v0 < v1 <= 3.15
        if key in filled:
            assert min(u1 - u0, v1 - v0) >= MIN_SIDE_M - EDGE_MERGE_TOL
        areas[key] = (u1 - u0) * (v1 - v0)
    for ((u0, u1), (v0, v1)), ((a0, a1), (b0, b1)) in combinations(bounds.values(), 2):
        assert min(u1, a1) <= max(u0, a0) or min(v1, b1) <= max(v0, b0)
    assert sum(areas[key] for key in filled) == pytest.approx(5.5 * 3.15 - areas["door"] - areas["window"])
    return by_id


def _assert_merge(cut: Doc, u: float) -> dict[str, Doc]:
    by_id = _assert_partition(cut, u)
    assert "auto8" not in by_id
    assert by_id["auto7"]["u_m"] == pytest.approx([0.0, u])
    assert by_id["auto7"]["v_m"] == [0.0, 1.12]
    inherited = cast(dict[str, str], cut["inherited"])
    assert "auto8" not in inherited.values()
    for identifier in ("auto7", "auto5"):
        assert inherited[identifier] == identifier
    return by_id


def test_search_door_drag_absorbs_the_narrow_strip() -> None:
    scheme = deepcopy(ZONE_NAMING_SCHEME)
    walls = _right_wall(scheme)
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        for u in DRAG_TARGETS:
            response = _move(client, scheme, walls["xL"], u, True)
            assert response.status_code == 200, (u, response.json())
            cut = cast(Doc, response.json())
            walls["xL"] = cast(list[Doc], cut["zones"])
            by_id = _assert_merge(cut, u) if u == DRAG_TARGETS[3] else _assert_partition(cut, u)
            if u == DRAG_TARGETS[2]:
                assert by_id["auto8"]["u_m"] == [1.4, 1.85]
                assert by_id["auto8"]["v_m"] == [0.0, 1.12]
            if u == DRAG_TARGETS[3]:
                assert by_id["auto3"]["u_m"] == [1.55, 1.85]
                assert cast(dict[str, str], cut["inherited"])["auto3"] == "auto3"


def test_search_door_arrow_keys_absorb_the_narrow_strip(tmp_path: Path, browser: Browser) -> None:
    scheme = deepcopy(ZONE_NAMING_SCHEME)
    walls = _right_wall(scheme)
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        setup_response = _move(client, scheme, walls["xL"], KEY_TARGETS[0], True)
        assert setup_response.status_code == 200, setup_response.text
        walls["xL"] = cast(list[Doc], setup_response.json()["zones"])
    _write(tmp_path, scheme)
    write_zone_naming_library(tmp_path)
    (tmp_path / "designs").mkdir(exist_ok=True)
    scheme_id = str(scheme["scheme_id"])
    settings = {str(zone["id"]): SAME_DESIGN for zone in walls["xL"] if str(zone["id"]).startswith("auto")}
    (tmp_path / "designs" / f"{scheme_id}.json").write_text(json.dumps({
        "schema_version": "aosr.zone_design.v1", "scheme_id": scheme_id, "zones": {"xL": settings},
    }), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, scheme_id)
        _open_openings(page)
        page.locator("#opening-wall-xL").click()
        x, y = page.evaluate(SCREEN, [5.5 - KEY_TARGETS[0] - 0.95 / 2, 1.0])
        page.mouse.click(x, y)
        wall = page.locator("#opening-wall")
        for u in KEY_TARGETS[1:]:
            wall.focus()
            with page.expect_response("**/api/zone-cut") as response_info:
                wall.press("ArrowRight")
            response = response_info.value
            payload = cast(Doc, response.request.post_data_json)
            sent = cast(dict[str, dict[str, Doc]], payload["zone_settings"])["xL"]
            before = _right_wall(cast(Doc, payload["scheme"]))["xL"]
            auto_ids = {str(zone["id"]) for zone in before if str(zone["id"]).startswith("auto")}
            assert {key: sent[key] for key in auto_ids} == dict.fromkeys(auto_ids, SAME_DESIGN)
            assert response.ok, (u, response.text())
            page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
            wait_settled(page)
            assert page.evaluate(PLACE)["left"] == pytest.approx(5.5 - u - 0.95)
            cut = cast(Doc, response.json())
            if u == DRAG_TARGETS[3]:
                assert {"auto3", "auto8"} <= auto_ids
                by_id = _assert_merge(cut, u)
                assert "auto3" not in by_id
                assert by_id["auto5"]["u_m"] == pytest.approx([0.45, u])
                assert by_id["auto10"]["u_m"] == pytest.approx([u, u + 0.95])
            else:
                _assert_partition(cut, u)


LEFT_KEY_TARGETS = (0.7, 0.8, 0.9, 1.0, 1.1)


def _assert_different_head_surfaces_block(client: TestClient, scheme: Doc, u: float) -> None:
    for difference in ("material", "scattering", "design"):
        changed = deepcopy(scheme)
        zones = _right_wall(changed)["xL"]
        source, = [zone for zone in zones if zone["id"] == "auto21"]
        settings = {str(zone["id"]): SAME_DESIGN for zone in zones if str(zone["id"]).startswith("auto")}
        if difference == "material":
            source["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 43000.0}
        elif difference == "scattering":
            source["scattering"] = {"value": 0.35, "source": "考卷自編"}
        else:
            settings["auto21"] = {"mode": "search", "allowed": ["other_material"]}
        blocked = client.post("/api/zone-cut", json={
            "scheme": changed, "wall": "xL", "keep_fill_ids": True, "zone_settings": {"xL": settings},
            "boxes": _boxes(zones, u),
        })
        assert blocked.status_code == 400, (difference, blocked.text)
        assert blocked.json()["opening_near_partition"] is True
        assert "auto21" in blocked.json()["error"]


def test_search_door_takes_left_steps_after_dragging() -> None:
    scheme = deepcopy(ZONE_NAMING_SCHEME)
    walls = _right_wall(scheme)
    wall_material = deepcopy(walls["xL"][2]["material"])
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        for u in (*DRAG_TARGETS, *LEFT_KEY_TARGETS):
            cut_reply = _move(client, scheme, walls["xL"], u, True)
            assert cut_reply.status_code == 200, (u, cut_reply.json())
            cut = cast(Doc, cut_reply.json())
            if u == 0.8:
                _assert_different_head_surfaces_block(client, scheme, u)
            walls["xL"] = cast(list[Doc], cut["zones"])
            by_id = _assert_partition(cut, u)
            inherited = cast(dict[str, str], cut["inherited"])
            # 如畫面的切牆回寫，開口挪走後空出的部分接同一份牆材。
            for identifier in cast(list[str], cut["filled_ids"]):
                if inherited[identifier] in {"door", "window"}:
                    by_id[identifier]["material"] = deepcopy(wall_material)
                assert by_id[identifier]["material"] == wall_material
            if u == 0.8:
                assert "auto21" not in by_id
                assert cast(list[float], by_id["auto16"]["u_m"])[1] == u
                assert cast(list[float], by_id["auto5"]["u_m"])[0] == u


def test_search_door_drags_then_takes_left_keys_in_browser(tmp_path: Path, browser: Browser) -> None:
    scheme = deepcopy(ZONE_NAMING_SCHEME)
    scheme_id = str(scheme["scheme_id"])
    _write(tmp_path, scheme)
    write_zone_naming_library(tmp_path)
    (tmp_path / "designs").mkdir(exist_ok=True)
    settings = {str(zone["id"]): SAME_DESIGN for zone in _right_wall(scheme)["xL"]
                if str(zone["id"]).startswith("auto")}
    (tmp_path / "designs" / f"{scheme_id}.json").write_text(json.dumps({
        "schema_version": "aosr.zone_design.v1", "scheme_id": scheme_id, "zones": {"xL": settings},
    }), encoding="utf-8")
    drag_steps = (-2.0, 0.3, 0.3, 0.3, 0.3, 0.6, 0.6, -0.3, -0.3)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, scheme_id)
        _open_openings(page)
        page.locator("#opening-wall-xL").click()
        page.locator('#opening-wall g[data-opening="door"]').click()
        wait_settled(page)
        start = page.evaluate(PLACE)["left"] + 0.95 / 2
        for delta, u in zip(drag_steps, DRAG_TARGETS, strict=True):
            with page.expect_response("**/api/zone-cut") as reply_info:
                _drag(page, (start, 1.0), (start + delta, 1.0))
            reply = reply_info.value
            assert reply.ok, (u, reply.text())
            _assert_partition(cast(Doc, reply.json()), u)
            start = page.evaluate(PLACE)["left"] + 0.95 / 2

        wall = page.locator("#opening-wall")
        for u in LEFT_KEY_TARGETS:
            wall.focus()
            with page.expect_response("**/api/zone-cut") as reply_info:
                wall.press("ArrowLeft")
            reply = reply_info.value
            payload = cast(Doc, reply.request.post_data_json)
            sent = cast(dict[str, dict[str, Doc]], payload["zone_settings"])["xL"]
            before = _right_wall(cast(Doc, payload["scheme"]))["xL"]
            auto_ids = {str(zone["id"]) for zone in before if str(zone["id"]).startswith("auto")}
            assert {key: sent[key] for key in auto_ids} == dict.fromkeys(auto_ids, SAME_DESIGN)
            assert reply.ok, (u, reply.text())
            page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
            wait_settled(page)
            assert page.evaluate(PLACE)["left"] == pytest.approx(5.5 - u - 0.95)
            _assert_partition(cast(Doc, reply.json()), u)
