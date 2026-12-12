"""#1867：右牆窗線切過舊門側線後，同一扇門仍可繼續搬。"""
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from httpx import Response
from playwright.sync_api import Browser
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import zone_edit_routes
from tests.engine._input_page_steps import wait_settled
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME, write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import _open_openings
from tests.engine.test_gui_input_room_section_browser import _opened, _write
from tests.engine.test_gui_opening_drag_keeps_auto_ids import Doc
from tests.engine.test_gui_opening_move_near_frame import SAME_DESIGN
from tests.engine.test_gui_opening_wall_browser import PLACE, SCREEN

# 右牆鏡像，畫面向左時 u 增加。第二次往右 0.6 依既有吸附貼牆。
DRAG_TARGETS = (2.45, 2.15, 1.85, 1.55, 1.25, 0.65, 0.0, 0.3, 0.6)
KEY_TARGETS = tuple(round(2.45 - step * 0.1, 2) for step in range(11))


def _boxes(zones: list[Doc], u: float) -> list[Doc]:
    window, = [zone for zone in zones if zone["id"] == "window"]
    return [{"id": "door", "u_m": [u, round(u + 0.95, 2)], "v_m": [0.0, 2.05]},
            {key: window[key] for key in ("id", "u_m", "v_m")}]


def _move(client: TestClient, scheme: Doc, zones: list[Doc], u: float, search: bool) -> Response:
    settings = {str(zone["id"]): SAME_DESIGN for zone in zones
                if search and str(zone["id"]).startswith("auto")}
    response = client.post("/api/zone-cut", json={
        "scheme": scheme, "wall": "xL", "keep_fill_ids": True, "zone_settings": {"xL": settings},
        "boxes": _boxes(zones, u),
    })
    return cast(Response, response)


@pytest.mark.parametrize("targets", [DRAG_TARGETS, KEY_TARGETS], ids=["drag", "arrow-steps"])
@pytest.mark.parametrize("search", [False, True], ids=["fixed", "search"])
def test_door_moves_repeatedly_on_the_right_wall(targets: tuple[float, ...], search: bool) -> None:
    scheme = deepcopy(ZONE_NAMING_SCHEME)
    walls = cast(dict[str, list[Doc]], cast(Doc, scheme["scene"])["surface_zones_by_wall"])
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        for u in targets:
            response = _move(client, scheme, walls["xL"], u, search)
            assert response.status_code == 200, (u, response.json())
            cut = cast(Doc, response.json())
            walls["xL"] = cast(list[Doc], cut["zones"])
            door, = [zone for zone in walls["xL"] if zone["id"] == "door"]
            assert door["u_m"] == [u, round(u + 0.95, 2)]
            if search and targets == DRAG_TARGETS and u == DRAG_TARGETS[3]:
                inherited = cast(dict[str, str], cut["inherited"])
                for identifier in ("auto7", "auto3", "auto5"):
                    assert inherited.get(identifier) == identifier
                # Florian 2026-12-12：「讓門過去，太窄那塊自動併到隔壁」——窗線下只剩 0.15 m 的 auto8 併進 auto7。
                assert "auto8" not in {zone["id"] for zone in walls["xL"]}


@pytest.mark.parametrize("difference", ["material", "design"])
def test_nearby_side_seam_with_different_surface_still_blocks(difference: str) -> None:
    scheme = deepcopy(ZONE_NAMING_SCHEME)
    walls = cast(dict[str, list[Doc]], cast(Doc, scheme["scene"])["surface_zones_by_wall"])
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        for u in DRAG_TARGETS[:3]:
            response = _move(client, scheme, walls["xL"], u, False)
            assert response.status_code == 200, response.text
            walls["xL"] = cast(list[Doc], response.json()["zones"])

        zones = walls["xL"]
        adjacent, = [zone for zone in zones if zone["u_m"] == [1.4, 1.85] and zone["v_m"] == [0.0, 1.12]]
        settings = {}
        if difference == "material":
            adjacent["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 43000.0}
        else:
            settings[str(adjacent["id"])] = SAME_DESIGN
        response = client.post("/api/zone-cut", json={
            "scheme": scheme, "wall": "xL", "keep_fill_ids": True, "zone_settings": {"xL": settings},
            "boxes": _boxes(zones, DRAG_TARGETS[3]),
        })
        assert response.status_code == 400, response.text
        assert response.json()["opening_near_partition"] is True
        assert "u 1.400–1.550、v 0.000–1.120" in response.json()["error"]


def test_search_seam_above_window_sill_follows_frame_with_both_ids() -> None:
    scheme = deepcopy(ZONE_NAMING_SCHEME)
    walls = cast(dict[str, list[Doc]], cast(Doc, scheme["scene"])["surface_zones_by_wall"])
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        for u in DRAG_TARGETS[:3]:
            response = _move(client, scheme, walls["xL"], u, False)
            assert response.status_code == 200, response.text
            walls["xL"] = cast(list[Doc], response.json()["zones"])
        response = client.post("/api/zone-cut", json={
            "scheme": scheme, "wall": "xL", "keep_fill_ids": True,
            "zone_settings": {"xL": {"auto3": SAME_DESIGN, "auto5": SAME_DESIGN}},
            "boxes": _boxes(walls["xL"], DRAG_TARGETS[3]),
        })
        assert response.status_code == 200, response.text
        cut = response.json()
        assert cut["inherited"]["auto3"] == "auto3"
        assert cut["inherited"]["auto5"] == "auto5"
        by_id = {zone["id"]: zone for zone in cut["zones"]}
        assert by_id["auto3"]["u_m"][0] == by_id["auto5"]["u_m"][1] == DRAG_TARGETS[3]


def test_fixed_door_takes_ten_arrow_keys_in_the_browser(tmp_path: Path, browser: Browser) -> None:
    scheme = deepcopy(ZONE_NAMING_SCHEME)
    walls = cast(dict[str, list[Doc]], cast(Doc, scheme["scene"])["surface_zones_by_wall"])
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = _move(client, scheme, walls["xL"], KEY_TARGETS[0], False)
        assert response.status_code == 200, response.text
        walls["xL"] = cast(list[Doc], response.json()["zones"])
    _write(tmp_path, scheme)
    write_zone_naming_library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, str(scheme["scheme_id"]))
        _open_openings(page)
        page.locator("#opening-wall-xL").click()
        x, y = page.evaluate(SCREEN, [5.5 - KEY_TARGETS[0] - 0.95 / 2, 1.0])
        page.mouse.click(x, y)
        wall = page.locator("#opening-wall")
        for u in KEY_TARGETS[1:]:
            wall.focus()
            with page.expect_response("**/api/zone-cut") as response_info:
                wall.press("ArrowRight")
            assert response_info.value.ok, response_info.value.text()
            page.wait_for_function("!inputBusy && !document.querySelector('main').inert")
            wait_settled(page)
            assert page.evaluate(PLACE)["left"] == pytest.approx(5.5 - u - 0.95)
