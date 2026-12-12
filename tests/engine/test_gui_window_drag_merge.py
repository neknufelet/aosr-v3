"""#1877：移窗時，同做法的框外窄條可跟著新框邊併入鄰區。"""
import json
from itertools import combinations
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import EDGE_MERGE_TOL, MIN_SIDE_M, zone_edit_routes
from tests.engine._opening_partition import assert_fresh_partition
from tests.engine._zone_naming_room import write_zone_naming_library
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import _open_openings
from tests.engine.test_gui_input_room_section_browser import _opened, _write
from tests.engine.test_gui_opening_drag_keeps_auto_ids import Doc
from tests.engine.test_gui_opening_wall_browser import PLACE, _drag
from tests.engine.test_gui_search_door_narrow_merge import _right_wall

# Florian 2026-12-13：「A 每次重新切（代號會重編）」「A 重新切（跟一開始放在那裡一樣）」。
# 取代 #1710 對全同做法牆保留補滿區代號的決定。

DATA = Path(__file__).with_name("data") / "window_drag_merge"
WIDTH, HEIGHT = 5.5, 3.15


def _fixture(name: str) -> Doc:
    return cast(Doc, json.loads((DATA / f"{name}.json").read_text(encoding="utf-8")))


def _request(delta: float, difference: str = "") -> Doc:
    scheme = _fixture("scheme")
    zones = {str(zone["id"]): zone for zone in _right_wall(scheme)["xL"]}
    settings = cast(dict[str, dict[str, Doc]], _fixture("design")["zones"])
    if difference == "material":
        zones["auto26"]["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 43000.0}
    elif difference == "scattering":
        zones["auto26"]["scattering"] = {"value": 0.35, "source": "考卷自編"}
    elif difference == "design":
        settings["xL"]["auto26"] = {"mode": "search", "allowed": ["other_material"]}
    boxes = [{key: zones[identifier][key] for key in ("id", "u_m", "v_m")} for identifier in ("z1", "window")]
    boxes[1]["u_m"] = [round(edge + delta, 2) for edge in cast(list[float], boxes[1]["u_m"])]
    return {"scheme": scheme, "wall": "xL", "keep_fill_ids": True, "zone_settings": settings, "boxes": boxes}


def _assert_partition(cut: Doc, left: float) -> None:
    zones = cast(list[Doc], cut["zones"])
    bounds = {str(zone["id"]): (cast(list[float], zone["u_m"]), cast(list[float], zone["v_m"])) for zone in zones}
    assert len(bounds) == len(zones)
    filled = cast(list[str], cut["filled_ids"])
    assert len(filled) == len(set(filled))
    assert set(bounds) - set(filled) == {"z1", "window"}
    assert bounds["window"][0] == pytest.approx([left, left + 1.4])
    assert bounds["window"][1] == pytest.approx([0.87, 2.1])
    areas = {}
    for identifier, ((u0, u1), (v0, v1)) in bounds.items():
        assert 0 <= u0 < u1 <= WIDTH and 0 <= v0 < v1 <= HEIGHT
        assert min(u1 - u0, v1 - v0) >= MIN_SIDE_M - EDGE_MERGE_TOL
        areas[identifier] = (u1 - u0) * (v1 - v0)
    for ((u0, u1), (v0, v1)), ((a0, a1), (b0, b1)) in combinations(bounds.values(), 2):
        assert min(u1, a1) <= max(u0, a0) or min(v1, b1) <= max(v0, b0)
    assert sum(areas[key] for key in filled) == pytest.approx(WIDTH * HEIGHT - areas["z1"] - areas["window"])


@pytest.mark.parametrize("delta", [-0.1, 0.1, 0.3, 0.5, 1.0])
def test_search_window_move_absorbs_narrow_strips(delta: float) -> None:
    payload = _request(delta)
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        reply = client.post("/api/zone-cut", json=payload)
    assert reply.status_code == 200, reply.text
    cut = cast(Doc, reply.json())
    _assert_partition(cut, 0.4 + delta)
    settings = cast(dict[str, dict[str, Doc]], payload["zone_settings"])
    assert_fresh_partition(cut, settings["xL"], width=WIDTH, height=HEIGHT)


@pytest.mark.parametrize("difference", ["material", "scattering", "design"])
def test_incompatible_window_strip_still_blocks(difference: str) -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        reply = client.post("/api/zone-cut", json=_request(0.1, difference))
    assert reply.status_code == 400, reply.text
    assert "auto26" in reply.json()["error"]


def test_window_gap_against_wall_has_no_wide_neighbour() -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        reply = client.post("/api/zone-cut", json=_request(-0.3))
    assert reply.status_code == 400, reply.text
    thin = reply.json()["thin"]
    assert thin
    assert all(strip["u_m"] == [0.0, 0.1] for strip in thin)


def test_window_stays_at_drag_destination_in_browser(tmp_path: Path, browser: Browser) -> None:
    scheme, design = _fixture("scheme"), _fixture("design")
    scheme_id = str(scheme["scheme_id"])
    _write(tmp_path, scheme)
    write_zone_naming_library(tmp_path)
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{scheme_id}.json").write_text(json.dumps(design), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, scheme_id)
        _open_openings(page)
        page.locator("#opening-wall-xL").click()
        page.locator('#opening-wall g[data-opening="window"]').click()
        start = WIDTH - 1.1
        with page.expect_response("**/api/zone-cut") as reply_info:
            _drag(page, (start, 1.5), (start - 0.1, 1.5))
        reply = reply_info.value
        assert reply.ok, reply.text()
        _assert_partition(reply.json(), 0.5)
        assert page.evaluate(PLACE)["left"] == pytest.approx(WIDTH - 1.9)
