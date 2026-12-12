"""#1865：每次移門都用上次切好的右牆再切。"""
from typing import cast

from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import zone_edit_routes
from tests.engine.test_gui_initial_openings_browser import DOOR, _material
from tests.engine.test_gui_opening_drag_keeps_auto_ids import WALL, Doc
from tests.engine.test_gui_opening_move_near_frame import SAME_DESIGN, _door_wall

WALL_NAME = "xL"


def _move(client: TestClient, left: float, deltas: tuple[float, ...]) -> None:
    document = _door_wall()
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    walls[WALL_NAME] = [{"area": "whole_wall", "material": WALL}]
    for delta in (0.0, *deltas):
        left = round(left + delta, 2)
        target = [left, round(left + 0.9, 2)]
        response = client.post("/api/zone-cut", json={
            "scheme": document, "wall": WALL_NAME, "keep_fill_ids": bool(delta),
            "boxes": [{"id": "z1", "u_m": target, "v_m": [0.0, 2.08]}],
        })
        assert response.status_code == 200, (left, response.json())
        zones = cast(list[Doc], response.json()["zones"])
        opening, = [zone for zone in zones if zone["id"] == "z1"]
        assert opening["u_m"] == target
        opening["material"] = _material(DOOR)
        walls[WALL_NAME] = zones


def test_repeated_drag_and_arrow_keys_place_the_same_door_at_each_target() -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        _move(client, 4.1, (-2.0, 0.3, 0.3, 0.3, 0.3, 0.6, 0.6))
        _move(client, 2.1, (0.1,) * 10)


def test_door_move_too_close_to_a_different_design_reports_a_short_message() -> None:
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        response = client.post("/api/zone-cut", json={
            "scheme": _door_wall(), "wall": "x0", "keep_fill_ids": True,
            "boxes": [{"id": "z1", "u_m": [0.4, 1.3], "v_m": [0.0, 2.1]}],
            "zone_settings": {"x0": {"auto9": SAME_DESIGN}},
        })
    assert response.status_code == 400
    message = response.json()["display_error"]
    assert message == "門窗太靠近分區邊界，請貼齊邊界或留出最小邊 0.2 公尺。"
    assert all(token not in message for token in ("x0", "xL", "u ", "v ", "auto"))
