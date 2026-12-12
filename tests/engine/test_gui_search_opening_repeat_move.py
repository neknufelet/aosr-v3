"""#1865：重複搬門，交給搜尋的補滿區仍各自有代號。"""
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui.zone_edit import zone_edit_routes
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import DOOR, _material, _open_openings, _pick
from tests.engine.test_gui_initial_openings_design_browser import _design
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _write
from tests.engine.test_gui_opening_drag_keeps_auto_ids import WALL, Doc
from tests.engine.test_gui_opening_move_near_frame import SAME_DESIGN, _door_wall
from tests.engine.test_gui_opening_repeat_move import WALL_NAME
from tests.engine.test_gui_opening_wall_browser import _drag


@pytest.mark.parametrize("targets", [(4.1, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.5, 4.55),
                                     (4.1, 2.1, 2.4, 2.7, 3.0, 3.3, 3.9, 4.5),
                                     tuple(round(2.1 + step * 0.1, 2) for step in range(11))],
                         ids=["every-stop", "original-drag", "arrow-keys"])
def test_repeated_moves_keep_each_surviving_search_zone(targets: tuple[float, ...]) -> None:
    document = _door_wall()
    walls = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    walls[WALL_NAME] = [{"area": "whole_wall", "material": WALL}]
    with TestClient(Starlette(routes=zone_edit_routes())) as client:
        for index, left in enumerate(targets):
            target = [left, round(left + 0.9, 2)]
            fills = {str(zone["id"]): zone for zone in walls[WALL_NAME] if str(zone.get("id", "")).startswith("auto")}
            response = client.post("/api/zone-cut", json={
                "scheme": document, "wall": WALL_NAME, "keep_fill_ids": index > 0,
                "zone_settings": {WALL_NAME: dict.fromkeys(fills, SAME_DESIGN)},
                "boxes": [{"id": "z1", "u_m": target, "v_m": [0.0, 2.08]}],
            })
            assert response.status_code == 200, (left, response.json())
            cut = cast(Doc, response.json())
            zones = cast(list[Doc], cut["zones"])
            inherited = cast(dict[str, str], cut["inherited"])
            opening, = [zone for zone in zones if zone["id"] == "z1"]
            assert opening["u_m"] == target
            for identifier, old in fills.items():
                start, end = cast(list[float], old["u_m"])
                _, top = cast(list[float], old["v_m"])
                if not (target[0] <= start and end <= target[1] and top <= 2.08):
                    assert inherited.get(identifier) == identifier, (left, identifier, cut)
            if left == 3.3:
                by_id = {str(zone["id"]): zone for zone in zones}
                assert by_id["auto12"]["u_m"] == [3.9, 4.2]
                assert by_id["auto3"]["u_m"] == [4.2, 5.0]
            opening["material"] = _material(DOOR)
            walls[WALL_NAME] = zones


def test_blocked_move_shows_the_plain_sentence_on_the_opening_wall(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _door_wall())
    _design(tmp_path, {"x0": {"auto9": SAME_DESIGN}})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        _pick(page, 0)
        wall = page.locator("#opening-wall")
        wall.focus()
        with page.expect_response("**/api/zone-cut") as response:
            wall.press("ArrowRight")
        assert response.value.status == 400
        expect(page.locator("#initial-openings-note")).to_have_text(
            "門窗太靠近分區邊界：請貼齊邊界，或至少留 0.2 公尺。"
        )
        expect(page.locator(".initial-opening").get_by_label("離左")).to_have_value("0.3")
        with page.expect_response("**/api/zone-cut") as retry:
            _drag(page, (0.75, 1.0), (0.95, 1.0))
        assert retry.value.ok, retry.value.text()
        expect(page.locator(".initial-opening").get_by_label("離左")).to_have_value("0.5")
