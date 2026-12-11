"""自訂模式的主位範圍沿兩支喇叭的中線畫（#1831）。"""
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect

from tests.engine._input_page_steps import show_view, wait_settled
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _write


@pytest.mark.parametrize(("lateral", "left_id", "right_id"), [
    pytest.param(3.0, "left", "right", id="centered"),
    pytest.param(3.6, "left", "right", id="off-center"),
    pytest.param(3.6, "speaker-a", "speaker-b", id="off-center-renamed"),
])
def test_custom_seat_range_follows_speaker_midpoint(
    browser: Browser, tmp_path: Path, lateral: float, left_id: str, right_id: str,
) -> None:
    document = _room(ROOM)
    channel_group = cast(dict[str, object], document["channel_group"])
    channel_group["channels"] = [
        {"role": "left", "speaker_id": left_id},
        {"role": "right", "speaker_id": right_id},
    ]
    document["speakers"] = {
        left_id: {"x": 1, "y": lateral - 1, "z": 1.2},
        right_id: {"x": 1, "y": lateral + 1, "z": 1.2},
    }
    document["receiver_set"] = {"points": [
        {"receiver_id": "main", "role": "primary", "position_m": [3, lateral, 1.2], "importance": 1},
        {"receiver_id": "near-left", "role": "surrounding", "position_m": [3, lateral - 0.1, 1.2],
         "direction_relative_to_primary": "left", "importance": 1},
    ]}
    _write(tmp_path, document)
    with _serve(tmp_path) as url, _open(browser, url, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        wait_settled(page)
        show_view(page, "plan-xy")
        show_setup_tab(page, "mode")
        page.locator("#shortcut-custom").click()

        plan = page.locator("#plan-xy")
        overlay = plan.locator(".custom-ranges")
        expect(overlay.locator("line")).to_have_count(1)
        handles = overlay.locator('[data-range="listening_distance_m"]')
        expect(handles).to_have_count(2)
        positions = plan.evaluate("""(svg, [leftId, rightId]) => {
          const center = node => {
            const box = node.getBoundingClientRect();
            return box.x + box.width / 2;
          };
          const line = svg.querySelector('.custom-ranges line');
          const end = (x, y) => new DOMPoint(x.baseVal.value, y.baseVal.value).matrixTransform(line.getScreenCTM()).x;
          return {
            left: center(svg.querySelector(`g[data-keys~="speaker:${CSS.escape(leftId)}"] circle`)),
            right: center(svg.querySelector(`g[data-keys~="speaker:${CSS.escape(rightId)}"] circle`)),
            seat: center(svg.querySelector('g[data-keys~="receiver:main"] circle')),
            line: [end(line.x1, line.y1), end(line.x2, line.y2)],
            handles: [...svg.querySelectorAll('.custom-ranges [data-range="listening_distance_m"]')].map(center),
          };
        }""", [left_id, right_id])
        midpoint = (positions["left"] + positions["right"]) / 2
        assert positions["seat"] == pytest.approx(midpoint, abs=1)
        assert positions["line"] == pytest.approx([midpoint, midpoint], abs=1)
        assert positions["handles"] == pytest.approx([midpoint, midpoint], abs=1)
        _assert_quiet(watched)
