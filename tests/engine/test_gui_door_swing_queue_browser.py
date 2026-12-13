"""切換方案時，排隊中的門向仍要寫回原方案。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Route, expect

from aosr.gui.scheme_view import SchemeView, read_view, write_view
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_door_plan_swing_browser import _click_door, _room_with_a_door
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _write


def test_queued_door_swing_stays_with_its_scheme(tmp_path: Path, browser: Browser) -> None:
    other = "other-room"
    key = "x0:z1"
    room = _room_with_a_door()
    _write(tmp_path, room)
    _write(tmp_path, room | {"scheme_id": other})
    write_view(tmp_path, other, SchemeView(door_swings={key: "out_left"}))

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "openings")
        door = page.locator("#plan-xy g[data-plan-opening][data-door=true]")
        expect(door).to_have_attribute("data-swing", "in_left")
        endpoint = f"{base}/api/schemes/{ROOM}/view"
        held: list[Route] = []

        def hold_first_write(route: Route) -> None:
            if route.request.method == "PUT" and not held:
                held.append(route)
                return
            route.continue_()

        page.route(endpoint, hold_first_write)
        with page.expect_request(lambda request: request.url == endpoint and request.method == "PUT"):
            _click_door(page)
        _click_door(page)
        expect(door).to_have_attribute("data-swing", "out_right")
        _opened(page, other)
        page.wait_for_function("initialOpenings.swing('x0', 'z1') === 'out_left'")

        assert len(held) == 1
        first_body = held[0].request.post_data
        with page.expect_response(
            lambda response: response.url == endpoint and response.request.method == "PUT"
            and response.request.post_data != first_body
        ) as last_write:
            held[0].continue_()
        assert last_write.value.ok
        page.wait_for_function("!window.doorSwings.busy()")
        assert read_view(tmp_path, ROOM).door_swings == {key: "out_right"}
        assert read_view(tmp_path, other).door_swings == {key: "out_left"}
        _assert_quiet(watched)


def test_switching_scheme_while_saving_keeps_both_schemes_independent(tmp_path: Path, browser: Browser) -> None:
    other = "other-room"
    key = "x0:z1"
    room = _room_with_a_door()
    _write(tmp_path, room)
    _write(tmp_path, room | {"scheme_id": other})
    write_view(tmp_path, other, SchemeView(door_swings={key: "out_left"}))

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "openings")
        door = page.locator("#plan-xy g[data-plan-opening][data-door=true]")
        expect(door).to_have_attribute("data-swing", "in_left")
        endpoint = f"{base}/api/schemes/{ROOM}/view"
        other_endpoint = f"{base}/api/schemes/{other}/view"
        held: list[Route] = []

        def hold_first_write(route: Route) -> None:
            if route.request.method == "PUT" and not held:
                held.append(route)
                return
            route.continue_()

        page.route(endpoint, hold_first_write)
        with page.expect_request(lambda request: request.url == endpoint and request.method == "PUT"):
            _click_door(page)
        _click_door(page)
        expect(door).to_have_attribute("data-swing", "out_right")

        _opened(page, other)
        page.wait_for_function("initialOpenings.swing('x0', 'z1') === 'out_left'")
        with page.expect_response(
            lambda response: response.url == other_endpoint and response.request.method == "PUT"
        ) as other_write:
            _click_door(page)
        assert other_write.value.ok
        expect(door).to_have_attribute("data-swing", "in_left")

        assert len(held) == 1
        first_body = held[0].request.post_data
        with page.expect_response(
            lambda response: response.url == endpoint and response.request.method == "PUT"
            and response.request.post_data != first_body
        ) as last_write:
            held[0].continue_()
        assert last_write.value.ok
        page.wait_for_function("!window.doorSwings.busy()")
        assert read_view(tmp_path, ROOM).door_swings == {key: "out_right"}
        assert read_view(tmp_path, other).door_swings == {key: "in_left"}

        _opened(page, ROOM)
        show_setup_tab(page, "openings")
        expect(door).to_have_attribute("data-swing", "out_right")
        _assert_quiet(watched)
