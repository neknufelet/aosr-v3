"""#1863：操作 02 後比對方案檔、讀回 API 與平面圖的主位。"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, expect

from aosr.reporting.scheme import Scheme
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_plan_axis_offset_browser import _centre
from tests.engine.test_gui_search_plan_speakers_browser import _grab_left
from tests.engine.test_gui_search_results_late_browser import _answer, _job, _placed, _rows
from tests.engine.test_gui_search_start_ia02_browser import _data, _no_mode

_LOG = logging.getLogger(__name__)
_SEAT = '#ss-plan polygon.now[data-drag="now-seat"]'
_SPEAKER = '#ss-plan polygon.now[data-drag="now-speaker"]'
_SAVE = f"/api/schemes/{NAME}"
_FACTS = f"/api/search-jobs/schemes/{NAME}"
_WALL = {"x0": "y0", "y0": "x0"}


def _scheme(path: Path) -> Scheme:
    return Scheme.model_validate_json(path.read_bytes())


def _legacy_offset(path: Path) -> None:
    """舊檔的主位和周圍點一起移過，留一份考卷自編的相同佈局。"""
    scheme = _scheme(path).model_dump(mode="json")
    for point in scheme["receiver_set"]["points"]:
        point["position_m"][1] -= 0.5
    path.write_text(Scheme.model_validate(scheme).model_dump_json(), encoding="utf-8")


def _drag(page: Page, x: float, y: float, dx: float, dy: float) -> None:
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=5)
    page.mouse.up()


def _edit(page: Page, action: str) -> None:
    if action in {"seat-drag", "speaker-drag"}:
        if action == "speaker-drag":
            x, y, scale = _grab_left(page)
        else:
            box = page.locator(_SEAT).bounding_box()
            room = page.locator("#ss-plan rect.room").bounding_box()
            assert box is not None and room is not None
            x, y, scale = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, room["height"] / 6
        _drag(page, x, y, 0.25 * scale, 0.5 * scale)
    elif "[" in action:
        page.locator(action).click()
    else:
        selector, value = action.split("=")
        page.locator(selector).fill(value)
        page.locator(selector).press("Tab")


def _show_and_read(page: Page, url: str, path: Path) -> Scheme:
    saved = _scheme(path)
    response = page.request.get(url + _FACTS)
    assert response.ok
    facts = response.json()
    assert tuple(facts["primary_m"]) == saved.receiver_set.primary.position_m
    assert facts["speakers_m"] == [list(saved.speakers[key].as_tuple()) for key in ("left", "right")]
    return saved


def _assert_drawn(page: Page, saved: Scheme) -> None:
    page.wait_for_function("""() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(true))))""")
    seat_x, seat_y = _centre(page, _SEAT)
    room = page.locator("#ss-plan rect.room")
    edge, top = (float(room.get_attribute(key) or "") for key in ("x", "y"))
    scale = float(room.get_attribute("width") or "") / 4
    assert ((seat_y - top) / scale, (seat_x - edge) / scale) == pytest.approx(saved.receiver_set.primary.position_m[:2])
    middles = [cast(float, speaker.evaluate("el => el.getBBox().x + el.getBBox().width / 2"))
               for speaker in page.locator(_SPEAKER).all()]
    assert len(middles) == 2
    assert seat_x == pytest.approx(sum(middles) / 2)


@pytest.mark.parametrize("offset", [False, True], ids=["centred", "legacy"])
@pytest.mark.parametrize(("action", "depth", "height", "speaker_x"), [
    ("#now-listen=2.4", 3.4, 1.2, 1.0),
    ("seat-drag", 3.7, 1.2, 1.0),
    ("speaker-drag", 3.7, 1.2, 1.5),
    ("#now-front=1.3", 3.5, 1.2, 1.3),
    ("#now-spacing=1.6", 3.2, 1.2, 1.0),
    ("#ear-height=1.3", 3.2, 1.3, 1.0),
    ('#posture [data-posture="listening"]', 3.2, 1.05, 1.0),
    ('#speaker-kind [data-kind="floorstanding"]', 3.2, 1.2, 1.0),
    ('#speaker-mount [data-mount="desk"]', 3.2, 1.2, 1.0),
], ids=["distance", "seat-drag", "speaker-drag", "front", "spacing", "ear", "mode", "kind", "mount"])
def test_persisted_placement_centres_the_seat(
    browser: Browser, tmp_path: Path, offset: bool, action: str, depth: float, height: float, speaker_x: float,
) -> None:
    data = _data(tmp_path)
    if not action.startswith("#speaker-mount"):
        _no_mode(data)
    path = data / "schemes" / f"{NAME}.json"
    if offset:
        _legacy_offset(path)
    before = path.read_bytes()
    with _serve(data, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        expect(page.locator(_SEAT)).to_be_visible()
        expect(page.locator('#speaker-kind [data-kind="bookshelf"]')).to_have_attribute("aria-pressed", "true")
        assert path.read_bytes() == before
        assert _show_and_read(page, url, path).receiver_set.primary.position_m[1] == (1.5 if offset else 2.0)
        with page.expect_response(lambda response: response.request.method == "PUT" and response.url.endswith(_SAVE)) as reply:
            _edit(page, action)
        assert reply.value.ok
        page.wait_for_function("window.pendingSaves() === null")
        saved = _show_and_read(page, url, path)
        _LOG.info("%s %s → PUT %s; seat %s; speakers %s", offset, action, reply.value.status,
                  saved.receiver_set.primary.position_m, {key: point.as_tuple() for key, point in saved.speakers.items()})
        assert saved.speakers["left"].x == pytest.approx(speaker_x)
        assert saved.receiver_set.primary.position_m == pytest.approx((depth, 2.0, height))
        surrounding, = [point for point in saved.receiver_set.points if point.role == "surrounding"]
        assert surrounding.position_m == pytest.approx((depth + 0.1, 2.0, height))
        _assert_drawn(page, saved)
        _clean(page, watched.page_errors + watched.console_errors)
        shots = os.environ.get("AOSR_1863_SHOT")
        if shots and offset and action == "#now-listen=2.4":
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=Path(shots))


@pytest.mark.parametrize("baseline", [False, True], ids=["candidate", "original"])
def test_using_search_result_centres_the_written_back_seat(browser: Browser, tmp_path: Path, baseline: bool) -> None:
    data = _no_mode(_data(tmp_path))
    path = data / "schemes" / f"{NAME}.json"
    before = path.read_bytes()
    if baseline:
        _legacy_offset(path)
    placed = _placed(data, 0.0 if baseline else 0.3)
    if baseline:
        path.write_bytes(before)  # 舊搜尋留著偏位原方案，頁面開的是後來已置中的方案。
    rows = _rows()
    row, = cast(list[Record], rows["rows"])
    if baseline:
        row["trial"] = None
    name = "baseline" if baseline else "0"
    replies = {
        "/api/search-jobs": {"jobs": [_job("j1")]},
        "/api/search-jobs/j1/placements": rows,
        f"/api/search-jobs/j1/placements/{name}": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed},
    }
    with _serve(data, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.goto(f"{url}/search-start?scheme={NAME}")
        assert _show_and_read(page, url, path).receiver_set.primary.position_m == (3.2, 2.0, 1.2)
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        with page.expect_response(lambda response: response.request.method == "PUT" and response.url.endswith(_SAVE)) as reply:
            go.click()
        assert reply.value.ok
        page.wait_for_url(lambda address: "step=03" in address)
        saved = _show_and_read(page, url, path)
        _LOG.info("use %s → PUT %s; seat %s; speakers %s", name, reply.value.status,
                  saved.receiver_set.primary.position_m, {key: point.as_tuple() for key, point in saved.speakers.items()})
        assert saved.speakers["left"].x == (1.0 if baseline else 1.3)
        assert saved.receiver_set.primary.position_m == pytest.approx((3.2, 2.0, 1.2))


def test_a_cloud_edit_keeps_an_old_seat_until_a_placement_edit(browser: Browser, tmp_path: Path) -> None:
    data = _no_mode(_data(tmp_path))
    path = data / "schemes" / f"{NAME}.json"
    _legacy_offset(path)
    with _serve(data, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}") as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        expect(page.locator("#cloud-message")).to_have_text("已存")
        page.wait_for_function("window.pendingSaves() === null")
        initial = _scheme(path)
        assert initial.receiver_set.primary.position_m == (3.2, 1.5, 1.2)
        on_tab(page, "#now-listen").fill("2.4")
        page.locator("#now-listen").press("Tab")
        page.wait_for_function("window.pendingSaves() === null")
        moved = _show_and_read(page, url, path)
        assert moved.receiver_set.primary.position_m == pytest.approx((3.4, 2.0, 1.2))
        for scheme, expected in [(initial, (2.1, 1.75)), (moved, (2.2, 2.0))]:
            cloud, = scheme.furniture or ()
            assert cloud.placement.model_dump()["bottom_center_m"][:2] == pytest.approx(expected)
        _clean(page, watched.page_errors + watched.console_errors)


def test_switching_symmetry_off_preserves_the_old_seat_lateral_position(browser: Browser, tmp_path: Path) -> None:
    data = _no_mode(_data(tmp_path))
    path = data / "schemes" / f"{NAME}.json"
    _legacy_offset(path)
    with _serve(data, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}") as watched:
        page = watched.page
        expect(page.locator(_SEAT)).to_be_visible()
        # 模擬 03 在另一個分頁存了關閉，02 尚未重讀。
        reply = page.request.put(f"{url}/api/designs/{NAME}", data={"scheme_id": NAME, "left_right_symmetry": "off"})
        assert reply.ok
        with page.expect_response(lambda response: response.request.method == "PUT" and response.url.endswith(_SAVE)) as saved:
            _edit(page, "#now-listen=2.4")
        assert saved.value.ok
        moved = _show_and_read(page, url, path)
        assert moved.receiver_set.primary.position_m == pytest.approx((3.4, 1.5, 1.2))
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_y_front_uses_the_speakers_midpoint_x_even_with_a_different_search_axis(
    browser: Browser, tmp_path: Path,
) -> None:
    data = _no_mode(_data(tmp_path))
    path = data / "schemes" / f"{NAME}.json"
    old = _scheme(path).model_dump(mode="json")
    old["speakers"]["left"] = {"x": 3.5, "y": 0.7, "z": 1.2}
    old["speakers"]["right"] = {"x": 1.5, "y": 0.7, "z": 1.2}
    for point, y in zip(old["receiver_set"]["points"], (2.9, 3.0), strict=True):
        point["position_m"] = (2.0, y, 1.2)
    path.write_text(Scheme.model_validate(old).model_dump_json(), encoding="utf-8")
    with _serve(data, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}") as watched:
        page = watched.page
        expect(page.locator("#now-listen")).to_have_value("2.2")
        assert page.locator("#front-wall").input_value() == "y0"
        page.locator("#more").evaluate("details => { details.open = true; }")
        axis = on_tab(page, "#axis-offset")
        axis.fill("0.4")
        axis.press("Tab")
        on_tab(page, "#now-listen")
        with page.expect_response(lambda response: response.request.method == "PUT" and response.url.endswith(_SAVE)) as reply:
            _edit(page, "#now-listen=2.4")
        assert reply.value.ok
        moved = _show_and_read(page, url, path)
        assert moved.receiver_set.primary.position_m == pytest.approx((2.5, 3.1, 1.2))
        _clean(page, watched.page_errors + watched.console_errors)


def _room_position(wall: str, depth: float, across: float, height: float) -> tuple[float, float, float]:
    return (depth, across, height) if wall == "x0" else (across, depth, height)


def _staggered(path: Path, wall: str, *, stagger: bool = True) -> None:
    """兩支喇叭前後差 1 m，沿牆相距 0.8 m。主位和周圍點同時偏 0.2 m。"""
    document = _scheme(path).model_dump(mode="json")
    room = document["scene"]["room_m"]
    if wall == "y0":
        room["Lx"], room["Ly"] = room["Ly"], room["Lx"]
    for key, depth, across in (("left", 1.0 if stagger else 1.5, 1.6), ("right", 2.0 if stagger else 1.5, 2.4)):
        document["speakers"][key] = dict(zip(("x", "y", "z"), _room_position(wall, depth, across, 1.2), strict=True))
    for point, depth in zip(document["receiver_set"]["points"], (3.7, 3.8), strict=True):
        point["position_m"] = _room_position(wall, depth, 1.8, 1.2)
    path.write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")


def _assert_seat_and_surrounding(saved: Scheme, wall: str, depth: float, across: float, height: float) -> None:
    assert saved.receiver_set.primary.position_m == pytest.approx(_room_position(wall, depth, across, height))
    surrounding, = [point for point in saved.receiver_set.points if point.role == "surrounding"]
    assert surrounding.position_m == pytest.approx(_room_position(wall, depth + 0.1, across, height))


@pytest.mark.parametrize("wall", ["x0", "y0"])
@pytest.mark.parametrize(("action", "depth", "height", "speaker_shift"), [
    ('#posture [data-posture="listening"]', 3.7, 1.05, 0.0),
    ('#speaker-kind [data-kind="floorstanding"]', 3.7, 1.2, 0.0),
    ('#speaker-mount [data-mount="desk"]', 3.7, 1.2, 0.0),
    ("#now-listen=2.4", 3.9, 1.2, 0.0),
    ("seat-drag", 4.2, 1.2, 0.0),
    ("speaker-drag", 4.2, 1.2, 0.5),
], ids=["mode", "kind", "mount", "distance", "seat-drag", "speaker-drag"])
def test_staggered_speakers_keep_depth_when_aligning_manual_edits(
    browser: Browser, tmp_path: Path, wall: str, action: str, depth: float, height: float, speaker_shift: float,
) -> None:
    data = _data(tmp_path)
    if not action.startswith("#speaker-mount"):
        _no_mode(data)
    path = data / "schemes" / f"{NAME}.json"
    _staggered(path, wall)
    with _serve(data, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", viewport_width=1440) as watched:
        page = watched.page
        expect(page.locator("#now-listen")).to_have_value("2.2")
        assert page.locator("#front-wall").input_value() == wall
        with page.expect_response(lambda response: response.request.method == "PUT" and response.url.endswith(_SAVE)) as reply:
            if action == "speaker-drag":
                x, y, scale = _grab_left(page)
                _drag(page, x, y, 0.0, 0.5 * scale)
            else:
                _edit(page, action)
        assert reply.value.ok
        page.wait_for_function("window.pendingSaves() === null")
        saved = _show_and_read(page, url, path)
        _LOG.info("%s %s → PUT %s，主位 %s", wall, action, reply.value.status, saved.receiver_set.primary.position_m)
        _assert_seat_and_surrounding(saved, wall, depth, 2.0, height)
        for key, before_depth, across in (("left", 1.0, 1.6), ("right", 2.0, 2.4)):
            speaker = saved.speakers[key]
            assert speaker.as_tuple()[:2] == pytest.approx(_room_position(wall, before_depth + speaker_shift, across, 0)[:2])
        _clean(page, watched.page_errors + watched.console_errors)


def test_speaker_kind_uses_the_selected_front_wall(browser: Browser, tmp_path: Path) -> None:
    data = _no_mode(_data(tmp_path))
    path = data / "schemes" / f"{NAME}.json"
    _staggered(path, "x0", stagger=False)
    with _serve(data, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}") as watched:
        page = watched.page
        expect(page.locator("#now-listen")).to_have_value("2.2")
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#front-wall").select_option("y0")
        kind = on_tab(page, '#speaker-kind [data-kind="floorstanding"]')
        with page.expect_response(lambda response: response.request.method == "PUT" and response.url.endswith(_SAVE)) as reply:
            kind.click()
        assert reply.value.ok
        saved = _show_and_read(page, url, path)
        assert saved.receiver_set.primary.position_m == pytest.approx((1.5, 1.8, 1.2))


@pytest.mark.parametrize("wall", ["x0", "y0"])
@pytest.mark.parametrize(("baseline", "symmetry", "stagger"), [
    (False, True, True), (True, True, True), (False, True, False), (True, False, True),
], ids=["candidate", "original", "offset-candidate", "asymmetric-original"])
def test_using_a_result_uses_its_own_front_wall(
    browser: Browser, tmp_path: Path, wall: str, baseline: bool, symmetry: bool, stagger: bool,
) -> None:
    data = _no_mode(_data(tmp_path))
    path = data / "schemes" / f"{NAME}.json"
    _staggered(path, wall, stagger=stagger)
    placed = _placed(data, 0.0) | {"front_wall": wall}
    _staggered(path, _WALL[wall])  # 現在的方案與歷史結果面向不同。
    rows = _rows()
    row, = cast(list[Record], rows["rows"])
    if baseline:
        row["trial"] = None
    label = "baseline" if baseline else "0"
    replies = {
        "/api/search-jobs": {"jobs": [_job("j1")]},
        "/api/search-jobs/j1/placements": rows,
        f"/api/search-jobs/j1/placements/{label}": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed},
    }
    with _serve(data, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        if not symmetry:
            response = page.request.put(f"{url}/api/designs/{NAME}", data={"scheme_id": NAME, "left_right_symmetry": "off"})
            assert response.ok
        _answer(page, url, replies, {})
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        assert page.locator("#front-wall").input_value() == _WALL[wall]
        with page.expect_response(lambda response: response.request.method == "PUT" and response.url.endswith(_SAVE)) as reply:
            go.click()
        assert reply.value.ok
        page.wait_for_url(lambda address: "step=03" in address)
        saved = _show_and_read(page, url, path)
        _LOG.info("%s 對稱 %s，歷史前牆 %s → PUT %s，主位 %s", label, symmetry, wall, reply.value.status,
                  saved.receiver_set.primary.position_m)
        _assert_seat_and_surrounding(saved, wall, 3.7, 2.0 if symmetry else 1.8, 1.2)
        for key, point in cast(dict[str, Record], placed["speakers"]).items():
            assert saved.speakers[key].as_tuple() == (point["x"], point["y"], point["z"])
