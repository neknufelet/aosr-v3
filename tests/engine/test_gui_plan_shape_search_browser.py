"""01「多角形」接搜房型：送切角範圍、顯示上限、採用第 N 間、候選圖（從 test_gui_plan_shape_browser 拆出，檔案行數上限）。"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Response, Route, expect

from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import show_view, wait_autosaved
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _reopen, _room, _save, _write
from tests.engine.test_gui_plan_shape_browser import _OUTLINE_METRES, _open_range, _set_pair
from tests.engine.test_gui_room_search import _cut_room_with_a_side_door


def test_invalid_plan_range_blocks_adopting_a_search_result(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    job = "plan-shape-search"
    row = {
        "trial": 0, "room_m": [7, 6, 3.2], "seat_from_front_m": 3, "principal_db": 1.0,
        "placed": {"room_m": {"Lx": 7, "Ly": 6, "Lz": 3.2}, "speakers": {}, "receivers": {}},
        "curves": [], "together": {"main": [], "seats": []},
    }
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        page.route("**/api/search-jobs", lambda route: route.fulfill(json={"jobs": [{
            "job_id": job, "scheme_id": ROOM, "created_at": 1, "stage_one": True,
            "search_id": "search", "state": "finished",
        }]}))
        page.route(f"**/api/search-jobs/{job}/rooms", lambda route: route.fulfill(json={"rooms": [row]}))
        page.route(f"**/api/search-jobs/{job}/rooms/*/adopt", lambda route: route.fulfill(json=row["placed"]))
        _reopen(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(1)
        expect(page.locator("#to-step-02")).to_have_text("用第 1 間，下一步")
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        page.locator("#plan-back-side-min").fill("")
        show_setup_tab(page, "materials")
        page.locator("#to-step-02").click()
        expect(page.locator("#setup-tab-room")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#plan-back-side-min")).to_be_focused()
        assert page.evaluate("location.pathname") == "/"
        _assert_quiet(watched)


def test_committing_a_range_that_contains_the_current_value_keeps_it(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        _set_pair(page, "back-side", "1", "1")
        _set_pair(page, "back-side", "0.5", "1.5")
        assert page.evaluate("scheme.scene.plan.back_left.along_side_m") == 1
        assert page.evaluate("scheme.scene.plan.back_right.along_side_m") == 1
        assert page.evaluate("window.planRanges()") == {"back_corner_side_m": {"low": 0.5, "high": 1.5}}
        _assert_quiet(watched)


def test_only_plan_ranges_start_a_search_and_send_the_six_engine_names(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        for key in ("side-front", "side-back", "front-end", "front-side", "back-end", "back-side"):
            _set_pair(page, key, "0.2", "0.4")
        go = page.locator("#room-search")
        expect(go).to_have_text("確認，開始搜房型")
        sent: list[object] = []

        def fake(route: Route) -> None:
            sent.append(json.loads(route.request.post_data or "null"))
            route.fulfill(status=409, content_type="application/json", body=json.dumps({"error": "考卷攔下：不真的開跑"}))

        page.route("**/room-search", fake)
        go.click()
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert sent == [{"room_range": {"plan": {
            "side_front_inset_m": {"low": 0.2, "high": 0.4},
            "side_back_inset_m": {"low": 0.2, "high": 0.4},
            "front_corner_end_m": {"low": 0.2, "high": 0.4},
            "front_corner_side_m": {"low": 0.2, "high": 0.4},
            "back_corner_end_m": {"low": 0.2, "high": 0.4},
            "back_corner_side_m": {"low": 0.2, "high": 0.4},
        }}, "budget": 150, "seat_rear_min_m": 1}]  # 座位離後牆至少的預設（#1414）
        assert watched.page_errors == []
        assert all("409" in text for text in watched.console_errors), watched.console_errors


def test_empty_plan_ranges_are_read_but_not_sent(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.evaluate("""() => { window.planRangeReads = 0; const original = window.planRanges;
            window.planRanges = () => { window.planRangeReads += 1; return original(); }; }""")
        page.locator("#room-max-Lx").fill("8.5")
        sent: list[object] = []

        def fake(route: Route) -> None:
            sent.append(json.loads(route.request.post_data or "null"))
            route.fulfill(status=409, content_type="application/json", body=json.dumps({"error": "考卷攔下：不真的開跑"}))

        page.route("**/room-search", fake)
        page.locator("#room-search").click()
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert sent == [{"room_range": {"Lx": {"low": 7, "high": 8.5}}, "budget": 150, "seat_rear_min_m": 1}]
        assert page.evaluate("window.planRangeReads") > 0
        assert watched.page_errors == []
        assert all("409" in text for text in watched.console_errors), watched.console_errors


def test_plan_caps_are_shown_after_the_search_starts(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        _set_pair(page, "side-front", "0.2", "0.4")
        page.route("**/room-search", lambda route: route.fulfill(json={"plan_caps": {
            "side_front_inset_m": 0.126, "front_corner_end_m": 0.5,
        }}))
        page.route("**/api/search-jobs", lambda route: route.fulfill(json={"jobs": []}))
        page.locator("#room-search").click()
        lines = page.locator("#room-search-plan-caps p")
        expect(lines).to_have_count(2)
        expect(lines.nth(0)).to_have_text("切角上限縮到 0.13 公尺，門才放得下")
        expect(lines.nth(1)).to_have_text("切角上限縮到 0.5 公尺，門才放得下")
        _assert_quiet(watched)


def _result_plan() -> dict[str, object]:
    return {
        "front_wall": "x0",
        "left": {"front_inset_m": 0.11, "back_inset_m": 0.22},
        "right": {"front_inset_m": 0.11, "back_inset_m": 0.22},
        **{corner: {"along_end_m": 0.33, "along_side_m": 0.44}
           for corner in ("front_left", "front_right")},
        **{corner: {"along_end_m": 0.55, "along_side_m": 0.66}
           for corner in ("back_left", "back_right")},
    }


def _check_adopted_plan(tmp_path: Path, browser: Browser, placed_plan: dict[str, object] | None) -> None:
    document = _room(ROOM)
    if placed_plan is None:
        cast(dict[str, object], document["scene"])["plan"] = _result_plan()
    _write(tmp_path, document)
    job = "plan-adopt-box" if placed_plan is None else "plan-adopt-polygon"
    row = {
        "trial": 0, "room_m": [7, 6, 3.2], "seat_from_front_m": 3, "principal_db": 1.0,
        "placed": {"room_m": {"Lx": 7, "Ly": 6, "Lz": 3.2}, "speakers": {}, "receivers": {},
                   "plan": placed_plan},
        "curves": [], "together": {"main": [], "seats": []},
    }
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        page.route("**/api/search-jobs", lambda route: route.fulfill(json={"jobs": [{
            "job_id": job, "scheme_id": ROOM, "created_at": 1, "stage_one": True,
            "search_id": "search", "state": "finished",
        }]}))
        page.route(f"**/api/search-jobs/{job}/rooms", lambda route: route.fulfill(json={"rooms": [row]}))
        page.route(f"**/api/search-jobs/{job}/rooms/*/adopt", lambda route: route.fulfill(json=row["placed"]))
        _reopen(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(1)
        show_setup_tab(page, "room")
        held: list[Route] = []

        def hold_save(route: Route) -> None:
            if route.request.method == "PUT":
                held.append(route)
            else:
                route.continue_()

        page.route(f"**/api/schemes/{ROOM}", hold_save)
        with page.expect_request(lambda request: request.method == "PUT" and request.url.endswith(f"/api/schemes/{ROOM}")):
            page.locator("#to-step-02").click()
        if placed_plan is None:
            assert page.evaluate("scheme.scene.plan ?? null") is None
            expect(page.locator("#room-box")).to_have_attribute("aria-pressed", "true")
        else:
            assert page.evaluate("scheme.scene.plan") == placed_plan
            expect(page.locator("#room-plan")).to_have_attribute("aria-pressed", "true")
        values = (("side-front", 0), ("side-back", 0), ("front-end", 0), ("front-side", 0),
                  ("back-end", 0), ("back-side", 0)) if placed_plan is None else (
                      ("side-front", 0.11), ("side-back", 0.22), ("front-end", 0.33),
                      ("front-side", 0.44), ("back-end", 0.55), ("back-side", 0.66))
        for key, value in values:
            for end in ("min", "max"):
                expect(page.locator(f"#plan-{key}-{end}")).to_have_value(str(value))
        assert len(held) == 1
        with page.expect_request(lambda request: "/search-start?" in request.url):
            held[0].continue_()
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert cast(dict[str, object], stored["scene"]).get("plan") == placed_plan
        _assert_quiet(watched)


def test_adopting_a_result_writes_back_its_plan_or_clears_it_for_a_rectangle(
        tmp_path: Path, browser: Browser) -> None:
    _check_adopted_plan(tmp_path / "polygon", browser, _result_plan())
    _check_adopted_plan(tmp_path / "rectangle", browser, None)


def test_redrawing_an_old_or_candidate_plan_does_not_write_back_slanted_wall_materials(
        tmp_path: Path, browser: Browser) -> None:
    """表單已換的斜牆材質，不被同一份舊圖重畫、或搜房型候選圖（別間房）的 corner_materials 蓋回去（sol 審 H6a 第三輪）。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "openings")
        page.get_by_label("加在哪面牆").select_option("y0")
        door = page.get_by_label("加哪一種").locator("option", has_text="門").first.get_attribute("value")
        assert door is not None
        page.get_by_label("加哪一種").select_option(door)
        page.locator("#initial-opening-add").click()
        page.wait_for_function("!inputBusy && zoneList('y0').some(zone => zone.area === 'rectangle')")
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        _set_pair(page, "back-end", "1", "1")
        _set_pair(page, "back-side", "1", "1")
        page.wait_for_function("scheme.scene.plan?.corner_materials?.back_left?.material !== undefined")
        chosen = {"kind": "constant_impedance", "impedance_pa_s_m": 23456}
        page.evaluate("material => { scheme.scene.plan.corner_materials.back_left.material = material; }", chosen)
        # 同一份舊圖重畫（例如視窗改大小）：照舊的 shownPlan 再畫一次。
        page.evaluate("drawShownPlan()")
        assert page.evaluate("scheme.scene.plan.corner_materials.back_left.material") == chosen
        # 搜房型候選圖：別間房的平面帶別的斜牆材質，畫在同一張 plan-xy 上。
        page.evaluate("""() => {
          const other = structuredClone(shownPlan);
          other.corner_materials = {back_left: {material: {kind: "constant_impedance", impedance_pa_s_m: 999}}};
          document.getElementById("plan-xy").dispatchEvent(new CustomEvent("plan-drawn", {bubbles: true, detail: {plan: other}}));
        }""")
        assert page.evaluate("scheme.scene.plan.corner_materials.back_left.material") == chosen
        _assert_quiet(watched)


def _moved_cut(document: dict[str, object], front_side: float, back_side: float,
               door_start: float, impedance: float) -> dict[str, object]:
    """同一間房只改切角；門與補滿區照引擎挪好的位置一起給，不在前端推算。"""
    moved = copy.deepcopy(document)
    scene = cast(dict[str, object], moved["scene"])
    plan = cast(dict[str, object], scene["plan"])
    for name in ("front_left", "front_right"):
        cast(dict[str, object], plan[name])["along_side_m"] = front_side
    for name in ("back_left", "back_right"):
        cast(dict[str, object], plan[name])["along_side_m"] = back_side
    plan["corner_materials"] = {name: {"material": {"kind": "constant_impedance", "impedance_pa_s_m": impedance}}
                                for name in ("front_left", "front_right", "back_left", "back_right")}
    zones = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])
    side = {zone["id"]: zone for zone in zones["y0"]}
    door_end = door_start + 0.9
    side["door"]["u_m"] = [door_start, door_end]
    side["left"]["u_m"] = [0.0, door_start]
    side["right"]["u_m"] = [door_end, cast(dict[str, float], scene["room_m"])["Lx"]]
    side["above"]["u_m"] = [door_start, door_end]
    return Scheme.model_validate(moved).model_dump(mode="json")


def _cut_row(document: dict[str, object], trial: int = 0) -> dict[str, object]:
    scene = cast(dict[str, object], document["scene"])
    room = cast(dict[str, float], scene["room_m"])
    points = cast(list[dict[str, object]], cast(dict[str, object], document["receiver_set"])["points"])
    return {
        "trial": trial, "room_m": [room["Lx"], room["Ly"], room["Lz"]],
        "seat_from_front_m": 3, "principal_db": 1.0,
        "placed": {
            "room_m": room, "speakers": document["speakers"],
            "primary_m": next(point["position_m"] for point in points if point["role"] == "primary"),
            "receivers": {point["receiver_id"]: point["position_m"] for point in points},
            "plan": scene["plan"], "surface_zones_by_wall": scene["surface_zones_by_wall"],
        },
        "curves": [], "together": {"main": [], "seats": []},
    }


def _show_fake_cut_rooms(page: Page, job: str, rows: list[dict[str, object]]) -> None:
    page.route("**/api/search-jobs", lambda route: route.fulfill(json={"jobs": [{
        "job_id": job, "scheme_id": ROOM, "created_at": 1, "stage_one": True,
        "search_id": "search", "state": "finished",
    }]}))
    page.route(f"**/api/search-jobs/{job}/rooms", lambda route: route.fulfill(json={"rooms": rows}))
    by_trial = {str(row["trial"]): row["placed"] for row in rows}
    page.route(f"**/api/search-jobs/{job}/rooms/*/adopt", lambda route: route.fulfill(
        json=by_trial[route.request.url.split("/rooms/")[1].split("/")[0]]))
    _reopen(page, ROOM)


def test_adopting_a_cut_result_keeps_the_engine_moved_door(tmp_path: Path, browser: Browser) -> None:
    """只搜切角、切到的側牆有門：採用候選房存檔後，存下的門 u_m 等於那一間引擎挪好的位置。"""
    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    moved = _moved_cut(original, front_side=1.0, back_side=0.8, door_start=2.0, impedance=34567)
    _write(tmp_path, original)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _show_fake_cut_rooms(page, "cut-door", [_cut_row(moved)])
        expect(page.locator("#room-search-list button")).to_have_count(1)
        with page.expect_request(lambda request: "/search-start?" in request.url):
            page.locator("#to-step-02").click()
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        scene = cast(dict[str, object], stored["scene"])
        zones = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])
        assert next(zone for zone in zones["y0"] if zone["id"] == "door")["u_m"] == [2.0, 2.9]
        assert scene["plan"] == cast(dict[str, object], moved["scene"])["plan"]
        _assert_quiet(watched)


def test_adopting_a_cut_result_ignores_an_unshown_form_preview_for_corner_materials(
        tmp_path: Path, browser: Browser) -> None:
    """候選圖顯示中表單的舊預覽先回來（沒畫出來），再按「用第 N 間」存檔，斜牆材質仍是那一間的。"""
    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    moved = _moved_cut(original, front_side=1.0, back_side=0.8, door_start=2.0, impedance=34567)
    _write(tmp_path, original)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _show_fake_cut_rooms(page, "cut-preview", [_cut_row(moved)])
        expect(page.locator("#room-search-list button")).to_have_count(1)
        page.wait_for_function("window.searchShownPlan() !== null")
        page.evaluate("""() => {
          shownPlan = structuredClone(shownPlan);
          shownPlan.corner_materials = {back_left: {material: {kind: "constant_impedance", impedance_pa_s_m: 999}}};
          drawShownPlan();
        }""")
        with page.expect_request(lambda request: "/search-start?" in request.url):
            page.locator("#to-step-02").click()
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        scene = cast(dict[str, object], stored["scene"])
        assert scene["plan"] == cast(dict[str, object], moved["scene"])["plan"]
        _assert_quiet(watched)


def test_reopening_restores_the_adopted_plan_not_just_the_same_room_size(tmp_path: Path, browser: Browser) -> None:
    """只搜切角（長寬高都相同）：採用第 2 間後重開 01，清單恢復選中第 2 間，不跳回第 1 間。"""
    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    first = _moved_cut(original, front_side=0.7, back_side=0.6, door_start=1.5, impedance=11111)
    second = _moved_cut(original, front_side=1.2, back_side=0.9, door_start=2.2, impedance=22222)
    _write(tmp_path, original)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _show_fake_cut_rooms(page, "cut-reopen", [_cut_row(first), _cut_row(second, trial=1)])
        rows = page.locator("#room-search-list button")
        expect(rows).to_have_count(2)
        rows.nth(1).click()
        page.locator("#to-step-02").click()
        page.wait_for_url(re.compile(r"/search-start\?"))
        page.goto(f"{base}/?scheme={ROOM}")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        page.wait_for_function("name => document.getElementById('save-id').value === name", arg=ROOM)
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        expect(rows).to_have_count(2)
        expect(rows.nth(1)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#to-step-02")).to_have_text("用第 2 間，下一步")
        _assert_quiet(watched)


def test_adopting_a_cut_result_fills_the_six_values_and_clears_plan_ranges(tmp_path: Path, browser: Browser) -> None:
    """採用切角候選房後，六格顯示那一間的固定值，sessionStorage 記的切角範圍清掉。"""
    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    moved = _moved_cut(original, front_side=1.0, back_side=0.8, door_start=2.0, impedance=34567)
    _write(tmp_path, original)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        _set_pair(page, "front-side", "0.4", "2")
        _set_pair(page, "back-side", "0.4", "1.5")
        assert page.evaluate(f"sessionStorage.getItem('plan-range:{ROOM}')") is not None
        assert page.evaluate("window.planRanges()") == {
            "front_corner_side_m": {"low": 0.4, "high": 2},
            "back_corner_side_m": {"low": 0.4, "high": 1.5},
        }
        _show_fake_cut_rooms(page, "cut-clear-range", [_cut_row(moved)])
        expect(page.locator("#room-search-list button")).to_have_count(1)
        show_setup_tab(page, "room")
        held: list[Route] = []

        def hold_save(route: Route) -> None:
            if route.request.method == "PUT":
                held.append(route)
            else:
                route.continue_()

        page.route(f"**/api/schemes/{ROOM}", hold_save)
        with page.expect_request(lambda request: request.method == "PUT" and request.url.endswith(f"/api/schemes/{ROOM}")):
            page.locator("#to-step-02").click()
        for key, value in (("side-front", "0"), ("side-back", "0"), ("front-end", "0.4"),
                           ("front-side", "1"), ("back-end", "0.4"), ("back-side", "0.8")):
            expect(page.locator(f"#plan-{key}-min")).to_have_value(value)
            expect(page.locator(f"#plan-{key}-max")).to_have_value(value)
        assert page.evaluate("window.planRanges()") == {}
        assert page.evaluate(f"sessionStorage.getItem('plan-range:{ROOM}')") is None
        assert len(held) == 1
        with page.expect_request(lambda request: "/search-start?" in request.url):
            held[0].continue_()
        _assert_quiet(watched)

def test_candidate_preview_uses_its_own_plan_openings_and_server_wall_segments(
        tmp_path: Path, browser: Browser) -> None:
    """審查第 4 條：候選圖用那一間自己的平面與門窗，牆段用伺服器給的對應（大內縮＋後切角時門仍畫在真的側牆上，不消失也不跑去切角邊）。"""
    from aosr.gui.room_search import placed as placed_row

    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    cand = copy.deepcopy(original)
    scene = cast(dict[str, object], cand["scene"])
    plan = cast(dict[str, object], scene["plan"])
    plan["left"] = {"front_inset_m": 1.2, "back_inset_m": 0.0}
    plan["right"] = {"front_inset_m": 1.2, "back_inset_m": 0.0}
    plan["front_left"] = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan["front_right"] = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan["back_left"] = {"along_end_m": 0.6, "along_side_m": 1.0}
    plan["back_right"] = {"along_end_m": 0.6, "along_side_m": 1.0}
    plan["corner_materials"] = {
        name: {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}}
        for name in ("back_left", "back_right")
    }
    zones = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])
    side = {zone["id"]: zone for zone in zones["y0"]}
    side["door"]["u_m"] = [2.2, 3.1]
    side["left"]["u_m"] = [0.0, 2.2]
    side["right"]["u_m"] = [3.1, 6.0]
    side["above"]["u_m"] = [2.2, 3.1]
    cand_doc = Scheme.model_validate(cand).model_dump(mode="json")
    row = {
        "trial": 0, "room_m": [6.0, 4.0, 3.0], "seat_from_front_m": 3.0, "principal_db": 1.0,
        "placed": placed_row(cand_doc), "curves": [], "together": {"main": [], "seats": []},
    }
    _write(tmp_path, original)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        _show_fake_cut_rooms(page, "cand-own-plan", [row])
        expect(page.locator("#room-search-list button")).to_have_count(1)
        page.wait_for_function("window.searchShownPlan() !== null")
        # 候選外框必須是候選自己的（前端內縮 1.2），不是表單原來的（前端內縮 0、前角 0.4）。
        outline = page.evaluate(_OUTLINE_METRES)
        assert any(abs(x) < 1e-3 and abs(y - 1.2) < 1e-3 for x, y in outline), outline
        # 候選的門必須畫在候選 y0 實際斜側牆上，沿 x 落在 2.2～3.1（不是表單的 1.0～1.9，也沒消失）。
        drawn = page.evaluate("""() => {
          const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map);
          const lines = svg.querySelectorAll('g[data-plan-opening][data-wall="y0"] polyline');
          if (!lines.length) return null;
          return lines[1].getAttribute('points').trim().split(/\\s+/).map(pair => {
            const [x, y] = pair.split(',').map(Number);
            return window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
          });
        }""")
        assert drawn is not None, "候選門不見了"
        assert drawn[0][0] == pytest.approx(2.2, abs=1e-3)
        assert drawn[1][0] == pytest.approx(3.1, abs=1e-3)
        # 候選 y0 牆段從 (0, 1.2) 連到 (6, 0)，y(x) = 1.2 * (1 - x / 6)。
        assert drawn[0][1] == pytest.approx(1.2 * (1.0 - 2.2 / 6.0), abs=1e-3)
        assert drawn[1][1] == pytest.approx(1.2 * (1.0 - 3.1 / 6.0), abs=1e-3)
        _assert_quiet(watched)


def test_adopt_reply_dropped_when_candidate_changes_in_flight(tmp_path: Path, browser: Browser) -> None:
    """第四輪第 1b 條：採用請求帶 scheme_id 與 job_id；回覆在途中換了候選 → 晚到回覆直接丟掉，不寫回也不跳頁。"""
    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    first = _moved_cut(original, front_side=0.7, back_side=0.6, door_start=1.5, impedance=11111)
    second = _moved_cut(original, front_side=1.2, back_side=0.9, door_start=2.2, impedance=22222)
    _write(tmp_path, original)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        job = "adopt-race"
        rows_data = [_cut_row(first, trial=0), _cut_row(second, trial=1)]
        page.route("**/api/search-jobs", lambda route: route.fulfill(json={"jobs": [{
            "job_id": job, "scheme_id": ROOM, "created_at": 1, "stage_one": True,
            "search_id": "search", "state": "finished",
        }]}))
        page.route(f"**/api/search-jobs/{job}/rooms", lambda route: route.fulfill(json={"rooms": rows_data}))
        held: list[tuple[Route, dict[str, object]]] = []

        def hold_adopt(route: Route) -> None:
            held.append((route, json.loads(route.request.post_data or "{}")))

        page.route(f"**/api/search-jobs/{job}/rooms/*/adopt", hold_adopt)
        _reopen(page, ROOM)
        buttons = page.locator("#room-search-list button")
        expect(buttons).to_have_count(2)

        # 選第 1 間點採用 → 攔下 /adopt 請求，驗證 body 帶 scheme_id 與 job_id。
        page.locator("#to-step-02").click()
        for _ in range(30):
            if held:
                break
            page.wait_for_timeout(100)
        assert len(held) == 1
        req_route, req_body = held[0]
        assert req_body.get("scheme_id") == ROOM
        assert req_body.get("job_id") == job

        # 在第 1 間的 /adopt 還沒回來前，使用者改點第 2 間！
        buttons.nth(1).click()
        expect(buttons.nth(1)).to_have_attribute("aria-pressed", "true")

        # 放行第 1 間的 /adopt 回覆：必須被丟掉，不改表單方案、不跳頁。
        req_route.fulfill(json=rows_data[0]["placed"])
        page.wait_for_timeout(200)
        assert page.evaluate("location.pathname") == "/"
        assert page.evaluate("scheme.scene.plan.front_left.along_side_m") == pytest.approx(0.4)
        _assert_quiet(watched)


def test_candidate_preview_identifies_openings_by_material_even_when_renamed(tmp_path: Path, browser: Browser) -> None:
    """第四輪第 4 條：候選圖門窗照材料種類（門／窗）認，不用表單代號對；原門叫 auto1、候選改叫 opening1 且新補滿叫 auto1 也畫對。"""
    from aosr.gui.room_search import placed as placed_row

    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    # 表單裡把門故意命名為 auto1（舊命名），補滿區用其他代號。
    orig_zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], original["scene"])["surface_zones_by_wall"])
    for zone in orig_zones["y0"]:
        if zone["id"] == "door":
            zone["id"] = "auto1"
    # 候選快照裡把門改名為 opening1（在 2.2–3.1），而 0.0–2.2 的新補滿區剛好叫 auto1！
    cand = copy.deepcopy(original)
    cand_zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], cand["scene"])["surface_zones_by_wall"])
    door_mat = next(z["material"] for z in cand_zones["y0"] if z["id"] == "auto1")
    fill_mat = next(z["material"] for z in cand_zones["y0"] if z["id"] == "left")
    cand_zones["y0"] = [
        {"area": "rectangle", "id": "opening1", "u_m": [2.2, 3.1], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 2.2], "v_m": [0.0, 3.0], "material": fill_mat},
        {"area": "rectangle", "id": "auto2", "u_m": [3.1, 6.0], "v_m": [0.0, 3.0], "material": fill_mat},
        {"area": "rectangle", "id": "auto3", "u_m": [2.2, 3.1], "v_m": [2.1, 3.0], "material": fill_mat},
    ]
    cand_doc = Scheme.model_validate(cand).model_dump(mode="json")
    row = {
        "trial": 0, "room_m": [6.0, 4.0, 3.0], "seat_from_front_m": 3.0, "principal_db": 1.0,
        "placed": placed_row(cand_doc), "curves": [], "together": {"main": [], "seats": []},
    }
    _write(tmp_path, Scheme.model_validate(original).model_dump(mode="json"))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        _show_fake_cut_rooms(page, "cand-renamed-door", [row])
        expect(page.locator("#room-search-list button")).to_have_count(1)
        page.wait_for_function("window.searchShownPlan() !== null")
        drawn = page.evaluate("""() => {
          const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map);
          const groups = [...svg.querySelectorAll('g[data-plan-opening][data-wall="y0"]')];
          return groups.map(g => {
            const lines = g.querySelectorAll('polyline');
            const pts = lines[1].getAttribute('points').trim().split(/\\s+/).map(pair => {
              const [x, y] = pair.split(',').map(Number);
              return window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
            });
            return {id: g.dataset.planOpening, count: lines.length, x0: pts[0][0], x1: pts[1][0]};
          });
        }""")
        assert len(drawn) == 1, f"y0 應只畫出 1 扇門，拿到 {drawn}"
        assert drawn[0]["x0"] == pytest.approx(2.2, abs=1e-3), f"誤把補滿區 auto1 畫成門：{drawn}"
        assert drawn[0]["x1"] == pytest.approx(3.1, abs=1e-3), f"誤把補滿區 auto1 畫成門：{drawn}"
        assert drawn[0]["count"] == 4, "應畫成門圖示（透明點擊線＋門框＋門扇＋弧線）"
        _assert_quiet(watched)


def _prepare_real_cut_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """建立真實磁碟上的搜房型細算工作（側牆有門、03 有貼層分區、自選斜牆材質、候選前角 1.5 m）。"""
    import shutil
    import time
    from aosr.config.frequency_axis import LowFrequencyAxis
    from aosr.reporting.stage_one_walls import OWN_WALLS_TEXT
    from aosr.search.store import refine_scheme_id
    from tests.engine.test_gui_room_search import _zoned_user_scheme
    from tests.engine.test_gui_room_search_adopt import JOB_ID, _cut_candidate
    from tests.engine.test_stage_one_shortlist import _finished

    data_dir = tmp_path / "data"
    user_doc = _zoned_user_scheme(with_plan=True).model_dump(mode="json")
    user_doc["scheme_id"] = ROOM
    candidate = _cut_candidate(Scheme.model_validate(user_doc), front_side=1.5, back_side=0.6)

    store = _finished(tmp_path / "work", monkeypatch, budget=3, top_n=1)
    refine_raw = json.loads((store.path / "stage_one_refine.json").read_bytes())
    trial = int(refine_raw["results"][0]["trial_number"])
    store.scheme_path_for(store.candidate_path(trial)).write_text(candidate.model_dump_json(), encoding="utf-8")
    refined_scheme = Scheme.model_validate(candidate.model_dump(mode="json") | {
        "scene": candidate.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.VERIFICATION}).model_dump(mode="json"),
        "scheme_id": refine_scheme_id(store.search_id, trial),
    })
    refine_path = store.refine_result_path(trial)
    result_doc = json.loads(refine_path.read_bytes())
    result_doc["scheme"] = refined_scheme.model_dump(mode="json")
    result_doc["wall_assumption_text"] = OWN_WALLS_TEXT
    refine_path.write_text(json.dumps(result_doc), encoding="utf-8")
    refine_raw["comparison_identity"] = None
    (store.path / "stage_one_refine.json").write_text(json.dumps(refine_raw), encoding="utf-8")

    ear = store.settings.layout.ear_height_m
    pts = user_doc["receiver_set"]["points"]
    lift = ear - next(p for p in pts if p["role"] == "primary")["position_m"][2]
    for p in pts:
        p["position_m"][2] += lift
    _write(data_dir, Scheme.model_validate(user_doc).model_dump(mode="json"))

    target = data_dir / "searches" / store.path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(store.path), str(target))
    job_dir = data_dir / "search-jobs" / JOB_ID
    (job_dir / "steps").mkdir(parents=True, exist_ok=True)
    (job_dir / "job.json").write_text(json.dumps({
        "schema_version": "aosr.gui.search_job.v1", "job_id": JOB_ID, "scheme_id": ROOM,
        "created_at": time.time(), "stage_one": True, "steps": [],
    }), encoding="utf-8")
    (job_dir / "search.id").write_text(store.path.name + "\n", encoding="utf-8")
    return data_dir


def test_adopt_real_route_in_browser_keeps_03_zones_and_layers(
    tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    """真瀏覽器走正式 /adopt 路由（不假冒回覆）：採用切角候選存檔後，03 帶貼層分區、代號、門新位置與自選斜牆材質都在。"""
    data_dir = _prepare_real_cut_job(tmp_path, monkeypatch)
    with _serve(data_dir) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(1)
        with page.expect_request(lambda req: "/search-start?" in req.url):
            page.locator("#to-step-02").click()
        stored = json.loads((data_dir / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        y0 = {z["id"]: z for z in stored["scene"]["surface_zones_by_wall"]["y0"] if z.get("area") == "rectangle"}
        assert y0["door"]["u_m"] == pytest.approx([1.5, 2.4])
        assert y0["panel_side"]["u_m"] == pytest.approx([2.6, 4.0])
        assert y0["panel_side"]["material"]["kind"] == "mounted_on_wall"
        assert stored["scene"]["plan"]["corner_materials"]["back_left"]["material"] == {
            "kind": "constant_impedance", "impedance_pa_s_m": 54321.0
        }
        _assert_quiet(watched)


def _write_custom_opening_candidate_row(tmp_path: Path) -> dict[str, object]:
    """寫入含自製 rigid 門與 zone_wall 窗的使用者材料庫，並回傳候選預覽列。"""
    from aosr.gui.material_editor import user_library_path
    from aosr.gui.room_search import placed as placed_row
    from aosr.materials.construction_models import AirLayer, BoardLayer
    from aosr.materials.library import ConstructionEntry

    custom_door = ConstructionEntry(
        id="custom_door_c1", label="自製隔音門", provenance="model", source="測試自製門", kind="construction",
        layers=(BoardLayer(kind="board", thickness_m=0.04, surface_mass_kg_m2=28.0, resistance_pa_s_m=20.0),
                AirLayer(kind="air", thickness_m=0.05)),
        backing="rigid", product=True, placement="door_window",
    )
    custom_window = ConstructionEntry(
        id="custom_win_c1", label="自製氣密窗", provenance="model", source="測試自製窗", kind="construction",
        layers=(BoardLayer(kind="board", thickness_m=0.012, surface_mass_kg_m2=15.0, resistance_pa_s_m=15.0),
                AirLayer(kind="air", thickness_m=0.03)),
        backing="zone_wall", product=True, placement="door_window",
    )
    lib_path = user_library_path(tmp_path)
    lib_path.parent.mkdir(parents=True, exist_ok=True)
    lib_path.write_text(json.dumps({
        "schema_version": "aosr.material_library.v1",
        "materials": [custom_door.model_dump(mode="json"), custom_window.model_dump(mode="json")],
    }), encoding="utf-8")

    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    cand = copy.deepcopy(original)
    cand_zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], cand["scene"])["surface_zones_by_wall"])
    fill_mat = next(z["material"] for z in cand_zones["y0"] if z["id"] == "left")
    door_mat = custom_door.preview_assembly().model_dump(mode="json")
    win_mat: dict[str, object] = {
        "kind": "mounted_on_wall",
        "layers": [layer.model_dump(mode="json") for layer in custom_window.layers],
        "wall": fill_mat,
    }
    cand_zones["y0"] = [
        {"area": "rectangle", "id": "opening1", "u_m": [1.2, 2.1], "v_m": [0.0, 2.1], "material": door_mat},
        {"area": "rectangle", "id": "opening2", "u_m": [3.2, 4.4], "v_m": [1.0, 2.2], "material": win_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 1.2], "v_m": [0.0, 3.0], "material": fill_mat},
        {"area": "rectangle", "id": "auto2", "u_m": [2.1, 3.2], "v_m": [0.0, 3.0], "material": fill_mat},
        {"area": "rectangle", "id": "auto3", "u_m": [4.4, 6.0], "v_m": [0.0, 3.0], "material": fill_mat},
        {"area": "rectangle", "id": "auto4", "u_m": [1.2, 2.1], "v_m": [2.1, 3.0], "material": fill_mat},
        {"area": "rectangle", "id": "auto5", "u_m": [3.2, 4.4], "v_m": [0.0, 1.0], "material": fill_mat},
        {"area": "rectangle", "id": "auto6", "u_m": [3.2, 4.4], "v_m": [2.2, 3.0], "material": fill_mat},
    ]
    cand_doc = Scheme.model_validate(cand).model_dump(mode="json")
    _write(tmp_path, Scheme.model_validate(original).model_dump(mode="json"))
    return {
        "trial": 0, "room_m": [6.0, 4.0, 3.0], "seat_from_front_m": 3.0, "principal_db": 1.0,
        "placed": placed_row(cand_doc), "curves": [], "together": {"main": [], "seats": []},
    }


def test_candidate_preview_draws_custom_construction_door_and_window(tmp_path: Path, browser: Browser) -> None:
    """考卷 ③ 前端：材料設計器存的 construction 自製門窗（rigid 門與 zone_wall 窗）在候選圖上都畫得出來。"""
    row = _write_custom_opening_candidate_row(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        _show_fake_cut_rooms(page, "cand-construction-openings", [row])
        expect(page.locator("#room-search-list button")).to_have_count(1)
        page.wait_for_function("window.searchShownPlan() !== null")
        drawn = page.evaluate("""() => {
          const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map);
          return [...svg.querySelectorAll('g[data-plan-opening][data-wall="y0"]')].map(g => {
            const lines = g.querySelectorAll('polyline');
            const pts = lines[0].getAttribute('points').trim().split(/\\s+/).map(pair => {
              const [x, y] = pair.split(',').map(Number);
              return window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
            });
            return {id: g.dataset.planOpening, count: lines.length, x0: pts[0][0], x1: pts[1][0]};
          });
        }""")
        by_id = {item["id"]: item for item in drawn}
        assert set(by_id) == {"opening1", "opening2"}, f"自製 construction 門窗漏畫：{drawn}"
        assert by_id["opening1"]["x0"] == pytest.approx(1.2, abs=1e-3)
        assert by_id["opening1"]["x1"] == pytest.approx(2.1, abs=1e-3)
        assert by_id["opening1"]["count"] == 4  # 門圖示
        assert by_id["opening2"]["x0"] == pytest.approx(3.2, abs=1e-3)
        assert by_id["opening2"]["x1"] == pytest.approx(4.4, abs=1e-3)
        assert by_id["opening2"]["count"] == 5  # 窗圖示
        _assert_quiet(watched)


def _prepare_draggable_cut_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """準備可手拖門或加門窗的正式切角搜尋資料目錄（panel_side 上緣對齊門高 2.1 m，避免 0.1 m 窄縫）。"""
    from aosr.physics.zone_fill import Box, fill_wall

    data_dir = _prepare_real_cut_job(tmp_path, monkeypatch)
    scheme_path = data_dir / "schemes" / f"{ROOM}.json"
    sdoc = json.loads(scheme_path.read_text(encoding="utf-8"))
    y0_orig = sdoc["scene"]["surface_zones_by_wall"]["y0"]
    door_mat = next(z["material"] for z in y0_orig if z["id"] == "door")
    panel_mat = next(z["material"] for z in y0_orig if z["id"] == "panel_side")
    fill_mat = next(z["material"] for z in y0_orig if str(z["id"]).startswith("auto"))
    filled = fill_wall("y0", 6.0, 3.0, [Box("door", (1.0, 1.9), (0.0, 2.1)), Box("panel_side", (2.6, 4.0), (0.5, 2.1))],
                       min_side_m=0.0)
    mats = {"door": door_mat, "panel_side": panel_mat}
    sdoc["scene"]["surface_zones_by_wall"]["y0"] = [
        {"area": "rectangle", "id": b.id, "u_m": list(b.u_m), "v_m": list(b.v_m), "material": mats.get(b.id, fill_mat)}
        for b in filled.zones
    ]
    scheme_path.write_text(json.dumps(sdoc), encoding="utf-8")
    return data_dir


def _hold_route(page: Page, pattern: str) -> list[Route]:
    held: list[Route] = []
    page.route(pattern, lambda route: held.append(route))
    return held


def _wait_held(page: Page, held: list[Route]) -> Route:
    for _ in range(30):
        if held:
            break
        page.wait_for_timeout(100)
    assert len(held) == 1
    return held[0]


def _drag_opening_horizontal(page: Page, wall: str, opening_id: str, delta_m: float) -> None:
    start_pt, end_pt = page.evaluate("""([wallId, itemId, delta]) => {
      const svg = document.getElementById('opening-wall'), wallEl = svg.querySelector('rect[data-wall]');
      const [w, h] = window.elevationGeometry.wallSize(wallEl.dataset.wall);
      const x0 = Number(wallEl.getAttribute('x')), y0 = Number(wallEl.getAttribute('y'));
      const scale = Number(wallEl.getAttribute('width')) / w;
      const pt = (a, b) => {
        const p = new DOMPoint(x0 + a * scale, y0 + (h - b) * scale).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
      };
      const item = initialOpenings.items(wallId).find(it => it.id === itemId);
      const midA = item.place.left + item.place.width / 2, midB = item.place.bottom + item.place.height / 2;
      return [pt(midA, midB), pt(midA + delta, midB)];
    }""", [wall, opening_id, delta_m])
    with page.expect_response(lambda r: r.url.endswith("/api/zone-cut") and r.status == 200):
        page.mouse.move(start_pt[0], start_pt[1])
        page.mouse.down()
        page.mouse.move(end_pt[0], end_pt[1], steps=5)
        page.mouse.up()


def test_adopt_reply_dropped_when_user_drags_door_in_flight(
    tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    """考卷 ④（1b）：等採用回覆期間在 01 手拖門 → 採用回覆被丟掉，手拖的新位置留著、不跳頁。"""
    data_dir = _prepare_draggable_cut_job(tmp_path, monkeypatch)
    with _serve(data_dir) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(1)
        held_adopt = _hold_route(page, "**/api/search-jobs/*/rooms/*/adopt")

        page.locator("#to-step-02").click()
        adopt_route = _wait_held(page, held_adopt)

        show_setup_tab(page, "openings")
        page.locator("#view-opening-wall").click()
        page.locator("#opening-wall-y0").click()
        expect(page.locator('#opening-wall g[data-opening="door"] rect')).to_be_visible()
        _drag_opening_horizontal(page, "y0", "door", 0.5)
        page.wait_for_function("scheme.scene.surface_zones_by_wall.y0.find(z => z.id === 'door').u_m[0] !== 1.0")
        dragged_u = page.evaluate("scheme.scene.surface_zones_by_wall.y0.find(z => z.id === 'door').u_m")
        assert dragged_u == pytest.approx([0.5, 1.4])

        with page.expect_response(lambda r: "/adopt" in r.url) as adopt_reply:
            adopt_route.continue_()
        assert adopt_reply.value.status == 200
        page.wait_for_timeout(250)
        assert page.evaluate("location.pathname") == "/"
        final_u = page.evaluate("scheme.scene.surface_zones_by_wall.y0.find(z => z.id === 'door').u_m")
        assert final_u == pytest.approx(dragged_u), f"遲到的採用回覆覆蓋了手拖的門：手拖 {dragged_u} → 變成 {final_u}"
        _assert_quiet(watched)


def test_adopt_reply_dropped_when_user_adds_opening_in_flight(
    tmp_path: Path, browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    """考卷 D（1b）：按「加一個」後立刻收到採用回覆（切牆尚未回來）→ 採用回覆被丟掉、新加的門窗留著且不跳頁。"""
    data_dir = _prepare_draggable_cut_job(tmp_path, monkeypatch)
    with _serve(data_dir) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(page.locator("#room-search-list button")).to_have_count(1)
        held_adopt = _hold_route(page, "**/api/search-jobs/*/rooms/*/adopt")
        held_cut = _hold_route(page, "**/api/zone-cut")

        page.locator("#to-step-02").click()
        adopt_route = _wait_held(page, held_adopt)

        show_setup_tab(page, "openings")
        page.locator("#initial-opening-add").click()
        cut_route = _wait_held(page, held_cut)

        # 切牆回覆還在路上，採用回覆先到：因為一按「加一個」就先加編輯版次，採用回覆必須被丟掉。
        with page.expect_response(lambda r: "/adopt" in r.url) as adopt_reply:
            adopt_route.continue_()
        assert adopt_reply.value.status == 200
        page.wait_for_timeout(200)

        with page.expect_response(lambda r: r.url.endswith("/api/zone-cut")) as cut_reply:
            cut_route.continue_()
        assert cut_reply.value.status == 200
        page.wait_for_function("initialOpenings.items(initialOpenings.wall()).length >= 1")
        page.wait_for_timeout(200)
        assert page.evaluate("location.pathname") == "/"
        total_openings = page.evaluate(
            "['x0','xL','y0','yL'].reduce((acc, w) => acc + initialOpenings.items(w).length, 0)"
        )
        assert total_openings == 2
        assert page.evaluate("scheme.scene.surface_zones_by_wall.y0.find(z => z.id === 'door').u_m") == pytest.approx(
            [1.0, 1.9]
        )
        _assert_quiet(watched)


def test_plan_preview_sends_zone_design_and_saves_general_base_corner_material(
    tmp_path: Path, browser: Browser
) -> None:
    """考卷 C2（瀏覽器）：left／right 是一般底材、唯一 auto1 是 03 取代原牆 → 01 切角預覽寫回一般底材、存檔落盤也是。"""
    from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design

    base_mat: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    replaced_mat: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 7777.0}
    doc = _room(ROOM)
    scene = cast(dict[str, object], doc["scene"])
    scene.pop("impedance_pa_s_per_m_by_wall", None)
    room_m = cast(dict[str, float], scene["room_m"])
    lx, lz = room_m["Lx"], room_m["Lz"]
    zones: dict[str, list[dict[str, object]]] = {
        wall: [{"area": "whole_wall", "material": base_mat}] for wall in ("floor", "ceiling", "x0", "xL", "yL")
    }
    zones["y0"] = [
        {"area": "rectangle", "id": "left", "u_m": [0.0, 2.0], "v_m": [0.0, lz], "material": base_mat},
        {"area": "rectangle", "id": "auto1", "u_m": [2.0, 4.0], "v_m": [0.0, lz], "material": replaced_mat},
        {"area": "rectangle", "id": "right", "u_m": [4.0, lx], "v_m": [0.0, lz], "material": base_mat},
    ]
    scene["surface_zones_by_wall"] = zones
    scheme = Scheme.model_validate(doc)
    _write(tmp_path, scheme.model_dump(mode="json"))
    design = DesignSettings(
        scheme_id=ROOM,
        zones={"y0": {"auto1": ZoneDesign(mode="fixed", replaced_entry="concrete_100")}},
    )
    (tmp_path / "designs").mkdir(parents=True, exist_ok=True)
    write_design(tmp_path, design, scheme)

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        with page.expect_response(lambda r: r.url.endswith("/api/plan") and r.status == 200):
            _set_pair(page, "back-end", "0.6", "0.6")
        with page.expect_response(lambda r: r.url.endswith("/api/plan") and r.status == 200):
            _set_pair(page, "back-side", "0.6", "0.6")
        page.wait_for_function("Boolean(scheme.scene.plan?.corner_materials?.back_left)")
        preview_mat = page.evaluate("scheme.scene.plan.corner_materials.back_left.material")
        assert preview_mat == base_mat, f"預覽寫回錯誤斜牆材質：{preview_mat}"
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        saved_mat = stored["scene"]["plan"]["corner_materials"]["back_left"]["material"]
        assert saved_mat == base_mat, f"存檔落盤錯誤斜牆材質：{saved_mat}"
        _assert_quiet(watched)
