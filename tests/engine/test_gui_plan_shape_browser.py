"""01「多角形」：六個切角格寫進方案，平面圖走現有 /api/plan 重畫。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from tests.engine._input_page_steps import show_view, wait_autosaved
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _reopen, _room, _save, _write


def _check_fields(page: Page) -> None:
    for key in ("side-front", "side-back", "front-end", "front-side", "back-end", "back-side"):
        for end in ("min", "max"):
            expect(page.locator(f"#plan-{key}-{end}")).to_have_attribute("step", "0.1")
    assert page.evaluate("window.planRanges()") == {}


def test_plan_shape_saves_symmetric_back_corners_and_box_clears_plan(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        box, polygon = page.locator("#room-box"), page.locator("#room-plan")
        expect(box).to_have_attribute("aria-pressed", "true")
        expect(polygon).to_have_text("多角形")
        expect(polygon).to_be_enabled()

        polygon.click()
        expect(polygon).to_have_attribute("aria-pressed", "true")
        expect(box).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#room-upload")).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#fact-room")).to_be_visible()
        expect(page.locator("#plan-shape")).to_be_visible()
        expect(page.locator("#plan-shape .plan-shape-row")).to_have_count(6)
        expect(page.locator("#plan-xy polygon.plan-outline")).to_have_attribute("points", re.compile(r"^\S+ \S+ \S+ \S+$"))
        expect(page.locator("#room-model-setup")).to_be_hidden()
        expect(page.locator("body")).not_to_have_attribute("data-custom-room", "")
        page.locator("#room-upload").click()
        expect(page.locator("body")).to_have_attribute("data-custom-room", "")
        expect(page.locator("#fact-room")).to_be_hidden()
        polygon.click()
        expect(polygon).to_have_attribute("aria-pressed", "true")
        expect(page.locator("body")).not_to_have_attribute("data-custom-room", "")
        expect(page.locator("#fact-room")).to_be_visible()
        expect(page.locator("#plan-shape")).to_be_visible()
        _check_fields(page)

        for key in ("back-end", "back-side"):
            page.locator(f"#plan-{key}-min").fill("1.0")
            page.locator(f"#plan-{key}-max").fill("1.0")
        page.locator("#plan-back-side-max").blur()  # 改定才重畫；打字途中不動方案
        expect(page.locator("#plan-xy polygon.plan-outline")).to_have_attribute(
            "points", re.compile(r"^\S+ \S+ \S+ \S+ \S+ \S+$"))
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        plan = cast(dict[str, object], cast(dict[str, object], stored["scene"])["plan"])
        assert plan["front_wall"] == "x0"
        assert plan["back_left"] == {"along_end_m": 1.0, "along_side_m": 1.0}
        assert plan["back_right"] == {"along_end_m": 1.0, "along_side_m": 1.0}
        page.locator("#plan-back-side-min").fill("0.5")
        assert page.evaluate("window.planRanges()") == {"back_corner_side_m": {"low": 0.5, "high": 1.0}}

        box.click()
        expect(box).to_have_attribute("aria-pressed", "true")
        expect(polygon).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#plan-shape")).to_be_hidden()
        assert page.evaluate("scheme.scene.plan ?? null") is None
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert "plan" not in cast(dict[str, object], stored["scene"])
        _assert_quiet(watched)


def _set_pair(page: Page, key: str, low: str, high: str) -> None:
    page.locator(f"#plan-{key}-min").fill(low)
    page.locator(f"#plan-{key}-max").fill(high)
    page.locator(f"#plan-{key}-max").blur()


def test_zero_plan_is_omitted_and_custom_hides_but_keeps_the_six_values(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        expect(page.locator("#room-plan")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#plan-shape")).to_be_visible()
        assert page.evaluate("scheme.scene.plan ?? null") is None

        for key in ("front-end", "front-side", "back-end", "back-side"):
            _set_pair(page, key, "1", "1")
        expect(page.locator("#plan-xy polygon.plan-outline")).to_have_attribute(
            "points", re.compile(r"^(?:\S+ ){7}\S+$"))
        before = page.evaluate("structuredClone(scheme.scene.plan)")
        page.locator("#room-upload").click()
        expect(page.locator("#plan-shape")).to_be_hidden()
        expect(page.locator("#plan-back-side-min")).to_have_value("1")
        page.evaluate("""() => { const box = document.getElementById('plan-back-side-min'); box.value = '0.2';
            box.dispatchEvent(new Event('input', {bubbles: true})); box.dispatchEvent(new Event('change', {bubbles: true})); }""")
        assert page.evaluate("scheme.scene.plan") == before
        page.locator("#room-plan").click()
        expect(page.locator("#plan-shape")).to_be_visible()
        expect(page.locator("#plan-back-side-min")).to_have_value("1")
        expect(page.locator("#plan-back-side-max")).to_have_value("1")

        for key in ("side-front", "side-back", "front-end", "front-side", "back-end", "back-side"):
            _set_pair(page, key, "0", "0")
        assert page.evaluate("scheme.scene.plan ?? null") is None
        expect(page.locator("#room-plan")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#plan-shape")).to_be_visible()
        _assert_quiet(watched)


def test_plan_ranges_keep_the_current_value_and_survive_a_new_scheme_object(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        _set_pair(page, "back-side", "1", "1")
        page.locator("#plan-back-side-min").fill("0.5")
        assert page.evaluate("scheme.scene.plan.back_left.along_side_m") == 1
        assert page.evaluate("window.planRanges()") == {"back_corner_side_m": {"low": 0.5, "high": 1}}
        show_setup_tab(page, "materials")
        floor_before = page.evaluate("zoneList('floor')[0].material")
        page.locator('#initial-materials .initial-row[data-group="floor"]').click()
        page.locator('#initial-materials .initial-pick button:not([aria-pressed="true"])').first.click()
        wait_autosaved(page)
        floor_chosen = page.evaluate("zoneList('floor')[0].material")
        assert floor_chosen != floor_before
        expect(page.locator("#plan-back-side-min")).to_have_value("0.5")
        expect(page.locator("#plan-back-side-max")).to_have_value("1")
        assert page.evaluate("window.planRanges()") == {"back_corner_side_m": {"low": 0.5, "high": 1}}
        assert page.evaluate(f"JSON.parse(sessionStorage.getItem('plan-range:{ROOM}')).back_side") == {"low": 0.5, "high": 1}
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        floor_zones = cast(dict[str, list[dict[str, object]]],
                           cast(dict[str, object], stored["scene"])["surface_zones_by_wall"])["floor"]
        assert floor_zones[0]["material"] == floor_chosen
        assert cast(dict[str, object], cast(dict[str, object], stored["scene"])["plan"])["back_left"] == {
            "along_end_m": 0, "along_side_m": 1}
        show_setup_tab(page, "room")

        _set_pair(page, "back-side", "1.2", "1.5")
        assert page.evaluate("scheme.scene.plan.back_left.along_side_m") == 1.2
        page.locator("#plan-back-side-min").fill("")
        expect(page.locator("#plan-back-side-min")).to_have_attribute("aria-invalid", "")
        expect(page.locator("#plan-range-state")).to_be_visible()
        assert page.evaluate("scheme.scene.plan.back_left.along_side_m") == 1.2
        _assert_quiet(watched)


def test_cut_corner_with_a_partitioned_side_wall_saves_its_initial_material(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        side_material = page.evaluate("zoneList('y0')[0].material")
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
        assert page.evaluate("scheme.scene.plan.corner_materials.back_left.material") == side_material
        assert page.evaluate("scheme.scene.plan.corner_materials.back_right ?? null") is None
        _set_pair(page, "back-side", "0", "0")
        page.wait_for_function("!scheme.scene.plan.corner_materials?.back_left")
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        plan = cast(dict[str, object], cast(dict[str, object], stored["scene"])["plan"])
        assert "back_left" not in cast(dict[str, object], plan.get("corner_materials", {}))
        _set_pair(page, "back-side", "1", "1")
        page.wait_for_function("scheme.scene.plan?.corner_materials?.back_left?.material !== undefined")
        chosen = {"kind": "constant_impedance", "impedance_pa_s_m": 12345}
        page.evaluate("material => { scheme.scene.plan.corner_materials.back_left.material = material; }", chosen)
        _set_pair(page, "back-end", "1.1", "1.1")
        assert page.evaluate("scheme.scene.plan.corner_materials.back_left.material") == chosen
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        plan = cast(dict[str, object], cast(dict[str, object], stored["scene"])["plan"])
        assert cast(dict[str, object], cast(dict[str, object], plan["corner_materials"])["back_left"])["material"] == chosen
        _assert_quiet(watched)


def test_asymmetric_plan_disables_all_six_rows_and_saving_keeps_it(tmp_path: Path, browser: Browser) -> None:
    document = _room(ROOM)
    plan = {
        "front_wall": "x0",
        "left": {"front_inset_m": 0, "back_inset_m": 0},
        "right": {"front_inset_m": 0.4, "back_inset_m": 0},
        **{corner: {"along_end_m": 0, "along_side_m": 0}
           for corner in ("front_left", "front_right", "back_left", "back_right")},
    }
    cast(dict[str, object], document["scene"])["plan"] = plan
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.evaluate("name => sessionStorage.setItem(`plan-selected:${name}`, '0')", ROOM)
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        expect(page.locator("#room-plan")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#plan-shape input")).to_have_count(12)
        for box in page.locator("#plan-shape input").all():
            expect(box).to_be_disabled()
        expect(page.locator("#plan-range-state")).to_have_text("這個房間的平面左右不對稱，在這裡改不了")
        page.locator("#room-box").click()
        expect(page.locator("#plan-range-state")).to_have_text("這個房間的平面左右不對稱，要改成長方形請先把兩邊改成一樣")
        expect(page.locator("#room-box")).to_be_enabled()
        expect(page.locator("#room-plan")).to_be_enabled()
        expect(page.locator("#room-plan")).to_have_attribute("aria-pressed", "true")
        assert page.evaluate("scheme.scene.plan") == plan
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert cast(dict[str, object], stored["scene"])["plan"] == plan
        _assert_quiet(watched)


def test_zero_polygon_is_still_selected_after_save_as_renames_it(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    copied = f"{ROOM}-2"
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        assert page.evaluate("scheme.scene.plan ?? null") is None
        # 算過的方案一改就走真正的那一秒自動另存，不直接呼叫 save_copy()/storeSchemeAs()。
        page.evaluate("name => { finishedNames.add(name); markStale(); }", ROOM)
        page.wait_for_function("name => openedId === name", arg=copied)
        wait_autosaved(page)
        expect(page.locator("#room-plan")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#room-box")).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#plan-shape")).to_be_visible()
        assert page.evaluate("scheme.scene.plan ?? null") is None
        stored = json.loads((tmp_path / "schemes" / f"{copied}.json").read_text(encoding="utf-8"))
        assert "plan" not in cast(dict[str, object], stored["scene"])
        _assert_quiet(watched)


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
