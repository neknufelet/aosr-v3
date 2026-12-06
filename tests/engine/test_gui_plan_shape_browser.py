"""01「多角形」：六個切角格寫進方案，平面圖走現有 /api/plan 重畫。"""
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
from tests.engine.test_gui_room_search import _cut_room_with_a_side_door


def _check_fields(page: Page) -> None:
    for key in ("side-front", "side-back", "front-end", "front-side", "back-end", "back-side"):
        for end in ("min", "max"):
            expect(page.locator(f"#plan-{key}-{end}")).to_have_attribute("step", "0.1")
    assert page.evaluate("window.planRanges()") == {}


def _open_range(page: Page, key: str, low: str, high: str, probe: str = "1.5") -> None:
    """從固定值展開成範圍（先拉大右框進入範圍，再設上下限）。"""
    page.locator(f"#plan-{key}-max").fill(probe)
    page.locator(f"#plan-{key}-min").fill(low)
    page.locator(f"#plan-{key}-max").fill(high)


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
        _open_range(page, "back-side", "0.5", "1.0")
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
        _open_range(page, "back-side", "0.5", "1")
        assert page.evaluate("scheme.scene.plan.back_left.along_side_m") == 1
        assert page.evaluate("window.planRanges()") == {"back_corner_side_m": {"low": 0.5, "high": 1}}
        show_setup_tab(page, "materials")
        floor_before = page.evaluate("zoneList('floor')[0].material")
        page.locator('#initial-materials .initial-row[data-group="floor"]').click()

        def saved_new_floor(response: Response) -> bool:
            if response.request.method != "PUT" or not response.url.endswith(f"/api/schemes/{ROOM}"):
                return False
            document = response.request.post_data_json
            if not isinstance(document, dict):
                return False
            scene = document.get("scene")
            zones = scene.get("surface_zones_by_wall") if isinstance(scene, dict) else None
            floor = zones.get("floor") if isinstance(zones, dict) else None
            return isinstance(floor, list) and bool(floor) and isinstance(floor[0], dict) and floor[0].get("material") != floor_before

        with page.expect_response(saved_new_floor) as saved:
            page.locator('#initial-materials .initial-pick button:not([aria-pressed="true"])').first.click()
        assert saved.value.ok, saved.value.text()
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
        # H7：使用者自己挑的才固定（記進設計設定 picked_corners，01 材質分頁那一列就是這樣寫）；沒挑的每次照側牆重算。
        page.evaluate("""material => {
          scheme.scene.plan.corner_materials.back_left.material = material;
          zoneDesign.picked_corners = [...new Set([...(zoneDesign.picked_corners ?? []), 'back_left'])];
        }""", chosen)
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



_OUTLINE_METRES = """() => {
  const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map);
  const poly = svg.querySelector('polygon.plan-outline');
  return poly ? poly.getAttribute('points').trim().split(/\\s+/).map(pair => {
    const [x, y] = pair.split(',').map(Number);
    return window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
  }) : [];
}"""


def test_typing_redraws_the_plan_outline_after_half_a_second_without_blur(tmp_path: Path, browser: Browser) -> None:
    """① 即時：打字停約半秒後（不離開格子），平面外框頂點就重畫。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        expect(page.locator("#plan-xy polygon.plan-outline")).to_be_visible()
        before = page.evaluate(_OUTLINE_METRES)
        field = page.locator("#plan-side-front-min")
        field.click()
        field.fill("0.4")
        expect(field).to_be_focused()
        page.wait_for_function("""() => {
          const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map || 'null');
          const poly = svg.querySelector('polygon.plan-outline');
          if (!m || !poly) return false;
          const pts = poly.getAttribute('points').trim().split(/\\s+/).map(pair => {
            const [x, y] = pair.split(',').map(Number);
            return window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
          });
          return pts.some(([x, y]) => Math.abs(x) < 1e-3 && Math.abs(y - 0.4) < 1e-3);
        }""", timeout=2500)
        expect(field).to_be_focused()
        after = page.evaluate(_OUTLINE_METRES)
        assert after != before
        assert any(abs(x) < 1e-3 and abs(y - 0.4) < 1e-3 for x, y in after)
        assert any(abs(x) < 1e-3 and abs(y - 5.6) < 1e-3 for x, y in after)
        _assert_quiet(watched)


def test_fixed_pair_syncs_and_only_growing_max_opens_a_range(tmp_path: Path, browser: Browser) -> None:
    """② 固定值兩格同步：本來一樣時改左或改小右都同步，只有把右框改大才變範圍。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        low, high = page.locator("#plan-side-front-min"), page.locator("#plan-side-front-max")
        low.fill("0.4")
        low.blur()
        expect(high).to_have_value("0.4")
        expect(page.locator("#plan-range-state")).to_have_text("")
        assert page.evaluate("window.planRanges()") == {}

        high.fill("0.2")
        high.blur()
        expect(low).to_have_value("0.2")
        assert page.evaluate("window.planRanges()") == {}

        high.fill("0.8")
        high.blur()
        expect(low).to_have_value("0.2")
        expect(high).to_have_value("0.8")
        assert page.evaluate("window.planRanges()") == {"side_front_inset_m": {"low": 0.2, "high": 0.8}}

        low.fill("1.0")
        low.blur()
        expect(high).to_have_value("0.8")
        expect(low).to_have_attribute("aria-invalid", "")
        expect(page.locator("#plan-range-state")).to_contain_text("右邊不比左邊小")
        _assert_quiet(watched)


def test_single_leg_corner_shows_and_clears_a_note(tmp_path: Path, browser: Browser) -> None:
    """③ 單腿角提示：只填一條腿時那一列下方提示「另一條也要填才會切」，補齊或歸零就消失。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        expect(page.locator("#plan-shape .plan-leg-note:visible")).to_have_count(0)

        page.locator("#plan-front-end-min").fill("1.0")
        note = page.locator('#plan-shape .plan-leg-note[data-for="front_end"]')
        expect(note).to_be_visible()
        expect(note).to_have_text("另一條也要填才會切")
        expect(page.locator('#plan-shape .plan-leg-note[data-for="front_side"]')).to_be_hidden()

        page.locator("#plan-front-side-min").fill("1.0")
        expect(note).to_be_hidden()
        expect(page.locator("#plan-shape .plan-leg-note:visible")).to_have_count(0)

        page.locator("#plan-back-side-min").fill("0.8")
        back_note = page.locator('#plan-shape .plan-leg-note[data-for="back_side"]')
        expect(back_note).to_be_visible()
        expect(back_note).to_have_text("另一條也要填才會切")

        page.locator("#plan-back-side-min").fill("0")
        expect(back_note).to_be_hidden()
        _assert_quiet(watched)


def test_side_wall_door_follows_the_inset_wall_on_the_plan(tmp_path: Path, browser: Browser) -> None:
    """④ 門窗畫在真的牆上：側牆前端內縮後，側牆上的門畫在斜進去的牆線上，不在虛線外框上。"""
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
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        _set_pair(page, "side-front", "0.6", "0.6")
        page.wait_for_function("""() => {
          const poly = document.querySelector('#plan-xy polygon.plan-outline');
          const m = JSON.parse(document.getElementById('plan-xy').dataset.map || 'null');
          if (!poly || !m) return false;
          return poly.getAttribute('points').trim().split(/\\s+/).some(pair => {
            const [x, y] = pair.split(',').map(Number);
            const [u, v] = window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
            return Math.abs(u) < 1e-3 && Math.abs(v - 0.6) < 1e-3;
          });
        }""")
        placed = page.evaluate("""() => {
          const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map);
          const back = (text) => text.trim().split(/\\s+/).map(pair => {
            const [x, y] = pair.split(',').map(Number);
            return window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
          });
          const lines = svg.querySelectorAll('g[data-plan-opening][data-wall="y0"] polyline');
          const item = initialOpenings.items('y0')[0];
          return {opening: back(lines[1].getAttribute('points')), leaf: back(lines[2].getAttribute('points')),
                  u_m: item.u_m, Lx: scheme.scene.room_m.Lx};
        }""")
        u0, u1 = cast(list[float], placed["u_m"])
        lx = cast(float, placed["Lx"])
        opening = cast(list[list[float]], placed["opening"])
        leaf = cast(list[list[float]], placed["leaf"])
        expected_y0 = 0.6 * (1.0 - u0 / lx)
        expected_y1 = 0.6 * (1.0 - u1 / lx)
        assert opening[0][0] == pytest.approx(u0, abs=1e-3)
        assert opening[0][1] == pytest.approx(expected_y0, abs=1e-3)
        assert opening[1][0] == pytest.approx(u1, abs=1e-3)
        assert opening[1][1] == pytest.approx(expected_y1, abs=1e-3)
        # 門扇從門起點往垂直斜牆指向房內的方向展開。
        wall_dx, wall_dy = opening[1][0] - opening[0][0], opening[1][1] - opening[0][1]
        leaf_dx, leaf_dy = leaf[1][0] - leaf[0][0], leaf[1][1] - leaf[0][1]
        assert leaf_dx * wall_dx + leaf_dy * wall_dy == pytest.approx(0.0, abs=1e-3)
        assert leaf_dy > 0.5
        _assert_quiet(watched)


def test_plan_shows_all_four_wall_labels_matching_front_wall(tmp_path: Path, browser: Browser) -> None:
    """⑤ 圖上標牆名：平面圖標「前牆」「後牆」「左牆」「右牆」（跟「牆面」分頁同一套字，#1699 起由伺服器的 wall_names 給），
    側面與放大圖不標。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        labels = page.locator("#plan-xy text.plan-wall-name")
        expect(labels).to_have_count(4)
        by_wall = page.evaluate("""() => Object.fromEntries(
          [...document.querySelectorAll('#plan-xy text.plan-wall-name')]
            .map(node => [node.dataset.wall, node.textContent]))""")
        assert by_wall == {"x0": "前牆", "xL": "後牆", "y0": "左牆", "yL": "右牆"}
        expect(page.locator("#plan-xz text.plan-wall-name")).to_have_count(0)
        expect(page.locator("#zoom-xy text.plan-wall-name")).to_have_count(0)
        _assert_quiet(watched)


def test_focusing_a_plan_row_highlights_its_segment_in_accent_orange(tmp_path: Path, browser: Browser) -> None:
    """⑥ 游標在哪一格、圖上亮哪一段：進「前角・沿前牆」出現橘色兩段、離開就收掉。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        _set_pair(page, "side-front", "0.4", "0.4")
        _set_pair(page, "front-end", "1.0", "1.0")
        _set_pair(page, "front-side", "1.0", "1.0")
        expect(page.locator("#plan-xy .plan-shape-focus")).to_have_count(0)

        field = page.locator("#plan-front-end-min")
        field.focus()
        focus = page.locator('#plan-xy g.plan-shape-focus[data-key="front_end"]')
        expect(focus).to_have_count(1)
        lines = focus.locator("line")
        expect(lines).to_have_count(2)
        info = page.evaluate("""() => {
          const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map);
          const toM = (x, y) => window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
          const probe = document.createElement('span');
          probe.style.color = 'var(--acc)';
          document.body.append(probe);
          const accent = getComputedStyle(probe).color;
          probe.remove();
          const segs = [...svg.querySelectorAll('g.plan-shape-focus line')].map(line => ({
            stroke: getComputedStyle(line).stroke,
            a: toM(Number(line.getAttribute('x1')), Number(line.getAttribute('y1'))),
            b: toM(Number(line.getAttribute('x2')), Number(line.getAttribute('y2'))),
          }));
          return {accent, segs};
        }""")
        segs = cast(list[dict[str, object]], info["segs"])
        assert all(seg["stroke"] == info["accent"] for seg in segs)
        ys = sorted(sorted([cast(list[float], seg["a"])[1], cast(list[float], seg["b"])[1]]) for seg in segs)
        assert ys[0] == pytest.approx([0.4, 1.4], abs=1e-3)
        assert ys[1] == pytest.approx([4.6, 5.6], abs=1e-3)
        assert all(abs(cast(list[float], seg["a"])[0]) < 1e-3 and abs(cast(list[float], seg["b"])[0]) < 1e-3 for seg in segs)

        field.blur()
        expect(page.locator("#plan-xy .plan-shape-focus")).to_have_count(0)
        _assert_quiet(watched)


def test_plan_shape_row_labels_match_the_plan_wall_names(tmp_path: Path, browser: Browser) -> None:
    """⑦ 列名對上圖：六列字跟圖上四面牆名同一套；前面三列一組、後面三列一組，不前後交錯（老闆 12-06）。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        expect(page.locator("#plan-shape .plan-shape-row .k")).to_have_text([
            "側牆・前端內縮",
            "前角・沿前牆",
            "前角・沿側牆",
            "側牆・後端內縮",
            "後角・沿後牆",
            "後角・沿側牆",
        ])
        _assert_quiet(watched)


def _hold_inset_preview(page: Page, inset: float) -> list[Route]:
    held: list[Route] = []

    def intercept(route: Route) -> None:
        plan = json.loads(route.request.post_data or "{}").get("scene", {}).get("plan") or {}
        if not held and plan.get("left", {}).get("front_inset_m") == inset:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/plan", intercept)
    return held


def test_live_preview_does_not_mutate_scheme_or_allow_stale_reply(tmp_path: Path, browser: Browser) -> None:
    """審查第 2 條：停半秒即時預覽只送暫時副本，不改 scheme、不標待存、不覆寫斜牆材質；舊回覆回來也不准重畫或回寫。"""
    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    chosen = {"kind": "constant_impedance", "impedance_pa_s_m": 54321.0}
    cast(dict[str, dict[str, object]], cast(dict[str, object], original["scene"])["plan"])["corner_materials"]["back_left"] = {
        "material": chosen,
    }
    _write(tmp_path, original)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        rev_before = page.evaluate("editRevision")
        plan_before = page.evaluate("structuredClone(scheme.scene.plan)")

        # 逐字把 back-side 左框改為 0（不離開格子）：停半秒後預覽外框會更新，但 scheme、待存與自選斜牆材質都不准被改。
        field = page.locator("#plan-back-side-min")
        field.click()
        page.keyboard.press("Control+a")
        field.press_sequentially("0")
        page.wait_for_function("""() => {
          const poly = document.querySelector('#plan-xy polygon.plan-outline');
          return poly && poly.getAttribute('points').trim().split(/\\s+/).length === 6;
        }""", timeout=2500)
        assert page.evaluate("scheme.scene.plan") == plan_before
        assert page.evaluate("editRevision") == rev_before
        assert page.evaluate("scheme.scene.plan.corner_materials.back_left.material") == chosen
        # 補回原值 0.4 再離格：自選斜牆材質仍完好、沒被暫時預覽洗掉。
        page.keyboard.press("Control+a")
        field.press_sequentially("0.4")

        # 攔下一次暫時預覽（輸入 0.9）後，立刻改回非法空白：舊回覆放行回來時，不准畫成 0.9 也不准改 scheme。
        held = _hold_inset_preview(page, 0.9)
        sf = page.locator("#plan-side-front-min")
        sf.click()
        page.keyboard.press("Control+a")
        sf.press_sequentially("0.9")
        for _ in range(30):
            if held:
                break
            page.wait_for_timeout(100)
        assert len(held) == 1
        page.keyboard.press("Control+a")
        page.keyboard.press("Backspace")
        with page.expect_response(lambda r: r.url.endswith("/api/plan")):
            held[0].continue_()
        page.wait_for_timeout(150)
        assert not any(abs(x) < 1e-3 and abs(y - 0.9) < 1e-3 for x, y in page.evaluate(_OUTLINE_METRES))
        assert page.evaluate("scheme.scene.plan") == plan_before
        assert page.evaluate("editRevision") == rev_before
        _assert_quiet(watched)


def test_typing_sequentially_in_max_does_not_clobber_min(tmp_path: Path, browser: Browser) -> None:
    """審查第 3 條：固定 0.8 時選右框逐字打 0.9，先打出的 0 不准把左框同步成 0；離格後成為 0.8～0.9；改小到 0.4 離格才同步成 0.4。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        low, high = page.locator("#plan-side-front-min"), page.locator("#plan-side-front-max")
        _set_pair(page, "side-front", "0.8", "0.8")
        expect(low).to_have_value("0.8")
        expect(high).to_have_value("0.8")

        high.click()
        page.keyboard.press("Control+a")
        high.press_sequentially("0.9")
        expect(low).to_have_value("0.8")
        high.blur()
        expect(low).to_have_value("0.8")
        expect(high).to_have_value("0.9")
        assert page.evaluate("window.planRanges()") == {"side_front_inset_m": {"low": 0.8, "high": 0.9}}

        # 再試固定 0.8 時逐字把右框改成 0.4，離格才同步左框成 0.4（保持固定，不是範圍）。
        blow, bhigh = page.locator("#plan-back-side-min"), page.locator("#plan-back-side-max")
        _set_pair(page, "back-side", "0.8", "0.8")
        bhigh.click()
        page.keyboard.press("Control+a")
        bhigh.press_sequentially("0.4")
        expect(blow).to_have_value("0.8")
        bhigh.blur()
        expect(blow).to_have_value("0.4")
        expect(bhigh).to_have_value("0.4")
        assert "back_corner_side_m" not in page.evaluate("window.planRanges()")
        _assert_quiet(watched)


def test_wall_labels_follow_the_plans_own_front_wall_on_every_top_view(tmp_path: Path, browser: Browser) -> None:
    """審查第 5 條（#1701）原本只准 01 標牆名，因為那時前牆是頁面自己猜的、在別頁可能猜錯。#1699 起每張俯視圖都由
    伺服器給 front_wall 轉成前牆朝上、牆名也由伺服器給（wall_names），所以 03、04 與比較頁共用的 drawPlan 一樣標，
    前牆一律在最上面；側面與放大圖照樣不標。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        expect(page.locator("#plan-xy text.plan-wall-name")).to_have_count(4)

        # 前牆那一個字在房間框上面、後牆在下面：照這一張圖自己的 front_wall（不是頁面另外猜的）。
        layout = """(svgId) => {
          const svg = document.getElementById(svgId), plan = shownPlan, front = plan.front_wall;
          const back = {x0: 'xL', xL: 'x0', y0: 'yL', yL: 'y0'}[front];
          const room = svg.querySelector(':scope > rect').getBoundingClientRect();
          const at = wall => svg.querySelector(`text.plan-wall-name[data-wall="${wall}"]`)?.getBoundingClientRect();
          const top = at(front), bottom = at(back);
          return {count: svg.querySelectorAll('text.plan-wall-name').length,
                  // 兩套標籤不准同時出現：新舊兩種 class 加起來也只能 4 個。
                  allLabels: svg.querySelectorAll('text.plan-wall-name, text.plan-wall-label').length,
                  frontAbove: !!top && top.y + top.height <= room.y + 1,
                  backBelow: !!bottom && bottom.y >= room.y + room.height - 1};
        }"""
        for step in ("03", "04"):
            result = page.evaluate("""([step, layout]) => {
              document.body.dataset.step = step;
              drawShownPlan();
              return eval(layout)('plan-xy');
            }""", [step, layout])
            assert result == {"count": 4, "allLabels": 4, "frontAbove": True, "backBelow": True}, (step, result)
        page.evaluate("document.body.dataset.step = '01'; drawShownPlan();")

        # 結果頁／比較頁用的共用 drawPlan（不在 [data-people=faint] 內）：一樣標、前牆在上；側面圖不標。
        other = page.evaluate("""(layout) => {
          const wrap = document.createElement('div');
          wrap.innerHTML = '<svg id="cmp-xy"></svg><svg id="cmp-xz"></svg><div id="cmp-d"></div><ul id="cmp-l"></ul>';
          document.body.append(wrap);
          try {
            drawPlan(shownPlan, {planXY: 'cmp-xy', planXZ: 'cmp-xz', detail: wrap.querySelector('#cmp-d'), legend: wrap.querySelector('#cmp-l')});
            return {top: eval(layout)('cmp-xy'), side: wrap.querySelectorAll('#cmp-xz text.plan-wall-name').length};
          } finally {
            wrap.remove();
          }
        }""", layout)
        assert other == {"top": {"count": 4, "allLabels": 4, "frontAbove": True, "backBelow": True}, "side": 0}
        expect(page.locator("#plan-xz text.plan-wall-name")).to_have_count(0)
        expect(page.locator("#zoom-xy text.plan-wall-name")).to_have_count(0)
        _assert_quiet(watched)

def _hold_formal_back_side(page: Page, back_side: float) -> list[Route]:
    held: list[Route] = []

    def handler(route: Route) -> None:
        try:
            body = json.loads(route.request.post_data or "")
            plan = body.get("scene", {}).get("plan") or {}
            if (abs(float(plan.get("back_left", {}).get("along_side_m", 0)) - back_side) < 1e-6
                    and abs(float(plan.get("left", {}).get("front_inset_m", 0))) < 1e-6):
                held.append(route)
                return
        except (ValueError, TypeError, AttributeError):
            pass
        route.continue_()

    page.route("**/api/plan", handler)
    return held


def test_live_preview_clones_without_collect_and_drops_late_formal_preview(tmp_path: Path, browser: Browser) -> None:
    """第四輪第 2 條：暫時預覽先複製 scheme 不呼叫會就地改 scheme 的 collect()；與正式預覽共用序號，早發晚到一律丟。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        _set_pair(page, "front-end", "0.6", "0.6")
        _set_pair(page, "front-side", "0.6", "0.6")
        page.wait_for_function("scheme.scene.plan?.front_left?.along_side_m === 0.6")
        # 前面兩格改定之後每秒那一次自動存檔也會呼叫 collect()（正當的）：等它存完再開始數，只數暫時預覽
        # （雲端慢機器上那一次自動存檔晚到、落在打字那一段，被算成暫時預覽：#1701 雲端 shard-e）。
        page.wait_for_function("!formHasEdits() && !autosaving")

        # (a) 偷改 save-id 輸入格的值（不觸發 change）並監看 collect() 呼叫次數：暫時預覽不准呼叫 collect() 也不准改 scheme.scheme_id。
        page.evaluate("""() => {
          window.__collectCalls = 0;
          const orig = window.collect;
          window.collect = function(...args) { window.__collectCalls += 1; return orig.apply(this, args); };
          document.getElementById('save-id').value = 'dirty-unsaved-name';
        }""")
        sf = page.locator("#plan-side-front-min")
        sf.click()
        page.keyboard.press("Control+a")
        with page.expect_response(lambda r: r.url.endswith("/api/plan")):
            sf.press_sequentially("0.9")
        assert page.evaluate("window.__collectCalls") == 0, "暫時預覽不准呼叫會就地改 scheme 的 collect()"
        assert page.evaluate("scheme.scheme_id") == ROOM
        # 復原 save-id 與 side-front 成 0，準備測 (b)
        page.evaluate("() => { document.getElementById('save-id').value = scheme.scheme_id; }")
        page.keyboard.press("Control+a")
        sf.press_sequentially("0")
        sf.blur()
        page.wait_for_function("scheme.scene.plan?.left?.front_inset_m === 0")

        # (b) 攔下 back_side=0.8、side_front=0 的正式預覽，在它回來前發 0.9 暫時預覽並先回，再放行舊的正式預覽。
        formal_held = _hold_formal_back_side(page, 0.8)
        page.locator("#plan-back-end-min").fill("0.6")
        page.locator("#plan-back-end-min").blur()
        page.locator("#plan-back-side-min").fill("0.8")
        page.locator("#plan-back-side-min").blur()
        for _ in range(30):
            if formal_held:
                break
            page.wait_for_timeout(100)
        assert len(formal_held) >= 1

        sf.click()
        page.keyboard.press("Control+a")
        with page.expect_response(
            lambda r: r.url.endswith("/api/plan") and '"front_inset_m":0.9' in (r.request.post_data or "")
        ):
            sf.press_sequentially("0.9")
        # 前角沿前牆 0.6、側牆前端內縮 0.9 → 前牆起點在 x = 0, y = 0.9 + 0.6 = 1.5（未內縮是 0.6）。
        # 回覆到了之後還要畫：慢機器上等它畫好再量（CPU 放慢 8 倍時立刻量會讀到還沒換的外框）。
        page.wait_for_function(f"({_OUTLINE_METRES})().some(([x, y]) => Math.abs(x) < 1e-3 && Math.abs(y - 1.5) < 1e-3)")

        # 放行所有早發的正式預覽：晚到不准把 1.5（side_front=0.9）蓋回 0.6（side_front=0.0）。
        for route in list(formal_held):
            with page.expect_response(lambda r: r.url.endswith("/api/plan")):
                route.continue_()
        page.wait_for_timeout(150)
        assert any(abs(x) < 1e-3 and abs(y - 1.5) < 1e-3 for x, y in page.evaluate(_OUTLINE_METRES)), (
            "早發晚到的正式預覽蓋掉了較新的暫時預覽"
        )
        _assert_quiet(watched)


def test_short_corner_under_min_wall_draws_inset_side_door_on_true_wall(tmp_path: Path, browser: Browser) -> None:
    """第四輪第 4 條：斜牆約 0.3 m（短於 0.5 m，引擎當沒切）外框照引擎，內縮側牆上的門必須畫在真的斜側牆上。"""
    original = _cut_room_with_a_side_door(tmp_path).model_dump(mode="json")
    original["scheme_id"] = ROOM
    scene = cast(dict[str, object], original["scene"])
    plan = cast(dict[str, object], scene["plan"])
    # 側牆前端內縮 1.0 m，前角兩腿各 0.21 m（斜邊約 0.30 m < 0.5 m → 引擎當沒切），後角不切 → 外框是 4 邊梯形。
    plan["left"] = {"front_inset_m": 1.0, "back_inset_m": 0.0}
    plan["right"] = {"front_inset_m": 1.0, "back_inset_m": 0.0}
    plan["front_left"] = {"along_end_m": 0.21, "along_side_m": 0.21}
    plan["front_right"] = {"along_end_m": 0.21, "along_side_m": 0.21}
    plan["back_left"] = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan["back_right"] = {"along_end_m": 0.0, "along_side_m": 0.0}
    plan.pop("corner_materials", None)
    zones = cast(dict[str, list[dict[str, object]]], scene["surface_zones_by_wall"])
    side = {zone["id"]: zone for zone in zones["y0"]}
    side["door"]["u_m"] = [2.0, 2.9]
    side["left"]["u_m"] = [0.0, 2.0]
    side["right"]["u_m"] = [2.9, 6.0]
    side["above"]["u_m"] = [2.0, 2.9]
    _write(tmp_path, Scheme.model_validate(original).model_dump(mode="json"))

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        outline = page.evaluate(_OUTLINE_METRES)
        assert len(outline) == 4, f"斜牆 0.3 m 引擎當沒切，外框應為 4 邊，拿到 {outline}"
        drawn = page.evaluate("""() => {
          const svg = document.getElementById('plan-xy'), m = JSON.parse(svg.dataset.map);
          const lines = svg.querySelectorAll('g[data-plan-opening][data-wall="y0"] polyline');
          if (!lines.length) return null;
          return lines[1].getAttribute('points').trim().split(/\\s+/).map(pair => {
            const [x, y] = pair.split(',').map(Number);
            return window.planMap.toRoom(document.getElementById('plan-xy'), [x, y]);
          });
        }""")
        assert drawn is not None, "內縮側牆上的門不見了"
        assert drawn[0][0] == pytest.approx(2.0, abs=1e-3)
        assert drawn[1][0] == pytest.approx(2.9, abs=1e-3)
        # 內縮側牆從 (0, 1.0) 到 (6, 0)，門必須落在 y(x) = 1.0 * (1 - x / 6) 上，不是長方形外框 y = 0。
        assert drawn[0][1] == pytest.approx(1.0 * (1.0 - 2.0 / 6.0), abs=1e-3)
        assert drawn[1][1] == pytest.approx(1.0 * (1.0 - 2.9 / 6.0), abs=1e-3)
        _assert_quiet(watched)


def _hold_live_and_formal(page: Page, live_sf: float, formal_bs: float) -> tuple[list[Route], list[Route]]:
    held_live: list[Route] = []
    held_formal: list[Route] = []

    def handler(route: Route) -> None:
        try:
            body = json.loads(route.request.post_data or "")
            plan = body.get("scene", {}).get("plan") or {}
            sf_val = float(plan.get("left", {}).get("front_inset_m", 0))
            bs_val = float(plan.get("back_left", {}).get("along_side_m", 0))
            if abs(sf_val - live_sf) < 1e-6:
                held_live.append(route)
                return
            if abs(bs_val - formal_bs) < 1e-6 and abs(sf_val) < 1e-6:
                held_formal.append(route)
                return
        except (ValueError, TypeError, AttributeError):
            pass
        route.continue_()

    page.route("**/api/plan", handler)
    return held_live, held_formal


def test_cancel_preview_keeps_shared_seq_and_lets_formal_preview_settle_verdict(
    tmp_path: Path, browser: Browser
) -> None:
    """考卷 ⑤（第 2 條）：cancelPreview 不准動共用 planSeq；輸入無效、焦點還在切角區時，頂條離開檢查中且晚到的正式預覽照樣畫上。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        show_view(page, "plan-xy")
        page.locator("#room-plan").click()
        _set_pair(page, "front-end", "0.6", "0.6")
        _set_pair(page, "front-side", "0.6", "0.6")
        _set_pair(page, "back-end", "0.6", "0.6")
        page.wait_for_function("scheme.scene.plan?.back_left?.along_end_m === 0.6")
        held_live, held_formal = _hold_live_and_formal(page, 0.9, 0.8)

        # (1) 發出暫時預覽 A（side_front=0.9）並攔住。
        sf = page.locator("#plan-side-front-min")
        sf.click()
        page.keyboard.press("Control+a")
        sf.press_sequentially("0.9")
        for _ in range(30):
            if held_live:
                break
            page.wait_for_timeout(100)
        assert len(held_live) == 1

        # (2) 正式預覽 B 後發並拿到新 planSeq，頂條進入 pending。
        page.evaluate("""() => {
          scheme.scene.plan.back_left.along_side_m = 0.8;
          scheme.scene.plan.back_right.along_side_m = 0.8;
          refreshPlan();
        }""")
        for _ in range(30):
            if held_formal:
                break
            page.wait_for_timeout(100)
        assert len(held_formal) == 1
        assert page.evaluate("planVerdict.state") == "pending"

        # (3) 舊的暫時預覽 A 先回來（序號已落後於 B，被丟掉）。
        with page.expect_response(lambda r: r.url.endswith("/api/plan")):
            held_live[0].continue_()
        page.wait_for_timeout(100)

        # (4) 焦點仍在切角區 #plan-side-front-min，輸入無效值（清空）觸發 cancelPreview(false)：不准動 planSeq！
        seq_before_cancel = page.evaluate("planSeq")
        page.keyboard.press("Control+a")
        page.keyboard.press("Backspace")
        assert page.evaluate("document.activeElement?.id") == "plan-side-front-min"
        assert page.evaluate("planSeq") == seq_before_cancel, "cancelPreview 不准動共用序號 planSeq"

        # (5) 晚到的正式預覽 B 回來：頂條必須離開「檢查中」（ok），且 B 的後角（back_side=0.8）照樣畫上！
        with page.expect_response(lambda r: r.url.endswith("/api/plan")):
            held_formal[0].continue_()
        page.wait_for_function("planVerdict.state === 'ok'", timeout=2500)
        outline = page.evaluate(_OUTLINE_METRES)
        # 7.0 m 房、後角沿側牆 0.8 → 輪廓必有 x = 7.0 - 0.8 = 6.2 的切點。
        assert any(abs(x - 6.2) < 1e-3 for x, _y in outline), f"晚到正式預覽沒畫上：{outline}"
        _assert_quiet(watched)


def test_switch_box_then_polygon_keeps_auto_filled_front_left_following_side_wall(
    tmp_path: Path, browser: Browser,
) -> None:
    """H7 第五輪紅考卷 1（sol 第 1 條）：左側牆有門＋固定阻抗 4000，多角形→長方形→再多角形切前角 0.8，
    等預覽回來存檔，側牆換成 6000 再存 → 前左斜牆必須跟著變 6000，不准把預覽自動補的 4000 存成手選。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    document = _room(ROOM)
    scene = cast(dict[str, object], document["scene"])
    room = cast(dict[str, float], scene["room_m"])
    length, height = float(room["Lx"]), float(room["Lz"])
    scene.pop("impedance_pa_s_per_m_by_wall")
    base_4000: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door = cast(dict[str, object], library.fixed_surface(door_entry).model_dump(mode="json"))
    zones: dict[str, list[dict[str, object]]] = {
        wall: [{"area": "whole_wall", "material": dict(base_4000)}]
        for wall in ("floor", "ceiling", "x0", "xL", "yL")
    }
    zones["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1], "material": door},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": dict(base_4000)},
        {"area": "rectangle", "id": "auto2", "u_m": [3.0, length], "v_m": [0.0, height], "material": dict(base_4000)},
        {"area": "rectangle", "id": "auto3", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": dict(base_4000)},
    ]
    scene["surface_zones_by_wall"] = zones
    _write(tmp_path, document)

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        page.locator("#room-box").click()
        page.locator("#room-plan").click()
        _set_pair(page, "front-end", "0.8", "0.8")
        _set_pair(page, "front-side", "0.8", "0.8")
        page.wait_for_function("scheme.scene.plan?.corner_materials?.front_left?.material?.impedance_pa_s_m === 4000")
        _save(page)

        page.evaluate("""() => {
          for (const zone of scheme.scene.surface_zones_by_wall.y0) {
            if (zone.id?.startsWith('auto')) zone.material = {kind: 'constant_impedance', impedance_pa_s_m: 6000};
          }
          markStale();
        }""")
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        corners = cast(dict[str, dict[str, object]], cast(dict[str, object], stored["scene"]["plan"])["corner_materials"])
        assert corners["front_left"]["material"] == {"kind": "constant_impedance", "impedance_pa_s_m": 6000.0}
        _assert_quiet(watched)
