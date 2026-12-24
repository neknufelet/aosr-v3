"""01「材質」分頁斜牆固定列（H7 第二段，#1446）：
- 房型選「多角形」（即使六格全零）時固定列四面斜牆，沒挑顯示側牆底材＋「同側牆」；選「長方形」不列。
- 側牆底材是實測表且沒挑 → 照樣顯示側牆底材＋「同側牆」（#1446 第 1 條）；斜牆的選單列得出實測表，挑了存得進去。
- 挑一個固定材料 → 存檔寫進全零 plan 的 corner_materials 與設計設定 picked_corners，重開頁仍顯示挑的。
- 舊資料（沒有 picked_corners）再挑一角時保留方案原有的斜牆角；切回「長方形」清掉 plan 並將 picked_corners 設成 []。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Locator, Page, expect
from pydantic import TypeAdapter

from aosr.gui.material_editor import user_library_path
from aosr.materials.library import LibraryEntry, dump_user_library
from tests.engine._input_step import in_step, show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write
from tests.engine.test_gui_plan_shape_browser import _set_pair

Doc = dict[str, object]
CORNER_NAMES = {
    "front_left": "前左斜牆",
    "front_right": "前右斜牆",
    "back_left": "後左斜牆",
    "back_right": "後右斜牆",
}
USER_WALL_ID = "slanted_wood_panel_test"
USER_WALL_LABEL = "木板硬面（考卷自編）"
USER_WALL_MATERIAL: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 12000.0}
LEGACY_CORNER_MATERIAL: Doc = {"kind": "constant_impedance", "impedance_pa_s_m": 9500.0}
# 材料庫內建的實測阻抗表（#1446 第 1 條：斜牆的選單也列得出來）。
HARD_SURFACE_LABEL = "一般硬牆面（磚、粉刷、硬地板平均）"


def _row(page: Page, group: str) -> Locator:
    return in_step(page, f'#initial-materials .initial-row[data-group="{group}"]')


def _measured_table() -> Doc:
    """考卷自編實測阻抗表（同 test_gui_plan_corners._measured_table）。"""
    return {
        "kind": "measured_impedance",
        "points": [
            {"frequency_hz": 100.0, "real_pa_s_m": 900.0, "imag_pa_s_m": -300.0},
            {"frequency_hz": 1000.0, "real_pa_s_m": 700.0, "imag_pa_s_m": -100.0},
        ],
        "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.1}], "backing": "rigid"},
        "source_and_conditions": "考卷用",
        "fill_rule": "log_linear_table_base_assembly_outside_v1",
    }


def _write_user_wall(tmp_path: Path) -> None:
    raw = [{
        "id": USER_WALL_ID,
        "label": USER_WALL_LABEL,
        "provenance": "literature",
        "source": "考卷自編",
        "links": [],
        "notes": [],
        "kind": "fixed",
        "material": USER_WALL_MATERIAL,
    }]
    entries = TypeAdapter(tuple[LibraryEntry, ...]).validate_python(raw)
    user_library_path(tmp_path).write_text(dump_user_library(entries), encoding="utf-8")


def _zero_plan(corner_materials: dict[str, Doc]) -> Doc:
    side = {"front_inset_m": 0.0, "back_inset_m": 0.0}
    zero = {"along_end_m": 0.0, "along_side_m": 0.0}
    return {
        "front_wall": "x0",
        "left": dict(side),
        "right": dict(side),
        "front_left": dict(zero),
        "front_right": dict(zero),
        "back_left": dict(zero),
        "back_right": dict(zero),
        "corner_materials": corner_materials,
    }


def test_polygon_zero_plan_lists_four_slanted_walls_and_box_hides_them(
    tmp_path: Path, browser: Browser,
) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(in_step(page, "#initial-materials .initial-row")).to_have_count(6)
        for key in CORNER_NAMES:
            expect(page.locator(f'#initial-materials .initial-row[data-group="{key}"]')).to_have_count(0)

        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        assert page.evaluate("scheme.scene.plan ?? null") is None

        expect(in_step(page, "#initial-materials .initial-row")).to_have_count(10)
        for key, title in CORNER_NAMES.items():
            item = _row(page, key)
            expect(item).to_contain_text(title)
            expect(item).to_contain_text("固定阻抗")
            expect(item).to_contain_text("同側牆")

        show_setup_tab(page, "room")
        page.locator("#room-box").click()
        expect(in_step(page, "#initial-materials .initial-row")).to_have_count(6)
        for key in CORNER_NAMES:
            expect(page.locator(f'#initial-materials .initial-row[data-group="{key}"]')).to_have_count(0)
        _assert_quiet(watched)


def test_measured_side_wall_shows_same_as_side_wall_and_corner_picker_lists_measured_tables(
    tmp_path: Path, browser: Browser,
) -> None:
    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: dict[str, list[Doc]] = {
        wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
        for wall, value in impedance.items()
    }
    # 左側牆分了區（一扇門＋實測補滿）、右側牆整面實測：斜牆沒挑就照側牆（#1446 第 1 條），選單列得出實測表。
    room = cast(Doc, scene["room_m"])
    length, height = float(cast(float, room["Lx"])), float(cast(float, room["Lz"]))
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    assert isinstance(door_entry, FixedEntry)
    door = cast(Doc, library.fixed_surface(door_entry).model_dump(mode="json"))
    zones["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [0.0, 1.0], "v_m": [0.0, 2.0], "material": door},
        {"area": "rectangle", "id": "auto1", "u_m": [1.0, length], "v_m": [0.0, height], "material": _measured_table()},
        {"area": "rectangle", "id": "auto2", "u_m": [0.0, 1.0], "v_m": [2.0, height], "material": _measured_table()},
    ]
    zones["yL"] = [{"area": "whole_wall", "material": _measured_table()}]
    scene["surface_zones_by_wall"] = zones
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()

        for key in CORNER_NAMES:
            item = _row(page, key)
            expect(item).to_contain_text("同側牆")
            expect(item).not_to_contain_text("請選一個")

        # 斜牆的選單跟六面同一份：材料庫內建的實測表也列得出來，挑了存檔就寫進 corner_materials。
        _row(page, "front_left").click()
        page.locator("#initial-materials .initial-pick button").filter(has_text=HARD_SURFACE_LABEL).click()
        expect(_row(page, "front_left")).to_contain_text(HARD_SURFACE_LABEL)
        expect(_row(page, "front_left")).not_to_contain_text("同側牆")
        _save(page)
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")))
        corners = cast(dict[str, Doc], cast(Doc, cast(Doc, stored["scene"])["plan"])["corner_materials"])
        assert cast(Doc, corners["front_left"]["material"])["kind"] == "measured_impedance"
        _assert_quiet(watched)


def test_picking_front_left_saves_plan_and_picked_corners_and_clears_on_box(
    tmp_path: Path, browser: Browser,
) -> None:
    _write(tmp_path, _room(ROOM))
    _write_user_wall(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()

        front_left = _row(page, "front_left")
        front_left.click()
        page.locator("#initial-materials .initial-pick button").filter(has_text=USER_WALL_LABEL).click()
        expect(front_left).to_contain_text(USER_WALL_LABEL)
        expect(front_left).not_to_contain_text("同側牆")
        expect(_row(page, "front_right")).to_contain_text("同側牆")

        _save(page)
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")))
        plan = cast(Doc, cast(Doc, stored["scene"])["plan"])
        corners = cast(dict[str, Doc], plan["corner_materials"])
        assert corners["front_left"] == {"material": USER_WALL_MATERIAL}
        design = cast(Doc, json.loads((tmp_path / "designs" / f"{ROOM}.json").read_text(encoding="utf-8")))
        assert design["picked_corners"] == ["front_left"]

        page.reload(wait_until="networkidle")
        _opened(page, ROOM)
        expect(_row(page, "front_left")).to_contain_text(USER_WALL_LABEL)
        expect(_row(page, "front_left")).not_to_contain_text("同側牆")
        expect(_row(page, "front_right")).to_contain_text("同側牆")

        show_setup_tab(page, "room")
        page.locator("#room-box").click()
        _save(page)
        stored_box = cast(Doc, json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")))
        assert "plan" not in cast(Doc, stored_box["scene"])
        design_path = tmp_path / "designs" / f"{ROOM}.json"
        if design_path.exists():
            design_box = cast(Doc, json.loads(design_path.read_text(encoding="utf-8")))
            assert design_box["picked_corners"] == []
        _assert_quiet(watched)


def test_picking_a_corner_on_legacy_scheme_preserves_existing_corner_materials(
    tmp_path: Path, browser: Browser,
) -> None:
    document = _room(ROOM)
    cast(Doc, document["scene"])["plan"] = _zero_plan({"back_left": {"material": LEGACY_CORNER_MATERIAL}})
    _write(tmp_path, document)
    _write_user_wall(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(_row(page, "back_left")).to_contain_text("固定阻抗 9,500")
        expect(_row(page, "back_left")).not_to_contain_text("同側牆")
        expect(_row(page, "front_left")).to_contain_text("同側牆")

        _row(page, "front_left").click()
        page.locator("#initial-materials .initial-pick button").filter(has_text=USER_WALL_LABEL).click()
        expect(_row(page, "front_left")).to_contain_text(USER_WALL_LABEL)

        _save(page)
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")))
        corners = cast(dict[str, Doc], cast(Doc, cast(Doc, stored["scene"])["plan"])["corner_materials"])
        assert corners["back_left"] == {"material": LEGACY_CORNER_MATERIAL}
        assert corners["front_left"] == {"material": USER_WALL_MATERIAL}
        design = cast(Doc, json.loads((tmp_path / "designs" / f"{ROOM}.json").read_text(encoding="utf-8")))
        assert set(cast(list[str], design["picked_corners"])) == {"back_left", "front_left"}
        _assert_quiet(watched)


def test_rectangular_scheme_without_design_saves_without_creating_picked_corners(
    tmp_path: Path, browser: Browser,
) -> None:
    """H7 第五輪紅考卷 3：長方形、沒有設計設定檔的方案存檔後，還是沒有設計設定檔（或檔裡沒有 picked_corners）。"""
    _write(tmp_path, _room(ROOM))
    design_path = tmp_path / "designs" / f"{ROOM}.json"
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _save(page)
        if design_path.exists():
            saved_design = cast(Doc, json.loads(design_path.read_text(encoding="utf-8")))
            assert "picked_corners" not in saved_design
        _assert_quiet(watched)


def test_mounted_on_measured_side_wall_with_door_shows_same_and_saves(
    tmp_path: Path, browser: Browser,
) -> None:
    """阻擋 1（瀏覽器）：側牆有實心木門、其餘全貼在實測原牆（一般硬牆面）且已切斜角，01 顯示「同側牆」且存檔成功不回 422。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    hard_entry = next(entry for entry in library.builtin_entries() if entry.id == "hard_surface_average")
    assert isinstance(door_entry, FixedEntry) and isinstance(hard_entry, FixedEntry)
    door = cast(Doc, library.fixed_surface(door_entry).model_dump(mode="json"))
    hard_wall = cast(Doc, library.fixed_surface(hard_entry).model_dump(mode="json"))
    mounted: Doc = {
        "kind": "mounted_on_wall",
        "layers": [{"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0,
                    "model": "komatsu", "material_class": "fibrous"}],
        "wall": hard_wall,
    }

    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: dict[str, list[Doc]] = {
        wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
        for wall, value in impedance.items()
    }
    room = cast(Doc, scene["room_m"])
    length, height = float(cast(float, room["Lx"])), float(cast(float, room["Lz"]))
    zones["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [0.0, 1.0], "v_m": [0.0, 2.0], "material": door},
        {"area": "rectangle", "id": "auto1", "u_m": [1.0, length], "v_m": [0.0, height], "material": mounted},
        {"area": "rectangle", "id": "auto2", "u_m": [0.0, 1.0], "v_m": [2.0, height], "material": mounted},
    ]
    scene["surface_zones_by_wall"] = zones
    _write(tmp_path, document)

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        expect(_row(page, "back_left")).to_contain_text(HARD_SURFACE_LABEL)
        expect(_row(page, "back_left")).to_contain_text("同側牆")
        show_setup_tab(page, "room")
        _set_pair(page, "back-end", "1.0", "1.0")
        page.wait_for_function("!inputBusy")
        with page.expect_response(_is_back_cut_preview) as preview:
            _set_pair(page, "back-side", "1.0", "1.0")
        assert preview.value.status == 200, preview.value.text()
        _save(page)
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")))
        corners = cast(dict[str, Doc], cast(Doc, cast(Doc, stored["scene"])["plan"])["corner_materials"])
        assert corners["back_left"]["material"] == hard_wall
        _assert_quiet(watched)


def _mount(wall: Doc) -> Doc:
    return {
        "kind": "mounted_on_wall",
        "layers": [{"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 16000.0,
                    "model": "komatsu", "material_class": "fibrous"}],
        "wall": wall,
    }


def test_existing_corner_construction_on_original_wall_survives_open_and_save(
    tmp_path: Path, browser: Browser,
) -> None:
    """#1829：已有的貼層照樣顯示、存回完整貼層與實測原牆。"""
    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    values = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: dict[str, list[Doc]] = {
        wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
        for wall, value in values.items()}
    zones["y0"] = [{"area": "whole_wall", "material": _measured_table()}]
    scene["surface_zones_by_wall"] = zones
    saved_material = _mount(_measured_table())
    scene["plan"] = _zero_plan({"front_left": {"material": saved_material}})
    _write(tmp_path, document)
    label = "考卷自編貼原牆構造"
    entries = TypeAdapter(tuple[LibraryEntry, ...]).validate_python([{
        "id": "review_corner_layer", "label": label, "kind": "construction", "provenance": "model",
        "source": "#1750 考卷自編", "links": [], "notes": [],
        "layers": _mount(_measured_table())["layers"], "backing": "zone_wall", "product": False, "placement": "wall"}])
    user_library_path(tmp_path).write_text(dump_user_library(entries), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(_row(page, "front_left")).to_contain_text(label)
        _row(page, "front_left").click()
        choice = page.locator("#initial-materials .initial-pick button").get_by_text(label, exact=True)
        expect(choice).to_have_count(0)
        _save(page)
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")))
        plan = cast(Doc, cast(Doc, stored["scene"])["plan"])
        assert plan["corner_materials"] == {"front_left": {"material": saved_material}}
        page.reload(wait_until="networkidle")
        _opened(page, ROOM)
        expect(_row(page, "front_left")).to_contain_text(label)
        _assert_quiet(watched)


def _corner_priority_setup(tmp_path: Path, *, use_backing: bool, conflict: bool = False) -> tuple[Doc, Doc]:
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    door_entry = next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid")
    hard_entry = next(entry for entry in library.builtin_entries() if entry.id == "hard_surface_average")
    brick_entry = next(entry for entry in library.builtin_entries() if entry.id == "brick_painted")
    assert isinstance(door_entry, FixedEntry) and isinstance(hard_entry, FixedEntry) and isinstance(brick_entry, FixedEntry)
    door = cast(Doc, library.fixed_surface(door_entry).model_dump(mode="json"))
    hard_wall = cast(Doc, library.fixed_surface(hard_entry).model_dump(mode="json"))
    brick_wall = cast(Doc, library.fixed_surface(brick_entry).model_dump(mode="json"))
    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: dict[str, list[Doc]] = {
        wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
        for wall, value in impedance.items()
    }
    room = cast(Doc, scene["room_m"])
    length, height = float(cast(float, room["Lx"])), float(cast(float, room["Lz"]))
    z1_mat = _mount(brick_wall) if use_backing else _mount(hard_wall)
    zones["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.0], "material": door},
        {"area": "rectangle", "id": "z1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": z1_mat},
        {"area": "rectangle", "id": "z2" if conflict else "auto1", "u_m": [3.0, length], "v_m": [0.0, height],
         "material": _mount(brick_wall)},
        {"area": "rectangle", "id": "auto2", "u_m": [2.0, 3.0], "v_m": [2.0, height], "material": _mount(brick_wall)},
    ]
    scene["surface_zones_by_wall"] = zones
    _write(tmp_path, document)
    z1_cfg = {"mode": "search", "backing_entry": "brick_painted", "backing_wall": hard_wall} if use_backing else {"mode": "search"}
    y0_cfg: dict[str, object] = {"z1": z1_cfg, "z2": {"mode": "search"}} if conflict else {
        "z1": z1_cfg, "auto1": {"mode": "fixed"}, "auto2": {"mode": "fixed"}}
    (tmp_path / "designs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps({
        "schema_version": "aosr.zone_design.v1", "scheme_id": ROOM, "zones": {"y0": y0_cfg}, "picked_corners": [],
    }, ensure_ascii=False), encoding="utf-8")
    return document, hard_wall


def _is_back_cut_preview(response: object) -> bool:
    """左後角兩段都切成 1.0、而且帶了每區做法（``zone_design``）的那一次正式預覽。
    打字停半秒，網頁會先送一次只畫外框的暫時預覽（plan_shape.js 的 ``sendPreview``），切角數字一樣、但沒帶每區做法：
    該擋的它回 200、斜牆材料也不是存檔會用的那一種。機器慢時它先回來，只看切角數字就會拿錯（#2087、#2057）。"""
    from playwright.sync_api import Response

    if not isinstance(response, Response) or not response.url.endswith("/api/plan") or response.request.method != "POST":
        return False
    body = response.request.post_data_json
    if not isinstance(body, dict) or not isinstance(body.get("zone_design"), dict):
        return False
    plan = cast(dict[str, object], cast(dict[str, object], body.get("scene") or {}).get("plan") or {})
    back_left = cast(dict[str, object], plan.get("back_left") or {})
    return back_left.get("along_end_m") == 1.0 and back_left.get("along_side_m") == 1.0


@pytest.mark.parametrize("use_backing", [False, True], ids=["mounted-on-wall", "backing-wall"])
def test_search_zone_non_auto_matches_preview_save_and_01_corner_label(
    tmp_path: Path, browser: Browser, use_backing: bool,
) -> None:
    """殘留阻擋（瀏覽器）：有門、z1（mode=search）為一般硬牆、autoN 為油漆磚牆（含貼層／換底材），
    01 斜牆顯示「一般硬牆面 同側牆」，切角預覽與存檔皆寫入一般硬牆。"""
    _, hard_wall = _corner_priority_setup(tmp_path, use_backing=use_backing)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        expect(_row(page, "back_left")).to_contain_text(HARD_SURFACE_LABEL)
        expect(_row(page, "back_left")).to_contain_text("同側牆")
        expect(_row(page, "back_left")).not_to_contain_text("油漆")

        show_setup_tab(page, "room")
        _set_pair(page, "back-end", "1.0", "1.0")
        with page.expect_response(_is_back_cut_preview) as preview:
            _set_pair(page, "back-side", "1.0", "1.0")
        assert preview.value.status == 200, preview.value.text()
        assert preview.value.json()["corner_materials"]["back_left"]["material"] == hard_wall
        _save(page)
        stored = cast(Doc, json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")))
        corners = cast(dict[str, Doc], cast(Doc, cast(Doc, stored["scene"])["plan"])["corner_materials"])
        assert corners["back_left"]["material"] == hard_wall
        _assert_quiet(watched)


def test_conflicting_tier_shows_need_pick_on_unpicked_corner_and_refuses_until_picked(
    tmp_path: Path, browser: Browser,
) -> None:
    """同層底材衝突時，01 未挑斜牆應顯示「請選一個」（不能顯示同側牆），且切角預覽回 422；挑好後預覽與存檔通過。"""
    _corner_priority_setup(tmp_path, use_backing=False, conflict=True)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        expect(_row(page, "back_left")).to_contain_text("請選一個")
        expect(_row(page, "back_left")).not_to_contain_text("同側牆")

        show_setup_tab(page, "room")
        _set_pair(page, "back-end", "1.0", "1.0")
        with page.expect_response(_is_back_cut_preview) as refused:
            _set_pair(page, "back-side", "1.0", "1.0")
        assert refused.value.status == 422

        _row(page, "back_left").click()
        page.locator("#initial-materials .initial-pick button").filter(has_text=HARD_SURFACE_LABEL).click()
        expect(_row(page, "back_left")).to_contain_text(HARD_SURFACE_LABEL)
        expect(_row(page, "back_left")).not_to_contain_text("請選一個")
        _save(page)
        assert watched.page_errors == []
        assert watched.failed_responses and all(item == "422 /api/plan" for item in watched.failed_responses)
        assert all("422" in text for text in watched.console_errors)


def test_whole_wall_measured_side_with_fixed_design_shows_same_and_saves(
    tmp_path: Path, browser: Browser,
) -> None:
    """阻擋 1（瀏覽器）：整面一區（whole_wall）實測側牆設 mode=fixed 時，01 顯示「同側牆」（不誤顯紅字「請選一個」），
    且切角預覽與存檔皆回 200。"""
    from aosr.materials import library
    from aosr.materials.library import FixedEntry

    hard_entry = next(entry for entry in library.builtin_entries() if entry.id == "hard_surface_average")
    assert isinstance(hard_entry, FixedEntry)
    hard_wall = cast(Doc, library.fixed_surface(hard_entry).model_dump(mode="json"))

    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    zones: dict[str, list[Doc]] = {
        wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
        for wall, value in impedance.items()
    }
    zones["y0"] = [{"area": "whole_wall", "material": hard_wall}]
    scene["surface_zones_by_wall"] = zones
    _write(tmp_path, document)
    (tmp_path / "designs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps({
        "schema_version": "aosr.zone_design.v1",
        "scheme_id": ROOM,
        "zones": {"y0": {"whole_wall": {"mode": "fixed"}}},
        "picked_corners": [],
    }, ensure_ascii=False), encoding="utf-8")

    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")
        page.locator("#room-plan").click()
        expect(_row(page, "back_left")).to_contain_text(HARD_SURFACE_LABEL)
        expect(_row(page, "back_left")).to_contain_text("同側牆")
        expect(_row(page, "back_left")).not_to_contain_text("請選一個")

        show_setup_tab(page, "room")
        _set_pair(page, "back-end", "1.0", "1.0")
        with page.expect_response(_is_back_cut_preview) as preview:
            _set_pair(page, "back-side", "1.0", "1.0")
        assert preview.value.status == 200, preview.value.text()
        _save(page)
        _assert_quiet(watched)
