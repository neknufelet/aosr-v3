"""01「初始材質」的門窗那一列就地改（老闆 12-01：「按門窗會跑到第三項貼什麼…我明明現在在空房」）：按下去在 01 打開，
不換到 03；在前牆加一個門、改寬、換成窗、刪掉，每一步存檔後方案那一面逐欄核。方案是考卷自編的那一間（不是老闆的房間）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Locator, Page, expect

from aosr.materials.library import builtin_entries, fixed_surface
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write

Doc = dict[str, object]
DOOR = "door_wood_solid"
WINDOW = "glass_single_3mm"


def _material(entry_id: str) -> Doc:
    entry, = [item for item in builtin_entries() if item.id == entry_id]
    material = fixed_surface(entry)
    assert material is not None
    dumped = cast(Doc, material.model_dump(mode="json"))
    if dumped.get("kind") != "measured_impedance":
        return dumped
    # 實測表空白的虛部當 0（方案檔不收空白，進物理時本來就這樣補）。
    points = cast(list[Doc], dumped["points"])
    return dumped | {"points": [point | {"imag_pa_s_m": point.get("imag_pa_s_m") or 0.0} for point in points]}


def _front(tmp_path: Path) -> list[Doc]:
    """存好的方案前牆（喇叭靠的 x 起點牆）那幾區。"""
    stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
    zones = stored["scene"].get("surface_zones_by_wall", {})
    return cast(list[Doc], zones.get("x0", []))


def _openings(tmp_path: Path, entry_id: str) -> list[Doc]:
    wanted = _material(entry_id)
    return [zone for zone in _front(tmp_path) if zone["material"] == wanted]


def _row(page: Page) -> Locator:
    return page.locator('#initial-materials .initial-row[data-group="openings"]')


def test_doors_and_windows_are_edited_in_place_on_01(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(_row(page)).to_contain_text("沒有")
        _row(page).click()
        assert page.evaluate("document.body.dataset.step") == "01"
        assert "step=03" not in page.url
        editor = page.locator(".initial-openings")
        expect(editor).to_be_visible()
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        _save(page)
        door, = _openings(tmp_path, DOOR)
        assert door["area"] == "rectangle"
        u, v = cast(list[float], door["u_m"]), cast(list[float], door["v_m"])
        assert round(u[1] - u[0], 6) == 0.9 and v == [0.0, 2.1]
        line = editor.locator(".initial-opening")
        width = line.get_by_label("寬")
        width.fill("1.0")
        width.press("Tab")
        expect(line.get_by_label("寬")).to_have_value("1")
        _save(page)
        door, = _openings(tmp_path, DOOR)
        u = cast(list[float], door["u_m"])
        assert round(u[1] - u[0], 6) == 1.0
        line.get_by_label("種類").select_option(WINDOW)
        expect(_row(page)).to_contain_text("窗 1")
        _save(page)
        assert _openings(tmp_path, DOOR) == [] and len(_openings(tmp_path, WINDOW)) == 1
        editor.locator(".initial-opening").get_by_role("button", name="刪掉").click()
        expect(_row(page)).to_contain_text("沒有")
        _save(page)
        assert _openings(tmp_path, WINDOW) == []
        assert page.evaluate("document.body.dataset.step") == "01"
        _assert_quiet(watched)


def test_an_opening_that_does_not_fit_says_why_and_keeps_the_wall(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _row(page).click()
        editor = page.locator(".initial-openings")
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        height = editor.locator(".initial-opening").get_by_label("高")
        height.fill("9")
        height.press("Tab")
        expect(page.locator("#initial-openings-note")).to_contain_text("要在牆內")
        expect(editor.locator(".initial-opening").get_by_label("高")).to_have_value("2.1")
        _assert_quiet(watched)
