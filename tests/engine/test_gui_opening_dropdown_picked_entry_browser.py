"""01「加哪一種」門窗下拉照伺服器 /api/input-defaults 的 new_openings 分流（#1985 後端、#2010 畫面）：內建與自己做的門窗都列
（設計器存的構造也列），厚窗簾、收起來的 3 mm 玻璃不列。

關鍵防坑（#1631、PR #1997）：01 放上設計器存的門窗時，同一步要把選了哪一筆（picked_entry）記進每一區的做法；沒記的話限制判決
只說「看不出」，網頁認不出它是門窗，之後再切這面牆會把它裁掉。考法：放自建窗 → 同一面再加一扇門（切牆）→ 判決照樣是「認得是哪一筆」、
窗還在、加的門避開它；存檔、重新整理後還認得。方案與材料都是考卷自編的（#314）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_initial_openings_browser import _STUDIO_WINDOW, _open_openings, _row
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write

Doc = dict[str, object]
STUDIO = cast(str, _STUDIO_WINDOW["id"])
# 門跟窗的層要不一樣：材料一模一樣時照材料認不出是哪一筆。
OWN_DOOR: Doc = {**_STUDIO_WINDOW, "id": "exam_own_door", "label": "自編隔音門",
                 "layers": [{"kind": "board", "surface_mass_kg_m2": 32.0, "resistance_pa_s_m": 0.0, "thickness_m": 0.045}]}
FROZEN = "glass_single_3mm"
CURTAIN = "curtain_heavy_cotton_draped"


def _offered(page: Page) -> list[str]:
    return cast(list[str], page.locator(".initial-openings").get_by_label("加哪一種").locator("option")
                .evaluate_all("options => options.map(option => option.value)"))


def _add(page: Page, wall_label: str, entry_id: str) -> None:
    editor = page.locator(".initial-openings")
    editor.get_by_label("加在哪面牆").select_option(label=wall_label)
    editor.get_by_label("加哪一種").select_option(entry_id, timeout=5000)
    editor.locator("#initial-opening-add").click()
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")


def _studio_zone(page: Page) -> str:
    found = page.evaluate("""id => (scheme.scene.surface_zones_by_wall.x0 || []).filter(zone =>
        zoneDesign?.zones?.x0?.[zone.id]?.picked_entry === id).map(zone => zone.id)""", STUDIO)
    assert isinstance(found, list) and len(found) == 1, found
    return cast(str, found[0])


def _verdict(page: Page, key: str) -> object:
    page.wait_for_function("zoneLimitsFresh()")
    return page.evaluate("key => zoneLimits.picked_constructions?.x0?.[key]?.state ?? null", key)


def test_the_dropdown_follows_new_openings(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/{STUDIO}", data=_STUDIO_WINDOW).ok
        page.reload()
        _opened(page, ROOM)
        _open_openings(page)
        rows = cast(list[Doc], page.request.get(f"{base}/api/input-defaults").json()["new_openings"])
        assert {"id": STUDIO, "label": "Studio glazing", "kind": "window"} in rows
        offered = _offered(page)
        assert offered == [row["id"] for row in rows], offered
        assert CURTAIN not in offered and FROZEN not in offered
        assert watched.page_errors == []


def test_a_designer_window_keeps_its_picked_entry_through_a_later_cut(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        for entry in (_STUDIO_WINDOW, OWN_DOOR):
            assert page.request.put(f"{base}/api/materials/{entry['id']}", data=entry).ok
        page.reload()
        _opened(page, ROOM)
        _open_openings(page)
        _add(page, "前牆", STUDIO)
        expect(_row(page)).to_contain_text("窗 1")
        key = _studio_zone(page)
        assert _verdict(page, key) == "picked"
        # 同一面再加一扇（設計器存的）門：切的是同一面牆。窗還認得，門照門的大小貼地、避開窗。
        _add(page, "前牆", cast(str, OWN_DOOR["id"]))
        expect(_row(page)).to_contain_text("門 1 · 窗 1")
        assert _studio_zone(page) == key
        assert _verdict(page, key) == "picked", "切牆之後自建窗被當成看不出（#1631）"
        door = page.evaluate("""id => { const zone = scheme.scene.surface_zones_by_wall.x0.find(item =>
            zoneDesign?.zones?.x0?.[item.id]?.picked_entry === id); return zone && [zone.v_m, zone.u_m[1] - zone.u_m[0]]; }""",
                             OWN_DOOR["id"])
        assert door is not None and door[0][0] == 0 and round(door[1], 6) == 0.9, door
        _save(page, design=True)
        stored = json.loads((tmp_path / "designs" / f"{ROOM}.json").read_text(encoding="utf-8"))
        assert stored["zones"]["x0"][key] == {"mode": "fixed", "picked_entry": STUDIO}, stored["zones"]["x0"]
        page.reload()
        _opened(page, ROOM)
        assert _verdict(page, key) == "picked"
        expect(_row(page)).to_contain_text("門 1 · 窗 1")
        assert watched.page_errors == []
