"""「選整面」不准把門窗選進去（選進去，下一次套用就改掉門窗）。材料、房間都是考卷自己編的。
Astra 補審 #1203-1（12-01）：靠顯示名有沒有「門」「窗」認開口，窗改名成「Studio glazing」就不算窗；現在照材料庫的門窗分類認。
Astra 補審 #1272-2（12-01）：開著左右對稱，整面裡的板子跟對面的門互為鏡像，選整面時把門當夥伴加回來；現在夥伴是門窗就不加。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, expect
from pydantic import TypeAdapter

from aosr.materials.library import LibraryEntry, dump_user_library
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine._zone_naming_room import ZONE_NAMING_LIBRARY
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import _shown
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME as SYMMETRY, symmetry_document
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_overview_tasks_browser import _SELECTED, _library, _open_overview, _prepare, _settled
from tests.engine._input_step import in_step


def test_a_renamed_window_is_still_left_out_of_the_whole_face(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    renamed = [dict(entry, label="Studio glazing") if entry["id"] == "sample_window_glass_5mm" else entry
               for entry in cast(list[dict[str, object]], json.loads(json.dumps(ZONE_NAMING_LIBRARY)))]
    adapter: TypeAdapter[tuple[LibraryEntry, ...]] = TypeAdapter(tuple[LibraryEntry, ...])
    (tmp_path / "materials.json").write_text(dump_user_library(adapter.validate_python([*renamed, *SAMPLE_USER_ENTRIES])),
                                             encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        assert _shown(page, "opening") == {"xL/door", "xL/window"}
        page.locator("#zone-whole-xL").click()
        expect(page.locator("#zone-map [data-selected=true]").first).to_be_attached()
        picked = set(cast(list[str], page.evaluate(_SELECTED)))
        assert picked and all(zone.startswith("xL/") for zone in picked), picked
        assert not picked & {"xL/door", "xL/window"}, f"選整面把門窗選進去了：{picked}"
        assert watched.page_errors == []


def test_a_door_mirroring_a_panel_is_not_pulled_into_the_whole_face(tmp_path: Path, browser: Browser) -> None:
    document = symmetry_document({"x0": FRONT_PAIR})
    door = next(entry for entry in ZONE_NAMING_LIBRARY if entry["id"] == "sample_door_solid_26kg")["material"]
    scene = cast(dict[str, dict[str, list[dict[str, object]]]], document["scene"])
    next(zone for zone in scene["surface_zones_by_wall"]["x0"] if zone.get("id") == "a")["material"] = door
    _write(tmp_path, document)
    _library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SYMMETRY)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        assert "x0/a" in _shown(page, "opening")
        page.locator("#zone-whole-x0").click()
        _settled(page)
        expect(page.locator("#zone-map [data-selected=true]").first).to_be_attached()
        picked = set(cast(list[str], page.evaluate(_SELECTED)))
        assert "x0/b" in picked and all(zone.startswith("x0/") for zone in picked), picked
        assert "x0/a" not in picked, f"選整面把鏡像那一扇門當夥伴加回來了：{picked}"
        assert watched.page_errors == []
