"""Astra 補審 #1203-1（12-01）：「選整面」靠材料的顯示名有沒有「門」「窗」排除開口；把考卷的玻璃窗改名成「Studio glazing」，
修前右牆整面多選進那一扇窗，下一次套用就改掉窗。現在照材料庫的門窗分類認。材料、房間都是考卷自己編的。"""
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
from tests.engine.test_gui_zone_overview_tasks_browser import _SELECTED, _open_overview, _prepare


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
