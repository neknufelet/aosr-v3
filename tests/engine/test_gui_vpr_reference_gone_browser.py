"""材料庫那一筆刪掉以後，方案裡「鋼板直接貼在棉上」的那一區照樣有提醒（#1468 補審 #1216 第 1 條）。

自編的假房間（``_zone_symmetry_room``），前牆 a 那一塊：自編對照板（沒黏住，不命中）貼在一塊命中的原牆上（鋼板黏棉，
等於材料庫那一筆自編牆板）。存好方案之後把自編牆板從材料庫刪掉：方案裡的鋼板與黏住的背襯都還在，伺服器照構造判仍命中，
修前畫面卻靠「現在的材料庫認不認得那一筆」判，提醒跟著消失。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser

from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_symmetry_room import symmetry_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_vpr_reference import ENTRIES, PLAIN, PLAIN_ID, _write_user_library
from tests.engine.test_gui_vpr_reference_browser import CUTS, WORDS, _map_words, _open_page, _prepare


def test_a_zone_built_on_such_a_wall_keeps_its_marks_after_the_library_entry_is_deleted(tmp_path: Path, browser: Browser) -> None:
    document = symmetry_document(CUTS)
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])["surface_zones_by_wall"])
    next(zone for zone in zones["x0"] if zone.get("id") == "a")["material"] = {
        "kind": "mounted_on_wall", "layers": PLAIN["layers"], "wall": BONDED_VPR}
    _prepare(tmp_path, document=document, left_right_symmetry="off")  # 這一題不考左右對稱，明寫關著
    _write_user_library(tmp_path, tuple(entry for entry in ENTRIES if entry.id == PLAIN_ID))  # 自編牆板刪掉了
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        flagged = page.evaluate('zoneReferenceOnly(zoneList("x0").find(z => z.id === "a").material, "x0", "a")')
        assert flagged is True
        assert _map_words(page, "x0/a") == WORDS["map_words"]
        assert _map_words(page, "x0/b") == []
        assert (watched.console_errors, watched.page_errors) == ([], [])
