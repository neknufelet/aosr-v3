"""材料庫那一筆刪掉以後，方案裡「鋼板直接貼在棉上」的那一區照樣有提醒（#1468 補審 #1216 第 1 條）。

自編的假房間（``_zone_symmetry_room``），前牆 a 那一塊：自編對照板（沒黏住，不命中）貼在一塊命中的原牆上（鋼板黏棉，
等於材料庫那一筆自編牆板）。存好方案之後把自編牆板從材料庫刪掉：方案裡的鋼板與黏住的背襯都還在，伺服器照構造判仍命中，
修前畫面卻靠「現在的材料庫認不認得那一筆」判，提醒跟著消失。

另一題（#1468 分區線審查 M2）：材料庫那一筆還在，可是限制檢查本身沒做成（伺服器錯誤或斷線，那一份判決沒有
``reference_zones``）：提醒要照材料庫認，照樣出現；修前判決「新鮮」就只看伺服器那一格，提醒全消失。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route

from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_symmetry_room import symmetry_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_vpr_reference import ENTRIES, PLAIN, PLAIN_ID, _write_user_library
from tests.engine.test_gui_vpr_reference_browser import CUTS, WORDS, _map_words, _open_page, _prepare


def _on_bonded_wall() -> dict[str, object]:
    """前牆 a 那一塊：沒黏住的自編對照板貼在命中的原牆（鋼板黏棉，等於材料庫那一筆自編牆板）上。"""
    document = symmetry_document(CUTS)
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])["surface_zones_by_wall"])
    next(zone for zone in zones["x0"] if zone.get("id") == "a")["material"] = {
        "kind": "mounted_on_wall", "layers": PLAIN["layers"], "wall": BONDED_VPR}
    return document


def test_a_zone_built_on_such_a_wall_keeps_its_marks_after_the_library_entry_is_deleted(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path, document=_on_bonded_wall(), left_right_symmetry="off")  # 這一題不考左右對稱，明寫關著
    _write_user_library(tmp_path, tuple(entry for entry in ENTRIES if entry.id == PLAIN_ID))  # 自編牆板刪掉了
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        flagged = page.evaluate('zoneReferenceOnly(zoneList("x0").find(z => z.id === "a").material, "x0", "a")')
        assert flagged is True
        assert _map_words(page, "x0/a") == WORDS["map_words"]
        assert _map_words(page, "x0/b") == []
        assert (watched.console_errors, watched.page_errors) == ([], [])


def _broken_limits(page: Page, failure: str) -> None:
    """限制檢查（/api/zone-limits）每一次都沒做成：伺服器回 500，或連線斷掉。"""
    def fail(route: Route) -> None:
        if failure == "server-error":
            route.fulfill(status=500, content_type="application/json", body='{"error": "考卷讓限制檢查壞掉"}')
        else:
            route.abort()

    page.route("**/api/zone-limits", fail)


@pytest.mark.parametrize("failure", ["server-error", "offline"])
def test_the_marks_stay_when_the_limits_check_itself_fails(tmp_path: Path, browser: Browser, failure: str) -> None:
    """抓沒做成的判決也當伺服器答案（#1468 分區線審查 M2）：材料庫那一筆還在，限制檢查回 500 或斷線，收下的是一份
    ``status: "error"``、沒有 ``reference_zones`` 的判決。圖上 a 那一區的兩行提醒要照材料庫認、照樣出現；b 那一區照舊沒有。"""
    _prepare(tmp_path, document=_on_bonded_wall(), left_right_symmetry="off")  # 這一題不考左右對稱，明寫關著
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _broken_limits(page, failure)
        _open_page(page)
        assert page.evaluate("zoneLimitsFresh() && zoneLimits.status") == "error"
        flagged = page.evaluate('zoneReferenceOnly(zoneList("x0").find(z => z.id === "a").material, "x0", "a")')
        assert flagged is True
        assert _map_words(page, "x0/a") == WORDS["map_words"]
        assert _map_words(page, "x0/b") == []
        assert watched.page_errors == []
