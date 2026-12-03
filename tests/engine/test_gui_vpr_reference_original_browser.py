"""原牆本身就是使用者自己的「鋼板直接貼在棉上」構造、那一區沒動（state original）時，分區圖照樣有可信範圍提醒
（#1468 分區 P3 #1247-f，Astra 補審 #1247 第 6 條）。

審查原文：自訂鋼板黏泡棉構造，原方案與現有牆面都用它；後端認出那一筆、判為 original，也確認該顯示提醒，前端
``zoneReferenceOnly`` 卻回 false（同一筆只把狀態改成 picked 就回 true）。分區線改寫後，限制檢查做成時照伺服器依方案裡
那一區實際構造判的 ``reference_zones``；判決在路上或限制檢查本身沒做成時照材料庫認「貼上去的那一筆，或原本的面本身」。
兩條路都要認得這一區。

資料全是考卷自己編的：左右對稱考卷那間假房間（``_zone_symmetry_room``），前牆 a 那一塊的原牆換成自編構造
「自編鋼板黏泡棉」（``_bonded_backing_cases`` 的 2.5 mm 鋼板＋黏住的 10 cm 美耐皿，背後剛性），材料庫裡它是一筆構造
（kind construction），另放一筆沒黏住的自編對照板。b 那一塊照舊（對照組）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser
from pydantic import TypeAdapter

from aosr.materials.library import LibraryEntry
from tests.engine._bonded_backing_cases import BONDED_VPR, MELAMINE_BONDED, STEEL_2_5MM
from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_symmetry_room import symmetry_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_vpr_reference import ENTRIES, PLAIN_ID, _write_user_library
from tests.engine.test_gui_vpr_reference_browser import CUTS, WORDS, _map_words, _open_page, _prepare
from tests.engine.test_gui_vpr_reference_gone_browser import _broken_limits

OWN_VPR = "my_vpr"
_ENTRY: TypeAdapter[LibraryEntry] = TypeAdapter(LibraryEntry)
_FLAGGED = 'zoneReferenceOnly(zoneList("x0").find(z => z.id === "a").material, "x0", "a")'


def _original_vpr_room(tmp_path: Path) -> None:
    """前牆 a 那一塊的原牆就是自編鋼板黏泡棉；材料庫只有那一筆構造與沒黏住的對照板（沒有同內容的固定材料可以對）。"""
    document = symmetry_document(CUTS)
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])["surface_zones_by_wall"])
    next(zone for zone in zones["x0"] if zone.get("id") == "a")["material"] = BONDED_VPR
    _prepare(tmp_path, document=document, left_right_symmetry="off")  # 這一題不考左右對稱，明寫關著
    own = _ENTRY.validate_python(construction("rigid", id=OWN_VPR, label="自編鋼板黏泡棉", layers=[STEEL_2_5MM, MELAMINE_BONDED]))
    _write_user_library(tmp_path, (*(entry for entry in ENTRIES if entry.id == PLAIN_ID), own))


def test_an_untouched_wall_that_is_the_users_own_bonded_construction_gets_the_marks(tmp_path: Path, browser: Browser) -> None:
    """限制檢查做成（照伺服器的 reference_zones）：a 那一區沒動、原牆就是那一筆構造，圖上材料字下面兩行提醒要在；b 沒有。"""
    _original_vpr_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_page(page)
        assert page.evaluate("zoneLimitsFresh() && zoneLimits.status") == "checked"
        assert OWN_VPR in page.evaluate("zoneReference?.ids ?? []")  # 材料庫認得這一筆是這一類（內建也有一筆，不比整份）
        assert page.evaluate(_FLAGGED) is True
        assert _map_words(page, "x0/a") == WORDS["map_words"]
        assert _map_words(page, "x0/b") == []
        assert (watched.console_errors, watched.page_errors) == ([], [])


@pytest.mark.parametrize("failure", ["server-error", "offline"])
def test_the_untouched_own_construction_keeps_its_marks_when_the_limits_check_fails(
        tmp_path: Path, browser: Browser, failure: str) -> None:
    """限制檢查沒做成（回 500 或斷線，判決沒有 reference_zones）：照材料庫認「原本的面本身」，原牆是那一筆構造
    （kind construction，不是固定材料）也要認得，a 那一區兩行提醒照樣在；b 沒有（修前後備只找固定材料，回 false）。"""
    _original_vpr_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _broken_limits(page, failure)
        _open_page(page)
        assert page.evaluate("zoneLimitsFresh() && zoneLimits.status") == "error"
        assert page.evaluate(_FLAGGED) is True
        assert _map_words(page, "x0/a") == WORDS["map_words"]
        assert _map_words(page, "x0/b") == []
        assert watched.page_errors == []
