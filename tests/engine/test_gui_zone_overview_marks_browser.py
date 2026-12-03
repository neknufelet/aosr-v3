"""真瀏覽器考「這間房貼什麼」那一頁寫在畫面上的字與記號（#1468 分區 P3）：伺服器的提醒不吞、「＝其他牆面」不亂標、
圖上材料名不讓整張圖畫不出來、換上去的門照實際做法數。

資料全是考卷自己編的：區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，前牆 yL、後牆 y0、左牆 x0 整面一區、
右牆 xL 有門有窗）、合成材料庫（``_sample_material_library``）與考卷自編的構造（``_construction_cases``）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import pick_fixed_row
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _open_overview, _prepare, _settled

_WOOL_LABEL = "48K 玻璃棉 50 mm 貼牆"


def test_a_recorded_pick_that_no_longer_matches_is_said_when_a_batch_replaces_it(tmp_path: Path, browser: Browser) -> None:
    """#1252-b（Astra 補審 #1252 第 4 條）：前牆一區是原牆（固定阻抗），設計設定卻記著選上去的「missing_sample」（材料庫沒有這一筆）。
    改成指定材料玻璃棉套用：伺服器那一句後面接「設計設定記的那一筆…對不上」（後端考卷
    test_gui_zone_modes.py::test_recorded_id_only_affects_the_material_mismatch_note 釘同一情境），回覆的選料代號是空的；
    畫面要照講，不准只寫「改成指定材料」就把紀錄清掉（修前那一句被吞）。"""
    _prepare(tmp_path, {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE,
                        "zones": {"yL": {"auto1": {"mode": "fixed", "picked_entry": "missing_sample"}}}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        wool = cast(str, page.evaluate("label => zoneLibrary.find(entry => entry.label === label).id", _WOOL_LABEL))
        _click_zone(page, "yL/auto1")
        pick_fixed_row(page, wool)
        with page.expect_response(lambda response: response.url.endswith("/api/zone-material/batch")) as batch:
            page.locator("#zone-panel-apply").click()
        change = cast(dict[str, object], batch.value.json()["changes"][0])
        assert change.get("picked_entry") is None and "對不上" in cast(str, change["note"]), change
        _apply_settled(page)
        note = page.locator("#zone-page-note")
        expect(note).to_contain_text("1 區改成「指定材料")
        expect(note).to_contain_text("設計設定記的那一筆「missing_sample」跟這一區現在的材料對不上")
        assert watched.page_errors == [] and watched.console_errors == []


def _apply_settled(page: Page) -> None:
    """套用鈕已經按了（呼叫的人等著那一批的回覆）：等頁面靜下來、小框收起。"""
    _settled(page)
    expect(page.locator("#zone-panel")).to_have_count(0)
