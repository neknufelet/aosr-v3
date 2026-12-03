"""真瀏覽器考「這間房貼什麼」那一頁寫在畫面上的字與記號（#1468 分區 P3）：伺服器的提醒不吞、「＝其他牆面」不亂標、
圖上材料名不讓整張圖畫不出來、換上去的門照實際做法數。

資料全是考卷自己編的：區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，前牆 yL、後牆 y0、左牆 x0 整面一區、
右牆 xL 有門有窗）、合成材料庫（``_sample_material_library``）與考卷自編的構造（``_construction_cases``）。"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from tests.engine._construction_cases import construction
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


def test_a_mixed_pick_gets_no_same_as_rule_mark_when_one_zone_would_keep_a_different_list(tmp_path: Path, browser: Browser) -> None:
    """#1203-a（Astra 補審 #1203 第 2 條）：其他牆面是最佳化材料「48K＋不貼」（13 區）；後牆一區另外是「24K＋不貼」，左牆整面不貼。
    兩區一起選（做法不同，面板一開始什麼都沒點）：按最佳化材料的話 24K 那一區照樣是自己那一份，套用後跟其他牆面不一樣，
    所以「最佳化材料」那一項不准標「＝其他牆面」（修前還沒點就直接當一樣）。只選一塊照規則的區：照標。"""
    short = {"mode": "search", "allowed": ["glass_wool_48k", "none"]}
    _prepare(tmp_path, {"schema_version": "aosr.zone_design.v1", "scheme_id": SAMPLE, "left_right_symmetry": "off", "zones": {
        "yL": dict.fromkeys(("z3", "auto1", "auto2"), short),
        "y0": {**dict.fromkeys(("z1", "auto2", "auto3", "auto4"), short), "auto1": {"mode": "search", "allowed": ["glass_wool_24k", "none"]}},
        "xL": dict.fromkeys((f"auto{n}" for n in range(1, 7)), short),
        "x0": {"whole_wall": {"mode": "keep_original"}}}})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        expect(page.locator("#zone-rule")).to_have_attribute("data-mode", "search")
        _click_zone(page, "y0/auto1")
        _click_zone(page, "x0/whole_wall")
        expect(page.locator("#zone-panel-option-search")).to_be_visible()
        expect(page.locator("#zone-panel-mode-search")).not_to_be_checked()
        expect(page.locator("#zone-panel-same")).to_have_count(0)
        page.locator("#zone-panel-cancel").click()
        expect(page.locator("#zone-panel")).to_have_count(0)
        _click_zone(page, "yL/z3")
        expect(page.locator("#zone-panel-option-search #zone-panel-same")).to_have_text("＝其他牆面")
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_material_named_only_brackets_is_written_on_the_map_and_the_map_still_draws(tmp_path: Path, browser: Browser) -> None:
    """#1247-d（Astra 補審 #1247 第 4 條）：材料庫收名字「（）」的構造。把它指定給前牆左邊那一大塊（另外指定，圖上寫材料名）：
    整張圖照樣重畫（修前照括號斷行後一行都不剩，拿空的那一行量字丟錯，頁面停在上一次的樣子、最上面寫「畫不出來」），
    那一塊寫整個名字。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/bracket_panel", data=construction("rigid", id="bracket_panel", label="（）")).ok
        _open_overview(page)
        _click_zone(page, "yL/z1")
        pick_fixed_row(page, "bracket_panel")
        page.locator("#zone-panel-apply").click()
        _apply_settled(page)
        zone = page.locator("#zone-map [data-wall='yL'][data-zone='z1']")
        expect(zone).to_have_attribute("data-shown", "fixed")
        expect(zone.locator(".zv-fixed-label")).to_have_text("（）")
        expect(page.locator("#zone-page-broken")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []
