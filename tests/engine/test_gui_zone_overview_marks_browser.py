"""真瀏覽器考「這間房貼什麼」那一頁寫在畫面上的字與記號（#1468 分區 P3）：伺服器的提醒不吞、「＝其他牆面」不亂標、
圖上材料名不讓整張圖畫不出來、換上去的門照實際做法數。

資料全是考卷自己編的：區名考卷那間假房間（``_zone_naming_room`` 的 zone-naming-sample，前牆 yL、後牆 y0、左牆 x0 整面一區、
右牆 xL 有門有窗）、合成材料庫（``_sample_material_library``）與考卷自編的構造（``_construction_cases``）。"""
from __future__ import annotations

import json
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, FloatRect, Page, expect

from tests.engine._construction_cases import construction
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_material_steps import check_door_leaf_counts_as_fixed_everywhere, pick_fixed_row, wait_candidates_shown
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _open_overview, _prepare, _settled
from tests.engine._input_step import in_step
from tests.engine._zone_symmetry_room import NAME as SYMMETRY, symmetry_document
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write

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


Doc = dict[str, object]


def _zone_in(document: Doc, wall: str, zone: str) -> Doc:
    zones = cast(dict[str, list[Doc]], cast(Doc, document["scene"])["surface_zones_by_wall"])
    return next(item for item in zones[wall] if item.get("id") == zone)


def _with_original(tmp_path: Path, zones: Doc, edit: Callable[[Doc, Doc], None]) -> None:
    """樣本方案另存一份原方案 ``before``，設計設定指著它；``edit(現在這一份, 原方案)`` 改兩份裡的區。"""
    _prepare(tmp_path, {"scheme_id": SAMPLE, "original_scheme_id": "before", "zones": zones})
    path = tmp_path / "schemes" / f"{SAMPLE}.json"
    now = cast(Doc, json.loads(path.read_bytes()))
    before = cast(Doc, json.loads(path.read_bytes())) | {"scheme_id": "before"}
    edit(now, before)
    (path.parent / "before.json").write_text(json.dumps(before), encoding="utf-8")
    path.write_text(json.dumps(now), encoding="utf-8")


def _batch_change(page: Page) -> Doc:
    """按套用，回那一批回覆裡的第一區。"""
    with page.expect_response(lambda response: response.url.endswith("/api/zone-material/batch")) as batch:
        page.locator("#zone-panel-apply").click()
    return cast(Doc, batch.value.json()["changes"][0])


def test_a_matching_record_adds_no_server_sentence_when_the_zone_goes_to_the_program(tmp_path: Path, browser: Browser) -> None:
    """#1468 分區 P3 L1（a）：前牆 auto1 現在是選上去的自編板（材料庫有這一筆，設計設定記著它、對得上），原方案那一區是原牆。
    改成最佳化材料套用：伺服器放回原牆，回覆的選料代號是空的（只有單獨構造才回），但紀錄沒有對不上；畫面不多一句沒標區名的
    「這一區放回原牆」（修前只要記著代號、回覆沒帶，就把伺服器那一句加上去）。"""
    panel = construction("rigid", id="kept_panel", label="自編留著板")
    _with_original(tmp_path, {"yL": {"auto1": {"mode": "fixed", "picked_entry": "kept_panel"}}},
                   lambda now, before: _zone_in(now, "yL", "auto1").update(
                       material={"kind": "assembly", "layers": panel["layers"], "backing": panel["backing"]}))
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/kept_panel", data=panel).ok
        _open_overview(page)
        _click_zone(page, "yL/auto1")
        page.locator("#zone-panel-mode-search").check()
        wait_candidates_shown(page)
        change = _batch_change(page)
        assert change.get("picked_entry") is None and change["note"] == "這一區放回原牆" and not change.get("picked_mismatch"), change
        _apply_settled(page)
        note = page.locator("#zone-page-note")
        expect(note).to_contain_text("1 區改成「最佳化材料」")
        expect(note).not_to_contain_text("這一區放回原牆")
        assert watched.page_errors == [] and watched.console_errors == []


def _unmount_original_ceiling(now: Doc, before: Doc) -> None:
    """原方案天花 z1 是貼棉之前那一塊（樣本方案那一區貼層背後的天花板），現在這一份照樣本（貼了棉）。"""
    zone = _zone_in(before, "ceiling", "z1")
    zone["material"] = cast(Doc, zone["material"])["wall"]


def test_a_record_that_no_longer_matches_is_said_even_when_the_pick_equals_the_original(tmp_path: Path, browser: Browser) -> None:
    """#1468 分區 P3 L1（b）：天花 z1 現在是天花板貼了棉，設計設定卻記著「missing_sample」（材料庫沒有這一筆），原方案那一區是沒貼的天花板。
    改成指定材料「天花 礦纖板＋泡棉 45 mm＋22 cm 空腔」（跟原方案那一區一模一樣）套用：伺服器回「跟原本一樣」、說明後面接
    「…對不上」；畫面除了「選的跟原本一樣」，還要講對不上（修前回覆是 same_as_original 就把那一句吞掉）。"""
    _with_original(tmp_path, {"ceiling": {"z1": {"mode": "fixed", "picked_entry": "missing_sample"}}}, _unmount_original_ceiling)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "ceiling/z1")
        pick_fixed_row(page, "sample_ceiling_board_foam45_gap22cm")
        change = _batch_change(page)
        assert change["same_as_original"] is True and "對不上" in cast(str, change["note"]), change
        _apply_settled(page)
        note = page.locator("#zone-page-note")
        expect(note).to_contain_text("選的跟原本一樣")
        expect(note).to_contain_text("設計設定記的那一筆「missing_sample」跟這一區現在的材料對不上")
        assert watched.page_errors == [] and watched.console_errors == []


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


def test_a_door_picked_onto_a_plain_wall_zone_counts_as_a_specified_material(tmp_path: Path, browser: Browser) -> None:
    """#1247-e（Astra 補審 #1247 第 5 條）：自編一筆門窗組的構造「新隔音門」，指定給後牆一塊原本是牆的區。那一區的做法是指定材料
    （使用者選上去的）：圖上畫指定材料、頁底算進「指定材料」，不准算成初始材質的「門 2 扇」（修前只看名字認門，就算成門）。
    房間本來那一扇門照舊是門（考卷那間房的右牆有門有窗）。"""
    _prepare(tmp_path)
    door = construction("rigid", "door_window", id="new_door", label="新隔音門")
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/new_door", data=door).ok
        _open_overview(page)
        expect(page.locator("#zone-result-opening")).to_contain_text("門 1 扇")
        _click_zone(page, "y0/auto2")
        pick_fixed_row(page, "new_door")
        page.locator("#zone-panel-apply").click()
        _apply_settled(page)
        assert page.evaluate("zoneSetting('y0', 'auto2').picked_entry") == "new_door"
        expect(page.locator("#zone-map [data-wall='y0'][data-zone='auto2']")).to_have_attribute("data-shown", "fixed")
        expect(page.locator("#zone-map [data-wall='xL'][data-zone='door']")).to_have_attribute("data-shown", "opening")
        assert "y0/auto2" in cast(str, page.locator("#zone-result-fixed").get_attribute("data-zones")).split()
        expect(page.locator("#zone-result-opening")).to_contain_text("門 1 扇")
        expect(page.locator("#zone-result-opening")).not_to_contain_text("門 2 扇")
        check_door_leaf_counts_as_fixed_everywhere(page)
        assert watched.page_errors == [] and watched.console_errors == []


_BLOCKED = "上一個動作還沒做完，這一次沒有儲存；等它做完再按一次"


def test_the_kept_blocked_words_go_only_at_a_real_control_and_take_the_copied_line_with_them(tmp_path: Path, browser: Browser) -> None:
    """#1196-b（Astra 補審 #1196 第 4 條）：「開始挑材料」被擋那一句留在頁上（zonePageKeep）。①點一下那一句所在那一行右端的空白（說明字的段落，
    不是控制項、看得到；新介面的頁首藏起來了點不到，#1342）：那一句還在（修前點哪裡都清）；點圖上一區才拿掉。②同一句輸入頁訊息列也講了
    （照抄進這一頁的那一份，zonePageSay）：點圖上一區，兩份一起拿掉，不准拿掉留著的那一句之後照抄那一份又露出同一句（修前只清留著的那一句）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        said = page.locator("#zone-page-said")
        page.evaluate("text => window.zonePageKeep(text)", _BLOCKED)
        expect(said).to_have_text(_BLOCKED)
        # 頁面忙著的時候按的本來就不清（forgetKept 看 inputBusy）：先確定不忙，修前那一下才會清、這一題才咬得到。
        assert page.evaluate("inputBusy") is False
        box = said.bounding_box()
        assert box is not None
        said.click(position={"x": box["width"] - 4, "y": box["height"] / 2})
        expect(said).to_have_text(_BLOCKED)
        _click_zone(page, "xL/auto1")
        expect(said).to_have_count(0)
        page.evaluate("text => { window.zonePageSay(text, 'notice'); window.zonePageKeep(text); }", _BLOCKED)
        expect(said).to_have_text(_BLOCKED)
        _click_zone(page, "xL/auto2")
        expect(said).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []


def _overlapping(first: FloatRect, second: FloatRect) -> bool:
    """兩個字的外框有沒有疊到（審查 L3 補：修前同座標的「喇叭」與「主位」兩個字印在同一個位置，字對了卻看不出哪個是哪個）。"""
    return (first["x"] < second["x"] + second["width"] and second["x"] < first["x"] + first["width"]
            and first["y"] < second["y"] + second["height"] and second["y"] < first["y"] + first["height"])


def test_a_speaker_and_the_seat_at_the_same_spot_on_a_side_wall_keep_their_own_labels(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 Astra L3：左右對稱考卷那間假房間（前牆 x0、兩側牆 y0／yL），把左喇叭挪到跟主位同一個 x。側牆地板線下面
    投影到同一個橫座標的喇叭與主位，標籤各寫各的：一個「喇叭」、一個「主位」（修前用座標回找第一筆，兩個都寫「喇叭」），
    而且兩個字的外框不准疊在一起（審查補：修前兩個字印在同一個位置）。右喇叭在別的 x，照寫「喇叭」。"""
    document = symmetry_document()
    seat = next(point for point in cast(list[dict[str, object]], cast(dict[str, object], document["receiver_set"])["points"])
                if point["role"] == "primary")
    speakers = cast(dict[str, dict[str, float]], document["speakers"])
    speakers["left"]["x"] = cast(list[float], seat["position_m"])[0]
    _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SYMMETRY)
        in_step(page, "#zone-page-open").click()
        expect(page.locator("#zone-map")).to_be_visible()
        _settled(page)
        for wall in ("y0", "yL"):
            marks = page.locator(f"#zone-map g.zv-face[data-face='{wall}'] .zv-mark-label")
            labels = marks.all_text_contents()
            assert sorted(labels) == ["主位", "喇叭", "喇叭"], (wall, labels)
            boxes = [box for box in (mark.bounding_box() for mark in marks.all()) if box is not None]
            assert len(boxes) == len(labels), (wall, boxes)
            for first, second in combinations(boxes, 2):
                assert not _overlapping(first, second), f"{wall} 上兩個記號的字疊在一起：{first} 與 {second}"
        assert watched.page_errors == []
