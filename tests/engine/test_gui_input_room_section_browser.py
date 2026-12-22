"""輸入頁第 1 段「房間和擺位」（#1265）：圖邊的長寬高、四種圖、右卡「這間房現在」逐行、兩個摺疊、高度與「同一格只在一個地方」。

方案資料都是這裡自己編的（_furniture_cases 的手定房間改尺寸與代號）；算過的結果用考卷的假計算或控制組結果。"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine import _furniture_cases as cases, _speaker_setup_cases as speaker_cases
from tests.engine._finish_page_case import wait_held
from tests.engine._input_page_steps import (add_furniture, archive_scheme, no_autosave, open_example_scheme, open_fact_editor, open_fold, open_scheme, press_save, put_room_directly, set_room, show_view)
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_archive_browser import _confirm
from tests.engine.test_gui_browser import _assert_quiet, _copy_runner, _open, _serve, browser as browser, result as result
from tests.engine.test_gui_home_page_visual import LABEL_PX_JS
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine.test_gui_input_setup_browser import _filled
from tests.engine.test_gui_speaker_setup_browser import MOUNTS
from tests.engine.test_scheme_pipeline import _run_control
from tests.engine._input_step import in_step, show_setup_tab

ROOM = "room-facts"
BEFORE = "room-before"
RUN = "7" * 32
VIEWS = ("plan-xy", "plan-xz", "zoom-xy", "zoom-xz")
NEVER = ""  # #1265 說明字瘦身：還沒算過只留左邊的標籤，右邊不再寫怎麼算
Doc = dict[str, object]


def _room(name: str) -> Doc:
    """喇叭靠 x 起點牆（x=1、y=2 與 4），主位 (3, 3, 1.2)、周圍一個點；房間長 7、寬 6、高 3.2。"""
    document = cases.document(facing="west")
    document["scheme_id"] = name
    cast(Doc, document["scene"])["room_m"] = {"Lx": 7.0, "Ly": 6.0, "Lz": 3.2}
    return document


def _write(root: Path, document: Doc) -> Path:
    path = root / "schemes" / f"{document['scheme_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    return path


def _ready(page: Page) -> None:
    page.wait_for_function("document.body.dataset.inputReady === 'true'")


def _opened(page: Page, name: str) -> None:
    open_scheme(page, name)
    page.wait_for_function("name => document.getElementById('save-id').value === name", arg=name)
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")


def _reopen(page: Page, name: str) -> None:
    page.reload()
    _ready(page)
    _opened(page, name)


def _save(page: Page, *, design: bool = False) -> None:
    """按「儲存」，等存檔那一個 PUT 回來；``design``：這一次要帶每一區的做法（#1468 起跟方案一起送，在本文的 zone_design 那一格）。"""
    with page.expect_response(lambda r: r.url.endswith(f"/api/schemes/{ROOM}") and r.request.method == "PUT") as saved:
        press_save(page)
    assert saved.value.ok, saved.value.text()
    if design:
        assert "zone_design" in cast(dict[str, object], saved.value.request.post_data_json)
    page.wait_for_function("!document.querySelector('main').inert && !inputBusy")


def _box(page: Page, selector: str) -> dict[str, float]:
    box = page.locator(selector).bounding_box()
    assert box is not None, selector
    return cast(dict[str, float], box)


def _stored(root: Path, folder: str) -> Doc:
    return cast(Doc, json.loads((root / folder / f"{ROOM}.json").read_text(encoding="utf-8")))


def test_size_boxes_sit_in_the_room_group_beside_the_drawing_and_a_new_size_saves(tmp_path: Path, browser: Browser) -> None:
    """#1342 定稿 01 房間：長寬高三格住在右邊面板「房間」那一組（尺寸那一列），在圖的右邊、不壓在圖上。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _in_room_group(page, "#plan-drawings")
        expect(in_step(page, "#fact-room-text")).to_have_text("寬 6（Ly）× 深 7（Lx）× 高 3.2 公尺")
        set_room(page, "Lx", "7.5")
        expect(in_step(page, "#fact-room-text")).to_have_text("寬 6（Ly）× 深 7.5（Lx）× 高 3.2 公尺")
        _save(page)
        assert cast(Doc, cast(Doc, _stored(tmp_path, "schemes")["scene"])["room_m"])["Lx"] == 7.5
        _reopen(page, ROOM)
        expect(in_step(page, "#room-Lx")).to_have_value("7.5")
        expect(in_step(page, "#fact-room-text")).to_have_text("寬 6（Ly）× 深 7.5（Lx）× 高 3.2 公尺")
        _assert_quiet(watched)


@pytest.mark.parametrize("view", ("plan-xy", "plan-xz"))
def test_each_view_button_shows_only_its_drawing(tmp_path: Path, browser: Browser, view: str) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        in_step(page, "#zoom-xz circle").first.wait_for(state="attached")
        expect(in_step(page, "#view-plan-xy")).to_have_attribute("aria-pressed", "true")
        in_step(page, f"#view-{view}").click()
        for other in ("plan-xy", "plan-xz"):  # 聆聽區放大那兩張不在 01 了（老闆 12-01）
            pressed = "true" if other == view else "false"
            expect(in_step(page, f"#view-{other}")).to_have_attribute("aria-pressed", pressed)
            if other == view:
                expect(page.locator(f"#{other}")).to_be_visible()
            else:
                expect(page.locator(f"#{other}")).to_be_hidden()
        # 露出來的那一張字照樣量得到、不小於 12 像素；喇叭與座位淡淡畫、按不到也拿不到焦點（01 只設空間，老闆 12-01）。
        sizes = cast(list[float], page.locator(f"#{view}").evaluate(LABEL_PX_JS))
        assert sizes and all(size >= 12 for size in sizes), sizes
        marker = page.locator(f"#{view} g[data-keys]").first
        assert marker.get_attribute("tabindex") is None and marker.get_attribute("pointer-events") == "none"
        _assert_quiet(watched)


SIZE_LABELS = {"Lx": "長 Lx 最少（公尺）", "Ly": "寬 Ly 最少（公尺）", "Lz": "高 Lz 最少（公尺）"}


def _in_room_group(page: Page, drawing_selector: str) -> None:
    drawing = _box(page, drawing_selector)
    show_setup_tab(page, "room")
    for key in ("Ly", "Lx", "Lz"):
        # #1264 第四刀：看得到的是範圍兩格，房間本身那一格藏著（只給程式讀寫）。
        expect(in_step(page, f"#fact-room #room-{key}")).to_be_hidden()
        for kind in ("min", "max"):
            expect(page.locator(f"#fact-room #room-{kind}-{key}")).to_be_visible()
            assert _box(page, f"#room-{kind}-{key}")["x"] >= drawing["x"] + drawing["width"], (kind, key)


def test_size_boxes_stay_in_the_room_group_in_every_view(tmp_path: Path, browser: Browser) -> None:
    """換看哪一張圖（側面、兩張放大、3D）：同一組長寬高三格（同一批元素）照樣在面板裡、各只有一個；改了照樣連動。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        boxes = {key: in_step(page, f"#room-min-{key}").element_handle() for key in SIZE_LABELS}
        for view in (*VIEWS[1:], "room-3d"):
            show_view(page, view)
            _in_room_group(page, f"#{view}")
            for key, word in SIZE_LABELS.items():
                expect(page.get_by_label(word)).to_have_count(1)
                assert boxes[key].evaluate(f"node => node === document.getElementById('room-min-{key}')"), (view, key)
        set_room(page, "Lx", "7.5")
        expect(in_step(page, "#fact-room-text")).to_have_text("寬 6（Ly）× 深 7.5（Lx）× 高 3.2 公尺")
        _assert_quiet(watched)


def test_a_room_range_goes_to_the_search_page_as_stage_one(tmp_path: Path, browser: Browser) -> None:
    """#1342 01 房間：長寬高各兩格「最少 ～ 最多」，一樣＝固定；不一樣就是範圍（搜房型在 01 那一顆）。「下一步」網址照樣帶著範圍，
    02 只搜擺位、不切成搜房型（老闆 12-01）。範圍不寫進方案，也不改房間本身（#1264 第四刀）。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")  # 範圍格在右欄「房間」那一頁（12-05 分頁）
        expect(page.locator("#room-max-Lx")).to_have_value("7")
        expect(page.locator("#room-range-state")).to_be_hidden()
        expect(page.locator("#room-min-area")).to_be_hidden()
        expect(page.locator("#room-search")).to_have_text("計算目前設定")  # 三邊固定：沒有房型可搜
        page.locator("#room-max-Lx").fill("8.5")
        expect(page.locator("#room-search")).to_have_text("確認，開始搜房型")
        expect(page.locator("#room-range-state")).to_be_hidden()  # 狀態只在填錯時講；有沒有範圍看頁底那顆鈕就知道
        page.locator("#room-min-area").fill("40")
        page.locator("#room-max-Lx").fill("7")  # 改回一樣：固定，不帶範圍
        expect(page.locator("#room-search")).to_have_text("計算目前設定")
        page.locator("#room-max-Lz").fill("3.6")
        page.locator("#room-min-Lz").fill("3")
        page.locator("#room-min-Lz").blur()  # 改定那一刻才夾（Fable 審查第 4 條：沒離開就量，這一行紅不了）
        expect(page.locator("#room-Lz")).to_have_value("3.2")  # 範圍包得住房間：房間不動
        with page.expect_request(lambda request: "/search-start?" in request.url) as went:
            page.locator("#to-step-02").click()
        query = parse_qs(urlsplit(went.value.url).query)
        assert query == {"scheme": [ROOM], "Lz": ["3.6"], "Lz_low": ["3"], "area": ["40"]}
        page.wait_for_function("document.getElementById('form-block') && !document.getElementById('form-block').hidden")
        # 02 只搜擺位（老闆 12-01：喇叭和座位搬到 02，搜房型留在 01 自己那一顆）：帶來的房型範圍不把 02 切成搜房型。
        assert page.locator("input[name=stage][value=two]").is_checked()
        expect(page.locator("#start")).to_have_text("開始搜擺位")
        assert "room_range" not in json.dumps(_stored(tmp_path, "schemes"))
        _assert_quiet(watched)


def test_a_room_range_max_must_be_bigger_and_only_goes_to_its_own_scheme(tmp_path: Path, browser: Browser) -> None:
    """#1342 審查、#1264 第四刀：「最多」比「最少」小是填錯，下一步擋下、游標回那一格；連結本身就帶著範圍（右鍵複製也有）；
    「最少」填得比房間小只是範圍，房間不跟著縮（老闆填 4.6 房間就變小、喇叭跑出房外那一下）；房間被別處改到範圍外，
    那一邊的範圍就丟掉，改回來不會冒出舊值；02 只把範圍給網址上那一份方案。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")  # 範圍格在右欄「房間」那一頁（12-05 分頁）
        state, link = page.locator("#room-range-state"), page.locator("#to-step-02")
        page.locator("#room-max-Ly").fill("5")
        expect(state).to_have_text("兩格都要填正數，右邊不比左邊小（一樣就是固定）")
        link.click()
        expect(page.locator("#room-max-Ly")).to_be_focused()
        # 右欄換到別頁再按下一步：擋下時換回「房間」那一頁，填錯的那一格與那一句看得到（審 #1681 第 1 條）。
        show_setup_tab(page, "materials")
        link.click()
        expect(page.locator("#setup-tab-room")).to_have_attribute("aria-pressed", "true")
        expect(state).to_be_visible()
        expect(page.locator("#room-max-Ly")).to_be_focused()
        assert urlsplit(page.url).path == "/"
        expect(page.locator("#room-Ly")).to_have_value("6")  # 填錯不算：房間不動
        page.locator("#room-max-Ly").fill("6")
        expect(state).to_be_hidden()
        page.locator("#room-max-Lx").fill("8")
        expect(link).to_have_attribute("href", re.compile(r"[?&]Lx=8&Lx_low=7(&|$)"))
        page.locator("#room-min-Lx").fill("4.6")
        page.locator("#room-min-Lx").blur()
        expect(link).to_have_attribute("href", re.compile(r"[?&]Lx=8&Lx_low=4.6(&|$)"))
        expect(page.locator("#room-Lx")).to_have_value("7")
        expect(page.locator("#check-state")).to_have_attribute("data-kind", "ok")
        put_room_directly(page, "Lx", "9", leave=True)  # 別處把房間改到範圍外（例如選了搜出來的某一間）
        expect(page.locator("#room-max-Lx")).to_have_value("9")
        expect(page.locator("#room-min-Lx")).to_have_value("9")
        put_room_directly(page, "Lx", "7", leave=True)
        expect(page.locator("#room-max-Lx")).to_have_value("7")
        expect(page.locator("#room-min-Lx")).to_have_value("7")
        expect(state).to_be_hidden()
        page.goto(f"{base}/search-start?scheme=no-such-room&Lx=9")
        page.locator("#scheme-pick").select_option(ROOM)
        page.locator("#load-scheme").click()
        page.wait_for_function("document.getElementById('form-block') && !document.getElementById('form-block').hidden")
        assert not page.locator("input[name=stage][value=one]").is_checked()
        assert page.locator("#room-x-high").input_value() == ""


def test_a_wrong_floor_area_keeps_the_saved_limit_and_holds_the_next_step(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 Astra 5a L2：地板面積下限原本存 25，誤打成 -1。修前不是正數就當成清空，限制直接刪掉、下一步照走；
    要跟長寬高填錯一樣當成待修正的輸入：記著的 25 不動，下一步先擋下、游標回那一格。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")  # 範圍格在右欄「房間」那一頁（12-05 分頁）
        page.locator("#room-max-Lx").fill("8.5")  # 有範圍，地板面積那一格才露出來
        area = page.locator("#room-min-area")

        def kept() -> object:
            return page.evaluate("name => JSON.parse(sessionStorage.getItem(`room-range:${name}`) || '{}').area ?? null", ROOM)
        area.fill("25")
        area.blur()
        assert kept() == 25
        area.fill("-1")
        area.blur()
        assert kept() == 25
        page.locator("#to-step-02").click()
        expect(area).to_be_focused()
        assert urlsplit(page.url).path == "/"
        expect(page.locator("#room-range-state")).to_be_visible()

def test_typing_a_range_moves_the_room_only_once_it_is_set_and_a_wrong_pair_never_does(tmp_path: Path, browser: Browser) -> None:
    """#1264 第四刀審查重播：一個字一個字打「最多 60」，途中的「6」不把房間縮成 6 再放回 7（自動存檔會把沒變的房間另存一份）；
    「最少」打成比「最多」大，離開那一格房間也不動，連結不帶打到一半的範圍。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")  # 範圍格在右欄「房間」那一頁（12-05 分頁）
        no_autosave(page)  # 考的是房間那一格動不動；有沒有改動看 formHasEdits
        page.evaluate("window.roomMoves = []; document.getElementById('room-Lx').addEventListener('input', e => roomMoves.push(e.target.value))")
        page.locator("#room-min-Lx").fill("4")
        page.locator("#room-max-Lx").fill("")
        page.locator("#room-max-Lx").press_sequentially("60")
        expect(page.locator("#room-Lx")).to_have_value("7")
        page.locator("#room-max-Lx").blur()
        expect(page.locator("#to-step-02")).to_have_attribute("href", re.compile(r"[?&]Lx=60&Lx_low=4(&|$)"))
        assert page.evaluate("roomMoves") == []
        assert page.evaluate("formHasEdits()") is False
        page.locator("#room-min-Lx").fill("")
        page.locator("#room-min-Lx").press_sequentially("80")
        page.locator("#room-min-Lx").blur()
        expect(page.locator("#room-range-state")).to_have_text("兩格都要填正數，右邊不比左邊小（一樣就是固定）")
        expect(page.locator("#room-Lx")).to_have_value("7")
        assert page.evaluate("roomMoves") == []
        page.locator("#room-min-Lx").fill("7.5")
        page.locator("#room-min-Lx").blur()
        expect(page.locator("#room-Lx")).to_have_value("7.5")  # 改定才夾：比最少小就變最少，只動一次
        assert page.evaluate("roomMoves") == ["7.5"]
        _assert_quiet(watched)


def test_a_redraw_while_typing_a_range_keeps_both_boxes_and_the_room_follows_once_set(tmp_path: Path, browser: Browser) -> None:
    """Fable 審查第 1 條：最少打完 Tab 到最多、還沒離開時來一次重畫（預覽回覆、分區縮放）：兩格照打的留著、範圍不丟；
    離開那一格才把房間夾進去；改定時才看出填錯也照樣講、擋下一步。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "room")  # 範圍格在右欄「房間」那一頁（12-05 分頁）
        no_autosave(page)
        page.locator("#room-min-Ly").fill("4")
        page.locator("#room-min-Ly").press("Tab")
        expect(page.locator("#room-max-Ly")).to_be_focused()
        page.locator("#room-max-Ly").fill("4")
        page.evaluate("renderRoomRange()")
        expect(page.locator("#room-min-Ly")).to_have_value("4")
        expect(page.locator("#room-max-Ly")).to_have_value("4")
        page.locator("#room-max-Ly").blur()
        expect(page.locator("#room-Ly")).to_have_value("4")
        expect(page.locator("#room-min-Ly")).to_have_value("4")
        expect(page.locator("#room-range-state")).to_be_hidden()
        page.locator("#room-max-Lx").focus()
        page.evaluate("document.getElementById('room-max-Lx').value = '2'")  # 程式換掉格子（不發 input）
        page.locator("#room-max-Lx").dispatch_event("change")
        expect(page.locator("#room-range-state")).to_have_text("兩格都要填正數，右邊不比左邊小（一樣就是固定）")
        expect(page.locator("#room-Lx")).to_have_value("7")
        _assert_quiet(watched)


def test_card_lines_follow_the_coordinates_and_the_posture(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(in_step(page, "#fact-speakers-text")).to_have_text("兩支在前牆前 1 公尺，相距 2 公尺，高 1.2 公尺")
        expect(in_step(page, "#fact-speakers-kind")).to_have_text("沒設喇叭類型與擺法")
        expect(in_step(page, "#fact-primary-text")).to_have_text("離前牆 3 公尺，在兩支喇叭的中線上，耳朵高 1.2 公尺")
        expect(in_step(page, "#fact-furniture-text")).to_have_text("沒有家具")
        # #1265 說明字瘦身：摺疊標題只寫「座標輸入」，裡面有哪些點打開就看得到。
        expect(in_step(page, "#coordinates-summary")).to_have_text("座標輸入")
        open_fold(page, "coordinates-fold")
        for side in ("left", "right"):
            in_step(page, f"#speaker-{side}-x").fill("0.75")
        expect(in_step(page, "#fact-speakers-text")).to_have_text("兩支在前牆前 0.75 公尺，相距 2 公尺，高 1.2 公尺")
        # 面向 x 起點牆時左手邊是 y 變小那一邊：y 往大挪 0.25 是偏右。
        page.locator("#receiver-main-y").fill("3.25")
        expect(in_step(page, "#fact-primary-text")).to_have_text("離前牆 3 公尺，在兩支喇叭的中線右邊 0.25 公尺，耳朵高 1.2 公尺")
        for name in ("working", "listening"):
            expect(in_step(page, f"#shortcut-{name}")).to_have_attribute("aria-pressed", "false")
        in_step(page, "#shortcut-listening").click()
        expect(in_step(page, "#shortcut-listening")).to_have_attribute("aria-pressed", "true")
        expect(in_step(page, "#fact-furniture-text")).to_have_text("沙發、茶几")
        expect(in_step(page, "#fact-primary-text")).to_contain_text("耳朵高 1.05 公尺")
        # 兩件都能在圖上改：不另寫說明（12-01 起只有改不了的原件才講一句）。
        expect(in_step(page, "#furniture-notice")).to_be_hidden()
        in_step(page, "#shortcut-working").click()
        expect(in_step(page, "#shortcut-working")).to_have_attribute("aria-pressed", "true")
        expect(in_step(page, "#shortcut-listening")).to_have_attribute("aria-pressed", "false")
        expect(in_step(page, "#fact-furniture-text")).to_have_text("書桌")
        _assert_quiet(watched)


# 01 只剩「＋ 家具」看得到（老闆 12-01：喇叭和座位搬到 02，改喇叭、改造前收起來；家具改在平面圖上直接擺）：
# 按下去打開選單、焦點落在選單裡第一個能按的那一種，再按一次收起來。
def test_add_furniture_opens_its_menu_with_focus_inside(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        show_setup_tab(page, "furniture")
        menu = page.locator("#add-furniture-menu")
        expect(menu).to_be_hidden()
        page.locator("#add-furniture").click()
        expect(page.locator("#add-furniture")).to_have_attribute("aria-expanded", "true")
        expect(menu).to_be_visible()
        expect(menu.locator("button:not([disabled])").first).to_be_focused()
        page.locator("#add-furniture").click()
        expect(page.locator("#add-furniture")).to_have_attribute("aria-expanded", "false")
        expect(menu).to_be_hidden()
        _assert_quiet(watched)


def test_speaker_setup_line_moves_from_none_to_the_set_kind(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(in_step(page, "#fact-speakers-kind")).to_have_text("沒設喇叭類型與擺法")
        # 長提示住在「改喇叭與擺法」打開的那一塊裡：先打開再看它藏著（收著時看不到不算數）。
        open_fact_editor(page, "edit-speakers")
        expect(in_step(page, "#speaker-setup-notice")).to_be_hidden()
        in_step(page, "#use-speaker-setup").click()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy && scheme.speaker_setup")
        expect(in_step(page, "#fact-speakers-kind")).to_be_visible()
        expect(in_step(page, "#fact-speakers-kind")).to_have_text(MOUNTS[0][2])
        expect(in_step(page, "#speaker-editor #speaker-setup-notice")).to_be_visible()
        expect(in_step(page, "#speaker-setup-notice")).to_have_text(f"這份方案設了喇叭：{MOUNTS[0][2]}；按「改喇叭與擺法」修改，平面圖與側面圖照方案檔畫箱體。")
        expect(in_step(page, "#fact-speakers .v #speaker-setup-notice")).to_have_count(0)
        _assert_quiet(watched)


def test_speaker_line_is_the_short_name_for_each_mount_and_the_long_notice_waits_in_the_editor(
        tmp_path: Path, browser: Browser) -> None:
    """右卡喇叭那一行只寫短句（名字跟長提示同一份名稱表）；長提示只在「改喇叭與擺法」那一塊、收著就看不到。"""
    for mount, representative, title in MOUNTS:
        document = speaker_cases.document(mount)
        cast(Doc, document["speaker_setup"])["representative"] = representative
        _write(tmp_path, document | {"scheme_id": f"mount-{mount}"})
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _ready(page)
        for mount, _, title in MOUNTS:
            _opened(page, f"mount-{mount}")
            expect(in_step(page, "#fact-speakers-kind")).to_have_text(title)
            expect(in_step(page, "#speaker-setup-notice")).to_be_hidden()
            open_fact_editor(page, "edit-speakers")
            expect(in_step(page, "#speaker-setup-notice")).to_have_text(f"這份方案設了喇叭：{title}；按「改喇叭與擺法」修改，平面圖與側面圖照方案檔畫箱體。")
            in_step(page, "#edit-speakers").click()
            expect(in_step(page, "#speaker-editor")).to_be_hidden()
        _assert_quiet(watched)


def test_speaker_line_falls_back_to_one_phrase_when_the_names_did_not_load(tmp_path: Path, browser: Browser) -> None:
    """名稱表載不到：短句整句換成備用句，不逐格代入英文代號（同長提示那一句的做法）。"""
    _write(tmp_path, speaker_cases.document() | {"scheme_id": ROOM})
    with _serve(tmp_path) as base, _open(browser, "about:blank", viewport_width=1440) as watched:
        page = watched.page
        page.route("**/api/labels", lambda route: route.fulfill(
            status=500, content_type="application/json", body='{"error": "名稱表壞了"}'))
        page.goto(base, wait_until="networkidle")
        _opened(page, ROOM)
        expect(in_step(page, "#fact-speakers-kind")).to_have_text("設了喇叭類型與擺法（中文名沒載到）")
        # 故意讓名稱表回 500，主控台只准出現那一筆；頁面不准有錯。
        assert all("500" in text for text in watched.console_errors), watched.console_errors
        assert watched.page_errors == []


def test_an_old_room_depth_limit_becomes_each_zones_own_and_the_card_has_no_depth_box(tmp_path: Path, browser: Browser) -> None:
    """老闆 11-29「等於有三個地方寫厚度？」：深度只在每一區設，右卡沒有總厚度上限那一格、牆那一行也沒有「這一面另設」。
    舊存檔寫了房間預設 15 公分：開檔後每一區自己的上限就是 15 公分（「這間房貼什麼」那一格看得到、改得了），
    存檔之後只剩每一區那一格。"""
    _write(tmp_path, _room(ROOM))
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps(
        {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM, "zones": {}, "room_max_depth_m": 0.15}), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        for gone in ("#edit-depth", "#depth-editor", "#fact-depth-text", "#edit-wall-depth", "#wall-depth-editor", "#elevation-depth"):
            expect(page.locator(gone)).to_have_count(0)
        assert page.evaluate("zoneDesign.room_max_depth_m ?? null") is None
        assert page.evaluate("zoneSetting('x0', 'whole_wall').max_depth_m") == 0.15
        set_room(page, "Lz", "3.3")
        _save(page, design=True)
        stored = _stored(tmp_path, "designs")
        assert "room_max_depth_m" not in stored
        zones = cast(dict[str, dict[str, Doc]], stored["zones"])
        assert {item["max_depth_m"] for items in zones.values() for item in items.values()} == {0.15}
        assert set(zones) == {"floor", "ceiling", "x0", "xL", "y0", "yL"}
        _assert_quiet(watched)


def test_a_height_warning_from_the_mount_opens_the_coordinates_fold(tmp_path: Path, browser: Browser) -> None:
    """擺法在「改喇叭與擺法」改；推出的高度跟 z 不同時，提醒寫在「座標輸入」裡那一支的 z 旁邊：摺疊收著就自己打開。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        fold = in_step(page, "#coordinates-fold")
        add_furniture(page, "desk")
        _filled(page, "#use-speaker-setup", True)
        # 放腳架時高度照 z，沒有不同：摺疊照樣收著。
        assert fold.evaluate("fold => fold.open") is False
        _filled(page, "#speaker-mount", "desk")
        expect(fold).to_have_attribute("open", "")
        expect(page.locator("#height-left")).to_be_visible()
        expect(page.locator("#height-left")).to_contain_text("跟擺法推出值不同")
        # 高度跟擺法不同時伺服器照設計回 422（同 test_gui_input_setup_browser 那一題），JS 自己不准拋錯。
        assert watched.page_errors == []
        assert all("422" in line for line in watched.console_errors), watched.console_errors


def test_original_scheme_can_be_chosen_saved_and_cleared(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    _write(tmp_path, _room(BEFORE))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        text = in_step(page, "#fact-original-text")
        expect(text).to_have_text("每一面都只有原本的牆（沒指定原方案）")
        open_fact_editor(page, "edit-original")
        expect(in_step(page, "#original-clear")).to_be_disabled()
        in_step(page, "#original-scheme").select_option(BEFORE)
        expect(text).to_have_text(f"照「{BEFORE}」那一份方案")
        _save(page, design=True)
        assert _stored(tmp_path, "designs")["original_scheme_id"] == BEFORE
        _reopen(page, ROOM)
        expect(text).to_have_text(f"照「{BEFORE}」那一份方案")
        open_fact_editor(page, "edit-original")
        expect(in_step(page, "#original-scheme")).to_have_value(BEFORE)
        in_step(page, "#original-clear").click()
        expect(text).to_have_text("每一面都只有原本的牆（沒指定原方案）")
        expect(in_step(page, "#original-scheme")).to_have_value("")
        _save(page, design=True)
        assert _stored(tmp_path, "designs")["original_scheme_id"] is None
        _assert_quiet(watched)


def test_both_folds_start_closed_and_what_is_changed_inside_saves(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        for fold in ("coordinates-fold", "advanced-fold"):
            assert page.locator(f"#{fold}").evaluate("fold => fold.open") is False, fold
        expect(in_step(page, "#speaker-right-z")).to_be_hidden()
        expect(in_step(page, "#source-model")).to_be_hidden()
        open_fold(page, "coordinates-fold")
        in_step(page, "#speaker-right-z").fill("1.1")
        expect(in_step(page, "#fact-speakers-text")).to_have_text(
            "兩支在前牆前 1 公尺，相距 2 公尺，高 左聲道喇叭 1.2、右聲道喇叭 1.1 公尺")
        open_fold(page, "advanced-fold")
        in_step(page, "#source-model").select_option("omnidirectional")
        for line in ("#feature-note", "#rho-c"):
            expect(page.locator(line)).not_to_be_empty()
        _save(page)
        stored = _stored(tmp_path, "schemes")
        assert stored["source_model"] == "omnidirectional"
        assert cast(dict[str, Doc], stored["speakers"])["right"]["z"] == 1.1
        _reopen(page, ROOM)
        for fold in ("coordinates-fold", "advanced-fold"):
            assert page.locator(f"#{fold}").evaluate("fold => fold.open") is False, fold
        expect(in_step(page, "#speaker-right-z")).to_have_value("1.1")
        expect(in_step(page, "#source-model")).to_have_value("omnidirectional")
        _assert_quiet(watched)


def _fits_the_screen(page: Page) -> None:
    assert page.evaluate("window.scrollY") == 0
    for selector in ("#plan-frame", "#to-step-02"):
        box = _box(page, selector)
        assert box["y"] >= 0 and box["y"] + box["height"] <= 900, (selector, box)


def test_step_one_fits_the_screen_at_1440_by_900(tmp_path: Path, browser: Browser) -> None:
    """#1342 01 房間：開頁預設（摺疊收著）不捲就看得到整張圖與「確認，下一步」；示意圖那個狀態（沙發、茶几、設了喇叭類型）也一樣。
    那個狀態右卡只有短句，兩段長提示收在「改喇叭與擺法」「改家具」各自那一塊裡（收著）。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        open_example_scheme(page, base, tmp_path)
        _fits_the_screen(page)
        in_step(page, "#shortcut-listening").click()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy && scheme.furniture?.length === 2")
        open_fact_editor(page, "edit-speakers")
        in_step(page, "#use-speaker-setup").click()
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy && scheme.speaker_setup")
        in_step(page, "#edit-speakers").click()
        expect(in_step(page, "#fact-speakers-kind")).to_have_text(MOUNTS[0][2])
        expect(in_step(page, "#fact-furniture-text")).to_have_text("沙發、茶几")
        expect(in_step(page, "#speaker-setup-notice")).to_be_hidden()
        expect(in_step(page, "#furniture-notice")).to_be_hidden()
        _fits_the_screen(page)
        _assert_quiet(watched)


# 搬進第 1 段的格子：每一格只住一個地方（以前散在四段的同一批格子搬走就刪）。
MOVED = ("room-Lx", "room-Ly", "room-Lz", "source-model", "use-scattering", "scatter-floor", "speaker-left-x",
         "receiver-main-z", "shortcut-working", "add-furniture", "use-speaker-setup",
         "original-scheme")
LABEL_WORDS = ("長 Lx（公尺）", "寬 Ly（公尺）", "高 Lz（公尺）", "聲源模型", "填入六面散射係數",
               "設定喇叭箱體與擺法", "改造前用哪一份方案")


def test_every_moved_box_lives_in_one_place(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        for fold in ("coordinates-fold", "advanced-fold"):
            open_fold(page, fold)
        for button in ("edit-speakers", "edit-original"):
            open_fact_editor(page, button)
        ids = cast(list[str], page.evaluate("() => [...document.querySelectorAll('[id]')].map(node => node.id)"))
        assert sorted({name for name in ids if ids.count(name) > 1}) == []
        for name in MOVED:
            assert page.locator(f"#scheme-section #{name}").count() == 1, name
        labels = cast(list[str], page.evaluate(
            "() => [...document.querySelectorAll('label')].filter(label => label.control).map(label => label.textContent.trim())"))
        for word in LABEL_WORDS:
            assert sum(text.startswith(word) for text in labels) == 1, (word, [text for text in labels if word in text])
        # 舊的叫法與舊位置不留；深度上限只在每一區設（老闆 11-29），房間與每面牆那兩格都不在。
        assert page.get_by_text("深度上限：房間預設").count() == 0
        assert page.locator("#depth-room, [id^='depth-wall-'], #elevation-panel #original-scheme").count() == 0
        _assert_quiet(watched)


def _computed(result: SchemeResult) -> SchemeResult:
    return _run_control(result.scheme.model_copy(update={"scheme_id": ROOM}))


def test_result_line_names_when_this_scheme_was_computed(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    room = _computed(result)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, RUN)
    stamp = datetime(2026, 11, 20, 14, 5).timestamp()
    os.utime(tmp_path / "results" / f"{RUN}.json", (stamp, stamp))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        # 開著的範例沒算過。
        expect(in_step(page, "#room-result-title")).to_have_text("還沒算過")
        expect(in_step(page, "#room-result-text")).to_have_text(NEVER)
        expect(in_step(page, "#room-result-link")).to_be_hidden()
        _opened(page, ROOM)
        expect(in_step(page, "#room-result-title")).to_have_text("算好的結果")
        expect(in_step(page, "#room-result-text")).to_have_text("2026-11-20 14:05")
        link = in_step(page, "#room-result-link")
        expect(link).to_have_text("看結果 ▸")
        expect(link).to_have_attribute("href", f"/results/{RUN}")
        link.click()
        page.wait_for_url(f"{base}/results/{RUN}")
        # 結果頁讀回時伺服器要用存下的資料重評一次才回（「正在讀取並核對結果…」）：等內容真的畫出來再看標題，
        # 不拿 5 秒去賭那一次重評（負載重時會超過，#1436）。
        page.locator("#content").wait_for(state="visible")
        expect(page.locator("#page-title")).to_contain_text(ROOM)
        _assert_quiet(watched)


def test_result_line_says_the_result_was_computed_before_an_edit(tmp_path: Path, browser: Browser,
                                                                 result: SchemeResult) -> None:
    """算過的那一份改了一格：算過的那一份留著比較，改動自動存成新的一份（11-30 自動存檔），結果那一行換成新的那一份的「還沒算過」。"""
    room = _computed(result)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, RUN)
    stamp = datetime(2026, 11, 20, 14, 5).timestamp()
    os.utime(tmp_path / "results" / f"{RUN}.json", (stamp, stamp))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _ready(page)
        _opened(page, ROOM)
        expect(in_step(page, "#room-result-text")).to_have_text("2026-11-20 14:05")
        assert page.locator("#room-Lz").input_value() != "3.3"
        set_room(page, "Lz", "3.3")
        expect(page.locator("#save-id")).to_have_value(f"{ROOM}-2")
        expect(in_step(page, "#room-result-title")).to_have_text("還沒算過")
        expect(in_step(page, "#room-result-link")).to_be_hidden()
        _assert_quiet(watched)


def test_result_line_follows_a_running_then_finished_calculation(tmp_path: Path, browser: Browser,
                                                                 result: SchemeResult) -> None:
    room = _computed(result)
    _saved(tmp_path, room)
    with _serve(tmp_path, _copy_runner(tmp_path, room, wait=True)) as base, \
            _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        in_step(page, "#calculate").click()
        expect(in_step(page, "#room-result-title")).to_have_text("正在算")
        # 秒數是伺服器記到小數一位（jobs.py 的 elapsed_s），頁面每秒輪詢一次照原樣寫：只在剛好落在整秒時才是整數。
        # 第一次輪詢晚了 0.05 秒以上（慢機器），之後每一次都是「已跑 N.1 秒」，只認整數就一直等不到（#1371 雲端紅）。
        expect(in_step(page, "#room-result-text")).to_have_text(re.compile(r"^已跑 \d+(\.\d)? 秒；算完這裡會出現「看結果 ▸」$"))
        expect(in_step(page, "#next-title")).to_have_text(re.compile(r"^正在算這一份：已跑 \d+(\.\d)? 秒$"))
        (tmp_path / "release").write_text("", encoding="utf-8")
        expect(in_step(page, "#room-result-title")).to_have_text("算好的結果", timeout=20_000)
        expect(in_step(page, "#room-result-link")).to_be_visible()
        expect(in_step(page, "#room-result-text")).not_to_contain_text("修改前的設定算的")
        # 等頁底「算好了 ▸ 看結果」掛上才改：結果那一行讀的是輪詢的狀態，先寫「算好的結果」；頁底那一顆要等重讀結果清單回來才掛
        # （app.js 的 poll）。這中間改了格子，那一筆就算成「開算後改過」、不掛連結，頁底那一句也不會亮（11-27 雲端紅過一次）。
        expect(in_step(page, "#result-link")).to_be_visible()
        # 算完再改一格：頁底那句「設定已修改，這份結果是修改前算的」亮起來，結果那一行也註明（同一份狀態）。
        # 自動存檔下一秒會把改動存成新的一份、那一句跟著換掉（上一題考的）；這一題考的是存之前那一刻，關掉背景那一秒。
        no_autosave(page)
        set_room(page, "Lz", "3.3", leave=False)
        expect(in_step(page, "#result-stale")).to_be_visible()
        expect(in_step(page, "#room-result-text")).to_contain_text("（修改前的設定算的）")
        _assert_quiet(watched)


def test_result_line_says_why_a_calculation_did_not_finish(tmp_path: Path, browser: Browser,
                                                         result: SchemeResult) -> None:
    _saved(tmp_path, _computed(result))
    runner = (sys.executable, "-c", "import sys; sys.exit('考卷房的計算停在一半')")
    with _serve(tmp_path, runner) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        in_step(page, "#calculate").click()
        expect(in_step(page, "#next-title")).to_have_text("沒算完：考卷房的計算停在一半")
        expect(in_step(page, "#room-result-title")).to_have_text("沒算完")
        expect(in_step(page, "#room-result-text")).to_have_text("考卷房的計算停在一半；看頁底的出錯紀錄")
        expect(in_step(page, "#room-result-link")).to_be_hidden()
        _assert_quiet(watched)


# ---- #1265 單元 2 審查修補（build-brief-4b-u2fix.md）：每一題先在修之前跑紅，再修。 ----


def test_result_line_does_not_say_twice_that_the_result_is_older_than_the_scheme(tmp_path: Path, browser: Browser,
                                                                                  result: SchemeResult) -> None:
    """審查設計洞 1 後半：存著的方案檔在算完之後改過，結果列自己就寫「改之前的方案算的」，結果那一行照抄、
    不再加「（修改前的設定算的）」——同一件事不講兩次。（表單再改一格的那一半 11-30 起不在：改了就自動存成新的一份。）"""
    room = _computed(result)
    _saved(tmp_path, room)
    _bundle(tmp_path, room, RUN)
    stamp = datetime(2026, 11, 20, 14, 5).timestamp()
    os.utime(tmp_path / "results" / f"{RUN}.json", (stamp, stamp))
    path = tmp_path / "schemes" / f"{ROOM}.json"
    document = cast(Doc, json.loads(path.read_text(encoding="utf-8")))
    size = cast(dict[str, float], cast(Doc, document["scene"])["room_m"])
    size["Lz"] = round(size["Lz"] + 0.25, 2)
    path.write_text(Scheme.model_validate(document).model_dump_json(), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _ready(page)
        _opened(page, ROOM)
        text = in_step(page, "#room-result-text")
        expect(text).to_have_text("2026-11-20 14:05，改之前的方案算的")
        expect(in_step(page, "#room-result-title")).to_have_text("算好的結果")
        _assert_quiet(watched)


def test_a_late_scheme_list_reaches_the_original_choice_once_focus_leaves(tmp_path: Path, browser: Browser) -> None:
    """審查設計洞 3：方案清單晚到時焦點正在「改造前」那個選單上：那時不換（換掉會搶走正在用的選單），焦點離開那一塊
    就補畫一次，選單列的是新清單。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        open_fact_editor(page, "edit-original")
        select = in_step(page, "#original-scheme")
        expect(select.locator(f'option[value="{BEFORE}"]')).to_have_count(0)
        held: list[Route] = []
        page.route("**/api/schemes", lambda route: held.append(route))
        _write(tmp_path, _room(BEFORE))  # 別處另存了一份：下一次讀清單才有
        select.focus()
        page.evaluate("void loadSchemeList()")
        while not held:
            page.wait_for_timeout(20)
        held[0].continue_()
        _release(held[1:])  # 攔截一直開著，拿掉 route 不會順手放掉後面又扣到的（test_gui_browser._open）
        page.unroute("**/api/schemes")
        page.wait_for_function("name => schemeNames.includes(name)", arg=BEFORE)
        expect(select).to_be_focused()
        expect(select.locator(f'option[value="{BEFORE}"]')).to_have_count(0)  # 焦點還在：先不換
        in_step(page, "#fact-speakers-text").click()
        expect(in_step(page, f'#original-scheme option[value="{BEFORE}"]')).to_have_count(1)
        _assert_quiet(watched)


def test_original_pointing_at_an_archived_scheme_says_it_is_not_in_the_list(tmp_path: Path, browser: Browser) -> None:
    """審查第 6 條：改造前指到一份已經封存的方案，那一行照講是哪一份，再註明「不在方案清單裡」。"""
    _write(tmp_path, _room(ROOM))
    _write(tmp_path, _room(BEFORE))
    design = tmp_path / "designs" / f"{ROOM}.json"
    design.parent.mkdir(exist_ok=True)
    design.write_text(json.dumps({"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM,
                                  "original_scheme_id": BEFORE}), encoding="utf-8")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _ready(page)
        _confirm(page)  # 刪掉前那一句確認按確定
        # 刪掉開著的那一份，頁面自己接著打開剩下的那一份；讀那一份扣住再放，等它真的開好才看，不另外按清單
        # （那一間一開好就不列在「切換別間」：趁它還在路上時去按，會按到馬上消失的一列）。
        held: list[Route] = []
        page.route(f"**/api/schemes/{ROOM}", lambda route: held.append(route))
        archive_scheme(page, BEFORE)
        page.wait_for_function("name => !schemeNames.includes(name)", arg=BEFORE)
        wait_held(page, held)
        assert page.evaluate("openedId") is None
        for route in held:
            route.continue_()
        page.unroute(f"**/api/schemes/{ROOM}")
        page.wait_for_function("name => openedId === name && !inputBusy && !document.querySelector('main').inert", arg=ROOM)
        expect(in_step(page, "#fact-original-text")).to_have_text(f"照「{BEFORE}」那一份方案（不在方案清單裡）")
        _assert_quiet(watched)


def test_a_redraw_before_any_scheme_has_loaded_puts_no_editing_box_on_the_card(tmp_path: Path, browser: Browser) -> None:
    """審查第 6 條留下的那一行（room_facts.js :: renderRoomEditors 的「還沒有方案就不擺編輯格」）：開頁讀不到範例時整頁
    一直沒有方案，之後的重畫（renderInputBars：鎖頁、輪詢都叫它）走得到這一行；那時總厚度上限與改造前的編輯格不擺
    （沒有方案可改），頁面不出錯。開頁讀得到範例時三種先後都走不到（回報第 6 條附量法）。"""
    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.route("**/api/example", lambda route: route.abort())
            page.goto(f"{base}/", wait_until="networkidle")
            assert page.evaluate("scheme === undefined")
            page.evaluate("renderInputBars()")
            expect(page.locator("#depth-room")).to_have_count(0)
            expect(in_step(page, "#original-scheme")).to_have_count(0)
            assert errors == []
        finally:
            page.close()
