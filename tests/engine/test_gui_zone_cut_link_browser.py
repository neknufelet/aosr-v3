"""每一面的「切區 ▸」在分區頁左欄打開立面圖。切過之後回來，選到的區代號不在了、或換了一塊長方形，就不再算選著
（自動補滿的區會重新編號，同一個代號可能指到另一塊）。牆窄的時候，牆名那一行的字讓出右邊兩顆鈕，不疊在一起。

房間用區名考卷那間假房間（``_zone_naming_room``，數字是考卷自己編的）；窄房間是同一份改的，尺寸也是這裡自己編的。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect
import pytest

from tests.engine._input_page_steps import open_scheme, set_room
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _cut_by, _drag, _ready_pixel, _write
from tests.engine.test_gui_zone_overview_tasks_browser import _SELECTED, _click_zone, _open_overview, _prepare, _settled
from tests.engine._input_step import in_step

FACES = ["ceiling", "floor", "x0", "xL", "y0", "yL"]
WALLS = ["x0", "xL", "y0", "yL"]
FACE_BUTTONS = {"前牆": "A 前牆", "右牆": "B 右牆", "後牆": "C 後牆", "左牆": "D 左牆", "地板": "E 地板", "天花": "F 天花"}
FACE_TITLES = {"yL": ("A", "前牆"), "xL": ("B", "右牆"), "y0": ("C", "後牆"), "x0": ("D", "左牆"),
               "floor": ("E", "地板"), "ceiling": ("F", "天花")}
FRONT_SIZE = (5.2, 3.15)  # 假房間前牆（yL）在立面圖上的寬與高（公尺）
# 換面、換看法、切區的那幾顆鈕在哪（#2099）：標頭、圖例列、小俯視圖；尺寸表那一頁照舊是右欄頂上那一排。
BARS = ":is(#zone-head, #zone-keys, #zone-mini-plan, #wall-section .zv-tabs):visible"
_BAR_BOXES = """() => ['zone-head', 'zone-keys', 'zone-mini-plan'].map(id => { const box = document.getElementById(id).getBoundingClientRect();
    return [box.x, box.y, box.width, box.height]; })"""
# 每一面的鈕、牆名那一行（旁白寫了什麼）、圖上每一段字各占多大（視窗像素：左、右、上、下）。
_ROWS = """() => { const box = item => { const rect = item.getBoundingClientRect(); return [rect.left, rect.right, rect.top, rect.bottom]; };
    return {map: box(document.getElementById('zone-map')),
            texts: [...document.querySelectorAll('#zone-map text')].map(text => ({words: text.textContent, box: box(text)})),
            rows: [...document.querySelectorAll('#zone-page .zv-face-tools')].map(tools => {
              const wall = tools.dataset.wall, title = document.getElementById(`zone-face-title-${wall}`);
              return {wall, tools: box(tools), letter: title.firstChild?.textContent,
                      natural: title.querySelector('tspan:not(.zv-quiet)')?.textContent,
                      aside: title.querySelector('tspan.zv-quiet')?.textContent ?? null}; })}; }"""


def _shape(page: Page, zone: str) -> list[float] | None:
    """那一區在分區頁圖上畫成哪一塊長方形（圖上的 x、y、寬、高）；圖上沒有這一區回 None。"""
    return cast(list[float] | None, page.evaluate("""id => { const [wall, key] = id.split('/');
        const fill = document.querySelector(`#zone-map [data-wall='${wall}'][data-zone='${key}'] .zv-fill`);
        if (!fill) return null; const box = fill.getBBox(); return [box.x, box.y, box.width, box.height]; }""", zone))


def _box(page: Page, width: float, height: float, start: tuple[float, float], end: tuple[float, float]) -> None:
    """03 原地切區拖一個框（#2112）：放開只是收著，還沒切。"""
    pixel = _ready_pixel(page, width, height)
    page.mouse.move(*pixel(start))
    page.mouse.down()
    page.mouse.move(*pixel(end), steps=6)
    page.mouse.up()
    expect(page.locator("#cut-title")).to_have_text("這一塊用哪種材料？")


def _cut_done(page: Page) -> None:
    """切區按下去之後等它做完（切、存檔、圖面檢查都回來，成不成都算）：機器忙的時候這一段不只 5 秒。"""
    page.wait_for_function("document.getElementById('zone-tab-cut').getAttribute('aria-disabled') !== 'true'")


def _cut_here(page: Page, width: float, height: float, start: tuple[float, float], end: tuple[float, float]) -> None:
    """03 原地切區拖一個框、按「先切下來，再切一塊」，等切好。"""
    _box(page, width, height, start, end)
    with page.expect_response("**/api/zone-cut") as response:
        page.locator("#cut-land").click()
    assert response.value.ok, response.value.text()
    _cut_done(page)
    expect(page.locator("#cut-title")).to_contain_text("切好 ")
    _settled(page)


AUTO2 = (*FRONT_SIZE, (2.25, 2.25), (2.95, 2.95))  # 前牆（yL）的自動補滿格 auto2（兩塊吸音中間、上半那一格）裡的一個框；鏡不鏡像都落在那一格裡


def test_every_face_has_a_cut_link_that_opens_its_elevation(tmp_path: Path, browser: Browser) -> None:
    """六面都有「切區 ▸」：按了仍在分區頁、那一面的立面圖打開而且在視窗裡；切一個框再回這一頁，看得到多出來的那一區。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        cuts = page.locator("#zone-page [id^='zone-cut-']")
        assert sorted(cuts.evaluate_all("buttons => buttons.map(button => button.id)")) == [f"zone-cut-{face}" for face in FACES]
        expect(cuts.first).to_have_text("切區 ▸")
        expect(page.locator("#zone-cut-yL")).to_have_attribute("aria-label", "前牆切區：在這一頁的立面圖畫框")
        # 「選整面」照舊只有四面牆有（地板、天花沒有）。
        assert page.locator("#zone-page [id^='zone-whole-']").count() == 4
        page.set_viewport_size({"width": 1400, "height": 900})
        page.locator("#zone-cut-floor").click()
        expect(page.locator("#zone-page")).to_be_visible()
        expect(in_step(page, "#elevation-wall-floor")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#zone-page #elevation-frame")).to_be_in_viewport()
        page.locator("#zone-tab-flat").click()
        expect(page.locator("#zone-tab-flat")).to_be_focused()
        before = page.locator("#zone-map [data-wall='yL'][data-zone]").count()
        page.locator("#zone-cut-yL").click()
        expect(in_step(page, "#elevation-wall-yL")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#zone-tab-cut")).to_be_focused()  # 鍵盤焦點進到立面圖工具列
        expect(in_step(page, "#elevation-wall-floor")).to_have_attribute("aria-pressed", "false")
        expect(in_step(page, "#elevation-frame")).to_be_in_viewport()
        _cut_here(page, *AUTO2)
        page.locator("#zone-tab-flat").click()
        expect(page.locator("#zone-map")).to_be_visible()
        _settled(page)
        expect(page.locator("#zone-map [data-wall='yL'][data-zone='z4']")).to_have_count(1)
        assert page.locator("#zone-map [data-wall='yL'][data-zone]").count() > before


def _said(page: Page) -> str:
    return cast(str, page.evaluate("document.getElementById('zone-page-said')?.textContent ?? ''"))


def _back_to_overview(page: Page) -> None:
    in_step(page, "#zone-page-open").click()
    expect(page.locator("#zone-map")).to_be_visible()
    _settled(page)


def test_a_selection_whose_rectangle_changed_after_cutting_is_dropped(tmp_path: Path, browser: Browser) -> None:
    """切過那一面再回來：選到的區代號不在了、或同一個代號換成另一塊長方形（自動補滿的區重新編號），就不再算選著，
    訊息列講一句（不然小框還沒套用的改動會套到另一塊上）；同一面沒動到的區、別一面的區照樣選著。
    這是尺寸表那一頁切的；03 原地切區（#2112）有還沒套用的改動會先擋下，切完改選新切的那幾塊。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        # 一、同一面兩區：auto2 被切到、z1（左邊那一大塊）沒動。走原本那條路（不靠新鈕）：回輸入頁、自己點前牆、切框、回來。
        _click_zone(page, "yL/auto2")
        _click_zone(page, "yL/z1")
        expect(page.locator("#zone-panel")).to_be_visible()
        page.locator("#zone-panel-mode-search").check()  # 小框動過（兩區原本都不是最佳化材料）
        shape = _shape(page, "yL/auto2")
        page.locator("#zone-page-close").click()
        in_step(page, "#elevation-wall-yL").click()
        _drag(page, *AUTO2)
        _back_to_overview(page)
        after = _shape(page, "yL/auto2")
        assert after is not None and after != shape  # 這一刀切下去，auto2 這個代號確實換了一塊（不然這一題考不到）
        assert page.evaluate(_SELECTED) == ["yL/z1"]
        expect(page.locator("#zone-panel")).to_be_visible()
        expect(page.locator("#zone-panel-mode-search")).to_be_checked()  # 還有一區選著：草稿留著
        assert _said(page) == "剛才選的區有 1 區那一面重切過，已經不是原來那一塊，不再算選著，要的話重新選"
        # 二、03 原地切整面那一區，小框動過：先擋下、草稿留著。改到尺寸表那一頁切開它（代號不在了）：
        # 一區都不剩，草稿也丟，那一句多半句。
        page.locator("#zone-panel-cancel").click()
        expect(page.locator("#zone-panel")).to_have_count(0)
        assert _said(page) == ""  # 下一次按東西就收掉
        _click_zone(page, "x0/whole_wall")
        page.locator("#zone-panel-mode-search").check()
        page.locator("#zone-cut-x0").click()
        expect(page.locator("#zone-page #elevation-panel")).to_have_count(0)
        expect(page.locator("#zone-panel-mode-search")).to_be_checked()
        page.locator("#zone-page-close").click()
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, 5.5, 3.15, (2.0, 1.0), (3.0, 2.0))
        _back_to_overview(page)
        expect(page.locator("#zone-map [data-wall='x0'][data-zone='z1']")).to_have_count(1)
        assert page.evaluate(_SELECTED) == []
        expect(page.locator("#zone-panel")).to_have_count(0)
        assert _said(page) == "剛才選的區有 1 區那一面重切過，已經不是原來那一塊，不再算選著；小框還沒套用的改動放掉了，要的話重新選"
        # 三、對照：選右牆一區，切前牆（右牆不動），回來照樣選著、不講那一句。
        _click_zone(page, "xL/auto3")
        expect(page.locator("#zone-panel")).to_be_visible()
        expect(page.locator("#zone-panel-mode-search")).not_to_be_checked()  # 上一段丟掉的草稿沒有帶過來
        page.locator("#zone-page-close").click()
        in_step(page, "#elevation-wall-yL").click()
        _drag(page, *FRONT_SIZE, (2.35, 0.2), (2.85, 0.6))
        _back_to_overview(page)
        _settled(page)
        assert page.evaluate(_SELECTED) == ["xL/auto3"]
        expect(page.locator("#zone-panel")).to_be_visible()
        assert "重切過" not in _said(page)


def test_all_dropped_with_an_untouched_panel_says_nothing_about_changes(tmp_path: Path, browser: Browser) -> None:
    """選了左牆整面、小框開著但沒動過，切開那一面再回來：一區都不剩，那一句不提「還沒套用的改動」（本來就沒有）。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        _click_zone(page, "x0/whole_wall")
        expect(page.locator("#zone-panel")).to_be_visible()
        page.locator("#zone-page-close").click()
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, 5.5, 3.15, (2.0, 1.0), (3.0, 2.0))
        _back_to_overview(page)
        assert page.evaluate(_SELECTED) == []
        expect(page.locator("#zone-panel")).to_have_count(0)
        assert _said(page) == "剛才選的區有 1 區那一面重切過，已經不是原來那一塊，不再算選著，要的話重新選"


def test_changing_room_size_keeps_the_selection(tmp_path: Path, browser: Browser) -> None:
    """只改房間尺寸、沒重切：選的區（整面一區、鏡像面的長方形）照樣選著，也不講「重切過」那一句。
    畫面座標會跟著房間尺寸變（先改高：整面一區變；再改右牆那個方向的長：鏡像面的長方形變），比的是方案裡的座標。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        _click_zone(page, "x0/whole_wall")
        _click_zone(page, "xL/auto3")
        chosen = sorted(cast(list[str], page.evaluate(_SELECTED)))
        assert chosen == ["x0/whole_wall", "xL/auto3"]
        page.locator("#zone-page-close").click()
        set_room(page, "Lz", "3.2")
        page.wait_for_function("!pendingRoomResize() && !document.querySelector('main').inert")
        _back_to_overview(page)
        assert sorted(cast(list[str], page.evaluate(_SELECTED))) == chosen
        assert "重切過" not in _said(page)
        expect(page.locator("#zone-panel")).to_be_visible()
        # 再改右牆那個方向的長度：右牆是鏡像面，xL/auto3 的畫面座標跟著變，方案座標沒變，照樣選著。
        page.locator("#zone-page-close").click()
        set_room(page, "Ly", "5.6")
        page.wait_for_function("!pendingRoomResize() && !document.querySelector('main').inert")
        _back_to_overview(page)
        assert sorted(cast(list[str], page.evaluate(_SELECTED))) == chosen
        assert "重切過" not in _said(page)


def _narrow_scheme() -> dict[str, object]:
    """假房間改一份窄的：前後牆窄、側牆長，六面各一整面（尺寸、喇叭、座位都是這裡自己編的）。"""
    scheme = json.loads(json.dumps(ZONE_NAMING_SCHEME))
    scene = scheme["scene"]
    scene["room_m"] = {"Lx": 3.4, "Ly": 7.8, "Lz": 2.7}
    plain = {"kind": "constant_impedance", "impedance_pa_s_m": 50000.0}
    scene["surface_zones_by_wall"] = {face: [{"area": "whole_wall", "material": plain}] for face in FACES}
    scheme["speakers"] = {"left": {"x": 0.9, "y": 7.1, "z": 0.9}, "right": {"x": 2.5, "y": 7.1, "z": 0.9}}
    for point in scheme["receiver_set"]["points"]:
        offset = [axis - centre for axis, centre in zip(point["position_m"], [2.45, 2.5, 1.42], strict=True)]
        point["position_m"] = [round(1.7 + offset[0], 3), round(4.4 + offset[1], 3), round(1.42 + offset[2], 3)]
    return cast(dict[str, object], scheme)


def _check_rows(page: Page) -> dict[str, str | None]:
    """每一組鈕都在圖裡、不壓到圖上任何一段字（牆名那一行、隔壁那一面的、門窗、喇叭的字都算）；回每一面旁白寫了什麼。"""
    found = cast(dict[str, object], page.evaluate(_ROWS))
    rows = cast(list[dict[str, object]], found["rows"])
    map_box = cast(list[float], found["map"])
    texts = cast(list[dict[str, object]], found["texts"])
    assert sorted(cast(str, row["wall"]) for row in rows) == FACES
    for row in rows:
        assert (row["letter"], row["natural"]) == FACE_TITLES[cast(str, row["wall"])], row
        tools = cast(list[float], row["tools"])
        assert map_box[0] - 1 <= tools[0] and tools[1] <= map_box[1] + 1 and tools[3] <= map_box[3] + 1, row  # 鈕不跑出圖外
        for text in texts:
            box = cast(list[float], text["box"])
            apart = box[1] <= tools[0] - 4 or tools[1] <= box[0] or box[3] <= tools[2] or tools[3] <= box[2]
            assert apart, (text["words"], box, row["wall"], tools)
    return {cast(str, row["wall"]): cast(str | None, row["aside"]) for row in rows}


def _switch_to(page: Page, scheme_id: str) -> None:
    page.locator("#zone-page-close").click()
    open_scheme(page, scheme_id)
    page.wait_for_function("name => document.getElementById('save-id').value === name", arg=scheme_id)
    page.wait_for_function("!document.querySelector('main').inert")
    in_step(page, "#zone-page-open").click()
    expect(page.locator("#zone-map")).to_be_visible()
    _settled(page)


def _back_door_scheme() -> dict[str, object]:
    """假房間改一份：後牆（y0）靠右開一扇門（借右牆那扇門的構造；位置是這裡自己編的）。地板小圖下緣外寫「門」，
    「切區 ▸」不准壓到它。"""
    scheme = json.loads(json.dumps(ZONE_NAMING_SCHEME))
    scheme["scheme_id"] = "zone-rear-opening-sample"
    zones = scheme["scene"]["surface_zones_by_wall"]
    door = next(zone for zone in zones["xL"] if zone["id"] == "door")["material"]
    plain = {"kind": "constant_impedance", "impedance_pa_s_m": 71500.0}
    zones["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [3.9, 4.8], "v_m": [0.0, 2.05], "material": door},
        {"area": "rectangle", "id": "auto1", "u_m": [0.0, 3.9], "v_m": [0.0, 3.15], "material": plain},
        {"area": "rectangle", "id": "auto2", "u_m": [4.8, 5.2], "v_m": [0.0, 3.15], "material": plain},
        {"area": "rectangle", "id": "auto3", "u_m": [3.9, 4.8], "v_m": [2.05, 3.15], "material": plain}]
    return cast(dict[str, object], scheme)


def test_face_titles_make_room_for_their_buttons(tmp_path: Path, browser: Browser) -> None:
    """一般與窄房間六面都有字母及小字面名。四面牆省去方向旁白，地板與天花保留方向。三間房的切區鈕都避開圖上的字，
    包括後牆靠右的門在地板小圖下緣標出的「門」。"""
    _prepare(tmp_path)
    narrow = _narrow_scheme()
    narrow["scheme_id"] = "zone-narrow-sample"
    _write(tmp_path, narrow)
    _write(tmp_path, _back_door_scheme())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        asides = _check_rows(page)
        assert all(asides[wall] is None for wall in WALLS), asides
        assert (asides["floor"], asides["ceiling"]) == ("從上往下看", "方向同地板圖")
        _switch_to(page, "zone-narrow-sample")
        asides = _check_rows(page)
        assert asides["yL"] is None and asides["y0"] is None, asides
        assert all(asides[wall] is None for wall in ("x0", "xL")), asides
        _switch_to(page, "zone-rear-opening-sample")
        _check_rows(page)
        doors = page.locator("#zone-map [data-face='floor'] text.zv-tiny", has_text="門")
        expect(doors).to_have_count(2)  # 右牆、後牆各一扇（後牆那扇的字在小圖下緣外）


@pytest.mark.parametrize(("start", "entry", "wall"), [
    ("flat", "map", "地板"),
    ("floor", "toolbar", "地板"),
    ("flat", "toolbar", "前牆"),
    ("all", "toolbar", "前牆"),
])
def test_cut_entry_returns_to_the_current_face(tmp_path: Path, browser: Browser, start: str, entry: str, wall: str) -> None:
    """#1900 兩個入口共用頁內立面圖。沒指定面時從前牆切，收起時回到正在切的那一面。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_overview(page)
        _settled(page)
        tabs = page.locator(BARS)
        tab = tabs.locator(f"#zone-tab-{start}")
        tab.click()
        trigger = page.locator("#zone-cut-floor") if entry == "map" else tabs.get_by_role("button", name="切區", exact=True)
        trigger.click()
        panel = page.locator("#zone-page #elevation-panel")
        expect(panel).to_be_visible()
        expect(page.locator("#zone-head-title")).to_have_text(f"正在切 {FACE_BUTTONS[wall]}")
        expect(page.get_by_text("切區中")).to_have_count(0)
        expect(page.get_by_role("button", name="切好了，回貼什麼")).to_have_count(0)
        done = tabs.locator("#zone-tab-cut")
        expect(done).to_have_text("取消切區")
        expect(done).to_be_in_viewport()
        expect(done).to_have_attribute("aria-pressed", "true")
        done.click()
        expect(panel).to_have_count(0)
        expect(tabs.get_by_role("button", name=FACE_BUTTONS[wall], exact=True)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#zone-face-map")).to_be_visible()
        expect(page.locator("#zone-face-map")).to_have_attribute("aria-label", f"{wall}正視")
        expect(done).to_be_focused()
        tab.click()
        expect(tab).to_have_attribute("aria-pressed", "true")
        picture = {"flat": "#zone-map", "all": "#zone-3d", "floor": "#zone-face-map"}[start]
        expect(page.locator(picture)).to_be_visible()
        tabs.locator("#zone-tab-yL").click()
        expect(page.locator("#zone-face-map")).to_have_attribute("aria-label", "前牆正視")
        assert watched.page_errors == []


def test_dimension_sidebar_navigates_and_edits_the_drawing(tmp_path: Path, browser: Browser) -> None:
    """尺寸表沿用 03 工具列，右欄操作左圖，換面或看展開圖回到主頁。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_overview(page)
        _settled(page)
        labels = [cast(str, page.locator(name).text_content()) for name in ("#zone-tab-all", *(f"#zone-tab-{wall}" for wall in FACE_TITLES),
                                                                           "#zone-tab-flat", "#zone-tab-cut", "#zone-page-close")]
        assert len(labels) == 10
        page.locator("#zone-page-close").click()
        side = page.locator("#wall-section #elevation-list")
        tabs = side.get_by_role("group", name="右欄看哪一面")
        expect(tabs.locator("button")).to_have_text(labels)
        expect(tabs.locator('[aria-pressed="true"]')).to_have_text("尺寸表")
        expect(page.get_by_role("button", name="◂ 回貼什麼")).to_have_count(0)
        drawing = page.locator("#elevation-svg")
        expect(drawing).to_have_attribute("data-wall", "yL")
        left, right = drawing.bounding_box(), side.bounding_box()
        assert left and right and left["x"] + left["width"] <= right["x"]
        side.locator("#elevation-symmetry-off").click()
        expect(side.locator("#elevation-symmetry-off")).to_have_attribute("aria-pressed", "true")
        _cut_by(page, "#elevation-list #elevation-clear")
        expect(side.locator("#elevation-undo-clear")).to_be_visible()
        expect(side.locator("[id^=zone-goto-]")).to_have_count(1)
        _drag(page, *FRONT_SIZE, (0.5, 0.5), (1.5, 1.5))
        expect(side.locator("[id^=zone-goto-]").nth(1)).to_be_visible()
        side.locator("#zone-numbers-fold summary").click()
        expect(side.locator("#zone-numbers tr").first).to_be_visible()
        tabs.get_by_role("button", name="E 地板", exact=True).click()
        expect(page.locator("#zone-face-map")).to_have_attribute("aria-label", "地板正視")
        expect(page.locator("#zone-tab-floor")).to_have_attribute("aria-pressed", "true")
        page.locator("#zone-page-close").click()
        tabs.get_by_role("button", name="展開圖").click()
        expect(page.locator("#zone-map")).to_be_visible()
        expect(page.locator("#zone-tab-flat")).to_have_attribute("aria-pressed", "true")
        assert watched.page_errors == []


@pytest.mark.parametrize("height", [900, 1100])
def test_stable_toolbar_bounds(tmp_path: Path, browser: Browser, height: int) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": height})
        _open_overview(page)
        _settled(page)
        tabs = page.locator(BARS)
        boxes: dict[str, object] = {}
        dimension = []
        for name in ("全部", "A 前牆", "展開圖", "切區", "尺寸表", "E 地板", "C 後牆", "D 左牆", "尺寸表", "B 右牆", "F 天花"):
            tabs.get_by_role("button", name=name, exact=True).click()
            expect(tabs.get_by_role("button", name="取消切區" if name == "切區" else name, exact=True)).to_have_attribute("aria-pressed", "true")
            if name == "尺寸表":  # 尺寸表是另一頁：它自己那一排與標題每次都在同一處
                dimension.append([tabs.bounding_box(), page.locator("#wall-step-title").bounding_box()])
                continue
            boxes[name] = page.evaluate(_BAR_BOXES)
            assert boxes[name] == boxes["全部"], boxes
        assert all(dimension[0]) and dimension[0] == dimension[1], dimension
        assert watched.page_errors == []


def test_stable_cut_navigation(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        tabs = page.locator(BARS)
        cut = tabs.get_by_role("button", name=re.compile("^(切區|取消切區|切好了)$"))  # 同一顆鈕：沒在切、切區中、切過
        face = page.locator("#zone-face-map")
        for name in ("前牆", "左牆", "右牆", "地板", "天花", "後牆"):
            tabs.get_by_role("button", name=FACE_BUTTONS[name], exact=True).click()
            expect(face).to_have_attribute("aria-label", f"{name}正視")
            expect(page.locator("#zone-page #elevation-panel")).to_have_count(0)
            expect(cut).to_have_attribute("aria-pressed", "false")
        tabs.get_by_role("button", name="A 前牆", exact=True).click()
        cut.click()
        tabs.get_by_role("button", name="C 後牆", exact=True).click(timeout=3000)
        expect(cut).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#elevation-svg")).to_have_attribute("data-wall", "y0")
        expect(page.locator("#elevation .zone[data-zone-id=z2]")).to_have_count(0)
        _cut_here(page, *FRONT_SIZE, (1.0, 2.5), (2.0, 2.95))
        cut.click()
        expect(cut).to_have_attribute("aria-pressed", "false")
        expect(face).to_have_attribute("aria-label", "後牆正視")
        expect(face.locator(".zv-zone[data-wall=y0][data-zone=z2]")).to_be_visible()
        for name in ("全部", "展開圖", "尺寸表"):
            cut.click()
            if name == "尺寸表":
                tabs.get_by_role("button", name="E 地板", exact=True).click()
                expect(page.locator("#elevation-svg")).to_have_attribute("data-wall", "floor")
            tabs.get_by_role("button", name=name, exact=True).click()
            expect(cut).to_have_attribute("aria-pressed", "false")
            expect(tabs.get_by_role("button", name=name, exact=True)).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#elevation-svg")).to_have_attribute("data-wall", "floor")
        cut.click()
        expect(page.locator("#elevation-svg")).to_have_attribute("data-wall", "yL")
        assert watched.page_errors == []


def test_toolbar_with_classic_scrollbar(tmp_path: Path, browser: Browser) -> None:
    """#1900 尺寸表右欄出現占寬的捲軸，切區沒有；去過尺寸表再回來，標頭、圖例列、小俯視圖仍在同一處、同樣大。"""
    _prepare(tmp_path)
    with (
        browser.browser_type.launch(ignore_default_args=["--hide-scrollbars"]) as chromium,
        _serve(tmp_path) as base,
        _open(chromium, base, viewport_width=1440) as watched,
    ):
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 700})
        _open_overview(page)
        _settled(page)
        tabs = page.locator(BARS)
        boxes: dict[str, object] = {}
        for name in ("全部", "A 前牆", "切區", "尺寸表", "E 地板"):
            tabs.get_by_role("button", name=name, exact=True).click()
            expect(tabs.get_by_role("button", name="取消切區" if name == "切區" else name, exact=True)).to_have_attribute("aria-pressed", "true")
            if name != "尺寸表":
                boxes[name] = page.evaluate(_BAR_BOXES)
            if name == "切區":
                assert page.locator(".zv-side:visible").evaluate("e => e.scrollHeight <= e.clientHeight")
            if name == "尺寸表":
                assert page.locator("#elevation-list:visible").evaluate("""e =>
                    getComputedStyle(e).overflowY === "auto" && e.scrollHeight > e.clientHeight &&
                    e.offsetWidth - e.clientWidth >
                    parseFloat(getComputedStyle(e).borderLeftWidth) + parseFloat(getComputedStyle(e).borderRightWidth)""")
        assert boxes["全部"] and all(box == boxes["全部"] for box in boxes.values()), boxes
        assert watched.page_errors == []
