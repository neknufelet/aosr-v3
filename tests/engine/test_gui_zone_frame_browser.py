"""03「貼什麼」的固定骨架與小俯視圖選面（#2099，整體版面重整第 2 棒）。

考看得到的行為：三種看法來回切，標頭、圖例列、右欄、頁底、右下角那一顆一個像素都不跳；1280×720 不出整頁捲軸；
小俯視圖不管幾面字母都不疊、每一面都點得到；圖例的數字照伺服器、點了只看那一類，沒有答案時不報數字；
頁底每一種狀態最多一顆橘色、擋住時按不下去。房間全部是考卷自己編的（``_zone_tally_room``、``_zone_frame_faces``）。
整支共用一台伺服器、一個分頁。"""
from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.gui.zone_design import write_design
from tests.engine._finish_page_case import ROOM, hold, wait_held
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import wait_settled
from tests.engine._zone_frame_faces import Face, faces
from tests.engine._zone_material_steps import LIT
from tests.engine._zone_tally_room import SEARCH, Case, counts, eight_faces, four_corners, shoebox
from tests.engine.test_gui_browser import Watched, _open, _serve, browser as browser
from tests.engine._gradient_gui_cases import _axis_scheme, SEARCH as SEARCH_ZONES, _design
from tests.engine._fake_launcher import FakeLauncher

EIGHT, SIX, TEN, BARE, TIGHT = "frame-eight", "frame-six", "frame-ten", "frame-bare", "frame-tight"
RELEASE = "release-fake-run"
ORANGE = "rgb(243, 154, 91)"
SIZES = ((1280, 720), (1440, 900), (1920, 1080))
VIEWS = ("#zone-3d-perspective", "#zone-tab-flat", "#zone-view-face")
PARTS = {"head": "#zone-head", "keys": "#zone-keys", "side": "#zone-side", "nav": "#zone-mini-plan", "foot": "#zone-result",
         "calc": "#zone-page-calc", "go": "#zone-page-search", "cut": "#zone-tab-cut"}
_BOXES = """parts => Object.fromEntries(Object.entries(parts).map(([name, selector]) => {
    const box = document.querySelector(selector).getBoundingClientRect(); return [name, [box.x, box.y, box.width, box.height]]; }))"""
_OVERFLOW = "() => [document.documentElement.scrollWidth - innerWidth, document.documentElement.scrollHeight - innerHeight]"
# 頁面上真的畫成橘色的每一個元件（底、框、字、線都算）；頂列不在這一棒的範圍。
_ORANGE = """orange => [...document.querySelectorAll('#zone-page, #zone-page *')].filter(node => {
    if (!node.getClientRects().length) return false;
    const style = getComputedStyle(node);
    return [style.backgroundColor, style.fill, style.stroke].includes(orange) || style.backgroundImage.includes(orange)
        || (style.borderTopStyle !== 'none' && parseFloat(style.borderTopWidth) > 0 && style.borderTopColor === orange)
        || (node.childElementCount === 0 && node.textContent.trim() && style.color === orange);
}).map(node => node.id || node.className.baseVal || node.className)"""
_LAYOUTS = """rooms => rooms.map(faces => { const {cells, walls} = window.zoneMiniPlan.layout(faces); return {cells, walls}; })"""
_MOUNT = """faces => { window.__picked = [];
    const nav = window.zoneMiniPlan.build({faces, current: null, title: '選一面', note: '', prefix: 'try-',
        pick: key => window.__picked.push(key), all: () => window.__picked.push('all')});
    nav.id = 'try-plan'; document.querySelector('#zone-mini-plan, #try-plan').replaceWith(nav); }"""
_CELLS = """() => [...document.querySelectorAll('#try-plan button[data-face]')].map(node => { const box = node.getBoundingClientRect();
    return {key: node.dataset.face, x: box.x, y: box.y, w: box.width, h: box.height}; })"""
_WALL_BY_LETTER = """() => { const box = document.querySelector('#zone-mini-plan .zf-cell[aria-pressed=true]').getBoundingClientRect();
    const middle = node => { const at = node.getBoundingClientRect(); return [at.x + at.width / 2, at.y + at.height / 2]; };
    const far = node => { const [x, y] = middle(node); return Math.hypot(x - box.x - box.width / 2, y - box.y - box.height / 2); };
    const walls = [...document.querySelectorAll('#zone-mini-plan .zf-wall')].sort((a, b) => far(a) - far(b));
    return walls[0].classList.contains('on'); }"""
# 開頁那道門判定完了（app.js 的 showInputPage／enterEmptyStart 收掉 loading），或寫明這一頁沒有讀完。
_BOOTED = """() => document.body.dataset.inputStart !== 'loading'
    || document.getElementById('boot-note').classList.contains('notice')"""
_TOP_AT = "([x, y]) => document.elementFromPoint(x, y)?.closest('button')?.dataset.face ?? null"


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("frame")


@pytest.fixture(scope="module")
def shared(folder: Path, browser: Browser) -> Iterator[tuple[str, Watched]]:
    eight, six = eight_faces(), shoebox()
    tight = deepcopy(six.zones)
    tight["x0"]["z1"] = SEARCH | {"max_depth_m": 0.005}
    for case in (eight.named(EIGHT), six.named(SIX), four_corners().named(TEN), Case(six.document, {}, six.answer).named(BARE),
                 Case(six.document, tight, six.answer).named(TIGHT)):
        case.write(folder)
    # 「放進 04」開的那一筆計算是假的：等考卷放行才結束，離開碼 1（沒算成）。
    wait = f"import pathlib, sys, time\nfor _ in range(1200):\n    if pathlib.Path({str(folder / RELEASE)!r}).exists(): break\n    time.sleep(0.05)\nsys.exit(1)"
    with _serve(folder, (sys.executable, "-c", wait)) as base, _open(browser, "about:blank") as watched:
        try:
            yield base, watched
        finally:
            (folder / RELEASE).touch()


@pytest.fixture(scope="module")
def recalculated_job(folder: Path, shared: tuple[str, Watched]) -> str:
    """另一間（ROOM）最佳化材料與完整重算都做完了，還沒放進 04：工作紀錄照產品寫入端寫，伺服器照著讀。"""
    from tests.engine._direct_page_case import recalculated  # 舊程式樹上的考卷會借這一檔的量法，那邊沒有直解的格式

    scheme = _axis_scheme()
    (folder / "schemes" / f"{ROOM}.json").write_text(scheme.model_dump_json(), encoding="utf-8")
    write_design(folder, _design(SEARCH_ZONES), scheme)
    return recalculated(folder, FakeLauncher())[1]


@contextmanager
def _room(shared: tuple[str, Watched], name: str, *, settled: bool = True) -> Iterator[Page]:
    base, watched = shared
    page = watched.page
    page.set_viewport_size({"width": SIZES[0][0], "height": SIZES[0][1]})
    page.goto(f"{base}/?step=03&scheme={name}")
    # goto 只等到 load；載完才開始的開頁那一串（約 30 個請求、伺服器真的算判決與平面圖）閒機器就要兩秒多，擠的機器超過 5 秒（#2105）。
    # 先等頁面自己說開頁判定完了（_open 開別頁時等 networkidle，這裡有題扣著請求，不能等那個），expect 只量開好之後看不看得到。
    page.wait_for_function(_BOOTED)
    expect(page.locator("#zone-page")).to_be_visible()
    # 先便宜地核一次新骨架在不在，舊程式在這裡就紅，不等到逾時。
    assert page.evaluate("[typeof window.zoneFrame, typeof window.zoneMiniPlan]") == ["object", "object"]
    page.locator("#zone-tab-flat").click()  # 上一題可能停在 3D（這台瀏覽器會記住）：每一題都從展開圖開始
    expect(page.locator("#zone-map")).to_be_visible()
    if settled:
        wait_settled(page)
    watched.console_errors.clear()
    watched.page_errors.clear()
    yield page
    assert watched.page_errors == [] and watched.console_errors == []


def _switch(page: Page, name: str) -> None:
    """同一頁換到另一間，等判決回來。"""
    page.evaluate("name => openScheme(name)", name)
    page.wait_for_function("name => scheme.scheme_id === name", arg=name)
    wait_settled(page)


def _boxes(page: Page) -> dict[str, list[float]]:
    return cast(dict[str, list[float]], page.evaluate(_BOXES, PARTS))


def test_switching_views_never_moves_the_frame_and_the_page_never_scrolls(shared: tuple[str, Watched]) -> None:
    with _room(shared, EIGHT) as page:
        first: dict[str, list[float]] = {}
        for size in SIZES[::-1]:  # 最小的最後量：底下接著用那個大小
            page.set_viewport_size({"width": size[0], "height": size[1]})
            first = {}
            for view in (*VIEWS, *VIEWS[-2::-1]):
                page.locator(view).click()
                expect(page.locator(view)).to_have_attribute("aria-pressed", "true")
                boxes = _boxes(page)
                first = first or boxes
                assert boxes == first, (size, view)
                assert page.evaluate(_OVERFLOW) == [0, 0], (size, view)
            assert [first["head"][3], first["keys"][3], first["nav"][3], first["foot"][3]] == [56, 36, 172, 66]
            assert first["side"][2] == first["nav"][2] == 380 and first["cut"][2] == 118
            assert first["go"][2:] == [154, 42] and first["calc"][2:] == [154, 42]
            assert first["foot"][1] + 66 == size[1] and first["side"][0] + 380 == size[0]
        # 選了一區、圖例篩著、切區中，骨架照樣不動。
        page.locator("#zone-view-face").click()
        page.locator("#zone-page .zv-zone .zv-fill").first.click()
        expect(page.locator("#zone-panel")).to_be_visible()
        assert _boxes(page) == first and page.evaluate(_OVERFLOW) == [0, 0]
        page.locator("#zone-tab-cut").click()
        expect(page.locator("#zone-page #elevation-panel")).to_be_visible()
        assert _boxes(page) == first and page.evaluate(_OVERFLOW) == [0, 0]
        assert page.locator("#zone-page-search").is_disabled() and page.locator("#zone-page-calc").is_disabled()
        expect(page.locator("#zone-foot-head")).to_have_text("切完或取消後即可繼續")
        page.locator("#zone-tab-cut").click()
        expect(page.locator("#zone-face-map")).to_be_visible()
        assert _boxes(page) == first


def _apart(cells: list[dict[str, float]]) -> bool:
    return all(a["x"] + a["w"] <= b["x"] + 0.01 or b["x"] + b["w"] <= a["x"] + 0.01 or a["y"] + a["h"] <= b["y"] + 0.01
               or b["y"] + b["h"] <= a["y"] + 0.01 for index, a in enumerate(cells) for b in cells[index + 1:])


def test_mini_plan_letters_never_overlap_and_every_face_takes_a_real_click(shared: tuple[str, Watched]) -> None:
    """一次餵很多間：鞋盒、切一角到四角（0.3 公尺的小角也有）、一角切好幾段，前牆在四個方向，牆段兩端誰先誰後兩種都給；最多 22 面。
    再真的畫出 6、8、14 面三間，一面一面用滑鼠點（10 面的實房在下一題）。"""
    cuts = [(a, b, c, d) for a in (0.0, 0.3, 0.9, 1.8) for b in (0.0, 0.3, 1.8) for c in (0.0, 0.9) for d in (0.0, 0.3, 1.8)]
    rooms: list[list[Face]] = [faces(cut, turns=turns, against=(index + turns) % 2 == 0) for index, cut in enumerate(cuts) for turns in range(4)]
    rooms += [faces((cut,) * 4, steps=steps, turns=turns, against=turns % 2 == 0) for cut in (0.3, 0.9, 1.8) for steps in (2, 3, 4) for turns in range(4)]
    with _room(shared, EIGHT) as page:
        found = cast(list[dict[str, object]], page.evaluate(_LAYOUTS, rooms))
        for room, size in ((faces(), 6), (faces((0.9, 0, 0, 0.9), against=True), 8), (faces((0.9,) * 4, steps=2), 14)):
            assert len(room) == size
            _click_every_face(page, room)
    assert len(found) == len(rooms) and max(len(room) for room in rooms) == 22
    for room, layout in zip(rooms, found, strict=True):
        cells = cast(list[dict[str, float]], layout["cells"])
        assert [cell["key"] for cell in cells] == [face["key"] for face in room]
        assert _apart(cells), room
        assert all(0 <= cell["x"] and cell["x"] + cell["w"] <= 188 and 0 <= cell["y"] and cell["y"] + cell["h"] <= 154 for cell in cells), room
        # 前牆在上、右牆在右：俯視圖不准左右相反，也不准跟著方案座標轉走。
        at = {str(face["name"]): cell for face, cell in zip(room, cells, strict=True)}
        assert at["前牆"]["y"] < at["後牆"]["y"] and at["左牆"]["x"] < at["右牆"]["x"], room
        # 畫出來的那一段跟字母是同一側：前後左右四面，字母都在自己那一段的外面。
        lines = {str(face["name"]): line for face, line in zip(room, cast(list[dict[str, list[float]]], layout["walls"]), strict=False)}
        for name, axis, sign in (("前牆", 1, -1), ("後牆", 1, 1), ("左牆", 0, -1), ("右牆", 0, 1)):
            cell, line = at[name], lines[name]
            letter = (cell["x"] + cell["w"] / 2, cell["y"] + cell["h"] / 2)[axis]
            assert (letter - (line["a"][axis] + line["b"][axis]) / 2) * sign > 0, (name, room)


def _click_every_face(page: Page, room: list[Face]) -> None:
    page.evaluate(_MOUNT, room)
    cells = cast(list[dict[str, float]], page.evaluate(_CELLS))
    assert _apart(cells)
    assert set(cast(list[str], page.evaluate(
        "() => [...document.querySelectorAll('#try-plan .zf-lead')].map(line => getComputedStyle(line).pointerEvents)"))) <= {"none"}
    for cell in cells:
        centre = [cell["x"] + cell["w"] / 2, cell["y"] + cell["h"] / 2]
        assert page.evaluate(_TOP_AT, centre) == cell["key"]
        page.mouse.click(*centre)
    page.locator("#try-all").click()
    assert page.evaluate("window.__picked") == [*(face["key"] for face in room), "all"]
    words = page.locator("#try-plan button[data-face]").all_text_contents()
    assert words == [f"{face['letter']} {face['name']}" for face in room]


def test_the_mini_plan_is_the_one_place_that_changes_the_face(shared: tuple[str, Watched]) -> None:
    with _room(shared, EIGHT) as page:
        _walk_every_face(page, 8)
        _switch(page, TEN)
        _walk_every_face(page, 10)


def _walk_every_face(page: Page, size: int) -> None:
    assert page.locator("#zone-page .zf-rule").text_content() == "前牆是 A，順時針往下排；地板、天花排最後。"
    named = cast(list[list[str]], page.evaluate("() => zoneFaceKeys().map(wall => [wall, zoneFaceName(wall)])"))
    assert len(named) == size
    for wall, words in named:
        page.locator(f"#zone-tab-{wall}").click()
        expect(page.locator("#zone-head-title")).to_have_text(words)
        expect(page.locator("#zone-mini-now")).to_have_text(words)
        expect(page.locator(f"#zone-face-title-{wall}")).to_be_attached()
        assert page.evaluate("() => [...document.querySelectorAll('#zone-mini-plan button[data-face][aria-pressed=true]')].map(node => node.dataset.face)") == [wall]
        if wall not in ("floor", "ceiling"):  # 亮起來的那一段就在按下去的字母旁邊，不是對面那一道
            assert page.evaluate(_WALL_BY_LETTER), wall
    page.locator("#zone-tab-all").click()
    expect(page.locator("#zone-3d")).to_be_visible()
    expect(page.locator("#zone-tab-all")).to_have_attribute("aria-pressed", "true")
    assert page.locator("#zone-page button[id^=zone-tab-][data-face]").count() == size


def _legend(page: Page) -> list[str | None]:
    return [page.locator(f"#zone-result-{kind}").get_attribute("data-count") for kind in ("search", "fixed", "still", "opening")]


def test_legend_counts_filter_one_kind_and_far_walls_stay_as_bright_as_near_ones(shared: tuple[str, Watched]) -> None:
    tally = eight_faces().tally
    wanted = counts(tally)
    zones = {kind: sorted(f"{wall}/{key}" for wall, items in tally.items() for key, item in items.items() if item["kind"] == kind)
             for kind in ("search", "fixed", "keep", "opening")}
    with _room(shared, EIGHT) as page:
        assert _legend(page) == [str(wanted[kind]) for kind in ("search", "fixed", "keep", "opening")] == ["14", "1", "17", "2"]
        assert page.locator("#zone-keys .zf-key .zf-word").all_inner_texts() == ["最佳化材料 14", "指定 1", "初始材質 17", "門窗 2"]
        expect(page.locator("#zone-keys-total")).to_have_text("共 34 區")
        everything = page.evaluate(LIT)
        assert len(everything) == 34
        for kind, key in (("search", "search"), ("fixed", "fixed"), ("still", "keep"), ("opening", "opening")):
            page.locator(f"#zone-result-{kind}").click()
            assert page.evaluate(LIT) == zones[key], kind
        page.locator("#zone-3d-perspective").click()
        assert set(page.evaluate(LIT)) <= set(zones["opening"])
        page.locator("#zone-result-opening").click()
        assert page.locator("#zone-result-opening").get_attribute("aria-pressed") == "false"
        assert page.locator("#zone-3d .zv3-dim").count() == 0
        # 遠的牆不調暗（跟近的一樣亮）。
        page.locator("#zone-3d-near").click()
        opacity = page.evaluate("() => [...document.querySelectorAll('#zone-3d .zv3-face')].map(face => getComputedStyle(face).opacity)")
        assert len(opacity) >= 7 and set(opacity) == {"1"}
        assert page.locator("#zone-3d .zv3-far, #zone-3d [data-far]").count() == 0
        rules = page.evaluate("() => [...document.styleSheets].flatMap(sheet => [...sheet.cssRules]).map(rule => rule.cssText).join(' ')")
        assert ".zv3-zone" in rules and "zv3-far" not in rules
        page.locator("#zone-tab-flat").click()
        assert page.evaluate(LIT) == everything


def _refuse(page: Page, held: list[Route]) -> int:
    """扣住的全部回 503 放掉，再拆攔截，回放了幾個；考卷中途紅了也會走到這裡，不留給下一題。"""
    refused = 0
    while held:
        held.pop().fulfill(status=503, json={"error": "考卷故意回的"})
        refused += 1
    page.unroute("**/api/zone-limits")
    return refused


def _forget_refusals(watched: Watched, refused: int) -> None:
    """收掉考卷自己造的 503 主控台記錄。記錄跟回覆分頭送到考卷這邊，可能比回覆晚：等到齊了才收，早收一步，晚到的那一條
    就會算成頁面自己的錯（#2105 第 117 行）。只准有考卷造的那幾條，多一條或不是 503 都紅。"""
    for _ in range(250):
        if len(watched.console_errors) >= refused:
            break
        watched.page.wait_for_timeout(20)
    assert len(watched.console_errors) == refused and all("503" in text for text in watched.console_errors), watched.console_errors
    watched.console_errors.clear()


def test_legend_says_so_while_the_answer_is_missing(shared: tuple[str, Watched], request: pytest.FixtureRequest) -> None:
    page = shared[1].page
    held: list[Route] = []
    page.route("**/api/zone-limits", lambda route: held.append(route))
    request.addfinalizer(lambda: _refuse(page, held))
    with _room(shared, EIGHT, settled=False):
        expect(page.locator("#zone-keys-total")).to_have_text("區數檢查中")
        assert _legend(page) == [None] * 4
        assert not any(char.isdigit() for char in page.locator("#zone-keys").inner_text() + page.locator("#zone-foot-head").inner_text())
        expect(page.locator("#zone-page-search")).to_be_enabled()
        refused = _refuse(page, held)
        expect(page.locator("#zone-keys-total")).to_have_text("區數無法確認")
        assert _legend(page) == [None] * 4
        assert not any(char.isdigit() for char in page.locator("#zone-keys").inner_text())
        _forget_refusals(shared[1], refused)


# 頁底狀態表（final-spec 第四節「03」）：狀況 → 左邊那句、紅不紅、左格、右格（字、按不按得下去）、橘色在哪一格。
IDLE: dict[str, object] = {"calc": "idle", "count": 14}
BLOCKED = {"head": "A-1 放不下任何一種材料", "bad": True}
STUCK = {"head": "清單有紅框要先處理", "bad": False}
CALC, GO = "照現況算一次", "最佳化材料 ›"
CALC_FIRST, GO_FIRST = "套用並照現況算一次", "套用並最佳化材料 ›"
STATES: dict[str, tuple[dict[str, object], tuple[str, bool, str, bool, str, bool, str]]] = {
    "平常": ({}, ("14 區可調", False, CALC, True, GO, True, "right")),
    "改過沒套用": ({"pending": True}, ("改過，還沒套用", False, CALC_FIRST, True, GO_FIRST, True, "right")),
    "改到一半": ({"pending": True, "cannotApply": True}, ("先完成這幾區的設定", False, CALC_FIRST, False, GO_FIRST, False, "")),
    "改成沒有要最佳化": ({"pending": True, "count": 0}, ("改過，還沒套用", False, CALC_FIRST, True, GO_FIRST, False, "left")),
    "沒有要最佳化": ({"count": 0}, ("沒有可調的區", False, CALC, True, GO, False, "left")),
    "放不下": ({"block": BLOCKED}, ("A-1 放不下任何一種材料", True, CALC, False, GO, False, "")),
    "清單有紅框": ({"block": STUCK}, ("清單有紅框要先處理", False, CALC, True, GO, False, "")),
    "切區中": ({"cutting": True, "calc": "done"}, ("切完或取消後即可繼續", False, CALC, False, GO, False, "")),
    "剛按下去": ({"calc": "sending"}, ("正在送出這一次計算", False, "送出中…", False, GO, False, "")),
    "正在算": ({"calc": "running"}, ("14 區可調", False, "計算中…", False, GO, True, "")),  # 計時與停止只在頂列那一格
    "正在算又放不下": ({"calc": "running", "block": BLOCKED}, ("14 區可調", False, "計算中…", False, GO, False, "")),
    "正在算又沒有可調的": ({"calc": "running", "count": 0}, ("沒有可調的區", False, "計算中…", False, GO, False, "")),
    "算好了": ({"calc": "done"}, ("算好了", False, "看結果", True, GO, True, "left")),
    "算好了又改": ({"calc": "done", "pending": True}, ("改過，還沒套用", False, CALC_FIRST, True, GO_FIRST, True, "right")),
    "沒算完": ({"calc": "failed"}, ("沒算完，可以再算一次", True, "再算一次", True, GO, True, "right")),
    "沒算完又沒有要最佳化": ({"calc": "failed", "count": 0}, ("沒算完，可以再算一次", True, "再算一次", True, GO, False, "left")),
    "檢查中": ({"missing": "檢查中"}, ("還在檢查每一區", False, CALC, True, GO, True, "right")),
    "無法確認": ({"missing": "無法確認"}, ("無法確認每一區", False, CALC, True, GO, True, "right")),
    "正在最佳化": ({"job": "running"}, ("正在最佳化材料", False, CALC, True, GO, True, "")),
    "還差兩步": ({"job": "wait"}, ("最佳化好了，還差 2 步", False, CALC, True, GO, True, "right")),
    "還差一步": ({"job": "last"}, ("完整數據算好了，還差 1 步", False, CALC, True, GO, True, "right")),
    "整理中": ({"job": "tidy"}, ("正在整理結果", False, CALC, True, GO, True, "")),
    "整理沒算成": ({"job": "untidy"}, ("最佳化好了，整理結果沒算成", True, CALC, True, GO, True, "right")),
    "讀不到進度": ({"job": "unread"}, ("還沒取得最佳化材料的進度", False, CALC, True, GO, True, "")),
    "在結果裡": ({"job": "done"}, ("14 區可調", False, CALC, True, GO, True, "right")),  # 要再最佳化照樣從這裡進去，旁邊帶一條去看上次結果的路
}
_FOOTS = """facts => facts.map(one => { const {head, bad, left, right} = window.zoneFrame.footState(one);
    return [head, bad, left.text, !left.disabled, right.text, !right.disabled, left.go && right.go ? 'both' : left.go ? 'left' : right.go ? 'right' : '']; })"""


def test_foot_has_one_answer_per_state_and_follows_a_pending_edit(shared: tuple[str, Watched]) -> None:
    with _room(shared, TIGHT) as page:
        # 有一區放不下的那一間：真的頁底照講、兩顆都停。
        said = page.locator("#zone-foot-head")
        expect(said).to_have_text("A-1 放不下任何一種材料")
        assert said.evaluate("node => getComputedStyle(node).color") == "rgb(232, 143, 134)"
        assert page.locator("#zone-page-search").is_disabled() and page.locator("#zone-page-calc").is_disabled()
        assert page.evaluate(_ORANGE, ORANGE) == []
        boxes = _boxes(page)
        page.locator("#zone-view-face").click()
        assert _boxes(page) == boxes and page.evaluate(_OVERFLOW) == [0, 0]
        _switch(page, EIGHT)
        page.locator("#zone-tab-flat").click()
        found = cast(list[list[object]], page.evaluate(_FOOTS, [IDLE | facts for facts, _ in STATES.values()]))
        assert dict(zip(STATES, map(tuple, found), strict=True)) == {name: wanted for name, (_, wanted) in STATES.items()}
        # 真的頁底接的就是那一張表：計算狀態照輸入頁頁底寫的那一格，整頁橘色只有那一顆。
        expect(page.locator("#zone-foot-head")).to_have_text("14 區可調")
        assert page.evaluate(_ORANGE, ORANGE) == ["zone-page-search"]
        for state, head, orange in (("running", "14 區可調", []), ("done", "算好了", ["zone-page-calc"]),
                                    ("failed", "沒算完，可以再算一次", ["zone-page-search"])):
            page.evaluate("state => { document.getElementById('input-footer').dataset.state = state; renderSearchAction(); }", state)
            expect(page.locator("#zone-foot-head")).to_have_text(head)
            expect(page.locator("#zone-page-calc")).to_have_text({"running": "計算中…", "done": "看結果", "failed": "再算一次"}[state])
            assert page.evaluate(_ORANGE, ORANGE) == orange, state
        page.evaluate("() => { document.getElementById('input-footer').dataset.state = 'idle'; renderSearchAction(); }")
        page.locator('#zone-map [data-wall="x0"][data-zone="z1"] .zv-fill').click()
        page.locator("#zone-panel-option-keep_original").click()
        expect(page.locator("#zone-foot-head")).to_have_text("改過，還沒套用")
        expect(page.locator("#zone-page-search")).to_have_text("套用並最佳化材料 ›")
        expect(page.locator("#zone-page-calc")).to_have_text("套用並照現況算一次")
        assert page.evaluate(_ORANGE, ORANGE) == ["zone-page-search"]
        page.locator("#zone-panel-option-fixed").click()  # 還沒挑哪一種：兩顆都按不下去
        expect(page.locator("#zone-foot-head")).to_have_text("先完成這幾區的設定")
        assert page.locator("#zone-page-search").is_disabled() and page.locator("#zone-page-calc").is_disabled()
        assert page.evaluate(_ORANGE, ORANGE) == []


def _said(page: Page, wanted: str) -> tuple[str, list[str], int]:
    """頁底等到 wanted 那一句（等不到就照現在的），回：那一句、整頁哪幾顆是橘色、有幾個去 04 的連結。"""
    head = page.locator("#zone-foot-head")
    try:
        expect(head).to_have_text(wanted, timeout=6000)
    except AssertionError:
        pass
    return head.inner_text(), cast(list[str], page.evaluate(_ORANGE, ORANGE)), page.locator("#zone-result a[href='/?step=04']").count()


def test_foot_says_how_far_the_recalculated_run_got_from_the_real_answers(shared: tuple[str, Watched], folder: Path, recalculated_job: str) -> None:
    """R1 第 1 項：最新一次重算好了，放進 04 了沒、那一筆計算到哪，從真的伺服器一路走到頁底那句、橘鈕與 04 連結（只有 503 是攔的）。"""
    job_id, (base, watched) = recalculated_job, shared
    page, detail = watched.page, f"**/api/gradient/runs/{job_id}/detail"
    bare = "沒有可調的區"
    wanted = {"晚到的明細不算到別間": (bare, ["zone-page-calc"], 0), "明細 503": ("還沒取得最佳化材料的進度", [], 0),
              "還沒放進 04": ("完整數據算好了，還差 1 步", ["zone-page-search"], 0), "放進去了還在算": ("正在整理結果", [], 0),
              "那一筆沒算成": ("最佳化好了，整理結果沒算成", ["zone-page-search"], 1), "那一筆算完了": ("", ["zone-page-search"], 1)}  # 字跟平常一樣（幾區可調），多一條「看上次最佳化的結果」
    seen: dict[str, tuple[str, list[str], int]] = {}

    def look(state: str) -> None:
        seen[state] = _said(page, wanted[state][0])
    held = hold(page, detail)  # 第一次的明細扣著：先不猜，換到別間之後才回 503
    with _room(shared, ROOM):
        neutral = page.locator("#zone-foot-head").inner_text()
        asks = page.evaluate("Boolean(window.finishSteps)")  # 舊版這一頁根本不問明細
        if asks:
            wait_held(page, held)
        _switch(page, BARE)
        if asks:
            with page.expect_response(detail):
                held.pop().fulfill(status=503, json={"error": "考卷故意回的"})
        page.unroute(detail)
        _forget_refusals(watched, 1 if asks else 0)
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")  # 晚到的那一份處理完才量
        look("晚到的明細不算到別間")
        assert page.locator("#zone-page-search").is_disabled()  # 沒有要最佳化的：只有直接算一次可按
        _switch(page, ROOM)
        look("明細 503")
        page.evaluate("window.finishSteps?.refresh()")
        look("還沒放進 04")
        # 跟 04 頁底按「放進 04 結果」同一支（舊版沒有，直接打同一條路）。
        assert page.evaluate("""([id, path]) => window.finishSteps ? window.finishSteps.send(id, 'adopt')
            : fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'}).then(answer => answer.ok)""",
            [job_id, f"/api/gradient/runs/{job_id}/adopt"])
        look("放進去了還在算")
        run = json.loads((folder / "gradient" / job_id / "adopted.json").read_text(encoding="utf-8"))["run_id"]
        (folder / RELEASE).touch()
        while page.request.get(f"{base}/api/runs/{run}").json()["status"] == "running":
            time.sleep(0.05)
        page.wait_for_timeout(1600)  # 還在整理的那一份隔 1.5 秒才再問（finish_steps.js 的 askDetail）
        page.evaluate("window.finishSteps?.refresh()")
        look("那一筆沒算成")
    state = folder / "runs" / f"{run}.json"
    state.write_text(json.dumps(json.loads(state.read_text(encoding="utf-8")) | {"status": "done", "exit_code": 0}), encoding="utf-8")
    with _room(shared, ROOM):
        assert re.fullmatch(r"[1-9]\d* 區可調", neutral), neutral
        again = page.locator("#zone-result a[href='/?step=04']")
        expect(again).to_have_text("看上次最佳化的結果")
        wanted["那一筆算完了"] = (neutral, *wanted["那一筆算完了"][1:])
        look("那一筆算完了")
        assert seen == wanted
        again.click()  # 去看：同一頁換到 04，還是這一間
        expect(page.locator("#results-room")).to_have_text(ROOM)
        expect(page.locator("#results-foot")).to_be_visible()
