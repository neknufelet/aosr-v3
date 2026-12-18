"""01「初始材質」的門窗就地改（12-05 起是右欄「門窗」那一頁）（老闆 12-01：「按門窗會跑到第三項貼什麼…我明明現在在空房」）：按下去在 01 打開，
不換到 03；在前牆加一個門、改寬、換成窗、刪掉，每一步存檔後方案那一面逐欄核。方案是考卷自編的那一間（不是老闆的房間）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Locator, Page, Route, expect
from pydantic import TypeAdapter

from aosr.gui.material_editor import user_library_path
from aosr.materials.library import FixedEntry, LibraryEntry, builtin_entries, dump_user_library, fixed_surface
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import reveal
from tests.engine._input_step import show_setup_tab
from tests.engine._sample_material_library import SAMPLE_USER_ENTRIES
from tests.engine.test_gui_archive import _bundle, _saved
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser, result as result
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write

Doc = dict[str, object]
DOOR = "door_wood_solid"
WINDOW = "glass_double_gap30"  # 3 mm 單層玻璃不再給新加的選（老闆 12-04）


# 別處把門改矮成 1.5 m（照 elevation.js 縮放那一下直接改方案裡那一區），再叫這一塊重畫（正在打字時延後）。
# 縮放那一下伺服器會把門上面那一條補下來蓋滿整面（/api/zone-cut，改房高走 /api/zone-resize 也一樣）；這裡也一起改，不然方案留一條縫，
# 這段空檔裡背景剛好問一次平面圖（雲端慢時）就回 422、主控台多一條錯。
SHORTEN_DOOR = """() => {
  const id = document.querySelector(".initial-opening").dataset.zone;
  const zones = scheme.scene.surface_zones_by_wall.x0, door = zones.find(zone => zone.id === id);
  const above = zones.find(zone => zone !== door && zone.u_m[0] === door.u_m[0] && zone.u_m[1] === door.u_m[1]
                                   && zone.v_m[0] === door.v_m[1]);
  if (!above) throw new Error("門上面那一條不在");
  door.v_m = [0, 1.5];
  above.v_m = [1.5, above.v_m[1]];
  window.renderInitialMaterials();
}"""


def _material(entry_id: str) -> Doc:
    entry, = [item for item in builtin_entries() if item.id == entry_id]
    material = fixed_surface(entry)
    assert material is not None
    dumped = cast(Doc, material.model_dump(mode="json"))
    if dumped.get("kind") != "measured_impedance":
        return dumped
    # 實測表空白的虛部當 0（方案檔不收空白，進物理時本來就這樣補）。
    points = cast(list[Doc], dumped["points"])
    return dumped | {"points": [point | {"imag_pa_s_m": point.get("imag_pa_s_m") or 0.0} for point in points]}


def _front(tmp_path: Path) -> list[Doc]:
    """存好的方案前牆（喇叭靠的 x 起點牆）那幾區。"""
    stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
    zones = stored["scene"].get("surface_zones_by_wall", {})
    return cast(list[Doc], zones.get("x0", []))


def _openings(tmp_path: Path, entry_id: str) -> list[Doc]:
    wanted = _material(entry_id)
    return [zone for zone in _front(tmp_path) if zone["material"] == wanted]


def _row(page: Page) -> Locator:
    """右欄「門窗」那一頁最上面那一行：這間現在有幾個門、幾個窗（老闆 12-05 右欄改分頁，門窗不再是材質清單最後一列）。"""
    return page.locator("#initial-openings-count")


def _open_openings(page: Page) -> None:
    """換到右欄「門窗」那一頁，左邊換成牆面圖（老闆 12-05 起按「門窗」左邊先看平面；這幾題考牆面圖上擺門窗）。"""
    show_setup_tab(page, "openings")
    page.locator("#view-opening-wall").click()
    expect(page.locator("#opening-wall")).to_be_visible()


def _pick(page: Page, index: int) -> None:
    """在牆面圖上點第幾個門窗（打開「門窗」那一列就換到牆面圖）：右欄只露選中那一個的格子。"""
    page.locator("#opening-wall g[data-opening]").nth(index).click()
    page.wait_for_function("index => { const picked = initialOpenings.picked(); return picked !== null && "
                           "picked.id === initialOpenings.items(picked.wall)[index].id; }", arg=index)


def test_doors_and_windows_are_edited_in_place_on_01(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        expect(_row(page)).to_contain_text("沒有")
        _open_openings(page)
        assert page.evaluate("document.body.dataset.step") == "01"
        assert "step=03" not in page.url
        editor = page.locator(".initial-openings")
        expect(editor).to_be_visible()
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        _save(page)
        door, = _openings(tmp_path, DOOR)
        assert door["area"] == "rectangle"
        u, v = cast(list[float], door["u_m"]), cast(list[float], door["v_m"])
        assert round(u[1] - u[0], 6) == 0.9 and v == [0.0, 2.1]
        line = editor.locator(".initial-opening")
        width = line.get_by_label("寬")
        width.fill("1.0")
        width.press("Tab")
        expect(line.get_by_label("寬")).to_have_value("1")
        _save(page)
        door, = _openings(tmp_path, DOOR)
        u = cast(list[float], door["u_m"])
        assert round(u[1] - u[0], 6) == 1.0
        line.get_by_label("種類").select_option(WINDOW)
        expect(_row(page)).to_contain_text("窗 1")
        _save(page)
        assert _openings(tmp_path, DOOR) == [] and len(_openings(tmp_path, WINDOW)) == 1
        editor.locator(".initial-opening").get_by_role("button", name="刪掉").click()
        expect(_row(page)).to_contain_text("沒有")
        _save(page)
        assert _openings(tmp_path, WINDOW) == []
        assert page.evaluate("document.body.dataset.step") == "01"
        _assert_quiet(watched)


def test_an_opening_that_does_not_fit_says_why_and_keeps_the_wall(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        height = editor.locator(".initial-opening").get_by_label("高")
        height.fill("9")
        height.press("Tab")
        expect(page.locator("#initial-openings-note")).to_contain_text("要在牆內")
        expect(editor.locator(".initial-opening").get_by_label("高")).to_have_value("2.1")
        _assert_quiet(watched)


def test_a_redraw_while_typing_an_opening_size_keeps_what_was_typed(tmp_path: Path, browser: Browser) -> None:
    """打到一半，背景重畫（每次預覽回來、加門窗那一下收尾都會重畫這一塊）不准把格子換回舊數字：雲端擠時，加完門打的 9
    被收尾那一下換回 2.1，按 Tab 就什麼都沒發生。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        # 選好的牆和種類也不被重畫打回預設（不然「加一個」加到別面牆），焦點留在選單上。
        editor.get_by_label("加在哪面牆").select_option(label="後牆")
        editor.get_by_label("加哪一種").select_option(WINDOW)
        editor.get_by_label("加哪一種").focus()
        page.evaluate("window.renderInitialMaterials()")
        expect(editor.get_by_label("加在哪面牆")).to_have_value("xL")  # 後牆
        expect(editor.get_by_label("加哪一種")).to_have_value(WINDOW)
        expect(editor.get_by_label("加哪一種")).to_be_focused()
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        page.wait_for_function("!inputBusy")
        height = editor.locator(".initial-opening").get_by_label("高")
        height.fill("9")
        page.evaluate("window.renderInitialMaterials()")
        expect(height).to_have_value("9")
        expect(height).to_be_focused()
        height.press("Tab")
        expect(page.locator("#initial-openings-note")).to_contain_text("要在牆內")
        expect(editor.locator(".initial-opening").get_by_label("高")).to_have_value("2.1")
        # 重畫完焦點留在 Tab 到的那一格，不掉回頁面本身。
        expect(editor.locator(".initial-opening").get_by_label("離左")).to_be_focused()
        _assert_quiet(watched)


def test_a_size_sent_after_the_door_changed_elsewhere_keeps_the_other_three(tmp_path: Path, browser: Browser) -> None:
    """打「寬」打到一半，門在別處被改矮（立面圖縮放、改房高都會這樣改方案，這時門窗那一塊延後不重畫）：按 Tab 只送「寬」，
    另外三格照方案現在那一份，不准把畫面上舊的 2.1 一起寫回去。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        page.wait_for_function("!inputBusy")
        width = editor.locator(".initial-opening").get_by_label("寬")
        width.fill("1.2")
        # 別處把門改矮（照 elevation.js 縮放那一下直接改方案裡那一區），收尾重畫這一塊：正在打字，延後。
        page.evaluate(SHORTEN_DOOR)
        # 「寬」那一格是等 Tab 的焦點落定才送（initial_materials.js 的 field，下一輪計時器），送之前頁面不鎖：雲端擠時那一輪晚到，
        # 光等 !inputBusy 會在還沒送之前就放行、先存了舊的 0.9。等切牆那一下真的回來，再等鎖放開。
        with page.expect_response("**/api/zone-cut"):
            width.press("Tab")
        page.locator("#setup-tab-openings").focus()
        page.wait_for_function("!inputBusy")
        _save(page)
        door, = _openings(tmp_path, DOOR)
        u, v = cast(list[float], door["u_m"]), cast(list[float], door["v_m"])
        assert (round(u[1] - u[0], 6), v) == (1.2, [0.0, 1.5])
        # 補畫有補：四格等於方案現在那一份。
        line = editor.locator(".initial-opening")
        expect(line.get_by_label("寬")).to_have_value("1.2")
        expect(line.get_by_label("高")).to_have_value("1.5")
        _assert_quiet(watched)


def test_after_a_size_is_taken_the_cursor_is_in_the_next_field(tmp_path: Path, browser: Browser) -> None:
    """寬打 1 按 Tab：切牆那一段整頁鎖著，Tab 到的「高」會失焦；切完焦點要回到「高」，接著打的數字才進得去。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        page.wait_for_function("!inputBusy")
        width = editor.locator(".initial-opening").get_by_label("寬")
        width.fill("1")
        # 等切牆那一下真的回來（送之前頁面不鎖，畫面上的 1 是打的），下面的焦點才是切完放回去的那一個。
        with page.expect_response("**/api/zone-cut"):
            width.press("Tab")
        expect(editor.locator(".initial-opening").get_by_label("寬")).to_have_value("1")
        page.wait_for_function("!inputBusy")
        expect(editor.locator(".initial-opening").get_by_label("高")).to_be_focused()
        _assert_quiet(watched)


def test_a_redraw_put_off_while_typing_is_drawn_when_leaving(tmp_path: Path, browser: Browser) -> None:
    """打到一半被延後的那一次重畫，離開這一塊時要補畫：打了又改回原數字（沒有 change）就走開，別處改過的門高要畫出來。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        page.wait_for_function("!inputBusy")
        width = editor.locator(".initial-opening").get_by_label("寬")
        width.fill("1.2")
        page.evaluate(SHORTEN_DOOR)
        expect(editor.locator(".initial-opening").get_by_label("高")).to_have_value("2.1")
        width.fill("0.9")
        page.locator("#setup-tab-openings").focus()
        expect(editor.locator(".initial-opening").get_by_label("高")).to_have_value("1.5")
        _assert_quiet(watched)


SCATTER = {"value": 0.6, "source": "考卷自己編的"}
PLAIN = {"kind": "constant_impedance", "impedance_pa_s_m": 1646.4}


def _scattered_room() -> Doc:
    """六面都是整面一區；前牆那一區帶一筆散射係數（切牆的回覆只帶材料，考 01 改門窗之後還在不在）。"""
    document = _room(ROOM)
    scene = cast(Doc, document["scene"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    scene["surface_zones_by_wall"] = {wall: [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}]
                                      for wall, value in impedance.items()}
    cast(dict[str, list[Doc]], scene["surface_zones_by_wall"])["x0"][0]["scattering"] = SCATTER
    return document


def test_two_doors_a_move_and_a_delete_leave_exactly_those_doors_and_the_wall_around_them(tmp_path: Path, browser: Browser) -> None:
    """Astra 審 12-01 第 1、3、4、5 條：同一面按兩次「加一個」第二扇蓋掉第一扇；搬一扇門，空出來那一塊（補滿格子的中心落在
    舊門上）也拿到門的材料、多一扇從地到頂的門；搬或刪之後其他區的散射係數不見。刪掉也只切一次牆（不再先換材料、再切）。"""
    _write(tmp_path, _scattered_room())
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 2")
        _save(page)
        doors = _openings(tmp_path, DOOR)
        assert len(doors) == 2 and doors[0]["u_m"] != doors[1]["u_m"], doors
        _pick(page, 1)
        second = editor.locator(".initial-opening").get_by_label("離左")
        second.fill("4")
        # 等這一下真的送出去（同上：送之前頁面不鎖，畫面上的 4 是打的不是切完畫的），不然存的是舊位置，晚到的那一刀還會算進下面的 cuts。
        with page.expect_response("**/api/zone-cut"):
            second.press("Tab")
        page.wait_for_function("!inputBusy")
        expect(editor.locator(".initial-opening").get_by_label("離左")).to_have_value("4")
        _save(page)
        assert len(_openings(tmp_path, DOOR)) == 2, _front(tmp_path)
        rest = [zone for zone in _front(tmp_path) if zone["material"] != _material(DOOR)]
        assert rest and all(zone["material"] == PLAIN and zone.get("scattering") == SCATTER for zone in rest), rest
        cuts: list[str] = []
        page.on("request", lambda request: cuts.append(request.url) if request.url.endswith("/api/zone-cut") else None)
        _pick(page, 0)
        editor.locator(".initial-opening").get_by_role("button", name="刪掉").click()
        expect(_row(page)).to_contain_text("門 1")
        _save(page)
        assert len(cuts) == 1, cuts
        assert len(_openings(tmp_path, DOOR)) == 1
        rest = [zone for zone in _front(tmp_path) if zone["material"] != _material(DOOR)]
        assert rest and all(zone["material"] == PLAIN and zone.get("scattering") == SCATTER for zone in rest), rest
        _assert_quiet(watched)


COMPUTED = "computed-door"
READY = "document.body.dataset.inputReady === 'true' && !inputBusy && !document.querySelector('main').inert"


def _computed_with_a_door(result: SchemeResult) -> SchemeResult:
    """控制組房間（改名）：前牆左邊已經有一扇門（其餘三塊自動補滿）。結果照控制組那一份，考的是畫面與存檔。"""
    document = cast(Doc, json.loads(result.scheme.model_dump_json()))
    document["scheme_id"] = COMPUTED
    scene = cast(Doc, document["scene"])
    room = cast(dict[str, float], scene["room_m"])
    impedance = cast(dict[str, float], scene.pop("impedance_pa_s_per_m_by_wall"))
    plain = {wall: {"kind": "constant_impedance", "impedance_pa_s_m": value} for wall, value in impedance.items()}
    zones: dict[str, list[Doc]] = {wall: [{"area": "whole_wall", "material": material}] for wall, material in plain.items()}
    width, height = room["Ly"], room["Lz"]
    zones["x0"] = [{"area": "rectangle", "id": "z1", "u_m": [0.3, 1.2], "v_m": [0.0, 2.1], "material": _material(DOOR)},
                   {"area": "rectangle", "id": "auto1", "u_m": [0.0, 0.3], "v_m": [0.0, height], "material": plain["x0"]},
                   {"area": "rectangle", "id": "auto2", "u_m": [1.2, width], "v_m": [0.0, height], "material": plain["x0"]},
                   {"area": "rectangle", "id": "auto3", "u_m": [0.3, 1.2], "v_m": [2.1, height], "material": plain["x0"]}]
    scene["surface_zones_by_wall"] = zones
    return result.model_copy(update={"scheme": Scheme.model_validate(document)})


def test_changing_a_door_while_a_computed_room_autosaves_as_a_copy_stays_on_the_copy(
        tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    """Astra 審 12-01 第 2 條：算過的房間改了一格、自動存成「-2」的請求還在路上，這時把門換成窗。修前換的那一份在等存檔之前
    就拿了（名字還是原名），存好後表單被切回原名，之後的存檔被拒、門窗的改動存不進去。"""
    computed = _computed_with_a_door(result)
    original = _saved(tmp_path, computed).read_text(encoding="utf-8")
    _bundle(tmp_path, computed, "1" * 32)
    copy = f"{COMPUTED}-2"
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.goto(base + f"/?scheme={COMPUTED}")
        page.wait_for_function(READY)
        expect(page.locator("#save-state")).to_have_text("算過了，改了會存成新的一份")
        _open_openings(page)
        expect(_row(page)).to_contain_text("門 1")
        held: list[Route] = []
        page.route(f"**/api/schemes/{copy}", lambda route: held.append(route)
                   if route.request.method == "PUT" and not held else route.continue_())
        reveal(page, "#speaker-left-x").fill("1.62")
        reveal(page, "#speaker-left-x").press("Tab")
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(25)
        assert held, "改了喇叭位置沒有自動存成新的一份"
        _pick(page, 0)
        page.locator(".initial-opening").get_by_label("種類").select_option(WINDOW)
        held[0].continue_()
        expect(_row(page)).to_contain_text("窗 1")
        page.wait_for_function(READY)
        expect(page.locator("#save-id")).to_have_value(copy)
        page.wait_for_function("name => !formHasEdits() && openedId === name", arg=copy)
        stored = json.loads((tmp_path / "schemes" / f"{copy}.json").read_text(encoding="utf-8"))
        front = stored["scene"]["surface_zones_by_wall"]["x0"]
        assert [zone["id"] for zone in front if zone["material"] == _material(WINDOW)] == ["z1"], front
        assert (tmp_path / "schemes" / f"{COMPUTED}.json").read_text(encoding="utf-8") == original
        _assert_quiet(watched)


def test_typing_only_the_left_gap_moves_the_door_without_resizing_it(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第二步「材料庫與設計器」高 5（Astra）：只把門的「離左」改成 0.1，左邊貼到牆邊、右邊留在原處，寬從 0.9 變 1.0；
    牆面圖上整塊拖到同一處會保寬。離左、離地是搬，寬、高才是改大小。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(DOOR)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("門 1")
        line = editor.locator(".initial-opening")
        left = line.get_by_label("離左")
        expect(left).to_have_value("0.3")
        left.fill("0.1")
        left.press("Tab")
        expect(left).to_have_value("0")  # 離牆邊 0.1 不到最小邊：整塊貼過去
        expect(line.get_by_label("寬")).to_have_value("0.9")
        _save(page)
        door, = _openings(tmp_path, DOOR)
        u = cast(list[float], door["u_m"])
        assert round(u[1] - u[0], 6) == 0.9, u
        _assert_quiet(watched)


_STUDIO_WINDOW: Doc = {"kind": "construction", "id": "studio_window", "label": "Studio glazing", "provenance": "literature",
                       "source": "考卷自編", "placement": "door_window", "backing": "air", "product": False,
                       "layers": [{"kind": "board", "surface_mass_kg_m2": 25.0, "resistance_pa_s_m": 0.0, "thickness_m": 0.01}]}


def test_a_custom_window_set_on_03_is_an_opening_on_01(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第二步「材料庫與設計器」高 6（Astra）：設計器做的、用途標明是門窗的自製窗，在 03 套到一區；回 01，修前只認
    內建門窗，這一區不算開口（門窗那一列寫「沒有」，加門也不避開它）；修後照明示的用途算窗。"""
    from aosr.materials.library import ConstructionEntry
    glazing = fixed_surface(ConstructionEntry.model_validate(_STUDIO_WINDOW))
    assert glazing is not None
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        assert page.request.put(f"{base}/api/materials/studio_window", data=_STUDIO_WINDOW).ok
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(WINDOW)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("窗 1")
        _save(page)
        path = tmp_path / "schemes" / f"{ROOM}.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        window, = [zone for zone in stored["scene"]["surface_zones_by_wall"]["x0"] if zone["material"] == _material(WINDOW)]
        window["material"] = glazing.model_dump(mode="json")  # 等於在 03 把這一區指定成自製窗
        path.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
        design = {"schema_version": "aosr.zone_design.v1", "scheme_id": ROOM,
                  "zones": {"x0": {window["id"]: {"mode": "fixed", "picked_entry": "studio_window"}}}}
        (tmp_path / "designs").mkdir(exist_ok=True)
        (tmp_path / "designs" / f"{ROOM}.json").write_text(json.dumps(design), encoding="utf-8")
        page.reload()
        _opened(page, ROOM)
        expect(_row(page)).to_contain_text("窗 1")
        # 切牆之後判決還在路上的那一下（每切一次都有）：照設計設定記的那一筆照樣認（Fable 審第二批 H1）。
        assert page.evaluate("staleZoneLimits(), initialOpenings.items('x0').length") == 1
        page.evaluate("refreshZoneLimits()")
        page.wait_for_function("zoneLimitsFresh()")
        # 在 01 把它的種類換成內建窗：03 選的那一筆講的是自製窗，跟著拿掉（逐塊審主線第二步 agy 第二輪 B04 的 Fable 審 M1：
        # 修前留著，伺服器拿內建窗去比自製窗，說對不上、有深度上限的就標紅）。
        _open_openings(page)
        _pick(page, 0)
        page.locator(".initial-opening").get_by_label("種類").select_option(WINDOW)
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        _save(page, design=True)
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert [zone["material"] for zone in stored["scene"]["surface_zones_by_wall"]["x0"] if zone["id"] == window["id"]] == [_material(WINDOW)]
        setting = json.loads((tmp_path / "designs" / f"{ROOM}.json").read_text(encoding="utf-8"))["zones"].get("x0", {}).get(window["id"], {})
        assert "picked_entry" not in setting, setting
        _assert_quiet(watched)


def test_add_offers_my_own_windows_and_no_longer_the_3mm_glass(tmp_path: Path, browser: Browser) -> None:
    """老闆 12-04：自己做的「玻璃窗 10 mm」在 01「加哪一種」選不到，只剩內建三筆（含 3 mm 玻璃）；現在沒人用 3 mm 玻璃。
    合成材料庫（考卷自編）兩扇窗與一扇門都列得到、3 mm 單層玻璃不列、設計器存的構造窗也列（#2010）；選自己那一扇加上去，存進去的就是那一筆。"""
    _write(tmp_path, _room(ROOM))
    entries = TypeAdapter(tuple[LibraryEntry, ...]).validate_python([*SAMPLE_USER_ENTRIES, _STUDIO_WINDOW])
    user_library_path(tmp_path).write_text(dump_user_library(entries), encoding="utf-8")
    mine = next(entry for entry in entries if entry.id == "side_window_glass_12mm_single")
    assert isinstance(mine, FixedEntry)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        _open_openings(page)
        editor = page.locator(".initial-openings")
        kinds = editor.get_by_label("加哪一種").locator("option")
        offered = kinds.evaluate_all("options => options.map(option => option.value)")
        assert {"side_window_glass_12mm_single", "side_window_glass_table_upper", "hall_door_hollow_core", DOOR} <= set(offered)
        assert "glass_single_3mm" not in offered
        # 設計器存的構造門窗也列（#1985 後端 new_openings、#2010）：放上去那一步同步記 picked_entry，切牆後不變「看不出」
        # （test_gui_opening_dropdown_picked_entry_browser 守）；當年 #1631 沒記 picked_entry 才暫時不列。
        assert "studio_window" in offered
        editor.get_by_label("加在哪面牆").select_option(label="前牆")
        editor.get_by_label("加哪一種").select_option(mine.id)
        editor.locator("#initial-opening-add").click()
        expect(_row(page)).to_contain_text("窗 1")
        _save(page)
        assert [zone["material"] for zone in _front(tmp_path) if zone["material"] == mine.material.model_dump(mode="json")]
        _assert_quiet(watched)
