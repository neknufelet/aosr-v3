"""03「現在貼的」清單跟圖雙向聯動、每一面的數字（#2103，整體版面重整第 3 棒）。

考看得到的行為：滑過字母或面名寫那一面幾區、離開回全房；清單「照貼法｜照牆面」兩種排法，右欄一個像素都不跳；滑過清單一列，
圖上亮的剛好是那幾區、其他變淡，3D 看不到的牆會自己轉過來；滑過圖，清單那一列亮；點一列就是選那幾區、換成「改一區」；
改到一半去點別區，草稿還在；沒有答案時不報數字。房間是考卷自己編的 8 面 34 區（``_zone_tally_room``）。
整支共用一台伺服器、一個分頁、一次開頁：這間房開一次伺服器要重算判決與平面圖好幾趟，沒有一題存檔，所以前一題綠了就接著用，
用之前核對整頁跟剛開好時逐字相同（``_room``）；差一個字、前一題紅了、或那一題考的就是開頁途中，就重新開。
每次一般開頁，按任何鈕之前先核一次預設的樣子（``_untouched``）：之後的還原動作會按排序鈕，只有剛開頁才有的錯會被它蓋掉。
右欄五塊的位置也在按鈕之前先量一次（``_load``），跟按「展開圖」整頁重畫之後的比。"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_page_steps import wait_settled
from tests.engine._zone_tally_room import eight_faces
from tests.engine.test_gui_browser import Watched, _open, _serve, browser as browser
from tests.engine.test_gui_zone_frame_browser import _BOOTED, _forget_refusals, _refuse

EIGHT = "list-eight"
ROOM = "8 面，14 / 34 區最佳化材料"
WORDS = {"search": "最佳化材料", "fixed": "指定", "still": "初始材質", "opening": "門窗"}
# 圖上每一區現在幾分亮（攤平的圖、單面、3D 三張同一種問法）；亮的回來，淡掉的不回。
_LIT = """() => [...document.querySelectorAll('#zone-page :is(#zone-map .zv-zone, #zone-face-map .zv-zone, #zone-3d .zv3-zone)')]
    .filter(zone => Number(getComputedStyle(zone).opacity) > 0.9).map(zone => `${zone.dataset.wall}/${zone.dataset.zone}`).sort()"""
_DRAWN = """() => [...document.querySelectorAll('#zone-page :is(#zone-map .zv-zone, #zone-face-map .zv-zone, #zone-3d .zv3-zone)')]
    .map(zone => `${zone.dataset.wall}/${zone.dataset.zone}`).sort()"""
_ROWS = """() => [...document.querySelectorAll('#zone-slot .zv-zone-row')].map(row => [row.dataset.zones, ...[...row.querySelectorAll('b, .zv-how, .zv-size')]
    .map(node => node.textContent.trim())])"""
_BOXES = """() => ['#zone-mini-plan', '#zone-side', '#zone-slot', '#zone-list', '#zone-result'].map(selector => {
    const box = document.querySelector(selector).getBoundingClientRect(); return [box.x, box.y, box.width, box.height]; })"""
_OVERFLOW = "() => [document.documentElement.scrollWidth - innerWidth, document.documentElement.scrollHeight - innerHeight]"
# 剛開好的樣子：設計設定、右欄五塊的位置與整頁的內容（按下的鈕、點亮的區、清單、面板、提示句都在裡面），下一題要逐字相同才接著用。
_LOOK = f"() => [JSON.stringify(zoneDesign), JSON.stringify(({_BOXES})()), ...document.getElementById('zone-page').outerHTML.split('<')]"
_TURN_BACK = "() => window.zone3d.turn(-2.35, 0.55)"  # 3D 剛開頁的角度（zone_3d.js 的 state）


@dataclass
class _Shared:
    base: str
    watched: Watched
    kept: list[str] | None = None  # 剛開好的樣子（_LOOK）；None＝下一題要重新開頁


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory, browser: Browser) -> Iterator[_Shared]:
    folder = tmp_path_factory.mktemp("list")
    eight_faces().named(EIGHT).write(folder)
    with _serve(folder) as base, _open(browser, "about:blank") as watched:
        yield _Shared(base, watched)


def _untouched(page: Page) -> None:
    """剛開頁、一個鈕都還沒按：清單照貼法、34 區一區不少，計數那一行寫全房，看法是瀏覽器記著的展開圖（``_open`` 先記好的）。"""
    tally = _tally()
    everything = [f"{wall}/{key}" for wall, zones in tally.items() for key in zones]
    groups = cast(list[str], page.evaluate("() => [...document.querySelectorAll('#zone-slot .zv-method-row')].map(row => row.dataset.zones)"))
    assert sorted(" ".join(groups).split()) == sorted(everything) and len(groups) < 12
    kinds = {f"{wall}/{key}": zone["kind"] for wall, zones in tally.items() for key, zone in zones.items()}
    assert all(len({kinds[zone] for zone in group.split()}) == 1 for group in groups)
    assert page.locator("#zone-list-title").inner_text() == "現在貼的" and _status(page) == f"選一面　{ROOM}"
    pressed = page.evaluate("() => [...document.querySelectorAll('#zone-head [aria-pressed=true], #zone-list [aria-pressed=true]')].map(node => node.id)")
    assert pressed == ["zone-tab-flat", "zone-list-by-method"]
    assert page.locator("#zone-head-title").inner_text() == "全部" and page.locator("#zone-panel").count() == 0


def _first_3d(page: Page) -> None:
    """第一次切到 3D 就是還原時轉回去的那個角度；要在 ``_TURN_BACK`` 之前核，不然預設角度錯了會被它蓋掉。"""
    picture = "() => document.getElementById('zone-3d').innerHTML.split('<')"
    page.locator("#zone-3d-perspective").click()
    page.mouse.move(2, 2)
    opened = page.evaluate(picture)
    page.evaluate(_TURN_BACK)
    assert page.evaluate(picture) == opened


def _load(shared: _Shared, *, settled: bool) -> None:
    """真的開一次頁，並核對剛開好的樣子（清單預設照貼法、什麼都沒選）。"""
    page = shared.watched.page
    page.evaluate("() => window.zone3d?.chooseFlat(true)")  # 前一題紅在 3D 時瀏覽器記著 3D；記回展開圖，下一題不跟著誤紅
    page.goto(f"{shared.base}/?step=03&scheme={EIGHT}")
    # goto 只等到 load；開頁那一串伺服器真的算的請求還在後面，擠的機器會超過 5 秒（#2105）。先等頁面自己說開頁判定完了，
    # expect 只量開好之後看不看得到。
    page.wait_for_function(_BOOTED)
    expect(page.locator("#zone-page")).to_be_visible()
    # 先便宜地核一次新清單在不在，舊程式在這裡就紅，不等到逾時。
    page.wait_for_function("() => document.getElementById('zone-side') && document.getElementById('zone-mini-plan')")
    assert page.locator("#zone-list").count() == 1
    if settled:
        wait_settled(page)
    page.mouse.move(2, 2)
    if settled:
        _untouched(page)
        # 下面那一下按的是已經選著的「展開圖」，產品照樣整頁重畫，只有剛開頁才有的偏移會被它蓋掉（#2122）：按之前先量。
        opened = page.evaluate(_BOXES)
    page.locator("#zone-tab-flat").click()
    if settled:
        assert page.evaluate(_BOXES) == opened, "剛開頁、還沒按任何鈕時，右欄五塊的位置就跟重畫之後不一樣"
    assert page.locator("#zone-list-by-method").get_attribute("aria-pressed") == "true" and page.locator("#zone-panel").count() == 0
    shared.watched.console_errors.clear()
    shared.watched.page_errors.clear()


def _look(page: Page, *, reset: bool = True) -> list[str]:
    """等頁面靜下來，讀頁面的樣子；``reset`` 先按畫面上的鈕回到剛開頁的看法（展開圖、照貼法、3D 剛開頁的角度）。"""
    if reset:
        page.locator("#zone-tab-flat").click()
        page.locator("#zone-list-by-method").click()
        page.evaluate(_TURN_BACK)
    page.mouse.move(2, 2)
    wait_settled(page)
    page.wait_for_function("() => document.getElementById('zone-surrogate')")  # 右下「要先建計算資料」那一行最後才從伺服器回來
    return cast(list[str], page.evaluate(_LOOK))


@contextmanager
def _room(shared: _Shared, view: str = "#zone-tab-flat", *, settled: bool = True) -> Iterator[Page]:
    """這間房開好、停在 ``view``。前一題綠的、頁面又回得到跟剛開好時逐字相同，就接著用同一頁；差一個字就重新開頁。"""
    watched, kept = shared.watched, shared.kept
    page = watched.page
    page.set_viewport_size({"width": 1280, "height": 720})
    shared.kept = None  # 這一題綠了才留給下一題
    if not settled:
        _load(shared, settled=False)
        kept = None
    elif kept is None or _look(page) != kept:
        _load(shared, settled=True)
        kept = _look(page, reset=False)  # 只按過「展開圖」，還沒按過排序鈕
        _first_3d(page)
        assert _look(page) == kept  # 還原動作按完要跟沒按過排序鈕時一模一樣，不替產品補東西
    page.locator(view).click()
    yield page
    assert watched.page_errors == [] and watched.console_errors == []
    shared.kept = kept


def _status(page: Page) -> str:
    return f"{page.locator('#zone-mini-now').inner_text()}　{page.locator('#zone-mini-note').inner_text()}"


def _away(page: Page) -> None:
    page.locator("#zone-keys-total").hover()


def _tally() -> dict[str, dict[str, dict[str, str]]]:
    return eight_faces().tally


def test_hovering_a_face_says_its_own_count_and_leaving_goes_back_to_the_room(shared: _Shared) -> None:
    with _room(shared) as page:
        assert _status(page) == f"選一面　{ROOM}"
        tally = _tally()
        named = cast(list[list[str]], page.evaluate("() => zoneFaceKeys().map(wall => [wall, zoneFaceName(wall)])"))
        page.locator("#zone-list-by-wall").click()
        for wall, words in named:
            zones = tally[wall].values()
            wanted = f"{words}　{sum(zone['kind'] == 'search' for zone in zones)} / {len(zones)} 區最佳化材料"
            page.locator(f"#zone-tab-{wall}").hover()
            assert _status(page) == wanted
            _away(page)
            assert _status(page) == f"選一面　{ROOM}"
            page.locator(f"#zone-face-row-{wall}").hover()
            assert _status(page) == wanted
            _away(page)
            assert _status(page) == f"選一面　{ROOM}"
        page.locator("#zone-tab-xL").hover()
        assert _status(page) == "D 後牆　3 / 13 區最佳化材料"
        # 鍵盤走到字母也一樣；正在看單面時，離開就回到那一面。
        page.locator("#zone-tab-xL").click()
        _away(page)
        page.locator("#zone-tab-x0").focus()
        assert _status(page) == "A 前牆　5 / 7 區最佳化材料"
        page.locator("#zone-tab-x0").blur()
        assert _status(page) == "D 後牆　3 / 13 區最佳化材料"


def test_both_orders_list_every_zone_and_the_column_never_jumps(shared: _Shared) -> None:
    with _room(shared) as page:
        boxes = page.evaluate(_BOXES)
        assert page.locator("#zone-list-title").inner_text() == "現在貼的"
        assert page.locator("#zone-list-by-method").get_attribute("aria-pressed") == "true"
        tally = _tally()
        everything = [f"{wall}/{key}" for wall, zones in tally.items() for key in zones]
        groups = cast(list[str], page.evaluate("() => [...document.querySelectorAll('#zone-slot .zv-method-row')].map(row => row.dataset.zones)"))
        assert sorted(" ".join(groups).split()) == sorted(everything) and len(groups) < 12
        kinds = {wall_key: tally[wall_key.split("/")[0]][wall_key.split("/")[1]]["kind"] for wall_key in everything}
        assert all(len({kinds[zone] for zone in group.split()}) == 1 for group in groups)  # 一列只有一種貼法
        page.locator("#zone-list-by-wall").click()
        assert page.evaluate(_BOXES) == boxes and page.evaluate(_OVERFLOW) == [0, 0]
        rows = cast(list[list[str]], page.evaluate(_ROWS))
        assert len(rows) == 34 and [row[0] for row in rows] == everything
        named = {row[1]: row for row in rows}
        assert [row[1] for row in rows] == [zone["label"] for zones in tally.values() for zone in zones.values()]
        assert {"B-1", "F-1"} <= set(named)
        # 寬×高照方案（公尺）；面名那一列寫那一面幾區、整面多大。
        assert named["A-1"][3] == "1.05 × 2.30" and named["C-1"][2:] == ["窗", "1.60 × 1.60"] and named["B-1"][3] == "1.27 × 2.80"
        assert all(row[2] and row[3].count("×") == 1 for row in rows)
        head = page.locator("#zone-face-row-xL").inner_text()
        assert head.split() == ["D", "後牆", "3", "/", "13", "區", "4.00", "×", "2.80"]
        # 單面只列那一面；圖例篩著只列那一類，按「看全部」回來。
        page.locator("#zone-tab-front_right").click()
        assert page.locator("#zone-list-title").inner_text() == "這一面 1 區"
        assert [row[1] for row in cast(list[list[str]], page.evaluate(_ROWS))] == ["B-1"]
        assert page.evaluate(_BOXES) == boxes
        page.locator("#zone-tab-flat").click()
        page.locator("#zone-result-search").click()
        assert page.locator("#zone-list-title").inner_text() == "只看最佳化材料 14 區"
        assert len(cast(list[object], page.evaluate(_ROWS))) == 14
        page.locator("#zone-list-all").click()
        assert len(cast(list[object], page.evaluate(_ROWS))) == 34 and page.evaluate(_BOXES) == boxes
        page.locator("#zone-list-by-method").click()


def _hover_rows(page: Page, view: str) -> None:
    """一列一列滑過：這張圖上畫得出來的那幾區亮、其他全部變淡；離開就全部亮回來。"""
    rows = page.locator("#zone-slot .zv-method-row")
    assert rows.count() > 3
    for index in range(rows.count()):
        zones = set(cast(str, rows.nth(index).get_attribute("data-zones")).split())
        rows.nth(index).hover()
        drawn = set(cast(list[str], page.evaluate(_DRAWN)))
        assert zones & drawn, (view, zones)
        assert set(cast(list[str], page.evaluate(_LIT))) == zones & drawn, (view, zones)
        _away(page)
        assert page.evaluate(_LIT) == page.evaluate(_DRAWN), view


def test_hovering_a_group_lights_exactly_its_zones_on_all_three_pictures(shared: _Shared) -> None:
    with _room(shared) as page:
        _hover_rows(page, "flat")
        page.locator("#zone-3d-perspective").click()
        _hover_rows(page, "3d")
        page.locator("#zone-tab-xL").click()
        _hover_rows(page, "face")


_YAW = """([wall, near]) => { for (let step = 0; step < 24; step++) { window.zone3d.turn(step * Math.PI / 12, 0.55);
    if (Boolean(document.querySelector(`#zone-3d .zv3-zone[data-wall="${wall}"]`)) !== near) return true; } return false; }"""


def test_3d_turns_by_itself_until_the_hovered_wall_is_there(shared: _Shared) -> None:
    with _room(shared, "#zone-3d-perspective") as page:
        page.locator("#zone-list-by-wall").click()
        for wall in ("x0", "yL", "xL", "y0"):
            assert page.evaluate(_YAW, [wall, True]), wall  # 先轉到這一面被藏起來
            shape = page.locator(f'#zone-3d .zv3-zone[data-wall="{wall}"]')
            assert shape.count() == 0
            row = page.locator(f'#zone-slot .zv-zone-row[data-zones^="{wall}/"]').first
            zone = row.get_attribute("data-zones")
            row.hover()
            assert shape.count() > 0, wall
            assert page.evaluate(_LIT) == [zone]
            _away(page)
            assert shape.count() > 0  # 離開不轉回去
        # 已經看得到的牆不轉；天花平常不畫，滑過那一列才露出來，離開就收回。
        before = page.evaluate("() => document.querySelector('#zone-3d .zv3-face[data-wall=\"floor\"] polygon').getAttribute('points')")
        page.locator('#zone-slot .zv-zone-row[data-zones^="y0/"]').first.hover()
        assert page.evaluate("() => document.querySelector('#zone-3d .zv3-face[data-wall=\"floor\"] polygon').getAttribute('points')") == before
        ceiling = page.locator('#zone-3d .zv3-zone[data-wall="ceiling"]')
        assert ceiling.count() == 0
        page.locator('#zone-slot .zv-zone-row[data-zones="ceiling/whole_wall"]').hover()
        assert ceiling.count() == 1 and page.evaluate(_LIT) == ["ceiling/whole_wall"]
        _away(page)
        assert ceiling.count() == 0
        assert page.locator("#zone-3d-ceiling").get_attribute("aria-pressed") == "false"
        page.locator("#zone-list-by-method").click()


def test_hovering_the_picture_lights_its_row_and_clicking_a_row_opens_the_panel(shared: _Shared) -> None:
    hot = "() => [...document.querySelectorAll('#zone-slot .zv-hot')].map(row => row.dataset.zones)"
    with _room(shared) as page:
        page.locator('#zone-map [data-wall="xL"][data-zone="z2"] .zv-fill').hover()
        lit = cast(list[str], page.evaluate(hot))
        assert len(lit) == 1 and "xL/z2" in lit[0].split()
        page.locator("#zone-list-by-wall").click()
        for view, picture in (("#zone-tab-flat", "#zone-map"), ("#zone-tab-xL", "#zone-face-map"), ("#zone-3d-perspective", "#zone-3d")):
            page.locator(view).click()
            if view == "#zone-3d-perspective":
                assert page.evaluate(_YAW, ["xL", False])
            page.locator(f'{picture} [data-wall="xL"][data-zone="z2"]').first.dispatch_event("pointerenter")
            assert page.evaluate(hot) == ["xL/z2"], view
            row = page.locator('#zone-slot .zv-zone-row[data-zones="xL/z2"]')
            assert row.evaluate("""node => { const row = node.getBoundingClientRect(), list = document.getElementById('zone-slot').getBoundingClientRect();
                return row.top >= list.top - 1 && row.bottom <= list.bottom + 1; }"""), view  # 清單自己捲到看得到那一列
            page.locator(f'{picture} [data-wall="xL"][data-zone="z2"]').first.dispatch_event("pointerleave")
            assert page.evaluate(hot) == [], view
        # 點一列：整組選起來，右欄換成「改一區」，清單不疊在旁邊。
        page.locator("#zone-tab-flat").click()
        page.locator("#zone-list-by-method").click()
        group = page.locator("#zone-slot .zv-method-row[data-kind=still]").first
        zones = cast(str, group.get_attribute("data-zones"))
        assert len(zones.split()) > 5
        group.click()
        assert page.locator("#zone-panel").get_attribute("data-zones") == zones
        assert page.locator("#zone-list").count() == 0 and page.evaluate(_OVERFLOW) == [0, 0]
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-list-by-wall").click()
        page.locator('#zone-slot .zv-zone-row[data-zones="front_right/auto1"]').click()
        assert page.locator("#zone-panel").get_attribute("data-zones") == "front_right/auto1"
        page.locator("#zone-panel-cancel").click()
        page.locator("#zone-list-by-method").click()


def test_an_unapplied_change_survives_clicking_another_zone(shared: _Shared) -> None:
    with _room(shared) as page:
        page.locator('#zone-map [data-wall="x0"][data-zone="z1"] .zv-fill').click()
        # 還沒改：點別區照舊一起選，不擋。
        page.locator('#zone-map [data-wall="x0"][data-zone="z2"] .zv-fill').click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "x0/z1 x0/z2")
        expect(page.locator("#zone-panel-hold")).to_be_hidden()
        page.locator('#zone-map [data-wall="x0"][data-zone="z2"] .zv-fill').click()
        page.locator("#zone-panel-depth").fill("90")

        def kept(where: str) -> None:
            expect(page.locator("#zone-panel-hold")).to_be_visible()
            assert "先按套用或取消" in page.locator("#zone-panel-hold").inner_text(), where
            assert page.locator("#zone-panel").get_attribute("data-zones") == "x0/z1", where
            assert page.locator("#zone-panel-depth").input_value() == "90", where

        page.locator('#zone-map [data-wall="xL"][data-zone="z2"] .zv-fill').click()
        kept("圖上別區")
        page.locator("#zone-whole-xL").click()
        kept("選整面")
        page.locator("#zone-tab-xL").click()
        kept("別面的字母")
        assert page.locator("#zone-face-map").count() == 0
        page.locator("#zone-tab-x0").click()  # 自己那一面：只換看法，草稿還在
        expect(page.locator("#zone-face-map")).to_be_visible()
        assert page.locator("#zone-panel-depth").input_value() == "90"
        page.locator("#zone-face-next").click()
        kept("下一面")
        page.locator("#zone-tab-flat").click()
        kept("回展開圖")
        # 取消就放掉，之後照樣能選別區。
        page.locator("#zone-panel-cancel").click()
        page.locator('#zone-map [data-wall="xL"][data-zone="z2"] .zv-fill').click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "xL/z2")
        expect(page.locator("#zone-panel-hold")).to_be_hidden()
        page.locator("#zone-panel-cancel").click()


def test_one_zone_on_a_face_shows_where_it_sits_and_its_neighbours_are_buttons(shared: _Shared) -> None:
    """尺寸照方案手算：前牆寬 4.0，A-1 是 u 0.45～1.5、高 0～2.3；從房間裡看前牆，左邊是 v3 方案的哪一端由產品的方向決定，
    所以離左只能是 0.45 或 4.0−1.5＝2.50，跟圖上那一塊的位置對得上才算。"""
    with _room(shared, "#zone-tab-xL") as page:
        assert page.locator("#zone-dim-width").count() == 0
        for wall, key, size, floor in (("x0", "z1", ("1.05", "2.30"), None), ("xL", "z2", ("1.00", "2.00"), "0.30"), ("front_right", "auto1", ("1.27", "2.80"), None)):
            page.locator(f"#zone-tab-{wall}").click()
            page.locator(f'#zone-face-map [data-zone="{key}"] .zv-fill').click()
            assert (page.locator("#zone-dim-width").text_content(), page.locator("#zone-dim-height").text_content()) == (f"寬 {size[0]}", f"高 {size[1]}")
            found = cast(list[float], page.evaluate("""key => { const box = node => node.getBoundingClientRect(), map = document.querySelector('#zone-face-map');
                const wall = box(map.querySelector('.zv-outline')), zone = box(map.querySelector(`[data-zone="${key}"] .zv-fill`));
                return [(zone.left - wall.left) / wall.width, (wall.bottom - zone.bottom) / wall.height, wall.width]; }""", key))
            left = page.locator("#zone-dim-left")
            if found[0] * 4 > 0.02 and wall != "front_right":
                assert left.text_content() == f"離左 {found[0] * 4:.2f}"
            else:
                assert left.count() == 0
            assert page.locator("#zone-dim-floor").all_text_contents() == ([] if floor is None else [f"離地 {floor}"])
            page.locator("#zone-panel-cancel").click()
        page.locator("#zone-tab-x0").click()
        for end in ("#zone-face-left-end", "#zone-face-right-end"):
            node = page.locator(end)
            wall, words = cast(str, node.get_attribute("data-wall")), cast(str, node.text_content()).strip("◂▸ ")
            node.click()
            expect(page.locator("#zone-head-title")).to_have_text(words)
            assert page.locator(f"#zone-tab-{wall}").get_attribute("aria-pressed") == "true"
            page.locator("#zone-tab-x0").click()
        page.locator("#zone-face-right-end").focus()
        page.keyboard.press("Enter")
        expect(page.locator("#zone-head-title")).not_to_have_text("A 前牆")


def test_no_count_is_made_up_while_the_answer_is_missing(shared: _Shared, request: pytest.FixtureRequest) -> None:
    page = shared.watched.page
    held: list[Route] = []
    page.route("**/api/zone-limits", lambda route: held.append(route))
    request.addfinalizer(lambda: _refuse(page, held))

    def silent(word: str) -> None:
        page.locator("#zone-list-by-wall").click()
        for hover in ("#zone-tab-x0", "#zone-face-row-x0"):
            page.locator(hover).hover()
            assert page.locator("#zone-mini-note").inner_text() == word
        _away(page)
        assert page.locator("#zone-mini-note").inner_text() == word
        ways = {row[2] for row in cast(list[list[str]], page.evaluate(_ROWS))}
        assert word in ways and not ways & {"初始材質", "門", "窗"}  # 原牆、門窗要判決才認得
        page.locator("#zone-list-by-method").click()
        assert not any(char.isdigit() for char in page.locator("#zone-list-title").inner_text())

    with _room(shared, settled=False):
        silent("檢查中")
        refused = _refuse(page, held)
        expect(page.locator("#zone-mini-note")).to_have_text("無法確認")
        silent("無法確認")
        _forget_refusals(shared.watched, refused)
