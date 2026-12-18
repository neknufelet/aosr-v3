"""03 貼什麼的門窗鎖（#2010；後端 #1979、#1985，Florian 2026-12-16、12-17 拍板）：門窗那一區預設鎖著，指定材料與最佳化材料
都只列可拆的做法；掛窗簾再改回原樣找得回原本的玻璃；解鎖要在站內確認框按「解鎖＜那一區＞」，開著時底列「開始」按不到；
解鎖後封了窗，狀態那一句講明窗戶打不開；重新鎖回點名拿掉哪一筆、玻璃放回去、限制檢查沒有紅。房間與材料都是考卷自編。"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine._opening_cases import CURTAIN, DOOR, GYPSUM, PANEL, WINDOW, surface
from tests.engine._zone_material_steps import pick_fixed_row
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME, symmetry_document
from tests.engine.test_gui_browser import Watched, _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write
from tests.engine.test_gui_zone_overview_tasks_browser import _library, _settled

Doc = dict[str, object]
ZONE = "x0/a"
_MATERIAL = "() => scheme.scene.surface_zones_by_wall.x0.find(zone => zone.id === 'a').material"
_SETTING = "() => zoneDesign?.zones?.x0?.a ?? null"
_RED = """() => (zoneLimits?.zones?.x0?.a ?? []).filter(line => line.level === 'red').map(line => line.text)"""
_ROWS = """() => [...document.querySelectorAll('#zone-panel [id^="zone-panel-material-"]')]
    .map(row => [row.id.slice('zone-panel-material-'.length), row.textContent])"""


def _room(material: str) -> Doc:
    document = symmetry_document({"x0": FRONT_PAIR})
    scene = cast(dict[str, dict[str, list[Doc]]], document["scene"])
    next(zone for zone in scene["surface_zones_by_wall"]["x0"] if zone.get("id") == "a")["material"] = surface(material)
    return document


@contextmanager
def _page(tmp_path: Path, browser: Browser, material: str = WINDOW) -> Iterator[Watched]:
    _write(tmp_path, _room(material))
    _library(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, NAME)
        in_step(page, "#zone-page-open").click()
        _settled(page)
        yield watched
        assert watched.console_errors == [] and watched.page_errors == [], (watched.console_errors, watched.page_errors)


def _select(page: Page) -> None:
    page.evaluate(f"window.openZoneOverview({ZONE!r})")
    expect(page.locator("#zone-panel")).to_have_attribute("data-zones", ZONE)
    _settled(page)


def _mode(page: Page, mode: str) -> None:
    page.locator(f"#zone-panel-option-{mode}").click()
    expect(page.locator("#zone-panel")).to_have_attribute("data-mode", mode)
    _settled(page)


def _apply(page: Page) -> None:
    page.locator("#zone-panel-apply").click()
    _settled(page)


def _marks(page: Page) -> Doc:
    return cast(Doc, page.evaluate("() => zoneLimits.openings.x0.a"))


def test_a_locked_window_only_offers_removable_choices_and_the_curtain_comes_off_again(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _select(page)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "locked")
        expect(page.locator("#zone-panel-lock-words")).to_have_text("已鎖，限可拆做法")
        _mode(page, "fixed")
        rows = dict(cast(list[tuple[str, str]], page.evaluate(_ROWS)))
        removable = set(cast(list[str], _marks(page)["removable"]))
        assert CURTAIN in rows and "厚窗簾" in rows[CURTAIN], rows
        assert PANEL in rows and rows[PANEL].startswith("活動板："), rows
        assert set(rows) <= {CURTAIN, *removable}, set(rows) - {CURTAIN, *removable}
        assert GYPSUM not in rows and WINDOW not in rows
        page.locator(f"#zone-panel-material-{CURTAIN}").click()
        _apply(page)
        assert page.evaluate(_MATERIAL) == surface(CURTAIN)
        record = cast(Doc, cast(Doc, page.evaluate(_SETTING))["opening"])
        assert record["original"] == surface(WINDOW) and record["kind"] == "window", record
        assert page.evaluate(_RED) == []
        _select(page)
        expect(page.locator("#zone-panel-lock-words")).to_have_text("已鎖，限可拆做法")
        _mode(page, "keep_original")
        _apply(page)
        assert page.evaluate(_MATERIAL) == surface(WINDOW), "改回原樣沒有放回原本的玻璃"
        assert page.evaluate(_RED) == []


def test_unlocking_asks_inside_the_page_and_relocking_names_what_it_took_off(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _select(page)
        # 那一區的名字照面板標題（zonesBrief 寫的區名，例如 A-2）：確認鈕要寫成「解鎖＋那一區」。
        name = page.locator("#zone-panel .zv-ehead h2 .zv-num").first.inner_text()
        assert name, "面板標題沒有區名"
        page.locator("#zone-panel-unlock").click()
        dialog = page.locator("#zone-unlock-dialog")
        expect(dialog).to_be_visible()
        expect(page.locator("#zone-unlock-cancel")).to_be_focused()
        expect(page.locator("#zone-unlock-confirm")).to_have_text(f"解鎖{name}")
        # 確認框開著：整頁其他東西按不到（showModal），底列「開始」也是。
        assert page.evaluate("() => document.getElementById('zone-page-search').closest('[inert]') !== null "
                             "|| document.querySelector('dialog[open]') !== null")
        go = page.locator("#zone-page-search").bounding_box()
        assert go is not None
        page.mouse.click(go["x"] + go["width"] / 2, go["y"] + go["height"] / 2)
        expect(dialog).to_be_visible()
        assert page.evaluate("() => document.elementFromPoint(%f, %f)?.closest('dialog') !== null || "
                             "document.elementFromPoint(%f, %f)?.id !== 'zone-page-search'"
                             % (go["x"] + 2, go["y"] + 2, go["x"] + 2, go["y"] + 2))
        page.keyboard.press("Escape")
        expect(dialog).to_have_count(0)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "locked")
        page.locator("#zone-panel-unlock").click()
        page.locator("#zone-unlock-confirm").click()
        _settled(page)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "open")
        expect(page.locator("#zone-panel-lock-words")).to_have_text("已解鎖，尚未選固定構造")
        assert cast(Doc, cast(Doc, page.evaluate(_SETTING))["opening"])["unlocked"] is True
        _mode(page, "fixed")
        page.locator(f"#zone-panel-material-{PANEL}").click()
        _apply(page)
        assert cast(Doc, page.evaluate(_MATERIAL))["kind"] == "mounted_on_wall"
        assert page.evaluate(_RED) == []
        _select(page)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "sealed")
        expect(page.locator("#zone-panel-lock-words")).to_have_text("候選含封窗做法，採用後窗戶打不開")
        page.locator("#zone-panel-relock").click()
        _settled(page)
        label = cast(str, page.evaluate(f"() => libraryEntry({PANEL!r}).label"))
        expect(page.locator("#zone-page-note")).to_contain_text(f"已重新鎖回，拿掉了「{label}」")
        assert page.evaluate(_MATERIAL) == surface(WINDOW)
        setting = cast(Doc, page.evaluate(_SETTING))
        assert setting["mode"] == "keep_original" and "unlocked" not in cast(Doc, setting["opening"]), setting
        assert page.evaluate(_RED) == []


def test_a_locked_window_searches_only_what_the_server_allows(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _select(page)
        _mode(page, "search")
        boxes = page.locator("#zone-panel-form .zv-opening-choice input")
        values = cast(list[str], boxes.evaluate_all("nodes => nodes.map(node => node.value)"))
        assert values[0] == "none" and CURTAIN not in values and GYPSUM not in values, values
        assert set(values[1:]) == set(cast(list[str], _marks(page)["searchable"])), values
        expect(page.locator("#zone-opening-choice-none input")).to_be_disabled()
        page.locator(f"#zone-opening-choice-{PANEL} input").check()
        _apply(page)
        setting = cast(Doc, page.evaluate(_SETTING))
        assert setting["mode"] == "search" and setting["allowed"] == ["none", PANEL], setting
        assert cast(Doc, setting["opening"])["panels"] == [PANEL], setting
        assert page.evaluate(_RED) == []


def test_a_locked_door_calls_the_choices_by_door_names(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser, DOOR) as watched:
        page = watched.page
        _select(page)
        expect(page.locator("#zone-panel-unlock")).to_have_text("解鎖門")
        _mode(page, "fixed")
        rows = dict(cast(list[tuple[str, str]], page.evaluate(_ROWS)))
        assert "厚門簾" in rows[CURTAIN] and rows[PANEL].startswith("門面貼板："), rows
        page.locator(f"#zone-panel-material-{PANEL}").click()
        _apply(page)
        record = cast(Doc, cast(Doc, page.evaluate(_SETTING))["opening"])
        assert record["kind"] == "door" and cast(Doc, record["treatment"])["kind"] == "door_face_absorber", record
        assert page.evaluate(_RED) == []



def test_a_door_put_on_a_plain_zone_reopens_as_the_original_row_and_applying_it_keeps_the_door(tmp_path: Path, browser: Browser) -> None:
    """一般牆面那一區指定成門（伺服器從此把它當門、鎖著）：再打開時那一筆就是「原樣」，列在最前面、選著；
    套用它是原樣，不是門面貼板（修前那一筆不在鎖著的清單裡，打開時一筆都沒選到）。"""
    with _page(tmp_path, browser, GYPSUM) as watched:
        page = watched.page
        page.locator("#zone-symmetry-off").click()  # 只改這一區（左右對稱會連對面那一區一起選）
        _settled(page)
        _select(page)
        expect(page.locator("#zone-panel-lock")).to_have_count(0)
        _mode(page, "fixed")
        pick_fixed_row(page, DOOR)
        _apply(page)
        door = page.evaluate(_MATERIAL)
        assert _marks(page)["kind"] == "door"
        _select(page)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "locked")
        rows = cast(list[tuple[str, str]], page.evaluate(_ROWS))
        assert rows[0][0] == DOOR and rows[0][1].startswith("原樣："), rows
        expect(page.locator(f"#zone-panel-material-{DOOR}")).to_have_attribute("aria-checked", "true")
        _apply(page)
        record = cast(Doc, cast(Doc, page.evaluate(_SETTING))["opening"])
        assert cast(Doc, record["treatment"])["kind"] == "original", record
        assert page.evaluate(_MATERIAL) == door
        assert page.evaluate(_RED) == []



def test_a_zone_just_made_a_door_stays_locked_while_the_new_verdict_is_on_its_way(tmp_path: Path, browser: Browser) -> None:
    """剛指定成門的那一區，新的限制判決還在路上（舊判決裡它還不是門、沒有記號）：照材料先當門鎖著，不因為舊判決沒記號就放掉鎖
    （修前只看「判決回來過」就不再照材料認，扣著判決那一下面板是一般牆面、清單列得出封門構造）。"""
    with _page(tmp_path, browser, GYPSUM) as watched:
        page = watched.page
        page.locator("#zone-symmetry-off").click()  # 只改這一區（左右對稱會連對面那一區一起選）
        _settled(page)
        _select(page)
        _mode(page, "fixed")
        pick_fixed_row(page, DOOR)
        held: list[Route] = []
        page.route("**/api/zone-limits", lambda route: held.append(route))
        page.locator("#zone-panel-apply").click()
        expect(page.locator("#zone-panel")).to_have_count(0)
        page.wait_for_function("() => scheme.scene.surface_zones_by_wall.x0.find(zone => zone.id === 'a').material.kind !== undefined")
        assert held, "新的限制判決應該還扣著"
        assert page.evaluate("() => zoneLimits.openings?.x0?.a ?? null") is None
        page.evaluate(f"window.openZoneOverview({ZONE!r})")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", ZONE)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "locked")
        for route in held:  # 先放行、再解除攔截（#1307 守門考卷）
            route.continue_()
        page.unroute("**/api/zone-limits")
        _settled(page)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "locked")


# ---- 第 1 輪審查（PR #2016）F4：確認鈕的字要看得清楚；三種鎖的狀態各有自己的圖示 ----

def _luminance(color: str) -> float:
    """``rgb(r, g, b)`` 的相對亮度（WCAG 2.2 的算法）。"""
    channels = [float(part) / 255 for part in color[color.index("(") + 1:color.index(")")].split(",")[:3]]
    linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(first: str, second: str) -> float:
    """兩個 ``rgb(...)`` 顏色的對比度（WCAG 2.2，1 到 21）。"""
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


_ICON = "() => { const icon = document.querySelector('#zone-panel-lock svg'); return [icon.dataset.icon ?? null, icon.outerHTML]; }"


def test_the_unlock_button_reads_dark_on_yellow_and_each_lock_state_has_its_own_icon(tmp_path: Path, browser: Browser) -> None:
    """抓第 1 輪 F4：確認框的「解鎖＜那一區＞」是黃底淺字（對比 1.37:1，看不清）；解鎖後、封了窗以後面板頂上照樣畫一枚閉鎖，
    跟「已解鎖」「窗戶打不開」那一句對不上。確認鈕的字對底色要 7:1 以上；鎖著、已解鎖、封窗三種圖示各不相同。"""
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _select(page)
        icons = {"locked": cast(list[str], page.evaluate(_ICON))}
        page.locator("#zone-panel-unlock").click()
        confirm = page.locator("#zone-unlock-confirm")
        expect(confirm).to_be_visible()
        ink, back = cast(list[str], confirm.evaluate("node => [getComputedStyle(node).color, getComputedStyle(node).backgroundColor]"))
        assert contrast(ink, back) >= 7, f"確認鈕字色 {ink} 配底色 {back} 只有 {contrast(ink, back):.2f}:1"
        confirm.click()
        _settled(page)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "open")
        icons["open"] = cast(list[str], page.evaluate(_ICON))
        _mode(page, "fixed")
        page.locator(f"#zone-panel-material-{PANEL}").click()
        _apply(page)
        _select(page)
        expect(page.locator("#zone-panel-lock")).to_have_attribute("data-state", "sealed")
        icons["sealed"] = cast(list[str], page.evaluate(_ICON))
        assert len({html for _, html in icons.values()}) == 3, icons
        assert [icons[state][0] for state in ("locked", "open", "sealed")] == ["locked", "unlocked", "warning"], icons
