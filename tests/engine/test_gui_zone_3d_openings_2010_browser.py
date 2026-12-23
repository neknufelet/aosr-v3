"""03 貼什麼 3D 與右欄（#2010）：門窗雙層框（鎖著＝內框黃線加鎖頭、選到＝外框白線，兩層各管各的）；區名照選到→同一面→其他面排，
擠到的移到框外拉短線；遠近的牆一樣亮（#2099 拿掉遠牆調暗）、滑過跟右欄那一列連動；圖例的「門窗」是篩選、清單只列門窗並寫鎖的狀態；
單面時小俯視圖亮的是那一面、圖上有兩端鄰牆名；從 02 帶來的「第 N 組擺位」方案對得上、是正整數才寫。房間與材料都是考卷自編。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Page, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_symmetry_room import NAME
from tests.engine.test_gui_browser import browser as browser
from tests.engine.test_gui_zone_opening_lock_browser import ZONE, _page
from tests.engine.test_gui_zone_overview_tasks_browser import _settled

WARN = "rgb(240, 189, 106)"  # app.css 的 --warn（黃：要確認）
# 小俯視圖上亮的那一段牆，就是離按著的那個字母最近的那一段。
_LIT_WALL_IS_NEAREST = """() => { const middle = node => { const box = node.getBoundingClientRect(); return [box.x + box.width / 2, box.y + box.height / 2]; };
    const [x, y] = middle(document.querySelector('#zone-mini-plan button[data-face][aria-pressed=true]'));
    const far = node => { const [p, q] = middle(node); return Math.hypot(p - x, q - y); };
    return [...document.querySelectorAll('#zone-mini-plan .zf-wall')].sort((a, b) => far(a) - far(b))[0].classList.contains('on'); }"""
_STROKE = "selector => getComputedStyle(document.querySelector(selector)).stroke"


def _three_d(page: Page) -> None:
    page.locator("#zone-tab-all").click()  # 考卷外殼先記成攤平（test_gui_browser._open）；換回 3D
    expect(page.locator("#zone-3d")).to_be_visible()
    if page.locator("#zone-3d-near").get_attribute("aria-pressed") != "true":
        page.locator("#zone-3d-near").click()  # 前牆那一面是靠近的牆、預設不畫：打開
    expect(page.locator("#zone-3d .zv3-face[data-wall=x0]")).to_have_count(1)


def test_the_locked_window_has_a_yellow_inner_frame_and_turns_white_outside_when_selected(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _three_d(page)
        inner = "#zone-3d .zv3-face[data-wall=x0] polygon.zv3-open-inner[data-zone=a]"
        outer = "#zone-3d polygon.zv3-zone[data-wall=x0][data-zone=a]"
        expect(page.locator(inner)).to_have_class("zv3-open-inner locked")
        expect(page.locator("#zone-3d .zv3-face[data-wall=x0] .zv3-lock")).to_have_count(1)
        assert page.evaluate(_STROKE, inner) == WARN
        assert page.evaluate(_STROKE, outer) != "rgb(255, 255, 255)"
        page.evaluate(f"window.openZoneOverview({ZONE!r})")
        expect(page.locator(outer)).to_have_attribute("data-selected", "true")
        assert page.evaluate(_STROKE, outer) == "rgb(255, 255, 255)", "選到的門窗外框沒變白"
        assert page.evaluate(_STROKE, inner) == WARN, "選到之後內框的鎖色不見了（兩層要各管各的）"
        page.locator("#zone-panel-unlock").click()
        page.locator("#zone-unlock-confirm").click()
        _settled(page)
        expect(page.locator(inner)).to_have_class("zv3-open-inner")
        expect(page.locator("#zone-3d .zv3-face[data-wall=x0] .zv3-lock")).to_have_count(0)
        assert page.evaluate(_STROKE, outer) == "rgb(255, 255, 255)"


def test_labels_go_selected_first_and_crowded_ones_move_out_with_a_leader(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _three_d(page)
        placed = cast(list[dict[str, object]], page.evaluate("""() => window.zone3d.placeLabels([
            {x: 100, y: 100, text: 'A-3', priority: 2, box: [90, 90, 110, 110]},
            {x: 102, y: 101, text: 'A-2', priority: 0, box: [80, 80, 124, 124]}])"""))
        other, chosen = (cast(dict[str, object], label["at"]) for label in placed)
        assert chosen == {"x": 102, "y": 101, "moved": False}, chosen
        assert other["moved"] is True and cast(float, other["y"]) < 90, other
        page.evaluate(f"window.openZoneOverview({ZONE!r})")
        expect(page.locator("#zone-3d text.zv3-block[data-priority='0']")).to_have_count(1)
        for yaw in (-2.35, -1.2, 0.4, 1.9):
            page.evaluate(f"window.zone3d.turn({yaw}, 0.55)")
            boxes = cast(list[dict[str, object]], page.evaluate("""() => [...document.querySelectorAll('#zone-3d text.zv3-block[data-zone]')]
                .map(node => ({priority: node.dataset.priority, moved: node.dataset.moved === 'true',
                               leader: node.previousElementSibling?.classList.contains('zv3-leader') ?? false,
                               box: node.getBoundingClientRect().toJSON()}))"""))
            top = [item for item in boxes if item["priority"] == "0"]
            assert len(top) == 1
            first = cast(dict[str, float], top[0]["box"])
            for item in boxes:
                if item is top[0]:
                    continue
                box = cast(dict[str, float], item["box"])
                apart = box["right"] <= first["left"] or first["right"] <= box["left"] or box["bottom"] <= first["top"] or first["bottom"] <= box["top"]
                assert apart or not item["moved"], f"{yaw}：移開的字還壓在選到那一區的名字上"
                assert item["leader"] or not item["moved"], "移到框外的字沒有短線連回去"


def test_far_and_near_walls_are_equally_bright_and_the_list_row_lights_up(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _three_d(page)
        faces = page.locator("#zone-3d .zv3-face")
        shades = cast(list[str], faces.evaluate_all("nodes => nodes.map(node => getComputedStyle(node).opacity)"))
        assert len(shades) >= 5 and set(shades) == {"1"}, shades
        page.locator("#zone-list-by-wall").click()
        page.locator("#zone-3d-near").click()  # 收掉靠近的牆：剩下的牆就是遠的那幾面
        far = page.locator("#zone-3d .zv3-face:not([data-wall=floor], [data-wall=ceiling])").first
        wall = cast(str, far.get_attribute("data-wall"))
        zone = far.locator("polygon.zv3-zone").first
        key = zone.get_attribute("data-zone")
        zone.hover()
        expect(far).to_have_css("opacity", "1")
        expect(page.locator(f"#zone-list-row-{wall}-{key}")).to_have_class("zv-zone-row zv-hot")  # 清單上亮的是那一區那一列
        page.locator("#zone-3d-ceiling").hover()
        page.locator(f"#zone-face-row-{wall}").hover()
        lit = cast(list[bool], page.locator(f"#zone-3d .zv3-face[data-wall={wall}] [data-zone]").evaluate_all(
            "nodes => nodes.map(node => node.classList.contains('zv-lit'))"))
        assert lit and all(lit), lit  # 滑過面名那一列，那一面每一區都亮
        expect(page.locator(f"#zone-3d .zv3-face[data-wall={wall}]")).to_have_css("opacity", "1")


def test_only_openings_is_a_filter_not_a_tab_and_lists_the_lock(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _three_d(page)
        expect(page.locator("#zone-mini-plan button[data-face]")).to_have_count(6)
        toggle = page.locator("#zone-result-opening")
        expect(toggle.locator(".zf-word")).to_have_text("門窗 1")
        expect(toggle).to_have_attribute("aria-pressed", "false")
        assert toggle.evaluate("node => node.closest('#zone-mini-plan') === null")
        toggle.click()
        expect(toggle).to_have_attribute("aria-pressed", "true")
        rows = page.locator("#zone-opening-list button")
        expect(rows).to_have_count(1)
        expect(rows.first).to_contain_text("已鎖，限可拆做法")
        expect(page.locator("#zone-mini-plan button[data-face]")).to_have_count(6)
        assert page.locator("#zone-3d polygon.zv3-zone.zv3-dim").count() > 0
        expect(page.locator("#zone-3d polygon.zv3-zone.zv3-opening.zv3-dim")).to_have_count(0)
        # 門窗在遠的那一面也不跟著調暗（只看門窗時門窗那一面照亮）。
        expect(page.locator("#zone-3d .zv3-face[data-wall=x0]")).to_have_css("opacity", "1")
        rows.first.click()
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", ZONE)
        expect(page.locator("#zone-face-map")).to_be_visible()


def test_the_single_wall_view_lights_its_wall_on_the_mini_plan_and_names_both_neighbours(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        page.locator("#zone-tab-x0").click()  # 打開那一面的正視圖（單牆視圖）
        _settled(page)
        plan = page.locator("#zone-mini-plan")
        expect(plan).to_be_visible()
        expect(plan.locator("button[data-face][aria-pressed=true]")).to_have_count(1)
        expect(plan.locator("#zone-tab-x0")).to_have_attribute("aria-pressed", "true")
        expect(plan.locator("line.zf-wall.on")).to_have_count(1)
        assert page.evaluate(_LIT_WALL_IS_NEAREST), "亮起來的那一段不在按著的字母旁邊"
        ends = cast(dict[str, str], page.evaluate("() => ({left: zoneFaceName(ZONE_VIEWS.x0.left), right: zoneFaceName(ZONE_VIEWS.x0.right)})"))
        expect(page.locator("#zone-face-left-end")).to_have_text(f"◂ {ends['left']}")
        expect(page.locator("#zone-face-right-end")).to_have_text(f"{ends['right']} ▸")
        expect(page.locator("#zone-face-lock")).to_contain_text("已鎖，限可拆做法")


def test_the_placement_from_02_is_shown_only_when_it_belongs_to_this_scheme(tmp_path: Path, browser: Browser) -> None:
    with _page(tmp_path, browser) as watched:
        page = watched.page
        tag = page.locator("#zone-placement-pick")
        show = "query => { history.replaceState(null, '', query); window.renderZoneOverview(); }"
        page.evaluate(show, f"/?step=03&scheme={NAME}&placement=2")
        expect(tag).to_have_text("第 2 組擺位")
        for query in (f"/?step=03&scheme=other&placement=2", f"/?step=03&scheme={NAME}&placement=0",
                      f"/?step=03&scheme={NAME}&placement=abc", f"/?step=03&scheme={NAME}", "/?step=03"):
            page.evaluate(show, query)
            expect(tag).to_have_count(0)
        page.evaluate("name => sessionStorage.setItem('aosr.placementPick', JSON.stringify({scheme: name, placement: 3}))", NAME)
        page.evaluate(show, "/?step=03")
        expect(tag).to_have_text("第 3 組擺位")
        page.evaluate("() => sessionStorage.setItem('aosr.placementPick', JSON.stringify({scheme: 'other', placement: 3}))")
        page.evaluate(show, "/?step=03")
        expect(tag).to_have_count(0)


_LOOK = "selector => { const style = getComputedStyle(document.querySelector(selector)); return [style.backgroundImage, style.color]; }"


def test_the_pressed_flat_tool_looks_pressed_like_the_view_tabs(tmp_path: Path, browser: Browser) -> None:
    """工具那幾格（展開圖、切區、尺寸表）底色比看哪一面的方格暗一階；按下去的展開圖要跟按下去的「全部」一樣亮底深字，
    不能被暗底蓋掉變成暗底深字（修前截圖：展開圖那一格看不到字）。"""
    with _page(tmp_path, browser) as watched:
        page = watched.page
        _three_d(page)
        page.mouse.move(0, 0)
        expect(page.locator("#zone-tab-all")).to_have_attribute("aria-pressed", "true")
        whole = page.evaluate(_LOOK, "#zone-tab-all")
        idle_tool = page.evaluate(_LOOK, "#zone-tab-cut")
        page.locator("#zone-tab-flat").click()
        expect(page.locator("#zone-tab-flat")).to_have_attribute("aria-pressed", "true")
        page.mouse.move(0, 0)
        assert page.evaluate(_LOOK, "#zone-tab-flat") == whole
        assert page.evaluate(_LOOK, "#zone-tab-cut") == idle_tool != whole, "沒按的工具格要留暗一階的底"


def test_opening_another_scheme_from_the_top_menu_drops_the_old_placement(tmp_path: Path, browser: Browser) -> None:
    """抓第 1 輪 F1：從 02 帶「第 7 組擺位」進 03，再從頂條「打開別間」換到另一份：網址只換了方案、留著 placement=7，
    新的那一份的標頭（重新整理後也是）就冒用上一間的擺位編號。換方案要一起拿掉那一格。"""
    from tests.engine._input_page_steps import open_other_schemes
    from tests.engine._opening_cases import GYPSUM, WINDOW
    from tests.engine.test_gui_browser import _open, _serve
    from tests.engine.test_gui_zone_elevation_browser import _write
    from tests.engine.test_gui_zone_opening_lock_browser import _room
    from tests.engine.test_gui_zone_overview_tasks_browser import _library

    _library(tmp_path)
    for name, material in ((NAME, WINDOW), ("bbb", GYPSUM)):
        document = _room(material)
        document["scheme_id"] = name
        _write(tmp_path, document)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        tag = page.locator("#zone-placement-pick")
        page.goto(f"{base}/?step=03&scheme={NAME}&placement=7")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        _settled(page)
        expect(tag).to_have_text("第 7 組擺位")
        open_other_schemes(page)
        page.locator("[data-scheme=bbb] .home-open").click()
        page.wait_for_function("scheme.scheme_id === 'bbb'")
        _settled(page)
        query = cast(str, page.evaluate("() => location.search"))
        assert "scheme=bbb" in query and "placement" not in query, query
        expect(tag).to_have_count(0)
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        _settled(page)
        assert page.evaluate("() => scheme.scheme_id") == "bbb"
        expect(tag).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == [], (watched.page_errors, watched.console_errors)
