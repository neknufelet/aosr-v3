"""01 自訂模式（老闆 12-05：「多一個自訂模式，我可以指定喇叭和聆聽的高度距離，範圍應該也是用畫的嗎」）真網頁：
用途那一排第三顆；四個範圍從現在那個模式的表抄起、平面圖上畫虛線框，拖白方塊就改那一格；搜房型照這四個範圍送；
高度各一個數字（老闆 12-05 選「固定一個數字」）直接改方案；按回工作模式就照模式表。

方案是考卷自編的那一間（喇叭靠 x 起點牆、主位 (3, 3, 1.2)、房間 7 × 6 × 3.2）；模式表照考卷自己讀的 listening_modes.toml。"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import cast

from playwright.sync_api import Browser, Locator, Page, Route, expect

from aosr.gui.input_setup import MODE_RANGES_FILE
from tests.engine import _furniture_cases as cases
from tests.engine._input_page_steps import show_view
from tests.engine._input_step import show_setup_tab
from tests.engine.test_gui_browser import _assert_quiet, _open, _serve, browser as browser
from tests.engine.test_gui_input_room_section_browser import ROOM, _opened, _room, _save, _write

KEYS = ("front_distance_m", "spacing_m", "listening_distance_m", "base_angle_deg")


def _table(name: str) -> dict[str, dict[str, float]]:
    with MODE_RANGES_FILE.open("rb") as handle:
        return cast(dict[str, dict[str, float]], tomllib.load(handle)[name])


def _sent(page: Page) -> list[dict[str, object]]:
    """攔下搜房型那一個請求、記下送了什麼（不真的開跑）。"""
    sent: list[dict[str, object]] = []

    def fake(route: Route) -> None:
        sent.append(json.loads(route.request.post_data or "null"))
        route.fulfill(status=409, content_type="application/json", body=json.dumps({"error": "考卷攔下：不真的開跑"}))

    page.route("**/room-search", fake)
    return sent


def _search(page: Page) -> None:
    show_setup_tab(page, "room")
    page.locator("#room-max-Lx").fill("8.5")  # 有範圍才是搜房型
    page.locator("#room-max-Lx").blur()
    page.locator("#room-search").click()


def _drag(page: Page, handle: Locator, dx: float, dy: float = 0.0) -> None:
    """在平面圖上把一個白方塊沿房間兩軸拖 (dx, dy) 公尺，照圖自己的換算轉成螢幕位移。"""
    box = handle.bounding_box()
    assert box is not None
    sx, sy = page.evaluate("""delta => {
      const svg = document.getElementById('plan-xy'), origin = window.planMap.toScreen(svg, [0, 0]);
      const target = window.planMap.toScreen(svg, delta);
      const point = new DOMPoint(target[0] - origin[0], target[1] - origin[1], 0, 0).matrixTransform(svg.getScreenCTM());
      return [point.x, point.y];
    }""", [dx, dy])
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + sx, y + sy, steps=4)
    page.mouse.up()


def test_custom_mode_starts_from_the_mode_table_draws_on_the_plan_and_is_what_the_search_sends(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    working = _table("working")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        show_setup_tab(page, "mode")
        custom = page.locator("#shortcut-custom")
        expect(custom).to_have_text("自訂模式")
        expect(page.locator("#custom-ranges")).to_be_hidden()
        custom.click()
        expect(custom).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#shortcut-working")).to_have_attribute("aria-pressed", "false")
        for key in KEYS:
            expect(page.locator(f"#custom-{key}-low")).to_have_value(f"{working[key]['low']:g}")
            expect(page.locator(f"#custom-{key}-high")).to_have_value(f"{working[key]['high']:g}")
        # 平面圖：左右喇叭各一框、主位一段，六個白方塊。
        overlay = page.locator("#plan-xy .custom-ranges")
        expect(overlay.locator("rect:not(.custom-handle)")).to_have_count(2)
        expect(overlay.locator("line")).to_have_count(1)
        expect(overlay.locator(".custom-handle")).to_have_count(6)
        # 打一格：圖跟著畫。
        page.locator("#custom-spacing_m-high").fill("2.6")
        page.locator("#custom-spacing_m-high").press("Tab")
        expect(page.locator("#custom-spacing_m-high")).to_have_value("2.6")
        # 拖「離前牆最遠」那一個往房間裡 0.4 m（前牆是 x 起點牆，x 往下）：那一格跟著變、照 0.05 一格。
        _drag(page, overlay.locator('.custom-handle[data-range="front_distance_m"][data-end="high"]'), 0.4)
        expect(page.locator("#custom-front_distance_m-high")).to_have_value(f"{working['front_distance_m']['high'] + 0.4:g}")
        sent = _sent(page)
        _search(page)
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        wanted = {key: dict(working[key]) for key in KEYS}
        wanted["spacing_m"]["high"] = 2.6
        wanted["front_distance_m"]["high"] = round(working["front_distance_m"]["high"] + 0.4, 3)
        assert sent and sent[-1]["custom_ranges"] == wanted, sent
        # 按回工作模式：自訂關掉，搜房型不再帶自訂的範圍；再按自訂模式，剛剛改的數字還在。
        show_setup_tab(page, "mode")
        page.locator("#shortcut-working").click()
        expect(custom).to_have_attribute("aria-pressed", "false")
        expect(page.locator("#shortcut-working")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#custom-ranges")).to_be_hidden()
        expect(overlay).to_have_count(0)
        # 按工作模式會存檔、重跑擺位檢查：搜房型先存再過一次檢查（storeThen → storeScheme → refreshPlan），檢查還在跑或被
        # 新的一次蓋掉就停在檢查、不送請求，訊息那一行卻還是上一次的「考卷攔下」（雲端 12-05 #1689 shard-f：第二個請求沒送）。
        # 先等頁面不忙、檢查跑完，再等那一個請求真的送出去。
        page.wait_for_function("!inputBusy && !document.querySelector('main').inert"
                               " && document.getElementById('check-state').dataset.kind !== 'pending'")
        with page.expect_request("**/room-search"):
            page.locator("#room-search").click()
        expect(page.locator("#messages")).to_contain_text("考卷攔下")
        assert len(sent) == 2 and "custom_ranges" not in sent[-1], sent
        show_setup_tab(page, "mode")
        custom.click()
        expect(page.locator("#custom-spacing_m-high")).to_have_value("2.6")
        assert watched.page_errors == []
        assert all("409" in text for text in watched.console_errors), watched.console_errors


def test_a_bad_custom_range_holds_the_search_and_says_which(tmp_path: Path, browser: Browser) -> None:
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "mode")
        page.locator("#shortcut-custom").click()
        page.locator("#custom-listening_distance_m-high").fill("0.5")  # 比最少 0.9 還小
        page.locator("#custom-listening_distance_m-high").press("Tab")
        expect(page.locator("#custom-ranges-state")).to_have_text("座位離喇叭：要大於 0，右邊比左邊大")
        sent = _sent(page)
        _search(page)
        expect(page.locator("#setup-tab-mode")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#custom-listening_distance_m-high")).to_be_focused()
        assert sent == []
        _assert_quiet(watched)


def test_heights_are_one_number_each_and_change_the_scheme(tmp_path: Path, browser: Browser) -> None:
    """喇叭高兩支一起改、耳高改主位；存回去的方案就是這兩個數。"""
    _write(tmp_path, _room(ROOM))
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_setup_tab(page, "mode")
        page.locator("#shortcut-custom").click()
        ear = page.locator("#custom-ear-z")
        expect(ear).to_have_value("1.2")
        ear.fill("0")  # 填錯：講哪一格、放回方案的數字，方案不動
        ear.press("Tab")
        expect(page.locator("#custom-ranges-state")).to_have_text("耳高：要大於 0")
        expect(ear).to_have_value("1.2")
        ear.fill("1.1")
        ear.press("Tab")
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        speaker = page.locator("#custom-speaker-z")
        speaker.fill("1.3")
        speaker.press("Tab")
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy")
        _save(page)
        stored = json.loads((tmp_path / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8"))
        primary, = [point for point in stored["receiver_set"]["points"] if point["role"] == "primary"]
        assert primary["position_m"][2] == 1.1
        assert {speaker["z"] for speaker in stored["speakers"].values()} == {1.3}
        expect(page.locator("#shortcut-custom")).to_have_attribute("aria-pressed", "true")  # 改了高度還是自訂模式
        _assert_quiet(watched)


def test_tab_walks_the_boxes_and_typing_survives_a_drag_on_the_back_wall(tmp_path: Path, browser: Browser) -> None:
    """審 #1681 自訂模式第 1、2 條：Tab 改定一格，游標到下一格（以前整排重做、焦點掉回頁面本身）；某一格打到一半去拖
    圖上的方塊，打的那一格算改定、不被換回舊數字。喇叭靠 x 終點牆（面向 +x）：範圍從那一面量起，間距往左拖變寬。"""
    document = _room(ROOM) | cases.document(facing="east")
    document["scheme_id"] = ROOM
    cast(dict[str, object], document["scene"])["room_m"] = {"Lx": 7.0, "Ly": 6.0, "Lz": 3.2}
    _write(tmp_path, document)
    working = _table("working")
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _opened(page, ROOM)
        show_view(page, "plan-xy")
        show_setup_tab(page, "mode")
        page.locator("#shortcut-custom").click()
        low = page.locator("#custom-front_distance_m-low")
        low.click()
        page.keyboard.press("ControlOrMeta+a")
        page.keyboard.type("0.3")
        page.keyboard.press("Tab")
        expect(page.locator("#custom-front_distance_m-high")).to_be_focused()
        expect(low).to_have_value("0.3")
        page.keyboard.press("Tab")
        expect(page.locator("#custom-spacing_m-low")).to_be_focused()
        page.keyboard.press("ControlOrMeta+a")
        page.keyboard.type("1.5")  # 打到一半（還沒離開）就去拖
        overlay = page.locator("#plan-xy .custom-ranges")
        _drag(page, overlay.locator('.custom-handle[data-range="spacing_m"][data-end="high"]').first, 0.0, 0.2)
        expect(page.locator("#custom-spacing_m-high")).to_have_value(f"{working['spacing_m']['high'] + 0.4:g}")
        expect(page.locator("#custom-spacing_m-low")).to_have_value("1.5")
        ranges = cast(dict[str, dict[str, float]], page.evaluate("window.customRanges()"))
        assert ranges["spacing_m"] == {"low": 1.5, "high": round(working["spacing_m"]["high"] + 0.4, 3)}
        assert ranges["front_distance_m"]["low"] == 0.3
        # 前牆 xL 朝上：圖面從上緣往下量的是 7 減 x，最近那一邊在 x = 7 − 0.3。
        near = cast(float, page.evaluate("""() => { const svg = document.getElementById('plan-xy');
            const h = svg.querySelector('.custom-handle[data-range="front_distance_m"][data-end="low"]');
            const room = svg.querySelector('rect'), scale = Number(room.getAttribute('height')) / 7;
            const y = Number(h.getAttribute('y')) + Number(h.getAttribute('height')) / 2;
            return 7 - (y - Number(room.getAttribute('y'))) / scale; }"""))
        assert abs(near - 6.7) < 1e-6, near
        _assert_quiet(watched)
