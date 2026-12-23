"""方案輸入頁分 01 房間、03 貼什麼兩步（#1342，input_steps.js）：頂列換步、上一頁、從 02 回 03 都停在對的那一步、那一份方案；03 先到「這間房貼什麼」。"""
from __future__ import annotations

import os
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Browser, expect

from tests.engine._input_page_steps import EXAMPLE, open_example_scheme, open_zone_page
from tests.engine._input_step import show_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def test_top_bar_01_closes_the_zone_page_and_forgets_the_zones_link(tmp_path: Path, browser: Browser) -> None:
    """「這間房貼什麼」開著時按頂列 01：那一頁關掉、房間那一步露出來；網址不留 ?zones=，重新整理還是 01。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        page.goto(f"{base}/?zones={EXAMPLE}")
        expect(page.locator("#zone-map")).to_be_visible()
        show_step(page, "01")
        expect(page.locator("#zone-map")).to_be_hidden()
        expect(page.locator("#plan-frame")).to_be_visible()
        assert "zones" not in _query(page.url) and "step" not in _query(page.url)
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("#plan-frame")).to_be_visible()
        expect(page.locator("#zone-map")).to_be_hidden()
        open_zone_page(page)
        show_step(page, "01")
        expect(page.locator("#zone-map")).to_be_hidden()
        expect(page.locator("#plan-frame")).to_be_visible()
        assert watched.page_errors == []


def test_back_and_forward_follow_the_step(tmp_path: Path, browser: Browser) -> None:
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        show_step(page, "03")
        expect(page.locator("#wall-section")).to_be_visible()
        page.go_back()
        expect(page.locator("body")).to_have_attribute("data-step", "01")
        expect(page.locator("#plan-frame")).to_be_visible()
        expect(page.locator('.app-steps a[aria-current="page"]')).to_contain_text("房間")
        page.go_forward()
        expect(page.locator("body")).to_have_attribute("data-step", "03")
        expect(page.locator("#zone-map")).to_be_visible()  # 03 的第一層
        assert watched.page_errors == []


def test_the_top_bar_from_02_opens_the_same_scheme_on_03(tmp_path: Path, browser: Browser) -> None:
    """02 看著「first」、另一份「second」比它晚存：按頂列 03 打開的是 first，不是最近存的那一份。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path, "first")
        open_example_scheme(page, base, tmp_path, "second")
        later = time.time() + 60
        os.utime(tmp_path / "schemes" / "second.json", (later, later))
        page.goto(f"{base}/search-start?scheme=first")
        expect(page.locator("#form-block")).to_be_visible()
        page.locator(".app-steps a", has_text="貼什麼").click()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        assert _query(page.url).get("scheme") == ["first"]
        expect(page.locator("body")).to_have_attribute("data-step", "03")
        expect(page.locator("#save-id")).to_have_value("first")
        assert watched.page_errors == []


def test_step_03_opens_on_what_goes_where_and_cutting_is_one_layer_down(tmp_path: Path, browser: Browser) -> None:
    """03 的第一層是「這間房貼什麼」：頂列 03、重新整理都停在那一頁；右欄每一面一列，點一列打開那一面的正視圖、「選整面」選那一面整面、
    面板並列三種貼法；「切區與尺寸」進牆上切區，「◂ 回貼什麼」回來。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        page.locator('.app-steps a[href="/?step=03"]').click()
        expect(page.locator("#zone-map")).to_be_visible()
        page.locator("#zone-list-by-wall").click()
        expect(page.locator("#zone-slot button.zv-face-row")).to_have_count(6)
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("#zone-map")).to_be_visible()
        page.locator("#zone-list-by-wall").click()
        page.locator("#zone-slot button.zv-face-row").first.click()  # 點一面先打開那一面的正視圖（設計稿 IA03b）
        page.locator("#zone-page button.zv-link", has_text="選整面").click()
        expect(page.locator("#zone-panel")).to_be_visible()
        expect(page.locator(".zv-modes .zv-segment")).to_have_text(["最佳化材料", "指定", "初始材質"])
        keep = page.locator(".zv-modes #zone-panel-option-keep_original")
        expect(keep).to_be_visible()
        expect(keep.locator("#zone-panel-mode-keep_original")).to_be_enabled()
        page.locator("#zone-panel-clear").click()
        page.locator("#zone-page-close").click()
        expect(page.locator("#wall-section")).to_be_visible()
        page.locator("#zone-page-open").click()
        expect(page.locator("#zone-map")).to_be_visible()
        assert watched.page_errors == []


def test_with_no_scheme_the_top_bar_03_stays_on_the_start_card(tmp_path: Path, browser: Browser) -> None:
    """一份方案都沒有：頂列點 03 不打開「這間房貼什麼」（那會露出開機範本的房間），停在「從一份範本開始」。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        page.wait_for_function("document.body.dataset.inputStart === 'empty'")
        page.locator('.app-steps a[href="/?step=03"]').click()
        expect(page.locator("#empty-start")).to_be_visible()
        expect(page.locator("#zone-map")).to_have_count(0)
        assert watched.page_errors == []


def test_03_for_a_missing_scheme_stays_where_the_switch_is_said(tmp_path: Path, browser: Browser) -> None:
    """網址指定的方案打不開、先開了別份：不蓋上「這間房貼什麼」，「打開」旁邊那一句看得到換了哪一份。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path, "kept")
        page.goto(f"{base}/?step=03&scheme=absent")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("#save-id")).to_have_value("kept")
        expect(page.locator("#open-note")).to_be_visible()
        expect(page.locator("#open-note")).to_contain_text("absent")
        expect(page.locator("#zone-map")).to_be_hidden()
        assert watched.page_errors == []


def test_01_opens_on_the_3d_room_and_remembers_the_view(tmp_path: Path, browser: Browser) -> None:
    """#1342 照稿：01 開頁先看 3D（畫布真的畫了），頂列右邊寫方案名字與長 × 寬 × 高；切到平面圖，重新整理還是平面圖。
    （不經 _open：那一支替舊考卷先記成平面圖。）"""
    with _serve(tmp_path) as base:
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        try:
            open_example_scheme(page, base, tmp_path)
            expect(page.locator("#view-room-3d")).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#room-3d")).to_be_visible()
            page.wait_for_function("document.getElementById('room-3d').width > 300")
            room = page.evaluate("scheme.scene.room_m")
            expect(page.locator(".app-top #save-id")).to_have_value(EXAMPLE)
            expect(page.locator("#plan-size #top-room-size")).to_have_text(  # 12-05 從頂列搬到圖下
                " × ".join(f"{room[key]:g}" for key in ("Lx", "Ly", "Lz")) + " m")
            expect(page.locator(".input-nav")).to_have_count(0)
            page.locator("#view-plan-xy").click()
            page.reload()
            page.wait_for_function("document.body.dataset.inputReady === 'true'")
            expect(page.locator("#view-plan-xy")).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#plan-xy")).to_be_visible()
        finally:
            page.close()


def test_leaving_the_zones_link_for_04_keeps_the_scheme_and_stays_on_04(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 Astra 5a L1：從 /?zones=<名> 進 03（「這間房貼什麼」），再按頂列 04。修前網址留著 zones
    （變成 ?zones=<名>&step=04），重新整理時開頁照 zones 又打開 03；換走 03 時要把它換成 ?scheme=<名>、拿掉 zones。"""
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        open_example_scheme(page, base, tmp_path)
        page.goto(f"{base}/?zones={EXAMPLE}")
        expect(page.locator("#zone-map")).to_be_visible()
        show_step(page, "04")
        query = _query(page.url)
        assert "zones" not in query and query.get("scheme") == [EXAMPLE] and query.get("step") == ["04"], page.url
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("body")).to_have_attribute("data-step", "04")
        expect(page.locator("#zone-map")).to_be_hidden()
        assert watched.page_errors == []
