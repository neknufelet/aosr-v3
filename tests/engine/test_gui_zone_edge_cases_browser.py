"""#1316 分區頁兩個邊角：抽屜交錯回覆與空白鍵按住跨過拒收。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._input_step import in_step
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _ready_pixel
from tests.engine.test_gui_zone_mirror_draw_browser import END, H, START, W, _room
from tests.engine.test_gui_zone_overview_tasks_browser import _click_zone, _open_overview, _prepare, _settled


def _hold_first_retry(page: Page) -> list[Route]:
    reads = 0
    held: list[Route] = []

    def handle_materials(route: Route) -> None:
        nonlocal reads
        if route.request.method == "GET" and route.request.frame == page.main_frame:
            reads += 1
            if reads == 1:
                route.fulfill(status=503, json={"error": "考卷暫停讀取"})
                return
            if reads == 2:
                held.append(route)
                return
        route.continue_()

    page.route("**/api/materials", handle_materials)
    return held


def test_second_drawer_wins_when_first_drawer_retry_reply_lands_first(tmp_path: Path, browser: Browser) -> None:
    """A2：指定貼開抽屜存 A、第一次重讀失敗、關抽屜扣住重試；開第二個抽屜存 B，
    A 的回覆先回來時不准推前草稿版次或略過 B 的重讀，最後右欄要選在 B。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        page.set_viewport_size({"width": 1440, "height": 900})
        _open_overview(page)
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-fixed").check()

        page.locator("#zone-panel-build").click()
        frame1 = page.frame_locator("#zone-builder iframe")
        frame1.locator("#name").fill("自編材料甲")
        frame1.locator('#palette [data-kind="porous"]').click()

        held_a = _hold_first_retry(page)
        frame1.locator("#save").click()
        expect(page.locator("#zone-builder [role=status]")).to_contain_text("已存入材料庫")

        with page.expect_request("**/api/materials"):
            page.locator("#zone-builder-close").click()
        expect(page.locator("#zone-builder")).to_have_count(0)
        assert len(held_a) == 1

        page.locator("#zone-panel-build").click()
        frame2 = page.frame_locator("#zone-builder iframe")
        frame2.locator("#name").fill("自編材料乙")
        frame2.locator('#palette [data-kind="porous"]').click()

        held_b: list[Route] = []

        def hold_second_save(route: Route) -> None:
            if route.request.method == "PUT":
                held_b.append(route)
            else:
                route.continue_()

        page.route("**/api/materials/*", hold_second_save)
        with page.expect_request(lambda request: request.method == "PUT" and "/api/materials/" in request.url):
            frame2.locator("#save").click()
        expect(frame2.locator("#workspace")).to_have_attribute("inert", "")
        assert len(held_b) == 1
        save_route = held_b[0]
        saved = save_route.fetch()
        assert saved.ok

        with page.expect_response("**/api/materials"):
            held_a[0].continue_()

        row_a = page.locator("#zone-panel .zv-material").filter(has_text="自編材料甲")
        expect(row_a).to_have_count(1)
        save_route.fulfill(response=saved)
        expect(page.locator("#zone-builder")).to_have_count(0)
        row_b = page.locator("#zone-panel .zv-material").filter(has_text="自編材料乙")
        expect(row_b).to_have_attribute("aria-checked", "true")
        expect(row_a).to_have_attribute("aria-checked", "false")
        page.unroute("**/api/materials")
        assert watched.page_errors == []


def test_holding_space_across_cut_rejection_does_not_leave_cut_on_release(tmp_path: Path, browser: Browser) -> None:
    """B2：焦點在「切好了」，按住空白鍵跨過一次切區拒收後放開，鍵盤點擊 detail=0 不准繞過防護離開切區；
    放開後再重新按一次空白鍵，應正常離開切區。"""
    with _room(tmp_path, browser) as page:
        in_step(page, "#zone-page-open").click()
        page.locator("#zone-cut-yL").click()
        done = page.locator("#zone-finish-cut")
        held: list[Route] = []
        page.route("**/api/zone-cut", lambda route: held.append(route))

        pixel = _ready_pixel(page, W, H)
        page.mouse.move(*pixel(START))
        page.mouse.down()
        page.mouse.move(*pixel(END), steps=6)
        with page.expect_request("**/api/zone-cut"):
            page.mouse.up()

        done.focus()
        expect(done).to_be_focused()
        page.keyboard.down(" ")
        held[0].fulfill(status=422, json={"error": "自編越界"})
        _settled(page)
        page.keyboard.down(" ")
        page.keyboard.up(" ")

        expect(page.locator("#zone-map")).to_be_hidden()
        expect(done).to_be_visible()
        expect(done).to_be_focused()
        expect(in_step(page, "#elevation-note")).to_contain_text("自編越界")
        expect(in_step(page, "#elevation-banner")).to_have_text("沒有切：自編越界")

        page.unroute("**/api/zone-cut")
        page.keyboard.press(" ")
        expect(page.locator("#zone-map")).to_be_visible()
        expect(page.locator("#zone-cut-yL")).to_be_focused()
