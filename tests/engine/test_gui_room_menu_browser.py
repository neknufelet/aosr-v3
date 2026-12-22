"""右上角的房間選單（#2089）：第一層只有這一間；別間按了才攤開；每一頁都有；有一步等人時房間名旁有小方點。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Dialog, expect

from tests.engine._finish_page_case import OTHER, ROOM, searched, two_rooms
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher


def test_the_first_layer_is_only_this_room(browser: Browser, tmp_path: Path) -> None:
    """按開：這一間的名字、真的進度、三步、一顆直達；別間的名字要按「切換別間」才看得到；複製、刪掉、救回在最底。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    searched(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        page.goto(f"{base}/?scheme={ROOM}")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        expect(page.locator("#scheme-menu-button .room-dot")).to_have_count(1)
        expect(page.locator("#top-running")).to_have_count(0)
        page.locator("#scheme-menu-button").click()
        menu = page.locator("#scheme-menu")
        expect(menu.locator(".room-me b")).to_have_text(ROOM)
        expect(menu.locator(".room-me span")).to_have_text("挑好了，還差 2 步")
        assert menu.locator(".finish-steps span").all_inner_texts() == ["好了", "等你按", "還沒"]
        expect(menu.locator(".room-direct")).to_have_count(1)
        assert OTHER not in menu.inner_text()
        expect(menu.locator("#open-other")).to_contain_text("切換別間")
        expect(menu.locator("#other-count")).to_have_text("1 間")
        assert menu.locator(".room-manage button").all_inner_texts() == ["複製一份", "刪掉", "救回刪掉的"]
        menu.locator("#open-other").click()
        expect(menu.locator(f'[data-scheme="{OTHER}"]')).to_be_visible()
        menu.locator(".room-direct").click()
        expect(menu).to_be_hidden()
        expect(page.locator("#results-panel")).to_be_visible()
        assert watched.page_errors == [] and watched.console_errors == []


def test_every_page_has_the_same_room_menu(browser: Browser, tmp_path: Path) -> None:
    """別頁（02、挑材料、材料庫、搜尋紀錄）右上角同樣三樣、同樣的第一層；房名只寫一次。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    searched(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/?scheme={ROOM}") as watched:
        page = watched.page
        for path in (f"/search-start?scheme={ROOM}", f"/gradient?scheme={ROOM}", "/materials", "/searches"):
            page.goto(base + path)
            button = page.locator("#room-menu-button")
            expect(button).to_have_text(f"{ROOM} ▾")
            expect(button.locator(".room-dot")).to_have_count(1)
            order = page.evaluate("""() => ['.top-new', '#room-menu-button', '.app-more'].map(
                name => document.querySelector('.app-top ' + name).getBoundingClientRect().left)""")
            assert order == sorted(order), (path, order)
            button.click()
            menu = page.locator("#room-menu")
            expect(menu.locator(".room-me span")).to_have_text("挑好了，還差 2 步")
            expect(menu.locator("#room-others small")).to_have_text("1 間")
            expect(menu.locator("#room-list")).to_be_hidden()
            menu.locator("#room-others").click()
            expect(menu.locator(".room-other b")).to_have_text(OTHER)
        page.locator("#room-menu .room-other").click()
        page.wait_for_url(f"{base}/?scheme={OTHER}")
        assert watched.page_errors == [] and watched.console_errors == []


def test_copy_and_delete_from_another_page_act_on_that_room_once(browser: Browser, tmp_path: Path) -> None:
    """別頁按「複製一份」「刪掉」：回輸入頁對那一間做；刪掉照舊先問；網址不留動作，重新整理不會再做一次。"""
    data_dir = two_rooms(tmp_path)
    schemes = data_dir / "schemes"
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, f"{base}/?scheme={OTHER}") as watched:
        page = watched.page
        page.goto(f"{base}/materials")
        page.locator("#room-menu-button").click()
        page.locator('#room-menu [data-room="copy"]').click()
        page.wait_for_function("name => typeof openedId !== 'undefined' && openedId === name", arg=f"{OTHER}-2")
        assert "room=" not in page.url and {path.stem for path in schemes.glob("*.json")} == {ROOM, OTHER, f"{OTHER}-2"}
        page.reload()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        assert len(list(schemes.glob("*.json"))) == 3
        asked: list[str] = []

        def refuse(dialog: Dialog) -> None:
            asked.append(dialog.message)
            dialog.dismiss()
        page.once("dialog", refuse)
        page.goto(f"{base}/materials")
        page.locator("#room-menu-button").click()
        with page.expect_event("dialog"):
            page.locator('#room-menu [data-room="delete"]').click()
        assert f"{OTHER}-2" in asked[0] and len(list(schemes.glob("*.json"))) == 3
        assert watched.page_errors == []
