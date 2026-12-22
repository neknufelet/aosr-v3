"""右上角的房間選單（#2089）：第一層只有這一間；別間按了才攤開；每一頁都有；有一步等人時房間名旁有小方點。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Dialog, Page, expect

from tests.engine._finish_page_case import OTHER, ROOM, add_rooms, failed, hold, one_room, searched, two_rooms, wait_held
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
        expect(menu.locator(".room-me span")).to_have_text("最佳化好了，還差 2 步")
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
    """別頁（02、最佳化材料、材料庫、搜尋紀錄）右上角同樣三樣、同樣的第一層；房名只寫一次。"""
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
            expect(menu.locator(".room-me span")).to_have_text("最佳化好了，還差 2 步")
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


def _spread(page: Page, url: str) -> str:
    """打開這一頁右上角的房間選單、攤開「切換別間」；回那一份清單的選擇器（輸入頁與別頁各有一份）。"""
    page.goto(url)
    if page.locator("#scheme-menu-button").count():
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        page.locator("#scheme-menu-button").click()
        page.locator("#open-other").click()
        return "#home-schemes"
    page.locator("#room-menu-button").click()
    page.locator("#room-others").click()
    return "#room-list"


def test_a_failed_room_says_so_beside_its_name_even_when_the_news_is_late(browser: Browser, tmp_path: Path) -> None:
    """別間那一列：最佳化材料沒算成就寫「沒算成」，不寫「還沒算過」。選單先打開、進度晚一步才讀到，那一列照樣換過來。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    failed(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for path in (f"/?scheme={OTHER}", f"/search-start?scheme={OTHER}"):
            held = hold(page, "**/api/gradient/jobs")
            rows = page.locator(_spread(page, base + path))
            expect(rows).to_contain_text(ROOM)
            expect(rows).not_to_contain_text("沒算成")
            wait_held(page, held)
            page.unroute("**/api/gradient/jobs")
            for request in held:
                request.continue_()
            expect(rows).to_contain_text("沒算成")
            expect(rows).not_to_contain_text("還沒算過")
        assert watched.page_errors == [] and watched.console_errors == []


def test_the_open_room_is_not_among_the_other_rooms(browser: Browser, tmp_path: Path) -> None:
    """「切換別間」只列別間：筆數跟旁邊寫的一樣；換過去之後，剛離開的那一間進清單、開著的這一間出清單。"""
    data_dir, extra = two_rooms(tmp_path), [f"demo-{number}" for number in range(5)]
    add_rooms(data_dir, extra)
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        shown = "names => names.map(node => node.textContent).sort()"
        _spread(page, f"{base}/?scheme={ROOM}")
        names = page.locator("#home-schemes .home-open b")
        assert names.evaluate_all(shown) == sorted([OTHER, *extra])
        expect(page.locator("#other-count")).to_have_text("6 間")
        expect(page.locator("#home-schemes .home-open:visible")).to_have_count(5)
        page.locator("#all-schemes").click()
        expect(page.locator("#home-schemes .home-open:visible")).to_have_count(6)
        page.locator(f'[data-scheme="{extra[0]}"] .home-open').click()
        page.wait_for_function("name => openedId === name && !inputBusy", arg=extra[0])
        assert names.evaluate_all(shown) == sorted([ROOM, OTHER, *extra[1:]])
        expect(page.locator("#other-count")).to_have_text("6 間")
        _spread(page, f"{base}/search-start?scheme={ROOM}")
        expect(page.locator("#room-others small")).to_have_text("6 間")
        assert page.locator("#room-list .room-other b").evaluate_all(shown) == sorted([OTHER, *extra])
        assert watched.page_errors == []


def test_no_other_room_is_said_only_when_the_list_was_read(browser: Browser, tmp_path: Path) -> None:
    """只有這一間：攤開寫「沒有其他房間」。清單還沒讀到就照實寫，不說成沒有；之後讀到了就換掉。"""
    data_dir = one_room(tmp_path)
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        rows = page.locator(_spread(page, f"{base}/?scheme={ROOM}"))
        expect(rows).to_have_text("沒有其他房間")
        expect(page.locator("#other-count")).to_have_text("0 間")
        # 輸入頁的清單讀不到時開不了房（空畫面）；讀不到又從範本開了新的一間才會走到，這裡直接把清單清空。
        page.evaluate("() => { schemeNames = []; drawSchemeMenu(); }")
        expect(rows).to_have_text("還沒讀到其他房間")
        expect(page.locator("#other-count")).to_have_text("")
        page.evaluate("loadSchemeList()")
        expect(rows).to_have_text("沒有其他房間")
        held = hold(page, "**/api/home")
        rows, count = page.locator(_spread(page, f"{base}/search-start?scheme={ROOM}")), page.locator("#room-others small")
        wait_held(page, held)
        expect(rows).to_have_text("還沒讀到其他房間")
        expect(count).to_have_text("")
        for request in held:
            request.continue_()
        expect(rows).to_have_text("沒有其他房間")
        expect(count).to_have_text("0 間")
        assert watched.page_errors == []
