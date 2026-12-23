"""右上角的房間選單（#2089）：第一層只有這一間；別間按了才攤開；每一頁都有；有一步等人時房間名旁有小方點。"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Browser, Dialog, Page, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine._finish_page_case import (OTHER, ROOM, add_rooms, failed, hold, named_result, one_room, recalculated, searched,
                                            started, two_rooms, wait_held, with_design)
from tests.engine._gradient_page_steps import open_options
from tests.engine.test_gui_browser import _copy_runner, _open, _serve as _serve_runner, browser as browser, result as result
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
            for request in held:
                request.continue_()
            page.unroute("**/api/gradient/jobs")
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


def test_going_to_another_room_and_back_by_the_menu(browser: Browser, tmp_path: Path) -> None:
    """照使用者的按法：從選單換到別間、再從選單換回來；每一次開的是按的那一間，剛離開的那一間在清單裡等著。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    searched(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        page.goto(f"{base}/?scheme={ROOM}")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        for here, there, dots in ((ROOM, OTHER, 0), (OTHER, ROOM, 1)):
            page.locator("#scheme-menu-button").click()
            page.locator("#open-other").click()
            expect(page.locator("#home-schemes .home-open b")).to_have_text([there])
            page.locator("#home-schemes .home-open").click()
            expect(page.locator("#scheme-menu")).to_be_hidden()
            page.wait_for_function("name => openedId === name && !inputBusy", arg=there)
            expect(page.locator("#scheme-name")).to_have_text(there)
            expect(page.locator("#scheme-menu-button .room-dot")).to_have_count(dots)
            assert f"scheme={there}" in page.url and here != there
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_late_older_room_list_does_not_replace_the_newer_one(browser: Browser, tmp_path: Path) -> None:
    """別頁：第一次問的清單還在路上就換了房、又開一次選單——新的先到、舊的晚到，後來才新增的那一間還在。
    頁內換房（那一頁自己的下拉）的那一刻，頂列房名與小方點就跟著換，不必先開選單。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    with_design(data_dir, OTHER)
    searched(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, f"{base}/gradient?scheme={ROOM}") as watched:
        page, late = watched.page, []
        button = page.locator("#room-menu-button")
        expect(button.locator(".room-dot")).to_have_count(1)

        def stall(route: Route) -> None:
            late.append((route, route.fetch()))
        page.route("**/api/home", stall, times=1)
        button.click()
        for _ in range(100):
            if late:
                break
            page.wait_for_timeout(50)
        button.click()
        open_options(page)
        page.locator("#scheme-pick").select_option(OTHER)
        assert page.evaluate("""() => [document.querySelector('#room-menu-button .room-name').textContent,
            document.querySelectorAll('#room-menu-button .room-dot').length]""") == [OTHER, 0]
        add_rooms(data_dir, ["demo-new"])
        button.click()
        page.locator("#room-others").click()
        names = page.locator("#room-list .room-other b")
        expect(names).to_have_text(["demo-new", ROOM])
        with page.expect_response("**/api/home"):
            late[0][0].fulfill(response=late[0][1])
        page.wait_for_timeout(300)
        # 當場讀一次、不等：攤開著每 5 秒會再問一次清單，等下去蓋掉的也會自己補回來，就考不到了。
        assert names.all_inner_texts() == ["demo-new", ROOM]
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_recalculated_room_is_never_called_not_calculated(browser: Browser, tmp_path: Path, result: SchemeResult) -> None:
    """從別間展開看：完整重算好、還沒放進 04，放進去正在整理，整理完——三種都講得出來；細節還沒讀到只寫讀取中。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    _jobs, job_id = recalculated(data_dir, launcher)
    runner = _copy_runner(data_dir, named_result(result, f"{ROOM}-search-{job_id[:8]}"), wait=True)
    with _serve_runner(data_dir, runner, launcher=launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        held = hold(page, "**/api/gradient/runs/*/detail")
        said = page.locator(_spread(page, f"{base}/?scheme={OTHER}")).locator(".home-status")
        wait_held(page, held)
        expect(said).to_contain_text("讀取中…")
        for request in held:
            request.continue_()
        page.unroute("**/api/gradient/runs/*/detail")
        expect(said).to_contain_text("完整數據算好了，還差 1 步")
        assert page.request.post(f"{base}/api/gradient/runs/{job_id}/adopt", data={}).ok
        # 那一跑的方案自己也是一列：還在算就寫「正在算」，算完自己換成「算過」，不必收起來再打開。
        rows = page.locator(_spread(page, f"{base}/search-start?scheme={OTHER}")).locator(".room-other")
        mine, tidied = rows.filter(has=page.get_by_text(ROOM, exact=True)), rows.filter(has_text=f"-search-{job_id[:8]}")
        expect(mine.locator(".room-said")).to_have_text("正在整理結果")
        expect(tidied.locator(".room-said")).to_have_text("正在算")
        (data_dir / "release").write_text("", encoding="utf-8")
        expect(mine.locator(".room-said")).to_have_text("算過", timeout=15000)
        expect(tidied.locator(".room-said")).to_have_text("算過", timeout=15000)
        cold = page.locator(_spread(page, f"{base}/?scheme={OTHER}")).locator(".home-status")
        expect(cold).to_have_count(2)
        for line in cold.all():
            expect(line).to_contain_text("，算過")
        expect(page.locator("#home-schemes")).not_to_contain_text("還沒算過")
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_room_that_broke_while_tidying_up_says_so_from_another_room(browser: Browser, tmp_path: Path) -> None:
    """放進 04 的那一筆真的沒算完（後端自己判的，不攔任何回覆）：從別間冷開兩種選單都寫紅字「沒算成」。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    _jobs, job_id = recalculated(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        assert page.request.post(f"{base}/api/gradient/runs/{job_id}/adopt", data={}).ok
        for _ in range(100):
            detail = page.request.get(f"{base}/api/gradient/runs/{job_id}/detail").json()
            if detail["adopted"]["run_status"] == "failed":
                break
            page.wait_for_timeout(100)
        assert detail["adopted"]["run_status"] == "failed"
        for path in (f"/?scheme={OTHER}&step=04", f"/search-start?scheme={OTHER}"):
            bad = page.locator(_spread(page, base + path)).locator(".room-bad")
            expect(bad).to_have_text(["沒算成", "沒算成"])  # 這一間，和放進 04 的那一份自己那一列
            assert bad.evaluate_all("nodes => nodes.map(node => getComputedStyle(node).color)") == ["rgb(232, 143, 134)"] * 2
        assert watched.page_errors == [] and watched.console_errors == []


def test_another_room_optimizing_leaves_the_top_bar_alone(browser: Browser, tmp_path: Path) -> None:
    """別間正在最佳化材料：頂列不多一顆橘框、03 那格不多橘點（定稿：橘色只給頁底那一顆與房間名旁的小方點）；在切換別間看得到。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    started(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        for path in (f"/?scheme={OTHER}", f"/search-start?scheme={OTHER}"):
            expect(page.locator(_spread(page, base + path))).to_contain_text("正在最佳化材料")
            expect(page.locator("#top-running")).to_have_count(0)
            expect(page.locator(".top-running-dot")).to_have_count(0)
        assert watched.page_errors == [] and watched.console_errors == []
