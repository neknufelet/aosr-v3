"""真瀏覽器考「這間房貼什麼」那一頁的「開始挑材料」從按下到離開這一頁（#1188 第 5、6 條）：存好之後、跳頁之前與跳頁途中
這一頁都還鎖著（改的東西不會沒存就被帶去搜尋頁）；搜尋頁一直沒打開不會鎖死；被還在路上的改動擋下的那一句，
那一批落地後還在。方案與材料庫都是考卷自己編的；只攔網路、伺服器是考卷自己起的。"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from tests.engine._input_page_steps import no_autosave, scripted_open_scheme
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_zone_elevation_browser import _write
from tests.engine.test_gui_zone_overview_browser import SAMPLE
from tests.engine.test_gui_zone_overview_faults_browser import _Held, _hold, _modes, _released, _wait_held
from tests.engine.test_gui_zone_overview_tasks_browser import (
    _SELECTED, SEARCH, _apply, _click_zone, _open_overview, _prepare, _settled)


def _hold_gets(page: Page, pattern: str) -> list[Route]:
    """把符合的 GET 扣住不放（別的方法照放）；扣住的由考卷自己放行。"""
    held: list[Route] = []
    page.route(pattern, lambda route: held.append(route) if route.request.method == "GET" else route.continue_())
    return held


def _wait_routes(page: Page, held: list[Route], count: int) -> None:
    for _ in range(500):
        if len(held) >= count:
            return
        page.wait_for_timeout(20)
    raise AssertionError(f"等不到第 {count} 個被扣住的請求")


def _press_search_with_one_more_zone_ready(page: Page, sent: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """一區已經最佳化材料；另一區切換做法後又選回原樣。回圖上另一區與套用鈕的位置（等一下拿真滑鼠去點）。"""
    _open_overview(page)
    no_autosave(page)  # 考的是「開始挑材料」先存再跳頁那一段；背景自動存檔重讀清單會被扣住結果清單那一手接走
    _settled(page)
    _click_zone(page, "yL/z3")
    page.locator("#zone-panel-mode-search").check()
    _apply(page)
    _click_zone(page, "y0/auto2")
    page.locator("#zone-panel-mode-search").check()
    page.locator("#zone-panel-mode-keep_original").check()
    expect(page.locator("#zone-page-search")).to_have_text("讓程式最佳化材料 ›試不同材料，找更好的")
    expect(page.locator("#zone-panel-apply")).to_be_enabled()
    other = page.locator("#zone-map [data-wall='xL'][data-zone='auto1'] .zv-fill").bounding_box()
    button = page.locator("#zone-panel-apply").bounding_box()
    assert other is not None and button is not None
    page.on("request", lambda request: sent.append(request.url) if request.url.endswith("/api/zone-material/batch") else None)
    return cast(dict[str, float], other), cast(dict[str, float], button)


def _mouse_cannot_change_anything(page: Page, boxes: tuple[dict[str, float], dict[str, float]], sent: list[str]) -> None:
    expect(page.locator("#zone-panel-apply")).to_be_visible()
    for box in boxes:
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.wait_for_timeout(200)
    assert page.evaluate("document.getElementById('zone-page').inert") is True
    assert page.evaluate(_SELECTED) == ["y0/auto2"] and sent == []
    assert set(_modes(page, ["yL/z3", "y0/auto2"]).items()) == {("yL/z3", "search"), ("y0/auto2", "沒列")}


def test_nothing_can_be_changed_between_the_save_of_send_to_search_and_the_jump(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 5 條：「開始挑材料」存好之後還要重讀清單才跳頁。那一段（這裡把結果清單扣住，撐開成必中）這一頁還鎖著：
    真滑鼠點別區、按套用都沒作用、沒有送出換材料——不然那一批改動沒存就被帶去搜尋頁，搜尋頁讀到的比畫面上少。
    放行後照常跳到搜尋頁，磁碟上是按下那一刻那一份。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        sent: list[str] = []
        boxes = _press_search_with_one_more_zone_ready(page, sent)
        results = _hold_gets(page, "**/api/results")
        with page.expect_response(lambda r: r.url.endswith(f"/api/schemes/{SAMPLE}") and r.request.method == "PUT") as design:
            page.locator("#zone-page-search").click()
        assert design.value.ok
        assert "zone_design" in cast(dict[str, object], design.value.request.post_data_json)  # 做法跟方案一起送了（#1468 A-4）
        _wait_routes(page, results, 1)
        _mouse_cannot_change_anything(page, boxes, sent)
        results[0].continue_()
        page.wait_for_url(f"**/gradient?scheme={SAMPLE}")
        assert sent == [] and watched.page_errors == []
    stored = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))["zones"]
    assert stored == {"yL": {"z3": SEARCH}}


def test_nothing_can_be_changed_while_the_search_page_is_on_its_way(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 5 條的尾巴：跳頁送出去了、搜尋頁還沒回來（這裡把那一頁扣住）——舊的這一頁還在畫面上，照樣鎖著，
    真滑鼠按套用沒有送出換材料。放行後到搜尋頁，磁碟上是按下那一刻那一份。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        sent: list[str] = []
        boxes = _press_search_with_one_more_zone_ready(page, sent)
        leaving = _hold_gets(page, "**/gradient?scheme=*")
        page.locator("#zone-page-search").click()
        _wait_routes(page, leaving, 1)
        # 跳頁扣在半路時瀏覽器不讓考卷讀頁面裡的值（會一直等到換頁）：只用真滑鼠按套用，從網路這一側看有沒有送出。
        page.mouse.click(boxes[1]["x"] + boxes[1]["width"] / 2, boxes[1]["y"] + boxes[1]["height"] / 2)
        page.wait_for_timeout(300)
        assert sent == []
        leaving[0].continue_()
        page.wait_for_url(f"**/gradient?scheme={SAMPLE}")
        assert sent == [] and watched.page_errors == []
    stored = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))["zones"]
    assert stored == {"yL": {"z3": SEARCH}}


def test_a_search_page_that_never_opens_gives_this_page_back_and_says_so(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 5 條的鎖留到離開這一頁為止：搜尋頁要是一直沒打開（這裡讓那個請求回「沒有內容」，瀏覽器就留在原頁），
    不能永遠鎖死——等一陣子（這裡把頁面的時鐘往前撥，不真的等）就放開、照講存好了但沒打開，再按一次照常過去。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-mode-search").check()
        _apply(page)
        answers = [204]
        page.route("**/gradient?scheme=*", lambda route: route.fulfill(status=answers[0], content_type="text/plain", body="gradient"))
        page.clock.install()
        with page.expect_response("**/gradient?scheme=*"):
            page.locator("#zone-page-search").click()
        page.wait_for_timeout(200)
        assert page.evaluate("[document.getElementById('zone-page').inert, inputBusy]") == [True, True]
        page.clock.fast_forward(60_000)
        _released(page)
        expect(page.locator("#zone-page-note")).to_have_text(
            "方案與每一區的做法都存好了，但等了一陣子搜尋頁還沒打開：再按一次「讓程式最佳化材料 ›」")
        expect(page.locator("#zone-page-note")).to_have_class("notice")
        assert page.url == f"{base}/?step=03"
        answers[0] = 200
        page.locator("#zone-page-search").click()
        page.wait_for_url(f"**/gradient?scheme={SAMPLE}")
        assert watched.page_errors == []
    stored = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))["zones"]
    assert stored == {"yL": {"z3": SEARCH}}


def test_a_result_list_that_never_comes_back_does_not_keep_the_page_locked(tmp_path: Path, browser: Browser) -> None:
    """Astra 補審 #1196 第 3 條：方案與做法都存好了，存好之後重讀結果清單那一下一直不回（這裡扣住、整題都不放）。
    不准一直鎖在這一頁：等跟搜尋頁一樣久（這裡把頁面的時鐘往前撥，不真的等）就照樣跳去搜尋頁，搜尋頁讀的是存好的那一份。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        no_autosave(page)
        _settled(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-mode-search").check()
        _apply(page)
        results = _hold_gets(page, "**/api/results")
        page.clock.install()
        with page.expect_response(lambda r: r.url.endswith(f"/api/schemes/{SAMPLE}") and r.request.method == "PUT") as design:
            page.locator("#zone-page-search").click()
        assert design.value.ok
        assert "zone_design" in cast(dict[str, object], design.value.request.post_data_json)  # 做法跟方案一起送了（#1468 A-4）
        _wait_routes(page, results, 1)
        page.clock.fast_forward(60_000)
        page.wait_for_url(f"**/gradient?scheme={SAMPLE}")
        assert watched.page_errors == []
    stored = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))["zones"]
    assert stored == {"yL": {"z3": SEARCH}}


def test_a_result_list_that_fails_after_the_wait_does_not_cover_the_search_page_words(tmp_path: Path, browser: Browser) -> None:
    """審查 L5（接 #1196 第 3 條）：存好之後重讀結果清單那一下一直不回，等到上限照樣往下走、送出跳頁；那一下這時才失敗。
    那時已經往下走了，不准再寫「結果清單更新不了」：訊息列與這一頁都不寫，搜尋頁沒打開（這裡回「沒有內容」）那一句照樣在。
    失敗放在等搜尋頁的那一段裡（第二次撥時鐘之前）：撥過等搜尋頁的上限時頁面會叫 window.stop()，扣著的請求可能被它順手取消，
    考卷就放不了那一下。"""
    _prepare(tmp_path)
    stayed = "方案與每一區的做法都存好了，但等了一陣子搜尋頁還沒打開：再按一次「讓程式最佳化材料 ›」"
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        no_autosave(page)
        _settled(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-mode-search").check()
        _apply(page)
        results = _hold_gets(page, "**/api/results")
        page.route("**/gradient?scheme=*", lambda route: route.fulfill(status=204, content_type="text/plain", body=""))
        page.clock.install()
        with page.expect_response(lambda r: r.url.endswith(f"/api/schemes/{SAMPLE}") and r.request.method == "PUT") as design:
            page.locator("#zone-page-search").click()
        assert design.value.ok
        assert "zone_design" in cast(dict[str, object], design.value.request.post_data_json)  # 做法跟方案一起送了（#1468 A-4）
        _wait_routes(page, results, 1)
        # 撥過重讀清單的上限：往下走、送出跳頁（搜尋頁回「沒有內容」，留在這一頁等）。
        with page.expect_response("**/gradient?scheme=*"):
            page.clock.fast_forward(60_000)
        # 扣住的那一下這時才失敗：等瀏覽器回報它結束，再跟頁面往返一次（失敗那一條路在頁面上跑完）。時鐘是假的，往返只讀一個值。
        with page.expect_event("requestfinished", lambda request: request.url.endswith("/api/results")):
            results[0].fulfill(status=500, content_type="application/json",
                               body=json.dumps({"error": "考卷擋下的結果清單"}, ensure_ascii=False))
        page.evaluate("() => inputBusy")
        # 撥過等搜尋頁的上限：留在這一頁、寫那一句。
        page.clock.fast_forward(60_000)
        _released(page)
        expect(page.locator("#zone-page-note")).to_have_text(stayed)
        assert "結果清單更新不了" not in (page.locator("#messages").text_content() or "")
        expect(page.locator("#zone-page")).not_to_contain_text("結果清單更新不了")
        assert page.url == f"{base}/?step=03"
        assert watched.page_errors == []


def test_the_words_of_a_blocked_send_to_search_are_still_there_after_what_blocked_it_lands(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 6 條：「開始挑材料」被還在路上的一批改動擋下（見上面那一題）。那一批落地、平面圖檢查通過之後，被擋的那一句還在
    這一頁上——那一次什麼都沒存、沒跳頁，不能在零點幾秒內變回一片乾淨，看起來像按了沒反應。
    之後再套用一批（新的動作）那一句才拿掉；再按一次「開始挑材料」照常存、照常跳。"""
    _prepare(tmp_path)
    blocked = "上一個動作還沒做完，這一次沒有儲存；等它做完再按一次"
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        no_autosave(page)  # 考的是「開始挑材料」先存再跳頁那一段；自動存檔另有考卷
        _settled(page)
        _click_zone(page, "yL/z3")
        page.locator("#zone-panel-mode-search").check()
        _apply(page)
        saved: list[str] = []
        page.on("request", lambda request: saved.append(request.url) if request.method == "PUT" else None)
        limits = _hold(page, "**/api/zone-limits")
        _click_zone(page, "y0/auto2")
        page.evaluate("void refreshZoneLimits()")
        _wait_held(page, limits, 1)
        page.locator("#zone-page-search").click()
        # #1828 等限制時真人已點不到；由頁面程式啟動同一批套用，重現忙碌的第二道檢查。
        page.locator("#zone-panel-mode-search").evaluate("node => node.click()")
        batch = _hold(page, "**/api/zone-material/batch")
        plan = _hold(page, "**/api/plan")
        page.locator("#zone-panel-apply").evaluate("node => node.click()")
        _wait_held(page, batch, 1)
        limits.release()
        said = page.locator("#zone-page-said")
        expect(said).to_have_text(blocked)
        # 那一批落地（做法寫好了）、它的平面圖檢查還扣著：那一句在。
        batch.release()
        _wait_held(page, plan, 1)
        expect(page.locator("#zone-page-note")).to_have_text("1 區改成「最佳化材料」")
        expect(said).to_have_text(blocked)
        # 平面圖檢查通過（輸入頁訊息列換成成功的一句）：那一句還在。
        with page.expect_response("**/api/plan") as checked:
            plan.release()
        assert checked.value.ok
        _settled(page)
        expect(page.locator("#messages")).to_have_class("ok")
        expect(said).to_be_visible()
        expect(said).to_have_text(blocked)
        assert saved == [] and "gradient" not in page.url
        assert _modes(page, ["yL/z3", "y0/auto2"]) == {"yL/z3": "search", "y0/auto2": "search"}
        # 新的一個動作：那一句拿掉，不永遠黏著。
        _click_zone(page, "xL/auto1")
        page.locator("#zone-panel-mode-search").check()
        _apply(page)
        expect(said).to_have_count(0)
        page.route("**/gradient?scheme=*", lambda route: route.fulfill(status=200, content_type="text/plain", body="gradient"))
        page.locator("#zone-page-search").click()
        page.wait_for_url(f"**/gradient?scheme={SAMPLE}")
        assert watched.page_errors == []
    stored = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))["zones"]
    assert stored == {"yL": {"z3": SEARCH}, "y0": {"auto2": SEARCH}, "xL": {"auto1": SEARCH}}


BLOCKED = "上一個動作還沒做完，這一次沒有儲存；等它做完再按一次"
OTHER = "send-other"


def _blocked_with_the_batch_still_out(page: Page) -> tuple[_Held, _Held]:
    """走到「開始挑材料被擋、那一句寫上去了、擋住它的那一批還扣著（整頁鎖著）」。回那一批與它的平面圖檢查兩個扣住器。"""
    _open_overview(page)
    no_autosave(page)  # 考的是「開始挑材料」先存再跳頁那一段；自動存檔另有考卷
    _settled(page)
    _click_zone(page, "yL/z3")
    page.locator("#zone-panel-mode-search").check()
    _apply(page)
    limits = _hold(page, "**/api/zone-limits")
    _click_zone(page, "y0/auto2")
    page.evaluate("void refreshZoneLimits()")
    _wait_held(page, limits, 1)
    page.locator("#zone-page-search").click()
    # #1828 等限制時真人已點不到；由頁面程式啟動同一批套用，重現忙碌的第二道檢查。
    page.locator("#zone-panel-mode-search").evaluate("node => node.click()")
    batch = _hold(page, "**/api/zone-material/batch")
    plan = _hold(page, "**/api/plan")
    page.locator("#zone-panel-apply").evaluate("node => node.click()")
    _wait_held(page, batch, 1)
    limits.release()
    expect(page.locator("#zone-page-said")).to_have_text(BLOCKED)
    return batch, plan


def _land(page: Page, batch: _Held, plan: _Held) -> None:
    """那一批落地、平面圖檢查通過、畫面放開。"""
    batch.release()
    _wait_held(page, plan, 1)
    with page.expect_response("**/api/plan") as checked:
        plan.release()
    assert checked.value.ok
    _settled(page)
    expect(page.locator("#messages")).to_have_class("ok")


def test_pressing_again_while_the_page_is_still_locked_does_not_drop_the_blocked_words(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 6 條（審查重現）：被擋那一句剛寫上去、那一批還在路上（整頁鎖著），使用者再按一次「開始挑材料」——按不到，
    點擊落在頁面底層。那一下不算「按到東西」：那一批落地後那一句還在，沒存、沒跳頁。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        saved: list[str] = []
        page.on("request", lambda request: saved.append(request.url) if request.method == "PUT" else None)
        batch, plan = _blocked_with_the_batch_still_out(page)
        assert page.evaluate("[document.getElementById('zone-page').inert, inputBusy]") == [True, True]
        box = page.locator("#zone-page-search").bounding_box()
        assert box is not None
        page.evaluate("""() => { window.trustedClicks = 0;
            document.addEventListener("click", event => { if (event.isTrusted) window.trustedClicks += 1; }, true); }""")
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_function("window.trustedClicks === 1")
        _land(page, batch, plan)
        expect(page.locator("#zone-page-said")).to_have_text(BLOCKED)
        assert saved == [] and "gradient" not in page.url and watched.page_errors == []


def test_the_blocked_words_go_away_at_the_next_real_press_and_not_at_a_click_the_page_sends_itself(
        tmp_path: Path, browser: Browser) -> None:
    """#1188 第 6 條：那一批落地後那一句留著。頁面程式自己發的點擊不是使用者按的，那一句照留；
    使用者真的按一下別的東西（這裡點圖上一區）才拿掉——不永遠黏著，也不必等下一批改動。"""
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        batch, plan = _blocked_with_the_batch_still_out(page)
        _land(page, batch, plan)
        said = page.locator("#zone-page-said")
        expect(said).to_have_text(BLOCKED)
        page.evaluate("""() => { window.sentClicks = 0;
            document.addEventListener("click", () => { window.sentClicks += 1; }, true);
            document.getElementById("zone-page").click(); }""")
        assert page.evaluate("window.sentClicks") == 1
        expect(said).to_have_text(BLOCKED)
        _click_zone(page, "xL/auto1")
        expect(said).to_have_count(0)
        assert page.evaluate(_SELECTED) == ["xL/auto1"] and watched.page_errors == []


def test_the_blocked_words_do_not_follow_into_another_scheme(tmp_path: Path, browser: Browser) -> None:
    """#1188 第 6 條：那一句講的是原本那一份。頁面程式自己發「打開」換成另一份（使用者沒有按到東西，那一句還留著）：
    換過去之後這一頁不准還寫著上一份的「這一次沒有儲存」。"""
    _prepare(tmp_path)
    _write(tmp_path, ZONE_NAMING_SCHEME | {"scheme_id": OTHER})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        batch, plan = _blocked_with_the_batch_still_out(page)
        _land(page, batch, plan)
        said = page.locator("#zone-page-said")
        expect(said).to_have_text(BLOCKED)
        scripted_open_scheme(page, OTHER)
        page.wait_for_function("name => scheme.scheme_id === name && !inputBusy", arg=OTHER)
        _settled(page)
        expect(page.locator("#zone-map")).to_be_visible()
        expect(said).to_have_count(0)
        assert watched.page_errors == []


def test_a_scheme_swapped_in_by_the_page_itself_before_the_jump_is_not_what_the_search_page_opens(
        tmp_path: Path, browser: Browser) -> None:
    """存檔完成、還在等結果清單時，由頁面載入另一份方案。原方案應只存下已套用的區，並留下取消跳轉的原因。"""
    _prepare(tmp_path)
    _write(tmp_path, ZONE_NAMING_SCHEME | {"scheme_id": OTHER})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        sent: list[str] = []
        _press_search_with_one_more_zone_ready(page, sent)
        no_autosave(page)  # 考的是「開始挑材料」先存再跳頁那一段；自動存檔另有考卷
        results = _hold_gets(page, "**/api/results")
        jumps: list[str] = []
        # 只數換到 /gradient 那一頁的導覽：頂列每 5 秒問一次 /api/gradient/jobs（#1735 正在算那一顆），那不是跳頁。
        page.on("request", lambda request: jumps.append(request.url) if urlsplit(request.url).path == "/gradient" else None)
        page.route("**/gradient?scheme=*", lambda route: route.fulfill(status=200, content_type="text/plain", body="gradient"))
        with page.expect_response(lambda r: r.url.endswith(f"/api/schemes/{SAMPLE}") and r.request.method == "PUT") as design:
            page.locator("#zone-page-search").click()
        assert design.value.ok
        assert "zone_design" in cast(dict[str, object], design.value.request.post_data_json)  # 做法跟方案一起送了（#1468 A-4）
        _wait_routes(page, results, 1)
        assert page.evaluate("[document.getElementById('zone-page').inert, inputBusy]") == [True, True]
        assert sent == []
        # 鎖著時頁面程式自己按套用：不拿別人的鎖、也不在做完時放掉它（審查 #1443 第 1 條），一批都沒送。
        page.locator("#zone-panel-apply").evaluate("node => node.click()")
        page.wait_for_timeout(300)
        assert sent == [] and page.evaluate("[document.getElementById('zone-page').inert, inputBusy]") == [True, True]
        # 第二道（samePage）：假設鎖還是漏了、頁面換了另一份方案，跳頁那一段照樣認得出來、不跳。
        page.evaluate("inputBusy = false; document.querySelector('main').inert = false; document.getElementById('zone-page').inert = false")
        scripted_open_scheme(page, OTHER)
        page.wait_for_function("name => scheme.scheme_id === name && !inputBusy", arg=OTHER)
        results[0].continue_()
        expect(page.locator("#zone-page-note")).to_have_text(f"存檔途中換了方案：「{SAMPLE}」照樣存好，這次不跳搜尋頁")
        page.wait_for_load_state("networkidle")
        assert jumps == [] and page.url == f"{base}/?step=03"
        assert page.evaluate("scheme.scheme_id") == OTHER and watched.page_errors == []
    stored = json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text(encoding="utf-8"))["zones"]
    assert stored == {"yL": {"z3": SEARCH}}
    assert not (tmp_path / "designs" / f"{OTHER}.json").exists()


def test_refused_apply_keeps_draft_and_never_sends_search(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-search").check()
        sent = []
        page.on("request", lambda r: sent.append(r.url) if r.method == "PUT" or "/gradient?" in r.url else None)
        page.route("**/api/zone-material/batch", lambda route: route.fulfill(status=400, json={"error": "自編材料遭拒"}))
        page.get_by_role("button", name="套用，讓程式最佳化材料 ›").click()
        expect(page.locator("#zone-page-note")).to_contain_text("自編材料遭拒")
        expect(page.locator("#zone-panel")).to_have_attribute("data-zones", "yL/z1")
        expect(page.locator("#zone-panel-apply")).to_be_enabled()
        page.wait_for_load_state("networkidle")
        assert sent == [] and page.url == base + "/?step=03"


@pytest.mark.parametrize("endpoint", ["plan", "zone-limits"])
def test_combined_search_holds_selection_until_check_finishes(tmp_path: Path, browser: Browser, endpoint: str) -> None:
    _prepare(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        no_autosave(page)  # 考的是「開始挑材料」先存再跳頁那一段；自動存檔另有考卷
        _settled(page)
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-search").check()
        held = _hold(page, f"**/api/{endpoint}")
        saved = []
        page.on("request", lambda r: saved.append(r.url) if r.method == "PUT" else None)
        page.get_by_role("button", name="套用，讓程式最佳化材料 ›").click()
        _wait_held(page, held, 1)
        # 核對已卡住後才量此刻地圖上的第二區，點擊實際顯示的位置。這一頁好幾個晚到的回覆（候選預覽、材料庫、
        # 分區上限）都會整張重畫地圖：找那一塊和量它在頁面裡同一瞬間做完（重畫插不進來），量到有大小才算，
        # 沒量到就等下一次再量；重畫是同一輪做完的，點擊落下時地圖一定是畫好的那一張（#1428）。
        other = page.wait_for_function(
            """() => {
                const fill = document.querySelector("#zone-map [data-wall=yL][data-zone=z2] .zv-fill");
                const box = fill && fill.getBoundingClientRect();
                return box && box.width > 0 && box.height > 0 ? {x: box.x + box.width / 2, y: box.y + box.height / 2} : null;
            }"""
        ).json_value()
        page.mouse.click(other["x"], other["y"])
        expect(page.locator("#zone-panel")).to_have_count(0)
        assert page.evaluate("""() => {
          const staleMap = document.querySelector('#zone-map');
          renderZoneOverview();
          return !staleMap.isConnected && Boolean(document.querySelector('#zone-map')) && document.body.inert;
        }""")
        assert saved == []
        held.release()
        page.wait_for_url(f"**/gradient?scheme={SAMPLE}")
        assert len(saved) == 1 and watched.page_errors == []  # 方案與做法同一個請求一起存（#1468 A-4）
    assert json.loads((tmp_path / "designs" / f"{SAMPLE}.json").read_text())["zones"] == {"yL": {"z1": SEARCH}}


def test_combined_batch_reply_cannot_write_into_replacement_scheme(tmp_path: Path, browser: Browser) -> None:
    _prepare(tmp_path)
    _write(tmp_path, ZONE_NAMING_SCHEME | {"scheme_id": OTHER})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _settled(page)
        _click_zone(page, "yL/z1")
        page.locator("#zone-panel-mode-search").check()
        batch = _hold(page, "**/api/zone-material/batch")
        page.get_by_role("button", name="套用，讓程式最佳化材料 ›").click()
        _wait_held(page, batch, 1)
        assert page.evaluate("name => openScheme(name, true)", OTHER)
        state = "() => [scheme.scene.surface_zones_by_wall, zoneDesign.zones]"
        before = page.evaluate(state)
        batch.release()
        page.wait_for_function("!document.body.inert")
        assert page.evaluate(state) == before
        assert page.evaluate("scheme.scheme_id") == OTHER and page.url == base + "/?step=03"
        assert not (tmp_path / "designs" / f"{OTHER}.json").exists()
