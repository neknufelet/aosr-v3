"""02 工作模式／聆聽模式換搜尋範圍的先後順序（Astra 審 #1485 一到五審的高）：存檔還在路上時快速切回、手改一格、按開跑、
舊的讀檔回覆晚到、存檔失敗、換方案再回來，範圍、亮著的那一顆與存著的方案都要是同一個模式。方案是考卷自編的書架腳架方案（工作模式：耳高 1.2、書桌）。"""
from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Callable
from typing import cast

from playwright.sync_api import APIResponse, Browser, Page, Route, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_start_browser import _preview
from tests.engine.test_gui_search_start_ia02_browser import _data, _settings
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_now_saves_browser import _hold_puts, _settled, _stored

WORKING = (("front", "0.1", "1.2"), ("spacing", "1", "2"), ("listen", "0.9", "1.5"), ("angle", "50", "70"))
LISTENING = (("front", "0.5", "2"), ("spacing", "2", "3.79"), ("listen", "1.5", "3.5"), ("angle", "50", "70"))


def _ear(data_dir: Path) -> float:
    points = cast(list[Record], cast(Record, _stored(data_dir)["receiver_set"])["points"])
    primary, = [point for point in points if point["role"] == "primary"]
    return cast(list[float], primary["position_m"])[2]


def _shows(page: Page, name: str, spans: tuple[tuple[str, str, str], ...]) -> None:
    expect(on_tab(page, "#posture").get_by_role("button", name=name)).to_have_attribute("aria-pressed", "true")
    for field, low, high in spans:
        expect(page.locator(f"#{field}-low")).to_have_value(low)
        expect(page.locator(f"#{field}-high")).to_have_value(high)


def _press(page: Page, name: str) -> None:
    on_tab(page, "#posture").get_by_role("button", name=name).click()


def test_switching_back_before_the_save_returns_ends_on_the_last_pressed_mode(browser: Browser, tmp_path: Path) -> None:
    """高 3、三審：工作按聆聽，存檔回來前模式鈕灰掉、再按不到（快速切回、連按都不會跟存檔搶先後）；存好之後才收下一下，
    畫面、範圍、方案每一步都是同一個模式。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        for name in ("工作模式", "聆聽模式"):
            expect(on_tab(page, "#posture").get_by_role("button", name=name)).to_be_disabled()
        page.evaluate("() => document.querySelector('#posture [data-posture=working]').click()")
        held.pop().continue_()
        _settled(page)
        _shows(page, "聆聽模式", LISTENING)
        assert _ear(data_dir) == 1.05
        _press(page, "工作模式")
        _settled(page)
        _shows(page, "工作模式", WORKING)
        assert _ear(data_dir) == 1.2
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_range_typed_while_the_mode_saves_does_not_leave_the_others_on_the_old_mode(browser: Browser, tmp_path: Path) -> None:
    """高 4：工作切聆聽、存檔還在路上時把間距最寬改成 3——存好後整組照聆聽，不准耳高是聆聽、離喇叭還是工作的 0.9–1.5。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        on_tab(page, "#spacing-high").fill("3")
        held.pop().continue_()
        _settled(page)
        _shows(page, "聆聽模式", LISTENING)
        assert _ear(data_dir) == 1.05
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_old_read_arriving_after_the_mode_is_saved_does_not_bring_the_old_mode_back(browser: Browser, tmp_path: Path) -> None:
    """高 1：按聆聽、存檔途中按同一份「讀這份」；存好之後那個舊回覆（還是工作）才到——畫面要亮聆聽、範圍是聆聽的，跟存著的方案一樣。"""
    data_dir = _data(tmp_path)
    late: list[tuple[Route, APIResponse]] = []
    seen: list[str] = []

    def hold_read(route: Route) -> None:
        if not seen:  # 只扣第一次（「讀這份」那一次）；之後的重讀照常
            seen.append(route.request.url)
            late.append((route, route.fetch()))  # 這一刻的方案（還是工作）先拿到手，晚點才交回頁面
        else:
            route.continue_()

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        page.route(f"**/api/search-jobs/schemes/{NAME}", hold_read)
        page.evaluate("() => document.getElementById('load-scheme').click()")
        for _ in range(100):
            if late:
                break
            page.wait_for_timeout(50)
        assert late, "沒有扣到「讀這份」那一次讀檔"
        saves = page.evaluate("window.searchSaveCount()")
        held.pop().continue_()
        page.wait_for_function("saves => window.searchSaveCount() > saves", arg=saves)  # 存好了，讀檔還扣著
        route, response = late.pop()
        route.fulfill(response=response)
        _settled(page)  # 模式那一下等讀檔落定才換範圍：讀檔放了才會做完
        _shows(page, "聆聽模式", LISTENING)
        assert _ear(data_dir) == 1.05
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_mode_pressed_while_the_start_waits_does_not_split_the_run_from_its_scheme(browser: Browser, tmp_path: Path) -> None:
    """高 2：按聆聽（存檔延遲）、按開跑、再按工作——開跑那一段模式鈕灰掉不收；開跑那一份方案的耳高要跟送出去的設定一樣。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_have_text("等右欄改的存好…")
        expect(on_tab(page, "#posture").get_by_role("button", name="工作模式")).to_be_disabled()  # 開跑那一段模式鈕不收
        page.evaluate("() => document.querySelector('#posture [data-posture=working]').click()")
        held.pop().continue_()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        _settled(page)
        assert len(launcher.launched) == 1
        job, = (data_dir / "search-jobs").iterdir()
        copied = cast(Record, json.loads((job / "scheme.json").read_text(encoding="utf-8")))
        points = cast(list[Record], cast(Record, copied["receiver_set"])["points"])
        primary, = [point for point in points if point["role"] == "primary"]
        layout = cast(Record, _settings(data_dir)["layout"])
        assert cast(list[float], primary["position_m"])[2] == layout["ear_height_m"]
        _clean(page, watched.page_errors + watched.console_errors)


def _edit(data_dir: Path, change: Callable[[Record], object]) -> None:
    path = data_dir / "schemes" / f"{NAME}.json"
    document = cast(Record, json.loads(path.read_text(encoding="utf-8")))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")


def test_a_shallow_room_pulls_the_front_wall_range_in_so_the_seat_still_fits(browser: Browser, tmp_path: Path) -> None:
    """中 10、11：房深 3.5 m、主位離前牆 2.5 m，套聆聽：不准裁成離喇叭 1.5–1（倒過來）或 1.5–1.5（一個點）；
    離前牆最遠往前收，讓離喇叭最近的 1.5 m 放得下，畫面不紅、開跑鈕能按。"""
    data_dir = _data(tmp_path)

    def shallow(document: Record) -> None:
        cast(Record, cast(Record, document["scene"])["room_m"])["Lx"] = 3.5
        for point in cast(list[Record], cast(Record, document["receiver_set"])["points"]):
            position = cast(list[float], point["position_m"])
            position[0] -= 0.7

    _edit(data_dir, shallow)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#ss-room-size")).to_have_text("3.5 × 4 × 3 m")  # 房間尺寸寫在圖底下（老闆 12-05）
        _press(page, "聆聽模式")
        _shows(page, "聆聽模式", (("front", "0.5", "1.9"), ("listen", "1.5", "1.6")))
        expect(page.locator("#range-message")).to_have_text("")
        expect(page.locator("#start")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_leaving_a_mode_drops_its_angle_and_ranges_follow_where_things_are_again(browser: Browser, tmp_path: Path) -> None:
    """中 8：耳高改成 1.1，認不出模式——模式的夾角 50–70 不准還當硬限制送出；距離回到照現在位置前後 0.5 m。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        on_tab(page, "#ear-height").fill("1.1")
        on_tab(page, "#ear-height").press("Tab")
        page.wait_for_function("window.searchFacts()?.primary_m?.[2] === 1.1")
        expect(page.locator("#posture button[aria-pressed=true]")).to_have_count(0)
        for field, low, high in (("front", "0.5", "1.5"), ("spacing", "0.7", "1.7"), ("listen", "1.7", "2.7"), ("angle", "", "")):
            expect(page.locator(f"#{field}-low")).to_have_value(low)
            expect(page.locator(f"#{field}-high")).to_have_value(high)
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_scheme_without_a_speaker_type_keeps_the_representative_cabinet_inside_the_side_walls(browser: Browser, tmp_path: Path) -> None:
    """中 13：方案沒存喇叭類型，搜尋照代表箱體——間距最遠填到整個房寬 4，要當場紅（兩支箱體會出側牆），不准當箱寬 0 放行。"""
    data_dir = _data(tmp_path)
    _edit(data_dir, lambda document: document.pop("speaker_setup"))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cabinet-width")).not_to_have_value("")
        on_tab(page, "#spacing-high").fill("4")
        expect(page.locator("#spacing-high")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("兩支喇叭超出側牆")
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_mode_ranges_do_not_need_the_advanced_parameter_list(browser: Browser, tmp_path: Path) -> None:
    """中 15：進階參數清單讀不到（503），按聆聽照樣換成聆聽的範圍，不准方案已經是聆聽、範圍還留在工作。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.route("**/api/params", lambda route: route.fulfill(status=503, json={"error": "暫停"}))
        page.reload()
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        _shows(page, "工作模式", WORKING)
        _press(page, "聆聽模式")
        _shows(page, "聆聽模式", LISTENING)
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "503" not in error])


def test_a_mode_still_saving_on_one_room_does_not_press_a_button_on_another(browser: Browser, tmp_path: Path) -> None:
    """複審新高 1：甲按聆聽、存檔還在路上時改讀乙，乙的模式鈕也灰著；硬按乙亮著的工作不准被當成要換模式、把乙自己改寬的書桌換回預設。"""
    data_dir = _data(tmp_path)
    other = f"{NAME}-b"
    document = _stored(data_dir) | {"scheme_id": other}
    desk, = cast(list[Record], document["furniture"])
    desk["width_m"] = 1.73
    (data_dir / "schemes" / f"{other}.json").write_text(json.dumps(document), encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", other)
        page.wait_for_function("name => window.searchSchemeName() === name", arg=other)
        _shows(page, "工作模式", WORKING)
        expect(on_tab(page, "#posture").get_by_role("button", name="工作模式")).to_be_disabled()  # 甲還在存：一次只收一下
        page.evaluate("() => document.querySelector('#posture [data-posture=working]').click()")
        held.pop().continue_()
        _settled(page)
        assert _ear(data_dir) == 1.05
        stored = cast(Record, json.loads((data_dir / "schemes" / f"{other}.json").read_text(encoding="utf-8")))
        assert cast(list[Record], stored["furniture"])[0]["width_m"] == 1.73
        _clean(page, watched.page_errors + watched.console_errors)


def test_coming_back_into_a_mode_by_ear_height_keeps_the_ranges_typed_by_hand(browser: Browser, tmp_path: Path) -> None:
    """複審新中 2：手改間距最寬 1.8，耳高改 1.1（離開模式）再改回 1.2（又是工作）——沒按模式鈕，手改的 1.8 要留著。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        on_tab(page, "#spacing-high").fill("1.8")
        for ear in ("1.1", "1.2"):
            on_tab(page, "#ear-height").fill(ear)
            on_tab(page, "#ear-height").press("Tab")
            page.wait_for_function(f"window.searchFacts()?.primary_m?.[2] === {ear}")
            _settled(page)
        expect(on_tab(page, "#posture").get_by_role("button", name="工作模式")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#spacing-high")).to_have_value("1.8")
        expect(page.locator("#angle-low")).to_have_value("50")  # 夾角沒手改過：回到模式就帶回模式的（三審中）
        expect(page.locator("#angle-high")).to_have_value("70")
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_mode_saved_while_a_read_was_on_the_way_still_brings_its_ranges(browser: Browser, tmp_path: Path) -> None:
    """四審高 1：工作模式手改間距最寬 1.8；按聆聽（存檔扣住）、再按「讀這份」（讀檔也扣住）；先放存檔、再放讀檔——
    存著的是聆聽，範圍要整組換成聆聽的，不准耳高聆聽、距離還是工作的。"""
    data_dir = _data(tmp_path)
    late: list[tuple[Route, APIResponse]] = []
    seen: list[str] = []

    def hold_read(route: Route) -> None:
        if not seen:
            seen.append(route.request.url)
            late.append((route, route.fetch()))
        else:
            route.continue_()

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        on_tab(page, "#spacing-high").fill("1.8")
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        page.route(f"**/api/search-jobs/schemes/{NAME}", hold_read)
        page.evaluate("() => document.getElementById('load-scheme').click()")
        for _ in range(100):
            if late:
                break
            page.wait_for_timeout(50)
        assert late, "沒有扣到「讀這份」那一次讀檔"
        saves = page.evaluate("window.searchSaveCount()")
        held.pop().continue_()
        page.wait_for_function("saves => window.searchSaveCount() > saves", arg=saves)  # 存好了，讀檔還扣著
        route, response = late.pop()
        route.fulfill(response=response)
        _settled(page)  # 模式那一下等讀檔落定才換範圍：讀檔放了才會做完
        _shows(page, "聆聽模式", LISTENING)
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_back_wall_check_uses_the_stored_front_distance_not_the_rounded_one(browser: Browser, tmp_path: Path) -> None:
    """四審高 2：房深 6.007、喇叭離前牆 1.006（格子顯示 1.01）；主位離喇叭填 5 還在房間裡（最多 5.001），
    不准拿顯示的 1.01 算成只剩 4.997 而不存。"""
    data_dir = _data(tmp_path)

    def deeper(document: Record) -> None:
        cast(Record, cast(Record, document["scene"])["room_m"])["Lx"] = 6.007
        for speaker in cast(dict[str, Record], document["speakers"]).values():
            speaker["x"] = cast(float, speaker["x"]) + 0.006
        points = cast(list[Record], cast(Record, document["receiver_set"])["points"])
        primary, = [point for point in points if point["role"] == "primary"]
        for point in points:
            if point["role"] == "surrounding":  # 周圍點放到主位前面，主位貼後牆時它還在房裡
                position, centre = cast(list[float], point["position_m"]), cast(list[float], primary["position_m"])
                position[0] = 2 * centre[0] - position[0]

    _edit(data_dir, deeper)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1.01")
        on_tab(page, "#now-listen").fill("5")
        on_tab(page, "#now-listen").press("Tab")
        expect(page.locator("#now-listen")).not_to_have_attribute("aria-invalid", "true")
        page.wait_for_function("Math.abs(window.searchFacts()?.now?.listening_distance_m - 5) < 1e-6")
        _settled(page)
        _clean(page, watched.page_errors + watched.console_errors)


def _preview_layout(page: Page) -> Record:
    _preview(page)
    expect(on_tab(page, "#preview-block")).to_be_visible()
    return cast(Record, cast(Record, json.loads(cast(str, page.locator("#preview-json").text_content())))["layout"])


def _wait_for(page: Page, found: list[object]) -> None:
    for _ in range(200):
        if found:
            return
        page.wait_for_timeout(50)
    raise AssertionError("沒有扣到要扣的那一個請求")


def test_an_older_read_that_lands_after_a_newer_one_is_dropped(browser: Browser, tmp_path: Path) -> None:
    """五審高 1：工作切聆聽；存進去之前按「讀這份」（扣住，回的是工作）；方案存進去、回覆扣住；再按一次「讀這份」（聆聽，先放），
    再放舊的工作回覆；手改間距最寬 1.8，放存檔回覆——方案耳高 1.05，檢查送出的離喇叭不准是工作的 0.9–1.5。"""
    data_dir = _data(tmp_path)
    reads: list[tuple[Route, APIResponse]] = []
    puts: list[Route] = []
    seen: list[str] = []

    def hold(route: Route) -> None:
        if route.request.method == "PUT" and not seen:
            seen.append(route.request.url)
            puts.append(route)
        else:
            route.continue_()

    def hold_read(route: Route) -> None:
        if len(seen) == 1:  # 只扣模式存檔扣住之後的第一次「讀這份」
            seen.append(route.request.url)
            reads.append((route, route.fetch()))
        else:
            route.continue_()

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        page.route(lambda path: path.endswith(f"/api/schemes/{NAME}"), hold)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        page.route(f"**/api/search-jobs/schemes/{NAME}", hold_read)
        page.evaluate("() => document.getElementById('load-scheme').click()")
        _wait_for(page, cast(list[object], reads))
        put = puts.pop()
        stored = put.fetch()  # 方案存進去了，回覆先不交給頁面
        assert _ear(data_dir) == 1.05
        page.evaluate("() => document.getElementById('load-scheme').click()")
        page.wait_for_function("window.searchFacts()?.posture === 'listening'")
        route, response = reads.pop()
        route.fulfill(response=response)
        page.wait_for_timeout(300)
        expect(on_tab(page, "#form-block")).to_be_visible()
        on_tab(page, "#spacing-high").fill("1.8")
        put.fulfill(response=stored)
        _settled(page)
        _shows(page, "聆聽模式", LISTENING)
        layout = _preview_layout(page)
        assert layout["ear_height_m"] == 1.05
        assert layout["listening_distance_m"] == {"low": 1.5, "high": 3.5}
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_seat_that_could_not_be_saved_stops_the_check_from_sending_unsaved_numbers(browser: Browser, tmp_path: Path) -> None:
    """五審高 2：房深 6.003、喇叭離前牆 1.004（顯示 1）；離喇叭填 5（只放得下 4.999）紅框沒存，再把耳高填 1.05——
    也沒存（同一組有紅框）。「只檢查設定」不准拿沒存的耳高 1.05 去檢查、報通過；方案還是 1.2。"""
    data_dir = _data(tmp_path)

    def deeper(document: Record) -> None:
        cast(Record, cast(Record, document["scene"])["room_m"])["Lx"] = 6.003
        for speaker in cast(dict[str, Record], document["speakers"]).values():
            speaker["x"] = cast(float, speaker["x"]) + 0.004

    _edit(data_dir, deeper)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        on_tab(page, "#now-listen").fill("5")
        on_tab(page, "#now-listen").press("Tab")
        expect(page.locator("#now-listen")).to_have_attribute("aria-invalid", "true")
        on_tab(page, "#ear-height").fill("1.05")
        on_tab(page, "#ear-height").press("Tab")
        _settled(page)
        _preview(page)
        expect(page.locator("#form-message")).to_contain_text("還沒存")
        expect(page.locator("#preview-block")).to_be_hidden()
        expect(page.locator("#start")).to_be_disabled()  # 紅框在：橘鈕本來就不能按
        assert not (data_dir / "search-jobs").exists() or not any((data_dir / "search-jobs").iterdir())
        assert _ear(data_dir) == 1.2
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_mode_press_that_failed_to_save_does_not_come_back_later(browser: Browser, tmp_path: Path) -> None:
    """五審高 3：耳高存成 1.1（不是哪個模式）；按工作模式，存檔回 503；之後手填間距最寬 1.8、耳高改回 1.2（又是工作）——
    失敗的那一下不准再被套用：檢查送出的間距最寬是 1.8，不是工作的 2。"""
    data_dir = _data(tmp_path)
    failed: list[str] = []

    def fail_once(route: Route) -> None:
        if route.request.method == "PUT" and not failed:
            failed.append(route.request.url)
            route.fulfill(status=503, json={"error": "暫停"})
        else:
            route.continue_()

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        on_tab(page, "#ear-height").fill("1.1")
        on_tab(page, "#ear-height").press("Tab")
        page.wait_for_function("window.searchFacts()?.primary_m?.[2] === 1.1")
        _settled(page)
        page.route(lambda path: path.endswith(f"/api/schemes/{NAME}"), fail_once)
        _press(page, "工作模式")
        _settled(page)
        assert failed
        expect(on_tab(page, "#posture").get_by_role("button", name="工作模式")).to_be_enabled()
        on_tab(page, "#spacing-high").fill("1.8")
        on_tab(page, "#ear-height").fill("1.2")
        on_tab(page, "#ear-height").press("Tab")
        page.wait_for_function("window.searchFacts()?.posture === 'working'")
        _settled(page)
        expect(page.locator("#spacing-high")).to_have_value("1.8")
        assert cast(Record, _preview_layout(page)["spacing_m"])["high"] == 1.8
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "503" not in error])


def test_coming_back_to_a_room_after_its_mode_saved_elsewhere_keeps_what_is_typed_next(browser: Browser, tmp_path: Path) -> None:
    """五審高 4：甲（工作）有一場聆聽的搜尋；甲按聆聽、存檔扣住時改讀乙，放存檔；再讀甲，自動帶入那一場（聆聽），
    手填間距最寬 2.8、現在間距改 1.3（存檔、重讀）——不准被蓋回聆聽的 3.79。"""
    data_dir = _data(tmp_path)
    other = f"{NAME}-b"
    (data_dir / "schemes" / f"{other}.json").write_text(json.dumps(_stored(data_dir) | {"scheme_id": other}), encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        _press(page, "聆聽模式")
        _settled(page)
        _shows(page, "聆聽模式", LISTENING)
        _preview(page)
        expect(on_tab(page, "#preview-block")).to_be_visible()
        listening = cast(Record, json.loads(cast(str, page.locator("#preview-json").text_content())))
        _press(page, "工作模式")
        _settled(page)
        _shows(page, "工作模式", WORKING)
        earlier = {"searches": [{"search_id": "s-1", "created_at": 1764500000.0, "scheme_id": NAME, "stage_one": False,
                                 "settings": listening}], "skipped": []}
        page.route("**/api/search-jobs/previous", lambda route: route.fulfill(json=earlier))
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", other)
        page.wait_for_function("name => window.searchSchemeName() === name", arg=other)
        held.pop().continue_()
        _settled(page)
        assert _ear(data_dir) == 1.05
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", NAME)
        page.wait_for_function("name => window.searchSchemeName() === name", arg=NAME)
        expect(page.locator("#previous-message")).to_contain_text("同一份方案")
        _shows(page, "聆聽模式", LISTENING)
        on_tab(page, "#spacing-high").fill("2.8")
        on_tab(page, "#now-spacing").fill("1.3")
        on_tab(page, "#now-spacing").press("Tab")
        page.wait_for_function("Math.abs(window.searchFacts()?.now?.spacing_m - 1.3) < 1e-6")
        _settled(page)
        expect(page.locator("#spacing-high")).to_have_value("2.8")
        assert cast(Record, _preview_layout(page)["spacing_m"])["high"] == 2.8
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_start_waiting_for_a_mode_save_is_dropped_when_another_room_is_read(browser: Browser, tmp_path: Path) -> None:
    """六審高 1：甲按聆聽（存檔扣住）、按開跑（等存檔），改讀乙（乙的讀檔也扣住）；先放存檔、再放乙——
    這一下開跑是甲的：換到乙就作廢，不准拿甲的表單開在乙上。"""
    data_dir = _data(tmp_path)
    other = f"{NAME}-b"
    (data_dir / "schemes" / f"{other}.json").write_text(json.dumps(_stored(data_dir) | {"scheme_id": other}), encoding="utf-8")
    launcher = FakeLauncher()
    reads: list[tuple[Route, APIResponse]] = []
    seen: list[str] = []

    def hold_first(route: Route) -> None:
        if not seen:
            seen.append(route.request.url)
            reads.append((route, route.fetch()))
        else:
            route.continue_()

    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_have_text("等右欄改的存好…")
        page.route(f"**/api/search-jobs/schemes/{other}", hold_first)
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", other)
        _wait_for(page, cast(list[object], reads))
        saves = page.evaluate("window.searchSaveCount()")
        held.pop().continue_()
        page.wait_for_function("saves => window.searchSaveCount() > saves", arg=saves)
        route, response = reads.pop()
        route.fulfill(response=response)
        page.wait_for_function("name => window.searchSchemeName() === name", arg=other)
        _settled(page)
        expect(page.locator("#start-message")).to_contain_text("換讀了別份方案")
        assert launcher.launched == []
        assert _ear(data_dir) == 1.05
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_old_read_left_hanging_does_not_hold_the_buttons_once_the_newest_read_is_in(browser: Browser, tmp_path: Path) -> None:
    """六審高 4：按聆聽（存檔扣住）、按「讀這份」（舊回覆一直扣著）、放存檔、再按一次「讀這份」讀完——
    最新那一次讀完就能操作：模式鈕恢復、排隊的存檔做完，不等那個被取代、還掛著的舊讀檔。"""
    data_dir = _data(tmp_path)
    late: list[tuple[Route, APIResponse]] = []
    seen: list[str] = []

    def hold_read(route: Route) -> None:
        if not seen:
            seen.append(route.request.url)
            late.append((route, route.fetch()))
        else:
            route.continue_()

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _shows(page, "工作模式", WORKING)
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            _press(page, "聆聽模式")
        page.route(f"**/api/search-jobs/schemes/{NAME}", hold_read)
        page.evaluate("() => document.getElementById('load-scheme').click()")
        _wait_for(page, cast(list[object], late))
        saves = page.evaluate("window.searchSaveCount()")
        held.pop().continue_()
        page.wait_for_function("saves => window.searchSaveCount() > saves", arg=saves)
        page.evaluate("() => document.getElementById('load-scheme').click()")
        _settled(page)
        _shows(page, "聆聽模式", LISTENING)
        expect(on_tab(page, "#posture").get_by_role("button", name="工作模式")).to_be_enabled()
        route, response = late.pop()
        route.fulfill(response=response)  # 舊的最後才回來：丟掉，畫面不動
        page.wait_for_timeout(300)
        _shows(page, "聆聽模式", LISTENING)
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_cloud_edit_made_while_the_page_rereads_the_room_is_still_saved(browser: Browser, tmp_path: Path) -> None:
    """雲端 verify 抓到的不穩（天雲兩格接著改）：厚度存好、頁面重讀方案還沒回來時改下緣離天花——那一下不准因為
    「正在讀、還不知道是哪一份」被丟掉；存回正在看的這一份。"""
    data_dir = _data(tmp_path)
    reads: list[Route] = []

    def cloud() -> Record:
        furniture = cast(list[Record], _stored(data_dir).get("furniture") or [])
        item, = [entry for entry in furniture if entry["kind"] == "ceiling_cloud"]
        return item

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        _settled(page)
        seen: list[str] = []

        def hold_first(route: Route) -> None:
            if not seen:
                seen.append(route.request.url)
                reads.append(route)
            else:
                route.continue_()

        page.route(f"**/api/search-jobs/schemes/{NAME}", hold_first)
        on_tab(page, "#cloud-thick").fill("8")
        on_tab(page, "#cloud-thick").dispatch_event("change")
        _wait_for(page, cast(list[object], reads))  # 厚度存好了，重讀方案扣在路上
        on_tab(page, "#cloud-gap").fill("25")
        on_tab(page, "#cloud-gap").dispatch_event("change")
        reads.pop().continue_()
        _settled(page)
        placement = cast(Record, cloud()["placement"])
        assert cloud()["height_m"] == 0.08
        assert abs(cast(list[float], placement["bottom_center_m"])[2] - 2.75) < 1e-9
        _clean(page, watched.page_errors + watched.console_errors)
