"""02 右欄分頁與自訂模式（老闆 12-05：01–04 同一套版面；02 也用 01 自訂模式那一組範圍）。

右欄頂上一排方格（擺位、天雲、家具、進階），一次只露一項；「進階」就是原本的 details#more（亮著＝打開）；
房間尺寸寫在平面圖底下，不在頂列那顆鈕上。01 開了自訂模式（瀏覽器記的 custom-mode:<方案名>），02 的範圍照那一組、
模式鈕亮「自訂模式」；按工作模式就關掉它（01 回去也看得到關了），再按自訂模式又照那一組。方案是考卷自編的書架腳架方案（工作模式）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_nav_running_browser import NAME as RUN_A, OTHER as RUN_B, _answer, _data as _run_data, _running
from tests.engine.test_gui_search_cloud_late_browser import _until
from tests.engine.test_gui_search_jobs import NAME, _body
from tests.engine.test_gui_search_start_ia02_browser import _data
from tests.engine.test_gui_search_start_now_saves_browser import _settled
from tests.engine.test_gui_search_start_posture_previous_browser import _load_scheme, _previous

CUSTOM = {"front_distance_m": {"low": 0.3, "high": 0.9}, "spacing_m": {"low": 1.4, "high": 2.2},
          "listening_distance_m": {"low": 1.6, "high": 2.4}, "base_angle_deg": {"low": 25, "high": 70}}
CUSTOM_FIELDS = (("front", "0.3", "0.9"), ("spacing", "1.4", "2.2"), ("listen", "1.6", "2.4"), ("angle", "25", "70"))
WORKING = (("front", "0.1", "1.2"), ("spacing", "1", "2"), ("listen", "0.9", "1.5"), ("angle", "50", "70"))


def _tab(page: Page) -> str | None:
    return page.locator(".ss-panel").get_attribute("data-tab")


def _ranges(page: Page, spans: tuple[tuple[str, str, str], ...]) -> None:
    for field, low, high in spans:
        expect(page.locator(f"#{field}-low")).to_have_value(low)
        expect(page.locator(f"#{field}-high")).to_have_value(high)


def _pressed(page: Page, posture: str) -> None:
    for button in ("working", "listening", "custom"):
        expect(page.locator(f"#posture [data-posture={button}]")).to_have_attribute("aria-pressed", str(button == posture).lower())


def _stored_custom(page: Page) -> object:
    return page.evaluate(f"() => JSON.parse(localStorage.getItem('custom-mode:{NAME}') || 'null')")


def test_the_right_column_shows_one_tab_at_a_time(browser: Browser, tmp_path: Path) -> None:
    """抓右欄又一路長下去（分頁沒藏別項）、進階打開了分頁沒跟著亮、收起來沒回擺位、＋ 禁區加了看不到那幾格、尺寸還寫在頂列。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#ss-tabs")).to_be_visible()
        assert _tab(page) == "place"
        expect(page.locator("#front-low")).to_be_visible()
        for hidden in ("#cloud-on", "#furniture-list", "#axis-offset"):
            expect(page.locator(hidden)).to_be_hidden()
        page.click("#ss-tab-cloud")
        expect(page.locator("#cloud-on")).to_be_visible()
        expect(page.locator("#front-low")).to_be_hidden()
        expect(page.locator("#ss-tab-cloud")).to_have_attribute("aria-pressed", "true")
        page.click("#ss-tab-furniture")
        expect(page.locator("#furniture-back")).to_be_visible()
        expect(page.locator("#cloud-on")).to_be_hidden()
        page.click("#ss-tab-more")
        expect(page.locator("#more")).to_have_attribute("open", "")
        expect(page.locator("#axis-offset")).to_be_visible()
        page.click("#ss-tab-place")  # 換走就收起來
        expect(page.locator("#more")).not_to_have_attribute("open", "")
        page.locator("#more").evaluate("details => { details.open = true; }")  # 別處打開進階（欄位填錯）→ 換到進階
        expect(page.locator("#ss-tab-more")).to_have_attribute("aria-pressed", "true")
        page.locator("#more").evaluate("details => { details.open = false; }")
        expect(page.locator("#ss-tab-place")).to_have_attribute("aria-pressed", "true")
        page.click("#add-keep-out")
        expect(page.locator("#keep-out .box-row")).to_have_count(1)
        expect(page.locator("#keep-out .box-row input").first).to_be_visible()
        expect(page.locator("#ss-room-size")).to_have_text("6 × 4 × 3 m")
        expect(page.locator("#source-chip")).not_to_contain_text("×")
        _clean(page, watched.page_errors + watched.console_errors)


def test_02_follows_the_custom_ranges_set_on_01(browser: Browser, tmp_path: Path) -> None:
    """抓 02 不照 01 自訂模式那一組、按工作模式沒把自訂關掉（回 01 還亮著）、再按自訂模式沒換回那一組。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _pressed(page, "working")
        _ranges(page, WORKING)
        page.evaluate(f"value => localStorage.setItem('custom-mode:{NAME}', value)", json.dumps({"on": True, "ranges": CUSTOM}))
        page.reload()
        _settled(page)
        _pressed(page, "custom")
        _ranges(page, CUSTOM_FIELDS)
        page.click("#posture [data-posture=working]")  # 亮著的是自訂：按工作模式＝不用那一組了，範圍放回工作模式
        _pressed(page, "working")
        _ranges(page, WORKING)
        assert _stored_custom(page) == {"on": False, "ranges": CUSTOM}
        page.click("#posture [data-posture=custom]")
        _pressed(page, "custom")
        _ranges(page, CUSTOM_FIELDS)
        assert _stored_custom(page) == {"on": True, "ranges": CUSTOM}
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_half_filled_custom_set_is_not_used(browser: Browser, tmp_path: Path) -> None:
    """抓 01 那一組缺格（還沒填好）時 02 照半套範圍放：缺格就照現在的模式，按自訂模式講要回 01 補齊。"""
    broken = {**CUSTOM, "spacing_m": {"low": 2.2, "high": 1.4}}
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.evaluate(f"value => localStorage.setItem('custom-mode:{NAME}', value)", json.dumps({"on": True, "ranges": broken}))
        page.reload()
        _settled(page)
        _pressed(page, "working")
        _ranges(page, WORKING)
        page.click("#posture [data-posture=custom]")
        expect(page.locator("#range-message")).to_contain_text("回 01")
        _pressed(page, "working")
        _ranges(page, WORKING)
        _clean(page, watched.page_errors + watched.console_errors)


def _custom_on(page: Page, ranges: object = CUSTOM) -> None:
    page.evaluate(f"value => localStorage.setItem('custom-mode:{NAME}', value)", json.dumps({"on": True, "ranges": ranges}))


def test_custom_ranges_win_over_a_previous_search(browser: Browser, tmp_path: Path) -> None:
    """抓同一份方案搜過一場時，亮著自訂模式、格子卻是那一場的範圍（Fable 審 #1683 第 1 條）。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        _custom_on(page)
        page.route("**/api/search-jobs/previous", lambda route: route.fulfill(json=_previous(_body(), stage_one=False)))
        _load_scheme(page)
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        _pressed(page, "custom")
        _ranges(page, CUSTOM_FIELDS)
        expect(page.locator("#previous-message")).to_contain_text("自訂模式")
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_failed_mode_save_keeps_custom_on(browser: Browser, tmp_path: Path) -> None:
    """抓按聆聽模式存不成，自訂卻先被關掉、亮工作模式、格子還是自訂那一組（Fable 審 #1683 第 2 條）：存不成什麼都不換。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _custom_on(page)
        page.reload()
        _settled(page)
        _pressed(page, "custom")
        page.route("**/api/input-edit", lambda route: route.fulfill(status=500, json={"error": "考卷故意存不成"}))
        page.click("#posture [data-posture=listening]")
        expect(page.locator("#now-message")).to_contain_text("考卷故意存不成")
        _settled(page)
        _pressed(page, "custom")
        _ranges(page, CUSTOM_FIELDS)
        assert _stored_custom(page) == {"on": True, "ranges": CUSTOM}
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "500" not in error])


def test_a_problem_in_a_hidden_tab_is_shown(browser: Browser, tmp_path: Path) -> None:
    """抓錯的那一格在沒亮的分頁裡，按檢查只講一句、格子看不到；範圍超出房間時橘鈕灰掉、原因藏在別格（Fable 審 #1683 第 3 條）。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        page.fill("#front-low", "")
        page.fill("#front-high", "")
        page.click("#ss-tab-more")
        page.click("#preview")
        expect(page.locator("#ss-tab-place")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#front-low")).to_be_visible()
        page.fill("#front-low", "0.5")
        page.fill("#front-high", "99")
        page.locator("#front-high").press("Tab")
        expect(page.locator("#range-message")).not_to_be_empty()
        page.click("#ss-tab-furniture")
        expect(page.locator("#ss-tab-place")).to_have_attribute("data-bad", "")
        expect(page.locator("#ss-tab-furniture")).not_to_have_attribute("data-bad", "")
        page.click("#ss-tab-place")
        page.fill("#front-high", "1")
        page.locator("#front-high").press("Tab")
        expect(page.locator("#ss-tab-place")).not_to_have_attribute("data-bad", "")
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "400" not in error])


def _hold_first_get(page: Page, name: str) -> list[Route]:
    held: list[Route] = []
    seen = False

    def hold(route: Route) -> None:
        nonlocal seen
        if route.request.method == "GET" and not seen:
            seen = True
            held.append(route)
        else:
            route.continue_()

    page.route(f"**/api/schemes/{name}", hold)
    return held


def test_posture_buttons_wait_until_initial_scheme_loads(browser: Browser, tmp_path: Path) -> None:
    """#2050：初次載入方案文件尚未回來時，會寫方案的工作／聆聽鈕必須停用、自訂鈕可按；放行後自動啟用並可送出。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _custom_on(page)
        held = _hold_first_get(page, NAME)
        input_edits: list[str] = []

        def fail_edit(route: Route) -> None:
            input_edits.append(route.request.url)
            route.fulfill(status=500, json={"error": "考卷故意存不成"})

        page.route("**/api/input-edit", fail_edit)
        try:
            page.reload()
            expect(page.locator("#form-block")).to_be_visible()
            _until(page, held)
            assert len(held) == 1
            expect(page.locator("#posture [data-posture=working]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=listening]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=custom]")).to_be_enabled()
        finally:
            while held:
                held.pop().continue_()
        expect(page.locator("#posture [data-posture=working]")).to_be_enabled()
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        page.click("#posture [data-posture=listening]")
        expect(page.locator("#now-message")).to_contain_text("考卷故意存不成")
        assert len(input_edits) == 1
        _settled(page)
        _pressed(page, "custom")
        _ranges(page, CUSTOM_FIELDS)
        assert _stored_custom(page) == {"on": True, "ranges": CUSTOM}
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "500" not in error])


def test_posture_buttons_disable_while_switching_schemes(browser: Browser, tmp_path: Path) -> None:
    """#2050：從方案 A 切到方案 B、方案 B 文件尚未回來（stale）時，工作／聆聽鈕先停用；回來後才啟用。"""
    other = f"{NAME}-b"
    data_dir = _data(tmp_path)
    source = json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    (data_dir / "schemes" / f"{other}.json").write_text(json.dumps(source | {"scheme_id": other}), encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=NAME)
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        held = _hold_first_get(page, other)
        try:
            page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", other)
            page.wait_for_function("name => window.searchSchemeName() === name", arg=other)
            expect(page.locator("#form-block")).to_be_visible()
            _until(page, held)
            assert len(held) == 1
            expect(page.locator("#posture [data-posture=working]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=listening]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=custom]")).to_be_enabled()
        finally:
            while held:
                held.pop().continue_()
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=other)
        expect(page.locator("#posture [data-posture=working]")).to_be_enabled()
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_initial_scheme_read_failure_keeps_posture_buttons_clickable_with_message(browser: Browser, tmp_path: Path) -> None:
    """#2050 方案 A：初次載入方案文件失敗（documentNow 為 null 且 readProblem 非空）時，按鈕不誤停用，按下顯示讀不到。"""
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start", fake_clock=True) as watched:
        page = watched.page
        input_edits: list[str] = []

        def abort_edit(route: Route) -> None:
            input_edits.append(route.request.url)
            route.abort()

        page.route(f"**/api/schemes/{NAME}", lambda route: route.fulfill(status=503, json={"error": "考卷：初次讀不到"}))
        page.route("**/api/input-edit", abort_edit)
        _load_scheme(page)
        expect(page.locator("#speaker-kind-message")).to_have_text("方案讀不到：考卷：初次讀不到")
        listening = page.locator("#posture [data-posture=listening]")
        expect(listening).to_be_enabled()
        listening.click()
        expect(page.locator("#now-message")).to_have_text("方案讀不到：考卷：初次讀不到；請再按「讀這份」")
        assert input_edits == []
        _settled(page)
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "503" not in error])


def _switch_to(page: Page, name: str) -> None:
    page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", name)


def _hold_first_n_gets(page: Page, name: str, count: int) -> list[Route]:
    held: list[Route] = []
    seen = 0

    def hold(route: Route) -> None:
        nonlocal seen
        if route.request.method == "GET" and seen < count:
            seen += 1
            held.append(route)
        else:
            route.continue_()

    page.route(f"**/api/schemes/{name}", hold)
    return held


def _wait_count(page: Page, found: list[Route], count: int) -> None:
    for _ in range(400):
        if len(found) >= count:
            return
        page.wait_for_timeout(25)
    raise AssertionError(f"等不到 {count} 個請求，只收到 {len(found)} 個")


def test_unlocking_a_running_scheme_keeps_posture_buttons_disabled_until_next_scheme_loads(browser: Browser, tmp_path: Path) -> None:
    """#2050 B1：A 正在搜擺位時切到 B 並扣住 B 的 GET，舊鎖解除後 B 的工作／聆聽與喇叭類型鈕仍必須停用，放行後才恢復。"""
    with _serve(_run_data(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        _answer(page, base, _running())
        page.goto(f"{base}/search-start?scheme={RUN_A}")
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=RUN_A)
        expect(page.locator("#ss-locked")).to_be_visible()
        held = _hold_first_get(page, RUN_B)
        input_edits: list[str] = []

        def abort_edit(route: Route) -> None:
            input_edits.append(route.request.url)
            route.abort()

        page.route("**/api/input-edit", abort_edit)
        try:
            _switch_to(page, RUN_B)
            expect(page.locator("#ss-locked")).to_have_count(0)
            expect(page.locator("#form-block")).to_be_visible()
            _until(page, held)
            assert len(held) == 1
            expect(page.locator("#posture [data-posture=working]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=listening]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=custom]")).to_be_enabled()
            expect(page.locator("#speaker-kind button").first).to_be_disabled()
            assert input_edits == []
        finally:
            while held:
                held.pop().continue_()
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=RUN_B)
        expect(page.locator("#posture [data-posture=working]")).to_be_enabled()
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        expect(page.locator("#speaker-kind button").first).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_switching_back_after_read_failure_waits_for_the_fresh_scheme_get(browser: Browser, tmp_path: Path) -> None:
    """#2050 B2：A 讀成 → B 讀失敗 503 → 切回 A 並扣住 A 的新 GET，工作／聆聽鈕必須停用且硬按也不得提早送出編輯。"""
    with _serve(_run_data(tmp_path), FakeLauncher()) as base, _open(browser, f"{base}/search-start?scheme={RUN_A}", fake_clock=True) as watched:
        page = watched.page
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=RUN_A)
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        input_edits: list[str] = []

        def abort_edit(route: Route) -> None:
            input_edits.append(route.request.url)
            route.abort()

        page.route("**/api/input-edit", abort_edit)
        page.route(f"**/api/schemes/{RUN_B}", lambda route: route.fulfill(status=503, json={"error": "考卷：B 讀取失敗"}))
        _switch_to(page, RUN_B)
        expect(page.locator("#speaker-kind-message")).to_have_text("方案讀不到：考卷：B 讀取失敗")
        page.click("#posture [data-posture=listening]")
        expect(page.locator("#now-message")).to_have_text("方案讀不到：考卷：B 讀取失敗；請再按「讀這份」")
        held = _hold_first_get(page, RUN_A)
        try:
            _switch_to(page, RUN_A)
            page.wait_for_function("name => window.searchSchemeName() === name", arg=RUN_A)
            expect(page.locator("#form-block")).to_be_visible()
            _until(page, held)
            assert len(held) == 1
            expect(page.locator("#posture [data-posture=working]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=listening]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=custom]")).to_be_enabled()
            page.dispatch_event("#posture [data-posture=listening]", "click")
            expect(page.locator("#now-message")).to_have_text("右欄還沒換成這一份方案，等一下再改")
            page.wait_for_function("!window.pendingSaves()")
            assert input_edits == []
        finally:
            while held:
                held.pop().continue_()
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=RUN_A)
        expect(page.locator("#posture [data-posture=working]")).to_be_enabled()
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        expect(page.locator("#speaker-kind-message")).to_have_text("")
        expect(page.locator("#now-message")).to_have_text("")
        expect(page.locator("#now-message")).not_to_have_class("ss-small notice")
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "503" not in error])


def test_out_of_order_scheme_reload_does_not_unlock_posture_buttons_early(browser: Browser, tmp_path: Path) -> None:
    """#2050 B2：同名重讀發出兩次 GET，舊回覆先回來時不得提前解鎖姿勢鈕，須等最新一次落定才恢復。"""
    with _serve(_run_data(tmp_path), FakeLauncher()) as base, _open(browser, f"{base}/search-start?scheme={RUN_A}", fake_clock=True) as watched:
        page = watched.page
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=RUN_A)
        held = _hold_first_n_gets(page, RUN_A, 2)
        try:
            page.evaluate("() => { window.loadSearchCloud(); window.loadSearchCloud(); }")
            _wait_count(page, held, 2)
            expect(page.locator("#posture [data-posture=working]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=listening]")).to_be_disabled()
            with page.expect_response(f"**/api/schemes/{RUN_A}") as old_done:
                held.pop(0).continue_()
            old_done.value.finished()
            page.wait_for_timeout(150)
            expect(page.locator("#posture [data-posture=working]")).to_be_disabled()
            expect(page.locator("#posture [data-posture=listening]")).to_be_disabled()
        finally:
            while held:
                held.pop().continue_()
        expect(page.locator("#posture [data-posture=working]")).to_be_enabled()
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize("target", ["retry", "switch"])
def test_successful_scheme_load_clears_stale_read_failure_messages(browser: Browser, tmp_path: Path, target: str) -> None:
    """#2050 B3：A 初載 503 並顯示兩行讀不到提示後，無論重試 A 成功或切換 B 成功，舊提示與錯誤樣式都必須清除。"""
    with _serve(_run_data(tmp_path), FakeLauncher()) as base, _open(browser, f"{base}/search-start", fake_clock=True) as watched:
        page = watched.page
        fail = True

        def maybe_fail(route: Route) -> None:
            if fail and route.request.method == "GET":
                route.fulfill(status=503, json={"error": "考卷：A 讀取失敗"})
            else:
                route.continue_()

        page.route(f"**/api/schemes/{RUN_A}", maybe_fail)
        _switch_to(page, RUN_A)
        expect(page.locator("#speaker-kind-message")).to_have_text("方案讀不到：考卷：A 讀取失敗")
        page.click("#posture [data-posture=listening]")
        expect(page.locator("#now-message")).to_have_text("方案讀不到：考卷：A 讀取失敗；請再按「讀這份」")
        expect(page.locator("#speaker-kind-message")).to_have_class("ss-small notice")
        expect(page.locator("#now-message")).to_have_class("ss-small notice")
        fail = False
        chosen = RUN_A if target == "retry" else RUN_B
        _switch_to(page, chosen)
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=chosen)
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        expect(page.locator("#speaker-kind-message")).to_have_text("")
        expect(page.locator("#now-message")).to_have_text("")
        expect(page.locator("#speaker-kind-message")).not_to_have_class("ss-small notice")
        expect(page.locator("#now-message")).not_to_have_class("ss-small notice")
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "503" not in error])


@pytest.mark.parametrize(("target", "control"), [("retry", "mount"), ("retry", "ear"), ("switch", "mount"), ("switch", "ear")])
def test_successful_scheme_load_clears_transient_wait_message(browser: Browser, tmp_path: Path, target: str, control: str) -> None:
    """#2050 R2：載入中操作仍可按的桌面鈕或耳高觸發 refuse() 等待提示後，放行 GET 讀成時提示與錯誤樣式必須清空。"""
    with _serve(_run_data(tmp_path), FakeLauncher()) as base, _open(browser, f"{base}/search-start", fake_clock=True) as watched:
        page = watched.page
        fail = True

        def maybe_fail(route: Route) -> None:
            if fail and route.request.method == "GET":
                route.fulfill(status=503, json={"error": "考卷：A 讀取失敗"})
            else:
                route.continue_()

        page.route(f"**/api/schemes/{RUN_A}", maybe_fail)
        _switch_to(page, RUN_A)
        expect(page.locator("#speaker-kind-message")).to_have_text("方案讀不到：考卷：A 讀取失敗")
        page.click("#posture [data-posture=listening]")
        expect(page.locator("#now-message")).to_have_text("方案讀不到：考卷：A 讀取失敗；請再按「讀這份」")
        fail = False
        chosen = RUN_A if target == "retry" else RUN_B
        held = _hold_first_get(page, chosen)
        target_id = "speaker-kind-message" if control == "mount" else "now-message"
        try:
            _switch_to(page, chosen)
            page.wait_for_function("name => window.searchSchemeName() === name", arg=chosen)
            expect(page.locator("#form-block")).to_be_visible()
            _until(page, held)
            assert len(held) == 1
            if control == "mount":
                page.click("#speaker-mount [data-mount=desk]")
            else:
                page.fill("#ear-height", "1.1")
                page.locator("#ear-height").press("Tab")
            expect(page.locator(f"#{target_id}")).to_have_text("右欄還沒換成這一份方案，等一下再改")
            expect(page.locator(f"#{target_id}")).to_have_class("ss-small notice")
        finally:
            while held:
                held.pop().continue_()
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=chosen)
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        expect(page.locator("#speaker-kind-message")).to_have_text("")
        expect(page.locator("#now-message")).to_have_text("")
        expect(page.locator(f"#{target_id}")).not_to_have_class("ss-small notice")
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "503" not in error])


def test_successful_scheme_load_keeps_newer_non_read_failure_message(browser: Browser, tmp_path: Path) -> None:
    """#2050 B3：讀取成功只撤掉仍相符的舊讀不到提示，不誤清後來覆寫的較新非讀取失敗訊息。"""
    with _serve(_run_data(tmp_path), FakeLauncher()) as base, _open(browser, f"{base}/search-start", fake_clock=True) as watched:
        page = watched.page
        fail = True

        def maybe_fail(route: Route) -> None:
            if fail and route.request.method == "GET":
                route.fulfill(status=503, json={"error": "考卷：A 讀取失敗"})
            else:
                route.continue_()

        page.route(f"**/api/schemes/{RUN_A}", maybe_fail)
        _switch_to(page, RUN_A)
        expect(page.locator("#speaker-kind-message")).to_have_text("方案讀不到：考卷：A 讀取失敗")
        page.click("#posture [data-posture=listening]")
        expect(page.locator("#now-message")).to_have_text("方案讀不到：考卷：A 讀取失敗；請再按「讀這份」")
        page.evaluate("() => { const n = document.getElementById('now-message'); n.textContent = '較新的存檔提醒'; n.classList.remove('notice'); }")
        fail = False
        _switch_to(page, RUN_A)
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=RUN_A)
        expect(page.locator("#posture [data-posture=listening]")).to_be_enabled()
        expect(page.locator("#speaker-kind-message")).to_have_text("")
        expect(page.locator("#now-message")).to_have_text("較新的存檔提醒")
        _clean(page, watched.page_errors + [error for error in watched.console_errors if "503" not in error])


def test_custom_is_not_switched_on_with_a_half_filled_set(browser: Browser, tmp_path: Path) -> None:
    """抓 02 按自訂模式把 01 那一組半套的打開（Fable 審 #1683 第 4 條）：沒填好就講、記號照舊。"""
    broken = {**CUSTOM, "base_angle_deg": {"low": 25, "high": 200}}
    with _serve(_data(tmp_path), FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.evaluate(f"value => localStorage.setItem('custom-mode:{NAME}', value)", json.dumps({"on": False, "ranges": broken}))
        page.reload()
        _settled(page)
        page.click("#posture [data-posture=custom]")
        expect(page.locator("#range-message")).to_contain_text("回 01")
        _pressed(page, "working")
        assert _stored_custom(page) == {"on": False, "ranges": broken}
        _clean(page, watched.page_errors + watched.console_errors)
