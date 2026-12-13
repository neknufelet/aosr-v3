"""#1342 設計稿 IA02 的 02 喇叭和座位真網頁：沒搜過的方案照進階參數清單填好、頁底橘鈕按一次就檢查加開跑；
平面圖上拖白方塊就是改範圍那幾格；天雲開關、厚度與下緣離天花存回方案。

方案是這裡自編的（flow_project 的書架腳架方案，名字對齊檔名）；開服務那一層換成假的，搜尋命令列不真跑。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlsplit
from typing import cast

from playwright.sync_api import Browser, Page, Route, TimeoutError as PlaywrightTimeoutError, expect

from aosr.gui.input_setup import default_furniture
from aosr.gui.params_view import advanced_default
from tests.engine._search_speaker_setup_cases import flow_project
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_input_clear_undo_browser import _release
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_jobs import NAME, Record

ROOM = {"Lx": 6.0, "Ly": 4.0, "Lz": 3.0}


def _data(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    document = flow_project("stand").model_dump(mode="json") | {"scheme_id": NAME}
    assert document["scene"]["room_m"] == ROOM
    (data_dir / "schemes" / f"{NAME}.json").write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def _no_mode(data_dir: Path) -> Path:
    """拿掉書桌：耳高與家具對不上工作或聆聽模式，02 的範圍照現在位置前後各 0.5 m（老闆 12-01 稍早定的那一條）。"""
    path = data_dir / "schemes" / f"{NAME}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["furniture"] = None
    path.write_text(json.dumps(document), encoding="utf-8")
    return data_dir


def _default(key: str) -> object:
    return advanced_default(key)


def _settings(data_dir: Path) -> Record:
    job, = (data_dir / "search-jobs").iterdir()
    return cast(Record, json.loads((job / "settings.json").read_text(encoding="utf-8")))


def test_one_click_start_uses_the_registry_defaults_and_ranges_around_where_things_are_now(browser: Browser, tmp_path: Path) -> None:
    """抓沒搜過的方案按橘鈕還要人填格子、題數或細算沒照清單、認不出模式時範圍不是從現在的位置前後各 0.5 m 起算
    （老闆 12-01；這間：喇叭離 x0 前牆 1 m、兩支間距 1.2 m、主位離喇叭 2.2 m）。"""
    data_dir = _no_mode(_data(tmp_path))
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#ss-room-size")).to_have_text("6 × 4 × 3 m")  # 房間尺寸寫在圖底下（老闆 12-05）
        expect(page.locator("#budget")).to_have_value(str(_default("placement_search.budget")))
        expect(page.locator("#more")).not_to_have_attribute("open", "")
        for selector in ("#front-low", "#spacing-low", "#listen-low", "#ear-height"):
            expect(page.locator(selector)).to_be_visible()  # 不用打開「進階」就看得到
        expect(page.locator("#ss-plan .now")).to_have_count(3)  # 現在的兩支喇叭與主位
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        settings = _settings(data_dir)
        layout = cast(Record, settings["layout"])
        assert layout["front_distance_m"] == {"low": 0.5, "high": 1.5}
        assert layout["spacing_m"] == {"low": 0.7, "high": 1.7}
        assert layout["listening_distance_m"] == {"low": 1.7, "high": 2.7}
        assert "base_angle_deg" not in layout
        assert settings["budget"] == _default("placement_search.budget")
        assert settings["convergence_run"] == _default("placement_search.convergence_run")
        assert settings["refine"] == {"budget": _default("placement_search.refine_budget"),
                                      "convergence_run": _default("placement_search.refine_convergence")}
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_work_and_listening_modes_set_the_search_ranges(browser: Browser, tmp_path: Path) -> None:
    """老闆 12-01：工作模式喇叭近、聆聽模式喇叭遠，各帶一組搜尋範圍（連主位看兩支的夾角）。這份是工作模式；
    手改過範圍再按聆聽模式，整組換成聆聽的、裁進房間（寬 4 m 扣一個箱寬）；再按已亮的那一顆只把範圍放回來、不動方案。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        modes = page.locator("#posture")
        expect(modes.get_by_role("button", name="工作模式")).to_have_attribute("aria-pressed", "true")
        spans = (("front", "0.1", "1.2"), ("spacing", "1", "2"), ("listen", "0.9", "1.5"), ("angle", "50", "70"))
        for name, low, high in spans:
            expect(page.locator(f"#{name}-low")).to_have_value(low)
            expect(page.locator(f"#{name}-high")).to_have_value(high)
        on_tab(page, "#spacing-high").fill("1.8")  # 手改過
        modes.get_by_role("button", name="聆聽模式").click()
        expect(modes.get_by_role("button", name="聆聽模式")).to_have_attribute("aria-pressed", "true")
        spans = (("front", "0.5", "2"), ("spacing", "2", "3.79"), ("listen", "1.5", "3.5"), ("angle", "50", "70"))
        for name, low, high in spans:
            expect(page.locator(f"#{name}-low")).to_have_value(low)
            expect(page.locator(f"#{name}-high")).to_have_value(high)
        on_tab(page, "#listen-high").fill("3")
        before = path.read_text(encoding="utf-8")
        modes.get_by_role("button", name="聆聽模式").click()
        expect(page.locator("#listen-high")).to_have_value("3.5")
        assert path.read_text(encoding="utf-8") == before
        expect(page.locator("#range-message")).to_have_text("")
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        layout = cast(Record, _settings(data_dir)["layout"])
        assert layout["front_distance_m"] == {"low": 0.5, "high": 2.0}
        assert layout["spacing_m"] == {"low": 2.0, "high": 3.79}
        assert layout["listening_distance_m"] == {"low": 1.5, "high": 3.5}
        assert layout["base_angle_deg"] == {"low": 50.0, "high": 70.0}
        _clean(page, watched.page_errors + watched.console_errors)


def test_dragging_the_plan_writes_the_ranges(browser: Browser, tmp_path: Path) -> None:
    """抓拖了框格子沒跟著改、拖過頭超出房間或最遠小於最近、＋ 禁區畫不出來或 × 刪不掉、3D 切不過去或切不回來。"""
    data_dir = _no_mode(_data(tmp_path))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#front-high")).to_have_value("1.5")

        def drag(kind: str, dx: float, dy: float) -> None:
            box = page.locator(f'#ss-plan [data-drag="{kind}"]').first.bounding_box()
            assert box is not None
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + dx / 2, y + dy / 2)
            page.mouse.move(x + dx, y + dy)
            page.mouse.up()
            page.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")  # 放開後重畫完再量下一個把手

        drag("front-high", 0, 300)
        high = float(page.locator("#front-high").input_value())
        assert 1.5 < high < ROOM["Lx"]
        drag("front-low", 0, 2000)  # 拖過頭：停在最遠減一格（0.1 m）
        assert abs(float(page.locator("#front-low").input_value()) - (high - 0.1)) < 1e-9
        drag("listen-high", 0, 5000)  # 主位最遠到房間後牆：離喇叭最遠 ≤ 深 6
        assert float(page.locator("#listen-high").input_value()) <= ROOM["Lx"]
        on_tab(page, "#add-keep-out").click()
        expect(page.locator("#ss-plan polygon.keep-out")).to_have_count(1)
        page.click('#ss-plan [data-drag="remove"]')
        expect(page.locator("#keep-out .box-row")).to_have_count(0)
        on_tab(page, "#view-3d").click()  # 3D 跟平面同一格：切過去平面藏起來、＋ 禁區也收起來，切回來再出現
        expect(on_tab(page, "#room-3d")).to_be_visible()
        expect(page.locator("#ss-plan")).to_be_hidden()
        expect(page.locator("#add-keep-out")).to_be_hidden()
        on_tab(page, "#view-plan").click()
        expect(on_tab(page, "#ss-plan")).to_be_visible()
        expect(page.locator("#room-3d")).to_be_hidden()
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_cloud_switch_and_sizes_save_into_the_scheme(browser: Browser, tmp_path: Path) -> None:
    """抓天雲開關沒存回方案、厚度單位（公分）換錯、下緣離天花沒換成底面高度、比厚度小的距離被收下。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"

    def cloud() -> Record | None:
        furniture = json.loads(path.read_text(encoding="utf-8")).get("furniture") or []
        return next((item for item in furniture if item["kind"] == "ceiling_cloud"), None)

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(on_tab(page, "#cloud-block")).to_be_visible()
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        on_tab(page, "#cloud-on").click()
        expect(on_tab(page, "#cloud-fields")).to_be_visible()
        expect(page.locator("#ss-plan polygon.cloud")).to_have_count(1)
        assert cloud() is not None
        on_tab(page, "#cloud-thick").fill("8")
        on_tab(page, "#cloud-thick").dispatch_event("change")
        on_tab(page, "#cloud-gap").fill("25")  # 前一次還在存就接著改：排隊存，不被吃掉
        on_tab(page, "#cloud-gap").dispatch_event("change")

        def sizes() -> tuple[float, float] | None:
            item = cloud()
            return None if item is None else (cast(float, item["height_m"]),
                                              cast(list[float], cast(Record, item["placement"])["bottom_center_m"])[2])
        # 等排著的存檔全部存完（不是第一筆存好、再固定等 5 秒）：改厚度那一格離開時瀏覽器自己又發一次 change，一共排三筆，每筆都要
        # 讀、存、重讀方案；慢的雲端機器上第三筆（下緣 25 公分）超過 5 秒才存好，讀到的是第二筆的舊下緣（#1492、#1485 shard-e）。
        page.wait_for_function("window.pendingSaves() === null")
        expect(page.locator("#cloud-message")).to_have_text("已存")
        found = sizes()
        assert found is not None
        assert abs(found[0] - 0.08) < 1e-9 and abs(found[1] - (ROOM["Lz"] - 0.25)) < 1e-9, found
        expect(page.locator("#cloud-gap")).to_have_value("25")
        on_tab(page, "#cloud-gap").fill("5")
        on_tab(page, "#cloud-gap").dispatch_event("change")
        expect(page.locator("#cloud-message")).to_contain_text("下緣離天花要比厚度大")
        on_tab(page, "#cloud-on").click()  # 已經有了，再按一次不動
        expect(on_tab(page, "#cloud-fields")).to_be_visible()
        on_tab(page, "#cloud-off").click()
        expect(page.locator("#cloud-fields")).to_be_hidden()
        assert cloud() is None
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_cloud_line_does_not_say_saved_while_another_edit_is_still_waiting_to_be_saved(browser: Browser, tmp_path: Path) -> None:
    """改了厚度、還在存就接著改下緣：第一筆存好、後面那一筆還排著（攔住第一筆存好之後那一趟重讀方案，排著的就一直排著），
    天雲那一行不准先寫「已存」——人看到「已存」就關頁或重新整理，排著的那一筆（下緣 25 公分）就沒存到。全部存完才寫「已存」。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        message = page.locator("#cloud-message")
        on_tab(page, "#cloud-on").click()
        expect(message).to_have_text("已存")
        page.wait_for_load_state("networkidle")
        put: list[str] = []
        held: list[Route] = []
        page.on("request", lambda request: put.append(request.url) if request.method == "PUT" else None)
        # 存好之後那一趟重讀（先讀這份方案的搜尋現況）：第一筆存好之後的那一次先攔著，排著的那一筆就一直排著。
        page.route(f"**/api/search-jobs/schemes/{NAME}",
                   lambda route: held.append(route) if put and not held else route.continue_())
        on_tab(page, "#cloud-thick").fill("8")
        on_tab(page, "#cloud-thick").dispatch_event("change")
        on_tab(page, "#cloud-gap").fill("25")
        on_tab(page, "#cloud-gap").dispatch_event("change")
        for _ in range(500):
            if held:
                break
            page.wait_for_timeout(20)
        assert held and len(put) == 1, (put, held)
        assert page.evaluate("window.pendingSaves() !== null")
        expect(message).to_have_text("存檔中…")
        _release(held)  # 先放行再解除攔截（#1307）；只攔一次，之後的本來就直接過。頁面自己放棄的那一次不用再放
        page.unroute(f"**/api/search-jobs/schemes/{NAME}")
        page.wait_for_function("window.pendingSaves() === null")
        expect(message).to_have_text("已存")
        cloud = next(item for item in json.loads(path.read_text(encoding="utf-8"))["furniture"] if item["kind"] == "ceiling_cloud")
        assert abs(cloud["height_m"] - 0.08) < 1e-9 and abs(cloud["placement"]["bottom_center_m"][2] - (ROOM["Lz"] - 0.25)) < 1e-9, cloud
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_cloud_edit_made_while_the_page_rereads_the_scheme_after_a_save_is_still_saved(browser: Browser, tmp_path: Path) -> None:
    """改了厚度、存好之後頁面重讀方案（那一趟還沒回來）時接著改下緣：這一筆不准被默默丟掉。
    重讀的時候方案名字暫時讀不到，排進來的這一筆以前記成「沒有方案」、輪到時直接跳過：下緣 25 公分沒存到，這一題天雲那一行
    照樣寫「已存」（第一筆存好時已經沒有別的排著）；跟別的改動擠在一起時則一直停在「存檔中…」——12-02 #1492、#1508
    雲端紅在這一檔另外兩題，就是慢機器上有一筆剛好排在重讀期間。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        message = page.locator("#cloud-message")
        on_tab(page, "#cloud-on").click()
        expect(message).to_have_text("已存")
        page.wait_for_load_state("networkidle")
        put: list[str] = []
        held: list[Route] = []
        page.on("request", lambda request: put.append(request.url) if request.method == "PUT" else None)
        page.route(f"**/api/search-jobs/schemes/{NAME}",
                   lambda route: held.append(route) if put and not held else route.continue_())
        on_tab(page, "#cloud-thick").fill("8")
        on_tab(page, "#cloud-thick").dispatch_event("change")
        for _ in range(500):
            if held:
                break
            page.wait_for_timeout(20)
        assert held and len(put) == 1, (put, held)
        # 第一筆存好、重讀還攔著：這時才改下緣。
        on_tab(page, "#cloud-gap").fill("25")
        on_tab(page, "#cloud-gap").dispatch_event("change")
        _release(held)  # 先放行再解除攔截（#1307）
        page.unroute(f"**/api/search-jobs/schemes/{NAME}")
        page.wait_for_function("window.pendingSaves() === null")
        expect(message).to_have_text("已存")
        cloud = next(item for item in json.loads(path.read_text(encoding="utf-8"))["furniture"] if item["kind"] == "ceiling_cloud")
        assert abs(cloud["height_m"] - 0.08) < 1e-9 and abs(cloud["placement"]["bottom_center_m"][2] - (ROOM["Lz"] - 0.25)) < 1e-9, cloud
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_scheme_that_fails_to_load_does_not_leave_the_old_cloud_editable(browser: Browser, tmp_path: Path) -> None:
    """審查（12-02 天雲漏存修補）：換讀另一份方案讀失敗時，頁面已經不算開著任何方案；上一份的天雲格子不准還留著給人改——
    留著的話改下去會默默存回上一份（沒有「存檔中…」、沒有「已存」、也沒有錯誤）。讀失敗就跟沒讀到方案一樣收起來。"""
    data_dir = _data(tmp_path)
    (data_dir / "schemes" / "other.json").write_text((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"), encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        expect(page.locator("#cloud-message")).to_have_text("已存")
        expect(on_tab(page, "#cloud-block")).to_be_visible()
        page.wait_for_load_state("networkidle")
        page.route("**/api/search-jobs/schemes/other",
                   lambda route: route.fulfill(status=404, json={"error": "沒有這份方案：other"}))
        on_tab(page, "#source-chip").click()  # 頂列的方案框收著；打開才換得到
        on_tab(page, "#scheme-pick").select_option("other")
        on_tab(page, "#load-scheme").click()
        expect(page.locator("#scheme-message")).to_have_text("沒有這份方案：other")
        expect(page.locator("#cloud-block")).to_be_hidden()
        page.unroute("**/api/search-jobs/schemes/other")
        # 瀏覽器自己把那一次 404 記成一行主控台錯誤；只准有這一行。
        assert watched.console_errors == ["Failed to load resource: the server responded with a status of 404 (Not Found)"]
        _clean(page, watched.page_errors)


def _request_trail(page: Page) -> list[str]:
    """這一頁每個請求出發、回來、斷掉的時間與狀態（秒，從這一刻算），紅的時候印出來看卡在哪一個。"""
    start, trail = time.monotonic(), []
    def note(mark: str, method: str, url: str, status: object = "") -> None:
        trail.append(f"{time.monotonic() - start:6.2f} {mark} {method} {urlsplit(url).path} {status}".rstrip())
    page.on("request", lambda request: note("→", request.method, request.url))
    page.on("response", lambda response: note("←", response.request.method, response.url, response.status))
    page.on("requestfailed", lambda request: note("✕", request.method, request.url, request.failure))
    return trail


def _saves_done(page: Page, trail: list[str]) -> None:
    """等排著的天雲存檔全部做完；等不到就連同請求紀錄、兩行訊息與頁面上天雲的狀態一起紅（#1510 雲端紅過一次 30 秒，本機重現不出來）。
    每 100 毫秒問一次（計時器），不靠畫面一格一格的重畫來問：等的是存檔佇列，跟重畫無關。"""
    try:
        page.wait_for_function("window.pendingSaves() === null", polling=100)
    except PlaywrightTimeoutError as error:
        state = page.evaluate("""() => ({
            messages: ['cloud-message', 'scheme-message'].map(id => document.getElementById(id)?.textContent),
            queued: window.pendingSaves() !== null, scheme: window.searchSchemeName(),
            cloud: Boolean(window.searchCloud()), fields: ['cloud-thick', 'cloud-gap'].map(id => document.getElementById(id)?.value)})""")
        raise AssertionError(f"排著的存檔沒做完；頁面：{state}\n" + "\n".join(trail)) from error


def test_an_edit_queued_while_the_reread_after_a_save_fails_is_still_saved(browser: Browser, tmp_path: Path) -> None:
    """審查（12-02 Fable 第 1 條）：存好第一筆之後重讀同一份方案失敗（伺服器回 500），排在後面的那一筆照樣要存回這一份；
    讀失敗只在換讀別份方案時才把天雲那一塊收起來，重讀同一份失敗不准順手把排著的改動丟掉。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        expect(page.locator("#cloud-message")).to_have_text("已存")
        page.wait_for_load_state("networkidle")
        trail = _request_trail(page)
        put: list[str] = []
        held: list[Route] = []
        page.on("request", lambda request: put.append(request.url) if request.method == "PUT" else None)
        page.route(f"**/api/search-jobs/schemes/{NAME}",
                   lambda route: held.append(route) if put and not held else route.continue_())
        on_tab(page, "#cloud-thick").fill("8")
        on_tab(page, "#cloud-thick").dispatch_event("change")
        for _ in range(500):
            if held:
                break
            page.wait_for_timeout(20)
        assert held and len(put) == 1, (put, held)
        on_tab(page, "#cloud-gap").fill("25")
        on_tab(page, "#cloud-gap").dispatch_event("change")
        held[0].fulfill(status=500, json={"error": "重讀失敗"})
        # 排著的那一筆在 500 回來的同一刻就出發讀方案；這時解除攔截（瀏覽器那一側整個關掉攔截）會跟它的請求撞在一起。
        # 雲端紅過一次：之後一個請求都沒有、佇列停 30 秒。撞上時 Playwright 漏報那一個請求有重現（1600 次 4 次），佇列停住沒重現，
        # 推測同一個原因；所以存完才解除。再紅就看上面印的頁面狀態：佇列還在＝真的停住，不在＝等的那一側沒看到。
        _saves_done(page, trail)
        page.unroute(f"**/api/search-jobs/schemes/{NAME}")
        cloud = next(item for item in json.loads(path.read_text(encoding="utf-8"))["furniture"] if item["kind"] == "ceiling_cloud")
        assert abs(cloud["height_m"] - 0.08) < 1e-9 and abs(cloud["placement"]["bottom_center_m"][2] - (ROOM["Lz"] - 0.25)) < 1e-9, cloud
        # 瀏覽器自己把那一次 500 記成一行主控台錯誤；只准有這一行。
        assert watched.console_errors == ["Failed to load resource: the server responded with a status of 500 (Internal Server Error)"]
        _clean(page, watched.page_errors)


def test_a_save_to_the_old_scheme_landing_while_the_new_one_is_read_does_not_keep_the_old_document(browser: Browser, tmp_path: Path) -> None:
    """審查（12-02 Fable 第 2 條）：換讀另一份方案的路上改了畫面上還是舊方案的天雲，那一筆存回舊方案；它若剛好在讀新方案那一趟
    回來之前存好，新方案讀回來的那一份不准被當成「舊的、不要」丟掉——不然畫面停在舊方案的天雲，下一次改格子就把舊方案的尺寸寫進新方案。"""
    data_dir = _data(tmp_path)
    document = json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
    (data_dir / "schemes" / "other.json").write_text(json.dumps(document | {"scheme_id": "other"}), encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        expect(page.locator("#cloud-message")).to_have_text("已存")
        page.wait_for_load_state("networkidle")
        facts: list[Route] = []
        writes: list[Route] = []
        reads: list[Route] = []
        page.route("**/api/search-jobs/schemes/other", lambda route: facts.append(route))
        page.route(f"**/api/schemes/{NAME}", lambda route: writes.append(route) if route.request.method == "PUT" else route.continue_())
        page.route("**/api/schemes/other", lambda route: reads.append(route) if route.request.method == "GET" else route.continue_())

        def until(found: list[Route]) -> None:
            for _ in range(500):
                if found:
                    return
                page.wait_for_timeout(20)
            raise AssertionError("等不到那一個請求")

        on_tab(page, "#source-chip").click()
        on_tab(page, "#scheme-pick").select_option("other")
        on_tab(page, "#load-scheme").click()
        until(facts)
        on_tab(page, "#cloud-thick").fill("8")  # 畫面上還是舊方案的天雲：這一筆存回舊方案
        on_tab(page, "#cloud-thick").dispatch_event("change")
        until(writes)
        _release(facts)  # 新方案的方案資訊回來，接著讀新方案整份
        until(reads)
        _release(writes)  # 舊方案那一筆在讀新方案的路上存好
        page.wait_for_function("window.pendingSaves() === null")
        _release(reads)
        page.unroute("**/api/search-jobs/schemes/other")
        page.unroute(f"**/api/schemes/{NAME}")
        page.unroute("**/api/schemes/other")
        page.wait_for_function("window.searchSchemeDocument()?.scheme_id === 'other'")
        _clean(page, watched.page_errors + watched.console_errors)


def test_turning_off_a_cloud_with_another_name_removes_it_and_keeps_what_another_tab_saved(browser: Browser, tmp_path: Path) -> None:
    """審查（#1425 第 3、6 條）：天雲代號不是 cloud（例如手寫的 cloud_a）照樣關得掉；開關從伺服器現在那一份改起，
    開頁之後別處存的改動（這裡是喇叭位置）不會被開頁時讀的那一份蓋回去。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        page.wait_for_function("document.getElementById('cloud-message').textContent === '已存'")
        page.wait_for_load_state("networkidle")  # 存好之後那一趟重讀也做完，「別的分頁」才來存
        document = json.loads(path.read_text(encoding="utf-8"))
        cloud, = [item for item in document["furniture"] if item["kind"] == "ceiling_cloud"]
        cloud["furniture_id"] = "cloud_a"
        speaker = next(iter(document["speakers"]))
        document["speakers"][speaker]["x"] = round(document["speakers"][speaker]["x"] + 0.05, 6)
        # 別的分頁存檔是整份換上去（伺服器寫暫存檔再換名）：照樣整份換，頁面讀不到寫一半的檔。
        staged = path.with_suffix(".tmp")
        staged.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        staged.replace(path)
        page.evaluate("() => document.getElementById('cloud-message').textContent = ''")
        on_tab(page, "#cloud-off").click()
        page.wait_for_function("document.getElementById('cloud-message').textContent === '已存'")
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert not [item for item in stored.get("furniture") or [] if item["kind"] == "ceiling_cloud"]
        assert stored["speakers"][speaker]["x"] == document["speakers"][speaker]["x"]
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        assert watched.page_errors == []


def test_using_a_placement_takes_its_cloud_tilt_but_not_its_old_furniture_list(browser: Browser, tmp_path: Path) -> None:
    """審查（#1425 第 1、4 條）：「用第 1 組，下一步」寫回喇叭、座位與那一組搜出來的天雲傾角；家具清單照現在這一份——
    那一組開跑時還有、之後刪掉的沙發不會被救回來。搜尋清單是別份方案的就不寫。搜尋端點換成假的回覆（只考寫回）。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    cloud = default_furniture("ceiling_cloud", document)
    document["furniture"] = [cloud]
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    moved = {key: {**point, "x": round(point["x"] + 0.1, 6)} for key, point in document["speakers"].items()}
    tilted = {**cloud, "placement": {**cast(Record, cloud["placement"]), "tilt_deg": 5.0}}
    placed = {"speakers": moved, "receivers": {point["receiver_id"]: point["position_m"] for point in document["receiver_set"]["points"]},
              "primary_m": document["receiver_set"]["points"][0]["position_m"],
              "furniture": [tilted, default_furniture("sofa", document)], "front_wall": "x0"}
    replies: dict[str, Record] = {
        "/api/search-jobs": {"jobs": [{"job_id": "j1", "scheme_id": NAME, "stage_one": False, "created_at": 1,
                                                "state": "done", "search_id": "s1", "actions": {}}]},
        "/api/search-jobs/j1/placements": {"trials": [[0, 0.5]], "rows": [
            {"trial": 0, "total": 0.25, "params": {"front_distance": 1.0, "spacing": 2.0, "listening_distance": 3.0},
             "ripple_db": 1.0, "seats_db": 1.0, "reflection_db": -12.0}]},
        "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed},
    }
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        def answer(route: Route) -> None:
            key = route.request.url.removeprefix(url).split("?")[0]
            if route.request.method == "GET" and key in replies:
                route.fulfill(json=replies[key])
            else:
                route.continue_()

        page.route(f"{url}/api/search-jobs**", answer)
        page.goto(f"{url}/search-start?scheme={NAME}")
        go = page.locator("#use-first")
        expect(go).to_have_text("用第 1 組，下一步")
        expect(go).to_have_attribute("aria-disabled", "false")
        with page.expect_navigation():
            go.click()
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["speakers"] == moved
        clouds = [item for item in stored["furniture"] if item["kind"] == "ceiling_cloud"]
        assert len(stored["furniture"]) == 1 and clouds[0]["placement"]["tilt_deg"] == 5.0
        assert watched.page_errors == []


def test_new_room_waits_for_a_cloud_edit_that_is_still_saving(browser: Browser, tmp_path: Path) -> None:
    """Astra 審 12-01 第 6 條：改了天雲厚度、存之前那一趟重讀方案還沒回來就按頂列「開新房間」，修前連結馬上離頁，
    排著的那一次存檔沒送出，改的厚度不見。現在等它存好才走。"""
    data_dir = _data(tmp_path)
    path = data_dir / "schemes" / f"{NAME}.json"

    def thickness() -> float | None:
        furniture = json.loads(path.read_text(encoding="utf-8")).get("furniture") or []
        return next((cast(float, item["height_m"]) for item in furniture if item["kind"] == "ceiling_cloud"), None)

    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        on_tab(page, "#cloud-on").click()
        page.wait_for_function("document.getElementById('cloud-message').textContent === '已存'")
        assert thickness() is not None and thickness() != 0.08
        held: list[Route] = []
        page.route(f"**/api/schemes/{NAME}", lambda route: held.append(route)
                   if route.request.method == "GET" and not held else route.continue_())
        on_tab(page, "#cloud-thick").fill("8")
        on_tab(page, "#cloud-thick").dispatch_event("change")
        for _ in range(200):
            if held:
                break
            page.wait_for_timeout(25)
        assert held, "改了厚度沒有去讀方案"
        page.locator(".app-top").get_by_text("開新房間", exact=True).click()
        assert "/search-start" in page.url
        held[0].continue_()
        page.wait_for_url(lambda address: "/search-start" not in address)
        assert thickness() == 0.08
        _clean(page, watched.page_errors + watched.console_errors)
