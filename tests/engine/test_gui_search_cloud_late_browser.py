"""02 右欄（天雲、喇叭類型）的存檔排隊與換方案（主線審查第一步第 24、25、27、43、48 條、包一審查 M2、L1～L4、包一複查 L-c，#1468）：

- 第 43 條：方案沒設喇叭類型、前面有書桌，按「桌面」——要先補一組代表箱體再換成放桌面、存回方案，不准按了沒反應。
- 包一審查 M2：方案沒設喇叭類型，按已經亮著的「腳架」——不存檔、不收起進階、不丟掉填好的箱體。
- 第 48 條：方案沒設喇叭類型，進階填了喇叭高 1.3、箱寬 0.6——右欄摘要與箱體圖照填的畫，不照方案原高與代表箱體。
- 包一審查 L4：同上，但代表箱體讀不到、箱體三格都自己填——摘要不准標「代表箱體」。
- 第 25 條：甲加天雲、存檔還在路上就換到有天雲、角度固定的乙——甲存好之後不准把乙改成程式搜角度。
- 第 27 條：連改兩項，第一筆存不進去、第二筆存好——開跑要擋下，不准只看最後一筆就放行。
- 第 24 條：換到乙、右欄讀乙失敗——留在畫面上的甲的按鈕不准改到乙；同一份兩次讀取倒序回來，不准把舊的畫回去。
- 包一審查 L2：換到乙、右欄讀乙失敗，再按別的——講讀不到、請人再按「讀這份」，不講「等一下再改」。
- 包一審查 L3：同上，乙的設定檢查過時按另一個模式——這一下不收，預覽也不先被作廢。
- 包一審查 L1：天雲那一筆還在存就按頂列「開新房間」，那一筆被拒——留在這一頁，頂列講一句為什麼沒走。
- 第 26 條：排著的改動輪到時照排進來那一份（甲）讀、查、存，不看畫面上現在那一份：換到沒天雲的乙、或乙讀不到時，
  甲的改動照樣存回甲、乙不動；甲自己的天雲被別處拿掉了才算沒存成，而且講出來。
- 包一複查 L-c：上一條那一筆沒存成時頁面已換到乙——右欄與乙的「用第 N 組」都要講明是甲那一筆，不准講成右欄（乙）沒存成。
- 逐塊審主線第五步 5a M8：還有一筆排著沒存完就按頂列步驟（「03 貼什麼」）、「材料庫」或左上 AOSR——等排著的都存好才離頁，不准直接走掉。

方案是考卷自編的書架腳架房間（``flow_project``），不是哪一間真的房間；開服務那一層換成假的，搜尋命令列不真跑。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import APIResponse, Browser, Page, Route, expect

from aosr.gui.input_setup import default_furniture
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_results_late_browser import _answer, _placed, _rows
from tests.engine.test_gui_search_start_ia02_browser import _data
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_now_saves_browser import _hold_puts

OTHER = f"{NAME}-b"


def _path(data_dir: Path, name: str = NAME) -> Path:
    return data_dir / "schemes" / f"{name}.json"


def _read(data_dir: Path, name: str = NAME) -> Record:
    return cast(Record, json.loads(_path(data_dir, name).read_text(encoding="utf-8")))


def _write(data_dir: Path, document: Record, name: str = NAME) -> None:
    _path(data_dir, name).write_text(json.dumps(document | {"scheme_id": name}, ensure_ascii=False), encoding="utf-8")


def _no_setup(data_dir: Path) -> Path:
    """拿掉喇叭類型（書桌留著）：02 照書架、腳架的代表箱體顯示，進階那幾格可以手填。"""
    document = _read(data_dir)
    document.pop("speaker_setup")
    _write(data_dir, document)
    return data_dir


def _with_cloud(data_dir: Path, name: str = NAME) -> None:
    """這一份方案（沒有就照甲抄一份）加一片代表天雲。"""
    document = _read(data_dir, name) if _path(data_dir, name).is_file() else _read(data_dir)
    document["furniture"] = [*cast(list[Record], document.get("furniture") or []), default_furniture("ceiling_cloud", document)]
    _write(data_dir, document, name)


def _switch(page: Page, name: str) -> None:
    """頂列換讀別份方案（下拉換成那一份、按「讀這份方案」），等方案資訊回來。"""
    page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", name)
    page.wait_for_function("name => window.searchSchemeName() === name", arg=name)


def _until(page: Page, found: list[Route]) -> Route:
    for _ in range(400):
        if found:
            return found[-1]
        # 扣住的請求是 Python 這邊的路由回呼記下的，頁面上沒有條件可等；同步介面要靠這一小段讓回呼進來（有上限，等不到就紅）。
        page.wait_for_timeout(25)
    raise AssertionError("等不到那一個請求")


def _settled(page: Page) -> None:
    page.wait_for_function("window.pendingSaves() === null")


def test_desk_without_a_speaker_setup_sets_one_up_and_saves(browser: Browser, tmp_path: Path) -> None:
    """第 43 條：沒設喇叭類型、前面有書桌，按「桌面」——方案存成書架放桌面，按鈕亮在桌面。"""
    data_dir = _no_setup(_data(tmp_path))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        mount = page.locator("#speaker-mount")
        expect(mount.get_by_role("button", name="腳架")).to_have_attribute("aria-pressed", "true")
        mount.get_by_role("button", name="桌面").click()
        expect(mount.get_by_role("button", name="桌面")).to_have_attribute("aria-pressed", "true")
        _settled(page)
        setup = cast(Record, _read(data_dir)["speaker_setup"])
        assert (setup["kind"], setup["mount"]) == ("bookshelf", "desk")
        expect(page.locator("#speaker-kind-message")).to_have_text("")
        _clean(page, watched.page_errors + watched.console_errors)


def test_pressing_the_lit_stand_button_without_a_speaker_setup_changes_nothing(browser: Browser, tmp_path: Path) -> None:
    """包一審查 M2：沒設喇叭類型（按鈕亮在書架、腳架），進階填了箱寬 0.6，再按亮著的「腳架」——不存檔、方案一個位元都不變，
    進階那幾格與填的箱寬照樣留著（01 頁按亮著的鈕也是不動）。"""
    data_dir = _no_setup(_data(tmp_path))
    before = _path(data_dir).read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cabinet-width")).not_to_have_value("")  # 代表箱體填好了
        page.locator("#more").evaluate("details => { details.open = true; }")
        page.locator("#speaker-box").evaluate("details => { details.open = true; }")
        on_tab(page, "#cabinet-width").fill("0.6")
        puts: list[str] = []
        page.on("request", lambda request: puts.append(request.url) if request.method == "PUT" else None)
        stand = on_tab(page, "#speaker-mount").get_by_role("button", name="腳架")
        expect(stand).to_have_attribute("aria-pressed", "true")
        stand.click()
        _settled(page)  # 按下那一刻就排進隊伍（或不排），等隊伍清空就是這一下做完了
        assert puts == [], f"按亮著的「腳架」卻存了方案：{puts}"
        assert _path(data_dir).read_bytes() == before
        expect(on_tab(page, "#speaker-fields")).to_be_visible()
        expect(page.locator("#cabinet-width")).to_have_value("0.6")
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_speaker_summary_and_sketch_follow_the_typed_height_and_cabinet(browser: Browser, tmp_path: Path) -> None:
    """第 48 條：沒設喇叭類型，進階填喇叭高 1.3、箱寬 0.6——摘要寫聲學中心 1.30 m、箱體圖寬 60 公分（方案原高 1.2、代表箱寬 20）。"""
    data_dir = _no_setup(_data(tmp_path))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cabinet-width")).not_to_have_value("")  # 代表箱體填好了
        expect(page.locator("#speaker-summary")).to_contain_text("聲學中心 1.20 m（代表箱體）")
        page.locator("#more").evaluate("details => { details.open = true; }")
        page.locator("#speaker-box").evaluate("details => { details.open = true; }")
        on_tab(page, "#speaker-height").fill("1.3")
        on_tab(page, "#cabinet-width").fill("0.6")
        expect(page.locator("#speaker-summary")).to_contain_text("聲學中心 1.30 m")
        expect(page.locator("#speaker-sketch-02 [data-dim=width]")).to_have_text("60")
        on_tab(page, "#cabinet-width").fill("")  # 空白退回代表箱體，不畫出壞圖
        expect(page.locator("#speaker-sketch-02 [data-dim=width]")).not_to_have_text("60")
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_cabinet_typed_in_full_without_the_defaults_is_not_called_representative(browser: Browser, tmp_path: Path) -> None:
    """包一審查 L4：沒設喇叭類型、代表箱體讀不到（/api/input-defaults 回 503），進階的箱寬、箱深、箱高都是自己填的——
    摘要要寫「照進階填的箱體」，不准標「代表箱體」。"""
    data_dir = _no_setup(_data(tmp_path))
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        page.route(f"{url}/api/input-defaults", lambda route: route.fulfill(status=503, json={"error": "考卷：讀不到預設"}))
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        assert page.evaluate("() => window.searchDefaultCabinet()") is None
        expect(page.locator("#cabinet-width")).to_have_value("")
        page.locator("#more").evaluate("details => { details.open = true; }")
        page.locator("#speaker-box").evaluate("details => { details.open = true; }")
        for field, value in (("#cabinet-width", "0.3"), ("#cabinet-depth", "0.25"), ("#cabinet-height", "0.4")):
            page.fill(field, value)
        expect(page.locator("#speaker-sketch-02 [data-dim=width]")).to_have_text("30")
        expect(page.locator("#speaker-summary")).to_contain_text("（照進階填的箱體）")
        assert watched.page_errors == []


def test_a_cloud_added_on_one_scheme_does_not_turn_on_angle_search_on_the_next(browser: Browser, tmp_path: Path) -> None:
    """第 25 條：甲按「有」天雲（PUT 扣住），換到有天雲的乙、按「固定」；放甲的 PUT——乙的角度照樣固定，甲有天雲。"""
    data_dir = _data(tmp_path)
    _with_cloud(data_dir, OTHER)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            on_tab(page, "#cloud-on").click()
        _switch(page, OTHER)
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=OTHER)
        expect(on_tab(page, "#tilt-fixed")).to_be_visible()
        on_tab(page, "#tilt-fixed").click()
        expect(page.locator("#tilt-fixed")).to_have_attribute("aria-pressed", "true")
        held.pop().continue_()
        _settled(page)  # 改成程式搜（修前）是在甲那一件裡做的，隊伍清空時已經做完
        expect(page.locator("#cloud-tilt-low")).to_have_value("")
        expect(page.locator("#cloud-tilt-high")).to_have_value("")
        expect(page.locator("#tilt-fixed")).to_have_attribute("aria-pressed", "true")
        assert [item for item in cast(list[Record], _read(data_dir)["furniture"]) if item["kind"] == "ceiling_cloud"]
        _clean(page, watched.page_errors + watched.console_errors)


def test_start_refuses_when_an_earlier_edit_in_the_same_batch_failed(browser: Browser, tmp_path: Path) -> None:
    """第 27 條：按「有」天雲（PUT 扣住）、接著換落地，按橘鈕；天雲那一筆被拒、落地那一筆存好——不開跑，講沒存成。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            on_tab(page, "#cloud-on").click()
        on_tab(page, "#speaker-kind").get_by_role("button", name="落地").click()
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_have_text("等右欄改的存好…")
        held.pop().fulfill(status=409, json={"error": "考卷：這一筆存不進去"})
        expect(page.locator("#start-message")).to_contain_text("沒存成")
        _settled(page)
        assert launcher.launched == []
        assert cast(Record, _read(data_dir)["speaker_setup"])["kind"] == "floorstanding"  # 第二筆照樣存好
        assert watched.page_errors == []


def test_old_controls_do_not_write_to_the_next_scheme_when_reading_it_failed(browser: Browser, tmp_path: Path) -> None:
    """第 24 條前半：甲乙都有天雲。換到乙，右欄第一次讀乙回 503；這時按「沒有」天雲——乙一個位元都不准變。"""
    data_dir = _data(tmp_path)
    _with_cloud(data_dir)
    _write(data_dir, _read(data_dir), OTHER)  # 乙照甲抄（一樣有天雲）
    before = _path(data_dir, OTHER).read_bytes()
    failed: list[Route] = []

    def fail_first(route: Route) -> None:
        if route.request.method == "GET" and not failed:
            failed.append(route)
            route.fulfill(status=503, json={"error": "考卷：這一次讀不到"})
        else:
            route.continue_()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "true")
        page.route(f"**/api/schemes/{OTHER}", fail_first)
        _switch(page, OTHER)
        _until(page, failed)
        expect(page.locator("#speaker-kind-message")).to_have_text("方案讀不到：考卷：這一次讀不到")  # 右欄讀乙失敗那一次處理完了
        page.evaluate("() => document.getElementById('cloud-off').click()")
        _settled(page)  # 收了這一下就會在按下那一刻排進隊伍，等隊伍清空
        clouds = [item for item in cast(list[Record], _read(data_dir, OTHER)["furniture"] or []) if item["kind"] == "ceiling_cloud"]
        assert clouds, "畫面上還是甲的右欄，按「沒有」卻把乙的天雲拿掉了"
        assert _path(data_dir, OTHER).read_bytes() == before
        assert watched.page_errors == []


def test_an_older_read_of_the_same_scheme_landing_late_does_not_bring_the_old_cloud_back(browser: Browser, tmp_path: Path) -> None:
    """第 24 條後半：右欄第一次讀甲扣住（那時甲有天雲）；別處把天雲拿掉、第二次讀先回來；再放第一次——畫面照樣沒有天雲。"""
    data_dir = _data(tmp_path)
    _with_cloud(data_dir)
    held: list[Route] = []
    answers: list[APIResponse] = []

    def hold_first(route: Route) -> None:
        if route.request.method != "GET" or held:
            route.continue_()
            return
        answers.append(route.fetch())  # 伺服器那一刻讀到的舊版（有天雲），晚一點才交回頁面
        held.append(route)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "true")
        page.route(f"**/api/schemes/{NAME}", hold_first)
        page.evaluate("() => { window.loadSearchCloud(); }")
        older = _until(page, held)
        document = _read(data_dir)
        document["furniture"] = [item for item in cast(list[Record], document["furniture"]) if item["kind"] != "ceiling_cloud"]
        _write(data_dir, document)
        page.evaluate("() => window.loadSearchCloud()")
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        with page.expect_response(f"**/api/schemes/{NAME}") as landed:
            older.fulfill(response=answers[0])
        landed.value.finished()
        # 晚到的舊回覆「不准畫回去」：照對的做法頁面什麼都不變，沒有條件可等；留一小段讓頁面處理完那一份再一次讀定。
        page.wait_for_timeout(300)
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        _clean(page, watched.page_errors + watched.console_errors)


def _right_column_failed_on(page: Page, name: str) -> None:
    """換讀 ``name``：頁面那一份讀到了，右欄第一次讀那一份回 503（右欄留著上一份、收起控制）。"""
    failed: list[Route] = []

    def fail_first(route: Route) -> None:
        if route.request.method == "GET" and not failed:
            failed.append(route)
            route.fulfill(status=503, json={"error": "考卷：這一次讀不到"})
        else:
            route.continue_()
    page.route(f"**/api/schemes/{name}", fail_first)
    _switch(page, name)
    _until(page, failed)
    expect(page.locator("#speaker-kind-message")).to_have_text("方案讀不到：考卷：這一次讀不到")


def _other_posture(page: Page) -> str:
    return "listening" if page.evaluate("() => window.searchFacts().posture") == "working" else "working"


def test_after_the_right_column_failed_to_read_it_asks_to_read_again(browser: Browser, tmp_path: Path) -> None:
    """包一審查 L2：換到乙、右欄讀乙失敗，這時按另一個模式——要講請再按「讀這份」，不准用「等一下再改」蓋掉讀不到那一句。"""
    data_dir = _data(tmp_path)
    _write(data_dir, _read(data_dir), OTHER)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(on_tab(page, "#cloud-block")).to_be_visible()
        _right_column_failed_on(page, OTHER)
        on_tab(page, f"#posture button[data-posture={_other_posture(page)}]").click()
        expect(page.locator("#now-message")).to_have_text("方案讀不到：考卷：這一次讀不到；請再按「讀這份」")
        _settled(page)
        assert watched.page_errors == []


def test_a_refused_posture_press_does_not_throw_away_the_checked_settings(browser: Browser, tmp_path: Path) -> None:
    """包一審查 L3：換到乙、右欄讀乙失敗；乙的設定檢查過（預覽亮著）時按另一個模式——這一下不收，預覽也不准先被作廢收起。"""
    data_dir = _data(tmp_path)
    _write(data_dir, _read(data_dir), OTHER)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(on_tab(page, "#cloud-block")).to_be_visible()
        _right_column_failed_on(page, OTHER)
        expect(page.locator("#form-block")).to_have_attribute("data-previous", "read")
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#preview").click()
        expect(on_tab(page, "#preview-block")).to_be_visible()
        on_tab(page, f"#posture button[data-posture={_other_posture(page)}]").click()
        _settled(page)  # 預覽作廢（修前）與排進隊伍都在按下那一刻同步做完
        expect(on_tab(page, "#preview-block")).to_be_visible()
        assert _read(data_dir, OTHER)["scheme_id"] == OTHER
        assert watched.page_errors == []


def test_new_room_says_why_it_stayed_when_the_queued_save_failed(browser: Browser, tmp_path: Path) -> None:
    """包一審查 L1：按「有」天雲（PUT 扣住）、接著按頂列「開新房間」；那一筆被拒——留在這一頁，而且頂列要講一句為什麼沒走。"""
    data_dir = _data(tmp_path)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            on_tab(page, "#cloud-on").click()
        top = page.locator(".app-top")
        top.get_by_text("開新房間", exact=True).click()
        held.pop().fulfill(status=409, json={"error": "考卷：這一筆存不進去"})
        _settled(page)
        expect(top.get_by_role("status")).to_have_text("右欄有改動沒存成，先處理再開新房間")
        assert "/search-start" in page.url
        assert watched.page_errors == []


def _type(page: Page, field: str, value: str) -> None:
    """天雲那一格填一個值、送出改動事件（格子收起來時也照樣送，跟人改完按 Tab 走同一支 change 處理）。"""
    page.locator(f"#{field}").evaluate("(box, value) => { box.value = value; box.dispatchEvent(new Event('change')); }", value)


def _queue_behind_a_held_width(page: Page) -> list[Route]:
    """甲改天雲寬（PUT 扣住），讓下一件改動排在後面等；回傳扣住的那一個 PUT。"""
    held = _hold_puts(page, NAME)
    with page.expect_request(lambda request: request.method == "PUT"):
        _type(page, "cloud-width", "1.5")
    return held


def _remember_the_batch(page: Page) -> None:
    """放行之前先記下這一批排著的改動最後算不算存成（pendingSaves 回的那一個等待）。"""
    page.evaluate("() => { window.queuedBatch = window.pendingSaves(); }")


def _cloud_of(document: Record) -> Record:
    found, = [item for item in cast(list[Record], document.get("furniture") or []) if item["kind"] == "ceiling_cloud"]
    return found


@pytest.mark.parametrize(("field", "value"), [("cloud-thick", "8"), ("cloud-angle", "5")])
def test_a_queued_cloud_edit_is_saved_to_its_own_scheme_after_switching_to_one_without_a_cloud(
        browser: Browser, tmp_path: Path, field: str, value: str) -> None:
    """第 26 條主觸發：甲有天雲、乙沒有。甲改寬（PUT 扣住）、接著改厚度或傾角排在後面；換到乙、右欄讀到乙，再放行——
    後面那一件要照甲讀、存回甲（修前看畫面上乙沒天雲就默默跳過、還回報存成），乙一個位元都不准變。"""
    data_dir = _data(tmp_path)
    _write(data_dir, _read(data_dir), OTHER)  # 乙照甲抄，沒有天雲
    _with_cloud(data_dir)
    other_before = _path(data_dir, OTHER).read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "true")
        held = _queue_behind_a_held_width(page)
        _type(page, field, value)
        _switch(page, OTHER)
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=OTHER)
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        _remember_the_batch(page)
        held.pop().continue_()
        assert page.evaluate("() => window.queuedBatch") is True
        _settled(page)
        cloud = _cloud_of(_read(data_dir))
        assert cloud["width_m"] == 1.5
        if field == "cloud-thick":
            assert cloud["height_m"] == 0.08, f"排著的厚度沒存回甲：{cloud}"
        else:
            assert cast(Record, cloud["placement"]).get("tilt_deg", 0.0) != 0.0, f"排著的傾角沒存回甲：{cloud}"
        assert _path(data_dir, OTHER).read_bytes() == other_before
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_queued_speaker_kind_is_saved_to_its_own_scheme_while_the_next_one_failed_to_read(browser: Browser, tmp_path: Path) -> None:
    """第 26 條同一種寫法（換喇叭類型等幾支看畫面上有沒有方案）：甲按「有」天雲（PUT 扣住）、接著按「落地」排在後面；
    換讀乙、乙的方案資訊回 503（右欄跟著清空）。放行——「落地」照樣存回甲，不准因為畫面上沒方案就默默跳過；乙不動。"""
    data_dir = _data(tmp_path)
    _write(data_dir, _read(data_dir), OTHER)
    other_before = _path(data_dir, OTHER).read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "false")
        held = _hold_puts(page, NAME)
        with page.expect_request(lambda request: request.method == "PUT"):
            on_tab(page, "#cloud-on").click()
        on_tab(page, "#speaker-kind").get_by_role("button", name="落地").click()
        page.route(f"**/api/search-jobs/schemes/{OTHER}", lambda route: route.fulfill(status=503, json={"error": "考卷：這一次讀不到"}))
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", OTHER)
        page.wait_for_function("() => window.searchSchemeDocument() === null")
        _remember_the_batch(page)
        held.pop().continue_()
        assert page.evaluate("() => window.queuedBatch") is True
        _settled(page)
        stored = _read(data_dir)
        assert cast(Record, stored["speaker_setup"])["kind"] == "floorstanding", "排著的「落地」沒存回甲"
        assert _cloud_of(stored)
        assert _path(data_dir, OTHER).read_bytes() == other_before
        assert watched.page_errors == []


def test_a_queued_cloud_edit_fails_out_loud_when_its_own_scheme_lost_the_cloud(browser: Browser, tmp_path: Path) -> None:
    """第 26 條另一半：甲改寬（PUT 扣住）、接著改厚度排在後面；這時別處把甲的天雲拿掉，寬那一筆回「存好」（考卷自己回、
    不進伺服器）。輪到厚度時甲已經沒有天雲——要算這一批沒存成、講出來，不准默默跳過還回報存成；甲也不准被補回天雲。"""
    data_dir = _data(tmp_path)
    _with_cloud(data_dir)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "true")
        held = _queue_behind_a_held_width(page)
        _type(page, "cloud-thick", "8")
        document = _read(data_dir)
        document["furniture"] = [item for item in cast(list[Record], document["furniture"]) if item["kind"] != "ceiling_cloud"] or None
        _write(data_dir, document)
        _remember_the_batch(page)
        held.pop().fulfill(status=200, json={})
        assert page.evaluate("() => window.queuedBatch") is False
        expect(page.locator("#cloud-message")).to_have_text("這份方案已經沒有天雲，這一下沒改到")
        _settled(page)
        assert not [item for item in cast(list[Record], _read(data_dir)["furniture"] or []) if item["kind"] == "ceiling_cloud"]
        assert watched.page_errors == []


def test_a_queued_edit_that_failed_on_the_previous_scheme_is_named_on_the_next(browser: Browser, tmp_path: Path) -> None:
    """包一複查 L-c：甲有天雲、乙沒有，乙有一場搜完的搜擺位。甲改寬（PUT 扣住）、接著改厚度排在後面，別處把甲的天雲拿掉；
    換到乙、按乙的「用第 1 組，下一步」，再放行寬那一筆——厚度那一筆照甲算沒存成：右欄與頁底都要講明是「甲」那一筆，
    不准只說「右欄改的沒存成」、讓人以為是乙沒存成；乙不寫回、不離頁，甲也不准被補回天雲。"""
    data_dir = _data(tmp_path)
    _write(data_dir, _read(data_dir), OTHER)  # 乙照甲抄，沒有天雲
    _with_cloud(data_dir)
    other_before = _path(data_dir, OTHER).read_bytes()
    job = {"job_id": "jB", "scheme_id": OTHER, "stage_one": False, "created_at": 1, "state": "done", "search_id": "s-jB",
           "actions": {}, "steps": [], "state_text": "done"}
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [job]}, "/api/search-jobs/jB/placements": _rows(),
                                  "/api/search-jobs/jB/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"},
                                                                       "placed": _placed(data_dir, 0.1)}}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "true")
        held = _queue_behind_a_held_width(page)
        _type(page, "cloud-thick", "8")
        document = _read(data_dir)
        document["furniture"] = [item for item in cast(list[Record], document["furniture"]) if item["kind"] != "ceiling_cloud"] or None
        _write(data_dir, document)
        _switch(page, OTHER)
        page.wait_for_function("name => window.searchSchemeDocument()?.scheme_id === name", arg=OTHER)
        go = page.locator("#use-first")
        expect(go).to_have_attribute("aria-disabled", "false")
        go.click()
        held.pop().fulfill(status=200, json={})
        named = f"「{NAME}」那一筆沒存成：這份方案已經沒有天雲，這一下沒改到"
        expect(page.locator("#pr-note")).to_have_text(f"{named}，這一組沒有寫回；請再按一次")
        expect(page.locator("#cloud-message")).to_have_text(named)
        _settled(page)
        assert "/search-start" in page.url
        assert not [item for item in cast(list[Record], _read(data_dir)["furniture"] or []) if item["kind"] == "ceiling_cloud"]
        assert _path(data_dir, OTHER).read_bytes() == other_before
        assert watched.page_errors == []


def test_a_top_step_link_waits_for_the_queued_cloud_save_before_leaving(browser: Browser, tmp_path: Path) -> None:
    """逐塊審主線第五步 5a M8：甲改天雲寬（PUT 扣住）、接著改厚度排在後面，就按頂列「03 貼什麼」。要留在這一頁等排著的
    都存好才離開，方案檔的寬與厚度都是新值。修前只有「開新房間」會等，步驟連結按下去就離頁，排著的厚度根本沒送出去。"""
    data_dir = _data(tmp_path)
    _with_cloud(data_dir)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "true")
        held = _queue_behind_a_held_width(page)
        _type(page, "cloud-thick", "8")
        page.locator('.app-steps a[href="/?step=03"]').click()
        assert "/search-start" in page.url, f"排著的改動還沒存好就離頁了：{page.url}"
        held.pop().continue_()
        page.wait_for_url(re.compile(r"/\?step=03&scheme="))
        cloud = _cloud_of(_read(data_dir))
        assert (cloud["width_m"], cloud["height_m"]) == (1.5, 0.08), f"排著的天雲改動沒存到：{cloud}"
        assert watched.page_errors == []


@pytest.mark.parametrize(("link", "path"), [('.app-more a[href="/materials"]', "/materials"), ("a.brand", "/")])
def test_the_library_and_home_links_wait_for_the_queued_cloud_save_before_leaving(
        browser: Browser, tmp_path: Path, link: str, path: str) -> None:
    """逐塊審主線第五步 5a M8 另一半：頂列的「材料庫」與左上 AOSR 也會離開這一頁，跟 01～04 一樣要等排著的存檔都存好才走。
    修前這兩個連結不等，按下去就離頁，排著的厚度沒送出去。"""
    data_dir = _data(tmp_path)
    _with_cloud(data_dir)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#cloud-on")).to_have_attribute("aria-pressed", "true")
        held = _queue_behind_a_held_width(page)
        _type(page, "cloud-thick", "8")
        page.locator(link).click()
        assert "/search-start" in page.url, f"排著的改動還沒存好就離頁了：{page.url}"
        held.pop().continue_()
        page.wait_for_url(lambda address: urlsplit(address).path == path)
        cloud = _cloud_of(_read(data_dir))
        assert (cloud["width_m"], cloud["height_m"]) == (1.5, 0.08), f"排著的天雲改動沒存到：{cloud}"
