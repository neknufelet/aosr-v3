"""#1266、#1267：假房間改尺寸後比對落地檔，從搜尋與結果頁實際點回同一份。"""
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import cast
from urllib.parse import quote, urljoin

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._input_page_steps import LIMITS_RED_WORDS, no_autosave, open_fold, open_zone_page, press_save, set_room
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._zone_naming_room import ZONE_NAMING_SCHEME
from tests.engine.test_gui_browser import RUN_ID, _open, _save, _serve, browser as browser, result as result
from tests.engine.test_gui_gradient_browser import _serve as _serve_gradient
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_zone_elevation_browser import _open_scheme, _write, _zones
from tests.engine.test_gui_zone_overview_browser import SAMPLE, SAMPLE_DESIGN
from tests.engine.test_gui_zone_overview_tasks_browser import _open_overview, _send_to_search
from tests.engine._input_step import in_step


def _files(tmp_path: Path) -> tuple[Path, Path]:
    _write(tmp_path, ZONE_NAMING_SCHEME)
    design = tmp_path / "designs" / f"{SAMPLE}.json"
    design.parent.mkdir()
    design.write_text(json.dumps(SAMPLE_DESIGN), encoding="utf-8")
    return tmp_path / "schemes" / design.name, design


@pytest.mark.parametrize(("axis", "value"), [("Lz", 3.2), ("Ly", 5.8)])
def test_resize_saves_each_original_zone(tmp_path: Path, browser: Browser, axis: str, value: float) -> None:
    path, design = _files(tmp_path)
    before = json.loads(path.read_text())
    settings = json.loads(design.read_text())
    expected = deepcopy(before["scene"]["surface_zones_by_wall"])
    for wall, zones in expected.items():
        axes = ("Lx", "Ly") if wall in ("floor", "ceiling") else ("Ly" if wall.startswith("x") else "Lx", "Lz")
        for zone in zones:
            if zone["area"] == "rectangle" and axis in axes:
                ends = zone[("u_m", "v_m")[axes.index(axis)]]
                if ends[1] == before["scene"]["room_m"][axis]:
                    ends[1] = value
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        no_autosave(page)  # 考的是拿鎖存檔前檔案不動、存了才寫；自動存檔另有考卷
        set_room(page, axis, str(value))
        page.wait_for_function("!pendingRoomResize()")
        assert json.loads(path.read_text()) == before  # 調整只動網頁上的草稿：沒按儲存，檔案一個字都不變
        press_save(page)
        expect(page.locator("#messages")).to_have_text("方案已儲存")
        page.wait_for_function("!inputBusy")
        saved = json.loads(path.read_text())
        Scheme.model_validate(saved)  # 方案驗證逐格核六面無重疊、無空隙
        assert saved["scene"]["room_m"][axis] == value
        assert saved["scene"]["surface_zones_by_wall"] == expected
        assert json.loads(design.read_text())["zones"] == settings["zones"]
        if axis == "Lz":
            # #1265 單元 3 起分區的牆每一區列在第 2 段右欄「每一區的位置與大小」（選中那一面才列；寫寬 × 高，不寫 u／v）：
            # 先點前牆再看第一區（z1，原本落地到頂）的高跟著變成 3.2。
            in_step(page, "#elevation-wall-yL").click()
            open_fold(page, "zone-numbers-fold")  # 摺疊預設收著：點開、看得見才算（審查：收著時 to_contain_text 也讀得到字）
            expect(page.locator("#zoned-list-yL #zone-size-yL-z1")).to_be_visible()
            expect(page.locator("#zoned-list-yL #zone-size-yL-z1")).to_contain_text("× 3.2")
            in_step(page, "#elevation-panel").screenshot(path=tmp_path / "front-saved.png")


def test_shrinking_past_a_middle_zone_fits_the_wall_in_proportion_instead_of_blocking(tmp_path: Path, browser: Browser) -> None:
    """KKT 12-01（「這種字有人會想看嗎」）：房間改小、中間的框放不進去時，以前整面擋下、要人先改回尺寸一區一區改，畫面各處
    重複講好幾遍。現在整面照比例縮進新的牆面：右牆窗旁那一條（auto4）只剩 0.15 公尺，照舊會擋；改成整面一起縮，
    每一區還是各自的材料、蓋滿不重疊，講一句就好，存得進去。"""
    path, _design = _files(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        no_autosave(page)  # 考的是縮完存得進去；自動存檔另有考卷
        in_step(page, "#elevation-wall-xL").click()
        right = {zone.get("id"): zone["material"] for zone in _zones(page, "xL")}
        set_room(page, "Ly", "5.25")
        page.wait_for_function("!pendingRoomResize()")
        expect(in_step(page, "#elevation-size")).to_have_text("右牆 寬 5.25 × 高 3.15 公尺。分區照比例縮進牆內了")
        # 改定房間那一下先發 input、才發 change 開始縮：照 input 先問的倍數與預覽拿新房間配舊分區，會在訊息列留一句過時的
        # 「座標超出牆面範圍」，縮完也不擦（KKT 12-01 截圖頁底那一行）。現在等縮完才問。
        expect(page.locator("#messages")).to_have_text("檢查通過")
        zones = _zones(page, "xL")
        assert {zone.get("id"): zone["material"] for zone in zones} == right
        assert max(cast(list[float], zone["u_m"])[1] for zone in zones) == 5.25
        assert next(z for z in _zones(page, "floor") if z["id"] == "rug")["v_m"] == [3.6, 5.25]  # 貼著牆邊的照舊跟著伸縮
        press_save(page)
        expect(page.locator("#messages")).to_have_text("方案已儲存")
        saved = json.loads(path.read_text())
        Scheme.model_validate(saved)  # 方案驗證逐格核六面無重疊、無空隙
        assert saved["scene"]["room_m"]["Ly"] == 5.25
        in_step(page, "#elevation-panel").screenshot(path=tmp_path / "right-fitted.png")
        assert watched.page_errors == []


def test_shrinking_so_far_a_zone_gets_too_narrow_still_saves_and_leaves_the_fix_to_03(tmp_path: Path, browser: Browser) -> None:
    """KKT 12-01（「左下角會出現錯誤訊息…弄到一堆回不去」）：01 把房間改到很小，照比例縮完有一條不到最小邊。以前整面擋下、
    分區留在舊尺寸，01 自動存檔卡住、左下角寫「分區 … 超出牆面」。03 的問題不准擋 01：照樣縮進牆內、存得進去，
    01 不講分區；太窄那一區到 03 才標紅。"""
    path, _design = _files(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        set_room(page, "Ly", "2.2")
        page.wait_for_function("!pendingRoomResize()")
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "saved")
        assert "分區" not in page.locator("#messages").inner_text(), page.locator("#messages").inner_text()
        saved = json.loads(path.read_text())
        assert saved["scene"]["room_m"]["Ly"] == 2.2
        Scheme.model_validate(saved)
        # 老闆說「地板也沒辦法調整」：縮完照樣換得了地板的初始材質、存得進去。
        floor = in_step(page, '#initial-materials .initial-row[data-group="floor"]')
        floor.click()
        page.locator("#initial-materials .initial-pick button").filter(has_text="混凝土地板").click()
        expect(floor).to_contain_text("混凝土地板")
        expect(page.locator("#save-state")).to_have_attribute("data-kind", "saved")
        open_zone_page(page)
        expect(page.locator("#zone-page-blocked > p")).to_contain_text(LIMITS_RED_WORDS)
        page.locator("#zone-page-blocked summary").click()
        expect(page.locator("#zone-page-blocked li").first).to_contain_text("太小")
        assert watched.page_errors == []


def test_save_locks_the_form_while_resizing(tmp_path: Path, browser: Browser) -> None:
    path, _design = _files(tmp_path)
    before = json.loads(path.read_text())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, SAMPLE)
        no_autosave(page)  # 考的是拿鎖存檔與分區縮放的先後；自動存檔另有考卷
        held: list[Route] = []
        events: list[str] = []
        resize_url = f"{base}/api/zone-resize"
        scheme_url = f"{base}/api/schemes/{SAMPLE}"
        page.on("response", lambda r: events.append("縮放回覆") if r.request.method == "POST" and r.url == resize_url else None)
        page.on("request", lambda r: events.append("存檔 PUT") if r.method == "PUT" and r.url == scheme_url else None)
        page.route(resize_url, lambda route: held.append(route))
        height = 3.2
        set_room(page, "Lz", str(height))  # 原本按「儲存」時欄位失焦先送出縮放；按鈕拿掉後由 Tab 鍵代替
        press_save(page)
        for _ in range(200):  # 攔到的那一筆要等瀏覽器送出才進得了清單：最多等 10 秒
            if held:
                break
            page.wait_for_timeout(50)
        assert held
        try:
            assert page.locator("main").evaluate("node => node.inert")
        finally:
            held[0].continue_()
        expect(page.locator("#messages")).to_have_text("方案已儲存")
        assert events == ["縮放回覆", "存檔 PUT"]
        saved = json.loads(path.read_text())
        assert saved["speakers"] == before["speakers"]
        scene = saved["scene"]
        assert scene["room_m"]["Lz"] == height
        top_zone = next(zone for zone in scene["surface_zones_by_wall"]["yL"] if zone["id"] == "z1")
        assert top_zone["v_m"][1] == height


def _write_newer_scheme(tmp_path: Path, target: str) -> None:
    """另存一份更新的方案，讓沒帶方案名稱的返回網址會開錯間。"""
    name = "newer-room"
    _write(tmp_path, ZONE_NAMING_SCHEME | {"scheme_id": name})
    folder = tmp_path / "schemes"
    stamp = (folder / f"{target}.json").stat().st_mtime + 1
    os.utime(folder / f"{name}.json", (stamp, stamp))


def _returned(page: Page, name: str = SAMPLE, *, step: str = "01") -> None:
    """按返回，開的是存的那一份：結果頁回 01，最佳化材料頁回 03（#2110）；回到哪一步都核房名、三軸尺寸與選單。"""
    back = page.locator("#back-to-input")  # 結果頁寫「回 01 改方案」、最佳化材料頁寫「‹ 回 03 改貼法」，同一個代號
    href = f"/?scheme={quote(name, safe='')}" + ("" if step == "01" else f"&step={step}")
    expect(back).to_have_attribute("href", href)
    destination = urljoin(page.url, href)
    back.click()
    expect(page).to_have_url(destination)
    body = page.locator("body")
    expect(body).to_have_attribute("data-input-ready", "true")
    expect(body).to_have_attribute("data-step", step)
    expect(page.locator("#zone-page")).to_have_js_property("hidden", step != "03")
    expect(page.locator("#zone-page")).to_be_visible(visible=step == "03")
    expect(page.locator("#save-id")).to_have_value(name)
    for axis, value in (("Lx", "5.2"), ("Ly", "5.5"), ("Lz", "3.15")):
        expect(page.locator("#room-" + axis)).to_have_value(value)
    expect(page.locator("#scheme-menu-button")).to_be_in_viewport()


def test_return_from_gradient_opens_saved_input(tmp_path: Path, browser: Browser) -> None:
    _, design = _files(tmp_path)
    # 範例設計把幾區交給搜尋，範例方案那幾區卻還是貼在原牆上的構造，引擎建起跑配置時拒收（不能再貼一層）。逐塊審主線第五步
    # agy 5B-05 起左右對稱開著時開跑計畫照實拒（修前默默拆掉綁定、開到搜尋頁）。這一題要的是從搜尋頁回輸入頁那條路，
    # 不核綁定：對稱關掉（範例本身的不一致轉中低風險那一串）。
    settings = json.loads(design.read_text(encoding="utf-8"))
    settings["left_right_symmetry"] = "off"
    design.write_text(json.dumps(settings), encoding="utf-8")
    with _serve_gradient(tmp_path, FakeLauncher()) as base, _open(browser, base) as watched:
        page = watched.page
        _open_overview(page)
        _send_to_search(page)
        expect(page.locator("#start-block")).to_be_visible()  # 這一間的開跑預覽回來了（參數那幾格收在「進階設定」裡）
        _write_newer_scheme(tmp_path, SAMPLE)
        _returned(page, step="03")
        page.screenshot(path=tmp_path / "returned-input.png")


def test_return_from_result_opens_saved_input(tmp_path: Path, browser: Browser, result: SchemeResult) -> None:
    name = result.scheme.scheme_id
    _write(tmp_path, ZONE_NAMING_SCHEME | {"scheme_id": name})
    _write_newer_scheme(tmp_path, name)
    _save(tmp_path, result)
    with _serve(tmp_path) as base, _open(browser, f"{base}/results/{RUN_ID}") as watched:
        expect(watched.page.locator("#page-title")).to_contain_text(name)
        # 照協調方選 B：存的 wall-1 本來就不是算這份結果的那一版（考的就是回 01 開的是存的那一份），所以第一下先看到
        # 「已經不是算這份結果的那一版」那一句、留在這一頁；再按一次才回 01（_returned 照原樣核全部斷言）。
        here = watched.page.url
        watched.page.locator("#back-to-input").click()
        expect(watched.page.locator("#back-note")).to_be_visible()
        expect(watched.page.locator("#back-note")).to_contain_text(name)
        assert watched.page.url == here
        _returned(watched.page, name)


def test_missing_scheme_link_explains_at_open_button(tmp_path: Path, browser: Browser) -> None:
    _files(tmp_path)
    with _serve(tmp_path) as base, _open(browser, f"{base}/?scheme=missing-room") as watched:
        page = watched.page
        expect(page.locator("#open-note")).to_contain_text("沒有打開「missing-room」：已存的方案裡沒有這一份")
        expect(page.locator("#save-id")).not_to_have_value("missing-room")
        expect(page.locator("#open-note")).to_be_in_viewport()
