"""真瀏覽器考超過限制的區塊標紅（#1111，#1082 第 1-4 段）：每一區的「最深」（在「這間房貼什麼」小框設；房間預設與每面牆
兩格拿掉了，老闆 11-29），固定區貼得比上限深就在立面圖與表上標紅、寫出哪一條擋的，「開始挑材料」停用；改好就解除；
交給搜尋的區寫出生效的上限；存檔再打開都在；再切同一面，區的上限跟著做法走。舊存檔的房間預設讀進來折進每一區。
房間一律用 109 號房的長寬高。"""
import json
import os
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Route, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.engine._input_page_steps import limits_all_clear, limits_summary, no_autosave
from tests.engine._zone_material_steps import pick_fixed_row
from tests.engine._zone_panel_steps import apply_and_return, choose_fixed, choose_mode, edit_candidates, edit_depth, open_panel
from tests.engine._construction_gui_server import shared_real_server
from tests.engine._gui_cache import gui_startup_identity_memo as gui_startup_identity_memo
from tests.engine._surface_zone_cases import ROOM_109, room109_document
from tests.engine.test_gui_browser import _open, _serve, browser as browser
from tests.engine.test_gui_input_clear_undo_browser import _release, _until_held
from tests.engine.test_gui_zone_elevation_browser import _drag, _open_scheme, _write, _zones
from tests.engine.test_gui_zone_modes_browser import _modes, _write_room109_design, _region, _save
from tests.engine._input_step import in_step

LY, LZ = ROOM_109["Ly"], ROOM_109["Lz"]
PRESET = "glass_wool_48k_50mm"          # 總深 0.05 m
DEEP = "glass_wool_48k_50mm_gap100"     # 總深 0.15 m
RED = re.compile(r"\bzone-red\b")


def _settled(page: Page) -> None:
    """最新一次限制判決已經畫上畫面（不是「某一個回覆到了」：前一個改動的回覆可能還在路上）。"""
    page.wait_for_function("zoneLimitsGeneration > 0 && zoneLimitsShown === zoneLimitsGeneration")


def _red(page: Page, zone: str) -> None:
    expect(in_step(page, f"#elevation [data-zone-id={zone}]")).to_have_class(RED)
    expect(in_step(page, "#zone-to-search")).to_be_disabled()


def _clear(page: Page, zone: str) -> None:
    expect(in_step(page, f"#elevation [data-zone-id={zone}]")).not_to_have_class(RED)
    limits_all_clear(page)
    expect(in_step(page, "#zone-to-search")).to_be_enabled()


def _no_limit_lines(page: Page, *zones: str) -> None:
    """不紅的區底下不寫限制（#1265 單元 3 之二收尾 G）。"""
    for zone in zones:
        expect(page.locator(f"[id^=limit-x0-{zone}-], #wall-zone-x0-{zone} .limit-lines")).to_have_count(0)


def _head(text: str) -> str:
    """「每一種都放不下」那一句畫面上只露結論（第一個全形冒號之前），逐組的收進點開裡（KKT 12-01）；別的句子照原文。"""
    return text.split("：", 1)[0] if "什麼都貼不上" in text else text


def _red_zone_lines(page: Page, zone: str, *words: str) -> None:
    """紅的那一區底下寫出它的每一條限制（#limit-x0-z1-0：舊做法表那一區底下那幾行的 id，#1265 單元 3 之二收尾 G 搬到第 2 段
    右欄那一區底下），字照判決原文、整頁只一份。"""
    first = in_step(page, f"#wall-zone-x0-{zone} #limit-x0-{zone}-0")
    for word in words:
        expect(first).to_contain_text(word)
    expect(first).to_have_class("limit-red")
    expect(page.locator(f"#limit-x0-{zone}-0")).to_have_count(1)
    served = cast(list[str], page.evaluate(f"zoneLimits.zones.x0.{zone}.map(line => line.text)"))
    expect(in_step(page, f"#wall-zone-x0-{zone} .limit-lines p")).to_have_text([_head(text) for text in served])


@pytest.mark.parametrize(("typed_mm", "expected_m"), [("0.4", None), ("0.5", None), ("0.9", None), ("1", 0.001)])
def test_zone_depth_checks_the_typed_millimetres_before_rounding(tmp_path: Path, browser: Browser,
                                                                typed_mm: str, expected_m: float | None) -> None:
    """打開前牆整面的「最深」格，低於下限擋套用，恰好等於下限就寫成一公釐。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        open_panel(page, "x0", "whole_wall")
        pick_fixed_row(page, PRESET)
        page.locator("#zone-panel-depth").fill(typed_mm)
        if expected_m is None:
            expect(page.locator("#zone-panel-apply")).to_be_disabled()
            expect(page.locator("#zone-panel-problem")).to_contain_text("毫米，最少 1")
        else:
            expect(page.locator("#zone-panel-problem")).to_be_hidden()
            apply_and_return(page)
            assert _modes(page, "x0")["whole_wall"]["max_depth_m"] == expected_m
        assert watched.page_errors == [] and watched.console_errors == []


def test_too_deep_fixed_zone_goes_red_names_the_level_and_blocks_the_search(tmp_path: Path, browser: Browser) -> None:
    """用正式網頁入口起（雙精度開著、可信範圍真的判）：截圖就是產品真正的樣子。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})  # 這一題不考左右對稱，明寫關著
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        choose_fixed(page, "x0", "z1", PRESET)
        choose_mode(page, "x0", "auto1", "search")
        _clear(page, "z1")

        # 交給搜尋那一塊上限 10 公分：寫出個案上限與每一組的生效上限。
        edit_depth(page, "x0", "auto1", "10")
        _settled(page)
        _clear(page, "z1")
        # 不紅的區底下不寫限制（#1265 單元 3 之二收尾 G）：auto2（沒設做法、照預設算指定材料，材料是原本那一面）這時判決裡有一條說明（直接取代牆面、上限比不了，
        # 不擋），右欄那一區底下照樣沒有；z1 不紅也沒有。
        _no_limit_lines(page, "auto2", "z1")
        expect(page.locator("#depth-cap-x0-auto1")).to_have_text("個案上限 0.1 公尺（這一塊）；每一組跟自己的上限取較嚴：")
        expect(page.locator("#depth-target-x0-auto1-0")).to_have_text("48K 玻璃棉（可調厚度與空腔）：生效 0.1 公尺（這一塊的上限擋住；材料組自己 0.3 公尺比較寬）")
        # 指定材料 0.15 的、這一塊 12 公分：紅，寫的是「這一塊」。
        choose_fixed(page, "x0", "z1", DEEP)
        _settled(page)
        _clear(page, "z1")
        edit_depth(page, "x0", "z1", "12")
        _red(page, "z1")
        # 紅的那一區底下寫出它的每一條限制；不紅的那兩塊（交給搜尋的 auto1、判決有一條說明的 auto2）底下沒有。
        _red_zone_lines(page, "z1", "0.15 公尺", "這一塊的上限")
        _no_limit_lines(page, "auto1", "auto2")
        # 立面圖那一塊滑過去的 title 照樣寫同一份（一區全部幾條接在一起，所以比的是「含」）。
        hover = in_step(page, "#elevation [data-zone-id=z1] title")
        expect(hover).to_contain_text("0.15 公尺")
        expect(hover).to_contain_text("這一塊的上限")
        assert limits_summary(page) == []  # 那一條寫在 z1 底下，點開的清單不再列
        expect(in_step(page, "#zone-to-search-note")).to_contain_text("超過限制")
        # 舊表那一格「生效：0.12 公尺（這一塊擋的）」跟著表走；指定材料那一區的上限改讀右欄那一句（改字：公尺→公分、「擋的」拿掉）。
        expect(in_step(page, "#wall-zone-what-x0-z1")).to_contain_text("總厚度最多 120 mm（這一塊）")
        in_step(page, "#elevation-panel").screenshot(path=str(tmp_path / "limits-zone-red.png"))
        # 放寬到 20 公分就解除。
        edit_depth(page, "x0", "z1", "20")
        _clear(page, "z1")
        assert watched.page_errors == [] and watched.console_errors == []


def test_depth_limits_survive_a_reopen_and_a_zone_cap_follows_a_recut(tmp_path: Path, browser: Browser) -> None:
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})  # 這一題不考左右對稱，明寫關著
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        choose_fixed(page, "x0", "z1", DEEP)
        choose_mode(page, "x0", "auto1", "search")
        edit_depth(page, "x0", "auto1", "8")
        expect(page.locator("#depth-cap-x0-auto1")).to_have_text("個案上限 0.08 公尺（這一塊）；每一組跟自己的上限取較嚴：")
        # 在右邊那一大塊（交給搜尋、上限 0.08）裡再畫一框：自動區重編，上限跟著做法走。
        _drag(page, LY, LZ, (2.02, 0.02), (3.0, 1.0))
        after = {str(zone["id"]): zone for zone in _zones(page, "x0")}
        modes = _modes(page, "x0")
        right = [key for key, zone in after.items() if _region(zone) == "right" and key != "z2"]
        # #1176 起改成最佳化材料就帶好一份明確清單（三種內建玻璃棉＋不貼）。
        allowed = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"]
        assert right and all(modes[key] == {"mode": "search", "allowed": allowed, "max_depth_m": 0.08} for key in right)
        _save(page, "room109")
        stored = json.loads((tmp_path / "designs" / "room109.json").read_text(encoding="utf-8"))
        assert "room_max_depth_m" not in stored and "wall_max_depth_m" not in stored
        assert stored["zones"]["x0"] == modes

        page.reload()
        page.wait_for_function("typeof inputDefaults !== 'undefined' && inputDefaults !== undefined")
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        # 舊表那一格「這一區給 0.08」跟著表走（丙）；同一件事由下一行右欄那一區的個案上限（這一塊 0.08）考。
        expect(page.locator(f"#depth-cap-x0-{right[0]}")).to_have_text("個案上限 0.08 公尺（這一塊）；每一組跟自己的上限取較嚴：")
        _clear(page, "z1")
        in_step(page, "#elevation-panel").screenshot(path=str(tmp_path / "limits-reopened.png"))
        assert watched.page_errors == [] and watched.console_errors == []


def test_send_to_search_stays_put_while_red(tmp_path: Path, browser: Browser) -> None:
    """紅著的時候「開始挑材料」按不下去；就算繞過按鈕直接叫，也只照講、不存不跳。"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        no_autosave(page)  # 考的是紅著時開始挑材料不存不跳；自動存檔照存畫面上的草稿，另有考卷
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        choose_fixed(page, "x0", "z1", DEEP, one_side=True)  # 舊做法表只改 z1 一區；小框左右對稱開著會連 z2 一起選，這一題不考左右對稱
        choose_mode(page, "x0", "auto1", "search")
        edit_depth(page, "x0", "z1", "10")
        _red(page, "z1")
        page.evaluate("sendToSearch()")
        expect(in_step(page, "#zone-to-search-note")).to_contain_text("改好才能開始最佳化材料")  # 送出那一路的回話（searchNote）
        assert page.url == f"{base}/?step=03"
        assert not (tmp_path / "designs" / "room109.json").exists()
        assert cast(int, page.evaluate("limitsRedCount()")) == 1
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_late_verdict_never_eats_a_half_typed_box_size(tmp_path: Path, browser: Browser) -> None:
    """判決回來的時候正在立面圖那一區打字（選取框的「寬」）：不重畫（重畫會換掉那一格），打到一半的字留著；
    確定了才切、才畫。（以前考的是這一面總厚度那一格；那一格拿掉了，深度只在每一區設，老闆 11-29。）"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        choose_fixed(page, "x0", "z1", DEEP, one_side=True)  # 只改 z1 一區，這一題不考左右對稱
        choose_mode(page, "x0", "auto1", "search")
        _settled(page)
        in_step(page, "#elevation [data-zone-id=z1] rect").click()
        width = in_step(page, "#elevation-width")
        expect(width).to_be_visible()
        held: list[Route] = []
        page.route("**/api/zone-limits", lambda route: held.append(route))
        with page.expect_request("**/api/zone-limits"):
            page.evaluate("() => { window.before = zoneLimits; refreshZoneLimits(); }")   # 例如換材料之後那一次，回覆還在路上
        width.fill("0.5")    # 這時開始打框的寬，還沒確定
        with page.expect_response("**/api/zone-limits"):
            held[0].continue_()
        _release(held[1:])  # 攔截一直開著，拿掉 route 不會順手放掉後面又扣到的（test_gui_browser._open）
        page.unroute("**/api/zone-limits")
        page.wait_for_function("zoneLimits !== window.before")   # 判決收下了，但正在打字：不畫
        assert page.evaluate("zoneLimitsShown < zoneLimitsGeneration")
        expect(in_step(page, "#elevation-width")).to_have_value("0.5")
        expect(in_step(page, "#elevation-width")).to_be_focused()
        in_step(page, "#elevation-width").press("Enter")   # 確定：切、重判、畫
        # 切那一次要跟伺服器來回：等方案裡 z1 真的變成 0.5 寬再判（直接讀會在忙的機器上讀到切之前那一份）。
        page.wait_for_function("""() => { const z1 = (scheme.scene.surface_zones_by_wall.x0 || []).find(zone => zone.id === 'z1');
            return Boolean(z1) && Math.abs(z1.u_m[1] - z1.u_m[0] - 0.5) < 1e-9; }""")
        _settled(page)
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_verdict_arriving_mid_drag_waits_for_the_mouse_and_replies_out_of_order_are_dropped(tmp_path: Path,
                                                                                              browser: Browser) -> None:
    """拖框拖到一半判決回來：先收著不重畫（重畫會換掉正在拖的那張圖），放開滑鼠才畫，框照樣切成。
    兩次判決倒序回來：晚到的舊判決丟掉，畫面上是最新那次。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})  # 這一題不考左右對稱，明寫關著
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _settled(page)
        held: list[Route] = []
        in_step(page, "#elevation-frame").scroll_into_view_if_needed()   # 滑鼠座標以視窗為準
        page.route("**/api/zone-limits", lambda route: held.append(route))
        with page.expect_request("**/api/zone-limits"):
            page.evaluate("() => { refreshZoneLimits(); }")
        frame = in_step(page, "#elevation-frame").bounding_box()
        assert frame is not None
        page.mouse.move(frame["x"] + 2, frame["y"] + frame["height"] - 2)
        page.mouse.down()
        page.mouse.move(frame["x"] + frame["width"] * 0.3, frame["y"] + frame["height"] * 0.6, steps=4)
        with page.expect_response("**/api/zone-limits"):
            held[0].continue_()
        page.wait_for_function("zoneLimitsReceived === zoneLimitsGeneration")
        assert page.evaluate("[elevationDrawing(), zoneLimitsShown < zoneLimitsGeneration]") == [True, True]   # 收下了，但還在拖：不畫
        _release(held[1:])  # 同 test_a_late_verdict_never_eats_a_half_typed_box_size：後面又扣到的先放掉
        page.unroute("**/api/zone-limits")
        with page.expect_response("**/api/zone-cut") as cut:
            page.mouse.up()
        assert cut.value.ok, cut.value.text()
        page.wait_for_function("!document.querySelector('main').inert")
        assert sorted(str(zone["id"]) for zone in _zones(page, "x0")) == ["auto1", "auto2", "z1"]

        # 倒序：先發的那次最後才回來，丟掉；畫面上是後發的那次。
        page.wait_for_function("zoneLimitsReceived === zoneLimitsGeneration")
        held.clear()
        page.route("**/api/zone-limits", lambda route: held.append(route))
        page.evaluate("() => { refreshZoneLimits(); refreshZoneLimits(); }")   # 兩次都在同一拍送出
        for _ in range(200):                                                   # 等攔截收齊兩個請求（最多 10 秒）
            if len(held) == 2:
                break
            page.wait_for_timeout(50)
        assert len(held) == 2
        newest = cast(int, page.evaluate("zoneLimitsGeneration"))
        with page.expect_response("**/api/zone-limits"):
            held[1].continue_()
        page.wait_for_function("zoneLimitsShown === zoneLimitsGeneration")
        with page.expect_response("**/api/zone-limits"):
            held[0].continue_()
        _release(held)  # 扣著的整份放掉再拿掉攔截（攔截一直開著，拿掉不會順手放行，test_gui_browser._open）
        page.unroute("**/api/zone-limits")
        assert page.evaluate("[zoneLimitsShown, zoneLimitsReceived]") == [newest, newest]
        assert watched.page_errors == [] and watched.console_errors == []


def test_send_to_search_waits_for_the_verdict_and_refuses_when_the_check_failed(tmp_path: Path, browser: Browser) -> None:
    """「開始挑材料」等最新那次判決；檢查沒做成（斷線）就照講、不存不跳——伺服器開跑那邊雖然還會擋，這頁不先存一份過去。"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        no_autosave(page)  # 考的是紅著時開始挑材料不存不跳；自動存檔照存畫面上的草稿，另有考卷
        in_step(page, "#elevation-wall-x0").click()
        choose_mode(page, "x0", "whole_wall", "search")
        _settled(page)
        page.route("**/api/zone-limits", lambda route: route.abort())
        page.evaluate("() => { refreshZoneLimits(); }")
        in_step(page, "#zone-to-search").click()
        expect(in_step(page, "#zone-to-search-note")).to_contain_text("限制沒檢查成")  # 送出那一路的回話（searchNote）
        assert page.url == f"{base}/?step=03"
        assert not (tmp_path / "designs" / "room109.json").exists()
        assert watched.page_errors == []


def test_waiting_for_the_verdict_on_a_request_that_already_came_back_lets_the_page_breathe(tmp_path: Path,
                                                                                         browser: Browser) -> None:
    """等最新判決時，手上那一個請求已經回來、判決卻還不是最新（世代號又往前了）：不准在同一個已經好了的請求上空轉。
    空轉只讓出微任務、不讓出事件迴圈，計時器、網路回覆都進不來，整頁卡死（雲端考卷關分頁卡 30 分鐘，#1265）。
    這裡把手上那一個換成會數次數的「已經好了」的請求（數到 1000 次就放它走，考卷不會跟著卡死），再排一個計時器 100 毫秒後重問：
    讓出事件迴圈的話，計時器會跑、新的一次回來、等待結束，那個舊請求只被等了幾次。"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _settled(page)
        spins = page.evaluate("""async () => {
          let calls = 0;
          zoneLimitsRequest = {then(resolve) {
            calls += 1;
            if (calls >= 1000) zoneLimitsReceived = zoneLimitsGeneration;
            resolve();
          }};
          zoneLimitsGeneration += 1;
          setTimeout(() => { refreshZoneLimits(); }, 100);
          await settledZoneLimits();
          return calls;
        }""")
        assert spins < 10, f"在同一個已經回來的請求上空轉了 {spins} 次"
        _settled(page)
        assert watched.page_errors == []


def test_a_plain_click_does_not_leave_drawing_stuck_and_a_limit_still_shows_the_verdict(tmp_path: Path, browser: Browser) -> None:
    """只點一下沒拖（收尾那條路會先重畫）不讓「拖框中」卡住；之後改上限，判決照樣畫上去。
    （以前接著考這一面、房間兩格總厚度按 Tab／Enter 之後焦點放回；那兩格拿掉了，深度只在每一區設，老闆 11-29。）"""
    _write(tmp_path, room109_document())
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        choose_fixed(page, "x0", "z1", DEEP, one_side=True)  # 舊做法表只改 z1 一區；小框左右對稱開著會連 z2 一起選，這一題不考左右對稱
        choose_mode(page, "x0", "auto1", "search")
        _settled(page)
        in_step(page, "#elevation-frame").scroll_into_view_if_needed()
        box = in_step(page, "#elevation [data-zone-id=auto1]").bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        assert page.evaluate("elevationDrawing()") is False
        edit_depth(page, "x0", "z1", "10")
        _red(page, "z1")
        edit_depth(page, "x0", "z1", "")
        _clear(page, "z1")

        assert watched.page_errors == [] and watched.console_errors == []


def test_which_limit_blocks_each_group_and_a_zone_nothing_fits_goes_red(tmp_path: Path, browser: Browser) -> None:
    """#1082 段 2-4：交給搜尋的區逐組寫出生效上限與哪一條擋住（個案哪一層／材料組自己）；比某一組最淺排法還淺，
    那一組標「不可用」但不擋；准用的組全放不下才紅、擋「開始挑材料」。用正式網頁入口起、109 號房，截圖存證。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})  # 這一題不考左右對稱，明寫關著
    (tmp_path / "materials.json").write_text(_deep_user_library(), encoding="utf-8")
    with shared_real_server(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        choose_fixed(page, "x0", "z1", PRESET)
        choose_mode(page, "x0", "auto1", "search")
        # 一開始只帶三種內建玻璃棉＋不貼（#1176）：使用者材料要在小框自己加進來，勾的排在最後（第 4 組、編號 3）。
        edit_candidates(page, "x0", "auto1", add=("deep_rock_wool",))
        assert _modes(page, "x0")["auto1"]["allowed"] == ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none",
                                                          "deep_rock_wool"]
        # 這一塊 0.2：玻璃棉照個案（這一塊）擋，使用者材料自己 0.15 比較嚴、寫「材料組自己的上限擋住」。
        edit_depth(page, "x0", "auto1", "20")
        _clear(page, "z1")
        expect(page.locator("#depth-target-x0-auto1-0")).to_have_text(
            "48K 玻璃棉（可調厚度與空腔）：生效 0.2 公尺（這一塊的上限擋住；材料組自己 0.3 公尺比較寬）")
        expect(page.locator("#depth-target-x0-auto1-3")).to_have_text(
            "深背岩棉（自填）：生效 0.15 公尺（材料組自己的上限擋住；0.2 公尺（這一塊的上限）比較寬）")
        # 這一塊 0.06：比使用者材料最淺排法 0.08 還淺，那一組不可用（橘字、不擋），玻璃棉照樣可用。
        edit_depth(page, "x0", "auto1", "6")
        _clear(page, "auto1")
        unusable = page.locator("#depth-target-x0-auto1-3")
        expect(unusable).to_have_text("深背岩棉（自填）：不可用——深度上限 0.06 公尺（這一塊的上限）比這一組最淺排法 0.08 公尺還淺（個案上限擋住）")
        expect(unusable).to_have_class("limit-warn")
        shots = Path(os.environ.get("AOSR_SHOTS") or tmp_path)  # 給了資料夾就把截圖存去那裡（證據），沒給存暫存
        in_step(page, "#elevation-panel").screenshot(path=str(shots / "depth-which-limit.png"))
        # 這一塊 0.03：每一組都放不下（「不貼」不算救）→ 紅、擋開始挑材料，原文講哪一條擋。
        edit_depth(page, "x0", "auto1", "3")
        _red(page, "auto1")
        # 右欄正列著前牆：那一句寫在 auto1 底下（紅字），總述只指過去（#1265 單元 3 之二收尾第二趟 A；原本在總述裡考同樣兩段字）。
        nothing_fits = in_step(page, "#wall-zone-x0-auto1 .limit-lines")
        expect(nothing_fits).to_contain_text("程式能選的材料沒有一種放得進深度上限，這一區什麼都貼不上")
        expect(nothing_fits).to_contain_text("0.03 公尺（這一塊的上限）比這一組最淺排法 0.05 公尺還淺")
        assert limits_summary(page) == []
        in_step(page, "#elevation-panel").screenshot(path=str(shots / "depth-nothing-fits-red.png"))
        assert watched.page_errors == [] and watched.console_errors == []


def test_changing_the_list_rechecks_the_limits(tmp_path: Path, browser: Browser) -> None:
    """審查 11-15：在小框套用候選清單跟改做法一樣重判限制；不然深度上限那一欄每一組的生效上限、
    紅燈、「開始挑材料」停不停用都是改之前的判決（改之前就這樣，這一支把清單變成到處都能改，一起補）。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})  # 這一題不考左右對稱，明寫關著
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        choose_mode(page, "x0", "z1", "search")
        edit_depth(page, "x0", "z1", "8")
        expect(page.locator("#depth-target-x0-z1-0")).to_contain_text("48K 玻璃棉")
        expect(page.locator("#depth-target-x0-z1-2")).to_contain_text("96K 玻璃棉")
        edit_candidates(page, "x0", "z1", remove=("glass_wool_48k",))
        _settled(page)
        expect(page.locator("#depth-target-x0-z1-0")).to_contain_text("24K 玻璃棉")
        expect(page.locator("#depth-target-x0-z1-2")).to_have_count(0)
        # 0.03：剩下兩種玻璃棉都放不下→紅、擋開始挑材料；清單只留「不貼」就不判這一項，紅燈跟著熄、按鈕跟著恢復。
        edit_depth(page, "x0", "z1", "3")
        _red(page, "z1")
        edit_candidates(page, "x0", "z1", remove=("glass_wool_24k",))
        edit_candidates(page, "x0", "z1", remove=("glass_wool_96k",))
        _settled(page)
        _clear(page, "z1")
        assert watched.page_errors == [] and watched.console_errors == []



GROUPS_EVERYTHING = ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none", "deep_rock_wool"]


def _nothing_fits_room(tmp_path: Path) -> None:
    """前牆整面最佳化材料（三種玻璃棉、不貼、深背岩棉），房間預設上限 3 公分：每一組都放不下，整面紅。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off", "room_max_depth_m": 0.03,
                                     "zones": {"x0": {"whole_wall": {"mode": "search", "allowed": GROUPS_EVERYTHING}}}})
    (tmp_path / "materials.json").write_text(_deep_user_library(), encoding="utf-8")


def _times_in_right_column(page: Page, sentence: str) -> int:
    return cast(int, page.evaluate("text => document.getElementById('elevation-list').innerText.split(text).length - 1", sentence))


def test_a_zone_where_nothing_fits_says_each_group_once_in_the_whole_right_column(tmp_path: Path, browser: Browser) -> None:
    """#1265 單元 3 之二收尾第二趟 A：前牆整面最佳化材料、房間預設上限 3 公分，每一組都放不下（整面紅）。
    整個右欄（含上方總述）每一組那一句只出現 1 次：寫在那一區底下的紅字；總述不抄、改指到那一區；逐組那幾行不再列一遍。
    上限從哪裡來照樣看得到（舊存檔的房間預設讀進來折成這一塊的，老闆 11-29）。換到左牆，前牆那幾句畫面上看不到，總述照列。
    這一塊放寬到 6 公分：不紅、只有深背岩棉放不下，
    逐組那幾行照舊在（告訴人搜尋會跳過哪一組）。資料是考卷自己編的（109 號房、深背岩棉那一筆使用者材料）。"""
    _nothing_fits_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _settled(page)
        sentences = cast(list[str], page.evaluate("zoneLimits.caps.x0.whole_wall.targets.map(target => target.text)"))
        refusal = cast(list[str], page.evaluate("zoneLimits.refusals"))
        assert len(sentences) == 4 and len(refusal) == 1, (sentences, refusal)
        assert limits_summary(page) == []
        expect(in_step(page, "#wall-zone-x0-whole_wall #limit-x0-whole_wall-0")).to_contain_text(sentences[0])
        # 逐組那幾句收在「看每一種為什麼」裡：點開才看得到，看得到的整欄只一次。
        page.locator("#limit-x0-whole_wall-0 summary").click()
        for sentence in sentences:
            assert _times_in_right_column(page, sentence) == 1, sentence
        expect(page.locator("[id^=depth-target-x0-whole_wall-]")).to_have_count(0)
        badge = in_step(page, "#elevation .zone-number.zone-red ellipse")
        expect(badge).to_have_css("fill", "rgb(247, 173, 162)")
        expect(in_step(page, "#wall-zone-what-x0-whole_wall")).to_contain_text("總厚度最多 30 mm（這一塊）")
        in_step(page, "#elevation-wall-y0").click()
        assert limits_summary(page) == ["A-1：" + _head(refusal[0].removeprefix("A-1："))]
        in_step(page, "#elevation-wall-x0").click()
        edit_depth(page, "x0", "whole_wall", "6")
        limits_all_clear(page)
        expect(page.locator("[id^=depth-target-x0-whole_wall-]")).to_have_count(4)
        expect(page.locator("#depth-target-x0-whole_wall-3")).to_have_class("limit-warn")
        assert watched.page_errors == [] and watched.console_errors == []


def test_while_a_recut_is_checked_the_summary_keeps_the_zone_lines_no_zone_shows(tmp_path: Path, browser: Browser) -> None:
    """同上那一間：在前牆畫一個框，新的判決還在路上。上一版判決紅的是「整面」，那一區已經不在右欄（換成新切的幾區），
    底下沒有人寫那一條——總述照抄，不准說寫在那一區底下而把它藏掉。新的判決回來照新的寫。"""
    _nothing_fits_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _settled(page)
        refusal = cast(list[str], page.evaluate("zoneLimits.refusals"))
        held: list[Route] = []
        page.route("**/api/zone-limits", lambda route: held.append(route))
        _drag(page, LY, LZ, (0.02, 0.02), (1.0, 1.2))
        page.wait_for_function("!document.querySelector('main').inert && !inputBusy && zoneLimitsReceived !== zoneLimitsGeneration")
        assert held, "限制檢查應該還在路上"
        expect(in_step(page, "#wall-zone-x0-whole_wall")).to_have_count(0)
        line = "A-1：" + _head(refusal[0].removeprefix("A-1："))
        assert limits_summary(page) == [line]
        _release(held)
        page.unroute("**/api/zone-limits")
        _settled(page)
        assert line not in limits_summary(page)
        assert watched.page_errors == []

def _numbered_zones_room(tmp_path: Path) -> None:
    """前牆切成四塊，代號有兩個是純數字（"10"、"2"，瀏覽器會把純數字的鍵排到前面），那兩塊最佳化材料；左牆整面也由程式
    最佳化。房間預設上限 3 公分：那三區每一組都放不下，都紅（前牆同一面兩區紅）。資料是考卷自己編的。"""
    document = room109_document()
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])["surface_zones_by_wall"])
    width, height = LY, LZ
    zones["x0"] = [{"area": "rectangle", "id": zone_id, "u_m": [col * width / 2, width if col else width / 2],
                    "v_m": [row * height / 2, height if row else height / 2],
                    "material": {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}}
                   for zone_id, (col, row) in zip(["10", "z1", "2", "z2"], [(0, 0), (0, 1), (1, 0), (1, 1)], strict=True)]
    _write(tmp_path, document)
    search = {"mode": "search", "allowed": GROUPS_EVERYTHING}
    design = {"schema_version": "aosr.zone_design.v1", "scheme_id": "room109", "left_right_symmetry": "off", "room_max_depth_m": 0.03,
              "zones": {"x0": {"10": search, "2": search}, "y0": {"whole_wall": search}}}
    (tmp_path / "designs").mkdir(exist_ok=True)
    (tmp_path / "designs" / "room109.json").write_text(json.dumps(design), encoding="utf-8")
    (tmp_path / "materials.json").write_text(_deep_user_library(), encoding="utf-8")


def test_two_red_zones_with_number_codes_on_one_wall_point_below_and_other_walls_stay_listed(tmp_path: Path,
                                                                                              browser: Browser) -> None:
    """#1265 單元 3 之二收尾第三趟順手（審查建議 3）：同一面兩區紅、代號是純數字跟英數混排（瀏覽器把 "2"、"10" 排到前面，
    判決 refusals 照伺服器的順序）。正在看前牆：總述指到「各區底下」、兩區照號碼列名，前牆那兩條不抄；別面（左牆）那一條照抄。
    換到左牆：前牆那兩條照抄、左牆那一條改指到那一區底下。每一區底下寫的是它自己那一條。"""
    _numbered_zones_room(tmp_path)
    with _serve(tmp_path) as base, _open(browser, base, viewport_width=1440) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        in_step(page, "#elevation-wall-x0").click()
        _settled(page)
        assert cast(list[str], page.evaluate("Object.keys(zoneLimits.zones.x0)"))[:2] == ["2", "10"], "瀏覽器應該把純數字代號排到前面"
        refusal = cast(list[str], page.evaluate("zoneLimits.refusals"))
        mine = {key: cast(list[str], page.evaluate(f"zoneLimits.zones.x0['{key}'].filter(l => l.level === 'red').map(l => l.text)"))
                for key in ("2", "10")}
        left = cast(list[str], page.evaluate("zoneLimits.zones.y0.whole_wall.filter(l => l.level === 'red').map(l => l.text)"))
        assert [len(mine["2"]), len(mine["10"]), len(left)] == [1, 1, 1] and len(refusal) == 3, (mine, left, refusal)
        order = cast(list[str], page.evaluate("window.zoneFaceZones('x0').filter(i => ['2', '10'].includes(i.key)).map(i => i.key)"))
        names = [cast(str, page.evaluate(f"zoneCalled('x0', '{key}')")) for key in order]
        # 正在看前牆：前牆兩區寫在各區底下，點開的清單只列左牆那一條；不露代號。
        summary = page.locator("#zone-limits-summary")
        assert limits_summary(page) == [f"D-1：{_head(left[0])}"]
        # 三區的那一條原文一字不差（都是房間預設擋住、同一張清單），所以不數整欄出現幾次：總述上面已逐字比過，這裡比每一區底下
        # 各自一條、就是它自己那一條；前牆兩條帶區名的 refusals 原文不在總述裡（上面逐字比已經排除，這裡明寫一次）。
        for key in ("2", "10"):
            expect(in_step(page, f"#wall-zone-x0-{key} .limit-lines p")).to_have_text([_head(mine[key][0])])
        assert refusal[0] not in summary.inner_text() and refusal[1] not in summary.inner_text()
        in_step(page, "#elevation-wall-y0").click()
        _settled(page)
        # 換到左牆：前牆兩區同一句，併成一句、照號碼列名。
        assert mine["2"] == mine["10"]
        assert limits_summary(page) == [f"{'、'.join(names)}：{_head(mine['2'][0])}"]
        expect(in_step(page, "#wall-zone-y0-whole_wall #limit-y0-whole_wall-0 > p")).to_have_text(_head(left[0]))
        assert watched.page_errors == [] and watched.console_errors == []


def _deep_user_library() -> str:
    """最淺排法 0.08 m（最薄 0.05 m＋空腔下界 0.03 m）、自己的上限 0.15 m 的使用者可最佳化材料。"""
    from pydantic import TypeAdapter

    from aosr.materials import library

    adapter: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
    entry = adapter.validate_python({
        "kind": "optimizable", "id": "deep_rock_wool", "label": "深背岩棉（自填）", "provenance": "model", "source": "自填",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.03, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15})
    return library.dump_user_library((entry,))


def test_a_newer_verdict_wakes_whoever_still_waits_on_the_older_request(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 Astra M9：限制檢查先問一次（考卷扣著、一直不回），有人開始等判決（settledZoneLimits，「開始挑材料」、
    選區、選整面都靠它）；接著又問一次，這一次先回來、收下了。等判決的要被這一份叫醒（修前它一直等那一個舊請求，舊的不回就永遠卡著，
    從「套用並開始挑材料」進來時整頁一直鎖著）。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _settled(page)
        before = cast(int, page.evaluate("zoneLimitsGeneration"))
        held: list[Route] = []
        page.route("**/api/zone-limits", lambda route: held.append(route), times=1)
        page.evaluate("""() => { void refreshZoneLimits(); window.limitsWaited = false;
            settledZoneLimits().then(() => { window.limitsWaited = true; }); }""")
        _until_held(page, held, "第一次限制檢查應該扣在路上")
        page.evaluate("void refreshZoneLimits()")
        page.wait_for_function("before => zoneLimitsGeneration === before + 2 && zoneLimitsReceived === zoneLimitsGeneration", arg=before)
        try:
            page.wait_for_function("window.limitsWaited === true", timeout=3_000)
            woke = True
        except PlaywrightTimeoutError:
            woke = False
        _release(held)  # 扣著的那一次放掉（times=1 已用完，不另拿掉攔截）
        assert woke, "新的判決已經收下了，等判決的還卡在扣著的那一次舊請求"
        assert watched.page_errors == []


def test_a_verdict_marked_stale_is_not_handed_out_before_the_next_one_comes_back(tmp_path: Path, browser: Browser) -> None:
    """逐塊審主線第五步 agy N6：判決通過之後標成舊的（staleZoneLimits：切牆、改做法、換方案都先標、過一下才重問），新的一次還沒送出。
    這時等判決的（settledZoneLimits）不准立刻拿舊的那一份回來放行「開始挑材料」或選區；等新問的那一次回來才回（修前立刻回舊判決）。"""
    _write_room109_design(tmp_path, {"left_right_symmetry": "off"})
    with _serve(tmp_path) as base, _open(browser, base) as watched:
        page = watched.page
        _open_scheme(page, "room109")
        _settled(page)
        assert page.evaluate("zoneLimitsFresh() && zoneLimits.status") == "checked"
        page.evaluate("""() => { staleZoneLimits(); window.limitsBack = null;
            settledZoneLimits().then(() => { window.limitsBack = zoneLimitsFresh(); }); }""")
        page.wait_for_timeout(500)
        early = page.evaluate("window.limitsBack")
        page.evaluate("void refreshZoneLimits()")
        page.wait_for_function("window.limitsBack !== null")
        assert early is None, "判決已標成舊的、新的一次還沒送出，等判決的就拿舊判決回來了"
        assert page.evaluate("window.limitsBack") is True
        assert watched.page_errors == []
