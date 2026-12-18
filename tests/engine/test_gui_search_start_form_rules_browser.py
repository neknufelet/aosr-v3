"""02 開跑頁的表單判準與畫面（主線審查第一步，包二）：同一頁自己判自己越界、顯示取位被當成輸入、錯的格子沒擋開跑、
晚到的設定蓋掉剛打的字、不對稱的喇叭被畫成對稱。

方案是考卷自編的（``flow_project`` 的書架腳架方案，6 × 4 × 3 m）；開服務那一層換成假的，搜尋命令列不真跑。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Request, Route, expect

from aosr.gui.input_setup import default_furniture
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _clean, _serve
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_search_jobs import NAME, Record, _body
from tests.engine.test_gui_search_start_browser import _menu, _wait_held
from tests.engine.test_gui_search_plan_speakers_browser import _asymmetric
from tests.engine.test_gui_search_start_posture_previous_browser import _previous
from tests.engine._search_tab import on_tab
from tests.engine.test_gui_search_start_ia02_browser import _data, _default, _no_mode, _settings


def _edit(data_dir: Path) -> tuple[Path, Record]:
    path = data_dir / "schemes" / f"{NAME}.json"
    return path, cast(Record, json.loads(path.read_text(encoding="utf-8")))


# 頁面上這一份方案「離兩支喇叭水平中點最近的牆」（同 wall_words._nearest；平手取 x0、xL、y0、yL 先出現的）。考卷的前提是
# 「選的前牆是不是最近那面」，不能再拿 front_wall_guess 當它：#1573 起表單前牆預設改看主位面向，不再是最近那面。
NEAREST = ("(() => { const f = window.searchFacts(); if (!f) return null; const [a, b] = f.speakers_m;"
           " const x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2;"
           " const d = {x0: x, xL: f.room_m.Lx - x, y0: y, yL: f.room_m.Ly - y};"
           " return Object.keys(d).reduce((best, wall) => d[wall] < d[best] ? wall : best); })()")


def test_a_search_front_wall_across_the_speakers_is_judged_by_the_ranges_not_the_now_fields(browser: Browser, tmp_path: Path) -> None:
    """第 33 條：兩支喇叭靠 x0（x = 1），搜尋前牆改選垂直的 y0。「現在」那幾格改從 y0 量，間距、離喇叭都變成 0（紅框照留，
    改那幾格照樣不准存）；但候選範圍合法、伺服器也收，頁底橘鈕不准被「現在」那幾格擋住（修前講「兩支喇叭超出側牆、座位超出後牆」不給按）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#front-wall").select_option("y0")
        expect(page.locator("#now-spacing")).to_have_value("0")
        expect(page.locator("#now-spacing")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_have_text("")
        expect(page.locator("#start")).to_be_enabled()
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        assert cast(Record, _settings(data_dir)["layout"])["front_wall"] == "y0"
        _clean(page, watched.page_errors + watched.console_errors)


def test_an_untouched_ear_height_is_sent_at_the_precision_the_scheme_has(browser: Browser, tmp_path: Path) -> None:
    """第 35 條：方案主位耳高 1.2345 m，格子取到公分顯示 1.23；不碰耳高、座位可搬就開跑——送去搜的耳高要是方案的 1.2345，
    不是顯示的 1.23（修前顯示取位被當成輸入，候選與採用都寫回 1.23）。"""
    data_dir = _data(tmp_path)
    path, document = _edit(data_dir)
    for point in cast(list[Record], cast(Record, document["receiver_set"])["points"]):
        cast(list[float], point["position_m"])[2] = 1.2345
    path.write_text(json.dumps(document), encoding="utf-8")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#ear-height")).to_have_value("1.23")
        expect(page.locator("#start")).to_be_enabled()
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert cast(Record, _settings(data_dir)["layout"])["ear_height_m"] == 1.2345
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_surrounding_distance_outside_the_room_keeps_the_start_button_from_running(browser: Browser, tmp_path: Path) -> None:
    """第 36 條前半：周圍點離主位填 8 m（出房間），畫面講「這麼遠周圍點會超出房間」、沒存；這時按橘鈕不准照舊的周圍點開跑
    （修前開始閘門不看這一格，照開）。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        on_tab(page, "#around-distance").fill("8")
        on_tab(page, "#around-distance").press("Tab")
        expect(page.locator("#now-message")).to_have_text("這麼遠周圍點會超出房間")
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_contain_text("還沒存")
        page.wait_for_timeout(300)
        assert launcher.launched == []
        # 改成房裡放得下的距離、存好之後照常開跑（不是一擋就永遠擋）。
        on_tab(page, "#around-distance").fill("0.3")
        on_tab(page, "#around-distance").press("Tab")
        page.wait_for_function("window.pendingSaves() === null")
        expect(page.locator("#around-distance")).to_have_value("0.3")
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_fixed_cloud_angle_out_of_range_keeps_the_start_button_from_running(browser: Browser, tmp_path: Path) -> None:
    """第 36 條後半：天雲角度固定，填 95°，右欄講「傾角要在 −90° 到 90° 之間」、沒存；這時按橘鈕不准拿方案裡舊的角度開跑
    （修前沒有待存的改動，開始閘門照開）。"""
    data_dir = _data(tmp_path)
    path, document = _edit(data_dir)
    document["furniture"] = [*cast(list[Record], document["furniture"] or []), default_furniture("ceiling_cloud", document)]
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    launcher = FakeLauncher()
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        on_tab(page, "#tilt-fixed").click()
        expect(on_tab(page, "#cloud-angle")).to_be_visible()
        on_tab(page, "#cloud-angle").fill("95")
        on_tab(page, "#cloud-angle").press("Tab")
        expect(page.locator("#cloud-message")).to_have_text("傾角要在 −90° 到 90° 之間")
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_contain_text("還沒存")
        page.wait_for_timeout(300)
        assert launcher.launched == []
        # 改成合法的角度、存好之後照常開跑（不是一擋就永遠擋）。
        on_tab(page, "#cloud-angle").fill("12.5")
        on_tab(page, "#cloud-angle").press("Tab")
        expect(page.locator("#cloud-message")).to_have_text("已存")
        on_tab(page, "#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        assert len(launcher.launched) == 1
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize("how", ["reread", "reread_fails", "switched"])
def test_start_pressed_while_the_just_saved_scheme_is_being_reread_is_not_swallowed(
        browser: Browser, tmp_path: Path, how: str) -> None:
    """#1993 雲端紅：天雲角度剛寫「已存」，頁面正在重讀同一份方案，這時橘鈕還亮著、按得下去。重讀的回覆由考卷扣住，不靠機器快慢：
    reread＝按了之後才放行，這一按要算數、剛好開跑一次（修前當成沒選方案擋掉，那一句又被重讀清掉，按了像沒按）；
    reread_fails＝重讀失敗，不准開跑，講得出讀不到；switched＝等的時候換讀了別份，不准拿哪一份去開跑，講明是換了方案。"""
    data_dir = _data(tmp_path)
    path, document = _edit(data_dir)
    document["furniture"] = [*cast(list[Record], document["furniture"] or []), default_furniture("ceiling_cloud", document)]
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    path.with_name("other.json").write_text(json.dumps(document | {"scheme_id": "other"}, ensure_ascii=False), encoding="utf-8")
    launcher = FakeLauncher()
    held: list[Route] = []
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        on_tab(page, "#tilt-fixed").click()
        expect(on_tab(page, "#cloud-angle")).to_be_visible()
        page.wait_for_function("window.pendingSaves() === null")
        page.route(f"**/api/search-jobs/schemes/{NAME}", lambda route: held.append(route))
        on_tab(page, "#cloud-angle").fill("12.5")
        on_tab(page, "#cloud-angle").press("Tab")
        reread = _wait_held(page, held)
        expect(page.locator("#cloud-message")).to_have_text("已存")
        on_tab(page, "#start").click()
        expect(page.locator("#start-message")).to_have_text("等右欄改的存好…")
        assert launcher.launched == []  # 還沒重讀完，不准先拿舊的開跑
        if how == "reread":
            reread.continue_()
            expect(page.locator("#job-state")).to_contain_text("開跑中")
        elif how == "reread_fails":
            reread.fulfill(status=503, json={"error": "考卷：方案讀不到"})
            page.wait_for_function("window.pendingSaves() === null && !window.searchStarting()")
            expect(page.locator("#scheme-message")).to_have_text("考卷：方案讀不到")
            expect(page.locator("#start")).to_be_disabled()
        else:
            _menu(page)
            on_tab(page, "#scheme-pick").select_option("other")
            on_tab(page, "#load-scheme").click()
            expect(page.locator("#scheme-message")).to_have_text("已讀方案「other」")
            reread.continue_()
            expect(page.locator("#start-message")).to_have_text(
                f"等的時候換讀了別份方案，「{NAME}」這次沒有開跑；要跑現在這一份就再按一次")
        page.wait_for_timeout(300)
        assert len(launcher.launched) == (1 if how == "reread" else 0)
        if how != "reread_fails":  # 503 那一次瀏覽器自己會在主控台記一條
            _clean(page, watched.page_errors + watched.console_errors)


def test_the_budget_at_the_page_bottom_waits_with_the_form_for_the_previous_settings(browser: Browser, tmp_path: Path) -> None:
    """第 37 條：讀方案時上一場設定（沒搜過就是進階預設）還在路上，表單收著，頁底「最多幾題」也要停用——修前那一格打得進字，
    晚到的設定一回來就把剛打的 999 蓋成預設題數。放回來之後照常可填、是預設題數。"""
    data_dir = _data(tmp_path)
    held: list[Route] = []
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        page.route("**/api/search-jobs/previous", lambda route: held.append(route))
        page.goto(f"{url}/search-start?scheme={NAME}")
        route = _wait_held(page, held)
        expect(page.locator("#facts-list li")).not_to_have_count(0)
        expect(page.locator("#form-block")).to_be_hidden()
        expect(page.locator("#budget")).to_be_disabled()
        route.continue_()
        expect(on_tab(page, "#form-block")).to_be_visible()
        expect(page.locator("#budget")).to_be_enabled()
        expect(page.locator("#budget")).to_have_value(str(_default("placement_search.budget")))
        _clean(page, watched.page_errors + watched.console_errors)


def test_the_default_ranges_around_a_far_seat_do_not_fail_the_same_page_check(browser: Browser, tmp_path: Path) -> None:
    """第 47 條：認不出模式（沒有家具）、喇叭離前牆 1 m、主位離喇叭 4.3 m（房深 6 m）。什麼都沒改，自動放的範圍不准被同一頁判越界：
    離喇叭最遠要扣掉離前牆最遠（1.5 m），放 4.5 m（修前扣的是現在的 1 m，放 4.8 m，接著自己講「座位超出後牆」、橘鈕不給按）。"""
    data_dir = _no_mode(_data(tmp_path))
    path, document = _edit(data_dir)
    for point in cast(list[Record], cast(Record, document["receiver_set"])["points"]):
        cast(list[float], point["position_m"])[0] += 2.1  # 主位 3.2 → 5.3、周圍點 3.3 → 5.4，都還在房裡
    path.write_text(json.dumps(document), encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-listen")).to_have_value("4.3")
        expect(page.locator("#front-high")).to_have_value("1.5")
        expect(page.locator("#listen-high")).to_have_value("4.5")
        expect(page.locator("#range-message")).to_have_text("")
        expect(page.locator("#start")).to_be_enabled()
        _clean(page, watched.page_errors + watched.console_errors)


def test_on_a_front_wall_the_speakers_do_not_stand_on_the_ear_height_still_saves_and_start_goes_through(
        browser: Browser, tmp_path: Path) -> None:
    """包二審查 M2：兩支喇叭靠 x0，搜尋前牆改選 y0，耳高 1.2 改 1.1 按 Tab——耳高要存進方案、「現在」那三格停用並在底下講
    「現在位置是照另一面牆量的，不影響開跑」，按橘鈕照樣送檢查（修前那三格紅框擋住存檔：耳高默默沒存、沒訊息，
    開跑又被「紅框或右欄講的那一格先改好」擋下，但那幾格在這面牆上根本改不好）。"""
    data_dir = _no_mode(_data(tmp_path))
    path, document = _edit(data_dir)
    placed = [cast(list[float], point["position_m"])[:2] for point in cast(list[Record], cast(Record, document["receiver_set"])["points"])]
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#ear-height")).to_have_value("1.2")
        page.locator("#more").evaluate("details => { details.open = true; }")
        on_tab(page, "#front-wall").select_option("y0")
        expect(page.locator("#now-spacing")).to_have_value("0")
        for name in ("#now-front", "#now-spacing", "#now-listen"):
            expect(page.locator(name)).to_be_disabled()
        expect(page.locator("#ear-height")).to_be_enabled()
        expect(page.locator("#now-away")).to_have_text("現在位置是照另一面牆量的，不影響開跑")
        expect(on_tab(page, "#now-away")).to_be_visible()
        on_tab(page, "#ear-height").fill("1.1")
        on_tab(page, "#ear-height").press("Tab")
        page.wait_for_function("window.searchFacts()?.primary_m?.[2] < 1.15")
        stored = cast(list[Record], cast(Record, json.loads(path.read_text(encoding="utf-8"))["receiver_set"])["points"])
        assert [cast(list[float], point["position_m"])[2] for point in stored] == [1.1, 1.1]
        # 只改了耳高：主位與周圍點的水平位置照舊。#2001：修前存檔照選的 y0 對齊左右，把主位拉到兩支喇叭的連線上
        # （主位疊在喇叭中點、伺服器定不出前牆，檢查每跑都 400；考卷只等請求送出，本機 400 晚到、雲端慢才撞上）。
        assert [cast(list[float], point["position_m"])[:2] for point in stored] == placed
        expect(page.locator("#ear-height")).not_to_have_attribute("aria-invalid", "true")
        with page.expect_response(lambda response: response.request.method == "POST" and response.url.endswith("/preview")) as checked:
            on_tab(page, "#start").click()
        assert checked.value.ok, checked.value.text()
        expect(page.locator("#job-state")).to_contain_text("開跑中")
        expect(page.locator("#start-message")).not_to_contain_text("先改好")
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize(("field", "typed", "speakers", "seat_x"), [
    ("#now-listen", "1.5", [(3.6, 1.7), (3.6, 2.9)], 5.1),
    ("#now-spacing", "1.4", [(3.6, 1.6), (3.6, 3.0)], 3.2),
    ("#now-front", "1.2", [(1.2, 1.7), (1.2, 2.9)], 0.8),
], ids=["listen", "spacing", "front"])
def test_a_now_edit_after_another_tab_moved_the_speakers_still_centres_the_seat(
        browser: Browser, tmp_path: Path, field: str, typed: str, speakers: list[tuple[float, float]], seat_x: float) -> None:
    """#2007 第 1 輪審查 F1：前牆 x0、左右對稱開著，頁面開著時另一分頁把兩支喇叭存成 (3.6, 1.7)／(3.6, 2.9)（主位
    (3.2, 2.0) 不動，照 x0 量離喇叭變 −0.4）；這一頁不重讀，照自己看到的舊位置改離喇叭／間距／離前牆按 Tab。存檔從伺服器
    那一份量起，主位照 #1863 跟著兩支喇叭的中點 y = 2.3（修前把「量不出現在位置就不對齊」套到所有編輯：存檔前那一份量
    不出位置，就略過對齊，主位留在 y = 2.0、偏喇叭中線 30 公分；只改耳高時才不對齊，見上一題）。"""
    data_dir = _no_mode(_data(tmp_path))
    _, document = _edit(data_dir)
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        expect(page.locator("#now-spacing")).to_have_value("1.2")
        expect(page.locator("#now-listen")).to_have_value("2.2")
        expect(page.locator("#seat-symmetry")).to_contain_text("左右對稱已開")
        moved = cast(dict[str, Record], document["speakers"])
        moved["left"]["x"], moved["left"]["y"], moved["right"]["x"], moved["right"]["y"] = 3.6, 1.7, 3.6, 2.9
        other_tab = page.request.put(f"{url}/api/schemes/{NAME}", data=document)
        assert other_tab.ok, other_tab.text()
        with page.expect_response(lambda response: response.request.method == "PUT" and "/api/schemes/" in response.url) as saved:
            on_tab(page, field).fill(typed)
            on_tab(page, field).press("Tab")
        assert saved.value.ok, saved.value.text()
        page.wait_for_function("window.pendingSaves() === null")
        stored = cast(Record, json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")))
        placed = cast(dict[str, Record], stored["speakers"])
        assert [placed[side][key] for side in ("left", "right") for key in ("x", "y")] == pytest.approx([v for xy in speakers for v in xy])
        points = {cast(str, point["receiver_id"]): cast(list[float], point["position_m"])
                  for point in cast(list[Record], cast(Record, stored["receiver_set"])["points"])}
        assert points["main"] == pytest.approx([seat_x, 2.3, 1.2])
        assert points["side"] == pytest.approx([seat_x + 0.1, 2.3, 1.2])
        _clean(page, watched.page_errors + watched.console_errors)


@pytest.mark.parametrize("how", ["moved", "previous", "facing_elsewhere"])
def test_the_now_fields_stay_editable_on_a_measurable_front_wall_that_is_not_the_nearest_one(
        browser: Browser, tmp_path: Path, how: str) -> None:
    """包二複查 M-A：前牆選 x0、量得出現在位置（間距 1.2、離喇叭 2.2），但離兩支喇叭最近的牆是 y0——「現在」三格照樣可改、
    改了存得進去（修前只要選的牆不是最近那面就停用：拖不動、只能選錯牆或重新整理）。兩條路走到這一步：
    moved＝開頁時喇叭在 x = 1，離前牆改 2.1（過了半寬，存好重讀後最近的牆變 y0，同一份重讀不重設前牆）；
    previous＝喇叭與座位本來就在 x = 2.1／4.3，上一場設定的前牆是 x0（不是最近那面），開頁帶入；
    facing_elsewhere＝同 previous，但主位挪到 (2.5, 3.5)：主位面向 y0，表單前牆預設也是 y0（#1573 起預設看面向），選的 x0
    不是預設那面、照樣量得出（間距 1.6、離喇叭 0.4）——M-A 修前停用三格是拿選的牆比 front_wall_guess，#1573 之後只有選的牆
    跟面向不同時才咬得到這個錯，前兩組的主位都面向 x0。"""
    data_dir = _no_mode(_data(tmp_path))
    path, document = _edit(data_dir)
    settings = _body()
    cast(Record, settings["layout"])["front_wall"] = "x0"
    if how != "moved":  # 同 moved 存好之後的位置：兩支喇叭、主位、周圍點一起往裡 1.1 m
        for speaker in cast(dict[str, Record], document["speakers"]).values():
            speaker["x"] = 2.1
        for point in cast(list[Record], cast(Record, document["receiver_set"])["points"]):
            at = cast(list[float], point["position_m"])
            at[0] = {"main": 4.3, "side": 4.4}[cast(str, point["receiver_id"])]
            if how == "facing_elsewhere":
                at[0], at[1] = {"main": 2.5, "side": 2.6}[cast(str, point["receiver_id"])], 3.5
        path.write_text(json.dumps(document), encoding="utf-8")
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        if how != "moved":
            page.route("**/api/search-jobs/previous", lambda route: route.fulfill(json=_previous(settings, stage_one=False)))
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#form-block")).to_be_visible()
        if how == "moved":
            expect(page.locator("#now-front")).to_have_value("1")
            on_tab(page, "#now-front").fill("2.1")
            on_tab(page, "#now-front").press("Tab")
            page.wait_for_function(f"{NEAREST} === 'y0'")
            page.wait_for_function("window.pendingSaves() === null")
        assert page.evaluate(f"[{NEAREST}, document.getElementById('front-wall').value]") == ["y0", "x0"]
        if how == "facing_elsewhere":
            assert page.evaluate("window.searchFacts().front_wall_guess") == "y0"
        expect(page.locator("#now-front")).to_have_value("2.1")
        for name in ("#now-front", "#now-spacing", "#now-listen"):
            expect(page.locator(name)).to_be_enabled()
        assert page.evaluate("document.getElementById('now-away')?.textContent ?? ''") == ""
        on_tab(page, "#now-spacing").fill("1.6")
        on_tab(page, "#now-spacing").press("Tab")
        page.wait_for_function("window.pendingSaves() === null")
        speakers = cast(dict[str, Record], json.loads(path.read_text(encoding="utf-8"))["speakers"])
        assert [(speakers[name]["x"], speakers[name]["y"]) for name in ("left", "right")] == [(2.1, 1.2), (2.1, 2.8)]
        expect(page.locator("#now-spacing")).to_have_value("1.6")
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_typed_front_distance_that_puts_the_shallower_speaker_through_the_wall_is_flagged_and_not_saved(
        browser: Browser, tmp_path: Path) -> None:
    """包二複查 L2 補（格子打字）：兩支喇叭不一樣深（左 x = 0.8、右 x = 1.2，平均 1），「現在」離前牆打 0.1——平均還在房裡，
    但較淺的左喇叭會到 −0.1（牆外）：當場紅框、右欄講「有一支喇叭會超出前牆」、不送存檔（修前只核平均大於 0，照送，
    被伺服器拒收）。改打 0.5（兩支都在牆內）照常存：左 0.3、右 0.7。"""
    data_dir = _no_mode(_data(tmp_path))
    path = _asymmetric(data_dir)
    before = path.read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        saves: list[str] = []

        def record(request: Request) -> None:
            if request.method == "PUT" and "/api/schemes/" in request.url:
                saves.append(request.url)

        page.on("request", record)
        on_tab(page, "#now-front").fill("0.1")
        on_tab(page, "#now-front").press("Tab")
        expect(page.locator("#now-front")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_contain_text("有一支喇叭會超出前牆")
        page.wait_for_function("window.pendingSaves() === null")
        assert saves == []
        assert path.read_bytes() == before
        on_tab(page, "#now-front").fill("0.5")
        on_tab(page, "#now-front").press("Tab")
        expect(page.locator("#now-front")).not_to_have_attribute("aria-invalid", "true")
        page.wait_for_function("window.pendingSaves() === null")
        speakers = cast(dict[str, Record], json.loads(path.read_text(encoding="utf-8"))["speakers"])
        assert (speakers["left"]["x"], speakers["right"]["x"]) == (0.3, 0.7)
        expect(page.locator("#range-message")).not_to_contain_text("有一支喇叭會超出前牆")
        _clean(page, watched.page_errors + watched.console_errors)


def test_on_the_nearest_wall_a_seat_between_the_speakers_and_the_wall_locks_the_now_fields_and_the_ear_height_still_saves(
        browser: Browser, tmp_path: Path) -> None:
    """包二複查 M-A 補考卷（現行行為的釘子，協調方 12-03 接受）：前牆 x0 就是離兩支喇叭最近的那面（喇叭 x = 1），但主位在
    x = 0.5——座位在喇叭跟前牆之間，照這面牆量出的離喇叭是 −0.5，「現在」三格量不出能用的值：停用、底下講
    「現在位置是照另一面牆量的，不影響開跑」，耳高照樣可改、存得進去（M-A 之前只看前牆是不是最近那面，這裡三格可改）。"""
    data_dir = _no_mode(_data(tmp_path))
    path, document = _edit(data_dir)
    for point in cast(list[Record], cast(Record, document["receiver_set"])["points"]):
        cast(list[float], point["position_m"])[0] = {"main": 0.5, "side": 0.6}[cast(str, point["receiver_id"])]
    path.write_text(json.dumps(document), encoding="utf-8")
    # 主位在喇叭後面朝 +x，表單前牆預設是面向的 xL（#1573）；這一題要的前牆是最近那面 x0：照 M-A 那題用上一場設定帶入
    # （前牆那一格收在進階裡，畫面上看不到、選不到）
    settings = _body()
    cast(Record, settings["layout"])["front_wall"] = "x0"
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank", fake_clock=True) as watched:
        page = watched.page
        page.route("**/api/search-jobs/previous", lambda route: route.fulfill(json=_previous(settings, stage_one=False)))
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(on_tab(page, "#form-block")).to_be_visible()
        assert page.evaluate(f"[{NEAREST}, document.getElementById('front-wall').value]") == ["x0", "x0"]
        expect(page.locator("#now-listen")).to_have_value("-0.5")
        for name in ("#now-front", "#now-spacing", "#now-listen"):
            expect(page.locator(name)).to_be_disabled()
        expect(page.locator("#now-away")).to_have_text("現在位置是照另一面牆量的，不影響開跑")
        expect(page.locator("#ear-height")).to_be_enabled()
        on_tab(page, "#ear-height").fill("1.1")
        on_tab(page, "#ear-height").press("Tab")
        page.wait_for_function("window.pendingSaves() === null")
        stored = cast(list[Record], cast(Record, json.loads(path.read_text(encoding="utf-8"))["receiver_set"])["points"])
        assert [cast(list[float], point["position_m"]) for point in stored] == [[0.5, 2.0, 1.1], [0.6, 2.0, 1.1]]
        _clean(page, watched.page_errors + watched.console_errors)


def test_a_typed_front_distance_that_puts_the_deeper_speaker_through_the_back_wall_is_flagged_and_not_saved(
        browser: Browser, tmp_path: Path) -> None:
    """包二複查 L2 補（格子打字後牆）：兩支喇叭不一樣深（左 x = 0.8、右 x = 1.2，平均 1），房深 6 m，「現在」離前牆打 5.9——
    平均還在房裡，但較深的右喇叭會到 6.1（後牆外）：當場紅框、右欄講「有一支喇叭會超出後牆」、不送存檔
    （修前只核平均不超過房深，離前牆那一格不紅框）。"""
    data_dir = _no_mode(_data(tmp_path))
    path = _asymmetric(data_dir)
    before = path.read_bytes()
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, f"{url}/search-start?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#now-front")).to_have_value("1")
        saves: list[str] = []

        def record(request: Request) -> None:
            if request.method == "PUT" and "/api/schemes/" in request.url:
                saves.append(request.url)

        page.on("request", record)
        on_tab(page, "#now-front").fill("5.9")
        on_tab(page, "#now-front").press("Tab")
        expect(page.locator("#now-front")).to_have_attribute("aria-invalid", "true")
        expect(page.locator("#range-message")).to_contain_text("有一支喇叭會超出後牆")
        page.wait_for_function("window.pendingSaves() === null")
        assert saves == []
        assert path.read_bytes() == before
        _clean(page, watched.page_errors + watched.console_errors)
