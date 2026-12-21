"""02 正式介面升級（#2009，Florian 2026-12-16 第 2／3 波拍板的預覽稿）：用一場真的搜完的資料（``_placement_ui_cases``：
自編 6 × 4 × 3 m 書架腳架房、左牆一扇玻璃窗、右牆與後牆各一扇實心木門，四組細算都是真的結果格式）在瀏覽器考：

- 結果區：第 1～N 組單選卡片連動下面每一塊；擺位小平面、低頻三項、四區早期反射；整寬一張圖，標題列兩個分頁
  「低頻曲線／早期反射 0–20 ms」，沒有全頻圖；兩頁一樣高、方向鍵與 aria-selected、換頁不換組；
- 改了用途或門窗處置（P0）：黃框「需要重新搜」、頁底那一句、採用鈕原生停用三個同一個狀態，卡片照樣能點來比；改回去就解開；
  正常採用把選的那一組帶到 03（網址與 sessionStorage）；
- 平面與曲線的座位點數照實際點清單（P1）；比較表最低＝底線加字、綠只表示達標、黃只表示超過，表上方並排兩種用途門檻（P1）；
- 調擺位首屏 1280 × 800 整間房、主位、兩支喇叭都看得到，左右字在方塊外，放大後照樣能拖、一鍵看全圖（P1）；
- 頂列右端「開新房間、目前方案、材料庫」；1120 寬門窗全展開字不掉；四種寬度圖上的字不重疊、不超出、不被切。

數字全是考卷自編的，不是哪一間真的房間（#314）。"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Page, Request, Response, Route, expect

from aosr.reporting.result import SchemeResult
from tests.engine._placement_ui_cases import finished_search
from tests.engine.test_gui_browser import Watched, _open, browser as browser
from tests.engine.test_gui_gradient_browser import _serve
from tests.engine.test_gui_search_jobs import NAME, Record
from tests.engine.test_gui_search_results_late_browser import _answer, _job, _placed, _rows, _until
from tests.engine.test_gui_search_start_ia02_browser import _data
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_stage_one_handoff import Room, moved
from tests.engine.test_low_frequency_response_reload import saved as saved

STUDIO = "professional_control_room_rfz"
HOME = "dedicated_two_channel_listening_room"
WIDTHS = [(1120, 760), (1280, 800), (1440, 900), (1920, 1080)]
FIRST_LOAD_MS = 60_000


@contextmanager
def _board(browser: Browser, tmp_path: Path, result: SchemeResult, size: tuple[int, int] = (1280, 800), *,
           body: Record | None = None, launcher: FakeLauncher | None = None,
           facts: Record | None = None) -> Iterator[tuple[Watched, str, Path]]:
    """搜完四組的資料夾（``body`` 是那一場開跑的本文多給的）、起網頁、照 ``size`` 開 02，等結果區（卡片、小平面、低頻圖）畫好才交出去。
    ``facts``：讀方案的回覆照伺服器真的那一份，再蓋上這幾格（01 帶過來的提醒，由 01 那一段真的寫出來）。"""
    data_dir = tmp_path / "data"
    launcher = launcher or FakeLauncher()
    finished_search(data_dir, result, body=body, launcher=launcher, compact=True)
    with _serve(data_dir, launcher) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.route(lambda address: "step=03" in address, lambda route: route.fulfill(status=204))
        if facts is not None:
            def merged(route: Route) -> None:
                if route.request.method != "GET":
                    route.continue_()
                    return
                reply = route.fetch()
                route.fulfill(response=reply, json=cast(Record, reply.json()) | facts)
            page.route(f"{url}/api/search-jobs/schemes/{NAME}", merged)
        page.goto(f"{url}/search-start?scheme={NAME}")
        _drawn(page)
        yield watched, url, data_dir


def _drawn(page: Page) -> None:
    # 開頁第一次等結果區：四份 12 MB 的細算結果要讀完才回（#2017：雲端忙時超過預設 5 秒），照本倉開頁等結果的慣例給 60 秒。
    expect(page.locator("#pv-board")).to_be_visible(timeout=FIRST_LOAD_MS)
    expect(page.locator("#pr-list button")).to_have_count(4)
    expect(page.locator("#pv-plan svg")).to_be_visible()
    expect(page.locator("#pv-low svg")).to_be_visible()
    expect(page.locator("#room-block")).to_be_visible()
    page.wait_for_function("() => window.searchSchemeName() !== null && document.querySelectorAll('#pv-compare tbody tr').length === 8")


def _quiet(watched: Watched) -> None:
    assert watched.page_errors == [], watched.page_errors
    assert watched.console_errors == [], watched.console_errors
    assert watched.page.evaluate("() => document.documentElement.scrollWidth <= document.documentElement.clientWidth"), "頁面有橫向捲動"


def _chosen(page: Page) -> list[bool]:
    return cast(list[bool], page.locator("#pr-list button").evaluate_all("nodes => nodes.map((node) => node.getAttribute('aria-pressed') === 'true')"))


def _stale_off(page: Page) -> None:
    expect(page.locator("#pr-stale")).to_be_hidden()
    expect(page.locator("#pr-stale-foot")).to_be_hidden()
    expect(page.locator("#use-first")).to_be_enabled()
    expect(page.locator("#use-first")).to_have_attribute("aria-disabled", "false")


def _stale_on(page: Page, reason: str) -> None:
    expect(page.locator("#pr-stale")).to_be_visible()
    expect(page.locator("#pr-stale")).to_contain_text(reason)
    expect(page.locator("#pr-stale")).to_contain_text("要重新搜才能用")
    expect(page.locator("#pr-stale-foot")).to_have_text("舊擺位只供比較，請重新搜")
    expect(page.locator("#pr-stale-foot")).to_be_visible()
    expect(page.locator("#use-first")).to_be_disabled()
    expect(page.locator("#use-first")).to_have_attribute("aria-disabled", "true")


def _no_trip_to_03(page: Page, act: str) -> None:
    trips: list[str] = []

    def seen(request: Request) -> None:
        if "step=03" in request.url:
            trips.append(request.url)
    page.on("request", seen)
    page.evaluate(act)
    page.wait_for_timeout(300)
    page.remove_listener("request", seen)
    assert trips == [], trips


# ---- 結果區 ----

def test_cards_drive_the_plan_values_and_a_two_tab_chart_without_a_full_band_chart(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, _, _):
        page = watched.page
        assert _chosen(page) == [True, False, False, False]
        expect(page.locator("#pr-ranking-title")).to_have_text("這間房搜出的擺位（第 1～4 組）")
        # 沒有全頻圖：舊的那一塊（3D 與頻率曲線）整塊收著，圖只有新的這一張。
        expect(page.locator("#pr-visuals")).to_be_hidden()
        expect(page.get_by_role("img", name="頻率曲線")).to_have_count(1)
        for word in ("超低頻", "中低頻", "座位穩定度"):
            expect(page.locator("#pv-split")).to_contain_text(word)
        expect(page.locator("#pv-split")).to_contain_text("30–100\u00a0Hz")
        expect(page.locator("#pv-zones .pv-zone")).to_have_count(4)
        for word in ("前", "側", "後", "上下"):
            expect(page.locator("#pv-zones")).to_contain_text(word)
        low, refl = page.locator("#pv-tab-low"), page.locator("#pv-tab-refl")
        expect(page.locator("#pv-board").get_by_role("tablist")).to_have_count(1)
        expect(low).to_have_attribute("aria-selected", "true")
        expect(refl).to_have_attribute("aria-selected", "false")
        expect(low).to_have_text("低頻曲線")
        expect(refl).to_have_text("早期反射 0–20 ms")
        height = page.locator(".pv-chart-box").evaluate("box => box.getBoundingClientRect().height")
        # 1280 × 800 頁頂不捲：結果區的兩分頁圖整張看得到。
        assert page.locator("#pv-low svg").evaluate("svg => svg.getBoundingClientRect().bottom") <= 800
        # 方向鍵換頁、焦點跟著走；換頁不換組。
        page.locator("#pr-list button").nth(1).click()
        expect(page.locator("#pv-plan-title")).to_have_text("第 2 組擺位")
        low.focus()
        page.keyboard.press("ArrowRight")
        expect(refl).to_have_attribute("aria-selected", "true")
        expect(refl).to_be_focused()
        expect(page.locator("#pv-refl svg")).to_be_visible()
        expect(page.locator("#pv-low")).to_be_hidden()
        assert _chosen(page) == [False, True, False, False]
        expect(page.locator("#pv-refl svg")).to_have_attribute("aria-label", "第 2 組主位早期反射：0–20 ms，比直達聲低多少")
        assert page.locator(".pv-chart-box").evaluate("box => box.getBoundingClientRect().height") == height
        # 04 那一張的豎線樣子：門檻一個數字一條線，時間窗畫到 20 ms。
        thresholds = cast(list[float], page.evaluate(
            "() => [...new Set(Object.values(window.searchFacts().purposes.find((p) => p.name === window.searchFacts().purpose).thresholds_db))]"))
        expect(page.locator("#pv-refl line.limit")).to_have_count(len(thresholds))
        expect(page.locator("#pv-refl text.tick").filter(has_text="20\u00a0ms")).to_have_count(1)
        expect(page.locator("#pv-legend")).to_contain_text("門檻")
        page.keyboard.press("Home")
        expect(low).to_have_attribute("aria-selected", "true")
        page.keyboard.press("End")
        expect(refl).to_have_attribute("aria-selected", "true")
        page.keyboard.press("ArrowLeft")
        expect(low).to_have_attribute("aria-selected", "true")
        assert _chosen(page) == [False, True, False, False]
        # 卡片方向鍵換組，下面跟著換。
        page.locator("#pr-list button").nth(1).focus()
        page.keyboard.press("ArrowRight")
        assert _chosen(page) == [False, False, True, False]
        expect(page.locator("#pv-plan-title")).to_have_text("第 3 組擺位")
        expect(page.locator("#pv-compare thead th.on")).to_have_text("第 3 組")
        _quiet(watched)


def test_hovering_the_low_chart_reads_frequency_seat_and_db(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, _, _):
        page = watched.page
        hit = page.locator("#pv-low rect.hit")
        box = hit.bounding_box()
        assert box is not None
        page.mouse.move(box["x"] + box["width"] * 0.4, box["y"] + box["height"] * 0.5)
        tip = page.locator("#pv-tip")
        expect(tip).to_be_visible()
        expect(tip).to_have_text(re.compile(r"^\d+(\.\d)?\u00a0Hz · .+ · [+−-]?\d+\.\d\u00a0dB$"))
        _quiet(watched)


def test_seat_counts_on_the_plan_and_the_curves_come_from_the_point_lists(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, url, _):
        page = watched.page
        detail = cast(Record, page.request.get(f"{url}/api/search-jobs").json())
        job_id = cast(str, cast(list[Record], detail["jobs"])[0]["job_id"])
        found = cast(Record, page.request.get(f"{url}/api/search-jobs/{job_id}/placements/0").json())
        placed = cast(Record, found["placed"])
        curves = [curve for curve in cast(list[Record], found["curves"]) if not curve.get("primary") and curve.get("points")]
        main = cast(list[float], placed["primary_m"])
        flat = {(round(point[0], 3), round(point[1], 3)) for key, point in cast(dict[str, list[float]], placed["receivers"]).items()}
        flat.discard((round(main[0], 3), round(main[1], 3)))
        plan_points, curve_points = len(flat), len(curves)
        assert page.locator("#pv-plan circle.around").count() == plan_points
        assert page.locator("#pv-low polyline.around").evaluate_all("nodes => new Set(nodes.map((n) => n.dataset.seat)).size") == curve_points
        if plan_points == curve_points:
            expect(page.locator("#pv-plan-side")).to_contain_text(f"周圍 {plan_points}\u00a0個座位點")
            expect(page.locator("#pv-legend")).to_contain_text(f"周圍 {curve_points}\u00a0點")
        else:
            expect(page.locator("#pv-plan-side")).to_contain_text(f"平面顯示 {plan_points}\u00a0點")
            expect(page.locator("#pv-legend")).to_contain_text(f"曲線共 {curve_points}\u00a0點")
        expect(page.locator("#pv-low svg")).to_have_attribute("aria-label", re.compile(f"周圍 {curve_points} 個座位點"))
        _quiet(watched)


def test_compare_table_marks_the_lowest_in_words_and_colours_only_pass_or_over(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, url, _):
        page = watched.page
        table = page.locator("#pv-compare")
        lines = table.locator("tbody tr").evaluate_all("rows => rows.map((row) => row.dataset.line)")
        assert lines == ["超低頻", "中低頻", "座位穩定度", "早期反射", "殘響時間", "音色平衡", "左右聲道匹配", "總代價"]
        expect(page.locator("#pv-purposes")).to_contain_text("搜尋時用家用聆聽室門檻")
        expect(page.locator("#pv-purposes")).to_contain_text("目前用家用聆聽室門檻檢視")
        # 列名旁小註寫明是原始量測值與單位（指揮 12-18 核准 C）。
        expect(table.locator('tr[data-line="殘響時間"] th small')).to_contain_text("量測值")
        expect(table.locator('tr[data-line="殘響時間"] th small')).to_contain_text("秒")
        expect(table.locator('tr[data-line="音色平衡"] th small')).to_contain_text("dB")
        expect(table.locator('tr[data-line="左右聲道匹配"] th small')).to_contain_text("dB")
        expect(table.locator('tr[data-line="殘響時間"] td.lowest')).to_have_count(0)
        # 總代價照伺服器那一份（排序、分數一個數字都不動）。
        rows = cast(Record, page.request.get(f"{url}/api/search-jobs/{_latest(page, url)}/placements").json())
        totals = [f"{cast(float, row['total']):.3f}" for row in cast(list[Record], rows["rows"])]
        shown = table.locator('tr[data-line="總代價"] td').all_inner_texts()
        assert [text.replace("最低", "").strip() for text in shown] == totals
        lowest = table.locator("td.lowest")
        assert lowest.count() >= 1
        for index in range(lowest.count()):
            cell = lowest.nth(index)
            expect(cell.locator(".pv-low-mark")).to_have_text("最低")
            assert "underline" in cast(str, cell.evaluate("cell => getComputedStyle(cell).textDecorationLine"))
        # 綠字只給「全部達標」、黃字只給「超過 … dB」：表上別的格子不准是這兩個顏色。
        colours = cast(list[Record], table.locator("td").evaluate_all(
            "cells => cells.map((cell) => ({cls: cell.className, text: cell.textContent, colour: getComputedStyle(cell).color}))"))
        ok = {cast(str, cell["colour"]) for cell in colours if " ok" in cast(str, cell["cls"])}
        over = {cast(str, cell["colour"]) for cell in colours if " over" in cast(str, cell["cls"])}
        for found in colours:
            classes, text, colour = cast(str, found["cls"]), cast(str, found["text"]), cast(str, found["colour"])
            if " ok" in classes:
                assert text.startswith("全部達標"), found
            elif " over" in classes:
                assert "超過" in text, found
            else:
                assert colour not in ok | over, found
        _quiet(watched)


def _latest(page: Page, url: str) -> str:
    listing = cast(Record, page.request.get(f"{url}/api/search-jobs").json())
    return cast(str, cast(list[Record], listing["jobs"])[0]["job_id"])


def test_rows_from_an_older_file_without_the_new_fields_show_not_provided(browser: Browser, tmp_path: Path) -> None:
    """舊結果檔（#1990 契約）：擺位列沒有三項低頻、四區反射、量測值——照講「未提供」，不填 0、不標最低，頁面不壞。"""
    data_dir = _data(tmp_path)
    placed = _placed(data_dir, 0.1)
    rows = _rows()
    rows["rows"] = [cast(list[Record], rows["rows"])[0], {**cast(list[Record], rows["rows"])[0], "trial": 1, "total": 0.5}]
    rows["trials"] = [[0, 0.5], [1, 0.6]]
    replies: dict[str, object] = {"/api/search-jobs": {"jobs": [_job("j1")]}, "/api/search-jobs/j1/placements": rows,
                                  "/api/search-jobs/j1/placements/0": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed},
                                  "/api/search-jobs/j1/placements/1": {"curves": [], "reflections": {"error": "考卷沒給"}, "placed": placed}}
    with _serve(data_dir, FakeLauncher()) as url, _open(browser, "about:blank") as watched:
        page = watched.page
        _answer(page, url, replies, {})
        page.goto(f"{url}/search-start?scheme={NAME}")
        expect(page.locator("#pv-board")).to_be_visible()
        table = page.locator("#pv-compare")
        expect(table.locator("tbody tr")).to_have_count(8)
        for line in ("超低頻", "中低頻", "座位穩定度", "早期反射", "殘響時間", "音色平衡", "左右聲道匹配"):
            assert table.locator(f'tr[data-line="{line}"] td').all_inner_texts() == ["未提供", "未提供"], line
            expect(table.locator(f'tr[data-line="{line}"] td.lowest')).to_have_count(0)
        expect(page.locator("#pv-split")).to_contain_text("這一組沒有三項拆項")
        expect(page.locator("#pv-zones")).to_contain_text("這一組沒有存反射資料")
        expect(page.locator("#pv-low")).to_contain_text("這一組沒有存頻響")
        expect(page.locator("#use-first")).to_be_enabled()
        assert watched.page_errors == []


# ---- 改了用途或門窗就要重新搜（P0） ----

def test_switching_to_studio_locks_adopt_but_cards_still_compare_until_switched_back(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, _, data_dir):
        page = watched.page
        _stale_off(page)
        expect(page.locator("#ss-tab-room")).to_have_attribute("aria-pressed", "true")
        home, studio = page.locator(f'#purpose [data-purpose="{HOME}"]'), page.locator(f'#purpose [data-purpose="{STUDIO}"]')
        expect(home).to_have_text("家用聆聽室")
        expect(studio).to_have_text("專業控制室（RFZ）")
        expect(home).to_have_attribute("aria-pressed", "true")
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith(f"/api/schemes/{NAME}")):
            studio.click()
        expect(studio).to_have_attribute("aria-pressed", "true")
        assert json.loads((data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))["purpose"] == STUDIO
        _stale_on(page, "用途改成專業控制室（RFZ）")
        expect(page.locator("#pv-purposes")).to_contain_text("搜尋時用家用聆聽室門檻")
        expect(page.locator("#pv-purposes")).to_contain_text("目前用專業控制室（RFZ）門檻檢視")
        expect(page.locator("#pv-zone-title")).to_contain_text("專業控制室（RFZ）")
        # 卡片照樣能點來比；採用鈕滑鼠點、Enter 都不走。
        page.locator("#pr-list button").nth(2).click()
        assert _chosen(page) == [False, False, True, False]
        expect(page.locator("#pv-plan-title")).to_have_text("第 3 組擺位")
        # 改了用途、方案重讀過之後點別組，那一組的平面與曲線照樣讀得出來（比較要看得到東西）。
        expect(page.locator("#pv-plan svg")).to_be_visible()
        expect(page.locator("#pv-low svg")).to_be_visible()
        _stale_on(page, "用途改成專業控制室（RFZ）")
        _no_trip_to_03(page, "() => document.getElementById('use-first').click()")
        _no_trip_to_03(page, "() => document.getElementById('use-first').dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}))")
        page.locator("#use-first").focus()
        assert page.evaluate("() => document.activeElement?.id") != "use-first", "停用的採用鈕還接得到焦點"
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith(f"/api/schemes/{NAME}")):
            home.click()
        _stale_off(page)
        assert _chosen(page) == [False, False, True, False]
        _quiet(watched)


def test_changing_a_window_treatment_locks_adopt_until_it_is_set_back(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, _, _):
        page = watched.page
        window = page.locator('#openings [data-opening="y0:w1"]')
        door = page.locator('#openings [data-opening="yL:d1"]')
        assert window.locator("button[data-kind]").all_inner_texts() == ["原樣", "厚吸音窗簾", "軌道活動吸音板"]
        assert door.locator("button[data-kind]").all_inner_texts() == ["原樣", "厚門簾", "門面貼板"]
        expect(door).to_contain_text("吸音棉或聚酯纖維板")
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
            window.locator('[data-kind="sliding_panel"]').click()
        expect(window.locator('[data-kind="sliding_panel"]')).to_have_attribute("aria-pressed", "true")
        select = window.locator("select")
        expect(select).to_be_visible()
        assert select.locator("option").count() >= 2
        _stale_on(page, "左牆窗改成軌道活動吸音板")
        expect(page.locator('#pv-plan line.opening.treated[data-opening="y0:w1"]')).to_have_count(1)
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
            window.locator('[data-kind="original"]').click()
        _stale_off(page)
        _quiet(watched)


def test_adopting_carries_the_chosen_group_to_03(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, url, data_dir):
        page = watched.page
        page.locator("#pr-list button").nth(2).click()
        expect(page.locator("#use-first")).to_have_text("用第 3 組，下一步")
        with page.expect_request(lambda request: "step=03" in request.url) as trip:
            page.locator("#use-first").click()
        query = parse_qs(urlsplit(trip.value.url).query)
        assert query == {"step": ["03"], "scheme": [NAME], "placement": ["3"]}
        pick = cast(Record, json.loads(cast(str, page.evaluate("() => sessionStorage.getItem('aosr.placementPick')"))))
        assert pick["scheme"] == NAME and pick["placement"] == 3 and pick["job_id"] == _latest(page, url)
        assert pick["purpose"] == HOME
        rows = cast(Record, page.request.get(f"{url}/api/search-jobs/{pick['job_id']}/placements").json())
        third = cast(list[Record], rows["rows"])[2]
        assert (pick["trial"], pick["total"]) == (third["trial"], third["total"])
        assert watched.page_errors == []


# ---- 頂列、調擺位首屏、1120 門窗、四種寬度的字 ----

def test_top_bar_right_end_reads_new_room_scheme_then_materials(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, _, _):
        page = watched.page
        order = cast(list[str], page.evaluate("""() => {
          const top = document.querySelector('.app-top');
          const at = (node) => node ? [...top.querySelectorAll('*')].indexOf(node) : -1;
          const library = [...top.querySelectorAll('a')].find((a) => a.textContent.includes('材料庫'));
          return [['開新房間', at(top.querySelector('.top-new'))], ['目前方案', at(top.querySelector('[data-top-tools]'))], ['材料庫', at(library)]]
            .sort((a, b) => a[1] - b[1]).map(([name, index]) => index < 0 ? `沒有${name}` : name); }"""))
        assert order == ["開新房間", "目前方案", "材料庫"]
        _quiet(watched)


def test_edit_view_first_screen_at_1280_shows_the_whole_room_and_drags_when_zoomed(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved) as (watched, _, _):
        page = watched.page
        page.locator("#mode-edit").click()
        expect(page.locator("#mode-edit")).to_have_attribute("aria-pressed", "true")
        plan = page.locator("#ss-plan")
        expect(plan.locator("rect.room")).to_be_visible()
        boxes = cast(list[Record], page.evaluate("""() => [...document.querySelectorAll(
            '#ss-plan rect.room, #ss-plan [data-drag="now-speaker"], #ss-plan [data-drag="now-seat"]')].map((node) => {
              const box = node.getBoundingClientRect(); return {kind: node.getAttribute('class') + ':' + (node.dataset.drag || ''),
              left: box.left, top: box.top, right: box.right, bottom: box.bottom}; })"""))
        assert len([box for box in boxes if "now-speaker" in cast(str, box["kind"])]) == 2
        assert any("now-seat" in cast(str, box["kind"]) for box in boxes)
        for box in boxes:
            assert cast(float, box["top"]) >= 0 and cast(float, box["bottom"]) <= 800, box
            assert cast(float, box["left"]) >= 0 and cast(float, box["right"]) <= 1280, box
        # 左右兩個字寫在喇叭方塊外面，不壓在方塊上。
        overlaps = page.evaluate("""() => {
          const words = [...document.querySelectorAll('#ss-plan .speaker-word')].map((n) => n.getBoundingClientRect());
          const boxes = [...document.querySelectorAll('#ss-plan [data-drag="now-speaker"]')].map((n) => n.getBoundingClientRect());
          return {words: words.length, hit: words.some((w) => boxes.some((b) => w.left < b.right && b.left < w.right && w.top < b.bottom && b.top < w.bottom))}; }""")
        assert overlaps == {"words": 2, "hit": False}
        expect(page.locator("#ss-go")).to_be_in_viewport()
        zoom = page.locator("#plan-zoom")
        # 6 m 深的房間在 1280 × 800 要縮小才整間放得下：一定有放大鈕。
        expect(zoom).to_be_visible()
        expect(zoom).to_have_text("放大")
        zoom.click()
        expect(zoom).to_have_text("看全圖")
        expect(zoom).to_have_attribute("aria-pressed", "true")
        front = page.locator("#now-front")
        before = front.input_value()
        # 放大會整張重畫：等兩格動畫、把那一支捲到看得到的地方，再量它在哪裡（量的是重畫之後那一個）。
        page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
        speaker = plan.locator('[data-drag="now-speaker"]').first
        speaker.evaluate("node => node.scrollIntoView({block: 'center', inline: 'center'})")
        grip = speaker.bounding_box()
        assert grip is not None
        x, y = grip["x"] + grip["width"] / 2, grip["y"] + grip["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, y + 40, steps=5)
        page.mouse.up()
        expect(front).not_to_have_value(before)
        zoom.click()
        expect(zoom).to_have_text("放大")
        expect(zoom).to_have_attribute("aria-pressed", "false")
        page.locator("#mode-results").click()
        expect(page.locator("#pv-board")).to_be_visible()
        _quiet(watched)


TEXT_FITS = """() => {
  const fits = (node) => node.scrollWidth <= node.clientWidth + 1;
  const bad = [];
  for (const node of document.querySelectorAll('#room-block *')) {
    if (!node.getClientRects().length || ['OPTION', 'SELECT'].includes(node.tagName)) continue;
    if (!fits(node)) bad.push(`${node.tagName}.${node.className}: ${node.textContent.slice(0, 30)}`);
  }
  // 下拉收起來只看得到選的那一筆：放不下就要在下面一行整句寫出來（展開的清單是瀏覽器自己的，一筆一行、全名）。
  const canvas = document.createElement('canvas').getContext('2d');
  for (const select of document.querySelectorAll('#room-block select')) {
    const style = getComputedStyle(select), text = select.selectedOptions[0]?.textContent ?? '';
    canvas.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const room = select.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - 16;
    if (canvas.measureText(text).width <= room) continue;
    const line = document.querySelector(`#room-block [data-full="${select.dataset.list}"]`);
    if (!line || !line.getClientRects().length || line.textContent !== text) bad.push(`選單 ${select.dataset.list} 放不下、下面也沒寫全名：${text}`);
  }
  return bad;
}"""


def test_doors_and_windows_fully_open_at_1120_keep_every_word(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    with _board(browser, tmp_path, saved, (1120, 760)) as (watched, _, _):
        page = watched.page
        for opening, kind in (("y0:w1", "sliding_panel"), ("yL:d1", "door_face_absorber"), ("xL:d2", "heavy_curtain")):
            with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
                page.locator(f'#openings [data-opening="{opening}"] [data-kind="{kind}"]').click()
            expect(page.locator(f'#openings [data-opening="{opening}"] [data-kind="{kind}"]')).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#openings select")).to_have_count(2)
        # 選最長的那一筆：選完那一行照樣整句看得到。
        longest = cast(str, page.locator('#openings [data-list="y0:w1"]').evaluate(
            "select => [...select.options].sort((a, b) => b.textContent.length - a.textContent.length)[0].value"))
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")) as event:
            page.locator('#openings [data-list="y0:w1"]').select_option(longest)
        event.value.finished()
        assert event.value.status == 200
        page.wait_for_function("() => !window.pendingSaves()")
        expect(page.locator('#openings [data-list="y0:w1"]')).to_have_value(longest)
        page.wait_for_function("longest => window.searchOpeningChoices()?.find((item) => item.wall === 'y0' && item.key === 'w1')?.panel_entry === longest", arg=longest)
        assert page.evaluate(TEXT_FITS) == []
        _quiet(watched)


SVG_TEXT = """() => {
  const bad = [];
  for (const svg of document.querySelectorAll('#pv-board svg')) {
    if (!svg.getClientRects().length) continue;
    const frame = svg.getBoundingClientRect();
    const words = [...svg.querySelectorAll('text')].filter((t) => t.textContent.trim()).map((t) => ({t: t.textContent, b: t.getBoundingClientRect()}));
    for (const {t, b} of words) {
      if (b.left < frame.left - 0.5 || b.right > frame.right + 0.5 || b.top < frame.top - 0.5 || b.bottom > frame.bottom + 0.5) bad.push(`超出 ${t}`);
    }
    for (let i = 0; i < words.length; i++) for (let j = i + 1; j < words.length; j++) {
      const a = words[i].b, c = words[j].b;
      if (a.left < c.right - 0.5 && c.left < a.right - 0.5 && a.top < c.bottom - 0.5 && c.top < a.bottom - 0.5) bad.push(`重疊 ${words[i].t}／${words[j].t}`);
    }
  }
  return bad;
}"""


@pytest.mark.parametrize("size", WIDTHS, ids=[f"{w}x{h}" for w, h in WIDTHS])
def test_chart_words_do_not_overlap_or_spill_at_four_widths(browser: Browser, tmp_path: Path, saved: SchemeResult, size: tuple[int, int]) -> None:
    with _board(browser, tmp_path, saved, size) as (watched, _, _):
        page = watched.page
        assert page.evaluate(SVG_TEXT) == []
        page.locator("#pv-tab-refl").click()
        expect(page.locator("#pv-refl svg")).to_be_visible()
        assert page.evaluate(SVG_TEXT) == []
        # 數字跟單位不准拆兩行：表格格子、三項低頻、四區那幾格都量一次。
        split = page.evaluate("""() => [...document.querySelectorAll('#pv-board .num')].filter((node) => node.getClientRects().length)
            .filter((node) => new RegExp('\\\\d\\u00a0(Hz|dB|ms|m)').test(node.textContent)).filter((node) => {
              const range = document.createRange(); range.selectNodeContents(node);
              const lines = new Set([...range.getClientRects()].map((r) => Math.round(r.top))); return lines.size > 1
                && [...node.childNodes].length === 1; }).map((node) => node.textContent)""")
        assert split == []
        _quiet(watched)


# ---- 門窗處置跟著開跑；那一場用的跟現在選的一樣才能採用 ----

def test_searched_with_a_panel_but_now_original_is_stale_and_choosing_it_again_unlocks(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """那一場是照左牆窗貼軌道活動吸音板搜的，現在存著的是原樣：要重新搜；改回同一筆構造，舊擺位就能採用。"""
    panel = "glass_wool_48k_50mm"
    body: Record = {"openings": [{"wall": "y0", "key": "w1", "kind": "sliding_panel", "panel_entry": panel}]}
    with _board(browser, tmp_path, saved, body=body) as (watched, _, _):
        page = watched.page
        _stale_on(page, "左牆窗改成原樣")
        window = page.locator('#openings [data-opening="y0:w1"]')
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
            window.locator('[data-kind="sliding_panel"]').click()
        expect(window.locator("select")).to_have_value(panel)
        _stale_off(page)
        _quiet(watched)


def test_start_sends_the_chosen_treatment_and_the_search_gets_the_treated_room(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    launcher = FakeLauncher()
    with _board(browser, tmp_path, saved, launcher=launcher) as (watched, _, data_dir):
        page = watched.page
        door = page.locator('#openings [data-opening="yL:d1"]')
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
            door.locator('[data-kind="heavy_curtain"]').click()
        _stale_on(page, "右牆門改成厚門簾")
        before = len(launcher.launched)
        with page.expect_request(lambda request: request.method == "POST" and "/start" in request.url, timeout=15_000) as sent:
            page.locator("#start").click()
        asked = cast(list[Record], cast(Record, sent.value.post_data_json)["openings"])
        assert {"wall": "yL", "key": "d1", "kind": "heavy_curtain"} in asked
        assert all(item["kind"] == "original" for item in asked if (item["wall"], item["key"]) != ("yL", "d1"))
        for _ in range(200):
            if len(launcher.launched) > before:
                break
            page.wait_for_timeout(50)
        assert len(launcher.launched) == before + 1
        newest = max((data_dir / "search-jobs").iterdir(), key=lambda folder: (folder / "job.json").stat().st_mtime_ns)
        recorded = json.loads((newest / "openings.json").read_text(encoding="utf-8"))
        assert [(item["wall"], item["key"], item["treatment"]["kind"]) for item in recorded["openings"]
                if item["treatment"]["kind"] != "original"] == [("yL", "d1", "heavy_curtain")]
        assert json.loads((newest / "scheme.json").read_text(encoding="utf-8")) != json.loads(
            (data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8"))
        assert watched.page_errors == []


# ---- 01 帶過來的提醒（#1991／#1993，由 01 的採用與存檔真的寫出來） ----

def _from_01(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, changed: bool) -> Record:
    room = Room(tmp_path / "from-01", monkeypatch)
    document = room.adopt()
    room.save(document)
    if changed:
        room.save(moved(document, seat=0.3))
    facts = room.facts()
    source = cast(Record, facts["finalist_source"])
    assert source["matches"] is (not changed)
    return {"finalist_source": source, "early_reflections": facts["early_reflections"]}


@pytest.mark.parametrize("changed", [False, True], ids=["same", "changed-after-adopting"])
def test_carried_over_nearby_placements_and_early_reflections_from_01(
        browser: Browser, tmp_path: Path, saved: SchemeResult, monkeypatch: pytest.MonkeyPatch, changed: bool) -> None:
    carried = _from_01(tmp_path, monkeypatch, changed=changed)
    source, early = cast(Record, carried["finalist_source"]), cast(Record, carried["early_reflections"])
    nearby = cast(Record, source["nearby_placements"])
    with _board(browser, tmp_path, saved, facts=carried) as (watched, _, _):
        page = watched.page
        expect(page.locator("#pv-carry")).to_be_visible()
        same = page.locator("#pv-same")
        expect(same).to_contain_text(cast(str, source["note"]))
        expect(same).to_have_class("pv-same old" if changed else "pv-same ok")
        if changed:
            expect(same).to_contain_text("下面附近擺位的數字是原決賽那一間的，不是現在這一份")
        assert page.locator("#pv-nearby").evaluate("node => node.classList.contains('past')") is changed
        points = cast(list[Record], nearby["points"])
        extra = (1 if nearby.get("baseline") else 0) + (1 if cast(Record, nearby.get("summary") or {}).get("worst_change") else 0)
        expect(page.locator("#pv-nearby tbody tr")).to_have_count(len(points) + extra)
        for point in points:
            expect(page.locator("#pv-nearby tbody")).to_contain_text(cast(str, point["label"]))
        total = cast(Record, cast(Record, early["summary"])["total"])
        expect(page.locator("#pv-early")).to_contain_text(f"一階 {total['first_order']} 條")
        _quiet(watched)


# ---- 第 1 輪審查返工（PR #2011 F1–F7）：反例照審查報告重現，修前全紅 ----

def _hold(page: Page, pattern: str, method: str) -> list[Route]:
    """從此扣住 ``pattern`` 的 ``method`` 請求（考卷自己決定何時放）；別的方法照走。"""
    held: list[Route] = []

    def hold(route: Route) -> None:
        if route.request.method == method:
            held.append(route)
        else:
            route.fallback()
    page.route(pattern, hold)
    return held


def _trips(page: Page) -> list[str]:
    trips: list[str] = []
    page.on("request", lambda request: trips.append(request.url) if "step=03" in request.url else None)
    return trips


def test_r1_f1_a_treatment_still_saving_locks_adopt_at_once_and_enter_writes_nothing(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F1：門窗處置的存檔還在路上（扣住 PUT /openings），畫面一換就要黃框、頁底與採用停用；這時按 Enter、放行之後都不准寫回去 03。"""
    with _board(browser, tmp_path, saved) as (watched, url, data_dir):
        page = watched.page
        before = (data_dir / "schemes" / f"{NAME}.json").read_bytes()
        held = _hold(page, f"{url}/api/search-jobs/schemes/{NAME}/openings", "PUT")
        trips = _trips(page)
        page.locator('#openings [data-opening="y0:w1"] [data-kind="heavy_curtain"]').click()
        route = _until(page, held)
        _stale_on(page, "左牆窗改成厚吸音窗簾")
        page.evaluate("() => document.getElementById('use-first').focus()")
        page.keyboard.press("Enter")
        route.continue_()
        expect(page.locator('#openings [data-opening="y0:w1"] [data-kind="heavy_curtain"]')).to_have_attribute("aria-pressed", "true")
        page.wait_for_timeout(400)
        _stale_on(page, "左牆窗改成厚吸音窗簾")
        assert trips == [] and (data_dir / "schemes" / f"{NAME}.json").read_bytes() == before
        assert watched.page_errors == []


def test_r1_f1_a_purpose_still_saving_locks_adopt_and_a_failed_save_restores_cleanly(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F1：用途的 PUT 扣住時就已停用採用；那一筆存不成，用途、黃框與採用鈕一起乾淨復原。"""
    with _board(browser, tmp_path, saved) as (watched, url, _):
        page = watched.page
        held = _hold(page, f"{url}/api/schemes/{NAME}", "PUT")
        page.locator(f'#purpose [data-purpose="{STUDIO}"]').click()
        route = _until(page, held)
        _stale_on(page, "用途改成專業控制室（RFZ）")
        route.fulfill(status=500, json={"error": "考卷讓這一次存不進去"})
        expect(page.locator("#purpose-message")).to_contain_text("用途沒有改")
        expect(page.locator(f'#purpose [data-purpose="{HOME}"]')).to_have_attribute("aria-pressed", "true")
        _stale_off(page)
        assert watched.page_errors == []


def test_r1_f3_switching_cards_during_write_back_cannot_mix_groups_and_the_right_column_is_locked(
        browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F3：按「用第 1 組」後扣住寫回方案那一筆、改點第 3 組：寫回、網址與 sessionStorage 都要是第 1 組；寫回中用途與門窗不收改動。"""
    with _board(browser, tmp_path, saved) as (watched, url, _):
        page = watched.page
        held = _hold(page, f"{url}/api/schemes/{NAME}", "PUT")
        page.locator("#use-first").click()
        route = _until(page, held)
        page.locator("#pr-list button").nth(2).click()
        locked = page.locator("#openings button[data-kind], #purpose button").evaluate_all("nodes => nodes.every((node) => node.disabled)")
        sent = cast(Record, json.loads(cast(str, route.request.post_data)))
        with page.expect_request(lambda request: "step=03" in request.url) as trip:
            route.continue_()
        assert parse_qs(urlsplit(trip.value.url).query)["placement"] == ["1"]
        pick = cast(Record, json.loads(cast(str, page.evaluate("() => sessionStorage.getItem('aosr.placementPick')"))))
        first = cast(list[Record], cast(Record, page.request.get(f"{url}/api/search-jobs/{pick['job_id']}/placements").json())["rows"])[0]
        assert (pick["placement"], pick["trial"], pick["total"]) == (1, first["trial"], first["total"])
        found = cast(Record, page.request.get(f"{url}/api/search-jobs/{pick['job_id']}/placements/{first['trial']}").json())
        assert sent["speakers"] == cast(Record, found["placed"])["speakers"]
        assert locked, "寫回中右欄用途與門窗還收改動"
        assert watched.page_errors == []


def test_r1_f4_an_unreadable_record_of_the_search_locks_adopt(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F4（b）：那一場記的門窗處置讀不回（壞 JSON），不准當成全部原樣放行。"""
    body: Record = {"openings": [{"wall": "y0", "key": "w1", "kind": "original"}]}
    with _board(browser, tmp_path, saved, body=body) as (watched, _, data_dir):
        page = watched.page
        _stale_off(page)
        record = next(folder / "openings.json" for folder in (data_dir / "search-jobs").iterdir()
                      if (folder / "openings.json").is_file())
        record.write_text("{", encoding="utf-8")
        page.reload()
        _drawn(page)
        _stale_on(page, "讀不回")
        assert watched.page_errors == []


def test_r1_f4_an_unreadable_saved_choice_locks_adopt_and_start_until_reset(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F4（b）：方案旁邊存的門窗處置讀不回：採用停用、開跑不准默默省掉門窗處置；按「全部改回原樣」就地重設才解開。"""
    with _board(browser, tmp_path, saved) as (watched, _, data_dir):
        page = watched.page
        (data_dir / "search-openings").mkdir(exist_ok=True)
        (data_dir / "search-openings" / f"{NAME}.json").write_text("{", encoding="utf-8")
        page.reload()
        _drawn(page)
        _stale_on(page, "讀不回")
        starts: list[str] = []
        page.on("request", lambda request: starts.append(request.url) if request.method == "POST" and "/start" in request.url else None)
        page.locator("#start").click()
        expect(page.locator("#form-message")).to_contain_text("門窗處置")
        page.wait_for_timeout(300)
        assert starts == []
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
            page.locator("#openings button[data-reset]").click()
        _stale_off(page)
        assert watched.page_errors == []


def test_r1_f4_an_opening_gone_since_the_search_locks_adopt(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F4（c）：那一場替右牆門掛了厚門簾，之後方案裡那扇門拿掉了：雙向比對，舊鍵找不到也要判成要重新搜。"""
    body: Record = {"openings": [{"wall": "yL", "key": "d1", "kind": "heavy_curtain"}]}
    with _board(browser, tmp_path, saved, body=body) as (watched, _, data_dir):
        page = watched.page
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
            page.locator('#openings [data-opening="yL:d1"] [data-kind="heavy_curtain"]').click()
        _stale_off(page)
        path = data_dir / "schemes" / f"{NAME}.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        zones = cast(list[Record], document["scene"]["surface_zones_by_wall"]["yL"])
        plain = next(zone for zone in zones if zone.get("id") != "d1")["material"]
        next(zone for zone in zones if zone.get("id") == "d1")["material"] = plain
        path.write_text(json.dumps(document), encoding="utf-8")
        page.reload()
        _drawn(page)
        expect(page.locator('#openings [data-opening="yL:d1"]')).to_have_count(0)
        _stale_on(page, "找不到了")
        assert watched.page_errors == []


@pytest.mark.parametrize("sent", ["with_choices", "without_choices"])
def test_r1_f4_an_opening_added_since_the_search_locks_adopt(browser: Browser, tmp_path: Path, saved: SchemeResult, sent: str) -> None:
    """F4（c）另一個方向：搜尋之後方案多了一扇門（地板整面改成門）。開跑帶了處置（照記錄比）、沒帶（照那一場的方案快照比）都要判成
    要重新搜，不准當成全部原樣放行。"""
    body: Record | None = {"openings": [{"wall": "y0", "key": "w1", "kind": "original"}]} if sent == "with_choices" else None
    with _board(browser, tmp_path, saved, body=body) as (watched, _, data_dir):
        page = watched.page
        _stale_off(page)
        path = data_dir / "schemes" / f"{NAME}.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        walls = cast(dict[str, list[Record]], document["scene"]["surface_zones_by_wall"])
        door = next(zone for zone in walls["yL"] if zone.get("id") == "d1")["material"]
        walls["floor"][0]["material"] = door
        path.write_text(json.dumps(document), encoding="utf-8")
        page.reload()
        _drawn(page)
        expect(page.locator('#openings [data-opening="floor:whole_wall"]')).to_have_count(1)
        _stale_on(page, "地板門是搜尋之後才有的")
        assert watched.page_errors == []


def test_r1_f4_a_construction_removed_from_the_library_shows_no_stand_in_and_locks_adopt(
        browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F4（d）：存著的活動板從材料庫刪掉了：下拉不准看起來選著第一筆、本文卻送舊的那一筆；判成不可採用，就地重選後送的就是畫面上那一筆。"""
    from aosr.gui.material_editor import user_library_path
    from aosr.gui.search_openings import save_choices
    from aosr.materials.library import builtin_entries
    from aosr.reporting.scheme import scheme_from_document
    from tests.engine._placement_ui_cases import opening_document
    library = user_library_path(tmp_path / "data")
    library.parent.mkdir(parents=True, exist_ok=True)
    entry = next(item for item in builtin_entries() if item.id == "glass_wool_48k_50mm").model_dump(mode="json")
    library.write_text(json.dumps({"schema_version": "aosr.material_library.v1",
                                   "materials": [entry | {"id": "my_panel", "label": "考卷自己的玻璃棉板（自訂）"}]}), encoding="utf-8")
    body: Record = {"openings": [{"wall": "y0", "key": "w1", "kind": "sliding_panel", "panel_entry": "my_panel"}]}
    with _board(browser, tmp_path, saved, body=body) as (watched, _, data_dir):
        page = watched.page
        save_choices(data_dir, scheme_from_document(opening_document()), body)
        library.unlink()
        page.reload()
        _drawn(page)
        select = page.locator('#openings [data-list="y0:w1"]')
        expect(select).to_have_value("")
        expect(select.locator("option:checked")).to_contain_text("已不在材料庫")
        _stale_on(page, "已不在材料庫")
        other = cast(str, select.locator("option[value]:not([value=''])").first.get_attribute("value"))
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")) as event:
            select.select_option(other)
        event.value.finished()
        expect(select).to_have_value(other)
        page.wait_for_function(
            "other => window.searchOpeningChoices()?.find((item) => item.key === 'w1')?.panel_entry === other",
            arg=other,
        )
        assert watched.page_errors == []


def test_r1_f5_a_hair_over_the_threshold_is_not_rounded_into_a_green_pass(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F5：前區 −9.98 dB、門檻 −10 dB（超過 0.02）：卡片不准寫「超過 0.0」，比較表不准標綠色「全部達標」。"""
    with _board(browser, tmp_path, saved) as (watched, _, _):
        page = watched.page
        page.evaluate("""() => { const row = window.placementBoardState().rows[0];
          row.zones = {window_ms: 20, zones: {front: {level_db: -9.98, delay_ms: 1.0, walls: ['前牆']}, lateral: null, rear: null, vertical: null}};
          window.drawPlacementBoard(); }""")
        front = page.locator('#pv-zones [data-zone="front"]')
        expect(front).to_contain_text("超過 <")
        expect(front).not_to_contain_text("超過 0.0")
        cell = page.locator('#pv-compare tr[data-line="早期反射"] td').first
        expect(cell).to_contain_text("超過")
        expect(cell).not_to_contain_text("全部達標")
        classes = cast(str, cell.get_attribute("class"))
        assert " over" in classes and " ok" not in classes, classes
        _quiet(watched)


def test_r1_f6_a_curve_still_loading_claims_no_seat_count_and_a_failed_one_offers_retry(
        browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F6：讀曲線途中圖例不准寫「周圍 0 點」；讀失敗要在圖區白話講、給「重試」，不准永遠停在「讀這一組的圖…」。"""
    with _board(browser, tmp_path, saved) as (watched, url, _):
        page = watched.page
        held = _hold(page, f"{url}/api/search-jobs/*/placements/2", "GET")
        page.locator("#pr-list button").nth(2).click()
        route = _until(page, held)
        expect(page.locator("#pv-low")).to_contain_text("讀這一組的圖…")
        expect(page.locator("#pv-legend")).not_to_contain_text("周圍 0")
        route.continue_()
        expect(page.locator("#pv-low svg")).to_be_visible()
        failing = {"on": True}
        page.route(f"{url}/api/search-jobs/*/placements/1",
                   lambda route: route.fulfill(status=400, json={"error": "考卷讓這一組讀不到"}) if failing["on"] else route.fallback())
        page.locator("#pr-list button").nth(1).click()
        low = page.locator("#pv-low")
        expect(low).to_contain_text("這一組的圖讀不到")
        expect(low).to_contain_text("考卷讓這一組讀不到")
        expect(page.locator("#pv-legend")).not_to_contain_text("周圍 0")
        failing["on"] = False
        low.get_by_role("button", name="重試").click()
        expect(page.locator("#pv-low svg")).to_be_visible()
        expect(page.locator("#pv-plan svg")).to_be_visible()
        expect(low).not_to_contain_text("讀不到")
        assert watched.page_errors == []


def test_r1_f6_a_late_failure_from_an_earlier_visit_does_not_cover_the_newer_success(
        browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F6：1→2→3→2，第一次讀第 2 組晚回 400：第二次第 2 組已經讀到的圖照樣在，舊失敗不准寫進來。"""
    with _board(browser, tmp_path, saved) as (watched, url, _):
        page = watched.page
        held: list[Route] = []
        page.route(f"{url}/api/search-jobs/*/placements/1", lambda route: held.append(route) if not held else route.fallback())
        page.evaluate("() => { window.choosePlacement(1); window.choosePlacement(2); window.choosePlacement(1); }")
        route = _until(page, held)
        expect(page.locator("#pv-plan-title")).to_have_text("第 2 組擺位")
        expect(page.locator("#pv-low svg")).to_be_visible()
        route.fulfill(status=400, json={"error": "考卷：舊的那一次晚到的失敗"})
        page.wait_for_timeout(400)
        expect(page.locator("#pv-low svg")).to_be_visible()
        expect(page.locator("#pv-low")).not_to_contain_text("讀不到")
        expect(page.locator("#pr-read-issue")).not_to_contain_text("舊的那一次")
        assert watched.page_errors == []


PLAN_WORDS = """() => {
  const svg = document.querySelector('#pv-plan svg');
  const words = [...svg.querySelectorAll('text')].filter((t) => ['左', '右'].includes(t.textContent));
  const corners = [...svg.querySelector('polygon.room').points].map((p) => [p.x, p.y]);
  const walls = corners.map((p, i) => [p, corners[(i + 1) % corners.length]]);
  const front = svg.querySelector('line.front');
  walls.push([[front.x1.baseVal.value, front.y1.baseVal.value], [front.x2.baseVal.value, front.y2.baseVal.value]]);
  const crosses = (b, [[x1, y1], [x2, y2]]) => {  // 牆段跟字框有沒有交集（Liang–Barsky 裁線）
    let t0 = 0, t1 = 1;
    const dx = x2 - x1, dy = y2 - y1;
    for (const [p, q] of [[-dx, x1 - b.x], [dx, b.x + b.width - x1], [-dy, y1 - b.y], [dy, b.y + b.height - y1]]) {
      if (p === 0) { if (q < 0) return false; continue; }
      const t = q / p;
      if (p < 0) { if (t > t1) return false; t0 = Math.max(t0, t); } else { if (t < t0) return false; t1 = Math.min(t1, t); }
    }
    return true;
  };
  return {words: words.length, hits: words.filter((w) => walls.some((wall) => crosses(w.getBBox(), wall))).map((w) => w.textContent),
          overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth};
}"""


def test_r1_f7_speaker_words_on_the_small_plan_stay_off_every_wall_at_four_widths(browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """F7：小平面圖的「左／右」字框不准跟任何一段牆線（含前牆粗線）相交；四種寬度都量，頁面不准橫捲。"""
    with _board(browser, tmp_path, saved) as (watched, _, _):
        page = watched.page
        for width, height in WIDTHS:
            page.evaluate("() => { document.querySelector('#pv-plan svg').dataset.before = '1'; }")
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_function("() => { const svg = document.querySelector('#pv-plan svg'); return svg && !svg.dataset.before; }")
            page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
            assert page.evaluate(PLAN_WORDS) == {"words": 2, "hits": [], "overflow": 0}, width
            assert page.evaluate(SVG_TEXT) == [], width
        _quiet(watched)


# ---- 第 2 輪複查（PR #2011）：交錯重讀與兩扇共用失效材料，反例照審查報告重現，修前全紅 ----

def _server_openings(page: Page, url: str) -> dict[str, Record]:
    """伺服器現在存著的每一扇門窗選了什麼（牆:區 → 處置），不看畫面。"""
    found = cast(Record, page.request.get(f"{url}/api/search-jobs/schemes/{NAME}").json())
    items = cast(list[Record], cast(Record, found["openings"])["items"])
    return {f"{item['wall']}:{item['key']}": cast(Record, item["chosen"]) for item in items}


def test_r2_f1_a_treatment_saved_while_the_same_scheme_is_reread_stays_and_keeps_adopt_locked(
        browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """第 2 輪 F1：門窗存檔扣住時重讀同一份方案，重讀先回、存檔後回：伺服器存成厚吸音窗簾，畫面也要是厚吸音窗簾，
    黃框與採用停用都留著；按採用不准寫回方案、不准去 03（修前畫面退回原樣、採用解鎖並去了 03）。"""
    with _board(browser, tmp_path, saved) as (watched, url, data_dir):
        page = watched.page
        before = (data_dir / "schemes" / f"{NAME}.json").read_bytes()
        held = _hold(page, f"{url}/api/search-jobs/schemes/{NAME}/openings", "PUT")
        page.locator('#openings [data-opening="y0:w1"] [data-kind="heavy_curtain"]').click()
        route = _until(page, held)
        _stale_on(page, "左牆窗改成厚吸音窗簾")
        page.evaluate("name => { document.getElementById('scheme-pick').value = name; document.getElementById('load-scheme').click(); }", NAME)
        page.wait_for_function("name => !window.searchReading() && window.searchSchemeName() === name", arg=NAME)
        route.continue_()
        page.wait_for_function("() => !window.pendingSaves()")
        assert _server_openings(page, url)["y0:w1"]["kind"] == "heavy_curtain"
        expect(page.locator('#openings [data-opening="y0:w1"] [data-kind="heavy_curtain"]')).to_have_attribute("aria-pressed", "true")
        assert page.evaluate("() => window.searchOpeningChoices().find((item) => item.key === 'w1').kind") == "heavy_curtain"
        _stale_on(page, "左牆窗改成厚吸音窗簾")
        writes: list[str] = []

        def wrote(request: Request) -> None:
            if request.method == "PUT" and request.url.endswith(f"/api/schemes/{NAME}"):
                writes.append(request.url)
        page.on("request", wrote)
        _no_trip_to_03(page, "() => document.getElementById('use-first').click()")
        assert writes == [] and (data_dir / "schemes" / f"{NAME}.json").read_bytes() == before
        assert watched.page_errors == []


def _panel_gone(page: Page, data_dir: Path, library: Path, text: str, body: Record) -> None:
    """材料庫先放回那一筆、兩扇存成貼那一筆，再把材料庫刪掉重開 02：兩扇都講用不了，有一顆「全部改回原樣」。"""
    from aosr.gui.search_openings import save_choices
    from aosr.reporting.scheme import scheme_from_document
    from tests.engine._placement_ui_cases import opening_document
    library.write_text(text, encoding="utf-8")
    save_choices(data_dir, scheme_from_document(opening_document()), body)
    library.unlink()
    page.reload()
    _drawn(page)
    expect(page.locator("#openings [data-problem]")).to_have_count(2)
    expect(page.locator("#openings button[data-reset]")).to_have_count(1)


def _doors_original(page: Page, url: str, statuses: list[int]) -> None:
    """只送了一次門窗存檔且是 200；伺服器與畫面兩扇門都是原樣，沒有剩下的問題，開跑不再被門窗擋。"""
    page.wait_for_function("() => !window.pendingSaves()")
    assert statuses == [200], statuses
    doors = {place: item["kind"] for place, item in _server_openings(page, url).items() if place != "y0:w1"}
    assert doors == {"yL:d1": "original", "xL:d2": "original"}
    for place in ["yL:d1", "xL:d2"]:
        expect(page.locator(f'#openings [data-opening="{place}"] [data-kind="original"]')).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#openings [data-problem]")).to_have_count(0)
    expect(page.locator("#openings button[data-reset]")).to_have_count(0)
    assert page.evaluate("() => window.searchOpeningProblem()") == ""


def test_r2_f4_two_openings_sharing_a_removed_construction_are_fixed_one_by_one_or_all_at_once(
        browser: Browser, tmp_path: Path, saved: SchemeResult) -> None:
    """第 2 輪 F4（d）：右牆門與後牆門都貼同一筆自訂板，之後材料庫刪掉那一筆。逐扇改回原樣：第一扇先留在畫面上、不送明知會被拒的整包，
    講還剩幾扇；最後一扇改好才一起存（200），兩扇都存成原樣。另一條路：一鍵「全部改回原樣」也存得進去（修前兩扇各 400、沒有重設鈕）。"""
    from aosr.gui.material_editor import user_library_path
    from aosr.materials.library import builtin_entries
    library = user_library_path(tmp_path / "data")
    library.parent.mkdir(parents=True, exist_ok=True)
    entry = next(item for item in builtin_entries() if item.id == "glass_wool_48k_50mm").model_dump(mode="json")
    text = json.dumps({"schema_version": "aosr.material_library.v1",
                       "materials": [entry | {"id": "my_panel", "label": "考卷自己的玻璃棉板（自訂）"}]})
    library.write_text(text, encoding="utf-8")
    body: Record = {"openings": [{"wall": wall, "key": key, "kind": "door_face_absorber", "panel_entry": "my_panel"}
                                 for wall, key in [("yL", "d1"), ("xL", "d2")]]}
    with _board(browser, tmp_path, saved, body=body) as (watched, url, data_dir):
        page = watched.page
        statuses: list[int] = []

        def answered(reply: Response) -> None:
            if reply.request.method == "PUT" and reply.url.endswith("/openings"):
                statuses.append(reply.status)
        page.on("response", answered)

        _panel_gone(page, data_dir, library, text, body)
        statuses.clear()
        page.locator('#openings [data-opening="yL:d1"] [data-kind="original"]').click()
        expect(page.locator('#openings [data-opening="yL:d1"] [data-kind="original"]')).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#openings [data-problem]")).to_have_count(1)
        expect(page.locator('#openings [data-problem="xL:d2"]')).to_have_count(1)
        expect(page.locator("#openings-message")).to_contain_text("還有 1 扇")
        expect(page.locator("#use-first")).to_be_disabled()
        page.wait_for_timeout(300)
        assert statuses == [], statuses
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
            page.locator('#openings [data-opening="xL:d2"] [data-kind="original"]').click()
        _doors_original(page, url, statuses)

        _panel_gone(page, data_dir, library, text, body)
        statuses.clear()
        with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith("/openings")):
            page.locator("#openings button[data-reset]").click()
        _doors_original(page, url, statuses)
        assert watched.page_errors == []
