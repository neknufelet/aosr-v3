"""04 結果頁（#2089）：待收尾就地按下一步、只列這一間、整頁一次一顆橘色、讀不到不說成還沒有。
清單講得了下一步時頁底那一條不出現：看結果點那一列，比較按標頭的「比較 A、B」。

工作的狀態是真的後端照檔案判的（只有「開服務」那一層是假的）；要考先後的地方把那一次回覆扣住再放，不靠等時間。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import NoReturn
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Locator, Page, Request, Route, expect

from aosr.gui.jobs import JobManager
from aosr.gui.zone_result import derive_baseline
from aosr.reporting.result import SchemeResult, save_result
from tests.engine._direct_page_case import halted, recalculated, searched, two_rooms
from tests.engine._finish_page_case import (OLD_PHYSICS, OTHER, ROOM, add_rooms, answer_results, hold, mark_baseline, named_result,
                                            row, save_named_result, wait_held)
from tests.engine.test_gui_browser import _copy_runner, _open, _serve as _serve_runner, browser as browser, result as result
from tests.engine._gradient_browser_cases import _serve
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._zone_result_cases import mounted, original_x0
from tests.engine._zoned_report_cases import split_x0, with_x0

ORANGE = "rgb(243, 154, 91)"
GO = "#results-foot .finish-go"
HEAD = "#results-foot .finish-say b"
COMPARE = "#compare-go"
FIRST = "#results-list tr:not([hidden]) .res-open"  # 清單第一列（最新一份）那一格連結
TO_03 = "先到 03 決定每一面牆的材料"


def _no_foot(page: Page) -> None:
    """清單上有東西可點：頁底那一條不出現，也沒有留下別的橘色按鈕。"""
    expect(page.locator("#results-foot")).to_be_hidden()


def _posts(page: Page, ending: str) -> list[str]:
    sent: list[str] = []

    def note(request: Request) -> None:
        if request.method == "POST" and request.url.endswith(ending):
            sent.append(request.url)
    page.on("request", note)
    return sent


def _on_04(page: Page, base: str, room: str = ROOM) -> None:
    page.goto(f"{base}/?scheme={room}&step=04")
    page.wait_for_function("document.body.dataset.inputReady === 'true'")
    expect(page.locator("#results-panel")).to_be_visible()


def test_the_next_step_is_pressed_here_and_sent_once(browser: Browser, tmp_path: Path) -> None:
    """待收尾：04 頁底那一顆真的開了完整重算、頁面留在 04；第一次還在路上時再按、再按，只送一次。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    jobs, job_id = searched(data_dir, launcher)
    before = len(launcher.launched)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _on_04(page, base)
        expect(page.locator(HEAD)).to_have_text("最佳化好了，還差 2 步")
        expect(page.locator("#results-pending")).to_contain_text("最佳化材料，等你收尾")
        expect(page.locator(GO)).to_have_text("下一步：計算完整數據")
        sent, held = _posts(page, "/endpoint"), hold(page, "**/api/gradient/jobs/*/endpoint")
        page.locator(GO).click()
        wait_held(page, held)
        page.locator(GO).click(force=True)
        page.locator(GO).evaluate("node => { node.click(); node.click(); }")
        assert len(sent) == 1
        held[0].continue_()
        expect(page.locator(HEAD)).to_have_text("正在計算完整數據")
        expect(page.locator(GO)).to_be_disabled()
        assert len(sent) == 1 and len(launcher.launched) == before + 1
        assert jobs.get(job_id)["state"] == "endpoint_running"
        assert "step=04" in page.url and page.evaluate("document.body.dataset.step") == "04"
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_run_that_cannot_go_on_opens_a_new_one_instead(browser: Browser, tmp_path: Path) -> None:
    """程式更新過、接不起來的那一次（#2132）：04 與最佳化材料頁的主按鈕都是另開一次，寫得出為什麼；按了回到開始前那一頁，
    不送接續、不開任何服務，那一次還在紀錄裡。長代碼只在出錯紀錄。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    job_id = halted(data_dir, launcher, code=1, changes={"physics_identity": OLD_PHYSICS})
    (data_dir / "gradient" / job_id / "steps" / "0.log").write_text(f"物理身分跟開始時不同（開始時 {OLD_PHYSICS}），不接續\n", encoding="utf-8")
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        sent, go = _posts(page, "/resume"), page.locator("#plan-foot .finish-go")
        _on_04(page, base)
        expect(page.locator(GO)).to_have_text("另開一次最佳化材料")
        expect(page.locator("#results-foot")).to_contain_text("程式更新過，這一次接不下去，要另開一次")
        page.locator(GO).click()
        expect(page.locator("#start-block")).to_be_visible()
        expect(go).to_have_text("開始最佳化")
        expect(go).to_be_enabled()
        page.goto(f"{base}/gradient?scheme={ROOM}")
        expect(go).to_have_text("另開一次最佳化材料")
        expect(page.locator("#plan-foot .finish-say")).to_contain_text("程式更新過，這一次接不下去，要另開一次")
        assert OLD_PHYSICS not in page.locator("#plan-foot").inner_text()
        expect(page.locator("#again-line")).to_be_hidden()  # 主按鈕就是這條路，右欄不放第二顆
        page.locator("#plan-foot .finish-log").click()
        expect(page.locator("#job-steps pre")).to_contain_text(OLD_PHYSICS)
        expect(page.locator("#job-failures")).to_have_text("程式更新過，這一次接不下去，要另開一次。按右下角另開一次。")
        expect(page.get_by_role("button", name="接著跑")).to_have_count(0)
        go.click()
        expect(page.locator("#start-block")).to_be_visible()
        expect(go).to_have_text("開始最佳化")
        page.locator("#plan-runs").click()
        expect(page.locator(f'#job-list tr[data-job="{job_id}"]')).to_be_visible()
        assert sent == [] and len(launcher.launched) == 1
        assert watched.page_errors == [] and watched.console_errors == []


def test_pressing_put_in_again_does_not_make_a_second_scheme(browser: Browser, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """放進 04：方案存好了、一般計算卻沒開起來——講出來、那一顆留著；再按一次接著開，方案還是只有那一份。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    _jobs, job_id = recalculated(data_dir, launcher)
    real = JobManager.start

    def broken(*_args: object, **_more: object) -> NoReturn:
        raise ValueError("考卷：計算沒開起來")
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _on_04(page, base)
        expect(page.locator(HEAD)).to_have_text("完整數據算好了，還差 1 步")
        monkeypatch.setattr(JobManager, "start", broken)
        page.locator(GO).click()
        expect(page.locator("#results-foot small.trouble")).to_contain_text("可以再按一次")
        made = {path.stem for path in (data_dir / "schemes").glob("*.json")}
        assert made == {ROOM, OTHER, f"{ROOM}-search-{job_id[:8]}"}
        assert not (data_dir / "gradient" / job_id / "adopted.json").exists()
        expect(page.locator(GO)).to_have_text("下一步：放進 04 結果")
        monkeypatch.setattr(JobManager, "start", real)
        page.locator(GO).click()
        expect(page.locator(HEAD)).not_to_have_text("完整數據算好了，還差 1 步")
        expect(page.locator("#results-foot small.trouble")).to_have_count(0)
        assert (data_dir / "gradient" / job_id / "adopted.json").is_file()
        assert {path.stem for path in (data_dir / "schemes").glob("*.json") if "-search-" in path.stem} == {f"{ROOM}-search-{job_id[:8]}"}
        assert "step=04" in page.url and watched.page_errors == []


def test_a_late_answer_from_the_other_room_does_not_cover_this_one(browser: Browser, tmp_path: Path) -> None:
    """在 04 切到別間：前一間的細節、前一間送出的那一步晚回來，畫面還是現在這一間的。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    recalculated(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        details = hold(page, "**/api/gradient/runs/*/detail")
        _on_04(page, base)
        wait_held(page, details)
        expect(page.locator(HEAD)).to_have_text("讀取中…")  # 還沒讀到放進 04 了沒：不先畫一顆會變的鈕
        page.locator("#scheme-menu-button").click()
        page.locator("#open-other").click()
        page.locator(f'[data-scheme="{OTHER}"] .home-open').click()
        page.wait_for_function("name => openedId === name && !inputBusy", arg=OTHER)
        expect(page.locator(HEAD)).to_have_text(TO_03)
        with page.expect_response("**/api/gradient/runs/*/detail"):
            details[0].continue_()
        page.wait_for_timeout(300)
        expect(page.locator("#results-room")).to_have_text(OTHER)
        expect(page.locator(HEAD)).to_have_text(TO_03)
        expect(page.locator("#results-pending")).to_be_hidden()
        expect(page.locator("#scheme-menu-button .room-dot")).to_have_count(0)
        assert watched.page_errors == []


def test_not_readable_is_not_no_results(browser: Browser, tmp_path: Path) -> None:
    """進度讀不到、結果清單讀不到各講各的，都不寫「還沒有結果」；按「重新讀取」讀到了才換。"""
    data_dir = two_rooms(tmp_path)
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        broken = {"/api/gradient/jobs": True, "/api/results": True}

        def answer(route: Route) -> None:
            if broken[urlsplit(route.request.url).path]:
                route.fulfill(status=500, json={"error": "考卷：讀不到"})
            else:
                route.continue_()
        for path in broken:
            page.route(f"{base}{path}", answer)
        _on_04(page, base)
        empty = page.locator("#results-empty")
        expect(page.locator(HEAD)).to_have_text("還沒取得結果清單")
        expect(page.locator(GO)).to_have_text("重新讀取")
        expect(empty).to_be_hidden()
        broken["/api/results"] = False
        page.locator(GO).click()
        expect(page.locator(HEAD)).to_have_text("還沒取得進度")
        expect(empty).to_be_hidden()
        broken["/api/gradient/jobs"] = False
        page.locator(GO).click()
        expect(page.locator(HEAD)).to_have_text(TO_03)
        expect(empty).to_be_visible()
        expect(page.locator("#results-empty-title")).to_have_text("這一間還沒有結果")
        expect(page.locator(GO)).to_have_text("前往 03 材料")
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_be_visible()
        assert watched.page_errors == []


def test_newest_on_top_compare_takes_the_button_unless_finishing(browser: Browser, tmp_path: Path) -> None:
    """有結果：最新的在最上面、原牆基準排最後；沒有待收尾的就沒有頁底那一條，勾滿兩份「比較 A、B」才變橘；別間的收在「全部房間」。"""
    data_dir = two_rooms(tmp_path)
    rows = [row("b", f"{ROOM}-orig-0123abcd", label="原牆計算", when="2026-12-21 09:01"), row("a", when="2026-12-21 09:00"),
            row("c", when="2026-12-19 08:00"), row("d", OTHER, when="2026-12-22 08:00")]
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: rows)
        _on_04(page, base)
        shown = page.locator("#results-list tr:not([hidden])")
        expect(shown).to_have_count(3)
        assert shown.evaluate_all("rows => rows.map(row => row.dataset.runId[0])") == ["a", "c", "b"]
        expect(page.locator(FIRST).first).to_have_attribute("href", f"/results/{'a' * 32}")
        _no_foot(page)
        go = page.locator(COMPARE)
        expect(go).to_have_text("比較 A、B")
        expect(go).to_have_attribute("aria-disabled", "true")
        assert go.get_attribute("href") is None and ORANGE not in go.evaluate("node => getComputedStyle(node).backgroundColor")
        page.locator("#scope-all").click()
        expect(shown).to_have_count(4)
        for run in ("a", "d"):
            page.locator(f'#results-list tr[data-run-id="{run * 32}"] input').check()
        expect(go).to_have_attribute("href", f"/compare/{'a' * 32}/{'d' * 32}?scheme={ROOM}")
        expect(go).to_have_attribute("aria-disabled", "false")
        assert go.evaluate("node => getComputedStyle(node).backgroundColor") == ORANGE
        assert shown.locator(".compare-mark").all_inner_texts() == ["A", "", "B", ""]
        _no_foot(page)
        assert watched.page_errors == [] and watched.console_errors == []


def test_while_finishing_compare_stays_unlit(browser: Browser, tmp_path: Path) -> None:
    """還沒收尾完又勾兩份：橘色留給收尾，標頭那一顆「比較 A、B」按得下去、但不是橘的；擺位紀錄與回收區收在最底「紀錄與復原」。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    searched(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: [row("a"), row("c", when="2026-12-19 08:00")])
        _on_04(page, base)
        for run in ("a", "c"):
            page.locator(f'#results-list tr[data-run-id="{run * 32}"] input').check()
        expect(page.locator(COMPARE)).to_have_attribute("href", f"/compare/{'a' * 32}/{'c' * 32}?scheme={ROOM}")
        assert page.locator(COMPARE).evaluate("node => getComputedStyle(node).backgroundColor") != ORANGE
        expect(page.locator(GO)).to_have_text("下一步：計算完整數據")
        assert page.locator(GO).evaluate("node => getComputedStyle(node).backgroundColor") == ORANGE
        expect(page.locator(".results-under")).to_be_hidden()
        page.get_by_text("紀錄與復原", exact=True).click()
        tops = page.evaluate("""() => ['#results-pending', '#results-table', '.results-under', '#results-foot'].map(
            name => document.querySelector(name).getBoundingClientRect().top)""")
        assert tops == sorted(tops)
        assert page.locator(".results-under").evaluate("node => getComputedStyle(node).borderTopStyle") == "solid"
        expect(page.locator(".results-under a")).to_have_text("擺位紀錄")
        page.locator("#results-archived").click()
        expect(page.locator("#archive-none")).to_be_visible()
        assert watched.page_errors == []


@pytest.mark.parametrize(("width", "height"), [(1280, 720), (1440, 900)])
def test_the_page_keeps_its_measurements(browser: Browser, tmp_path: Path, width: int, height: int) -> None:
    """頂列 40、標頭 56、頁底 76 貼在視窗底、右下角 208×44；沒有圓角、不橫向溢出；一頁只有一顆橘色按鈕。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    searched(data_dir, launcher)
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank", viewport_width=width) as watched:
        page = watched.page
        page.set_viewport_size({"width": width, "height": height})
        answer_results(page, base, lambda: [row("a"), row("c", when="2026-12-19 08:00")])
        _on_04(page, base)
        expect(page.locator(GO)).to_have_text("下一步：計算完整數據")
        page.locator("#scheme-menu-button").click()
        seen = json.loads(page.evaluate("""() => {
            const box = name => document.querySelector(name).getBoundingClientRect();
            const nodes = [...document.querySelectorAll('.app-top *, #results-panel *')].filter(node => node.getClientRects().length);
            return JSON.stringify({top: box('.app-top').height, head: box('.results-head').height, foot: box('.finish-foot').height,
              bottom: innerHeight - box('.finish-foot').bottom, go: [box('.finish-go').width, box('.finish-go').height],
              round: nodes.filter(node => parseFloat(getComputedStyle(node).borderTopLeftRadius) > 0).map(node => node.id || node.className),
              over: document.documentElement.scrollWidth - innerWidth, menu: innerWidth - box('#scheme-menu').right, menuWidth: box('#scheme-menu').width,
              orange: nodes.filter(node => getComputedStyle(node).backgroundColor === 'rgb(243, 154, 91)').map(node => node.className)});
        }"""))
        assert abs(seen["top"] - 40) <= 1 and seen["head"] == 56 and seen["foot"] == 76 and abs(seen["bottom"]) <= 1, seen
        assert seen["go"] == [208, 44] and seen["round"] == [] and seen["over"] <= 0 and seen["menu"] >= 0 and seen["menuWidth"] == 420, seen
        assert sorted(seen["orange"]) == ["finish-go", "room-dot"], seen
        assert watched.page_errors == [] and watched.console_errors == []


def test_before_the_room_is_known_nothing_from_another_room_shows(browser: Browser, tmp_path: Path) -> None:
    """剛開頁、方案還沒開好，清單卻先讀到了：不列別間的、頁底不先長出任何一顆；開好之後只列這一間。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: [row("a", OTHER, when="2026-12-22 09:00"), row("b")])
        held = hold(page, f"**/api/schemes/{ROOM}")
        page.add_init_script("""document.addEventListener('input-ready', () => {
          window.rowsWhenReady = [...document.querySelectorAll('#results-list tr')].filter(node => node.checkVisibility()).length;
        })""")
        page.goto(f"{base}/?scheme={ROOM}&step=04")
        wait_held(page, held)
        expect(page.locator("#results-list tr")).to_have_count(2)  # 清單已經回來、畫好了，只是先不給看
        assert page.locator("#results-list tr").evaluate_all("rows => rows.map(node => node.checkVisibility())") == [False, False]
        expect(page.locator(GO)).to_have_count(0)
        expect(page.locator("#results-empty")).to_be_hidden()
        for request in held:
            request.continue_()
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        assert page.evaluate("window.rowsWhenReady") == 1  # 一開好就列，不等下一次輪詢（那要好幾秒）
        expect(page.locator("#results-list tr:visible")).to_have_count(1)
        expect(page.locator("#results-list tr:visible .res-kind")).to_be_visible()
        expect(page.locator("#results-list tr:visible .res-room")).to_have_text(ROOM)
        expect(page.locator(FIRST)).to_have_attribute("href", f"/results/{'b' * 32}")
        _no_foot(page)
        assert watched.page_errors == [] and watched.console_errors == []


def test_right_after_putting_in_the_button_is_not_an_older_result(browser: Browser, tmp_path: Path) -> None:
    """放進 04 的那一筆剛算完、清單還沒重讀到：頁底指剛做完的那一份，不讓舊的看起來就是最新；讀到之後它在清單第一列，頁底那一條收掉。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    _jobs, job_id = recalculated(data_dir, launcher)
    new, name = f"/results/{'c' * 32}", f"{ROOM}-search-{job_id[:8]}"
    document = json.loads((data_dir / "schemes" / f"{ROOM}.json").read_text(encoding="utf-8")) | {"scheme_id": name}
    (data_dir / "schemes" / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")  # 放進 04 時存的那一份方案
    rows, status = [row("b", when="2026-12-19 10:00")], ["running"]

    def detail(route: Route) -> None:
        adopted = {"scheme_id": name, "run_id": "c" * 32, "run_status": status[0], "run_error": None, "result_url": new}
        route.fulfill(json=route.fetch().json() | {"adopted": adopted})
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: rows)
        page.route("**/api/gradient/runs/*/detail", detail)
        _on_04(page, base)
        expect(page.locator(HEAD)).to_have_text("正在整理結果")
        expect(page.locator("#results-list tr")).to_have_count(1)
        held = hold(page, f"{base}/api/results")
        status[0] = "done"
        wait_held(page, held)
        expect(page.locator(GO)).to_have_attribute("href", new)
        rows.insert(0, row("c", name, when="2026-12-22 10:00"))
        page.unroute(f"{base}/api/results")
        answer_results(page, base, lambda: rows)
        for request in held:
            request.fulfill(json={"results": rows, "server_notice": ""})
        expect(page.locator("#results-list tr:visible")).to_have_count(2)
        expect(page.locator(FIRST).first).to_have_attribute("href", new)
        _no_foot(page)
        assert watched.page_errors == []


def test_one_missed_progress_read_does_not_turn_this_rooms_result_into_another_rooms(
        browser: Browser, tmp_path: Path, result: SchemeResult) -> None:
    """真的放進 04、算完、清單是真的：進度漏讀一次照舊、連漏兩次寫讀不到、讀到了恢復——全程不說「這一間還沒有結果」。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    _jobs, job_id = recalculated(data_dir, launcher)
    runner = _copy_runner(data_dir, named_result(result, f"{ROOM}-search-{job_id[:8]}"))
    with _serve_runner(data_dir, runner, launcher=launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _on_04(page, base)
        page.locator(GO).click()
        expect(page.locator("#results-list tr:visible")).to_have_count(1, timeout=20000)
        _no_foot(page)
        broken, seen = [False], []

        def answer(route: Route) -> None:
            if broken[0]:
                route.fulfill(status=503, json={"error": "考卷：讀不到"})
            else:
                route.continue_()
        page.route(f"{base}/api/gradient/jobs", answer)
        for step, down in (("正常", False), ("漏一次", True), ("漏兩次", True), ("恢復", False)):
            broken[0] = down
            page.evaluate("window.aosrRefreshRunning()")
            seen.append((step, page.locator("#scope-room").inner_text(), page.locator("#results-empty").is_visible(),
                         page.locator("#results-foot").is_visible() and page.locator(GO).inner_text()))
        assert seen == [("正常", "這一間 1", False, False), ("漏一次", "這一間 1", False, False),
                        ("漏兩次", "這一間 1", False, "重新讀取"), ("恢復", "這一間 1", False, False)]
        assert watched.page_errors == []


def test_picks_only_rule_the_list_they_are_visible_in(browser: Browser, tmp_path: Path) -> None:
    """在「全部房間」勾了別間兩份：縮回這一間、或換到沒有結果的房，勾選鎖、提示、評分警告、「比較 A、B」都不受看不見的那兩份管；
    回到「全部房間」原本勾的還在。這一間勾一份、別間勾一份照樣能比。"""
    data_dir, empty = two_rooms(tmp_path), "demo-empty"
    add_rooms(data_dir, [empty])
    rows = [row("a", OTHER, when="2026-12-22 09:00"), row("b", OTHER, when="2026-12-21 09:00") | {"registry_text": "改過"},
            row("c", when="2026-12-20 09:00"), row("d", when="2026-12-19 09:00")]
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: rows)
        _on_04(page, base)

        def box(run: str) -> Locator:
            return page.locator(f'#results-list tr[data-run-id="{run * 32}"] input')
        page.locator("#scope-all").click()
        box("a").check()
        box("b").check()
        expect(page.locator("#compare-warning")).to_be_visible()
        assert page.locator("#compare-warning").evaluate("node => getComputedStyle(node).color") == "rgb(232, 143, 134)"
        page.locator("#scope-room").click()
        expect(page.locator(COMPARE)).to_have_attribute("aria-disabled", "true")
        assert page.locator(COMPARE).get_attribute("href") is None
        expect(page.locator("#compare-warning")).to_be_hidden()
        expect(page.locator("#compare-hint")).to_have_text("勾兩筆就能比較")
        for run in ("c", "d"):
            expect(box(run)).to_be_enabled()
        page.locator("#scope-all").click()
        expect(page.locator(COMPARE)).to_have_attribute("href", f"/compare/{'a' * 32}/{'b' * 32}?scheme={ROOM}")
        expect(box("c")).to_be_disabled()
        box("b").uncheck()
        page.locator("#scope-room").click()
        box("c").check()
        expect(page.locator("#compare-hint")).to_contain_text(f"已勾 A：{ROOM}")
        page.locator("#scope-all").click()
        expect(page.locator(COMPARE)).to_have_attribute("href", f"/compare/{'a' * 32}/{'c' * 32}?scheme={ROOM}")
        box("a").uncheck()
        page.locator("#scope-room").click()
        box("d").check()
        expect(page.locator(COMPARE)).to_have_attribute("href", f"/compare/{'c' * 32}/{'d' * 32}?scheme={ROOM}")
        page.locator("#scheme-menu-button").click()
        page.locator("#open-other").click()
        page.locator(f'[data-scheme="{empty}"] .home-open').click()
        page.wait_for_function("name => openedId === name && !inputBusy", arg=empty)
        expect(page.locator("#scope-room")).to_have_text("這一間 0")
        expect(page.locator(HEAD)).to_have_text(TO_03)
        expect(page.locator(GO)).to_have_text("前往 03 材料")
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_room_whose_name_looks_like_a_baseline_keeps_its_own_results(browser: Browser, tmp_path: Path, result: SchemeResult) -> None:
    """另一間合法的房剛好叫「…-orig-八碼」：它自己算的結果不列進這一間，也沒有刪掉鈕；開它自己才看得到。"""
    data_dir, lookalike = two_rooms(tmp_path), f"{ROOM}-orig-0123abcd"
    add_rooms(data_dir, [lookalike])
    save_named_result(data_dir, result, lookalike, "c")
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        _on_04(page, base)
        expect(page.locator("#scope-all")).to_have_text("全部房間 1")
        expect(page.locator("#scope-room")).to_have_text("這一間 0")
        expect(page.locator("#results-list tr:visible")).to_have_count(0)
        expect(page.locator(GO)).to_have_text("前往 03 材料")
        _on_04(page, base, lookalike)
        expect(page.locator("#scope-room")).to_have_text("這一間 1")
        expect(page.locator(FIRST)).to_have_attribute("href", f"/results/{'c' * 32}")
        assert watched.page_errors == []


def test_a_real_baseline_still_belongs_to_the_room_it_was_made_for(browser: Browser, tmp_path: Path, result: SchemeResult) -> None:
    """真的替這一間另算的原牆基準（標籤是伺服器照執行紀錄給的，不是假清單）：照舊列在這一間、排在設計那一份後面，不當最新一份。"""
    data_dir = two_rooms(tmp_path)
    save_named_result(data_dir, result, ROOM, "a")
    save_named_result(data_dir, result, f"{ROOM}-orig-0123abcd", "b")
    mark_baseline(data_dir, "b", "a")
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        rows = page.request.get(f"{base}/api/results").json()["results"]
        assert {item["run_id"][0]: item["calculation_label"] for item in rows}["b"] == "原牆計算"
        _on_04(page, base)
        expect(page.locator("#scope-room")).to_have_text("這一間 2")
        shown = page.locator("#results-list tr:visible")
        assert shown.evaluate_all("rows => rows.map(row => row.dataset.runId[0])") == ["a", "b"]
        expect(page.locator(FIRST).first).to_have_attribute("href", f"/results/{'a' * 32}")
        # 刪掉設計那一份（整間房一起收走），又開了同名的一間：單獨留下的原牆基準照完整房名仍歸這一間。
        assert page.request.post(f"{base}/api/results/{'a' * 32}/archive", data={}).ok
        add_rooms(data_dir, [ROOM])
        _on_04(page, base)
        expect(page.locator("#scope-room")).to_have_text("這一間 1")
        assert watched.page_errors == [] and watched.console_errors == []


def test_a_baseline_never_shows_up_in_a_room_that_shares_the_first_180_letters(
        browser: Browser, tmp_path: Path, result: SchemeResult) -> None:
    """兩間合法的長房名只差第 181 個字：只替甲算的原牆基準（名字只帶母房前 180 字）列在甲，乙看不到、也沒有刪掉鈕；
    甲的設計刪掉、又開了同名的一間之後，認不出是誰的就不掛到任何一間，仍在「全部房間」看得到。"""
    data_dir, mine, other = two_rooms(tmp_path), "a" * 180 + "x", "a" * 180 + "y"
    design = with_x0(split_x0(mounted(original_x0()), original_x0())).model_copy(update={"scheme_id": mine})
    baseline = derive_baseline(design).scheme
    assert baseline.scheme_id.startswith("a" * 180 + "-orig-")
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page, shown = watched.page, watched.page.locator("#results-list tr:visible")

        def put(name: str) -> None:
            assert page.request.put(f"{base}/api/schemes/{name}", headers={"If-None-Match": "*"},
                                    data=design.model_dump(mode="json") | {"scheme_id": name}).ok
        put(mine)
        put(other)
        (data_dir / "results").mkdir(exist_ok=True)
        for run, scheme in (("a", design), ("b", baseline)):
            save_result(result.model_copy(update={"scheme": scheme}), data_dir / "results" / f"{run * 32}.json")
        mark_baseline(data_dir, "b", "a")
        # 全部房間剩幾筆、甲看到哪幾筆；乙一直是一筆都沒有。
        for left, kept in ((2, "ab"), (1, "")):
            for name, runs in ((mine, kept), (other, "")):
                _on_04(page, base, name)
                expect(page.locator("#scope-all")).to_have_text(f"全部房間 {left}")
                assert page.evaluate("openedId") == name
                assert shown.evaluate_all("rows => rows.map(row => row.dataset.runId[0])") == list(runs), (left, name[-1])
                expect(page.locator("#results-list .res-more:visible")).to_have_count(len(runs))  # 刪掉收在「···」裡
            if left == 2:
                assert page.request.post(f"{base}/api/results/{'a' * 32}/archive", data={}).ok
                put(mine)
        assert watched.page_errors == []


def _top(page: Page, step: str) -> None:
    page.locator(".app-steps a").nth({"01": 0, "03": 2, "04": 3}[step]).click()


def _picked(page: Page, *runs: str) -> None:
    """04 清單上看得到、勾著的就是這幾份（照清單由上到下）。"""
    page.wait_for_function("document.body.dataset.inputReady === 'true'")
    marked = page.locator("#results-list tr:visible:has(input:checked)")
    expect(marked).to_have_count(len(runs))
    assert marked.evaluate_all("rows => rows.map(row => row.dataset.runId[0])") == list(runs)


def _pick(page: Page, *runs: str) -> None:
    for run in runs:
        page.locator(f'#results-list tr[data-run-id="{run * 32}"] input').check()


def _switch_room(page: Page, name: str) -> None:
    page.evaluate("name => openScheme(name)", name)
    page.wait_for_function("name => openedId === name && !inputBusy", arg=name)


def test_the_compare_page_goes_back_with_the_same_two(browser: Browser, tmp_path: Path) -> None:
    """#2262：04 勾的 A、B，去比較頁再按頂列「‹ 04 結果」、從比較頁切到 01 再到 04、重新整理，都還在；比較頁記得是哪一間，
    頂列 03 回那一間。回上一步全頁只有頂列那一處。"""
    data_dir, link = two_rooms(tmp_path), f"/compare/{'b' * 32}/{'a' * 32}?scheme={ROOM}"
    add_rooms(data_dir, ["demo-newest"])
    os.utime(data_dir / "schemes" / "demo-newest.json", (4000000000, 4000000000))
    with _serve(data_dir, FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: [row("a", when="2026-12-22 09:00"), row("b", when="2026-12-21 09:00")])
        page.route(f"{base}/api/compare/**", lambda route: route.fulfill(status=404, json={"error": "考卷：不比內容"}))
        _on_04(page, base)
        _pick(page, "b", "a")
        page.reload()
        _picked(page, "a", "b")
        expect(page.locator(COMPARE)).to_have_attribute("href", link)
        page.locator(COMPARE).click()
        back = page.locator('a[data-room-step="04"]')
        expect(back).to_have_text("‹ 04 結果")
        expect(page.locator(".app-steps .app-under")).to_have_text("兩份方案比較")
        expect(back).to_have_attribute("href", f"/?scheme={ROOM}&step=04&a={'b' * 32}&b={'a' * 32}")
        _top(page, "03")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        assert page.evaluate("[openedId, document.body.dataset.step]") == [ROOM, "03"]
        page.go_back()
        back.click()
        _picked(page, "a", "b")
        page.locator(COMPARE).click()
        expect(back).to_be_visible()
        _top(page, "01")
        page.wait_for_function("document.body.dataset.inputReady === 'true'")
        assert page.evaluate("openedId") == ROOM
        _top(page, "04")
        _picked(page, "a", "b")
        expect(page.locator(COMPARE)).to_have_attribute("href", link)
        assert watched.page_errors == []


def test_compare_picks_stay_with_their_own_room(browser: Browser, tmp_path: Path) -> None:
    """#2262：勾好切到 01 再回 04 還在；換到另一間不帶過去，換回來又是原本那一對。那一對有別間的，回來就直接列全部房間。"""
    rows = [row("a", when="2026-12-22 09:00"), row("b", when="2026-12-21 09:00"), row("c", OTHER, when="2026-12-20 09:00")]
    with _serve(two_rooms(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: rows)
        _on_04(page, base)
        _pick(page, "b", "a")
        _switch_room(page, OTHER)
        expect(page.locator("#compare-hint")).to_have_text("勾兩筆就能比較")
        _picked(page)
        _switch_room(page, ROOM)
        _picked(page, "a", "b")
        page.locator("#scope-all").click()
        page.locator(f'#results-list tr[data-run-id="{'b' * 32}"] input').uncheck()
        _pick(page, "c")
        _top(page, "01")
        page.wait_for_function("!location.search.includes('a=')")
        _top(page, "04")
        _picked(page, "a", "c")
        expect(page.locator("#scope-all")).to_have_attribute("aria-pressed", "true")
        assert watched.page_errors == []


def test_an_unticked_result_stays_unticked_after_a_reload(browser: Browser, tmp_path: Path) -> None:
    """#2262：取消勾選也要記：重新整理、切到 01 再回 04，拿掉的那一筆不會自己回來，網址上也沒有它。"""
    rows = [row("a", when="2026-12-22 09:00"), row("b", when="2026-12-21 09:00")]
    with _serve(two_rooms(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: rows)
        _on_04(page, base)
        _pick(page, "b", "a")
        for gone, left in (("b", ("a",)), ("a", ())):
            page.locator(f'#results-list tr[data-run-id="{gone * 32}"] input').uncheck()
            page.reload()
            _picked(page, *left)
            assert gone * 32 not in page.url
            _top(page, "01")
            _top(page, "04")
            _picked(page, *left)
        assert watched.page_errors == []


def test_the_same_result_in_both_places_counts_once(browser: Browser, tmp_path: Path) -> None:
    """網址或這個分頁記著的 A、B 是同一份：只算勾了一筆，網址與記著的一起改回一筆；其餘的列沒鎖，重新整理後照樣勾得到第二筆。"""
    rows = [row("a", when="2026-12-22 09:00"), row("b", when="2026-12-21 09:00"), row("c", when="2026-12-20 09:00")]
    same = {"a": "b" * 32, "b": "b" * 32}
    with _serve(two_rooms(tmp_path), FakeLauncher()) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        answer_results(page, base, lambda: rows)

        def only_one() -> None:
            _picked(page, "b")
            expect(page.locator("#results-list input:disabled")).to_have_count(0)
            expect(page.locator("#compare-hint")).to_contain_text("再勾一筆就能比較")
            expect(page.locator(COMPARE)).not_to_have_attribute("href", re.compile("."))
            assert parse_qs(urlsplit(page.url).query) == {"scheme": [ROOM], "step": ["04"], "a": ["b" * 32]}
            assert page.evaluate("JSON.parse(sessionStorage.getItem('aosr.compare'))") == {ROOM: {"a": "b" * 32, "b": None}}
        page.goto(f"{base}/?step=04&scheme={ROOM}&a={same['a']}&b={same['b']}")
        only_one()
        page.evaluate("([room, same]) => sessionStorage.setItem('aosr.compare', JSON.stringify({[room]: same}))", [ROOM, same])
        page.goto(f"{base}/?step=04&scheme={ROOM}")
        only_one()
        page.reload()
        only_one()
        _pick(page, "c")
        _picked(page, "b", "c")
        expect(page.locator(COMPARE)).to_have_attribute("href", f"/compare/{'b' * 32}/{'c' * 32}?scheme={ROOM}")
        assert watched.page_errors == []


def _answer_as(page: Page, url: str, body: dict[str, object]) -> None:
    page.route(url, lambda route: route.fulfill(json=body))


def test_a_result_goes_back_to_the_03_of_the_room_it_came_from(browser: Browser, tmp_path: Path, result: SchemeResult) -> None:
    """#2262：最佳化放進 04 的那一份、原牆基準的結果頁：頂列 03 回算出它的那一間，不是最近存的別間。
    放進 04 的那一份自己存著，頂列 01 照舊開它；原牆基準沒存成方案，01 也回那一間。舊書籤指名原牆基準，也開那一間。"""
    data_dir, launcher = two_rooms(tmp_path), FakeLauncher()
    _jobs, job_id = recalculated(data_dir, launcher)
    adopted, newest = f"{ROOM}-search-{job_id[:8]}", "demo-newest"
    baseline = f"{ROOM}-orig-0123abcd"
    add_rooms(data_dir, [adopted, newest])
    os.utime(data_dir / "schemes" / f"{newest}.json", (4000000000, 4000000000))
    for run, name in (("a", ROOM), ("b", baseline), ("c", adopted)):
        save_named_result(data_dir, result, name, run)
    mark_baseline(data_dir, "b", "a")
    save_result(result, data_dir / "results" / f"{'f' * 32}.json")
    with _serve(data_dir, launcher) as base, _open(browser, "about:blank") as watched:
        page = watched.page
        shown = page.request.get(f"{base}/api/results/{'f' * 32}").json()  # 結果頁的內容借一份真的，只換方案名
        for run, name in (("b", baseline), ("c", adopted)):
            _answer_as(page, f"{base}/api/results/{run * 32}", shown | {"scheme_id": name})

        def opened(name: str) -> None:
            page.wait_for_function("document.body.dataset.inputReady === 'true'")
            assert page.evaluate("openedId") == name
        for run, first in (("c", adopted), ("b", ROOM)):
            for leave in (".app-steps a:nth-of-type(3)", ".app-steps a:nth-of-type(1)"):
                page.goto(f"{base}/results/{run * 32}")
                expect(page.locator(".app-steps .app-back")).to_have_text("‹ 04 結果")
                expect(page.locator(".app-steps .app-under")).to_have_text({"c": "最佳化後", "b": "原牆"}[run])
                expect(page.locator("body")).to_have_attribute("data-room", ROOM)
                expect(page.locator(".app-steps .app-back")).to_have_attribute("href", f"/?scheme={ROOM}&step=04")
                page.locator(leave).click()
                page.wait_for_url(lambda url: "/results/" not in url)
                opened(first if leave.endswith("(1)") else ROOM)
                expect(page.locator("#zone-page")).to_be_visible(visible=not leave.endswith("(1)"))
        page.goto(f"{base}/?scheme={baseline}&step=03")
        opened(ROOM)
        assert f"scheme={ROOM}&" in page.url
        expect(page.locator("#open-note")).to_have_text("")
        assert watched.page_errors == []
