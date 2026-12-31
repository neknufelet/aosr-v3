"""#2216：最佳化材料頁的日常流程——從 03 過來、開始、看進度、停止、接著跑、沒算成、完整數據、放進 04、看結果、再回 03。

後端是真的（預覽、開始、清單、放進 04 都走正式路由），只有「開服務」那一層是假的；搜尋與完整重算的檔由考卷照產品的格式放。
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import pytest
from playwright.sync_api import Browser, Page, Route, expect

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed
from aosr.gui.gradient_plan import used_ranges
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.gui.zone_result_routes import ZoneResultView, with_verdict
from aosr.materials import library
from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine._direct_gui_cases import (
    JOBS, NEVER_MATCHES, RUNS, DirectTab, _direct_computing, _direct_data, _direct_ended, _direct_exported, _direct_folder, _direct_follow, _direct_jobs,
    _direct_open, _direct_press, _direct_recalculated, _direct_room, _direct_searched, _direct_site, _direct_stopped, _direct_tab, _direct_visit,
    _direct_zone, _flags, _flush, _hold, _pause, _polled, _release, _reply_from, _same_path, _until, browser as browser,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, SEARCH, STATUS, Record, _design, _scheme
from tests.engine._gradient_page_steps import back_to_map, open_another, open_options, pick_record
from tests.engine._library_entry_cases import _ENTRY
from tests.engine._zone_tally_room import eight_faces, four_corners, shoebox

GO, HEAD, SMALL = "#plan-foot .finish-go", "#plan-foot .finish-say b", "#plan-foot small"
STEPS = "#plan-foot .finish-steps > div > span"
NOTE = "注意：材料 my_wool 的空腔不調（固定 0.05 m）"
FAILURE = "梯度搜尋接續失敗：MaterialsRefused：使用者材料庫快照被改過（SHA-256 不同），拒收"
ELSEWHERE = f"aosr-gradient-{'9' * 32}-0-gpu0"  # 別處在卡 1 上開的搜尋
OLD_WORDS = ("挑材料", "程式挑", "終點", "替身", "看這一跑")  # 2026-12-22 定的用語：這一頁哪裡都不出現，摺疊裡的也算
BACK_TO_03 = "‹ 回 03 重新挑材料"  # 只有回 03 那一顆例外（#2262）：結果頁、比較頁、這一頁寫同一句
RED, ORANGE = "rgb(232, 143, 134)", "rgb(224, 138, 60)"

# 主要按鈕左邊 300 像素內、跟它同一條上看得到的其他按鈕、連結、選單與輸入格。
_NEAR = """() => { const go = document.querySelector('#plan-foot .finish-go').getBoundingClientRect();
    return [...document.querySelectorAll('body :is(button, a, select, input, summary)')].filter(node => {
        const box = node.getBoundingClientRect();
        const top = box.width && document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
        return top && node.contains(top) && !node.classList.contains('finish-go') && box.bottom > go.top && box.top < go.bottom && box.right > go.left - 300;
    }).map(node => node.id || node.textContent); }"""
_WORDS = "back => document.getElementById('zone-page').textContent.replace(back, '')"
_GROUPS = """() => [...document.querySelectorAll('#job-list table')].map(table => [table.caption.textContent,
    [...table.tBodies[0].rows].map(row => [...row.cells].slice(1).map(cell => cell.innerText))])"""
_KNOWN = "() => document.querySelector('#job-list tr') && !document.querySelector('#job-list').innerText.includes('讀取中')"
_RED_GROUPS = """red => [...document.querySelectorAll('#job-list tr')].filter(row => [...row.querySelectorAll('*')].some(node =>
    getComputedStyle(node).color === red)).map(row => row.closest('table').caption.textContent)"""


def _room(data_dir: Path, name: str) -> None:
    """同一間再存一份，換個名字。"""
    _direct_room(data_dir, _scheme().model_copy(update={"scheme_id": name}), _design(SEARCH).model_copy(update={"scheme_id": name}))


def _log(data_dir: Path, job: str, step: int, *lines: str) -> None:
    (data_dir / "gradient" / job / "steps" / f"{step}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- 一整趟 ----

def _start_with_45_steps(tab: DirectTab, data_dir: Path, launcher: FakeLauncher) -> str:
    """改步數再開始：新的預覽還沒回來不准按，命令列帶的是畫面上填的。回工作代號。"""
    page, go = tab.page, tab.page.locator(GO)
    page.locator("#run-options > summary").click()
    expect(page.locator("#max-steps")).to_have_value("60")
    page.locator("#carry-on").uncheck()  # 這一題每一步都自己按
    page.locator('.zm-zone[data-zone="x0/r1_c1"]').click()
    for word in ("最佳化材料", "全部可調材料", "最深沒設"):
        expect(page.locator("#zone-card")).to_contain_text(word)
    held = _hold(page, f"/api/gradient/schemes/{NAME}/plan")
    page.locator("#max-steps").fill("45")
    expect(go).to_be_disabled()  # 新的預覽還沒回來：畫面上的不是會跑的那一份
    _release(page, held)
    expect(go).to_be_enabled()
    go.click()
    expect(page.locator(HEAD)).to_have_text("正在最佳化材料")
    job, = [path.name for path in (data_dir / "gradient").iterdir()]
    assert _flags(launcher.launched[0][1], "--max-steps") == ["45"] and "--max-depth" not in launcher.launched[0][1]
    return job


def _stop_asks_on_both_pages(tab: DirectTab, folder: Path) -> None:
    """停之前先問：04 頁底那一顆也問；先不停什麼都沒發生，按了停止才放停止檔。"""
    page, state = tab.page, tab.page.locator("#job-state")
    with page.context.new_page() as plain:
        plain.route(NEVER_MATCHES, lambda route: route.continue_())
        plain.goto(f"{tab.base}/?step=04&scheme={NAME}")
        plain.locator(".finish-stop").click()
        expect(plain.locator("#stop-ask")).to_contain_text("第一段已經算了 1 小時 12 分，還沒算完。現在停，下次要從頭算。")
        plain.keyboard.press("Escape")
        expect(plain.locator("#stop-ask")).to_have_count(0)
    page.locator("#job-stop").click()
    expect(page.locator("#stop-no")).to_be_focused()
    page.locator("#stop-no").click()
    expect(state).to_have_text("最佳化中")
    assert not (folder / folder_files.STOP_FILE).exists()
    page.locator("#job-stop").click()
    page.locator("#stop-yes").click()
    expect(state).to_contain_text("停止中")
    assert (folder / folder_files.STOP_FILE).is_file()


def _finish_by_hand(tab: DirectTab, jobs: GradientJobs, launcher: FakeLauncher, folder: Path) -> None:
    """找完了：計算完整數據、放進 04、點過去看得到結果頁，每一步都自己按。"""
    page, go, job = tab.page, tab.page.locator(GO), folder.parents[1].name
    _direct_searched(jobs, launcher, job)
    _polled(page)
    expect(page.locator(STEPS)).to_have_text(["好了", "等你按", "還沒"])
    expect(go).to_have_text("下一步：計算完整數據")
    go.click()
    expect(page.locator(HEAD)).to_have_text("正在計算完整數據")
    assert "endpoint" in launcher.launched[-1][1] and str(folder) in launcher.launched[-1][1]
    _direct_exported(folder)
    _direct_ended(jobs, launcher, job)
    _polled(page)
    expect(go).to_have_text("下一步：放進 04 結果")
    go.click()
    expect(page.locator("#job-adopted")).to_contain_text(f"{NAME}-search-{job[:8]}")
    adopted = json.loads((folder.parents[1] / "adopted.json").read_bytes())
    expect(page.locator("#result-link")).to_have_attribute("href", f"/results/{adopted['run_id']}")
    page.locator("#result-link").click()
    page.wait_for_url(f"**/results/{adopted['run_id']}")
    expect(page.locator("body")).to_contain_text(f"{NAME}-search-{job[:8]}")


def test_a_whole_day_from_start_to_the_result_page(browser: Browser, tmp_path: Path) -> None:
    """改步數再開始、看進度與注意、停之前先問（04 頁底那一顆也問）、停了接著跑、沒算成看得到原文、再接著跑到做完、計算完整數據、
    放進 04、點過去看得到結果頁。每一步頁底都講做到哪、下一步是哪一顆。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    with _direct_visit(browser, data_dir, launcher, missed=(404, 409)) as tab:  # 404：04 那一跑考卷不真的算，結果頁讀不到結果檔
        page, head, state = tab.page, tab.page.locator(HEAD), tab.page.locator("#job-state")
        job = _start_with_45_steps(tab, data_dir, launcher)
        folder = _direct_folder(data_dir, job, STATUS)
        _log(data_dir, job, 0, NOTE)
        _direct_computing(folder, last_finished_at=750)
        _polled(page)
        for word in ("正在算第一段：這一段算了 23 次，已經 1 小時 12 分", "上一次算完是 12 分鐘前（平常一次約 78 秒）", "第一段最多 45 步"):
            expect(page.locator("#job-progress")).to_contain_text(word)
        expect(page.locator("#job-notes li")).to_have_text([NOTE])
        _stop_asks_on_both_pages(tab, folder)
        _direct_ended(jobs, launcher, job, EXIT_STOPPED)
        _polled(page)
        expect(head).to_have_text("最佳化到一半停了")
        page.locator("#job-resume").click()
        expect(state).to_have_text("最佳化中")

        _log(data_dir, job, 1, FAILURE, *(f"收尾第 {index} 行" for index in range(3)))
        _direct_ended(jobs, launcher, job, 1)
        _polled(page)
        expect(head).to_have_text("沒算成")
        expect(page.locator("#job-failures")).to_contain_text("使用者材料庫快照被改過（SHA-256 不同），拒收。")
        page.locator("#plan-foot .finish-log").click()
        expect(page.locator("#job-steps")).to_contain_text(FAILURE)
        page.locator("#job-resume").click()
        expect(state).to_have_text("最佳化中")
        _finish_by_hand(tab, jobs, launcher, folder)
        assert [len(tab.sent(action)) for action in ("start", "resume", "endpoint", "adopt")] == [1, 2, 1, 1]


def test_the_room_name_on_a_result_page_changes_the_moment_its_scheme_is_known(browser: Browser, tmp_path: Path) -> None:
    """結果頁右上角的房間名：頂列早就問完、這一筆結果最後才回，也在知道是哪一份的那一刻就換，不停在上次打開的那一間等下一次更新。"""
    run, name = "f" * 32, "another-room"
    with _direct_visit(browser, _direct_data(tmp_path), FakeLauncher(), missed=(404,)) as tab:  # 404：下面扣住的那一筆
        page, shown = tab.page, tab.page.locator("#room-menu-button .room-name")
        page.route(_same_path(f"/api/runs/{run}"), lambda route: route.fulfill(json={"scheme_id": name}))
        held = _hold(page, f"/api/results/{run}")
        page.goto(f"{tab.base}/results/{run}")
        _until(page, lambda: held)
        page.clock.pause_at(cast(float, page.evaluate("Date.now()")) / 1000 + 1)  # 之後不會再有更新來順手重畫
        for _ in range(2):
            _flush(page)
            _until(page, lambda: tab.waiting == {held[0].request})
        expect(shown).to_have_text(NAME)
        held[0].fulfill(status=404, json={"run_failed": True, "error": "考卷：沒有寫出結果"})
        expect(shown).to_have_text(name)


def test_going_on_by_itself_is_on_by_default_and_the_page_says_doing(browser: Browser, tmp_path: Path) -> None:
    """自動接著做預設勾著、送得出去；兩步之間寫「正在做」、右下角還是只有那一顆、紀錄在「正在跑」；機器在兩步中間重開就講沒接下去；
    取消勾選就不送。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    with _direct_visit(browser, data_dir, launcher) as tab:
        page, switch, go, head, small = (tab.page, *(tab.page.locator(name) for name in ("#carry-on", GO, HEAD, SMALL)))
        page.locator("#run-options > summary").click()
        assert switch.is_visible() and switch.is_checked()
        assert switch.evaluate("node => node.closest('label').textContent.trim()") == "做完自動接著計算完整數據、放進 04 結果"
        go.click()
        expect(head).to_have_text("正在最佳化材料")
        expect(small).to_contain_text("關掉網頁也會自己做完")
        unit, argv = launcher.launched[-1][:2]
        assert cast(Record, tab.sent("start")[0]["parameters"])["carry_on"] is True and "--then" in argv
        job = unit.split("-")[2]
        _direct_searched(jobs, launcher, job)
        launcher.active.add(unit)  # 這一步做完、服務還在：正在開下一步
        _polled(page)
        expect(head).to_have_text("正在計算完整數據")
        expect(page.locator(STEPS)).to_have_text(["好了", "正在做", "還沒"])
        expect(go).to_have_text("下一步：放進 04 結果")
        expect(go).to_be_disabled()
        expect(page.locator("#plan-foot .finish-stop")).to_be_visible()
        assert page.evaluate(_NEAR) == ["job-stop"] or page.evaluate(_NEAR) == []
        page.locator("#plan-runs").click()
        assert [title for title, _ in cast(list[list[object]], page.evaluate(_GROUPS))] == ["正在跑"]
        launcher.active.discard(unit)  # 機器在兩步中間重開
        _polled(page)
        expect(head).to_have_text("最佳化好了，還差 2 步")
        expect(small).to_contain_text("沒有自動接下去：接續的服務中斷了")
        expect(go).to_be_enabled()
        open_another(page)
        open_options(page)
        switch.uncheck()
        go.click()
        page.locator("#repeat-all").click()
        expect(head).to_have_text("正在最佳化材料")
        assert cast(Record, tab.sent("start")[1]["parameters"])["carry_on"] is False and "--then" not in launcher.launched[-1][1]


# ---- 每一種狀態 ----

# 每一間停在哪 → 頁底那一句、三步、右下角那一顆、句子紅不紅。
FOOTS: dict[str, tuple[str, list[str], str, bool]] = {
    "new": ("2 區還沒最佳化過", ["還沒", "還沒", "還沒"], "開始最佳化材料", False),
    "wait": ("最佳化好了，還差 2 步", ["好了", "等你按", "還沒"], "下一步：計算完整數據", False),
    "stopped": ("最佳化到一半停了", ["停在半路", "還沒", "還沒"], "接著跑", False),
    "failed": ("沒算成", ["停在半路", "還沒", "還沒"], "接著跑", True),
    "next": ("完整數據算好了，還差 1 步", ["好了", "好了", "等你按"], "下一步：放進 04 結果", False),
    "in04": ("2 區要最佳化材料", ["還沒", "還沒", "還沒"], "開始最佳化材料", False),  # 上一次已經做完：進來就是新的一次
    "edited": ("最佳化好了，還差 2 步", ["好了", "等你按", "還沒"], "下一步：計算完整數據", False),
}


# 每一間依序跑過哪幾次、各停在哪；最後那一次決定頁底的樣子。
RAN = (("wait", "failed"), ("wait", "stopped"), ("wait", "searched"), ("stopped", "stopped"), ("failed", "failed"),
       ("next", "recalculated"), ("in04", "recalculated"), ("edited", "searched"))


def _every_state(data_dir: Path, launcher: FakeLauncher) -> dict[str, str]:
    """每一種狀態一間；wait 那一間三筆。回每一間最後那一次的工作代號。"""
    for name in FOOTS:
        _room(data_dir, name)
    jobs, last = _direct_jobs(data_dir, launcher), dict[str, str]()
    for name, ending in RAN:
        last[name] = job = _direct_press(jobs, name)
        if ending == "failed":
            _direct_folder(data_dir, job, STATUS | {"state": "failed", "message": "考卷故意的"})
            _direct_ended(jobs, launcher, job, 1)
        else:
            {"stopped": _direct_stopped, "searched": _direct_searched, "recalculated": _direct_recalculated}[ending](jobs, launcher, job)
    _direct_follow(jobs).adopt(last["in04"])
    write_design(data_dir, _design({"x0": {"r0_c0": "search"}}).model_copy(update={"scheme_id": "edited"}),
                 _scheme().model_copy(update={"scheme_id": "edited"}))  # 03 後來改了：另一區不再最佳化
    return last


def test_every_state_has_one_main_button_and_records_group_by_what_is_left(browser: Browser, tmp_path: Path) -> None:
    """每一種狀態頁底都講做到哪、只有一顆主要按鈕、旁邊不擠別的、沒有舊用語。紀錄先只列這一間，照還差什麼分組、沒有的組不列、
    只有沒算成的是紅的；切到全部房間點哪一筆，右欄與頁底就換成那一筆。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    last = _every_state(data_dir, launcher)
    with _direct_visit(browser, data_dir, launcher, "/gradient?scheme=new", missed=(404,)) as tab:  # 404：同上，沒有結果檔可以跟原牆比
        page, go = tab.page, tab.page.locator(GO)
        page.route(_same_path(f"{RUNS}/{last['in04']}/detail"), _in_04)
        for name, (head, steps, button, bad) in FOOTS.items():
            if name != "new":
                page.goto(f"{tab.base}/gradient?scheme={name}")
            say = page.locator(HEAD)
            expect(say).to_have_text(head)
            expect(page.locator(STEPS)).to_have_text(steps)
            expect(go).to_have_text(button)
            expect(go).to_be_enabled()
            assert page.evaluate(_NEAR) == [], name
            assert not [word for word in OLD_WORDS if word in page.evaluate(_WORDS, BACK_TO_03)], name
            assert (say.evaluate("node => getComputedStyle(node).color") == RED) is bad, name
            expect(page.locator("#again-line")).to_be_visible(visible=name not in ("new", "in04"))
            if name == "edited":
                expect(page.locator(SMALL)).to_contain_text("03 後來改過，這次照當時的貼法收尾")
            if name == "in04":
                _until(page, lambda: tab.missed)  # 跟原牆比的那一問回完才換頁：還在路上就走，瀏覽器會收掉它（#2237）
            if name == "failed":
                expect(page.locator(SMALL)).to_contain_text("計算途中出錯，沒算成。")
                page.locator("#plan-foot .finish-log").click()
                expect(page.locator("#job-block details[open]").first).to_be_visible()

        page.goto(f"{tab.base}/gradient?scheme=wait")
        page.locator("#plan-runs").click()
        page.wait_for_function(_KNOWN)
        expect(page.locator("#runs-here")).to_have_attribute("aria-pressed", "true")
        found = cast(list[tuple[str, list[list[str]]]], page.evaluate(_GROUPS))
        assert [(title, [row[0] for row in rows]) for title, rows in found] == [
            ("等你收尾", ["最佳化好了，還差 2 步"]), ("停在半路", ["最佳化到一半停了，能接著跑"]), ("沒算成", ["沒算成"])]
        assert all(row[2] == "不到 1 分" and ":" in row[1] for _, rows in found for row in rows), found
        page.locator("#runs-all").click()
        expect(page.locator("#job-list caption", has_text="已進 04")).to_be_visible()
        page.wait_for_function(_KNOWN)
        assert [title for title, _ in cast(list[list[object]], page.evaluate(_GROUPS))] == ["等你收尾", "停在半路", "已進 04", "沒算成"]
        page.mouse.move(5, 5)
        assert set(cast(list[str], page.evaluate(_RED_GROUPS, RED))) == {"沒算成"}
        for name in ("stopped", "next", "wait", "failed"):
            page.locator(f"#job-list tr[data-job='{last[name]}']").click()
            expect(page.locator("#job-facts")).to_contain_text(name)
            expect(go).to_have_text(FOOTS[name][2])
            expect(page.locator("#job-failures")).to_be_visible(visible=name == "failed")
            assert page.evaluate(_NEAR) == [], name
        assert page.locator("#zone-page").get_by_text("刪掉").count() == 0


def test_opening_without_a_room_picks_one_from_the_menu(browser: Browser, tmp_path: Path) -> None:
    """網址沒帶房間：講去哪裡選，沒有可以按的開始；從右上角選了那一間就讀得到圖、點得到區。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    _room(data_dir, "last-seen")
    with _direct_visit(browser, data_dir, launcher, "/gradient") as tab:
        page = tab.page
        expect(page.locator("#zone-page")).to_contain_text("在右上角選一間。")
        expect(page.locator(GO)).to_be_disabled()
        assert not [path for path in tab.asked if path.endswith("/plan")]
        page.evaluate("name => localStorage.setItem('aosr.lastScheme', name)", "last-seen")  # 這台瀏覽器上次看的是別間
        page.reload()
        page.locator("#room-menu-button").click()
        page.locator("#room-others").click()
        page.locator(f"#room-list a[href*='{NAME}']").click()
        expect(page.locator(".zm-map")).to_be_visible()
        page.locator(".zm-zone.search").first.click()
        expect(page.locator("#zone-card")).to_be_visible()
        expect(page.locator("#start")).to_be_enabled()


# ---- 進度、紀錄與提醒寫什麼 ----

def _with(**changes: object) -> Callable[[Route], None]:
    """真的回覆換掉其中幾格。"""
    def answer(route: Route) -> None:
        reply = route.fetch()
        route.fulfill(response=reply, json=reply.json() | changes)
    return answer


def _in_04(route: Route) -> None:
    """放進 04 之後那一跑當作算好了（考卷不真的算）。"""
    reply = route.fetch()
    body = reply.json()
    if body.get("adopted"):
        body["adopted"]["run_status"] = "done"
    route.fulfill(response=reply, json=body)


def _shown(epoch: float, zone: str) -> str:
    """瀏覽器 ``toLocaleString("zh-TW", {hour12: false})`` 的樣子：年月日不補零、時分秒補零。"""
    moment = datetime.fromtimestamp(epoch, ZoneInfo(zone))
    return f"{moment.year}/{moment.month}/{moment.day} {moment:%H:%M:%S}"


@pytest.mark.parametrize(("zone", "updated"), [("Asia/Taipei", "2026/11/11 20:01:00"), ("America/New_York", "2026/11/11 07:01:00")])
def test_every_time_is_printed_in_the_browser_time_zone(browser: Browser, tmp_path: Path, zone: str, updated: str) -> None:
    """搜尋寫的帶時區字串、工作紀錄的秒數，都照看網頁那台電腦的時區印（兩個時區各考一次，寫死加 8 小時也過不了）；
    沒寫時區的照原文印、標明沒寫時區，不替它猜。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    job = _direct_press(jobs)
    status = STATUS | {"started_at": "2026-11-11T12:00:00+00:00", "updated_at": "2026-11-11T12:01:00+00:00"}
    folder = _direct_folder(data_dir, job, status)
    created, launched = jobs._job(job).created_at, jobs._job(job).steps[0].launched_at
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={job}", timezone_id=zone) as tab:
        page = tab.page
        expect(page.locator("#job-progress")).to_contain_text(f"最後更新：{updated}")
        expect(page.locator("#job-title")).to_contain_text(f"開始 {_shown(created, zone)}")
        expect(page.locator("#job-steps")).to_contain_text(f"（{_shown(launched, zone)}）")
        page.locator("#plan-runs").click()
        expect(page.locator(f"#job-list tr[data-job='{job}']")).to_contain_text(f"今天 {_shown(created, zone)[-8:-3]}")
        (folder / folder_files.STATUS_FILE).write_text(json.dumps(status | {"updated_at": "2026-11-11T12:02:00"}), encoding="utf-8")
        _polled(page)
        expect(page.locator("#job-progress")).to_contain_text("最後更新：2026-11-11T12:02:00（沒寫時區）")


def test_what_was_tried_keeps_quick_and_retuned_apart_and_says_whose_names(browser: Browser, tmp_path: Path) -> None:
    """換樣板試過什麼：快篩與重調後分兩欄，沒進重調的標「（快篩）」、固定材料寫在表外、沒開的那一輪講為什麼；表下那一句照這一次的
    尺講能不能跟總分比。當時的材料庫沒存下來，名字照現在的那幾筆要講明；都對得上就不講。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    job = _direct_press(_direct_jobs(data_dir, launcher))
    folder = _direct_folder(data_dir, job, STATUS)
    wool = _ENTRY.validate_python({
        "kind": "optimizable", "id": "rock_wool_60k", "label": "60K 岩棉（改過名）", "provenance": "model", "source": "考卷自填流阻",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15})
    user_library_path(data_dir).write_text(library.dump_user_library((wool,)), encoding="utf-8")

    def tried(family: str) -> None:
        rows = [{"ledger_version": "aosr.material_gradient_templates.v5"},
                {"phase": "quick_score", "round": 0, "candidate": "x0@r0_c0->fixed:glass_wool_48k_50mm_gap50", "value": 3.7415},
                {"phase": "quick_score", "round": 0, "candidate": f"x0@r0_c0->{family}", "value": 3.1},
                {"phase": "template_decision", "round": 0, "value": 2.9358, "stop_reason": "沒有超過改善門檻",
                 "decision": {"baseline_value": 2.9358, "accepted": None, "outcomes": [{"candidate": f"x0@r0_c0->{family}", "value": 2.99}]}},
                {"phase": "template_decision", "round": 1, "value": 2.9358, "stop_reason": "換樣板求值到上限",
                 "decision": {"baseline_value": None, "accepted": None}}]
        (folder / folder_files.TEMPLATES_FILE).write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    tried("rock_wool_60k")
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={job}") as tab:
        page, box, note = tab.page, tab.page.locator("#job-template-tries"), tab.page.locator("#job-template-tries p.names-note")
        expect(note).to_contain_text("這一場開跑時的材料庫沒有存下來")
        expect(note).to_contain_text("「60K 岩棉（改過名）」的名字照現在的材料庫")
        expect(box.locator("p.tried-fixed")).to_contain_text("整塊換成「48K 玻璃棉 50 mm＋50 mm 空腔（固定，整塊選或不選）」快篩 3.7415（沒選）")
        box.locator("summary").click()
        expect(box.locator("thead th")).to_have_text(["牆／區", "換成", "快篩合分", "重調後", "比現狀", "結果"])
        assert [row.locator("td").all_inner_texts()[2:5] for row in box.locator("tbody tr").all()] == [
            ["3.7415", "沒進重調", "+0.8057（快篩）"], ["3.1000", "2.9900", "+0.0542"]]
        expect(box).to_contain_text("第 1 輪：現狀 2.9358；都沒換：沒有超過改善門檻")
        expect(box).to_contain_text("第 2 輪沒開：換樣板求值到上限")
        tried("glass_wool_48k")
        for ruler, words in ((None, "合分越小越好。快篩是"), ("current", "跟結果頁的總分同一把尺"), ("old", "用的是舊的低頻分數，不能跟總分比")):
            if ruler:  # 哪一把尺由伺服器認（另有考卷）；這裡只看畫面照它給的那個字講
                page.route(_same_path(f"{RUNS}/{job}/detail"), _with(template_ruler=ruler))
            _polled(page)
            expect(box.locator("p.hint")).to_contain_text(words)
        expect(note).to_have_count(0)


def test_the_vpr_note_stays_open_across_updates_and_is_absent_without_one(browser: Browser, tmp_path: Path) -> None:
    """有 VPR 的那一次：「為什麼」點開後，更新到一模一樣的內容不把它收起來。沒有 VPR 的：「注意」整塊藏著，搜尋印了注意才只有那一行。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    _room(data_dir, "vpr")
    _direct_zone(data_dir / "schemes" / "vpr.json", "x0", "r0_c1", material=BONDED_VPR)
    jobs = _direct_jobs(data_dir, launcher, 2)
    with_it = _direct_press(jobs, "vpr", card=0)
    _direct_stopped(jobs, launcher, with_it)
    without = _direct_press(jobs, card=1)
    _direct_folder(data_dir, without, STATUS)
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme=vpr&job={with_it}", cards=2) as tab:
        page, why = tab.page, tab.page.locator("#job-reference details p")
        expect(page.locator("#job-reference")).to_contain_text("前牆有 VPR：這一跑的分數只能參考")
        page.locator("#job-reference details summary").click()
        words = why.inner_text()
        with page.expect_response(_reply_from(f"{RUNS}/{with_it}/detail")):
            _polled(page)
        assert why.is_visible() and why.inner_text() == words and "300 Hz" in words
        page.goto(f"{tab.base}/gradient?scheme={NAME}&job={without}")
        expect(page.locator("#job-progress li").first).to_be_visible()
        expect(page.locator("#job-notes")).to_be_hidden()
        _log(data_dir, without, 0, NOTE)
        _polled(page)
        expect(page.locator("#job-notes li")).to_have_text([NOTE])
        assert page.locator(".ref-note, .ref-tag").count() == 0


class _Blind(FakeLauncher):
    """``broken`` 時查不到服務清單。"""

    broken = False

    def active_units(self) -> set[str]:
        if self.broken:
            raise LaunchFailed("服務管理沒有回應")
        return super().active_units()


def test_the_card_that_blocks_is_named_and_the_chosen_card_survives_a_failed_update(browser: Browser, tmp_path: Path) -> None:
    """卡 1 上停下的那一次按接著跑、卡 1 被別處用了：講的是卡 1，不是畫面上選著的卡 2。選了卡 2 之後查不到忙不忙：不准開，
    查得到了還是卡 2、照樣開得了，開的真的是卡 2。"""
    data_dir, launcher = _direct_data(tmp_path), _Blind()
    jobs = _direct_jobs(data_dir, launcher, 2)
    old = _direct_press(jobs, card=0)
    _direct_stopped(jobs, launcher, old)
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(409,)) as tab:
        page, go, card = tab.page, tab.page.locator(GO), tab.page.locator("#card")
        open_another(page)
        card.select_option("1")
        pick_record(page, old)
        expect(page.locator("#job-resume")).to_be_enabled()
        _pause(page)
        tab.settled()  # 選卡、點紀錄時問的清單與預覽都回完：還在路上的那一份會先說卡 1 忙，鈕就先停用了（#2237）
        launcher.active.add(ELSEWHERE)  # 別處剛開，這一頁還不知道
        page.locator("#job-resume").click()
        expect(page.locator("#job-message")).to_have_text(re.compile(r"卡 1 .*等它做完或先停掉"))
        assert len(launcher.launched) == 1
        page.clock.resume()
        launcher.active.clear()
        _polled(page)
        back_to_map(page)  # 剛才已經說要另開一次，回到圖就是開始前
        card.select_option("1")
        expect(go).to_be_enabled()
        launcher.broken = True
        _polled(page)
        expect(page.locator(SMALL)).to_contain_text("一時查不到機器忙不忙，等一下再按。")
        expect(go).to_be_disabled()
        launcher.broken = False
        _polled(page)
        expect(card).to_have_value("1")
        expect(go).to_be_enabled()
        go.click()
        expect(page.locator(HEAD)).to_have_text("正在最佳化材料")
        assert launcher.launched[-1][0].endswith("-gpu1") and len(launcher.launched) == 2


class _Walls:
    """假的原牆：附表照 ``replies`` 一次給一筆、給完重複最後一筆；原牆那一筆先是在算，``ended`` 之後是沒算成，或（404）不見了。"""

    def __init__(self, replies: list[tuple[int, Record]], ending: int) -> None:
        self.replies, self.ending, self.ended = replies, ending, False
        self.asked: list[int] = []

    def table(self, route: Route) -> None:
        status, body = self.replies[min(len(self.asked), len(self.replies) - 1)]
        self.asked.append(status)
        route.fulfill(status=status, json=body)

    def original(self, route: Route) -> None:
        gone = self.ended and self.ending == 404
        route.fulfill(status=404 if gone else 200, json={"error": "沒有這一筆"} if gone else {"status": "failed" if self.ended else "running"})


def _wall(state: str, **extra: object) -> tuple[int, Record]:
    """附表的回覆，結論由正式的那一支補。"""
    found = ZoneResultView.model_validate({"zoned": True, "state": state, "baseline_run_id": "be" * 16} | extra)
    return 200, cast(Record, with_verdict(found, "run").model_dump(mode="json"))


def test_a_wall_that_is_not_being_computed_is_never_said_to_be(browser: Browser, tmp_path: Path) -> None:
    """放進 04 之後跟原牆比：原牆沒算成時不寫「還在算」，也不一直重問；真的在算時照講、只問原牆那一筆，之後沒算成、不見了、讀不到，
    那一句就收掉；讀得到了再照講比較的結論。只開這一頁不會替原牆開算。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher)
    job = _direct_press(jobs)
    _direct_recalculated(jobs, launcher, job)
    adopted = cast(Record, _direct_follow(jobs).adopt(job)["adopted"])
    zones = f"/api/results/{adopted['run_id']}/zones"
    failed, running = _wall("failed", auto_start=True, can_start=True, attempts=1), _wall("running", running=True)
    broken = 503, cast(Record, {"error": "考卷故意的"})
    loses = _wall("done", verdict={"text": "總分比原牆差 0.63，推薦維持原牆", "recommend": "original"})
    cases = [_Walls([failed], 200), _Walls([running, failed], 200), _Walls([running, failed], 404), _Walls([running, broken, loses], 200)]
    with _direct_visit(browser, data_dir, launcher, "/gradient", missed=(404, 503)) as tab:
        page, verdict, foot = tab.page, tab.page.locator("#job-verdict"), tab.page.locator(SMALL)
        page.route(_same_path(f"{RUNS}/{job}/detail"), _in_04)
        for wall in cases:
            page.route(_same_path(zones), wall.table)
            page.route(_same_path(f"/api/runs/{'be' * 16}"), wall.original)
            page.goto(f"{tab.base}/gradient?scheme={NAME}&job={job}")
            _until(page, wall.asked.__len__)
            if len(wall.replies) > 1:
                expect(verdict).to_have_text("原牆還在算，先不推薦。")
                expect(foot).to_contain_text("原牆還在算，先不推薦。")
                _later(page)
                assert wall.asked == [200]  # 在算時只問原牆那一筆，不重讀附表
                wall.ended = True
                with page.expect_response(_reply_from(zones)):
                    page.clock.run_for(5000)
            expect(verdict).to_be_hidden()
            expect(foot).not_to_contain_text("原牆還在算")
            _later(page)
            _later(page)
            if wall.replies[-1] is loses:
                expect(verdict).to_have_text("總分比原牆差 0.63，推薦維持原牆。")
            else:
                expect(verdict).to_be_hidden()
            assert wall.asked == [status for status, _ in wall.replies]  # 沒有別的可等就不再問


def _later(page: Page) -> None:
    """過 32 秒：超過附表重問的間隔。"""
    page.clock.run_for(32_000)
    page.wait_for_function("() => !polling && ![...wallSaid.values()].some(item => item.asking)")


def test_the_card_writes_the_range_this_zone_uses(browser: Browser, tmp_path: Path) -> None:
    """這一區自己設了可調範圍：右欄那張卡一種材料一行，寫公釐；不調空腔的不寫空腔；沒設範圍的區沒有這幾行。
    現行預覽的回覆沒有帶這一格（產品缺口，已回報），所以這裡用正式的算法算好補進去，守的只是畫面怎麼寫。"""
    wool, thin = "glass_wool_48k", "glass_wool_24k"
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    write_design(data_dir, DesignSettings.model_validate({"scheme_id": NAME, "zones": {"x0": {
        "r0_c0": {"mode": "search", "allowed": [wool, thin], "ranges": {
            wool: {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.15]}, thin: {"porous_m": [0.1, 0.2]}}},
        "r1_c1": {"mode": "search"}}}}), _scheme())
    jobs = _direct_jobs(data_dir, FakeLauncher())
    plan = jobs._job(_direct_press(jobs)).plan
    ranges = used_ranges(plan, load_material_gradient_settings(config_path("material_gradient.toml")))

    def answer(route: Route) -> None:
        reply = route.fetch()
        assert "ranges" not in reply.json()
        route.fulfill(response=reply, json=reply.json() | {"ranges": ranges})
    with _direct_site(data_dir, launcher) as base, _direct_tab(browser, base, "/gradient") as tab:
        page, card = tab.page, tab.page.locator("#zone-card")
        page.route(_same_path(f"/api/gradient/schemes/{NAME}/plan"), answer)
        page.goto(f"{base}/gradient?scheme={NAME}")
        page.locator('.zm-zone[data-zone="x0/r0_c0"]').click()
        expect(card.locator(".range-line")).to_have_count(2)
        expect(card.locator(f".range-line[data-family={wool}]")).to_contain_text("：棉 50～100 mm、空腔 0～150 mm")
        assert card.locator(f".range-line[data-family={thin}]").inner_text().rsplit("：", 1)[1] == "棉 100～200 mm"
        expect(card).not_to_contain_text(" cm")
        page.locator('.zm-zone[data-zone="x0/r1_c1"]').click()
        expect(page.locator('.zm-zone[data-zone="x0/r1_c1"]')).to_have_class(re.compile(r"\bselected\b"))
        expect(card.locator(".range-line")).to_have_count(0)


# ---- 03 與這一頁來回 ----

NEW, PLAIN, SLANT = "opt-eight", "opt-box", "B 右前斜牆"
SIZES = ((1920, 1080), (1440, 900), (1280, 720))
OF_03 = {"head": "#zone-head", "keys": "#zone-keys", "nav": "#zone-mini-plan", "foot": "#zone-result", "go": "#zone-page-search"}
HERE = {"head": "#plan-head", "keys": "#plan-keys", "nav": "#plan-nav", "foot": "#plan-foot", "go": GO}
_BOXES = """parts => Object.fromEntries(Object.entries(parts).map(([name, selector]) => {
    const box = document.querySelector(selector).getBoundingClientRect(); return [name, [box.x, box.y, box.width, box.height]]; }))"""
_OVERFLOW = "() => [document.documentElement.scrollWidth - innerWidth, document.documentElement.scrollHeight - innerHeight]"
_ZONES = "() => [...document.querySelectorAll('#plan-table [data-zone]')].map(node => node.dataset.zone).sort()"
_ZONES_03 = "() => [...document.querySelectorAll('#zone-map .zv-zone')].map(node => `${node.dataset.wall}/${node.dataset.zone}`).sort()"
# 這一頁讀完了：頁底說得出話、右上小圖與房間圖都畫好了。
_READY = """() => { const foot = document.getElementById('plan-foot'); return foot && foot.childElementCount && !foot.innerText.includes('讀取中')
    && document.getElementById('plan-nav').childElementCount && document.querySelector('#plan-table svg') !== null; }"""
# 03 這一刻的看法：標題、單面圖在不在、按著的是哪一種、記的那一筆還在不在。一次讀完，不等、不重試。
_SEEN_03 = """() => ({title: document.getElementById('zone-head-title').textContent, face: document.getElementById('zone-face-map') !== null,
    view: document.querySelector('#zone-head .zf-seg [aria-pressed=true]').textContent, kept: sessionStorage.getItem('aosr.zoneLeftFace')})"""
ONE_FACE = {"title": SLANT, "face": True, "view": "單面", "kept": None}
WHOLE_FLAT = {"title": "全部", "face": False, "view": "展開圖", "kept": None}


def _enter_03(page: Page) -> None:
    """03 開好、面名也回來了：斜牆的面跟著限制判決才有。"""
    page.wait_for_function("() => document.body.dataset.inputReady === 'true'")
    expect(page.locator("#zone-page")).to_be_visible()
    page.wait_for_function("() => zoneFacesReady()")


def _legend(page: Page, keys: str) -> list[str]:
    return [*page.locator(f"{keys} .zf-key .zf-word").all_inner_texts(), page.locator(f"{keys} .zf-sum").inner_text()]


def test_coming_from_03_nothing_jumps_and_going_back_keeps_the_view(browser: Browser, tmp_path: Path) -> None:
    """從 03 的 3D 按過去：展開圖、34 區連斜牆都在、圖例一字不差，三種視窗大小、三種看法都不差一個像素、不用捲；右上小圖按哪一面
    就看哪一面；回 03 還是原來的 3D。"""
    eight_faces().named(NEW).write(tmp_path)
    with _direct_visit(browser, tmp_path, FakeLauncher(), f"/?step=03&scheme={NEW}") as tab:
        page = tab.page
        _enter_03(page)
        page.locator("#zone-tab-flat").click()
        expect(page.locator("#zone-keys-total")).to_have_text("共 34 區")
        expect(page.locator("#zone-page-search")).to_have_text("讓程式挑材料 ›試不同材料，找更好的")
        before = dict[tuple[int, int], object]()
        for size in SIZES:
            page.set_viewport_size({"width": size[0], "height": size[1]})
            before[size] = page.evaluate(_BOXES, OF_03)
        legend, flat = _legend(page, "#zone-keys"), cast(list[str], page.evaluate(_ZONES_03))
        page.locator("#zone-3d-perspective").click()
        expect(page.locator("#zone-3d")).to_be_visible()
        page.locator("#zone-page-search").click()
        page.wait_for_url("**/gradient?**")
        page.wait_for_function(_READY)
        expect(page.locator("#plan-view-flat")).to_have_attribute("aria-pressed", "true")
        assert page.evaluate(_ZONES) == flat and len(flat) == 34 and sum(name.startswith(("front_left/", "front_right/")) for name in flat) == 2
        assert _legend(page, "#plan-keys") == legend == ["最佳化材料 14", "指定 1", "初始材質 17", "門窗 2", "共 34 區"]
        for size in SIZES:
            page.set_viewport_size({"width": size[0], "height": size[1]})
            for shown in ("#plan-view-3d", "#plan-view-face", "#plan-view-flat"):
                page.locator(shown).click()
                expect(page.locator(shown)).to_have_attribute("aria-pressed", "true")
                assert page.evaluate(_BOXES, HERE) == before[size] and page.evaluate(_OVERFLOW) == [0, 0], (size, shown)
        expect(page.locator(HEAD)).to_have_text("14 區還沒最佳化過")
        page.locator("#plan-tab-front_right").click()
        expect(page.locator("#zone-head-title")).to_have_text(SLANT)
        assert page.evaluate(_ZONES) == [name for name in flat if name.startswith("front_right/")]
        page.locator("#back-to-input").click()
        _enter_03(page)
        expect(page.locator("#zone-3d")).to_be_visible()
        expect(page.locator("#zone-3d-perspective")).to_have_attribute("aria-pressed", "true")


def _reopened(page: Page, name: str, left: tuple[str, str] | None = None) -> None:
    """在同一頁重開一份方案（整頁載入走的也是這一支）。``left``：先放好離開時記的那一筆（哪一間、哪一面）。"""
    if left:
        page.evaluate("([scheme, wall]) => sessionStorage.setItem('aosr.zoneLeftFace', JSON.stringify({scheme, wall}))", list(left))
    assert page.evaluate("name => openScheme(name)", name) is True


def test_going_back_to_03_returns_to_the_same_face_once(browser: Browser, tmp_path: Path) -> None:
    """03 單面看斜牆，前往最佳化材料再回來，還是那一面。用過就丟；從整間房離開不留舊的；換了房間、那一面不在了、等面名時自己換了看法，
    都是預設的看法、不報錯。"""
    four_corners().named(NEW).write(tmp_path)
    shoebox().named(PLAIN).write(tmp_path)
    with _direct_visit(browser, tmp_path, FakeLauncher(), f"/?step=03&scheme={NEW}") as tab:
        page = tab.page
        _enter_03(page)
        page.locator("#zone-tab-flat").click()
        page.locator("#zone-tab-front_right").click()
        expect(page.locator("#zone-head-title")).to_have_text(SLANT)
        page.locator("#zone-page-search").click()
        page.wait_for_url("**/gradient?**")
        page.wait_for_function(_READY)
        page.locator("#back-to-input").click()
        page.wait_for_url("**/?scheme=**")
        _enter_03(page)
        assert page.evaluate(_SEEN_03) == ONE_FACE
        page.locator("#zone-tab-all").click()
        _reopened(page, NEW)
        _enter_03(page)
        assert page.evaluate(_SEEN_03) == WHOLE_FLAT | {"view": "3D"}
        page.locator("#zone-tab-flat").click()
        page.evaluate("name => { sessionStorage.setItem('aosr.zoneLeftFace', JSON.stringify({scheme: name, wall: 'x0'})); zoneLeaveFace(name); }", NEW)
        assert page.evaluate(_SEEN_03) == WHOLE_FLAT
        for left in ((NEW, "x0"), (PLAIN, "front_right")):  # 換了房間（兩間都有前牆）；同一間、斜角被拿掉了
            _reopened(page, PLAIN, left)
            _enter_03(page)
            assert (page.locator("#zone-tab-x0").count(), page.locator("#zone-tab-front_right").count()) == (1, 0)
            assert page.evaluate(_SEEN_03) == WHOLE_FLAT, left
        held = _hold(page, "/api/zone-limits")
        with page.expect_request("**/api/zone-limits"):
            _reopened(page, NEW, (NEW, "front_right"))
        assert page.evaluate("zoneFacesReady()") is False and page.evaluate(_SEEN_03) == WHOLE_FLAT
        page.locator("#zone-tab-flat").click()  # 面名還在路上時自己按了展開圖：面名回來也不把人拉去那一面
        page.route(_same_path("/api/zone-limits"), lambda route: route.continue_())
        for route in held:
            route.continue_()
        _enter_03(page)
        assert page.locator("#zone-tab-front_right").count() == 1 and page.evaluate(_SEEN_03) == WHOLE_FLAT


def test_going_back_opens_the_saved_room_not_a_newer_one(browser: Browser, tmp_path: Path) -> None:
    """最佳化材料頁開著時，這一間的存檔換了尺寸、又多了一間更新的：回 03 開的是這一間、現在存著的尺寸。"""
    data_dir = _direct_data(tmp_path)
    with _direct_visit(browser, data_dir, FakeLauncher()) as tab:
        page = tab.page
        expect(page.locator("#start")).to_be_enabled()
        saved = data_dir / "schemes" / f"{NAME}.json"
        room = cast(Record, cast(Record, json.loads(saved.read_bytes())["scene"])["room_m"])
        _room(data_dir, "newer-room")
        later = saved.stat().st_mtime + 5
        os.utime(data_dir / "schemes" / "newer-room.json", (later, later))
        expect(page.locator("#back-to-input")).to_have_text(BACK_TO_03)
        page.locator("#back-to-input").click()
        page.wait_for_function("name => document.body.dataset.inputReady === 'true' && openedId === name", arg=NAME)
        expect(page.locator("body")).to_have_attribute("data-step", "03")
        expect(page.locator("#zone-page")).to_be_visible()
        for axis, value in room.items():
            expect(page.locator(f"#room-{axis}")).to_have_value(f"{value:g}")
