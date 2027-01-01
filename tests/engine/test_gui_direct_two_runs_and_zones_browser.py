"""#2216：真的在瀏覽器裡看兩份並排的搜尋，以及 03 與最佳化材料頁講的是不是同一批區。

前半：會開哪幾份、停哪一份、一份沒開起來怎麼補、鍵盤焦點落在哪裡；後半：兩頁的區號、分類與重選固定材料的深度。
後端是真的（預覽、開始、清單都走正式路由），只有「開服務」那一層是假的；有幾張卡由考卷說。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import APIResponse, Browser, Locator, Page, Route, expect
from pydantic import TypeAdapter

from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.result_documents import DIRECT_RESULT_VERSION
from aosr.gui.gradient_cards import UNCOUNTED_TEXT
from aosr.gui.gradient_jobs import LaunchFailed
from aosr.gui.zone_design import DesignSettings, write_design
from aosr.materials.library import LibraryEntry, dump_user_library
from aosr.reporting.scheme import Scheme
from tests.engine._construction_cases import construction
from tests.engine._direct_gui_cases import (
    JOBS, DirectRaces, _direct_computing, _direct_data, _direct_ended, _direct_folder, _direct_jobs, _direct_open, _direct_press,
    _direct_room, _direct_searched, _direct_site, _direct_stopped, _direct_tab, _direct_visit, _flags, _flush, _hold, _pause, _polled, _release, _reply_from, _same_path, _tab_to, _until, browser as browser,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, STATUS, Record
from tests.engine._gradient_page_steps import open_another
from tests.engine._input_page_steps import press_save, wait_settled
from tests.engine._input_step import in_step, show_step
from tests.engine._surface_zone_cases import NEW, zone_document
from tests.engine._zone_material_steps import pick_fixed_row
from tests.engine._zone_tally_room import CASES, Case, folded_numbers

GO = "#plan-foot .finish-go"
LINE = "#one-run-line"
BOTH = "卡 1 從 48K 玻璃棉、卡 2 從 24K 玻璃棉 開始"
ELSEWHERE = f"aosr-gradient-{'9' * 32}-0-gpu0"  # 別處在卡 1 上開的搜尋
PLAN = f"/api/gradient/schemes/{NAME}/plan"


def _cards(launcher: FakeLauncher) -> list[int]:
    """真的開出去的每一份用哪張卡，照先後。"""
    return [int(card) for _, argv, _, _ in launcher.launched for card in _flags(argv, "--gpu-index")]


def _card(page: Page, job_id: str, action: str = "") -> Locator:
    """並排的那一份（或它的那一顆鈕）。"""
    return page.locator(f"#pair-cards [data-job='{job_id}']{f' [data-action={action}]' if action else ''}")


def _edit(page: Page, value: str) -> None:
    """改進階設定裡的「最多幾步」，等到該重新預覽的時候。"""
    if page.locator("#run-options").get_attribute("open") is None:
        page.locator("#run-options > summary").click()
    page.locator("#max-steps").fill(value)
    page.clock.run_for(400)


# ---- 並排的兩份 ----

def test_two_runs_sit_side_by_side_and_stop_separately(browser: Browser, tmp_path: Path) -> None:
    """按一次開兩份、左右並排，各寫各的起點與進度，還沒算完不標誰好；停的只有按的那一份。停之前先問：按不要停就照跑，
    問到一半換了一輪就照現在的再問；停掉的那份在原來那張卡接著跑，另一份從頭到尾沒被動過。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher, 2)
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(409,)) as tab:
        page, cards = tab.page, tab.page.locator("#pair-cards .pair-card")
        expect(page.locator(LINE)).to_have_text(BOTH)
        assert page.locator("#card option").all_inner_texts() == ["自動", "卡 1", "卡 2"]
        for shown in (LINE, "#card"):  # 選卡與會開哪幾份直接看得到，不在摺疊裡
            assert page.locator(shown).is_visible() and page.locator(shown).evaluate("node => node.closest('details') === null")
        page.locator(GO).click()
        expect(cards).to_have_count(2)
        assert len(tab.sent("start")) == 1 and _cards(launcher) == [0, 1]
        left, right = (cast(dict[str, float], card.bounding_box()) for card in cards.all())
        assert left["y"] == right["y"] and left["x"] + left["width"] <= right["x"]
        first, second = (str(card.get_attribute("data-job")) for card in cards.all())
        folders = {job: _direct_folder(data_dir, job, STATUS | {"rounds_done": rounds, "last_value": score})
                   for job, rounds, score in ((first, 12, 3.41), (second, 9, 3.32))}
        _polled(page)
        for job, start, rounds, score in ((first, "48K", 12, "3.41"), (second, "24K", 9, "3.32")):
            for said in (f"從 {start} 玻璃棉 開始", f"做完 {rounds} 輪", f"搜尋分數 {score}"):
                expect(_card(page, job)).to_contain_text(said)
        assert page.locator(".pair-better").count() == 0
        _direct_computing(folders[second])
        _polled(page)
        for answer in ("no", "yes"):
            _card(page, second, "stop").click()
            expect(page.locator("#stop-ask")).to_contain_text("第一段已經算了 1 小時 12 分")
            if answer == "yes":
                _direct_computing(folders[second], phase="rounds", round_number=2)
                page.locator("#stop-yes").click()
                expect(page.locator("#stop-ask")).to_contain_text("調厚度第 2 輪已經算了 1 小時 12 分")
            assert not (folders[second] / folder_files.STOP_FILE).exists()
            page.locator(f"#stop-{answer}").click()
        expect(page.locator("#pair-message")).to_have_text("已送出停止，算完手上這一次就停。")
        expect(_card(page, second)).to_contain_text("停止中")
        expect(_card(page, first)).to_contain_text("最佳化中")
        assert [(folders[job] / folder_files.STOP_FILE).is_file() for job in (first, second)] == [False, True]
        _direct_ended(jobs, launcher, second, EXIT_STOPPED)
        _polled(page)
        _card(page, second, "resume").click()
        expect(page.locator("#pair-message")).to_have_text("接著跑了。")
        assert launcher.launched[-1][0] == f"aosr-gradient-{second}-1-gpu1"


def test_another_run_is_asked_about_and_the_old_pair_stays_in_the_records(browser: Browser, tmp_path: Path) -> None:
    """另開一次先問，預設留著這次、Esc 按不掉；按了只是回到開始前，什麼都沒送。舊的那一次還在紀錄裡，點它照樣並排、照樣收尾。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher, 2)
    for job in _direct_open(jobs):
        _direct_searched(jobs, launcher, job)
    with _direct_visit(browser, data_dir, launcher, cards=2) as tab:
        page, ask, go = tab.page, tab.page.locator("#again-ask"), tab.page.locator(GO)
        expect(go).to_have_text("下一步：計算完整數據")
        page.locator("#again").click()
        expect(ask).to_contain_text("會留在「最佳化過的紀錄」，之後還能接著做。")
        expect(page.locator("#again-no")).to_be_focused()
        page.keyboard.press("Escape")
        expect(ask).to_be_visible()
        page.locator("#again-no").click()
        expect(go).to_have_text("下一步：計算完整數據")
        open_another(page)
        expect(go).to_have_text("開始最佳化")
        page.locator("#plan-runs").click()
        expect(page.locator("#job-list tr")).to_have_count(1)
        page.locator("#job-list tr").click()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        expect(go).to_have_text("下一步：計算完整數據")
        expect(go).to_be_enabled()
        assert tab.sent("start") == [] and len(launcher.launched) == 2


@pytest.mark.parametrize("content", ["no score", "broken"])
def test_an_unreadable_result_is_not_compared(browser: Browser, tmp_path: Path, content: str) -> None:
    """一份的結果檔壞了：不拿進度裡的分數頂替、不標誰較好、也不叫人接著算；另一份的分數照寫。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher, 2)
    first, second = _direct_open(jobs)
    folder = _direct_searched(jobs, launcher, first, 3.0)
    _direct_searched(jobs, launcher, second, 3.1)
    (folder / folder_files.STATUS_FILE).write_text(json.dumps(STATUS | {"last_value": 2.5}), encoding="utf-8")
    (folder / folder_files.RESULT_FILE).write_text(
        "{" if content == "broken" else json.dumps({"format_version": DIRECT_RESULT_VERSION}), encoding="utf-8")
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={second}", cards=2) as tab:
        page = tab.page
        expect(page.locator("#job-head")).not_to_have_text("讀取中…")
        assert "2.50" not in page.locator("#zone-page").inner_text() and page.locator(".pair-better").count() == 0
        if content == "broken":  # 連是哪一版寫的都認不出：整次當成只能看的舊紀錄，不給分數、不給按鈕
            page.locator("#plan-runs").click()
            row = page.locator(f"#job-list tr[data-job='{first}']")
            expect(row).to_contain_text("停在一半")
            assert "舊紀錄（只能看）" in row.evaluate("node => node.closest('table').caption.textContent") and "2.50" not in row.inner_text()
        else:
            expect(_card(page, first).locator(".pair-search")).to_have_text("")
            expect(_card(page, second).locator(".pair-search")).to_have_text("搜尋分數 3.10")


def test_each_card_offers_only_what_it_can_do(browser: Browser, tmp_path: Path) -> None:
    """一份接不起來、另一份接得起來：接不起來的沒有「接著跑」並講為什麼，頁底先接還接得起來的那一份。清單是更新前問的、
    按了才被擋：頁底當場換成另開一次，不說可以再按一次；檔案換回來又接得了。看著接不起來的那一份要另開時，先提醒另一份還在。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs, reason = _direct_jobs(data_dir, launcher, 2), "程式更新過，這一次接不下去，要另開一次"
    alive, dead = _direct_open(jobs)
    _direct_stopped(jobs, launcher, alive)
    _direct_folder(data_dir, dead, STATUS, physics_identity="phys-v1:" + "0" * 64)
    _direct_ended(jobs, launcher, dead, EXIT_STOPPED)
    project = next((data_dir / "gradient" / alive).rglob(folder_files.PROJECT_FILE))
    good = project.read_bytes()
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(409,)) as tab:
        page, go, say = tab.page, tab.page.locator(GO), tab.page.locator("#plan-foot .finish-say")
        expect(_card(page, dead)).to_contain_text(reason)
        expect(_card(page, dead, "resume")).to_have_count(0)
        expect(_card(page, alive, "resume")).to_be_enabled()
        expect(go).to_have_text("接著跑")
        _pause(page)
        project.write_text(json.dumps(json.loads(good) | {"physics_identity": "phys-v1:" + "0" * 64}), encoding="utf-8")
        go.click()
        expect(go).to_have_text("另開一次最佳化材料")
        expect(say).to_contain_text(reason)
        expect(say).not_to_contain_text("可以再按一次")
        project.write_bytes(good)
        _polled(page)
        expect(go).to_have_text("接著跑")
        assert len(launcher.launched) == 2
        _card(page, dead, "open").click()
        expect(go).to_have_text("另開一次最佳化材料")
        go.click()
        expect(page.locator("#again-kept")).to_contain_text("另一份還能接著做")
        page.locator("#again-no").click()
        expect(go).to_be_focused()
        _card(page, alive, "resume").click()
        expect(page.locator("#pair-message")).to_have_text("接著跑了。")
        assert [unit for unit, *_ in launcher.launched[2:]] == [f"aosr-gradient-{alive}-1-gpu0"]


# ---- 畫面寫什麼，就只能開什麼 ----

def test_a_card_that_freed_up_unnoticed_is_listed_before_anything_opens(browser: Browser, tmp_path: Path) -> None:
    """畫面寫只開一份，下一次更新之前卡剛空出來就按：一份都不開，講原因並把上面那一行換成現在的；照著再按才開兩份。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    launcher.active.add(ELSEWHERE)
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(409,)) as tab:
        page = tab.page
        expect(page.locator(LINE)).to_have_text("只開一份：卡 2 從 48K 玻璃棉 開始（卡 1 在用）")
        _pause(page)
        launcher.active.clear()
        page.locator(GO).click()
        expect(page.locator("#start-message")).to_contain_text("能用的卡剛變了")
        expect(page.locator(LINE)).to_have_text(BOTH)
        assert launcher.launched == []
        page.locator(GO).click()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        old, new = tab.sent("start")
        assert _cards(launcher) == [0, 1] and old["plan_id"] != new["plan_id"]


def test_the_question_is_asked_again_when_a_card_frees_up(browser: Browser, tmp_path: Path) -> None:
    """「跑過了」那一問開著時另一張卡剛好空出來：按下去不多開，收掉舊的那一問、重列現在的；再按一次重新問，照著按才開兩份。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    jobs = _direct_jobs(data_dir, launcher, 2)
    first, second = _direct_open(jobs)
    _direct_searched(jobs, launcher, second)
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(409,)) as tab:
        page, ask = tab.page, tab.page.locator("#repeat-ask")
        open_another(page)
        expect(page.locator(LINE)).to_have_text("只開一份：卡 2 從 24K 玻璃棉 開始（卡 1 正在跑另一個起點）")
        page.locator(GO).click()
        expect(ask.locator("button")).to_have_text(["照樣再跑一次", "不跑了"])
        _pause(page)
        _direct_searched(jobs, launcher, first)
        page.locator("#repeat-all").click()
        expect(page.locator("#start-message")).to_contain_text("能用的卡剛變了")
        expect(ask).to_be_hidden()
        expect(page.locator(LINE)).to_have_text(BOTH)
        assert len(launcher.launched) == 2
        page.locator(GO).click()
        expect(ask).to_contain_text(BOTH)
        page.locator("#repeat-all").click()
        expect(ask).to_be_hidden()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        assert _cards(launcher) == [0, 1, 0, 1]


def test_a_preview_that_arrives_late_opens_only_what_is_shown(browser: Browser, tmp_path: Path) -> None:
    """舊的預覽晚到、清單早就說兩張卡都空：畫面照晚到的那一份寫只開一份，照著按一份都不開、換成現在的；再按才開兩份。"""
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    launcher.active.add(ELSEWHERE)
    late = list[tuple[Route, APIResponse]]()

    def answered(route: Route) -> None:
        """第一筆的答案算好了才扣住，後面的照常回。"""
        answer = route.fetch()
        if late:
            route.fulfill(response=answer)
        else:
            late.append((route, answer))
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(409,)) as tab:
        page = tab.page
        _pause(page)
        page.route(f"**{PLAN}", answered)
        _edit(page, "43")
        _until(page, lambda: late)
        launcher.active.clear()
        listing = _hold(page, JOBS)
        page.clock.run_for(5000)  # 清單等時鐘停了才回：它一回就排著重新預覽（0.3 秒後），時鐘還在走的話新的會搶先，考不到晚到的那一份
        _until(page, lambda: listing)
        page.route(_same_path(JOBS), lambda held: held.continue_())
        _release(page, listing)
        page.wait_for_function("() => !polling", polling=20)
        _flush(page)
        route, answer = late[0]
        with page.expect_response(_reply_from(PLAN)):
            route.fulfill(response=answer)
        expect(page.locator(GO)).to_be_enabled()
        expect(page.locator(LINE)).to_contain_text("只開一份：卡 2 從")
        _polled(page)
        page.locator(GO).click()
        expect(page.locator(LINE)).to_have_text(BOTH)
        assert launcher.launched == []
        page.locator(GO).click()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        assert _cards(launcher) == [0, 1] and all(_flags(argv, "--max-steps") == ["43"] for _, argv, _, _ in launcher.launched)


def test_nothing_opens_while_the_cards_cannot_be_counted(browser: Browser, tmp_path: Path) -> None:
    """按下去那一刻數不出有幾張卡：一份都不開，畫面講原因；數得到了，照原本列的再按就開那兩份。"""
    data_dir, launcher, count = _direct_data(tmp_path), FakeLauncher(), list[int | None]([2])
    with _direct_visit(browser, data_dir, launcher, cards=lambda: count[0], missed=(409,)) as tab:
        page = tab.page
        expect(page.locator(LINE)).to_have_text(BOTH)
        count[0] = None
        page.locator(GO).click()
        expect(page.locator("#start-message")).to_contain_text(UNCOUNTED_TEXT.split("，")[0])
        assert launcher.launched == [] and not list((data_dir / "gradient").iterdir())
        count[0] = 2
        expect(page.locator(GO)).to_be_enabled()
        page.locator(GO).click()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        assert _cards(launcher) == [0, 1]


class _Flaky(FakeLauncher):
    """``broken`` 時查不到服務清單。"""

    broken = False

    def active_units(self) -> set[str]:
        if self.broken:
            raise LaunchFailed("服務管理沒有回應")
        return super().active_units()


@pytest.mark.parametrize("first", ["service", "invalid", "ok"])
def test_one_edit_asks_once_however_slow_the_answer(browser: Browser, tmp_path: Path, first: str) -> None:
    """改一次欄位、卡也變一次，預覽慢到隔了好幾次更新才回來：只問一次，回來就採用、按得下去。上一次預覽好好的、服務一時故障、
    欄位填錯，各一次。填錯停著也不一直重問。"""
    data_dir, launcher, held = _direct_data(tmp_path), _Flaky(), list[Route]()
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(400,)) as tab:
        page = tab.page
        expect(page.locator(LINE)).to_have_text(BOTH)
        _pause(page)
        before = tab.asked.count(PLAN)
        launcher.broken = first == "service"
        with page.expect_response(_reply_from(PLAN)) as answered:
            _edit(page, "0" if first == "invalid" else "42")
        assert answered.value.ok is (first != "invalid")
        launcher.broken = False
        page.route(f"**{PLAN}", lambda route: held.append(route))
        page.clock.run_for(4400)
        page.locator("#max-steps").fill("43")
        launcher.active.add(ELSEWHERE)  # 卡 1 這時也被用了；更新比預覽先到，兩個變化併成同一問
        page.evaluate("() => poll()")  # 每 5 秒叫的就是這一支；直接叫，不靠時鐘剛好走到那一刻
        page.wait_for_function("() => !polling")
        _flush(page)
        page.clock.run_for(400)
        for _ in range(3):
            _polled(page)
        _until(page, lambda: held)
        assert len(held) == 1
        for route in held:
            route.continue_()
        page.unroute(f"**{PLAN}")
        expect(page.locator(GO)).to_be_enabled()
        expect(page.locator(LINE)).to_contain_text("只開一份：卡 2 從")
        with page.expect_response(_reply_from(PLAN)):
            _edit(page, "0")
        for _ in range(3):
            _polled(page)
        expect(page.locator(GO)).to_be_disabled()
        assert tab.asked.count(PLAN) == before + 3  # 第一次、改好一次、又填錯一次


def test_switching_the_card_sends_only_what_is_shown(browser: Browser, tmp_path: Path) -> None:
    """換卡之後新的預覽還沒回來：按不了、送不出去；回來了才按得了，開的是畫面上那張卡。"""
    data_dir, launcher, held = _direct_data(tmp_path), FakeLauncher(), list[Route]()
    with _direct_visit(browser, data_dir, launcher, cards=2) as tab:
        page = tab.page
        expect(page.locator(LINE)).to_have_text(BOTH)
        _pause(page)
        page.route(f"**{PLAN}", lambda route: held.append(route))
        for card, said in (("1", "只開一份：卡 2 從 48K 玻璃棉 開始"), ("", BOTH), ("1", "只開一份：卡 2 從 48K 玻璃棉 開始")):
            page.locator("#card").select_option(card)
            expect(page.locator(GO)).to_be_disabled()
            page.evaluate("() => { start(); }")  # 就算鈕被別的路叫到也不送
            page.clock.run_for(400)
            _until(page, lambda: held)
            expect(page.locator(GO)).to_be_disabled()
            _release(page, held)
            held.clear()
            expect(page.locator(LINE)).to_have_text(said)
            expect(page.locator(GO)).to_be_enabled()
        assert tab.sent("start") == [] and launcher.launched == []
        page.locator(GO).click()
        expect(page.locator("#zone-page")).to_contain_text("檢查中")
        assert _cards(launcher) == [1] and len(tab.sent("start")) == 1


# ---- 沒開起來、還沒送出的那一份，與鍵盤焦點 ----

def _reason_open(page: Page, shown: bool) -> None:
    """焦點還在「原因」上：按 Enter 開合的是它，不是別份的按鈕。"""
    expect(page.locator(".pair-card.missing summary")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator(".pair-card.missing pre")).to_be_visible(visible=shown)


def test_one_that_did_not_open_is_explained_and_can_be_added(browser: Browser, tmp_path: Path) -> None:
    """一份開不起來：講是哪一份、原因點得開，更新時不收起來、焦點不跑掉；另開一次只補那一份，還是同一次。
    之後焦點停在第二份的停止上：更新後還在，按 Enter 停的是它；那顆鈕不見了就落在同一張卡上，人移到別處就不搶回來。"""
    data_dir, launcher = _direct_data(tmp_path), DirectRaces(gpu1="refused")
    jobs = _direct_jobs(data_dir, launcher, 2)
    with _direct_visit(browser, data_dir, launcher, cards=2) as tab:
        page, missing, cards = tab.page, tab.page.locator(".pair-card.missing"), tab.page.locator("#pair-cards .pair-card")
        page.locator(GO).click()
        expect(missing).to_contain_text("沒開起來，另一份照跑")
        _tab_to(page, ".pair-card.missing summary")
        _reason_open(page, True)
        expect(missing.locator("pre")).to_contain_text(launcher.why)
        _polled(page)
        expect(missing.locator("pre")).to_be_visible()
        expect(missing.locator("summary")).to_be_focused()
        launcher.settle()
        open_another(page)
        expect(page.locator(LINE)).to_have_text("只開一份：卡 2 從 24K 玻璃棉 開始（卡 1 正在跑另一個起點）")
        page.locator(GO).click()
        expect(missing).to_have_count(0)
        expect(cards).to_have_count(2)
        first, second = (str(card.get_attribute("data-job")) for card in cards.all())
        folders = [_direct_folder(data_dir, job, STATUS) for job in (first, second)]
        _polled(page)
        _tab_to(page, f".pair-card[data-job='{second}'] [data-action=stop]")
        _polled(page)
        expect(_card(page, second, "stop")).to_be_focused()
        page.keyboard.press("Enter")
        expect(page.locator("#pair-message")).to_contain_text("已送出停止")
        assert [(folder / folder_files.STOP_FILE).is_file() for folder in folders] == [False, True]
        _direct_ended(jobs, launcher, second, 1, error="考卷：停不下來就壞了")
        _polled(page)
        expect(_card(page, second, "stop")).to_have_count(0)
        expect(_card(page, second, "open")).to_be_focused()
        page.locator("#run-options > summary").focus()
        _polled(page)
        expect(page.locator("#run-options > summary")).to_be_focused()


@pytest.mark.parametrize("chosen", [0, 1])
def test_the_keyboard_follows_a_run_that_turns_out_not_started(browser: Browser, tmp_path: Path, chosen: int) -> None:
    """焦點在「一時查不到」的那一份上，查明是沒開起來：並排還在，焦點落在它的「原因」，不掉回頁首；看著哪一份的細節都一樣。"""
    data_dir, launcher = _direct_data(tmp_path), DirectRaces(gpu1="unreachable")
    runs = _direct_open(_direct_jobs(data_dir, launcher, 2))
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={runs[chosen]}", cards=2) as tab:
        page = tab.page
        expect(_card(page, runs[1])).to_contain_text("一時查不到")
        _tab_to(page, f".pair-card[data-job='{runs[1]}'] [data-action=open]")
        launcher.settle()
        _polled(page)
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        _reason_open(page, True)
        tab.missed[:] = [(status, path) for status, path in tab.missed if status != 503]  # 查不到的那段時間


def test_the_keyboard_stays_when_both_were_on_the_same_card(browser: Browser, tmp_path: Path) -> None:
    """兩份先後都在卡 1、第二份沒開起來：更新後焦點不照卡號找、不跳到第一份；別的分頁補開成了，就落在補開的那一份。"""
    data_dir, launcher = _direct_data(tmp_path), DirectRaces()
    jobs = _direct_jobs(data_dir, launcher, 2)
    first = _direct_press(jobs, card=0)
    _direct_searched(jobs, launcher, first)
    launcher.endings["-gpu0"] = "refused"
    with pytest.raises(LaunchFailed):
        _direct_press(jobs, pick="fresh")
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={first}", cards=2) as tab:
        page = tab.page
        expect(page.locator("#pair-cards h3")).to_have_text(["第 1 份", "第 2 份"])
        _tab_to(page, ".pair-card.missing summary")
        page.keyboard.press("Enter")
        _polled(page)
        _reason_open(page, False)
        launcher.settle()
        added = _direct_press(jobs, pick="fresh")
        _polled(page)
        expect(page.locator(".pair-card.missing")).to_have_count(0)
        expect(_card(page, added, "open")).to_be_focused()


def test_the_list_shows_what_was_never_sent_and_what_cannot_be_checked(browser: Browser, tmp_path: Path) -> None:
    """一份查不到：清單照列、只有它寫查不到，不讓人再開。準備好第二份、還沒送出網頁就中斷：看得出哪一份還沒送出，補開還是同一次。"""
    data_dir, launcher = _direct_data(tmp_path), DirectRaces()
    first, second = _direct_open(_direct_jobs(data_dir, launcher, 2))
    second_unit = launcher.launched[1][0]
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={first}", cards=2) as tab:
        page, rows = tab.page, tab.page.locator("#job-list tr")
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        launcher.dark.add(second_unit)
        page.locator("#plan-runs").click()
        _polled(page)
        expect(rows).to_have_count(1)
        expect(rows).to_contain_text("卡 1：正在最佳化材料")
        expect(rows).to_contain_text("卡 2：還沒取得進度")
        open_another(page)
        expect(page.locator(GO)).to_be_disabled()
        _pause(page)  # 改檔時頁面停住，不跟它搶
        launcher.settle()
        launcher.active.discard(second_unit)
        record = data_dir / "gradient" / first / "job.json"
        gone = json.loads((data_dir / "gradient" / second / "job.json").read_bytes())
        record.write_text(json.dumps(json.loads(record.read_bytes()) | {"not_opened": {
            "card": 1, "start_from": gone["start_from"], "detail": "網頁中斷了，這一份還沒送出。", "job_id": second}}), encoding="utf-8")
        (data_dir / "gradient" / second / "job.json").unlink()
        page.goto(f"{tab.base}/gradient?scheme={NAME}&job={first}")
        expect(page.locator(".pair-card.missing")).to_contain_text("還沒送出，另一份照跑")
        page.locator("#plan-runs").click()
        expect(rows).to_contain_text("卡 2：還沒送出")
        open_another(page)
        expect(page.locator(LINE)).to_have_text("只開一份：卡 2 從 24K 玻璃棉 開始（卡 1 正在跑另一個起點）")
        page.locator(GO).click()
        expect(page.locator(".pair-card.missing")).to_have_count(0)
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        assert _cards(launcher) == [0, 1, 1] and len(list((data_dir / "gradient").rglob("job.json"))) == 2
        tab.missed[:] = [(status, path) for status, path in tab.missed if status != 503]  # 查不到的那段時間


# ---- 03 與最佳化材料頁講的是同一批區 ----
# 03 每一區：「牆/區代號」→［號碼, 分類］（這一頁內部叫 still 的就是初始材質 keep）；右欄「照牆面」一列一區；切區圖上的號碼牌。
_PAGE_ZONES = """() => Object.fromEntries(zoneFaceKeys().flatMap(wall => zoneFaceZones(wall)).map(item =>
    [item.id, [item.label.name.split('（')[0], item.shown === 'still' ? 'keep' : item.shown]]))"""
_ROWS = """() => Object.fromEntries([...document.querySelectorAll('#zone-slot .zv-zone-row')].map(row =>
    [row.dataset.zones, [row.querySelector('b').textContent, row.querySelector('.zv-how').textContent.split('：')[0]]]))"""
_BADGES = """() => Object.fromEntries([...document.querySelectorAll('#elevation-svg .zone-number')].map(badge =>
    [badge.dataset.zoneKey, Number(badge.dataset.number)]))"""
_DRAWN = """() => Object.fromEntries([...document.querySelectorAll('#zone-map [data-zone]')].map(zone =>
    [`${zone.dataset.wall}/${zone.dataset.zone}`, [zone.dataset.shown, zone.querySelector('title').textContent]]))"""
# 最佳化材料頁的圖：「牆/區代號」→［號碼, 分類］。
_MAP_ZONES = """() => Object.fromEntries([...document.querySelectorAll('.zm-map .zm-zone')].map(zone =>
    [zone.dataset.zone, [zone.querySelector('.zm-num').textContent, zone.classList[1]]]))"""
_ANSWERED = "() => zoneLimitsFresh() && zoneLimitsShown === zoneLimitsGeneration"
_CLASSES = {"search": "最佳化材料", "fixed": "指定", "keep": "初始材質", "opening": "門窗", "unknown": "待確認"}
_COUNTS = (("search", "search"), ("fixed", "fixed"), ("keep", "still"), ("opening", "opening"))  # 分類、頁底那一格
LIMITS = "/api/zone-limits"
Zones = dict[str, list[str]]


def _answer(case: Case) -> Zones:
    return {f"{wall}/{key}": [item["label"], item["kind"]] for wall, zones in case.tally.items() for key, item in zones.items()}


def _open_03(page: Page, base: str, name: str) -> None:
    """用網址直接開那一份（已經在這一頁就在頁上換過去，走的是同一支）、進 03 的圖；每一區的判決可以還沒回來。"""
    if page.evaluate("() => document.body.dataset.inputReady === 'true'"):
        page.wait_for_function("() => !inputBusy && !autosaving")
        asked = page.evaluate("() => zoneLimitsGeneration")
        assert page.evaluate("name => openScheme(name)", name) is True
        assert page.evaluate("() => Math.min(zoneLimitsGeneration, zoneLimitsFloor)") > asked  # 重問過了，上一間的判決不算數
    else:
        page.goto(f"{base}/?scheme={name}", wait_until="domcontentloaded")
    page.wait_for_function("name => document.body.dataset.inputReady === 'true' && openedId === name", arg=name)
    show_step(page, "03", zones=True)
    expect(page.locator("#zone-map")).to_be_visible()


def _listed_on_03(page: Page) -> Zones:
    """右欄「照牆面」每一列：號碼、分類的字；門、窗兩個字都算門窗。"""
    page.locator("#zone-list-by-wall").click()
    rows = cast(Zones, page.evaluate(_ROWS))
    return {name: [label, "門窗" if word in ("門", "窗") else word] for name, (label, word) in rows.items()}


def _check_03(page: Page, case: Case) -> None:
    """圖、右欄、頁底各幾區，都跟手寫的答案一樣。"""
    answer, kinds = _answer(case), [kind for _, kind in _answer(case).values()]
    assert page.evaluate(_PAGE_ZONES) == answer, case.name
    assert _listed_on_03(page) == {name: [label, _CLASSES[kind]] for name, (label, kind) in answer.items()}, case.name
    for kind, cell in _COUNTS:
        if kinds.count(kind):
            expect(page.locator(f"#zone-result-{cell}")).to_have_text(re.compile(rf"^{_CLASSES[kind]}(?:材料)? {kinds.count(kind)} 區"))


def _check_material_page(page: Page, base: str, case: Case) -> None:
    page.goto(f"{base}/gradient?scheme={case.name}", wait_until="domcontentloaded")
    expect(page.locator(".zm-map")).to_be_visible()
    assert page.evaluate(_MAP_ZONES) == _answer(case), f"{case.name}：最佳化材料頁"


def _check_unconfirmed(page: Page, case: Case, word: str) -> None:
    """判決不在手上：交給程式的照寫，其餘圖上、右欄都寫 ``word``，沒有一區寫成初始材質，頁底不報幾區。"""
    searched = {name for name, (_, kind) in _answer(case).items() if kind == "search"}
    rows = {name: said for name, (_, said) in _listed_on_03(page).items()}
    assert rows and rows == {name: "最佳化材料" if name in searched else word for name in rows}
    drawn = cast(Zones, page.evaluate(_DRAWN))
    assert drawn and all(shown != "still" and (name in searched or title.endswith(f"：{word}")) for name, (shown, title) in drawn.items()), drawn
    expect(page.locator("#zone-map .zv-still-word")).to_have_count(0)
    expect(page.locator("#zone-result")).to_contain_text({"檢查中": "還在檢查每一區"}.get(word, word))
    expect(page.locator("#zone-result")).not_to_contain_text(re.compile(r"\d+ 區|初始材質"))


def _refuse(route: Route) -> None:
    route.fulfill(status=503, json={"error": "考卷讓它失敗"})


@pytest.mark.parametrize("room", ["eight-faces", "unknown-original", "folded"])
def test_no_total_is_reported_until_the_server_has_answered(browser: Browser, tmp_path: Path, room: str) -> None:
    """開 03 時第一次限制檢查還在路上、接著回 503：寫檢查中／無法確認，不報全房幾區、不寫成初始材質，照樣選得到區；重問成功，
    03 與最佳化材料頁每一區的號碼、分類都跟手寫的答案一樣（34 區的切角房、看不出原牆的房、折成六個數字的舊方案）。"""
    case = folded_numbers(chamfered=True) if room == "folded" else CASES[room]()
    case.write(tmp_path)
    with _direct_site(tmp_path, FakeLauncher()) as base, _direct_tab(browser, base, "/gradient", missed=(503,)) as tab:
        page = tab.page
        held = _hold(page, LIMITS)
        _open_03(page, base, case.name)
        assert not page.evaluate(_ANSWERED)
        _check_unconfirmed(page, case, "檢查中")
        page.route(_same_path(LIMITS), _refuse)  # 後掛的先接：扣著的放掉時才送出的那一次也照樣失敗
        for route in held:
            _refuse(route)
        page.wait_for_function("() => zoneLimitsShown === zoneLimitsGeneration && zoneLimits.status === 'error'")
        _check_unconfirmed(page, case, "無法確認")
        page.locator("#zone-map [data-wall=ceiling]").first.click()
        expect(page.locator("#zone-panel")).to_be_visible()
        page.locator("#zone-panel-cancel").click()
        page.route(_same_path(LIMITS), lambda route: route.continue_())
        page.evaluate("() => { refreshZoneLimits(); }")
        wait_settled(page)
        _check_03(page, case)
        if room == "unknown-original":
            _check_symmetry_waits(page, case)
        _check_material_page(page, base, case)


def _check_symmetry_waits(page: Page, case: Case) -> None:
    """只按左右對稱、新的判決還沒回來：看不出原牆的那兩面不准變成初始材質；回來就跟原來一樣。"""
    unknown = {name for name, (_, kind) in _answer(case).items() if kind == "unknown"}
    assert set(str(page.locator("#zone-result-unknown").get_attribute("data-zones")).split()) == unknown
    held = _hold(page, LIMITS)
    with page.expect_request(f"**{LIMITS}"):
        page.locator("#zone-symmetry-on").click()
    _check_unconfirmed(page, case, "檢查中")
    page.route(_same_path(LIMITS), lambda route: route.continue_())
    for route in held:
        route.continue_()
    wait_settled(page)
    assert page.evaluate(_PAGE_ZONES) == _answer(case)
    assert all("看不出" in cast(Zones, page.evaluate(_DRAWN))[name][1] for name in unknown)


def test_both_pages_follow_the_servers_class_and_label(browser: Browser, tmp_path: Path) -> None:
    """會走到不同規則的三間房，兩頁每一區都跟手寫的答案一樣；03 照伺服器那一份寫（把它改掉一區，號碼與分類一起改）。
    換過料的門窗照開口的身分叫，實際用什麼料寫在卡片上。斜牆讀不出來的草稿講無法確認與原因，改好就回來。"""
    cases = {name: CASES[name]().named(f"tally-{name}") for name in ("four-corners", "swapped-openings", "known-original")}
    for case in cases.values():
        case.write(tmp_path)
    with _direct_site(tmp_path, FakeLauncher()) as base, _direct_tab(browser, base, "/gradient") as tab:
        page = tab.page
        for name, case in cases.items():
            _open_03(page, base, case.name)
            wait_settled(page)
            _check_03(page, case)
            if name == "four-corners":
                page.evaluate("""() => { const plan = scheme.scene.plan;
                    plan.corner_materials.front_right = {material: plan.corner_zones.front_right[0].material}; refreshZoneLimits(); }""")
                wait_settled(page)
                _check_unconfirmed(page, case, "無法確認")
                expect(page.locator("#zone-result-search")).to_contain_text("斜牆的切角或分區讀不出來")
                page.evaluate("() => { delete scheme.scene.plan.corner_materials.front_right; refreshZoneLimits(); }")
                wait_settled(page)
                _check_03(page, case)
            page.evaluate("() => { zoneLimits.zone_tally.floor = {whole_wall: {label: 'Z-9', kind: 'fixed'}}; renderZoneOverview(); }")
            assert cast(Zones, page.evaluate(_PAGE_ZONES))["floor/whole_wall"] == ["Z-9", "fixed"], name
        for name, case in cases.items():
            _check_material_page(page, base, case)
            if name != "swapped-openings":
                continue
            for zone, place, word, material in (("yL/window", "右牆 B-1", "窗", "門"), ("xL/door", "後牆 C-1", "門", "窗簾")):
                shape = page.locator(f".zm-zone[data-zone='{zone}']")
                expect(shape).to_have_attribute("aria-label", f"{place} {word}，指定")
                assert shape.locator("title").text_content() == f"{place} {word}"
                shape.click()
                expect(page.locator("#zone-card-title")).to_have_text(place)
                expect(page.locator("#zone-card > .hint")).to_have_text(word)
                expect(page.locator("#zone-card dl")).to_contain_text(material)


def test_nearly_level_ceiling_zones_keep_one_label_on_both_pages(browser: Browser, tmp_path: Path) -> None:
    """天花左右兩塊的邊差 0 或 1 微米算同一條邊（左邊先編號），差 2 微米右邊先：03 右欄、切區那張圖、最佳化材料頁叫同一個號碼、同一類。"""
    level = {"ceiling/L0": ["F-1", "keep"], "ceiling/R0": ["F-2", "keep"], "ceiling/L1": ["F-3", "search"], "ceiling/R1": ["F-4", "keep"]}
    cases = list[tuple[Case, Zones]]()
    for index, (split, answer) in enumerate(((1.0, level), (1.000001, level),
                                             (1.000002, level | {"ceiling/R1": ["F-3", "keep"], "ceiling/L1": ["F-4", "search"]}))):
        document = CASES["whole-walls"]().document
        walls = cast(dict[str, list[Record]], cast(Record, document["scene"])["surface_zones_by_wall"])
        walls["ceiling"] = [{"area": "rectangle", "id": f"{side}{row}", "material": walls["ceiling"][0]["material"], "u_m": u, "v_m": v}
                            for side, u, cut in (("L", [0.0, 2.8], split), ("R", [2.8, 5.6], 1.0))
                            for row, v in enumerate(([0.0, cut], [cut, 4.0]))]
        cases.append((Case(document, {"ceiling": {"L1": {"mode": "search"}}}, "").named(f"ceiling-{index}"), answer))
        cases[-1][0].write(tmp_path)
    with _direct_site(tmp_path, FakeLauncher()) as base, _direct_tab(browser, base, "/gradient") as tab:
        page = tab.page
        for case, answer in cases:
            _open_03(page, base, case.name)
            wait_settled(page)
            rows = {name: said for name, said in _listed_on_03(page).items() if name.startswith("ceiling/")}
            assert rows == {name: [label, _CLASSES[kind]] for name, (label, kind) in answer.items()}, case.name
            assert list(rows) == sorted(answer, key=lambda name: answer[name][0])
            in_step(page, "#elevation-wall-ceiling").click()
            assert page.evaluate(_BADGES) == {name.split("/")[1]: int(label[2:]) for name, (label, _) in answer.items()}, case.name
        for case, answer in cases:
            page.goto(f"{base}/gradient?scheme={case.name}", wait_until="domcontentloaded")
            expect(page.locator(".zm-map")).to_be_visible()
            assert {name: zone for name, zone in cast(Zones, page.evaluate(_MAP_ZONES)).items() if name.startswith("ceiling/")} == answer


def test_a_reselected_material_is_held_to_the_cap_of_the_same_zone(browser: Browser, tmp_path: Path) -> None:
    """挑過的那一筆材料已經刪掉、看不出多厚：開不了跑，叫人重選；在 03 重選一筆太厚的，還是照同一區的 5 公分擋；換成放得進的才開得了，上限沒被改掉。"""
    name, data_dir, launcher = "reed", tmp_path / "data", FakeLauncher()
    document = zone_document() | {"scheme_id": name}
    cast(Record, document["scene"]).update(room_m={"Lx": 6.1, "Ly": 4.4, "Lz": 2.9}, low_frequency_axis=LowFrequencyAxis.SEARCH.value)
    cast(dict[str, list[Record]], cast(Record, document["scene"])[NEW])["x0"][0]["material"] = {
        "kind": "constant_impedance", "impedance_pa_s_m": 1847.0}
    _direct_room(data_dir, Scheme.model_validate(document))
    write_design(data_dir, DesignSettings.model_validate({"scheme_id": name, "left_right_symmetry": "off", "zones": {
        "x0": {"whole_wall": {"mode": "fixed", "picked_entry": "reed_gone", "max_depth_m": 0.05}}, "xL": {"whole_wall": {"mode": "search"}}}}), Scheme.model_validate(document))
    (data_dir / "materials.json").write_text(dump_user_library(tuple(TypeAdapter[LibraryEntry](LibraryEntry).validate_python(
        construction("rigid", id=f"reed_{size}", label=f"蘆葦試片{size}", layers=[{"kind": "air", "thickness_m": depth}]))
        for size, depth in (("deep", 0.081), ("slim", 0.034)))), encoding="utf-8")
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={name}", missed=(400,)) as tab:
        page, said, start = tab.page, tab.page.locator("#scheme-message"), tab.page.locator("#start-block")
        expect(said).to_contain_text("重選一筆材料")
        expect(start).to_be_hidden()
        for size in ("deep", "slim"):
            _open_03(page, tab.base, name)
            wait_settled(page)
            page.locator("#zone-map [data-wall='x0'][data-zone='whole_wall'] .zv-fill").click()
            pick_fixed_row(page, f"reed_{size}")
            page.locator("#zone-panel-apply").click()
            wait_settled(page)
            expect(page.locator("#zone-panel")).to_have_count(0)
            page.locator("#zone-page-close").click()
            with page.expect_response(lambda reply: reply.request.method == "PUT" and reply.url.endswith(f"/api/schemes/{name}")) as saved:
                press_save(page)
            assert saved.value.ok
            page.wait_for_function("() => !inputBusy && !autosaving")
            page.goto(f"{tab.base}/gradient?scheme={name}")
            if size == "deep":
                expect(said).to_contain_text("總深 0.081 公尺超過深度上限 0.05 公尺")
                expect(start).to_be_hidden()
        expect(start).to_be_visible()
        design = json.loads((data_dir / "designs" / f"{name}.json").read_bytes())
        assert design["zones"]["x0"]["whole_wall"] == {"mode": "fixed", "picked_entry": "reed_slim", "max_depth_m": 0.05}
        depth = page.request.post(f"{tab.base}/api/gradient/schemes/{name}/plan", data={}).json()["fixed_depths"]["x0"]
        assert depth["cap"]["value_m"] == 0.05 and "總深 0.034 公尺，放得進" in depth["lines"][0]["text"]
        page.locator(GO).click()
        expect(page.locator(GO)).not_to_have_text("開始最佳化")
        assert len(launcher.launched) == 1
