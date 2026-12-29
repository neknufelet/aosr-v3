"""#2216：停止、接著跑送出去以後，回覆慢、畫面已經換到別的一份：回覆屬於誰、那句話就只准寫在誰那裡，也不准停錯、開錯。

後端是真的，只有「開服務」那一層是假的。扣住的回覆由考卷決定什麼時候放回來；時鐘停著時更新由考卷推，順序每次都一樣。
頁面記住每一份送出過第幾個動作：後送的一到，先送的那一個就作廢。這裡每一題都在守那條規則的一個角落。
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Locator, Page, Route, expect

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_jobs import GradientJobs
from tests.engine._direct_gui_cases import (
    JOBS, RUNS, _direct_computing, _direct_data, _direct_ended, _direct_folder, _direct_jobs, _direct_open, _direct_press,
    _direct_searched, _direct_stopped, _direct_visit, _flush, _hold, _pause, _polled, _reply_from, _same_path, _tab_to, _until,
    browser as browser,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, STATUS, Record
from tests.engine._gradient_page_steps import back_to_map, pick_record

GO, SMALL = "#plan-foot .finish-go", "#plan-foot small"
ACTIONS = "button:is([data-action=stop], [data-action=resume], [data-action=endpoint])"
ENDED = "這一步已算完，沒有停"  # 問的那一步剛好算完：伺服器不停，回這一句
BUSY = "整台機器同時只跑一跑，等它做完或先停掉"
ASKS = "第一段已經算了 1 小時 12 分"  # 會丟掉算到一半的那一段：停之前先問


# ---- 場面 ----

def _place(tmp_path: Path) -> tuple[Path, FakeLauncher, GradientJobs]:
    data_dir, launcher = _direct_data(tmp_path), FakeLauncher()
    return data_dir, launcher, _direct_jobs(data_dir, launcher, 2)


def _alone(jobs: GradientJobs, launcher: FakeLauncher) -> str:
    """別的一次：只開了一份、停在半路，接得起來。"""
    job = _direct_press(jobs, card=0)
    _direct_stopped(jobs, launcher, job)
    return job


def _other(jobs: GradientJobs, job: str) -> str:
    """同一次開的另一份。"""
    group = jobs._job(job).group
    return next(one.job_id for one in jobs._jobs() if one.group == group and one.job_id != job)


def _computing(jobs: GradientJobs, runs: list[str]) -> list[str]:
    """每一份都算到一半：按停止會先問。"""
    for job in runs:
        _direct_computing(_direct_folder(jobs.data_dir, job, STATUS))
    return runs


def _full_data(jobs: GradientJobs, launcher: FakeLauncher, job: str, other: str | None = None) -> None:
    """搜尋剛好算完、已經在計算完整數據：再停剛才問的那一步，就會被回「這一步已算完，沒有停」。另一份先停在半路。"""
    if other is not None:
        _direct_ended(jobs, launcher, other, EXIT_STOPPED)
    _direct_searched(jobs, launcher, job)
    jobs.endpoint(job)


# ---- 畫面 ----

def _card(page: Page, job: str, action: str = "") -> Locator:
    return page.locator(f"#pair-cards [data-job='{job}']{f' [data-action={action}]' if action else ''}")


def _shows(page: Page, job: str) -> None:
    """右欄換好了，是這一份。"""
    expect(page.locator("#job-block")).to_have_attribute("data-shown", job)


def _asked(page: Page, job: str, button: Locator) -> None:
    """按停止，伺服器先不停、回要問的那一句，視窗上寫的就是它。"""
    with page.expect_response(_reply_from(f"{JOBS}/{job}/stop")) as got:
        button.click()
    assert got.value.status == 409 and ASKS in got.value.json()["stop_asks"]
    expect(page.locator("#stop-ask")).to_contain_text(ASKS)


def _hold_next(page: Page, path: str) -> list[Route]:
    """只扣住下一個，之後的照走。"""
    held: list[Route] = []
    page.route(_same_path(path), lambda route: held.append(route), times=1)
    return held


def _caught(page: Page, held: list[Route]) -> None:
    _until(page, lambda: held)


def _answered(page: Page, route: Route, status: int | None = None, **body: object) -> None:
    """扣住的那一個現在才回：沒給狀態碼就讓伺服器真的做，給了就照考卷寫的回。等頁面把它處理完。"""
    with page.expect_response(lambda reply: reply.request == route.request):
        if status is None:
            route.continue_()
        else:
            route.fulfill(status=status, json=body)
    page.wait_for_function("() => sendingJob === null")
    _flush(page)


def _refused_and_held(page: Page, job: str, act: Callable[[], None]) -> None:
    """按「停止」被回「沒有停」，頁面要重讀一次才寫那一句；那一趟被比較晚的一趟搶先、又追加一趟：扣住追加的，做 ``act`` 才放回來。
    頁面的時鐘停著，扣到的每一趟是誰送的都數得出來。"""
    held: list[Route] = []

    def hold(route: Route) -> None:
        if len(held) < 3:
            held.append(route)
        else:
            route.continue_()

    _pause(page)
    page.route(_same_path(f"{RUNS}/{job}/detail"), hold)
    with page.expect_response(_reply_from(f"{JOBS}/{job}/stop")) as got:
        page.locator("#stop-yes").click()
    assert got.value.status == 409 and got.value.json()["error"]["message"] == ENDED
    _until(page, lambda: len(held) == 1)
    page.wait_for_function("id => lastReads.get(id)?.at === readSeq", arg=job)  # 這一趟的狀態記下了，才送下一趟
    page.evaluate("() => { refreshJob(); }")
    _until(page, lambda: len(held) == 2)
    held[1].continue_()
    expect(page.locator("#job-state")).to_contain_text("計算完整數據中")
    held[0].continue_()
    _until(page, lambda: len(held) == 3)
    act()
    with page.expect_response(lambda reply: reply.request == held[2].request):
        held[2].continue_()
    _flush(page)


def _stays(page: Page, message: str, text: str = "") -> None:
    """那一行從現在起一直是 ``text``：晚到的話可能隔幾趟重讀才寫，看一小段時間，再過一輪更新。每一次都只看當下，不等它變好。"""
    expect(page.locator(message)).to_have_text(text)
    for _ in range(6):
        assert page.locator(message).text_content() == text
        page.wait_for_timeout(40)
    _polled(page)
    assert page.locator(message).text_content() == text


class _Reads:
    """某一條讀取的路：照常、讀不到（503）、或扣住不回。"""

    def __init__(self, page: Page, path: str) -> None:
        self.mode, self.path = "ok", path
        self.held: list[Route] = []
        page.route(_same_path(path), self._answer)

    def _answer(self, route: Route) -> None:
        if self.mode == "ok":
            route.continue_()
        elif self.mode == "hold":
            self.held.append(route)
        else:
            route.fulfill(status=503, json={"error": "壞掉了"})


def _shut(page: Page, *lost: str) -> None:
    """讀不到的每一份：卡片沒有鈕、頁底只能重新讀取；鈕被別的路叫到（鍵盤、舊畫面）也講還沒讀到。"""
    for job in lost:
        expect(_card(page, job)).to_contain_text("這一刻讀不到")
        expect(_card(page, job).locator(ACTIONS)).to_have_count(0)
        page.evaluate("id => pairAction(id, 'resume')", job)
        expect(page.locator("#pair-message")).to_contain_text("還沒讀到")
        page.evaluate("id => jobAction('resume', id)", job)
    expect(page.locator(GO)).to_have_text("重新讀取")


# ---- 停止的回覆屬於誰 ----

@pytest.mark.parametrize("place", ["foot", "card"])
def test_a_confirmed_stop_never_speaks_on_another_run(browser: Browser, tmp_path: Path, place: str) -> None:
    """甲的確認視窗還開著、或剛按了停止，畫面換到乙：停的還是甲；等太久、停了、沒有停都不准寫在乙的右欄。從頁底按、從並排卡片按都一樣；
    從頁底按的沒停成，原因回到甲看得到。"""
    data_dir, launcher, jobs = _place(tmp_path)
    other = _alone(jobs, launcher)
    job = _computing(jobs, _direct_open(jobs) if place == "card" else [_direct_press(jobs, card=1)])[0]
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={job}", cards=2, missed=(409,)) as tab:
        page = tab.page
        button = _card(page, job, "stop") if place == "card" else page.locator("#job-stop")
        for when, answer in (("asking", "stopped"), ("sent", "ended")):
            _asked(page, job, button)
            if answer == "ended":
                _direct_searched(jobs, launcher, job)
                jobs.endpoint(job)
            held = _hold_next(page, f"{JOBS}/{job}/stop")
            if when == "asking":
                page.evaluate("id => selectJob(id)", other)  # 視窗擋著點不到別的：走頁面自己換的那條路
            page.locator("#stop-yes").click()
            _caught(page, held)
            if when == "sent":
                pick_record(page, other)
            _shows(page, other)
            page.clock.run_for(16_000)
            assert "confirmed=" in held[0].request.url
            _answered(page, held[0])
            for message in ("#job-message", "#pair-message"):
                _stays(page, message)
            assert page.evaluate("selectedJob") == other and launcher.stopped == []
            assert jobs.get(job)["state"] == ("stopping" if answer == "stopped" else "endpoint_running")
            pick_record(page, job)
            _shows(page, job)
            expect(page.locator("#job-state")).to_contain_text("停止中" if answer == "stopped" else "計算完整數據中")
            if answer == "ended":
                if place == "foot":
                    expect(page.locator(SMALL)).to_contain_text(ENDED)
                continue
            _direct_ended(jobs, launcher, job, EXIT_STOPPED)  # 停好了、又接著算到一半：再考下一種
            if place == "card":
                _direct_ended(jobs, launcher, _other(jobs, job), EXIT_STOPPED)
            jobs.resume(job)
            _direct_computing(_direct_folder(data_dir, job, STATUS))
            _polled(page)


def test_a_stop_question_that_comes_late_is_not_asked_over_another_run(browser: Browser, tmp_path: Path) -> None:
    """要先問的那個回覆還沒到就換看乙：不准在乙跳出甲的確認、乙的右欄也不寫東西；甲沒有停，回去照樣問得到、停得了。
    從頁底按、從並排卡片按都一樣。"""
    data_dir, launcher, jobs = _place(tmp_path)
    other = _alone(jobs, launcher)
    job = _computing(jobs, _direct_open(jobs))[0]
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={job}", cards=2, missed=(409,)) as tab:
        page = tab.page
        for button, answer in ((page.locator("#foot-stop"), "#stop-no"), (_card(page, job, "stop"), "#stop-yes")):
            before, held = len(tab.sent("stop")), _hold_next(page, f"{JOBS}/{job}/stop")
            button.click()
            _caught(page, held)
            pick_record(page, other)
            _shows(page, other)
            _answered(page, held[0])
            for message in ("#job-message", "#pair-message"):
                _stays(page, message)
            expect(page.locator("#stop-ask")).to_have_count(0)
            assert len(tab.sent("stop")) == before + 1 and page.evaluate("selectedJob") == other
            pick_record(page, job)
            _shows(page, job)
            expect(page.locator(SMALL)).not_to_contain_text("送出中")
            _asked(page, job, button)
            page.locator(answer).click()
        expect(page.locator("#job-state")).to_contain_text("停止中")


def test_only_the_latest_stop_of_a_run_may_speak(browser: Browser, tmp_path: Path) -> None:
    """同一份先後按兩次停止，後按的先停成了：先按的才回「沒有停」或要先問，不准寫上來、不准再問、不留「送出中…」，
    後按的那一句還在就不准被清掉。守的是頁面記住「這一份送到第幾個動作」那一條；頁底、並排卡片兩邊輪著按。"""
    data_dir, launcher, jobs = _place(tmp_path)
    job, other = _computing(jobs, _direct_open(jobs))
    _full_data(jobs, launcher, job, other)
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={job}", cards=2, missed=(409,)) as tab:
        page = tab.page
        expect(page.locator("#foot-stop")).to_have_text("停止卡 1")
        places = {"foot": (page.locator("#foot-stop"), "#job-message"), "card": (_card(page, job, "stop"), "#pair-message")}
        asks: Record = {"stop_asks": ASKS, "stop_for": "0"}
        for first, then, late in (("foot", "card", {}), ("card", "foot", asks), ("foot", "card", asks), ("card", "foot", {}), ("card", "card", asks)):
            what, before, (button, message) = f"{first}→{then}，{'要先問' if late else '沒有停'}", len(tab.sent("stop")), places[first]
            held = _hold_next(page, f"{JOBS}/{job}/stop")
            button.click()
            _caught(page, held)
            expect(page.locator(message)).to_have_text("送出中…")
            _polled(page)  # 更新一輪，鈕都放回來了
            places[then][0].click()
            expect(page.locator("#job-state")).to_contain_text("正在停止計算完整數據")
            _answered(page, held[0], 409, error=ENDED, **late)
            _stays(page, message, "已送出停止。" if first == then else "")
            expect(page.locator("#stop-ask"), what).to_have_count(0)
            assert not any(word in str(page.locator(SMALL).text_content()) for word in ("送出中", "沒有停")), what
            assert len(tab.sent("stop")) == before + 2, what
            _direct_ended(jobs, launcher, job, EXIT_STOPPED)  # 停好了，再算一次完整數據：考下一種
            jobs.endpoint(job)
            _polled(page)
            expect(page.locator("#job-state")).to_contain_text("計算完整數據中")


@pytest.mark.parametrize("then", ["same card", "other card", "looked away"])
def test_a_refused_stop_never_speaks_again_after_the_next_action(browser: Browser, tmp_path: Path, then: str) -> None:
    """頁底停卡 1 沒停成、還在重讀：同一份從卡片停成了、或換看別的紀錄，那一句「沒有停」晚到也不准寫回來；
    按的是另一份就不關卡 1 的事，為什麼沒停照樣要講。"""
    data_dir, launcher, jobs = _place(tmp_path)
    away = _alone(jobs, launcher)
    job, other = _computing(jobs, _direct_open(jobs))
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={job}", cards=2, missed=(409,)) as tab:
        page = tab.page
        _asked(page, job, page.locator("#foot-stop"))
        _full_data(jobs, launcher, job, other)

        def act() -> None:
            if then == "looked away":
                pick_record(page, away)
                _shows(page, away)
                return
            _polled(page)
            if then == "other card":
                _card(page, other, "resume").click()
                expect(page.locator("#pair-message")).to_contain_text(BUSY)  # 接不起來；這一句是卡 2 的
                return
            _card(page, job, "stop").click()
            expect(page.locator("#pair-message")).to_have_text("已送出停止。")
            _direct_ended(jobs, launcher, job, EXIT_STOPPED)
            _polled(page)
            expect(page.locator("#job-state")).to_have_text("完整數據算到一半停了，可以再算一次")

        _refused_and_held(page, job, act)
        if then == "other card":
            expect(page.locator("#job-message")).to_have_text(ENDED)
            return
        _stays(page, "#job-message")
        if then == "looked away":
            pick_record(page, job)
            _shows(page, job)
            _stays(page, "#job-message")
        expect(page.locator(SMALL)).not_to_contain_text("沒有停")
        assert bool(launcher.stopped) == (then == "same card")


def test_two_refused_stops_leave_only_the_later_reason(browser: Browser, tmp_path: Path) -> None:
    """頁底先按、卡片後按，兩次都沒停成、先按的最後才回：只留卡片那一行的原因，頁底與右欄都不留「送出中…」。之後改看卡 2 時頁底那一次
    又沒停成，原因記在卡 1 的頁底；從卡片停成了，頁底就不准還說沒有停。"""
    data_dir, launcher, jobs = _place(tmp_path)
    job, other = _computing(jobs, _direct_open(jobs))
    _full_data(jobs, launcher, job, other)
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={job}", cards=2, missed=(409,)) as tab:
        page, foot, path = tab.page, tab.page.locator(SMALL), f"{JOBS}/{job}/stop"
        early = _hold_next(page, path)
        page.locator("#foot-stop").click()
        _caught(page, early)
        later = _hold_next(page, path)
        _card(page, job, "stop").click()
        _caught(page, later)
        _pause(page)  # 不讓更新順手重畫
        with page.expect_response(_reply_from(f"{RUNS}/{job}/detail")):  # 後按的收尾時自己會重讀一次，讀完才放先按的
            later[0].fulfill(status=409, json={"error": "後按的原因"})
        _flush(page)
        expect(page.locator("#pair-message")).to_have_text("後按的原因")
        expect(page.locator("#job-message")).to_have_text("送出中…")
        _answered(page, early[0], 409, error="先按的原因")
        assert page.locator("#job-message").text_content() == "" and page.locator("#pair-message").text_content() == "後按的原因"
        assert not any(word in str(foot.text_content()) for word in ("送出中", "先按的原因"))
        away = _hold_next(page, path)
        page.locator("#foot-stop").click()
        _caught(page, away)
        _card(page, other, "open").click()
        _shows(page, other)
        _answered(page, away[0], 409, error=ENDED)
        _card(page, job, "open").click()
        expect(foot).to_contain_text(ENDED)
        _card(page, job, "stop").click()
        expect(page.locator("#pair-message")).to_have_text("已送出停止。")
        expect(page.locator("#job-state")).to_contain_text("正在停止計算完整數據")
        expect(foot).not_to_contain_text("沒有停")


def test_a_late_reply_never_moves_the_keyboard_to_another_pair(browser: Browser, tmp_path: Path) -> None:
    """停止還沒回就改看另一次：回覆到了焦點不准跳到那一次的「停止」（再按 Enter 就停錯），舊的那幾句也不寫到那一次。"""
    data_dir, launcher, jobs = _place(tmp_path)
    pairs = list[list[str]]()
    for steps in (40, 41):
        pairs.append(_direct_open(jobs, max_steps=steps))
        for job in pairs[-1]:
            _direct_stopped(jobs, launcher, job)
    other, mine = pairs[0][0], pairs[1][1]
    for job in (other, mine):
        jobs.resume(job)
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={mine}", cards=2) as tab:
        page, stop_other = tab.page, _card(tab.page, other, "stop")
        held = _hold(page, f"{JOBS}/{mine}/stop")
        expect(_card(page, mine, "stop")).to_be_enabled()
        _tab_to(page, f".pair-card[data-job='{mine}'] [data-action=stop]")
        page.keyboard.press("Enter")
        expect(page.locator("#pair-message")).to_have_text("送出中…")
        _caught(page, held)
        pick_record(page, other)
        expect(stop_other).to_be_visible()
        page.clock.run_for(15_000)
        assert page.locator("#pair-message").text_content() == ""  # 等太久的那一句也是舊的那一次的
        _answered(page, held[0])
        expect(page.locator("#job-list")).to_contain_text("正在停")  # 回覆到了，並排與清單都重畫過
        expect(stop_other).to_be_enabled()
        assert page.locator("#pair-message").text_content() == ""
        page.keyboard.press("Enter")
        _polled(page)
        expect(stop_other).to_be_enabled()
        assert tab.paths("stop") == [f"{JOBS}/{mine}/stop"]
        assert {job: jobs._job(job).steps[-1].stop_requested for job in (other, mine)} == {other: False, mine: True}


# ---- 接著跑：開成、沒開成，寫在誰那裡 ----

def test_an_answer_for_one_run_is_never_written_on_another(browser: Browser, tmp_path: Path) -> None:
    """還沒點進任何一份、從頁底按接著跑，回覆前才點進那一份：沒開成的原因寫在它的右欄。對甲按、回覆還沒到就換看乙：
    等太久、沒開成、開成了都是甲的事，不准寫在乙的右欄；沒開成的原因回到甲看得到。"""
    data_dir, launcher, jobs = _place(tmp_path)
    first, second = _alone(jobs, launcher), _alone(jobs, launcher)
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(500,)) as tab:
        page, go, foot = tab.page, tab.page.locator(GO), tab.page.locator(SMALL)
        expect(go).to_have_text("接著跑")
        assert page.evaluate("selectedJob") is None
        held = _hold_next(page, f"{JOBS}/{second}/resume")
        go.click()
        _caught(page, held)
        pick_record(page, second)
        _shows(page, second)
        _answered(page, held[0], 500, error="考卷說的原因")
        expect(page.locator("#job-message")).to_contain_text("考卷說的原因")
        for answer in ("refused", "opened"):
            pick_record(page, first)
            _shows(page, first)
            expect(go).to_have_text("接著跑")
            waiting = _hold_next(page, f"{JOBS}/{first}/resume")
            go.click()
            _caught(page, waiting)
            expect(page.locator("#job-message")).to_have_text("送出中…")
            pick_record(page, second)
            _shows(page, second)
            page.clock.run_for(16_000)
            expect(page.locator("#job-message")).to_have_text("")
            _answered(page, waiting[0], *((500,) if answer == "refused" else ()), error="考卷說甲的原因")
            _stays(page, "#job-message")
            pick_record(page, first)
            _shows(page, first)
            if answer == "refused":
                expect(foot).to_contain_text("考卷說甲的原因")
            else:
                expect(foot).not_to_contain_text("再按一次")
        assert len(launcher.launched) == 3


# ---- 讀不到的那一份不准按 ----

def test_switching_runs_shows_and_sends_only_that_runs_own_buttons(browser: Browser, tmp_path: Path) -> None:
    """換看乙：乙還在路上時甲的鈕就收掉；乙讀不到就講讀不到，鈕被別的路叫到也不送；讀到了才照乙的打開，送的是乙。"""
    data_dir, launcher, jobs = _place(tmp_path)
    first, second = _alone(jobs, launcher), _alone(jobs, launcher)
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={first}", cards=2, missed=(503,)) as tab:
        page, resume = tab.page, tab.page.locator("#job-resume")
        expect(resume).to_be_visible()
        reads = _Reads(page, f"{JOBS}/{second}")
        reads.mode = "hold"
        pick_record(page, second)
        _caught(page, reads.held)
        expect(resume).to_have_count(0)
        reads.mode = "broken"
        for route in reads.held:
            route.fulfill(status=503, json={"error": "壞掉了"})
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        expect(resume).to_have_count(0)
        page.evaluate("id => jobAction('resume', id)", second)
        expect(page.locator("#job-message")).to_contain_text("還沒讀到")
        _flush(page)
        assert tab.sent("resume") == []
        reads.mode = "ok"
        _polled(page)
        _shows(page, second)
        resume.click()
        expect(page.locator("#job-state")).to_have_text("最佳化中")  # 「接著跑了。」一讀到新狀態就收掉，不等那一句
        assert tab.paths("resume") == [f"{JOBS}/{second}/resume"] and len(launcher.launched) == 3


def test_each_unreadable_card_stays_shut_until_that_one_is_read_back(browser: Browser, tmp_path: Path) -> None:
    """並排兩份先後都讀不到：切過去、切回來、過一輪更新、回到圖，都不准照清單又給「接著跑」；自己讀回來的那一份才能按、按得動，
    另一份照樣關著，重讀還在路上時舊的鈕也不冒出來，讀回來才跟著回來。"""
    data_dir, launcher, jobs = _place(tmp_path)
    first, second = runs = _direct_open(jobs)
    for job in runs:
        _direct_stopped(jobs, launcher, job)
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(503,)) as tab:
        page = tab.page
        expect(page.locator(GO)).to_have_text("接著跑")
        reads = {job: _Reads(page, f"{JOBS}/{job}") for job in runs}
        for read in reads.values():
            read.mode = "broken"
        page.locator("#plan-runs").click()
        for job in (first, second, first, second):
            with page.expect_response(_reply_from(reads[job].path)):
                _card(page, job, "open").click()
        _shut(page, *runs)
        _polled(page)
        _shut(page, *runs)
        back_to_map(page)
        assert page.evaluate("selectedJob") is None
        _shut(page, *runs)
        assert tab.sent("resume") == []
        _card(page, second, "open").click()
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        reads[first].mode = "ok"
        _polled(page)
        expect(_card(page, first, "resume")).to_be_enabled()
        _shut(page, second)
        _card(page, first, "resume").click()
        expect(_card(page, first)).to_contain_text("最佳化中")
        expect(_card(page, second).locator(ACTIONS)).to_have_count(0)
        assert tab.paths("resume") == [f"{JOBS}/{first}/resume"] and len(launcher.launched) == 3
        reads[second].mode = "hold"
        _card(page, second, "open").click()
        _caught(page, reads[second].held)
        expect(_card(page, second, "open")).to_be_visible()
        expect(_card(page, second).locator(ACTIONS)).to_have_count(0)
        reads[second].mode = "ok"
        for route in reads[second].held:
            route.continue_()
        _polled(page)
        expect(_card(page, second, "resume")).to_be_visible()


# 這一刻的樣子：兩張卡各自的字與鈕、頁底那一顆、右欄那一句。一次讀完，不等、不重試。
_NOW = """actions => ({cards: [...document.querySelectorAll('#pair-cards .pair-card')].map(card =>
    [card.querySelector('.pair-state').textContent, card.querySelectorAll(actions).length]),
    foot: document.querySelector('#plan-foot .finish-go').textContent, lost: document.getElementById('job-state').textContent.includes('讀不到這一次')})"""


def test_the_footer_and_the_cards_shut_together_and_a_late_good_answer_opens_nothing(browser: Browser, tmp_path: Path) -> None:
    """選著的那一份讀不到、細節還沒回來：卡片擋住的那一刻頁底也擋，讀回來才一起放開。同一份先後問了兩趟、後一趟讀不到，
    前一趟的好消息才到：卡片、頁底、右欄都照後一趟，不准又寫回可以接著跑。"""
    data_dir, launcher, jobs = _place(tmp_path)
    runs = _direct_open(jobs)
    for job in runs:
        _direct_stopped(jobs, launcher, job)
    chosen, other = runs
    with _direct_visit(browser, data_dir, launcher, f"/gradient?scheme={NAME}&job={chosen}", cards=2, missed=(503,)) as tab:
        page = tab.page
        expect(page.locator(GO)).to_have_text("接著跑")
        _pause(page)
        reads, details = {job: _Reads(page, f"{JOBS}/{job}") for job in runs}, _Reads(page, f"{RUNS}/{chosen}/detail")
        reads[chosen].mode, details.mode = "broken", "hold"
        page.clock.run_for(5000)
        _caught(page, details.held)
        _shut(page, chosen)
        assert "讀不到這一次" not in str(page.locator("#job-state").text_content())  # 細節真的還沒回來
        details.mode = reads[chosen].mode = "ok"
        for route in details.held:
            route.continue_()
        page.wait_for_function("() => !polling")
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        _polled(page)
        expect(page.locator(GO)).to_have_text("接著跑")

        reads[chosen].mode = "hold"
        page.evaluate("() => { refreshJob(); }")
        _caught(page, reads[chosen].held)
        for read in reads.values():
            read.mode = "broken"
        for job in (other, chosen):
            _card(page, job, "open").click()
            expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
            expect(_card(page, job)).to_contain_text("這一刻讀不到")
        for route in reads[chosen].held:
            with page.expect_response(lambda reply: _same_path(reads[chosen].path)(reply.url) and reply.status == 200):
                route.continue_()
        _flush(page)
        assert page.evaluate(_NOW, ACTIONS) == {"cards": [["這一刻讀不到", 0]] * 2, "foot": "重新讀取", "lost": True}
        assert tab.sent("resume") == [] and len(launcher.launched) == 2


# ---- 開始：伺服器出錯、等很久 ----

def test_server_errors_and_a_long_wait_are_said_plainly(browser: Browser, tmp_path: Path) -> None:
    """開始時伺服器回 500（不是 JSON）：講狀態碼。等開跑鎖等很久：15 秒後講還在等什麼，不像當掉。別處正在算：講白話，不露服務名。"""
    data_dir, launcher, _ = _place(tmp_path)
    with _direct_visit(browser, data_dir, launcher, cards=2, missed=(500, 409)) as tab:
        page, said, path = tab.page, tab.page.locator("#start-message"), f"/api/gradient/schemes/{NAME}/start"
        _pause(page)
        page.route(_same_path(path), lambda route: route.fulfill(status=500, body="Internal Server Error", content_type="text/plain"), times=1)
        page.locator(GO).click()
        expect(said).to_contain_text("伺服器出錯（狀態 500）")
        held = _hold(page, path)
        page.locator(GO).click()
        expect(said).to_have_text("正在開跑…")
        _caught(page, held)
        page.clock.run_for(15_000)
        expect(said).to_contain_text("還在等伺服器回應（可能在等開跑鎖")
        assert len(held) == 1
        launcher.active.add("aosr-gradient-elsewhere-0")  # 等鎖的那段時間別處開了一次
        held[0].continue_()
        expect(said).to_contain_text(BUSY)
        expect(said).not_to_contain_text("aosr-gradient")
        assert launcher.launched == []
