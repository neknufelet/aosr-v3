"""Astra 補審 #1284 第 1 條（12-01）：第三階段搜尋頁看著甲那一跑，點乙、乙讀不到；修前標題還是甲、「接續」還能按，
按下去送的卻是乙的接續。現在換看別跑先把上一跑的標題、進度與動作鈕收掉，讀到這一跑才照它的 actions 打開；
畫面上的那一跑不是要送的那一跑就不送。開服務那一層是假的（同 test_gui_gradient_browser）。"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, Request, Route, expect

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_plan import GradientRequest
from tests.engine._gradient_page_steps import back_to_map, first_refusal_held_in_its_reread, pick_record
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _asked, _data, _serve, _tick
from tests.engine.test_gui_gradient_card_reminders_browser import _jobs as _card_jobs
from tests.engine.test_gui_gradient_gpu_cards_browser import _serve as _serve_cards
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _finish, _folder, _jobs
from tests.engine.test_gui_gradient_progress import _computing
from tests.engine.test_gui_gradient_switch_browser import ONE_ZONE, SECOND, _add_scheme, _switch


def _failed_job(data_dir: Path, launcher: FakeLauncher) -> str:
    """開一跑、搜尋失敗收尾：可以接續的那種。"""
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _folder(data_dir, view)
    _finish(data_dir, launcher, view, 1)
    return str(view["job_id"])


def test_a_job_that_cannot_be_read_does_not_inherit_the_last_jobs_resume(browser: Browser, tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    first, second = _failed_job(data_dir, launcher), _failed_job(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?job={first}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-resume")).to_be_visible()
        expect(page.locator("#job-title")).to_contain_text(first[:8])
        page.route(f"**/api/gradient/jobs/{second}", lambda route: route.fulfill(
            status=500, content_type="application/json", body='{"error": "壞掉了"}'))
        resumes: list[str] = []

        def sent(request: Request) -> None:
            if request.method == "POST" and urlsplit(request.url).path.endswith("/resume"):
                resumes.append(urlsplit(request.url).path)

        page.on("request", sent)
        pick_record(page, second)
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        expect(page.locator("#job-resume")).to_be_hidden()
        expect(page.locator("#job-title")).not_to_contain_text(first[:8])
        # 就算鈕被別的路叫到（鍵盤、舊畫面），畫面上不是這一跑也不送。
        expect(page.locator("#job-resume")).to_have_count(0)
        page.evaluate("id => jobAction('resume', id)", second)
        expect(page.locator("#job-message")).to_contain_text("還沒讀到")
        page.evaluate("() => fetch('/api/schemes').then((reply) => reply.json())")
        assert resumes == []
        assert len(launcher.launched) == 2


def test_switching_to_a_readable_job_shows_its_own_buttons(browser: Browser, tmp_path: Path) -> None:
    """同一條的另一半：乙讀得到就照乙的 actions 打開，接續送的是乙。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    first, second = _failed_job(data_dir, launcher), _failed_job(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?job={first}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#job-resume")).to_be_visible()
        held: list[Route] = []
        page.route(f"**/api/gradient/jobs/{second}", lambda route: held.append(route), times=1)
        with page.expect_request(lambda request: urlsplit(request.url).path == f"/api/gradient/jobs/{second}"):
            pick_record(page, second)
        # 乙還在路上：甲的鈕不留著讓人按。
        expect(page.locator("#job-resume")).to_be_hidden()
        held[0].continue_()
        expect(page.locator("#job-title")).to_contain_text(second[:8])
        expect(page.locator("#job-resume")).to_be_visible()
        with page.expect_request(lambda request: request.method == "POST") as posted:
            page.locator("#job-resume").click()
        assert urlsplit(posted.value.url).path == f"/api/gradient/jobs/{second}/resume"
        expect(page.locator("#job-message")).to_have_text("接著跑了。")


@pytest.mark.parametrize("answer", ["開成了", "沒開成"])
def test_an_answer_that_comes_while_looking_at_another_job_is_not_written_on_that_one(browser: Browser, tmp_path: Path, answer: str) -> None:
    """對甲送出接著跑、回覆還沒到就換看乙：等太久的那一句、開成了或沒開成，都是甲的事，不准寫在乙的右欄（#2182 審查）；
    沒開成的原因回到甲還看得到。"""
    data_dir, launcher, held = _data(tmp_path), FakeLauncher(), list[Route]()
    first, second = _failed_job(data_dir, launcher), _failed_job(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?job={first}", fake_clock=True) as watched:
        page, message = watched.page, watched.page.locator("#job-message")
        page.route(f"**/api/gradient/jobs/{first}/resume", lambda route: held.append(route))
        page.locator("#job-resume").click()
        expect(message).to_have_text("送出中…")
        pick_record(page, second)
        expect(page.locator("#job-title")).to_contain_text(second[:8])
        page.clock.run_for(16_000)
        expect(message).to_have_text("")
        with page.expect_response(f"**/api/gradient/jobs/{first}/resume"):
            if answer == "開成了":
                held[0].continue_()
            else:
                held[0].fulfill(status=500, json={"error": "考卷說的原因"})
        page.wait_for_function("() => sendingJob === null")
        for _ in range(6):
            expect(message).to_have_text("")
            page.wait_for_timeout(50)
        pick_record(page, first)
        foot = page.locator("#plan-foot small")
        expect(foot).to_contain_text("考卷說的原因") if answer == "沒開成" else expect(foot).not_to_contain_text("再按一次")


def test_a_refusal_sent_from_the_footer_is_shown_when_that_job_was_opened_meanwhile(browser: Browser, tmp_path: Path) -> None:
    """從圖那邊的頁底送出（還沒選著哪一次），回覆到之前點進那一次：沒開成的原因要寫在右欄，不能兩邊都沒有。"""
    data_dir, launcher, held = _data(tmp_path), FakeLauncher(), list[Route]()
    job = _failed_job(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.route(f"**/api/gradient/jobs/{job}/resume", lambda route: held.append(route))
        expect(page.locator("#plan-foot .finish-go")).to_have_text("接著跑")
        assert page.evaluate("selectedJob") is None
        with page.expect_request(f"**/api/gradient/jobs/{job}/resume"):
            page.locator("#plan-foot .finish-go").click()
        pick_record(page, job)
        expect(page.locator("#job-title")).to_contain_text(job[:8])
        held[0].fulfill(status=500, json={"error": "考卷說的原因"})
        expect(page.locator("#job-message")).to_contain_text("考卷說的原因")


_ACTIONS = "button:is([data-action=stop], [data-action=resume], [data-action=endpoint])"


class _Reads:
    """讀某一份的那條路：照常、回 503、或扣住不回。"""

    def __init__(self, page: Page, job: str, path: str = "/api/gradient/jobs/{}") -> None:
        self.mode, self.path = "ok", path.format(job)
        self.held: list[Route] = []
        page.route(f"**{self.path}", self._answer)

    def _answer(self, route: Route) -> None:
        if self.mode == "ok":
            route.continue_()
        elif self.mode == "hold":
            self.held.append(route)
        else:
            self._fail(route)

    def _fail(self, route: Route) -> None:
        route.fulfill(status=503, content_type="application/json", body='{"error": "壞掉了"}')

    def release(self) -> None:
        self.mode = "ok"
        for route in self.held:
            route.continue_()

    def release_as_failed(self) -> None:
        self.mode = "broken"
        for route in self.held:
            self._fail(route)


def _stopped_pair(page: Page, data_dir: Path, launcher: FakeLauncher) -> list[str]:
    """自動開兩份，都停在半路。"""
    page.locator("#start").click()
    cards = page.locator("#pair-cards .pair-card")
    expect(cards).to_have_count(2)
    jobs = [str(card.get_attribute("data-job")) for card in cards.all()]
    for job in jobs:
        view = _jobs(data_dir, launcher).get(job)
        _folder(data_dir, view)
        _finish(data_dir, launcher, view, EXIT_STOPPED)
    _tick(page)
    return jobs


def test_an_unreadable_card_of_a_pair_sends_nothing_while_the_other_card_still_works(browser: Browser, tmp_path: Path) -> None:
    """#2111 終審第 1 項：兩份一起開、都停在半路，選著的那一份讀不到時，並排那一塊不准還照清單給「接著跑」；
    另一份讀得到，照常能按；讀不到的那一份讀回來了，鈕也跟著回來。"""
    data_dir, launcher, posts = _data(tmp_path), FakeLauncher(), list[str]()

    def note(request: Request) -> None:
        if request.method == "POST" and "/api/gradient/jobs/" in request.url:
            posts.append(urlsplit(request.url).path)

    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.on("request", note)
        lost, other = _stopped_pair(page, data_dir, launcher)
        at_lost, at_other = (page.locator(f'#pair-cards [data-job="{job}"]') for job in (lost, other))
        expect(at_lost.locator("[data-action=resume]")).to_be_enabled()
        reads = _Reads(page, lost)
        reads.mode = "broken"
        pick_record(page, lost)
        expect(page.locator("#plan-foot .finish-go")).to_have_text("重新讀取")
        expect(at_lost.locator(_ACTIONS)).to_have_count(0)
        expect(at_lost).to_contain_text("這一刻讀不到")
        # 就算鈕被別的路叫到（鍵盤、舊畫面），讀不到的那一份也不送。
        page.evaluate("id => pairAction(id, 'resume')", lost)
        expect(page.locator("#pair-message")).to_contain_text("還沒讀到")
        # 再點同一列重讀：回覆還在路上時，舊狀態的鈕也不准冒出來。
        reads.mode = "hold"
        with page.expect_request(lambda request: urlsplit(request.url).path == reads.path):
            pick_record(page, lost)
        expect(at_lost.locator("[data-action=open]")).to_be_visible()
        expect(at_lost.locator(_ACTIONS)).to_have_count(0)
        reads.release_as_failed()
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        assert posts == [] and len(launcher.launched) == 2

        with page.expect_response(lambda reply: urlsplit(reply.url).path.endswith("/resume")) as sent:
            at_other.locator("[data-action=resume]").click()
        assert sent.value.ok and posts == [f"/api/gradient/jobs/{other}/resume"] and len(launcher.launched) == 3
        expect(at_other).to_contain_text("最佳化中")
        expect(at_lost.locator(_ACTIONS)).to_have_count(0)  # 清單更新過一輪，讀不到的那一份照樣沒有鈕

        reads.mode = "ok"
        _tick(page)
        expect(at_lost.locator("[data-action=resume]")).to_be_visible()
        assert len(posts) == 1


def _both_stay_shut(page: Page, jobs: list[str]) -> None:
    """兩份都讀不到：並排那一塊沒有鈕；鈕被別的路叫到也不送。"""
    for job in jobs:
        card = page.locator(f'#pair-cards [data-job="{job}"]')
        expect(card).to_contain_text("這一刻讀不到")
        expect(card.locator(_ACTIONS)).to_have_count(0)
        page.evaluate("id => pairAction(id, 'resume')", job)
        expect(page.locator("#pair-message")).to_contain_text("還沒讀到")
        page.evaluate("id => jobAction('resume', id)", job)


def test_each_unreadable_card_stays_shut_until_that_one_is_read_back(browser: Browser, tmp_path: Path) -> None:
    """#2111 複審：兩份先後都讀不到時，切去看第二份、切回來、回到圖，第一份都不准又給「接著跑」；
    只有自己讀回來的那一份才能按，另一份仍然不送。"""
    data_dir, launcher, posts = _data(tmp_path), FakeLauncher(), list[str]()

    def note(request: Request) -> None:
        if request.method == "POST" and "/api/gradient/jobs/" in request.url:
            posts.append(urlsplit(request.url).path)

    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.on("request", note)
        first, second = jobs = _stopped_pair(page, data_dir, launcher)
        page.goto(f"{url}/gradient?scheme={NAME}")  # 剛開過的那一份會一直選著：重開只帶房間的網址，圖這邊才是沒選著哪一份
        expect(page.locator("#plan-foot .finish-go")).to_have_text("接著跑")
        reads = {job: _Reads(page, job) for job in jobs}
        for read in reads.values():
            read.mode = "broken"
        page.locator("#plan-runs").click()
        page.locator(f'#pair-cards [data-job="{first}"] [data-action=open]').click()
        expect(page.locator(f'#pair-cards [data-job="{first}"]')).to_contain_text("這一刻讀不到")
        for job in (second, first, second):  # 切過去、切回來、再切過去
            with page.expect_response(f"**{reads[job].path}") as reply:
                page.locator(f'#pair-cards [data-job="{job}"] [data-action=open]').click()
            assert reply.value.status == 503
            expect(page.locator("#plan-foot .finish-go")).to_have_text("重新讀取")
            _both_stay_shut(page, jobs)
        _tick(page)  # 清單更新過一輪也一樣
        _both_stay_shut(page, jobs)
        back_to_map(page)  # 回到圖：沒有選著哪一份，頁底跟著這一次，也不准照清單給鈕
        assert page.evaluate("selectedJob") is None
        expect(page.locator("#plan-foot .finish-go")).to_have_text("重新讀取")
        _both_stay_shut(page, jobs)
        assert posts == [] and len(launcher.launched) == 2

        # 看著第二份時，第一份自己讀回來了：只有第一份能按。
        page.locator(f'#pair-cards [data-job="{second}"] [data-action=open]').click()
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        reads[first].mode = "ok"
        _tick(page)
        at_first, at_second = (page.locator(f'#pair-cards [data-job="{job}"]') for job in jobs)
        expect(at_first.locator("[data-action=resume]")).to_be_enabled()
        expect(at_second).to_contain_text("這一刻讀不到")
        expect(at_second.locator(_ACTIONS)).to_have_count(0)
        page.evaluate("id => pairAction(id, 'resume')", second)
        expect(page.locator("#pair-message")).to_contain_text("還沒讀到")
        with page.expect_response(lambda reply: urlsplit(reply.url).path.endswith("/resume")) as sent:
            at_first.locator("[data-action=resume]").click()
        assert sent.value.ok and posts == [f"/api/gradient/jobs/{first}/resume"] and len(launcher.launched) == 3
        expect(at_first).to_contain_text("最佳化中")
        expect(at_second.locator(_ACTIONS)).to_have_count(0)


def _action_posts(page: Page) -> list[str]:
    """送出去的動作（開始、停止、接著跑、完整重算），從現在起記。"""
    posts: list[str] = []

    def note(request: Request) -> None:
        if request.method == "POST" and "/api/gradient/jobs/" in request.url:
            posts.append(urlsplit(request.url).path)

    page.on("request", note)
    return posts


def _shut_everywhere(page: Page, *lost: str) -> None:
    """卡片與頁底講同一件事：讀不到，沒有「接著跑」可按。"""
    for job in lost:
        card = page.locator(f'#pair-cards [data-job="{job}"]')
        expect(card).to_contain_text("這一刻讀不到")
        expect(card.locator(_ACTIONS)).to_have_count(0)
    expect(page.locator("#plan-foot .finish-go")).to_have_text("重新讀取")
    expect(page.locator("#plan-foot")).not_to_contain_text("接著跑")


# 這一刻的樣子：兩張卡各自的字與鈕、頁底那一顆、右欄那一句。一次讀完，不等、不重試。
_NOW = """actions => ({cards: [...document.querySelectorAll('#pair-cards .pair-card')].map(card =>
    [card.querySelector('.pair-state').textContent, card.querySelectorAll(actions).length]),
    foot: document.querySelector('#plan-foot .finish-go').textContent, lost: document.getElementById('job-state').textContent.includes('讀不到這一次')})"""


def test_the_footer_shuts_with_the_card_while_the_details_are_still_on_the_way(browser: Browser, tmp_path: Path) -> None:
    """#2125：選著的那一份讀不到、同一趟的細節還沒回來：卡片擋住的那一刻，頁底也擋，不等細節。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        chosen, _ = _stopped_pair(page, data_dir, launcher)
        # 按那一筆自己也會讀一趟：等它整趟回來才開始擋，不然它晚到的 200 與重畫會混進底下要看的那一刻。
        with page.expect_response(f"**/api/gradient/runs/{chosen}/detail") as settled:
            pick_record(page, chosen)
        settled.value.finished()
        expect(page.locator("#plan-foot .finish-go")).to_have_text("接著跑")
        page.wait_for_function("!polling", polling=20)
        posts, reads, details = _action_posts(page), _Reads(page, chosen), _Reads(page, chosen, "/api/gradient/runs/{}/detail")
        reads.mode, details.mode = "broken", "hold"
        with page.expect_response(lambda reply: urlsplit(reply.url).path == reads.path and reply.status == 503):
            _tick(page)
        _shut_everywhere(page, chosen)
        assert details.held and "讀不到這一次" not in page.locator("#job-state").inner_text()  # 細節真的還沒回來
        page.evaluate("id => jobAction('resume', id)", chosen)
        expect(page.locator("#job-message")).to_contain_text("還沒讀到")
        details.release()
        expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
        page.evaluate("() => fetch('/api/schemes').then((reply) => reply.json())")
        assert posts == [] and len(launcher.launched) == 2
        reads.mode = "ok"
        _tick(page)  # 讀回來了：頁底跟著放開
        expect(page.locator("#plan-foot .finish-go")).to_have_text("接著跑")


def test_an_older_answer_that_comes_late_does_not_bring_the_buttons_back(browser: Browser, tmp_path: Path) -> None:
    """#2125：同一份先後問了兩趟，後一趟讀不到、前一趟的好消息才到：兩張卡、頁底、右欄都照後一趟，不寫回可以接著跑。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        first, second = jobs = _stopped_pair(page, data_dir, launcher)
        page.wait_for_function("!polling", polling=20)
        posts = _action_posts(page)
        reads = {job: _Reads(page, job) for job in jobs}
        reads[first].mode = "hold"
        with page.expect_request(f"**{reads[first].path}"):
            pick_record(page, first)
        for read in reads.values():
            read.mode = "broken"
        for job in (second, first):
            page.locator(f'#pair-cards [data-job="{job}"] [data-action=open]').click()
            expect(page.locator("#job-state")).to_contain_text("讀不到這一次")
            expect(page.locator(f'#pair-cards [data-job="{job}"]')).to_contain_text("這一刻讀不到")
        _shut_everywhere(page, *jobs)
        assert reads[first].held
        for route in reads[first].held:
            with page.expect_response(lambda reply: urlsplit(reply.url).path == reads[first].path and reply.status == 200) as late:
                route.continue_()
            late.value.finished()
        # 晚到的那一筆已經交給頁面：再繞伺服器一圈、讓頁面把手上的事做完，才核「什麼都沒變」。只核這一刻：
        # 用會重試的 expect 的話，寫錯的畫面 5 秒內會被下一次輪詢蓋回來，錯了也看不到。
        page.evaluate("() => fetch('/api/schemes').then((reply) => reply.json()).then(() => new Promise((done) => setTimeout(done, 0)))")
        assert page.evaluate(_NOW, _ACTIONS) == {"cards": [["這一刻讀不到", 0]] * 2, "foot": "重新讀取", "lost": True}
        page.evaluate("id => jobAction('resume', id)", first)
        expect(page.locator("#job-message")).to_contain_text("還沒讀到")
        assert posts == [] and len(launcher.launched) == 2


ENDED = "這一步已算完，沒有停"  # 伺服器回 409 的那一句
ASKS = "第一段已經算了 1 小時 12 分"  # 停之前先問的那一句


def _stays(page: Page, message: str, text: str = "") -> None:
    """那一行一直是 ``text``：晚到的話可能隔幾趟重讀才寫，看一小段時間，再過一輪更新。"""
    for _ in range(8):
        expect(page.locator(message)).to_have_text(text)
        page.wait_for_timeout(50)
    _tick(page)
    expect(page.locator(message)).to_have_text(text)


def _computing_job(data_dir: Path, launcher: FakeLauncher) -> str:
    """開一跑、算到一半：按停止會先問。"""
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _computing(_folder(data_dir, view))
    return str(view["job_id"])


def _computing_pair(page: Page, data_dir: Path, launcher: FakeLauncher) -> list[str]:
    """自動開兩份、都算到一半，選著卡 1：頁底那一顆是「停止卡 1」。"""
    page.locator("#start").click()
    cards = page.locator("#pair-cards .pair-card")
    expect(cards).to_have_count(2)
    jobs = [str(card.get_attribute("data-job")) for card in cards.all()]
    for job in jobs:
        _computing(_folder(data_dir, _jobs(data_dir, launcher).get(job)))
    cards.nth(0).locator("[data-action=open]").click()
    _tick(page)
    expect(page.locator("#foot-stop")).to_have_text("停止卡 1")
    expect(page.locator("#job-title")).to_contain_text("卡 1")
    expect(page.locator("#job-state")).to_have_text("最佳化中")  # 等狀態換好：狀態一變右欄那一句會被清掉，混進下面要看的
    return jobs


def _into_the_full_data(data_dir: Path, launcher: FakeLauncher, job: str, other: str | None = None) -> None:
    """搜尋那一步剛好算完、已經在計算完整數據：再停剛才問的那一步就會被回「這一步已算完，沒有停」。
    完整數據整台一次只算一件，另一份（``other``）先停在半路。"""
    jobs = _card_jobs(data_dir, launcher)
    if other is not None:
        _finish(data_dir, launcher, jobs.get(other), EXIT_STOPPED)
    _finish(data_dir, launcher, jobs.get(job), 0)
    jobs.endpoint(job)


@pytest.mark.parametrize("card", ["同一份", "另一份"])
def test_a_refused_footer_stop_gives_way_only_to_the_same_card(browser: Browser, tmp_path: Path, card: str) -> None:
    """頁底停卡 1 沒停成、還在重讀，改按並排卡片：同一份停成了，第一次那句「沒有停」晚到也不准寫回來；
    按的是另一份就不關卡 1 的事，卡 1 為什麼沒停照樣要講（#2182 複審）。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        first, second = _computing_pair(page, data_dir, launcher)
        _asked(page, first, page.locator("#foot-stop"), ASKS)
        _into_the_full_data(data_dir, launcher, first, second)

        def press_the_card() -> None:
            _tick(page)
            if card == "同一份":
                page.locator(f'#pair-cards [data-job="{first}"] [data-action=stop]').click()
                expect(page.locator("#pair-message")).to_have_text("已送出停止。")
                _finish(data_dir, launcher, _jobs(data_dir, launcher).get(first), EXIT_STOPPED)
                _tick(page)
                expect(page.locator("#job-state")).to_have_text("完整數據算到一半停了，可以再算一次")
            else:
                page.locator(f'#pair-cards [data-job="{second}"] [data-action=resume]').click()
                expect(page.locator("#pair-message")).to_contain_text("正在算")  # 機器在忙，接不起來；這一句是卡 2 的

        first_refusal_held_in_its_reread(page, first, press_the_card)
        if card == "同一份":
            _stays(page, "#job-message")
        else:
            expect(page.locator("#job-message")).to_have_text(ENDED)


@pytest.mark.parametrize("late", ["沒有停", "要先問"])
@pytest.mark.parametrize(("place", "then"), [("頁底", "並排卡片"), ("並排卡片", "頁底"), ("並排卡片", "並排卡片")])
def test_a_refusal_still_on_its_way_gives_way_to_a_later_stop(browser: Browser, tmp_path: Path, place: str, then: str, late: str) -> None:
    """同一份先後按了兩次停止（頁底、並排卡片），先按的還沒回、後按的停成了：先按的才回「沒有停」或要先問，不准寫上來、
    不准再問，也不留著「送出中…」；後按的那一句還在就不准被清掉（#2182 複審）。"""
    data_dir, launcher, held = _data(tmp_path), FakeLauncher(), list[Route]()
    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        first, second = _computing_pair(page, data_dir, launcher)
        _into_the_full_data(data_dir, launcher, first, second)
        _tick(page)
        expect(page.locator("#job-state")).to_contain_text("計算完整數據中")
        places = {"頁底": ("#foot-stop", "#job-message"), "並排卡片": (f'#pair-cards [data-job="{first}"] [data-action=stop]', "#pair-message")}
        button, message = places[place]
        kept = "已送出停止。" if place == then else ""
        page.route(f"**/api/gradient/jobs/{first}/stop", lambda route: held.append(route), times=1)
        with page.expect_request(f"**/api/gradient/jobs/{first}/stop"):
            page.locator(button).click()
        expect(page.locator(message)).to_have_text("送出中…")
        _tick(page)  # 更新一輪，鈕都放回來了
        page.locator(places[then][0]).click()
        expect(page.locator("#job-state")).to_contain_text("正在停止計算完整數據")  # 停成了，畫面也換好了，先按的那一次才回
        with page.expect_response(f"**/api/gradient/jobs/{first}/stop"):
            held[0].fulfill(status=409, json={"error": ENDED} | ({"stop_asks": ASKS, "stop_for": "0"} if late == "要先問" else {}))
        page.wait_for_function("() => sendingJob === null")
        _stays(page, message, kept)
        expect(page.locator("#stop-ask")).to_have_count(0)
        expect(page.locator("#plan-foot small")).not_to_contain_text("送出中")
        expect(page.locator("#plan-foot small")).not_to_contain_text("沒有停")


def test_two_refused_stops_leave_only_the_later_reason(browser: Browser, tmp_path: Path) -> None:
    """頁底先按、並排卡片後按，兩次都沒停成、頁底那一次最後才回：原因只寫在卡片那一行，頁底與右欄都不留著「送出中…」（#2182 複審）。"""
    data_dir, launcher, held = _data(tmp_path), FakeLauncher(), list[Route]()
    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        first, _ = _computing_pair(page, data_dir, launcher)
        page.route(f"**/api/gradient/jobs/{first}/stop", lambda route: held.append(route))
        with page.expect_request(f"**/api/gradient/jobs/{first}/stop"):
            page.locator("#foot-stop").click()
        with page.expect_request(f"**/api/gradient/jobs/{first}/stop"):
            page.locator(f'#pair-cards [data-job="{first}"] [data-action=stop]').click()
        page.clock.pause_at(datetime.fromtimestamp(float(page.evaluate("Date.now()")) / 1000 + 1, timezone.utc))  # 不讓輪詢順手重畫
        page.wait_for_function("() => !polling")
        with page.expect_response(f"**/api/gradient/runs/{first}/detail"):  # 後按的那一次收尾時自己會重讀、重畫一次，讀完才放先按的
            held[1].fulfill(status=409, json={"error": "後按的原因"})
        page.wait_for_timeout(200)
        expect(page.locator("#pair-message")).to_have_text("後按的原因")
        expect(page.locator("#job-message")).to_have_text("送出中…")
        expect(page.locator(f'#pair-cards [data-job="{first}"] [data-action=stop]')).to_be_enabled()
        held[0].fulfill(status=409, json={"error": "先按的原因"})
        page.wait_for_function("() => sendingJob === null")
        expect(page.locator("#job-message")).to_have_text("")
        expect(page.locator("#plan-foot small")).not_to_contain_text("送出中")
        expect(page.locator("#plan-foot small")).not_to_contain_text("先按的原因")
        expect(page.locator("#pair-message")).to_have_text("後按的原因")


def test_an_old_refusal_in_the_footer_goes_away_once_the_card_is_stopped(browser: Browser, tmp_path: Path) -> None:
    """卡 1 沒停成時正在看卡 2，原因記在卡 1 的頁底；回來改從並排卡片停成了，頁底不准還說「沒有停」（#2182 複審）。"""
    data_dir, launcher, held = _data(tmp_path), FakeLauncher(), list[Route]()
    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page, foot = watched.page, watched.page.locator("#plan-foot small")
        first, second = _computing_pair(page, data_dir, launcher)
        _into_the_full_data(data_dir, launcher, first, second)
        _tick(page)
        page.route(f"**/api/gradient/jobs/{first}/stop", lambda route: held.append(route), times=1)
        with page.expect_request(f"**/api/gradient/jobs/{first}/stop"):
            page.locator("#foot-stop").click()
        page.locator(f'#pair-cards [data-job="{second}"] [data-action=open]').click()
        held[0].fulfill(status=409, json={"error": ENDED})
        page.wait_for_function("() => sendingJob === null")
        page.locator(f'#pair-cards [data-job="{first}"] [data-action=open]').click()
        expect(foot).to_contain_text(ENDED)
        page.locator(f'#pair-cards [data-job="{first}"] [data-action=stop]').click()
        expect(page.locator("#pair-message")).to_have_text("已送出停止。")
        expect(page.locator("#job-state")).to_contain_text("正在停止計算完整數據")
        expect(foot).not_to_contain_text("沒有停")


@pytest.mark.parametrize("place", ["頁底", "並排卡片"])
def test_a_stop_question_that_comes_late_is_not_asked_over_another_job(browser: Browser, tmp_path: Path, place: str) -> None:
    """對甲按停止、要先問的那個回覆還沒到就換看乙：不准在乙跳出甲的確認，乙的右欄也不寫東西；甲沒有停，回去可以再按（#2182 複審）。"""
    data_dir, launcher, held, sent = _data(tmp_path), FakeLauncher(), list[Route](), list[str]()
    other = _failed_job(data_dir, launcher)
    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        if place == "頁底":
            job, button = _computing_job(data_dir, launcher), "#job-stop"
            pick_record(page, job)
        else:
            page.locator("#again").click()
            page.locator("#again-yes").click()
            job = _computing_pair(page, data_dir, launcher)[0]
            button = f'#pair-cards [data-job="{job}"] [data-action=stop]'
        page.on("request", lambda request: sent.append(request.url) if "/stop" in request.url else None)
        page.route(f"**/api/gradient/jobs/{job}/stop", lambda route: held.append(route), times=1)
        with page.expect_request(f"**/api/gradient/jobs/{job}/stop"):
            page.locator(button).click()
        pick_record(page, other)
        expect(page.locator("#job-title")).to_contain_text(other[:8])
        with page.expect_response(f"**/api/gradient/jobs/{job}/stop") as asked:
            held[0].continue_()
        assert asked.value.status == 409 and ASKS in asked.value.json()["stop_asks"]
        for message in ("#job-message", "#pair-message"):
            _stays(page, message)
        expect(page.locator("#stop-ask")).to_have_count(0)
        assert len(sent) == 1 and page.evaluate("selectedJob") == other
        pick_record(page, job)
        expect(page.locator("#plan-foot small")).not_to_contain_text("送出中")
        _asked(page, job, page.locator(button), ASKS)  # 回到甲，照樣問得到、停得了
        page.locator("#stop-yes").click()
        expect(page.locator("#job-state")).to_contain_text("停止中")


@pytest.mark.parametrize("answer", ["停了", "沒有停"])
@pytest.mark.parametrize("when", ["視窗還開著", "按了停止之後"])
def test_a_confirmed_stop_never_speaks_on_another_job(browser: Browser, tmp_path: Path, when: str, answer: str) -> None:
    """甲的確認視窗開著、或剛按了「停止」，畫面換到乙（準備好自動開跑時頁面自己會換）：停的還是甲，等待、停了、沒有停
    都不准寫在乙的右欄；沒停成的原因回到甲看得到（#2182 複審）。"""
    data_dir, launcher, held = _data(tmp_path), FakeLauncher(), list[Route]()
    other, job = _failed_job(data_dir, launcher), _computing_job(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?job={job}", fake_clock=True) as watched:
        page = watched.page
        _asked(page, job, page.locator("#job-stop"), ASKS)
        if answer == "沒有停":
            _into_the_full_data(data_dir, launcher, job)
        confirmed = re.compile(rf"/api/gradient/jobs/{job}/stop\?confirmed=")
        page.route(confirmed, lambda route: held.append(route))
        if when == "視窗還開著":
            page.evaluate("id => selectJob(id)", other)  # 視窗擋著點不到別的：這裡走頁面自己換的那條路
        with page.expect_request(confirmed):
            page.locator("#stop-yes").click()
        if when == "按了停止之後":
            pick_record(page, other)
        expect(page.locator("#job-title")).to_contain_text(other[:8])
        page.clock.run_for(16_000)  # 等太久的那一句也不准寫過來
        _stays(page, "#job-message")
        with page.expect_response(confirmed) as got:
            held[0].continue_()
        assert got.value.status == (200 if answer == "停了" else 409)
        page.wait_for_function("() => sendingJob === null")
        _stays(page, "#job-message")
        assert page.evaluate("selectedJob") == other
        pick_record(page, job)
        if answer == "停了":
            expect(page.locator("#job-state")).to_contain_text("停止中")
        else:
            expect(page.locator("#plan-foot small")).to_contain_text(ENDED)


def test_a_confirmed_stop_from_a_card_never_speaks_on_another_job(browser: Browser, tmp_path: Path) -> None:
    """同一件事從並排卡片按：確認視窗開著時畫面換到別筆，停的還是那一份，等待與結果都不寫過去（#2182 複審）。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    other = _failed_job(data_dir, launcher)
    with _serve_cards(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.locator("#again").click()
        page.locator("#again-yes").click()
        job = _computing_pair(page, data_dir, launcher)[0]
        _asked(page, job, page.locator(f'#pair-cards [data-job="{job}"] [data-action=stop]'), ASKS)
        page.evaluate("id => selectJob(id)", other)
        with page.expect_response(re.compile(rf"/api/gradient/jobs/{job}/stop\?confirmed=")) as got:
            page.locator("#stop-yes").click()
        assert got.value.ok
        for message in ("#pair-message", "#job-message"):
            _stays(page, message)
        assert page.evaluate("selectedJob") == other


def test_a_stop_question_that_comes_late_is_not_asked_over_another_room(browser: Browser, tmp_path: Path) -> None:
    """從圖那邊的頁底停這一間正在跑的那一次（沒有點進紀錄），要先問的回覆到之前換到別間：不准在別間跳出來問（#2182 複審）。"""
    data_dir, launcher, held = _data(tmp_path), FakeLauncher(), list[Route]()
    _add_scheme(data_dir, SECOND, ONE_ZONE)
    job = _computing_job(data_dir, launcher)
    with _serve(data_dir, launcher) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.route(f"**/api/gradient/jobs/{job}/stop", lambda route: held.append(route), times=1)
        with page.expect_request(f"**/api/gradient/jobs/{job}/stop"):
            page.locator("#job-stop").click()
        assert page.evaluate("selectedJob") is None
        _switch(page, SECOND)
        with page.expect_response(f"**/api/gradient/jobs/{job}/stop") as asked:
            held[0].continue_()
        assert ASKS in asked.value.json()["stop_asks"]
        page.wait_for_function("() => sendingJob === null")
        for _ in range(8):
            expect(page.locator("#stop-ask")).to_have_count(0)
            page.wait_for_timeout(50)
        expect(page.locator("#job-message")).to_be_hidden()
