"""Astra 補審 #1284 第 1 條（12-01）：第三階段搜尋頁看著甲那一跑，點乙、乙讀不到；修前標題還是甲、「接續」還能按，
按下去送的卻是乙的接續。現在換看別跑先把上一跑的標題、進度與動作鈕收掉，讀到這一跑才照它的 actions 打開；
畫面上的那一跑不是要送的那一跑就不送。開服務那一層是假的（同 test_gui_gradient_browser）。"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, Request, Route, expect

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_plan import GradientRequest
from tests.engine._gradient_page_steps import back_to_map, pick_record
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _data, _serve, _tick
from tests.engine.test_gui_gradient_gpu_cards_browser import _serve as _serve_cards
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _finish, _folder, _jobs


def _failed_job(data_dir: Path, launcher: FakeLauncher) -> str:
    """開一跑、搜尋失敗收尾：可以接續的那種。"""
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest())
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
