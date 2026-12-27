"""真瀏覽器考挑材料頁的「按一次、兩張卡各跑一份」（#2081）：並排的兩份、跑完標較好、同樣的跑過先問、一份開不起來、單卡照舊。

開服務那一層與卡數是假的，不碰顯卡；搜尋不真的跑，進度與分數由考卷寫進狀態檔。截圖存 ``AOSR_SHOTS``（有給才存）。
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import APIResponse, Browser, Page, Request, Route, expect

from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui import gradient_cards
from aosr.gui.gradient_jobs import LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from aosr.physics.fem_reduced_store import manifest_path
from aosr.gui.surrogate_slots import surrogate_path
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._finish_page_case import OLD_PHYSICS, write_project
from tests.engine._gradient_page_steps import open_another, open_options, open_records, pick_record
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import REFUSED, _asked, _axis_scheme, _clean, _data, _drop_asks, _shot, _tick
from tests.engine.test_gui_gradient_card_reminders_browser import ELSEWHERE, FlakyLauncher, _jobs
from tests.engine.test_gui_gradient_gpu_cards_browser import _serve
from tests.engine.test_gui_gradient_jobs import NAME, STATUS, _finish, _place_surrogate
from tests.engine.test_gui_gradient_progress import _computing
from tests.engine.test_gui_gradient_prepare import _finish_build
from tests.engine.test_gui_gradient_two_starts import DIGEST, PickyLauncher, Record, _auto, _cards_used, _done


def _known(data_dir: Path) -> None:
    manifest_path(surrogate_path(data_dir, _axis_scheme())).write_text(json.dumps({"manifest_sha256": DIGEST}), encoding="utf-8")


def _by_card(data_dir: Path, launcher: FakeLauncher) -> list[Record]:
    """這個資料夾的每一跑，照卡號排。"""
    views = cast(list[Record], _jobs(data_dir, launcher).listing()["jobs"])
    return sorted(views, key=lambda view: str(cast(list[Record], view["steps"])[0]["unit"])[-1])


def _running(data_dir: Path, view: Record, rounds: int, value: float) -> Path:
    folder = data_dir / "gradient" / str(view["job_id"]) / "root" / ("f" * 32)
    folder.mkdir(parents=True)
    (folder / folder_files.PROJECT_FILE).write_text("{}", encoding="utf-8")
    (folder / folder_files.STATUS_FILE).write_text(json.dumps(STATUS | {"rounds_done": rounds, "last_value": value}), encoding="utf-8")
    return folder


def test_two_runs_sit_side_by_side_and_stop_separately(browser: Browser, tmp_path: Path) -> None:
    """抓兩份沒並排、起點沒寫、清單變成兩列，或停一份把兩份都停掉。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#two-runs-line")).to_contain_text("卡 1 從")
        line = page.locator("#two-runs-line").inner_text()
        page.locator("#start").click()
        cards = page.locator("#pair-cards .pair-card")
        expect(cards).to_have_count(2)
        assert _cards_used(launcher) == [0, 1]
        expect(page.locator("#job-list tbody tr")).to_have_count(1)
        first, second = _by_card(data_dir, launcher)
        _running(data_dir, first, 12, 3.4021)
        _running(data_dir, second, 9, 3.3127)
        _tick(page)
        expect(cards.nth(0)).to_contain_text("做完 12 輪")
        expect(cards.nth(0)).to_contain_text("3.4021")
        expect(cards.nth(1)).to_contain_text("3.3127")
        starts = [card.locator(".pair-from").inner_text().removeprefix("從 ").removesuffix(" 開始") for card in cards.all()]
        assert starts[0] != starts[1] and all(start in line for start in starts), (starts, line)
        expect(page.locator(".pair-better")).to_have_count(0)  # 還在跑：不標誰好
        expect(page.locator("#job-stop")).to_be_hidden()  # 並排那裡已經有停止，下面不放第二顆
        _shot(page, "two-running")
        cards.nth(1).locator("[data-action=open]").click()
        expect(page.locator("#job-title")).to_contain_text("卡 2，")
        expect(page.locator("#job-head")).to_be_in_viewport()
        cards.nth(0).locator("[data-action=open]").click()
        expect(page.locator("#job-title")).to_contain_text("卡 1，")
        running = data_dir / "gradient" / str(second["job_id"]) / "root" / ("f" * 32)
        _computing(running)  # 算到一半：先問，不要停就照跑；問到一半換了一輪就再問一次（#2137）
        _tick(page)
        expect(cards.nth(1)).to_contain_text("正在算第一段：這一段算了 23 次")
        for answer in ("#stop-no", "#stop-yes"):
            _asked(page, str(second["job_id"]), cards.nth(1).locator("[data-action=stop]"), "第一段已經算了 1 小時 12 分")
            if answer == "#stop-yes":
                _computing(running, phase="rounds", round_number=2)
                _asked(page, str(second["job_id"]), page.locator("#stop-yes"), "調厚度第 2 輪已經算了 1 小時 12 分")
            assert not (running / folder_files.STOP_FILE).exists()
            page.locator(answer).click()
        expect(page.locator("#pair-message")).to_have_text("已送出停止，算完手上這一次就停。")
        expect(cards.nth(1)).to_contain_text("停止中")
        expect(cards.nth(0)).to_contain_text("最佳化中")
        assert (running / folder_files.STOP_FILE).is_file()
        assert not (tmp_path / "data" / "gradient" / str(first["job_id"]) / "root" / ("f" * 32) / folder_files.STOP_FILE).exists()
        _finish(data_dir, launcher, second, EXIT_STOPPED)
        _tick(page)
        cards.nth(1).locator("[data-action=resume]").click()  # 停掉的那份在原來那張卡接續，另一份照跑
        expect(page.locator("#pair-message")).to_contain_text("接著跑了")
        assert launcher.launched[-1][0] == f"aosr-gradient-{second['job_id']}-1-gpu1"
        _drop_asks(watched, str(second["job_id"]), 3)
        _clean(page, watched.console_errors + watched.page_errors)


def test_each_card_of_a_pair_offers_only_what_it_can_do(browser: Browser, tmp_path: Path) -> None:
    """一份接不起來、另一份接得起來（#2132）：接不起來的那張卡沒有「接著跑」、講為什麼；另一張照舊接得了。頁底先接還接得起來的那一份；
    點開接不起來的那一份才是另開一次，另開之前先問，因為另一份還在。
    清單是更新前問的、按了才被擋：頁底換成另開一次，不說可以再按一次；檔案換回來又接得了。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    _auto(_jobs(data_dir, launcher))
    alive, dead = _by_card(data_dir, launcher)
    for view, changes in ((alive, {}), (dead, {"physics_identity": OLD_PHYSICS})):
        write_project(data_dir, view, **changes)
        _finish(data_dir, launcher, view, EXIT_STOPPED)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        cards, go = page.locator("#pair-cards .pair-card"), page.locator("#plan-foot .finish-go")
        expect(cards.nth(1)).to_contain_text("程式更新過，這一次接不下去，要另開一次")
        expect(cards.nth(1).locator("[data-action=resume]")).to_have_count(0)
        expect(cards.nth(0).locator("[data-action=resume]")).to_be_enabled()
        expect(go).to_have_text("接著跑")
        page.clock.pause_at(page.evaluate("Date.now()") + 1000)  # 停住每 5 秒的更新：按下去時清單還是更新前的
        page.wait_for_function("!polling")
        said = page.evaluate("""id => { const jobs = knownJobs, facts = jobFacts.get(id);
            knownJobs = jobs.map(job => job.job_id === id ? window.finishSteps.refusedWith(job, {cannot_resume: "核不出來", completion_unknown: true}) : job);
            jobFacts.set(id, {...facts, edited: true});
            const {note} = jobSeen(id);
            knownJobs = jobs; if (facts) jobFacts.set(id, facts); else jobFacts.delete(id);
            return note; }""", dead["job_id"])
        assert said == "核不出來"  # 03 後來改過也不准蓋掉接不起來的原因
        write_project(data_dir, alive, physics_identity=OLD_PHYSICS)
        go.click()
        expect(go).to_have_text("另開一次最佳化材料")
        expect(page.locator("#plan-foot .finish-say")).to_contain_text("程式更新過，這一次接不下去，要另開一次")
        expect(page.locator("#plan-foot .finish-say")).not_to_contain_text("可以再按一次")
        write_project(data_dir, alive)
        page.clock.resume()
        page.clock.run_for(6000)
        expect(go).to_have_text("接著跑")
        assert len(launcher.launched) == 2
        cards.nth(1).locator("[data-action=open]").click()
        expect(go).to_have_text("另開一次最佳化材料")
        _shot(page, "pair-one-cannot-go-on")
        go.click()
        expect(page.locator("#again-kept")).to_contain_text("另一份還能接著做")
        page.locator("#again-no").click()
        expect(go).to_be_focused()
        cards.nth(0).locator("[data-action=resume]").click()
        expect(page.locator("#pair-message")).to_contain_text("接著跑了")
        assert [unit for unit, *_ in launcher.launched[2:]] == [f"aosr-gradient-{alive['job_id']}-1-gpu0"]
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


@pytest.mark.parametrize(("values", "better"), [((3.4021, 3.3127), 1), ((3.1, 3.3127), 0), ((3.2, 3.2), None)])
def test_when_both_finish_the_lower_score_is_marked(browser: Browser, tmp_path: Path, values: tuple[float, float], better: int | None) -> None:
    """抓標錯邊（分數越低越好）、只跑完一份就標、或分數一樣還硬標一個；終點照舊整機一次一件。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    view = _auto(_jobs(data_dir, launcher))
    first, second = _by_card(data_dir, launcher)
    _done(data_dir, launcher, first, values[0])
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={view['job_id']}", fake_clock=True) as watched:
        page = watched.page
        cards = page.locator("#pair-cards .pair-card")
        expect(cards.nth(0)).to_contain_text("最佳化好了")
        expect(page.locator(".pair-better, .pair-same")).to_have_count(0)
        cards.nth(0).locator("[data-action=endpoint]").click()  # 另一份還在搜尋：終點要整台，講清楚、不開
        expect(page.locator("#pair-message")).to_contain_text("整台機器同時只跑一件")
        _done(data_dir, launcher, second, values[1])
        _tick(page)
        if better is None:
            expect(page.locator(".pair-same")).to_have_count(2)
            expect(page.locator(".pair-better")).to_have_count(0)
        else:
            expect(cards.nth(better).locator(".pair-better")).to_have_text("較好（分數較低）")
            expect(page.locator(".pair-better")).to_have_count(1)
        for index, value in enumerate(values):  # 並排那格與下面細節寫的是同一個分數（換過材料之後的）
            expect(cards.nth(index).locator(".pair-score b")).to_have_text(f"{value:.4f}")
        expect(page.locator("#job-progress")).to_contain_text(f"目前合分（越小越好）：{values[0]:.4f}")
        _shot(page, "two-finished")
        cards.nth(0).locator("[data-action=endpoint]").click()
        expect(page.locator("#pair-message")).to_contain_text("開始計算完整數據了")
        assert launcher.launched[-1][0] == f"aosr-gradient-{first['job_id']}-1"
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


def test_the_same_search_asks_before_running_again(browser: Browser, tmp_path: Path) -> None:
    """抓同樣的跑完再按一次就默默重跑；兩份裡只跑過一份時，能只跑沒跑過的那份，兩份併成同一次。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    _done(data_dir, launcher, _jobs(data_dir, launcher).start(NAME, GradientRequest(gpu_index=0)), 3.4)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        open_another(page)
        page.locator("#start").click()
        ask = page.locator("#repeat-ask")
        expect(ask).to_contain_text("開始的那份跑過了，再跑會得到一樣的結果")
        assert len(launcher.launched) == 1
        _shot(page, "repeat-one-of-two")
        page.locator("#repeat-cancel").click()
        expect(ask).to_be_hidden()
        page.locator("#start").click()
        page.locator("#repeat-new").click()
        expect(ask).to_be_hidden()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        assert len(launcher.launched) == 2
        _done(data_dir, launcher, next(view for view in _by_card(data_dir, launcher) if view["state"] == "checking"), 3.3)
        _tick(page)
        expect(page.locator(".pair-better")).to_have_count(1)
        open_another(page)
        page.locator("#start").click()
        expect(ask).to_contain_text("兩份都跑過了")
        expect(page.locator("#repeat-new")).to_have_count(0)
        expect(ask).not_to_contain_text("null")  # 沒有「只跑沒跑過的」那顆時，空的不可以印成字
        _shot(page, "repeat-both")
        page.locator("#repeat-all").click()
        expect(page.locator("#job-list tbody tr")).to_have_count(2)
        assert len(launcher.launched) == 4
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


def test_one_that_did_not_open_is_explained_and_can_be_added(browser: Browser, tmp_path: Path) -> None:
    """抓一份開不起來時畫面沒講、或整個當成失敗；再按一次補開，還是同一次。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=[1])
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#two-runs-line")).to_be_visible()
        page.locator("#start").click()
        missing = page.locator("#pair-cards .pair-card.missing")
        expect(missing).to_contain_text("沒開起來，另一份照跑")
        missing.locator("summary").click()
        expect(missing.locator("pre")).to_contain_text("第 1 號卡的服務開不起來")
        _tick(page)
        expect(missing.locator("pre")).to_be_visible()  # 每 5 秒更新不會把點開的原因關掉
        _shot(page, "one-not-opened")
        open_another(page)
        expect(page.locator("#two-runs-line")).to_contain_text("卡 1 正在跑另一個起點，只跑一份：卡 2 從")
        launcher.refuse.clear()
        page.locator("#start").click()
        expect(missing).to_have_count(0)
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        expect(page.locator("#job-list tbody tr")).to_have_count(1)
        _clean(page, watched.console_errors + watched.page_errors)


def test_the_line_follows_which_card_is_free(browser: Browser, tmp_path: Path) -> None:
    """抓畫面停在「兩張都開」而其中一張已經被別人用了：寫的跟按下去會開的不一樣。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#two-runs-line")).to_contain_text("、卡 2 從")
        launcher.active.add(f"aosr-gradient-{'a' * 32}-0-gpu0")
        _tick(page)
        expect(page.locator("#two-runs-line")).to_contain_text("卡 1 在用，只跑一份：卡 2 從")
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#job-progress")).to_contain_text("卡 2，從")  # 只有一份時，起點寫在這一跑裡
        expect(page.locator("#pair-block")).to_be_hidden()
        assert _cards_used(launcher) == [1]
        _clean(page, watched.console_errors + watched.page_errors)


def test_one_card_page_only_gains_the_question(browser: Browser, tmp_path: Path) -> None:
    """控制組：一張卡時沒有選卡、沒有並排、請求不帶分卡那一格；同樣的跑完再按只多那一句提醒。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    sent: list[Record] = []

    def record(request: Request) -> None:
        if request.method == "POST" and request.url.split("?")[0].endswith("/start") and request.post_data:
            sent.append(json.loads(request.post_data))
    with _serve(data_dir, launcher, 1) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.on("request", record)
        expect(page.locator("#start")).to_be_enabled()
        page.locator("#start").click()
        expect(page.locator("#job-state")).to_contain_text("開跑前核對中")
        expect(page.locator("#pair-block")).to_be_hidden()
        expect(page.locator("#two-runs-line")).to_be_hidden()
        expect(page.locator("#job-stop")).to_be_visible()
        assert "卡 1" not in page.locator("body").inner_text()
        _shot(page, "one-card")
        (view,) = _by_card(data_dir, launcher)
        _done(data_dir, launcher, view)
        _tick(page)
        open_another(page)
        page.locator("#start").click()
        expect(page.locator("#repeat-ask")).to_contain_text("這一份跑過了，再跑會得到一樣的結果")
        expect(page.locator("#repeat-ask")).not_to_contain_text("null")
        expect(page.locator("#repeat-new")).to_have_count(0)
        page.locator("#repeat-all").click()
        expect(page.locator("#job-list tbody tr")).to_have_count(2)
        assert len(launcher.launched) == 2 and not any({"auto_cards", "gpu_index", "seen"} & set(body) for body in sent)
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


# ---- 審查第 1 輪 ----

def _rewrite(path: Path, document: Record) -> None:
    """網頁開著時改工作紀錄：先寫好再換上（跟產品寫檔一樣），不讓每 5 秒的更新讀到寫一半的檔。"""
    ready = path.with_name("rewrite.tmp")
    ready.write_text(json.dumps(document), encoding="utf-8")
    ready.replace(path)


@pytest.mark.parametrize("card", [None, 1])
def test_an_old_run_beside_a_new_one_is_judged_by_its_result(browser: Browser, tmp_path: Path, card: int | None) -> None:
    """R1：抓舊紀錄（沒有卡號、沒記起點）併排時寫出「卡 NaN」、起點空著，或拿進度分數（5.9）比、把較差的標成較好。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    old = _jobs(data_dir, launcher).start(NAME, GradientRequest(gpu_index=card))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _done(data_dir, launcher, old, 3.1)
    path = data_dir / "gradient" / str(old["job_id"]) / "job.json"
    kept = {key: value for key, value in json.loads(path.read_text(encoding="utf-8")).items() if key not in ("start_from", "started_with")}
    path.write_text(json.dumps(kept), encoding="utf-8")
    fresh = _auto(_jobs(data_dir, launcher), "new")
    _done(data_dir, launcher, fresh, 3.25)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={old['job_id']}", fake_clock=True) as watched:
        page = watched.page
        mine = page.locator(f".pair-card[data-job='{old['job_id']}']")
        expect(mine.locator(".pair-better")).to_have_text("較好（分數較低）")
        expect(page.locator(".pair-better")).to_have_count(1)
        expect(mine.locator(".pair-score b")).to_have_text("3.1000")
        expect(mine.locator("h3")).to_have_text("卡未指定" if card is None else "卡 2")
        starts = page.locator(".pair-from").all_inner_texts()
        assert len(set(starts)) == 2 and all(start.startswith("從 ") and len(start) > len("從  開始") for start in starts), starts
        expect(page.locator("#job-list tbody")).to_contain_text("卡未指定：最佳化好了" if card is None else "卡 2：最佳化好了")
        expect(page.locator("#job-progress")).to_contain_text("目前合分（越小越好）：3.1000")
        assert "NaN" not in page.locator("body").inner_text()
        _shot(page, f"old-run-{'no-card' if card is None else 'card'}")
        kept["plan"]["presets"] = ["沒這一款"] * len(kept["plan"]["presets"])
        _rewrite(path, kept)
        _tick(page)
        expect(mine.locator(".pair-from")).to_have_text("起點未記錄")
        _clean(page, watched.console_errors + watched.page_errors)


@pytest.mark.parametrize("content", ["{", "{}"])
def test_an_unreadable_result_is_not_compared(browser: Browser, tmp_path: Path, content: str) -> None:
    """N1：抓結果檔壞了就拿進度裡的分數判誰較好；讀不到就不標，那一份寫「讀不到結果」。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    view = _auto(_jobs(data_dir, launcher))
    first, second = _by_card(data_dir, launcher)
    for run, value in ((first, 3.0), (second, 3.1)):
        _done(data_dir, launcher, run, value)
    next((data_dir / "gradient" / str(first["job_id"])).rglob(folder_files.RESULT_FILE)).write_text(content, encoding="utf-8")
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={view['job_id']}", fake_clock=True) as watched:
        page = watched.page
        scores = page.locator("#pair-cards .pair-score b")
        expect(scores).to_have_text(["讀不到結果", "3.1000"])
        expect(page.locator(".pair-better, .pair-same")).to_have_count(0)
        expect(page.locator("#job-progress")).to_contain_text("分數：讀不到結果")
        _shot(page, "result-unreadable")
        _clean(page, watched.console_errors + watched.page_errors)


def test_the_question_is_asked_again_when_a_card_frees_up(browser: Browser, tmp_path: Path) -> None:
    """R2：抓提醒列一份、按下去開兩份；空著的卡變了就不開，列出新的再問一次，再按才開。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    _auto(_jobs(data_dir, launcher))
    first, second = _by_card(data_dir, launcher)
    _done(data_dir, launcher, second, 3.1)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        open_another(page)
        page.locator("#start").click()
        ask = page.locator("#repeat-ask")
        expect(ask).to_contain_text("這一份跑過了")
        listed = ask.inner_text()
        assert "卡 2 從" in listed and "卡 1 從" not in listed, listed
        _shot(page, "repeat-lists-runs")
        expect(page.locator("#two-runs-line")).to_contain_text("只跑一份")
        page.clock.pause_at(page.evaluate("Date.now()") + 1000)  # 停住每 5 秒的更新：上面那一列要在再問的當下就重列
        _done(data_dir, launcher, first, 3.4)
        page.locator("#repeat-all").click()
        expect(ask).to_contain_text("能用的卡剛變了，還沒開跑；兩份都跑過了")
        expect(ask).to_contain_text("卡 1 從")
        expect(page.locator("#two-runs-line")).not_to_contain_text("只跑一份")  # 上面那一列也照現在的重列
        assert len(launcher.launched) == 2
        _shot(page, "repeat-changed")
        page.clock.resume()
        page.locator("#repeat-all").click()
        expect(ask).to_be_hidden()
        expect(page.locator("#job-list tbody tr")).to_have_count(2)
        assert _cards_used(launcher)[2:] == [0, 1]
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


def _tab_to(page: Page, selector: str) -> None:
    for _ in range(80):
        if page.locator(f"{selector}:focus").count():
            return
        page.keyboard.press("Tab")
    raise AssertionError(f"按 Tab 走不到 {selector}")


def test_the_keyboard_stays_on_the_same_button_across_updates(browser: Browser, tmp_path: Path) -> None:
    """R6：抓每 5 秒更新後焦點掉回頁首（按 Enter 沒反應）、或跳到另一份的按鈕；停掉的那份按鈕不見了就落在同一張卡上。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(refuse=[1])
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#two-runs-line")).to_be_visible()
        page.locator("#start").click()
        expect(page.locator(".pair-card.missing summary")).to_be_visible()  # 伺服器忙時兩張卡片晚點才畫出來
        _tab_to(page, ".pair-card.missing summary")
        page.keyboard.press("Enter")  # 用鍵盤點開原因
        _tick(page)
        expect(page.locator(".pair-card.missing summary")).to_be_focused()
        expect(page.locator(".pair-card.missing pre")).to_be_visible()
        launcher.refuse.clear()
        open_another(page)
        expect(page.locator("#two-runs-line")).to_contain_text("只跑一份：卡 2 從")  # 畫面列的換成補開那一份了才按
        page.locator("#start").click()
        cards = page.locator("#pair-cards .pair-card")
        expect(cards).to_have_count(2)
        expect(page.locator(".missing")).to_have_count(0)
        first, second = _by_card(data_dir, launcher)
        folders = [_running(data_dir, run, 12, 3.2) for run in (first, second)]
        _tick(page)
        expect(cards.nth(1)).to_contain_text("做完 12 輪")
        _tab_to(page, f".pair-card[data-job='{second['job_id']}'] [data-action=stop]")
        _tick(page)
        expect(cards.nth(1).locator("[data-action=stop]")).to_be_focused()
        page.keyboard.press("Enter")
        expect(page.locator("#pair-message")).to_contain_text("已送出停止")
        assert [(folder / folder_files.STOP_FILE).is_file() for folder in folders] == [False, True]
        expect(cards.nth(1).locator("[data-action=stop]")).to_be_focused()  # 送出後停用過，也要放回來
        _finish(data_dir, launcher, second, 1, error="考卷：停不下來就壞了")
        _tick(page)
        expect(cards.nth(1).locator("[data-action=stop]")).to_have_count(0)
        expect(cards.nth(1).locator("[data-action=open]")).to_be_focused()
        page.locator("#run-options summary").focus()
        _tick(page)
        expect(page.locator("#run-options summary")).to_be_focused()  # 人已經移到別處：不搶回來
        _clean(page, watched.console_errors + watched.page_errors)


def _press_reason(page: Page, *, open_: bool) -> None:
    """焦點還在「原因」上：按 Enter 開合的是它，不是別份的按鈕。"""
    expect(page.locator(".pair-card.missing summary")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator(".pair-card.missing pre")).to_be_visible(visible=open_)


def test_the_keyboard_stays_when_both_were_on_the_same_card(browser: Browser, tmp_path: Path) -> None:
    """第 2 輪 R6：兩份都是卡 1、第二份沒開起來：抓更新後焦點照卡號找，跳到第一份的「看細節」。補開成了就落在補開的那一份。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher()
    _known(data_dir)
    first = _jobs(data_dir, launcher).start(NAME, GradientRequest(gpu_index=0))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    _done(data_dir, launcher, first, 3.1)
    launcher.refuse.add(0)
    with pytest.raises(LaunchFailed):
        _auto(_jobs(data_dir, launcher), "new")
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={first['job_id']}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#pair-cards h3")).to_have_text(["卡 1", "卡 1"])
        _tab_to(page, ".pair-card.missing summary")
        page.keyboard.press("Enter")
        _tick(page)
        _press_reason(page, open_=False)
        launcher.refuse.clear()
        _auto(_jobs(data_dir, launcher), "new")  # 別的分頁補開
        _tick(page)
        expect(page.locator(".pair-card.missing")).to_have_count(0)
        expect(page.locator("#pair-cards .pair-card").nth(1).locator("[data-action=open]")).to_be_focused()
        _clean(page, watched.console_errors + watched.page_errors)


@pytest.mark.parametrize("chosen", ["first", "second"])
def test_the_keyboard_follows_a_run_that_turns_out_not_started(browser: Browser, tmp_path: Path, chosen: str) -> None:
    """第 2 輪 R6：焦點在「一時查不到」那一份，查明是沒開起來：抓焦點掉回頁首，或看著它的細節時整塊並排不見。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(late=[1])
    _auto(_jobs(data_dir, launcher))
    runs = _by_card(data_dir, launcher)
    shown = runs[0] if chosen == "first" else runs[1]
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={shown['job_id']}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#pair-cards .pair-card").nth(1)).to_contain_text("一時查不到")
        _tab_to(page, f".pair-card[data-job='{runs[1]['job_id']}'] [data-action=open]")
        launcher.late.clear()
        _tick(page)
        _press_reason(page, open_=True)
        watched.console_errors[:] = [text for text in watched.console_errors if "503" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


def test_the_list_shows_what_was_never_sent_and_what_cannot_be_checked(browser: Browser, tmp_path: Path) -> None:
    """R4、R5：抓重開後清單看不出第二份還沒送出；一份查不到就整張清單讀不到，或還讓人再開。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher()
    view = _auto(_jobs(data_dir, launcher))
    first, second = _by_card(data_dir, launcher)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={view['job_id']}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        launcher.late.add(1)
        _tick(page)
        rows = page.locator("#job-list tbody tr")
        expect(rows).to_have_count(1)
        expect(rows).to_contain_text("卡 1：正在最佳化材料")
        expect(rows).to_contain_text("卡 2：還沒取得進度")
        open_another(page)
        expect(page.locator("#start")).to_be_disabled()
        _shot(page, "second-unknown")
        # 第二份準備好了、還沒送出站台就中斷的樣子：第一份的紀錄記著它，它自己的資料夾沒有紀錄檔。改檔時頁面先離開，不跟它搶
        page.goto("about:blank")
        launcher.late.clear()
        launcher.active.discard(str(cast(list[Record], second["steps"])[0]["unit"]))
        path = data_dir / "gradient" / str(first["job_id"]) / "job.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["not_opened"] = {"card": 1, "start_from": second["start_from"], "detail": "網頁中斷了，這一份還沒送出。", "job_id": second["job_id"]}
        _rewrite(path, document)
        (data_dir / "gradient" / str(second["job_id"]) / "job.json").unlink()
        page.goto(f"{url}/gradient?scheme={NAME}&job={first['job_id']}")
        expect(page.locator(".pair-card.missing")).to_contain_text("還沒送出，另一份照跑")
        expect(rows).to_contain_text("卡 2：還沒送出")
        open_another(page)
        expect(page.locator("#start")).to_be_enabled()
        _shot(page, "second-not-sent")
        page.locator("#start").click()
        expect(page.locator(".pair-card.missing")).to_have_count(0)
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        expect(rows).to_have_count(1)
        assert _cards_used(launcher) == [0, 1, 1] and len(list((data_dir / "gradient").rglob("job.json"))) == 2
        watched.console_errors[:] = [text for text in watched.console_errors if "503" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


# ---- 換看別的一次、重新預覽（#2097） ----

def _stopped_pair(data_dir: Path, launcher: FakeLauncher, steps: int) -> list[str]:
    """一次兩份，都停下、可以接續；照卡號回代號。"""
    jobs = _jobs(data_dir, launcher)
    group = _auto(jobs, request=GradientRequest(max_steps=steps))["group"]
    pair = [view for view in _by_card(data_dir, launcher) if view["group"] == group]
    for view in pair:
        _running(data_dir, view, 3, 3.2)
        _finish(data_dir, launcher, view, EXIT_STOPPED)
    return [str(view["job_id"]) for view in pair]


def test_a_late_reply_never_moves_the_keyboard_to_another_pair(browser: Browser, tmp_path: Path) -> None:
    """抓停止還沒回就改看另一次：回覆到了焦點跳到新的那一次的「停止」、再按 Enter 停錯，或舊的訊息寫到新的那一次。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    other, mine = _stopped_pair(data_dir, launcher, 40)[0], _stopped_pair(data_dir, launcher, 41)[1]
    jobs = _jobs(data_dir, launcher)
    for job_id in (other, mine):
        jobs.resume(job_id)
    held, again = list[Route](), list[str]()
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={mine}", fake_clock=True) as watched:
        page = watched.page
        page.route(f"**/jobs/{mine}/stop", lambda route: held.append(route))
        expect(page.locator(f".pair-card[data-job='{mine}'] [data-action=stop]")).to_be_visible()
        _tab_to(page, f".pair-card[data-job='{mine}'] [data-action=stop]")
        page.keyboard.press("Enter")
        expect(page.locator("#pair-message")).to_have_text("送出中…")
        pick_record(page, other)
        stop_other = page.locator(f".pair-card[data-job='{other}'] [data-action=stop]")
        expect(stop_other).to_be_visible()
        page.clock.run_for(15_000)
        told = [page.locator("#pair-message").inner_text()]  # 等太久的那一句也是舊的那一次的
        assert len(held) == 1
        page.on("request", lambda request: again.append(request.url) if request.url.endswith("/stop") else None)
        held[0].continue_()
        expect(page.locator("#job-list")).to_contain_text("正在停")  # 回覆到了，並排與清單都重畫過
        expect(stop_other).to_be_enabled()
        told.append(page.locator("#pair-message").inner_text())
        page.keyboard.press("Enter")
        _tick(page)
        expect(stop_other).to_be_enabled()
        asked = {job_id: jobs._job(job_id).steps[-1].stop_requested for job_id in (other, mine)}
        assert (again, asked) == ([], {other: False, mine: True}) and told == ["", ""]
        _clean(page, watched.console_errors + watched.page_errors)


def _start_bodies(page: Page) -> list[Record]:
    """從現在起網頁每一次送出「開始」的內容。"""
    sent = list[Record]()

    def record(request: Request) -> None:
        if "/start?" in request.url and request.post_data:
            sent.append(json.loads(request.post_data))
    page.on("request", record)
    return sent


@pytest.mark.parametrize("answer", ["slow", "failed", "ok"])
def test_pressing_with_the_old_line_never_builds_or_opens(browser: Browser, tmp_path: Path, answer: str) -> None:
    """抓確認只跑一份之後要重建、請人重看，新的預覽還沒回來或失敗時，照畫面上舊的「只跑一份」再按就重建、開兩份。
    新的列出來之後再按一次就先建。``ok`` 是控制組：順利時照舊看過再按。"""
    data_dir, launcher = _data(tmp_path), FlakyLauncher()
    _known(data_dir)
    jobs = _jobs(data_dir, launcher)
    _done(data_dir, launcher, jobs.start(NAME, GradientRequest(gpu_index=0)), 3.1)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    other = jobs.start(NAME, GradientRequest(gpu_index=1, max_steps=41))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    holding, held, plans = [False], list[Route](), list[int]()
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.route(f"**/schemes/{NAME}/plan", lambda route: held.append(route) if holding[0] else route.continue_())
        start, line, message = page.locator("#start"), page.locator("#two-runs-line"), page.locator("#start-message")
        open_another(page)
        _pause(page)
        page.on("request", lambda request: plans.append(1) if request.url.endswith("/plan") else None)
        page.on("requestfinished", lambda request: plans.append(-1) if request.url.endswith("/plan") else None)
        start.click()
        expect(page.locator("#repeat-new")).to_be_visible()
        page.wait_for_timeout(200)
        _until(page, lambda: sum(plans) == 0)  # 提醒出來時上面那一行也重列一次：等它回來再改資料
        expect(line).to_be_visible()
        expect(line).to_contain_text("只跑一份")
        # 卡 2 那一份這一刻回報替身不能用：要重建，卡也空出來了
        (data_dir / "gradient" / str(other["job_id"]) / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
        _finish(data_dir, launcher, other, 1)
        holding[0] = answer == "slow"
        launcher.broken = answer == "failed"
        page.locator("#repeat-new").click()
        expect(message).to_contain_text("先準備的資料要重建，這次沒有開跑")
        if answer != "ok":
            expect(line).to_contain_text("只跑一份")  # 還是舊的那一行
            launcher.broken = False
            holding[0] = True
            with page.expect_response(lambda reply: "/start?" in reply.url) as pressed:
                start.click()
            assert pressed.value.status == 409 and len(launcher.launched) == 2
            expect(message).to_contain_text("先準備的資料要重建，這次沒有開跑")
            expect(message).not_to_contain_text("已重新預覽")  # 新的還沒回來
            _shot(page, f"old-line-{answer}")
            holding[0] = False
            for route in held:
                route.continue_()
        expect(line).to_contain_text("卡 1 從")
        expect(line).to_contain_text("、卡 2 從")
        start.click()
        expect(page.locator("#prepare-progress")).to_be_visible()
        assert len(launcher.launched) == 3 and "surrogate" in launcher.launched[2][0]
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text and "503" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


def _cards_listed(page: Page) -> list[int]:
    """「開始」上面那一行現在寫會開在哪幾張卡。"""
    return [int(card) - 1 for card in re.findall(r"卡 (\d+) 從", page.locator("#two-runs-line").inner_text())]


def _pause(page: Page) -> None:
    """停住每 5 秒的更新，由考卷推；停的時候剛好在更新就等它做完。"""
    page.clock.pause_at(page.evaluate("Date.now()") + 1000)
    page.wait_for_function("!polling")


def _until(page: Page, ready: Callable[[], object]) -> None:
    """等到考卷這一頭看到了（機器忙的時候請求晚到）。"""
    for _ in range(300):
        if ready():
            return
        page.wait_for_timeout(50)
    raise AssertionError("等不到")


def _asked_from_the_page(page: Page, field: str, value: str) -> None:
    """改「進階」裡的一格，等到該重新預覽的時候。"""
    if page.locator("#run-options").get_attribute("open") is None:
        page.locator("#run-options summary").click()
    page.locator(field).fill(value)
    page.clock.run_for(400)


def test_a_card_that_frees_up_unnoticed_is_asked_about(browser: Browser, tmp_path: Path) -> None:
    """抓畫面寫只跑一份，下一次更新之前卡剛空出來，按一次開兩份。列出現在的再問一次，照著按就開那兩份；不跑了也開得回來。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    launcher.active.add(ELSEWHERE)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page, sent = watched.page, _start_bodies(watched.page)
        expect(page.locator("#two-runs-line")).to_contain_text("卡 1 在用，只跑一份：卡 2 從")
        _pause(page)
        launcher.active.clear()
        with page.expect_response(lambda reply: "/start?" in reply.url):
            page.locator("#start").click()
        ask = page.locator("#repeat-ask")
        expect(page.locator("#start-message")).not_to_contain_text("正在開跑")
        assert launcher.launched == []
        expect(ask).to_contain_text("能用的卡剛變了，還沒開跑")
        expect(ask).to_contain_text("、卡 2 從")
        expect(page.locator("#two-runs-line")).to_contain_text("、卡 2 從")  # 上面那一行也照現在的重列
        _shot(page, "freed-asked")
        page.locator("#repeat-all").click()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        assert _cards_used(launcher) == [0, 1]
        assert [[run["card"] for run in cast(list[Record], body["seen"])] for body in sent] == [[1], [0, 1]]
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


@pytest.mark.parametrize("pressed_at", ["old_list", "next_update"])
def test_a_preview_that_arrives_late_opens_only_what_is_shown(browser: Browser, tmp_path: Path, pressed_at: str) -> None:
    """抓舊的預覽晚到、清單早就說兩張都空，畫面卻寫只跑一份、按一次開兩份：照舊的按一份都不開；下一次更新重列一次，照著按開兩份。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    launcher.active.add(ELSEWHERE)
    held = list[tuple[Route, APIResponse]]()

    def answered(route: Route) -> None:
        """第一筆的答案算好了才扣住，後面的照常回。"""
        answer = route.fetch()
        if held:
            route.fulfill(response=answer)
        else:
            held.append((route, answer))
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        _pause(page)
        page.route(f"**/schemes/{NAME}/plan", answered)
        _asked_from_the_page(page, "#max-steps", "43")
        _until(page, lambda: held)
        launcher.active.clear()
        with page.expect_response(lambda reply: reply.url.endswith("/api/gradient/jobs")):
            _tick(page)
        page.wait_for_function("gpuCards.busy.every((who) => who === null) && !polling")
        held[0][0].fulfill(response=held[0][1])
        page.unroute(f"**/schemes/{NAME}/plan")
        expect(page.locator("#start")).to_be_enabled()
        assert _cards_listed(page) == [1]  # 晚到的照列，它算的那一刻卡 1 還在用
        if pressed_at == "old_list":
            with page.expect_response(lambda reply: "/start?" in reply.url) as pressed:
                page.locator("#start").click()
            assert pressed.value.status == 409 and launcher.launched == []
            expect(page.locator("#repeat-ask")).to_contain_text("能用的卡剛變了，還沒開跑")
        else:
            _tick(page)
        expect(page.locator("#two-runs-line")).to_contain_text("、卡 2 從")
        assert _cards_listed(page) == [0, 1]
        page.locator("#repeat-all" if pressed_at == "old_list" else "#start").click()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        assert _cards_used(launcher) == [0, 1]
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


@pytest.mark.parametrize("first", ["service", "invalid", "ok"])
def test_one_edit_asks_once_however_slow_the_answer(browser: Browser, tmp_path: Path, first: str) -> None:
    """抓改一次欄位、卡也變一次，預覽慢到隔了好幾次更新才回來時，每 5 秒的更新又多送一筆一樣的，或第一筆回來了不採用、「開始」一直按不了。
    上一次預覽好好的、服務一時故障、欄位填錯，各一次。填錯停著也不一直重問。"""
    data_dir, launcher = _data(tmp_path), FlakyLauncher()
    held, asked = list[Route](), list[str]()
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#two-runs-line")).to_be_visible()
        _pause(page)
        cycle = page.evaluate("pollCycle")
        while page.evaluate("pollCycle") == cycle:  # 走到剛更新完：下一次更新在 5 秒後
            page.clock.run_for(50)
        page.wait_for_function("!polling")
        page.on("request", lambda request: asked.append(request.url) if request.url.endswith("/plan") else None)
        launcher.broken = first == "service"
        with page.expect_response(lambda reply: reply.url.endswith("/plan")) as failed:
            _asked_from_the_page(page, "#max-steps", "0" if first == "invalid" else "42")
        assert failed.value.ok is (first == "ok")
        launcher.broken = False
        expect(page.locator("#form-message")).to_have_text("") if first == "ok" else expect(page.locator("#form-message")).not_to_have_text("")
        page.clock.run_for(4400)
        page.route(f"**/schemes/{NAME}/plan", lambda route: held.append(route))
        launcher.active.add(ELSEWHERE)  # 卡 1 這時也被用了
        page.locator("#max-steps").fill("43")
        with page.expect_response(lambda reply: reply.url.endswith("/api/gradient/jobs")):
            page.clock.run_for(200)
        page.wait_for_function("!polling")
        page.clock.run_for(250)
        _until(page, lambda: held)
        for _ in range(3):  # 又更新了三次，還沒回來
            with page.expect_response(lambda reply: reply.url.endswith("/api/gradient/jobs")):
                _tick(page)
            page.wait_for_function("!polling")
        page.wait_for_timeout(300)
        assert len(held) == 1
        for route in held:  # 先放行再解除攔截（tests/test_browser_release_before_unroute.py）
            route.continue_()
        page.unroute(f"**/schemes/{NAME}/plan")
        expect(page.locator("#start")).to_be_enabled()
        assert _cards_listed(page) == [1]
        with page.expect_response(lambda reply: reply.url.endswith("/plan")):
            _asked_from_the_page(page, "#max-steps", "0")
        for _ in range(3):
            _tick(page)
            page.wait_for_function("!polling")
        assert len(asked) == 3  # 失敗一次、改好一次、又填錯一次
        watched.console_errors[:] = [text for text in watched.console_errors if "400" not in text and "503" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


def test_switching_the_card_or_the_scheme_sends_only_what_is_shown(browser: Browser, tmp_path: Path) -> None:
    """抓換卡、換方案之後新的預覽還沒回來就送得出去，或送出去的是上一張卡、上一份方案列的。指定了卡的內容不多一格。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    for folder in ("schemes", "designs"):
        source = data_dir / folder / f"{NAME}.json"
        text = source.read_text(encoding="utf-8")
        (data_dir / folder / "second.json").write_text(text.replace(f'"scheme_id":"{NAME}"', '"scheme_id":"second"'), encoding="utf-8")
    held = list[Route]()
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page, sent, start = watched.page, _start_bodies(watched.page), watched.page.locator("#start")
        expect(page.locator("#two-runs-line")).to_contain_text("、卡 2 從")
        _pause(page)
        page.route("**/schemes/*/plan", lambda route: held.append(route))

        def settle(cards: list[int] | None) -> None:
            """新的預覽還沒回來：按不了、送不出去；回來了才按得了。"""
            expect(start).to_be_disabled()
            page.evaluate("start()")
            page.clock.run_for(400)
            _until(page, lambda: held)
            expect(start).to_be_disabled()
            assert sent == before
            while held:
                held.pop().continue_()
            expect(start).to_be_enabled()
            if cards is not None:
                assert _cards_listed(page) == cards
        before: list[Record] = []
        page.locator("#run-options summary").click()
        page.select_option("#gpu-index", "1")
        settle(None)
        expect(page.locator("#two-runs-line")).to_be_hidden()
        page.select_option("#gpu-index", "auto")
        settle([0, 1])
        page.select_option("#gpu-index", "1")
        settle(None)
        start.click()
        expect(page.locator("#job-list tbody tr")).to_have_count(1)
        assert _cards_used(launcher) == [1] and sent[0]["gpu_index"] == 1 and not {"seen", "auto_cards"} & set(sent[0])
        before = list(sent)
        open_options(page)
        page.select_option("#scheme-pick", "second")
        settle([0])
        with page.expect_request(lambda request: "/schemes/second/start?" in request.url):
            start.click()
        open_records(page)
        expect(page.locator("#job-list tbody tr")).to_have_count(2)
        assert _cards_used(launcher) == [1, 0] and [run["card"] for run in cast(list[Record], sent[-1]["seen"])] == [0]
        _clean(page, watched.console_errors + watched.page_errors)


def test_nothing_is_sent_while_the_page_cannot_list_the_runs(browser: Browser, tmp_path: Path) -> None:
    """抓預覽沒說會開哪幾份（一時數不到卡）時照樣送出去、伺服器沒得比。讀到了再按就開。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()

    def unlisted(route: Route) -> None:
        body = cast(Record, route.fetch().json())
        body.pop("auto")
        route.fulfill(json=body)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page, sent = watched.page, _start_bodies(watched.page)
        expect(page.locator("#two-runs-line")).to_be_visible()
        _pause(page)
        page.route(f"**/schemes/{NAME}/plan", unlisted)
        _asked_from_the_page(page, "#max-steps", "43")
        expect(page.locator("#two-runs-line")).to_be_hidden()
        expect(page.locator("#start")).to_be_enabled()
        page.unroute(f"**/schemes/{NAME}/plan")
        page.locator("#start").click()
        expect(page.locator("#two-runs-line")).to_be_visible()
        expect(page.locator("#two-runs-line")).to_contain_text("、卡 2 從")
        expect(page.locator("#start-message")).to_have_text("會開的剛列出來，這次沒有開跑；看過再按一次")  # 列出來了就不說還讀不到
        assert sent == [] and launcher.launched == []
        page.locator("#start").click()
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        assert _cards_used(launcher) == [0, 1]
        _clean(page, watched.console_errors + watched.page_errors)


def _poll(page: Page) -> None:
    """推到下一次更新，等清單回來、該送的都送出去。"""
    with page.expect_response(lambda reply: reply.url.endswith("/api/gradient/jobs")):
        _tick(page)
    page.wait_for_function("!polling")
    page.wait_for_timeout(300)


def _built(page: Page, data_dir: Path, launcher: FakeLauncher) -> None:
    """替身建好，伺服器也處理完接續；畫面還沒更新。"""
    _place_surrogate(data_dir, _axis_scheme())
    _finish_build(data_dir, launcher, launcher.launched[0][0].rsplit("-", 1)[1], exit_code=EXIT_INSTALLED, verdict="installed")
    _until(page, lambda: json.loads((data_dir / "gradient" / "prepare.json").read_text(encoding="utf-8"))["state"] != "preparing")


def _searched(launcher: FakeLauncher) -> list[str]:
    """建替身之後開的搜尋，各在哪張卡。"""
    return [unit.rsplit("-", 1)[1] for unit, *_ in launcher.launched[1:]]


TAKEN = "能開的跟按下去時列的不一樣了，沒有開跑"


@pytest.mark.parametrize("case", ["card_taken", "uncounted", "smooth"])
def test_a_finished_build_asks_once_and_lists_what_opens_now(browser: Browser, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """抓建好那一輪更新送兩筆一樣的預覽、先回來的被丟掉；建替身的時候卡 1 被用了或一時數不到卡，建好自己開出畫面沒列過的，
    或停下來卻沒講原因、還列著舊的。照現在列的再按就開那幾份，不再建。``smooth`` 是順利接著開的控制組。"""
    monkeypatch.setattr(gradient_cards, "CARD_VIEW_S", 0.0)  # 畫面用的卡數每次現問，不沿用
    data_dir, launcher, counted, held = _data(tmp_path, surrogate=False), FakeLauncher(), list[int | None]([2]), list[Route]()
    with _serve(data_dir, launcher, lambda: counted[-1]) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#two-runs-line")).to_contain_text("、卡 2 從")
        _pause(page)
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_be_visible()
        if case == "card_taken":
            launcher.active.add(ELSEWHERE)
        elif case == "uncounted":
            counted.append(None)
        _built(page, data_dir, launcher)
        page.route(f"**/schemes/{NAME}/plan", lambda route: held.append(route))
        _poll(page)
        assert len(held) == 1
        for route in held:
            route.continue_()
        page.unroute(f"**/schemes/{NAME}/plan")
        page.wait_for_function("lastPreview.surrogate.found")  # 送的那一筆回來就用
        if case == "smooth":
            expect(page.locator("#start-message")).to_have_text("")
            expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
            assert _searched(launcher) == ["gpu0", "gpu1"]
            return _clean(page, watched.console_errors + watched.page_errors)
        expect(page.locator("#start-message")).to_contain_text(TAKEN if case == "card_taken" else "數不出這台有幾張顯卡")
        assert len(launcher.launched) == 1
        if case == "uncounted":
            expect(page.locator("#two-runs-line")).to_be_hidden()
            counted.append(2)
            _poll(page)
        expect(page.locator("#two-runs-line")).to_be_visible()  # 藏著的時候裡面還是舊的字
        expect(page.locator("#two-runs-line")).to_contain_text("卡 1 在用，只跑一份：卡 2 從" if case == "card_taken" else "、卡 2 從")
        expect(page.locator("#start-message")).to_contain_text("沒有開跑")  # 重列了，原因還在
        _shot(page, f"built-then-{case}")
        page.locator("#start").click()
        expect(page.locator("#job-list tbody tr")).to_have_count(1)
        assert _searched(launcher) == (["gpu1"] if case == "card_taken" else ["gpu0", "gpu1"])
        _clean(page, watched.console_errors + watched.page_errors)


@pytest.mark.parametrize("order", ["asked_while_building", "answered_before_the_list", "list_before_the_build"])
def test_the_question_asked_after_the_build_is_the_one_used(browser: Browser, tmp_path: Path, order: str) -> None:
    """抓拿建好之前送的預覽當建好之後的答案（畫面一直以為沒有替身）；或預覽先回來、清單先到時又多問一次、把先問的丟掉。"""
    data_dir, launcher = _data(tmp_path, surrogate=False), FakeLauncher()
    asked, held, lists = list[Route](), list[tuple[Route, APIResponse]](), list[Route]()

    def hold(route: Route) -> None:
        """答案在送出那一刻就算好，扣著不交。"""
        asked.append(route)
        held.append((route, route.fetch()))
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#two-runs-line")).to_contain_text("、卡 2 從")
        _pause(page)
        page.locator("#start").click()
        expect(page.locator("#prepare-progress")).to_be_visible()
        page.route(f"**/schemes/{NAME}/plan", hold)
        building = page.request.get(f"{url}/api/gradient/surrogates")
        if order == "asked_while_building":
            _asked_from_the_page(page, "#max-steps", "43")
            _until(page, lambda: held)
        launcher.active.add(ELSEWHERE)
        _built(page, data_dir, launcher)
        if order == "answered_before_the_list":
            page.route("**/api/gradient/jobs", lambda route: lists.append(route))
            _tick(page)
            _until(page, lambda: held and lists)
            held[0][0].fulfill(response=held[0][1])
            page.wait_for_function("lastPreview.surrogate.found")
            for route in lists:
                route.continue_()
            page.unroute("**/api/gradient/jobs")
            page.wait_for_function("!polling && activePrepare.state === 'stale'")
            page.wait_for_timeout(300)
        elif order == "list_before_the_build":  # 替身那一份清單早一步讀的，下一輪才看到建好，預覽還沒回來
            page.route("**/api/gradient/surrogates", lambda route: route.fulfill(response=building))
            _poll(page)
            page.unroute("**/api/gradient/surrogates")
            _poll(page)
        else:
            _poll(page)
        _until(page, lambda: len(held) == len(asked))
        assert [json.loads(answer.text())["surrogate"]["found"] for _, answer in held] == ([False, True] if order == "asked_while_building" else [True])
        if order != "answered_before_the_list":
            for route, answer in held:
                route.fulfill(response=answer)
        page.unroute(f"**/schemes/{NAME}/plan")
        page.wait_for_function("lastPreview.surrogate.found")
        expect(page.locator("#start-message")).to_contain_text(TAKEN)
        expect(page.locator("#start")).to_be_enabled()
        assert _cards_listed(page) == [1] and len(launcher.launched) == 1
        _clean(page, watched.console_errors + watched.page_errors)
