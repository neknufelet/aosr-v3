"""真瀏覽器考挑材料頁的「按一次、兩張卡各跑一份」（#2081）：並排的兩份、跑完標較好、同樣的跑過先問、一份開不起來、單卡照舊。

開服務那一層與卡數是假的，不碰顯卡；搜尋不真的跑，進度與分數由考卷寫進狀態檔。截圖存 ``AOSR_SHOTS``（有給才存）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Page, Request, Route, expect

from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_jobs import LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from aosr.physics.fem_reduced_store import manifest_path
from aosr.gui.surrogate_slots import surrogate_path
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import REFUSED, _axis_scheme, _clean, _data, _shot, _tick
from tests.engine.test_gui_gradient_card_reminders_browser import FlakyLauncher, _jobs
from tests.engine.test_gui_gradient_gpu_cards_browser import _serve
from tests.engine.test_gui_gradient_jobs import NAME, STATUS, _finish
from tests.engine.test_gui_gradient_two_starts import DIGEST, PickyLauncher, Record, _cards_used, _done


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
        expect(page.locator("#job-title")).to_be_in_viewport()
        cards.nth(0).locator("[data-action=open]").click()
        expect(page.locator("#job-title")).to_contain_text("卡 1，")
        cards.nth(1).locator("[data-action=stop]").click()
        expect(page.locator("#pair-message")).to_contain_text("已送出停止")
        expect(cards.nth(1)).to_contain_text("停止中")
        expect(cards.nth(0)).to_contain_text("搜尋中")
        assert (tmp_path / "data" / "gradient" / str(second["job_id"]) / "root" / ("f" * 32) / folder_files.STOP_FILE).is_file()
        assert not (tmp_path / "data" / "gradient" / str(first["job_id"]) / "root" / ("f" * 32) / folder_files.STOP_FILE).exists()
        _finish(data_dir, launcher, second, EXIT_STOPPED)
        _tick(page)
        cards.nth(1).locator("[data-action=resume]").click()  # 停掉的那份在原來那張卡接續，另一份照跑
        expect(page.locator("#pair-message")).to_contain_text("接續了")
        assert launcher.launched[-1][0] == f"aosr-gradient-{second['job_id']}-1-gpu1"
        _clean(page, watched.console_errors + watched.page_errors)


@pytest.mark.parametrize(("values", "better"), [((3.4021, 3.3127), 1), ((3.1, 3.3127), 0), ((3.2, 3.2), None)])
def test_when_both_finish_the_lower_score_is_marked(browser: Browser, tmp_path: Path, values: tuple[float, float], better: int | None) -> None:
    """抓標錯邊（分數越低越好）、只跑完一份就標、或分數一樣還硬標一個；終點照舊整機一次一件。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest(), auto=True)
    first, second = _by_card(data_dir, launcher)
    _done(data_dir, launcher, first, values[0])
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={view['job_id']}", fake_clock=True) as watched:
        page = watched.page
        cards = page.locator("#pair-cards .pair-card")
        expect(cards.nth(0)).to_contain_text("搜尋做完了")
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
        expect(page.locator("#pair-message")).to_contain_text("終點開跑了")
        assert launcher.launched[-1][0] == f"aosr-gradient-{first['job_id']}-1"
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)


def test_the_same_search_asks_before_running_again(browser: Browser, tmp_path: Path) -> None:
    """抓同樣的跑完再按一次就默默重跑；兩份裡只跑過一份時，能只跑沒跑過的那份，兩份併成同一次。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    _known(data_dir)
    _done(data_dir, launcher, _jobs(data_dir, launcher).start(NAME, GradientRequest(gpu_index=0)), 3.4)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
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
        expect(page.locator("#two-runs-line")).to_contain_text("卡 1 正在跑另一個起點，只跑一份：卡 2 從")
        _shot(page, "one-not-opened")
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
        expect(page.locator("#job-list")).to_contain_text("開跑前核對中")
        expect(page.locator("#pair-block")).to_be_hidden()
        expect(page.locator("#two-runs-line")).to_be_hidden()
        expect(page.locator("#job-stop")).to_be_visible()
        assert "卡 1" not in page.locator("body").inner_text()
        _shot(page, "one-card")
        (view,) = _by_card(data_dir, launcher)
        _done(data_dir, launcher, view)
        _tick(page)
        page.locator("#start").click()
        expect(page.locator("#repeat-ask")).to_contain_text("這一份跑過了，再跑會得到一樣的結果")
        expect(page.locator("#repeat-ask")).not_to_contain_text("null")
        expect(page.locator("#repeat-new")).to_have_count(0)
        page.locator("#repeat-all").click()
        expect(page.locator("#job-list tbody tr")).to_have_count(2)
        assert len(launcher.launched) == 2 and not any("auto_cards" in body or "gpu_index" in body for body in sent)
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
    old = _jobs(data_dir, launcher).start(NAME, GradientRequest(gpu_index=card))
    _done(data_dir, launcher, old, 3.1)
    path = data_dir / "gradient" / str(old["job_id"]) / "job.json"
    kept = {key: value for key, value in json.loads(path.read_text(encoding="utf-8")).items() if key not in ("start_from", "started_with")}
    path.write_text(json.dumps(kept), encoding="utf-8")
    fresh = _jobs(data_dir, launcher).start(NAME, GradientRequest(), auto=True, repeat="new")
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
        expect(page.locator("#job-list tbody")).to_contain_text("卡未指定：搜尋做完了" if card is None else "卡 2：搜尋做完了")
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
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest(), auto=True)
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
    _jobs(data_dir, launcher).start(NAME, GradientRequest(), auto=True)
    first, second = _by_card(data_dir, launcher)
    _done(data_dir, launcher, second, 3.1)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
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
        page.locator("#start").click()
        cards = page.locator("#pair-cards .pair-card")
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
        page.locator("#scheme-pick").focus()
        _tick(page)
        expect(page.locator("#scheme-pick")).to_be_focused()  # 人已經移到別處：不搶回來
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
    first = _jobs(data_dir, launcher).start(NAME, GradientRequest(gpu_index=0))
    _done(data_dir, launcher, first, 3.1)
    launcher.refuse.add(0)
    with pytest.raises(LaunchFailed):
        _jobs(data_dir, launcher).start(NAME, GradientRequest(), auto=True, repeat="new")
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={first['job_id']}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#pair-cards h3")).to_have_text(["卡 1", "卡 1"])
        _tab_to(page, ".pair-card.missing summary")
        page.keyboard.press("Enter")
        _tick(page)
        _press_reason(page, open_=False)
        launcher.refuse.clear()
        _jobs(data_dir, launcher).start(NAME, GradientRequest(), auto=True, repeat="new")  # 別的分頁補開
        _tick(page)
        expect(page.locator(".pair-card.missing")).to_have_count(0)
        expect(page.locator("#pair-cards .pair-card").nth(1).locator("[data-action=open]")).to_be_focused()
        _clean(page, watched.console_errors + watched.page_errors)


@pytest.mark.parametrize("chosen", ["first", "second"])
def test_the_keyboard_follows_a_run_that_turns_out_not_started(browser: Browser, tmp_path: Path, chosen: str) -> None:
    """第 2 輪 R6：焦點在「一時查不到」那一份，查明是沒開起來：抓焦點掉回頁首，或看著它的細節時整塊並排不見。"""
    data_dir, launcher = _data(tmp_path), PickyLauncher(late=[1])
    _jobs(data_dir, launcher).start(NAME, GradientRequest(), auto=True)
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
    view = _jobs(data_dir, launcher).start(NAME, GradientRequest(), auto=True)
    first, second = _by_card(data_dir, launcher)
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}&job={view['job_id']}", fake_clock=True) as watched:
        page = watched.page
        expect(page.locator("#pair-cards .pair-card")).to_have_count(2)
        launcher.late.add(1)
        _tick(page)
        rows = page.locator("#job-list tbody tr")
        expect(rows).to_have_count(1)
        expect(rows).to_contain_text("卡 1：開跑前核對中")
        expect(rows).to_contain_text("卡 2：一時查不到有沒有在跑")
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
    group = jobs.start(NAME, GradientRequest(max_steps=steps), auto=True)["group"]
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
        page.locator(f"#job-list tr[data-job='{other}'] button").click()
        stop_other = page.locator(f".pair-card[data-job='{other}'] [data-action=stop]")
        expect(stop_other).to_be_visible()
        page.clock.run_for(15_000)
        told = [page.locator("#pair-message").inner_text()]  # 等太久的那一句也是舊的那一次的
        assert len(held) == 1
        page.on("request", lambda request: again.append(request.url) if request.url.endswith("/stop") else None)
        held[0].continue_()
        expect(page.locator("#job-list")).to_contain_text("停止中")  # 回覆到了，並排與清單都重畫過
        expect(stop_other).to_be_enabled()
        told.append(page.locator("#pair-message").inner_text())
        page.keyboard.press("Enter")
        _tick(page)
        expect(stop_other).to_be_enabled()
        asked = {job_id: jobs._job(job_id).steps[-1].stop_requested for job_id in (other, mine)}
        assert (again, asked) == ([], {other: False, mine: True}) and told == ["", ""]
        _clean(page, watched.console_errors + watched.page_errors)


def _still_waiting(page: Page) -> None:
    """新的預覽還沒成功：每 5 秒的更新過後也一樣，「開始」不能按、送不出去，畫面不講舊的那一份。"""
    for _ in range(2):
        expect(page.locator("#start")).to_be_disabled()
        expect(page.locator("#two-runs-line")).not_to_contain_text("只跑一份")
        expect(page.locator("#start-message")).not_to_contain_text("已重新預覽")
        page.evaluate("start()")
        with page.expect_response(lambda reply: reply.url.endswith("/api/gradient/jobs")):
            _tick(page)
        expect(page.locator("#job-list")).to_contain_text("要重建替身")  # 這次更新已經畫上去了


@pytest.mark.parametrize("answer", ["slow", "failed", "ok"])
def test_start_waits_until_the_new_preview_is_in(browser: Browser, tmp_path: Path, answer: str) -> None:
    """抓確認只跑一份之後要重建、請人重看，新的預覽還沒回來或失敗時，畫面還寫只跑一份、「開始」已經能按（按下去開兩份）。
    失敗了照實講，查得到之後自己再預覽一次。``ok`` 是控制組：順利時照舊看過再按。"""
    data_dir, launcher = _data(tmp_path), FlakyLauncher()
    _known(data_dir)
    jobs = _jobs(data_dir, launcher)
    _done(data_dir, launcher, jobs.start(NAME, GradientRequest(gpu_index=0)), 3.1)
    other = jobs.start(NAME, GradientRequest(gpu_index=1, max_steps=41))
    holding, held, sent = [False], list[Route](), list[str]()
    with _serve(data_dir, launcher, 2) as url, _open(browser, f"{url}/gradient?scheme={NAME}", fake_clock=True) as watched:
        page = watched.page
        page.route(f"**/schemes/{NAME}/plan", lambda route: held.append(route) if holding[0] else route.continue_())
        page.on("request", lambda request: sent.append(request.url) if "/start?" in request.url else None)
        start, line, message = page.locator("#start"), page.locator("#two-runs-line"), page.locator("#start-message")
        page.clock.pause_at(page.evaluate("Date.now()") + 1000)  # 每 5 秒的更新由考卷推
        start.click()
        expect(page.locator("#repeat-new")).to_be_visible()
        expect(line).to_contain_text("只跑一份")
        # 卡 2 那一份這一刻回報替身不能用：要重建，卡也空出來了
        (data_dir / "gradient" / str(other["job_id"]) / "steps" / "0.log").write_text(REFUSED + "\n", encoding="utf-8")
        _finish(data_dir, launcher, other, 1)
        holding[0] = answer == "slow"
        launcher.broken = answer == "failed"
        page.locator("#repeat-new").click()
        expect(message).to_contain_text("替身要重建，這次沒有開跑")
        if answer != "ok":
            _still_waiting(page)
            expect(line).to_contain_text("正在重新預覽" if answer == "slow" else "沒有重新預覽成功，先不能開始；會自動再試")
            _shot(page, f"preview-{answer}")
            assert len(sent) == 2 and len(launcher.launched) == 2
            assert answer == "failed" or len(held) == 1  # 還沒回來就不再送一次，不然慢的時候永遠等不到
        if answer == "failed":
            launcher.broken = False
            _tick(page)
        elif answer == "slow":
            holding[0] = False
            held[0].continue_()
        expect(line).to_contain_text("卡 1 從")
        expect(line).to_contain_text("、卡 2 從")
        expect(start).to_be_enabled()
        if answer != "failed":
            expect(message).to_contain_text("已重新預覽，看過再按一次")
        start.click()
        expect(page.locator("#prepare-progress")).to_be_visible()
        assert len(launcher.launched) == 3 and "surrogate" in launcher.launched[2][0]
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text and "503" not in text]
        _clean(page, watched.console_errors + watched.page_errors)
