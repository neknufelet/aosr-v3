"""真瀏覽器考挑材料頁的「按一次、兩張卡各跑一份」（#2081）：並排的兩份、跑完標較好、同樣的跑過先問、一份開不起來、單卡照舊。

開服務那一層與卡數是假的，不碰顯卡；搜尋不真的跑，進度與分數由考卷寫進狀態檔。截圖存 ``AOSR_SHOTS``（有給才存）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, Request, expect

from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui.gradient_plan import GradientRequest
from aosr.physics.fem_reduced_store import manifest_path
from aosr.gui.surrogate_slots import surrogate_path
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_browser import _open, browser as browser
from tests.engine.test_gui_gradient_browser import _axis_scheme, _clean, _data, _shot, _tick
from tests.engine.test_gui_gradient_card_reminders_browser import _jobs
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
        expect(page.locator("#repeat-new")).to_have_count(0)
        page.locator("#repeat-all").click()
        expect(page.locator("#job-list tbody tr")).to_have_count(2)
        assert len(launcher.launched) == 2 and not any("auto_cards" in body or "gpu_index" in body for body in sent)
        watched.console_errors[:] = [text for text in watched.console_errors if "409" not in text]
        _clean(page, watched.console_errors + watched.page_errors)
