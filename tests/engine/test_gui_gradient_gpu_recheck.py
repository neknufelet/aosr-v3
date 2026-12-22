"""#2080 返工：指定了卡的動作（開始、要建替身的準備、接續、建完自動開跑）真正做之前都重新數一次卡。

以前網頁只在第一次用到時數一次、之後一直沿用，連「數不出來」都沿用：卡後來不見了照樣開跑、建替身或多記一步接續，
一開始數不到、後來好了也不能用。這裡每一題都是「先前的答案」跟「動作當下的答案」不同，核做的是當下那一份：
被拒就講是哪張卡，不開服務、不建替身、不多記一步、不改任何檔。

開服務那一層是假的（``FakeLauncher``），卡數由考卷交（:class:`Cards`），不叫 nvidia-smi。
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import cast

import pytest

from aosr.config.paths import config_path
from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui import gradient_cards
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare
from aosr.gui.surrogate_builds import SurrogateBuilds, SurrogateRequest
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data as _bare_data
from tests.engine.test_gui_gradient_jobs import NAME, _data, _finish, _folder, _place_surrogate
from tests.engine.test_gui_gradient_prepare import _finish_build, _wait_until

Record = dict[str, object]
Answer = tuple[int, ...] | int | None
# 卡不見了的兩種答案與要講的話：剩一張、數不出來。
GONE = pytest.mark.parametrize(("now", "message"), [(1, "沒有 1 號"), (None, "數不出這台有幾張顯卡")])


class Cards:
    """假的數卡：``answer`` 是現在的答案；``queue`` 有東西就先照順序回；``asked`` 記問了幾次。"""

    def __init__(self, answer: Answer, *queue: Answer) -> None:
        self.answer, self.queue, self.asked = answer, list(queue), 0

    def __call__(self) -> Answer:
        self.asked += 1
        return self.queue.pop(0) if self.queue else self.answer


def _jobs(data_dir: Path, launcher: FakeLauncher, cards: Cards) -> GradientJobs:
    return GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), gpu_cards=cards)


def _files(folder: Path) -> dict[str, str]:
    """資料夾裡每一個檔的雜湊（鎖檔不算：拿鎖就會出現，不是結果）。"""
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file() and path.suffix != ".lock"}


@GONE
def test_start_counts_again(tmp_path: Path, now: Answer, message: str) -> None:
    """抓開始照頁面打開時數的那一份放行：那時兩張、現在 1 號不在，要拒絕、什麼都不留。"""
    data_dir, launcher, cards = _data(tmp_path), FakeLauncher(), Cards(2)
    jobs = _jobs(data_dir, launcher, cards)
    assert jobs.listing()["gpu_cards"] == {"count": 2, "busy": [None, None]}
    before, cards.answer = _files(data_dir), now
    with pytest.raises(ActionRefused, match=message):
        jobs.start(NAME, GradientRequest(gpu_index=1))
    assert launcher.launched == [] and _files(data_dir) == before


def test_start_counts_once_more_right_before_opening(tmp_path: Path) -> None:
    """抓只在一開頭數：組計畫、等整台的開跑鎖這段時間卡不見了，輪到自己開的那一刻要再擋；還沒認領（``before_launch``）。"""
    data_dir, launcher, cards = _data(tmp_path), FakeLauncher(), Cards(1, 2)  # 開頭那次還在，之後就剩一張
    claimed: list[int] = []
    with pytest.raises(ActionRefused, match="沒有 1 號"):
        _jobs(data_dir, launcher, cards).start(NAME, GradientRequest(gpu_index=1), before_launch=lambda: claimed.append(1))
    assert launcher.launched == [] and claimed == []


@pytest.mark.parametrize("first", [None, 1])
def test_a_card_that_came_back_can_be_used(tmp_path: Path, first: Answer) -> None:
    """抓第一次數不出來（或少一張）就一直沿用到網頁重開：卡回來了，同一個網頁要能指定。"""
    data_dir, launcher, cards = _data(tmp_path), FakeLauncher(), Cards(first)
    jobs = _jobs(data_dir, launcher, cards)
    with pytest.raises(ActionRefused):
        jobs.start(NAME, GradientRequest(gpu_index=1))
    cards.answer = 2
    view = jobs.start(NAME, GradientRequest(gpu_index=1))
    assert [unit for unit, _, _, _ in launcher.launched] == [f"aosr-gradient-{view['job_id']}-0-gpu1"]
    assert "gpu_cards" in jobs.listing()  # 動作時問到的新答案，畫面馬上看得到


@GONE
def test_prepare_does_not_build_for_a_card_that_is_gone(tmp_path: Path, now: Answer, message: str) -> None:
    """抓替身建了一兩個小時才發現卡不在：缺替身的方案指定 1 號卡，當下不在就先拒絕、不開建替身。"""
    data_dir, launcher, cards = _bare_data(tmp_path, surrogate=False), FakeLauncher(), Cards(2)
    jobs = _jobs(data_dir, launcher, cards)
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)
    try:
        prepare.listing()
        before, cards.answer = _files(data_dir), now
        with pytest.raises(ActionRefused, match=message):
            prepare.start(NAME, GradientRequest(gpu_index=1))
        assert launcher.launched == [] and _files(data_dir) == before
        assert prepare.status()["prepare"] is None
    finally:
        prepare.close()


@GONE
def test_a_build_with_a_card_counts_right_before_opening(tmp_path: Path, now: Answer, message: str) -> None:
    """抓只有「準備」那個入口核、真的開建替身的那一層不核：建好要接著在 1 號卡開搜尋的，開建之前也要在。"""
    data_dir, launcher, cards = _bare_data(tmp_path, surrogate=False), FakeLauncher(), Cards(now)
    builds = SurrogateBuilds(_jobs(data_dir, launcher, cards))
    before = _files(data_dir)
    with pytest.raises(ActionRefused, match=message):
        builds.start(NAME, SurrogateRequest(search=GradientRequest(gpu_index=1)))
    assert launcher.launched == [] and _files(data_dir) == before


@GONE
def test_the_automatic_start_after_a_build_counts_again(tmp_path: Path, now: Answer, message: str) -> None:
    """抓建替身這段時間卡不見了，建完照樣自動開跑；或沒開卻講成「方案改過」。卡回來後人再按一次就能開。"""
    data_dir, launcher, cards = _bare_data(tmp_path, surrogate=False), FakeLauncher(), Cards(2)
    jobs = _jobs(data_dir, launcher, cards)
    prepare = GradientPrepare(jobs, SurrogateBuilds(jobs), poll_interval=0.05)

    def view() -> Record:
        return cast(Record, prepare.status()["prepare"])
    try:
        build = cast(Record, prepare.start(NAME, GradientRequest(gpu_index=1))["build"])
        cards.answer = now
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, str(build["build_id"]), exit_code=EXIT_INSTALLED, verdict="installed")
        _wait_until(lambda: view()["state"] != "preparing")
        assert len(launcher.launched) == 1, launcher.launched[-1][0]  # 只有建替身那一件
        assert view()["state"] == "failed" and view()["job_id"] is None
        assert message in str(view()["message"]) and "改過" not in str(view()["message"])
        cards.answer = 2
        prepare.start(NAME, GradientRequest(gpu_index=1))
        assert launcher.launched[-1][0].endswith("-0-gpu1")
    finally:
        prepare.close()


@GONE
@pytest.mark.parametrize("reopened", [False, True])
def test_resume_does_not_add_a_step_for_a_card_that_is_gone(tmp_path: Path, now: Answer, message: str, reopened: bool) -> None:
    """抓接續沒核卡：原卡不在還是多記一步、開服務、說「搜尋中」，到命令列才失敗。網頁中途重開過也一樣。"""
    data_dir, launcher, cards = _data(tmp_path), FakeLauncher(), Cards(2)
    jobs = _jobs(data_dir, launcher, cards)
    first = jobs.start(NAME, GradientRequest(gpu_index=1))
    _folder(data_dir, first)
    _finish(data_dir, launcher, first, 3)
    if reopened:
        jobs = _jobs(data_dir, launcher, cards)
    before, cards.answer = _files(data_dir), now
    with pytest.raises(ActionRefused, match=message):
        jobs.resume(str(first["job_id"]))
    assert len(launcher.launched) == 1 and _files(data_dir) == before
    assert jobs.get(str(first["job_id"]))["state"] == "stopped"
    cards.answer = 2  # 卡回來了：照原卡接續
    jobs.resume(str(first["job_id"]))
    assert launcher.launched[-1][0] == f"aosr-gradient-{first['job_id']}-1-gpu1"


def test_a_missing_number_in_the_middle(tmp_path: Path) -> None:
    """抓拿張數當編號：只剩 0、2 號時 1 號不能開、2 號能開；畫面的選項照張數排，這時不出現選卡那一格。"""
    data_dir, launcher = _data(tmp_path), FakeLauncher()
    jobs = _jobs(data_dir, launcher, Cards((0, 2)))
    assert "gpu_cards" not in jobs.listing()
    with pytest.raises(ActionRefused, match="沒有 1 號"):
        jobs.start(NAME, GradientRequest(gpu_index=1))
    jobs.start(NAME, GradientRequest(gpu_index=2))
    assert launcher.launched[-1][0].endswith("-gpu2")


@pytest.mark.parametrize("first", [2, None])
def test_polling_does_not_ask_every_time_but_does_not_keep_it_forever(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     first: Answer) -> None:
    """抓兩頭：每次輪詢都叫一次 nvidia-smi，或（連問不到都）永遠沿用第一次的答案。"""
    data_dir, cards = _data(tmp_path), Cards(first)
    jobs = _jobs(data_dir, FakeLauncher(), cards)
    for _ in range(10):
        assert ("gpu_cards" in jobs.listing()) == (first == 2)
        jobs.preview(NAME, GradientRequest())
    assert cards.asked == 1
    cards.answer = 1 if first == 2 else 2
    monkeypatch.setattr(gradient_cards, "CARD_VIEW_S", 0.0, raising=False)  # 到期
    assert ("gpu_cards" in jobs.listing()) == (first is None)


def test_no_card_never_asks(tmp_path: Path) -> None:
    """控制組：沒指定卡的開始、接續、建替身不問卡數，數不出來也照開。"""
    data_dir, launcher, cards = _data(tmp_path / "ready"), FakeLauncher(), Cards(None)
    jobs = _jobs(data_dir, launcher, cards)
    first = jobs.start(NAME, GradientRequest())
    _folder(data_dir, first)
    _finish(data_dir, launcher, first, 3)
    resumed = jobs.resume(str(first["job_id"]))
    _finish(data_dir, launcher, resumed, 3)
    bare = _bare_data(tmp_path / "bare", surrogate=False)
    SurrogateBuilds(_jobs(bare, launcher, cards)).start(NAME, SurrogateRequest(search=GradientRequest()))
    assert len(launcher.launched) == 3 and cards.asked == 0
