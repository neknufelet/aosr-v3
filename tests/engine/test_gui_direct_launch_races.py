"""開服務那一刻的先後（直解，#2095、#2097、#2216）：開不起來、沒回應、晚一點才起來，都不准同一張卡兩份一起搜尋、不准猜、不准擋死。

開服務那一層是假的（``DirectRaces``），先後由考卷排；晚到的服務真的走包一層的執行入口，所以數得出真的進到搜尋的有幾份。
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient.cli import EXIT_STOPPED
from aosr.gui import gradient_direct, gradient_launch
from aosr.gui.gradient_cards import UNCOUNTED_TEXT
from aosr.gui.gradient_exec import StepExit
from aosr.gui.gradient_jobs import GradientJobs, JobBusy, LaunchFailed, SystemdLauncher
from aosr.gui.gradient_records import GradientJob, write_snapshot_atomic
from tests.engine._direct_gui_cases import (
    DirectRaces, _direct_data, _direct_ended, _direct_folder, _direct_jobs, _direct_open, _direct_press, _direct_searched, _direct_serve,
    _flags, _refused,
)
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import Record

TIMED_OUT = "啟動服務逾時，沒有回應"


def _views(jobs: GradientJobs) -> list[Record]:
    return cast(list[Record], jobs.listing()["jobs"])


def _saved(jobs: GradientJobs, job_id: str) -> GradientJob:
    return GradientJob.model_validate_json((jobs.root / job_id / "job.json").read_bytes())


def _folders(jobs: GradientJobs) -> set[str]:
    return {path.name for path in jobs.root.iterdir()}


def _files(jobs: GradientJobs) -> dict[str, bytes]:
    return {str(path.relative_to(jobs.root)): path.read_bytes() for path in jobs.root.rglob("*") if path.is_file()}


def _job_of(unit: str) -> str:
    return unit.split("-")[2]


def _one_pair(jobs: GradientJobs, launcher: DirectRaces) -> None:
    """補開之後該有的樣子：清單上就兩份、兩張卡、兩種起點都在跑，同一次，也不再講沒開起來。"""
    views = _views(jobs)
    assert len(views) == 2 and len({view["group"] for view in views}) == 1
    assert {str(cast(list[Record], view["steps"])[0]["unit"]) for view in views} == launcher.active
    assert sorted(unit[-5:] for unit in launcher.active) == ["-gpu0", "-gpu1"]
    first, second = (view["start_from"] for view in views)
    assert first != second and not any("not_opened" in view for view in views)


# ---- 開服務丟錯：開跑、接續、終點走同一套判斷 ----

@pytest.mark.parametrize("action", ["start", "resume", "endpoint"])
@pytest.mark.parametrize("edge", ["refused", "gone", "came up", "unreadable", "unreadable later", "already written"])
def test_a_launch_error_is_judged_the_same_way_on_every_path(tmp_path: Path, action: str, edge: str) -> None:
    """明確失敗就算失敗、不再問；逾時才查離開碼與服務：起來了就是在跑，查明不在記成失敗，查不動就只回白話（503）、不寫也不蓋離開碼檔。"""
    launcher, asked = DirectRaces(), list[str]()
    with _direct_serve(_direct_data(tmp_path), launcher) as page:
        job_id, index = "", 0
        if action != "start":
            job_id, index = page.opened(), 1
            _direct_folder(page.data_dir, job_id)
            _direct_ended(page.jobs, launcher, job_id, EXIT_STOPPED if action == "resume" else 0)
        shown, real = page.shown() if action == "start" else {}, GradientJobs._exit
        wrapped = StepExit(exit_code=0, error=None, finished_at=1.0).model_dump_json()

        def record_of(unit: str) -> Path:
            return page.data_dir / "gradient" / _job_of(unit) / "steps" / f"{index}.exit.json"

        def reads(jobs: GradientJobs, job: str, step: int) -> StepExit | None:
            """這一步的離開碼檔：逾時之後查不動（權限、磁碟），``unreadable later`` 是第二次查才查不動。"""
            if launcher.units and step == index and job == _job_of(launcher.units[-1]):
                asked.append("exit")
                if edge in ("unreadable", "already written") or (edge == "unreadable later" and asked.count("exit") == 2):
                    raise PermissionError("離開碼檔讀不到")
            return real(jobs, job, step)

        def timed_out(unit: str) -> None:
            if edge == "came up":
                launcher.active.add(unit)
            elif edge == "already written":  # 包裝行程自己寫好了，只是這一刻讀不了
                record_of(unit).write_text(wrapped, encoding="utf-8")

        launcher.timed_out = timed_out
        launcher.endings = {f"-{index}": "refused" if edge == "refused" else "gone"}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(GradientJobs, "_exit", reads)
            launcher.asked = lambda unit: asked.append("service") if launcher.units and unit == launcher.units[-1] else None
            if action != "start":
                launcher.sent.clear()
            answer = page.start(shown) if action == "start" else page.act(job_id, action)
        launcher.asked = lambda unit: None
        record = record_of(launcher.units[-1])
        if edge == "came up":
            assert answer.status_code == 200 and asked[:2] == ["exit", "service"], answer.text
            assert cast(list[Record], page.view(_job_of(launcher.units[-1]))["steps"])[-1]["state"] == "running" and not record.exists()
            return
        said = _refused(answer, 503, "service_unavailable")
        assert ("考卷" if edge == "refused" else "逾時") in said and "aosr-" not in said and str(tmp_path) not in said
        assert asked == ([] if edge == "refused" else ["exit", "service", "exit"])
        if edge in ("refused", "gone"):
            kept = StepExit.model_validate_json(record.read_bytes())
            assert kept.exit_code is None and kept.error == (TIMED_OUT if edge == "gone" else "服務開不起來：考卷")
        else:
            assert (record.read_text(encoding="utf-8") if record.exists() else None) == (wrapped if edge == "already written" else None)


@pytest.mark.parametrize("came_up", [True, False])
def test_the_real_launch_layer_timing_out(tmp_path: Path, came_up: bool) -> None:
    """真的那一層下的指令逾時：服務其實起來了就是這一跑，看得到、停得掉、再按不多開；查明沒起來回白話，不漏命令列、路徑、服務名。"""
    active, stopped, opened = set[str](), list[str](), list[str]()

    def run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        code, out = 0, ""
        if command[0] == "systemd-run":
            opened.append(next(word.removeprefix("--unit=") for word in command if word.startswith("--unit=")))
            if came_up:
                active.add(opened[-1])
            raise subprocess.TimeoutExpired(cmd=list(command), timeout=30)
        if "is-active" in command:
            code, out = (0, "active\n") if command[-1] in active else (3, "inactive\n")
        elif "list-units" in command:
            out = "\n".join(f"{unit}.service loaded active running 考卷" for unit in sorted(active))
        elif "stop" in command:
            stopped.append(command[-1])
        return subprocess.CompletedProcess(list(command), code, stdout=out, stderr="")

    lock_dir = tmp_path / "run"
    lock_dir.mkdir()
    with _direct_serve(_direct_data(tmp_path), cast(FakeLauncher, SystemdLauncher(run=run, lock_dir=lock_dir))) as page:
        shown = page.shown()
        answer = page.start(shown)
        if not came_up:
            said = _refused(answer, 503, "service_unavailable")
            assert said == TIMED_OUT and not re.search(r"[A-Za-z]", said)
            job_id, = page.job_ids()
            assert page.view(job_id)["state"] == "failed"
            return
        assert answer.status_code == 200, answer.text
        job_id = str(answer.json()["job_id"])
        assert page.view(job_id)["state"] == "checking" and cast(Record, page.view(job_id)["actions"])["stop"] is True
        assert page.start(shown).json()["job_id"] == job_id and len(opened) == 1
        assert page.act(job_id, "stop").status_code == 200 and stopped == opened


@pytest.mark.parametrize("card", [None, 0])
def test_only_a_pair_writes_that_its_launch_went_unanswered(tmp_path: Path, card: int | None) -> None:
    """單獨一份逾時的離開紀錄不多一格；同一次兩份的才記「沒回應」。少了那一格的舊檔照樣讀得到，當成沒開起來。"""
    launcher = DirectRaces(**{"0" if card is None else "gpu0": "gone"})
    jobs = _direct_jobs(_direct_data(tmp_path / "one"), launcher, 2 if card == 0 else None)
    with pytest.raises(LaunchFailed, match="逾時"):
        _direct_press(jobs, card=card)
    alone = json.loads(next(jobs.root.rglob("0.exit.json")).read_text(encoding="utf-8"))
    assert set(alone) == {"exit_code", "error", "signals", "finished_at"} and alone["exit_code"] is None
    launcher = DirectRaces(gpu1="gone")
    jobs = _direct_jobs(_direct_data(tmp_path / "pair"), launcher, 2)
    _direct_press(jobs)
    record = jobs.root / _job_of(launcher.units[1]) / "steps" / "0.exit.json"
    assert json.loads(record.read_text(encoding="utf-8"))["unanswered"] is True
    record.write_text(json.dumps(alone), encoding="utf-8")
    assert jobs.get(_job_of(launcher.units[1]))["state"] == "failed"


# ---- 逾時的那一份晚一點才起來 ----

@contextmanager
def _cannot_revoke(launcher: DirectRaces, error: BaseException) -> Iterator[None]:
    """第一個送出去的那一份撤銷不掉（寫不進去，或網頁剛好在這一刻中斷）；別份照常。"""
    real = gradient_launch.revoke

    def fail(permit: Path) -> bool:
        if launcher.units and permit.name == launcher.units[0]:
            raise error
        return real(permit)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gradient_launch, "revoke", fail)
        yield


@pytest.mark.parametrize("arrives", ["as-the-second-opens", "after-the-second"])
@pytest.mark.parametrize(("what", "tail"), [("start", "0"), ("start-card", "gpu0"), ("pair", "gpu1"), ("resume", "1")])
def test_a_launch_that_timed_out_never_searches_beside_the_second(tmp_path: Path, what: str, tail: str, arrives: str) -> None:
    """逾時、查到不在、再按一次之後第一份才起來：不管晚到哪一刻，只有後來開的那一份進到搜尋；工作資料夾一律不刪。"""
    launcher = DirectRaces()
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2 if what in ("start-card", "pair") else None)
    job_id = ""
    if what == "resume":
        job_id = _direct_press(jobs)
        _direct_folder(jobs.data_dir, job_id)
        _direct_ended(jobs, launcher, job_id, EXIT_STOPPED)

    def press() -> None:
        if what == "resume":
            jobs.resume(job_id)
        else:
            _direct_press(jobs, card=0 if what == "start-card" else None)

    launcher.endings = {f"-{tail}": "gone"}
    if what == "pair":  # 卡 1 那一份開成、卡 2 那一份逾時：整次不算失敗
        press()
    else:
        with pytest.raises(LaunchFailed, match="逾時"):
            press()
    late, kept = launcher.units[-1], _folders(jobs)
    launcher.settle()
    if arrives == "as-the-second-opens":
        launcher.opening = lambda: launcher.enters(late)
    press()
    second = launcher.units[-1]
    if arrives == "after-the-second":
        launcher.enters(late)
    launcher.enters(second)
    assert launcher.released() == [second] != [late] and late not in launcher.active and kept <= _folders(jobs)


@pytest.mark.parametrize(("trouble", "page"), [("cannot-revoke", "same-folder"), ("cannot-revoke", "other-folder"),
                                               ("cannot-ask", "same-folder"), ("page-died", "other-folder")])
def test_nothing_opens_on_that_card_until_the_late_one_is_settled(tmp_path: Path, trouble: str, page: str) -> None:
    """撤銷不掉、查不出在不在的時候，同一個與另一個工作資料夾的網頁都不准開新的（選哪張卡都一樣），別張卡停下的可以接續；
    撤得掉了就開，晚到的自己退出。"""
    launcher = DirectRaces()
    first = _direct_jobs(_direct_data(tmp_path / "first"), launcher, 2)
    other = first if page == "same-folder" else _direct_jobs(_direct_data(tmp_path / "second"), launcher, 2)
    paused = _direct_press(other, card=1)
    _direct_folder(other.data_dir, paused)
    _direct_ended(other, launcher, paused, EXIT_STOPPED)
    launcher.sent.clear()
    launcher.endings = {"-gpu0": "gone"}
    with _cannot_revoke(launcher, KeyboardInterrupt() if trouble == "page-died" else PermissionError("寫不進去")):
        with pytest.raises((LaunchFailed, KeyboardInterrupt)):
            _direct_press(first, card=0)
        launcher.settle()
        launcher.down = trouble == "cannot-ask"
        if trouble != "page-died":
            for presser, card in ((other, 0), (first, 0), (first, 1)):
                with pytest.raises(LaunchFailed, match="先不能再開" if trouble == "cannot-revoke" else "沒有回應"):
                    _direct_press(presser, card=card, max_steps=9)
        assert len(launcher.units) == 1
        if trouble == "cannot-revoke":
            other.resume(paused)
    launcher.down = False
    late, kept = launcher.units[0], _folders(first)
    _direct_press(other, card=0)
    assert launcher.together() == launcher.units[:0:-1] and late not in launcher.active and kept <= _folders(first)


@pytest.mark.parametrize("page", ["same-folder", "other-folder"])
@pytest.mark.parametrize("then", ["rebooted", "folder-gone", "ended-long-ago"])
def test_a_card_is_never_blocked_for_good(tmp_path: Path, then: str, page: str) -> None:
    """重開過機（執行期資料夾清空、服務都不在）、那份工作整個搬走、或早就結束但沒留離開碼：那張卡都要能再開。"""
    launcher = DirectRaces() if then == "ended-long-ago" else DirectRaces(gpu0="gone")
    first = _direct_jobs(_direct_data(tmp_path / "first"), launcher, 2)
    other = first if page == "same-folder" else _direct_jobs(_direct_data(tmp_path / "second"), launcher, 2)
    if then == "ended-long-ago":
        _direct_press(first, card=0)
        launcher.active.clear()
    else:
        with _cannot_revoke(launcher, PermissionError("寫不進去")), pytest.raises(LaunchFailed):
            _direct_press(first, card=0)
        launcher.settle()
        if then == "rebooted":
            shutil.rmtree(launcher.permits())
        else:
            (first.root / _job_of(launcher.units[0])).rename(tmp_path / "moved-away")
    _direct_press(other, card=0)
    assert len(launcher.units) == 2 and launcher.units[1] in launcher.active


def test_a_run_that_was_just_sent_is_not_revoked_by_the_next_press(tmp_path: Path) -> None:
    """正常送出、服務在了、還沒拿走准跑記號的那一份，別人再按（同一張卡、另一張卡、自動）都撤銷不掉：兩張卡各一份都真的進到搜尋。"""
    launcher = DirectRaces()
    first, second = (_direct_jobs(_direct_data(tmp_path / name), launcher, 2) for name in ("first", "second"))
    _direct_press(first, card=0)
    with pytest.raises(JobBusy):
        _direct_press(second, card=0)
    _direct_press(second)
    assert [unit[-5:] for unit in launcher.units] == ["-gpu0", "-gpu1"]
    with pytest.raises(JobBusy):
        _direct_press(first, card=1, max_steps=5)
    assert launcher.together() == launcher.units[::-1]


def test_a_service_that_got_going_first_is_the_run(tmp_path: Path) -> None:
    """剛問完「不在」服務就起來、已經在搜尋：它就是這一跑，再按同一份回它、別的設定要擋，不准再開一份。"""
    launcher = DirectRaces(**{"0": "gone"})
    jobs = _direct_jobs(_direct_data(tmp_path), launcher)
    launcher.asked = lambda unit: None if launcher.running or not launcher.units else launcher.enters(unit)
    job_id = _direct_press(jobs)
    try:
        view = jobs.get(job_id)
        assert view["state"] == "checking" and view["actions"] == {"stop": True, "resume": False, "endpoint": False}
        with pytest.raises(JobBusy):
            _direct_press(jobs, max_steps=5)
    finally:
        searched = launcher.released()
    assert searched == launcher.units and len(launcher.units) == 1


def test_a_step_folder_that_is_gone_for_a_while_is_not_a_revocation(tmp_path: Path) -> None:
    """逾時那一刻步驟的資料夾剛好不見（改名、掛載斷了）不算撤銷；撤得掉了才再開，資料夾回來、晚到的那一份也不搜尋。"""
    launcher = DirectRaces(gpu0="gone")
    jobs, away = _direct_jobs(_direct_data(tmp_path), launcher, 2), list[Path]()

    def vanish(unit: str) -> None:
        steps = jobs.root / _job_of(unit) / "steps"
        away.append(steps.rename(steps.with_name("steps-away")))

    launcher.timed_out = vanish
    with _cannot_revoke(launcher, PermissionError("寫不進去")):
        for _again in range(2):
            with pytest.raises((LaunchFailed, OSError)):
                _direct_press(jobs, card=0)
    assert len(launcher.units) == 1
    launcher.settle()
    _direct_press(jobs, card=0)
    away[0].rename(away[0].with_name("steps"))
    assert launcher.together() == [launcher.units[1]]


@pytest.mark.parametrize("comes", ["as-services-are-listed", "just-after-asked"])
@pytest.mark.parametrize("entry", ["start", "resume", "auto"])
def test_the_late_one_is_settled_before_the_services_are_listed(tmp_path: Path, entry: str, comes: str) -> None:
    """撤銷不掉的那一份在「看准跑記號」與「列服務」之間起來：先收記號再列服務，那張卡同時只有一份進到搜尋。
    問完「不在」它才起來的就算它的，另一個網頁不開那張卡。開始、接續、自動分卡都一樣。"""
    launcher = DirectRaces()
    first, second = (_direct_jobs(_direct_data(tmp_path / name), launcher, 2) for name in ("first", "second"))
    launcher.endings = {"-gpu0": "gone"}
    with _cannot_revoke(launcher, PermissionError("寫不進去")), pytest.raises(LaunchFailed):
        _direct_press(first, card=0)
    late, stopped = launcher.units[0], ""
    permit, put_away = launcher.permits() / late, tmp_path / "permit"
    launcher.settle()
    if entry == "resume":  # 另一個網頁先有一份停下的：那段時間把晚到的記號收在旁邊
        permit.rename(put_away)
        stopped = _direct_press(second, card=0)
        _direct_folder(second.data_dir, stopped)
        _direct_ended(second, launcher, stopped, EXIT_STOPPED)
        put_away.rename(permit)
    before = len(launcher.units)

    def comes_now(*_unit: str) -> None:
        if launcher.start_lock.locked() and not launcher.running:
            launcher.enters(late)

    if comes == "as-services-are-listed":
        launcher.listed = comes_now
    else:
        launcher.asked = comes_now
    try:
        if entry == "resume":
            second.resume(stopped)
        else:
            _direct_press(second, card=0 if entry == "start" else None)
    except (JobBusy, gradient_direct.PlanChanged):
        assert comes == "just-after-asked"
    assert launcher.running, "晚到的那一份要真的在這一刻起來"
    searched = launcher.together(launcher.units[before:])
    assert len([unit for unit in searched if unit.endswith("-gpu0")]) == 1, searched
    assert (late in searched) == (comes == "just-after-asked")


# ---- 兩份送完、網頁在回寫之前中斷 ----

def _dies_before_writing_back(jobs: GradientJobs, launcher: DirectRaces) -> tuple[str, str]:
    """兩份都送出去了，磁碟上第一份還寫著「另一份還沒送出」。回兩份的代號。"""
    def dies(*_given: object) -> None:
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gradient_launch, "write_note", dies)
        with pytest.raises(KeyboardInterrupt):
            _direct_press(jobs)
    first, second = (_job_of(unit) for unit in launcher.units)
    assert _waiting(jobs, first) == second
    return first, second


def _waiting(jobs: GradientJobs, job_id: str) -> str | None:
    """磁碟上這一份記的「還沒送出」是哪一份。"""
    note = _saved(jobs, job_id).not_opened
    return None if note is None else note.job_id


@pytest.mark.parametrize("second_is", ["running", "finished", "cannot-ask", "never-came"])
def test_the_not_sent_note_goes_only_when_the_other_is_known_to_be_sent(tmp_path: Path, second_is: str) -> None:
    """第二份明明送出了，畫面不再說「還沒送出」，下次按開始順手清掉，只改那一格；查不到、或查明沒起來的不當成送出了。看清單不寫檔。"""
    launcher = DirectRaces()
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2)
    first, second = _dies_before_writing_back(jobs, launcher)
    if second_is == "finished":
        _direct_ended(jobs, launcher, second, 1)
    elif second_is == "never-came":
        launcher.active.discard(launcher.units[1])
    launcher.down = second_is == "cannot-ask"
    before = _files(jobs)
    views = {str(view["job_id"]): view for view in _views(jobs)}
    assert _files(jobs) == before
    if second_is == "cannot-ask":
        with pytest.raises(LaunchFailed):
            _direct_press(jobs, card=0)
        assert _waiting(jobs, first) == second
        return
    assert _direct_press(jobs, card=0) == first
    if second_is == "never-came":
        assert "後來查明沒有開始" in str(views[first]["not_opened"]) and set(views) == {first} and _waiting(jobs, first) == second
        return
    assert "not_opened" not in views[first] and _waiting(jobs, first) is None
    after = _files(jobs)
    assert {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)} == {str(Path(first, "job.json"))}


@pytest.mark.parametrize("last_to_write", ["tidying", "stopping"])
def test_tidying_the_note_and_stopping_keep_each_other(tmp_path: Path, last_to_write: str) -> None:
    """兩個網頁同一刻改同一份工作紀錄：一邊按開始清殘留記號、一邊按停止。誰後寫都不准拿舊內容蓋掉對方。"""
    launcher = DirectRaces()
    tidying, stopping = (_direct_jobs(_direct_data(tmp_path), launcher, 2) for _page in range(2))
    first, _second = _dies_before_writing_back(tidying, launcher)
    if last_to_write == "tidying":
        save = tidying._save

        def stopped_meanwhile(job: GradientJob) -> None:
            stopping.stop(first)
            save(job)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tidying, "_save", stopped_meanwhile)
            _direct_press(tidying, card=0)
    else:
        launcher.stopping = lambda: _direct_press(tidying, card=0)
        stopping.stop(first)
    assert launcher.stopped == [launcher.units[0]]
    saved = _saved(tidying, first)
    assert saved.not_opened is None and saved.steps[-1].stop_requested and tidying.get(first)["state"] == "stopping"


# ---- 一次兩份，有一份沒開成 ----

@pytest.mark.parametrize("second", ["ok", "refused", "unreachable"])
@pytest.mark.parametrize("first", ["ok", "refused", "unreachable"])
def test_every_mix_of_outcomes_ends_as_one_pair(tmp_path: Path, first: str, second: str) -> None:
    """開成、開不起來、逾時查不到，九種搭配：不明的時候清單讀得到、資料夾留著、不准再開；查明之後再按一次就是一次兩份，不說「可以接續」。"""
    outcome = {0: first, 1: second}
    launcher = DirectRaces(**{f"gpu{card}": what for card, what in outcome.items() if what != "ok"})
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2)
    if "ok" in outcome.values():
        _direct_press(jobs)
    else:
        with pytest.raises(LaunchFailed):
            _direct_press(jobs)
    assert len(launcher.units) == 2 == len(_folders(jobs))
    unsure = [card for card, what in outcome.items() if what == "unreachable"]
    if unsure:
        shown = {cast(Record, cast(Record, view["plan"])["request"])["gpu_index"]: view for view in _views(jobs)}
        for card in unsure:
            assert shown[card]["state"] == "unknown" and not any(cast(Record, shown[card]["actions"]).values())
        assert not any("not_opened" in shown[card] for card, what in outcome.items() if what == "ok") and jobs.listing()["busy_problem"]
        before = _files(jobs)
        with pytest.raises(LaunchFailed):
            _direct_press(jobs)
        assert _files(jobs) == before and len(launcher.units) == 2
    launcher.settle()
    views = _views(jobs)
    assert not any("可以接續" in str(view["state_text"]) for view in views)
    if (first, second) != ("ok", "ok"):
        if "ok" in outcome.values():
            view, = views  # 沒開始的不單獨列，原因在另一份上
            assert view["state"] == "checking" and cast(Record, view["not_opened"])["card"] == (1 if first == "ok" else 0)
        _direct_press(jobs)
    _one_pair(jobs, launcher)


@pytest.mark.parametrize("wakes", ["never lost", "after it was counted out", "as the next one opens"])
def test_a_late_second_run_is_shown_stopped_and_never_doubled(tmp_path: Path, wakes: str) -> None:
    """逾時的第二份其實在跑：它就是第二份，清單看得到、停得掉、不再開一份；剛要補開它才起來的，寫下的東西一個都不准刪。"""
    launcher = DirectRaces(gpu1="unreachable" if wakes == "never lost" else "gone")
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2)
    first = _direct_press(jobs)
    late, wrote = launcher.units[1], list[Path]()
    if wakes != "never lost":
        view, = _views(jobs)
        assert view["job_id"] == first and cast(Record, view["not_opened"])["detail"] == TIMED_OUT
    launcher.settle()

    def wake() -> None:
        if not wrote:
            launcher.active.add(late)
            wrote.append(_direct_folder(jobs.data_dir, _job_of(late)))
            log = jobs.root / _job_of(late) / "steps" / "0.log"
            log.write_text("起來了", encoding="utf-8")
            wrote.append(log)

    if wakes == "as the next one opens":
        launcher.opening = wake
        _direct_press(jobs)
        assert len(wrote) == 2 and all(path.exists() for path in wrote)
    else:
        launcher.active.add(late)
        with pytest.raises(ValueError):  # 兩份都在跑：預覽沒有按得下去的動作
            _direct_press(jobs)
        _one_pair(jobs, launcher)
        assert len(launcher.units) == 2
    views = _views(jobs)
    view, = (view for view in views if view["job_id"] == _job_of(late))
    assert cast(Record, view["actions"])["stop"] is True and len({view["group"] for view in views}) == 1
    jobs.stop(_job_of(late))
    assert jobs.get(_job_of(late))["state"] == "stopping"


@pytest.mark.parametrize("left", ["root", "log"])
def test_a_second_run_that_left_anything_is_never_cleared(tmp_path: Path, left: str) -> None:
    """清「沒開始的」時，搜尋資料夾有東西、或服務寫過輸出檔的都不算：照樣列出來，補開之後也還在。只有前者可以接續。"""
    launcher = DirectRaces(gpu1="unreachable")
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2)
    _direct_press(jobs)
    launcher.settle()
    second = _job_of(launcher.units[1])
    if left == "root":
        _direct_folder(jobs.data_dir, second)
    else:
        (jobs.root / second / "steps" / "0.log").write_text("起來過", encoding="utf-8")
    kept = {name for name in _files(jobs) if name.startswith(second)}
    view, = (view for view in _views(jobs) if view["job_id"] == second)
    assert view["state"] == "interrupted" and cast(Record, view["actions"])["resume"] is (left == "root")
    assert ("可以接續" in str(view["state_text"])) is (left == "root")
    _direct_press(jobs)
    assert kept <= set(_files(jobs)) and len(launcher.units) == 3


@pytest.mark.parametrize(("error", "told"), [
    (None, "服務開不起來：第二次換一個原因"), (OSError("磁碟滿了"), "磁碟滿了"), (KeyboardInterrupt(), "網頁中斷了，這一份還沒送出。"),
], ids=["refused again", "disk full", "page died"])
def test_a_retry_that_never_got_out_keeps_the_pair_and_the_latest_reason(tmp_path: Path, error: BaseException | None, told: str) -> None:
    """補開又失敗：畫面講最近這一次的原因，半份資料夾收掉，不佔走第二個位置；最後開成的那份仍跟原來那份算同一次。"""
    launcher = DirectRaces(gpu1="refused")
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2)
    first = _direct_press(jobs)
    launcher.why, save = "第二次換一個原因", jobs._save

    def broken(job: GradientJob) -> None:
        if error is not None and not (jobs.root / job.job_id / "job.json").is_file():
            raise error
        save(job)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(jobs, "_save", broken)
        with pytest.raises((LaunchFailed, OSError, KeyboardInterrupt)):
            _direct_press(jobs)
    view, = _views(jobs)
    assert view["job_id"] == first and cast(Record, view["not_opened"])["detail"] == told
    launcher.settle()
    _direct_press(jobs)
    _one_pair(jobs, launcher)
    assert all((jobs.root / name / "job.json").is_file() for name in _folders(jobs))


def test_a_disk_error_before_opening_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """第 2 份的快照寫不進去：第 1 份也不先開，不留沒有紀錄檔的資料夾；磁碟好了再按，兩份都開。"""
    launcher, written = DirectRaces(), list[Path]()
    jobs = _direct_jobs(_direct_data(tmp_path), launcher, 2)

    def full(path: Path, text: str) -> None:
        if written:
            raise OSError("磁碟滿了")
        written.append(path)
        write_snapshot_atomic(path, text)

    with monkeypatch.context() as patch:
        patch.setattr(gradient_direct, "write_snapshot_atomic", full)
        with pytest.raises(OSError, match="磁碟滿了"):
            _direct_press(jobs)
    assert written and launcher.units == [] and _folders(jobs) == set()
    _direct_press(jobs)
    _one_pair(jobs, launcher)


# ---- 按下去那一刻卡變了 ----

def test_a_card_that_cannot_be_counted_is_refused_not_quietly_given_one_run(tmp_path: Path) -> None:
    """按下去那一刻數不到卡：不開，不默默改成佔整台的一份；數得到了照原本那一份按就開兩份。"""
    count: list[int | None] = [2]
    with _direct_serve(_direct_data(tmp_path), cards=lambda: count[0]) as page:
        shown = page.shown()
        count[0] = None
        assert _refused(page.start(shown), 409, "refused") == UNCOUNTED_TEXT
        assert page.launcher.launched == [] and page.job_ids() == []
        count[0] = 2
        assert page.start(shown).status_code == 200
        assert [_flags(argv, "--gpu-index") for _, argv, _, _ in page.launcher.launched] == [["0"], ["1"]]


def test_a_card_that_frees_up_after_the_question_opens_nothing_extra(tmp_path: Path) -> None:
    """確認時列的是一份（另一張卡在跑），按下去之前那張剛好空出來：不多開，附新的預覽再問；照新的按才開兩份。"""
    with _direct_serve(_direct_data(tmp_path), cards=2) as page:
        first, second = _direct_open(page.jobs)
        _direct_searched(page.jobs, page.launcher, second)
        asked = page.shown()
        rerun, = cast(list[Record], asked["actions"])
        assert rerun["id"] == "rerun" and len(cast(list[Record], rerun["runs"])) == 1
        _direct_searched(page.jobs, page.launcher, first)
        answer = page.start(asked)
        assert "能用的卡剛變了" in _refused(answer, 409, "plan_changed") and len(page.launcher.launched) == 2
        again = cast(Record, answer.json()["plan"])
        offered, = cast(list[Record], again["actions"])
        assert offered["id"] == "rerun" and [run["card"] for run in cast(list[Record], offered["runs"])] == ["卡 1", "卡 2"]
        assert page.start(again).status_code == 200 and len(page.launcher.launched) == 4


def test_a_start_taken_after_the_question_is_not_swapped_for_the_one_already_run(tmp_path: Path) -> None:
    """選了「只開沒跑過的」，別的分頁先把它開走了：回那一份，不改成重跑跑過的。"""
    with _direct_serve(_direct_data(tmp_path), cards=2) as page:
        first, second = _direct_open(page.jobs)
        _direct_searched(page.jobs, page.launcher, first)
        page.launcher.active.clear()  # 第二份沒起來就不見了：不算跑過
        mine, theirs = page.shown(), page.shown(max_steps=None)
        assert [one["id"] for one in cast(list[Record], mine["actions"])] == ["fresh", "rerun"]
        taken = page.start(theirs, "fresh").json()["job_id"]
        assert taken not in (first, second) and page.start(mine, "fresh").json()["job_id"] == taken
        assert len(page.launcher.launched) == 3
        assert page.shown()["fewer_reason"] is not None


def test_a_blocked_resume_names_its_own_card(tmp_path: Path) -> None:
    """接續被擋時講的是它自己那張卡，不是整台、也不是現在選的那張；佔整台的（終點）才講整台。"""
    with _direct_serve(_direct_data(tmp_path), cards=2) as page:
        old = page.opened(card=0)
        _direct_folder(page.data_dir, old)
        _direct_ended(page.jobs, page.launcher, old, EXIT_STOPPED)
        page.launcher.active = {f"aosr-gradient-{'a' * 32}-0-gpu0"}
        assert "卡 1 正在跑別的搜尋" in _refused(page.act(old, "resume"), 409, "busy")
        with pytest.raises(JobBusy) as busy:
            page.jobs.resume(old)
        assert busy.value.extra()["busy_card"] == 0
        page.launcher.active = {f"aosr-gradient-{'a' * 32}-1"}
        assert "整台機器同時只跑一跑" in _refused(page.act(old, "resume"), 409, "busy")
        with pytest.raises(JobBusy) as whole:
            page.jobs.resume(old)
        assert "busy_card" not in whole.value.extra() and len(page.launcher.launched) == 1

