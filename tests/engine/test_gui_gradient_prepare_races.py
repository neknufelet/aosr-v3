"""第三階段自動準備替身的收尾競態考卷（#1742 最後一輪窄修：HIGH-1、MED-3、MED-4、MED-5）。

資料全由考卷自編，不讀真實房間資料。"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import IO, cast

import pytest

from aosr.config.paths import config_path
from aosr.gradient.surrogate_files import EXIT_INSTALLED
from aosr.gui import gradient_prepare
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed, SystemdLauncher
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.gradient_prepare import GradientPrepare, PendingPrepare
from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX, SurrogateBuilds
from aosr.gui.surrogate_slots import SLOTS_DIR, slot_dir
from tests.engine.test_gui_gradient_browser import _axis_scheme, _data
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, Record, _finish, _place_surrogate
from tests.engine.test_gui_gradient_prepare import ASCII_TOKEN, _finish_build, _prepare


# 純同步等待的上限（#2019）：事件一到就返回，綠的時候不會變慢；只有真的卡死才到期，到期一律當紅，不悄悄放掉競態窗口。
# 舊寫法 3～6 秒在雲端冷啟動（該行程第一次走完準備替身與開跑）時會提早到期，連三紅在 lock_held.wait。
SYNC_WAIT_S = 60.0


def _signal_launch_rounds(prep: GradientPrepare, monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """每一輪自動開跑（``_launch_after_claim``）跑完就設起的事件：負向斷言「沒有開搜尋」要等這一輪真的結束才算數，
    不靠固定睡眠（機器慢時睡完舊執行緒還沒走到開跑，斷言會先過，等於沒考）。"""
    done = threading.Event()
    real_launch = prep._launch_after_claim

    def launch_and_signal(
        record: PendingPrepare,
        log_tail: tuple[str, ...],
        claimed_box: list[PendingPrepare],
        before_launch: Callable[[], None],
        after_job_lock: Callable[[], None],
    ) -> None:
        try:
            real_launch(record, log_tail, claimed_box, before_launch, after_job_lock)
        finally:
            done.set()

    monkeypatch.setattr(prep, "_launch_after_claim", launch_and_signal)
    return done


class _JobLockHolder:
    """寫完 start_attempted=True 的那一刻才起一條執行緒搶下工作鎖，讓自動開跑卡在進工作鎖之前。

    #2019：舊寫法在建立時就起執行緒、只等 5 秒要不要搶鎖，雲端冷啟動時 ``prep.start()`` 加上建替身收尾就超過 5 秒，
    執行緒先放棄，寫鎖定那一刻再也沒人搶鎖。改成在寫鎖定時才起執行緒；放鎖只由考卷觸發，等放鎖逾時算紅。"""

    def __init__(self, prep: GradientPrepare, monkeypatch: pytest.MonkeyPatch) -> None:
        self.held = threading.Event()
        self.release = threading.Event()
        self._released_on_signal: list[bool] = []
        self._started = threading.Event()
        self._thread = threading.Thread(target=self._hold, args=(prep,), daemon=True)
        real_write = prep._write

        def intercept_write(record: PendingPrepare) -> None:
            real_write(record)
            if record.start_attempted and not self._started.is_set():
                self._started.set()
                self._thread.start()
                assert self.held.wait(timeout=SYNC_WAIT_S)

        monkeypatch.setattr(prep, "_write", intercept_write)

    def _hold(self, prep: GradientPrepare) -> None:
        with prep.jobs.lock:
            self.held.set()
            self._released_on_signal.append(self.release.wait(timeout=SYNC_WAIT_S))

    def join_released(self) -> None:
        """等搶鎖執行緒放鎖離開，並核對是考卷叫它放的（不是等到逾時自己放掉）。"""
        self._thread.join(timeout=SYNC_WAIT_S)
        assert not self._thread.is_alive(), "搶鎖執行緒放鎖後沒有結束"
        assert self._released_on_signal == [True], "搶鎖執行緒等放鎖逾時自己放掉了，這一題沒考到等鎖期間的競態"

    def cleanup(self) -> None:
        """無論成敗都放鎖並回收執行緒，不留著工作鎖卡住後面的 close()。"""
        self.release.set()
        if self._started.is_set():
            self._thread.join(timeout=SYNC_WAIT_S)


def test_restart_interrupt_after_claim_and_before_job_lock_blocks_auto_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """複查 HIGH-1（N1／A5 尾巴）：寫完 start_attempted 後等工作鎖期間，新伺服器標中斷，舊執行緒拿到鎖後絕不開搜尋。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    old_prep = _prepare(data_dir, launcher, poll_interval=0.02)
    holder = _JobLockHolder(old_prep, monkeypatch)
    launch_round_done = _signal_launch_rounds(old_prep, monkeypatch)
    new_prep: GradientPrepare | None = None
    try:
        started = old_prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        assert holder.held.wait(timeout=SYNC_WAIT_S)
        time.sleep(0.05)

        # 舊監視已寫下 start_attempted 且正等工作鎖，此時新伺服器開機把這筆標成中斷
        new_prep = _prepare(data_dir, launcher, poll_interval=10.0)
        assert cast(Record, new_prep.status()["prepare"])["state"] == "interrupted"

        holder.release.set()
        holder.join_released()
        assert launch_round_done.wait(timeout=SYNC_WAIT_S), "舊執行緒拿到工作鎖後這一輪自動開跑沒有結束"
        assert len(launcher.launched) == 1
        assert cast(Record, new_prep.status()["prepare"])["state"] == "interrupted"
    finally:
        holder.cleanup()
        old_prep.close()
        if new_prep is not None:
            new_prep.close()


def test_close_after_claim_and_before_job_lock_blocks_auto_start_within_5s(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """複查 HIGH-1（N2 尾巴）：寫完 start_attempted 後等工作鎖期間呼叫 close()，拿到工作鎖後重查關閉旗標不開搜尋，且 close 不超 5 秒。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=0.02)
    holder = _JobLockHolder(prep, monkeypatch)
    launch_round_done = _signal_launch_rounds(prep, monkeypatch)
    timer = threading.Timer(0.25, holder.release.set)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        assert holder.held.wait(timeout=SYNC_WAIT_S)
        time.sleep(0.05)

        timer.start()
        t0 = time.monotonic()
        prep.close()
        elapsed = time.monotonic() - t0
        holder.join_released()
        assert elapsed < 5.0, f"close() 等了 {elapsed:.2f} 秒，超過 5 秒上限"
        assert launch_round_done.wait(timeout=SYNC_WAIT_S), "關站後這一輪自動開跑沒有結束"
        assert len(launcher.launched) == 1
    finally:
        timer.cancel()
        holder.cleanup()
        prep.close()


def test_prepare_lock_open_failure_after_build_launch_stops_build_and_reports_plain_chinese(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """複查 MED-3（A2）：建替身已開但 prepare.lock 開不了時，回頭停掉建替身並回白話；停不掉時照實回仍在跑且清單看得到。"""
    @contextmanager
    def broken_lock() -> Iterator[object]:
        raise PermissionError(f"permission denied: {tmp_path / 'prepare.lock'}")
        yield

    data_dir = _data(tmp_path / "case1", surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    try:
        monkeypatch.setattr(prep, "_file_lock", broken_lock)
        with pytest.raises(LaunchFailed) as exc_info:
            prep.start(NAME, GradientRequest())
        message = str(exc_info.value)
        assert "已取消" in message and not ASCII_TOKEN.search(message), message
        assert len(launcher.launched) == 1
        assert launcher.stopped == [launcher.launched[0][0]]
    finally:
        prep.close()

    # 若回頭停也失敗：照實回「建替身還在跑」，且 listing 的 running_builds 看得到它
    class UnstoppableLauncher(FakeLauncher):
        def stop(self, unit: str) -> None:
            raise LaunchFailed(f"停不了 {unit}")

    data_dir2 = _data(tmp_path / "case2", surrogate=False)
    launcher2 = UnstoppableLauncher()
    prep2 = _prepare(data_dir2, launcher2, poll_interval=10.0)
    try:
        monkeypatch.setattr(prep2, "_file_lock", broken_lock)
        with pytest.raises(LaunchFailed) as exc_info2:
            prep2.start(NAME, GradientRequest())
        msg2 = str(exc_info2.value)
        assert "建替身還在跑" in msg2 and "已取消" not in msg2 and not ASCII_TOKEN.search(msg2), msg2
        running_builds = cast(list[Record], prep2.listing()["running_builds"])
        assert len(running_builds) == 1
    finally:
        prep2.close()


def test_old_prepare_terminal_commit_does_not_overwrite_newer_prepare_record(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """複查 MED-4：舊準備（claimed=True）延遲寫終局時核對 build_id，絕不覆蓋已經開跑的新準備紀錄。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    before_commit = threading.Event()
    allow_commit = threading.Event()
    commit_released_on_signal: list[bool] = []
    real_commit = prep._commit_after_launch

    def paused_commit(target_build_id: str, updated: PendingPrepare, *, claimed: bool) -> None:
        if not before_commit.is_set():
            before_commit.set()
            # 等放行逾時就照寫：舊終局會在 build2 開出來之前落地，整題照綠卻沒考到，所以記下是不是考卷放行的（#2019）
            commit_released_on_signal.append(allow_commit.wait(timeout=SYNC_WAIT_S))
        real_commit(target_build_id, updated, claimed=claimed)

    monkeypatch.setattr(prep, "_commit_after_launch", paused_commit)
    worker: threading.Thread | None = None
    try:
        started1 = prep.start(NAME, GradientRequest())
        build1 = str(cast(Record, started1["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build1, exit_code=EXIT_INSTALLED, verdict="installed")

        worker = threading.Thread(target=prep.advance, daemon=True)
        worker.start()
        assert before_commit.wait(timeout=SYNC_WAIT_S)

        # 舊搜尋先結束，刪掉替身並開第二筆準備（build2）
        jobs = prep.jobs.listing()["jobs"]
        assert isinstance(jobs, list) and len(jobs) == 1
        _finish(data_dir, launcher, cast(Record, jobs[0]), 0)
        shutil.rmtree(slot_dir(data_dir, _axis_scheme()))
        started2 = prep.start(NAME, GradientRequest())
        build2 = str(cast(Record, started2["build"])["build_id"])
        assert build2 != build1

        allow_commit.set()
        worker.join(timeout=SYNC_WAIT_S)
        assert not worker.is_alive(), "舊準備寫終局的執行緒沒有結束"
        assert commit_released_on_signal == [True], "舊準備等放行逾時自己寫了終局，這一題沒考到延遲寫終局"
        current = prep._read()
        assert current is not None
        assert current.build_id == build2 and current.state == "preparing"
    finally:
        allow_commit.set()
        if worker is not None:
            worker.join(timeout=SYNC_WAIT_S)
        prep.close()


def test_build_launch_timeout_when_unit_actually_started_stays_running_and_stoppable(tmp_path: Path) -> None:
    """複查 MED-5：啟動建替身逾時但服務其實已啟動時，不寫失敗離開碼、當成在跑、頁面看得到且可停止；確定沒起來才記失敗。"""
    active_units: set[str] = set()
    stopped_units: list[str] = []
    start_actually_succeeds = True

    def fake_run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if command and command[0] == "systemd-run":
            unit = next(arg.removeprefix("--unit=") for arg in command if arg.startswith("--unit="))
            if start_actually_succeeds:
                active_units.add(unit)
            raise subprocess.TimeoutExpired(cmd=list(command), timeout=30)
        if len(command) >= 4 and command[:3] == ["systemctl", "--user", "is-active"]:
            state = "active\n" if command[3] in active_units else "inactive\n"
            return subprocess.CompletedProcess(list(command), 0 if state == "active\n" else 3, stdout=state, stderr="")
        if len(command) >= 3 and command[:3] == ["systemctl", "--user", "list-units"]:
            lines = "\n".join(f"{u}.service loaded active running desc" for u in sorted(active_units))
            return subprocess.CompletedProcess(list(command), 0, stdout=lines, stderr="")
        if len(command) >= 5 and command[:4] == ["systemctl", "--user", "stop", "--no-block"]:
            active_units.discard(command[4])
            stopped_units.append(command[4])
            return subprocess.CompletedProcess(list(command), 0, stdout="", stderr="")
        return subprocess.CompletedProcess(list(command), 0, stdout="", stderr="")

    lock_dir = tmp_path / "run_user"
    lock_dir.mkdir()
    launcher = SystemdLauncher(run=fake_run, lock_dir=lock_dir)
    data_dir = _data(tmp_path / "data", surrogate=False)
    jobs = GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40,
                        capabilities=config_path("capabilities.toml"), scheme_lock=threading.RLock())
    builds = SurrogateBuilds(jobs)
    prep = GradientPrepare(jobs, builds, poll_interval=10.0)
    try:
        started = prep.start(NAME, GradientRequest())
        assert started.get("preparing") is True
        build_id = str(cast(Record, started["build"])["build_id"])
        assert not (data_dir / SLOTS_DIR / "builds" / build_id / "steps" / "0.exit.json").exists()
        view = cast(Record, prep.status()["prepare"])
        assert view["state"] == "preparing" and view["can_stop"] is True

        stopped = prep.stop(build_id)
        assert f"{BUILD_UNIT_PREFIX}{build_id}" in stopped_units
        assert cast(Record, stopped["prepare"])["build_state"] == "stopped"

        # 反例：逾時且查詢確認服務確實沒起來，才寫失敗離開碼並報白話失敗
        start_actually_succeeds = False
        with pytest.raises(LaunchFailed) as exc_info:
            prep.start(NAME, GradientRequest())
        assert not ASCII_TOKEN.search(str(exc_info.value))
        failed_builds = [b for b in cast(list[Record], builds.listing()["builds"]) if b["build_id"] != build_id]
        assert len(failed_builds) == 1 and failed_builds[0]["state"] == "failed"
    finally:
        prep.close()


@pytest.mark.parametrize("condition", ["transient-stat", "transient-read", "persistent-stat", "missing"])
def test_prepare_record_at_recheck_only_retries_read_errors(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, condition: str) -> None:
    """#1746 L1：再核遇到權限錯誤才重試，讀回原紀錄才可接續。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    armed = threading.Event()
    retries: list[float] = []
    blocked = False
    real_fenced = prep._is_fenced_interrupted
    real_stat = Path.stat
    real_read = Path.read_text

    def fenced(build_id: str, lock_handle: IO[str] | None = None) -> bool:
        answer = real_fenced(build_id, lock_handle)
        if lock_handle is None and not armed.is_set():  # 不重拿準備鎖的那一次就是再核
            if condition == "missing":
                prep.path.unlink()
            armed.set()
        return answer

    def stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        nonlocal blocked
        if path == prep.path and armed.is_set() and (
            condition == "persistent-stat" or (condition == "transient-stat" and not blocked)
        ):
            blocked = True
            raise PermissionError("所在資料夾暫時無權限")
        return real_stat(path, follow_symlinks=follow_symlinks)

    def read(path: Path, encoding: str | None = None, errors: str | None = None) -> str:
        nonlocal blocked
        if path == prep.path and armed.is_set() and condition == "transient-read" and not blocked:
            blocked = True
            raise PermissionError("檔案暫時無權限")
        return real_read(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(prep, "_is_fenced_interrupted", fenced)
    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(gradient_prepare, "time", SimpleNamespace(time=time.time, sleep=retries.append))
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        prep.advance()
        assert armed.is_set(), "沒有走到再核"
        assert blocked == (condition != "missing")
        if condition.startswith("transient"):
            assert retries == [gradient_prepare.RECHECK_READ_DELAY_S]
            assert len(launcher.launched) == 2
            assert cast(Record, prep.status()["prepare"])["state"] == "started"
        else:
            expected_retries = gradient_prepare.RECHECK_READ_ATTEMPTS - 1 if condition == "persistent-stat" else 0
            assert retries == [gradient_prepare.RECHECK_READ_DELAY_S] * expected_retries
            assert len(launcher.launched) == 1, "準備紀錄無法核對，不可開搜尋"
    finally:
        prep.close()


def test_close_during_prepare_record_recheck_retry_blocks_auto_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#1746 L1：再核等重讀時設起關閉旗標，即使讀回原紀錄也不可開搜尋。"""
    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=10.0)
    retries: list[float] = []
    real_read = Path.read_text

    def read(path: Path, encoding: str | None = None, errors: str | None = None) -> str:
        contents = real_read(path, encoding=encoding, errors=errors)
        if path == prep.path and not retries and PendingPrepare.model_validate_json(contents).start_attempted:
            raise PermissionError("已鎖定的準備紀錄暫時無權限")
        return contents

    def close_during_sleep(delay: float) -> None:
        retries.append(delay)
        prep._stop.set()

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(gradient_prepare, "time", SimpleNamespace(time=time.time, sleep=close_during_sleep))
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        prep.advance()
        assert retries == [gradient_prepare.RECHECK_READ_DELAY_S]
        assert len(launcher.launched) == 1, "關閉旗標已設起，不可開搜尋"
    finally:
        prep.close()


@pytest.mark.parametrize("cut_in", ["interrupt", "close"])
def test_an_interrupt_or_close_while_checking_busy_still_blocks_auto_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut_in: str) -> None:
    """複查第三輪 HIGH-1 尾巴：拿到工作鎖、重查過之後，還要查整機忙不忙、寫快照才真的開跑。這段空檔裡新伺服器把這筆
    標成中斷（interrupt）或這台伺服器關站（close），也不准開搜尋：再核要緊貼在開跑之前，不是只在拿到鎖時核一次。"""
    import inspect

    data_dir = _data(tmp_path, surrogate=False)
    launcher = FakeLauncher()
    prep = _prepare(data_dir, launcher, poll_interval=0.02)
    others: list[GradientPrepare] = []
    closers: list[threading.Thread] = []
    real_active = prep.jobs.active_job
    armed = threading.Event()
    launch_round_done = _signal_launch_rounds(prep, monkeypatch)

    def active_job() -> str | None:
        # 只在自動開跑那一路（GradientJobs.start 裡查忙）插隊；輪詢清單那一路照常。
        if armed.is_set() and any(frame.function == "start" and "gradient_jobs" in frame.filename for frame in inspect.stack()):
            armed.clear()
            if cut_in == "interrupt":
                others.append(_prepare(data_dir, launcher, poll_interval=10.0))  # 新伺服器開機：把這筆標成中斷
            else:
                closer = threading.Thread(target=prep.close, daemon=True)
                closer.start()
                closers.append(closer)
                deadline = time.monotonic() + SYNC_WAIT_S
                while not prep._stop.is_set() and time.monotonic() < deadline:
                    time.sleep(0.01)
        return real_active()

    monkeypatch.setattr(prep.jobs, "active_job", active_job)
    try:
        started = prep.start(NAME, GradientRequest())
        build_id = str(cast(Record, started["build"])["build_id"])
        _place_surrogate(data_dir, _axis_scheme())
        armed.set()
        _finish_build(data_dir, launcher, build_id, exit_code=EXIT_INSTALLED, verdict="installed")
        deadline = time.monotonic() + SYNC_WAIT_S
        while armed.is_set() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not armed.is_set(), "自動開跑沒有走到查忙那一步，這一題沒考到空檔"
        assert launch_round_done.wait(timeout=SYNC_WAIT_S), "插隊之後這一輪自動開跑沒有結束"
        assert len(launcher.launched) == 1, f"被判{'中斷' if cut_in == 'interrupt' else '關站'}之後還開了搜尋：{launcher.launched}"
        assert not [path for path in (data_dir / "gradient").iterdir() if (path / "scheme.json").is_file()
                    and not (path / "job.json").is_file()], "沒開跑卻留下半套工作資料夾"
    finally:
        armed.clear()
        prep.close()
        for closer in closers:
            closer.join(timeout=SYNC_WAIT_S)
        for other in others:
            other.close()
