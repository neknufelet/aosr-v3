"""#1751 G3：開跑邊角——開服務那一層失敗時，怎麼判斷服務實際有沒有起來。

只考三條規矩加兩條路：
- 逾時後第一次查離開碼回「沒有」、第二次才丟 OSError：查不動就不准當成失敗去寫離開碼檔（要留著原檔、回白話錯誤）；
- LaunchFailed 包著 TimeoutExpired（__cause__）仍算逾時，照樣去查離開碼與服務；
- 非逾時的失敗不准去查離開碼與服務（直接算失敗）；
- 接續與終點兩條路都走同一套判斷。

開服務那一層一律換成假的（不碰本機的 systemd），搜尋命令列不真的跑；小工具借 test_gui_gradient_jobs 那一支的。
"""
from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from aosr.gui import gradient_exec
from aosr.gui.gradient_exec import StepExit
from aosr.gui.gradient_jobs import GradientJobs, LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_jobs import NAME, _data, _finish, _folder, _jobs

Record = dict[str, object]


class _Probe:
    """開服務失敗「之後」才開始記錄的查詢：考卷控制「查離開碼」「查服務」各回什麼。

    失敗之前（查忙、完成核對）照原本的實作走，不混進記錄裡。
    """

    def __init__(self, jobs: GradientJobs, launcher: FakeLauncher, edge: str) -> None:
        self.edge = edge
        self.calls: list[str] = []
        self.armed = False
        self.real_exit = jobs._exit
        self.real_active = launcher.is_active

    def exit(self, job_id: str, index: int) -> StepExit | None:
        if not self.armed:
            return self.real_exit(job_id, index)
        self.calls.append("exit")
        if self.edge == "timeout":
            # 第一次查回「沒有離開碼」，第二次查才丟 OSError（檔在兩次之間被換掉、權限被收走）。
            if self.calls.count("exit") == 1:
                return None
            raise OSError("exit.json 讀不到")
        return None  # quiet-timeout 與 wrapped-timeout：沒有離開碼

    def active(self, unit: str) -> bool:
        if not self.armed:
            return self.real_active(unit)
        self.calls.append("active")
        return self.edge == "wrapped-timeout"

    def launch(self, unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        self.armed = True
        if self.edge == "plain-failure":
            raise LaunchFailed("systemd-run 開不了服務")
        if self.edge == "quiet-timeout":
            raise subprocess.TimeoutExpired(cmd=list(argv), timeout=30)
        if self.edge == "wrapped-timeout":
            raise LaunchFailed("啟動服務逾時，沒有回應") from subprocess.TimeoutExpired(cmd=list(argv), timeout=30)
        raise subprocess.TimeoutExpired(cmd=list(argv), timeout=30)


def _ready(tmp_path: Path, action: str) -> tuple[GradientJobs, FakeLauncher, str, Path]:
    """開好一跑並收尾到「可以接續」（離開碼 1）／「可以跑終點」（離開碼 0）的狀態。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest())
    _folder(data_dir, view)
    _finish(data_dir, launcher, view, 1 if action == "resume" else 0)
    return jobs, launcher, str(view["job_id"]), data_dir


def _install(monkeypatch: pytest.MonkeyPatch, jobs: GradientJobs, launcher: FakeLauncher, edge: str) -> _Probe:
    probe = _Probe(jobs, launcher, edge)
    monkeypatch.setattr(jobs, "_exit", probe.exit)
    monkeypatch.setattr(launcher, "is_active", probe.active)
    monkeypatch.setattr(launcher, "launch", probe.launch)
    return probe


def _attempt(jobs: GradientJobs, job_id: str, action: str) -> Record | LaunchFailed:
    try:
        return cast(Record, getattr(jobs, action)(job_id))
    except LaunchFailed as error:
        return error


def _exit_file(data_dir: Path, job_id: str, index: int) -> Path:
    return data_dir / "gradient" / job_id / "steps" / f"{index}.exit.json"


@pytest.mark.parametrize("action", ["resume", "endpoint"])
def test_a_second_exit_probe_that_fails_keeps_the_record_and_answers_plainly(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓逾時後第二次查離開碼才丟 OSError 時被當成「確定沒起來」：不准寫離開碼檔蓋掉原檔，要回白話錯誤。"""
    jobs, launcher, job_id, data_dir = _ready(tmp_path, action)
    probe = _install(monkeypatch, jobs, launcher, "timeout")
    answer = _attempt(jobs, job_id, action)
    assert isinstance(answer, LaunchFailed) and "逾時" in str(answer), answer
    assert probe.calls == ["exit", "active", "exit"]
    assert not _exit_file(data_dir, job_id, 1).exists(), "查不動時要保留離開碼檔，不准寫一份失敗紀錄蓋上去"


def test_the_classifier_calls_the_exit_probe_twice_and_reports_unknown() -> None:
    """同一條規矩直接考分類器：第一次回 False、第二次丟 OSError，沒有啟動證據又有查詢失敗＝unknown。"""
    seen: list[int] = []

    def has_exit() -> bool:
        seen.append(1)
        if len(seen) == 1:
            return False
        raise OSError("exit.json 讀不到")

    verdict = gradient_exec.classify_launch_error(
        subprocess.TimeoutExpired(cmd="systemd-run", timeout=30), is_active=lambda: False, has_exit=has_exit,
    )
    assert verdict == "unknown" and seen == [1, 1]


@pytest.mark.parametrize("action", ["resume", "endpoint"])
def test_a_launch_failure_wrapping_a_timeout_is_still_probed(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓 LaunchFailed 包著 TimeoutExpired（__cause__）被當成非逾時：服務其實起來了卻被寫成失敗。"""
    jobs, launcher, job_id, data_dir = _ready(tmp_path, action)
    probe = _install(monkeypatch, jobs, launcher, "wrapped-timeout")
    answer = _attempt(jobs, job_id, action)
    assert isinstance(answer, dict), answer
    assert probe.calls[:2] == ["exit", "active"]
    assert cast(list[Record], answer["steps"])[-1]["state"] == "running"
    assert not _exit_file(data_dir, job_id, 1).exists()


@pytest.mark.parametrize("action", ["resume", "endpoint"])
def test_a_failure_that_is_not_a_timeout_never_asks_for_the_exit_record(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓非逾時的失敗也跑去查離開碼與服務：逾時以外沒有「服務可能起來了」這回事，直接算失敗。"""
    jobs, launcher, job_id, data_dir = _ready(tmp_path, action)
    probe = _install(monkeypatch, jobs, launcher, "plain-failure")
    answer = _attempt(jobs, job_id, action)
    assert isinstance(answer, LaunchFailed) and "開不了" in str(answer), answer
    assert probe.calls == [], probe.calls
    record = StepExit.model_validate_json(_exit_file(data_dir, job_id, 1).read_text(encoding="utf-8"))
    assert record.exit_code is None and "開不了" in str(record.error)


@pytest.mark.parametrize("action", ["resume", "endpoint"])
def test_resume_and_endpoint_judge_a_timed_out_launch_the_same_way(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """抓接續與終點兩條路沒走同一套判斷：兩條路逾時後都要查離開碼與服務、查不到證據就照失敗記下來。"""
    jobs, launcher, job_id, data_dir = _ready(tmp_path, action)
    probe = _install(monkeypatch, jobs, launcher, "quiet-timeout")
    answer = _attempt(jobs, job_id, action)
    assert isinstance(answer, LaunchFailed) and "逾時" in str(answer), answer
    assert probe.calls == ["exit", "active", "exit"]
    record = StepExit.model_validate_json(_exit_file(data_dir, job_id, 1).read_text(encoding="utf-8"))
    assert record.exit_code is None and "逾時" in str(record.error)
