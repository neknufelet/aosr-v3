"""在真子行程開出、進收尾名單之前送出中斷。"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from aosr.search.cli import _interrupt
from aosr.search.worker import SubprocessCompute
from tests.engine.test_search_worker import setup_worker


@pytest.mark.parametrize(("phase", "termination"), [("slice", signal.SIGTERM), ("candidate", signal.SIGINT)])
def test_interrupt_after_spawn_stops_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           phase: str, termination: signal.Signals) -> None:
    worker, jobs = setup_worker(tmp_path, {}, (0,))
    spawn = worker._spawn
    spawned: list[subprocess.Popen[bytes]] = []
    killed: list[tuple[int, int]] = []
    killpg = os.killpg

    def spawn_and_interrupt(command: Sequence[str], stderr_path: Path) -> subprocess.Popen[bytes]:
        process = spawn((sys.executable, "-c", "import signal; signal.pause()"), stderr_path)
        spawned.append(process)
        assert os.getpgid(process.pid) == process.pid
        signal.raise_signal(termination)
        return process

    def record_killpg(group: int, signum: int) -> None:
        killpg(group, signum)
        killed.append((group, signum))

    if phase == "candidate":
        monkeypatch.setattr(SubprocessCompute, "_parts_by_job", lambda *args: ((),))
    monkeypatch.setattr(worker, "_spawn", spawn_and_interrupt)
    monkeypatch.setattr(os, "killpg", record_killpg)
    handler = _interrupt if termination == signal.SIGTERM else signal.default_int_handler
    previous = signal.signal(termination, handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            if phase == "slice":
                worker._slices(jobs, 1)
            else:
                next(worker(jobs, 1))
        (process,) = spawned
        assert killed == [(process.pid, signal.SIGKILL)]
        assert process.returncode == -signal.SIGKILL
        assert signal.getsignal(termination) is handler
    finally:
        signal.signal(termination, previous)
        for process in spawned:
            if process.returncode is None:
                killpg(process.pid, signal.SIGKILL)
                process.wait()
