"""證據蒐集、收據落盤與強殺收尾都屬於取消流程。"""
from __future__ import annotations

import os
import select
import signal
import sys
from pathlib import Path

import pytest

from governance.status import record_step
from tests.test_record_step_killed import EXIT_WAIT_S, _fragment, _log_text, _reap, _scribe, _wait_for

GRANDCHILD = (
    'import os, signal, time\n'
    'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
    "with open('ready', 'w') as ready:\n"
    '    ready.write(str(os.getpid()))\n'
    'while True:\n'
    '    time.sleep(1)\n'
)
CHILD = (
    'import pathlib, subprocess, sys, time\n'
    f'subprocess.Popen([sys.executable, "-c", {GRANDCHILD!r}], cwd=sys.argv[1], '
    'stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n'
    'ready = pathlib.Path(sys.argv[1]) / "ready"\n'
    'while not ready.exists() or not (pid := ready.read_text()):\n'
    '    time.sleep(0.01)\n'
    'print("ready " + pid, flush=True)\n'
    'while True:\n'
    '    time.sleep(1)\n'
)


@pytest.mark.parametrize('phase', ['evidence', 'write'])
def test_late_signal_reaches_receipt_and_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  phase: str) -> None:
    monkeypatch.delenv('GITHUB_ACTIONS', raising=False)
    output = tmp_path / 'output'
    output.write_bytes(b'evidence')
    read_bytes = Path.read_bytes
    write_text = Path.write_text

    def cancel_while_reading(path: Path) -> bytes:
        if path == output:
            signal.raise_signal(signal.SIGTERM)
        return read_bytes(path)

    def cancel_while_writing(path: Path, data: str, encoding: str | None = None) -> int:
        written = write_text(path, data, encoding=encoding)
        if path.name == 'pytest.json':
            signal.raise_signal(signal.SIGTERM)
        return written

    if phase == 'evidence':
        monkeypatch.setattr(Path, 'read_bytes', cancel_while_reading)
    else:
        monkeypatch.setattr(Path, 'write_text', cancel_while_writing)
    rc = record_step.main(['--name', 'pytest', '--output', str(output), '--out-dir', str(tmp_path / 'steps'),
                           '--', sys.executable, '-c', 'pass'])
    row = _fragment(tmp_path)
    assert (rc, row['exit_code'], row['signal']) == (143, 143, signal.SIGTERM)


def test_scheduled_kill_finishes_before_scribe_exits(tmp_path: Path) -> None:
    log = tmp_path / 'job.log'
    with log.open('wb') as sink:
        proc = _scribe(tmp_path, sink, f'import sys; sys.argv.append({str(tmp_path)!r})\n{CHILD}')
        try:
            assert _wait_for(log, proc, 'ready ')
            pid = int(_log_text(log).split('ready ', 1)[1].splitlines()[0])
            pidfd = os.pidfd_open(pid)
            try:
                exited = select.poll()
                exited.register(pidfd, select.POLLIN)
                proc.send_signal(signal.SIGTERM)
                assert proc.wait(timeout=EXIT_WAIT_S) == 143
                # 在測試收尾前確認；給核心一點時間讓收到 SIGKILL 的程序真正退出。
                assert exited.poll(1000), '抄寫員已離開，但忽略 SIGTERM 的後代仍活著'
            finally:
                os.close(pidfd)
        finally:
            _reap(proc)
    row = _fragment(tmp_path)
    assert (row['exit_code'], row['signal']) == (143, signal.SIGTERM)
