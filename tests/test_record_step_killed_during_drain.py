"""直接子命令退出後，取消仍須中止輸出收尾並保留片段。"""
from __future__ import annotations

import signal
import time
from pathlib import Path

import pytest

from tests.test_record_step_killed import _fragment, _log_text, _reap, _scribe, _wait_for

# 後代佔住管線並等直接子命令退出後才印出 ready，確保訊號打到時直接子命令已結束、只剩後代管線未關。
ORPHAN_HOLD_PIPES = (
    'import os, sys, time\n'
    'parent = int(sys.argv[1])\n'
    'while os.getppid() == parent:\n'
    '    time.sleep(0.01)\n'
    "print('ready', flush=True)\n"
    "print('err-ready', file=sys.stderr, flush=True)\n"
    'time.sleep(60)\n'
)
CHILD_SPAWNS_ORPHAN = (
    'import os, subprocess, sys\n'
    f"subprocess.Popen([sys.executable, '-c', {ORPHAN_HOLD_PIPES!r}, str(os.getpid())])\n"
)
# 後代管線未關時被砍，預期在有界時間內結束並落盤（未修版會在這裡卡滿逾時）。
ORPHAN_EXIT_WAIT_S = 15


@pytest.mark.parametrize('number', [signal.SIGINT, signal.SIGTERM])
def test_killed_after_child_exited_with_orphan_holding_pipes(tmp_path: Path, number: int) -> None:
    """直接子命令已退出、後代仍持有標準輸出與標準錯誤管線時，收到取消訊號仍要在有界時間內結束並保留片段。"""
    log = tmp_path / 'job.log'
    with log.open('wb') as sink:
        proc = _scribe(tmp_path, sink, CHILD_SPAWNS_ORPHAN)
        try:
            assert _wait_for(log, proc, 'ready'), '後代印的 ready 沒有沖到 log'
            assert _wait_for(log, proc, 'err-ready'), '後代印的 err-ready 沒有沖到 log'
            time.sleep(0.5)
            assert proc.poll() is None, '抄寫員還沒收到訊號就提前結束了'
            proc.send_signal(number)
            rc = proc.wait(timeout=ORPHAN_EXIT_WAIT_S)
        finally:
            _reap(proc)
    assert (tmp_path / 'steps' / 'pytest.json').exists(), '直接子命令已退出後被訊號砍掉，仍沒有留下片段'
    row = _fragment(tmp_path)
    assert rc == 128 + number
    assert row['signal'] == number
    assert row['exit_code'] == 128 + number
    assert row['stdout_tail'] == ['ready']
    assert row['stderr_tail'] == ['err-ready']
    text = _log_text(log)
    assert 'ready' in text and 'err-ready' in text


def test_second_signal_after_child_exited_keeps_first_signal_and_bounded_exit(tmp_path: Path) -> None:
    """直接子命令已退出、後代仍佔管線時，連續收到 SIGINT 與 SIGTERM 仍應有界結束並保留第一個訊號的取消片段。"""
    log = tmp_path / 'job.log'
    with log.open('wb') as sink:
        proc = _scribe(tmp_path, sink, CHILD_SPAWNS_ORPHAN)
        try:
            assert _wait_for(log, proc, 'ready'), '後代印的 ready 沒有沖到 log'
            assert _wait_for(log, proc, 'err-ready'), '後代印的 err-ready 沒有沖到 log'
            time.sleep(0.5)
            proc.send_signal(signal.SIGINT)
            time.sleep(0.3)
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=ORPHAN_EXIT_WAIT_S)
        finally:
            _reap(proc)
    assert (tmp_path / 'steps' / 'pytest.json').exists(), '連續收到兩個取消訊號後沒有留下片段'
    row = _fragment(tmp_path)
    assert rc == 128 + signal.SIGINT
    assert row['signal'] == signal.SIGINT
    assert row['exit_code'] == 128 + signal.SIGINT
    assert row['stdout_tail'] == ['ready']
    assert row['stderr_tail'] == ['err-ready']
