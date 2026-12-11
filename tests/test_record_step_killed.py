"""整個 job 被砍（抄寫員自己收到訊號）時：已經印出來的原文與那一步的片段都要留得下來。

這一題考的是抄寫員這一層自己被平台收掉的那一刻：job 撞上 timeout-minutes 或被取消時，
平台送訊號給這一層，這一層要先把子程序收掉、把片段寫出來，再照 128 加訊號號碼離開。
正常結束的那一題另外考：沒有被砍的時候，輸出與片段跟以前一模一樣。

子行程、環境與訊號都由本題自己提供：抄寫員是一支真的 python -m governance.status.record_step，
它的 log 是一個真的檔（平台那邊的 job log），被砍的訊號由本題送。
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import IO

import pytest

REPO = Path(__file__).resolve().parents[1]
# 等子程序印的字真的沖到 log 最多等幾秒（正常幾十毫秒就到；等滿代表沒有邊跑邊轉）。
SEEN_WAIT_S = 30
# 被砍之後最多等幾秒讓抄寫員收手、寫片段。
EXIT_WAIT_S = 30
# 片段裡留最後幾行：比這一步被砍前印出來的行數多很多，尾巴才不會把開頭擠掉。
TAIL_LINES = 200
# 一直印、不會自己結束的子程序：先印 early，再每 TICK_S 秒印一行 tick。
TICK_S = 0.2
CHILD_FOREVER = (
    'import sys, time\n'
    "print('early', flush=True)\n"
    'n = 0\n'
    'while True:\n'
    "    print(f'tick {n}', flush=True)\n"
    '    n += 1\n'
    f'    time.sleep({TICK_S})\n'
)
CHILD_DONE = "import sys; print('early', flush=True); print('late', flush=True); sys.exit(0)"


def _scribe(tmp_path: Path, sink: IO[bytes], code: str) -> subprocess.Popen[bytes]:
    """起一支真的抄寫員，log 寫進 sink；開新 session，被砍時只砍得到這一層自己。"""
    env = {key: value for key, value in os.environ.items() if not key.startswith('GITHUB_')}
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONPATH'] = str(REPO)
    argv = [sys.executable, '-m', 'governance.status.record_step', '--name', 'pytest',
            '--tail-lines', str(TAIL_LINES), '--out-dir', str(tmp_path / 'steps'), '--', sys.executable, '-c', code]
    proc: subprocess.Popen[bytes] = subprocess.Popen(
        argv, cwd=REPO, env=env, stdout=sink, stderr=subprocess.STDOUT, text=False, start_new_session=True)
    return proc


def _log_text(log: Path) -> str:
    return log.read_text(encoding='utf-8', errors='replace')


def _wait_for(log: Path, proc: subprocess.Popen[bytes], text: str) -> bool:
    """等 text 真的出現在 log 裡；抄寫員先結束就不等了。"""
    deadline = time.monotonic() + SEEN_WAIT_S
    while time.monotonic() < deadline:
        if text in _log_text(log):
            return True
        if proc.poll() is not None:
            break
        time.sleep(0.02)
    return text in _log_text(log)


def _reap(proc: subprocess.Popen[bytes]) -> None:
    """收尾：整個 session 裡還在的行程一律收掉，不留孤兒。"""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()


def _fragment(tmp_path: Path) -> dict[str, object]:
    row: dict[str, object] = json.loads((tmp_path / 'steps' / 'pytest.json').read_text(encoding='utf-8'))
    return row


@pytest.mark.parametrize('number', [signal.SIGINT, signal.SIGTERM])
def test_killed_midway_still_leaves_the_raw_output_and_the_fragment(tmp_path: Path, number: int) -> None:
    """子程序還在一直印的時候，抄寫員這一層被訊號砍掉：印過的原文已經在 log 上，片段也要寫得出來，
    而且片段要照實記成「被訊號砍掉」（128 加訊號號碼），不准看起來像跑完。"""
    log = tmp_path / 'job.log'
    with log.open('wb') as sink:
        proc = _scribe(tmp_path, sink, CHILD_FOREVER)
        try:
            assert _wait_for(log, proc, 'tick'), '子程序印的字沒有沖到 log——邊跑邊轉這一段先壞了'
            proc.send_signal(number)
            rc = proc.wait(timeout=EXIT_WAIT_S)
        finally:
            _reap(proc)
    assert (tmp_path / 'steps' / 'pytest.json').exists(), '抄寫員被砍掉之後沒有寫片段——這一步的收據整格不見了'
    row = _fragment(tmp_path)
    text = _log_text(log)
    assert 'early' in text and 'tick' in text
    assert row['signal'] == number
    assert row['exit_code'] == 128 + number
    assert rc == 128 + number
    tail = row['stdout_tail']
    assert isinstance(tail, list) and tail and tail[0] == 'early' and str(tail[-1]).startswith('tick'), tail


def test_uninterrupted_run_is_unchanged(tmp_path: Path) -> None:
    """沒有被砍的時候：原文照樣在 log 上，片段的離開碼與尾巴跟以前一模一樣。"""
    log = tmp_path / 'job.log'
    with log.open('wb') as sink:
        proc = _scribe(tmp_path, sink, CHILD_DONE)
        rc = proc.wait(timeout=EXIT_WAIT_S)
        _reap(proc)
    row = _fragment(tmp_path)
    assert rc == 0
    assert row['exit_code'] == 0 and row['signal'] is None
    assert row['stdout_tail'] == ['early', 'late']
    text = _log_text(log)
    assert 'early' in text and 'late' in text
