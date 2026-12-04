"""正式子程序結束後量輸出；所有檔案與行程身分都由本題提供。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from governance.exit_codes import CLEAN, TOOL_BROKEN, VIOLATION
from governance.status import record_step

# 等那一句到 log 最多等幾秒（正常幾毫秒就到；等滿代表沒有邊跑邊轉）。
STREAM_WAIT_S = 30
# log 關掉那一題子程序印多少位元組：遠大於 Linux 管線的 64 KiB，沒人讀就一定寫不完。
CLOSED_LOG_BYTES = 4 * 1024 * 1024
IDENTITY = {'GITHUB_RUN_ID': '123', 'GITHUB_RUN_ATTEMPT': '2', 'GITHUB_JOB': 'shard-b'}


@pytest.fixture(autouse=True)
def isolated_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (*IDENTITY, 'GITHUB_ACTIONS'):
        monkeypatch.delenv(key, raising=False)


def invoke(tmp_path: Path, code: str, output: str | None) -> tuple[int, dict[str, object]]:
    options = ['--output', output] if output is not None else []
    rc = record_step.main(['--name', 'pytest', *options, '--out-dir', str(tmp_path / 'steps'),
                           '--', sys.executable, '-c', code])
    return rc, json.loads((tmp_path / 'steps' / 'pytest.json').read_text())


@pytest.mark.parametrize('exit_code', [CLEAN, VIOLATION, TOOL_BROKEN])
def test_output_is_measured_after_child_overwrites_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     exit_code: int) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'junit.xml').write_bytes(b'before')
    for key, value in IDENTITY.items():
        monkeypatch.setenv(key, value)
    output = './' + 'junit.xml'
    rc, row = invoke(tmp_path, f"from pathlib import Path; Path('junit.xml').write_bytes(b'after'); exit({exit_code})",
                     output)
    assert rc == exit_code
    assert row['exit_code'] == exit_code
    assert row['output'] == {'path': output, 'sha256': hashlib.sha256(b'after').hexdigest(), 'bytes': len(b'after')}
    assert {key: row[key] for key in ('run_id', 'run_attempt', 'job', 'schema')} == {
        'run_id': '123', 'run_attempt': '2', 'job': 'shard-b', 'schema': 2}


@pytest.mark.parametrize('exit_code', [CLEAN, VIOLATION, TOOL_BROKEN])
def test_missing_output_preserves_child_exit(tmp_path: Path, exit_code: int) -> None:
    path = str(tmp_path / 'missing.xml')
    rc, row = invoke(tmp_path, f'exit({exit_code})', path)
    assert rc == exit_code
    assert row['exit_code'] == exit_code
    assert row['output'] == {'path': path, 'sha256': None, 'bytes': None}


def test_no_output_option_and_absent_identity_are_null(tmp_path: Path) -> None:
    rc, row = invoke(tmp_path, 'pass', None)
    assert rc == CLEAN
    assert {key: row[key] for key in ('run_id', 'run_attempt', 'job', 'output')} == {
        'run_id': None, 'run_attempt': None, 'job': None, 'output': None}


@pytest.mark.parametrize('failure', ['directory', 'permission', 'nul'])
def test_unreadable_output_is_tool_broken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        failure: str) -> None:
    path = str(tmp_path) if failure == 'directory' else str(tmp_path / 'junit.xml')
    if failure == 'permission':
        def denied(target: Path) -> bytes:
            raise PermissionError('EACCES')
        monkeypatch.setattr(Path, 'read_bytes', denied)
    elif failure == 'nul':
        path += '\0'
    rc = record_step.main(['--name', 'pytest', '--output', path, '--out-dir', str(tmp_path / 'steps'),
                           '--', sys.executable, '-c', 'exit(1)'])
    assert rc == TOOL_BROKEN
    assert not (tmp_path / 'steps' / 'pytest.json').exists()


class _Log:
    """代替 CI 的 log（一條有緩衝的管線）：收進來的字要等沖出去（flush）才算到了；子程序先印的那一句沖出去了就留下記號，
    子程序看到記號才結束。"""

    def __init__(self, seen: Path) -> None:
        self.seen = seen
        self.buffered = bytearray()
        self.data = bytearray()

    def write(self, chunk: bytes) -> int:
        self.buffered += chunk
        return len(chunk)

    def flush(self) -> None:
        self.data += self.buffered
        self.buffered.clear()
        if b'early' in self.data:
            self.seen.touch()


class _Closed:
    """一頭已經關掉的 log：寫進來就是 BrokenPipeError（管線的讀端關了）。"""

    def write(self, chunk: bytes) -> int:
        raise BrokenPipeError('log closed')

    def flush(self) -> None:
        return None


def _stream(log: object) -> SimpleNamespace:
    """sys.stdout／sys.stderr 的替身：位元組走 buffer（抄寫員轉發用），字串的 write 給 note() 那一句用、丟掉不管。"""
    return SimpleNamespace(buffer=log, flush=lambda: None, write=len)


@pytest.mark.parametrize('stream', ['stdout', 'stderr'])
def test_output_reaches_the_log_while_the_child_still_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           stream: str) -> None:
    """抄寫員要邊跑邊轉、而且每段都沖出去（#1663 那一跑卡住被砍，log 一個字都沒有）：子程序先印一句，等那一句真的沖到
    log 才結束。等子程序結束才一次倒出來、或寫了不沖，那一句到不了 log，子程序等滿就回 1。stderr 也考：pytest 在一題
    跑太久時印的堆疊走的是 stderr。"""
    seen = tmp_path / 'seen'
    log = _Log(seen)
    monkeypatch.setattr(sys, stream, _stream(log))
    code = ('import pathlib, sys, time\n'
            f"print('early', file=sys.{stream}, flush=True)\n"
            f'seen = pathlib.Path({str(seen)!r})\n'
            f'deadline = time.monotonic() + {STREAM_WAIT_S}\n'
            'while not seen.exists() and time.monotonic() < deadline:\n'
            '    time.sleep(0.01)\n'
            f"print('late', file=sys.{stream}, flush=True)\n"
            'sys.exit(0 if seen.exists() else 1)\n')
    rc, row = invoke(tmp_path, code, None)
    assert rc == CLEAN, f'子程序還在跑的時候，它印到 {stream} 的那一句沒有沖到 log'
    assert bytes(log.data).splitlines() == [b'early', b'late']
    assert row[f'{stream}_tail'] == ['early', 'late']


def test_a_closed_log_is_tool_broken_and_does_not_hang(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """log 那一頭先關了：轉不出去也要把子程序的輸出讀完（不讀的話它寫滿管線就卡住、這一層永遠等不到），
    然後回 2、不寫片段——轉不完整的一步不能留一片看起來完整的收據。輸出刻意大於管線容量。"""
    monkeypatch.setattr(sys, 'stdout', _stream(_Closed()))
    rc = record_step.main(['--name', 'pytest', '--out-dir', str(tmp_path / 'steps'), '--',
                           sys.executable, '-c', f"import sys; sys.stdout.write('x' * {CLOSED_LOG_BYTES}); sys.exit(1)"])
    assert rc == TOOL_BROKEN
    assert not (tmp_path / 'steps' / 'pytest.json').exists()
