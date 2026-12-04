"""快到 job 上限時先收掉那一步：收手時刻怎麼算、量不到就不動、到點真的收掉整棵子行程樹。全用本題自己的假 /proc 與子行程。"""
from __future__ import annotations

import functools
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from governance.exit_codes import ToolBroken
from governance.status import job_deadline, record_step

WORKFLOW = 'jobs:\n  shard-a:\n    timeout-minutes: 30\n    runs-on: x\n  other:\n    runs-on: x\n'
# 平台給的 GITHUB_WORKFLOW_REF 長相：倉庫名接著 workflow 檔在倉庫裡的路徑，再接 @ref（拼起來寫，免得被當成本倉庫的路徑引用）。
REF = 'owner/repo/' + '.github/workflows/' + 'verify.yml@refs/pull/1/merge'
# 假 /proc 的開機時刻與 Runner.Worker 啟動的時脈數（stat 第 22 格）。
BOOT = 1_000_000
WORKER_TICKS = 500
# 子行程睡多久：遠長於收手時刻，沒被收掉這一題就會等滿而紅。
CHILD_SLEEP_S = 60
# 收手之後最多等幾秒（中斷照常收掉的話一秒內就結束）。
STOP_WAIT_S = 20


def _proc(tmp_path: Path, chain: list[tuple[int, int, str]]) -> Path:
    """假 /proc：chain 是（pid, 父 pid, 名字），名字故意帶空白與括號。"""
    root = tmp_path / 'proc'
    root.mkdir()
    (root / 'stat').write_text(f'cpu 1 2 3\nbtime {BOOT}\n')
    for pid, parent, name in chain:
        folder = root / str(pid)
        folder.mkdir()
        (folder / 'comm').write_text(name + '\n')
        fields = ['S', str(parent)] + ['0'] * 17 + [str(WORKER_TICKS)] + ['0'] * 10
        (folder / 'stat').write_text(f'{pid} ({name}) ' + ' '.join(fields) + '\n')
    return root


def _workspace(tmp_path: Path, text: str = WORKFLOW) -> Path:
    folder = tmp_path / 'ws' / '.github' / 'workflows'
    folder.mkdir(parents=True)
    (folder / 'verify.yml').write_text(text)
    return tmp_path / 'ws'


def _env(workspace: Path, **extra: str) -> dict[str, str]:
    return {'GITHUB_ACTIONS': 'true', 'GITHUB_JOB': 'shard-a', 'GITHUB_WORKFLOW_REF': REF,
            'GITHUB_WORKSPACE': str(workspace), **extra}


def test_stop_time_is_job_start_plus_cap_minus_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _proc(tmp_path, [(10, 1, 'Runner.Worker'), (20, 10, 'bash'), (30, 20, 'py (x) y')])
    monkeypatch.setattr(job_deadline, 'job_started_at', functools.partial(job_deadline.job_started_at, pid=30))
    deadline, why = job_deadline.stop_at(_env(_workspace(tmp_path)), root)
    started = BOOT + WORKER_TICKS / os.sysconf('SC_CLK_TCK')
    assert deadline == started + 30 * 60 - job_deadline.STOP_BEFORE_CAP_S
    assert '30 分鐘' in why


@pytest.mark.parametrize('case', ['not-actions', 'no-job-env', 'no-cap', 'unknown-job', 'no-worker', 'bad-yaml'])
def test_no_stop_time_when_anything_is_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """量不到就照原本那樣跑，不猜一個時刻。"""
    names = 'bash' if case == 'no-worker' else 'Runner.Worker'
    root = _proc(tmp_path, [(10, 1, names), (30, 10, 'python')])
    monkeypatch.setattr(job_deadline, 'job_started_at', functools.partial(job_deadline.job_started_at, pid=30))
    text = {'no-cap': WORKFLOW.replace('    timeout-minutes: 30\n', ''), 'bad-yaml': 'jobs: [\n'}.get(case, WORKFLOW)
    env = _env(_workspace(tmp_path, text))
    if case == 'not-actions':
        env['GITHUB_ACTIONS'] = 'false'
    if case == 'no-job-env':
        del env['GITHUB_JOB']
    if case == 'unknown-job':
        env['GITHUB_JOB'] = 'other'
    deadline, why = job_deadline.stop_at(env, root)
    assert deadline is None and why


def test_descendants_walk_the_whole_tree(tmp_path: Path) -> None:
    root = _proc(tmp_path, [(10, 1, 'a'), (20, 10, 'b'), (21, 10, 'c'), (30, 20, 'd'), (40, 1, 'other')])
    assert list(job_deadline.descendants(10, root)) == [20, 21, 30]


def test_resource_line_names_memory_and_biggest_processes() -> None:
    line = job_deadline.resource_line()
    assert '可用記憶體' in line and '置換區已用' in line and 'MB' in line.split('最大：', 1)[1]


@pytest.mark.parametrize('ignores_interrupt', [False, True, 'orphan'], ids=['interrupt', 'needs-kill', 'orphan'])
def test_step_is_stopped_before_the_job_cap_and_not_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capfd: pytest.CaptureFixture[str],
                                                            ignores_interrupt: bool | str) -> None:
    """到收手時刻：送中斷給整棵子行程樹（含孫行程），不理中斷的等一下強制收掉；這一步記成沒跑完（工具自壞），不留片段。
    orphan：子程序一收到中斷就死、孫行程不理中斷又佔著輸出管線——孫行程變成孤兒，也要找得到、收得掉，不卡到上限。"""
    monkeypatch.setattr(record_step, 'stop_at', lambda environ: (time.time() + 1, '本題給的時刻'))
    monkeypatch.setattr(record_step, 'Watch', functools.partial(job_deadline.Watch, grace=0.5))
    # 考卷行程不當孤兒收容者（不然死掉的孫行程會變成沒人收的殭屍掛在這裡）；孤兒靠送中斷那一刻記下的名單收，收容者另一題考。
    monkeypatch.setattr(record_step, 'become_subreaper', lambda: False)
    ignore = 'import signal; signal.signal(signal.SIGINT, signal.SIG_IGN); ' if ignores_interrupt else ''
    grandchild = f'{ignore}import time; time.sleep({CHILD_SLEEP_S})'
    if ignores_interrupt == 'orphan':
        ignore = ''
    code = (f'import subprocess, sys, time; {ignore}'
            f'print(subprocess.Popen([sys.executable, "-c", {grandchild!r}]).pid, flush=True); '
            f'time.sleep({CHILD_SLEEP_S})')
    # 呼叫者自己的另一支子行程不屬於這一步：收手只收這一步的樹，不准波及它。
    sibling = subprocess.Popen([sys.executable, '-c', f'import time; time.sleep({CHILD_SLEEP_S})'])
    clock = time.monotonic()
    try:
        with pytest.raises(ToolBroken, match='先收掉'):
            record_step.run_child([sys.executable, '-c', code], 'pytest', 5, environ={'GITHUB_ACTIONS': 'true'})
        assert time.monotonic() - clock < STOP_WAIT_S
        assert sibling.poll() is None, '收手波及了呼叫者自己的另一支子行程'
    finally:
        sibling.kill()
        sibling.wait()
    out, err = capfd.readouterr()
    assert '快到 job 上限' in err and '可用記憶體' in err and '收手時刻' in err
    grandchild_pid = int(out.split()[0])
    for _ in range(100):  # 孫行程被收掉之後由 init 收屍，給它一點時間
        try:
            os.kill(grandchild_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail(f'孫行程 {grandchild_pid} 還活著：收手沒有收到整棵子行程樹')


def test_without_a_stop_time_the_step_runs_to_the_end(monkeypatch: pytest.MonkeyPatch,
                                                      capfd: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(record_step, 'stop_at', lambda environ: (None, '本題沒有時刻'))
    fragment = record_step.run_child([sys.executable, '-c', 'import time; time.sleep(1); print("done")'], 'x', 5,
                                     environ={'GITHUB_ACTIONS': 'true'})
    assert fragment.exit_code == 0 and fragment.stdout_tail == ('done',)
    assert '收手時刻：沒有（本題沒有時刻）' in capfd.readouterr().err


def test_orphans_hang_back_onto_the_subreaper() -> None:
    """當上孤兒收容者之後，子程序先死留下的孫行程掛回這一支，收手時從這裡往下找得到。在另一支行程裡考，不改考卷行程本身。"""
    probe = (
        'import os, subprocess, sys, time\n'
        'from governance.status.job_deadline import become_subreaper, descendants\n'
        'assert become_subreaper()\n'
        'child = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; '
        "print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']).pid)\"], stdout=subprocess.PIPE, text=True)\n"
        'grandchild = int(child.stdout.readline())\n'
        'child.wait()\n'
        'assert grandchild in descendants(os.getpid()), descendants(os.getpid())\n'
        'os.kill(grandchild, 9)\n'
    )
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, timeout=STOP_WAIT_S)
    assert done.returncode == 0, done.stderr
