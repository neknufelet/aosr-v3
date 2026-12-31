"""整跑只讀一次固定提交的成功收據，輸出不可分歧的耗時快照。"""
from __future__ import annotations

import argparse
import json
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from governance.exit_codes import TOOL_BROKEN, ToolBroken, note
from governance.git_range import EVENT_ENV
from governance.shard_timing import (
    first_parent_chain, from_snapshot, history_sha, nearest_success, normalise, resolve_snapshot, select_run, speed_factor,
)
from governance.status.shard_balance import read_timing_junits
from governance.test_picker.git_tree import GitTree
from governance.test_picker.tiers import FULL, decide, full
from governance.verify_shards import Registry, load_registry


# 平台一時回 5xx，先再讀幾次才退回（#1531 那一跑一次 502 就退回預設分法，分片撞 30 分上限；票 #1536）。
# 同一個讀取每次等的秒數依序是 PLATFORM_RETRY_WAITS；整跑所有讀取加起來最多重讀 PLATFORM_RETRY_BUDGET 次，
# 用完就照舊交給整跑退回。逾時、4xx 與格式錯不重讀。最壞多花：每次重讀等 15 秒加讀 30 秒逾時，乘總次數，
# 約 3 分鐘，耗時前置工作上限 10 分鐘裝得下；沒有總次數，十幾個讀取各自時好時壞，會把前置工作拖到被砍、整跑變紅。
PLATFORM_RETRY_WAITS = (5.0, 15.0)
PLATFORM_RETRY_BUDGET = 4
TRANSIENT = re.compile(r'HTTP 5\d\d')


class RetryBudget:
    """整跑共用的重讀次數；每個讀取各自的等法照 PLATFORM_RETRY_WAITS，但總數不超過這一份。"""

    def __init__(self, retries: int = PLATFORM_RETRY_BUDGET) -> None:
        self.left = retries


def command(argv: list[str], *, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
            sleep: Callable[[float], None] = time.sleep, budget: RetryBudget | None = None) -> str:
    """只讀平台指令；平台一時回 5xx 先重讀（整跑共用次數），其餘網路、逾時、非零交給整跑退回處理。"""
    shared = RetryBudget() if budget is None else budget
    for wait in (*PLATFORM_RETRY_WAITS, None):
        try:
            result = run(argv, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ToolBroken(f'歷史收據平台讀取失敗：{exc}') from exc
        if not result.returncode:
            return result.stdout
        failure = f'歷史收據平台讀取回 {result.returncode}：{result.stderr[:300]}'
        if not TRANSIENT.search(result.stderr):
            raise ToolBroken(failure)
        if wait is None:
            raise ToolBroken(f'{failure}（重讀 {len(PLATFORM_RETRY_WAITS)} 次仍失敗）')
        if shared.left <= 0:
            raise ToolBroken(f'{failure}（整跑重讀 {PLATFORM_RETRY_BUDGET} 次已用完）')
        shared.left -= 1
        _clear_download(argv)
        sleep(wait)
    raise AssertionError('不會走到這裡')


def _clear_download(argv: list[str]) -> None:
    """下載到一半壞掉的資料夾先清掉，重讀才不會撞到半份舊檔。"""
    if argv[:3] == ['gh', 'run', 'download'] and '--dir' in argv[:-1]:
        shutil.rmtree(argv[argv.index('--dir') + 1], ignore_errors=True)


# 起點那顆主線驗證沒成功時，連起點看幾顆（#1059）：11-10 主線往回第二十顆是 11-06 合的，約四天；再往前的秒數多半已經過時。
ANCESTOR_LIMIT = 20
# 提交清單一次拿幾筆（GitHub 一頁的上限）。清單照時間排、不只第一父鏈：一支整批合併帶進幾十顆分支提交，
# 只拿 ANCESTOR_LIMIT 筆時第一父鏈第三顆就掉出清單（12-04 主線 7efc5900 只走到 2 顆，整跑退回路徑雜湊，shard-a 跑 27 分被砍）。
# 只讀一頁：一支合併帶進九十幾顆以上的分支提交時仍會斷在這一頁裡，照舊退回（同一天那一顆用 100 筆走得到 11 顆）。
COMMIT_PAGE = 100


def locate(sha: str, repository: str, branch: str, *, call: Callable[[list[str]], str] = command) -> str:
    """起點沒有成功主線驗證時，沿第一父鏈找最近一顆有的祖先；找不到交給整跑退回。"""
    commits = json.loads(call(['gh', 'api', f'repos/{repository}/commits?sha={sha}&per_page={COMMIT_PAGE}']))
    rows = json.loads(call(['gh', 'run', 'list', '--repo', repository, '--workflow', 'verify.yml', '--branch', branch,
                            '--event', 'push', '--status', 'success', '--limit', '100',
                            '--json', 'databaseId,headSha,headBranch,event,status,conclusion']))
    if (not isinstance(commits, list) or any(not isinstance(row, dict) for row in commits)
            or not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)):
        raise ToolBroken('祖先提交或主線跑清單格式錯')
    return nearest_success(first_parent_chain(commits, sha, ANCESTOR_LIMIT), rows, branch)


def read_cloud(sha: str, repository: str, branch: str, files: tuple[str, ...], *,
               call: Callable[[list[str]], str] = command,
               cpu_speed: Sequence[tuple[str, float]] = ()) -> tuple[str, dict[str, float]]:
    """跑號、嘗試號與分片清單全部固定；漏一片或失敗都不採用局部秒數。各片秒數先除那一片機型的係數再合起來（#2252）。"""
    rows = json.loads(call(['gh', 'run', 'list', '--repo', repository, '--workflow', 'verify.yml', '--commit', sha,
                            '--branch', branch, '--event', 'push', '--status', 'success', '--limit', '100',
                            '--json', 'databaseId,headSha,headBranch,event,status,conclusion']))
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ToolBroken('歷史收據跑清單格式錯')
    run_id = select_run(rows, sha, branch)
    endpoint = f'repos/{repository}/actions/runs/{run_id}'
    run = json.loads(call(['gh', 'api', endpoint]))
    if not isinstance(run, dict) or any(run.get(key) != value for key, value in
                                       [('head_sha', sha), ('head_branch', branch), ('event', 'push'),
                                        ('status', 'completed'), ('conclusion', 'success')]):
        raise ToolBroken('歷史收據那一跑已非該提交完成成功的主線推送')
    attempt = run.get('run_attempt')
    if type(attempt) is not int or attempt < 1:
        raise ToolBroken('歷史收據嘗試號格式錯')
    jobs = json.loads(call(['gh', 'api', f'{endpoint}/attempts/{attempt}/jobs?per_page=100']))
    if not isinstance(jobs, dict) or not isinstance(jobs.get('jobs'), list):
        raise ToolBroken('歷史收據工作清單格式錯')
    shards = sorted(row['name'] for row in jobs['jobs'] if isinstance(row, dict)
                    and isinstance(row.get('name'), str) and row['name'].startswith('shard-') and row.get('conclusion') == 'success')
    if not shards or len(set(shards)) != len(shards):
        raise ToolBroken('歷史收據缺成功分片或片名重複')
    with TemporaryDirectory(prefix='aosr-shard-history-') as temporary:
        root = Path(temporary)
        times: dict[str, float] = {}
        for shard in shards:
            out = root / 'download' / shard
            call(['gh', 'run', 'download', run_id, '--repo', repository,
                  '--name', f'receipts-{run_id}-{attempt}-{shard}', '--dir', str(out)])
            check_binding(out, run_id, attempt, shard)
            target = root / 'history' / shard / shard
            target.mkdir(parents=True)
            try:
                shutil.copyfile(out / 'shard' / 'junit.xml', target / 'junit.xml')
            except OSError as exc:
                raise ToolBroken(f'歷史收據缺分片考卷：{shard}：{exc}') from exc
            machine = machine_name(out)
            note(f'{shard} 上一跑的機型 {machine or "讀不到"}，秒數除以 {speed_factor(machine, cpu_speed)}')
            for file, seconds in normalise(read_timing_junits(root / 'history' / shard, files), machine, cpu_speed).items():
                times[file] = times.get(file, 0.0) + seconds
        return run_id, times


# 考卷結束時 pytest 印的機型行（tests/conftest.py 的 machine_lines），抄寫員收在 stdout_tail。
MACHINE = re.compile(r'機器：([^；\n]+)；avx512f：[^\n]*')


def machine_name(out: Path) -> str | None:
    """這一片跑在哪一型機器；舊收據沒有、讀不懂、或不是剛好一行都回空，交給係數 1.0，不讓整跑退回。"""
    try:
        row = json.loads((out / 'steps' / 'pytest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    tail = row.get('stdout_tail') if isinstance(row, dict) else None
    lines = tail if isinstance(tail, list) else tail.splitlines() if isinstance(tail, str) else []
    found = [match[1].strip() for line in lines if isinstance(line, str) and (match := MACHINE.fullmatch(line))]
    return found[0] or None if len(found) == 1 else None


def check_binding(out: Path, run_id: str, attempt: int, shard: str) -> None:
    """歷史秒數也必須是正式考卷結束那份位元組；合法但被改秒數的文件同樣拒收。"""
    try:
        row = json.loads((out / 'steps' / 'pytest.json').read_text(encoding='utf-8'))
        content = (out / 'shard' / 'junit.xml').read_bytes()
    except (OSError, ValueError) as exc:
        raise ToolBroken(f'歷史收據綁定讀不開：{exc}') from exc
    if (not isinstance(row, dict) or row.get('exit_code') != 0 or row.get('run_id') != run_id
            or row.get('run_attempt') != str(attempt) or row.get('job') != shard
            or not isinstance(row.get('output'), dict)):
        raise ToolBroken('歷史收據綁定身分不正確')
    output = row['output']
    if output.get('bytes') != len(content) or output.get('sha256') != hashlib.sha256(content).hexdigest():
        raise ToolBroken('歷史收據綁定位元組不同')


def with_plan(snapshot: dict[str, object], plan: dict[str, object], files: Sequence[str],
              registry: Registry) -> dict[str, object]:
    """把檔位計畫併進共用快照；窄檔位只留用得到的秒數，而且要先分得出每片一支，分不出就升全套。"""
    if plan['tier'] == FULL:
        return {**snapshot, 'plan': plan}
    tests = set(cast(list[str], plan['tests']))
    times = {file: value for file, value in cast(dict[str, float], snapshot['times']).items() if file in tests}
    narrowed = dict(snapshot, times=times, plan=plan)
    if snapshot['timing_source'] == 'history' and not times:
        return {**snapshot, 'plan': full('升全套：挑到的考卷都沒有歷史秒數')}
    try:
        from_snapshot(files, registry, narrowed)
    except ToolBroken as exc:
        return {**snapshot, 'plan': full(f'升全套：窄檔位分不成片：{exc}'[:500])}
    return narrowed


def registered_speed() -> tuple[tuple[str, float], ...]:
    """登記簿的機型係數；登記簿讀不開時秒數照原樣用（檔位計畫那一步會因此升全套並寫明理由）。"""
    try:
        return load_registry(Path('governance/verify-shards.toml')).cpu_speed
    except ToolBroken as exc:
        note(f'機型係數讀不到，秒數不換算：{exc}')
        return ()


def planned(snapshot: dict[str, object], files: Sequence[str]) -> dict[str, object]:
    """照目前這棵樹與事件算檔位；登記簿或 git 讀不到就全套，不准靠猜降級。"""
    try:
        registry = load_registry(Path('governance/verify-shards.toml'))
        with GitTree(Path.cwd()) as git:
            plan = decide(git, registry, os.environ.get(EVENT_ENV, ''), os.environ)
        return with_plan(snapshot, plan, files, registry)
    except (OSError, ToolBroken) as exc:
        return {**snapshot, 'plan': full(f'升全套：{exc}'[:500])}


def main(argv: Sequence[str] | None = None) -> int:
    """歷史不可用回零並明記退回；事件或共同輸出通道壞掉則回二，不造假快照。"""
    argparse.ArgumentParser(description='固定本跑的共用歷史耗時快照').parse_args(argv)
    try:
        event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text(encoding='utf-8'))
        if not isinstance(event, dict):
            raise ToolBroken('事件必須是物件')
        repository = os.environ['GITHUB_REPOSITORY']
        branch = os.environ['AOSR_DEFAULT_BRANCH']
        files = tuple(sorted(path.as_posix() for path in Path('tests').rglob('test_*.py')))
        budget = RetryBudget()
        cpu_speed = registered_speed()
        def call(argv: list[str]) -> str:
            return command(argv, budget=budget)
        def reader(sha: str) -> tuple[str, dict[str, float]]:
            return read_cloud(sha, repository, branch, files, call=call, cpu_speed=cpu_speed)
        def ancestor(sha: str) -> str:
            return locate(sha, repository, branch, call=call)
        snapshot = resolve_snapshot(cast(dict[str, object], event), reader, ancestor)
        snapshot = planned(snapshot, files)
        plan = cast(dict[str, object], snapshot['plan'])
        note(f"檔位 {plan['tier']}：{plan['reason']}；考卷 {len(cast(list[str], plan['tests'])) or '全套'}")
        encoded = json.dumps(snapshot, ensure_ascii=True, sort_keys=True, separators=(',', ':'))
        with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as stream:
            stream.write(f'snapshot={encoded}\n')
        note(f"耗時來源 {snapshot['timing_source']}（全片共用）：{snapshot['reason'] or snapshot['run_id']}")
        base = history_sha(cast(dict[str, object], event))
        if snapshot['timing_source'] == 'history' and snapshot['sha'] != base:
            note(f"起點 {base} 沒有已完成而且成功的主線驗證，秒數改用最近一顆有的祖先 {snapshot['sha']}")
    except (KeyError, OSError, ValueError, ToolBroken) as exc:
        note(f'共同耗時快照回 2（工具自壞）：{exc}')
        return TOOL_BROKEN
    return 0


if __name__ == '__main__':
    sys.exit(main())
