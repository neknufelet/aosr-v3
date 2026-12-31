"""共同耗時快照的雲端邊界；只注入合成的平台回覆與暫存檔。"""
from __future__ import annotations

import json
import hashlib
import subprocess
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest

from governance.status import shard_history as subject
from governance.exit_codes import ToolBroken

ROOT = Path(__file__).resolve().parents[1]
SHA = 'a' * 40
FILES = tuple(f'tests/test_{letter}.py' for letter in 'ab')


def transport(argv: list[str]) -> str:
    """固定成功一跑、兩片；模擬下載內容，不碰網路。"""
    if argv[:3] == ['gh', 'run', 'list']:
        return json.dumps([{'databaseId': 42, 'headSha': SHA, 'headBranch': 'main', 'event': 'push',
                            'status': 'completed', 'conclusion': 'success'}])
    if argv[:2] == ['gh', 'api']:
        if argv[2].endswith('/jobs?per_page=100'):
            return json.dumps({'jobs': [{'name': name, 'conclusion': 'success'} for name in ('shard-a', 'shard-b', 'verify')]})
        return json.dumps({'run_attempt': 2, 'head_sha': SHA, 'status': 'completed', 'conclusion': 'success',
                           'head_branch': 'main', 'event': 'push'})
    if argv[:3] == ['gh', 'run', 'download']:
        folder = Path(argv[argv.index('--dir') + 1]) / 'shard'
        folder.mkdir(parents=True)
        file = 'a' if 'shard-a' in argv[argv.index('--name') + 1] else 'b'
        (folder / 'junit.xml').write_text(f'<testsuite><testcase classname="tests.test_{file}" name="test_one" time="3"/></testsuite>')
        content = (folder / 'junit.xml').read_bytes()
        steps = folder.parent / 'steps'
        steps.mkdir()
        (steps / 'pytest.json').write_text(json.dumps({'exit_code': 0, 'run_id': '42', 'run_attempt': '2',
                                                      'job': f'shard-{file}', 'output': {'bytes': len(content),
                                                      'sha256': hashlib.sha256(content).hexdigest()}}))
        return ''
    raise AssertionError(argv)


def test_cloud_receipts_are_pinned_to_one_successful_attempt() -> None:
    assert subject.read_cloud(SHA, 'owner/repo', 'main', FILES, call=transport) == ('42', dict.fromkeys(FILES, 3.0))


def with_tail(tails: dict[str, object]) -> Callable[[list[str]], str]:
    """在合成收據的考卷紀錄上補（或弄壞）輸出尾巴；機型那一行就住在尾巴裡。"""
    def call(argv: list[str]) -> str:
        result = transport(argv)
        if argv[:3] == ['gh', 'run', 'download']:
            path = Path(argv[argv.index('--dir') + 1]) / 'steps' / 'pytest.json'
            row = json.loads(path.read_text())
            if row['job'] in tails:
                path.write_text(json.dumps({**row, 'stdout_tail': tails[row['job']]}))
        return result
    return call


def machine(name: str) -> list[str]:
    """跟 tests/conftest.py 印的那一行同一種寫法（12-31 雲端收據原文）。"""
    return ['[100%]', f'機器：{name}；avx512f：沒有', 'numpy 實際用到的向量指令：X86_V3', '1470 passed in 830.99s']


SPEED = (('AMD EPYC 7763 64-Core Processor', 1.25), ('AMD EPYC 9V45 96-Core Processor', 0.8))


def test_seconds_are_divided_by_the_speed_of_the_machine_that_shard_ran_on(capsys: pytest.CaptureFixture[str]) -> None:
    """#2252：兩片各自除各自的機型係數；收據紀錄看得到每片是哪一型、除了多少。"""
    call = with_tail({'shard-a': machine(SPEED[0][0]), 'shard-b': machine(SPEED[1][0])})
    run_id, times = subject.read_cloud(SHA, 'owner/repo', 'main', FILES, call=call, cpu_speed=SPEED)
    assert run_id == '42' and times == pytest.approx({FILES[0]: 3.0 / 1.25, FILES[1]: 3.0 / 0.8})
    printed = capsys.readouterr().err
    assert 'shard-a' in printed and SPEED[0][0] in printed and '1.25' in printed


def test_the_official_entry_divides_by_the_registered_speeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """從正式入口 ``main`` 走到輸出的快照：係數讀真的登記簿，兩片各自除各自的機型。入口漏傳係數表這題要紅。"""
    registered = tomllib.loads((ROOT / 'governance' / 'verify-shards.toml').read_text(encoding='utf-8'))['cpu_speed']
    slow, fast = max(registered, key=registered.__getitem__), min(registered, key=registered.__getitem__)
    assert registered[slow] > 1 > registered[fast], '兩片要除不同的數，漏傳或傳錯才看得出來'
    real = {'a': 'tests/test_git_range.py', 'b': 'tests/test_shard_history.py'}
    receipts = with_tail({'shard-a': machine(slow), 'shard-b': machine(fast)})

    def call(argv: list[str], *, budget: subject.RetryBudget) -> str:
        if argv[:2] == ['gh', 'api'] and '/commits?' in argv[2]:
            return json.dumps([{'sha': SHA, 'parents': []}])
        result = receipts(argv)
        if argv[:3] == ['gh', 'run', 'download']:
            folder = Path(argv[argv.index('--dir') + 1])
            junit, step = folder / 'shard' / 'junit.xml', folder / 'steps' / 'pytest.json'
            text = junit.read_text()
            for letter, file in real.items():
                text = text.replace(f'tests.test_{letter}"', f'tests.{Path(file).stem}"')
            junit.write_text(text)
            output = {'bytes': len(text.encode()), 'sha256': hashlib.sha256(text.encode()).hexdigest()}
            step.write_text(json.dumps({**json.loads(step.read_text()), 'output': output}))
        return result

    event, output = tmp_path / 'event.json', tmp_path / 'output'
    event.write_text(json.dumps({'before': SHA}))
    for key, value in {'GITHUB_EVENT_PATH': str(event), 'GITHUB_OUTPUT': str(output), 'GITHUB_EVENT_NAME': 'push',
                       'GITHUB_REPOSITORY': 'owner/repo', 'AOSR_DEFAULT_BRANCH': 'main'}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(subject, 'command', call)
    monkeypatch.chdir(ROOT)
    assert subject.main([]) == 0
    snapshot = json.loads(output.read_text().removeprefix('snapshot='))
    assert snapshot['timing_source'] == 'history'
    assert snapshot['times'] == pytest.approx({real['a']: 3.0 / registered[slow], real['b']: 3.0 / registered[fast]})


def test_every_shard_on_one_machine_type_keeps_the_relative_weights() -> None:
    call = with_tail({'shard-a': machine(SPEED[0][0]), 'shard-b': machine(SPEED[0][0])})
    _, times = subject.read_cloud(SHA, 'owner/repo', 'main', FILES, call=call, cpu_speed=SPEED)
    assert times == pytest.approx(dict.fromkeys(FILES, 3.0 / 1.25))


@pytest.mark.parametrize('tail', [
    None, [], ['1470 passed'], machine('沒登記的新機型'), machine('未知'), machine(SPEED[0][0]) * 2, 7, [None, 3],
    ['機器：；avx512f：有'], [f'題目印出 機器：{SPEED[0][0]}；avx512f：有'],
], ids=['空值', '空清單', '沒有機型行', '新機型', '讀不到型號', '兩行機型', '不是清單', '清單裡不是字', '型號空白', '不在行首'])
def test_unreadable_machine_falls_back_to_the_recorded_seconds(tail: object) -> None:
    """#2252：缺機型、認不得、不唯一，都用 1.0；另一片照樣除，不因為一片讀不到就整跑退回。"""
    call = with_tail({'shard-a': tail, 'shard-b': machine(SPEED[1][0])})
    _, times = subject.read_cloud(SHA, 'owner/repo', 'main', FILES, call=call, cpu_speed=SPEED)
    assert times == pytest.approx({FILES[0]: 3.0, FILES[1]: 3.0 / 0.8})


@pytest.mark.parametrize('broken', ['network', 'download', 'failed-run', 'missing-shard'])
def test_partial_cloud_history_is_never_accepted(broken: str) -> None:
    def call(argv: list[str]) -> str:
        if broken == 'network':
            raise ToolBroken('網路失敗')
        if broken == 'download' and argv[:3] == ['gh', 'run', 'download']:
            raise ToolBroken('收據下載失敗')
        raw = transport(argv)
        if broken == 'failed-run' and argv[:2] == ['gh', 'api'] and '/jobs?' not in argv[2]:
            return raw.replace('"success"', '"failure"')
        if broken == 'missing-shard' and argv[:2] == ['gh', 'api'] and '/jobs?' in argv[2]:
            return json.dumps({'jobs': [{'name': 'verify', 'conclusion': 'success'}]})
        return raw
    with pytest.raises(ToolBroken):
        subject.read_cloud(SHA, 'owner/repo', 'main', FILES, call=call)


def test_cli_network_failure_writes_one_fallback_and_returns_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    event = tmp_path / 'event.json'
    event.write_text(json.dumps({'before': SHA}))
    output = tmp_path / 'output'
    output.write_text('')
    for key, value in {'GITHUB_EVENT_PATH': str(event), 'GITHUB_OUTPUT': str(output),
                       'GITHUB_REPOSITORY': 'owner/repo', 'AOSR_DEFAULT_BRANCH': 'main'}.items():
        monkeypatch.setenv(key, value)
    def broken(argv: list[str], *, budget: subject.RetryBudget) -> str:
        raise ToolBroken('網路失敗')
    monkeypatch.setattr(subject, 'command', broken)
    monkeypatch.chdir(tmp_path)
    assert subject.main([]) == 0
    snapshot = json.loads(output.read_text().removeprefix('snapshot='))
    assert snapshot['timing_source'] == 'fallback'
    assert '網路失敗' in snapshot['reason']
    assert 'fallback' in capsys.readouterr().err


def test_valid_xml_with_changed_seconds_is_corrupt_history() -> None:
    def tamper(argv: list[str]) -> str:
        result = transport(argv)
        if argv[:3] == ['gh', 'run', 'download']:
            path = Path(argv[argv.index('--dir') + 1]) / 'shard' / 'junit.xml'
            path.write_text(path.read_text().replace('time="3"', 'time="300"'))
        return result
    with pytest.raises(ToolBroken, match='綁定'):
        subject.read_cloud(SHA, 'owner/repo', 'main', FILES, call=tamper)


def test_locate_walks_first_parents_to_nearest_successful_mainline_run() -> None:
    """#1059：起點那顆沒有成功主線驗證時，用一次提交清單、一次跑清單找最近的祖先；上限外的不算。"""
    base, parent = 'b' * 40, SHA
    calls: list[list[str]] = []
    def call(argv: list[str]) -> str:
        calls.append(argv)
        if argv[:2] == ['gh', 'api']:
            assert argv[2] == f'repos/owner/repo/commits?sha={base}&per_page={subject.COMMIT_PAGE}'
            return json.dumps([{'sha': base, 'parents': [{'sha': parent}]}, {'sha': parent, 'parents': []}])
        return transport(argv)
    assert subject.locate(base, 'owner/repo', 'main', call=call) == parent
    assert [argv[:3] for argv in calls] == [['gh', 'api', calls[0][2]], ['gh', 'run', 'list']]
    assert '--commit' not in calls[1]
    with pytest.raises(ToolBroken, match='共 1 顆'):
        subject.locate(SHA, 'owner/repo', 'main', call=lambda argv: json.dumps(
            [{'sha': SHA, 'parents': []}] if argv[:2] == ['gh', 'api'] else []))
    with pytest.raises(ToolBroken, match='格式錯'):
        subject.locate(SHA, 'owner/repo', 'main', call=lambda argv: json.dumps({'message': 'Not Found'}))


def test_locate_reaches_past_a_batch_merge_full_of_branch_commits() -> None:
    """12-04 主線 7efc5900：整批合併帶進一串分支提交，提交清單照時間排、它們排在第一父之前；清單只拿 20 筆時第一父鏈走兩顆就斷，
    整跑退回路徑雜湊。假的 API 照 per_page 截斷，第一父鏈要走得到隔著 25 顆分支提交的那顆成功祖先。"""
    base, parent, success = 'b' * 40, 'c' * 40, SHA
    side = [f'{index:040x}' for index in range(1, 26)]
    listing = ([{'sha': base, 'parents': [{'sha': parent}, {'sha': side[0]}]}]
               + [{'sha': sha, 'parents': [{'sha': after}]} for sha, after in zip(side, [*side[1:], parent], strict=True)]
               + [{'sha': parent, 'parents': [{'sha': success}]}, {'sha': success, 'parents': []}])
    def call(argv: list[str]) -> str:
        if argv[:2] == ['gh', 'api']:
            page = int(argv[2].rpartition('per_page=')[2])
            return json.dumps(listing[:page])
        return transport(argv)
    assert subject.locate(base, 'owner/repo', 'main', call=call) == success


def test_cli_names_the_ancestor_whose_seconds_it_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    base = 'b' * 40
    event = tmp_path / 'event.json'
    event.write_text(json.dumps({'before': base}))
    output = tmp_path / 'output'
    output.write_text('')
    for key, value in {'GITHUB_EVENT_PATH': str(event), 'GITHUB_OUTPUT': str(output),
                       'GITHUB_REPOSITORY': 'owner/repo', 'AOSR_DEFAULT_BRANCH': 'main'}.items():
        monkeypatch.setenv(key, value)
    budgets: set[int] = set()
    def call(argv: list[str], *, budget: subject.RetryBudget) -> str:
        budgets.add(id(budget))   # 整跑每個讀取共用同一份重讀次數
        if argv[:2] == ['gh', 'api'] and '/commits?' in argv[2]:
            return json.dumps([{'sha': base, 'parents': [{'sha': SHA}]}, {'sha': SHA, 'parents': []}])
        return transport(argv)
    monkeypatch.setattr(subject, 'command', call)
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'tests').mkdir()
    for file in FILES:
        (tmp_path / file).write_text('')
    assert subject.main([]) == 0
    snapshot = json.loads(output.read_text().removeprefix('snapshot='))
    assert (snapshot['timing_source'], snapshot['sha'], snapshot['run_id']) == ('history', SHA, '42')
    assert f'起點 {base}' in capsys.readouterr().err
    assert len(budgets) == 1


def _replies(*codes: tuple[int, str]) -> tuple[list[list[str]], Callable[..., subprocess.CompletedProcess[str]]]:
    """依序回合成的平台結果（離開碼、stderr）；成功那一次 stdout 固定為 ok。"""
    seen: list[list[str]] = []
    queue = list(codes)

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        code, stderr = queue.pop(0)
        return subprocess.CompletedProcess(argv, code, 'ok' if code == 0 else '', stderr)
    return seen, run


def test_a_passing_5xx_is_read_again_before_falling_back() -> None:
    waits: list[float] = []
    seen, run = _replies((1, 'gh: Server Error (HTTP 502)'), (1, 'gh: HTTP 503'), (0, ''))
    assert subject.command(['gh', 'api', 'x'], run=run, sleep=waits.append) == 'ok'
    assert len(seen) == 3 and waits == list(subject.PLATFORM_RETRY_WAITS)


def test_5xx_that_never_clears_still_falls_back_after_the_registered_reads() -> None:
    waits: list[float] = []
    codes = [(1, 'gh: Server Error (HTTP 502)')] * (len(subject.PLATFORM_RETRY_WAITS) + 1)
    seen, run = _replies(*codes)
    with pytest.raises(ToolBroken, match='HTTP 502'):
        subject.command(['gh', 'api', 'x'], run=run, sleep=waits.append)
    assert len(seen) == len(codes) and waits == list(subject.PLATFORM_RETRY_WAITS)


@pytest.mark.parametrize('stderr', ['gh: Not Found (HTTP 404)', 'error connecting to api.github.com'])
def test_other_failures_fall_back_at_once(stderr: str) -> None:
    waits: list[float] = []
    seen, run = _replies((1, stderr))
    with pytest.raises(ToolBroken):
        subject.command(['gh', 'api', 'x'], run=run, sleep=waits.append)
    assert len(seen) == 1 and waits == []


def test_a_retried_download_starts_from_an_empty_folder(tmp_path: Path) -> None:
    folder = tmp_path / 'download' / 'shard-a'
    calls: list[bool] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(folder.exists())
        if len(calls) == 1:
            (folder / 'shard').mkdir(parents=True)
            (folder / 'shard' / 'junit.xml').write_text('half')
            return subprocess.CompletedProcess(argv, 1, '', 'gh: Server Error (HTTP 502)')
        return subprocess.CompletedProcess(argv, 0, '', '')
    subject.command(['gh', 'run', 'download', '42', '--dir', str(folder)], run=run, sleep=lambda _: None)
    assert calls == [False, False]


@pytest.mark.parametrize('stderr', [
    'HTTP 502: Server Error (https://api.github.com/repos/o/r/actions/workflows/verify.yml/runs?branch=main)',
    'error downloading receipts-1-1-shard-f: HTTP 503: 503 Egress is over the account limit. (https://example.invalid/a)',
])
def test_the_list_and_download_wording_of_5xx_is_read_again(stderr: str) -> None:
    waits: list[float] = []
    seen, run = _replies((1, stderr), (0, ''))
    assert subject.command(['gh', 'run', 'list', 'x'], run=run, sleep=waits.append) == 'ok'
    assert len(seen) == 2 and waits == [subject.PLATFORM_RETRY_WAITS[0]]


def test_a_timeout_falls_back_at_once() -> None:
    attempts: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        attempts.append(argv)
        raise subprocess.TimeoutExpired(argv, 30)
    with pytest.raises(ToolBroken):
        subject.command(['gh', 'api', 'x'], run=run, sleep=lambda _: None)
    assert len(attempts) == 1


def test_all_reads_of_a_run_share_one_retry_budget() -> None:
    """十幾個讀取各自時好時壞，加起來不准把耗時前置工作拖到被砍：整跑重讀總數有上限，用完就退回。"""
    budget = subject.RetryBudget()
    waits: list[float] = []
    flaky = (1, 'gh: Server Error (HTTP 502)')
    for _ in range(subject.PLATFORM_RETRY_BUDGET // len(subject.PLATFORM_RETRY_WAITS)):
        _, run = _replies(*[flaky] * len(subject.PLATFORM_RETRY_WAITS), (0, ''))
        assert subject.command(['gh', 'api', 'x'], run=run, sleep=waits.append, budget=budget) == 'ok'
    seen, run = _replies(flaky, (0, ''))
    with pytest.raises(ToolBroken, match='已用完'):
        subject.command(['gh', 'api', 'x'], run=run, sleep=waits.append, budget=budget)
    assert len(seen) == 1 and len(waits) == subject.PLATFORM_RETRY_BUDGET


def test_snapshot_carries_the_plan_and_only_the_seconds_it_needs(tmp_path: Path) -> None:
    from governance.shard_timing import validate_snapshot
    from governance.verify_shards import load_registry
    from tests.test_verify_shards import write_registry
    registry = load_registry(write_registry(tmp_path))
    files = ('tests/test_verify_shards.py', *(f'tests/test_{letter}.py' for letter in 'abcdef'))
    snapshot: dict[str, object] = {'timing_source': 'history', 'run_id': '42', 'sha': SHA, 'reason': '',
                                   'times': dict.fromkeys(files, 3.0)}
    chosen = sorted(files[:4])
    plan: dict[str, object] = {'tier': 'gui', 'reason': '測試', 'tests': chosen}
    packed = subject.with_plan(snapshot, plan, files, registry)
    assert validate_snapshot(packed) and packed['plan'] == plan and packed['times'] == dict.fromkeys(chosen, 3.0)
    # 分不出每片一支、或計畫指到不存在的考卷，都要升全套並寫明理由，秒數原樣留著。
    for tests in ([files[1]], sorted([*files[:3], f'{files[1]}.gone'])):
        raised = subject.with_plan(snapshot, {**plan, 'tests': tests}, files, registry)
        got = raised['plan']
        assert isinstance(got, dict) and got['tier'] == 'full' and '升全套' in got['reason'], raised
        assert raised['times'] == snapshot['times']


def test_unreadable_registry_or_tree_means_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from governance.shard_timing import resolve_snapshot
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('GITHUB_EVENT_NAME', 'pull_request')
    plan = subject.planned(resolve_snapshot({'before': SHA}, lambda sha: ('42', {FILES[0]: 3.0})), FILES)['plan']
    assert isinstance(plan, dict) and plan['tier'] == 'full', plan
