"""共同耗時快照的雲端邊界；只注入合成的平台回覆與暫存檔。"""
from __future__ import annotations

import json
import hashlib
import subprocess
import time
import tomllib
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import cast

import pytest

from governance.status import shard_history as subject
from governance.exit_codes import CLEAN, ToolBroken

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
    from governance.shard_timing import validate_snapshot, with_plan
    from governance.verify_shards import load_registry
    from tests.test_verify_shards import write_registry
    registry = load_registry(write_registry(tmp_path))
    files = ('tests/test_verify_shards.py', *(f'tests/test_{letter}.py' for letter in 'abcdef'))
    snapshot: dict[str, object] = {'timing_source': 'history', 'run_id': '42', 'sha': SHA, 'reason': '',
                                   'times': dict.fromkeys(files, 3.0)}
    chosen = sorted(files[:4])
    plan: dict[str, object] = {'tier': 'gui', 'reason': '測試', 'tests': chosen}
    packed = with_plan(snapshot, plan, files, registry)
    assert validate_snapshot(packed) and packed['plan'] == plan and packed['times'] == dict.fromkeys(chosen, 3.0)
    # 分不出每片一支、或計畫指到不存在的考卷，都要升全套並寫明理由，秒數原樣留著。
    for tests in ([files[1]], sorted([*files[:3], f'{files[1]}.gone'])):
        raised = with_plan(snapshot, {**plan, 'tests': tests}, files, registry)
        got = raised['plan']
        assert isinstance(got, dict) and got['tier'] == 'full' and '升全套' in got['reason'], raised
        assert raised['times'] == snapshot['times']


def test_unreadable_registry_or_tree_means_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from governance.shard_timing import resolve_snapshot
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('GITHUB_EVENT_NAME', 'pull_request')
    plan = subject.planned(resolve_snapshot({'before': SHA}, lambda sha: ('42', {FILES[0]: 3.0})), FILES)['plan']
    assert isinstance(plan, dict) and plan['tier'] == 'full', plan


# ── 影子版逐題對帳（#2264）：只記不擋，任何狀況都回 0，原因寫進收據 ──

SHADOW_REGISTRY = (ROOT / 'governance/verify-shards.toml').read_text(encoding='utf-8')
ENGINE_FILE = 'tests/engine/test_gui_app.py'
GOVERNANCE_FILE = 'tests/test_shard_seal.py'
BEFORE = (f'{ENGINE_FILE}::test_kept', f'{ENGINE_FILE}::test_gone', f'{GOVERNANCE_FILE}::TestBox::test_old[1]')
AFTER = (f'{ENGINE_FILE}::test_kept', f'{GOVERNANCE_FILE}::TestBox::test_old[1]', f'{GOVERNANCE_FILE}::test_new')


def listing_of(nodes: Iterable[str]) -> bytes:
    from governance.status.shard_collect import listing
    return listing(nodes).encode()


def shadow_env(source: str = 'history') -> dict[str, str]:
    snapshot: dict[str, object] = ({'timing_source': 'history', 'run_id': '42', 'sha': SHA, 'reason': '', 'times': {FILES[0]: 1.0}} if source == 'history'
                else {'timing_source': 'fallback', 'run_id': None, 'sha': SHA, 'reason': '沒有成功主線', 'times': {}})
    return {'AOSR_TIMING_SNAPSHOT': json.dumps(snapshot), 'GITHUB_REPOSITORY': 'owner/repo', 'AOSR_DEFAULT_BRANCH': 'main'}


# 平台回的上一跑：第 2 次嘗試、主線推送、已完成成功。
PRIOR = {'run_attempt': 2, 'head_sha': SHA, 'head_branch': 'main', 'event': 'push', 'status': 'completed', 'conclusion': 'success'}


def shadow_manifest(raw: bytes) -> dict[str, object]:
    """上一跑 collect-1 的封存檔，手寫全部欄位。"""
    return {'schema': 1, 'repository': 'owner/repo', 'workflow_path': str(Path('owner/repo') / '.github' / 'workflows' / 'verify.yml'),
            'workflow_ref': 'refs/heads/main', 'event': 'push', 'run_id': '42', 'run_attempt': '2', 'job': 'collect-1',
            'collector': 'collect-1', 'github_sha': SHA, 'tested_sha': SHA,
            'expected': {'path': 'expected.jsonl', 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}}


def shadow_platform(raw: bytes, *, artifacts: tuple[dict[str, object], ...] = ({'expired': False},),
                    manifest: Mapping[str, object] | str | None = None, calls: list[list[str]] | None = None,
                    prior: Mapping[str, object] = PRIOR) -> Callable[[list[str]], str]:
    """合成平台：上一跑第 2 次嘗試、collect-1 的包；manifest 與那一跑的狀態可換成壞的。"""
    sealed = shadow_manifest(raw) if manifest is None else manifest

    def call(argv: list[str]) -> str:
        if calls is not None:
            calls.append(argv)
        if argv[:2] == ['gh', 'api']:
            return json.dumps({'artifacts': list(artifacts)} if 'artifacts?name=receipts-42-2-collect-1' in argv[2] else dict(prior))
        assert argv[:4] == ['gh', 'run', 'download', '42'] and argv[argv.index('--name') + 1] == 'receipts-42-2-collect-1'
        folder = Path(argv[argv.index('--dir') + 1]) / 'shard'
        folder.mkdir(parents=True)
        (folder / 'expected.jsonl').write_bytes(raw)
        (folder / 'manifest.json').write_text(sealed if isinstance(sealed, str) else json.dumps(sealed))
        return ''
    return call


def run_shadow(root: Path, monkeypatch: pytest.MonkeyPatch, call: Callable[[list[str]], str], *, now: bytes | None = None,
               env: Mapping[str, str] | None = None, seconds: int = 60) -> dict[str, object]:
    """在只有登記簿與這一跑清單的暫存樹跑一次；離開碼必須是 0，回收據。"""
    from governance.status import shard_shadow
    evidence = root / 'governance' / 'receipts' / 'shard'
    evidence.mkdir(parents=True)
    (root / 'governance/verify-shards.toml').write_text(SHADOW_REGISTRY, encoding='utf-8')
    if now is None:
        now = listing_of(AFTER)
    (evidence / 'expected.jsonl').write_bytes(now)
    monkeypatch.chdir(root)
    assert shard_shadow.main([], env=shadow_env() if env is None else env, call=call, seconds=seconds) == CLEAN
    record = json.loads((root / shard_shadow.OUT).read_text(encoding='utf-8'))
    assert (evidence / 'expected.jsonl').read_bytes() == now, '影子對帳不准碰封存好的清單'
    return cast(dict[str, object], record)


def test_shadow_names_added_and_deleted_tests_per_basket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    """真的刪了題也只是列名回 0；引擎籃與治理籃分開報，含參數的題名原樣印。"""
    record = run_shadow(tmp_path, monkeypatch, shadow_platform(listing_of(BEFORE)))
    assert record == {
        'status': 'compared', 'collected': {'tests.engine.': 1, 'tests.': 2},
        'previous': {'run_id': '42', 'run_attempt': 2, 'sha': SHA},
        'baskets': {
            'tests.': {'kept': 1, 'added': 1, 'deleted': 0, 'added_names': [f'{GOVERNANCE_FILE}::test_new'], 'deleted_names': []},
            'tests.engine.': {'kept': 1, 'added': 0, 'deleted': 1, 'added_names': [], 'deleted_names': [f'{ENGINE_FILE}::test_gone']}}}
    err = capsys.readouterr().err
    assert 'tests.engine. 保留 1、新增 A=0、刪除 D=1' in err and f'刪除 {ENGINE_FILE}::test_gone' in err
    assert 'tests. 保留 1、新增 A=1、刪除 D=0' in err and f'新增 {GOVERNANCE_FILE}::test_new' in err


def test_shadow_prints_a_few_names_and_keeps_all_of_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    from governance.status.shard_shadow import SHOWN
    many = tuple(f'{GOVERNANCE_FILE}::test_{index:03}' for index in range(SHOWN + 5))
    record = run_shadow(tmp_path, monkeypatch, shadow_platform(listing_of((*AFTER, *many))))
    assert cast(dict[str, dict[str, object]], record['baskets'])['tests.']['deleted_names'] == sorted(many)
    err = capsys.readouterr().err
    assert err.count(f'刪除 {GOVERNANCE_FILE}::test_') == SHOWN and '刪除還有 5 題' in err


@pytest.mark.parametrize('case', ['fallback', 'no-artifact', 'expired', 'old-format'])
def test_shadow_without_usable_history_is_a_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str], case: str) -> None:
    """第一次上線、收據過期、舊格式：都標「首跑／舊格式略過對照」並附原因，這一跑清點了幾題照樣記。"""
    raw = listing_of(BEFORE)
    call = shadow_platform(raw)
    if case == 'no-artifact':
        call = shadow_platform(raw, artifacts=())
    elif case == 'expired':
        call = shadow_platform(raw, artifacts=({'expired': True},))
    elif case == 'old-format':
        call = shadow_platform(raw, manifest={'schema': 2, 'run_id': '42', 'shard': 'shard-a'})
    record = run_shadow(tmp_path, monkeypatch, call, env=shadow_env('fallback' if case == 'fallback' else 'history'))
    assert record['status'] == 'skipped' and record['collected'] == {'tests.engine.': 1, 'tests.': 2}
    assert str(record['reason']).startswith('首跑／舊格式略過對照：') and str(record['reason']) in capsys.readouterr().err


@pytest.mark.parametrize('case,word', [
    ('network', '歷史收據平台讀取失敗'), ('html', 'JSONDecodeError'), ('tampered', '身分或封存對不上'), ('no-env', 'KeyError'),
    ('own-listing', '這一跑的逐題清單 第 1 行: JSON 解不開'), ('hang', '對照超過 1 秒')])
def test_shadow_never_turns_a_failure_into_an_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture[str], case: str, word: str) -> None:
    """平台斷線、回的不是資料、上一跑清單被改過、環境缺格、自己的清單壞掉、整個卡住：記下原因，回 0。"""
    call = shadow_platform(listing_of(BEFORE))
    env, now, seconds = shadow_env(), None, 60
    if case == 'network':
        def call(argv: list[str]) -> str:
            raise ToolBroken('歷史收據平台讀取失敗：斷線')
    elif case == 'html':
        def call(argv: list[str]) -> str:
            return '<html>'
    elif case == 'tampered':
        sealed = shadow_manifest(listing_of(BEFORE))
        sealed['expected'] = {'path': 'expected.jsonl', 'bytes': len(listing_of(BEFORE)), 'sha256': '0' * 64}
        call = shadow_platform(listing_of(BEFORE), manifest=sealed)
    elif case == 'no-env':
        env = {}
    elif case == 'own-listing':
        now = b'not json\n'
    else:
        seconds = 1
        def call(argv: list[str]) -> str:
            time.sleep(30)
            return ''
    record = run_shadow(tmp_path, monkeypatch, call, env=env, now=now, seconds=seconds)
    assert record['status'] == 'error' and word in str(record['reason']), record
    assert '只記不擋' in capsys.readouterr().err


@pytest.mark.parametrize('change', [
    {'status': 'in_progress', 'conclusion': None}, {'conclusion': 'failure'}, {'conclusion': 'cancelled'}, {'head_sha': 'b' * 40},
    {'head_branch': 'topic'}, {'event': 'pull_request'}, {'run_attempt': '2'}, {'run_attempt': 0}],
    ids=['rerun-in-progress', 'rerun-failed', 'rerun-cancelled', 'other-commit', 'other-branch', 'not-a-push', 'attempt-text', 'attempt-zero'])
def test_shadow_refuses_a_run_that_is_no_longer_a_successful_mainline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      change: dict[str, object]) -> None:
    """快照記下那一跑之後有人重跑：新嘗試的清點包已上傳、整跑還沒成功，就不能拿來當主線基準，也不下載。"""
    calls: list[list[str]] = []
    record = run_shadow(tmp_path, monkeypatch, shadow_platform(listing_of(BEFORE), prior={**PRIOR, **change}, calls=calls))
    assert record['status'] == 'error' and 'baskets' not in record, record
    assert ('嘗試號格式錯' if 'run_attempt' in change else '已非該提交完成成功的主線推送') in str(record['reason'])
    assert len(calls) == 1


@pytest.mark.parametrize('field,value', [
    ('repository', 'other/repo'), ('event', 'pull_request'), ('workflow_ref', 'refs/heads/topic'), ('run_id', '41'),
    ('run_attempt', '1'), ('run_attempt', 2), ('job', 'collect-2'), ('collector', 'collect-2'), ('github_sha', 'b' * 40),
    ('tested_sha', 'b' * 40), ('workflow_path', 'owner/repo/' + str(Path('.github') / 'workflows' / 'other.yml')),
    ('workflow_path', str(Path('.github') / 'workflows' / 'verify.yml')), ('expected.path', 'other.jsonl'), ('expected.bytes', 1), ('expected.sha256', '0' * 64)])
def test_shadow_refuses_a_package_with_any_wrong_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          field: str, value: object) -> None:
    """包裡的封存檔每一格都要是那一次嘗試、那個工作、那顆提交，大小與雜湊也要對；錯一格就不比。"""
    raw = listing_of(BEFORE)
    sealed = shadow_manifest(raw)
    if field.startswith('expected.'):
        cast(dict[str, object], sealed['expected'])[field.removeprefix('expected.')] = value
    else:
        sealed[field] = value
    record = run_shadow(tmp_path, monkeypatch, shadow_platform(raw, manifest=sealed))
    assert record['status'] == 'error' and 'baskets' not in record, record
    if (field, value) == ('run_attempt', 2):
        assert 'run_attempt: 預期非空單行字串，實際 2' in str(record['reason']), record
    else:
        assert f'{field}={value!r}' in str(record['reason']) and '對不上' in str(record['reason'])


@pytest.mark.parametrize('change,word', [
    ('no-workflow-path', "缺 ['workflow_path']"), ('no-schema', "缺 ['schema']"), ('schema-999', '預期整數 1，實際 999'),
    ('schema-true', '預期整數 1，實際 True'), ('extra-key', "多 ['shard']"), ('repeated-job', "JSON 鍵 'job' 重複"),
    ('repeated-digest', "JSON 鍵 'sha256' 重複")])
def test_shadow_reads_the_package_as_strictly_as_the_finalizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               change: str, word: str) -> None:
    """缺來源、沒見過的版本、多出來的格、同一個鍵寫兩次而且互相矛盾：後寫的那個就算對，也不比。"""
    raw = listing_of(BEFORE)
    sealed = shadow_manifest(raw)
    if change.startswith('no-'):
        del sealed[change.removeprefix('no-').replace('-', '_')]
    elif change.startswith('schema-'):
        sealed['schema'] = 999 if change == 'schema-999' else True
    elif change == 'extra-key':
        sealed['shard'] = 'shard-a'
    text = json.dumps(sealed)
    if change == 'repeated-job':
        text = '{"job": "collect-2", ' + text[1:]
    elif change == 'repeated-digest':
        text = text.replace('"sha256": ', '"sha256": "' + '0' * 64 + '", "sha256": ', 1)
    record = run_shadow(tmp_path, monkeypatch, shadow_platform(raw, manifest=text))
    assert record['status'] == 'error' and 'baskets' not in record and word in str(record['reason']), record


@pytest.mark.parametrize('name,status', [('verify.yml', 'compared'), ('verify.yml@main', 'compared'), ('other.yml', 'error')])
def test_shadow_checks_which_workflow_the_platform_says_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, status: str) -> None:
    """平台回應有寫是哪一支工作流程就一起核。"""
    prior = {**PRIOR, 'path': str(Path('.github') / 'workflows' / name)}
    assert run_shadow(tmp_path, monkeypatch, shadow_platform(listing_of(BEFORE), prior=prior))['status'] == status


@pytest.mark.parametrize('case', ['symlink', 'hardlink', 'dangling', 'file', 'folder-link', 'parent-link'])
def test_shadow_never_writes_over_anything_that_is_already_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture[str], case: str) -> None:
    """輸出檔先被接到封存好的清單（符號連結、硬連結、整個資料夾接過去）：清單一個位元組都不准變，日誌要講沒寫，照樣回 0。"""
    from governance.status import shard_shadow
    receipts = tmp_path / 'governance' / 'receipts'
    sealed = receipts / 'shard' / 'expected.jsonl'
    sealed.parent.mkdir(parents=True)
    sealed.write_bytes(listing_of(AFTER))
    (tmp_path / 'governance/verify-shards.toml').write_text(SHADOW_REGISTRY, encoding='utf-8')
    target = tmp_path / shard_shadow.OUT
    if case == 'folder-link':
        target.parent.symlink_to('shard', target_is_directory=True)
    elif case == 'parent-link':
        receipts.rename(tmp_path / 'elsewhere')
        receipts.symlink_to(tmp_path / 'elsewhere', target_is_directory=True)
    else:
        target.parent.mkdir()
    if case == 'symlink':
        target.symlink_to(Path('..') / 'shard' / 'expected.jsonl')
    elif case == 'hardlink':
        target.hardlink_to(sealed)
    elif case == 'dangling':
        target.symlink_to('nowhere')
    elif case == 'file':
        target.write_text('舊的')
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    monkeypatch.chdir(tmp_path)
    assert shard_shadow.main([], env=shadow_env('fallback'), call=shadow_platform(b'')) == CLEAN
    assert {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()} == before
    assert '寫不進收據（只記不擋）' in (err := capsys.readouterr().err) and '不覆寫' in err


# 題號少一段，手算的地址也跟著空一段：四格彼此對得上，還是沒有這一題。
EMPTY_NAMES = tuple({'nodeid': f'{GOVERNANCE_FILE}::{tail}', 'file': GOVERNANCE_FILE, 'classname': f'tests.test_shard_seal{group}', 'name': name}
                    for tail, group, name in (('TestClass::', '.TestClass', ''), ('::test_x', '.', 'test_x'), ('[x]', '', '[x]'), (' ', '', ' ')))


def test_shadow_refuses_a_row_that_repeats_a_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = listing_of(BEFORE).replace(b'{', b'{"name":"test_other",', 1)
    record = run_shadow(tmp_path, monkeypatch, shadow_platform(broken))
    assert record['status'] == 'error' and "JSON 鍵 'name' 重複" in str(record['reason']), record


@pytest.mark.parametrize('side', ['before', 'now'])
@pytest.mark.parametrize('row', [
    {'nodeid': None}, {'classname': None}, {'name': None}, {'file': None}, {'nodeid': 7}, {'classname': ['tests']}, {'name': ''},
    {'classname': 'tests.test_other'}, {'file': 'tests/test_verify_shards.py'}, {'extra': 'x'}, None, 'text', *EMPTY_NAMES],
    ids=['null-nodeid', 'null-classname', 'null-name', 'null-file', 'number', 'list', 'empty', 'other-class', 'other-file', 'extra-key',
         'not-a-row', 'plain-text', 'no-name', 'no-class', 'only-parameter', 'blank-name'])
def test_shadow_refuses_rows_that_do_not_name_a_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: object, side: str) -> None:
    """合法 JSON 但欄位空的、型別錯、或跟題號矛盾：不能記成刪掉一題叫 None 的題。"""
    good = listing_of(BEFORE)
    lines = good.splitlines(keepends=True)
    first = json.dumps({**json.loads(lines[0]), **row} if isinstance(row, dict) else row).encode() + b'\n'
    broken = first + b''.join(lines[1:])
    record = run_shadow(tmp_path, monkeypatch, shadow_platform(broken if side == 'before' else good), now=broken if side == 'now' else None)
    assert record['status'] == 'error' and 'baskets' not in record, record
    assert ('上一跑 42 的逐題清單 第 1 行' if side == 'before' else '這一跑的逐題清單 第 1 行') in str(record['reason'])


def test_shadow_counts_its_own_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """影子只准重讀 1 次：平台一直回 503 時實際叫兩次，紀錄寫的次數要跟真的一樣。"""
    from governance.status import shard_shadow
    seen, run = _replies(*[(1, 'gh: HTTP 503')] * 9)

    def command(argv: list[str], *, budget: subject.RetryBudget) -> str:
        return subject.command(argv, run=run, sleep=lambda seconds: None, budget=budget)
    monkeypatch.setattr(shard_shadow, 'command', command)
    (tmp_path / 'governance/receipts/shard').mkdir(parents=True)
    (tmp_path / 'governance/verify-shards.toml').write_text(SHADOW_REGISTRY, encoding='utf-8')
    (tmp_path / 'governance/receipts/shard' / 'expected.jsonl').write_bytes(listing_of(AFTER))
    monkeypatch.chdir(tmp_path)
    assert shard_shadow.main([], env=shadow_env()) == CLEAN
    record = json.loads((tmp_path / shard_shadow.OUT).read_text(encoding='utf-8'))
    assert record['status'] == 'error' and '整跑重讀 1 次已用完' in record['reason'], record
    assert len(seen) == 2


def test_shadow_that_cannot_write_its_receipt_still_returns_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    from governance.status import shard_shadow
    (tmp_path / 'governance').write_text('不是資料夾')
    monkeypatch.chdir(tmp_path)
    assert shard_shadow.main([], env={}, call=lambda argv: '') == CLEAN
    assert '寫不進收據（只記不擋）' in capsys.readouterr().err


def test_shadow_reads_only_and_only_the_pinned_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只對共用快照記的那一跑、那一次嘗試；三個命令都是讀。"""
    calls: list[list[str]] = []
    run_shadow(tmp_path, monkeypatch, shadow_platform(listing_of(BEFORE), calls=calls))
    assert [argv[:3] for argv in calls] == [
        ['gh', 'api', 'repos/owner/repo/actions/runs/42'],
        ['gh', 'api', 'repos/owner/repo/actions/runs/42/artifacts?name=receipts-42-2-collect-1'], ['gh', 'run', 'download']]
