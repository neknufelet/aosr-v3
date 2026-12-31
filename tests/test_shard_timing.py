"""歷史秒數分配的決定性、整群與退回契約；只用暫存收據。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from governance import shard_timing as subject
from governance.exit_codes import ToolBroken
from governance.verify_shards import Group, Registry, Spread, load_registry, shard_args
from tests.test_verify_shards import write_registry

FILES = tuple(f'tests/test_{letter}.py' for letter in 'abcdefghij')


def registry_at(tmp_path: Path) -> Registry:
    """五片、單一共用前置群，群名與檔名刻意不同序。"""
    registry = load_registry(write_registry(tmp_path))
    return replace(registry, shards=tuple(f'shard-{letter}' for letter in 'abcde'),
                   groups=(Group('shared', 'shard-b', '共用前置', FILES[:2]),))


def test_largest_first_keeps_group_and_uses_median_for_new_files(tmp_path: Path) -> None:
    registry = registry_at(tmp_path)
    weights = dict(zip(FILES[:6], [20.0, 20.0, 30.0, 10.0, 10.0, 10.0], strict=True))
    assigned = subject.assign(FILES, registry, weights)
    assert assigned[FILES[0]] == assigned[FILES[1]] == 'shard-a'
    assert assigned[FILES[2]] == 'shard-b'
    # 已知中位數為 15，新檔先於十秒檔落片。
    assert [assigned[file] for file in FILES[6:]] == ['shard-c', 'shard-d', 'shard-e', 'shard-c']
    assert set(assigned) == set(FILES)


def test_equal_cost_ties_use_path_and_ignore_input_order(tmp_path: Path) -> None:
    registry = replace(registry_at(tmp_path), groups=())
    weights = dict.fromkeys(FILES, 1.0)
    expected = dict(zip(FILES, registry.shards * 2, strict=True))
    assert subject.assign(FILES, registry, weights) == expected
    assert subject.assign(tuple(reversed(FILES)), registry, dict(reversed(list(weights.items())))) == expected


@pytest.mark.parametrize('seconds', [-1.0, float('nan'), float('inf')])
def test_invalid_seconds_are_rejected(tmp_path: Path, seconds: float) -> None:
    with pytest.raises(ToolBroken, match='秒數'):
        subject.assign(FILES, registry_at(tmp_path), {FILES[0]: seconds})


def test_fallback_is_the_original_registry_and_path_hash(tmp_path: Path) -> None:
    registry = registry_at(tmp_path)
    snapshot = subject.fallback('a' * 40, '找不到成功那一跑')
    assert snapshot['timing_source'] == 'fallback'
    assert snapshot['reason'] == '找不到成功那一跑'
    assignments = subject.from_snapshot(FILES, registry, snapshot)
    for shard in registry.shards:
        assert shard_args(FILES, registry, shard, assignments=assignments) == shard_args(FILES, registry, shard)


def test_same_snapshot_yields_same_plan_in_five_preparations(tmp_path: Path) -> None:
    registry = registry_at(tmp_path)
    snapshot = {'timing_source': 'history', 'run_id': '123', 'sha': 'a' * 40, 'reason': '',
                'times': dict.fromkeys(FILES, 1.0)}
    plans = [subject.from_snapshot(tuple(reversed(FILES)) if i % 2 else FILES, registry, snapshot) for i in range(5)]
    assert all(plan == plans[0] for plan in plans)
    assert len({subject.assignment_hash(plan) for plan in plans}) == 1
    changed = plans[0] | {FILES[0]: 'shard-e'}
    assert subject.assignment_hash(changed) != subject.assignment_hash(plans[0])


@pytest.mark.parametrize('event,expected', [({'pull_request': {'base': {'sha': 'a' * 40}}}, 'a' * 40),
                                          ({'before': 'b' * 40}, 'b' * 40)])
def test_event_pins_history_commit(event: dict[str, object], expected: str) -> None:
    assert subject.history_sha(event) == expected


def test_event_without_history_commit_is_rejected() -> None:
    with pytest.raises(ToolBroken, match='提交'):
        subject.history_sha({})


def test_history_requires_exact_successful_mainline_run(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = [
        {'databaseId': 3, 'headSha': 'a' * 40, 'status': 'in_progress', 'conclusion': '', 'event': 'push', 'headBranch': 'main'},
        {'databaseId': 2, 'headSha': 'b' * 40, 'status': 'completed', 'conclusion': 'success', 'event': 'push', 'headBranch': 'main'},
        {'databaseId': 5, 'headSha': 'a' * 40, 'status': 'completed', 'conclusion': 'success', 'event': 'pull_request', 'headBranch': 'main'},
        {'databaseId': 4, 'headSha': 'a' * 40, 'status': 'completed', 'conclusion': 'success', 'event': 'push', 'headBranch': 'main'},
    ]
    assert subject.select_run(rows, 'a' * 40, 'main') == '4'
    assert subject.select_run(list(reversed(rows)), 'a' * 40, 'main') == '4'
    with pytest.raises(ToolBroken, match='成功'):
        subject.select_run(rows[:3], 'a' * 40, 'main')


def test_history_junit_reuses_per_test_reader_and_rejects_partial_receipts(tmp_path: Path) -> None:
    from governance.status import shard_balance
    root = tmp_path / 'history'
    root.mkdir()
    for shard, seconds in [('shard-a', 2), ('shard-b', 3)]:
        folder = root / shard
        folder.mkdir()
        (folder / 'junit.xml').write_text(
            f'<testsuite><testcase classname="tests.test_a" name="first" time="{seconds}"/>'
            f'<testcase classname="tests.test_b.TestClass" name="second" time="{seconds}"/></testsuite>')
    assert shard_balance.read_timing_junits(root, FILES) == {FILES[0]: 5.0, FILES[1]: 5.0}
    (root / 'shard-b' / 'junit.xml').write_text('<broken')
    with pytest.raises(ToolBroken, match='收據'):
        shard_balance.read_timing_junits(root, FILES)


@pytest.mark.parametrize('broken', ['missing-run', 'network', 'corrupt'])
def test_snapshot_read_failure_returns_explicit_whole_run_fallback(tmp_path: Path, broken: str) -> None:
    def reader(sha: str) -> tuple[str, dict[str, float]]:
        assert sha == 'a' * 40
        raise ToolBroken(broken)
    result = subject.resolve_snapshot({'before': 'a' * 40}, reader)
    assert result == subject.fallback('a' * 40, broken)
    plans = [subject.from_snapshot(FILES, registry_at(tmp_path), result) for _ in range(5)]
    assert all(plan == plans[0] for plan in plans)


def test_successful_snapshot_keeps_run_and_seconds() -> None:
    result = subject.resolve_snapshot({'before': 'a' * 40}, lambda sha: ('42', {FILES[0]: 3.0}))
    assert result == {'timing_source': 'history', 'run_id': '42', 'sha': 'a' * 40, 'reason': '', 'times': {FILES[0]: 3.0}}


def test_prepare_and_seal_preserve_timing_plan(tmp_path: Path) -> None:
    import json
    from governance.status.shard_prepare import prepare
    from governance.status.shard_seal import seal
    from tests.test_shard_seal import ENV
    registry = registry_at(tmp_path)
    snapshot = {'timing_source': 'history', 'run_id': '42', 'sha': 'a' * 40, 'reason': '',
                'times': dict.fromkeys(FILES, 1.0)}
    hashes = set()
    for shard in registry.shards:
        out = tmp_path / shard / 'shard'
        prepare(FILES, registry, shard, out, timing=snapshot)
        seal(registry, shard, out, env=ENV | {'GITHUB_JOB': shard}, head=lambda: 'b' * 40)
        manifest = json.loads((out / 'manifest.json').read_text())
        assert manifest['schema'] == 5
        assert manifest['timing_source'] == 'history'
        assert manifest['timing']['run_id'] == '42'
        hashes.add(manifest['assignment_sha256'])
    assert len(hashes) == 1


@pytest.mark.parametrize('mutation', ['source', 'hash', 'weights', 'missing'])
def test_finalizer_rejects_mixed_or_tampered_timing(tmp_path: Path, mutation: str) -> None:
    from governance.checks import green_shard_evidence as green
    registry = registry_at(tmp_path)
    snapshot = {'timing_source': 'history', 'run_id': '42', 'sha': 'a' * 40, 'reason': '',
                'times': dict.fromkeys(FILES, 1.0)}
    assigned = subject.from_snapshot(FILES, registry, snapshot)
    manifests = {shard: {'timing_source': 'history', 'timing': snapshot.copy(),
                         'assignment_sha256': subject.assignment_hash(assigned)} for shard in registry.shards}
    assert green.timing_consensus(manifests, FILES, registry) == (assigned, [])
    target = manifests['shard-e']
    if mutation == 'source':
        target['timing'] = subject.fallback('a' * 40, '網路失敗')
        target['timing_source'] = 'fallback'
    elif mutation == 'hash':
        target['assignment_sha256'] = '0' * 64
    elif mutation == 'weights':
        target['timing'] = snapshot | {'times': {FILES[0]: 100.0}}
    else:
        del manifests['shard-e']
    _, bad = green.timing_consensus(manifests, FILES, registry)
    assert bad and any('耗時' in item or '分配' in item for item in bad)


def test_finalizer_fallback_is_reported_and_not_red(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from governance.checks import green_shard_evidence as green
    registry = registry_at(tmp_path)
    snapshot = subject.fallback('a' * 40, '沒有成功收據')
    assigned = subject.from_snapshot(FILES, registry, snapshot)
    manifests = {shard: {'timing_source': 'fallback', 'timing': snapshot,
                         'assignment_sha256': subject.assignment_hash(assigned)} for shard in registry.shards}
    assert green.timing_consensus(manifests, FILES, registry) == (assigned, [])
    assert '沒有成功收據' in capsys.readouterr().err


def test_local_snapshot_preview_uses_the_same_assignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    import json
    from governance.status import shard_balance
    registry = registry_at(tmp_path)
    text = (tmp_path / 'verify-shards.toml').read_text().replace('["shard-a", "shard-b"]',
                                                               '["shard-a", "shard-b", "shard-c", "shard-d", "shard-e"]')
    # 使用此考卷的兩檔群，其他檔為未登記。
    text = text.replace('files = ["tests/test_verify_shards.py"]', f'files = {json.dumps(list(FILES[:2]))}')
    (tmp_path / 'verify-shards.toml').write_text(text)
    for file in FILES:
        path = tmp_path / file
        path.parent.mkdir(exist_ok=True)
        path.write_text('def test_one():\n    assert True\n')
    (tmp_path / 'pyproject.toml').write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    (tmp_path / 'tests' / 'test_empty.py').write_text('"""空的輔助模組不是考卷。"""\n')
    snapshot = {'timing_source': 'history', 'run_id': '42', 'sha': 'a' * 40, 'reason': '', 'times': dict.fromkeys(FILES, 1.0)}
    (tmp_path / 'snapshot.json').write_text(json.dumps(snapshot))
    monkeypatch.chdir(tmp_path)
    assert shard_balance.main(['--snapshot', 'snapshot.json', '--registry', 'verify-shards.toml']) == 0
    printed = capsys.readouterr().out
    assert 'test_empty.py' not in printed
    for file, shard in subject.from_snapshot(FILES, registry, snapshot).items():
        assert f'{file} → {shard}' in printed


@pytest.mark.parametrize('case', ['five-history', 'five-fallback'])
def test_five_shard_finalizer_controls(case: str) -> None:
    from governance.checks import green_must_be_real_green as green
    root = Path(__file__).resolve().parents[1] / 'governance/fixtures/green-must-be-real-green-green' / case
    assert green.check(root, [path for path in root.rglob('*') if path.is_file()]) == []


@pytest.mark.parametrize('case', ['case-five-timing-source-mismatch', 'case-five-assignment-hash-mismatch'])
def test_five_shard_finalizer_negative_fixtures(case: str) -> None:
    from governance.checks import green_must_be_real_green as green
    root = Path(__file__).resolve().parents[1] / 'governance/fixtures/green-must-be-real-green' / case
    bad = green.check(root, [path for path in root.rglob('*') if path.is_file()])
    assert bad and all('耗時來源或分配雜湊不同' in item for item in bad), bad


@pytest.mark.parametrize('fault,word', [('missing', '漏題'), ('overlap', '跨片重複')])
def test_five_shard_union_and_disjointness(tmp_path: Path, fault: str, word: str) -> None:
    import hashlib
    import json
    import shutil
    from xml.etree import ElementTree as ET
    from governance.checks import green_must_be_real_green as green
    source = Path(__file__).resolve().parents[1] / 'governance/fixtures/green-must-be-real-green-green/five-history'
    root = tmp_path / 'control'
    shutil.copytree(source, root)
    parts = root / 'governance/receipts/parts'
    part = parts / 'receipts-123-2-shard-e'
    path = part / 'shard' / 'junit.xml'
    tree = ET.parse(path)
    suite = next(tree.iter('testsuite'))
    if fault == 'missing':
        suite.remove(next(suite.iter('testcase')))
        suite.set('tests', '8')
    else:
        other = ET.parse(parts / 'receipts-123-2-shard-a' / 'shard' / 'junit.xml')
        suite.append(next(other.iter('testcase')))
        suite.set('tests', '10')
    tree.write(path)
    step = part / 'steps' / 'pytest.json'
    fragment = json.loads(step.read_text())
    content = path.read_bytes()
    fragment['output'].update(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    step.write_text(json.dumps(fragment))
    bad = green.check(root, [path for path in root.rglob('*') if path.is_file()])
    assert any(word in item for item in bad), bad


@pytest.mark.parametrize('result', ['failure', 'skipped', 'cancelled'])
def test_five_shard_finalizer_rejects_upstream_failure(tmp_path: Path, result: str) -> None:
    import json
    from governance.checks import green_shard_evidence as green
    registry = registry_at(tmp_path)
    needs = {job: {'result': 'success'} for job in (*registry.collectors, *registry.shards)}
    assert green.needs_problems(json.dumps(needs), registry) == []
    needs['shard-e']['result'] = result
    assert green.needs_problems(json.dumps(needs), registry) == [f"片 shard-e needs.result={result!r}，預期 'success'"]


@pytest.mark.parametrize('group_files,owners', [
    ((), ('a', 'b', 'c', 'd', 'e', 'a', 'b', 'c', 'd', 'e')),
    (FILES[:4], ('a', 'a', 'a', 'a', 'b', 'c', 'd', 'e', 'b', 'c')),
], ids=['ten-independent-files', 'count-files-in-shared-group'])
def test_zero_seconds_ties_prefer_fewer_files_before_shard_name(
    tmp_path: Path, group_files: tuple[str, ...], owners: tuple[str, ...],
) -> None:
    """全零秒仍分到五片；共用群中的每個檔都要計數，不能只計群數。"""
    groups = (Group('shared', 'shard-b', '共用前置', group_files),) if group_files else ()
    registry = replace(registry_at(tmp_path), groups=groups)
    expected = dict(zip(FILES, (f'shard-{letter}' for letter in owners), strict=True))
    assigned = subject.assign(FILES, registry, dict.fromkeys(FILES, 0.0))
    assert assigned == expected
    assert subject.assign(tuple(reversed(FILES)), registry, dict.fromkeys(reversed(FILES), 0.0)) == expected
    for shard in registry.shards:
        assert shard_args(FILES, registry, shard, assignments=assigned).splitlines() == sorted(
            file for file, owner in expected.items() if owner == shard)


@pytest.mark.parametrize('time', [None, '-1', 'nan', 'inf'])
def test_missing_or_invalid_junit_seconds_fall_back_for_the_whole_run(tmp_path: Path, time: str | None) -> None:
    """前片有效、後片缺秒數或秒數壞掉時，不能留下局部歷史資料。"""
    from governance.status.shard_balance import read_timing_junits
    for shard, attribute in [('shard-a', ' time="3"'), ('shard-b', '' if time is None else f' time="{time}"')]:
        folder = tmp_path / shard
        folder.mkdir()
        (folder / 'junit.xml').write_text(
            f'<testsuite><testcase classname="tests.test_a" name="test_one"{attribute}/></testsuite>')
    def reader(sha: str) -> tuple[str, dict[str, float]]:
        return '42', read_timing_junits(tmp_path, FILES)
    snapshot = subject.resolve_snapshot({'before': 'a' * 40}, reader)
    assert snapshot['timing_source'] == 'fallback'
    assert snapshot['times'] == {}
    assert 'time' in str(snapshot['reason'])
    if time is None:
        assert '缺' in str(snapshot['reason'])


def test_failed_base_uses_nearest_successful_ancestor_not_fallback() -> None:
    """#1059 必紅樣本：起點那顆主線驗證被取消、前一顆成功，必須用前一顆的秒數，不准整跑退回。"""
    base, parent, grand = 'a' * 40, 'b' * 40, 'c' * 40
    commits: list[dict[str, object]] = [{'sha': base, 'parents': [{'sha': parent}]}, {'sha': parent, 'parents': [{'sha': grand}, {'sha': 'd' * 40}]},
               {'sha': grand, 'parents': [{'sha': 'e' * 40}]}, {'sha': 'd' * 40, 'parents': []}]
    rows: list[dict[str, object]] = [
        {'databaseId': 7, 'headSha': base, 'status': 'completed', 'conclusion': 'cancelled', 'event': 'push', 'headBranch': 'main'},
        {'databaseId': 6, 'headSha': parent, 'status': 'completed', 'conclusion': 'success', 'event': 'pull_request', 'headBranch': 'main'},
        {'databaseId': 5, 'headSha': grand, 'status': 'completed', 'conclusion': 'success', 'event': 'push', 'headBranch': 'main'},
        {'databaseId': 4, 'headSha': parent, 'status': 'completed', 'conclusion': 'success', 'event': 'push', 'headBranch': 'main'},
    ]
    chain = subject.first_parent_chain(commits, base, 20)
    assert chain == [base, parent, grand]
    assert subject.first_parent_chain(commits, base, 2) == [base, parent]
    assert subject.nearest_success(chain, rows, 'main') == parent
    assert subject.nearest_success(chain, rows[1:3], 'main') == grand
    with pytest.raises(ToolBroken, match='共 2 顆'):
        subject.nearest_success(chain[:2], rows[:3], 'main')
    with pytest.raises(ToolBroken, match='起點'):
        subject.first_parent_chain(commits[1:], base, 20)
    read: list[str] = []
    def reader(sha: str) -> tuple[str, dict[str, float]]:
        read.append(sha)
        return subject.select_run(rows, sha, 'main'), {FILES[0]: 3.0}
    def locate(sha: str) -> str:
        return subject.nearest_success(subject.first_parent_chain(commits, sha, 20), rows, 'main')
    snapshot = subject.resolve_snapshot({'before': base}, reader, locate)
    assert read == [parent]
    assert snapshot == {'timing_source': 'history', 'run_id': '4', 'sha': parent, 'reason': '', 'times': {FILES[0]: 3.0}}
    def nowhere(sha: str) -> str:
        return subject.nearest_success([sha], rows[:1], 'main')
    assert subject.resolve_snapshot({'before': base}, reader, nowhere) == subject.fallback(
        base, '起點連祖先共 1 顆主線提交都沒有已完成而且成功的主線驗證')


SLOW, FAST = '慢機', '快機'
SPEED = ((SLOW, 1.25), (FAST, 0.8))


def test_seconds_measured_on_slow_and_fast_machines_become_comparable() -> None:
    """#2252：同樣的工作量在慢機、快機量到的秒數不同，除掉機型係數後要一樣；零秒還是零秒。"""
    slow = subject.normalise({FILES[0]: 125.0, FILES[1]: 0.0}, SLOW, SPEED)
    fast = subject.normalise({FILES[0]: 80.0, FILES[1]: 0.0}, FAST, SPEED)
    assert slow == pytest.approx({FILES[0]: 100.0, FILES[1]: 0.0}) and slow == pytest.approx(fast)


@pytest.mark.parametrize(('machine', 'speed'), [(None, SPEED), ('沒登記的新機型', SPEED), (SLOW, ())],
                         ids=['沒有機型', '新機型', '登記簿沒有這張表'])
def test_unknown_machine_keeps_the_recorded_seconds(machine: str | None, speed: tuple[tuple[str, float], ...]) -> None:
    """#2252：認不出機型就用 1.0，秒數原封不動，不猜、不丟、不當掉。"""
    times = {FILES[0]: 125.0, FILES[1]: 0.003}
    assert subject.normalise(times, machine, speed) == times


def test_a_slow_machine_last_run_no_longer_skews_the_plan(tmp_path: Path) -> None:
    """#2252 的病：真正的工作量是 200 加四個 100。上一跑重的那支剛好在慢機、其他在快機，
    照原始秒數排會變成 200 對 400；除掉機型係數後兩片都是 300。"""
    registry = replace(registry_at(tmp_path), groups=(), shards=('shard-a', 'shard-b'))
    files = FILES[:5]
    truth = {file: 200.0 if file == files[0] else 100.0 for file in files}
    heavy, rest = {files[0]: 250.0}, dict.fromkeys(files[1:], 80.0)
    def loads(times: dict[str, float]) -> list[float]:
        owners = subject.assign(files, registry, times)
        return sorted(sum(truth[file] for file in files if owners[file] == shard) for shard in registry.shards)
    assert loads({**heavy, **rest}) == [200.0, 400.0]
    assert loads({**subject.normalise(heavy, SLOW, SPEED), **subject.normalise(rest, FAST, SPEED)}) == [300.0, 300.0]


def test_head_start_shard_starts_loaded_and_gets_fewer_seconds(tmp_path: Path) -> None:
    """先帶秒數起跑的那片，分到的考卷秒數就少那麼多；沒帶的時候跟原本一樣。"""
    registry = replace(registry_at(tmp_path), groups=())
    weights = dict.fromkeys(FILES, 10.0)
    plain = subject.assign(FILES, registry, weights)
    assert sorted(plain.values()).count('shard-a') == 2
    loaded = subject.assign(FILES, replace(registry, head_start=(('shard-a', 15.0),)), weights)
    assert sorted(loaded.values()).count('shard-a') == 1
    totals = {shard: 15.0 * (shard == 'shard-a') + 10.0 * list(loaded.values()).count(shard) for shard in registry.shards}
    assert max(totals.values()) - min(totals.values()) <= 10.0
    assert set(loaded) == set(FILES)


def test_head_start_is_ignored_on_whole_run_fallback(tmp_path: Path) -> None:
    """退回路徑雜湊時不看先帶的秒數：同一份退回快照，有沒有 head_start 分法都一樣。"""
    registry = registry_at(tmp_path)
    snapshot = subject.fallback('0' * 40, '讀不到')
    assert subject.from_snapshot(FILES, replace(registry, head_start=(('shard-a', 99.0),)), snapshot) == \
        subject.from_snapshot(FILES, registry, snapshot)


def test_head_start_ties_still_break_on_file_count_then_name(tmp_path: Path) -> None:
    """先帶的秒數剛好等於別片的負載時，照原本的平手規則：先比檔數、再比片名；登記簿讀進來的跟直接給的一樣。"""
    from tests.test_verify_shards import REGISTRY
    registry = load_registry(write_registry(tmp_path, REGISTRY + '[head_start]\nshard-a = 10\n'))
    assert registry.head_start == (('shard-a', 10.0),)
    files = FILES[:3]
    assigned = subject.assign(files, replace(registry, groups=()), dict.fromkeys(files, 10.0))
    # 第一檔：a 起跑就 10，b 是 0，給 b；第二檔：兩片都 10 秒平手，a 0 檔、b 1 檔，檔數少的 a 拿；第三檔：b 10 秒比 a 20 秒少，給 b。
    assert assigned == {FILES[0]: 'shard-b', FILES[1]: 'shard-a', FILES[2]: 'shard-b'}


def test_spread_distributes_heavy_units_despite_head_start_and_big_group(tmp_path: Path) -> None:
    """含 head_start 與大型非重群組時，N 支重單位仍優先分落 N 個不同分片，不擠進同一片。"""
    big_group = FILES[:2]
    heavy = FILES[2:7]  # 5 支重單位分落 5 片
    registry = replace(
        registry_at(tmp_path),
        groups=(Group('big', 'shard-a', '大型非重群', big_group),),
        head_start=(('shard-a', 500.0), ('shard-b', 400.0)),
        spread=(Spread('heavy', '避開同片等鎖', heavy),),
    )
    weights = dict.fromkeys(FILES, 10.0) | dict.fromkeys(big_group, 300.0) | dict.fromkeys(heavy, 100.0)
    assigned = subject.assign(FILES, registry, weights)
    assert len({assigned[file] for file in heavy}) == 5
    assert assigned == subject.assign(tuple(reversed(FILES)), registry, dict(reversed(list(weights.items()))))


def test_spread_more_units_than_shards_balances_max_two_and_heaviest_first(tmp_path: Path) -> None:
    """14 支重單位分落 12 片：每片最多 2 支，且最重的 12 支各佔 1 片。"""
    files = tuple(f'tests/test_h{index:02d}.py' for index in range(14))
    shards = tuple(f'shard-{letter}' for letter in 'abcdefghijkl')
    registry = replace(
        registry_at(tmp_path),
        shards=shards,
        groups=(),
        spread=(Spread('heavy', '避開同片等鎖', files),),
    )
    weights = {file: float(140 - index * 5) for index, file in enumerate(files)}
    assigned = subject.assign(files, registry, weights)
    per_shard = {shard: sum(1 for file, owner in assigned.items() if owner == shard) for shard in shards}
    assert max(per_shard.values()) == 2
    assert min(per_shard.values()) == 1
    assert len({assigned[file] for file in files[:12]}) == 12
    assert subject.assign(tuple(reversed(files)), registry, dict(reversed(list(weights.items())))) == assigned


def test_spread_ties_break_on_load_count_then_shard_name(tmp_path: Path) -> None:
    """同一分散清單計數平手時，依序比含 head_start 的負載、檔數、片名，且與輸入順序無關。"""
    files = FILES[:4]
    registry = replace(
        registry_at(tmp_path),
        shards=('shard-a', 'shard-b'),
        groups=(),
        head_start=(('shard-a', 5.0),),
        spread=(Spread('heavy', '避開同片等鎖', files),),
    )
    weights = dict.fromkeys(files, 10.0)
    # 依路徑順序處理：a(0,5)->b(0,0) 取 b；次檔 a(0,5)->b(1,10) 取 a；
    # 第 3 檔兩片都 count=1，a(1,15) vs b(1,10) 取 b；第 4 檔 a(1,15) vs b(2,20) 取 a。
    expected = {files[0]: 'shard-b', files[1]: 'shard-a', files[2]: 'shard-b', files[3]: 'shard-a'}
    assigned = subject.assign(files, registry, weights)
    assert assigned == expected
    assert subject.assign(tuple(reversed(files)), registry, dict(reversed(list(weights.items())))) == expected
    assert subject.assignment_hash(assigned) == subject.assignment_hash(
        subject.assign(tuple(reversed(files)), registry, dict(reversed(list(weights.items()))))
    )


def test_spread_is_ignored_on_whole_run_fallback(tmp_path: Path) -> None:
    """退回路徑雜湊時不看 [[spread]]：同一份退回快照，有沒有 spread 分法都一樣。"""
    registry = registry_at(tmp_path)
    snapshot = subject.fallback('0' * 40, '讀不到')
    with_spread = replace(registry, spread=(Spread('heavy', '避開同片等鎖', FILES[2:5]),))
    assert subject.from_snapshot(FILES, with_spread, snapshot) == subject.from_snapshot(FILES, registry, snapshot)


def test_spread_missing_file_is_tool_broken(tmp_path: Path) -> None:
    """分散清單登記了收集不到的考卷時，丟 ToolBroken 防止靜默失效。"""
    registry = replace(
        registry_at(tmp_path),
        groups=(),
        spread=(Spread('heavy', '避開同片等鎖', FILES[:2]),),
    )
    with pytest.raises(ToolBroken, match='分散清單考卷缺失'):
        subject.assign(FILES[1:], registry, dict.fromkeys(FILES[1:], 1.0))


def test_spread_conflicts_with_same_group_is_tool_broken(tmp_path: Path) -> None:
    """同一個 [[group]] 包含同一份 [[spread]] 裡的 2 支以上考卷時，強迫共片與分散矛盾，丟 ToolBroken。"""
    registry = replace(
        registry_at(tmp_path),
        groups=(Group('shared', 'shard-a', '共片', FILES[:2]),),
        spread=(Spread('heavy', '避開同片等鎖', FILES[:3]),),
    )
    with pytest.raises(ToolBroken, match='矛盾'):
        subject.assign(FILES, registry, dict.fromkeys(FILES, 1.0))


def test_spread_duplicate_name_is_tool_broken(tmp_path: Path) -> None:
    """直接建構 Registry 時重複的分散清單名也丟 ToolBroken。"""
    registry = replace(
        registry_at(tmp_path),
        groups=(),
        spread=(
            Spread('heavy', '一', FILES[:2]),
            Spread('heavy', '二', FILES[2:4]),
        ),
    )
    with pytest.raises(ToolBroken, match='重複'):
        subject.assign(FILES, registry, dict.fromkeys(FILES, 1.0))


def test_spread_with_one_member_in_group_still_counts_as_spread_unit(tmp_path: Path) -> None:
    """像 six-category-measured 只有 1 支在 heavy-probes 時不矛盾，且整組算 1 個分散單位。"""
    registry = replace(
        registry_at(tmp_path),
        shards=('shard-a', 'shard-b'),
        groups=(Group('six-category-measured', 'shard-b', '共用前置', FILES[:2]),),
        spread=(Spread('heavy', '避開同片等鎖', (FILES[0], FILES[2])),),
    )
    weights = {file: 10.0 for file in FILES[:3]} | {file: 1.0 for file in FILES[3:]}
    assigned = subject.assign(FILES, registry, weights)
    assert assigned[FILES[0]] == assigned[FILES[1]]
    assert assigned[FILES[0]] != assigned[FILES[2]]


# ── 窄檔位（#269）：同一份快照帶檔位計畫，每片至少一支，收尾重算不同就紅 ──

FIXTURES = Path(__file__).resolve().parents[1] / 'governance/fixtures'


def narrow_snapshot(tests: tuple[str, ...], source: str = 'history') -> dict[str, object]:
    plan = {'tier': 'gui', 'reason': '測試', 'tests': sorted(tests)}
    if source == 'fallback':
        return {**subject.fallback('a' * 40, '讀不到'), 'plan': plan}
    return {'timing_source': 'history', 'run_id': '42', 'sha': 'a' * 40, 'reason': '',
            'times': dict.fromkeys(tests, 1.0), 'plan': plan}


def finalize(root: Path) -> list[str]:
    from governance.checks import green_must_be_real_green as green
    return green.check(root, [path for path in root.rglob('*') if path.is_file()])


@pytest.mark.parametrize('source', ['history', 'fallback'])
@pytest.mark.parametrize('count', [5, 7, 10])
def test_narrow_plan_gives_every_shard_a_test_and_runs_nothing_else(tmp_path: Path, source: str, count: int) -> None:
    """先帶秒數的片原本一支都分不到；空參數檔會跑全套，所以每片都要有，而且聯集恰好是計畫。"""
    registry = replace(registry_at(tmp_path), head_start=(('shard-a', 900.0), ('shard-c', 700.0)))
    tests = FILES[-count:]
    assigned = subject.from_snapshot(FILES, registry, narrow_snapshot(tests, source))
    assert set(assigned) == set(tests) and set(assigned.values()) == set(registry.shards)
    selected, narrow = subject.chosen(FILES, registry, narrow_snapshot(tests, source))
    parts = [shard_args(FILES, narrow, shard, assignments=assigned, selected=selected) for shard in registry.shards]
    assert sorted(file for part in parts for file in part.splitlines()) == sorted(tests)


def test_narrow_plan_keeps_selected_group_members_together(tmp_path: Path) -> None:
    registry = registry_at(tmp_path)
    assigned = subject.from_snapshot(FILES, registry, narrow_snapshot(FILES))
    assert assigned[FILES[0]] == assigned[FILES[1]]


@pytest.mark.parametrize('tests', [FILES[:4], (*FILES[:5], f'{FILES[5]}.gone')], ids=['fewer-than-shards', 'not-collected'])
def test_narrow_plan_that_cannot_fill_shards_is_tool_broken(tmp_path: Path, tests: tuple[str, ...]) -> None:
    with pytest.raises(ToolBroken):
        subject.from_snapshot(FILES, registry_at(tmp_path), narrow_snapshot(tests))


@pytest.mark.parametrize('plan', [
    {'tier': 'docs', 'reason': '測試', 'tests': []},
    {'tier': 'full', 'reason': '測試', 'tests': [FILES[0]]},
    {'tier': 'tiny', 'reason': '測試', 'tests': [FILES[0]]},
    {'tier': 'gui', 'reason': '', 'tests': [FILES[0]]},
    {'tier': 'gui', 'reason': '測試', 'tests': [FILES[1], FILES[0]]},
    {'tier': 'gui', 'reason': '測試', 'tests': [FILES[0], FILES[0]]},
    {'tier': 'gui', 'reason': '測試', 'tests': 'tests'},
    {'tier': 'gui', 'reason': '測試'},
    None,
], ids=['empty-list', 'full-with-list', 'unknown-tier', 'no-reason', 'unsorted', 'repeated', 'not-a-list', 'missing-key', 'null'])
def test_malformed_plan_is_never_read_as_full(plan: object) -> None:
    with pytest.raises(ToolBroken):
        subject.validate_snapshot({**narrow_snapshot(FILES), 'plan': plan})


def test_full_plan_assigns_exactly_like_a_snapshot_without_plan(tmp_path: Path) -> None:
    registry = registry_at(tmp_path)
    snapshot = {key: value for key, value in narrow_snapshot(FILES).items() if key != 'plan'}
    full = {**snapshot, 'plan': {'tier': 'full', 'reason': '推送', 'tests': []}}
    assert subject.from_snapshot(FILES, registry, full) == subject.from_snapshot(FILES, registry, snapshot)


def test_narrow_finalizer_control_and_negative_fixtures() -> None:
    assert finalize(FIXTURES / 'green-must-be-real-green-green/five-gui') == []
    forged = finalize(FIXTURES / 'green-must-be-real-green/case-tier-forged')
    assert len(forged) == 1 and '該考全套' in forged[0], forged
    dropped = finalize(FIXTURES / 'green-must-be-real-green/case-tier-test-dropped')
    assert len(dropped) == 1 and f"少考 ['{FILES[5]}']" in dropped[0], dropped
    with pytest.raises(ToolBroken, match='收尾重算'):
        finalize(FIXTURES / 'green-must-be-real-green-tool-broken/broken-tier-without-recompute')


def reseal(part: Path, name: str, content: bytes) -> None:
    """改掉證據後把雜湊一起改對：要紅的是內容，不是位元組對不上。"""
    import hashlib
    import json
    (part / 'shard' / name).write_bytes(content)
    digest = {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
    changes = [('steps', 'pytest', 'output')] if name == 'junit.xml' else [('steps', 'prepare', 'output'), ('shard', 'manifest', 'expected')]
    for folder, stem, key in changes:
        path = part / folder / f'{stem}.json'
        row = json.loads(path.read_text())
        row[key].update(digest)
        path.write_text(json.dumps(row))


@pytest.mark.parametrize('fault,word', [('missing', '漏題'), ('skipped', '沒有跳過'), ('failed', '沒有失敗'),
                                        ('extra', '不明題'), ('duplicated', '片內重複'), ('floor', '登記的地板是 60'), ('file-gone', '一題都沒有')])
def test_narrow_tier_keeps_every_green_rule(tmp_path: Path, fault: str, word: str) -> None:
    """少跑考卷之後，少一題、跳過、失敗、多跑沒選的檔、同一題跑兩次、全套清點掉到地板下、整支檔收不到，一樣都要紅。"""
    import shutil
    from xml.etree import ElementTree as ET
    root = tmp_path / 'control'
    shutil.copytree(FIXTURES / 'green-must-be-real-green-green/five-gui', root)
    parts = root / 'governance/receipts/parts'
    part = parts / 'receipts-123-2-shard-e'
    tree = ET.parse(part / 'shard' / 'junit.xml')
    suite = next(tree.iter('testsuite'))
    case = next(suite.iter('testcase'))
    if fault == 'missing':
        suite.remove(case)
        suite.set('tests', '8')
    elif fault in {'skipped', 'failed'}:
        ET.SubElement(case, 'skipped' if fault == 'skipped' else 'failure')
    elif fault == 'extra':
        ET.SubElement(suite, 'testcase', classname='tests.test_f', name=str(case.get('name')))
        suite.set('tests', '10')
    elif fault == 'duplicated':
        ET.SubElement(suite, 'testcase', dict(case.attrib))
        suite.set('tests', '10')
    reseal(part, 'junit.xml', ET.tostring(tree.getroot()))
    if fault == 'floor':
        card = root / 'governance/rules' / 'minimal-card.toml'
        card.write_text(card.read_text().replace('collected_floor = 50', 'collected_floor = 60'))
    if fault == 'file-gone':
        (root / FILES[6]).write_text('def test_one():\n    pass\n')
    bad = finalize(root)
    assert any(word in item for item in bad), bad


def test_plan_tests_must_match_in_every_shard(tmp_path: Path) -> None:
    import json
    import shutil
    root = tmp_path / 'control'
    shutil.copytree(FIXTURES / 'green-must-be-real-green-green/five-gui', root)
    path = root / 'governance/receipts/parts/receipts-123-2-shard-c' / 'shard' / 'manifest.json'
    row = json.loads(path.read_text())
    row['timing']['plan'].update(tier='full', tests=[])
    path.write_text(json.dumps(row))
    assert any('shard-c 耗時來源或分配雜湊不同' in item for item in finalize(root))


# ── 收據邊界（#2264 退修）：巢狀假題、自稱全套、清點灌水 ──

def tier_tree(tmp_path: Path, tier: str) -> Path:
    """三種檔位各一棵本來是綠的樹；docs 由 gui 那棵把兩端的檔位一起改名。"""
    import json
    import shutil
    root = tmp_path / tier
    shutil.copytree(FIXTURES / 'green-must-be-real-green-green' / ('five-history' if tier == 'full' else 'five-gui'), root)
    if tier == 'docs':
        for path in (root / 'governance' / 'fixture-finalizer-run.json', *(root / 'governance/receipts/parts').glob('*shard-*/*/manifest.json')):
            row = json.loads(path.read_text())
            row.get('timing', row)['plan'].update(tier='docs', reason='docs only')
            path.write_text(json.dumps(row))
    assert finalize(root) == []
    return root


@pytest.mark.parametrize('tier', ['full', 'gui', 'docs'])
def test_testcase_inside_output_cannot_replace_a_run_test(tmp_path: Path, tier: str) -> None:
    """一題從 testsuite 直屬搬進輸出欄、題數屬性照報：等於少考一題，三種檔位都要紅。"""
    from xml.etree import ElementTree as ET
    root = tier_tree(tmp_path, tier)
    part = root / 'governance/receipts/parts' / 'receipts-123-2-shard-a'
    tree = ET.parse(part / 'shard' / 'junit.xml')
    suite = next(tree.iter('testsuite'))
    case = next(suite.iter('testcase'))
    suite.remove(case)
    ET.SubElement(suite, 'system-out').append(case)
    reseal(part, 'junit.xml', ET.tostring(tree.getroot()))
    bad = finalize(root)
    assert any('testcase 位置' in item for item in bad) and any('漏題' in item for item in bad), bad


def declare(root: Path, snapshot: dict[str, object]) -> None:
    """各片一致改用這份快照：分配、參數檔、實跑與雜湊全部照它重做，只留檔位是不是真的這一格要判。"""
    import hashlib
    import json
    from xml.etree import ElementTree as ET
    registry = load_registry(root / 'governance/verify-shards.toml')
    parts = root / 'governance/receipts/parts'
    rows = [json.loads(line) for line in (parts / 'receipts-123-2-collect-1' / 'shard' / 'expected.jsonl').read_text().splitlines()]
    assigned = subject.from_snapshot(tuple(sorted({row['file'] for row in rows})), registry, snapshot)
    for shard in registry.shards:
        part = parts / f'receipts-123-2-{shard}'
        mine = [row for row in rows if assigned.get(row['file']) == shard]
        args = ''.join(f'{file}\n' for file in sorted({row['file'] for row in mine})).encode()
        (part / 'shard' / 'pytest.args').write_bytes(args)
        path = part / 'shard' / 'manifest.json'
        manifest = json.loads(path.read_text()) | {'timing': snapshot, 'assignment_sha256': subject.assignment_hash(assigned)}
        manifest['args'].update(sha256=hashlib.sha256(args).hexdigest(), bytes=len(args))
        path.write_text(json.dumps(manifest))
        suite = ET.Element('testsuite', tests=str(len(mine)), failures='0', errors='0', skipped='0')
        for row in mine:
            ET.SubElement(suite, 'testcase', classname=row['classname'], name=row['name'])
        reseal(part, 'junit.xml', ET.tostring(suite))


def sealed_snapshot(root: Path) -> dict[str, object]:
    import json
    path = root / 'governance/receipts/parts' / 'receipts-123-2-shard-a' / 'shard' / 'manifest.json'
    return dict(json.loads(path.read_text())['timing'])


CLAIM = {'tier': 'full', 'reason': '自稱全套', 'tests': []}


@pytest.mark.parametrize('tier', ['docs', 'gui'])
def test_claiming_full_when_the_plan_is_narrow_is_red(tmp_path: Path, tier: str) -> None:
    """差異該走窄檔位，各片卻一致自稱全套、連沒選中的檔也考了：收尾重算不成立就紅。"""
    root = tier_tree(tmp_path, tier)
    declare(root, sealed_snapshot(root) | {'plan': CLAIM})
    bad = finalize(root)
    assert len(bad) == 1 and "各片自稱檔位 'full'" in bad[0] and f'重算是 {tier!r}' in bad[0], bad


@pytest.mark.parametrize('why', ['diff', 'no-seconds', 'too-few', 'unreadable', 'absent-plan'])
def test_full_that_the_rules_really_ask_for_is_green(tmp_path: Path, why: str) -> None:
    """正式升全套的條件都照舊放行：差異命中全套、選中的檔沒有歷史秒數、不夠每片一支、差異讀不到；沒帶計畫照全套判。"""
    import json
    root = tier_tree(tmp_path, 'gui')
    snapshot = sealed_snapshot(root) | {'plan': CLAIM}
    path = root / 'governance' / 'fixture-finalizer-run.json'
    row = json.loads(path.read_text())
    if why == 'diff':
        row['plan'] = {'tier': 'full', 'reason': '升全套：改到共用底座', 'tests': []}
    elif why == 'no-seconds':
        snapshot['times'] = {str(Path('tests') / 'test_f.py'): 1.0}
    elif why == 'too-few':
        row['plan']['tests'] = row['plan']['tests'][:4]
    elif why == 'unreadable':
        del row['plan']
    else:
        del snapshot['plan']
    path.write_text(json.dumps(row))
    declare(root, snapshot)
    assert finalize(root) == []


@pytest.mark.parametrize('tier', ['full', 'gui', 'docs'])
@pytest.mark.parametrize('case', ['short', 'ghost', 'present', 'uncollected', 'nameless'])
def test_collected_files_must_be_the_real_exam_tree(tmp_path: Path, tier: str, case: str) -> None:
    """地板看全套清點：兩份清點一起多列不存在的檔、或真的檔底下沒有題名的一題，都不准替少掉的題補數；真的補了那支檔才算。"""
    import json
    root = tier_tree(tmp_path, 'gui' if tier == 'full' else tier)
    listed = (root / 'governance/receipts/parts' / 'receipts-123-2-collect-1' / 'shard' / 'expected.jsonl').read_bytes().splitlines(keepends=True)
    kept = [line for line in listed if b'test_f' not in line]
    kept += [line for line in listed if b'test_f' in line][:4]
    assert len(kept) == 49
    if case in ('ghost', 'present'):
        kept.append(kept[0].replace(b'test_a', b'test_z'))
    if case == 'nameless':
        kept.append(json.dumps({'nodeid': f"{Path('tests') / 'test_f.py'}::TestClass::", 'file': str(Path('tests') / 'test_f.py'),
                                'classname': 'tests.test_f.TestClass', 'name': ''}, separators=(',', ':')).encode() + b'\n')
    if case in ('present', 'uncollected'):
        (root / 'tests' / 'test_z.py').write_text('def test_0():\n    pass\n')
    for collector in ('collect-1', 'collect-2'):
        reseal(root / 'governance/receipts/parts' / f'receipts-123-2-{collector}', 'expected.jsonl', b''.join(kept))
    if tier == 'full':
        path = root / 'governance' / 'fixture-finalizer-run.json'
        path.write_text(json.dumps(json.loads(path.read_text()) | {'plan': CLAIM}))
        declare(root, sealed_snapshot(root) | {'plan': CLAIM})
    if case == 'nameless':
        with pytest.raises(ToolBroken, match='第 50 行.name: 預期非空單行字串'):
            finalize(root)
        return
    bad = finalize(root)
    stranger = str(Path('tests') / 'test_z.py')
    if case == 'present':
        assert bad == []
    elif case == 'short':
        assert bad and all('登記的地板是 50' in item for item in bad), bad
    else:
        word = '考卷樹沒有這支檔' if case == 'ghost' else '清點一題都沒有'
        assert len(bad) == 1 and f'{word} {[stranger]!r}' in bad[0], bad
