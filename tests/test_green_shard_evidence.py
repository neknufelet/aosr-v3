"""分片收尾的合法控制與逐格違規；資料只在各題的暫存樹。"""
from __future__ import annotations

import hashlib
import json
from importlib import metadata
import xml.etree.ElementTree as ET
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path

import pytest

from governance.checks import green_shard_evidence as green
from governance.checks.green_must_be_real_green import _judge_receipt
from governance.exit_codes import ToolBroken
from governance.loader import Card
from governance.verify_shards import Registry, load_registry
from tests.test_shard_seal import ENV
from tests.test_verify_shards import write_registry

NODES = ('tests/test_verify_shards.py::test_a', 'tests/test_shard_seal.py::test_b')
ROWS = ('{"nodeid":"tests/test_verify_shards.py::test_a","file":"tests/test_verify_shards.py",'
        '"classname":"tests.test_verify_shards","name":"test_a"}\n',
        '{"nodeid":"tests/test_shard_seal.py::test_b","file":"tests/test_shard_seal.py",'
        '"classname":"tests.test_shard_seal","name":"test_b"}\n')
EXPECTED = ''.join(ROWS).encode()
COLLECT = 'uv run python -m governance.status.shard_collect --collector'
WRAPPER = 'uv run python -m governance.status.record_step'
RUN_PYTEST = (f'uv run pytest @{Path("governance") / "receipts" / "shard" / "pytest.args"}'
              f' --junitxml={Path("governance") / "receipts" / "shard" / "junit.xml"}')
SEAL = 'uv run python -m governance.status.shard_seal'
PREPARE = 'uv run python -m governance.status.shard_prepare'


def recorder(name: str, command: str) -> dict[str, str]:
    """流程檔裡一個抄寫步驟。"""
    return {'run': f'{WRAPPER} --name {name} --out-dir receipts -- {command}'}


def steps_of(job: str) -> list[dict[str, str]]:
    """這個工作在流程檔該有的抄寫步驟，命令手寫。"""
    if job.startswith('collect'):
        return [recorder('prepare', f'{COLLECT} {job}'), recorder('seal', f'{SEAL} --collector {job}')]
    return [recorder('prepare', f'{PREPARE} --shard {job}'),
            recorder('pytest', RUN_PYTEST), recorder('seal', f'{SEAL} --shard {job}')]


STEPS = steps_of('shard-a')
COLLECT_STEPS = steps_of('collect-1')


@dataclass
class Bundle:
    """考卷的兩片證據與注入身分。"""
    registry: Registry
    settings: green.FinalizerSettings
    download: Path
    parts: dict[str, Path]
    own: dict[str, object]

    def root(self, shard: str = 'shard-a') -> Path:
        """取得本題的證據目錄。"""
        return self.parts[shard] / 'shard'


def fragment(shard: str = 'shard-a') -> dict[str, object]:
    """手造片段與本題 junit 的雜湊，不用受測裁判產答案。"""
    return {'schema': 2, 'name': 'pytest', 'argv': ['uv', 'run', 'pytest', f'@{Path("governance") / "receipts" / "shard" / "pytest.args"}',
                                                   f'--junitxml={Path("governance") / "receipts" / "shard" / "junit.xml"}'],
            'started': '2026-10-13T00:00:00+00:00', 'seconds': 0.1, 'exit_code': 0,
            'signal': None, 'report': None, 'stdout_tail': [], 'stderr_tail': [],
            'run_id': '123', 'run_attempt': '2', 'job': shard,
            'output': {'path': str(Path('governance') / 'receipts' / 'shard' / 'junit.xml'),
                       'sha256': hashlib.sha256(ET.tostring(suite(shard))).hexdigest(),
                       'bytes': len(ET.tostring(suite(shard)))}}


def collect_fragment(collector: str = 'collect-1', content: bytes = EXPECTED) -> dict[str, object]:
    """清點那一步的片段：argv 與輸出雜湊都手寫。"""
    return fragment(collector) | {
        'name': 'prepare', 'argv': ['uv', 'run', 'python', '-m', 'governance.status.shard_collect', '--collector', collector],
        'output': {'path': str(Path('governance') / 'receipts' / 'shard' / 'expected.jsonl'),
                   'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}}


def plain_fragment(job: str, name: str, command: str) -> dict[str, object]:
    """不交輸出的那幾步：只有名字與命令不同。"""
    return fragment(job) | {'name': name, 'argv': command.split(), 'output': None}


def listing(*nodes: tuple[str, str, str, str]) -> bytes:
    """手寫的逐題清單：題號、檔名、classname、name 四格都由考題給，不叫受測程式換算。"""
    keys = ('nodeid', 'file', 'classname', 'name')
    return ''.join(json.dumps(dict(zip(keys, node, strict=True))) + '\n' for node in nodes).encode()


def suite(shard: str = 'shard-a', tag: str = '') -> ET.Element:
    """小型 junit，classname 與 name 由人核對。"""
    module, name = ('test_verify_shards', 'test_a') if shard == 'shard-a' else ('test_shard_seal', 'test_b')
    child = f'<{tag}>植入的錯</{tag}>' if tag else ''
    return ET.fromstring(f'<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0">'
                         f'<testcase classname="tests.{module}" name="{name}">{child}</testcase></testsuite></testsuites>')


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bundle:
    """建立完整兩片與兩份清點；manifest 雜湊只取手寫資料，不從受測裁判推答案。"""
    registry = load_registry(write_registry(tmp_path))
    settings = green.FinalizerSettings('governance/receipts', 'receipts-', 'steps', 4, 2, '9.1.1', WRAPPER, 'uv run pytest',
                                       '正式考卷那一跑結束時的 junit 跟封存的不是同一份：中間有別的步驟重跑或改寫', 1, COLLECT)
    own = green.finalizer_identity(ENV | {'GITHUB_JOB': 'verify'}, lambda: ENV['GITHUB_SHA'])
    download = tmp_path / 'download'
    download.mkdir()
    parts: dict[str, Path] = {}
    for shard in registry.shards:
        part = download / f'receipts-123-2-{shard}'
        root = part / 'shard'
        root.mkdir(parents=True)
        args = b'tests/test_verify_shards.py\n' if shard == 'shard-a' else b'tests/test_shard_seal.py\n'
        values = {'args': args, 'junit': ET.tostring(suite(shard))}
        manifest: dict[str, object] = {'schema': 4, **own, 'job': shard, 'shard': shard}
        for key, content in values.items():
            filename = getattr(registry.evidence, key)
            (root / filename).write_bytes(content)
            if key == 'junit':
                continue
            manifest[key] = {'path': filename, 'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
        (root / registry.evidence.manifest).write_text(json.dumps(manifest))
        steps = part / settings.steps_subdir
        steps.mkdir()
        (steps / 'pytest.json').write_text(json.dumps(fragment(shard)))
        (steps / 'prepare.json').write_text(json.dumps(plain_fragment(
            shard, 'prepare', f'uv run python -m governance.status.shard_prepare --shard {shard}')))
        (steps / 'seal.json').write_text(json.dumps(plain_fragment(shard, 'seal', f'{SEAL} --shard {shard}')))
        parts[shard] = part
    for collector in registry.collectors:
        part = download / f'receipts-123-2-{collector}'
        (part / 'shard').mkdir(parents=True)
        (part / 'shard' / 'expected.jsonl').write_bytes(EXPECTED)
        (part / 'shard' / 'manifest.json').write_text(json.dumps({
            'schema': 1, **own, 'job': collector, 'collector': collector,
            'expected': {'path': 'expected.jsonl', 'sha256': hashlib.sha256(EXPECTED).hexdigest(), 'bytes': len(EXPECTED)}}))
        (part / 'steps').mkdir()
        (part / 'steps' / 'prepare.json').write_text(json.dumps(collect_fragment(collector)))
        (part / 'steps' / 'seal.json').write_text(json.dumps(plain_fragment(collector, 'seal', f'{SEAL} --collector {collector}')))
        parts[collector] = part
    monkeypatch.setattr(metadata, 'version', lambda package: '9.1.1')
    return Bundle(registry, settings, download, parts, own)


def roots(bundle: Bundle) -> dict[str, ET.Element]:
    """每片有自己的可改樹。"""
    return {shard: suite(shard) for shard in bundle.registry.shards}


def args_bytes(bundle: Bundle) -> dict[str, bytes]:
    """取本題手寫的參數證據。"""
    return {shard: (bundle.root(shard) / bundle.registry.evidence.args).read_bytes() for shard in bundle.registry.shards}


def both(raw: bytes) -> dict[str, bytes]:
    """兩份清點給同一份位元組。"""
    return {'collect-1': raw, 'collect-2': raw}


def expected(bundle: Bundle) -> green.Expected:
    """餵兩份清點的清單。"""
    return green.expected_set(both(EXPECTED), bundle.settings, bundle.registry)


def provenance(bundle: Bundle, job: str = 'shard-a') -> list[str]:
    """只考出處，不讓檔案集合或覆蓋率遮蔽這一格。"""
    return green.provenance_problems(bundle.own, job, bundle.root(job), bundle.registry, bundle.settings)


def rewrite_manifest(bundle: Bundle, key: str, value: object, job: str = 'shard-a') -> None:
    """只改一格 manifest。"""
    path = bundle.root(job) / bundle.registry.evidence.manifest
    raw = json.loads(path.read_text())
    raw[key] = value
    path.write_text(json.dumps(raw))


def step_problems(bundle: Bundle, job: str, steps: list[dict[str, str]] | None = None) -> list[str]:
    """拿這個工作自己的步驟核它的片段。"""
    return green.step_fragment_problems(steps_of(job) if steps is None else steps, bundle.parts[job], job, bundle.own,
                                        bundle.settings, bundle.registry)


def collect_problems(bundle: Bundle, collector: str = 'collect-1') -> list[str]:
    """只考清點工作的步驟片段。"""
    return step_problems(bundle, collector)


def judge_card(tmp_path: Path) -> Card:
    """只供現有判樹函式的小卡；不載入真 repo 卡或改地板。"""
    return Card('green', '', [], 'files', '', '', '', 'blocking', 'github-actions-job', 'verify', [], {}, tmp_path,
                junit={'path': 'junit.xml', 'engine_bucket': 'tests.engine.', 'floor_stale_ratio': 2,
                       'bucket': [{'prefix': 'tests.', 'collected_floor': 2}]})


def test_all_legal_evidence_is_clean(bundle: Bundle, tmp_path: Path) -> None:
    jobs = (*bundle.registry.collectors, *bundle.registry.shards)
    assert green.needs_problems(json.dumps({s: {'result': 'success'} for s in jobs}), bundle.registry) == []
    parts, bad = green.part_dirs(bundle.download, bundle.registry, '123', '2', bundle.settings)
    assert parts == bundle.parts
    assert bad == []
    for shard in bundle.registry.shards:
        assert green.provenance_problems(bundle.own, shard, bundle.root(shard), bundle.registry, bundle.settings) == []
        assert step_problems(bundle, shard) == []
    for collector in bundle.registry.collectors:
        assert provenance(bundle, collector) == []
        assert collect_problems(bundle, collector) == []
    assert green.listing_problems(both(EXPECTED), bundle.registry) == []
    assert green.assignment_problems(expected(bundle), args_bytes(bundle)) == []
    trees = roots(bundle)
    assert green.coverage_problems(expected(bundle), trees, args_bytes(bundle), bundle.registry, bundle.settings) == []
    assert green.part_attr_problems(trees, bundle.registry.evidence.junit) == []
    single_card = replace(judge_card(tmp_path), junit={'path': 'junit.xml', 'engine_bucket': 'tests.engine.',
                          'floor_stale_ratio': 2, 'bucket': [{'prefix': 'tests.', 'collected_floor': 1}]})
    for shard, root in trees.items():
        assert _judge_receipt(single_card, shard, root) == []
    assert _judge_receipt(judge_card(tmp_path), 'merged', green.merged_receipt(trees)) == []


def test_symlink_above_download_root_is_runner_path(bundle: Bundle, tmp_path: Path) -> None:
    alias = tmp_path / 'alias'
    alias.symlink_to(tmp_path, target_is_directory=True)
    parts, bad = green.part_dirs(alias / 'download', bundle.registry, '123', '2', bundle.settings)
    assert bad == []
    for shard, part in parts.items():
        assert green.provenance_problems(bundle.own, shard, part / 'shard', bundle.registry, bundle.settings) == []
        assert green.step_fragment_problems(steps_of(shard), part, shard, bundle.own, bundle.settings, bundle.registry) == []


def test_settings_are_frozen_and_not_defaults(bundle: Bundle) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(bundle.settings, 'artifact_prefix', 'other-')
    settings = replace(bundle.settings, artifact_prefix='other-')
    _, bad = green.part_dirs(bundle.download, bundle.registry, '123', '2', settings)
    assert any('other-123-2-shard-a' in item for item in bad)


@pytest.mark.parametrize('job', ['shard-a', 'collect-2'])
@pytest.mark.parametrize('result', ['failure', 'cancelled', 'skipped', 'Success', 'SUCCESS', ''])
def test_needs_unsuccessful_shard(bundle: Bundle, result: str, job: str) -> None:
    rows = {name: {'result': 'success'} for name in (*bundle.registry.collectors, *bundle.registry.shards)}
    bad = green.needs_problems(json.dumps(rows | {job: {'result': result}}), bundle.registry)
    assert len(bad) == 1 and all(job in item and 'result' in item and repr(result) in item for item in bad)


@pytest.mark.parametrize('extra', [False, True], ids=['missing', 'extra'])
def test_needs_key_set(bundle: Bundle, extra: bool) -> None:
    raw = {s: {'result': 'success'} for s in (*bundle.registry.collectors, *bundle.registry.shards)}
    if extra:
        raw['foreign'] = {'result': 'success'}
    else:
        raw.pop('collect-2')
    assert any('鍵集合' in item and ('foreign' if extra else 'collect-2') in item for item in green.needs_problems(json.dumps(raw), bundle.registry))


@pytest.mark.parametrize('change', ['missing', 'attempt', 'run', 'foreign', 'file'])
def test_artifact_names_are_exact(bundle: Bundle, change: str) -> None:
    first = bundle.parts['shard-a']
    if change == 'missing':
        first.rename(bundle.download.parent / first.name)
    elif change in {'attempt', 'run'}:
        first.rename(bundle.download / ('receipts-123-1-shard-a' if change == 'attempt' else 'receipts-124-2-shard-a'))
    elif change == 'foreign':
        (bundle.download / 'receipts-123-2-foreign').mkdir()
    else:
        (bundle.download / 'loose').write_text('x')
    _, bad = green.part_dirs(bundle.download, bundle.registry, '123', '2', bundle.settings)
    assert any(('未登記的包' if change in {'foreign', 'file'} else '缺包') in item for item in bad)
    if change in {'attempt', 'run'}:
        wrong = 'receipts-123-1-shard-a' if change == 'attempt' else 'receipts-124-2-shard-a'
        assert any('未登記的包' in item and wrong in item for item in bad)


def test_stale_attempt_beside_full_set_is_only_unregistered(bundle: Bundle) -> None:
    """兩包俱全再混一包上一次嘗試的：只報未登記，不靠缺包碰巧紅。"""
    (bundle.download / 'receipts-123-1-shard-a').mkdir()
    _, bad = green.part_dirs(bundle.download, bundle.registry, '123', '2', bundle.settings)
    assert any('未登記的包' in item and 'receipts-123-1-shard-a' in item for item in bad)
    assert not any('缺包' in item for item in bad)


@pytest.mark.parametrize('change', ['missing', 'extra', 'xml'])
def test_evidence_inventory(bundle: Bundle, change: str) -> None:
    if change == 'missing':
        (bundle.root() / 'pytest.args').unlink()
    elif change == 'extra':
        (bundle.root() / 'extra.txt').write_text('x')
    else:
        (bundle.parts['shard-a'] / 'pytest.junit.xml').write_text('<testsuites/>')
    _, bad = green.part_dirs(bundle.download, bundle.registry, '123', '2', bundle.settings)
    word = {'missing': '缺證據', 'extra': '多證據', 'xml': '額外 XML'}[change]
    assert any('shard-a' in item and word in item for item in bad)


@pytest.mark.parametrize('file,word', [('expected.jsonl', '缺證據'), ('pytest.args', '多證據'), ('junit.xml', '額外 XML')])
def test_collector_package_has_only_its_listing(bundle: Bundle, file: str, word: str) -> None:
    """清點包只交清單與封存檔：少清單、或混進分片的參數檔與 junit 都要紅。"""
    path = bundle.root('collect-1') / file
    if word == '缺證據':
        path.unlink()
    else:
        path.write_text('<testsuites/>')
    _, bad = green.part_dirs(bundle.download, bundle.registry, '123', '2', bundle.settings)
    assert any('清點 collect-1' in item and word in item for item in bad)


@pytest.mark.parametrize('change,word', [
    ('rewritten', '清點那一步結束時的清單跟包裡的不是同一份'), ('unbound', '清點那一步結束時的清單跟包裡的不是同一份'),
    ('argv', '預期恰好一筆'), ('other-collector', '預期恰好一筆'), ('pytest', '清點工作不准跑考卷')])
def test_collector_listing_must_come_from_its_own_collection(bundle: Bundle, change: str, word: str) -> None:
    """清單要由登記的那一條清點命令當場寫出，後面的步驟改寫、換命令或順便跑考卷都要紅。"""
    part = bundle.parts['collect-1']
    row = collect_fragment()
    if change == 'rewritten':
        (part / 'shard' / 'expected.jsonl').write_bytes(ROWS[0].encode())
    elif change == 'unbound':
        row['output'] = None
    elif change == 'argv':
        row['argv'] = ['cp', 'elsewhere', 'expected.jsonl']
    elif change == 'other-collector':
        row['argv'] = collect_fragment('collect-2')['argv']
    else:
        (part / 'steps' / 'pytest.json').write_text(json.dumps(fragment('collect-1')))
    (part / 'steps' / 'prepare.json').write_text(json.dumps(row))
    assert any('清點 collect-1' in item and word in item for item in collect_problems(bundle))


@pytest.mark.parametrize('job,name,command', [
    ('collect-2', 'seal', f'{SEAL} --collector collect-1'),
    ('collect-2', 'seal', f'{COLLECT} collect-1'),
    ('collect-2', 'seal', f'{COLLECT} collect-2'),
    ('collect-2', 'seal', f'{SEAL} --shard collect-2'),
    ('collect-2', 'prepare', f'{SEAL} --collector collect-2'),
    ('shard-b', 'prepare', 'uv run python -m governance.status.shard_prepare --shard shard-a'),
    ('shard-b', 'seal', f'{SEAL} --shard shard-a'),
    ('shard-b', 'seal', f'{COLLECT} collect-1'),
    ('shard-b', 'pytest', 'true'),
], ids=['relabel', 'duplicate-collect', 'collect-twice', 'wrong-role', 'swapped', 'other-args', 'other-seal', 'shard-collects', 'no-exam'])
def test_each_step_must_have_run_its_own_command(bundle: Bundle, job: str, name: str, command: str) -> None:
    """命令要綁在自己的步驟：第二份清點拿第一份的封存或清點命令來充數，片段名稱齊全也要紅。"""
    path = bundle.parts[job] / 'steps' / f'{name}.json'
    path.write_text(json.dumps(json.loads(path.read_text()) | {'argv': command.split()}))
    bad = step_problems(bundle, job)
    assert any(job in item and f'{name}.json.argv=' in item and repr(command.split()) in item for item in bad), bad


@pytest.mark.parametrize('job,command', [
    ('collect-1', f'{COLLECT} collect-1'), ('collect-1', f'{COLLECT} collect-2'), ('collect-2', f'{SEAL} --collector collect-2'),
    ('shard-a', f'{COLLECT} collect-1'), ('shard-a', f'{SEAL} --shard shard-a'),
    ('collect-1', f'{PREPARE} --shard shard-a'), ('collect-2', f'{PREPARE} --collector collect-2'), ('shard-a', f'{PREPARE} --shard shard-a'),
    ('collect-1', 'uv run python ' + str(Path('governance') / 'status' / 'shard_collect.py') + ' --collector collect-1'),
    ('shard-a', 'uv run --directory ' + str(Path('governance') / 'status') + ' python shard_seal.py --shard shard-a')])
def test_collecting_and_sealing_live_only_in_their_own_step(bundle: Bundle, job: str, command: str) -> None:
    """流程檔真的多寫一步也不行：清點與封存只准在自己那一步。"""
    (bundle.parts[job] / 'steps' / 'again.json').write_text(json.dumps(plain_fragment(job, 'again', command)))
    bad = step_problems(bundle, job, [*steps_of(job), recorder('again', command)])
    assert any('again.json.argv=' in item and '只准在' in item for item in bad), bad


def test_optional_recorded_step_is_allowed(bundle: Bundle) -> None:
    """影子對帳這種多出來的步驟：流程檔有寫、命令相同就放行；命令不同就紅。"""
    shadow = 'uv run python -m governance.status.shard_shadow'
    path = bundle.parts['collect-1'] / 'steps' / 'shard_shadow.json'
    path.write_text(json.dumps(plain_fragment('collect-1', 'shard_shadow', shadow)))
    steps = [*steps_of('collect-1'), recorder('shard_shadow', shadow)]
    assert step_problems(bundle, 'collect-1', steps) == []
    path.write_text(json.dumps(plain_fragment('collect-1', 'shard_shadow', 'true')))
    assert any('shard_shadow.json.argv=' in item for item in step_problems(bundle, 'collect-1', steps))


@pytest.mark.parametrize('job', ['collect-2', 'shard-b'])
@pytest.mark.parametrize('name', ['prepare', 'seal'])
@pytest.mark.parametrize('change', ['gone', 'other-job'])
def test_workflow_must_give_each_job_its_own_prepare_and_seal(bundle: Bundle, job: str, name: str, change: str) -> None:
    """流程檔自己寫錯、片段照抄也不行：每個工作都要有備料與封存，而且指自己。"""
    other = 'collect-1' if job == 'collect-2' else 'shard-a'
    steps = [step if f'--name {name} ' not in step['run'] else {'run': step['run'].replace(job, other)} for step in steps_of(job)
             if change == 'other-job' or f'--name {name} ' not in step['run']]
    path = bundle.parts[job] / 'steps' / f'{name}.json'
    if change == 'gone':
        path.unlink()
    else:
        path.write_text(path.read_text().replace(f'"--shard", "{job}"', f'"--shard", "{other}"').replace(
            f'"--collector", "{job}"', f'"--collector", "{other}"'))
    assert any(f'workflow.{name}.命令=' in item for item in step_problems(bundle, job, steps))


# 流程檔與片段一起寫錯：每筆彼此都對得上，只有固定的角色表看得出用途反了。
@pytest.mark.parametrize('job,prepare,seal', [
    ('shard-a', f'{SEAL} --shard shard-a', f'{PREPARE} --shard shard-a'), ('shard-b', f'{SEAL} --shard shard-b', f'{SEAL} --shard shard-b'),
    ('shard-a', f'{PREPARE} --shard shard-a', f'{PREPARE} --shard shard-a'), ('shard-a', f'{PREPARE} --shard shard-a --help', f'{SEAL} --shard shard-a'),
    ('shard-a', 'uv run echo governance.status.shard_prepare --shard shard-a', f'{SEAL} --shard shard-a'),
    ('shard-a', f'{COLLECT} shard-a', f'{SEAL} --shard shard-a'), ('collect-2', f'{SEAL} --collector collect-2', f'{COLLECT} collect-2'),
    ('collect-1', f'{COLLECT} collect-1', f'{PREPARE} --collector collect-1'), ('collect-1', f'{COLLECT} collect-1', f'{SEAL} --shard collect-1'),
], ids=['swapped', 'sealed-twice', 'prepared-twice', 'help', 'echo', 'shard-collects', 'collector-swapped', 'collector-prepares', 'wrong-flag'])
def test_role_steps_are_fixed_even_when_workflow_and_records_agree(bundle: Bundle, job: str, prepare: str, seal: str) -> None:
    changed = {'prepare': prepare, 'seal': seal}
    steps = [step for step in steps_of(job) if '--name pytest ' in step['run']]
    for name, command in changed.items():
        path = bundle.parts[job] / 'steps' / f'{name}.json'
        path.write_text(json.dumps(json.loads(path.read_text()) | {'argv': command.split()}))
        steps.append(recorder(name, command))
    bad = step_problems(bundle, job, steps)
    right = {name: next(step['run'] for step in steps_of(job) if f'--name {name} ' in step['run']).partition(' -- ')[2] for name in changed}
    for name, command in changed.items():
        assert any(f'workflow.{name}.命令={command.split()!r}，預期 {right[name].split()!r}' in item for item in bad) == (command != right[name]), bad


def test_only_the_record_names_swapped_is_red(bundle: Bundle) -> None:
    """命令照原來的順序跑，只把兩筆記錄的名字對調，流程檔也一起改。"""
    folder = bundle.parts['shard-a'] / 'steps'
    rows = {name: json.loads((folder / f'{name}.json').read_text()) for name in ('prepare', 'seal')}
    for name, other in (('prepare', 'seal'), ('seal', 'prepare')):
        (folder / f'{name}.json').write_text(json.dumps(rows[other] | {'name': name}))
    swap = {'--name prepare ': '--name seal ', '--name seal ': '--name prepare '}
    steps = [{'run': next((step['run'].replace(old, new) for old, new in swap.items() if old in step['run']), step['run'])} for step in STEPS]
    bad = step_problems(bundle, 'shard-a', steps)
    assert [name for name in rows if any(f'workflow.{name}.命令=' in item for item in bad)] == ['prepare', 'seal'], bad


def test_registered_collect_command_must_be_the_fixed_one(bundle: Bundle) -> None:
    """卡上登記的清點命令改指別的程式，流程檔與片段也一起改：固定角色表照樣紅。"""
    bundle.settings = replace(bundle.settings, collect_command='uv run python -m governance.status.other_collect --collector')
    assert any('settings.collect_command' in item for item in collect_problems(bundle))


@pytest.mark.parametrize('second,words', [
    (ROWS[0], ("collect-2 少 1 題 ['tests/test_shard_seal.py::test_b']",)),
    (''.join(ROWS) + ROWS[0].replace('test_a', 'test_new'), ("collect-2 多 1 題 ['tests/test_verify_shards.py::test_new']",)),
    (''.join(ROWS) + ROWS[0], ("collect-2 多 1 題 ['tests/test_verify_shards.py::test_a']", '2 題對 3 題')),
    (''.join(reversed(ROWS)), ('順序不同', '第 1 題')),
    (ROWS[0] + ROWS[0], ('collect-2 少 1 題', 'collect-2 多 1 題', '2 題對 2 題')),
    (''.join(ROWS).replace(',', ', '), ('題目相同但位元組不同',)),
], ids=['missing', 'extra', 'multiplicity', 'order', 'same-count', 'bytes'])
def test_two_collections_must_be_identical(bundle: Bundle, second: str, words: tuple[str, ...]) -> None:
    """少一題、多一題、同一題多一次、順序不同、總數相同但換了題，都各自說得出差在哪。"""
    lists = {'collect-1': EXPECTED, 'collect-2': second.encode()}
    bad = green.listing_problems(lists, bundle.registry)
    assert len(bad) == 1 and all(word in bad[0] for word in words), bad
    with pytest.raises(ToolBroken, match='清點不一致'):
        green.expected_set(lists, bundle.settings, bundle.registry)


@pytest.mark.parametrize('side', ['uncovered', 'uncollected'])
def test_assigned_files_must_equal_collected_files(bundle: Bundle, side: str) -> None:
    """分片只看檔名、沒有自己清點：清點到卻沒分出去、分出去卻清點不到，兩個方向都要指名。"""
    args = args_bytes(bundle)
    listed = expected(bundle)
    if side == 'uncovered':
        args['shard-b'] = b''
    else:
        listed = green.only(listed, ['tests/test_verify_shards.py'])
    bad = green.assignment_problems(listed, args)
    word = '清點有、沒分給任何一片' if side == 'uncovered' else '清點卻沒有'
    assert len(bad) == 1 and f"{word} ['tests/test_shard_seal.py']" in bad[0], bad


def test_other_artifact_subtrees_are_ignored(bundle: Bundle) -> None:
    cloud = bundle.parts['shard-a'] / 'cloud'
    cloud.mkdir()
    (cloud / 'mirror.json').write_text('{}')
    assert green.part_dirs(bundle.download, bundle.registry, '123', '2', bundle.settings)[1] == []


@pytest.mark.parametrize('job', ['shard-a', 'collect-1'])
@pytest.mark.parametrize('key', ['repository', 'workflow_path', 'workflow_ref', 'event', 'run_id', 'run_attempt',
                                 'github_sha', 'tested_sha', 'job', 'role'])
def test_manifest_identity_mismatch(bundle: Bundle, key: str, job: str) -> None:
    value = 'b' * 40 if key.endswith('sha') else 'different'
    field = ('collector' if job == 'collect-1' else 'shard') if key == 'role' else key
    rewrite_manifest(bundle, field, value, job)
    assert any(job in item and f'.{field}=' in item and repr(value) in item for item in provenance(bundle, job))


def test_finalizer_github_sha_must_equal_head(bundle: Bundle) -> None:
    bundle.own['tested_sha'] = 'b' * 40
    assert any('收尾' in item and 'tested_sha' in item for item in provenance(bundle))


@pytest.mark.parametrize('key', ['expected', 'args'])
@pytest.mark.parametrize('field,value', [('path', 'other'), ('sha256', '0' * 64), ('bytes', 999)])
def test_manifest_file_fields(bundle: Bundle, key: str, field: str, value: object) -> None:
    job = 'collect-1' if key == 'expected' else 'shard-a'
    raw = json.loads((bundle.root(job) / 'manifest.json').read_text())
    row = raw[key]
    row[field] = value
    rewrite_manifest(bundle, key, row, job)
    assert any(f'{key}.{field}=' in item and repr(value) in item for item in provenance(bundle, job))


def test_file_replaced_after_seal(bundle: Bundle) -> None:
    (bundle.root() / 'junit.xml').write_bytes(b'<testsuites />')
    bad = green.step_fragment_problems(STEPS, bundle.parts['shard-a'], 'shard-a', bundle.own, bundle.settings, bundle.registry)
    assert any('pytest.output' in item for item in bad)


@pytest.mark.parametrize('field,value', [('name', 'wrong'), ('exit_code', 1), ('exit_code', 143), ('signal', 15),
                                        ('run_id', '124'), ('run_attempt', '1'), ('job', 'shard-b')])
def test_fragment_fields_mismatch(bundle: Bundle, field: str, value: object) -> None:
    raw = fragment()
    raw[field] = value
    (bundle.parts['shard-a'] / 'steps' / 'pytest.json').write_text(json.dumps(raw))
    bad = green.step_fragment_problems(STEPS, bundle.parts['shard-a'], 'shard-a', bundle.own, bundle.settings, bundle.registry)
    assert any('pytest.json' in item and f'.{field}=' in item and repr(value) in item for item in bad)


def test_missing_steps_directory_is_missing_fragments(bundle: Bundle) -> None:
    for path in (bundle.parts['shard-a'] / 'steps').iterdir():
        path.unlink()
    (bundle.parts['shard-a'] / 'steps').rmdir()
    bad = green.step_fragment_problems(STEPS, bundle.parts['shard-a'], 'shard-a', bundle.own, bundle.settings, bundle.registry)
    assert any('缺片段' in item and 'pytest' in item for item in bad)


@pytest.mark.parametrize('extra', [False, True], ids=['missing', 'extra'])
def test_fragment_names_match_workflow(bundle: Bundle, extra: bool) -> None:
    path = bundle.parts['shard-a'] / 'steps' / 'pytest.json'
    if extra:
        path.with_name('foreign.json').write_text(json.dumps(fragment() | {'name': 'foreign'}))
    else:
        path.unlink()
    bad = green.step_fragment_problems(STEPS, bundle.parts['shard-a'], 'shard-a', bundle.own, bundle.settings, bundle.registry)
    assert any(('多片段' if extra else '缺片段') in item for item in bad)


def test_recorder_uses_shared_shell_segmentation(bundle: Bundle) -> None:
    prepare, _, seal = STEPS
    steps = [prepare, {'run': '# ' + WRAPPER + ' --name imaginary\n' + WRAPPER + ' \\\n --name "pytest" --out-dir receipts -- '
                       + RUN_PYTEST + ' && echo "--name foreign"'}, seal]
    assert step_problems(bundle, 'shard-a', steps) == []


def test_child_recorder_string_is_not_another_step(bundle: Bundle) -> None:
    child = 'uv run python -m governance.status.record_step --name imaginary'
    (bundle.parts['shard-a'] / 'steps' / 'inner.json').write_text(json.dumps(plain_fragment('shard-a', 'inner', child)))
    assert step_problems(bundle, 'shard-a', [*STEPS, recorder('inner', child)]) == []


@pytest.mark.parametrize('change', ['missing', 'unknown', 'within', 'across', 'wrong-shard', 'args', 'args-extra', 'args-empty'])
def test_coverage_defects(bundle: Bundle, change: str) -> None:
    trees, args = roots(bundle), args_bytes(bundle)
    first = next(trees['shard-a'].iter('testsuite'))
    case = next(first.iter('testcase'))
    if change == 'missing':
        first.remove(case)
    elif change == 'unknown':
        case.set('name', 'test_unknown')
    elif change == 'within':
        first.append(ET.fromstring(ET.tostring(case)))
    elif change == 'across':
        next(trees['shard-b'].iter('testsuite')).append(ET.fromstring(ET.tostring(case)))
    elif change == 'wrong-shard':
        trees = {'shard-a': suite('shard-b'), 'shard-b': suite('shard-a')}
    elif change == 'args':
        args['shard-a'] = b'tests/test_shard_seal.py\n'
    elif change == 'args-extra':
        args['shard-a'] = b'tests/test_shard_seal.py\n' + b'tests/test_verify_shards.py\n'
    else:
        args['shard-a'] = b''
    bad = green.coverage_problems(expected(bundle), trees, args, bundle.registry, bundle.settings)
    word = {'missing': '漏題', 'unknown': '不明題', 'within': '片內重複', 'across': '跨片重複',
            'wrong-shard': '不屬本片', 'args': 'pytest.args', 'args-extra': 'pytest.args', 'args-empty': 'pytest.args'}[change]
    assert any(word in item for item in bad)


def test_collection_error_in_shard_is_red_not_broken(bundle: Bundle) -> None:
    """pytest 收集期爆掉交的就是 classname 空字串加 error；形狀照 pytest 9.1.1 實跑抄。"""
    trees = roots(bundle)
    trees['shard-a'] = ET.fromstring('<testsuites><testsuite tests="1"><testcase classname="" name="tests.test_verify_shards">'
                                     '<error message="collection failure">ImportError</error></testcase></testsuite></testsuites>')
    bad = green.coverage_problems(expected(bundle), trees, args_bytes(bundle), bundle.registry, bundle.settings)
    assert 'error' in bad[0] and 'collection failure' in bad[0]
    assert any('不明題' in item for item in bad)
    assert any('漏題' in item and 'test_a' in item for item in bad)


@pytest.mark.parametrize('place', ['system-out', 'system-err', 'properties', 'testcase', 'suite-in-output'])
def test_testcase_outside_its_suite_is_not_a_run_test(bundle: Bundle, tmp_path: Path, place: str) -> None:
    """埋在輸出欄、屬性或別題裡的 testcase 不是考過的題：不計數，而且自己就是一條紅。"""
    trees = roots(bundle)
    first = next(trees['shard-a'].iter('testsuite'))
    case = next(first.iter('testcase'))
    first.remove(case)
    if place == 'suite-in-output':
        holder = ET.SubElement(ET.SubElement(first, 'system-out'), 'testsuite', tests='0')
    else:
        holder = ET.SubElement(first, place, classname='tests.test_verify_shards', name='test_holder')
    holder.append(case)
    bad = green.coverage_problems(expected(bundle), trees, args_bytes(bundle), bundle.registry, bundle.settings)
    assert any('漏題' in item and 'test_a' in item for item in bad), bad
    assert any('testcase 位置' in item and "('tests.test_verify_shards', 'test_a')" in item for item in bad), bad
    if place != 'testcase':
        assert any('tests=1，預期 0' in item for item in green.part_attr_problems(trees, 'junit.xml'))
    assert any('testcase 位置' in item for item in _judge_receipt(judge_card(tmp_path), 'single', trees['shard-a']))


@pytest.mark.parametrize('option', ['-k test_absent', '--deselect=tests/test_verify_shards.py::test_a'])
def test_runtime_filtering_leaves_missing_tests(bundle: Bundle, option: str) -> None:
    """清點完整，手造實跑篩題後的空 junit；不用重新考清點守衛。"""
    trees = roots(bundle)
    trees['shard-a'] = ET.fromstring('<testsuites><testsuite tests="0"/></testsuites>')
    bad = green.coverage_problems(expected(bundle), trees, args_bytes(bundle), bundle.registry, bundle.settings)
    assert any('漏題' in item and 'test_a' in item for item in bad), option
    assert any(item.startswith('片 shard-a ') and 'tests/test_verify_shards.py' in item for item in bad if '漏題' in item)


def test_testsuite_root_is_accepted(bundle: Bundle) -> None:
    trees = roots(bundle)
    trees['shard-a'] = next(trees['shard-a'].iter('testsuite'))
    assert green.coverage_problems(expected(bundle), trees, args_bytes(bundle), bundle.registry, bundle.settings) == []
    assert green.part_attr_problems(trees, bundle.registry.evidence.junit) == []


@pytest.mark.parametrize('tag', ['failure', 'error'])
def test_failed_duplicate_is_reported_first(bundle: Bundle, tag: str) -> None:
    trees = roots(bundle)
    first = next(trees['shard-a'].iter('testsuite'))
    first.append(next(suite(tag=tag).iter('testcase')))
    bad = green.coverage_problems(expected(bundle), trees, args_bytes(bundle), bundle.registry, bundle.settings)
    assert tag in bad[0] and 'test_a' in bad[0]
    assert any('片內重複' in item for item in bad)


def test_part_suite_attribute_cannot_cancel_other_part(bundle: Bundle) -> None:
    trees = roots(bundle)
    next(trees['shard-a'].iter('testsuite')).set('tests', '2')
    next(trees['shard-b'].iter('testsuite')).set('tests', '0')
    bad = green.part_attr_problems(trees, 'junit.xml')
    assert any('shard-a' in item and 'tests=2' in item for item in bad)
    assert any('shard-b' in item and 'tests=0' in item for item in bad)


@pytest.mark.parametrize('tag', ['skipped', 'failure', 'error'])
def test_merged_junit_keeps_existing_red_verdict(bundle: Bundle, tmp_path: Path, tag: str) -> None:
    trees = roots(bundle)
    trees['shard-a'] = suite(tag=tag)
    before = {shard: ET.tostring(root) for shard, root in trees.items()}
    merged = green.merged_receipt(trees)
    bad = _judge_receipt(judge_card(tmp_path), 'merged', merged)
    assert any(('skipped' if tag == 'skipped' else 'failures=') in item for item in bad)
    assert {shard: ET.tostring(root) for shard, root in trees.items()} == before
    assert [ET.tostring(root) for root in merged] == [ET.tostring(next(root.iter('testsuite'))) for root in trees.values()]


def test_mapped_addresses_match_pytest_xml_names(bundle: Bundle) -> None:
    raw = listing(('tests/test_verify_shards.py::TestCase::test_a[a::b\\n]', 'tests/test_verify_shards.py',
                   'tests.test_verify_shards.TestCase', 'test_a[a::b\\n]'))
    result = green.expected_set(both(raw), bundle.settings, bundle.registry)
    assert dict(result.files) == {('tests.test_verify_shards.TestCase', 'test_a[a::b\\n]'): 'tests/test_verify_shards.py'}


def test_xml_control_character_in_name_is_escaped(bundle: Bundle) -> None:
    raw = listing(('tests/test_verify_shards.py::test_a[\x01]', 'tests/test_verify_shards.py',
                   'tests.test_verify_shards', 'test_a[#x01]'))
    result = green.expected_set(both(raw), bundle.settings, bundle.registry)
    assert ('tests.test_verify_shards', 'test_a[#x01]') in dict(result.files)


def test_multiple_suites_are_kept_verbatim(bundle: Bundle) -> None:
    tree = ET.fromstring('<testsuites><testsuite tests="0" name="a"/><testsuite tests="0" name="b"/></testsuites>')
    assert green.part_attr_problems({'shard-a': tree}, 'junit.xml') == []
    assert ET.tostring(green.merged_receipt({'shard-a': tree})) == ET.tostring(tree)
