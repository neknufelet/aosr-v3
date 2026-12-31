"""各片只照檔名寫參數檔、兩個清點工作獨立清點全套；子程序只在迷你暫存 repo 跑。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from governance.exit_codes import CLEAN, TOOL_BROKEN, ToolBroken
from governance.status.shard_collect import Collector, collect_nodeids, listing
from governance.status.shard_prepare import ENVIRONMENT_OPTIONS, prepare
from governance.verify_shards import exam_files, load_registry, shard_args
from tests.test_verify_shards import REGISTRY, write_registry

FILES = ('tests/test_shard_seal.py', 'tests/test_verify_shards.py')
NODES = ('tests/test_shard_seal.py::test_z', 'tests/test_verify_shards.py::test_y', 'tests/test_verify_shards.py::test_x[escaped\\n]')


def test_outputs_are_sorted_and_hash_partitions(tmp_path: Path) -> None:
    registry = load_registry(write_registry(tmp_path))
    assert shard_args(FILES, registry, 'shard-a') == 'tests/test_verify_shards.py\n'
    assert shard_args(reversed(FILES), registry, 'shard-b') == 'tests/test_shard_seal.py\n'


@pytest.mark.parametrize('listed,shard,message', [
    ((), 'shard-a', '一支都沒有'),
    ((FILES[0], FILES[0]), 'shard-b', '重複'),
    (('tests/conftest.py',), 'shard-a', '考卷檔'),
    (('governance/loader.py',), 'shard-a', '考卷檔'),
    ((FILES[0],), 'shard-b', '收集不到'),
    (FILES, 'unknown', '^shard: 未登記'),
    ((FILES[1],), 'shard-b', '空'),
])
def test_bad_preparation(tmp_path: Path, listed: tuple[str, ...], shard: str, message: str) -> None:
    with pytest.raises(ToolBroken, match=message):
        shard_args(listed, load_registry(write_registry(tmp_path)), shard)


@pytest.mark.parametrize('nodes,message', [
    ((), '空集合'),
    ((NODES[0], NODES[0]), '重複'),
    (('tests/test_verify_shards.py::test_x[\n]',), '換行'),
    (('tests/test_verify_shards.py::test_x[\r]',), '換行'),
    (('governance/exit_codes.py::test_x',), 'nodeid'),
    (('tests/conftest.py::test_x',), 'nodeid'),
    (('tests/test_verify_shards.py',), 'nodeid'),
])
def test_listing_refuses_what_it_cannot_address(nodes: tuple[str, ...], message: str) -> None:
    with pytest.raises(ToolBroken, match=message):
        listing(nodes)


def test_listing_keeps_collection_order_and_junit_address() -> None:
    """順序照收集、一題一行；classname 與含參數的 name 就是 junit 會寫的那兩格。"""
    nodes = ('tests/engine/test_gui_app.py::TestBox::test_b[x-1]', 'tests/test_shard_seal.py::test_a')
    assert [json.loads(line) for line in listing(nodes).splitlines()] == [
        {'nodeid': nodes[0], 'file': 'tests/engine/test_gui_app.py', 'classname': 'tests.engine.test_gui_app.TestBox', 'name': 'test_b[x-1]'},
        {'nodeid': nodes[1], 'file': 'tests/test_shard_seal.py', 'classname': 'tests.test_shard_seal', 'name': 'test_a'}]


def test_listing_writes_each_collection_order_as_it_came(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一支檔裡 test_z 先收就先寫。排過序的話，兩台收集順序不同會被抹成同一份，收尾就看不到；答案手寫，不拿受測函式產。"""
    from governance.status import shard_collect
    rows = {name: ('{"nodeid":"tests/test_shard_seal.py::' + name + '","file":"tests/test_shard_seal.py",'
                   '"classname":"tests.test_shard_seal","name":"' + name + '"}\n') for name in ('test_z', 'test_a')}
    registry = write_registry(tmp_path)
    (tmp_path / 'pyproject.toml').write_text('')
    (tmp_path / 'tests').mkdir()
    for option in ENVIRONMENT_OPTIONS:
        monkeypatch.delenv(option, raising=False)
    monkeypatch.chdir(tmp_path)
    written: list[str] = []
    for index, order in enumerate((('test_z', 'test_a'), ('test_a', 'test_z')), start=1):
        nodes = tuple(f'tests/test_shard_seal.py::{name}' for name in order)

        def collected(*, root: Path, nodes: tuple[str, ...] = nodes) -> tuple[str, ...]:
            return nodes
        monkeypatch.setattr(shard_collect, 'collect_nodeids', collected)
        out = tmp_path / f'out{index}'
        assert shard_collect.main(['--registry', str(registry), '--collector', f'collect-{index}', '--out', str(out)]) == CLEAN
        written.append((out / 'expected.jsonl').read_text())
        assert written[-1] == rows[order[0]] + rows[order[1]]
    assert written[0] != written[1]


def test_real_collection_keeps_definition_order(tmp_path: Path) -> None:
    """真的起 pytest 清點：檔裡先寫 test_z 再寫 test_a，清單就照這個順序。"""
    env, command = _mini_repo(tmp_path)
    (tmp_path / 'tests' / 'test_shard_seal.py').write_text('def test_z():\n    pass\n\n\ndef test_a():\n    pass\n')
    out = tmp_path / 'out'
    result = subprocess.run([*command, '--out', str(out)], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [json.loads(line)['nodeid'] for line in (out / 'expected.jsonl').read_text().splitlines()] == [
        'tests/test_shard_seal.py::test_z', 'tests/test_shard_seal.py::test_a', 'tests/test_verify_shards.py::test_a']


def test_either_shard_can_have_explicit_groups(tmp_path: Path) -> None:
    registry = load_registry(write_registry(tmp_path))
    registry = replace(registry, groups=(replace(registry.groups[0], shard='shard-b'),))
    assert shard_args(FILES, registry, 'shard-b') == '\n'.join(sorted(('tests/test_verify_shards.py', 'tests/test_shard_seal.py'))) + '\n'


@pytest.mark.parametrize('error', [OSError('模擬 pytest 起不來'), ImportError('模擬外掛載入失敗')], ids=['os', 'import'])
def test_collect_startup_error_is_tool_broken(error: Exception) -> None:
    def runner(args: list[str], *, plugins: list[object]) -> int:
        raise error
    with pytest.raises(ToolBroken, match='起不來'):
        collect_nodeids(runner=runner)


def test_collect_rejects_deselected_items() -> None:
    def runner(args: list[str], *, plugins: list[object]) -> int:
        collector = cast(Collector, plugins[0])
        collector.pytest_deselected([cast(pytest.Item, SimpleNamespace(nodeid=NODES[0]))])
        session = cast(pytest.Session, SimpleNamespace(items=[SimpleNamespace(nodeid=node) for node in NODES[1:]]))
        collector.pytest_collection_finish(session)
        return 0
    with pytest.raises(ToolBroken, match='篩掉'):
        collect_nodeids(runner=runner)


@pytest.mark.parametrize('code', [1, 2, 3, 4, 5])
def test_nonzero_collect_is_tool_broken(code: int) -> None:
    def runner(args: list[str], *, plugins: list[object]) -> int:
        return code
    with pytest.raises(ToolBroken, match=f'離開碼 {code}'):
        collect_nodeids(runner=runner)


def test_collector_records_items_and_collect_arguments() -> None:
    def runner(args: list[str], *, plugins: list[object]) -> int:
        assert args == ['--collect-only', '-n', '0', '-q', '-p', 'no:cacheprovider']
        collector = cast(Collector, plugins[0])
        session = cast(pytest.Session, SimpleNamespace(items=[SimpleNamespace(nodeid=node) for node in NODES]))
        collector.pytest_collection_finish(session)
        return 0
    assert collect_nodeids(runner=runner) == NODES


def test_prepare_creates_outputs_and_does_not_overwrite(tmp_path: Path) -> None:
    registry = load_registry(write_registry(tmp_path))
    out = tmp_path / 'evidence'
    prepare(FILES, registry, 'shard-a', out)
    before = {file.name: file.read_bytes() for file in out.iterdir()}
    with pytest.raises(ToolBroken, match='非空'):
        prepare(FILES, registry, 'shard-b', out)
    assert {file.name: file.read_bytes() for file in out.iterdir()} == before


def test_output_directory_can_start_empty(tmp_path: Path) -> None:
    out = tmp_path / 'empty'
    out.mkdir()
    registry = load_registry(write_registry(tmp_path))
    prepare(FILES, registry, 'shard-b', out)
    assert (out / registry.evidence.args).read_bytes() == b'tests/test_shard_seal.py\n'


def _mini_repo(tmp_path: Path, addopts: str = '-n logical') -> tuple[dict[str, str], list[str]]:
    """迷你 repo：兩支各一題的考卷、一份登記簿；回傳子行程的環境與命令（PYTHONPATH 只追加）。"""
    (tmp_path / 'pyproject.toml').write_text(f'[tool.pytest.ini_options]\ntestpaths = ["tests"]\naddopts = "{addopts}"\n')
    tests = tmp_path / 'tests'
    tests.mkdir()
    (tests / 'test_verify_shards.py').write_text('def test_a():\n    assert True\n')
    (tests / 'test_shard_seal.py').write_text('def test_b():\n    assert True\n')
    registry = write_registry(tmp_path, REGISTRY)
    source = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if key not in ENVIRONMENT_OPTIONS}
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (env.get('PYTHONPATH'), str(source))))
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env, [sys.executable, '-m', 'governance.status.shard_collect', '--collector', 'collect-1', '--registry', str(registry)]


def test_cli_two_shards_in_mini_repo(tmp_path: Path) -> None:
    """各片只看檔名：考卷檔一匯入就炸、環境裡沒有 pytest 可用，參數檔照樣寫得出來，也不留逐題清單。"""
    env, _ = _mini_repo(tmp_path)
    for file in FILES:
        (tmp_path / file).write_text('raise SystemExit("準備階段不准匯入考卷")\n')
    blocked = tmp_path / 'blocked'
    blocked.mkdir()
    (blocked / 'pytest.py').write_text('raise SystemExit("準備階段不准匯入 pytest")\n')
    env['PYTHONPATH'] = os.pathsep.join((str(blocked), env['PYTHONPATH']))
    command = [sys.executable, '-m', 'governance.status.shard_prepare', '--registry', str(tmp_path / 'verify-shards.toml')]
    outputs = [tmp_path / 'a', tmp_path / 'b']
    for shard, out in zip(('shard-a', 'shard-b'), outputs, strict=True):
        result = subprocess.run([*command, '--shard', shard, '--out', str(out)], cwd=tmp_path,
                                env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert 'scan_root=' not in result.stdout
        assert [path.name for path in out.iterdir()] == ['pytest.args']
    first, second = (set((out / 'pytest.args').read_text().splitlines()) for out in outputs)
    assert not first & second
    assert first | second == {'tests/test_verify_shards.py', 'tests/test_shard_seal.py'}
    again = subprocess.run([*command, '--shard', 'shard-a', '--out', str(outputs[0])],
                           cwd=tmp_path, env=env, capture_output=True, text=True)
    assert again.returncode == 2, again.stdout + again.stderr
    assert '非空' in again.stderr


def test_cli_two_collectors_in_mini_repo_write_the_same_listing(tmp_path: Path) -> None:
    """兩個清點工作各自起一個行程，清單逐位元組相同；考卷代號不灌進日誌，也不覆寫舊證據。"""
    env, command = _mini_repo(tmp_path)
    outputs = [tmp_path / 'one', tmp_path / 'two']
    for index, out in enumerate(outputs, start=1):
        result = subprocess.run([*command, '--collector', f'collect-{index}', '--out', str(out)], cwd=tmp_path,
                                env=env | {'PYTHONHASHSEED': str(index)}, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert '::test_' not in result.stdout + result.stderr
        assert 'scan_root=' not in result.stdout
    first, second = ((out / 'expected.jsonl').read_bytes() for out in outputs)
    assert first == second
    assert [json.loads(line)['nodeid'] for line in first.splitlines()] == [
        'tests/test_shard_seal.py::test_b', 'tests/test_verify_shards.py::test_a']
    again = subprocess.run([*command, '--out', str(outputs[0])], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert again.returncode == 2, again.stdout + again.stderr
    assert '非空' in again.stderr


def test_exam_files_are_every_test_module_under_tests(tmp_path: Path) -> None:
    wanted = ('tests/engine/test_gui_app.py', 'tests/test_shard_seal.py')
    for file in (*reversed(wanted), str(Path('tests') / 'engine' / 'slow_c.py'), 'tests/conftest.py', str(Path('other') / 'test_d.py')):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text('')
    assert exam_files(tmp_path) == wanted


def test_output_path_cannot_be_a_file(tmp_path: Path) -> None:
    out = tmp_path / 'file'
    out.write_text('old')
    with pytest.raises(ToolBroken, match='out'):
        prepare(FILES, load_registry(write_registry(tmp_path)), 'shard-a', out)
    assert out.read_text() == 'old'


def test_collector_rejects_parent_root(tmp_path: Path) -> None:
    session = cast(pytest.Session, SimpleNamespace(config=SimpleNamespace(rootpath=tmp_path.parent)))
    with pytest.raises(pytest.UsageError, match='只准在 repo 根'):
        Collector(tmp_path).pytest_sessionstart(session)


@pytest.mark.parametrize('bad', ['root', 'shard', 'files', 'collector', 'collection'])
def test_cli_tool_broken_becomes_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    from governance.status import shard_collect, shard_prepare
    registry = write_registry(tmp_path)
    for option in ENVIRONMENT_OPTIONS:
        monkeypatch.delenv(option, raising=False)
    monkeypatch.chdir(tmp_path)
    if bad != 'root':
        (tmp_path / 'pyproject.toml').write_text('')
        (tmp_path / 'tests').mkdir()
    def collector(*, root: Path) -> tuple[str, ...]:
        raise ToolBroken('清點故障')
    monkeypatch.setattr(shard_collect, 'collect_nodeids', collector)
    if bad in ('collector', 'collection'):
        name = 'missing' if bad == 'collector' else 'collect-1'
        assert shard_collect.main(['--registry', str(registry), '--collector', name]) == TOOL_BROKEN
        return
    shard = 'missing' if bad == 'shard' else 'shard-a'
    assert shard_prepare.main(['--registry', str(registry), '--shard', shard]) == TOOL_BROKEN


def test_cli_default_out_uses_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from governance.status import shard_collect, shard_prepare
    registry = load_registry(write_registry(tmp_path))
    (tmp_path / 'pyproject.toml').write_text('')
    (tmp_path / 'tests').mkdir()
    for file in FILES:
        (tmp_path / file).write_text('')
    for option in ENVIRONMENT_OPTIONS:
        monkeypatch.delenv(option, raising=False)
    monkeypatch.chdir(tmp_path)
    def collector(*, root: Path) -> tuple[str, ...]:
        assert root == tmp_path
        return NODES
    monkeypatch.setattr(shard_collect, 'collect_nodeids', collector)
    out = tmp_path / registry.evidence.dir
    assert shard_prepare.main(['--registry', 'verify-shards.toml', '--shard', 'shard-a']) == CLEAN
    assert (out / registry.evidence.args).read_text() == 'tests/test_verify_shards.py\n'
    (out / registry.evidence.args).unlink()
    assert shard_collect.main(['--registry', 'verify-shards.toml', '--collector', 'collect-2']) == CLEAN
    assert (out / registry.evidence.expected).read_text() == listing(NODES)


@pytest.mark.parametrize('addopts,environment,message', [
    ('-n logical -k test_a', {}, '篩掉'),
    ('-n logical --deselect=tests/test_shard_seal.py::test_b', {}, '篩掉'),
    ('-n logical --ignore=tests/test_shard_seal.py', {}, '--ignore'),
    ('-n logical tests/test_verify_shards.py', {}, 'testpaths'),
    ('-n logical', {'PYTEST_ADDOPTS': '-k test_a'}, 'PYTEST_ADDOPTS'),
    ('-n logical', {'PYTEST_PLUGINS': 'missing_step6_plugin'}, 'PYTEST_PLUGINS'),
], ids=['keyword', 'deselect', 'ignore', 'positional', 'options', 'plugins'])
def test_cli_refuses_narrowed_collection(tmp_path: Path, addopts: str, environment: dict[str, str],
                                         message: str) -> None:
    """縮小收集面的清點兩份一樣少、實跑也一樣少，收尾看不出來，所以清點當下就回 2、不寫證據。"""
    env, command = _mini_repo(tmp_path, addopts)
    env.update(environment)
    out = tmp_path / 'out'
    result = subprocess.run([*command, '--out', str(out)], cwd=tmp_path,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 2, result.stdout + result.stderr
    assert message in result.stderr
    assert not out.exists()
