"""從收集到夜間參數檔，逐題驗證畫面考卷的選擇。"""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from governance.status import browser_flake_nightly as nightly
from governance.status.shard_collect import collect_nodeids
from governance.status.shard_prepare import ENVIRONMENT_OPTIONS
from governance.verify_shards import load_registry
from tests.test_verify_shards import write_registry


@pytest.mark.parametrize(('file', 'source', 'nodes'), [
    pytest.param('test_shared_fixture.py',
                 'def test_case(browser): pass\n', ('test_case',), id='shared-fixture'),
    pytest.param('test_indirect_fixture.py',
                 'def test_case(page): pass\n', ('test_case',), id='indirect-fixture'),
    pytest.param('test_import_only.py',
                 'from playwright.sync_api import Browser\ndef test_case(): pass\n', (), id='import-only'),
    pytest.param('test_name_only_visual.py',
                 'def test_case(): pass\n', (), id='name-only'),
    pytest.param('test_local_start.py',
                 'def test_case():\n    from playwright.sync_api import sync_playwright as start\n'
                 '    with start(): pass\ndef test_plain(): pass\n', ('test_case',), id='direct-start'),
    pytest.param('test_qualified_start.py',
                 'from playwright import sync_api as api\ndef test_case():\n    with api.sync_playwright(): pass\n',
                 ('test_case',), id='qualified-start'),
    pytest.param('test_mixed_browser.py',
                 'import pytest\n@pytest.mark.parametrize("choice", ["a", "b"])\n'
                 'def test_case(browser, choice): pass\ndef test_plain(): pass\n',
                 ('test_case[a]', 'test_case[b]'), id='mixed-file-nodeids'),
])
def test_nightly_plan_uses_collected_browser_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file: str, source: str, nodes: tuple[str, ...],
) -> None:
    anchor = 'test_anchor_browser.py'
    assert_nightly_plan(tmp_path, monkeypatch, {
        anchor: 'def test_anchor(browser): pass\n',
        file: source,
    }, (f'{anchor}::test_anchor', *(f'{file}::{node}' for node in nodes)))


def assert_nightly_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sources: dict[str, str], nodes: tuple[str, ...],
) -> None:
    engine = tmp_path / 'tests' / 'engine'
    engine.mkdir(parents=True)
    (tmp_path / 'pyproject.toml').write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\naddopts = "--import-mode=importlib"\n',
        encoding='utf-8',
    )
    (engine / 'conftest.py').write_text(
        'import pytest\n@pytest.fixture\ndef browser(): pass\n'
        '@pytest.fixture\ndef page(browser): pass\n', encoding='utf-8',
    )
    for file, source in sources.items():
        (engine / file).write_text(source, encoding='utf-8')
    registry = write_registry(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nightly, 'load_registry', lambda path: load_registry(registry))
    monkeypatch.setattr(nightly, 'resolve_snapshot', lambda *args: {'run_id': None, 'reason': 'test', 'times': {}})
    for name in ENVIRONMENT_OPTIONS:
        monkeypatch.delenv(name, raising=False)
    for name in ('GITHUB_REPOSITORY', 'AOSR_DEFAULT_BRANCH', 'AOSR_TIMING_HEAD'):
        monkeypatch.setitem(os.environ, name, 'test')
    original_main = pytest.main

    def run(args: list[str], *, plugins: list[object]) -> int:
        args[args.index('-n') + 1] = '2'
        return original_main(args, plugins=plugins)

    def collect(*, root: Path, runner: Callable[..., int] = run) -> tuple[str, ...]:
        return collect_nodeids(root=root, runner=runner)

    monkeypatch.setattr(pytest, 'main', run)
    monkeypatch.setattr(nightly, 'collect_nodeids', collect)
    out = tmp_path / 'plan'
    nightly._prepare(1, out, tmp_path / 'output')
    expected = [f'tests/engine/{node}' for node in nodes]
    for pattern in ('expected-*.txt', 'pytest-*.args'):
        actual = sorted(line for path in out.glob(pattern) for line in path.read_text(encoding='utf-8').splitlines())
        assert actual == sorted(expected), pattern
