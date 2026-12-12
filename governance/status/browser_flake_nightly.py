"""用正式分片的全套清點選出畫面測項，保留每輪 JUnit 和統計。"""
from __future__ import annotations

import argparse
import ast
import csv
import inspect
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from statistics import median
from textwrap import dedent

import pytest

from governance.checks.green_shard_evidence import TestKey, _mapped_files, read_junit
from governance.exit_codes import CLEAN, TOOL_BROKEN, VIOLATION, ToolBroken, note
from governance.shard_timing import assign, resolve_snapshot
from governance.status.shard_history import RetryBudget, command, locate, read_cloud
from governance.status.shard_prepare import ENVIRONMENT_OPTIONS, collect_nodeids
from governance.verify_shards import Registry, load_registry

# 依主線九片收據的逐題耗時，在四個 pytest 工人上替每片留出安裝與額外負載的時間。
TARGET_TEST_SECONDS = 20 * 60 * 4
FALLBACK_PARTS = 4
GITHUB_MATRIX_LIMIT = 256


def _browser_file(root: Path, file: str) -> bool:
    path = PurePosixPath(file)
    if path.parts[:2] != ('tests', 'engine'):
        return False
    if path.name.endswith(('_browser.py', '_visual.py')):
        return True
    # 和分片登記簿的 browser 群用同一個辨認方式，也收自己啟動 Playwright 的考卷。
    source = (root / file).read_text(encoding='utf-8')
    if 'test_gui_browser' not in source and 'playwright' not in source:
        return False
    for node in ast.walk(ast.parse(source, filename=file)):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module.split('.')[-1] == 'test_gui_browser' or node.module.split('.')[0] == 'playwright':
                return True
        if isinstance(node, ast.Import) and any(alias.name.split('.')[0] == 'playwright' for alias in node.names):
            return True
    return False


def _test_file(nodeid: str) -> str:
    return nodeid.partition('::')[0]


def select_nodeids(root: Path, collected: Iterable[str]) -> tuple[str, ...]:
    """保留原有檔案選題介面，供只有測項代號的呼叫端使用。"""
    nodes = tuple(collected)
    files = {_test_file(node) for node in nodes}
    browser_files = {file for file in files if _browser_file(root, file)}
    selected = tuple(sorted(node for node in nodes if _test_file(node) in browser_files))
    if not selected:
        raise ToolBroken('全套清點沒有找到畫面考卷')
    return selected


_PLAYWRIGHT_STARTERS = {'playwright.sync_api.sync_playwright', 'playwright.async_api.async_playwright'}


def _playwright_imports(nodes: Iterable[ast.AST]) -> dict[str, str]:
    imports: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name.partition('.')[0]
                if name == 'playwright':
                    imports[alias.asname or name] = alias.name if alias.asname else name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.partition('.')[0] == 'playwright':
                imports.update((alias.asname or alias.name, f'{node.module}.{alias.name}') for alias in node.names)
    return imports


class BrowserCollection:
    def __init__(self) -> None:
        self.nodeids: set[str] = set()
        self.module_imports: dict[Path, dict[str, str] | None] = {}

    def run(self, args: list[str], *, plugins: list[object]) -> int:
        return pytest.main(args, plugins=[*plugins, self])

    def _starts_playwright(self, item: pytest.Function) -> bool:
        if item.path not in self.module_imports:
            source = item.path.read_text(encoding='utf-8')
            self.module_imports[item.path] = (
                _playwright_imports(ast.parse(source).body) if 'playwright' in source else None
            )
        imports = self.module_imports[item.path]
        if imports is None:
            return False
        function = ast.parse(dedent(inspect.getsource(item.function)))
        aliases = {**imports, **_playwright_imports(ast.walk(function))}
        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                name, dot, suffix = ast.unparse(node.func).partition('.')
                if f'{aliases.get(name, name)}{dot}{suffix}' in _PLAYWRIGHT_STARTERS:
                    return True
        return False

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        for item in session.items:
            if not isinstance(item, pytest.Function) or PurePosixPath(item.nodeid).parts[:2] != ('tests', 'engine'):
                continue
            if 'browser' in item.fixturenames or self._starts_playwright(item):
                self.nodeids.add(item.nodeid)


def partition(
    nodes: tuple[str, ...], times: Mapping[str, float], registry: Registry, *, rounds: int,
) -> tuple[tuple[str, ...], ...]:
    """沿用正式分片的最重優先與共用前置群，只分配這次選中的畫面考卷。"""
    files = sorted({_test_file(node) for node in nodes})
    if not files or rounds < 1:
        raise ToolBroken('至少要有一題畫面考卷、一輪執行')
    groups = tuple(replace(group, files=chosen) for group in registry.groups
                   if (chosen := tuple(file for file in group.files if file in files)))
    groups = tuple(group for group in groups if not group.name.startswith('balance-'))
    units = len(files) - sum(len(group.files) - 1 for group in groups)
    known = [times[file] for file in files if file in times]
    parts_limit = min(units, GITHUB_MATRIX_LIMIT // rounds)
    start = 1 if known else min(FALLBACK_PARTS, units)
    default = median(known) if known else 1.0
    weights = {file: times.get(file, default) for file in files}
    for count in range(start, parts_limit + 1):
        names = tuple(str(index) for index in range(1, count + 1))
        assigned = assign(files, replace(registry, shards=names, groups=groups, head_start=()), weights)
        loads = dict.fromkeys(names, 0.0)
        for file, name in assigned.items():
            loads[name] += weights[file]
        if not known or max(loads.values()) <= TARGET_TEST_SECONDS:
            note(f'{count} 片，逐題秒數合計依分片順序：{list(loads.values()) if known else "沒有歷史秒數"}')
            return tuple(tuple(node for node in nodes if assigned[_test_file(node)] == name) for name in names)
    raise ToolBroken('依目前歷史耗時、輪數與工作數上限，無法把畫面考卷分到目標時長內')


def write_plan(out: Path, parts: tuple[tuple[str, ...], ...], rounds: int, github_output: Path) -> None:
    out.mkdir(parents=True)
    for index, nodes in enumerate(parts, 1):
        (out / f'expected-{index}.txt').write_text(''.join(f'{node}\n' for node in nodes), encoding='utf-8')
        (out / f'pytest-{index}.args').write_text(''.join(f'{node}\n' for node in nodes), encoding='utf-8')
    matrix = {'round': list(range(1, rounds + 1)), 'part': list(range(1, len(parts) + 1))}
    with github_output.open('a', encoding='utf-8') as stream:
        stream.write(f'rounds={rounds}\nparts={len(parts)}\nmatrix={json.dumps(matrix, separators=(",", ":"))}\n')


@dataclass
class TestTotals:
    runs: int = 0
    failures: int = 0
    skips: int = 0
    first_failure: str = ''


@dataclass(frozen=True)
class Result:
    message: str = ''
    skipped: bool = False


def _results(path: Path, expected: dict[TestKey, str]) -> tuple[dict[str, Result], int]:
    root = read_junit(path.read_bytes(), '畫面', path.name)
    results: dict[str, Result] = {}
    unexpected = 0
    observed: set[str] = set()
    for case in root.iter('testcase'):
        node = expected.get((case.get('classname', ''), case.get('name', '')))
        if node is None:
            unexpected += 1
            continue
        for child in case:
            if child.tag in {'failure', 'error'}:
                lines = (child.get('message') or child.text or child.tag).strip().splitlines()
                results[node] = Result(results.get(node, Result()).message or next(iter(lines), child.tag))
                break
        else:
            if node in observed:
                unexpected += 1
            observed.add(node)
            # 同一題本體和清理都失敗時，pytest 可能拆成兩筆，只計一次失敗。
            results.setdefault(node, Result(skipped=case.find('skipped') is not None))
    return results, unexpected


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)


def _tally(totals: dict[str, TestTotals], results: dict[str, Result]) -> tuple[int, int]:
    failures = skips = 0
    for node, result in results.items():
        row = totals[node]
        row.runs += not result.skipped
        row.skips += result.skipped
        row.failures += bool(result.message)
        row.first_failure = row.first_failure or result.message
        failures += bool(result.message)
        skips += result.skipped
    return failures, skips


def summarize(plan: Path, artifacts: Path, out: Path, *, rounds: int, parts: int) -> int:
    """依計畫對帳各輪各片的 JUnit；缺件時仍保留已量到的題目。"""
    expected = [tuple((plan / f'expected-{part}.txt').read_text(encoding='utf-8').splitlines())
                for part in range(1, parts + 1)]
    all_nodes = sorted(node for nodes in expected for node in nodes)
    if not all_nodes or len(set(all_nodes)) != len(all_nodes) or any(not nodes for nodes in expected):
        raise ToolBroken('分片計畫空白或有重複題目')
    _mapped_files(tuple(all_nodes))
    keys = [dict(zip((key for key, _ in _mapped_files(nodes)), nodes, strict=True)) for nodes in expected]
    totals = {node: TestTotals() for node in all_nodes}
    round_rows: list[tuple[object, ...]] = []
    verdict = CLEAN
    for round_ in range(1, rounds + 1):
        for part, part_keys in enumerate(keys, 1):
            artifact = artifacts / f'browser-part-{round_}-{part}'
            code, results, unexpected, issue = _read_part(artifact, part_keys)
            failures, skips = _tally(totals, results)
            missing = len(part_keys) - len(results)
            if issue or missing or unexpected or skips or code != int(bool(failures)):
                verdict = TOOL_BROKEN
            elif failures:
                verdict = max(verdict, VIOLATION)
            round_rows.append((round_, part, code, missing, unexpected, skips, failures, issue))
    out.mkdir(parents=True)
    ordered = sorted(totals.items(), key=lambda item: (-item[1].failures, item[0]))
    _write_csv(out / 'tests.csv', ('test', 'runs', 'failures', 'skips', 'first_failure'),
               ((node, row.runs, row.failures, row.skips, row.first_failure) for node, row in ordered))
    _write_csv(out / 'rounds.csv', ('round', 'part', 'pytest_exit', 'missing', 'unexpected', 'skips', 'failures', 'issue'), round_rows)
    note(f'彙總 {len(all_nodes)} 題、{rounds} 輪、每輪 {parts} 片，離開碼 {verdict}。')
    return verdict


def _read_part(artifact: Path, expected: dict[TestKey, str]) -> tuple[int | None, dict[str, Result], int, str]:
    code: int | None = None
    issues: list[str] = []
    try:
        raw = json.loads((artifact / 'pytest.json').read_text(encoding='utf-8'))
        if not isinstance(raw, dict) or type(raw.get('exit_code')) is not int:
            raise ToolBroken('pytest 片段缺少離開碼')
        code = raw['exit_code']
    except (OSError, ValueError, ToolBroken) as exc:
        issues.append(str(exc))
    try:
        results, unexpected = _results(artifact / 'junit.xml', expected)
    except (OSError, ToolBroken) as exc:
        results, unexpected = {}, 0
        issues.append(str(exc))
    return code, results, unexpected, '；'.join(issues)


def _prepare(rounds: int, out: Path, github_output: Path) -> None:
    for name in ENVIRONMENT_OPTIONS:
        if os.environ.get(name, '').strip():
            raise ToolBroken(f'全套清點不收環境帶進來的選項或外掛：{name}')
    root = Path.cwd()
    browser = BrowserCollection()
    collected = collect_nodeids(root=root, runner=browser.run)
    selected = tuple(sorted(node for node in collected if node in browser.nodeids))
    if not selected:
        raise ToolBroken('全套清點沒有找到畫面考卷')
    files = tuple(sorted({_test_file(node) for node in selected}))
    repository, branch = os.environ['GITHUB_REPOSITORY'], os.environ['AOSR_DEFAULT_BRANCH']
    # 首次手動驗收即使指定分支，仍取主線的正式歷史耗時。
    base = os.environ['AOSR_TIMING_HEAD']
    budget = RetryBudget()

    def call(argv: list[str]) -> str:
        return command(argv, budget=budget)

    snapshot = resolve_snapshot({'before': base}, lambda sha: read_cloud(sha, repository, branch, files, call=call),
                                lambda sha: locate(sha, repository, branch, call=call))
    note(f"畫面考卷歷史耗時來源：{snapshot['run_id'] or snapshot['reason']}")
    times = snapshot['times']
    if not isinstance(times, dict):
        raise ToolBroken('歷史耗時應為考卷檔名到秒數的對照')
    registry = load_registry(root / 'governance/verify-shards.toml')
    write_plan(out, partition(selected, times, registry, rounds=rounds), rounds, github_output)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='畫面考卷分片計畫與逐題彙總')
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--github-output', type=Path, required=True)
    summary = commands.add_parser('summarize')
    summary.add_argument('--plan', type=Path, required=True)
    summary.add_argument('--artifacts', type=Path, required=True)
    summary.add_argument('--parts', type=int, required=True)
    for action in (prepare, summary):
        action.add_argument('--rounds', type=int, required=True)
        action.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.rounds <= GITHUB_MATRIX_LIMIT:
            raise ToolBroken(f'--rounds 須介於 1 與 {GITHUB_MATRIX_LIMIT} 之間')
        if args.command == 'prepare':
            _prepare(args.rounds, args.out, args.github_output)
            return CLEAN
        return summarize(args.plan, args.artifacts, args.out, rounds=args.rounds, parts=args.parts)
    except (KeyError, OSError, SyntaxError, ToolBroken) as exc:
        note(str(exc))
        return TOOL_BROKEN


if __name__ == '__main__':
    sys.exit(main())
