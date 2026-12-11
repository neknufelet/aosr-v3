"""夜間畫面考卷選題與逐輪結果對帳。"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from governance.exit_codes import TOOL_BROKEN, VIOLATION, ToolBroken
from governance.status.browser_flake_nightly import partition, select_nodeids, summarize
from governance.verify_shards import load_registry
from tests.test_verify_shards import write_registry


def test_selection_uses_collected_browser_files_and_includes_mixed_files(tmp_path: Path) -> None:
    engine = tmp_path / "tests" / "engine"
    engine.mkdir(parents=True)
    sources = {
        "test_new_browser.py": "",
        "test_chart_visual.py": "",
        "test_mixed.py": "from tests.engine.test_gui_browser import browser",
        "test_embedded.py": "def test_a():\n    from playwright.sync_api import sync_playwright",
        "test_server.py": "# playwright is only mentioned here",
        "slow_excluded_browser.py": "",
    }
    for name, source in sources.items():
        (engine / name).write_text(source, encoding="utf-8")
    collected = tuple(f"tests/engine/{name}::test_a" for name in sources if not name.startswith("slow_"))
    assert select_nodeids(tmp_path, collected) == tuple(sorted(collected[:-1]))
    with pytest.raises(ToolBroken, match="畫面考卷"):
        select_nodeids(tmp_path, collected[-1:])


NODES = (
    "tests/engine/test_gui_browser.py::test_flaky[a,b]",
    "tests/engine/test_gui_browser.py::TestWidget::test_stable",
)


def _junit(path: Path, *rows: str) -> None:
    path.write_text(f'<testsuites><testsuite>{"".join(rows)}</testsuite></testsuites>', encoding="utf-8")


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_partition_keeps_files_together_and_balances_by_historical_seconds(tmp_path: Path) -> None:
    registry = load_registry(write_registry(tmp_path))
    files = tuple(f'tests/engine/test_{index}_browser.py' for index in range(5))
    nodes = (*[f'{file}::test_a' for file in files], f'{files[0]}::test_b')
    weights = dict(zip(files, (2000, 1500, 1300, 800, 400), strict=True))

    parts = partition(nodes, weights, registry, rounds=3)

    assert sorted(node for part in parts for node in part) == sorted(nodes)
    assert all(sum(weights[file] for file in {node.split('::')[0] for node in part}) <= 4800 for part in parts)
    assert any(set(parts_nodes) >= {nodes[0], nodes[-1]} for parts_nodes in parts)


def _plan(root: Path, parts: tuple[tuple[str, ...], ...]) -> Path:
    plan = root / 'plan'
    plan.mkdir()
    for part, nodes in enumerate(parts, 1):
        (plan / f'expected-{part}.txt').write_text('\n'.join(nodes) + '\n', encoding='utf-8')
    return plan


def _artifact(root: Path, round_: int, part: int, code: int, *rows: str) -> None:
    artifact = root / f'browser-part-{round_}-{part}'
    artifact.mkdir()
    (artifact / 'pytest.json').write_text(f'{{"exit_code": {code}}}', encoding='utf-8')
    _junit(artifact / 'junit.xml', *rows)


def test_summarize_counts_teardown_once_and_keeps_first_line(tmp_path: Path) -> None:
    stable = '<testcase classname="tests.engine.test_gui_browser.TestWidget" name="test_stable"/>'
    flaky = '<testcase classname="tests.engine.test_gui_browser" name="test_flaky[a,b]"'
    plan = _plan(tmp_path, (NODES,))
    out = tmp_path / 'out'
    _artifact(tmp_path, 1, 1, 1, stable, f'{flaky}><failure message="畫面錯誤&#10;第二行"/></testcase>',
              f'{flaky}><error message="清理也失敗"/></testcase>')
    _artifact(tmp_path, 2, 1, 0, stable, f'{flaky}/>')

    assert summarize(plan, tmp_path, out, rounds=2, parts=1) == VIOLATION
    assert _csv(out / "tests.csv") == [
        {"test": NODES[0], "runs": "2", "failures": "1", "skips": "0", "first_failure": "畫面錯誤"},
        {"test": NODES[1], "runs": "2", "failures": "0", "skips": "0", "first_failure": ""},
    ]


def test_incomplete_round_records_observed_tests_only(tmp_path: Path) -> None:
    extra = 'tests/engine/test_gui_home_page_visual.py::test_preview'
    plan = _plan(tmp_path, (NODES, (extra,)))
    out = tmp_path / 'out'
    _artifact(tmp_path, 1, 1, 2, '<testcase classname="tests.engine.test_gui_browser.TestWidget" name="test_stable"/>')

    assert summarize(plan, tmp_path, out, rounds=1, parts=2) == TOOL_BROKEN
    rows = _csv(out / "tests.csv")
    assert [(row["test"], row["runs"], row["failures"]) for row in rows] == [
        (NODES[1], "1", "0"), (NODES[0], "0", "0"),
        (extra, "0", "0"),
    ]
    first, second = _csv(out / "rounds.csv")
    assert first["pytest_exit"] == "2"
    assert first["missing"] == "1"
    assert second["pytest_exit"] == ""
    assert second["missing"] == "1"
