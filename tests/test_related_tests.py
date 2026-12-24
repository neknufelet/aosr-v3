"""用沙盒 Git 提交驗證相關考卷工具的命令列，樣本檔本身不會被執行。

樣本路徑一律用片段拼出來：寫成整段的話，引用檢查會把它當成這棵樹裡的死引用。
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest

from governance.checks.green_finalizer_mode import Run, git_replan, plan_problems
from governance.git_range import DiffEntry
from governance.test_picker import tiers
from governance.test_picker.git_tree import GitTree
from governance.test_picker.manual import MAPPING, ManualMap
from governance.verify_shards import Registry, Tiers, load_registry
from tests.conftest import GitSandbox

ROOT = Path(__file__).resolve().parents[1]
MODULE = "governance.test_picker"


def p(*parts: str) -> str:
    return "/".join(parts)


READER = p("tests", "engine", "test_reader.py")
SOURCE = p("src", "aosr", "velocity.py")
SHARED = p("tests", "engine", "test_shared.py")
PROBE = p("tests", "engine", "_speed_probe.py")
SLOW = p("tests", "engine", "slow_velocity.py")
UNRELATED = p("tests", "engine", "test_unrelated_browser.py")


def commit(repo: GitSandbox, files: dict[str, str | None]) -> str:
    for path, content in files.items():
        target = repo.root / path
        if content is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    repo.git("add", "--", *files)
    repo.git("commit", "-qm", "sample")
    return repo.git("rev-parse", "HEAD").stdout.strip()


@pytest.fixture
def repo(git_sandbox: GitSandbox) -> GitSandbox:
    return git_sandbox


def manual_map(path: str, test: str, why: str, *, scan: bool = False) -> str:
    return (
        "[[map]]\n"
        f"paths = [{json.dumps(path)}]\n"
        f"tests = [{json.dumps(test)}]\n"
        f"source = {json.dumps('人工', ensure_ascii=False)}\n"
        f"reason = {json.dumps(why, ensure_ascii=False)}\n"
        + ("scan = true\n" if scan else "")
    )


def invoke(
    repo: GitSandbox,
    base: str,
    mapping: str = "map = []\n",
    *,
    timing: dict[str, object] | None = None,
    head: str = "HEAD",
    seed: str = "1",
) -> subprocess.CompletedProcess[bytes]:
    config = repo.root.parent / "mapping.toml"
    config.write_text(mapping, encoding="utf-8")
    argv = [sys.executable, "-m", MODULE, "--base", base, "--head", head, "--mapping", str(config)]
    if timing is not None:
        snapshot = repo.root.parent / "timing.json"
        snapshot.write_text(json.dumps(timing), encoding="utf-8")
        argv.extend(("--timing", str(snapshot)))
    # 跟沙盒一樣：不帶外面的 GIT_*、不讀全域與系統設定，工具自己從工作目錄找到沙盒那棵樹。
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("GIT_") and key != "AOSR_TIMING_SNAPSHOT"}
    env.update(
        PYTHONPATH=str(ROOT),
        PYTHONHASHSEED=seed,
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CEILING_DIRECTORIES=str(repo.root.parent),
        PYTHONDONTWRITEBYTECODE="1",
    )
    return subprocess.run(argv, cwd=repo.root, env=env, capture_output=True, check=False)


def output(result: subprocess.CompletedProcess[bytes]) -> str:
    return (result.stdout + result.stderr).decode("utf-8")


def reasons(report: str, test: str) -> list[str]:
    """某支入選考卷底下的理由行（不含估時行）。"""
    lines = report.splitlines()
    index = lines.index(f"  {test}")
    found = []
    for line in lines[index + 1:]:
        if not line.startswith("    "):
            break
        if " → " in line:
            found.append(line)
    return found


def assert_picked(result: subprocess.CompletedProcess[bytes], test: str, path: str, rule: str) -> None:
    report = output(result)
    assert result.returncode == 0, report
    assert any(path in line and rule in line for line in reasons(report, test)), report


def listed(result: subprocess.CompletedProcess[bytes], test: str) -> bool:
    return f"  {test}" in output(result).splitlines()


@pytest.mark.parametrize(("files", "path", "rule"), [
    ({SOURCE: "SPEED = 1", READER: "from aosr.velocity import SPEED"}, SOURCE, "匯入"),
    ({
        SOURCE: "SPEED = 1",
        p("tests", "engine", "_shared.py"): "from aosr.velocity import SPEED",
        READER: "from ._shared import SPEED",
    }, SOURCE, "輔助檔"),
    ({
        SHARED: "EXAMPLE = 1",
        READER: "from tests.engine.test_shared import EXAMPLE",
    }, SHARED, "匯入"),
    ({
        PROBE: "SPEED = 1",
        READER: "ARGV = ['python', '-m', 'tests.engine._speed_probe']",
    }, PROBE, "探針"),
    ({
        SOURCE: "SPEED = 1",
        PROBE: "from aosr.velocity import SPEED",
        READER: "ARGV = 'python -m tests.engine._speed_probe'",
    }, SOURCE, "探針"),
    ({
        p("tests", "engine", "data", "velocities.csv"): "1",
        READER: f"FILE = {p('tests', 'engine', 'data', 'velocities.csv')!r}",
    }, p("tests", "engine", "data", "velocities.csv"), "資料路徑"),
    ({p("blueprint", "velocity.json"): "[]", READER: f"FILE = {p('blueprint', 'velocity.json')!r}"},
     p("blueprint", "velocity.json"), "資料路徑"),
    ({p("docs", "decisions", "velocity.md"): "detail",
      READER: f"AT = {p('docs', 'decisions', 'velocity.md') + ':1'!r}"},
     p("docs", "decisions", "velocity.md"), "行號"),
    ({SOURCE: "SPEED = 1", p("tests", "engine", "test_velocity.py"): "assert True"}, SOURCE, "檔名"),
    ({
        p("src", "aosr", "gui", "static", "front-page.css"): "body {}",
        READER: f"SCRIPT = {p('assets', 'front-page.css')!r}",
    }, p("src", "aosr", "gui", "static", "front-page.css"), "資源檔名"),
], ids=["import", "helper", "import-test", "probe", "probe-import", "test-data", "blueprint", "line",
        "filename", "asset"])
def test_follows_each_relationship(repo: GitSandbox, files: dict[str, str], path: str, rule: str) -> None:
    base = commit(repo, dict(files))
    commit(repo, {path: files[path] + "\n# Edited\n"})
    test = p("tests", "engine", "test_velocity.py") if rule == "檔名" else READER
    assert_picked(invoke(repo, base), test, path, rule)


def test_chain_of_imported_tests_reaches_the_outer_test(repo: GitSandbox) -> None:
    """考卷匯入考卷、再匯入考卷：改最裡面那支，最外面的也要入選。"""
    inner = p("tests", "engine", "test_base.py")
    base = commit(repo, {
        inner: "EXAMPLE = 1",
        SHARED: "from tests.engine.test_base import EXAMPLE",
        READER: "from tests.engine.test_shared import EXAMPLE",
    })
    commit(repo, {inner: "EXAMPLE = 2"})
    result = invoke(repo, base)
    assert_picked(result, READER, inner, f"經輔助檔 {SHARED}")
    assert_picked(result, SHARED, inner, "匯入")


def test_imported_test_carries_its_program_imports_to_importers(repo: GitSandbox) -> None:
    """外層考卷從共用考卷拿到產品程式的值：產品改了，外層也要入選（審查 #1945 擋合併 1）。"""
    base = commit(repo, {
        SOURCE: "SPEED = 1",
        SHARED: "from aosr.velocity import SPEED",
        READER: "from tests.engine.test_shared import SPEED",
    })
    commit(repo, {SOURCE: "SPEED = 2"})
    result = invoke(repo, base)
    assert_picked(result, SHARED, SOURCE, "匯入")
    assert_picked(result, READER, SOURCE, f"經輔助檔 {SHARED}")


@pytest.mark.parametrize(("path", "literal", "rule"), [
    (p("blueprint", "speed.txt"), "./" + p("blueprint", "speed.txt"), "資料路徑"),
    (p("tests", "engine", "data", "speed.csv"), "./" + p("tests", "engine", "data", "speed.csv"), "資料路徑"),
    (PROBE, "./" + PROBE, "探針"),
    (p("docs", "decisions", "speed.md"), "./" + p("docs", "decisions", "speed.md") + ":3", "行號"),
], ids=["blueprint", "test-data", "probe", "paper-line"])
def test_dot_slash_paths_match_like_plain_paths(repo: GitSandbox, path: str, literal: str, rule: str) -> None:
    """寫成 ./ 開頭的完整路徑與不帶 ./ 的同一個檔，兩支讀者都要入選（審查 #1945 擋合併 2）。"""
    plain = p("tests", "engine", "test_plain.py")
    bare = literal.removeprefix("./")
    base = commit(repo, {path: "1", plain: f"FILE = {bare!r}", READER: f"FILE = {literal!r}"})
    commit(repo, {path: "2"})
    result = invoke(repo, base)
    assert_picked(result, plain, path, rule)
    assert_picked(result, READER, path, rule)


def test_each_rule_keeps_one_shortest_chain(repo: GitSandbox) -> None:
    """同一種關係經兩支輔助檔到同一個改動，只印排序最前的那一條。"""
    base = commit(repo, {
        SOURCE: "SPEED = 1",
        p("tests", "engine", "_left.py"): "from aosr.velocity import SPEED",
        p("tests", "engine", "_right.py"): "from aosr.velocity import SPEED",
        READER: "from ._left import SPEED\nfrom ._right import SPEED as OTHER",
    })
    commit(repo, {SOURCE: "SPEED = 2"})
    result = invoke(repo, base)
    lines = [line for line in reasons(output(result), READER) if SOURCE in line]
    assert result.returncode == 0, output(result)
    assert len(lines) == 1 and p("tests", "engine", "_left.py") in lines[0], output(result)


@pytest.mark.parametrize("new_path", [None, p("src", "aosr", "new_velocity.py")], ids=["delete", "rename"])
def test_keeps_relationships_from_before_a_source_disappeared(repo: GitSandbox, new_path: str | None) -> None:
    base = commit(repo, {SOURCE: "SPEED = 1", READER: "from aosr.velocity import SPEED"})
    changes: dict[str, str | None] = {SOURCE: None, READER: "assert True"}
    if new_path:
        changes[new_path] = "SPEED = 1"
        changes[READER] = "from aosr.new_velocity import SPEED"
    commit(repo, changes)
    assert_picked(invoke(repo, base), READER, SOURCE, "匯入")


@pytest.mark.parametrize("path", [
    "tests/conftest.py", "tests/engine/conftest.py", "pyproject.toml", "uv.lock",
    ".python-version", ".github/workflows/verify.yml", "governance/verify-shards.toml",
])
def test_global_file_requests_full_cloud_suite(repo: GitSandbox, path: str) -> None:
    base = commit(repo, {path: "# before", READER: "assert True"})
    commit(repo, {path: "# after"})
    result = invoke(repo, base)
    assert result.returncode == 1, output(result)
    assert all(item in output(result) for item in (path, "全域", "交雲端全套"))


@pytest.mark.parametrize("path", ["extra.bin", p("src", "aosr", "unchecked.py"), p("docs", "decisions", "unlinked.md")])
def test_unknown_file_requests_full_cloud_suite(repo: GitSandbox, path: str) -> None:
    base = commit(repo, {READER: "assert True"})
    commit(repo, {path: "# unknown addition"})
    result = invoke(repo, base)
    assert result.returncode == 1, output(result)
    assert all(item in output(result) for item in (path, "不認得", "交雲端全套"))


def test_tree_scan_rule_lists_its_test_but_does_not_count_as_a_user(repo: GitSandbox) -> None:
    """掃描整棵考卷樹的人工列：考卷照樣列出，但沒人用的探針仍是不認得、交雲端。"""
    scan = p("tests", "test_scan_all.py")
    orphan = p("tests", "engine", "_orphan_probe.py")
    base = commit(repo, {scan: "assert True", orphan: "VALUE = 1"})
    commit(repo, {orphan: "VALUE = 2"})
    result = invoke(repo, base, manual_map("tests/*.py", scan, "掃描整棵考卷樹", scan=True))
    report = output(result)
    assert result.returncode == 1, report
    assert any(orphan in line and "掃描整棵考卷樹" in line for line in reasons(report, scan)), report
    assert f"  不認得　{orphan}" in report, report


def test_readme_change_is_explicitly_ignored(repo: GitSandbox) -> None:
    base = commit(repo, {"README.md": "before"})
    commit(repo, {"README.md": "after"})
    result = invoke(repo, base)
    assert result.returncode == 0, output(result)
    assert "  可忽略　README.md　" in output(result)


def test_changed_test_itself_is_listed(repo: GitSandbox) -> None:
    base = commit(repo, {READER: "assert True"})
    commit(repo, {READER: "assert 1 == 1"})
    assert_picked(invoke(repo, base), READER, READER, "考卷本身")


@pytest.mark.parametrize(("path", "test"), [("missing/*", READER), (SOURCE, "tests/test_missing*")])
def test_each_manual_pattern_must_match_an_existing_file(repo: GitSandbox, path: str, test: str) -> None:
    base = commit(repo, {SOURCE: "SPEED = 1", READER: "assert True"})
    commit(repo, {SOURCE: "SPEED = 2"})
    mapping = (
        "[[map]]\n"
        f"paths = [{json.dumps(SOURCE)}, {json.dumps(path)}]\n"
        f"tests = [{json.dumps(READER)}, {json.dumps(test)}]\n"
        "source = '人工'\nreason = '人工補線'\n"
    )
    result = invoke(repo, base, mapping)
    assert result.returncode == 2, output(result)
    assert (path if path != SOURCE else test) in output(result)


def test_builtin_mapping_rows_all_match_files_in_this_tree() -> None:
    """版控的人工對照表：每列每個樣式都要對得到這棵樹裡現存的檔。"""
    manual = ManualMap(MAPPING)
    heads = {glob.split("/", 1)[0] for rule in manual.rules for glob in (*rule.paths, *rule.tests)}
    files = {
        path.relative_to(ROOT).as_posix()
        for head in sorted(heads)
        for path in ((ROOT / head).rglob("*") if (ROOT / head).is_dir() else [ROOT / head])
        if path.is_file() and "__pycache__" not in path.parts
    }
    manual.validate(files)


def test_dot_slash_file_named_like_a_probe_module_is_not_a_probe_user(repo: GitSandbox) -> None:
    """`./tests.engine._speed_probe` 是根目錄的一般檔，不是探針模組名；沒人用的探針仍要回 1（審查 #1945 第二輪）。"""
    lookalike = "tests.engine._speed_probe"
    base = commit(repo, {PROBE: "SPEED = 1", lookalike: "1", READER: f"FILE = {'./' + lookalike!r}"})
    commit(repo, {PROBE: "SPEED = 2"})
    result = invoke(repo, base)
    assert result.returncode == 1, output(result)
    assert not listed(result, READER), output(result)
    assert f"  不認得　{PROBE}　" in output(result), output(result)


# 正式人工表裡這幾組配對是歷史紅燈找出來的；從表上誤刪時要紅，不能只靠縮小樣本（審查 #1945 建議 1）。
BUILTIN_PAIRS = [
    ("src/aosr/gui/static/home.css", "tests/engine/test_gui_construction_input_browser.py", False),
    ("src/aosr/gui/static/home.css", "tests/engine/test_gui_measured_input_browser.py", False),
    ("src/aosr/gui/static/home.css", "tests/engine/test_gui_zone_choices_browser.py", False),
    ("src/aosr/gui/static/zone_overview.js", "tests/engine/test_gui_material_picker_preview_browser.py", False),
    ("src/aosr/gui/static/elevation.js", "tests/engine/test_gui_input_open_last_browser.py", False),
    ("docs/decisions/five-seats.md", "tests/engine/test_model_catalogue.py", False),
    ("tests/engine/conftest.py", "tests/test_browser_release_before_unroute.py", True),
]


@pytest.mark.parametrize(("path", "test", "scan"), BUILTIN_PAIRS, ids=[f"{pair[0]}->{pair[1]}" for pair in BUILTIN_PAIRS])
def test_builtin_mapping_keeps_history_pairs(path: str, test: str, scan: bool) -> None:
    assert (ROOT / path).is_file() and (ROOT / test).is_file()
    links = ManualMap(MAPPING).associations({path}, {test}, scan=scan)
    assert test in links.get(path, {}), f"{MAPPING} 沒有把 {path} 對到 {test}"


def test_probe_names_and_data_paths_match_whole_references(repo: GitSandbox) -> None:
    file = p("tests", "engine", "data", "speed.json")
    base = commit(repo, {
        PROBE: "SPEED = 1", file: "[]",
        READER: f"ARGV = ['tests.engine._speed_probe_other', {file + '.bak'!r}]",
    })
    commit(repo, {PROBE: "SPEED = 2", file: "[1]"})
    result = invoke(repo, base)
    assert result.returncode == 1, output(result)
    assert not listed(result, READER), output(result)


def test_deleted_tests_are_never_suggested(repo: GitSandbox) -> None:
    base = commit(repo, {SOURCE: "SPEED = 1", READER: "from aosr.velocity import SPEED"})
    commit(repo, {SOURCE: "SPEED = 2", READER: None})
    result = invoke(repo, base)
    assert result.returncode == 1, output(result)
    assert not listed(result, READER), output(result)


def test_bad_git_reference_is_tool_failure(repo: GitSandbox) -> None:
    commit(repo, {SOURCE: "SPEED = 1"})
    result = invoke(repo, "does-not-exist")
    assert result.returncode == 2, output(result)
    assert "does-not-exist" in output(result)


def test_dirty_checkout_cannot_give_complete_list_for_head(repo: GitSandbox) -> None:
    base = commit(repo, {READER: "assert True"})
    (repo.root / READER).write_text("assert False", encoding="utf-8")
    result = invoke(repo, base)
    assert result.returncode == 1, output(result)
    assert f"  未提交　{READER}　" in output(result)


def test_repeated_input_is_byte_identical_even_with_different_hash_seeds(repo: GitSandbox) -> None:
    base = commit(repo, {SOURCE: "SPEED = 1", READER: "from aosr.velocity import SPEED",
                         SLOW: "from aosr.velocity import SPEED"})
    commit(repo, {SOURCE: "SPEED = 2", "README.md": "description"})
    first = invoke(repo, base)
    second = invoke(repo, base, seed="2")
    assert first.returncode == second.returncode == 0
    assert first.stdout == second.stdout and first.stderr == second.stderr
    assert "慢速考卷" in output(first) and "可忽略" in output(first)


def test_reads_verify_timing_snapshot_and_keeps_unknown_slow_time_separate(repo: GitSandbox) -> None:
    base = commit(repo, {SOURCE: "SPEED = 1", READER: "from aosr.velocity import SPEED",
                         SLOW: "from aosr.velocity import SPEED"})
    commit(repo, {SOURCE: "SPEED = 2"})
    timing: dict[str, object] = {
        "timing_source": "history", "run_id": "123", "sha": base, "reason": "", "times": {READER: 12.5},
    }
    result = invoke(repo, base, timing=timing)
    report = output(result)
    assert_picked(result, READER, SOURCE, "匯入")
    assert_picked(result, SLOW, SOURCE, "匯入")
    assert "12.5" in report and "verify #123" in report
    assert f"  {SLOW}" in report.split("慢速考卷")[-1]
    assert "無估時" in report.split("慢速考卷")[-1]


def test_1913_home_css_reaches_indirect_browser_reader(repo: GitSandbox) -> None:
    css = p("src", "aosr", "gui", "static", "home.css")
    test = p("tests", "engine", "test_gui_construction_input_browser.py")
    base = commit(repo, {css: "body {}", test: "assert True", UNRELATED: "assert True"})
    commit(repo, {css: "body {width: 30em}"})
    result = invoke(repo, base, manual_map(css, test, "窄螢幕首頁樣式"))
    assert_picked(result, test, css, "窄螢幕首頁樣式")
    assert not listed(result, UNRELATED), output(result)


def test_1919_ui_copy_selects_its_manual_reader_and_drops_old_word_matching(repo: GitSandbox) -> None:
    page = p("src", "aosr", "gui", "static", "zone_overview.js")
    test = p("tests", "engine", "test_gui_material_picker_preview_browser.py")
    base = commit(repo, {page: "label = 'Old label'", test: "assert True", UNRELATED: "assert 'Old label'"})
    commit(repo, {page: "label = 'New label'"})
    result = invoke(repo, base, manual_map(page, test, "分區挑料刻度文字"))
    assert_picked(result, test, page, "分區挑料刻度文字")
    assert not listed(result, UNRELATED), output(result)


def test_1766_manual_rule_connects_changed_decision_to_catalogue(repo: GitSandbox) -> None:
    paper = p("docs", "decisions", "model.md")
    test = p("tests", "engine", "test_model_catalogue.py")
    base = commit(repo, {paper: "source", test: "assert True"})
    commit(repo, {paper: "new line\nsource"})
    result = invoke(repo, base, manual_map("docs/decisions/*.md", test, "目錄釘住決策紙行號"))
    assert_picked(result, test, paper, "目錄釘住決策紙行號")


def test_manual_scan_rule_connects_new_test_to_tree_scan(repo: GitSandbox) -> None:
    scan = p("tests", "test_browser_scan.py")
    added = p("tests", "engine", "test_new_browser.py")
    base = commit(repo, {scan: "assert True"})
    commit(repo, {added: "assert True"})
    result = invoke(repo, base, manual_map("tests/*.py", scan, "掃描整棵考卷樹", scan=True))
    assert_picked(result, scan, added, "掃描整棵考卷樹")

# ── 雲端三檔位（#269）：只看真實差異，講不出來一律全套 ──

GUI_FILE = p("src", "aosr", "gui", "knob.py")
GUI_USER = p("src", "aosr", "gui", "panel.py")
SCRIPT = p("src", "aosr", "gui", "static", "knob.js")
PAPER = p("docs", "decisions", "paper.md")
GOVERNANCE = [p("tests", f"test_rule_{index:02}.py") for index in range(12)]


def engine_test(name: str) -> str:
    return p("tests", "engine", f"test_{name}.py")


def cloud_registry() -> Registry:
    return load_registry(ROOT / "governance" / "verify-shards.toml")


def rules() -> Tiers:
    found = cloud_registry().tiers
    assert found is not None
    return found


def entry(path: str, status: str = "M", old: str | None = None) -> DiffEntry:
    return DiffEntry(status, path if old is None else old, path)


@pytest.mark.parametrize(("entries", "tier"), [
    ([entry("AGENTS.md"), entry(PAPER, "A", "")], "docs"),
    ([entry(p("docs", "archive", "new.md"), "R", PAPER)], "docs"),
    ([DiffEntry("D", PAPER, "")], "docs"),
    ([entry(p("docs", "decisions", "index.markdown"))], "docs"),
    ([entry(SCRIPT), entry(PAPER), entry(READER)], "gui"),
])
def test_tier_follows_the_changed_paths(entries: list[DiffEntry], tier: str) -> None:
    assert tiers.classify(entries, rules()) == tier


@pytest.mark.parametrize("entries", [
    [],
    [entry(PAPER), entry(SOURCE)],
    [entry(p("src", "aosr", "gui_extra", "knob.py"))],
    [entry(p("docs", "design", "plan.c4"))],
    [entry("README.md")],
    [entry(PAPER), entry("CLAUDE.md")],
    [entry("pyproject.toml")],
    [entry(p(".github", "workflows", "other.yml"))],
    [entry(p("governance", "test_picker", "other.toml")), entry(SCRIPT)],
    [entry(p("tests", "conftest.py"))],
    [entry(p("tests", "engine", "conftest.py"))],
    [entry(p("tests", "engine", "__init__.py"))],
    [entry("tests/test_related_tests.py")],
    [DiffEntry("D", READER, "")],
    [DiffEntry("D", SCRIPT, "")],
    [entry(PAPER, "T")],
    [entry(READER, "R", engine_test("old"))],
    [entry(PAPER, "R", SOURCE)],
], ids=lambda entries: "+".join(f"{item.status}:{item.old or item.new}" for item in entries) or "empty")
def test_anything_outside_the_lists_runs_everything(entries: list[DiffEntry]) -> None:
    with pytest.raises(tiers.Escalate):
        tiers.classify(entries, rules())


def base_tree(repo: GitSandbox, extra: dict[str, str]) -> None:
    files: dict[str, str | None] = dict.fromkeys(GOVERNANCE, "def test_one():\n    pass\n")
    commit(repo, {**files, UNRELATED: "assert True", PAPER: "舊字", **extra})


def merged(repo: GitSandbox, changes: dict[str, str | None], *, main: dict[str, str | None] | None = None) -> dict[str, str]:
    """造出跟雲端一樣的合併提交：第一父是主線、第二父是合併請求那顆。回環境的兩格。"""
    base = repo.git("rev-parse", "HEAD").stdout.strip()
    repo.git("switch", "-qc", "topic")
    tip = commit(repo, changes)
    repo.git("switch", "-q", "main")
    if main is not None:
        commit(repo, main)
    repo.git("merge", "-q", "--no-ff", "-m", "merge", "topic")
    return {"AOSR_RANGE_BASE": base, "AOSR_RANGE_HEAD": tip}


def decided(repo: GitSandbox, env: dict[str, str], event: str = "pull_request",
            registry: Registry | None = None) -> dict[str, object]:
    with GitTree(repo.root) as git:
        return tiers.decide(git, registry or cloud_registry(), event, env)


def test_docs_change_runs_governance_tests_and_the_reader_of_that_paper(repo: GitSandbox) -> None:
    folder, prose = engine_test("folder"), engine_test("prose")
    base_tree(repo, {READER: f"PAPER = {PAPER!r}", folder: "HOME = ROOT / 'docs' / 'decisions'",
                     prose: f'"""出處 {PAPER}。"""'})
    plan = decided(repo, merged(repo, {PAPER: "新字"}))
    assert plan["tier"] == "docs", plan
    assert plan["tests"] == sorted([*GOVERNANCE, READER, folder, prose])


def test_gui_change_runs_direct_readers_changed_tests_and_tree_scanners(repo: GitSandbox) -> None:
    scanner, through, chained, added = (engine_test(name) for name in ("scanner", "through", "chained", "added"))
    helper = p("tests", "engine", "_knob_steps.py")
    base_tree(repo, {
        GUI_FILE: "X = 1", READER: "from aosr.gui import knob", helper: "import aosr.gui.knob",
        through: "from tests.engine._knob_steps import X", chained: "from tests.engine.test_through import X",
        scanner: "FILES = list(SRC.rglob('*.py'))",
    })
    plan = decided(repo, merged(repo, {GUI_FILE: "X = 2", added: "def test_new():\n    pass\n"}))
    assert plan["tier"] == "gui", plan
    assert plan["tests"] == sorted([*GOVERNANCE, READER, through, scanner, added])


def test_gui_file_without_direct_reader_climbs_to_its_user(repo: GitSandbox) -> None:
    base_tree(repo, {GUI_FILE: "X = 1", GUI_USER: "from aosr.gui.knob import X", READER: "from aosr.gui import panel"})
    plan = decided(repo, merged(repo, {GUI_FILE: "X = 2"}))
    assert plan["tier"] == "gui" and READER in str(plan["tests"]), plan


@pytest.mark.parametrize(("before", "change", "why"), [
    ({SCRIPT: "1"}, {SCRIPT: "2"}, "找不到直接相關的考卷"),
    ({PROBE: "X = 1"}, {PROBE: "X = 2"}, "找不到用到它的考卷"),
    ({PROBE: "X = 1", p("tests", "engine", "conftest.py"): "from tests.engine._speed_probe import X"},
     {PROBE: "X = 2"}, "共用底座"),
    ({PROBE: "X = 1", p("tests", "conftest.py"): "pytest_plugins = ['tests.engine._speed_probe']"},
     {PROBE: "X = 2"}, "共用底座"),
    ({PROBE: "X = 1", **{engine_test(f"user_{index}"): "from tests.engine._speed_probe import X" for index in range(21)}},
     {PROBE: "X = 2"}, "是共用底座（21 支"),
    ({p("tests", "engine", "data", "speed.json"): "1"}, {p("tests", "engine", "data", "speed.json"): "2"}, "找不到讀它的考卷"),
    ({READER: "assert True"}, {READER: "def broken(:"}, "剖不開"),
], ids=["static-without-reader", "helper-without-user", "helper-of-conftest", "plugin-of-conftest", "wide-helper",
        "data-without-reader", "unparsable-test"])
def test_gui_change_nobody_can_place_runs_everything(
    repo: GitSandbox, before: dict[str, str], change: dict[str, str | None], why: str,
) -> None:
    base_tree(repo, before)
    plan = decided(repo, merged(repo, change))
    assert plan["tier"] == "full" and plan["tests"] == [] and why in str(plan["reason"]), plan


@pytest.mark.parametrize(("users", "tier"), [(20, "gui"), (21, "full")])
def test_a_test_file_others_import_is_shared_past_the_same_threshold(repo: GitSandbox, users: int, tier: str) -> None:
    """共用底座自己也是考卷時照樣數使用者：20 支照挑，21 支升全套。"""
    base_tree(repo, {SHARED: "def write():\n    pass\n", **{
        engine_test(f"user_{index}"): "from tests.engine.test_shared import write" for index in range(users)}})
    plan = decided(repo, merged(repo, {SHARED: "def write():\n    return 1\n"}))
    assert plan["tier"] == tier, plan
    assert ("是共用底座（21 支" in str(plan["reason"])) == (tier == "full")
    assert (SHARED in str(plan["tests"])) == (tier == "gui")


def test_change_passed_on_by_a_middle_test_reaches_the_last_caller(repo: GitSandbox) -> None:
    """中間考卷的函式用到改過的那一個，再被別支匯入：最後那一支也要跑；只匯入中間考卷別的函式的不跑。"""
    middle, last, other, renamed = (engine_test(name) for name in ("middle", "last", "other", "renamed"))
    base_tree(repo, {
        SHARED: "def write():\n    pass\n",
        middle: "from tests.engine.test_shared import write as put\ndef _prepare():\n    put()\n"
                "def _open():\n    _prepare()\ndef _label():\n    return 1\n",
        last: "from tests.engine.test_middle import _open",
        renamed: "from tests.engine import test_middle as steps",
        other: "from tests.engine.test_middle import _label",
    })
    plan = decided(repo, merged(repo, {SHARED: "def write():\n    return 1\n"}))
    assert plan["tests"] == sorted([*GOVERNANCE, SHARED, middle, last, renamed]), plan


@pytest.mark.parametrize("name", ["gui_zone_elevation_browser", "scheme_pipeline", "gui_gradient_jobs"])
def test_real_test_files_everyone_imports_run_everything(name: str) -> None:
    with GitTree(ROOT) as git, pytest.raises(tiers.Escalate, match="共用底座"):
        tiers.narrow(git, "HEAD", [entry(engine_test(name))], cloud_registry())


def test_conftest_naming_a_probe_only_for_ordering_does_not_make_it_shared(repo: GitSandbox) -> None:
    base_tree(repo, {PROBE: "X = 1", READER: "ARGV = ['-m', 'tests.engine._speed_probe']",
                     p("tests", "conftest.py"): "HEAVY = {'tests.engine._speed_probe': 60}"})
    plan = decided(repo, merged(repo, {PROBE: "X = 2"}))
    assert plan["tier"] == "gui" and READER in str(plan["tests"]), plan


@pytest.mark.parametrize("event", ["push", "workflow_dispatch", "merge_group", ""])
def test_only_pull_requests_may_run_less(repo: GitSandbox, event: str) -> None:
    base_tree(repo, {})
    plan = decided(repo, merged(repo, {PAPER: "新字"}), event)
    assert plan["tier"] == "full" and "一律全套" in str(plan["reason"])


def test_finalizer_recomputes_from_git_and_rejects_every_downgrade(repo: GitSandbox) -> None:
    """收尾對真的 git 重算：同一段差異才判得過；推送主線、換了檔位或少一支考卷都要紅。"""
    base_tree(repo, {})
    env = merged(repo, {PAPER: "新字"})
    sealed = decided(repo, env)
    assert sealed["tier"] == "docs"

    def judged(plan: dict[str, object], event: str) -> list[str]:
        run_env = {**env, "GITHUB_EVENT_NAME": event}
        return plan_problems(plan, Run(run_env, {}, git_replan(repo.root, run_env)), cloud_registry())

    assert judged(sealed, "pull_request") == []
    pushed = judged(sealed, "push")
    assert len(pushed) == 1 and "push 一律全套" in pushed[0] and "該考全套" in pushed[0], pushed
    assert "'gui'" in judged({**sealed, "tier": "gui"}, "pull_request")[0]
    assert GOVERNANCE[0] in judged({**sealed, "tests": sorted(GOVERNANCE)[1:]}, "pull_request")[0]


@pytest.mark.parametrize("ruler", [
    p("governance", "verify-shards.toml"), p("governance", "test_picker", "tiers.py"), p(".github", "workflows", "verify.yml"),
])
def test_change_cannot_widen_its_own_whitelist(repo: GitSandbox, ruler: str) -> None:
    """同一支改動把白名單加寬到收得下引擎檔與裁判自己：前置與收尾讀到同一份寬表，也一樣要跑全套。"""
    base_tree(repo, {SOURCE: "SPEED = 1", ruler: "1", READER: f"import aosr.velocity\nRULER = {ruler!r}"})
    wide = replace(cloud_registry(), tiers=replace(rules(), gui=("*",)))
    assert decided(repo, merged(repo, {SOURCE: "SPEED = 2", ruler: "2"}), registry=wide)["tier"] == "full"


def test_range_that_does_not_match_the_tested_merge_runs_everything(repo: GitSandbox) -> None:
    base_tree(repo, {})
    env = merged(repo, {PAPER: "新字"})
    base, tip = env["AOSR_RANGE_BASE"], env["AOSR_RANGE_HEAD"]
    assert decided(repo, env)["tier"] == "docs"
    broken: list[dict[str, str]] = [{}, {"AOSR_RANGE_HEAD": tip}, {"AOSR_RANGE_BASE": base},
                                    {**env, "AOSR_RANGE_HEAD": base}, {**env, "AOSR_RANGE_BASE": "f" * 40}]
    for wrong in broken:
        assert decided(repo, wrong)["tier"] == "full", wrong
    commit(repo, {PAPER: "合併提交之後又多一顆"})
    assert "合併提交" in str(decided(repo, env)["reason"])


def test_change_hidden_in_the_merge_commit_still_counts(repo: GitSandbox) -> None:
    """分支自己的差異只有文件，合併提交裡卻夾了引擎程式：被考的樹才算數。"""
    base_tree(repo, {SOURCE: "SPEED = 1"})
    env = merged(repo, {PAPER: "新字"})
    parents = repo.git("rev-list", "--parents", "-n", "1", "HEAD").stdout.split()[1:]
    (repo.root / SOURCE).write_text("SPEED = 2", encoding="utf-8")
    repo.git("add", "--", SOURCE)
    tree = repo.git("write-tree").stdout.strip()
    evil = repo.git("commit-tree", tree, "-p", parents[0], "-p", parents[1], "-m", "merge").stdout.strip()
    repo.git("reset", "-q", "--hard", evil)
    plan = decided(repo, env)
    assert plan["tier"] == "full" and SOURCE in str(plan["reason"]), plan


def test_files_merged_by_others_do_not_raise_the_tier(repo: GitSandbox) -> None:
    base_tree(repo, {SOURCE: "SPEED = 1"})
    assert decided(repo, merged(repo, {PAPER: "新字"}, main={SOURCE: "SPEED = 2"}))["tier"] == "docs"


def test_document_that_is_a_link_runs_everything(repo: GitSandbox) -> None:
    base_tree(repo, {SOURCE: "SPEED = 1"})
    link = p("docs", "decisions", "link.md")
    (repo.root / link).symlink_to(repo.root / SOURCE)
    repo.git("add", "--", link)
    with GitTree(repo.root) as git, pytest.raises(tiers.Escalate, match="不是一般檔案"):
        repo.git("commit", "-qm", "link")
        tiers.narrow(git, "HEAD", [entry(link, "A", "")], cloud_registry())


def test_too_few_tests_for_every_shard_runs_everything(repo: GitSandbox) -> None:
    commit(repo, {PAPER: "舊字", READER: "assert True"})
    assert "不夠 12 片" in str(decided(repo, merged(repo, {PAPER: "新字"}))["reason"])


def test_paper_named_in_a_docstring_or_comment_runs_that_test(repo: GitSandbox) -> None:
    """考卷用說明文字或註解寫出完整路徑，就是它守的契約；只寫檔名、別的文件、更長的路徑都不算。"""
    comment, bare, longer = (engine_test(name) for name in ("comment", "bare", "longer"))
    base_tree(repo, {READER: f'"""契約見{PAPER}第 3 節。"""', comment: f"# 出處 ./{PAPER}:12\nX = 1\n",
                     bare: f'"""{Path(PAPER).name}"""', longer: f'"""old/{PAPER}、{PAPER}x"""'})
    assert decided(repo, merged(repo, {PAPER: "新字"}))["tests"] == sorted([*GOVERNANCE, READER, comment])


def test_script_names_used_in_the_browser_pick_their_tests(repo: GitSandbox) -> None:
    """考卷沒寫腳本檔名、只在瀏覽器裡叫它的函式或改它的變數，也要挑到；改名時還在叫舊名的一樣。"""
    before = """let broken = false, seen = 0;
const {left, right: far} = sides();
async function sendNow() { const inner = 1; }
(() => {
function hidden() {}
window.shown = hidden;
})();
"""
    calls = {"called": "page.evaluate('sendNow()')", "written": "page.evaluate('() => { broken = true; }')",
             "listed": "NAMES = ['sendNow']", "window": "JS = '() => window.shown()'", "far": "page.evaluate(f'{x} + far')",
             "gone": "page.evaluate('oldName()')"}
    noise = {"property": "page.evaluate('() => row.seen')", "key": "page.evaluate('() => ({seen: 1})')",
             "own": "page.evaluate('seen => seen + 1')", "quoted": "page.evaluate('() => pick(\"seen\")')",
             "inside": "page.evaluate('inner + hidden()')", "prose": "TEXT = 'broken'"}
    named = engine_test("named")
    base_tree(repo, {SCRIPT: before + "function oldName() {}\n", named: f"FILE = {Path(SCRIPT).name!r}",
                     **{engine_test(name): text for name, text in {**calls, **noise}.items()}})
    plan = decided(repo, merged(repo, {SCRIPT: before + "function newName() {}\n"}))
    assert plan["tests"] == sorted([*GOVERNANCE, named, *map(engine_test, calls)]), plan


def _joined(script: str) -> str:
    """樣本裡正規式後面的 ``.test`` 隔一格寫，用的時候接回去：連著寫會被 refs-and-links-resolve 當成 repo 外的絕對路徑。"""
    return script.replace(" .test(", ".test(")


def test_name_shadowed_in_one_scope_still_counts_outside_it(repo: GitSandbox) -> None:
    """同一段裡，回呼參數或內層宣告只蓋住自己那一塊；外面直接叫全域的那一支照樣要挑到，只在裡面用的不算。"""
    calls = {"arrow": "() => { ['x'].map(sendNow => sendNow); return sendNow('floor'); }",
             "wrapped": "() => { ['x'].map((sendNow) => { sendNow(); }); sendNow('floor'); }",
             "function": "() => { ['x'].map(function (sendNow) { return sendNow; }); return sendNow('floor'); }",
             "named": "() => { ['x'].map(function sendNow() {}); return sendNow('floor'); }",
             "block": "() => { if (1) { const sendNow = 1; } return sendNow('floor'); }",
             "loop": "() => { for (const sendNow of [1]) { sendNow; } return sendNow('floor'); }",
             "pattern": "() => { ['x'].map(sendNow => { sendNow.split(/[{]/); }); return sendNow('floor'); }",
             "broken": "() => { ['x'].map(sendNow => { sendNow; ); sendNow('floor')",
             "other_branch": "() => (false ? sendNow => sendNow : sendNow('floor'))",
             "other_branch_wrapped": "() => (false ? (sendNow) => sendNow : sendNow('floor'))",
             "brace_in_regex": '() => (false ? sendNow => /{/ .test(sendNow) : sendNow("floor") + /}/ .test("}"))',
             "quote_in_regex": """() => (false ? sendNow => /'/ .test(sendNow) : sendNow("floor"))""",
             "slash_in_regex_set": """() => { ['x'].map(sendNow => /[/'"]/g .test(sendNow)); return sendNow('floor'); }""",
             "regex_after_condition": """x => { if (x) /'/ .test(x); return sendNow('floor'); }""",
             "regex_after_block": """x => { if (x) { x(); } /'/ .test(x); return sendNow('floor'); }""",
             "division": """x => { const half = (x + 1) / 2, quote = "'"; return half / sendNow('floor') / x[0] / 2; }""",
             "division_after_template": "x => `${x}` / sendNow('floor') / 2"}
    noise = {"parameter": "sendNow => { sendNow(); return () => sendNow; }", "pair": "([sendNow, b]) => sendNow + b",
             "top": "() => { const sendNow = () => 1; ['x'].map(() => sendNow()); return sendNow(); }",
             "declared": "() => { sendNow(); function sendNow() {} }", "each": "() => { for (const sendNow of [1]) { sendNow(); } }",
             "escaped": r"() => { ['x'].map(sendNow => { sendNow.split(/\{/); }); }",
             "own_branch": "() => (false ? sendNow => sendNow + 1 : null)", "last_branch": "() => (true ? null : sendNow => sendNow + 1)",
             "own_regex": """() => ['x'].map(sendNow => /[/'{]/ .test(sendNow))""", "word_in_regex": "x => /sendNow()/ .test(x)",
             "own_division": "sendNow => sendNow / 2 + sendNow / 3"}
    base_tree(repo, {SCRIPT: "function sendNow() {}\n", engine_test("named_file"): f"FILE = {Path(SCRIPT).name!r}",
                     **{engine_test(name): f"def test_it(page): page.evaluate({_joined(text)!r})" for name, text in {**calls, **noise}.items()}})
    plan = decided(repo, merged(repo, {SCRIPT: "function sendNow() { return 1; }\n"}))
    assert plan["tests"] == sorted([*GOVERNANCE, engine_test("named_file"), *map(engine_test, calls)]), plan


@pytest.mark.parametrize("line", ["const clean = text => text.replace(/`/g, '');", "if (window.old) { tidy(); } /`/ .test(location.hash);"])
def test_regex_in_the_script_does_not_hide_names_after_it(repo: GitSandbox, line: str) -> None:
    """腳本自己的正規式裡有反引號，後面宣告的名字照樣算這支腳本的；大括號後面分不清是不是正規式的也一樣。"""
    line = _joined(line)
    base_tree(repo, {SCRIPT: f"{line}\nfunction sendNow() {{}}\n", engine_test("named"): f"FILE = {Path(SCRIPT).name!r}",
                     engine_test("called"): "page.evaluate('sendNow()')"})
    plan = decided(repo, merged(repo, {SCRIPT: f"{line}\nfunction sendNow() {{ return 1; }}\n"}))
    assert plan["tests"] == sorted([*GOVERNANCE, engine_test("named"), engine_test("called")]), plan


@pytest.mark.parametrize(("script", "snippet"), [
    ("if (true) {} /`/ .test('x');\nconst n = {valueOf:()=>8} / 2; window.sendNow = x => x / 2;\n", "sendNow(8)"),
    ("function sendNow(){return 2}\n", "() => { const e\u0301 = 8; return e\u0301 / sendNow() / 2 }"),
    ("function sendNow(){return 2}\n", "() => { const \u2118 = 8; return \u2118 / sendNow() / 2 }"),
    ("function sendNow(){return 2}\n", "() => new (class { #return = 8; go() { return this.#return / sendNow() / 2 } })().go()"),
    ("function sendNow(){return 2}\n", "async xs => { for await (const x of xs) /'/ .test(x); return sendNow(); }"),
    ("if (true) {} /`/ .test('x');\nconst home = 'http://a/b';\nfunction sendNow(){return 2}\n", "sendNow()"),
], ids=["regex_then_division", "combining_accent", "letter_outside_word_class", "private_name", "for_await", "url_before_declaration"])
def test_slash_the_scanner_cannot_place_still_picks_the_caller(repo: GitSandbox, script: str, snippet: str) -> None:
    """同一支腳本兩種斜線都有、斜線前面是 Python 不當成字的識別字：窄檔位照樣要挑到真的呼叫它的考卷，只當參數名的不拉。"""
    script, called = _joined(script), f"def test_it(page): page.evaluate({_joined(snippet)!r})"
    base_tree(repo, {SCRIPT: script, engine_test("named"): f"FILE = {Path(SCRIPT).name!r}", engine_test("called"): called,
                     engine_test("own"): "def test_it(page): page.evaluate('sendNow => { const e\u0301 = 8; return e\u0301 / sendNow / 2 }')"})
    plan = decided(repo, merged(repo, {SCRIPT: script.replace("2", "3")}))
    assert plan["tier"] == "gui" and plan["tests"] == sorted([*GOVERNANCE, engine_test("named"), engine_test("called")]), plan


# 只讀檔、不定存檔格式的畫面檔，各一句為什麼。新的一支不在這裡也不在登記簿就紅；會寫檔的只能進登記簿，寫在這裡也紅。
SHOWS_ONLY = {
    "__main__": "開網頁時對程式碼資料夾上鎖，不碰資料檔",
    "advanced_params": "讀隨程式走的參數清單", "model_catalogue": "讀隨程式走的模型目錄", "input_setup": "讀隨程式走的模式範圍表",
    "home_view": "首頁把存好的方案排成一句話", "placement_history": "列出搜尋紀錄",
    "proc_locks": "讀系統的鎖清單", "result_choices": "列出可切換的方案",
    "result_views": "圖資料原樣交給網頁", "room_model_high": "結果原樣交給網頁",
    "search_job_routes": "網址分派；存交給 search_openings", "systemd_launcher": "只開鎖檔",
}
READS = {"read_text", "read_bytes", "open", "fdopen", "save_choices"}
WRITES = {"write", "writelines", "dump", "mkstemp", "mkdtemp", "NamedTemporaryFile", "unlink", "rename", "renames", "rmtree", "touch",
          "truncate", "copyfile", "copy2", "symlink_to", "hardlink_to", "save_diagnosis"}
# 名字太常見（字典也有 copy、字串也有 replace），要認出是這兩個模組的才算。
MODULE_WRITES = {"shutil.copy", "shutil.copyfileobj", "shutil.copytree", "shutil.move", "os.replace"}
# 免登記的檔裡唯一准開寫入模式的一行：整台同一個使用者搶的開跑鎖，裡面不寫東西。
LOCKS = {"systemd_launcher": {"(self.lock_dir / START_LOCK).open('a')"}}


def _opens_to_write(call: ast.Call, owner: str, word: str) -> bool:
    """開檔是不是寫入模式；模式不是寫死的就當會寫。叫的是 ``owner.word``（換過名字的已經還原）。"""
    if owner == "SearchStore":
        return False
    given = call.args[1 if owner in {"", "os", "io"} else 0:]
    if owner == "os" and word == "open":
        flags = set(re.findall(r"O_\w+", ast.unparse(given[0]))) if given else set()
        return not flags or not flags <= {"O_RDONLY", "O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC"}
    modes = [*given[:1], *(item.value for item in call.keywords if item.arg in {"mode", None})]
    return any(not (isinstance(mode, ast.Constant) and isinstance(mode.value, str)) or set(mode.value) & set("wax+") for mode in modes)


def _word(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else node.name if isinstance(node, ast.alias) else ""


Meanings = frozenset[str]
Known = dict[str, Meanings]
OTHER: Meanings = frozenset({"?"})  # 確定綁到別的東西


def _merged(*states: Known) -> Known:
    """幾條路匯合：每個名字各條路上的意思都算；沒綁過的名字就是它自己。"""
    return {name: frozenset().union(*(state.get(name, {name}) for state in states)) for name in set().union(*states)}


class _Writes:
    """照執行順序走一支檔，記下每個名字當下可能是什麼，找出換了名字再叫的寫檔。

    順著走重綁就蓋掉；分支匯合、迴圈、例外才把可能的意思合起來。函式裡讀到外層的名字，外層綁過的都算（不知道何時被叫）。
    屬性、下標、``global``／``nonlocal`` 的名字別處也能改，綁過的都算；別的函式自己的同名區域變數不受影響。
    不追：當參數傳、``getattr``、迴圈一個個拿出來的。"""

    def __init__(self, tree: ast.Module) -> None:
        self.found: set[str] = set()
        self.known: Known = {}
        self.alive = True  # 這條路還走得到（沒有 return、raise、break、continue）
        self.logs: list[Known] = []  # 還沒走完的每一塊各綁過什麼；最外面那一格是整個作用域
        self.later: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda] = []
        self.shared: Known = {}
        self.own: frozenset[str] = frozenset()  # 這個函式自己的名字，別處改不到
        self.trial = False
        self.anywhere = self.outside(tree)
        before = -1
        while before != (before := sum(map(len, self.shared.values()))):
            self.found = set()
            self.scope(tree, {})

    @staticmethod
    def outside(tree: ast.AST) -> frozenset[str]:
        """這一段裡宣告成 ``global``／``nonlocal`` 的名字。"""
        return frozenset(name for node in ast.walk(tree) if isinstance(node, ast.Global | ast.Nonlocal) for name in node.names)

    def scope(self, node: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, outer: Known) -> None:
        """走一個作用域，再走裡面的函式；函式先試走一次，才知道哪些名字是它自己的。"""
        mine: Known = {}
        for trial in [False] if isinstance(node, ast.Module) else [True, False]:
            found = set(self.found)
            self.trial, self.own = trial, frozenset() if isinstance(node, ast.Module) else frozenset(mine) - self.outside(node)
            self.known, self.alive, self.logs, self.later = outer | dict.fromkeys(mine, OTHER), True, [{}], []
            if not isinstance(node, ast.Module):
                given = node.args
                for arg in (*given.posonlyargs, *given.args, *given.kwonlyargs, given.vararg, given.kwarg):
                    self.name(arg.arg if arg else None, OTHER)
            self.run(*(node.body if isinstance(node.body, list) else [node.body]))
            mine, later = self.logs[0], self.later
            if trial:
                self.found = found
        for inner in later:
            self.scope(inner, outer | mine)

    def means(self, node: ast.expr) -> Meanings:
        """這個算式可能是什麼：``shutil.copy`` 這種寫法，看不出是誰的寫 ``?``。"""
        match node:
            case ast.Name():
                return self.known.get(node.id, frozenset({node.id})) | (frozenset() if node.id in self.own else self.share(node.id))
            case ast.NamedExpr():
                return self.means(node.target)
            case ast.IfExp():
                return self.means(node.body) | self.means(node.orelse)
            case ast.BoolOp():
                return frozenset().union(*map(self.means, node.values))
            case ast.Attribute():
                homes = {home if "." not in home else "?" for home in self.means(node.value)}
                return frozenset(f"{home}.{node.attr}" for home in homes) | self.share(ast.unparse(node))
        return OTHER | self.share(ast.unparse(node))

    def share(self, name: str, meaning: Meanings = frozenset()) -> Meanings:
        """別處也能改的那些名字，整支檔裡可能是什麼；給了 ``meaning`` 就加進去。"""
        if meaning and not self.trial:
            self.shared[name] = self.shared.get(name, frozenset()) | meaning
        return self.shared.get(name, frozenset())

    def name(self, name: str | None, meaning: Meanings) -> None:
        if name is None:
            return
        self.known[name] = meaning
        for log in self.logs:
            log[name] = log.get(name, frozenset()) | meaning
        if name in self.anywhere - self.own:
            self.share(name, meaning)

    def bind(self, value: ast.expr | None, *targets: ast.expr) -> None:
        """把 ``value`` 綁到每個目標；``a, b = x, y`` 逐個對，先看完右邊才綁。"""
        for part, meaning in [pair for target in targets for pair in self.pairs(target, value)]:
            if isinstance(part, ast.Name):
                self.name(part.id, meaning)
            else:
                self.share(ast.unparse(part), meaning)

    def pairs(self, target: ast.expr, value: ast.expr | None) -> Iterator[tuple[ast.expr, Meanings]]:
        if isinstance(target, ast.Tuple | ast.List):
            given = value.elts if isinstance(value, ast.Tuple | ast.List) else []
            even = len(given) == len(target.elts) and not any(isinstance(item, ast.Starred) for item in (*given, *target.elts))
            for index, part in enumerate(target.elts):
                yield from self.pairs(part, given[index] if even else None)
        elif isinstance(target, ast.Starred):
            yield from self.pairs(target.value, None)
        else:
            yield target, self.means(value) if value else OTHER

    def fork(self, *ways: Callable[[], None]) -> None:
        """幾條路各從現在走一次再匯合；中途離開的那條不算。"""
        start, alive, ends = self.known, self.alive, []
        for way in ways:
            self.known, self.alive = dict(start), alive
            way()
            if self.alive:
                ends.append(self.known)
        self.known, self.alive = _merged(*ends) if ends else self.known, bool(ends)

    def logged(self, way: Callable[[], None]) -> Known:
        """走一塊，回傳裡面綁過的每個名字、每個意思。"""
        self.logs.append({})
        way()
        return self.logs.pop()

    def after(self, start: Known, log: Known) -> Known:
        """從 ``start`` 走進一塊，在裡面任何一處離開時，每個名字可能是什麼。"""
        return start | {name: start.get(name, frozenset({name})) | meaning for name, meaning in log.items()}

    def loop(self, body: Callable[[], None]) -> None:
        """走零到很多圈：每圈開頭、跑完之後，裡面綁過的都可能。"""
        start, alive = dict(self.known), self.alive
        log: Known | None = None
        while log != (latest := self.logged(body)):
            log = latest
            self.known, self.alive = self.after(start, log), alive
        self.known, self.alive = self.after(start, latest), alive

    def run(self, *nodes: ast.AST | None) -> None:
        for node in nodes:
            if node is not None:
                self.step(node)

    def step(self, node: ast.AST) -> None:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda():
                if node not in self.later:
                    self.later.append(node)
                self.run(node.args)
                if not isinstance(node, ast.Lambda):
                    self.run(*node.decorator_list, node.returns)
                    self.name(node.name, OTHER)
            case ast.ClassDef():
                self.run(*node.decorator_list, *node.bases, *node.keywords)
                start, logs, self.logs = dict(self.known), self.logs, []
                self.run(*node.body)
                self.known, self.logs = start, logs
                self.name(node.name, OTHER)
            case ast.Import() | ast.ImportFrom():
                home = f"{node.module}." if isinstance(node, ast.ImportFrom) and node.module in {"os", "shutil"} else ""
                if any(home + item.name in MODULE_WRITES for item in node.names):
                    self.found.add(ast.unparse(node))
                for item in node.names:
                    whole = item.name if item.asname or home else item.name.split(".")[0]
                    self.name(item.asname or whole, frozenset({home + whole}))
            case ast.Assign():
                self.run(node.value, *node.targets)
                self.bind(node.value, *node.targets)
            case ast.AnnAssign() | ast.AugAssign() | ast.NamedExpr():
                self.run(node.value, node.target)
                if node.value:
                    self.bind(None if isinstance(node, ast.AugAssign) else node.value, node.target)
            case ast.Delete():
                self.run(*node.targets)
                self.bind(None, *node.targets)
            case ast.Return() | ast.Raise() | ast.Break() | ast.Continue():
                self.run(*ast.iter_child_nodes(node))
                self.alive = False
            case ast.Call():
                self.run(node.func)
                called = self.means(node.func)
                self.run(*node.args, *node.keywords)
                if any(self.writes(node, meaning) for meaning in called):
                    self.found.add(ast.unparse(node))
            case ast.Attribute() | ast.Name():
                self.run(*ast.iter_child_nodes(node))
                if isinstance(node, ast.Attribute) or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    if self.means(node) & MODULE_WRITES:
                        self.found.add(ast.unparse(node))
            case _:
                self.branching(node)

    def branching(self, node: ast.AST) -> None:
        """不一定從頭走到尾的語句與算式；其他的照順序看裡面每一塊。"""
        match node:
            case ast.If():
                self.run(node.test)
                self.fork(lambda: self.run(*node.body), lambda: self.run(*node.orelse))
            case ast.IfExp():
                self.run(node.test)
                self.fork(lambda: self.run(node.body), lambda: self.run(node.orelse))
            case ast.BoolOp():
                self.either(node.values)
            case ast.For() | ast.AsyncFor():
                self.run(node.iter)
                self.loop(lambda: self.turn(node))
                self.fork(lambda: self.run(*node.orelse), lambda: None)
            case ast.While():
                self.loop(lambda: self.run(node.test, *node.body))
                self.fork(lambda: self.run(*node.orelse), lambda: None)
            case ast.With() | ast.AsyncWith():
                self.block(node)
            case ast.Try() | ast.TryStar():
                self.attempt(node)
            case ast.Match():
                self.run(node.subject)
                self.cases(node.subject, node.cases)
            case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                self.comprehension(node)
            case _:
                self.run(*ast.iter_child_nodes(node))

    def turn(self, node: ast.For | ast.AsyncFor) -> None:
        self.bind(None, node.target)
        self.run(node.target, *node.body)

    def either(self, values: list[ast.expr]) -> None:
        """``a and b``：後面的不一定會算到。"""
        self.run(values[0])
        if values[1:]:
            self.fork(lambda: self.either(values[1:]), lambda: None)

    def writes(self, call: ast.Call, meaning: str) -> bool:
        """叫的是 ``meaning``（換過名字的已經還原）時，這一次會不會寫檔。"""
        owner, _, word = meaning.rpartition(".")
        return word in {"open", "fdopen"} and _opens_to_write(call, owner, word) or word == "replace" and bool(owner) and (
            len(call.args) == 1 and not call.keywords or any(item.arg == "target" for item in call.keywords))

    def block(self, node: ast.With | ast.AsyncWith) -> None:
        """``with``：一般照順序走；``suppress`` 會吞例外，裡面任何一處都可能直接跳到後面。"""
        for item in node.items:
            self.run(item.context_expr)
            if item.optional_vars:
                self.run(item.optional_vars)
                self.bind(None, item.optional_vars)
        start, alive = dict(self.known), self.alive
        log = self.logged(lambda: self.run(*node.body))
        if any(isinstance(item.context_expr, ast.Call) and _word(item.context_expr.func) == "suppress" for item in node.items):
            self.known, self.alive = self.after(start, log), alive

    def attempt(self, node: ast.Try | ast.TryStar) -> None:
        """``try``：接例外的那幾段從裡面任何一處開始；``finally`` 不管怎麼離開都會走。"""
        start, alive = dict(self.known), self.alive
        self.logs.append({})
        broken = self.after(start, self.logged(lambda: self.run(*node.body)))

        def handle(handler: ast.ExceptHandler) -> None:
            self.known, self.alive = dict(broken), alive
            self.run(handler.type)
            self.name(handler.name, OTHER)
            self.run(*handler.body)

        self.fork(lambda: self.run(*node.orelse), *(lambda handler=handler: handle(handler) for handler in node.handlers))
        log = self.logs.pop()
        end, ended = self.known, self.alive
        self.known, self.alive = self.after(start, log), alive
        self.run(*node.finalbody)
        self.known, self.alive = end, ended
        self.run(*node.finalbody)

    def cases(self, subject: ast.expr, cases: list[ast.match_case]) -> None:
        """``match``：一格一格試，中了走那一格，沒中試下一格；最後都沒中就直接往下。"""
        if not cases:
            return
        first, *rest = cases
        missed = dict(self.known)
        for part in ast.walk(first.pattern):
            if isinstance(part, ast.MatchAs | ast.MatchStar):
                self.name(part.name, OTHER | self.means(subject))
            elif isinstance(part, ast.MatchMapping):
                self.name(part.rest, OTHER)
        self.run(first.pattern, first.guard)
        always = first.guard is None and isinstance(first.pattern, ast.MatchAs) and first.pattern.pattern is None

        def onward() -> None:
            self.known = _merged(missed, self.known)
            self.cases(subject, rest)

        self.fork(lambda: self.run(*first.body), *([] if always else [onward]))

    def comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        """推導式的變數只在裡面有效，走完還原；裡面的海象賦值會留到外面。"""
        hidden = {part.id for each in node.generators for part in ast.walk(each.target) if isinstance(part, ast.Name)}
        before, logs = dict(self.known), self.logs
        self.logs = [{}]

        def once() -> None:
            for each in node.generators:
                self.run(each.iter)
                self.bind(None, each.target)
                self.run(*each.ifs)
            self.run(*([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]))

        self.loop(once)
        inner, self.logs, self.known = self.logs[0], logs, before
        for name in inner.keys() - hidden:
            self.name(name, before.get(name, frozenset({name})) | inner[name])


@cache
def _writes(source: str) -> frozenset[str]:
    """會寫、換、刪檔的地方，各印出那一段程式；沒有直接呼叫、只把寫檔函式拿來用也算，換了名字再叫也算。"""
    tree = ast.parse(source)
    return frozenset(_Writes(tree).found) | {ast.unparse(node) for node in ast.walk(tree) if (_word(node) in WRITES or _word(node).startswith("write_"))
                                  and not ast.unparse(node).startswith("sys.std")}


def _reads(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.Call) and _word(node.func) in READS
               and not ast.unparse(node.func).startswith("SearchStore.") for node in ast.walk(tree))


def _stored_models(trees: dict[str, ast.Module]) -> set[str]:
    """會從檔案讀回來的模型，與它一層層裝著的模型，各定義在哪支檔。"""
    home = {node.name: (name, node) for name, tree in trees.items() for node in tree.body if isinstance(node, ast.ClassDef)}
    pending = {node.value.id for tree in trees.values() for node in ast.walk(tree)
               if isinstance(node, ast.Attribute) and node.attr == "model_validate_json" and isinstance(node.value, ast.Name)}
    seen: set[str] = set()
    while pending := (pending & home.keys()) - seen:
        seen |= pending
        pending = {word for name in pending for part in home[name][1].body if isinstance(part, ast.AnnAssign)
                   for word in re.findall(r"\w+", ast.unparse(part.annotation))}
    return {home[name][0] for name in seen}


def test_every_gui_file_that_owns_a_saved_format_runs_everything() -> None:
    """畫面資料夾裡寫檔、定義存檔欄位的每一支都要登記成存讀格式；只讀檔的可以改寫明它只排畫面。"""
    folder = ROOT / "src" / "aosr" / "gui"
    texts = {path.stem: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.py"))}
    trees = {name: ast.parse(text) for name, text in texts.items()}
    found = {pattern: list(ROOT.glob(pattern)) for pattern in rules().formats}
    assert all(found.values()), "登記簿寫了不在的檔"
    listed = {path.stem for paths in found.values() for path in paths if path.suffix == ".py"}
    writes = {name: _writes(text) - LOCKS.get(name, set()) for name, text in texts.items()}
    touching = {name for name, tree in trees.items() if writes[name] or _reads(tree)}
    assert not listed & SHOWS_ONLY.keys()
    writers = {name: sorted(found) for name, found in writes.items() if found and name not in listed}
    assert not writers, f"會寫檔就要登記，不能只寫理由：{writers}"
    assert touching - listed == SHOWS_ONLY.keys() & touching, sorted(touching - listed - SHOWS_ONLY.keys())
    assert not SHOWS_ONLY.keys() - touching, "這幾支已經不碰檔案，拿掉"
    assert _stored_models(trees) <= listed, sorted(_stored_models(trees) - listed)


def _plant(monkeypatch: pytest.MonkeyPatch, name: str, line: str) -> None:
    """讀到 ``name`` 那支畫面檔時，尾巴多一個帶著 ``line`` 的函式；真檔不動。"""
    read = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, encoding: read(self, encoding=encoding) + (
        f"\ndef added(path, text, mode, handle, temporary):\n    {line}\n" if self.stem == name else ""))


@pytest.mark.parametrize(("name", "line"), [
    ("home_view", 'path.write_text("{}", encoding="utf-8")'), ("home_view", "json.dump({}, handle)"),
    ("home_view", "save = path.write_bytes"), ("result_choices", 'open(path, "w")'), ("result_choices", "path.open(mode=mode)"),
    ("result_choices", "temporary.replace(path)"), ("placement_history", "os.open(path, os.O_CREAT)"),
    ("room_model_high", "path.unlink()"), ("result_views", "write_text_atomic(path, text)"),
    ("systemd_launcher", 'path.write_text("{}")'), ("systemd_launcher", 'path.open("a")'), ("__main__", "path.unlink()"),
    ("result_choices", "temporary.replace(target=path)"), ("home_view", "shutil.copy(temporary, path)"),
    ("home_view", "shutil.copy2(temporary, path)"), ("home_view", "shutil.copyfile(temporary, path)"),
    ("home_view", "from shutil import copy as keep; keep(temporary, path)"), ("home_view", "import shutil as tools; tools.copy(temporary, path)"),
    ("home_view", "save = shutil.copy"), ("home_view", "shutil.move(temporary, path)"), ("home_view", "shutil.copytree(temporary, path)"),
    ("home_view", "import shutil; tools = shutil; tools.copy(temporary, path)"), ("home_view", "save = temporary.replace; save(target=path)"),
    ("home_view", "save = temporary.replace; save(path)"), ("home_view", "tools = shutil; again = tools; again.move(temporary, path)"),
    ("home_view", "save: object = temporary.replace; again = save; again(path)"), ("home_view", "import os as system; system.replace(temporary, path)"),
    ("home_view", "swap = os.replace; swap(temporary, path)"), ("home_view", "from os import replace as swap; swap(temporary, path)"),
    ("home_view", "opener = path.open; opener('w')"),
    ("home_view", "import shutil; (tools := shutil).copy(temporary, path)"), ("home_view", "(save := temporary.replace)(target=path)"),
    ("home_view", "tools = shutil\n    if mode: tools = {}\n    tools.copy(temporary, path)"),
    ("home_view", "tools = {}\n    for _ in text:\n        if mode:\n            tools = shutil\n            break\n        tools = {}\n"
                  "    tools.copy(temporary, path)"),
    ("home_view", "tools = {}\n    while mode:\n        tools.copy(temporary, path)\n        tools = shutil"),
    ("home_view", "tools = shutil\n    try:\n        handle()\n        tools = {}\n    except OSError:\n        tools.copy(temporary, path)"),
    ("home_view", "tools = {}\n    match mode:\n        case 1: tools = shutil\n    tools.copy(temporary, path)"),
    ("home_view", "tools = shutil\n    def inner(): tools.copy(temporary, path)\n    inner()\n    tools = {}"),
    ("home_view", "def pick():\n        global tools\n        tools = shutil\n    pick(); tools.copy(temporary, path)"),
    ("home_view", "def pick(self): self.tools = shutil\n    def use(self): self.tools.copy(temporary, path)"),
])
def test_display_file_that_starts_writing_fails_the_guard(monkeypatch: pytest.MonkeyPatch, name: str, line: str) -> None:
    """已經寫了免登記理由的檔，後來多了寫檔也要紅；開跑鎖的例外只到那一行。"""
    _plant(monkeypatch, name, line)
    with pytest.raises(AssertionError, match=name):
        test_every_gui_file_that_owns_a_saved_format_runs_everything()


@pytest.mark.parametrize("line", [
    "handle = {}; handle.copy()", "tools = handle; tools.copy()", "text.replace('a', 'b')", "swap = text.replace; swap('a', 'b')",
    "opener = path.open; opener('r')",
    "import shutil; tools = shutil; size = tools.disk_usage('.'); tools = {}; tools.copy()",
    "tools = shutil; del tools; tools = {}; tools.copy()", "tools = shutil; (tools := {}).copy()",
    "tools = shutil\n    def inner(tools): tools.copy()\n    inner({})", "tools = shutil\n    def inner():\n        tools = {}\n        tools.copy()",
    "tools = {}\n    if mode:\n        tools = shutil\n        return tools.disk_usage('.')\n    tools.copy()",
    "tools = shutil\n    if mode: tools = {}\n    else: tools = {1: 2}\n    tools.copy()",
    "def pick():\n        global tools\n        tools = shutil\n    def use():\n        tools = {}\n        tools.copy()",
    "tools = shutil; [tools.copy() for tools in ({}, {})]", "save = temporary.replace; save = text.replace; save('a', 'b')",
])
def test_lookalike_calls_that_write_nothing_pass_the_guard(monkeypatch: pytest.MonkeyPatch, line: str) -> None:
    """字典的 copy、換字的 replace 跟讀檔，換了名字再叫也不算寫檔。"""
    _plant(monkeypatch, "home_view", line)
    test_every_gui_file_that_owns_a_saved_format_runs_everything()


@pytest.mark.parametrize("name", [
    "zone_design", "material_preferences", "scheme_store", "scheme_archive", "archive_delete", "scheme_view", "material_editor",
    "gradient_records", "gradient_plan", "opening_contract", "search_openings", "stage_one_handoff", "surrogate_builds", "jobs",
    "result_list", "search_view", "app", "room_search", "placement_rows",
])
def test_real_saved_format_files_run_everything(name: str) -> None:
    with GitTree(ROOT) as git, pytest.raises(tiers.Escalate, match="存檔或讀回格式"):
        tiers.narrow(git, "HEAD", [entry(p("src", "aosr", "gui", f"{name}.py"))], cloud_registry())


def test_gui_settings_files_run_everything() -> None:
    """畫面資料夾裡的設定檔（含計算裝置預設）改到就是全套。"""
    with GitTree(ROOT) as git, pytest.raises(tiers.Escalate, match="存檔或讀回格式"):
        tiers.narrow(git, "HEAD", [entry("src/aosr/gui/advanced_params.toml")], cloud_registry())


@pytest.mark.parametrize("path", [
    "src/aosr/gui/result_view.py", "src/aosr/gui/home_view.py", "src/aosr/gui/zone_limits.py", "src/aosr/gui/problem_text.py",
    "src/aosr/gui/static/zone_modes.js",
])
def test_real_display_files_stay_narrow(path: str) -> None:
    with GitTree(ROOT) as git:
        assert tiers.narrow(git, "HEAD", [entry(path)], cloud_registry())["tier"] == "gui"


def test_real_tree_picks_known_readers_without_dragging_everything_in() -> None:
    """真的考卷樹：歷史紅燈與派工單點名的配對都要挑到；一個畫面檔不准拉進半套以上。"""
    pairs = {
        "docs/decisions/five-seats.md": "model_catalogue",
        "docs/decisions/gui-first-local-2d.md": "gui_repairs",
        "src/aosr/gui/static/zone_frame.js": "gui_zone_page_entry_browser",
        "src/aosr/gui/static/app.js": "gui_input_setup_browser",
        "src/aosr/gui/static/home.css": "gui_measured_input_browser",
        "src/aosr/gui/zone_limits.py": "gui_zone_limits_browser",
        "src/aosr/gui/static/search_openings.js": "gui_search_openings",
    }
    with GitTree(ROOT) as git:
        picker = tiers.Picker(git, "HEAD", rules())
        for path, name in pairs.items():
            found = picker.for_paper(path) if path.startswith("docs/") else picker.for_gui_file(path)
            assert engine_test(name) in found, f"{path} 沒挑到 {name}：{sorted(found)}"
            assert len(found) < len(picker.tests) / 2, f"{path} 拉進 {len(found)} 支"
        script = picker.for_gui_file("src/aosr/gui/static/zone_modes.js")
        callers = ("gui_zone_search_switch_browser", "gui_zone_limits_browser", "gui_zone_choices_browser",
                   "gui_vpr_reference_browser", "gui_input_copy_browser")
        assert {engine_test(name) for name in callers} <= script, "直接呼叫 zone_modes.js 裡函式的考卷沒挑到"
        assert engine_test("config_frequency_axis") in picker.paper_scanners()
        scanners = picker.code_scanners()
    assert {"tests/test_browser_release_before_unroute.py", engine_test("gui_room_facts"),
            engine_test("heavy_probes_take_turns")} <= scanners


def test_real_papers_pick_the_tests_that_cite_them() -> None:
    """只在考卷說明文字裡寫出完整路徑的三份契約（R1 審查點名），改到要挑到那支考卷。"""
    with GitTree(ROOT) as git:
        picker = tiers.Picker(git, "HEAD", rules())
        contracts = {"precision-contracts-geometry-energy-amplitude-fem": "amplitude",
                     "stage-nine-reflection-order-is-a-setting": "geometric_order_split",
                     "low-frequency-decay-reference-curve": "low_frequency_decay_reference"}
        for paper, name in contracts.items():
            assert engine_test(name) in picker.for_paper(f"docs/decisions/{paper}.md"), f"{paper} 沒挑到 {name}"
