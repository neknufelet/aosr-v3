"""每條提交差異都交出判斷與依據。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from governance.test_picker.git_tree import GitTree
from governance.test_picker.manual import MAPPING, ManualMap, matches
from governance.test_picker.relationships import AssociationBuilder, Relationships, is_test

GLOBAL_FILES = {".python-version", "pyproject.toml", "uv.lock", "governance/verify-shards.toml"}
PROSE = ("README.md", "*/README.md", "docs/archive/*.md", "docs/cairn/*.md")

Evidence = dict[str, set[tuple[str, str]]]


@dataclass(frozen=True)
class Change:
    path: str
    category: str
    reason: str


@dataclass(frozen=True)
class Selection:
    base: str
    head: str
    changes: list[Change]
    dirty: list[str]
    tests: Evidence
    direct: set[str]

    @property
    def needs_cloud(self) -> bool:
        return bool(self.dirty) or any(item.category in {"全域", "不認得"} for item in self.changes)


def classify(path: str, tests: set[str], related: bool, scanned: bool) -> Change:
    if path in GLOBAL_FILES or path.startswith(".github/workflows/") or PurePosixPath(path).name == "conftest.py":
        return Change(path, "全域", "共用環境、考卷設定或驗證流程，交雲端全套")
    if path in tests:
        return Change(path, "考卷本身", "指定提交仍有這支考卷")
    if related:
        return Change(path, "有對應考卷", "逐支理由見上方清單")
    if matches(path, PROSE):
        return Change(path, "可忽略", "明列的說明文件，沒有對應考卷")
    if scanned:
        return Change(path, "不認得", "只有掃描整棵樹的考卷對得到，找不到真正使用它的考卷，交雲端全套")
    return Change(path, "不認得", "找不到仍存在的考卷，交雲端全套")


def evidence_for(path: str, before: Relationships, after: Relationships, manual: Relationships) -> Evidence:
    links: Evidence = defaultdict(set)
    current = after.get(path, {})
    for test, rules in current.items():
        links[test].update((path, rule) for rule in rules)
    for test, rules in before.get(path, {}).items():
        links[test].update((path, f"{rule}（差異起點）") for rule in rules - current.get(test, set()))
    for test, rules in manual.get(path, {}).items():
        links[test].update((path, rule) for rule in rules)
    return links


def select(git: GitTree, base_ref: str, head_ref: str, mapping: Path | None) -> Selection:
    head = git.commit(head_ref)
    base = git.merge_base(base_ref, head)
    changed = git.changed(base, head)
    before_files, after_files = git.files(base), git.files(head)
    manual = ManualMap(MAPPING if mapping is None else mapping)
    # 內建表隨目前工具維護。回看歷史提交時，該年代可能還沒有今天登記的檔案。
    inventory = git.checkout_files() if mapping is None else before_files.keys() | after_files.keys()
    manual.validate(inventory)
    dirty = git.dirty_paths() if head == git.commit("HEAD") else []
    tests = {path for path in after_files if is_test(path)}
    builder = AssociationBuilder(git)
    after = builder.build(after_files, changed, tests) if changed else {}
    before = builder.build(before_files, changed, tests) if changed and base != head else {}
    authored = manual.associations(changed, tests, scan=False)
    scans = manual.associations(changed, tests, scan=True)
    evidence: Evidence = defaultdict(set)
    changes = []
    for path in sorted(changed):
        per_test = evidence_for(path, before, after, authored)
        if path in tests:
            per_test[path].add((path, "考卷本身"))
        scanned = {test: {(path, rule) for rule in rules} for test, rules in scans.get(path, {}).items()}
        changes.append(classify(path, tests, bool(per_test), bool(scanned)))
        for test, reasons in (*per_test.items(), *scanned.items()):
            evidence[test].update(reasons)
    return Selection(base, head, changes, dirty, evidence, tests & changed)
