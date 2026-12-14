"""對照表、釘值清單與舊字樣三層清單。"""

from __future__ import annotations

import ast
import tomllib
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Self

from governance import pin_tests
from tools.test_picker.git_tree import GitTree
from tools.test_picker.words import word_matches

HERE = Path(__file__).resolve().parent
CODE_SUFFIXES = {".py", ".js", ".css", ".html", ".toml", ".json", ".yaml", ".yml"}
PROGRAM_INPUTS = {".python-version", "pyproject.toml", "uv.lock", "blueprint/cards-38.json"}


def test_file(path: str) -> bool:
    file = PurePosixPath(path)
    return (path.startswith("tests/") and not any(part.startswith(".") for part in file.parts)
            and file.suffix == ".py"
            and not file.name.startswith("slow_")
            and (file.name.startswith("test_") or file.name.endswith("_test.py")))


def slow_file(path: str) -> bool:
    return path.startswith("tests/") and PurePosixPath(path).match("slow_*.py")


def program_file(path: str) -> bool:
    if path in PROGRAM_INPUTS:
        return True
    return (PurePosixPath(path).suffix in CODE_SUFFIXES
            and path.startswith(("src/", "governance/", ".github/workflows/", "tools/test_picker/"))
            and not path.startswith(("governance/fixtures/", "governance/rules/")))


@dataclass(frozen=True)
class Rule:
    paths: tuple[str, ...]
    tests: tuple[str, ...]
    source: str
    reason: str


class Rules:
    def __init__(self, entries: Iterable[Rule]) -> None:
        self.exact: dict[str, set[str]] = {}
        self.patterns: dict[str, set[str]] = {}
        for entry in entries:
            for path in entry.paths:
                index = self.patterns if any(char in path for char in "*?[") else self.exact
                index.setdefault(path, set()).update(entry.tests)

    @classmethod
    def load(cls, path: Path, table: str) -> Self:
        with path.open("rb") as handle:
            values = tomllib.load(handle)[table]
        return cls(Rule(tuple(rule["paths"]), tuple(rule["tests"]), rule["source"], rule["reason"])
                   for rule in values)

    def targets(self, changed: Iterable[str]) -> set[str]:
        targets: set[str] = set()
        for path in changed:
            targets.update(self.exact.get(path, ()))
            for pattern, tests in self.patterns.items():
                if fnmatchcase(path, pattern):
                    targets.update(tests)
        return targets


def expand(patterns: Iterable[str], available: set[str]) -> set[str]:
    result: set[str] = set()
    for pattern in patterns:
        if any(char in pattern for char in "*?["):
            result.update(path for path in available if fnmatchcase(path, pattern))
        elif pattern in available:
            result.add(pattern)
    return result


def module_name(path: str) -> str:
    return path.removeprefix("src/").removesuffix(".py").replace("/", ".")


def parse_python(text: str, file: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(text, filename=file)


class PinIndex:
    """用 governance.pin_tests --list 的判準讀指定 Git 版本，匯入與字串判定共用原工具。"""

    def __init__(self, git: GitTree) -> None:
        self.git = git
        self.parsed: dict[tuple[str, str], tuple[bool, set[str]]] = {}

    def facts(self, path: str, oid: str) -> tuple[bool, set[str]]:
        key = path, oid
        if key not in self.parsed:
            tree = parse_python(self.git.blob(oid), path)
            self.parsed[key] = (pin_tests.has_pin(tree), pin_tests.imported(tree, module_name(path)))
        return self.parsed[key]

    def files(self, tree: dict[str, str]) -> set[str]:
        python = {path: oid for path, oid in tree.items() if path.startswith("tests/") and path.endswith(".py")}
        answers = {module_name(path) for path, oid in python.items()
                   if PurePosixPath(path).name.startswith("_") and self.facts(path, oid)[0]}
        tests = {path: oid for path, oid in python.items() if PurePosixPath(path).name.startswith("test_")
                 and not path.endswith(pin_tests.BROWSER_SUFFIX)}
        pinned = set()
        for path, oid in tests.items():
            has_pin, imports = self.facts(path, oid)
            if has_pin or imports & answers:
                pinned.add(path)
        return pinned


@dataclass(frozen=True)
class Coverage:
    programs: int
    uncovered_programs: list[str]
    tests: int
    unreferenced_tests: list[str]
    slow: list[str]


@dataclass(frozen=True)
class Selection:
    head: str
    merge_base: str
    changed: list[str]
    map_only: set[str]
    with_pins: set[str]
    with_words: set[str]
    words: dict[str, list[str]]
    uncovered: list[str]
    slow: list[str]
    available: set[str]


class Picker:
    def __init__(self, git: GitTree, mapping: Path = HERE / "mapping.toml") -> None:
        self.git = git
        self.rules = Rules.load(mapping, "map")
        self.pins = Rules.load(mapping, "pin_scope")
        self.pin_index = PinIndex(git)

    def coverage(self, head: str) -> Coverage:
        files = self.git.files(self.git.commit(head))
        tests = set(filter(test_file, files))
        program = sorted(filter(program_file, files))
        uncovered = [path for path in program if not expand(self.rules.targets([path]), tests)]
        # 測試工具、夾具也可以作為對照表左側的來源路徑。
        cited = expand(self.rules.targets(files), tests)
        return Coverage(len(program), uncovered, len(tests), sorted(tests - cited), sorted(filter(slow_file, files)))

    def select(self, base_ref: str, head_ref: str) -> Selection:
        head = self.git.commit(head_ref)
        base = self.git.merge_base(base_ref, head)
        changed = list(filter(None, self.git.run("diff", "--name-only", "--no-renames", "-z", base, head).split("\0")))
        files = self.git.files(head)
        tests = set(filter(test_file, files))
        mapped = expand(self.rules.targets(changed), tests)
        direct = tests.intersection(changed)
        mapped |= direct
        extra_pin_patterns = self.pins.targets(changed)
        pins = set()
        if extra_pin_patterns:
            pins = expand(extra_pin_patterns, self.pin_index.files(files) & tests)
        word_hits = word_matches(self.git, base, head, {path: files[path] for path in tests})
        slow = set(filter(slow_file, files))
        slow_hits = slow.intersection(changed) | expand(self.rules.targets(changed), slow)
        uncovered = [path for path in changed if program_file(path) and not expand(self.rules.targets([path]), tests)]
        return Selection(head, base, changed, mapped, mapped | pins, mapped | pins | word_hits.keys(),
                         word_hits, uncovered, sorted(slow_hits), tests)
