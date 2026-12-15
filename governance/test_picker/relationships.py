"""每次從指定 Git 樹重建考卷與檔案的關係。"""

from __future__ import annotations

import ast
import re
import warnings
from collections import defaultdict, deque
from collections.abc import Collection
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

from governance.exit_codes import ToolBroken
from governance.pin_tests import imported
from governance.test_picker.git_tree import GitTree

GENERIC = {"app", "cli", "index", "init", "main", "paths", "runtime", "style", "types"}
ASSET_SUFFIXES = {".js", ".html", ".css", ".toml"}
WORD = re.compile(r"[\w./-]+")
PAPER_LINE = re.compile(r"(?<![\w./-])(?:\./)*(docs/decisions/[\w./-]+\.md):[0-9]+(?![\w.-])")

Links = dict[str, set[str]]
Relationships = dict[str, Links]


def is_test(path: str) -> bool:
    file = PurePosixPath(path)
    return (path.startswith("tests/") and file.suffix == ".py"
            and not any(part.startswith(".") for part in file.parts)
            and (file.name.startswith(("test_", "slow_")) or file.name.endswith("_test.py")))


def is_slow(path: str) -> bool:
    return PurePosixPath(path).name.startswith("slow_")


def test_module(path: str) -> bool:
    return (path.startswith("tests/") and path.endswith(".py")
            and PurePosixPath(path).name != "conftest.py")


def program_file(path: str) -> bool:
    return (path.startswith(("src/", "governance/", "blueprint/"))
            and not path.startswith(("governance/fixtures/", "governance/rules/"))
            and PurePosixPath(path).suffix in {".py", *ASSET_SUFFIXES})


def module_name(path: str) -> str:
    return path.removeprefix("src/").removesuffix(".py").replace("/", ".")


def family(path: str) -> str:
    stem = PurePosixPath(path).stem.replace("-", "_")
    stem = stem.removeprefix("test_").removeprefix("slow_").removeprefix("gui_").removesuffix("_test")
    return re.sub(r"_(?:browser|visual)$", "", stem).strip("_")


def matching_names(source: str, test: str) -> bool:
    if not source or source in GENERIC:
        return False
    return source == test or ("_" in source and (test.startswith(f"{source}_") or test.endswith(f"_{source}")))


def plain_path(word: str) -> str:
    """開頭帶 `./` 與不帶的完整路徑指同一個檔：比對前去掉開頭的 `./`。"""
    while word.startswith("./"):
        word = word[2:]
    return word


@dataclass(frozen=True)
class Facts:
    """words 是字串裡的原字，只拿來比模組名；paths 是去掉開頭 `./` 的同一批字，只拿來比檔案路徑。"""

    imports: set[str]
    words: set[str]
    paths: set[str]
    paper_lines: set[str]


def read_facts(git: GitTree, path: str, oid: str) -> Facts:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(git.blob(oid), filename=path)
    except (SyntaxError, ValueError) as exc:
        raise ToolBroken(f"讀不到 Python 關係 {path}（{oid}）：{exc}") from exc
    words: set[str] = set()
    papers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            words.update(WORD.findall(node.value))
            papers.update(PAPER_LINE.findall(node.value))
    return Facts(imported(tree, module_name(path)), words, {plain_path(word) for word in words}, papers)


class References:
    """用完整 Git 路徑和已知模組名解析字串，並保留同名資源的所有候選。"""

    def __init__(self, files: Collection[str], programs: Collection[str]) -> None:
        self.modules: dict[str, set[str]] = defaultdict(set)
        self.probe_modules: dict[str, str] = {}
        self.probe_paths: set[str] = set()
        self.assets: dict[str, set[str]] = defaultdict(set)
        self.data = {path for path in files if path.startswith(("tests/engine/data/", "blueprint/"))}
        self.papers = {path for path in files if path.startswith("docs/decisions/")}
        for path in files:
            if test_module(path) or (path in programs and path.endswith(".py")):
                module = module_name(path)
                self.modules[module.removesuffix(".__init__")].add(path)
                if test_module(path) and PurePosixPath(path).match("_*_probe.py"):
                    self.probe_modules[module] = path
                    self.probe_paths.add(path)
            if path in programs and path.startswith("src/") and PurePosixPath(path).suffix in ASSET_SUFFIXES:
                self.assets[PurePosixPath(path).name].add(path)

    def asset_paths(self, word: str) -> set[str]:
        matches = self.assets.get(word.rsplit("/", 1)[-1], set())
        qualified = {path for path in matches if path == word or path.endswith(f"/{word}")}
        if qualified or word.startswith("src/"):
            return qualified
        return matches

    def resolve(self, facts: Facts) -> Links:
        links: Links = defaultdict(set)
        for name in facts.imports & self.modules.keys():
            for path in self.modules[name]:
                links[path].add("Python 匯入")
        for word in facts.words & self.probe_modules.keys():
            links[self.probe_modules[word]].add("探針模組名或路徑")
        for path in facts.paths & self.probe_paths:
            links[path].add("探針模組名或路徑")
        for path in facts.paths & self.data:
            links[path].add("資料路徑")
        for path in facts.paper_lines & self.papers:
            links[path].add("決策紙行號")
        for word in facts.paths:
            for path in self.asset_paths(word):
                links[path].add("資源檔名")
        return links


def follow_test(test: str, graph: Relationships) -> Links:
    """沿考卷與輔助檔往下追，每種關係只留一條最短、排序最前的經由路徑。

    底線開頭的輔助檔與被別支考卷匯入的 `test_*.py` 同一套追法：外層考卷從共用考卷拿到的
    產品程式、資源與資料，一樣算外層的關係。
    """
    reached: dict[str, dict[str, str]] = defaultdict(dict)
    seen = {test}
    pending = deque([(test, "")])
    while pending:
        current, via = pending.popleft()
        for target, rules in sorted(graph[current].items()):
            if target != test:
                for rule in sorted(rules):
                    reached[target].setdefault(rule, f"{via}{rule}")
            if target in graph and target not in seen:
                seen.add(target)
                link = "、".join(sorted(rules))
                pending.append((target, f"{via}經輔助檔 {target}（{link}） → "))
    return {target: set(chains.values()) for target, chains in reached.items()}


class AssociationBuilder:
    def __init__(self, git: GitTree) -> None:
        # 兩端常有同一份 blob，只共用解析結果。關係仍依各端現有路徑解析。
        self.facts = lru_cache(maxsize=None)(lambda path, oid: read_facts(git, path, oid))

    def build(self, files: dict[str, str], changed: set[str], live_tests: set[str]) -> Relationships:
        programs = {path for path in files if program_file(path)}
        refs = References(files.keys(), programs)
        graph = {path: refs.resolve(self.facts(path, oid)) for path, oid in files.items() if test_module(path)}
        names = {path: family(path) for path in programs & changed}
        links: Relationships = defaultdict(dict)
        for test in sorted(live_tests & files.keys()):
            reached = follow_test(test, graph)
            test_name = family(test)
            for path, name in names.items():
                if matching_names(name, test_name):
                    reached.setdefault(path, set()).add("檔名相近")
            for path in changed & reached.keys():
                links[path][test] = reached[path]
        return links
