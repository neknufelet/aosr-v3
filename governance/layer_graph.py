"""``layers-import-downward-only`` 用的檔對檔圖：把一支 ``.py`` 讀成「它往外拿哪些檔」，再從某一支往下追。

只讀語法樹，不載入產品。判準（哪一條線算違規）全部住在 ``governance.checks.layers_import_downward_only``；
這裡只回答「誰拿誰、走不走得到」。
"""
from __future__ import annotations

import ast
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from governance.loader import setting_text

PYTHON_SUFFIX = ".py"
INIT_NAME = "__init__.py"
DOT = "."
ARROW = " -> "
# 整支模組被拿走（``import a.b``、``from a import b``）時記的符號：看不出它後來用了裡面哪一個名字。
WHOLE_MODULE = "<整支>"


def package_path(rel: str, settings: dict[str, object]) -> list[str]:
    """這支檔所在的那個套件，拆成一段一段（``config`` 目錄裡的檔是 ``["aosr", "config"]``）。"""
    package = setting_text(settings, "package_name")
    prefix = setting_text(settings, "package_root").strip("/") + "/"
    return [package, *rel[len(prefix):].split("/")[:-1]]


def absolute_module(node: ast.ImportFrom, rel: str, settings: dict[str, object]) -> str:
    """把 ``from . import x``／``from ..physics import y`` 的模組名解析成絕對名。

    相對層級從這支檔所在的套件往上數：``physics`` 那個目錄裡的一支檔，一個點是
    ``aosr.physics``，兩個點是 ``aosr``。往上數超過套件根就回空字串，那一種由
    :func:`escapes_root` 單獨判成違規——**不是「看不到」，是「不准」**（見那支函式）。
    """
    here = package_path(rel, settings)
    up = (node.level or 1) - 1
    base = here[: len(here) - up] if up <= len(here) else []
    if not base:
        return ""
    return DOT.join([*base, node.module]) if node.module else DOT.join(base)


def escapes_root(node: ast.stmt, rel: str, settings: dict[str, object]) -> bool:
    """這一行相對 import 的點數有沒有爬出套件根。

    套件根底下 ``config`` 那個目錄裡的一支檔寫 ``from ...physics import solver`` 就是這一種：
    兩個點已經是套件根，第三個點爬到套件外面去了。Python 會把它解析回這棵樹裡的
    ``aosr.physics``（套件根再上一層就是模組搜尋路徑），所以它跟寫
    ``from aosr.physics import solver`` 是同一件事——**一條靜態、AST 看得一清二楚的往上邊**。

    上一版把它跟「引到套件外面的第三方套件」混為一談、兩種都靜默丟掉，於是這一條路
    整條繞過分層（找碴席實測 B1：同一條往上邊寫成三個點就回 0）。這一版判紅：
    這種寫法沒有任何正當用途，而它算出來的目標取決於套件被裝在哪裡——
    那正是「同一份程式在兩台機器上行為不同」的來源。
    """
    if not isinstance(node, ast.ImportFrom) or not node.level:
        return False
    return node.level - 1 >= len(package_path(rel, settings))


@dataclass
class FileNode:
    """一支檔往外拿的每一條線。模組一律寫完整名字（``aosr.gui.app``）。"""

    name: str
    rel: str
    is_package: bool
    # 直接拿的模組 → (第一次出現的行號, 拿了哪些符號)。分類用：一條線算「來源檔、目的檔」一次。
    imports: dict[str, tuple[int, set[str]]] = field(default_factory=dict)
    # 字串裡寫著的模組名（子行程、``-m`` 啟動）→ 行號。
    launches: dict[str, int] = field(default_factory=dict)
    # 這支檔自己定義的名字，加上它拿進來的名字（改了別名也記原名）→ 行號。
    symbols: dict[str, int] = field(default_factory=dict)
    # 說明文字以外的字串字面值。
    strings: list[tuple[int, str]] = field(default_factory=list)

    def take(self, target: str, line: int, symbol: str) -> None:
        self.imports.setdefault(target, (line, set()))[1].add(symbol)


type Graph = dict[str, FileNode]


def module_name(rel: str, settings: dict[str, object]) -> tuple[str, bool]:
    """檔案路徑 → 完整模組名，以及它是不是套件的 ``__init__.py``。"""
    parts = [*package_path(rel, settings), rel.rsplit("/", 1)[-1].removesuffix(PYTHON_SUFFIX)]
    return (DOT.join(parts[:-1]), True) if rel.endswith("/" + INIT_NAME) else (DOT.join(parts), False)


def parents(module: str) -> list[str]:
    parts = module.split(DOT)
    return [DOT.join(parts[:end]) for end in range(1, len(parts))]


def docstrings(tree: ast.Module) -> set[int]:
    """說明文字那幾個字串節點：提到舊檔名不算在用它。"""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def record_import(out: FileNode, node: ast.stmt, settings: dict[str, object], known: set[str]) -> None:
    """一行 import 引到的每一支檔。``from 包 import 名字`` 的名字是模組時，記那支模組而不是包。"""
    package = setting_text(settings, "package_name")
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name.split(DOT)[0] == package:
                out.take(alias.name, node.lineno, WHOLE_MODULE)
        return
    if not isinstance(node, ast.ImportFrom) or escapes_root(node, out.rel, settings):
        return
    base = absolute_module(node, out.rel, settings) if node.level else (node.module or "")
    if base.split(DOT)[0] != package:
        return
    for alias in node.names:
        inner = f"{base}{DOT}{alias.name}"
        if inner in known:
            out.take(inner, node.lineno, WHOLE_MODULE)
        else:
            out.take(base, node.lineno, alias.name)
            out.symbols.setdefault(alias.name, node.lineno)


def file_node(tree: ast.Module, rel: str, settings: dict[str, object], known: set[str]) -> FileNode:
    """走一遍語法樹，收這支檔的線、符號與字串。只讀不載入。"""
    name, is_package = module_name(rel, settings)
    out = FileNode(name, rel, is_package)
    docs = docstrings(tree)
    dotted = re.compile(rf"\b{re.escape(setting_text(settings, 'package_name'))}(?:\.[A-Za-z_]\w*)+")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            record_import(out, node, settings, known)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            out.symbols.setdefault(node.name, node.lineno)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.symbols.setdefault(node.id, node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            out.strings.append((node.lineno, node.value))
            for found in dotted.findall(node.value):
                if found in known and found != name:
                    out.launches.setdefault(found, node.lineno)
    return out


def steps(node: FileNode, graph: Graph, launches: bool) -> set[str]:
    """這支檔一步走得到的模組，連同每一支的父套件。"""
    direct = {*node.imports, *(node.launches if launches else ())}
    return {step for target in (node.name, *direct) for step in (target, *parents(target))} - {node.name}


def reach(start: str, graph: Graph, launches: Callable[[str], bool] = lambda _name: False) -> dict[str, str]:
    """從 ``start`` 追到底：走得到的模組 → 上一站（``start`` 自己的上一站是空字串）。

    ``launches`` 決定哪些檔的啟動字串也當成一條線。樹上沒有的模組停在那裡，不往下走，但一樣算走到。
    """
    came: dict[str, str] = {start: ""}
    queue = [start]
    for name in queue:
        node = graph.get(name)
        if node is None:
            continue
        for other in sorted(steps(node, graph, launches(name)) - came.keys()):
            came[other] = name
            queue.append(other)
    return came


def route(came: Mapping[str, str], target: str) -> str:
    """走到 ``target`` 的那一條路，給人看。"""
    walked = [target]
    while came[walked[-1]]:
        walked.append(came[walked[-1]])
    return ARROW.join(reversed(walked))
