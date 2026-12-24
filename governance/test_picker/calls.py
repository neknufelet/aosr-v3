"""考卷匯入另一支考卷的函式時，改到的東西實際傳到哪幾支：看名字有沒有被用到，不是整支檔一起算。

``test_a`` 的 ``_write`` 被 ``test_b`` 的 ``_prepare`` 用到，``test_c`` 匯入 ``_prepare``：改 ``test_a`` 也要跑 ``test_c``；
只匯入 ``test_b`` 別的函式的考卷不算。
"""
from __future__ import annotations

import ast
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from governance.test_picker.relationships import WORD, plain_path

# 模組一載入就執行的程式：它用到改過的東西，整支檔的每個名字都算。
ON_LOAD = ''


@dataclass(frozen=True)
class Wiring:
    """一支檔頂層每個名字用到哪些字（字串裡的字前面加引號，跟名字分開），與每個匯入進來的名字來自哪裡。"""
    uses: Mapping[str, frozenset[str]]
    imported: tuple[tuple[str, str, str], ...]  # （這支檔裡的名字，模組，原名；整個模組匯入時原名是空的）


def quoted(word: str) -> str:
    return f'"{word}'


def _bound(node: ast.stmt) -> set[str]:
    """這一句頂層程式定義的名字。"""
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return {node.name}
    return {part.id for part in ast.walk(node) if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}


def _words(node: ast.stmt) -> set[str]:
    """用到的名字、參數（fixture 靠參數名取用）與字串（探針靠字串裡的模組名叫起）。"""
    words: set[str] = set()
    for part in ast.walk(node):
        if isinstance(part, ast.Name):
            words.add(part.id)
        elif isinstance(part, ast.arg):
            words.add(part.arg)
        elif isinstance(part, ast.Constant) and isinstance(part.value, str):
            words |= {quoted(plain_path(word)) for word in WORD.findall(part.value)}
    return words


def _absolute(node: ast.ImportFrom, module: str) -> str:
    if not node.level:
        return node.module or ''
    parent = module.split('.')[:-node.level]
    return '.'.join([*parent, *([node.module] if node.module else [])])


def wiring(tree: ast.Module, module: str) -> Wiring:
    uses: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            continue
        for name in _bound(node) or {ON_LOAD}:
            uses.setdefault(name, set()).update(_words(node))
    found: list[tuple[str, str, str]] = []
    for part in ast.walk(tree):
        if isinstance(part, ast.Import):
            found += [(alias.asname or alias.name.split('.')[0], alias.name, '') for alias in part.names]
        elif isinstance(part, ast.ImportFrom):
            source = _absolute(part, module)
            found += [(alias.asname or alias.name, source, alias.name) for alias in part.names]
    return Wiring({name: frozenset(words) for name, words in uses.items()}, tuple(found))


def touched(wires: Wiring, module: str, names: Collection[str] | None, spellings: Collection[str]) -> frozenset[str] | None:
    """上游 ``module`` 裡 ``names`` 變了（None 是整支），這支檔有哪些名字跟著變；None 是整支，空的是沒用到。

    ``spellings`` 是上游檔在字串裡的寫法（探針名）；只有上游整支變的時候才看。
    """
    imported: set[str] = set()
    for local, source, original in wires.imported:
        if source == module and (names is None or original in names or original in ('', '*')):
            if original == '*':
                return None
            imported.add(local)
        elif f'{source}.{original}' == module:
            imported.add(local)
    changed = imported | ({quoted(word) for word in spellings} if names is None else set())
    reached: set[str] = set()
    while grown := {name for name, words in wires.uses.items() if name not in reached and words & (changed | reached)}:
        reached |= grown
    return None if ON_LOAD in reached else frozenset(reached | imported)
