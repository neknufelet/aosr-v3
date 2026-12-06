"""靜態 import 閉包的程式摘要，同一支行程裡原文沒變的檔不重掃（#1672）。

**為什麼。** 第一階段每一片有限元素開算前後都要量物理身分兩次、有限元素身分一次（兩次掃閉包），每次都把一百多支
原始碼重新解析成語法樹（AST）、整棵走好幾遍；florian-coder 一片光這段就 10 s（一片 61 s）。

**怎麼做、為什麼數字一樣。** 走法、報錯與結果照 :func:`aosr.reporting.import_closure.scan_import_closure`
加上身分那兩支共用的「去掉說明字串再 ``ast.dump``」，只是每一支檔掃出來的東西（import 節點、``config_path`` 字面值
或該報的錯、去說明後的 AST 文字）按「路徑＋模組名」記在這支行程裡；每次都重讀原文，**逐字相同才沿用**，
改了就重掃。模組存不存在、import 指到哪裡每次照檔案系統重查。所以交出來的閉包與摘要跟每次重掃逐位相同（考卷逐位比）。

**為什麼另開一支、不改 import_closure。** import_closure 在模態身分的閉包裡，改一個字模態快取就全部作廢。
"""
from __future__ import annotations

import ast
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

from aosr.reporting.import_closure import (
    ImportReference, PhysicsImportClosure, _config_literals, _import_targets, _in_function, _source_path, feed_segment,
)


def without_docstrings(tree: ast.Module) -> ast.Module:
    """只移除每個模組、類別與函式本體第一句的字串常數（原地改）；其他字串保留。照身分那兩支的寫法。"""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.body and isinstance(node.body[0], ast.Expr):
            value = node.body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                node.body.pop(0)
    return tree


@dataclass(frozen=True)
class _FileFacts:
    """一份原文掃出來的東西：import 節點（連同是否在函式裡）、config_path 字面值或該報的錯、去說明後的 AST 文字。"""

    imports: tuple[tuple[ast.Import | ast.ImportFrom, bool], ...]
    data_files: frozenset[str]
    data_error: str | None
    normalized: str


_FACTS: dict[tuple[str, str], tuple[str, _FileFacts]] = {}


def _facts(path: Path, source: str, package: str) -> _FileFacts:
    """這支檔掃出來的東西；原文跟上次逐字相同才沿用。"""
    text = path.read_text(encoding="utf-8")
    key = (str(path), source)
    cached = _FACTS.get(key)
    if cached is not None and cached[0] == text:
        return cached[1]
    tree = ast.parse(text, filename=str(path))
    data_error: str | None = None
    try:
        data_files = frozenset(_config_literals(tree, source, package))
    except ValueError as exc:
        data_files, data_error = frozenset(), str(exc)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    imports = tuple((node, _in_function(node, parents)) for node in ast.walk(tree)
                    if isinstance(node, (ast.Import, ast.ImportFrom)))
    facts = _FileFacts(imports, data_files, data_error, ast.dump(without_docstrings(tree), include_attributes=False))
    _FACTS[key] = (text, facts)
    return facts


def scan_import_closure_code(root: Path, entry_module: str) -> tuple[PhysicsImportClosure, dict[str, str]]:
    """跟 :func:`~aosr.reporting.import_closure.scan_import_closure` 同一個閉包、同樣的走法與報錯；
    不交語法樹，交每支模組去說明後的 ``ast.dump`` 文字。"""
    pending = {entry_module}
    dumps: dict[str, str] = {}
    references: set[ImportReference] = set()
    third_party: set[str] = set()
    data_files: set[str] = set()
    while pending:
        source = pending.pop()
        if source in dumps:
            continue
        path = _source_path(root, source)
        package = source if path.stem == "__init__" else source.rpartition(".")[0]
        facts = _facts(path, source, package)
        dumps[source] = facts.normalized
        if facts.data_error is not None:
            raise ValueError(facts.data_error)
        data_files.update(facts.data_files)
        targets: list[tuple[str, bool]] = [(source, False)]
        for node, in_function in facts.imports:
            targets.extend((name, in_function) for name in _import_targets(root, source, node))
        for target, in_function in targets:
            top = target.split(".", 1)[0]
            if top != "aosr":
                if top not in sys.stdlib_module_names:
                    third_party.add(top)
                continue
            parts = target.split(".")
            for end in range(1, len(parts) + 1):
                name = ".".join(parts[:end])
                if target != source:
                    references.add(ImportReference(source, name, in_function))
                if name not in dumps:
                    pending.add(name)
    closure = PhysicsImportClosure(
        tuple(sorted(dumps)), tuple(sorted(references, key=lambda item:
                                          (item.source, item.module, item.in_function))),
        tuple(sorted(data_files)), tuple(sorted(third_party)),
    )
    return closure, dumps


def closure_code_digest(root: Path, entry_module: str) -> tuple[PhysicsImportClosure, str]:
    """閉包與程式摘要；摘要逐位等於 :func:`~aosr.reporting.import_closure.import_code_digest`。"""
    closure, dumps = scan_import_closure_code(root, entry_module)
    digest = hashlib.sha256()
    for name in closure.modules:
        feed_segment(digest, name.encode(), dumps[name].encode("utf-8"))
    return closure, digest.hexdigest()
