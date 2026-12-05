"""伺服器回給頁面的訊息要跟頁面同一種說法：不准再出現「封存」「搬回」。"""
from __future__ import annotations

import ast
from pathlib import Path

OLD_WORDS = ("封存", "搬回")
SERVER_FILES = (Path("src/aosr/gui/archive_delete.py"), Path("src/aosr/gui/app.py"),
                Path("src/aosr/gui/scheme_archive.py"), Path("src/aosr/gui/jobs.py"))


def _docstring_ids(tree: ast.Module) -> set[int]:
    return {id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)}


def test_server_messages_use_page_words() -> None:
    root = Path(__file__).resolve().parents[2]
    failures: list[str] = []
    for relative in SERVER_FILES:
        tree = ast.parse((root / relative).read_text(encoding="utf-8"), filename=str(relative))
        docstrings = _docstring_ids(tree)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
                    and any(word in node.value for word in OLD_WORDS)):
                failures.append(f"{relative}:{node.lineno}: {node.value!r}")
            if isinstance(node, ast.JoinedStr):
                parts: list[str] = [part.value for part in node.values
                                    if isinstance(part, ast.Constant) and isinstance(part.value, str)]
                joined = "".join(parts)
                hidden = [word for word in OLD_WORDS
                          if word in joined and not any(word in part for part in parts)]
                if hidden:
                    failures.append(f"{relative}:{node.lineno}: {joined!r}")
    assert not failures, "伺服器訊息仍有舊字樣：\n" + "\n".join(failures)


def test_archive_counts_and_list_name_use_page_words() -> None:
    root = Path(__file__).resolve().parents[2]
    failures: list[str] = []
    for relative in (Path("src/aosr/gui/archive_delete.py"), Path("src/aosr/gui/app.py")):
        tree = ast.parse((root / relative).read_text(encoding="utf-8"), filename=str(relative))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            text = node.value
            old_count = relative.name == "archive_delete.py" and (text.startswith(" 包")
                                                                   or "那一包的「救回」" in text)
            old_name = relative.name == "app.py" and "刪掉的方案清單讀不出" in text
            if old_count or old_name:
                failures.append(f"{relative}:{node.lineno}: {text!r}")
    assert not failures, "數量詞與清單名稱仍是舊字樣：\n" + "\n".join(failures)
