"""伺服器回給頁面的訊息要跟頁面同一種說法：不准再出現「封存」「搬回」。"""
from __future__ import annotations

import ast
from pathlib import Path


def test_server_messages_use_page_words() -> None:
    root = Path(__file__).resolve().parents[2]
    failures: list[str] = []
    for relative in (Path("src/aosr/gui/archive_delete.py"), Path("src/aosr/gui/app.py")):
        tree = ast.parse((root / relative).read_text(encoding="utf-8"), filename=str(relative))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        }
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
                    and any(word in node.value for word in ("封存", "搬回"))):
                failures.append(f"{relative}:{node.lineno}: {node.value!r}")
    assert not failures, "伺服器訊息仍有舊字樣：\n" + "\n".join(failures)
