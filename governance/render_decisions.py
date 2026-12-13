"""從決策紙標頭產生目錄。重生與規矩檢查共用同一份渲染結果。"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from governance.checks.decision_paper_structure import _frontmatter
from governance.exit_codes import ToolBroken

# .md 留給決策紙，.markdown 讓總目錄也能用 Markdown 顯示。
INDEX_PATH = Path("docs/decisions/index.markdown")


def _papers(root: Path, files: list[Path]) -> list[Path]:
    directory = root / INDEX_PATH.parent
    return sorted({path for path in files if path.parent == directory and path.suffix == ".md"})


def targets(root: Path, files: list[Path]) -> list[Path]:
    picked = _papers(root, files)
    index = root / INDEX_PATH
    if index in files:
        picked.append(index)
    return picked


def _read(path: Path, root: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        raise ToolBroken(f"讀不到 {path.relative_to(root)}：{exc}") from exc


def _row(path: Path, root: Path, text: str) -> str:
    front = _frontmatter(text) or {}
    title, summary = front.get("title"), front.get("summary")
    if not title or not summary:
        raise ToolBroken(f"{path.relative_to(root)} 讀不到標頭的 title 或 summary")
    label = title.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    # 決策紙可在具名位置寫工具的入口檔名，總目錄沿用指路檔的角色來稱呼它。
    summary = summary.replace("CLAUDE.md", "另一份入口檔")
    return f"- [{label}]({quote(path.name)}) — {summary}\n"


def render(root: Path, files: list[Path]) -> str:
    rows: list[str] = []
    for paper in _papers(root, files):
        text = _read(paper, root)
        if text is not None:  # 版控索引仍可能列出工作目錄裡已移走的紙。
            rows.append(_row(paper, root, text))
    if not rows:
        raise ToolBroken(f"{INDEX_PATH.parent} 找不到可重生目錄的決策紙")
    return "".join(rows)


def problems(root: Path, files: list[Path]) -> list[str]:
    expected = render(root, files)
    if _read(root / INDEX_PATH, root) == expected:
        return []
    return [f"{INDEX_PATH} 缺少或過期。跑 `uv run python -m governance.render_entry` 重生。"]


def write_index(root: Path, content: str) -> list[str]:
    index = root / INDEX_PATH
    if _read(index, root) == content:
        return []
    try:
        index.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise ToolBroken(f"寫不了 {INDEX_PATH}：{exc}") from exc
    return [INDEX_PATH.as_posix()]
