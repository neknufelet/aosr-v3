"""由決策紙標頭重生總目錄，並在目錄過期時擋下。"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from governance import exit_codes, render_entry
from tests.conftest import GitSandbox

ENTRY_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "governance/fixtures/entry-files-rendered-from-registry/control"
)
DECISIONS = Path("docs") / "decisions"
INDEX = DECISIONS / "index.markdown"
FIRST_PAPER = DECISIONS / "first.md"


def _write(root: Path, name: Path, content: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.fixture
def decision_tree(git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = git_sandbox.root
    monkeypatch.setattr(exit_codes, "repo_root", lambda: root)
    shutil.copytree(ENTRY_FIXTURE, root, dirs_exist_ok=True)
    _write(root, FIRST_PAPER, '---\ntitle: 「題目」[甲]\nsummary: "選甲，不選乙。"\n---\n# 正文\n')
    assert render_entry.main(["--scan-root", str(root)]) == 0
    return root


def test_regenerate_lists_each_decision_once_in_filename_order(decision_tree: Path) -> None:
    root = decision_tree
    _write(root, DECISIONS / "aaa.md", "---\ntitle: 另一題\nsummary: 選丙。\n---\n")
    _write(root, Path("docs") / "archive" / "old.md", "封存紙不在總目錄的掃描目錄裡。\n")
    _write(root, DECISIONS / "subdirectory" / "old.md", "只列決策紙目錄的第一層。\n")

    assert render_entry.main(["--scan-root", str(root)]) == 0
    index = root / INDEX
    assert index.is_file()
    assert index.read_text(encoding="utf-8").splitlines() == [
        "- [另一題](aaa.md) — 選丙。",
        r"- [「題目」\[甲\]](first.md) — 選甲，不選乙。",
    ]


def test_regenerate_uses_the_pointer_files_role_in_the_summary(decision_tree: Path) -> None:
    root = decision_tree
    _write(root, FIRST_PAPER, "---\ntitle: 入口檔\nsummary: CLAUDE.md 只是指路牌。\n---\n")

    assert render_entry.main(["--scan-root", str(root)]) == 0
    assert (root / INDEX).read_text(encoding="utf-8") == "- [入口檔](first.md) — 另一份入口檔 只是指路牌。\n"


@pytest.mark.parametrize("stale", ["title", "summary", "missing-index"])
def test_check_flags_stale_index_until_regenerated(decision_tree: Path, stale: str) -> None:
    root = decision_tree
    index = root / INDEX
    _write(root, INDEX, r"- [「題目」\[甲\]](first.md) — 選甲，不選乙。" + "\n")
    paper = root / FIRST_PAPER
    before = paper.read_text(encoding="utf-8")
    if stale == "missing-index":
        index.unlink()
    elif stale == "title":
        paper.write_text(before.replace("題目", "新題目"), encoding="utf-8")
    else:
        paper.write_text(before.replace("選甲，不選乙。", "改選乙。"), encoding="utf-8")
    previous = index.read_bytes() if index.exists() else None

    assert render_entry.main(["--check", "--scan-root", str(root)]) == 1
    assert (index.read_bytes() if index.exists() else None) == previous
    assert render_entry.main(["--scan-root", str(root)]) == 0
    assert render_entry.main(["--check", "--scan-root", str(root)]) == 0
