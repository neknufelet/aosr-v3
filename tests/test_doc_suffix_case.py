"""#1935：docs 底下副檔名大小寫不是小寫 .md 的檔，要被 doc-frontmatter-and-dates 第⑦條直接擋下。

決策紙目錄產生器與決策紙結構檢查都只認小寫 .md；沒有這一條，.MD／.mD／.Md 的檔會被所有
檢查默默當成「不是文件」而漏掉。
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from governance import exit_codes
from governance.checks import doc_frontmatter_and_dates as docs_check

REPO = Path(__file__).resolve().parents[1]
CARD = Path("governance/rules/doc-frontmatter-and-dates.toml")
DOCS = Path("docs")
DECISIONS = DOCS / "decisions"
PAPER = DECISIONS / "paper.md"
FIXTURE = REPO / "governance/fixtures/doc-frontmatter-and-dates/case-md-suffix-not-lowercase"


def _write(root: Path, rel: Path, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _tree(root: Path, *extra: Path) -> list[Path]:
    target = root / CARD
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / CARD, target)
    _write(root, PAPER, "一行\n")
    for rel in extra:
        _write(root, rel, "一行\n")
    return sorted(path for path in root.rglob("*") if path.is_file())


@pytest.mark.parametrize(
    "rel",
    [
        DECISIONS / "upper.MD",
        DECISIONS / "mixed.mD",
        DECISIONS / "title.Md",
        DECISIONS / ".MD",
        DOCS / "archive" / "old.MD",
        DOCS / "cairn" / "note.MD",
    ],
    ids=lambda rel: rel.as_posix(),
)
def test_non_lowercase_md_suffix_under_docs_is_a_located_violation(tmp_path: Path, rel: Path) -> None:
    hits = docs_check.check(tmp_path, _tree(tmp_path, rel))
    assert len(hits) == 1, hits
    assert rel.as_posix() in hits[0] and "小寫 .md" in hits[0]


def test_lowercase_md_and_other_suffixes_are_not_bitten(tmp_path: Path) -> None:
    files = _tree(
        tmp_path,
        DECISIONS / "index.markdown",
        DOCS / "design" / ".gitkeep",
        DECISIONS / "notes.txt",
    )
    assert docs_check.check(tmp_path, files) == []


def test_fixture_case_exits_with_violation() -> None:
    """必紅樣本走共用外殼（同後設測試第 2 回的入口）要回 1，且只有那一筆。"""
    hits = docs_check.check(FIXTURE, exit_codes.enumerate_files(FIXTURE))
    assert len(hits) == 1 and (DECISIONS / "weekly-check-day.MD").as_posix() in hits[0], hits
    code = exit_codes.run(docs_check.check, ["--scan-root", str(FIXTURE)], targets=docs_check.targets)
    assert code == exit_codes.VIOLATION
