"""由決策紙標頭重生總目錄，並在目錄過期時擋下。"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from governance import exit_codes, render_decisions, render_entry
from governance.checks import decision_paper_structure, scan_scope_has_no_holes
from tests.conftest import GitSandbox

REPO = Path(__file__).resolve().parents[1]
ENTRY_FIXTURE = (
    REPO / "governance/fixtures/entry-files-rendered-from-registry/control"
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


def test_regenerate_ignores_mixed_case_suffixes(decision_tree: Path) -> None:
    root = decision_tree
    _write(root, DECISIONS / "upper.MD", "---\ntitle: 大寫\nsummary: 選乙。\n---\n")
    _write(root, DECISIONS / "mixed.mD", "---\ntitle: 混合大小寫\nsummary: 選丙。\n---\n")

    assert render_entry.main(["--scan-root", str(root)]) == 0
    assert (root / INDEX).read_text(encoding="utf-8").splitlines() == [
        r"- [「題目」\[甲\]](first.md) — 選甲，不選乙。",
    ]


@pytest.mark.parametrize("entrypoint", ["regenerate", "check", "rule"])
@pytest.mark.parametrize("field", ["title", "summary"])
@pytest.mark.parametrize(
    ("value", "old_value"),
    [
        pytest.param(">-\n  每週五檢查一次。", ">-", id="folded"),
        pytest.param("|\n  每週五檢查一次。", "|", id="literal"),
        pytest.param('"例行檢查\n  每週五檢查一次。"', "例行檢查", id="double-quoted"),
        pytest.param("'例行檢查\n  每週五檢查一次。'", "例行檢查", id="single-quoted"),
        pytest.param("例行檢查\n\n  每週五檢查一次。", "例行檢查", id="plain-continuation"),
        pytest.param('"例行檢查"\n\t每週五檢查一次。', "例行檢查", id="closed-quote-continuation"),
        pytest.param('"例行檢查\'', "例行檢查", id="mismatched-quotes"),
        pytest.param(r'"例行檢查\"', "例行檢查\\", id="escaped-double-quote"),
        pytest.param("'例行檢查''", "例行檢查", id="escaped-single-quote"),
    ],
)
def test_entrypoints_reject_multiline_index_fields(
    decision_tree: Path, capsys: pytest.CaptureFixture[str], entrypoint: str, field: str,
    value: str, old_value: str,
) -> None:
    root = decision_tree
    title = value if field == "title" else "每週檢查日"
    summary = value if field == "summary" else "每週五檢查一次。"
    _write(root, FIRST_PAPER, f"---\ntitle: {title}\nsummary: {summary}\n---\n")
    # 即使目錄與舊產生器截斷的結果一致，也要擋下。
    old_title = old_value.replace("\\", "\\\\") if field == "title" else title
    old_summary = old_value if field == "summary" else summary
    previous = f"- [{old_title}](first.md) — {old_summary}\n"
    _write(root, INDEX, previous)
    args = ["--scan-root", str(root)]
    capsys.readouterr()

    if entrypoint == "rule":
        code = exit_codes.run(render_decisions.problems, args, targets=render_decisions.targets)
    elif entrypoint == "check":
        code = render_entry.main(["--check", *args])
    else:
        code = render_entry.main(args)

    assert code == 1
    message = capsys.readouterr().err
    assert FIRST_PAPER.as_posix() in message
    assert field in message
    assert "單行" in message
    assert (root / INDEX).read_text(encoding="utf-8") == previous


def test_regenerate_accepts_quoted_block_markers_as_text(decision_tree: Path) -> None:
    root = decision_tree
    _write(root, FIRST_PAPER, '---\ntitle: "|"\nsummary: \'>-\'\ntags:\n  - 檢查\n---\n  正文\n')

    assert render_entry.main(["--scan-root", str(root)]) == 0
    assert (root / INDEX).read_text(encoding="utf-8") == "- [|](first.md) — >-\n"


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


def _copy_governance_for_scope_check(root: Path) -> None:
    """只複製兩張決策紙相關卡與治理程式，驗證實際列舉集合對齊卡上宣告的 scope。"""
    source = REPO / "governance"
    destination = root / "governance"
    destination.mkdir(parents=True, exist_ok=True)
    for module in sorted(source.glob("*.py")):
        shutil.copy2(module, destination / module.name)
    shutil.copytree(
        source / "checks",
        destination / "checks",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    rules = destination / "rules"
    rules.mkdir(parents=True, exist_ok=True)
    for card in ("decisions-index-rendered.toml", "decision-paper-structure.toml"):
        shutil.copy2(source / "rules" / card, rules / card)


def _seed_uppercase_md_tree(root: Path) -> list[Path]:
    valid_paper = (
        "---\n"
        "title: 每週檢查日\n"
        "date_created: 2026-12-01\n"
        "date_modified: 2026-12-01\n"
        "status: accepted\n"
        "kind: governance\n"
        'supersedes: ""\n'
        'superseded_by: ""\n'
        "summary: 每週五檢查一次。\n"
        "---\n"
        "## 問題\n## 選項\n## 決定\n## 為什麼\n## 代價\n## 拍板\n"
    )
    _write(root, FIRST_PAPER, valid_paper)
    _write(root, DECISIONS / "upper.MD", valid_paper.replace("每週檢查日", "大寫"))
    _write(root, DECISIONS / "mixed.mD", valid_paper.replace("每週檢查日", "混合"))
    _write(root, Path("docs") / "archive" / "old.MD", valid_paper.replace("accepted", "superseded"))
    files = exit_codes.enumerate_files(root)
    render_decisions.write_index(root, render_decisions.render(root, files))
    return exit_codes.enumerate_files(root)


def test_scan_scope_has_no_holes_agrees_with_decision_checks_on_uppercase_md(
    git_sandbox: GitSandbox, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """存在 .MD／.mD 檔時，目錄產生器與決策紙結構檢查實際列舉集合必須與卡上 scope 一致。"""
    root = git_sandbox.root
    monkeypatch.setattr(exit_codes, "repo_root", lambda: root)
    _copy_governance_for_scope_check(root)
    files = _seed_uppercase_md_tree(root)

    assert scan_scope_has_no_holes.check(root, files) == []


@pytest.mark.parametrize("entrypoint", ["regenerate", "check", "rule"])
def test_non_lowercase_md_files_are_ignored_across_index_and_structure_entrypoints(
    decision_tree: Path, entrypoint: str,
) -> None:
    """非小寫 .md 檔在重生、比對、規矩檢查與決策紙結構檢查都一致不當作決策紙。"""
    root = decision_tree
    upper = DECISIONS / "upper.MD"
    mixed = DECISIONS / "mixed.mD"
    archived_upper = Path("docs") / "archive" / "old.MD"
    _write(root, upper, "不是合法標頭也不應被當成決策紙。\n")
    _write(root, mixed, "---\ntitle: >-\n  多行\nsummary: 選丙。\n---\n")
    _write(root, archived_upper, "封存目錄的大寫副檔名也不算決策紙。\n")
    args = ["--scan-root", str(root)]

    if entrypoint == "rule":
        code = exit_codes.run(render_decisions.problems, args, targets=render_decisions.targets)
    elif entrypoint == "check":
        code = render_entry.main(["--check", *args])
    else:
        code = render_entry.main(args)

    assert code == 0
    assert (root / INDEX).read_text(encoding="utf-8") == r"- [「題目」\[甲\]](first.md) — 選甲，不選乙。" + "\n"
    files = exit_codes.enumerate_files(root)
    assert render_decisions.targets(root, files) == [root / FIRST_PAPER, root / INDEX]
    shutil.copy2(
        REPO / "governance/rules/decision-paper-structure.toml",
        root / "governance/rules/decision-paper-structure.toml",
    )
    files = exit_codes.enumerate_files(root)
    structure_targets = set(decision_paper_structure.targets(root, files))
    assert root / upper not in structure_targets
    assert root / mixed not in structure_targets
    assert root / archived_upper not in structure_targets



@pytest.mark.parametrize("prefix", ["docs/decisions/", "docs/archive/"])
def test_markdown_papers_match_card_scope_glob_including_bare_suffix_names(prefix: str) -> None:
    """列舉決策紙與卡上 ``<目錄>/*.md`` 的 glob 是同一個判準：只有「.md」當檔名（主體為空）也一樣。"""
    from governance.loader import scope_matches

    root = Path("/scan-root")
    names = [".md", ".MD", "a.md", "a.MD", "a.mD", "b.markdown", "c.md.txt"]
    files = [root / prefix / name for name in names]
    picked = decision_paper_structure.markdown_papers(root, files, prefix)
    declared = [root / prefix / name for name in names if scope_matches(f"{prefix}*.md", f"{prefix}{name}")]
    assert picked == sorted(declared)
    assert root / prefix / ".md" in picked
