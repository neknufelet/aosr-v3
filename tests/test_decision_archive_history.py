"""歷史摘要的節要進同一條取代鏈；樣本逐項斷言原因，避免靠摘要格式誤紅。"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from governance.checks.decision_paper_structure import check, targets
from governance.exit_codes import ToolBroken, run

REPO = Path(__file__).resolve().parents[1]
RED = REPO / "governance/fixtures/decision-paper-structure"
GREEN = REPO / "governance/fixtures/decision-paper-structure-green/legal-history-chain"
HISTORY = Path("docs") / "archive" / "history-2026-q3.md"
SHA = "0123456789abcdef0123456789abcdef01234567"


def _copy_tree(tmp_path: Path) -> Path:
    return Path(shutil.copytree(GREEN, tmp_path / "tree"))


def _problems(root: Path) -> list[str]:
    return check(root, sorted(p for p in root.rglob("*") if p.is_file()))


def _replace(root: Path, old: str, new: str) -> None:
    path = root / HISTORY
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def test_history_chain_and_live_excerpt_are_green(capsys: pytest.CaptureFixture[str]) -> None:
    """少掃摘要節、誤把容器或舊段落當紙，這條合法三跳鏈就會紅。"""
    assert run(check, ["--scan-root", str(GREEN)], targets=targets) == 0
    captured = capsys.readouterr()
    assert "hits=0" in captured.out
    assert "取代鏈連成 1 群" in captured.err


@pytest.mark.parametrize(("case", "reason"), [
    ("missing-fulltext", "全文"),
    ("duplicate-file", "同名"),
    ("live-status", "封存區只收"),
    ("asymmetric-chain", "沒把這一張列進去"),
    ("missing-live-excerpt", "ghost.md"),
    ("duplicate-section", "同名"),
    ("invalid-fulltext", "全文"),
    ("missing-field", "缺 summary"),
    ("heading-trailing-space", "二級標題"),
    ("heading-missing-suffix", "二級標題"),
    ("heading-uppercase-suffix", "二級標題"),
    ("heading-ascii-colon", "二級標題"),
    ("orphan-fields", "首節之前"),
    ("container-duplicate-file", "同名"),
])
def test_history_negative_fixtures_name_the_actual_problem(
    case: str, reason: str, capsys: pytest.CaptureFixture[str],
) -> None:
    """把某項驗證拿掉時，對應樣本必須失敗，不能靠容器缺五段誤紅。"""
    root = RED / f"case-history-{case}"
    assert run(check, ["--scan-root", str(root)], targets=targets) == 1
    captured = capsys.readouterr()
    assert reason in captured.err
    assert "正文缺段落" not in captured.err


@pytest.mark.parametrize("line", [
    f"- 全文：{SHA[:-1]} 版的 middle.md",
    f"- 全文：{SHA}0 版的 middle.md",
    f"- 全文：{'g' + SHA[1:]} 版的 middle.md",
    f"- 全文：{SHA}版的 middle.md",
    f"- 全文：{SHA}  版的 middle.md",
    f"- 全文：{SHA} 版的 {HISTORY.parent / 'middle.md'}",
    f"- 全文：{SHA} 版的 wrong.md",
    f"- 全文: {SHA} 版的 middle.md",
])
def test_fulltext_requires_exact_commit_and_bare_matching_filename(tmp_path: Path, line: str) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, f"- 全文：{SHA} 版的 middle.md", line)
    assert any("全文" in p and "middle.md" in p for p in _problems(root))


@pytest.mark.parametrize("field", [
    "title", "status", "kind", "supersedes", "superseded_by", "date_created", "date_modified", "summary",
])
def test_history_section_requires_each_registered_field(tmp_path: Path, field: str) -> None:
    root = _copy_tree(tmp_path)
    path = root / HISTORY
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith(f"- {field}:"))
    _replace(root, line + "\n", "")
    assert any(f"缺 {field}" in p for p in _problems(root))


def test_history_sections_in_different_files_cannot_share_name(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    shutil.copyfile(root / HISTORY, root / HISTORY.parent / "history-2026-q4.md")
    assert any("同名" in p and "oldest.md" in p for p in _problems(root))


def test_history_section_cannot_shadow_a_live_paper(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, "## middle.md", "## current.md")
    assert any("同名" in p and "current.md" in p for p in _problems(root))


def test_history_container_name_is_not_a_paper(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    path = root / "docs" / "decisions" / "current.md"
    path.write_text(path.read_text(encoding="utf-8").replace('"middle.md"', '"history-2026-q3.md"'), encoding="utf-8")
    assert any("history-2026-q3.md" in p and "指到的決策紙不在" in p for p in _problems(root))


def test_excerpt_cannot_point_to_an_archived_section(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, "## 舊段落：current.md", "## 舊段落：middle.md")
    assert any("舊段落" in p and "middle.md" in p for p in _problems(root))


def test_cycles_through_history_sections_are_red(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, '- superseded_by: "current.md"', '- superseded_by: "oldest.md"')
    assert any("取代鏈成環" in p for p in _problems(root))


def test_dates_in_history_sections_are_checked(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, "- date_modified: 2026-09-20", "- date_modified: 2026-09-01")
    assert any("middle.md" in p and "早於" in p for p in _problems(root))


@pytest.mark.parametrize(("old", "new"), [
    ("status: superseded", "status: accepted"),
    ('summary: "兩份舊紙的歷史摘要。"\n', ""),
])
def test_container_still_requires_archive_status_and_frontmatter(tmp_path: Path, old: str, new: str) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, old, new)
    assert _problems(root)


@pytest.mark.parametrize(("old", "new"), [
    ("- title: 舊紙的題目", "- title 舊紙的題目"),
    ("- title: 舊紙的題目", "title: 舊紙的題目"),
    ("- title: 舊紙的題目", ""),
])
def test_unparseable_section_is_tool_broken(tmp_path: Path, old: str, new: str) -> None:
    root = _copy_tree(tmp_path)
    if new:
        _replace(root, old, new)
    else:
        path = root / HISTORY
        text = path.read_text(encoding="utf-8")
        start, rest = text.split("## middle.md\n", 1)
        _, end = rest.split("## oldest.md", 1)
        path.write_text(start + "## middle.md\n完全讀不出欄位。\n## oldest.md" + end, encoding="utf-8")
    with pytest.raises(ToolBroken):
        _problems(root)


@pytest.mark.parametrize("target", [HISTORY, Path("governance/rules/decision-paper-structure.toml")])
def test_unreadable_history_or_card_is_tool_broken(tmp_path: Path, target: Path) -> None:
    root = _copy_tree(tmp_path)
    (root / target).write_bytes(b"\xff")
    with pytest.raises(ToolBroken):
        _problems(root)


def test_missing_card_is_tool_broken(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix != ".toml")
    with pytest.raises(ToolBroken):
        check(root, files)


def test_archive_history_filename_pattern_comes_from_card(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    card = root / "governance/rules/decision-paper-structure.toml"
    card.write_text(card.read_text(encoding="utf-8").replace('"history-*.md"', '"quarter-*.md"'), encoding="utf-8")
    (root / HISTORY).rename(root / HISTORY.parent / "quarter-2026-q3.md")
    assert _problems(root) == []


@pytest.mark.parametrize("value", ['""', "[]", '"' + str(HISTORY.parent / "history-*.md") + '"'])
def test_bad_history_pattern_is_tool_broken(tmp_path: Path, value: str) -> None:
    root = _copy_tree(tmp_path)
    card = root / "governance/rules/decision-paper-structure.toml"
    card.write_text(card.read_text(encoding="utf-8").replace('"history-*.md"', value), encoding="utf-8")
    with pytest.raises(ToolBroken):
        _problems(root)


def test_history_accepted_section_does_not_bypass_one_in_force(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, "- status: superseded", "- status: accepted")
    assert any("同一題有 2 份" in p for p in _problems(root))


def test_history_superseded_section_still_requires_successor(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, '- superseded_by: "current.md"', '- superseded_by: ""')
    assert any("middle.md" in p and "卻沒填 superseded_by" in p for p in _problems(root))


def test_old_excerpt_preserves_lower_markdown_headings(tmp_path: Path) -> None:
    """三級以下不當成摘要節，原文需以這些層級保留標題。"""
    root = _copy_tree(tmp_path)
    _replace(root, "這段不進取代鏈。", "### 問題\n這段不進取代鏈。\n#### 決定\n保留舊段落原文。")
    assert _problems(root) == []


@pytest.mark.parametrize("heading", [
    "## rogue.md ", "## rogue", "## rogue.MD", "## 舊段落: ghost.md ",
    "## 舊段落:ghost.md", "##  rogue.md", "## dir" + "/" + "rogue.md", "## dir\\rogue.md",
    "## 舊段落： rogue.md", "## 舊段落：rogue.MD", "## ",
])
@pytest.mark.parametrize("position", ["before", "after", "excerpt"])
def test_history_malformed_heading_reports_file_line(
    tmp_path: Path, heading: str, position: str,
) -> None:
    """不准靠副檔名過濾節；首節前、合法節後與舊段落內一律拒絕。"""
    root = _copy_tree(tmp_path)
    marker = {"before": "## middle.md", "after": "## oldest.md", "excerpt": "這段不進取代鏈。"}[position]
    _replace(root, marker, heading + "\n- status: accepted\n- supersedes: ghost.md\n\n" + marker)
    lines = (root / HISTORY).read_text(encoding="utf-8").splitlines()
    number = lines.index(heading) + 1
    assert any(f"{HISTORY}:{number}" in p and "二級標題" in p for p in _problems(root))


def test_history_fields_before_first_section_report_file_line(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, "## middle.md", "普通說明。\n- status: accepted\n\n## middle.md")
    number = (root / HISTORY).read_text(encoding="utf-8").splitlines().index("- status: accepted") + 1
    assert any(f"{HISTORY}:{number}" in p and "首節之前" in p for p in _problems(root))


@pytest.mark.parametrize("heading", ["##\trogue.md", "##", "   ## rogue.md"])
def test_history_alternative_headings_do_not_hide_fields(tmp_path: Path, heading: str) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, "這段不進取代鏈。", f"這段不進取代鏈。\n{heading}\n- status: accepted")
    lines = (root / HISTORY).read_text(encoding="utf-8").splitlines()
    number = lines.index(heading) + 1
    assert any(f"{HISTORY}:{number}" in p and "二級標題" in p for p in _problems(root))


def test_two_standalone_papers_with_same_name_report_once_without_container_claim() -> None:
    root = RED / "case-same-name-in-both-dirs"
    problems = [p for p in _problems(root) if "anchor-first.md 同名" in p]
    assert len(problems) == 1
    assert "容器" not in problems[0]


def test_history_container_filename_cannot_shadow_a_live_paper(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    live = root / "docs/decisions"
    text = (live / "current.md").read_text(encoding="utf-8").replace('supersedes: "middle.md"', 'supersedes: ""')
    (live / HISTORY.name).write_text(text, encoding="utf-8")
    assert any("同名" in p and str(HISTORY) in p and "/".join(("docs", "decisions", HISTORY.name)) in p
               for p in _problems(root))


def test_history_section_archive_status_reports_real_container(tmp_path: Path) -> None:
    root = _copy_tree(tmp_path)
    _replace(root, "- status: superseded", "- status: accepted")
    problems = [p for p in _problems(root) if "封存區只收" in p]
    assert problems
    assert all(f"{HISTORY} 節 middle.md" in p for p in problems)
    assert all("/".join(("docs", "archive", "middle.md")) not in p for p in problems)
