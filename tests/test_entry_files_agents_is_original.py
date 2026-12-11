"""#1758：規則正文住 AGENTS.md，CLAUDE.md 只剩一行指過去（老闆 2026-12-10）。

只讀 repo 根的兩份入口檔與登記簿那張卡，不寫任何檔。
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from governance.render_entry import MARKER_BEGIN

REPO_ROOT = Path(__file__).resolve().parents[1]
CARD = REPO_ROOT / "governance" / "rules" / "entry-files-rendered-from-registry.toml"


def _settings() -> dict[str, object]:
    data = tomllib.loads(CARD.read_text(encoding="utf-8"))
    settings = data["settings"]
    assert isinstance(settings, dict)
    return settings


def test_registry_lists_agents_md_as_the_original() -> None:
    assert _settings()["entry_files"] == ["AGENTS.md", "CLAUDE.md"]


def test_claude_md_is_a_one_line_import_of_agents_md() -> None:
    assert _settings()["pointer_text"] == "@AGENTS.md\n"
    assert (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"


def test_rules_section_lives_in_agents_md() -> None:
    assert MARKER_BEGIN in (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert MARKER_BEGIN not in (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
