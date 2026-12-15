"""列出相關考卷建議與估時。離開碼 1 表示交雲端全套，2 表示工具自壞。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from governance.exit_codes import CLEAN, TOOL_BROKEN, VIOLATION, ToolBroken, note
from governance.shard_timing import validate_snapshot
from governance.test_picker.git_tree import GitError, GitTree
from governance.test_picker.relationships import is_slow
from governance.test_picker.selection import Evidence, Selection, select


@dataclass(frozen=True)
class Timing:
    source: str
    times: dict[str, float]

    @classmethod
    def read(cls, path: Path | None) -> Timing:
        raw = os.environ.get("AOSR_TIMING_SNAPSHOT") if path is None else path.read_text(encoding="utf-8")
        if raw is None:
            return cls("沒有 verify timing-history 快照", {})
        snapshot = validate_snapshot(json.loads(raw))
        if snapshot["timing_source"] == "fallback":
            return cls(f"verify 未取得歷史耗時（{snapshot['reason']}）", {})
        return cls(f"verify #{snapshot['run_id']}（{snapshot['sha']}）", cast(dict[str, float], snapshot["times"]))


def visible(path: str) -> str:
    return path if path.isprintable() else repr(path)


def show_tests(title: str, tests: list[str], evidence: Evidence, timing: Timing) -> None:
    measured = [timing.times[path] for path in tests if path in timing.times]
    estimate = f"，有資料的小計 {sum(measured):.3f} 題秒" if measured else ""
    missing = len(tests) - len(measured)
    incomplete = f"，{missing} 檔無估時" if missing else ""
    sys.stdout.write(f"{title}（{len(tests)} 檔{estimate}{incomplete}）\n")
    for test in tests:
        sys.stdout.write(f"  {visible(test)}\n")
        seconds = timing.times.get(test)
        sys.stdout.write("    無估時\n" if seconds is None else f"    約 {seconds:.3f} 題秒\n")
        for path, rule in sorted(evidence[test]):
            sys.stdout.write(f"    {visible(path)} → {rule}\n")


def show(selection: Selection, timing: Timing) -> None:
    sys.stdout.write(f"相關考卷建議　差異起點 {selection.base}　目標 {selection.head}\n")
    sys.stdout.write(f"估時來源 {timing.source}\n")
    slow = sorted(test for test in selection.tests if is_slow(test))
    regular = selection.tests.keys() - set(slow)
    show_tests("考卷本身", sorted(regular & selection.direct), selection.tests, timing)
    show_tests("相關考卷", sorted(regular - selection.direct), selection.tests, timing)
    show_tests("慢速考卷（交驗收者依現行流程處理）", slow, selection.tests, timing)
    sys.stdout.write(f"提交改動（{len(selection.changes)} 檔）\n")
    for change in selection.changes:
        sys.stdout.write(f"  {change.category}　{visible(change.path)}　{change.reason}\n")
    for path in selection.dirty:
        sys.stdout.write(f"  未提交　{visible(path)}　提交後重算，交雲端全套\n")
    result = "本機建議清單不夠，交雲端全套" if selection.needs_cloud else "本次提交改動皆已分類"
    sys.stdout.write(f"{result}\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="比較基準，取基準與目標的共同祖先")
    parser.add_argument("--head", default="HEAD", help="比較目標的 Git 提交或分支")
    parser.add_argument("--mapping", type=Path, help="替換人工對照表")
    parser.add_argument("--timing", type=Path, help="verify timing-history 的 snapshot JSON 檔")
    args = parser.parse_args(argv)
    try:
        timing = Timing.read(args.timing)
        root = GitTree(Path.cwd()).top_level()
        with GitTree(root) as git:
            selection = select(git, args.base, args.head, args.mapping)
        show(selection, timing)
    except (GitError, ToolBroken, OSError, ValueError) as exc:
        note(f"考卷清單讀取失敗　{exc}")
        return TOOL_BROKEN
    except Exception as exc:  # 離開碼 1 保留給「交雲端全套」，沒料到的錯一律算工具自壞
        note(f"考卷清單工具自壞　{type(exc).__name__}：{exc}")
        return TOOL_BROKEN
    return VIOLATION if selection.needs_cloud else CLEAN


if __name__ == "__main__":
    sys.exit(main())
