"""列出分支相對主線修改涉及的考卷。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from governance.exit_codes import ToolBroken, note, repo_root
from tools.test_picker.git_tree import GitError, GitTree
from tools.test_picker.picker import HERE, Coverage, Picker, Selection
from tools.test_picker.timing import Timing, estimate, estimate_line


def diagnostics(label: str, files: list[str]) -> None:
    note(f"{label}（{len(files)} 檔）")
    if files:
        sys.stderr.write("".join(f"  {path}\n" for path in files))


def show_coverage(coverage: Coverage) -> None:
    sys.stdout.write(f"程式有對應 {coverage.programs - len(coverage.uncovered_programs)}/{coverage.programs} 檔\n")
    diagnostics("沒涵蓋的程式檔", coverage.uncovered_programs)
    sys.stdout.write(f"考卷被對照表指到 {coverage.tests - len(coverage.unreferenced_tests)}/{coverage.tests} 檔\n")
    diagnostics("對照表沒有指到的考卷", coverage.unreferenced_tests)
    diagnostics("慢速考卷目前不在任何一層", coverage.slow)


def show(selection: Selection, timing: Timing, explain: bool) -> None:
    files = sorted(selection.with_words)
    if files:
        sys.stdout.write("\n".join(files) + "\n")
    cost = estimate(selection.with_words, timing.files)
    note(estimate_line("選到", cost, files))
    note(f"時間來源 GitHub verify {timing.run} 第 {timing.attempt} 次的逐題 JUnit")
    if cost.missing:
        diagnostics("題數及用時沒有資料", cost.missing)
    diagnostics("改到但對照表沒涵蓋的程式檔", selection.uncovered)
    diagnostics("相關慢速考卷目前不在任何一層", selection.slow)
    if explain:
        diagnostics("釘值清單加挑", sorted(selection.with_pins - selection.map_only))
        diagnostics("舊字樣加挑", sorted(selection.with_words - selection.with_pins))
        for path, words in sorted(selection.words.items()):
            note(f"舊字樣命中 {path}  {', '.join(words)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main", help="取兩顆提交的共同祖先作為差異起點")
    parser.add_argument("--head", default="HEAD", help="要看的 Git 提交或分支")
    parser.add_argument("--mapping", type=Path, default=HERE / "mapping.toml")
    parser.add_argument("--timing", type=Path, default=HERE / "timing.json", help="逐題 JUnit 彙整檔")
    parser.add_argument("--coverage", action="store_true", help="清點沒涵蓋的程式、考卷與慢速檔")
    parser.add_argument("--explain", action="store_true", help="印釘值與舊字樣各新增的考卷")
    parser.add_argument("--json", action="store_true", help="輸出機器可讀的 JSON")
    args = parser.parse_args(argv)
    try:
        with GitTree(repo_root()) as git:
            picker = Picker(git, args.mapping)
            if args.coverage:
                coverage = picker.coverage(args.head)
                if args.json:
                    sys.stdout.write(json.dumps(asdict(coverage), ensure_ascii=False, indent=2) + "\n")
                else:
                    show_coverage(coverage)
            else:
                selection = picker.select(args.base, args.head)
                timing = Timing.read(args.timing)
                if args.json:
                    data = asdict(selection)
                    data["cost"] = asdict(estimate(selection.with_words, timing.files))
                    data["timing_run"] = timing.run
                    sys.stdout.write(json.dumps(data, default=sorted, ensure_ascii=False, indent=2) + "\n")
                else:
                    show(selection, timing, args.explain)
    except (GitError, ToolBroken, OSError, ValueError, SyntaxError, KeyError, TypeError) as exc:
        note(f"考卷清單讀取失敗  {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
