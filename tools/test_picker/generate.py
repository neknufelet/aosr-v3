"""從考卷匯入、檔名與資源引用更新對照表的自動區塊。"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath

from governance.exit_codes import repo_root
from governance.pin_tests import imported
from tools.test_picker.git_tree import GitTree
from tools.test_picker.picker import HERE, module_name, parse_python, program_file, slow_file, test_file

MANUAL = "# 以下保留人工對照與釘值範圍。"
GENERIC = {"app", "cli", "index", "init", "main", "paths", "runtime", "style", "types"}


def module_for_import(path: str) -> str:
    return module_name(path).removesuffix(".__init__")


def family(path: str) -> str:
    stem = PurePosixPath(path).stem.replace("-", "_")
    stem = stem.removeprefix("test_").removeprefix("slow_").removeprefix("gui_").removesuffix("_test")
    return re.sub(r"_(?:browser|visual)$", "", stem).strip("_")


def matching_names(source: str, test: str) -> bool:
    if not source or source in GENERIC:
        return False
    if source == test:
        return True
    return "_" in source and (test.startswith(source + "_") or test.endswith("_" + source))


def associations(git: GitTree, files: dict[str, str]) -> dict[tuple[str, str], set[str]]:
    programs = [path for path in files if program_file(path)]
    helpers = [path for path in files if path.startswith("tests/") and PurePosixPath(path).match("_*.py")]
    modules = {module_for_import(path): path for path in [*programs, *helpers] if path.endswith(".py")}
    dependencies = {path: imported(parse_python(git.blob(files[path]), path), module_name(path)) for path in helpers}
    assets = {PurePosixPath(path).name: path for path in programs if path.startswith("src/")
              and PurePosixPath(path).suffix in {".js", ".html", ".css", ".toml"}}
    asset_words = re.compile(r"(?<![\w.-])(?:" + "|".join(map(re.escape, sorted(assets))) + r")(?![\w.-])")
    names = {path: family(path) for path in programs}
    evidence = defaultdict(set)
    for test, oid in files.items():
        if not (test_file(test) or slow_file(test)):
            continue
        body = git.blob(oid)
        imports = imported(parse_python(body, test), module_name(test))
        pending = list(imports)
        while pending:
            module = pending.pop()
            path = modules.get(module)
            if path is None:
                continue
            evidence[(path, "import")].add(test)
            discovered = dependencies.get(path, set()) - imports
            imports.update(discovered)
            pending.extend(discovered)
        for word in set(asset_words.findall(body)):
            evidence[(assets[word], "資源檔名")].add(test)
        test_name = family(test)
        for path, name in names.items():
            if matching_names(name, test_name):
                evidence[(path, "檔名")].add(test)
    return evidence


def auto_block(evidence: dict[tuple[str, str], set[str]], head: str) -> str:
    lines = [f"# 自動產生時的來源提交 {head}。更新指令見 README.md。", ""]
    for (path, reason), tests in sorted(evidence.items()):
        lines.extend(("[[map]]", f"paths = [{json.dumps(path, ensure_ascii=False)}]", 'source = "自動"',
                      f'reason = "{reason}"', "tests = ["))
        lines.extend(f"  {json.dumps(test, ensure_ascii=False)}," for test in sorted(tests))
        lines.extend(("]", ""))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--mapping", type=Path, default=HERE / "mapping.toml")
    args = parser.parse_args()
    current = args.mapping.read_text(encoding="utf-8")
    _, marker, manual = current.partition(MANUAL)
    if not marker:
        parser.error(f"{args.mapping} 找不到人工區塊標記")
    with GitTree(repo_root()) as git:
        head = git.commit(args.head)
        draft = auto_block(associations(git, git.files(head)), head)
    sys.stdout.write(draft + marker + manual)


if __name__ == "__main__":
    main()
