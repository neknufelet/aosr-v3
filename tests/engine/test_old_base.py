"""舊替身流程考卷的底座（_old_base）自己的守門題：凍結檔是原檔、產品不認得考卷、沒登記的考卷照跑產品現在這一棵樹。"""
from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import pytest

import aosr
from tests.engine._old_base import FROZEN, MANIFEST, OLD_TESTS, PACKAGE, REPO, build_tree, frozen_files

# 產品切到直解那天掛在舊樹上的檔數（含雲端不收的 slow_ 那 17 支）；只准變少（波 3B 跟著舊替身實體一起退）。
MOST_OLD_TESTS = 122


def test_this_file_runs_on_the_product_tree() -> None:
    assert Path(__file__).name not in OLD_TESTS
    assert Path(str(aosr.__file__)).resolve() == REPO / PACKAGE / "__init__.py"


def test_the_list_only_shrinks_and_every_name_is_a_real_test() -> None:
    assert len(OLD_TESTS) <= MOST_OLD_TESTS
    assert [name for name in sorted(OLD_TESTS) if not (REPO / "tests/engine" / name).is_file()] == []


def test_the_built_tree_is_the_product_plus_the_frozen_originals(tmp_path: Path) -> None:
    frozen = frozen_files()
    source = build_tree(tmp_path)
    built = {f"src/{path.relative_to(source).as_posix()}": path.read_bytes() for path in source.rglob("*") if path.is_file()}
    assert {path: built[path] for path in frozen} == frozen
    live = {path.relative_to(REPO).as_posix(): path.read_bytes() for path in (REPO / PACKAGE).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts}
    assert {path: data for path, data in built.items() if path not in frozen} == {
        path: data for path, data in live.items() if path not in frozen}


@pytest.mark.parametrize("damage", ["changed", "missing", "unlisted"])
def test_a_frozen_file_that_is_not_the_original_is_refused(tmp_path: Path, damage: str) -> None:
    kept = tmp_path / "kept"
    shutil.copytree(FROZEN, kept)
    assert frozen_files(kept) == frozen_files()
    first = sorted(kept.rglob("*.txt"))[0]
    if damage == "changed":
        first.write_bytes(first.read_bytes() + b"\n")
    elif damage == "missing":
        first.unlink()
    else:
        first.with_name("another.py.txt").write_bytes(b"")
    with pytest.raises((RuntimeError, FileNotFoundError)):
        frozen_files(kept)


def test_the_manifest_names_the_commit_and_the_git_object_of_every_file() -> None:
    listed = json.loads((FROZEN / MANIFEST).read_text(encoding="utf-8"))
    assert len(listed["source_commit"]) == 40
    assert all(len(sums["git_blob"]) == 40 and len(sums["sha256"]) == 64 for sums in listed["files"].values())


def test_the_product_never_reaches_into_the_tests() -> None:
    """產品零切回開關：``src/aosr`` 不匯入考卷，也沒有一個字提到這個底座。"""
    bad = []
    for path in sorted((REPO / PACKAGE).rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "old_stage_three" in text or "_old_base" in text:
            bad.append(f"{path.name} 提到舊底座")
        for node in ast.walk(ast.parse(text)):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            bad += [f"{path.name}:{name}" for name in names if name.split(".")[0] == "tests"]
    assert bad == []
