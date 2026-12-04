"""#1672：身分的程式摘要改成同一支行程裡原文沒變的檔不重掃，交出來的閉包與摘要要跟每次重掃逐位相同。

答案是原本那一條：:func:`scan_import_closure` 交的語法樹去掉說明字串再 ``ast.dump``，以及 :func:`import_code_digest`。
正式四個入口（物理、有限元素、模態、固定材料核對）都比，第二次（走記住的那一份）也比；另用一個小套件考
「原文改了就重掃」「該報的錯照樣報」。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

import aosr
from aosr.gradient.check_identity import CHECK_ENTRY_MODULE
from aosr.reporting import closure_code
from aosr.reporting.closure_code import closure_code_digest, scan_import_closure_code
from aosr.reporting.fem_identity import FEM_ENTRY_MODULE
from aosr.reporting.import_closure import import_code_digest, scan_import_closure
from aosr.reporting.modal_diagnosis import MODAL_ENTRY_MODULE
from aosr.reporting.physics_identity import PHYSICS_ENTRY_MODULE, _without_docstrings

ROOT = Path(aosr.__file__).resolve().parent


@pytest.mark.parametrize("entry", (PHYSICS_ENTRY_MODULE, FEM_ENTRY_MODULE, MODAL_ENTRY_MODULE, CHECK_ENTRY_MODULE))
def test_remembered_scan_equals_a_fresh_scan(entry: str) -> None:
    closure, trees = scan_import_closure(ROOT, entry)
    expected = {name: ast.dump(_without_docstrings(tree), include_attributes=False) for name, tree in trees.items()}
    for _ in range(2):  # 第二次走記住的那一份
        new_closure, dumps = scan_import_closure_code(ROOT, entry)
        assert new_closure == closure
        assert dumps == expected
        assert closure_code_digest(ROOT, entry) == (closure, import_code_digest(ROOT, entry))


def _package(root: Path, helper: str) -> Path:
    package = root / "aosr"
    (package / "config").mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "config" / "__init__.py").write_text("", encoding="utf-8")
    (package / "config" / "paths.py").write_text("def config_path(name):\n    return name\n", encoding="utf-8")
    (package / "entry.py").write_text('"""入口。"""\nfrom aosr import helper\n', encoding="utf-8")
    (package / "helper.py").write_text(helper, encoding="utf-8")
    return package


def test_a_changed_file_is_scanned_again(tmp_path: Path) -> None:
    package = _package(tmp_path, "from aosr.config.paths import config_path\nA = config_path('a.toml')\n")
    first, dumps = scan_import_closure_code(package, "aosr.entry")
    assert first.data_files == ("a.toml",) and "aosr.helper" in first.modules
    (package / "helper.py").write_text("from aosr.config.paths import config_path\nA = config_path('b.toml')\n",
                                       encoding="utf-8")
    second, changed = scan_import_closure_code(package, "aosr.entry")
    fresh_closure, trees = scan_import_closure(package, "aosr.entry")
    assert second == fresh_closure and second.data_files == ("b.toml",)
    assert changed["aosr.helper"] != dumps["aosr.helper"]
    assert changed["aosr.helper"] == ast.dump(_without_docstrings(trees["aosr.helper"]), include_attributes=False)


def test_a_refused_file_is_refused_every_time(tmp_path: Path) -> None:
    package = _package(tmp_path, "from aosr.config.paths import config_path\nA = config_path(NAME)\n")
    with pytest.raises(ValueError) as fresh:
        scan_import_closure(package, "aosr.entry")
    for _ in range(2):
        with pytest.raises(ValueError) as remembered:
            scan_import_closure_code(package, "aosr.entry")
        assert str(remembered.value) == str(fresh.value)
    assert any(key[0] == str(package / "helper.py") for key in closure_code._FACTS)
