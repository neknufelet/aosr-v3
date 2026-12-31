"""開不了系統暫存目錄時，檢查程式回 2（這一跑不算數），不准炸成離開碼 1 冒充「抓到違規」（#318）。

在寫不了暫存區的沙箱裡跑型別警衛，它建 mypy 快取目錄時直接炸出 FileNotFoundError、離開碼 1。現在每支檢查
開暫存目錄都走共用外殼的 ``make_temp_dir``，開不了就包成 ToolBroken；這裡考那支函式、考型別警衛整支跑一次，
再掃一遍每支檢查程式不准自己 import tempfile（繞過外殼就又會炸成 1）。
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from governance.checks import fenics_answers_carry_provenance as fenics
from governance.checks import type_guard
from governance.exit_codes import TOOL_BROKEN, CheckFn, TargetFn, ToolBroken, make_temp_dir, run

REPO = Path(__file__).resolve().parents[1]
CHECKS = REPO / "governance" / "checks"
# 型別對不上的那份必紅樣本：暫存區正常時它回 1（後設測試在考），這裡要它回 2。
TYPE_MISMATCH = REPO / "governance" / "fixtures" / "type-guard" / "case-type-mismatch"
# 帶樣本範圍宣告的 FEniCS 必紅樣本：會在暫存目錄建一段 git 歷史。
FENICS_RANGE = REPO / "governance" / "fixtures" / "fenics-answers-carry-provenance" / "case-digest-mismatch"
UNUSABLE = "開不了系統暫存目錄"


def _unusable_temp_area(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(suffix: str | None = None, prefix: str | None = None, dir: str | None = None) -> str:
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr(tempfile, "mkdtemp", refuse)


def test_an_unusable_temp_area_is_tool_broken(monkeypatch: pytest.MonkeyPatch) -> None:
    _unusable_temp_area(monkeypatch)
    with pytest.raises(ToolBroken, match=UNUSABLE):
        make_temp_dir("aosr-probe-")


def test_type_guard_exits_2_not_1_when_it_cannot_open_its_cache(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _unusable_temp_area(monkeypatch)
    code = run(type_guard.check, ["--scan-root", str(TYPE_MISMATCH)], targets=type_guard.targets)
    assert code == TOOL_BROKEN
    assert re.search(f"FAIL\\(2\\) 工具自壞：{UNUSABLE}", capsys.readouterr().err)


def _imports_tempfile(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == "tempfile" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "tempfile":
            return True
    return False


def test_no_check_opens_temp_dirs_behind_the_shared_shell() -> None:
    checks = sorted(CHECKS.glob("*.py"))
    assert checks
    assert [path.name for path in checks if _imports_tempfile(path)] == []


def _stuck_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """暫存區指到考卷自己的 tmp_path（清不掉的東西不落在真的系統暫存區），刪目錄一律失敗。"""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def stuck(path: str | Path) -> None:
        raise PermissionError(f"清不掉 {path}")

    monkeypatch.setattr(shutil, "rmtree", stuck)


@pytest.mark.parametrize("check,targets,case", [
    (type_guard.check, type_guard.targets, TYPE_MISMATCH),
    (fenics.check, fenics.targets, FENICS_RANGE),
], ids=["type-guard", "fenics"])
def test_a_check_exits_2_when_it_cannot_clean_its_temp_dir(
        check: CheckFn, targets: TargetFn, case: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """清不掉就是這一跑被汙染了，回 2、不吞，也不炸成 1（FEniCS 那支原本直接 rmtree，複查抓到回 1）。"""
    _stuck_cleanup(monkeypatch, tmp_path)
    assert run(check, ["--scan-root", str(case)], targets=targets) == TOOL_BROKEN
    assert "FAIL(2) 工具自壞：清不掉自己開的暫存目錄" in capsys.readouterr().err


def test_fenics_removes_its_temp_history_when_building_it_fails(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """暫存歷史建到一半失敗（還沒交回給 check()）：先清掉自己開的暫存目錄再往外丟，不留 aosr-fenics-range-*。"""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    real = fenics._run_git

    def failing(argv: list[str], cwd: Path, what: str, env: dict[str, str] | None = None) -> str:
        if what == "提交 base":
            raise ToolBroken("提交 base 失敗（考卷造的）")
        return real(argv, cwd, what, env)

    monkeypatch.setattr(fenics, "_run_git", failing)
    assert run(fenics.check, ["--scan-root", str(FENICS_RANGE)], targets=fenics.targets) == TOOL_BROKEN
    assert list(tmp_path.glob("aosr-fenics-range-*")) == []


# ── 型別警衛可以留下來的快取（#2252）：只准讓乾淨的那一跑變快，不准改變判決 ──────────────

CACHE_ENV = "AOSR_MYPY_CACHE_DIR"
TYPED_CONTROL = REPO / "governance" / "fixtures" / "type-guard" / "control"


class CachedTree:
    """型別警衛控制樣本的副本（補上它故意缺的那個回傳標註，變成乾淨的樹），加一個留得下來的快取目錄；
    記下每次叫 mypy 用哪個快取、回幾。"""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = tmp_path / "tree"
        shutil.copytree(TYPED_CONTROL, self.root)
        sample = self.root / "sample_module.py"
        planted = "def summarise(rows: list[str]):"
        text = sample.read_text(encoding="utf-8")
        assert text.count(planted) == 1
        sample.write_text(text.replace(planted, planted[:-1] + " -> int:"), encoding="utf-8")
        self.cache = tmp_path / "kept-cache"
        self.calls: list[tuple[Path, int]] = []
        monkeypatch.setenv(CACHE_ENV, str(self.cache))
        real = subprocess.run

        def spy(argv: list[str], cwd: Path, capture_output: bool, text: bool, timeout: int) -> subprocess.CompletedProcess[str]:
            proc = real(argv, cwd=cwd, capture_output=capture_output, text=text, timeout=timeout)
            self.calls.append((Path(argv[argv.index("--cache-dir") + 1]), proc.returncode))
            return proc

        monkeypatch.setattr(subprocess, "run", spy)

    def check(self) -> list[str]:
        """跑一次型別警衛；回傳違規，``calls`` 只留這一次的。"""
        self.calls.clear()
        return type_guard.check(self.root, sorted(path for path in self.root.rglob("*") if path.is_file()))

    def break_types(self) -> None:
        path = self.root / "sample_module.py"
        path.write_text(path.read_text(encoding="utf-8") + "\n\nWRONG: int = 'not a number'\n", encoding="utf-8")


def test_first_run_is_cold_and_keeps_its_cache_for_the_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    assert tree.calls == [(tree.cache, 0)] and list(tree.cache.iterdir())


def test_first_run_that_finds_an_error_is_already_the_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """快取目錄是空的時候，那一次本來就是從頭跑：紅就是紅，不必再跑第二次。"""
    tree = CachedTree(tmp_path, monkeypatch)
    tree.break_types()
    assert len(tree.check()) == 1 and tree.calls == [(tree.cache, 1)]


def test_a_kept_cache_survives_fresh_mtimes_and_still_answers_clean_in_one_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """雲端每次簽出，檔案內容一樣、時間全是新的；快取照樣用得上，不必重跑第二次。"""
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    for path in tree.root.rglob("*"):
        os.utime(path, (2_000_000_000, 2_000_000_000))
    assert tree.check() == [] and tree.calls == [(tree.cache, 0)]


def test_a_type_error_is_red_with_a_kept_cache_and_judged_by_a_run_without_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """快取不准把錯吞掉；判紅的那一次是不用快取、從頭跑的那一次。"""
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    tree.break_types()
    hits = tree.check()
    assert len(hits) == 1 and "[assignment]" in hits[0]
    assert [code for _, code in tree.calls] == [1, 1]
    assert tree.calls[0][0] == tree.cache != tree.calls[1][0] and not tree.calls[1][0].exists()


@pytest.mark.parametrize("wrong", [False, True], ids=["乾淨的樹", "有錯的樹"])
def test_a_damaged_cache_never_changes_the_verdict(wrong: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """還原到壞掉的快取（每個檔都被截斷塗改）：乾淨的照樣乾淨、有錯的照樣紅，不回 2 也不漏放。"""
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    damaged = [path for path in tree.cache.rglob("*") if path.is_file()]
    assert damaged
    for path in damaged:
        path.write_bytes(b"broken" * 40)
    if wrong:
        tree.break_types()
    hits = tree.check()
    assert (len(hits) == 1 and "[assignment]" in hits[0]) if wrong else hits == []


def test_a_cached_run_that_lies_red_or_hangs_is_judged_again_without_the_cache(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """用快取那一次回紅、自己崩掉或跑超過看門狗，都不算數：從頭跑的那一次說了算。"""
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    honest = subprocess.run
    for outcome in (1, 2, -11, None):
        def lying(argv: list[str], cwd: Path, capture_output: bool, text: bool, timeout: int,
                  outcome: int | None = outcome) -> subprocess.CompletedProcess[str]:
            if str(tree.cache) in argv:
                if outcome is None:
                    raise subprocess.TimeoutExpired(argv, timeout)
                return subprocess.CompletedProcess(argv, outcome, "x.py:1: error: made up  [assignment]\n", "")
            return honest(argv, cwd=cwd, capture_output=capture_output, text=text, timeout=timeout)

        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", lying)
            assert tree.check() == [] and len(tree.calls) == 1 and tree.calls[0][0] != tree.cache


@pytest.mark.parametrize("where", ["relative/cache", "{root}/.mypy_cache"], ids=["相對路徑", "被掃的樹裡面"])
def test_a_kept_cache_must_live_outside_the_scanned_tree(where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = CachedTree(tmp_path, monkeypatch)
    monkeypatch.setenv(CACHE_ENV, where.format(root=tree.root))
    with pytest.raises(ToolBroken, match=CACHE_ENV):
        tree.check()
    assert tree.calls == []
