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
    記下每次叫 mypy 時快取目錄裡有沒有舊東西（有就是接著快取跑，沒有就是從頭跑）、回幾。"""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = tmp_path / "tree"
        shutil.copytree(TYPED_CONTROL, self.root)
        sample = self.root / "sample_module.py"
        planted = "def summarise(rows: list[str]):"
        text = sample.read_text(encoding="utf-8")
        assert text.count(planted) == 1
        sample.write_text(text.replace(planted, planted[:-1] + " -> int:"), encoding="utf-8")
        self.cache = tmp_path / "kept-cache"
        self.calls: list[tuple[bool, int]] = []
        monkeypatch.setenv(CACHE_ENV, str(self.cache))
        # 第三方環境有一百多 MB，每題都算一遍摘要太慢；它有自己的兩題（下面 third_party 與 real_environment）。
        monkeypatch.setattr(type_guard, "_environment_sources", lambda: [])
        real = subprocess.run

        def spy(argv: list[str], cwd: Path, capture_output: bool, text: bool, timeout: int) -> subprocess.CompletedProcess[str]:
            warm = self.warm(argv)
            proc = real(argv, cwd=cwd, capture_output=capture_output, text=text, timeout=timeout)
            self.calls.append((warm, proc.returncode))
            return proc

        monkeypatch.setattr(subprocess, "run", spy)

    @staticmethod
    def warm(argv: list[str]) -> bool:
        cache = Path(argv[argv.index("--cache-dir") + 1])
        return cache.is_dir() and any(cache.iterdir())

    def stamp(self, when: float) -> None:
        """樹裡每個檔的時間都改成 ``when``。"""
        for path in self.root.rglob("*"):
            os.utime(path, (when, when))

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
    assert tree.calls == [(False, 0)] and list(tree.cache.iterdir())


def test_first_run_that_finds_an_error_is_already_the_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """快取目錄是空的時候，那一次本來就是從頭跑：紅就是紅，不必再跑第二次。"""
    tree = CachedTree(tmp_path, monkeypatch)
    tree.break_types()
    assert len(tree.check()) == 1 and tree.calls == [(False, 1)]


def test_a_kept_cache_survives_fresh_mtimes_and_still_answers_clean_in_one_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """雲端每次簽出，檔案內容一樣、時間全是新的；快取照樣用得上，不必重跑第二次。"""
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    tree.stamp(2_000_000_000)
    assert tree.check() == [] and tree.calls == [(True, 0)]


# 同一支檔改前改後：長度一樣、只有型別不同。``use.py`` 那份從頭到尾沒動，錯出在它身上。
USER = "from api import value\n\ncount: int = value\n"
SAME_LENGTH = {
    "單檔": ("extra.py", "VALUE: int = 123\n", 'VALUE: int = "x"\n', None),
    "跨檔": ("api.py", "value: int = 123\n", 'value: str = "a"\n', USER),
    "跨檔存根": ("api.pyi", "value: int\n", "value: str\n", USER),
}


@pytest.mark.parametrize("name,before,after,user", SAME_LENGTH.values(), ids=SAME_LENGTH)
def test_same_length_same_second_change_is_red_with_a_kept_cache(
        name: str, before: str, after: str, user: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """mypy 只看「整數秒＋位元組數」就當檔沒變；內容換了就不准接著舊快取跑，判決要跟從頭跑一樣。"""
    tree = CachedTree(tmp_path, monkeypatch)
    (tree.root / name).write_text(before, encoding="utf-8")
    if user is not None:
        (tree.root / "use.py").write_text(user, encoding="utf-8")
    tree.stamp(1_760_000_100.1)
    assert tree.check() == []
    assert len(before) == len(after)
    (tree.root / name).write_text(after, encoding="utf-8")
    tree.stamp(1_760_000_100.8)
    capsys.readouterr()
    hits = tree.check()
    assert len(hits) == 1 and "[assignment]" in hits[0] and tree.calls[-1] == (False, 1)
    assert name in capsys.readouterr().err, "丟開快取要說得出是哪一支檔"
    monkeypatch.delenv(CACHE_ENV)
    assert tree.check() == hits, "跟完全不用快取的那一跑同一個判決"


def test_the_same_tree_in_another_folder_still_compares_contents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """快取記的是相對路徑：整棵樹搬到別的資料夾，內容沒變照樣用得上，內容偷換了照樣認得出來。"""
    tree = CachedTree(tmp_path, monkeypatch)
    (tree.root / "extra.py").write_text("VALUE: int = 123\n", encoding="utf-8")
    tree.stamp(1_760_000_100)
    assert tree.check() == []
    tree.root = tree.root.rename(tmp_path / "moved")
    assert tree.check() == [] and tree.calls == [(True, 0)]
    (tree.root / "extra.py").write_text('VALUE: int = "x"\n', encoding="utf-8")
    tree.stamp(1_760_000_100)
    assert len(tree.check()) == 1 and tree.calls == [(False, 1)]


@pytest.mark.parametrize("manifest", [None, "{", "[]", "{}", '{"pyproject.toml": 3}', '{"pyproject.toml": []}'],
                         ids=["沒有", "解不開", "不是表", "空表", "列不是清單", "列少了格"])
def test_a_cache_without_a_readable_manifest_is_not_used(
        manifest: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    path = tree.cache / type_guard.CACHE_MANIFEST
    path.unlink()
    if manifest is not None:
        path.write_text(manifest, encoding="utf-8")
    assert tree.check() == [] and tree.calls == [(False, 0)]


def test_renaming_a_stub_to_a_module_with_the_same_bytes_drops_the_cache(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """位元組一字不差、只從存根檔改名成程式檔：空函式體在存根檔合法、在程式檔是錯；mypy 自己認不出來。"""
    tree = CachedTree(tmp_path, monkeypatch)
    (tree.root / "api.pyi").write_text("def value() -> int: ...\n", encoding="utf-8")
    assert tree.check() == []
    (tree.root / "api.pyi").rename(tree.root / "api.py")
    hits = tree.check()
    assert len(hits) == 1 and "[empty-body]" in hits[0]


def test_a_third_party_file_changed_in_place_drops_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """第三方套件的檔不在掃描面、但 mypy 照樣讀它：同長度同時間換了內容，一樣不准接著快取跑。"""
    tree = CachedTree(tmp_path, monkeypatch)
    outside = tmp_path / "package.pyi"
    monkeypatch.setattr(type_guard, "_environment_sources", lambda: [outside])
    for body, warm in (("a: int\n", False), ("a: int\n", True), ("a: str\n", False)):
        outside.write_text(body, encoding="utf-8")
        os.utime(outside, (1_760_000_100, 1_760_000_100))
        assert tree.check() == [] and tree.calls == [(warm, 0)]


def test_the_real_environment_list_reaches_the_packages_mypy_reads() -> None:
    """上一題把清單換掉了；真的那一份要看得到 mypy 自帶的標準庫存根檔，不然等於沒在核。"""
    assert any(path.name == "builtins.pyi" for path in type_guard._environment_sources())


@pytest.mark.parametrize("wrong", [False, True], ids=["乾淨的樹", "有錯的樹"])
@pytest.mark.parametrize("where", ["唯讀的空目錄", "唯讀的上層底下還沒有", "有東西但讀不到", "其實是一個檔"])
def test_an_unusable_cache_folder_falls_back_to_a_run_from_scratch(
        where: str, wrong: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """快取只是可有可無的加速：讀不到、寫不進都照樣從頭跑出真判決，並印出為什麼，不准回 2。"""
    tree = CachedTree(tmp_path, monkeypatch)
    if wrong:
        tree.break_types()
    locked = tree.cache
    if where == "其實是一個檔":
        locked.write_text("不是目錄", encoding="utf-8")
    else:
        locked.mkdir()
        if where == "有東西但讀不到":
            (locked / "leftover").write_text("上一跑的", encoding="utf-8")
        locked.chmod(0o000 if where == "有東西但讀不到" else 0o555)
    if where == "唯讀的上層底下還沒有":
        monkeypatch.setenv(CACHE_ENV, str(locked / "missing"))
    try:
        hits = tree.check()
    finally:
        locked.chmod(0o700)
    assert (len(hits) == 1 and "[assignment]" in hits[0]) if wrong else hits == []
    assert tree.calls == [(False, 1 if wrong else 0)]
    said = capsys.readouterr().err
    # 有錯的樹本來就不留快取，空目錄寫不寫得進去根本沒碰到，那一格沒有原因可印。
    assert "快取" in said or (wrong and where in ("唯讀的空目錄", "唯讀的上層底下還沒有"))


def test_a_read_only_cache_with_good_content_is_still_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    folders = [tree.cache, *(path for path in tree.cache.rglob("*") if path.is_dir())]
    for folder in folders:
        folder.chmod(0o555)
    try:
        assert tree.check() == [] and tree.calls == [(True, 0)]
    finally:
        for folder in folders:
            folder.chmod(0o700)


def test_a_type_error_is_red_with_a_kept_cache_and_judged_by_a_run_without_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """快取不准把錯吞掉；判紅的那一次是不用快取、從頭跑的那一次。"""
    tree = CachedTree(tmp_path, monkeypatch)
    assert tree.check() == []
    tree.break_types()
    hits = tree.check()
    assert len(hits) == 1 and "[assignment]" in hits[0]
    assert tree.calls == [(True, 1), (False, 1)]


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
            if tree.warm(argv):
                if outcome is None:
                    raise subprocess.TimeoutExpired(argv, timeout)
                return subprocess.CompletedProcess(argv, outcome, "x.py:1: error: made up  [assignment]\n", "")
            return honest(argv, cwd=cwd, capture_output=capture_output, text=text, timeout=timeout)

        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", lying)
            assert tree.check() == [] and tree.calls == [(False, 0)]


@pytest.mark.parametrize("where", ["relative/cache", "{root}/.mypy_cache"], ids=["相對路徑", "被掃的樹裡面"])
def test_a_kept_cache_must_live_outside_the_scanned_tree(where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = CachedTree(tmp_path, monkeypatch)
    monkeypatch.setenv(CACHE_ENV, where.format(root=tree.root))
    with pytest.raises(ToolBroken, match=CACHE_ENV):
        tree.check()
    assert tree.calls == []
