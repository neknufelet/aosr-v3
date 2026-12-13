"""共用檢查外殼遇到未預期的例外時，回報工具自壞並保留追蹤訊息。"""
from pathlib import Path
from typing import NoReturn

import pytest

from governance import exit_codes


def _crash_check(root: Path, files: list[Path]) -> NoReturn:
    raise KeyError("missing card field")


def _crash_targets(root: Path, files: list[Path]) -> NoReturn:
    raise TypeError("invalid target")


@pytest.mark.parametrize("list_only", [False, True], ids=["check", "list-files"])
def test_callback_crash_returns_tool_broken(
    list_only: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(exit_codes, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(exit_codes, "enumerate_files", lambda root: [root / "card.toml"])
    argv = ["--scan-root", str(tmp_path)]
    if list_only:
        argv.append("--list-files")

    assert exit_codes.run(_crash_check, argv, targets=_crash_targets) == exit_codes.TOOL_BROKEN
    captured = capsys.readouterr()
    assert "Traceback (most recent call last):" in captured.err
    assert "FAIL(1)" not in captured.err
    if list_only:
        assert captured.out == ""
        assert "FAIL(2) 工具自壞：未預期的例外 TypeError：invalid target" in captured.err
    else:
        assert captured.out == f"scan_root={tmp_path} files=1 hits=0\n"
        assert "FAIL(2) 工具自壞：未預期的例外 KeyError：'missing card field'" in captured.err


def test_enumeration_crash_reports_zero_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def crash(root: Path) -> NoReturn:
        raise RecursionError("cannot enumerate")

    monkeypatch.setattr(exit_codes, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(exit_codes, "enumerate_files", crash)

    assert exit_codes.run(_crash_check, ["--scan-root", str(tmp_path)]) == exit_codes.TOOL_BROKEN
    captured = capsys.readouterr()
    assert captured.out == f"scan_root={tmp_path} files=0 hits=0\n"
    assert "FAIL(2) 工具自壞：未預期的例外 RecursionError：cannot enumerate" in captured.err
    assert "Traceback (most recent call last):" in captured.err
