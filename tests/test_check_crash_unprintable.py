"""檢查例外的訊息無法轉成文字時，共用外殼仍以工具自壞結束。"""
import subprocess
import sys
from pathlib import Path


def test_unprintable_exception_exits_with_tool_broken(tmp_path: Path) -> None:
    script = """
import sys
from pathlib import Path

from governance import exit_codes


class UnprintableKey:
    def __repr__(self):
        raise ValueError("cannot render key")


def crash(root, files):
    return {}[UnprintableKey()]


exit_codes.repo_root = Path.cwd
exit_codes.enumerate_files = lambda root: []
raise SystemExit(exit_codes.run(crash, ["--scan-root", sys.argv[1]]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=tmp_path,
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10,
    )

    assert result.returncode == 2, result.stderr
    assert "FAIL(2) 工具自壞：未預期的例外 KeyError：例外訊息無法轉成文字" in result.stderr
    assert "Traceback (most recent call last):" in result.stderr
    assert "in crash" in result.stderr
    assert "KeyError: <exception str() failed>" in result.stderr
