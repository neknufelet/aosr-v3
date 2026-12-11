"""#1751 G1：開跑逾時、服務不在、離開碼檔又讀不到時判不出來——只回白話錯誤，不寫也不覆寫離開碼檔。

這一題從 test_gui_gradient_jobs.py 原樣搬過來（舊檔回到行數上限內）；共用的夾具與小工具直接從舊檔拿。
"""
from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from aosr.gui import gradient_exec
from aosr.gui.gradient_jobs import LaunchFailed
from aosr.gui.gradient_plan import GradientRequest
from tests.engine._fake_launcher import FakeLauncher
from tests.engine.test_gui_gradient_jobs import NAME, _data, _jobs


@pytest.mark.parametrize("already_written", [False, True], ids=["nothing-there", "already-there"])
def test_launch_timeout_that_cannot_be_judged_leaves_the_exit_record_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, already_written: bool) -> None:
    """#1751 G1：開跑逾時、服務不在（``is_active()`` 回 False）、離開碼檔又讀不到（``has_exit()`` 丟 OSError）時判不出來，
    只回白話錯誤——不准寫、也不准覆寫第 0 步的離開碼檔（包裝行程自己寫的那一份要留著）。退化成判 failed 就會蓋上去。"""
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()  # 逾時的開跑不會把服務放進 active：is_active() 回 False
    before = gradient_exec.StepExit(exit_code=0, error=None, finished_at=1.0).model_dump_json().encode()
    asked: list[Path] = []

    def timing_out(unit: str, argv: Sequence[str], *, env: dict[str, str], cwd: Path) -> None:
        raise subprocess.TimeoutExpired(cmd=list(argv), timeout=30)

    def unreadable(job_id: str, index: int) -> None:
        path = data_dir / "gradient" / job_id / "steps" / f"{index}.exit.json"
        asked.append(path)
        if already_written and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(before)  # 包裝行程已經寫好的那一份，這一格不准動它
        raise OSError("exit.json 讀不到")

    monkeypatch.setattr(launcher, "launch", timing_out)
    jobs = _jobs(data_dir, launcher)
    monkeypatch.setattr(jobs, "_exit", unreadable)
    with pytest.raises(LaunchFailed) as refused:
        jobs.start(NAME, GradientRequest())
    assert "逾時" in str(refused.value), str(refused.value)
    assert not launcher.active and asked, "這一格要走到：服務不在、離開碼檔讀不到"
    path, = set(asked)
    if already_written:
        assert path.read_bytes() == before, "判不出來時不准覆寫離開碼檔"
    else:
        assert not path.exists(), "判不出來時不准寫離開碼檔"


