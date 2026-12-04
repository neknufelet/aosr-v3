"""#726：連送計算時，前一份算完的計算行程在開下一份前就收掉，伺服器底下不留殭屍。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.gui.jobs import JobManager
from aosr.gui.scheme_archive import SchemeArchive
from aosr.reporting import scheme_cli
from tests.engine._search_worker_cases import prepared_result

COMMIT = "a" * 40

# 替身計算：寫出結果檔就結束，沒有孫行程。
RUNNER = "import sys\nout = sys.argv[sys.argv.index('--out') + 1]\nopen(out, 'w').write('{}')\n"


def _zombie_children() -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if fields[0] == "Z" and int(fields[1]) == os.getpid():
            found.append(int(entry.name))
    return found


def _wait_exited(pid: int) -> None:
    # 等到行程已經結束、只剩殭屍（還沒被收）：/proc 狀態是 Z。
    for _ in range(500):
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return
        time.sleep(0.01)
    raise AssertionError("替身計算沒有結束")


def test_starting_next_run_reaps_previous_finished_run(tmp_path: Path) -> None:
    script = tmp_path / "runner.py"
    script.write_text(RUNNER)
    scheme = tmp_path / "scheme.json"
    scheme.write_text("{}")
    manager = JobManager(tmp_path, (sys.executable, str(script)), COMMIT, tmp_path / "capabilities.toml")
    first = manager.start(scheme)
    first_pid = int(str(first["pid"]))
    _wait_exited(first_pid)
    assert first_pid in _zombie_children()
    # 不查第一份，直接送第二份：開新計算前要把第一份結算並收屍。
    second = manager.start(scheme)
    try:
        assert first_pid not in _zombie_children()
        settled = manager.read_state(str(first["run_id"]))
        assert settled["status"] == "done" and settled["exit_code"] == 0
    finally:
        manager.processes[str(second["run_id"])].wait(timeout=10)
        manager.get(str(second["run_id"]))


def test_the_result_file_is_written_only_after_every_step_that_can_fail(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 審第二步第 1 組 2-20：計算入口寫出結果檔之後還有排名、印結果幾步；其中一步出錯、行程非零退出時，網頁有行程
    把手判失敗，網頁重開過（沒把手、收不到離開碼）卻只看結果檔在不在就判完成，同一筆兩種判法。結果檔要是最後一步，
    它在就表示每一步都做完了：後面出錯時不准已經寫出結果檔。"""
    result = prepared_result(tmp_path)
    scheme = tmp_path / "scheme"
    scheme.write_text(result.scheme.model_dump_json(), encoding="utf-8")
    out = tmp_path / "result"
    monkeypatch.setattr("aosr.reporting.pipeline.run_scheme", lambda *args, **kwargs: result)

    def broken(*args: object, **kwargs: object) -> object:
        raise ValueError("排名這一步出錯")

    monkeypatch.setattr("aosr.reporting.compare.compare_results", broken)
    with pytest.raises(ValueError, match="排名這一步出錯"):
        scheme_cli.main(["run", str(scheme), "--out", str(out), "--engine-commit", "test",
                         "--capabilities", str(config_path("capabilities.toml"))])
    assert not out.exists()


def test_the_result_file_is_not_written_when_saving_the_views_fails(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fable 審丙丁 L3（2-20 的另一半）：修前寫結果頁資料（``--views-out``）排在寫結果檔之後，它丟出 OSError 以外的錯、
    行程非零退出時，結果檔已經在了，網頁重開後照樣判完成。結果檔要排在它後面。組結果頁資料那幾步換成考卷的替身，
    不真的解聲壓場。"""
    result = prepared_result(tmp_path)
    scheme = tmp_path / "scheme"
    scheme.write_text(result.scheme.model_dump_json(), encoding="utf-8")
    out = tmp_path / "result"
    monkeypatch.setattr("aosr.reporting.pipeline.run_scheme", lambda *args, **kwargs: result)
    monkeypatch.setattr(scheme_cli, "_views_inputs", lambda *args, **kwargs: ({}, None))
    monkeypatch.setattr(scheme_cli, "_build_views", lambda *args, **kwargs: object())

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("結果頁資料寫到一半出錯")

    monkeypatch.setattr("aosr.reporting.run_views.save_views", broken)
    with pytest.raises(RuntimeError, match="結果頁資料寫到一半出錯"):
        scheme_cli.main(["run", str(scheme), "--out", str(out), "--views-out", str(tmp_path / "views"),
                         "--engine-commit", "test", "--capabilities", str(config_path("capabilities.toml"))])
    assert not out.exists()


def test_a_start_whose_first_state_write_fails_takes_the_process_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2-21：按計算，子行程已經開了，第一筆狀態檔卻寫不進去（磁碟滿）。修前請求回失敗，最近工作清單是空的、找不到停止，
    記憶體裡的行程把手卻一直擋著這一份的封存。寫不進去就把開了的行程收回來，不留把手。"""
    script = tmp_path / "sleep.py"
    script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    scheme = tmp_path / "schemes" / "X.json"
    scheme.parent.mkdir()
    scheme.write_text("{}", encoding="utf-8")
    manager = JobManager(tmp_path, (sys.executable, str(script)), COMMIT, tmp_path / "capabilities.toml")

    def full(*args: object) -> None:
        raise OSError("磁碟滿了")

    monkeypatch.setattr(manager, "_write", full)
    leftover = list(manager.processes.values())
    try:
        with pytest.raises(OSError, match="磁碟滿了"):
            manager.start(scheme)
        leftover = list(manager.processes.values())
        assert leftover == [] and manager.process_schemes == {}
        name = "X"
        assert SchemeArchive(manager).preview(name, []).paths == [f"schemes/{name}.json"]
    finally:
        for process in leftover:
            process.kill()
            process.wait(timeout=10)
