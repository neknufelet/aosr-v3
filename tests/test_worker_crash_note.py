"""工人整個死掉時印的那幾行（`tests/_worker_crash.py`）：挑得出死因、讀不到照講、主控那一支鉤子只在死掉時記、自己出錯不往外丟。
真的掛上 xdist 的那一半在 PR 裡用故意砍工人的暫時考卷驗過（這裡沒有開工人的考卷）。"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests import _worker_crash as worker_crash

OOM_LOG = """[Thu Dec  4 10:10:20 2026] systemd-journald[300]: Data hash table full
[Thu Dec  4 10:10:21 2026] python invoked oom-killer: gfp_mask=0x140cca(GFP_HIGHUSER_MOVABLE|__GFP_COMP), order=0
[Thu Dec  4 10:10:21 2026] Out of memory: Killed process 4242 (python) total-vm:9000000kB, anon-rss:5000000kB
[Thu Dec  4 10:10:21 2026] eth0: link up"""


def test_kill_lines_keep_only_the_kill_and_crash_lines() -> None:
    found = worker_crash.kill_lines(OOM_LOG)
    assert [line.split("] ", 1)[1] for line in found] == [
        "python invoked oom-killer: gfp_mask=0x140cca(GFP_HIGHUSER_MOVABLE|__GFP_COMP), order=0",
        "Out of memory: Killed process 4242 (python) total-vm:9000000kB, anon-rss:5000000kB"]
    assert worker_crash.kill_lines("[1.0] chrome[77]: segfault at 0 ip 0 sp 0 error 4") == [
        "[1.0] chrome[77]: segfault at 0 ip 0 sp 0 error 4"]
    assert worker_crash.kill_lines("[1.0] eth0: link up") == []


def test_crash_note_names_the_worker_and_the_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_crash, "kernel_log", lambda: ("sudo -n dmesg -T", OOM_LOG))
    monkeypatch.setattr(worker_crash, "memory_lines", lambda: ["記憶體：假的"])
    note = worker_crash.crash_note("gw0")
    assert note[0].startswith("工人 gw0 整個死掉（") and note[0].endswith("）：死後當下的記憶體與系統紀錄")
    assert note[1] == "工人的離開碼拿不到（行程還沒收回，或不是本機子程序）"
    assert note[2] == "記憶體：假的"
    assert note[3] == "系統紀錄（sudo -n dmesg -T）裡跟砍行程、崩潰有關的最後 2 行："
    assert "Killed process 4242" in note[-1]


def test_crash_note_says_so_when_the_kernel_log_is_unreadable_or_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_crash, "memory_lines", lambda: [])
    monkeypatch.setattr(worker_crash, "kernel_log", lambda: ("", ""))
    assert "系統紀錄讀不到" in worker_crash.crash_note("gw1")[-1]
    monkeypatch.setattr(worker_crash, "kernel_log", lambda: ("dmesg -T", "[1.0] eth0: link up"))
    assert worker_crash.crash_note("gw1")[-1] == "系統紀錄（dmesg -T）裡沒有砍行程、記憶體不夠或崩潰的紀錄"


def test_exit_line_names_the_signal() -> None:
    assert worker_crash.exit_line(-9) == "工人被訊號 9（SIGKILL）砍掉"
    assert worker_crash.exit_line(-11) == "工人被訊號 11（SIGSEGV）砍掉"
    assert worker_crash.exit_line(-200) == "工人被訊號 200（不認得的訊號）砍掉"
    assert worker_crash.exit_line(1) == "工人自己結束，離開碼 1"


def test_memory_lines_sum_resident_memory_by_process_name(tmp_path: Path) -> None:
    (tmp_path / "meminfo").write_text("MemTotal:       16777216 kB\nMemAvailable:    1048576 kB\nSwapFree:              0 kB\n")
    for pid, name, rss in (("10", "python", 2097152), ("11", "python", 1048576), ("12", "chrome", 524288), ("13", "kthreadd", None)):
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "status").write_text(f"Name:\t{name}\n" + (f"VmRSS:\t{rss} kB\n" if rss else ""))
    assert worker_crash.memory_lines(tmp_path) == [
        "記憶體：共 16.0 GB，還可用 1.0 GB，置換區還剩 0.0 GB",
        "  python：2 個，共 3.00 GB",
        "  chrome：1 個，共 0.50 GB"]
    assert worker_crash.memory_lines(tmp_path / "missing") == ["記憶體讀不到（沒有 /proc/meminfo）"]


def test_the_controller_hook_records_a_crash_but_not_a_normal_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    import tests.conftest as conftest

    monkeypatch.setattr(conftest, "_CRASH_NOTES", [])
    monkeypatch.setattr(worker_crash, "crash_note", lambda worker, returncode: [f"死了 {worker} {returncode}"])

    class Popen:
        def wait(self, timeout: float) -> int:
            assert timeout == 2
            return -9

    class Io:
        popen = Popen()

    class Gateway:
        id = "gw3"
        _io = Io()

    class Node:
        gateway = Gateway()

    conftest.pytest_testnodedown(Node(), None)
    assert conftest._CRASH_NOTES == []
    conftest.pytest_testnodedown(Node(), "Not properly terminated")
    assert conftest._CRASH_NOTES == ["死了 gw3 -9"]


def test_the_controller_hook_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """鉤子丟錯會讓 xdist 換工人那一段變成整跑的內部錯誤：拿不到離開碼、診斷自己壞掉都只記一行。"""
    import tests.conftest as conftest

    def broken(worker: str, returncode: int | None) -> list[str]:
        raise ValueError(f"壞了 {worker} {returncode}")

    monkeypatch.setattr(conftest, "_CRASH_NOTES", [])
    monkeypatch.setattr(worker_crash, "crash_note", broken)

    class Popen:
        def wait(self, timeout: float) -> int:
            raise subprocess.TimeoutExpired("python", timeout)

    class Io:
        popen = Popen()

    class Gateway:
        id = "gw4"
        _io = Io()

    class Node:
        gateway = Gateway()

    conftest.pytest_testnodedown(Node(), "Not properly terminated")
    assert conftest._CRASH_NOTES == ["工人 gw4 整個死掉；記死因的診斷本身失敗：ValueError('壞了 gw4 None')"]


def test_kernel_log_falls_back_in_order_and_survives_missing_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[tuple[str, ...]] = []

    def run(command: tuple[str, ...], **options: object) -> subprocess.CompletedProcess[str]:
        tried.append(command)
        assert options["errors"] == "replace" and options["stdin"] == subprocess.DEVNULL
        if command[0] == "sudo":
            return subprocess.CompletedProcess(command, 1, "", "sudo: a password is required")
        if command[0] == "dmesg":
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, 0, "kernel: Out of memory: Killed process 1 (python)", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert worker_crash.kernel_log() == ("journalctl -k --no-pager -n 2000", "kernel: Out of memory: Killed process 1 (python)")
    assert [command[0] for command in tried] == ["sudo", "dmesg", "journalctl"]
    tried.clear()

    def empty(command: tuple[str, ...], **options: object) -> subprocess.CompletedProcess[str]:
        tried.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", empty)
    assert worker_crash.kernel_log() == ("", "")
    assert len(tried) == 3
