"""#1093 網頁開第三階段梯度搜尋的後端：准用清單、開服務那一層與包一層的執行入口。

開服務那一層一律換成假的（只記下被叫了什麼），搜尋命令列不真的跑；真跑一次在 ``slow_gui_gradient_direct.py``（本機驗收）。包一層的執行入口（``gradient_exec``）用真的子行程考：離開碼、轉一次訊號。
"""
from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from aosr.gradient import folder_files
from aosr.gui import gradient_exec
from aosr.gui.gradient_jobs import START_LOCK, LaunchFailed, SystemdLauncher
from aosr.gui.gradient_plan import GradientRequest, PlanRefused
from aosr.gui.zone_result import OriginalWalls
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._fake_launcher import FakeLauncher
from tests.engine._gradient_gui_cases import NAME, _jobs, _scheme

# ---- 准用清單 ----


def test_a_catalog_surface_is_not_a_search_candidate_on_either_side(tmp_path: Path) -> None:
    """逐塊審主線第五步 Astra 5b 5-08：03 的准用清單收內建型錄表面（門、窗、石膏板牆這類原有表面），候選判決說可以用，
    正式開跑卻說材料庫沒有這個代號。照協調方決定：型錄表面不當最佳化候選，兩邊都照「不是候選」對齊——
    03 當場標紅講白話理由，開跑也擋。"""
    from aosr.gui.zone_limits import zone_limits
    from tests.engine.test_gui_zone_limits import _cut, _design, _lines, _scheme

    catalog_id = "gypsum_double_13mm_stud"
    document = _cut(None)
    design = _design(zones={"x0": {"z1": {"mode": "search", "allowed": ["none", catalog_id]}, "auto1": {"mode": "search"}}})
    scheme = _scheme(document)
    (tmp_path / "schemes").mkdir()
    (tmp_path / "designs").mkdir()
    (tmp_path / "schemes" / "room109.json").write_text(scheme.model_dump_json())
    (tmp_path / "designs" / "room109.json").write_text(design.model_dump_json())
    jobs = _jobs(tmp_path, FakeLauncher())
    targets = jobs.depth_targets()
    page = zone_limits(document, design.model_dump(mode="json"), depth_targets=lambda: targets, include_candidate_rows=True)
    rows = cast(dict[str, dict[str, dict[str, object]]], page["candidates"])["x0"]["z1"]
    assert catalog_id not in cast(list[str], rows["allowed"]), rows
    red = [line for line in _lines(page, "x0", "z1") if line["level"] == "red"]
    assert red and any(catalog_id in line["text"] or "石膏板" in line["text"] for line in red), _lines(page, "x0", "z1")
    with pytest.raises(PlanRefused):
        jobs.plan(scheme, design, GradientRequest(), pair=False)


# ---- 開服務逾時 ----

@pytest.mark.parametrize(("service_active", "expected"), [(True, "running"), (None, "unknown")],
                         ids=["active", "both-unreadable"])
def test_launch_timeout_checks_the_service_even_if_exit_is_unreadable(
        service_active: bool | None, expected: str, caplog: pytest.LogCaptureFixture) -> None:
    def has_exit() -> bool:
        raise OSError("讀不到 exit.json")

    def is_active() -> bool:
        if service_active is None:
            raise OSError("查不到服務狀態")
        return service_active

    result = gradient_exec.classify_launch_error(
        subprocess.TimeoutExpired(cmd="systemd-run", timeout=30), has_exit=has_exit, is_active=is_active,
    )
    assert result == expected
    errors = [record.exc_info[1] for record in caplog.records if record.exc_info]
    assert any("讀不到 exit.json" in str(error) for error in errors)
    if service_active is None:
        assert any("查不到服務狀態" in str(error) for error in errors)


# ---- 開服務那一層 ----

class _Runs:
    def __init__(self, *, code: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.commands: list[list[str]] = []
        self.answer = (code, stdout, stderr)

    def __call__(self, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(command))
        code, stdout, stderr = self.answer
        return subprocess.CompletedProcess(list(command), code, stdout, stderr)


def test_systemd_launcher_command_line() -> None:
    """抓用了 --scope、沒有記憶體上限、OOM 會連坐、停止送給整組、服務沒自己卸掉、環境與工作目錄沒帶過去。"""
    runs = _Runs()
    launcher = SystemdLauncher(run=runs)
    launcher.launch("aosr-gradient-x-0", ["python", "-m", "aosr.gui.gradient_exec"], env={"B": "2", "A": "1"},
                    cwd=Path("/repo"))
    assert runs.commands == [["systemd-run", "--user", "--unit=aosr-gradient-x-0", "--collect", "--quiet",
                              "-p", "MemoryMax=32G", "-p", "OOMPolicy=continue", "-p", "KillMode=mixed",
                              "--working-directory=/repo", "--setenv=A=1", "--setenv=B=2",
                              "--", "python", "-m", "aosr.gui.gradient_exec"]]
    runs.answer = (0, "activating\n", "")
    assert launcher.is_active("u")
    runs.answer = (3, "inactive\n", "")
    assert not launcher.is_active("u")
    runs.answer = (4, "inactive\n", "")
    assert not launcher.is_active("never-started")
    runs.answer = (1, "", "Failed to connect to bus")
    with pytest.raises(LaunchFailed, match="查不到服務"):
        launcher.is_active("u")
    runs.answer = (0, "aosr-gradient-a-0.service loaded active running x\naosr-gradient-b-1.service loaded activating start y\n", "")
    assert launcher.active_units() == {"aosr-gradient-a-0", "aosr-gradient-b-1"}
    assert runs.commands[-1] == ["systemctl", "--user", "list-units", "--plain", "--no-legend",
                                 "--state=active,activating,deactivating,reloading", "aosr-gradient-*", "aosr-search-*"]
    runs.answer = (1, "", "Failed to connect to bus")
    with pytest.raises(LaunchFailed, match="查不到現在有哪些服務"):
        launcher.active_units()
    runs.answer = (0, "", "")
    launcher.stop("u")
    assert runs.commands[-1] == ["systemctl", "--user", "stop", "--no-block", "u"]
    runs.answer = (1, "", "Failed to connect to bus")
    with pytest.raises(LaunchFailed, match="Failed to connect to bus"):
        launcher.launch("u", ["x"], env={}, cwd=Path("/"))


def test_systemd_launcher_start_lock_is_exclusive(tmp_path: Path) -> None:
    """抓開跑鎖沒真的鎖住（另一個網頁行程照樣拿得到）、鎖放在各自的資料夾而不是使用者的執行期資料夾、資料夾不在時沒說清楚。"""
    assert SystemdLauncher().lock_dir == Path("/run/user") / str(os.getuid())
    with SystemdLauncher(lock_dir=tmp_path).starting(), (tmp_path / START_LOCK).open("a") as other:
        with pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with SystemdLauncher(lock_dir=tmp_path).starting():
        pass
    with pytest.raises(LaunchFailed, match="開跑鎖開不了"), SystemdLauncher(lock_dir=tmp_path / "absent").starting():
        pass


# ---- 包一層的執行入口（真的子行程） ----

CHILD = """
import signal, sys, time, pathlib
count = pathlib.Path(sys.argv[1])
def handle(signum, frame):
    count.write_text(str(int(count.read_text() or 0) + 1))
    time.sleep(0.3)
    raise SystemExit(3)
signal.signal(signal.SIGTERM, handle)
count.write_text("0")
pathlib.Path(sys.argv[2]).write_text("ready")
print("child says hi", flush=True)
time.sleep(60)
"""


def _wrapper(tmp_path: Path, command: list[str]) -> subprocess.Popen[bytes]:
    env = forward_cpu_pins(child_process_env())
    return subprocess.Popen([sys.executable, "-m", "aosr.gui.gradient_exec", str(tmp_path / "exit.json"),
                             str(tmp_path / "step.log"), "--", *command], env=env, cwd=tmp_path)


def _exit(tmp_path: Path) -> gradient_exec.StepExit:
    return gradient_exec.StepExit.model_validate_json((tmp_path / "exit.json").read_text())


def test_wrapper_records_exit_code_and_output(tmp_path: Path) -> None:
    process = _wrapper(tmp_path, [sys.executable, "-c", "print('hello'); raise SystemExit(7)"])
    assert process.wait(timeout=60) == 0
    assert _exit(tmp_path).exit_code == 7 and "hello" in (tmp_path / "step.log").read_text()


def test_wrapper_forwards_sigterm_once_and_waits_for_the_child(tmp_path: Path) -> None:
    """抓包一層收到停止就自己先走（沒留離開碼）、沒轉給子行程，或轉了兩次。"""
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")
    process = _wrapper(tmp_path, [sys.executable, str(script), str(tmp_path / "count"), str(tmp_path / "ready")])
    deadline = time.monotonic() + 60
    while not (tmp_path / "ready").exists():
        assert time.monotonic() < deadline and process.poll() is None
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    time.sleep(0.1)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=60) == 0
    record = _exit(tmp_path)
    assert record.exit_code == 3 and record.signals == (signal.SIGTERM, signal.SIGTERM)
    assert (tmp_path / "count").read_text() == "1"


def test_wrapper_records_a_command_that_cannot_start(tmp_path: Path) -> None:
    process = _wrapper(tmp_path, [str(tmp_path / "missing-program")])
    assert process.wait(timeout=60) == 1
    record = _exit(tmp_path)
    assert record.exit_code is None and record.error is not None and "FileNotFoundError" in record.error


# ---- 網址與網頁行程 ----


def test_web_process_never_imports_jax(tmp_path: Path) -> None:
    """抓網頁行程（含這一段的模組）把 JAX 拉進來：哪天誤叫一個陣列運算就會在網頁行程裡佔走顯卡記憶體。"""
    code = ("import sys; import aosr.gui.app, aosr.gui.gradient_jobs, aosr.gui.gradient_exec; "
            "raise SystemExit(1 if 'jax' in sys.modules else 0)")
    env = forward_cpu_pins(child_process_env())
    env["TMPDIR"] = str(tmp_path)
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr


def test_folder_files_are_the_ones_the_search_writes() -> None:
    """抓資料夾裡的檔名被改掉：網頁與搜尋共用 ``folder_files`` 這一份，改了名字，磁碟上已有的跑就讀不到。"""
    assert (folder_files.STATUS_FILE, folder_files.STOP_FILE, folder_files.PROJECT_FILE, folder_files.ENDPOINT_FILE,
            folder_files.EXPORTED_SCHEME_FILE) == ("status.json", "stop", "project.json", "endpoint.json", "scheme-endpoint.json")
    assert set(folder_files.GradientStatus.model_fields) >= {"state"}


def test_original_scheme_is_read_under_the_scheme_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scheme = _scheme()
    path = tmp_path / "schemes" / f"{NAME}.json"
    path.parent.mkdir()
    path.write_text(scheme.model_dump_json())
    jobs = _jobs(tmp_path, FakeLauncher())
    lock = threading.Lock()
    jobs.scheme_lock = lock
    read = Path.read_bytes

    def checked(path: Path) -> bytes:
        assert lock.locked(), "讀原方案檔時應持有方案鎖"
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", checked)
    assert scheme.scene.surface_zones_by_wall is not None
    assert jobs._read_original(NAME) == OriginalWalls(NAME, scheme.scene.room_m, scheme.scene.surface_zones_by_wall)


# ---- 開服務那一層逾時怎麼判（#1751 G3；原 test_gui_gradient_jobs_launch_edges） ----


def test_the_classifier_calls_the_exit_probe_twice_and_reports_unknown() -> None:
    """同一條規矩直接考分類器：第一次回 False、第二次丟 OSError，沒有啟動證據又有查詢失敗＝unknown。"""
    seen: list[int] = []

    def has_exit() -> bool:
        seen.append(1)
        if len(seen) == 1:
            return False
        raise OSError("exit.json 讀不到")

    verdict = gradient_exec.classify_launch_error(
        subprocess.TimeoutExpired(cmd="systemd-run", timeout=30), is_active=lambda: False, has_exit=has_exit,
    )
    assert verdict == "unknown" and seen == [1, 1]
