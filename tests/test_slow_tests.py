"""GCP 中考慢速考卷腳本的單元考卷（不上網、不碰真環境）。"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

import pytest

from governance.exit_codes import CLEAN, TOOL_BROKEN, VIOLATION, ToolBroken
from governance.status import slow_tests

TAIPEI = timezone(timedelta(hours=8))
FIXED_NOW = datetime(2026, 12, 14, 23, 10, tzinfo=TAIPEI)
FAKE_COMMIT = "a2b3b2173c0ffee0123456789abcdef012345678"
FAKE_SHORT = FAKE_COMMIT[:12]

CPU_FILE_A = "tests/engine/slow_material_gradient_cli.py"
CPU_FILE_B = "tests/engine/slow_six_category_search.py"
GPU_FILE_A = "tests/engine/slow_fem_gpu_fenics.py"
GPU_FILE_B = "tests/engine/slow_material_gradient_gpu.py"

SOLO_FILE = "tests/engine/slow_material_gradient_endpoint_cli.py"

NODE_A = f"{CPU_FILE_A}::test_rejects_other_physics_identity"
NODE_B = f"{CPU_FILE_B}::test_six_category_search_improves"


def _quiet_machine() -> slow_tests.MachineLoad:
    return slow_tests.MachineLoad(load_1min=0.5, other_pytest=0)


def _junit_xml(*cases: str) -> bytes:
    body = "".join(cases)
    return f'<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>{body}</testsuite></testsuites>'.encode("utf-8")


@dataclass
class FakeCall:
    argv: tuple[str, ...]
    cwd: Path | None
    env: dict[str, str] | None


class FakeSubprocess:
    """攔截所有子程序呼叫，依序回假輸出；絕不真的執行外部程式。"""

    def __init__(self, responses: Sequence[tuple[int, str, str]]) -> None:
        self._responses = list(responses)
        self.calls: list[FakeCall] = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        capture_output: bool = False,
        text: bool = False,
        timeout: int | None = None,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(FakeCall(tuple(argv), Path(cwd) if cwd is not None else None, dict(env) if env else None))
        if not self._responses:
            raise AssertionError(f"多出未預期的子程序呼叫：{list(argv)}")
        code, stdout, stderr = self._responses.pop(0)
        return subprocess.CompletedProcess(list(argv), code, stdout, stderr)


def test_select_cpu_slow_files_excludes_gpu_and_keeps_future_files() -> None:
    """排除兩支顯卡考卷與未來顯卡命名，並自動納入未來新增的非顯卡慢考卷。"""
    future_cpu = str(PurePosixPath("tests") / "engine" / "slow_future_room_case.py")
    future_gpu = str(PurePosixPath("tests") / "engine" / "slow_future_gpu_solver.py")
    discovered = [GPU_FILE_A, CPU_FILE_B, GPU_FILE_B, CPU_FILE_A, future_cpu, future_gpu]

    selected = slow_tests.select_cpu_slow_files(discovered)

    assert selected == (future_cpu, CPU_FILE_A, CPU_FILE_B)


def test_select_cpu_slow_files_rejects_empty_result() -> None:
    """過濾後一支都不剩就 ToolBroken（不能靜靜跑 0 題當綠）。"""
    with pytest.raises(ToolBroken):
        slow_tests.select_cpu_slow_files([GPU_FILE_A, GPU_FILE_B])


def test_parse_junit_maps_nodeids_and_deduplicates_teardown_error() -> None:
    """同一題本體失敗加清理錯誤只計一次失敗，並正確對回 pytest nodeid。"""
    xml = _junit_xml(
        '<testcase classname="tests.engine.slow_material_gradient_cli" '
        'name="test_rejects_other_physics_identity" time="12.5">'
        '<failure message="AssertionError: extra .stop-lock">trace line 1\ntrace line 2</failure></testcase>',
        '<testcase classname="tests.engine.slow_material_gradient_cli" '
        'name="test_rejects_other_physics_identity" time="0.2">'
        '<error message="teardown boom">teardown trace</error></testcase>',
        '<testcase classname="tests.engine.slow_six_category_search" '
        'name="test_six_category_search_improves" time="30.0"/>',
    )

    summary = slow_tests.parse_junit(xml, files=(CPU_FILE_A, CPU_FILE_B))

    assert summary.total == 2
    assert summary.passed == 1
    assert summary.skipped == 0
    assert len(summary.failures) == 1
    assert summary.failures[0].nodeid == NODE_A
    assert summary.failures[0].kind == "failure"
    assert "extra .stop-lock" in summary.failures[0].summary
    assert summary.file_stats[CPU_FILE_A].seconds == pytest.approx(12.7)
    assert summary.file_stats[CPU_FILE_B].passed == 1


def test_parse_junit_rejects_broken_or_empty_xml() -> None:
    """壞掉或空收據一律 ToolBroken。"""
    with pytest.raises(ToolBroken):
        slow_tests.parse_junit(b"<broken", files=(CPU_FILE_A,))
    with pytest.raises(ToolBroken):
        slow_tests.parse_junit(_junit_xml(), files=(CPU_FILE_A,))


def test_render_summary_includes_commit_counts_elapsed_and_failed_names() -> None:
    """摘要文字必須寫明提交號、過／紅題數、紅題名、總用時與收據路徑。"""
    xml = _junit_xml(
        '<testcase classname="tests.engine.slow_material_gradient_cli" '
        'name="test_rejects_other_physics_identity" time="12.0">'
        '<failure message="AssertionError: bad">detail</failure></testcase>',
        '<testcase classname="tests.engine.slow_six_category_search" '
        'name="test_six_category_search_improves" time="30.0"/>',
    )
    parsed = slow_tests.parse_junit(xml, files=(CPU_FILE_A, CPU_FILE_B))
    text = slow_tests.render_summary(
        parsed=parsed,
        commit=FAKE_COMMIT,
        ref="origin/main",
        workers=8,
        solo_files=(),
        machine=_quiet_machine(),
        elapsed_seconds=125.4,
        run_time=FIXED_NOW,
        junit_paths=(Path("junit.xml"),),
    )

    assert FAKE_COMMIT in text
    assert "過 1 題" in text
    assert "紅 1 題" in text
    assert NODE_A in text
    assert "125.4 秒" in text


def test_prepare_worktree_refuses_dirty_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """工作樹不乾淨時拒絕 checkout 目標提交，回 ToolBroken。"""
    fake = FakeSubprocess([
        (0, "true\n", ""),
        (0, " M AGENTS.md\n", ""),
    ])
    monkeypatch.setattr(subprocess, "run", fake)

    with pytest.raises(ToolBroken, match="工作樹不乾淨"):
        slow_tests.checkout_ref(
            worktree=tmp_path,
            ref="origin/main",
            fetch=True,
            timeout=10,
        )


def _recording_pytest(
    junit_bytes: bytes, exit_code: int, calls: list[FakeCall]
) -> slow_tests.PytestRunner:
    def _runner(argv: Sequence[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> int:
        calls.append(FakeCall(tuple(argv), cwd, dict(env)))
        junit_arg = next(arg for arg in argv if arg.startswith("--junitxml="))
        Path(junit_arg.split("=", 1)[1]).write_bytes(junit_bytes)
        log_path.write_text("done\n", encoding="utf-8")
        return exit_code

    return _runner


def test_run_exam_green_checks_out_ref_syncs_locked_and_writes_receipts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """全綠流程：checkout 指定參考、uv sync --locked（不帶 gpu）、帶 CPU 環境跑 pytest、留收據與摘要。"""
    worktree = tmp_path / "tree"
    worktree.mkdir()
    results_dir = tmp_path / "results"
    junit_bytes = _junit_xml(
        '<testcase classname="tests.engine.slow_six_category_search" '
        'name="test_six_category_search_improves" time="10.0"/>',
    )
    fake = FakeSubprocess([
        (0, "true\n", ""),
        (0, "", ""),
        (0, "", ""),
        (0, "", ""),
        (0, f"{FAKE_COMMIT}\n", ""),
        (0, "", ""),
        (0, f"{GPU_FILE_A}\n{CPU_FILE_B}\n", ""),
    ])
    monkeypatch.setattr(subprocess, "run", fake)
    pytest_calls: list[FakeCall] = []

    code = slow_tests.run_exam(
        worktree=worktree,
        ref="origin/batch/1214-05",
        results_dir=results_dir,
        workers=8,
        fetch=True,
        timeout=30,
        base_env={"PATH": "bin", "VIRTUAL_ENV": "other-venv"},
        now=FIXED_NOW,
        machine_probe=_quiet_machine,
        pytest_runner=_recording_pytest(junit_bytes, 0, pytest_calls),
    )

    assert code == CLEAN
    assert any(c.argv == ("git", "fetch", "origin", "batch/1214-05", "status") for c in fake.calls)
    assert any(c.argv == ("git", "checkout", "--detach", "origin/batch/1214-05") for c in fake.calls)
    sync_call = next(c for c in fake.calls if c.argv[:2] == ("uv", "sync"))
    assert "--locked" in sync_call.argv and "gpu" not in " ".join(sync_call.argv)
    assert sync_call.env is not None and "VIRTUAL_ENV" not in sync_call.env
    pcall = pytest_calls[0]
    assert pcall.argv[:6] == ("uv", "run", "--locked", "pytest", "-n", "8")
    assert CPU_FILE_B in pcall.argv and GPU_FILE_A not in pcall.argv
    assert pcall.env is not None and pcall.env["JAX_PLATFORMS"] == "cpu"
    assert pcall.env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false" and "VIRTUAL_ENV" not in pcall.env
    assert not any(c.argv[0] == "gh" for c in fake.calls)
    run_dir = next(results_dir.iterdir())
    assert run_dir.name == f"2026-12-14_2310_{FAKE_SHORT}" and (run_dir / "junit.xml").is_file()
    assert "全綠" in (run_dir / "summary.txt").read_text(encoding="utf-8")
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["commit"] == FAKE_COMMIT and saved["passed"] == 1 and saved["failed"] == 0


def test_run_exam_red_returns_violation_and_lists_failed_tests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """有紅題時回 VIOLATION(1)、摘要列出紅題、且不開票。"""
    worktree = tmp_path / "tree"
    worktree.mkdir()
    results_dir = tmp_path / "results"
    junit_bytes = _junit_xml(
        '<testcase classname="tests.engine.slow_material_gradient_cli" '
        'name="test_rejects_other_physics_identity" time="12.0">'
        '<failure message="AssertionError: bad">boom</failure></testcase>',
    )

    fake = FakeSubprocess([
        (0, "true\n", ""),  # rev-parse --is-inside-work-tree
        (0, "", ""),  # git status --porcelain
        (0, f"{FAKE_COMMIT}\n", ""),  # rev-parse --verify commit
        (0, f"{FAKE_COMMIT}\n", ""),  # rev-parse --verify origin/status
        (0, "", ""),  # git checkout --detach <commit>
        (0, f"{FAKE_COMMIT}\n", ""),  # git rev-parse HEAD
        (0, "", ""),  # uv sync --locked
        (0, f"{CPU_FILE_A}\n", ""),  # git ls-files
    ])
    monkeypatch.setattr(subprocess, "run", fake)

    def fake_pytest(argv: Sequence[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> int:
        junit_arg = next(arg for arg in argv if arg.startswith("--junitxml="))
        Path(junit_arg.split("=", 1)[1]).write_bytes(junit_bytes)
        log_path.write_text("1 failed\n", encoding="utf-8")
        return 1

    code = slow_tests.run_exam(
        worktree=worktree,
        ref=FAKE_COMMIT,
        results_dir=results_dir,
        workers=4,
        fetch=True,
        timeout=30,
        base_env={"PATH": "bin"},
        now=FIXED_NOW,
        machine_probe=_quiet_machine,
        pytest_runner=fake_pytest,
    )

    assert code == VIOLATION
    assert not any(c.argv[0] == "gh" for c in fake.calls)
    run_dir = next(results_dir.iterdir())
    summary_text = (run_dir / "summary.txt").read_text(encoding="utf-8")
    assert NODE_A in summary_text
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["failed"] == 1
    assert saved["failures"][0]["nodeid"] == NODE_A


def test_run_exam_rejects_nonzero_exit_without_recorded_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """pytest 非零離開卻沒任何失敗題記在 JUnit 時回 ToolBroken(2)。"""
    worktree = tmp_path / "tree"
    worktree.mkdir()
    results_dir = tmp_path / "results"
    junit_bytes = _junit_xml(
        '<testcase classname="tests.engine.slow_six_category_search" '
        'name="test_six_category_search_improves" time="1.0"/>',
    )

    fake = FakeSubprocess([
        (0, "true\n", ""),
        (0, "", ""),
        (0, "", ""),
        (0, f"{FAKE_COMMIT}\n", ""),
        (0, "", ""),
        (0, f"{CPU_FILE_B}\n", ""),
    ])
    monkeypatch.setattr(subprocess, "run", fake)

    def fake_pytest(argv: Sequence[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> int:
        junit_arg = next(arg for arg in argv if arg.startswith("--junitxml="))
        Path(junit_arg.split("=", 1)[1]).write_bytes(junit_bytes)
        log_path.write_text("internal error\n", encoding="utf-8")
        return 3

    with pytest.raises(ToolBroken):
        slow_tests.run_exam(
            worktree=worktree,
            ref="origin/main",
            results_dir=results_dir,
            workers=4,
            fetch=False,
            timeout=30,
            base_env={"PATH": "bin"},
            now=FIXED_NOW,
            machine_probe=_quiet_machine,
            pytest_runner=fake_pytest,
        )


def test_main_maps_tool_broken_to_exit_code_two(monkeypatch: pytest.MonkeyPatch) -> None:
    """入口把 ToolBroken 翻成離開碼 2。"""

    def boom(**kwargs: object) -> int:
        raise ToolBroken("假的工具壞掉")

    monkeypatch.setattr(slow_tests, "run_exam", boom)
    assert slow_tests.main(["--ref", "origin/main"]) == TOOL_BROKEN


def test_default_workers_is_four_to_avoid_probe_timeouts() -> None:
    """16 核雲端機 -n 8 會讓終點探針撞 1200 秒逾時（假紅），預設要是 -n 4。"""
    assert slow_tests.parse_args([]).workers == 4


def _ls_files_fake(listing: str) -> FakeSubprocess:
    return FakeSubprocess([
        (0, "true\n", ""),  # rev-parse --is-inside-work-tree
        (0, "", ""),  # git status --porcelain
        (0, "", ""),  # git checkout --detach（--no-fetch）
        (0, f"{FAKE_COMMIT}\n", ""),  # git rev-parse HEAD
        (0, "", ""),  # uv sync --locked
        (0, f"{listing}\n", ""),  # git ls-files
    ])


def _junit_for(argv: Sequence[str]) -> bytes:
    """依這一跑收的檔案回一題綠的 JUnit。"""
    cases = []
    for arg in argv:
        if arg.startswith("tests/"):
            module = arg.removesuffix(".py").replace("/", ".")
            cases.append(f'<testcase classname="{module}" name="test_ok" time="2.0"/>')
    return _junit_xml(*cases)


def _phase_runner(calls: list[FakeCall]) -> slow_tests.PytestRunner:
    def _runner(argv: Sequence[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> int:
        calls.append(FakeCall(tuple(argv), cwd, dict(env)))
        junit_arg = next(arg for arg in argv if arg.startswith("--junitxml="))
        Path(junit_arg.split("=", 1)[1]).write_bytes(_junit_for(argv))
        log_path.write_text("done\n", encoding="utf-8")
        return 0

    return _runner


def test_solo_first_files_are_listed_with_reasons() -> None:
    """要單獨先跑的檔明列在腳本裡，每支都寫明原因。"""
    assert SOLO_FILE in slow_tests.SOLO_FIRST_FILES
    assert all(reason.strip() for reason in slow_tests.SOLO_FIRST_FILES.values())


def test_run_exam_runs_solo_file_alone_with_one_worker_before_the_rest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """終點命令列那支先單獨 -n 1 跑完，其餘慢考卷再用 -n 4，兩份收據合併成一份摘要。"""
    worktree = tmp_path / "tree"
    worktree.mkdir()
    results_dir = tmp_path / "results"
    monkeypatch.setattr(subprocess, "run", _ls_files_fake(f"{CPU_FILE_A}\n{SOLO_FILE}\n{CPU_FILE_B}"))
    calls: list[FakeCall] = []

    code = slow_tests.run_exam(
        worktree=worktree,
        ref="origin/main",
        results_dir=results_dir,
        workers=4,
        fetch=False,
        timeout=30,
        base_env={"PATH": "bin"},
        now=FIXED_NOW,
        machine_probe=_quiet_machine,
        pytest_runner=_phase_runner(calls),
    )

    assert code == CLEAN
    assert len(calls) == 2
    solo, rest = calls
    assert solo.argv[4:6] == ("-n", "1")
    assert [a for a in solo.argv if a.startswith("tests/")] == [SOLO_FILE]
    assert rest.argv[4:6] == ("-n", "4")
    assert [a for a in rest.argv if a.startswith("tests/")] == [CPU_FILE_A, CPU_FILE_B]
    run_dir = next(results_dir.iterdir())
    assert (run_dir / "junit-solo.xml").is_file() and (run_dir / "junit.xml").is_file()
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["total"] == 3 and saved["passed"] == 3
    assert saved["solo_files"] == [SOLO_FILE]
    assert [phase["workers"] for phase in saved["phases"]] == [1, 4]


def test_solo_first_files_exist_and_need_no_gpu() -> None:
    """明列要單獨先跑的檔都還在 repo 裡、是不用顯卡的慢考卷（改名或刪檔時這題紅，逼人回來改清單）。"""
    root = Path(__file__).resolve().parents[1]
    for path in slow_tests.SOLO_FIRST_FILES:
        assert (root / path).is_file(), path
        assert slow_tests.select_cpu_slow_files([path]) == (path,)


def test_split_solo_files_skips_entries_absent_from_old_commits() -> None:
    """考舊提交時明列的檔還不存在：照跑其餘，不拒跑。"""
    assert slow_tests.split_solo_files((CPU_FILE_A, SOLO_FILE, CPU_FILE_B)) == ((SOLO_FILE,), (CPU_FILE_A, CPU_FILE_B))
    assert slow_tests.split_solo_files((CPU_FILE_B,)) == ((), (CPU_FILE_B,))


def _run_with_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, machine: slow_tests.MachineLoad
) -> tuple[int, Path]:
    worktree = tmp_path / "tree"
    worktree.mkdir()
    results_dir = tmp_path / "results"
    monkeypatch.setattr(subprocess, "run", _ls_files_fake(f"{CPU_FILE_B}\n{SOLO_FILE}"))
    code = slow_tests.run_exam(
        worktree=worktree,
        ref="origin/main",
        results_dir=results_dir,
        workers=4,
        fetch=False,
        timeout=30,
        base_env={"PATH": "bin"},
        now=FIXED_NOW,
        machine_probe=lambda: machine,
        pytest_runner=_phase_runner([]),
    )
    return code, next(results_dir.iterdir())


def test_run_exam_warns_and_marks_unreliable_when_other_pytest_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """開跑前機上有別的 pytest：照跑不擋，印警告，收據記下負載與行程數並註明這次不準。"""
    code, run_dir = _run_with_machine(monkeypatch, tmp_path, slow_tests.MachineLoad(load_1min=9.25, other_pytest=2))

    assert code == CLEAN
    assert "警告" in capsys.readouterr().err
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["machine"] == {"load_1min": 9.25, "other_pytest": 2}
    assert saved["reliable"] is False
    text = (run_dir / "summary.txt").read_text(encoding="utf-8")
    assert "9.25" in text and "這次不準" in text


def test_run_exam_quiet_machine_is_reliable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """機上沒有別的 pytest 時收據記下負載、標為準。"""
    code, run_dir = _run_with_machine(monkeypatch, tmp_path, slow_tests.MachineLoad(load_1min=0.5, other_pytest=0))

    assert code == CLEAN
    saved = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved["machine"] == {"load_1min": 0.5, "other_pytest": 0}
    assert saved["reliable"] is True
    assert "這次不準" not in (run_dir / "summary.txt").read_text(encoding="utf-8")


def test_count_other_pytest_skips_self_launchers_and_workers() -> None:
    """只數別人的 pytest 主行程：不數自己與祖先、不數 uv 啟動器、不數 xdist 工人與無關行程。"""
    processes = [
        (10, ("/venv/bin/python", "/venv/bin/pytest", "-n", "4")),
        (11, ("uv", "run", "--locked", "pytest", "-n", "4")),
        (12, ("/venv/bin/python", "-u", "-c", "import sys;exec(eval(sys.stdin.readline()))")),
        (13, ("/venv/bin/python", "-m", "pytest", "tests")),
        (14, ("/venv/bin/python", "-m", "governance.status.slow_tests")),
        (15, ("/venv/bin/pytest", "tests/engine")),
        (16, ("vim", "pytest.ini")),
    ]

    assert slow_tests.count_other_pytest(processes, exclude={15}) == 2
