"""第一階段搜尋按停止後的最終狀態考卷（#1849）：方案檔不變不多、無活子行程。"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO

import pytest

from aosr.reporting.scheme import Scheme
from aosr.search import worker as worker_module
from aosr.search.run import CandidateJob, UserStopped
from aosr.search.stage_one_worker import StageOneCompute
from aosr.search.store import SearchStore
from tests.engine.test_search_stage_one_stop import (
    SLICE_SLEEP_S,
    START_WAIT_S,
    STOP_TIMEOUT_S,
    _assert_all_children_dead,
    _cleanup_pids,
    _prepare_stop_probe,
    _trigger_cli_stop,
)


def _scheme_files(folder: Path) -> set[Path]:
    return set(folder.glob("*-scheme.json"))


def _temp_scheme_files(folder: Path) -> list[Path]:
    return sorted(folder.glob(".*-scheme.json*"))


def _assert_spawned_dead(processes: Sequence[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        assert process.returncode is not None, f"子行程 {process.pid} 結束時尚未收掉"
        with pytest.raises(ProcessLookupError):
            os.kill(process.pid, 0)


def _open_file(
    path: Path,
    mode: str,
    buffering: int,
    encoding: str | None,
    errors: str | None,
    newline: str | None,
) -> IO[str] | IO[bytes]:
    if "+" in mode:
        access = os.O_RDWR
    elif "r" in mode:
        access = os.O_RDONLY
    else:
        access = os.O_WRONLY
    flags = access
    if "r" not in mode:
        flags |= os.O_CREAT
    if "w" in mode:
        flags |= os.O_TRUNC
    elif "x" in mode:
        flags |= os.O_EXCL
    elif "a" in mode:
        flags |= os.O_APPEND
    descriptor = os.open(path, flags, 0o666)
    return os.fdopen(descriptor, mode, buffering=buffering, encoding=encoding, errors=errors, newline=newline)


def _make_scheme_open_hook(
    store: SearchStore,
    target: Path,
    first_scheme: Path,
    *,
    planning: bool,
    cut: str,
    stops: list[str],
    before_snapshot: list[tuple[bytes, int]],
    observed_target_bytes: list[bytes],
) -> object:
    def open_and_stop(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str] | IO[bytes]:
        is_target_temp = path.parent == target.parent and path.name.startswith(f".{target.name}.")
        is_target_write = mode in ("w", "x") and (path == target or is_target_temp)
        if cut == "file_open" and is_target_write and (planning or target.is_file()):
            if not planning:
                before_snapshot.append((target.read_bytes(), target.stat().st_ino))
            _trigger_cli_stop(store)
            stops.append(cut)
            handle = _open_file(path, mode, buffering, encoding, errors, newline)
            if target.exists():
                observed_target_bytes.append(target.read_bytes())
            return handle
        handle = _open_file(path, mode, buffering, encoding, errors, newline)
        return handle

    return open_and_stop


def _make_fdopen_hook(
    store: SearchStore,
    target: Path,
    *,
    planning: bool,
    cut: str,
    stops: list[str],
    before_snapshot: list[tuple[bytes, int]],
    observed_target_bytes: list[bytes],
) -> object:
    real_mkstemp = tempfile.mkstemp

    def tracked_mkstemp(
        suffix: str | None = None,
        prefix: str | None = None,
        dir: str | os.PathLike[str] | None = None,
        text: bool = False,
    ) -> tuple[int, str]:
        descriptor, name = real_mkstemp(suffix=suffix, prefix=prefix, dir=dir, text=text)
        temp_path = Path(name)
        is_target_temp = temp_path.parent == target.parent and temp_path.name.startswith(f".{target.name}.")
        if cut == "file_open" and is_target_temp and (planning or target.is_file()):
            if not planning:
                before_snapshot.append((target.read_bytes(), target.stat().st_ino))
            _trigger_cli_stop(store)
            stops.append(cut)
            if target.exists():
                observed_target_bytes.append(target.read_bytes())
        return descriptor, name

    return tracked_mkstemp


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
@pytest.mark.parametrize("wave", ["planning", "candidate"])
@pytest.mark.parametrize("cut", ["serialization", "file_open", "before_replace", "handover"])
def test_stop_final_state_preserves_scheme_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None, wave: str, cut: str,
) -> None:
    """方案序列化、開暫存/方案檔前、換名前或波次交接送出停止：正式方案檔位元組與 inode 不變、不多出新方案檔、不留暫存檔。"""
    store, cap_root, worker, jobs, spawns = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    planning = wave == "planning"
    planned_job = jobs[0]
    first_scheme = store.scheme_path_for(jobs[0].result_path)
    second_scheme = store.scheme_path_for(jobs[1].result_path)
    target = second_scheme if (planning and cut == "handover") else first_scheme
    batch: tuple[CandidateJob, ...] = jobs if planning else (jobs[0],)
    expected_spawns: list[tuple[str, bool]] = [] if planning else [("fem-slice", False)]

    stops: list[str] = []
    observed_target_bytes: list[bytes] = []
    before_snapshot: list[tuple[bytes, int]] = []
    _install_scheme_hooks(
        monkeypatch, store, worker, planned_job, target, first_scheme, spawns,
        planning=planning, cut=cut, expected_spawns=expected_spawns,
        stops=stops, before_snapshot=before_snapshot, observed_target_bytes=observed_target_bytes,
    )

    try:
        with pytest.raises(UserStopped):
            list(worker(batch, 1))
        _assert_scheme_final_state(
            tmp_path, cap_root, target, first_scheme,
            planning=planning, cut=cut, stops=stops,
            before_snapshot=before_snapshot, observed_target_bytes=observed_target_bytes,
        )
    finally:
        _cleanup_pids(cap_root)


def _make_replace_hook(
    store: SearchStore,
    target: Path,
    *,
    planning: bool,
    cut: str,
    stops: list[str],
    before_snapshot: list[tuple[bytes, int]],
) -> object:
    original_replace = Path.replace

    def replace_and_stop(src: Path, dst: Path) -> Path:
        if cut == "before_replace" and dst == target and not stops and (planning or target.is_file()):
            if not planning:
                before_snapshot.append((target.read_bytes(), target.stat().st_ino))
            _trigger_cli_stop(store)
            stops.append(cut)
        return original_replace(src, dst)

    return replace_and_stop


def _install_scheme_hooks(
    monkeypatch: pytest.MonkeyPatch,
    store: SearchStore,
    worker: StageOneCompute,
    planned_job: CandidateJob,
    target: Path,
    first_scheme: Path,
    spawns: list[tuple[str, bool]],
    *,
    planning: bool,
    cut: str,
    expected_spawns: list[tuple[str, bool]],
    stops: list[str],
    before_snapshot: list[tuple[bytes, int]],
    observed_target_bytes: list[bytes],
) -> None:
    original_dump = Scheme.model_dump_json
    original_write_scheme = worker.processes._write_scheme
    original_start = worker.processes._start

    def dump_and_stop(scheme: Scheme, *, indent: int | None = None) -> str:
        serialized = original_dump(scheme, indent=indent)
        if cut == "serialization" and scheme is planned_job.scheme and spawns == expected_spawns:
            if not planning:
                before_snapshot.append((target.read_bytes(), target.stat().st_ino))
            _trigger_cli_stop(store)
            stops.append(cut)
        return serialized

    def write_scheme_and_stop(path: Path, job: CandidateJob) -> None:
        original_write_scheme(path, job)
        if planning and cut == "handover" and path == first_scheme and not stops:
            _trigger_cli_stop(store)
            stops.append(cut)

    def start_and_stop(job: CandidateJob, parts: Sequence[Path] = ()) -> worker_module._Active:
        if not planning and cut == "handover":
            before_snapshot.append((target.read_bytes(), target.stat().st_ino))
            _trigger_cli_stop(store)
            stops.append(cut)
        return original_start(job, parts)

    monkeypatch.setattr(Scheme, "model_dump_json", dump_and_stop)
    monkeypatch.setattr(
        Path,
        "open",
        _make_scheme_open_hook(
            store, target, first_scheme, planning=planning, cut=cut,
            stops=stops, before_snapshot=before_snapshot, observed_target_bytes=observed_target_bytes,
        ),
    )
    monkeypatch.setattr(
        tempfile,
        "mkstemp",
        _make_fdopen_hook(
            store, target, planning=planning, cut=cut,
            stops=stops, before_snapshot=before_snapshot, observed_target_bytes=observed_target_bytes,
        ),
    )
    monkeypatch.setattr(
        Path,
        "replace",
        _make_replace_hook(store, target, planning=planning, cut=cut, stops=stops, before_snapshot=before_snapshot),
    )
    monkeypatch.setattr(worker.processes, "_write_scheme", write_scheme_and_stop)
    monkeypatch.setattr(worker.processes, "_start", start_and_stop)


def _assert_scheme_final_state(
    tmp_path: Path,
    cap_root: Path,
    target: Path,
    first_scheme: Path,
    *,
    planning: bool,
    cut: str,
    stops: list[str],
    before_snapshot: list[tuple[bytes, int]],
    observed_target_bytes: list[bytes],
) -> None:
    assert stops == [cut]
    assert not _temp_scheme_files(tmp_path), "停止後不准留下暫存方案檔"
    assert not list(cap_root.glob("stage-one-*.pid")), "停止後不准啟動第二波候選"
    if planning:
        assert not target.exists(), f"停止後不准多出新方案檔 {target.name}"
        expected_schemes = {first_scheme} if cut == "handover" else set()
        assert _scheme_files(tmp_path) == expected_schemes
        assert not list(cap_root.glob("*.pid"))
        return
    assert len(before_snapshot) == 1
    before_bytes, before_ino = before_snapshot[0]
    assert target.is_file()
    assert target.read_bytes() == before_bytes, "既有正式方案檔內容不得改變"
    assert target.stat().st_ino == before_ino, "既有正式方案檔不應被換檔覆寫"
    if cut == "file_open":
        assert observed_target_bytes == [before_bytes], "寫檔過程中不得把正式方案檔截成零"
    assert _scheme_files(tmp_path) == {target}
    _assert_all_children_dead(cap_root)


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
def test_stop_before_replace_restores_different_existing_scheme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None,
) -> None:
    """既有正式方案檔內容不同時，換名前送停止後仍保留原內容與原 inode、不留暫存檔。"""
    store, cap_root, worker, jobs, spawns = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    target = store.scheme_path_for(jobs[0].result_path)
    previous = (jobs[1].scheme.model_dump_json() + "\n").encode("utf-8")
    assert previous != (jobs[0].scheme.model_dump_json() + "\n").encode("utf-8")
    target.write_bytes(previous)
    before_ino = target.stat().st_ino

    original_replace = Path.replace
    stops: list[str] = []

    def replace_and_stop(src: Path, dst: Path) -> Path:
        if dst == target and not stops:
            _trigger_cli_stop(store)
            stops.append("before_replace")
        return original_replace(src, dst)

    monkeypatch.setattr(Path, "replace", replace_and_stop)
    try:
        with pytest.raises(UserStopped):
            list(worker((jobs[0],), 1))
        assert stops == ["before_replace"]
        assert spawns == []
        assert not _temp_scheme_files(tmp_path)
        assert _scheme_files(tmp_path) == {target}
        assert target.read_bytes() == previous
        assert target.stat().st_ino == before_ino
        assert not list(cap_root.glob("*.pid"))
    finally:
        _cleanup_pids(cap_root)


def _make_spawn_open_hook(
    tmp_path: Path,
    store: SearchStore,
    first_scheme: Path,
    *,
    cut: str,
    spawned_processes: list[subprocess.Popen[bytes]],
    wave1_snapshot: list[bytes],
    stops: list[str],
) -> object:
    def open_stderr_and_stop(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str] | IO[bytes]:
        handle = _open_file(path, mode, buffering, encoding, errors, newline)
        if cut == "stderr_open" and mode == "wb" and len(spawned_processes) == 1 and path.is_relative_to(tmp_path):
            wave1_snapshot.append(first_scheme.read_bytes())
            _trigger_cli_stop(store)
            stops.append(cut)
        return handle

    return open_stderr_and_stop


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
@pytest.mark.parametrize("next_phase", ["fem-slice", "stage-one"])
@pytest.mark.parametrize("cut", ["child_env", "stderr_open", "cwd_resolve", "after_popen"])
def test_stop_final_state_reaps_children_across_spawn_cuts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None, next_phase: str, cut: str,
) -> None:
    """在環境準備、開錯檔、解析工作目錄及 Popen 返回各時點送停止：_spawn 不交回活行程，結束後無任何活子行程。"""
    store, cap_root, worker, jobs, _ = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    batch: tuple[CandidateJob, ...] = jobs if next_phase == "fem-slice" else (jobs[0],)
    worker_file = Path(worker_module.__file__)
    first_scheme = store.scheme_path_for(jobs[0].result_path)
    second_scheme = store.scheme_path_for(jobs[1].result_path)

    spawned_processes: list[subprocess.Popen[bytes]] = []
    spawn_returns: list[tuple[str, bool]] = []
    stops: list[str] = []
    wave1_snapshot: list[bytes] = []
    _install_spawn_hooks(
        tmp_path, monkeypatch, store, cap_root, worker, worker_file, first_scheme,
        cut=cut, spawned_processes=spawned_processes, spawn_returns=spawn_returns,
        stops=stops, wave1_snapshot=wave1_snapshot,
    )

    try:
        with pytest.raises(UserStopped):
            list(worker(batch, 1))
        _assert_spawn_final_state(
            tmp_path, cap_root, first_scheme, second_scheme, jobs[0].result_path,
            next_phase=next_phase, cut=cut, stops=stops, spawn_returns=spawn_returns,
            spawned_processes=spawned_processes, wave1_snapshot=wave1_snapshot,
        )
    finally:
        _cleanup_pids(cap_root)


def _make_popen_hook(
    cap_root: Path,
    store: SearchStore,
    first_scheme: Path,
    *,
    cut: str,
    spawned_processes: list[subprocess.Popen[bytes]],
    wave1_snapshot: list[bytes],
    stops: list[str],
) -> object:
    original_popen = subprocess.Popen

    def popen_and_stop(
        command: Sequence[str],
        *,
        stdout: int | None = None,
        stderr: IO[bytes] | int | None = None,
        env: Mapping[str, str] | None = None,
        start_new_session: bool = False,
        pass_fds: Sequence[int] = (),
        cwd: Path | None = None,
    ) -> subprocess.Popen[bytes]:
        process = original_popen(
            command, stdout=stdout, stderr=stderr, env=env,
            start_new_session=start_new_session, pass_fds=pass_fds, cwd=cwd,
        )
        if len(command) >= 3 and command[1] == str(cap_root / "child.py"):
            spawned_processes.append(process)
            if cut == "after_popen" and len(spawned_processes) == 2:
                wave1_snapshot.append(first_scheme.read_bytes())
                _trigger_cli_stop(store)
                stops.append(cut)
        return process

    return popen_and_stop


def _install_spawn_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    store: SearchStore,
    cap_root: Path,
    worker: StageOneCompute,
    worker_file: Path,
    first_scheme: Path,
    *,
    cut: str,
    spawned_processes: list[subprocess.Popen[bytes]],
    spawn_returns: list[tuple[str, bool]],
    stops: list[str],
    wave1_snapshot: list[bytes],
) -> None:
    original_env = worker.processes._child_env
    original_resolve = Path.resolve
    original_spawn = worker.processes._spawn

    def child_env_and_stop() -> dict[str, str]:
        prepared = original_env()
        if cut == "child_env" and len(spawned_processes) == 1:
            wave1_snapshot.append(first_scheme.read_bytes())
            _trigger_cli_stop(store)
            stops.append(cut)
        return prepared

    def resolve_cwd_and_stop(path: Path, strict: bool = False) -> Path:
        if cut == "cwd_resolve" and path == worker_file and len(spawned_processes) == 1:
            wave1_snapshot.append(first_scheme.read_bytes())
            _trigger_cli_stop(store)
            stops.append(cut)
        return original_resolve(path, strict=strict)

    def tracked_spawn(command: Sequence[str], stderr_path: Path) -> subprocess.Popen[bytes]:
        process = original_spawn(command, stderr_path)
        if len(command) >= 3 and command[1] == str(cap_root / "child.py"):
            spawn_returns.append((command[2], store.stop_path.exists()))
        return process

    monkeypatch.setattr(worker.processes, "_child_env", child_env_and_stop)
    monkeypatch.setattr(
        Path,
        "open",
        _make_spawn_open_hook(
            tmp_path, store, first_scheme, cut=cut,
            spawned_processes=spawned_processes, wave1_snapshot=wave1_snapshot, stops=stops,
        ),
    )
    monkeypatch.setattr(Path, "resolve", resolve_cwd_and_stop)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _make_popen_hook(
            cap_root, store, first_scheme, cut=cut,
            spawned_processes=spawned_processes, wave1_snapshot=wave1_snapshot, stops=stops,
        ),
    )
    monkeypatch.setattr(worker.processes, "_spawn", tracked_spawn)


def _assert_spawn_final_state(
    tmp_path: Path,
    cap_root: Path,
    first_scheme: Path,
    second_scheme: Path,
    first_result: Path,
    *,
    next_phase: str,
    cut: str,
    stops: list[str],
    spawn_returns: list[tuple[str, bool]],
    spawned_processes: list[subprocess.Popen[bytes]],
    wave1_snapshot: list[bytes],
) -> None:
    assert stops == [cut]
    assert spawn_returns == [("fem-slice", False)], "停止後建立的子行程必須立刻在 _spawn 內收掉並中斷"
    _assert_spawned_dead(spawned_processes)
    _assert_all_children_dead(cap_root)
    assert not list(cap_root.glob("stage-one-*.done")), "停止後候選不得算完"
    assert not first_result.exists()
    assert not _temp_scheme_files(tmp_path)
    assert first_scheme.read_bytes() == wave1_snapshot[0]
    if next_phase == "stage-one":
        assert not second_scheme.exists()


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
@pytest.mark.parametrize("wave", ["fem-slice", "stage-one"])
def test_stop_final_state_while_child_running_leaves_no_live_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None, wave: str,
) -> None:
    """子行程執行中送出停止（使用產品預設輪詢間隔 0.5 秒）：於時限內退出且不留活行程、不改方案檔。"""
    store, cap_root, worker, jobs, _ = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    worker = StageOneCompute(
        capabilities_path=worker.processes.capabilities_path,
        engine_commit=worker.processes.engine_commit,
        search_id=worker.search_id,
        fem_root=worker.processes.fem_root,
        identity=worker.identity,
        runner=worker.processes.runner,
        slice_runner=worker.processes.slice_runner,
        poll_s=0.5,
        search_cap_s=search_cap_s,
        should_stop=store.stop_path.exists,
    )
    (cap_root / "sleep-seconds").write_text(str(SLICE_SLEEP_S), encoding="utf-8")
    (cap_root / f"{wave}-sleep-once").write_text("", encoding="utf-8")
    started_marker = cap_root / f"{wave}-first.started"
    errors: list[str] = []
    stop_at: list[float] = []

    def stop_when_started() -> None:
        deadline = time.monotonic() + START_WAIT_S
        while not started_marker.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not started_marker.is_file():
            errors.append(f"子行程未在 {START_WAIT_S} 秒內啟動：{started_marker}")
            return
        stop_at.append(time.monotonic())
        _trigger_cli_stop(store)

    stopper = threading.Thread(target=stop_when_started, daemon=True)
    stopper.start()
    try:
        with pytest.raises(UserStopped):
            list(worker(jobs if wave == "fem-slice" else (jobs[0],), 1))
        finished_at = time.monotonic()
        stopper.join(timeout=5.0)
        assert not errors, errors
        assert stop_at
        elapsed = finished_at - stop_at[0]
        assert elapsed < STOP_TIMEOUT_S, f"按停止後等了 {elapsed:.2f}s（上限 {STOP_TIMEOUT_S}s）"
        assert not list(cap_root.glob(f"{wave}-*.done"))
        if wave == "fem-slice":
            assert len(list(cap_root.glob("fem-slice-*.pid"))) == 1
            assert not list(cap_root.glob("stage-one-*.pid"))
        else:
            assert len(list(cap_root.glob("stage-one-*.pid"))) == 1
        assert not _temp_scheme_files(tmp_path)
        assert not jobs[0].result_path.exists()
        _assert_all_children_dead(cap_root)
    finally:
        stopper.join(timeout=2.0)
        _cleanup_pids(cap_root)
