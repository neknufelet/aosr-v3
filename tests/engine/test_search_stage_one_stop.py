"""第一階段搜尋與自動外圈按停止後，立即停下進行中分片／候選，不開下一片、不進下一波（#1674）。"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, TypedDict

import pytest

from aosr.config.paths import config_path
from aosr.reporting.result import ResultOrigin
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_result import run_stage_one
from aosr.runtime import FemCompute
from aosr.search import cli, stage_one_worker
from aosr.search.run import CandidateJob, SearchStatus, UserStopped
from aosr.search.settings import SearchSettings
from aosr.search.stage_one_worker import StageOneCompute
from aosr.search.store import SearchIdentity, SearchStore
from aosr.search.worker import _Active
from tests.engine import _search_stage_one_cases as search
from tests.engine import _stage_one_cases as cases
from tests.engine._search_room_loop_cases import layout_for
from tests.engine._search_store_cases import purpose_settings
from tests.engine._stage_one_refine_cases import pool
from tests.engine.test_search_stage_one_refine import ROWS
from tests.engine.test_search_stage_one_worker import _second_job

# 時間上限來源：StageOneCompute 預設 poll_s = 0.5 秒（src/aosr/search/stage_one_worker.py）
# 加上行程群組 SIGKILL 回收與狀態寫檔時間；對照模擬長分片的 12 秒（代表 #1674 實測最長約 141 秒的一片），
# 設 3.0 秒上限（6 倍 poll_s），在 CI -n 2 排程下留足餘裕，若仍等分片算完必紅。
SLICE_SLEEP_S = 12.0
STOP_TIMEOUT_S = 3.0
START_WAIT_S = 15.0

CHILD_SCRIPT = """
import os, sys, time
from pathlib import Path

phase = sys.argv[1]
args = sys.argv[2:]
root = Path(args[args.index("--capabilities") + 1])
out = Path(args[args.index("--out") + 1])

pid_file = root / f"{phase}-{os.getpid()}.pid"
staged = pid_file.with_suffix(".pidtmp")
staged.write_text(str(os.getpid()), encoding="utf-8")
os.replace(staged, pid_file)

claimed = root / f"{phase}-claimed-{os.getpid()}"
sleep_flag = root / f"{phase}-sleep-once"
is_sleeper = False
try:
    os.rename(sleep_flag, claimed)
    is_sleeper = True
except FileNotFoundError:
    pass

if is_sleeper:
    started = root / f"{phase}-first.started"
    started_tmp = started.with_suffix(".tmp")
    started_tmp.write_text(str(os.getpid()), encoding="utf-8")
    os.replace(started_tmp, started)
    time.sleep(float((root / "sleep-seconds").read_text(encoding="utf-8")))
else:
    if (root / f"{phase}-hold").exists():
        deadline = time.monotonic() + 15.0
        while not (root / f"{phase}-go").exists() and time.monotonic() < deadline:
            time.sleep(0.01)

(root / f"{phase}-{os.getpid()}.done").write_text("", encoding="utf-8")
if phase == "fem-slice":
    out.write_text("{}", encoding="utf-8")
else:
    number = args[args.index("--trial-number") + 1]
    specific = root / f"template-{number}"
    out.write_bytes((specific if specific.exists() else root / "template").read_bytes())
"""


def _prepare_child(root: Path, monkeypatch: pytest.MonkeyPatch, *, sleep_s: float = SLICE_SLEEP_S) -> tuple[Path, SearchIdentity]:
    item = cases.scheme()
    result = run_stage_one(
        item,
        shards=cases.shards(monkeypatch, item),
        origin=ResultOrigin(kind="search_candidate", search_id="test", trial_number=0),
        **cases.run_kwargs(),
    )
    (root / "template").write_text(result.model_dump_json(), encoding="utf-8")
    (root / "sleep-seconds").write_text(str(sleep_s), encoding="utf-8")
    script = root / "child.py"
    script.write_text(CHILD_SCRIPT, encoding="utf-8")
    identity = SearchIdentity(
        cases.run_kwargs()["physics_identity"],
        cases.run_kwargs()["program_fingerprint"],
        purpose_settings(item.purpose),
    )
    return script, identity


def _cleanup_pids(root: Path) -> None:
    for path in root.glob("*.pid"):
        try:
            pid = int(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _assert_all_children_dead(root: Path) -> None:
    pids = tuple(root.glob("*.pid"))
    assert pids
    for path in pids:
        pid = int(path.read_text(encoding="utf-8"))
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


class _ComputeExtra(TypedDict, total=False):
    should_stop: Callable[[], bool]


def _patch_stage_one_compute(monkeypatch: pytest.MonkeyPatch, script: Path) -> None:
    real_init = StageOneCompute.__init__

    def patched_init(
        self: StageOneCompute,
        *,
        capabilities_path: Path,
        engine_commit: str,
        search_id: str,
        fem_root: Path,
        identity: SearchIdentity,
        poll_s: float = 0.5,
        lock_fd: int | None = None,
        search_cap_s: float | None = None,
        fem: FemCompute | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        extra: _ComputeExtra = {}
        if should_stop is not None:
            extra["should_stop"] = should_stop
        real_init(
            self,
            capabilities_path=capabilities_path,
            engine_commit=engine_commit,
            search_id=search_id,
            fem_root=fem_root,
            identity=identity,
            runner=(sys.executable, str(script), "stage-one"),
            slice_runner=(sys.executable, str(script), "fem-slice"),
            poll_s=poll_s,
            lock_fd=lock_fd,
            search_cap_s=search_cap_s,
            fem=fem,
            **extra,
        )

    monkeypatch.setattr(stage_one_worker.StageOneCompute, "__init__", patched_init)


def _wait_and_touch_stop(started_marker: Path, stop_path_fn: Callable[[], Path],
                         errors: list[str], stop_at: list[float]) -> threading.Thread:
    def trigger() -> None:
        deadline = time.monotonic() + START_WAIT_S
        while not started_marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not started_marker.exists():
            errors.append(f"子行程未在 {START_WAIT_S} 秒內啟動：{started_marker}")
            return
        try:
            target = stop_path_fn()
        except Exception as error:
            errors.append(f"找不到停止檔位置：{error}")
            return
        stop_at.append(time.monotonic())
        target.touch()

    thread = threading.Thread(target=trigger, daemon=True)
    thread.start()
    return thread


def _write_cli_inputs(tmp_path: Path, identity: SearchIdentity, *,
                      budget: int = 3, batch_size: int = 3,
                      with_refine: bool = False) -> tuple[Path, Path]:
    base = search.make_store(tmp_path / "base", workers=1, budget=budget, layout=layout_for())
    extra: dict[str, object] = {"batch_size": batch_size}
    if with_refine:
        extra["stage_one_refine"] = {"top_n": 2, "far_control_min_front_distance_m": 0.8}
    settings = SearchSettings.model_validate(base.settings.model_dump(mode="json") | extra)
    project_path = tmp_path / "project.json"
    settings_path = tmp_path / "settings.json"
    project_path.write_text(base.project.model_dump_json(), encoding="utf-8")
    settings_path.write_text(settings.model_dump_json(), encoding="utf-8")
    del identity
    return project_path, settings_path


def test_cli_start_stop_during_first_wave_stops_without_waiting_for_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """第一階段 start 在第一波分片期間寫入 STOP：立刻收掉進行中分片，不開下一片、不進第二波。"""
    cap_root = tmp_path / "cap"
    cap_root.mkdir()
    script, identity = _prepare_child(cap_root, monkeypatch)
    (cap_root / "fem-slice-sleep-once").write_text("", encoding="utf-8")
    project_path, settings_path = _write_cli_inputs(tmp_path, identity, budget=3, batch_size=3)

    _patch_stage_one_compute(monkeypatch, script)
    monkeypatch.setattr(cli, "_identity", lambda *a: identity)

    searches_root = tmp_path / "searches"
    id_file = tmp_path / "search.id"
    errors: list[str] = []
    stop_at: list[float] = []

    def stop_target() -> Path:
        deadline = time.monotonic() + 5.0
        while not id_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        search_id = id_file.read_text(encoding="utf-8").strip()
        return searches_root / search_id / "stop"

    stopper = _wait_and_touch_stop(cap_root / "fem-slice-first.started", stop_target, errors, stop_at)
    try:
        code = cli.main([
            "start",
            "--project", str(project_path),
            "--settings", str(settings_path),
            "--root", str(searches_root),
            "--id-file", str(id_file),
            "--capabilities", str(cap_root),
            "--engine-commit", "test",
        ])
        finished_at = time.monotonic()
        stopper.join(timeout=5.0)
        assert not errors, errors
        assert stop_at
        elapsed = finished_at - stop_at[0]
        assert elapsed < STOP_TIMEOUT_S, f"按停止後等了 {elapsed:.2f}s（上限 {STOP_TIMEOUT_S}s）"
        assert code == 0

        folder = searches_root / id_file.read_text(encoding="utf-8").strip()
        status = SearchStatus.model_validate_json((folder / "status.json").read_bytes())
        assert status.state == "user_stopped"

        slice_pids = list(cap_root.glob("fem-slice-*.pid"))
        assert len(slice_pids) == 1, f"停止後不准再開下一片，卻開了 {len(slice_pids)} 片"
        assert not list(cap_root.glob("fem-slice-*.done")), "進行中的分片應該直接收掉，不該算完"
        assert not list(cap_root.glob("stage-one-*.pid")), "第一波已停止，不准寫／開第二波候選"
        _assert_all_children_dead(cap_root)
    finally:
        stopper.join(timeout=2.0)
        _cleanup_pids(cap_root)


def test_cli_start_stop_during_second_wave_stops_without_waiting_for_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """第一階段 start 在第二波候選期間寫入 STOP：立刻收掉進行中候選，不開下一題。"""
    cap_root = tmp_path / "cap"
    cap_root.mkdir()
    script, identity = _prepare_child(cap_root, monkeypatch)
    (cap_root / "stage-one-sleep-once").write_text("", encoding="utf-8")
    project_path, settings_path = _write_cli_inputs(tmp_path, identity, budget=3, batch_size=3)

    _patch_stage_one_compute(monkeypatch, script)
    monkeypatch.setattr(cli, "_identity", lambda *a: identity)

    searches_root = tmp_path / "searches"
    id_file = tmp_path / "search.id"
    errors: list[str] = []
    stop_at: list[float] = []

    def stop_target() -> Path:
        search_id = id_file.read_text(encoding="utf-8").strip()
        return searches_root / search_id / "stop"

    stopper = _wait_and_touch_stop(cap_root / "stage-one-first.started", stop_target, errors, stop_at)
    try:
        code = cli.main([
            "start",
            "--project", str(project_path),
            "--settings", str(settings_path),
            "--root", str(searches_root),
            "--id-file", str(id_file),
            "--capabilities", str(cap_root),
            "--engine-commit", "test",
        ])
        finished_at = time.monotonic()
        stopper.join(timeout=5.0)
        assert not errors, errors
        assert stop_at
        elapsed = finished_at - stop_at[0]
        assert elapsed < STOP_TIMEOUT_S, f"按停止後等了 {elapsed:.2f}s（上限 {STOP_TIMEOUT_S}s）"
        assert code == 0

        folder = searches_root / id_file.read_text(encoding="utf-8").strip()
        status = SearchStatus.model_validate_json((folder / "status.json").read_bytes())
        assert status.state == "user_stopped"

        cand_pids = list(cap_root.glob("stage-one-*.pid"))
        assert len(cand_pids) == 1, f"停止後不准再開下一題候選，卻開了 {len(cand_pids)} 題"
        assert not list(cap_root.glob("stage-one-*.done")), "進行中的候選應該直接收掉，不該算完"
        _assert_all_children_dead(cap_root)
    finally:
        stopper.join(timeout=2.0)
        _cleanup_pids(cap_root)


def test_cli_auto_stop_during_first_wave_concludes_user_stopped_without_refine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """第一階段 auto 搜尋階段按 STOP：立即停下並收尾成 user_stopped，不開細算。"""
    cap_root = tmp_path / "cap"
    cap_root.mkdir()
    script, identity = _prepare_child(cap_root, monkeypatch)
    base = search.make_store(tmp_path / "base", workers=1, budget=4, layout=layout_for())
    settings = SearchSettings.model_validate(base.settings.model_dump(mode="json") | {
        "batch_size": 2,
        "stage_one_refine": {"top_n": 2, "far_control_min_front_distance_m": 0.8},
    })
    store = SearchStore.create(
        tmp_path / "searches",
        project=base.project,
        settings=settings,
        identity=identity,
        versions={"python": "test", "numpy": "test", "optuna": "test"},
    )
    # 先用假計算跑完第 0 批後中斷，讓 auto 進第 1 批（已釘比較身分）再由真 StageOneCompute 觸發分片。
    with pytest.raises(search.Killed):
        search.run(store, search.FakeCompute(store, monkeypatch, kill_after=2))
    assert SearchStatus.model_validate_json(store.status_path.read_bytes()).state == "running"

    (cap_root / "fem-slice-sleep-once").write_text("", encoding="utf-8")
    _patch_stage_one_compute(monkeypatch, script)
    monkeypatch.setattr(cli, "_identity", lambda *a: identity)

    errors: list[str] = []
    stop_at: list[float] = []
    stopper = _wait_and_touch_stop(cap_root / "fem-slice-first.started", lambda: store.stop_path, errors, stop_at)
    try:
        code = cli.main([
            "auto",
            str(store.path),
            "--capabilities", str(cap_root),
            "--engine-commit", "test",
            "--modal-cache-dir", str(tmp_path / "cache"),
        ])
        finished_at = time.monotonic()
        stopper.join(timeout=5.0)
        assert not errors, errors
        assert stop_at
        elapsed = finished_at - stop_at[0]
        assert elapsed < STOP_TIMEOUT_S, f"按停止後等了 {elapsed:.2f}s（上限 {STOP_TIMEOUT_S}s）"
        assert code == 0

        status = SearchStatus.model_validate_json(store.status_path.read_bytes())
        assert status.state == "user_stopped"
        assert status.outer.conclusion == "user_stopped"
        assert not (store.path / "stage_one_refine.json").exists()
        assert len(list(cap_root.glob("fem-slice-*.pid"))) == 1
        assert not list(cap_root.glob("fem-slice-*.done"))
        assert not list(cap_root.glob("stage-one-*.pid"))
        _assert_all_children_dead(cap_root)
    finally:
        stopper.join(timeout=2.0)
        _cleanup_pids(cap_root)


@pytest.mark.parametrize("marker", ["search", "refine"])
def test_cli_auto_stop_during_refine_wave_one_stops_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str,
) -> None:
    """第一階段 auto 進入細算後放搜尋或細算停止記號：立即收掉進行中分片並結論 user_stopped。"""
    cap_root = tmp_path / "cap"
    cap_root.mkdir()
    script, _ = _prepare_child(cap_root, monkeypatch)
    store = pool(tmp_path / "pool", monkeypatch, ROWS)

    (cap_root / "fem-slice-sleep-once").write_text("", encoding="utf-8")
    _patch_stage_one_compute(monkeypatch, script)
    monkeypatch.setattr(cli, "_identity", lambda *a: store.identity)

    target = store.stop_path if marker == "search" else store.refine_stop_path
    errors: list[str] = []
    stop_at: list[float] = []
    stopper = _wait_and_touch_stop(cap_root / "fem-slice-first.started", lambda: target, errors, stop_at)
    try:
        code = cli.main([
            "auto",
            str(store.path),
            "--capabilities", str(cap_root),
            "--engine-commit", "test",
            "--modal-cache-dir", str(tmp_path / "cache"),
        ])
        finished_at = time.monotonic()
        stopper.join(timeout=5.0)
        assert not errors, errors
        assert stop_at
        elapsed = finished_at - stop_at[0]
        assert elapsed < STOP_TIMEOUT_S, f"按停止後等了 {elapsed:.2f}s（上限 {STOP_TIMEOUT_S}s）"
        assert code == 0

        status = SearchStatus.model_validate_json(store.status_path.read_bytes())
        assert status.outer.conclusion == "user_stopped"
        assert len(list(cap_root.glob("fem-slice-*.pid"))) == 1
        assert not list(cap_root.glob("fem-slice-*.done"))
        assert not list(cap_root.glob("stage-one-*.pid"))
        _assert_all_children_dead(cap_root)
    finally:
        stopper.join(timeout=2.0)
        _cleanup_pids(cap_root)


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
@pytest.mark.parametrize("wave", ["slices", "candidates"])
def test_stage_one_compute_should_stop_aborts_both_waves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None, wave: str,
) -> None:
    """直接呼叫 StageOneCompute（無上限與有上限兩條路）：第一波與第二波都在停止訊號後立即拋出 UserStopped 並收乾淨子行程。"""
    from aosr.search.run import UserStopped

    cap_root = tmp_path / "cap"
    cap_root.mkdir()
    script, identity = _prepare_child(cap_root, monkeypatch)
    item = cases.scheme()
    doc0 = json.loads((cap_root / "template").read_bytes())
    job0 = CandidateJob(0, item, tmp_path / "r0.json")
    job1 = _second_job(cap_root, job0)
    # 讓兩題分屬不同場景，第一波就有兩片可測「不開下一片」。
    job1 = CandidateJob(1, job1.scheme.model_copy(update={
        "scene": job1.scheme.scene.model_copy(update={"reflection_order_k": 3}),
    }), tmp_path / "r1.json")
    doc0["origin"]["trial_number"] = 0
    (cap_root / "template-0").write_text(json.dumps(doc0), encoding="utf-8")

    stop_flag = tmp_path / "stop"
    marker = cap_root / ("fem-slice-first.started" if wave == "slices" else "stage-one-first.started")
    (cap_root / ("fem-slice-sleep-once" if wave == "slices" else "stage-one-sleep-once")).write_text("", encoding="utf-8")

    worker = StageOneCompute(
        capabilities_path=cap_root,
        engine_commit="test",
        search_id="test",
        fem_root=tmp_path / "fem",
        identity=identity,
        runner=(sys.executable, str(script), "stage-one"),
        slice_runner=(sys.executable, str(script), "fem-slice"),
        poll_s=0.1,
        search_cap_s=search_cap_s,
        should_stop=stop_flag.exists,
    )

    errors: list[str] = []
    stop_at: list[float] = []
    stopper = _wait_and_touch_stop(marker, lambda: stop_flag, errors, stop_at)
    try:
        with pytest.raises(UserStopped):
            list(worker((job0, job1), 1))
        finished_at = time.monotonic()
        stopper.join(timeout=5.0)
        assert not errors, errors
        assert stop_at
        elapsed = finished_at - stop_at[0]
        assert elapsed < STOP_TIMEOUT_S, f"按停止後等了 {elapsed:.2f}s（上限 {STOP_TIMEOUT_S}s）"
        if wave == "slices":
            assert len(list(cap_root.glob("fem-slice-*.pid"))) == 1
            assert not list(cap_root.glob("stage-one-*.pid"))
        else:
            assert len(list(cap_root.glob("stage-one-*.pid"))) == 1
        _assert_all_children_dead(cap_root)
    finally:
        stopper.join(timeout=2.0)
        _cleanup_pids(cap_root)


def _prepare_stop_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, search_cap_s: float | None,
) -> tuple[SearchStore, Path, StageOneCompute, tuple[CandidateJob, CandidateJob], list[tuple[str, bool]]]:
    cap_root = tmp_path / "cap"
    cap_root.mkdir()
    script, identity = _prepare_child(cap_root, monkeypatch, sleep_s=0.0)
    store = search.make_store(tmp_path / "store", layout=layout_for())
    doc0 = json.loads((cap_root / "template").read_bytes())
    doc0["origin"]["trial_number"] = 0
    (cap_root / "template-0").write_text(json.dumps(doc0), encoding="utf-8")
    job0 = CandidateJob(0, cases.scheme(), tmp_path / "result.json")
    second = _second_job(cap_root, job0)
    other_scene = second.scheme.scene.model_copy(update={"reflection_order_k": 3})
    job1 = CandidateJob(1, second.scheme.model_copy(update={"scene": other_scene}), tmp_path / "other.json")
    worker = StageOneCompute(
        capabilities_path=cap_root,
        engine_commit="test",
        search_id="test",
        fem_root=tmp_path / "fem",
        identity=identity,
        runner=(sys.executable, str(script), "stage-one"),
        slice_runner=(sys.executable, str(script), "fem-slice"),
        poll_s=0.1,
        search_cap_s=search_cap_s,
        should_stop=store.stop_path.exists,
    )
    spawns: list[tuple[str, bool]] = []
    real_spawn = worker.processes._spawn

    def record_spawn(command: Sequence[str], stderr_path: Path) -> subprocess.Popen[bytes]:
        spawns.append((command[2], store.stop_path.exists()))
        return real_spawn(command, stderr_path)

    monkeypatch.setattr(worker.processes, "_spawn", record_spawn)
    return store, cap_root, worker, (job0, job1), spawns


def _trigger_cli_stop(store: SearchStore) -> None:
    assert cli.main(["stop", str(store.path)]) == 0
    assert store.stop_path.is_file()


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
def test_stop_during_first_wave_planning_blocks_next_group_scheme_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None,
) -> None:
    """第一波規劃每組方案時寫入停止記號：立即退出，不寫出下一組方案檔、不啟動任何子行程。"""
    store, cap_root, worker, jobs, spawns = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    first_scheme = store.scheme_path_for(jobs[0].result_path)
    second_scheme = store.scheme_path_for(jobs[1].result_path)
    writes_after_stop: list[str] = []
    real_write = Path.write_text

    def stop_between_groups(path: Path, data: str, encoding: str | None = None,
                            errors: str | None = None, newline: str | None = None) -> int:
        if store.stop_path.exists() and path in (first_scheme, second_scheme):
            writes_after_stop.append(path.name)
        written = real_write(path, data, encoding=encoding, errors=errors, newline=newline)
        if path == first_scheme:
            assert not second_scheme.exists()
            _trigger_cli_stop(store)
        return written

    monkeypatch.setattr(Path, "write_text", stop_between_groups)
    try:
        with pytest.raises(UserStopped):
            list(worker(jobs, 1))
        assert writes_after_stop == []
        assert not second_scheme.exists(), f"停止記號已存在，不准寫出 {second_scheme.name}"
        assert spawns == []
        assert not list(cap_root.glob("*.pid"))
    finally:
        _cleanup_pids(cap_root)


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
def test_stop_before_second_wave_start_blocks_scheme_rewrite_and_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None,
) -> None:
    """第二波啟動函式寫檔前已存在停止記號：不重寫 result-scheme.json、不啟動子行程。"""
    store, cap_root, worker, jobs, spawns = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    scheme_path = store.scheme_path_for(jobs[0].result_path)
    writes_after_stop: list[str] = []
    real_write = Path.write_text
    real_start = worker.processes._start

    def record_write(path: Path, data: str, encoding: str | None = None,
                     errors: str | None = None, newline: str | None = None) -> int:
        if store.stop_path.exists() and path == scheme_path:
            writes_after_stop.append(path.name)
        return real_write(path, data, encoding=encoding, errors=errors, newline=newline)

    def stop_on_start(job: CandidateJob, parts: Sequence[Path] = ()) -> _Active:
        _trigger_cli_stop(store)
        return real_start(job, parts)

    monkeypatch.setattr(Path, "write_text", record_write)
    monkeypatch.setattr(worker.processes, "_start", stop_on_start)
    try:
        with pytest.raises(UserStopped):
            list(worker((jobs[0],), 1))
        assert writes_after_stop == []
        assert spawns == [("fem-slice", False)]
        assert not list(cap_root.glob("stage-one-*.pid"))
    finally:
        _cleanup_pids(cap_root)


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
def test_stop_after_second_wave_scheme_write_blocks_child_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None,
) -> None:
    """第二波寫出方案後、建立子行程前寫入停止記號：立即退出，不啟動子行程。"""
    store, cap_root, worker, jobs, spawns = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    scheme_path = store.scheme_path_for(jobs[0].result_path)
    real_write = Path.write_text

    def stop_at_rewrite(path: Path, data: str, encoding: str | None = None,
                        errors: str | None = None, newline: str | None = None) -> int:
        existed = path == scheme_path and path.exists()
        written = real_write(path, data, encoding=encoding, errors=errors, newline=newline)
        if existed:
            _trigger_cli_stop(store)
        return written

    monkeypatch.setattr(Path, "write_text", stop_at_rewrite)
    try:
        with pytest.raises(UserStopped):
            list(worker((jobs[0],), 1))
        assert spawns == [("fem-slice", False)]
        assert not list(cap_root.glob("stage-one-*.pid"))
    finally:
        _cleanup_pids(cap_root)


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
@pytest.mark.parametrize("wave", ["planning", "candidate"])
def test_stop_after_serialization_before_scheme_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None, wave: str,
) -> None:
    """方案轉成資料字串之後、寫檔之前送出停止：第一波不寫出 other-scheme.json、第二波不重寫 result-scheme.json。"""
    store, cap_root, worker, jobs, spawns = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    planned = jobs[1] if wave == "planning" else jobs[0]
    batch: tuple[CandidateJob, ...] = jobs if wave == "planning" else (jobs[0],)
    expected_spawns = [] if wave == "planning" else [("fem-slice", False)]
    target = store.scheme_path_for(planned.result_path)
    original_dump = Scheme.model_dump_json
    original_write = Path.write_text
    writes_after_stop: list[str] = []
    stops: list[str] = []

    def dump_and_stop(scheme: Scheme, *, indent: int | None = None) -> str:
        serialized = original_dump(scheme, indent=indent)
        if scheme is planned.scheme and spawns == expected_spawns:
            if wave == "planning":
                assert not target.exists()
            _trigger_cli_stop(store)
            stops.append(target.name)
        return serialized

    def record_write(path: Path, data: str, encoding: str | None = None,
                     errors: str | None = None, newline: str | None = None) -> int:
        if path == target and store.stop_path.exists():
            writes_after_stop.append(path.name)
        return original_write(path, data, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(Scheme, "model_dump_json", dump_and_stop)
    monkeypatch.setattr(Path, "write_text", record_write)
    try:
        with pytest.raises(UserStopped):
            list(worker(batch, 1))
        assert stops == [target.name]
        assert spawns == expected_spawns
        assert writes_after_stop == []
        if wave == "planning":
            assert not target.exists()
            assert not list(cap_root.glob("*.pid"))
        else:
            assert not list(cap_root.glob("stage-one-*.pid"))
    finally:
        _cleanup_pids(cap_root)


@pytest.mark.parametrize("search_cap_s", [None, 600.0])
@pytest.mark.parametrize("next_phase", ["fem-slice", "stage-one"])
def test_stop_during_child_environment_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_cap_s: float | None, next_phase: str,
) -> None:
    """子行程環境準備好、建立子行程（Popen）之前送出停止：不建立下一片或第二波候選子行程。"""
    store, cap_root, worker, jobs, _ = _prepare_stop_probe(tmp_path, monkeypatch, search_cap_s=search_cap_s)
    batch: tuple[CandidateJob, ...] = jobs if next_phase == "fem-slice" else (jobs[0],)
    original_environment = worker.processes._child_env
    original_popen = subprocess.Popen
    launches: list[tuple[str, bool]] = []
    stops: list[str] = []

    def environment_and_stop() -> dict[str, str]:
        prepared = original_environment()
        if len(launches) == 1:
            _trigger_cli_stop(store)
            stops.append(next_phase)
        return prepared

    def record_launch(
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
            command,
            stdout=stdout,
            stderr=stderr,
            env=env,
            start_new_session=start_new_session,
            pass_fds=pass_fds,
            cwd=cwd,
        )
        if len(command) >= 3 and command[1] == str(cap_root / "child.py"):
            launches.append((command[2], store.stop_path.exists()))
        return process

    monkeypatch.setattr(worker.processes, "_child_env", environment_and_stop)
    monkeypatch.setattr(subprocess, "Popen", record_launch)
    try:
        with pytest.raises(UserStopped):
            list(worker(batch, 1))
        assert stops == [next_phase]
        assert launches == [("fem-slice", False)]
        assert len(list(cap_root.glob("fem-slice-*.pid"))) == 1
        assert not list(cap_root.glob("stage-one-*.pid"))
    finally:
        _cleanup_pids(cap_root)
