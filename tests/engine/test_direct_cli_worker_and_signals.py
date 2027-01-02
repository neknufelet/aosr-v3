"""直解的命令列與計算行程（#2216）：鎖、停止、終止訊號、接續交接、開跑途中換檔、進度檔、停機說的話。

真的雙行程那一組只跑一場：命令列與計算行程都是真的行程，考卷只把前檢與求解換成手寫的，叫計算行程停在搜尋跑到一半的地方。
其餘的題在這個行程裡叫產品的同一支函式，在指定的那一刻注入。
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import FrameType, SimpleNamespace
from typing import TYPE_CHECKING, Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import pytest

from aosr.gradient import cli, direct_start, folder_files, worker
from aosr.gradient.descent import SolvedAux, StopCheck
from aosr.gradient.direct_plan import scheme_surfaces
from aosr.gradient.direct_report import _FORMAL_LABELS, endpoint_lines
from aosr.gradient.formal_records import FloorBreach, FormalScores
from aosr.gradient.result_documents import (
    DirectEndpointRecord, DirectProject, FormalRun, GradientResult, StartRequest, direct_gradient_id, file_sha256, read_direct_project, write_json_atomic,
)
from aosr.gradient.search_steps import GradientProblem, start_search
from aosr.gui.gradient_progress import search_now
from aosr.reporting.scheme import scheme_from_document
from aosr.runtime import child_process_env, configure_jax
from aosr.scoring.ranking import CandidateStatus
from tests.engine import _direct_engine_cases as case
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._direct_case import NAMES, scheme_document
from tests.engine._direct_search_case import FAMILY, PRESET, SEARCHED, SETTINGS, SIGMA, hand_problem, hand_request, one_plan, written_project
from tests.engine._hand_objective import HandObjective
from tests.engine._old_job_case import Record
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json
from tests.engine._gradient_probe_env import endpoint_probe_env

if TYPE_CHECKING:
    from _typeshed import TraceFunction

WAIT_S: Final = 120.0
OTHER_PURPOSE: Final = "professional_control_room_rfz"
HOLD_AT: Final = 3  # 停在第幾次求值：往下走那一段已經寫進帳本、正在算取規格那一點，後面還有重調與第一輪


@pytest.fixture(autouse=True, scope="module")
def plan() -> Iterator[None]:
    """同一份方案的計畫整檔只真的算一次。"""
    with case.doubles(), one_plan():
        yield


def _hand(project: DirectProject) -> GradientProblem:
    return hand_problem(project, HandObjective({SIGMA: case.HAND_CURVE}))


def _save(path: Path, document: Record) -> None:
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")


def _request(path: Path) -> StartRequest:
    return hand_request(path, str(scheme_document()["purpose"])).model_copy(update={"physics_identity": "phys-v1:" + "0" * 64})


def _json(path: Path) -> Record:
    return cast(Record, json.loads(path.read_bytes()))


def _status(folder: Path) -> folder_files.GradientStatus:
    return folder_files.GradientStatus.model_validate_json((folder / folder_files.STATUS_FILE).read_bytes())


# ---- 真的兩個行程：同一場又開又接又停，另一場被系統終止 ----

class _Runs(NamedTuple):
    root: Path
    record: Record

    def one(self, name: str) -> Record:
        return cast(Record, self.record[name])

    def folder(self, name: str) -> Path:
        return self.root / str(self.record[name])


def _until(reached: Path, process: subprocess.Popen[str]) -> int:
    """等計算行程停在考卷指定的那一次求值，回它的行程編號。"""
    deadline = time.monotonic() + WAIT_S
    while not reached.exists() or not reached.read_text(encoding="utf-8"):
        assert process.poll() is None and time.monotonic() < deadline, process.communicate()
        time.sleep(0.02)
    return int(reached.read_text(encoding="utf-8"))


def _ended(process: subprocess.Popen[str]) -> Record:
    _, error = process.communicate(timeout=WAIT_S)
    return {"code": process.returncode, "stderr": error}


def _here(*arguments: str) -> Record:
    """在考卷這個行程裡跑命令列（要起的計算行程也在這裡跑）；鎖、記號與檔案照樣跟另外那兩個真的行程共用。"""
    told = io.StringIO()
    with contextlib.redirect_stderr(told), case.in_process_command(problem=_hand) as command:
        code = command(*arguments)
    return {"code": code, "stderr": told.getvalue()}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _both_runs(base: Path, env: dict[str, str]) -> Record:
    """甲場停在一半時再開、再接、按停止，然後接著跑完；乙場換一份設定、跑到一半命令列收到終止訊號。"""
    text = SETTINGS.read_text(encoding="utf-8")
    assert "max_rounds = 10" in text
    (base / "other.toml").write_text(text.replace("max_rounds = 10", "max_rounds = 9"), encoding="utf-8")
    (base / "scheme.json").write_text(json.dumps(scheme_document(bare=True)), encoding="utf-8")
    presets = ",".join(PRESET if name == SEARCHED else "none" for name in NAMES)
    start = ["start", "--scheme", str(base / "scheme.json"), "--purpose", str(scheme_document()["purpose"]), "--root", str(base / "root"),
             "--input-version", "v-a", "--presets", presets, "--mount", "on_wall", *case.FIXED, "--allowed", f"{SEARCHED}={FAMILY}"]

    def run(name: str, arguments: list[str]) -> subprocess.Popen[str]:
        (base / name).mkdir()
        (base / name / "hold").write_text(str(HOLD_AT), encoding="utf-8")
        return case.real_command(base / name, arguments, env)

    first, other = run("first", start), run("other", [*start, "--settings", str(base / "other.toml")])
    child, other_child = _until(base / "first/held", first), _until(base / "other/held", other)
    folders = {Path(read_direct_project(path).settings_path).name: path for path in (base / "root").iterdir() if not path.name.startswith(".") and path.is_dir()}
    folder = folders[SETTINGS.name]
    found: Record = {"base": str(base), "first": folder.name, "other": folders["other.toml"].name,
                     "rows_when_held": len(case.documents(folder / "ledger.jsonl")) - 1}
    clock = time.monotonic()
    other.send_signal(signal.SIGTERM)
    found["killed"] = _ended(other) | {"seconds": time.monotonic() - clock, "child_alive": _alive(other_child)}
    asked = {"second_start": start, "busy_resume": ["resume", str(folder)], "stop": ["stop", str(folder)]}
    found |= {name: _here(*arguments) for name, arguments in asked.items()} | {"first_child_alive": _alive(child)}
    (base / "first/go").touch()
    found["stopped"] = _ended(first) | {"state": _status(folder).state, "marker": (folder / "stop").exists(),
                                        "rows": len(case.documents(folder / "ledger.jsonl")) - 1}
    found["resumed"] = _here("resume", str(folder)) | {"marker": (folder / "stop").exists()}
    return found


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> _Runs:
    def produce() -> str:
        env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id)))
        configure_jax(platforms="cpu", enable_x64=True, env=env)
        return json.dumps(_both_runs(tmp_path_factory.mktemp("two-processes"), case.with_tests(env)))
    record = cast(Record, json.loads(shared_json(tmp_path_factory, worker_id, "direct-cli-two-processes", produce)))
    return _Runs(Path(str(record["base"])) / "root", record)


def test_a_folder_being_computed_refuses_a_second_start_and_a_resume(runs: _Runs) -> None:
    """抓鎖沒拿、或沒傳給計算行程：甲場算到一半，同一組輸入再開、或接續它，都回 1、講還有計算在跑；甲場的計算行程還活著。"""
    for name in ("second_start", "busy_resume"):
        assert runs.one(name)["code"] == 1 and "還有計算在跑" in str(runs.one(name)["stderr"]), runs.one(name)
    assert runs.record["first_child_alive"] is True


def test_stop_really_stops_the_child_and_resume_clears_the_marker(runs: _Runs, tmp_path: Path) -> None:
    """抓停止命令要拿鎖（正在算就停不了）、計算行程不看記號、接續不清記號：搜尋跑到一半按停止，停在兩次求值之間、已經寫好的列還在；
    接續跑完，帳本（扣秒數）逐格等於一口氣跑完的那一份。"""
    assert runs.one("stop")["code"] == 0, runs.one("stop")
    stopped = runs.one("stopped")
    assert (stopped["code"], stopped["state"], stopped["marker"]) == (3, "stopped", True), stopped
    assert runs.record["rows_when_held"] == 2 and stopped["rows"] == 3  # 手上那一次算完寫完才停
    assert (runs.one("resumed")["code"], runs.one("resumed")["marker"]) == (0, False), runs.one("resumed")
    folder = runs.folder("first")
    assert _status(folder).state == "finished"
    whole = case.direct_folder(tmp_path)
    result = start_search(whole, _hand(read_direct_project(folder)), should_stop=None)
    for name in ("ledger.jsonl", "templates.jsonl"):
        mine, straight = case.without_seconds(folder / name), case.without_seconds(whole / name)
        assert [row | {"base_ledger_sha256": None} for row in mine] == [row | {"base_ledger_sha256": None} for row in straight], name
    digests = {"ledger_sha256": "", "template_ledger_sha256": ""}
    assert GradientResult.model_validate_json((folder / "result.json").read_bytes()).model_copy(update=digests) == result.model_copy(update=digests)


def test_the_same_root_with_other_settings_gets_its_own_folder(runs: _Runs) -> None:
    """抓資料夾名沒把設定算進去：同一個根、同一份方案，只換設定就是另一個資料夾，兩份專案檔各記各的設定指紋，第一場沒被蓋掉。"""
    first, other = (read_direct_project(runs.folder(name)) for name in ("first", "other"))
    assert first.gradient_id != other.gradient_id and (first.gradient_id, other.gradient_id) == (runs.record["first"], runs.record["other"])
    assert first.template_settings_fingerprint != other.template_settings_fingerprint and first.scheme_sha256 == other.scheme_sha256
    assert first.settings_path == str(SETTINGS) and other.settings_path.endswith("other.toml")


def test_a_terminated_command_line_takes_its_child_along(runs: _Runs) -> None:
    """抓命令列被系統終止時留下孤兒佔著卡：搜尋跑到一半送終止訊號，命令列回 3、計算行程已經不在、狀態是被中斷，而且在寬限秒數內。"""
    killed = runs.one("killed")
    assert killed["code"] == 3 and killed["child_alive"] is False, killed
    assert cast(float, killed["seconds"]) < cli.TERMINATE_GRACE_S
    status = _status(runs.folder("other"))
    assert (status.state, status.message) == ("interrupted", "中斷（終止訊號）")


def test_a_lock_held_elsewhere_refuses_resume_but_not_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """鎖被別人拿著：接續回 1、一個位元都沒動、沒有起計算行程；停止不拿那把鎖，照樣放得進記號。放開鎖之後同一個接續就過。"""
    folder, spawned = tmp_path / "run", case.fake_worker(monkeypatch)
    written_project(folder)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cli.main(["resume", str(folder)]) == cli.EXIT_FAILED
        assert "還有計算在跑" in capsys.readouterr().err and spawned == []
        assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
        assert cli.main(["stop", str(folder)]) == 0 and (folder / "stop").is_file()
    finally:
        os.close(descriptor)
    assert cli.main(["resume", str(folder)]) == 0 and len(spawned) == 1


# ---- 命令列與計算行程之間的空檔 ----

def test_an_interrupt_between_spawn_and_wait_terminates_the_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """計算行程剛起來、還沒進等待就被中斷，也要收掉它：在 ``_spawn_and_wait`` 拿到行程之後第一個沒擋訊號的行注入中斷，
    要叫到收行程、回 3，事後訊號遮罩跟叫之前一樣。擋著訊號的那幾行真的訊號送不進來，所以不注入。"""
    fake = SimpleNamespace(pid=2 ** 22 + 7, wait=lambda timeout=None: 0)
    terminated: list[object] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: fake)
    monkeypatch.setattr(cli, "_terminate", terminated.append)
    target, injected = cli._spawn_and_wait.__code__, list[int]()

    def local(frame: FrameType, event: str, arg: object) -> TraceFunction | None:
        unblocked = signal.SIGINT not in signal.pthread_sigmask(signal.SIG_BLOCK, ())
        if event == "line" and not injected and frame.f_locals.get("process") is fake and unblocked:
            injected.append(frame.f_lineno)
            raise KeyboardInterrupt
        return local

    def tracer(frame: FrameType, event: str, arg: object) -> TraceFunction | None:
        return local if frame.f_code is target else None

    before, code, traced = signal.pthread_sigmask(signal.SIG_BLOCK, ()), None, sys.gettrace()
    sys.settrace(tracer)
    try:
        code = cli._spawn_and_wait(tmp_path, "start", 0, card=cli.Card("cpu", None))
    except KeyboardInterrupt:
        pass  # 中斷漏出來＝沒收計算行程；留給下面判紅，不讓整場考試被當成中斷
    finally:
        sys.settrace(traced)
    assert injected, "沒有注入到（拿到行程之後沒有下一行）"
    assert terminated == [fake] and code == cli.EXIT_STOPPED, f"第 {injected} 行中斷，計算行程沒被收"
    assert signal.pthread_sigmask(signal.SIG_BLOCK, ()) == before


@pytest.mark.parametrize("old", [True, False], ids=("old-marker", "no-marker"))
@pytest.mark.parametrize("at", ["before_check", "during_check", "after_snapshot", "before_spawn"])
def test_resume_keeps_a_stop_pressed_at_any_handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: str, old: bool) -> None:
    """接續每一段交接時按的停止都不能被當成舊記號刪掉：核物理時、核輸入時、最後一次讀記號之後、起計算行程之前。
    要嘛回停止碼、不起計算行程，要嘛計算行程看得到新記號；開頭留著的舊記號一定不留。"""
    folder = tmp_path / "run"
    project = written_project(folder)
    marker, args = folder / folder_files.STOP_FILE, argparse.Namespace(folder=folder)
    if old:
        marker.write_text("old-stop\n", encoding="utf-8")
    codes, seen, checked = list[int](), list[bool](), list[bool]()
    pressed: list[Future[None]] = []
    snapshot, check = cli._stop_marker_state, cli._check_inputs

    def stop(when: str) -> None:
        if when == at:
            codes.append(cli._stop(args))

    def physics(path: Path) -> str:
        stop("before_check")
        return project.physics_identity

    def checking(found: DirectProject) -> None:
        check(found)
        stop("during_check")
        checked.append(True)

    def reading(path: Path) -> tuple[int, int, bytes] | None:
        found = snapshot(path)
        if at == "after_snapshot" and checked:  # 這時命令列拿著記號鎖，另一條線按的停止要排在它後面
            pressed.append(executor.submit(stop, at))
        return found

    def spawn(target: Path, mode: str, descriptor: int, **rest: object) -> int:
        stop("before_spawn")
        for waiting in pressed:
            waiting.result(WAIT_S)
        seen.append(marker.exists())
        return 0

    for name, replacement in (("_physics_now", physics), ("_check_inputs", checking), ("_stop_marker_state", reading), ("_spawn_and_wait", spawn)):
        monkeypatch.setattr(cli, name, replacement)
    with ThreadPoolExecutor() as executor:
        code = cli.main(["resume", str(folder)])
    assert codes == [0] and marker.exists() and marker.read_text(encoding="utf-8") != "old-stop\n"
    early = at in ("before_check", "during_check")
    assert (code, seen) == ((cli.EXIT_STOPPED, []) if early else (0, [True]))


# ---- 計算行程的狀態檔：中斷與估不出來 ----

type _Written = Callable[..., None]


def _resumed(folder: Path, problem: Callable[[DirectProject], GradientProblem] = _hand) -> int:
    with case.hand_engine(problem, worker):
        return worker.run_worker(folder, "resume")


def _breaking_status(monkeypatch: pytest.MonkeyPatch, state: str, *, written: bool) -> None:
    """寫狀態檔寫到 ``state`` 那一次收到終止訊號：``written`` 是那一份已經寫下去了沒有。"""
    real: _Written = worker._status

    def status(folder: Path, now: str, *rest: object, **more: object) -> None:
        if now != state or written:
            real(folder, now, *rest, **more)
        if now == state:
            raise KeyboardInterrupt
    monkeypatch.setattr(worker, "_status", status)


def test_an_interrupt_right_after_running_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """剛寫下「計算中」就被打斷：回 3、狀態改成被中斷，搜尋一步都沒走；不可卡在計算中，也不可從計算行程漏出來。"""
    folder = tmp_path / "run"
    written_project(folder)
    _breaking_status(monkeypatch, "running", written=True)
    reached: list[object] = []
    monkeypatch.setattr(worker, "resume_search", lambda *given, **rest: reached.append(given))
    assert _resumed(folder) == worker.EXIT_STOPPED and reached == []
    assert (_status(folder).state, _status(folder).message) == ("interrupted", "中斷（終止訊號）")


def test_an_interrupt_while_writing_finished_is_caught(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """正要寫「完成」時被打斷也接得住：狀態檔讀得懂、不是計算中，算好的結果檔還在，再接續就完成。"""
    folder = tmp_path / "run"
    written_project(folder)
    with monkeypatch.context() as patch:
        _breaking_status(patch, "finished", written=False)
        assert _resumed(folder) == worker.EXIT_STOPPED
    assert _status(folder).state == "interrupted" and (folder / folder_files.RESULT_FILE).is_file()
    assert _resumed(folder) == worker.EXIT_DONE and _status(folder).state == "finished"


def test_a_swallowed_signal_comes_back_at_the_next_stop_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """終止訊號被底層程式吞掉時，下一次查停止要再認出來；不然按停止沒反應。沒收到訊號的對照照常跑完。"""
    folder = tmp_path / "run"
    written_project(folder)

    def swallowing(place: Path, project: DirectProject, engine: object, *, should_stop: StopCheck) -> None:
        with pytest.raises(KeyboardInterrupt):  # 這裡就是把例外吞掉的那一層
            worker._interrupt(signal.SIGTERM, None)
        should_stop()
        pytest.fail("查停止時沒有再認出終止訊號")

    monkeypatch.setattr(worker, "resume_search", swallowing)
    try:
        assert _resumed(folder) == worker.EXIT_STOPPED
    finally:
        worker._INTERRUPTED.clear()
    assert (_status(folder).state, _status(folder).message) == ("interrupted", "中斷（終止訊號）")
    monkeypatch.undo()
    assert _resumed(folder) == worker.EXIT_DONE


class _Steep(HandObjective):
    """分數算得出來、斜率不是有限的數。"""

    def __init__(self, slope: float) -> None:
        super().__init__({SIGMA: case.HAND_CURVE})
        self._slope = slope

    def aosr_compiled_evaluator(self, theta: jax.Array) -> tuple[tuple[jax.Array, SolvedAux], jax.Array]:
        found, gradient = super().aosr_compiled_evaluator(theta)
        return found, jnp.full_like(gradient, self._slope)


@pytest.mark.parametrize("why", ["start", "gradient", "gradient_inf", "template"])
def test_a_search_without_an_estimate_stops_the_same_way_every_time(tmp_path: Path, capsys: pytest.CaptureFixture[str], why: str) -> None:
    """整場估不出分數（起點沒分數、斜率不是數字、斜率無限大、換樣板的基準沒分數）：不當成當機，兩次都回 3、記停止、講明原因與
    「接續也一樣、要換輸入」，不叫人接續；還沒有分數的列一列都不寫。"""
    folder = tmp_path / "run"
    written_project(folder)
    objective = HandObjective({SIGMA: case.HAND_CURVE}, blank=(0.0, 1e9)) if why == "start" else _Steep(float("nan") if why == "gradient" else float("inf"))

    def problem(project: DirectProject) -> GradientProblem:
        return _without_a_template_estimate(folder) if why == "template" else hand_problem(project, objective)

    reason = "換樣板基準重調起點不可估" if why == "template" else "起點不可估"
    assert [_resumed(folder, problem) for _ in range(2)] == [worker.EXIT_STOPPED] * 2
    status, said = _status(folder), capsys.readouterr().err
    assert (status.state, status.stop_reason) == ("stopped", reason) and status.message is not None
    for text in (status.message, *said.splitlines()):
        assert reason in text and "決定性的，接續會得到同一個結果；要換輸入或設定" in text and "接續用 resume" not in text
    assert (len(case.documents(folder / "ledger.jsonl")) == 1) is (why != "template") and not (folder / "result.json").exists()


SMALL: Final = {"descent": {"max_steps": 4}, "retune": {"steps": 2}, "candidates": {"max_rounds": 1}, "templates": {"max_rounds": 1}}
ALLOWED: Final = {"x0": ("glass_wool_48k", "glass_wool_24k")}


def _without_a_template_estimate(folder: Path) -> GradientProblem:
    """第一段照常算完，到換樣板才估不出分數。"""
    made = case.FolderCase(SMALL, allowed=ALLOWED)
    problem = made.problem()
    blank = problem.templates._replace(objective_for=lambda designs: case.bowl_for(designs, blank=lambda theta: True).objective())
    return problem._replace(templates=blank)


# ---- 進度檔：計算行程每算完一次就寫，搜尋頁照它講算到哪 ----

class _Watched(NamedTuple):
    """跑完一場：離開碼、最後狀態、標準錯誤、兩本帳（扣秒數）、每一次查停止那一刻讀到的東西、最後留下的檔名。"""

    code: int
    state: str
    stderr: str
    books: tuple[list[Record], list[Record]]
    seen: list[Record]
    left: list[str]


def _watched(folder: Path, *, stop_at: int | None = None, blocked: bool = False) -> _Watched:
    """``blocked`` 讓進度檔寫不進去（它的暫存檔名被一個資料夾佔住）；``stop_at`` 是第幾次查停止時叫停。"""
    made, seen, errors = case.FolderCase(SMALL, allowed=ALLOWED), list[Record](), io.StringIO()
    written_project(folder)
    if blocked:
        (folder / f".{folder_files.SEARCH_PROGRESS_FILE}.tmp").mkdir()

    def requested(place: Path) -> StopCheck:
        def check() -> bool:
            progress, books = place / folder_files.SEARCH_PROGRESS_FILE, (place / "ledger.jsonl", place / "templates.jsonl")
            rows = [len(case.documents(path)) - 1 if path.exists() else 0 for path in books]
            seen.append({"progress": _json(progress) if progress.exists() else None, "status": _json(place / "status.json"),
                         "ledger_rows": rows[0], "template_rows": rows[1]})
            return len(seen) == stop_at
        return check

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(worker, "stop_requested", requested)
        patch.setattr(sys, "stderr", errors)
        code = _resumed(folder, lambda project: made.problem())
    templates = folder / "templates.jsonl"
    books = (case.without_seconds(folder / "ledger.jsonl"), case.without_seconds(templates) if templates.exists() else [])
    return _Watched(code, _status(folder).state, errors.getvalue(), books, seen, sorted(path.name for path in folder.iterdir()))


@pytest.fixture(scope="module")
def whole(tmp_path_factory: pytest.TempPathFactory) -> _Watched:
    return _watched(tmp_path_factory.mktemp("progress") / "run")


def _phases(case_seen: _Watched) -> dict[str, list[Record]]:
    """每次查停止時讀到的進度，照段分組；還沒有進度檔的那幾次不算。"""
    found: dict[str, list[Record]] = {}
    for item in case_seen.seen:
        if item["progress"] is not None:
            progress = cast(Record, item["progress"])
            found.setdefault(str(progress["phase"]), []).append(progress | {name: item[name] for name in ("status", "ledger_rows", "template_rows")})
    return found


def test_progress_moves_and_every_step_lands_in_the_ledger(whole: _Watched) -> None:
    """抓第一段整段沒有進度（#2137）：次數一次一次往上、時間不倒退；開始時刻就是狀態檔那一格。每走完一步帳本就多一列（#2217）：
    第一次求值之前一列都沒有，之後只增不減、一次最多一列，不是整段算完才一起寫。"""
    assert (whole.code, whole.state) == (0, "finished"), whole.stderr
    descent = _phases(whole)["descent"]
    counts = [cast(int, item["ledger_rows"]) for item in descent]
    assert len(descent) >= 3 and counts[:2] == [0, 1] and counts[-1] >= 3
    assert all(after - before in (0, 1) for before, after in zip(counts, counts[1:], strict=False))
    assert [item["evaluations"] for item in descent] == list(range(len(descent)))
    times = [str(item["last_finished_at"]) for item in descent[1:]]
    assert times == sorted(times) and all(cast(float, item["last_seconds"]) >= 0 for item in descent[1:])
    assert all(item["started_at"] == cast(Record, item["status"])["started_at"] for item in descent)


def test_every_later_segment_reports_too(whole: _Watched) -> None:
    """抓後面幾段沒接：收尾重調、調厚度、換材料種類都有次數，次數跟帳本決定列記的對得上（最後一次還沒算完，少一）；
    收尾重調跟往下走是同一個單位、重做的起點不變，之後每一輪自己一個；換材料種類那一輪還沒寫帳本就有進度。"""
    found = _phases(whole)
    assert {"descent", "retune", "rounds", "templates"} <= set(found)
    for phase, book in zip(("rounds", "templates"), whole.books, strict=True):
        decision = next(cast(dict[str, int], row["decision"]) for row in book if row.get("decision"))
        assert [item["evaluations"] for item in found[phase]] == list(range(decision["round_evaluations"])), phase
        assert {item["round_number"] for item in found[phase]} == {1}
    assert {item["template_rows"] for item in found["templates"]} == {0}
    assert {item["redo_from"] for item in found["retune"]} == {found["descent"][0]["redo_from"]}
    assert all(item["redo_from"] == item["phase_started_at"] for phase in ("rounds", "templates") for item in found[phase])


def test_the_page_believes_every_progress_the_worker_really_writes(whole: _Watched, tmp_path: Path) -> None:
    """搜尋頁會擋掉前後矛盾的進度；計算行程真的寫出來的每一份都不准被誤殺，換一個開始時刻的（別的行程留下的）才不採信。"""
    path = tmp_path / folder_files.SEARCH_PROGRESS_FILE
    for item in whole.seen:
        status, progress = cast(Record, item["status"]), cast(Record, item["progress"])
        path.write_text(json.dumps(progress), encoding="utf-8")
        launched = datetime.fromisoformat(str(status["started_at"])).timestamp()
        shown = cast(Record, search_now(tmp_path, status, launched)["search_now"])
        assert shown["phase"] == progress["phase"] and shown["lines"], item
        assert search_now(tmp_path, status | {"started_at": "2026-01-01T00:00:00+00:00"}, launched) == {}


def test_progress_never_changes_the_calculation(whole: _Watched, tmp_path: Path) -> None:
    """抓進度寫不進去時計算跟著失敗、帳本不同，或停止檢查被多問少問：寫不進去那一場照常跑完、兩本帳逐列相同、只講一次；
    喊停的那一次就停；收尾之後進度檔不留在資料夾裡。"""
    blocked, stopped = _watched(tmp_path / "blocked", blocked=True), _watched(tmp_path / "stopped", stop_at=4)
    assert (blocked.code, blocked.state) == (0, "finished"), blocked.stderr
    assert blocked.stderr.count("進度寫不進去") == 1 and all(item["progress"] is None for item in blocked.seen)
    assert blocked.books[0] == whole.books[0] and len(blocked.seen) == len(whole.seen)
    assert [row | {"base_ledger_sha256": None} for row in blocked.books[1]] == [row | {"base_ledger_sha256": None} for row in whole.books[1]]
    assert (stopped.code, stopped.state, len(stopped.seen)) == (3, "stopped", 4)
    assert not any("search-progress" in name for case_seen in (whole, stopped) for name in case_seen.left)


# ---- 方案檔：編碼、開跑途中換掉、核對途中換掉 ----

def test_a_scheme_that_is_not_utf8_is_refused_on_both_sides(tmp_path: Path) -> None:
    """編碼壞掉的方案檔，命令列讀面片那一支與計算行程讀方案那一支都要拒收；同一份內容存成 UTF-8 兩邊都收。"""
    path, compute = tmp_path / "scheme.json", direct_start.cpu_compute(1)
    document = scheme_document(bare=True) | {"scheme_id": "自編小房間"}
    request = _request(path)

    def by_worker() -> None:
        with case.hand_engine(_hand, worker), direct_start.prepared(request, compute, root=tmp_path, on_step=lambda place: None):
            pass

    for encoding, refused in (("utf-8", False), ("big5", True)):
        path.write_text(json.dumps(document, ensure_ascii=False), encoding=encoding)
        for read in (lambda: scheme_surfaces(path), by_worker):
            with pytest.raises(UnicodeDecodeError) if refused else contextlib.nullcontext():
                read()


def test_a_scheme_swapped_during_the_checks_is_never_mixed_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    """開跑前檢期間方案檔被換掉：這一場從頭到尾只用開頭讀到的那一份（摘要、資料夾名、喇叭與座位都是舊的那份），新的一格都沒混進來；
    之後檔案已經不是那一份，搜尋與接續都拒收、不出結果。"""
    path, staging = tmp_path / "scheme.json", tmp_path / "root" / ".start-hand"
    path.write_text(json.dumps(scheme_document(bare=True)), encoding="utf-8")
    first, request = file_sha256(path), _request(path)
    staging.mkdir(parents=True)
    (staging / folder_files.REQUEST_FILE).write_text(request.model_dump_json(), encoding="utf-8")
    moved = scheme_document(bare=True)
    speakers = cast(dict[str, Record], moved["speakers"])
    kept = dict(speakers["left"])
    speakers["left"]["x"] = 1.4
    used: list[tuple[DirectProject, direct_start.DirectEngine]] = []

    def searching(folder: Path, project: DirectProject, engine: direct_start.DirectEngine, *, should_stop: StopCheck) -> None:
        used.append((project, engine))

    monkeypatch.setattr(worker, "run_search", searching)
    with case.hand_engine(_hand, worker, before_named=lambda: _save(path, moved)):
        assert worker.run_worker(staging, "start") == worker.EXIT_DONE, capsys.readouterr().err
    ((project, engine),) = used
    folder = tmp_path / "root" / project.gradient_id
    assert file_sha256(path) != first and project.scheme_sha256 == first and _json(folder / "project.json")["scheme_sha256"] == first
    speaker = engine.plan.setup.room.scheme.speakers["left"]
    assert {"x": speaker.x, "y": speaker.y, "z": speaker.z} == kept and speaker.x != 1.4
    assert float.fromhex(project.source_points["left"][0]) == kept["x"]
    with pytest.raises(ValueError, match="方案檔.*跟開始時不同"):
        direct_start.check_inputs(project)
    before = {item.name: item.read_bytes() for item in folder.iterdir()}
    assert cli.main(["resume", str(folder)]) == cli.EXIT_FAILED and "跟開始時不同" in capsys.readouterr().err
    assert {item.name: item.read_bytes() for item in folder.iterdir()} == before


@pytest.mark.parametrize("changed", [False, True], ids=("same-settings", "other-template-settings"))
def test_a_scheme_swapped_while_being_checked_cannot_slip_through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: bool) -> None:
    """接續與終點核輸入只准讀一次方案檔：讀完摘要那一刻換掉，往下算的仍是核過的那一份，不可核甲算乙。
    專案記的換樣板設定跟現在不同時，同一個換法之下照樣拒收、講要從頭重跑。"""
    project = written_project(tmp_path / "run")
    path, real, swapped = Path(project.scheme_path), Path.read_bytes, list[bool]()
    kept = scheme_from_document(json.loads(path.read_bytes()))
    moved = scheme_document(bare=True)
    cast(dict[str, Record], moved["speakers"])["left"]["x"] = 1.4

    def reading(self: Path) -> bytes:
        content = real(self)
        if self == path and not swapped:
            swapped.append(True)
            _save(path, moved)
        return content

    monkeypatch.setattr(Path, "read_bytes", reading)
    if changed:
        with pytest.raises(ValueError, match="換樣板設定.*從頭重跑"):
            direct_start.check_inputs(project.model_copy(update={"template_settings_fingerprint": "7" * 64}))
    else:
        assert direct_start.check_inputs(project).setup.room.scheme.speakers == kept.speakers
    assert swapped == [True]
    with pytest.raises(ValueError, match="方案檔.*跟開始時不同"):
        direct_start.check_inputs(project)


# ---- 終點用的用途、踩線的白話 ----

def test_the_final_schemes_carry_the_purpose_of_the_search(tmp_path: Path) -> None:
    """匯出的方案寫搜尋評分時用的用途，不是方案檔原本那個；兩份 04 才用同一套標準。"""
    folder = tmp_path / "run"
    project = written_project(folder)
    path = Path(project.scheme_path)
    _save(path, _json(path) | {"purpose": OTHER_PURPOSE})
    fields = project.model_dump() | {"scheme_sha256": file_sha256(path)}
    project = DirectProject.model_validate(fields | {"gradient_id": direct_gradient_id(DirectProject.model_construct(None, **fields))})
    write_json_atomic(folder / folder_files.PROJECT_FILE, project)
    start_search(folder, _hand(project), should_stop=None)
    found = direct_start.final_schemes(folder)
    assert _json(path)["purpose"] == OTHER_PURPOSE != project.purpose
    assert (found.chosen.purpose, found.original.purpose) == (project.purpose, project.purpose)
    assert found.chosen.scheme_id != found.original.scheme_id and found.chosen.scene != found.original.scene


def test_a_breach_says_which_item_and_by_how_much_in_plain_words() -> None:
    """踩到硬底線：講哪一項、最差多少、上限多少、哪兩支聲道、哪個座位；不印英文代碼，也不說成不可估。認不得的代碼照印，不吞掉。"""
    digest = "a" * 64
    costs: dict[str, float | None] = dict.fromkeys(_FORMAL_LABELS, 1.5)
    level = FloorBreach(reason="channel_matching_level_worst_beyond_limit", worst=9.5, limit=4.0, unit="dB", roles=("left", "right"), receiver_id="main")
    tilt = FloorBreach(reason="channel_matching_tilt_worst_beyond_limit", worst=1.75, limit=1.5, unit="dB/oct", roles=("left", "right"),
                       receiver_id="seat_7")
    plain = FormalScores(status=CandidateStatus.RANKABLE, total=12.0, categories=costs, states=dict.fromkeys(costs, "costed"))
    out = plain.model_copy(update={"status": CandidateStatus.ELIMINATED, "total": None, "floor_breaches": (level, tilt)})

    def said(chosen: FormalScores) -> list[str]:
        runs = [FormalRun(scheme_file=f"{name}.json", scheme_sha256=mark * 64, report_file=f"{name}-04.json", report_sha256=digest, key=mark * 64,
                          scores=scores) for name, mark, scores in (("chosen", "b", chosen), ("original", "c", plain))]
        return endpoint_lines(DirectEndpointRecord.model_construct(
            None, chosen=runs[0], original=runs[1], finished_at="2026-12-30T00:00:00+00:00", engine_commit=None, search_total=12.0,
            pressure_gap=None, exported_scheme="chosen.json", exported_scheme_sha256="b" * 64, seconds=None))

    lines = said(out)
    place = lines.index("  選定規格超過硬底線，正式評分淘汰、不排名：")
    assert lines[place + 1:place + 3] == ["    聲道音量差超線：最差 9.5 dB，上限 4 dB（左聲道對右聲道，座位 main）",
                                          "    聲道傾斜差超線：最差 1.75 dB／八度，上限 1.5 dB／八度（左聲道對右聲道，座位 seat_7）"]
    total = next(line for line in lines if line.startswith("  總分"))
    assert "選定規格 沒有總分（淘汰）、原牆 12" in total and "原牆超過硬底線" not in "\n".join(lines)
    assert not re.search(r"eliminated|beyond_limit|not_evaluated|\bleft\b|\bright\b", "\n".join(lines))
    assert "超過硬底線" not in "\n".join(said(plain))
    unknown = out.model_copy(update={"floor_breaches": (FloorBreach(reason="brand_new_code"),)})
    assert "    brand_new_code" in said(unknown)


# ---- 終點探針的環境（#1051；原 test_six_category_endpoint） ----


def test_endpoint_probe_uses_worker_environment_without_cpu_pins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """父考卷即使釘住 AVX2，探針也必須跟不繼承釘選的正式工作行程一致。"""
    pins = {'NPY_DISABLE_CPU_FEATURES': 'X86_V4 AVX512_ICL AVX512_SPR',
            'OPENBLAS_CORETYPE': 'Haswell', 'XLA_FLAGS': '--xla_cpu_max_isa=AVX2'}
    for name, value in pins.items():
        monkeypatch.setenv(name, value)
    env = endpoint_probe_env(tmp_path)
    assert not (pins.keys() & env.keys())
    assert env['JAX_PLATFORMS'] == 'cpu' and env['JAX_ENABLE_X64'] == 'true'
    assert all(env[name] == '1' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
