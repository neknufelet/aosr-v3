"""#1098 網頁替新切法建替身：真的建模命令列（小房間）經工作管理器開、留出驗證、准用閘門、換名進格子；
停止、驗證沒過、格子已有、忙碌互擋、進度與「推估」、網址。

真跑的幾題開本機行程代替服務（``_local_launcher``），建模命令列真的匯出完整模型、真的建、真的驗，抽法與留出組數
一律照產品設定檔、一組都不少：
- 照產品預設的停止值建：這間小房間留出驗證沒過（殘差在抽到的候選上先達標就停）→ 不放進格子、閘門拒收、網頁照實回；
- 這一次建模給更嚴的停止殘差（只在這一次生效、記進建模帳）：留出全跑、真的全過才放進格子，搜尋那一道閘門收。
其餘題開服務那一層換成假的（``test_gui_gradient_jobs.FakeLauncher``），狀態與檔案由考卷寫。
"""
from __future__ import annotations

import asyncio, errno, json, math, os, shutil
import signal, subprocess, sys, threading, time
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import httpx
import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.gradient import run, surrogate_build
from aosr.gradient.fixed_candidates import CandidateVerdict
from aosr.gradient.surrogate_build import _commit, _install, _rebuild_hint, _record_check, _Run, _StopGate
from aosr.gradient.surrogate_fixed_checks import FIXED_CHECKS_FILE, read_record
from aosr.gradient.surrogate_files import (
    ESTIMATE_LABEL, FIXED_ROUNDS_FILE, MODEL_FILE, PROGRESS_FILE, RESULT_FILE, STAGE_DIR, TRAINING_FILE, FixedCheckRound,
    RoundRecord, SurrogateProgress, SurrogateResult, estimate, fixed_round_lines, read_fixed_rounds,
)
from aosr.gui import gradient_exec
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_jobs import ActionRefused, GradientJobs, JobBusy, LaunchFailed, Launcher, NeedsSurrogate
from aosr.gui.gradient_plan import GradientRequest, PlanRefused
from aosr.gui.surrogate_builds import BUILD_UNIT_PREFIX, RETIRED_DIR, RUNNING_STATES, STATE_TEXTS, SurrogateBuilds, SurrogateRequest
from aosr.gui.material_editor import user_library_path
from aosr.gui.surrogate_slots import SLOTS_DIR, SURROGATE_FILE, missing_parts, slot_dir, slot_key, surrogate_path
from aosr.materials import library
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_build import STOP_BUDGET, STOP_RESIDUAL_MET
from aosr.physics.fem_reduced_check import points_hex
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import operators_path
from aosr.reporting.fem_reduced_scheme import export_operators
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._local_launcher import LocalLauncher
from tests.engine._material_gradient_zones_case import scheme
from tests.engine._scheme_cache import shared_json
from tests.engine.test_gui_gradient_jobs import FakeLauncher, mixed_newlines
from tests.engine.test_material_gradient_library import _ENTRY, FIXED, USER, _fixed, _optimizable
from tests.engine.test_surrogate_purpose_gate import receipt_text

NAME = "zoned"
Record = dict[str, object]
RUNNING = ("preparing", "building", "fixed_checking", "validating", "checking", "installing", "stopping")
WAIT_S = 300.0
STOP_NOTE_LOG_LINES = 60
STOP_NOTE_WORDS = ("KeyboardInterrupt", "Exception ignored", "Traceback")
# 考卷把顯卡藏起來：建替身照規定表要用顯卡、用不了就停（老闆 12-04），所以這裡明確選退回處理器、而且不准單核。
QUICK = SurrogateRequest(device="cpu", workers=2, dense_threads=1)
# 這一次建模的停止殘差（#1603 起等於設定檔預設 1e-4）；暫存區實量：這間小房間 160 次停、九組留出全過（帶能量 0.0003 dB）。
STRICT = QUICK.model_copy(update={"stop_residual": 1e-4})
# 比預設鬆的停止殘差：這間小房間殘差先達標就停、留出沒過（考「沒過不放進格子」那一題用）。
LOOSE = QUICK.model_copy(update={"stop_residual": 1e-2})


def _data(tmp_path: Path, case: Scheme | None = None, *, search: bool = True, allowed: tuple[str, ...] | None = None) -> Path:
    data_dir = tmp_path / "data"
    (data_dir / "schemes").mkdir(parents=True)
    (data_dir / "designs").mkdir()
    base = scheme() if case is None else case
    (data_dir / "schemes" / f"{NAME}.json").write_text(base.model_dump_json(), encoding="utf-8")
    zones = {"x0": {"right": ZoneDesign(mode="search", allowed=allowed)}} if search else {}
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones=zones), base)
    return data_dir


def _managers(data_dir: Path, launcher: Launcher) -> tuple[GradientJobs, SurrogateBuilds]:
    jobs = GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock())
    return jobs, SurrogateBuilds(jobs)


def _wait(builds: SurrogateBuilds, build_id: str, until: Callable[[Record], bool] | None = None) -> Record:
    deadline = time.monotonic() + WAIT_S
    while True:
        view = builds.get(build_id)
        if (until(view) if until is not None else view["state"] not in RUNNING):
            return view
        assert time.monotonic() < deadline, view
        time.sleep(0.05)


def _slot_npz(data_dir: Path) -> Path:
    return surrogate_path(data_dir, scheme())


# ---- 真跑：建好、放進格子、搜尋的閘門收 ----

def _shared_build(tmp_path_factory: pytest.TempPathFactory, worker_id: str, key: str, *,
                  allowed: tuple[str, ...] | None = None,
                  entries: tuple[library.LibraryEntry, ...] = ()) -> tuple[Path, SurrogateBuilds, Record]:
    root = tmp_path_factory.getbasetemp() if worker_id == "master" else tmp_path_factory.getbasetemp().parent
    directory = root / key
    def produce() -> str:
        if directory.exists(): shutil.rmtree(directory)
        directory.mkdir(parents=True)
        data_dir = _data(directory, allowed=allowed)
        if entries:
            _library(data_dir, *entries)
        _, builds = _managers(data_dir, LocalLauncher(directory, hide_gpu=True))
        # 准用清單有固定材料：建替身要帶開跑選項（#1128，網頁一律帶表單上那一份）；這裡帶開跑預設那一組。
        view = _wait(builds, str(builds.start(NAME, STRICT.model_copy(update={"search": GradientRequest()}))["build_id"]))
        assert view["state"] == "installed", view
        return json.dumps({"directory": str(directory), "data_dir": str(data_dir), "view": view})
    payload = cast(Record, json.loads(shared_json(tmp_path_factory, worker_id, key, produce)))
    data_dir = Path(str(payload["data_dir"]))
    _, builds = _managers(data_dir, LocalLauncher(Path(str(payload["directory"])), hide_gpu=True))
    return data_dir, builds, cast(Record, payload["view"])


@pytest.fixture(scope="module")
def installed(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, SurrogateBuilds, Record]:
    return _shared_build(tmp_path_factory, worker_id, "gui-surrogate-installed-v1")


def test_build_installs_a_surrogate_the_search_gate_accepts(installed: tuple[Path, SurrogateBuilds, Record]) -> None:
    """抓建好的替身開跑時被拒（網格、物理身分、座標、空氣、面片序、頻率軸任一格跟搜尋開跑那一套不同），
    或只是三件檔案在、其實沒核過：這裡用搜尋開跑同一組閘門函式、在考卷行程裡重算完整模型再核一次。"""
    data_dir, _, view = installed
    npz = _slot_npz(data_dir)
    assert missing_parts(npz) == [] and operators_path(npz).is_file() and (npz.parent / TRAINING_FILE).is_file()
    base = scheme()
    operators = export_operators(base, capabilities=load_capabilities(config_path("capabilities.toml")),
                                 directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    points = run.SchemePoints(points_hex(operators.source_points), points_hex(operators.receiver_points))
    model = run.gated_surrogate(npz, mesh_hash=operators.mesh_hash, physics_identity=operators.physics_identity,
                                points=points, purpose=base.purpose)
    run.check_surrogate_matches_scheme(model, base, points)
    run.check_surrogate_axis_covers_scoring(model, base, run.search_objective_settings(base.purpose).stage_one)
    result = cast(Record, view["result"])
    assert result["verdict"] == "installed" and result["within_contract"] is True
    assert result["slot"] == str(npz.parent) and result["retired"] is None
    assert view["estimate"] is None and view["actions"] == {"stop": False}
    # 沒用顯卡就提醒（#1591，老闆 12-03）：這裡明確選了退回處理器，結果檔記原因與實際核數（規定表比對過）、網頁那一句一定在。
    assert result["device"] == "cpu" and "指定用處理器" in str(result["device_reason"])
    assert "實際：處理器 2 核" in str(result["device_reason"])
    assert "沒用顯卡" in str(view["device_warning"]) and "指定用處理器" in str(view["device_warning"])


def test_installed_build_records_progress_and_settings(installed: tuple[Path, SurrogateBuilds, Record]) -> None:
    """抓進度檔沒記到每一輪、這一次的停止殘差沒記進建模帳（替身身分）或連預算也被換掉、行程數沒照請求、
    留出組數不是產品設定那一份（少跑幾組就等於挑會過的樣本）。"""
    from aosr.config.fem_reduced import load_reduced_model_settings
    from aosr.config.surrogate_training import load_surrogate_training_settings
    from aosr.physics.fem_reduced_store import load_reduced

    _, _, view = installed
    progress = SurrogateProgress.model_validate(view["progress"])
    reduced = load_reduced_model_settings(config_path("fem_reduced.toml"))
    # 這一次的值跟預設相同（#1603 起）；跟預設不同的值有記進進度檔，由 LOOSE 那一題考。
    assert progress.max_full_solves == reduced.max_full_solves and progress.stop_residual == STRICT.stop_residual
    ledger = load_reduced(_slot_npz(installed[0])).ledger
    assert ledger.settings == reduced.model_copy(update={"stop_residual": STRICT.stop_residual})
    assert progress.workers == QUICK.workers and progress.dense_threads == 1 and progress.patches == 7
    # 進度檔的秩記交出去的替身（收過一次基底）；每輪那一格是選點時長大中的基底，只會比較大或一樣。
    assert progress.rounds and progress.rank == ledger.rank <= progress.rounds[-1].rank and progress.stop_reason == STOP_RESIDUAL_MET
    sampling = load_surrogate_training_settings(config_path("surrogate_training.toml"))
    training = json.loads((_slot_npz(installed[0]).parent / TRAINING_FILE).read_text(encoding="utf-8"))
    removed_holdouts = {"全部原牆"} & {item["label"] for item in training["training"]}
    # 固定三組：全部原牆、各家族中間值輪流、各家族中間規格輪流（#2162，夾在最薄與最厚之間的 100、150 mm）。
    assert progress.holdout_sets == 3 + sampling.holdout.random_sets - len(removed_holdouts)
    assert progress.holdout_sets is not None and progress.axis_points is not None
    assert progress.validation_total == progress.validation_done == progress.holdout_sets * progress.axis_points
    assert len(training["holdout"]) == progress.holdout_sets and len(training["training"]) == progress.training_sets
    assert "全部原牆" not in {item["label"] for item in training["holdout"]}


def test_search_start_finds_the_built_surrogate(installed: tuple[Path, SurrogateBuilds, Record], tmp_path: Path) -> None:
    """抓建好放進格子之後，網頁開搜尋還是說要先建替身、或命令列指向別處。"""
    data_dir = shutil.copytree(installed[0], tmp_path / "data")
    launcher = FakeLauncher()
    jobs, _ = _managers(data_dir, launcher)
    view = jobs.start(NAME, GradientRequest(device="cpu"))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    argv = launcher.launched[0][1]
    assert argv[argv.index("--surrogate") + 1] == str(_slot_npz(data_dir)) and view["state"] == "checking"


def test_existing_slot_needs_replace(installed: tuple[Path, SurrogateBuilds, Record]) -> None:
    """抓格子已有替身還照樣重建（之後換名會蓋掉一份核過的替身）。"""
    _, builds, _ = installed
    with pytest.raises(ActionRefused, match="replace"):
        builds.start(NAME, STRICT)


def test_install_moves_the_old_slot_aside_only_when_told(tmp_path: Path) -> None:
    """抓格子已有東西卻直接蓋掉、或給了搬去哪卻把舊的刪掉（舊的要整份搬走、內容不動）。"""
    stage, slot, retired = tmp_path / "stage", tmp_path / "slots" / "key", tmp_path / "retired" / "key-old"
    for folder, text in ((stage, "new"), (slot, "old")):
        folder.mkdir(parents=True)
        (folder / SURROGATE_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(FileExistsError, match="--replace"):
        _install(stage, slot, None)
    assert (slot / SURROGATE_FILE).read_text(encoding="utf-8") == "old" and stage.is_dir()
    assert _install(stage, slot, retired) == str(retired)
    assert (slot / SURROGATE_FILE).read_text(encoding="utf-8") == "new" and not stage.exists()
    assert (retired / SURROGATE_FILE).read_text(encoding="utf-8") == "old"


def _slot_pair(tmp_path: Path) -> tuple[Path, Path, Path]:
    stage, slot, retired = tmp_path / "stage", tmp_path / "slots" / "key", tmp_path / "retired" / "key-old"
    for folder, text in ((stage, "new"), (slot, "old")):
        folder.mkdir(parents=True)
        (folder / SURROGATE_FILE).write_text(text, encoding="utf-8")
    return stage, slot, retired


def test_install_puts_the_old_slot_back_when_the_new_one_cannot_go_in(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """抓舊的搬走之後新的換不進去（跨磁碟換名失敗）時格子空掉：舊的要搬回格子、原本的錯照報、新的留在原地。"""
    stage, slot, retired = _slot_pair(tmp_path)
    rename = Path.rename

    def failing(self: Path, target: Path) -> Path:
        if self == stage:
            raise OSError(errno.EXDEV, "模擬跨磁碟換名失敗")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", failing)
    with pytest.raises(OSError, match="跨磁碟"):
        _install(stage, slot, retired)
    assert (slot / SURROGATE_FILE).read_text(encoding="utf-8") == "old" and not retired.exists()
    assert (stage / SURROGATE_FILE).read_text(encoding="utf-8") == "new"


def test_install_says_where_the_old_slot_is_when_it_cannot_go_back(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """抓新的換不進去、舊的也搬不回去時只報第二個錯（命令列只印最外層）：兩次失敗與舊的現在在哪裡都要講。"""
    stage, slot, retired = _slot_pair(tmp_path)
    rename = Path.rename

    def failing(self: Path, target: Path) -> Path:
        if self == stage:
            raise OSError(errno.EXDEV, "模擬跨磁碟換名失敗")
        if self == retired:
            raise PermissionError(errno.EACCES, "模擬搬回被拒")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", failing)
    with pytest.raises(OSError) as raised:
        _install(stage, slot, retired)
    message = str(raised.value)
    assert "跨磁碟" in message and "搬回被拒" in message and str(retired) in message and str(slot) in message
    assert (retired / SURROGATE_FILE).read_text(encoding="utf-8") == "old" and not slot.exists()
    assert (stage / SURROGATE_FILE).read_text(encoding="utf-8") == "new"


def _stop_now(gate: _StopGate, seen: int) -> None:
    """真的送 SIGTERM 給自己，等主緒的處理函式跑完（擋住時記下；沒擋住時在這裡丟 KeyboardInterrupt）。"""
    os.kill(os.getpid(), signal.SIGTERM)
    deadline = time.monotonic() + 5.0
    while len(gate.deferred) == seen and time.monotonic() < deadline:
        time.sleep(0.001)
    assert len(gate.deferred) == seen + 1, "停止訊號沒有被記下"


@pytest.mark.parametrize("moment", ["退舊之後", "入新之後", "寫判決途中"])
def test_stop_during_install_is_recorded_not_obeyed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moment: str) -> None:
    """抓換名進格子途中被停打斷：退舊之後被停格子空掉、入新之後被停判決沒寫（新替身在格子裡卻回「被停」）；
    放進去之後晚到的停止也不准把它翻成被停。對照：還沒開始提交時同一種處理函式照常打斷（另一個閘：打斷過的閘會記著停止，
    之後的提交照停，見 :func:`test_stop_swallowed_before_install_still_stops`）。"""
    stage, slot, retired = _slot_pair(tmp_path)
    gate = _StopGate()
    previous = signal.signal(signal.SIGTERM, _StopGate())
    try:
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5.0)
        signal.signal(signal.SIGTERM, gate)
        rename = Path.rename
        source = {"退舊之後": slot, "入新之後": stage}.get(moment)

        def stopping(self: Path, target: Path) -> Path:
            moved = rename(self, target)
            if self == source:
                _stop_now(gate, 0)
            return moved

        recorded: list[str | None] = []

        def record(retired_text: str | None) -> None:
            if moment == "寫判決途中":
                _stop_now(gate, 0)
            recorded.append(retired_text)

        monkeypatch.setattr(Path, "rename", stopping)
        try:
            _commit(gate, stage, slot, retired, record)
            monkeypatch.undo()
            _stop_now(gate, 1)
        except KeyboardInterrupt:  # 讓它變成這一題紅，不要把整場考試停掉
            pytest.fail(f"放進格子途中（{moment}）或放進去之後被停打斷了")
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert recorded == [str(retired)] and gate.deferred == [signal.SIGTERM, signal.SIGTERM]
    assert (slot / SURROGATE_FILE).read_text(encoding="utf-8") == "new"
    assert (retired / SURROGATE_FILE).read_text(encoding="utf-8") == "old" and not stage.exists()


class _StopsInDel:
    """被回收時對自己送 SIGTERM、在 ``__del__`` 裡等處理函式跑：處理函式丟的中斷落在 ``__del__`` 裡，Python 只印
    「Exception ignored」就吞掉——#1666 雲端那一次就是這樣落在 JAX 的 ``_xla_gc_callback``（垃圾回收的回呼）裡。"""

    def __del__(self) -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5.0)


def _swallowed_stop(gate: _StopGate, monkeypatch: pytest.MonkeyPatch) -> None:
    """裝上閘、讓一次停止落在 ``__del__`` 裡被吞掉，並確認真的被吞掉（而不是一路丟到這一題）。"""
    swallowed: list[type[BaseException] | None] = []
    with monkeypatch.context() as patch:
        patch.setattr(sys, "unraisablehook", lambda raised: swallowed.append(raised.exc_type))
        previous = signal.signal(signal.SIGTERM, gate)
        try:
            holder: list[object] = [_StopsInDel()]
            holder.clear()
        finally:
            signal.signal(signal.SIGTERM, previous)
    assert swallowed == [KeyboardInterrupt], swallowed


def test_stop_swallowed_before_install_still_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓 #1666 雲端那一次：停止送到了，中斷卻落在會被吞掉的地方，建模照跑、一路放進格子（狀態「已放進格子」、離開碼 0）。
    被吞掉的停止要在提交前照停：格子還是舊的、新的留在原地、判決不寫。"""
    stage, slot, retired = _slot_pair(tmp_path)
    gate = _StopGate()
    _swallowed_stop(gate, monkeypatch)
    recorded: list[str | None] = []
    with pytest.raises(KeyboardInterrupt):
        _commit(gate, stage, slot, retired, recorded.append)
    assert recorded == []
    assert (slot / SURROGATE_FILE).read_text(encoding="utf-8") == "old"
    assert (stage / SURROGATE_FILE).read_text(encoding="utf-8") == "new" and not retired.exists()


def test_stop_swallowed_mid_build_stops_at_the_next_progress_write(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """被吞掉的停止不等到提交：建模、驗證每寫一次進度就看一次，下一次寫進度就停，進度檔不寫成停之後的樣子。"""
    gate = _StopGate()
    _swallowed_stop(gate, monkeypatch)
    monkeypatch.setattr(surrogate_build, "STOPS", gate)
    now = time.time()
    progress = surrogate_build._Progress(tmp_path / PROGRESS_FILE, SurrogateProgress(
        phase="validating", started_at=now, phase_started_at=now, updated_at=now, workers=1, patches=1,
        max_full_solves=8, stop_residual=1e-4, validation_done=0, validation_total=4))
    with pytest.raises(KeyboardInterrupt):
        progress.validation(1, 4)
    assert SurrogateProgress.model_validate_json((tmp_path / PROGRESS_FILE).read_text(encoding="utf-8")).validation_done == 0


def test_stop_swallowed_before_a_refusal_ends_as_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """被吞掉的停止之後驗證沒過或閘門不收：不准寫成「沒過／不收」的判決，照停（結果檔不寫）。"""
    gate = _StopGate()
    _swallowed_stop(gate, monkeypatch)
    monkeypatch.setattr(surrogate_build, "STOPS", gate)
    with pytest.raises(KeyboardInterrupt):
        surrogate_build._result(tmp_path, cast(SurrogateResult, None))
    assert not (tmp_path / RESULT_FILE).exists()


# ---- 真跑：預算給太小、留出驗證不過 ----

def test_starved_build_fails_validation_and_never_enters_the_slot(tmp_path: Path) -> None:
    """抓留出驗證沒過也放進格子、或結果沒照實寫兩個差與兩把尺；搜尋開跑要照舊回「要先建替身」。"""
    data_dir = _data(tmp_path)
    _, builds = _managers(data_dir, LocalLauncher(tmp_path, hide_gpu=True))
    view = _wait(builds, str(builds.start(NAME, QUICK.model_copy(update={"max_full_solves": 8}))["build_id"]))
    assert view["state"] == "not_validated", view
    result = SurrogateResult.model_validate(view["result"])
    assert result.within_contract is False and result.full_solves == 8 and result.stop_reason == STOP_BUDGET
    assert set(result.rulers) == {"score", "band"} and "沒有放進格子" in result.message and "只報不判" in result.message
    assert "加大完整解預算" in result.message
    assert not slot_dir(data_dir, scheme()).exists()
    stage = tmp_path / "data" / SLOTS_DIR / "builds" / str(view["build_id"]) / "work" / STAGE_DIR
    assert receipt_path(stage / MODEL_FILE).is_file() and not operators_path(stage / MODEL_FILE).exists()
    jobs, _ = _managers(data_dir, FakeLauncher())
    with pytest.raises(NeedsSurrogate):
        jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


# ---- 真跑：產品預設的停止值、這間小房間留出驗證沒過 ----

def test_loose_stop_fails_holdouts_here_and_the_gate_refuses_it(tmp_path: Path) -> None:
    """停止殘差比預設鬆（預算、抽法、留出組數一格不換）：這間小房間殘差在抽到的候選上先達標就停，留出沒過。
    抓沒過也放進格子、閘門照樣收、網頁沒照實回（判決、分數與帶能量兩個差、兩把尺、重建有沒有用），或開搜尋不再要求先建替身。"""
    from aosr.config.fem_reduced import load_reduced_model_settings
    from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated

    data_dir = _data(tmp_path)
    _, builds = _managers(data_dir, LocalLauncher(tmp_path, hide_gpu=True))
    view = _wait(builds, str(builds.start(NAME, LOOSE)["build_id"]))
    assert view["state"] == "not_validated", view
    result = SurrogateResult.model_validate(view["result"])
    reduced = load_reduced_model_settings(config_path("fem_reduced.toml"))
    progress = SurrogateProgress.model_validate(view["progress"])
    assert progress.stop_residual == LOOSE.stop_residual and progress.max_full_solves == reduced.max_full_solves
    assert result.stop_reason == STOP_RESIDUAL_MET and result.within_contract is False
    measured = {"score": math.inf if result.score_error is None else result.score_error,
                "band": max(math.inf if value is None else value for value in result.band_db_by_seat.values())}
    over = [name for name, ruler in result.rulers.items() if measured[name] > ruler]
    assert over and "加預算沒用" in result.message and "stop_residual" in result.message
    assert not slot_dir(data_dir, scheme()).exists()
    stage = data_dir / SLOTS_DIR / "builds" / str(view["build_id"]) / "work" / STAGE_DIR / MODEL_FILE
    base = scheme()
    operators = export_operators(base, capabilities=load_capabilities(config_path("capabilities.toml")),
                                 directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    points = run.SchemePoints(points_hex(operators.source_points), points_hex(operators.receiver_points))
    with pytest.raises(ReducedModelNotValidated):
        run.gated_surrogate(stage, mesh_hash=operators.mesh_hash, physics_identity=operators.physics_identity,
                            points=points, purpose=base.purpose)
    jobs, _ = _managers(data_dir, FakeLauncher())
    with pytest.raises(NeedsSurrogate):
        jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_rebuild_hint_says_whether_a_bigger_budget_can_help() -> None:
    """抓殘差先達標才停的也叫人加預算重建（固定種子，重建結果一模一樣，白等）。"""
    assert "加大完整解預算" in _rebuild_hint(STOP_BUDGET)
    residual = _rebuild_hint(STOP_RESIDUAL_MET)
    assert "加預算沒用" in residual and "一模一樣" in residual


# ---- 真跑：產品預設的抽法、留出驗證中途停 ----

def test_stopping_mid_validation_discards_the_build(tmp_path: Path) -> None:
    """抓停了還繼續、停完沒留離開碼 3、或建到一半的被放進格子；用產品預設的抽法（留出組數照設定檔）。"""
    data_dir = _data(tmp_path)
    _, builds = _managers(data_dir, LocalLauncher(tmp_path, hide_gpu=True))
    build_id = str(builds.start(NAME, QUICK)["build_id"])
    running = _wait(builds, build_id, lambda view: view["state"] == "validating" or view["state"] not in RUNNING)
    assert running["state"] == "validating", running
    estimate_view = cast(Record, running["estimate"])
    assert estimate_view["label"] == ESTIMATE_LABEL
    stop_at = time.time()
    stopped = builds.stop(build_id)
    assert stopped["state"] == "stopping"
    view = _wait(builds, build_id)
    assert view["state"] == "stopped" and view["exit_code"] == 3, _stop_note(data_dir, view, stop_at)
    assert not slot_dir(data_dir, scheme()).exists() and view["result"] is None


def _stop_note(data_dir: Path, view: Record, stop_at: float) -> str:
    """停了卻沒停成時印的證據（雲端 12-04 兩次：一次照樣放進格子離開碼 0、一次離開碼 1，本機重現不出來）：狀態、離開碼、
    按停止的時刻與進度檔最後的階段（停止晚到 installing 之後、還是早就送到卻被吞掉）、外層收到過哪些訊號（離開碼小檔的
    signals；空的＝停止根本沒送到外層）、建模輸出最後幾行與整份裡講中斷、被吞掉的例外、堆疊的那幾行，以及跑考卷這個行程
    此刻擋著哪些訊號（子行程繼承遮罩：這裡擋著 SIGTERM，外層就收不到停止）。只讀、不改判；讀證據本身出錯只記一行，
    不蓋掉原本的斷言。"""
    progress = cast(Record | None, view.get("progress")) or {}
    lines = [f"狀態 {view['state']}、離開碼 {view['exit_code']}、錯誤 {view.get('error')}、說明 {view.get('notes')}",
             f"按停止 {stop_at:.3f}；進度檔階段 {progress.get('phase')}（{progress.get('phase_started_at')} 起，"
             f"最後更新 {progress.get('updated_at')}）；結果檔 {view.get('result')}"]
    try:
        steps = data_dir / SLOTS_DIR / "builds" / str(view["build_id"]) / "steps"
        for path in sorted(steps.glob("*.exit.json")):
            lines.append(f"{path.name}：{path.read_text(encoding='utf-8', errors='replace')}")
        for path in sorted(steps.glob("*.log")):
            log = path.read_text(encoding="utf-8", errors="replace").splitlines()
            marked = [f"  第 {number} 行：{line}" for number, line in enumerate(log, 1)
                      if any(word in line for word in STOP_NOTE_WORDS)]
            lines += [f"{path.name} 裡講中斷、被吞掉的例外、堆疊的行（{len(marked)} 行）：", *marked]
            tail = log[-STOP_NOTE_LOG_LINES:]
            lines += [f"{path.name} 最後 {len(tail)} 行：", *(f"  {line}" for line in tail)]
        status = Path("/proc/self/status")
        if status.exists():
            lines += [line for line in status.read_text(encoding="utf-8").splitlines() if line.startswith("SigBlk")]
    except (OSError, KeyError) as error:
        lines.append(f"讀證據本身出錯：{type(error).__name__}：{error}")
    return "\n".join(lines)


# ---- 假的開服務層：忙碌、開建前核對、狀態、網址 ----

def _fake(tmp_path: Path, case: Scheme | None = None, *, search: bool = True
          ) -> tuple[Path, FakeLauncher, GradientJobs, SurrogateBuilds]:
    data_dir = _data(tmp_path, case, search=search)
    launcher = FakeLauncher()
    jobs, builds = _managers(data_dir, launcher)
    return data_dir, launcher, jobs, builds


def _finish(data_dir: Path, launcher: FakeLauncher, view: Record, code: int | None) -> None:
    launcher.active.discard(str(view["unit"]))
    path = data_dir / SLOTS_DIR / "builds" / str(view["build_id"]) / "steps" / "0.exit.json"
    gradient_exec.write_exit(path, gradient_exec.StepExit(exit_code=code, error=None, finished_at=time.time()))


def _work(data_dir: Path, view: Record) -> Path:
    work = data_dir / SLOTS_DIR / "builds" / str(view["build_id"]) / "work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def _progress(**fields: object) -> SurrogateProgress:
    base: Record = {"phase": "building", "started_at": 1000.0, "phase_started_at": 1010.0, "updated_at": 1100.0,
                    "workers": 4, "patches": 7, "dofs": 3389, "axis_points": 94, "training_sets": 41, "holdout_sets": 9,
                    "max_full_solves": 600, "stop_residual": 0.001, "full_solves": 96, "rank": 267,
                    "snapshot_seconds": 48.0,
                    "rounds": [RoundRecord(round=0, full_solves=64, rank=200, max_residual=0.5, elapsed_s=40.0),
                               RoundRecord(round=1, full_solves=96, rank=267, max_residual=0.02, elapsed_s=70.0)]}
    return SurrogateProgress.model_validate(base | fields)


def test_command_line_snapshots_the_scheme_and_goes_through_the_wrapper(tmp_path: Path) -> None:
    """抓命令列指向網頁會再改的方案檔、沒走包一層、沒指到這份切法的格子、少了能力表，或服務名不在共用前綴底下
    （不在就躲過「整台一次一跑」）。"""
    data_dir, launcher, _, builds = _fake(tmp_path)
    view = builds.start(NAME, SurrogateRequest(max_full_solves=900, stop_residual=1e-4, workers=2, dense_threads=3))
    unit, argv, env, _ = launcher.launched[0]
    assert unit.startswith(BUILD_UNIT_PREFIX) and unit == view["unit"]
    assert argv[1:3] == ["-m", "aosr.gui.gradient_exec"] and argv[argv.index("--") + 1:][1:3] == ["-m", "aosr.gradient.surrogate_build"]
    snapshot = Path(argv[argv.index("--scheme") + 1])
    assert snapshot.parent.name == view["build_id"] and snapshot.read_text(encoding="utf-8") == (
        data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")
    assert argv[argv.index("--slot") + 1] == str(slot_dir(data_dir, scheme()))
    assert argv[argv.index("--capabilities") + 1] == str(config_path("capabilities.toml").resolve())
    for flag, value in (("--max-full-solves", "900"), ("--stop-residual", "0.0001"), ("--workers", "2"),
                        ("--dense-threads", "3")):
        assert argv[argv.index(flag) + 1] == value
    assert "--replace" not in argv and "--materials" not in argv and "--settings" not in argv
    assert "--device" not in argv  # 沒選＝auto：建替身照規定表用顯卡（compute_devices.toml）
    launcher.active.clear()
    slot_dir(data_dir, scheme()).mkdir(parents=True)
    replacing = builds.start(NAME, SurrogateRequest(replace=True))
    argv = launcher.launched[1][1]
    retired = Path(argv[argv.index("--replace") + 1])
    assert retired.parent == data_dir.resolve() / SLOTS_DIR / RETIRED_DIR
    assert retired.name == f"{replacing['slot_key']}-{replacing['build_id']}"
    assert "--stop-residual" not in argv and "--max-full-solves" not in argv
    assert env["OPENBLAS_NUM_THREADS"] == "1" and view["state"] == "preparing"


def test_one_heavy_job_on_the_machine_both_ways(tmp_path: Path) -> None:
    """抓搜尋在跑時照樣開建模、或建模在跑時照樣開搜尋（整台一張顯卡、記憶體只夠一件）。"""
    data_dir, launcher, jobs, builds = _fake(tmp_path)
    launcher.active.add("aosr-gradient-0123456789abcdef0123456789abcdef-0")
    with pytest.raises(JobBusy):
        builds.start(NAME, QUICK)
    launcher.active.clear()
    view = builds.start(NAME, QUICK)
    slot = _slot_npz(data_dir)
    slot.parent.mkdir(parents=True)
    for path in (slot, slot.with_suffix(".manifest.json")):
        path.write_text("{}", encoding="utf-8")
    receipt_path(slot).write_text(receipt_text(scheme().purpose), encoding="utf-8")
    with pytest.raises(JobBusy) as busy:
        jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert busy.value.job_id == view["unit"]
    with pytest.raises(JobBusy):
        builds.start(NAME, QUICK.model_copy(update={"replace": True}))


def test_refuses_before_launching_what_the_search_would_refuse(tmp_path: Path) -> None:
    """抓開建前不擋搜尋開跑一定會拒的情況（白等幾個小時才知道不能用）。"""
    _, launcher, _, builds = _fake(tmp_path, scheme(), search=False)
    with pytest.raises(PlanRefused, match="沒有任何一區交給搜尋"):
        builds.start(NAME, QUICK)
    assert launcher.launched == []


def test_a_scheme_saved_without_a_low_frequency_axis_builds_on_the_formal_search_axis(tmp_path: Path) -> None:
    """抓方案輸入頁存的方案（沒有低頻軸）建不了替身、開不了搜尋（#1348：老闆 11-28 卡在這裡）；
    交給命令列的快照要寫正式擺位搜尋軸、格子跟寫明這條軸的方案同一格，方案檔本身不動。"""
    base = scheme()
    blank = base.model_copy(update={"scene": base.scene.model_copy(update={"low_frequency_axis": None})})
    formal = base.model_copy(update={"scene": base.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH_48})})
    data_dir, launcher, _, builds = _fake(tmp_path, blank)
    saved = (data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8")
    view = builds.start(NAME, QUICK)
    argv = launcher.launched[0][1]
    snapshot = Scheme.model_validate_json(Path(argv[argv.index("--scheme") + 1]).read_text(encoding="utf-8"))
    assert snapshot.scene.low_frequency_axis is LowFrequencyAxis.SEARCH_48 and snapshot == formal
    assert argv[argv.index("--slot") + 1] == str(slot_dir(data_dir, formal)) and view["slot_key"] == slot_key(formal)
    assert (data_dir / "schemes" / f"{NAME}.json").read_text(encoding="utf-8") == saved


def test_build_snapshot_keeps_the_saved_bytes(tmp_path: Path) -> None:
    """抓換行混雜的方案檔：建替身的快照被讀寫換成 LF（跟搜尋開跑同一個讀法，#1349 審查）。"""
    data_dir, launcher, _, builds = _fake(tmp_path)
    saved = data_dir / "schemes" / f"{NAME}.json"
    raw = mixed_newlines(json.loads(saved.read_text(encoding="utf-8")))
    saved.write_bytes(raw)
    builds.start(NAME, QUICK)
    argv = launcher.launched[0][1]
    assert Path(argv[argv.index("--scheme") + 1]).read_bytes() == raw


def test_states_from_files_and_service(tmp_path: Path) -> None:
    """抓階段字不照進度檔、停了沒說「停止中」、服務不見了沒分清停止與中斷、離開碼與判決對不起來。"""
    data_dir, launcher, _, builds = _fake(tmp_path)
    first = builds.start(NAME, QUICK)
    (_work(data_dir, first) / PROGRESS_FILE).write_text(_progress().model_dump_json(), encoding="utf-8")
    view = builds.get(str(first["build_id"]))
    assert view["state"] == "building" and cast(Record, view["estimate"])["label"] == ESTIMATE_LABEL
    assert builds.stop(str(first["build_id"]))["state"] == "stopping" and launcher.stopped == [first["unit"]]
    launcher.active.clear()
    assert builds.get(str(first["build_id"]))["state"] == "stopped"
    with pytest.raises(ActionRefused):
        builds.stop(str(first["build_id"]))
    second = builds.start(NAME, QUICK)
    launcher.active.clear()
    assert builds.get(str(second["build_id"]))["state"] == "interrupted"
    third = builds.start(NAME, QUICK)
    _finish(data_dir, launcher, third, 1)
    assert builds.get(str(third["build_id"]))["state"] == "failed"
    fourth = builds.start(NAME, QUICK)
    result = SurrogateResult(verdict="not_validated", message="沒過", stop_reason="預算停止、殘差目標未達", full_solves=8,
                             rank=32, build_seconds=1.0, within_contract=False, finished_at=time.time())
    (_work(data_dir, fourth) / RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")
    _finish(data_dir, launcher, fourth, 4)
    assert builds.get(str(fourth["build_id"]))["state"] == "not_validated"
    fifth = builds.start(NAME, QUICK)
    (_work(data_dir, fifth) / RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")
    _finish(data_dir, launcher, fifth, 0)
    assert builds.get(str(fifth["build_id"]))["state"] == "failed"  # 離開碼 0 卻沒有「放進格子」的判決：不當成好了
    listed = cast(list[Record], builds.listing()["builds"])
    assert [item["build_id"] for item in listed] == [fifth["build_id"], fourth["build_id"], third["build_id"],
                                                     second["build_id"], first["build_id"]]
    # 放進格子途中按了停：命令列只記下不打斷、照常寫 installed、離開碼 0——網頁要說「放進格子」，不說「已停止」
    sixth = builds.start(NAME, QUICK)
    assert builds.stop(str(sixth["build_id"]))["state"] == "stopping"
    installed = result.model_copy(update={"verdict": "installed", "within_contract": True})
    (_work(data_dir, sixth) / RESULT_FILE).write_text(installed.model_dump_json(), encoding="utf-8")
    _finish(data_dir, launcher, sixth, 0)
    assert builds.get(str(sixth["build_id"]))["state"] == "installed"


def test_build_view_warns_whenever_the_full_solves_ran_without_the_gpu(tmp_path: Path) -> None:
    """抓建替身沒用顯卡卻沒提醒（老闆 12-03：不然一直用 CPU 算也沒人發現）：照進度檔、有結果檔就照結果檔。"""
    data_dir, _, _, builds = _fake(tmp_path)
    view = builds.start(NAME, QUICK)
    build_id, work = str(view["build_id"]), _work(data_dir, view)
    assert builds.get(build_id)["device_warning"] is None  # 進度檔還沒寫：還不知道用哪個裝置，不先亂說
    progress = work / PROGRESS_FILE
    progress.write_text(_progress(device="gpu", device_reason="顯卡剩 9000 MiB").model_dump_json(), encoding="utf-8")
    assert builds.get(build_id)["device_warning"] is None
    progress.write_text(_progress(device="cpu", device_reason="顯卡只剩 900 MiB").model_dump_json(), encoding="utf-8")
    assert "沒用顯卡（顯卡只剩 900 MiB）" in str(builds.get(build_id)["device_warning"])
    progress.write_text(_progress().model_dump_json(exclude={"device", "device_reason"}), encoding="utf-8")
    assert "舊紀錄沒寫原因" in str(builds.get(build_id)["device_warning"])  # 舊進度檔沒有這兩格＝CPU
    result = SurrogateResult(verdict="installed", message="好了", stop_reason="抽到的候選殘差都在停止值內", full_solves=96,
                             rank=267, build_seconds=70.0, device="gpu", device_reason="顯卡剩 9000 MiB",
                             within_contract=True, finished_at=1200.0)
    (work / RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")
    assert builds.get(build_id)["device_warning"] is None


def test_launch_failure_is_recorded(tmp_path: Path) -> None:
    data_dir, launcher, _, builds = _fake(tmp_path)
    launcher.fail = "沒有使用者層的 systemd"
    with pytest.raises(LaunchFailed):
        builds.start(NAME, QUICK)
    listed = cast(list[Record], builds.listing()["builds"])
    assert len(listed) == 1 and listed[0]["state"] == "failed" and listed[0]["error"] == "沒有使用者層的 systemd"
    assert not slot_dir(data_dir, scheme()).exists()


def test_preview_shows_slot_defaults_history_and_latest(tmp_path: Path) -> None:
    """抓開建前看不到格子在不在、預設預算與行程數、這台機器前幾次花了多久、這份切法最近一次建模。"""
    data_dir, launcher, _, builds = _fake(tmp_path)
    preview = builds.preview(NAME, SurrogateRequest())
    defaults = cast(Record, preview["defaults"])
    assert preview["found"] is False and preview["exists"] is False and preview["latest"] is None
    assert defaults == {"max_full_solves": 1000, "stop_residual": 0.0001, "workers": 4}
    assert preview["history"] == [] and ESTIMATE_LABEL in str(preview["estimate_note"])
    view = builds.start(NAME, QUICK)
    work = _work(data_dir, view)
    (work / PROGRESS_FILE).write_text(_progress(phase="installing").model_dump_json(), encoding="utf-8")
    result = SurrogateResult(verdict="installed", message="好了", stop_reason="抽到的候選殘差都在停止值內", full_solves=96,
                             rank=267, build_seconds=70.0, validation_seconds=30.0, within_contract=True,
                             finished_at=1200.0)
    (work / RESULT_FILE).write_text(result.model_dump_json(), encoding="utf-8")
    _finish(data_dir, launcher, view, 0)
    again = builds.preview(NAME, SurrogateRequest())
    assert cast(Record, again["latest"])["state"] == "installed"
    history = cast(list[Record], again["history"])
    assert len(history) == 1 and history[0]["total_seconds"] == 200.0 and history[0]["patches"] == 7


def test_estimate_is_labelled_and_extrapolates_measured_seconds() -> None:
    """抓推估沒標「推估」、建模段沒把留出驗證算進去、或留出驗證段不照已量的速度外推。"""
    preparing = estimate(_progress(phase="preparing", rounds=[], snapshot_seconds=None, full_solves=0), 1100.0)
    assert preparing["label"] == ESTIMATE_LABEL and preparing["remaining_s"] is None
    building = estimate(_progress(), 1100.0)
    # 最近一輪 30 秒、補 32 次；預算還剩 504 次＝16 輪；留出 9×94 點 × 每次 0.5 秒
    assert building["build_remaining_s"] == 16 * 30.0 and building["validation_remaining_s"] == 9 * 94 * 0.5
    assert building["remaining_s"] == 16 * 30.0 + 9 * 94 * 0.5 and building["elapsed_s"] == 100.0
    validating = estimate(_progress(phase="validating", phase_started_at=1000.0, validation_done=100,
                                    validation_total=846), 1050.0)
    assert validating["remaining_s"] == pytest.approx((846 - 100) * 0.5)
    assert estimate(_progress(phase="checking"), 1100.0)["remaining_s"] == 0.0
    # 系統時間被往回調（現在比開始還早）：不給負秒數
    assert estimate(_progress(), 900.0)["elapsed_s"] == 0.0
    rolled = estimate(_progress(phase="validating", phase_started_at=1000.0, validation_done=100, validation_total=846), 900.0)
    assert rolled["remaining_s"] == 0.0 and rolled["elapsed_s"] == 0.0


def _serve(data_dir: Path, launcher: FakeLauncher, scenario: Callable[[httpx.AsyncClient], Awaitable[None]]) -> None:
    async def go() -> None:
        app = create_app(GuiSettings(engine_commit="a" * 40, data_dir=data_dir, gradient_launcher=launcher))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            await scenario(client)
    asyncio.run(go())


def test_routes_plan_start_read_stop_and_errors(tmp_path: Path) -> None:
    """抓網址沒接上、錯誤碼混在一起（格式錯 400、在忙 409、格子已有 409、沒這一次 404、沒這份方案 404）。"""
    data_dir, launcher, _, _ = _fake(tmp_path)

    async def scenario(client: httpx.AsyncClient) -> None:
        plan = await client.post(f"/api/gradient/schemes/{NAME}/surrogate/plan", json={})
        assert plan.status_code == 200 and plan.json()["found"] is False
        bad = await client.post(f"/api/gradient/schemes/{NAME}/surrogate", json={"workers": 0})
        assert bad.status_code == 400 and "格式不對" in bad.json()["error"]
        started = await client.post(f"/api/gradient/schemes/{NAME}/surrogate", json={"workers": 1})
        assert started.status_code == 200, started.text
        build_id = started.json()["build_id"]
        busy = await client.post(f"/api/gradient/schemes/{NAME}/surrogate", json={})
        assert busy.status_code == 409 and busy.json()["busy"] == started.json()["unit"]
        read = await client.get(f"/api/gradient/surrogates/{build_id}")
        assert read.status_code == 200 and read.json()["state"] == "preparing"
        stopped = await client.post(f"/api/gradient/surrogates/{build_id}/stop", json={})
        assert stopped.status_code == 200 and stopped.json()["state"] == "stopping"
        listed = await client.get("/api/gradient/surrogates")
        assert [item["build_id"] for item in listed.json()["builds"]] == [build_id]
        assert (await client.get(f"/api/gradient/surrogates/{'0' * 32}")).status_code == 404
        assert (await client.post("/api/gradient/schemes/nope/surrogate/plan", json={})).status_code == 404
        launcher.active.clear()
        slot = _slot_npz(data_dir)
        slot.parent.mkdir(parents=True)
        slot.write_text("{}", encoding="utf-8")
        exists = await client.post(f"/api/gradient/schemes/{NAME}/surrogate", json={})
        assert exists.status_code == 409 and "replace" in exists.json()["error"]

    _serve(data_dir, launcher, scenario)


def test_web_process_never_imports_jax_with_the_build_modules(tmp_path: Path) -> None:
    """抓建替身那幾支把 JAX 拉進網頁行程（網頁只讀進度檔，不碰物理）。"""
    code = ("import sys; import aosr.gui.app, aosr.gui.surrogate_builds, aosr.gradient.surrogate_files; "
            "raise SystemExit(1 if 'jax' in sys.modules else 0)")
    env = forward_cpu_pins(child_process_env())
    env["TMPDIR"] = str(tmp_path)
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr


# ---- 材料庫的可最佳化材料（#1082 段 2-3c）：建模吃開跑同一份家族、訓練說明記涵蓋、開跑閘門核涵蓋 ----

def _library(data_dir: Path, *entries: library.LibraryEntry) -> None:
    user_library_path(data_dir).write_text(library.dump_user_library(entries), encoding="utf-8")


@pytest.fixture(scope="module")
def trained_with_library(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> tuple[Path, SurrogateBuilds, Record]:
    # x0 那一區的准用清單：產品家族、材料庫的可最佳化家族、材料庫的固定材料（2-3b 的固定材料候選）各一。
    return _shared_build(tmp_path_factory, worker_id, "gui-surrogate-library-v1",
                         allowed=("glass_wool_48k", USER, FIXED), entries=(_fixed(), _optimizable()))


def test_build_trains_the_library_families_and_the_search_accepts_it(
        trained_with_library: tuple[Path, SurrogateBuilds, Record], tmp_path: Path) -> None:
    """抓建模只抽設定檔那三個家族（材料庫的可最佳化材料沒訓練、留出也沒驗到）、准用清單的固定材料候選沒放進訓練與留出，
    或訓練說明沒記涵蓋、開跑照樣說要重建。"""
    data_dir = shutil.copytree(trained_with_library[0], tmp_path / "data")
    training = json.loads((_slot_npz(data_dir).parent / TRAINING_FILE).read_text(encoding="utf-8"))
    assert training["version"] == "aosr.gradient.surrogate_training.v2" and training["families"][-1] == USER
    assert [family["id"] for family in training["coverage"]["families"]][-1] == USER
    for group in ("training", "holdout"):
        assert any(face.get("family") == USER for entry in training[group] for face in entry["faces"].values())
    assert any(entry["label"].startswith(f"{USER} 中間值") for entry in training["holdout"])
    fixed, = training["coverage"]["fixed"]
    assert fixed["target"] == f"fixed:{FIXED}" and fixed["surfaces"] == ["x0@right"]
    for group in ("training", "holdout"):
        assert any(face.get("target") == f"fixed:{FIXED}" for entry in training[group] for face in entry["faces"].values())
    # #1082 段 2-8：裝進格子之前用開跑那一組起跑配置核過固定材料候選、留了紀錄（網頁預覽憑它才說可以直接開搜尋）。
    record = read_record(_slot_npz(data_dir).parent / FIXED_CHECKS_FILE)
    assert record is not None and [(row.target, row.passed) for row in record.checks] == [(f"fixed:{FIXED}", True)]
    launcher = FakeLauncher()
    jobs, _ = _managers(data_dir, launcher)
    preview = jobs.preview(NAME, GradientRequest(device="cpu"))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert cast(Record, preview["surrogate"])["found"] is True
    jobs.start(NAME, GradientRequest(device="cpu"))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    argv = launcher.launched[0][1]
    assert argv[argv.index("--surrogate") + 1] == str(_slot_npz(data_dir)) and "--materials" in argv


def test_search_refuses_materials_the_surrogate_was_not_trained_on(
        installed: tuple[Path, SurrogateBuilds, Record], trained_with_library: tuple[Path, SurrogateBuilds, Record], tmp_path: Path) -> None:
    """抓材料庫加了可最佳化材料（或把訓練過的那一筆改了流阻）之後，開跑照樣收下替身、在替身沒驗過的範圍走梯度；
    准用清單的固定材料換了阻抗也一樣；畫面要說「替身沒用這些材料訓練過，要重建」、走「要先建替身」那條路，不開服務。"""
    porous = _optimizable().porous.model_dump(mode="json")
    changed = _optimizable(porous={**porous, "flow_resistivity_pa_s_m2": 30000.0})
    panel = cast(library.FixedEntry, _ENTRY.validate_python(
        {**_fixed().model_dump(mode="json"), "material": {"kind": "constant_impedance", "impedance_pa_s_m": 6000.0}}))
    plain_dir, library_dir = shutil.copytree(installed[0], tmp_path / "installed"), shutil.copytree(trained_with_library[0], tmp_path / "library")
    for data_dir, entries, words in ((plain_dir, (_optimizable(),), "家族 rock_wool_60k 沒訓練過"),
                                     (library_dir, (_fixed(), changed), "rock_wool_60k 的材料內容跟訓練時不同"),
                                     (library_dir, (panel, _optimizable()), f"固定材料 fixed:{FIXED} 的內容跟訓練時不同")):
        before = user_library_path(data_dir).read_bytes() if user_library_path(data_dir).is_file() else None
        _library(data_dir, *entries)
        try:
            launcher = FakeLauncher()
            jobs, _ = _managers(data_dir, launcher)
            surrogate = cast(Record, jobs.preview(NAME, GradientRequest(device="cpu"))["surrogate"])  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
            assert surrogate["found"] is False and surrogate["missing"] == []
            assert str(surrogate["message"]).startswith("替身沒用這些材料訓練過，要重建：") and words in str(surrogate["message"])
            with pytest.raises(NeedsSurrogate, match=words) as refused:
                jobs.start(NAME, GradientRequest(device="cpu"))  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
            assert refused.value.slot == _slot_npz(data_dir).parent and launcher.launched == []
        finally:
            if before is None:
                user_library_path(data_dir).unlink()
            else:
                user_library_path(data_dir).write_bytes(before)


def test_build_hands_the_same_library_and_settings_to_the_command_line(tmp_path: Path) -> None:
    """抓建模的命令列沒拿到開跑同一份材料（材料庫複本、搜尋設定），或交的是網頁之後還會改的那一份；
    材料庫讀不進來時照樣開建（開跑會拒的，建模也先拒）。"""
    data_dir = _data(tmp_path)
    _library(data_dir, _fixed(), _optimizable())
    launcher = FakeLauncher()
    settings = config_path("material_gradient.toml")
    jobs = GradientJobs(data_dir, launcher=launcher, engine_commit="c" * 40, capabilities=config_path("capabilities.toml"),
                        scheme_lock=threading.RLock(), settings_path=settings)
    builds = SurrogateBuilds(jobs)
    view = builds.start(NAME, QUICK)
    argv = launcher.launched[0][1]
    copy = data_dir.resolve() / SLOTS_DIR / "builds" / str(view["build_id"]) / "materials.json"
    assert argv[argv.index("--materials") + 1] == str(copy)
    assert copy.read_bytes() == user_library_path(data_dir).read_bytes()
    assert argv[argv.index("--settings") + 1] == str(settings.resolve())
    launcher.active.clear()
    user_library_path(data_dir).write_text("{", encoding="utf-8")
    with pytest.raises(PlanRefused, match="使用者材料庫（materials.json）讀不進來"):
        builds.start(NAME, QUICK)
    assert len(launcher.launched) == 1


# ---- #1128：補訓練時的推估、每一次固定材料核對的數字、沒帶開跑選項不建 ----

def _demo_2_6c(**fields: object) -> SurrogateProgress:
    """2-6c 示範 20:36 那一刻的進度（build-final.json 的數字）：第 16 輪補到 576 次殘差到停止值，第 17 輪是補訓練換池
    只量殘差、沒解（秒數還含 14 分鐘的固定材料核對）。"""
    rounds = [RoundRecord(round=15, full_solves=544, rank=2145, max_residual=0.0116, elapsed_s=1832.5971104549244),
              RoundRecord(round=16, full_solves=576, rank=2272, max_residual=0.00094, elapsed_s=2014.033939926885),
              RoundRecord(round=17, full_solves=576, rank=2272, max_residual=0.0166, elapsed_s=2963.756234965287)]
    base: Record = {"phase": "building", "started_at": 1000.0, "phase_started_at": 3900.0, "updated_at": 4000.0,
                    "workers": 4, "patches": 13, "dofs": 102720, "axis_points": 188, "training_sets": 48, "holdout_sets": 12,
                    "max_full_solves": 1000, "stop_residual": 0.001, "full_solves": 576, "rank": 2272,
                    "snapshot_seconds": 1327.9626388428733 * 576 / 672, "rounds": rounds}
    return SurrogateProgress.model_validate(base | fields)


def test_extension_estimate_does_not_take_a_round_that_solved_nothing_as_one_solve_per_round() -> None:
    """抓 2-6c 那一句：補訓練換池那一輪沒解（完整解次數不變），推估把剩下 424 次當成 424 輪 × 950 秒＝407317 秒
    （約 113 小時，實際補三輪約 18 分）。往前找真的有補的那一輪；在補訓練時只推再補一輪（過了就停）。"""
    progress = _demo_2_6c()
    plain = estimate(progress, 4000.0)
    seconds = 2014.033939926885 - 1832.5971104549244
    assert plain["build_remaining_s"] == pytest.approx(math.ceil(424 / 32) * seconds)
    extending = estimate(progress, 4000.0, extending=True)
    assert extending["build_remaining_s"] == pytest.approx(seconds)
    assert extending["validation_remaining_s"] == plain["validation_remaining_s"]
    assert "過了就停" in str(extending["basis"]) and "最多再 14 輪" in str(extending["basis"])
    assert cast(float, extending["remaining_s"]) < 2 * 3600


def test_build_view_lists_every_fixed_check_and_estimates_the_extension(tmp_path: Path) -> None:
    """抓每一輪核對的數字沒處看（2-6c：只留最後一次，中間兩輪過不過查不到），或核過一次之後還照預算推估；
    材料庫有的印名字（不印代號），對不到的照印代號。"""
    data_dir, _, _, builds = _fake(tmp_path)
    view = builds.start(NAME, QUICK)
    work = _work(data_dir, view)
    (work / PROGRESS_FILE).write_text(_demo_2_6c().model_dump_json(), encoding="utf-8")
    assert builds.get(str(view["build_id"]))["fixed_checks"] == []
    rows = [FixedCheckRound(check=1, full_solves=576, rank=2272, target="fixed:glass_wool_48k_50mm_gap50", frequency_db=0.388, band_db=0.0047,
                            worst_hz=293.441, passed=False, seconds=840.0),
            FixedCheckRound(check=1, full_solves=576, rank=2272, target="fixed:b", frequency_db=0.1, band_db=0.001,
                            passed=True, seconds=830.0),
            FixedCheckRound(check=2, full_solves=608, rank=2397, target="fixed:glass_wool_48k_50mm_gap50", frequency_db=0.141, band_db=0.001,
                            passed=True, seconds=20.0)]
    (work / FIXED_ROUNDS_FILE).write_text("".join(row.model_dump_json() + "\n" for row in rows) + "not json\n",
                                          encoding="utf-8")
    seen = builds.get(str(view["build_id"]))
    assert seen["fixed_checks"] == [
        "固定材料核對第 1 次（完整解合計 576 次、秩 2272）：「48K 玻璃棉 50 mm＋50 mm 空腔」逐頻 0.388 dB、帶能量 0.0047 dB，沒過（最差在 293.441 Hz）；"
        "fixed:b 逐頻 0.1 dB、帶能量 0.001 dB，過了",
        "固定材料核對第 2 次（完整解合計 608 次、秩 2397）：「48K 玻璃棉 50 mm＋50 mm 空腔」逐頻 0.141 dB、帶能量 0.001 dB，過了"]
    assert "過了就停" in str(cast(Record, seen["estimate"])["basis"])


def test_build_without_the_search_options_is_refused_when_the_allowed_list_has_fixed_materials(tmp_path: Path) -> None:
    """抓 #1127 審查第 8 條：沒帶開跑選項就照預設算起跑配置核固定材料，建好了開跑可能照樣被拒；帶了就照建。
    沒有固定材料候選的切法照舊不用帶。"""
    data_dir = _data(tmp_path, allowed=("glass_wool_48k", FIXED))
    _library(data_dir, _fixed())
    launcher = FakeLauncher()
    _, builds = _managers(data_dir, launcher)
    with pytest.raises(PlanRefused, match="建替身要帶開跑那一組選項"):
        builds.start(NAME, QUICK)
    assert launcher.launched == []
    view = builds.start(NAME, QUICK.model_copy(update={"search": GradientRequest(mount="rigid")}))
    argv = launcher.launched[-1][1]
    assert argv[argv.index("--mount") + 1] == "rigid" and view["state"] == "preparing"
    _, plain = _fake(tmp_path / "plain")[2:]
    assert plain.start(NAME, QUICK)["state"] == "preparing"


def test_fixed_check_phase_has_its_own_name_and_counts_the_validation_after_it() -> None:
    """抓審查那一條：固定材料核對借用「留出驗證」的名字，推估只算核對剩下的點、漏掉後面真的留出驗證那一段。"""
    progress = _progress(phase="fixed_checking", phase_started_at=1000.0, validation_done=94, validation_total=188)
    seen = estimate(progress, 1094.0)
    after = cast(float, estimate(_progress(), 1100.0)["validation_remaining_s"])  # 留出驗證 9 組 × 94 點，照建模量到的速度
    assert seen["validation_remaining_s"] == pytest.approx(after)
    assert seen["remaining_s"] == pytest.approx((188 - 94) * 1.0 + after)
    assert "固定材料核對已解 94／188 點" in str(seen["basis"]) and "之後還有留出驗證" in str(seen["basis"])
    assert "固定材料核對" in STATE_TEXTS["fixed_checking"] and "fixed_checking" in RUNNING_STATES


def test_a_check_that_cannot_be_computed_is_written_as_such_and_never_stops_the_build(tmp_path: Path,
                                                                                     capsys: pytest.CaptureFixture[str]) -> None:
    """抓審查那一條：差值是非有限數（判決照沒過）時寫紀錄丟例外、整個建模失敗；寫不進去也一樣。紀錄只給人看。"""
    job = SimpleNamespace(work=tmp_path)
    model = SimpleNamespace(ledger=SimpleNamespace(full_solves=96, rank=267))
    verdicts = {"fixed:glass_wool_48k_50mm_gap50": SimpleNamespace(
        target="fixed:glass_wool_48k_50mm_gap50", surfaces=("x0",), alone=False, frequency_db=math.inf, band_db=math.nan,
        worst_hz=293.441, passed=False, seconds=840.0)}
    _record_check(cast("_Run", job), 1, cast("ReducedModel", model), cast("dict[str, CandidateVerdict]", verdicts))
    (row,) = read_fixed_rounds(tmp_path / FIXED_ROUNDS_FILE)
    assert (row.frequency_db, row.band_db, row.passed) == (None, None, False)
    assert fixed_round_lines([row]) == [
        "固定材料核對第 1 次（完整解合計 96 次、秩 267）：fixed:glass_wool_48k_50mm_gap50 逐頻 算不出來、帶能量 算不出來，"
        "沒過（最差在 293.441 Hz）"]
    _record_check(cast("_Run", SimpleNamespace(work=tmp_path / "missing")), 2, cast("ReducedModel", model),
                  cast("dict[str, CandidateVerdict]", verdicts))
    assert "固定材料核對第 2 次的紀錄沒寫進去（判決照常）" in capsys.readouterr().err


def test_build_gets_the_tied_pairs_only_when_a_fixed_material_is_allowed_on_three_surfaces(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """審查（#1103 r1-1）：綁定的兩片跟第三片都准用同一個固定材料時，開跑多核「兩片一起換」那一組；建替身不知道綁定就沒核、
    也補不到，網頁預覽說可以開、開跑沒過又叫你重建，重建還是一樣。建替身要拿到開跑那一份配對；用不到或配不起來照舊不給。"""
    _, _, jobs, builds = _fake(tmp_path)
    _, scheme_model, design = jobs.inputs(NAME)
    fixed = "fixed:glass_wool_48k_50mm_gap50"
    plans: list[bool] = []

    def plan(*args: object, pair: bool = True, **kwargs: object) -> tuple[object, object, object]:
        plans.append(pair)
        return SimpleNamespace(ties=(("y0", "yL"),)), None, None

    monkeypatch.setattr(jobs, "plan", plan)
    three = {"x0": ("none", fixed), "y0": (fixed,), "yL": (fixed,)}
    assert builds._tie_arguments(scheme_model, design, None, three) == ["--tie", "y0=yL"] and plans == [True]
    assert builds._tie_arguments(scheme_model, design, None, {"y0": (fixed,), "yL": (fixed,)}) == []
    assert builds._tie_arguments(scheme_model, design, None, {"x0": ("none",), "y0": ("none",), "yL": ("none",)}) == []
    assert plans == [True]

    def refused(*args: object, **kwargs: object) -> object:
        raise PlanRefused("配不起來")

    monkeypatch.setattr(jobs, "plan", refused)
    assert builds._tie_arguments(scheme_model, design, None, three) == []


def test_the_build_command_carries_the_tied_pairs_after_the_configuration(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """複查（#1103 r1-1）：建替身的命令列真的帶上 ``--tie``，接在起跑配置參數後面（只驗了配對怎麼算不夠，要驗它送出去）。"""
    _, _, jobs, builds = _fake(tmp_path)
    fixed = "fixed:glass_wool_48k_50mm_gap50"
    three = {"x0": ("none", fixed), "y0": (fixed,), "yL": (fixed,)}
    real = jobs.plan

    def plan(scheme: Scheme, design: DesignSettings | None, request: GradientRequest, *,
             pair: bool = True) -> tuple[object, object, object]:
        found, materials, entries = real(scheme, design, request, pair=False)
        return found.model_copy(update={"allowed": three, "ties": (("y0", "yL"),) if pair else ()}), materials, entries

    monkeypatch.setattr(jobs, "plan", plan)
    arguments = builds._checked(NAME)[-1]
    assert arguments[-2:] == ["--tie", "y0=yL"] and arguments.count("--tie") == 1
