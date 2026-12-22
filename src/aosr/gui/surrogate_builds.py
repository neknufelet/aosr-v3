"""網頁替新切法建替身（surrogate，縮減模型；#1098）：開建、讀進度與「要等多久」（推估）、停止。

一次建模＝ ``data_dir/surrogates/builds/<建模代號>/`` 一個資料夾：
- ``build.json``：方案代號、格子代號與路徑、請求、那一步的服務名與命令列；
- ``scheme.json``：開建那一刻方案的快照（命令列指向它，不指向網頁之後還會再存的那一份）；
- ``materials.json``：使用者材料庫有東西時，開建那一刻的複本（命令列 ``--materials`` 指向它；跟開跑同一個帶法，#1082 段 2-3c）；
- ``work/``：建模命令列（``aosr.gradient.surrogate_build``）的資料夾：``progress.json``、``result.json``、先建在這裡的 ``stage/``；
- ``steps/<第幾步>.log``、``steps/<第幾步>.exit.json``：輸出與離開碼（``gradient_exec`` 寫；建模只有第 0 步）。

建模跟搜尋共用開服務那一層（``GradientJobs.launcher``）、開跑鎖與服務名前綴：整台機器同時只跑一件第三階段的重計算，
建模中不能開搜尋、搜尋中不能開建模。建好、留出驗證兩把尺都過、搜尋開跑那一道准用閘門核過，命令列才把整份換名進格子
（``surrogate_slots.slot_dir``）；沒過就照實講、不放進格子，開跑照樣回「要先建替身」。停掉的建模不接續（要重來）。
格子裡已經有一份（例如被閘門拒收的舊替身）時，要請求裡說 ``replace``：新的核過才把舊的整份搬到 ``surrogates/retired/``。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.material_gradient import is_fixed_target
from aosr.config.paths import config_path
from aosr.config.surrogate_training import load_surrogate_training_settings
from aosr.gradient.surrogate_files import (
    EXIT_INSTALLED, EXIT_NOT_USABLE, EXIT_STOPPED, ESTIMATE_LABEL, FIXED_ROUNDS_FILE, PROGRESS_FILE, RESULT_FILE,
    SurrogateProgress, SurrogateResult, device_warning, estimate, fixed_round_lines, holdout_skip_text, read_fixed_rounds,
)
from aosr.gui.gradient_exec import StepExit, classify_launch_error, write_exit
from aosr.gui.gradient_jobs import (
    REPO_ROOT, UNIT_PREFIX, ActionRefused, GradientJobs, JobBusy, LaunchFailed, tail_lines, write_snapshot_atomic, write_text_atomic,
)
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, configuration_arguments, range_arguments
from aosr.gui.material_editor import USER_LIBRARY_NAME
from aosr.gui.zone_design import DesignSettings
from aosr.gui.problem_text import SchemeProblemsError, checked_scheme
from aosr.gui.own_files import own_files, scheme_files, surrogate_files
from aosr.gui.scheme_snapshot import snapshot_scheme
from aosr.gui.surrogate_reason import reason_card
from aosr.gui.surrogate_slots import SLOTS_DIR, SURROGATE_FILE, missing_parts, slot_dir, slot_key
from aosr.materials.library import LibraryEntry, builtin_entries, dump_user_library, load_library_snapshot
from aosr.reporting.scheme import Scheme, plan_room as is_plan_room
from aosr.runtime import child_process_env

BUILDS_DIR: Final = "builds"
RETIRED_DIR: Final = "retired"
BUILD_ID = re.compile(r"[0-9a-f]{32}\Z")
BUILD_VERSION: Final = "aosr.gui.surrogate_build.v1"
BUILD_UNIT_PREFIX: Final = f"{UNIT_PREFIX}surrogate-"
HISTORY_LIMIT: Final = 5
NO_SEARCH_TEXT: Final = ("准用清單有固定材料：建替身要帶開跑那一組選項（search；網頁按「建替身」會帶表單上現在的選項），"
                         "建替身才核得到搜尋真的要用的那一組起跑配置；沒帶就照預設核，建好了開跑也可能被拒，這次不建")

STATE_TEXTS: Final[dict[str, str]] = {
    "preparing": "建替身：匯出完整模型、算訓練與留出材料",
    "building": "建替身：完整解快照、補點、投影",
    "fixed_checking": "建替身：固定材料核對（准用清單的固定材料整條頻率軸完整解，跟替身比；沒過就補訓練再核）",
    "validating": "建替身：留出驗證（拿沒用來建的材料逐點完整解，跟替身比）",
    "checking": "建替身：用搜尋開跑那一道准用閘門核對",
    "installing": "建替身：放進這份切法的格子",
    "stopping": "停止中",
    "stopped": "已停止：建到一半的替身丟掉、不接續；要用得重新建",
    "interrupted": "服務不見了、沒留下離開碼（可能被強制結束或機器重開）；建到一半的不接續，要重新建",
    "failed": "建替身失敗（原因見輸出最後幾行）",
    "not_validated": "建好了但留出驗證沒過：這份替身不能用，沒有放進格子",
    "gate_refused": "建好、驗過，但搜尋開跑那一道准用閘門不收：沒有放進格子",
    "installed": "建好、留出驗證兩把尺都過、閘門核過，已放進這份切法的格子，可以開搜尋",
}
RUNNING_STATES: Final = ("preparing", "building", "fixed_checking", "validating", "checking", "installing", "stopping")


class SurrogateRequest(BaseModel):
    """開建時可以選的幾格；全部有預設。

    ``max_full_solves``（完整解預算）與 ``stop_residual``（停止殘差）只換這一次建模的值，設定檔 ``fem_reduced.toml`` 的預設
    不動：停止規則不變（殘差達標或預算用完就停），換了照實寫進建模帳（替身身分的一部分）；建完一定跑留出驗證、兩把尺
    都過才放進格子。``workers`` 是完整解行程數（不給照 ``surrogate_training.toml``）、``dense_threads`` 是稠密段的
    BLAS 緒數（不給＝實體核數）。``device``：完整解用什麼算；``auto`` 照規定表 ``compute_devices.toml``（顯卡，用不了就停下報錯、
    不退回處理器），``cpu`` 是人明確選退回處理器（不准單核，老闆 12-04）。``replace``：格子裡已經有一份時，新的核過之後換掉它。
    ``search`` 是網頁預覽那一份開跑選項（裝法、深度上限、家族…；不給照開跑預設）：准用清單有固定材料時，建替身照它算出
    開跑那一組起跑配置、裝進格子之前先用開跑同一道核對核過（#1082 段 2-8），預覽換了選項就要照新的重建。
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    max_full_solves: int | None = Field(default=None, ge=1, strict=True)
    stop_residual: float | None = Field(default=None, gt=0.0, lt=1.0)
    workers: int | None = Field(default=None, ge=1, strict=True)
    dense_threads: int | None = Field(default=None, ge=1, strict=True)
    device: Literal["auto", "cpu", "gpu"] = "auto"
    replace: bool = False
    search: GradientRequest | None = None


class BuildStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    unit: str = Field(min_length=1)
    launched_at: float
    argv: tuple[str, ...]
    stop_requested: bool = False


class SurrogateBuild(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal["aosr.gui.surrogate_build.v1"] = BUILD_VERSION
    build_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    scheme_id: str
    slot_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    slot: str
    created_at: float
    request: SurrogateRequest
    step: BuildStep


def _labels(library: Path) -> dict[str, str]:
    """材料代號→顯示名：內建＋這一次建模帶的那份使用者材料庫（建模資料夾裡的快照；沒有或讀不進來就只用內建）。"""
    try:
        entries = load_library_snapshot(library)
    except (OSError, ValueError):
        entries = builtin_entries()
    return {entry.id: entry.label for entry in entries}


def _read[T: BaseModel](path: Path, kind: type[T]) -> tuple[T | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        return kind.model_validate_json(path.read_text(encoding="utf-8")), None
    except (OSError, ValueError) as error:
        return None, f"{path.name} 讀不懂：{type(error).__name__}"


class SurrogateBuilds:
    """跟 :class:`GradientJobs` 共用開服務那一層、開跑鎖、方案讀法與能力表。"""

    def __init__(self, jobs: GradientJobs, *, python: str = sys.executable) -> None:
        self.jobs = jobs
        self.data_dir = jobs.data_dir
        self.root = self.data_dir / SLOTS_DIR / BUILDS_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        self.python = python

    # ---- 檔 ----

    def _dir(self, build_id: str) -> Path:
        if not BUILD_ID.fullmatch(build_id):
            raise FileNotFoundError(build_id)
        return self.root / build_id

    def _build(self, build_id: str) -> SurrogateBuild:
        path = self._dir(build_id) / "build.json"
        if not path.is_file():
            raise FileNotFoundError(f"沒有這一次建模：{build_id}")
        return SurrogateBuild.model_validate_json(path.read_text(encoding="utf-8"))

    def _save(self, build: SurrogateBuild) -> None:
        write_text_atomic(self._dir(build.build_id) / "build.json", build.model_dump_json())

    def _exit_path(self, build_id: str) -> Path:
        return self._dir(build_id) / "steps" / "0.exit.json"

    def _log_path(self, build_id: str) -> Path:
        return self._dir(build_id) / "steps" / "0.log"

    def _builds(self) -> list[SurrogateBuild]:
        found = [SurrogateBuild.model_validate_json((path / "build.json").read_text(encoding="utf-8"))
                 for path in self.root.iterdir() if BUILD_ID.fullmatch(path.name) and (path / "build.json").is_file()]
        return sorted(found, key=lambda build: build.created_at, reverse=True)

    # ---- 狀態 ----

    def _exit(self, build: SurrogateBuild) -> StepExit | None:
        path = self._exit_path(build.build_id)
        return StepExit.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None

    def _status(self, build: SurrogateBuild) -> tuple[str, StepExit | None]:
        """running／finished／vanished：先看離開碼檔，再看服務；服務不在時再讀一次（剛好在兩次之間結束）。"""
        record = self._exit(build)
        if record is not None:
            return "finished", record
        if self.jobs.launcher.is_active(build.step.unit):
            return "running", None
        record = self._exit(build)
        return ("finished", record) if record is not None else ("vanished", None)

    def _state(self, build: SurrogateBuild, progress: SurrogateProgress | None,
               result: SurrogateResult | None,
               status_record: tuple[str, StepExit | None] | None = None) -> str:
        status, record = self._status(build) if status_record is None else status_record
        if status == "running":
            if build.step.stop_requested:
                return "stopping"
            return "preparing" if progress is None else progress.phase
        if status == "vanished":
            return "stopped" if build.step.stop_requested else "interrupted"
        code = None if record is None else record.exit_code
        # 離開碼 0 只在新的換進格子之後才有；判決檔沒寫成（磁碟滿之類，3a 替-15）也是已放進格子。
        if code == EXIT_INSTALLED and (result is None or result.verdict == "installed"):
            return "installed"
        if code == EXIT_NOT_USABLE and result is not None and result.verdict != "installed":
            return result.verdict
        if code == EXIT_STOPPED or build.step.stop_requested:
            return "stopped"
        return "failed"

    def view(self, build: SurrogateBuild) -> dict[str, object]:
        # 先讀離開碼與服務狀態再讀結果檔（#1742 審查 A3）：建模一律先寫結果檔、行程結束後才寫離開碼，
        # 這樣不會在「結果還沒讀到 → 剛完工寫出離開碼」的空窗裡把成功離開碼誤判成失敗。
        status, record = self._status(build)
        work = self._dir(build.build_id) / "work"
        progress, progress_note = _read(work / PROGRESS_FILE, SurrogateProgress)
        result, result_note = _read(work / RESULT_FILE, SurrogateResult)
        if status == "finished" and record is not None and record.exit_code in (EXIT_INSTALLED, EXIT_NOT_USABLE) and result is None:
            result, result_note = _read(work / RESULT_FILE, SurrogateResult)
        state = self._state(build, progress, result, status_record=(status, record))
        running = state in RUNNING_STATES
        # 開跑那一道固定材料核對每做一次的數字（#1128）；核過一次之後還在建模就是在補訓練。
        checks = read_fixed_rounds(work / FIXED_ROUNDS_FILE)
        labels = _labels(self._dir(build.build_id) / USER_LIBRARY_NAME) if checks else {}
        skip_text = "" if result is None else holdout_skip_text(result.holdout_total, result.holdout_skipped,
                                                             result.holdout_skip_reason)
        if result is not None and skip_text and skip_text not in result.message:
            result = result.model_copy(update={"message": f"{result.message}。{skip_text}"})
        return {"build_id": build.build_id, "scheme_id": build.scheme_id, "slot_key": build.slot_key, "slot": build.slot,
                "created_at": build.created_at, "request": build.request.model_dump(mode="json"),
                "state": state, "state_text": STATE_TEXTS[state] + (f"。{skip_text}" if skip_text else ""),
                "actions": {"stop": running and state != "stopping"},
                "progress": None if progress is None else progress.model_dump(mode="json"),
                "estimate": (estimate(progress, time.time(), extending=bool(checks)) if running and progress is not None
                             else None),
                "fixed_checks": fixed_round_lines(checks, labels),
                # 完整解沒用顯卡就提醒（#1591）：結果檔記的優先，還沒結果照進度檔；兩份都還沒寫就還不知道、不提醒。
                "device_warning": (device_warning(result.device, result.device_reason) if result is not None
                                   else None if progress is None
                                   else device_warning(progress.device, progress.device_reason)),
                "result": None if result is None else result.model_dump(mode="json"),
                "notes": [note for note in (progress_note, result_note) if note is not None],
                "unit": build.step.unit, "exit_code": None if record is None else record.exit_code,
                "error": None if record is None else record.error, "log_tail": tail_lines(self._log_path(build.build_id))}

    def _history(self) -> list[dict[str, object]]:
        """這台機器做完的前幾次建模花了多久（做開建前的推估參考；面片與網格不同就不能直接套）。"""
        rows = []
        for build in self._builds():
            work = self._dir(build.build_id) / "work"
            progress, _ = _read(work / PROGRESS_FILE, SurrogateProgress)
            result, _ = _read(work / RESULT_FILE, SurrogateResult)
            if progress is None or result is None:
                continue
            rows.append({"build_id": build.build_id, "patches": progress.patches, "dofs": progress.dofs,
                         "axis_points": progress.axis_points, "holdout_sets": progress.holdout_sets,
                         "full_solves": result.full_solves, "rank": result.rank, "verdict": result.verdict,
                         "build_seconds": result.build_seconds, "validation_seconds": result.validation_seconds,
                         "total_seconds": result.finished_at - progress.started_at})
            if len(rows) == HISTORY_LIMIT:
                break
        return rows

    # ---- 動作 ----

    def _checked(self, scheme_id: str, search: GradientRequest | None = None
                 ) -> tuple[str, Path, str, tuple[LibraryEntry, ...], dict[str, tuple[str, ...]], list[str]]:
        """開建前網頁講得清楚的拒收（照搜尋開跑的同一套 ``GradientJobs.plan``：設定檔家族＋材料庫）：方案要有低頻軸、
        設計設定要轉得成搜尋參數、材料庫要讀得進來；原牆能不能貼、使用者家族物理算不算得出來要算材料，
        留給命令列第一步判（網頁行程不載入物理）。回方案原文、格子、格子代號、使用者材料、准用清單（固定材料候選一起訓練）
        與開跑那一組起跑配置的命令列參數（``search`` 那一份開跑選項的計畫；准用清單有固定材料時建替身照它核）。"""
        text, scheme, design = self.jobs.inputs(scheme_id)
        if scheme.scene.low_frequency_axis is None:
            raise PlanRefused("方案場景沒有低頻軸（low_frequency_axis），搜尋開跑會拒收，不建替身")
        # 建替身只看准用清單與起跑配置的參數，不需要配對（#1206：綁定不進 configuration_arguments）。
        plan, _, entries = self.jobs.plan(scheme, design, search or GradientRequest(), pair=False)
        return (text, slot_dir(self.data_dir, scheme), slot_key(scheme), entries, plan.allowed,
                [*configuration_arguments(plan), *range_arguments(plan),
                 *self._tie_arguments(scheme, design, search, plan.allowed)])

    def _tie_arguments(self, scheme: Scheme, design: DesignSettings | None, search: GradientRequest | None,
                       allowed: Mapping[str, Sequence[str]]) -> list[str]:
        """固定材料准用三片以上時，綁定的兩片（#1206，搜尋一起換）要多核一組（#1103 r1-1）：建替身照開跑那一份配對核，
        網頁預覽與開跑才對得上、沒過時重建補得到。用不到（沒有准用三片以上的固定材料）或配不起來就不給，照舊。"""
        from aosr.gradient.surrogate_fixed_checks import check_keys

        if all(len(unit) < 3 for key, target, unit in check_keys(allowed) if key == target):
            return []
        try:
            ties = self.jobs.plan(scheme, design, search or GradientRequest())[0].ties
        except PlanRefused:
            return []
        return [argument for first, second in ties for argument in ("--tie", f"{first}={second}")]

    def _latest(self, key: str) -> dict[str, object] | None:
        build = next((item for item in self._builds() if item.slot_key == key), None)
        return None if build is None else self.view(build)

    def preview(self, scheme_id: str, request: SurrogateRequest) -> dict[str, object]:
        """不開建：格子在哪、已經有沒有、這份切法最近一次建模、預設值、前幾次花了多久、現在忙不忙。"""
        text, slot, key, _, _, _ = self._checked(scheme_id, request.search)
        sampling = load_surrogate_training_settings(config_path("surrogate_training.toml"))
        # 非長方形房間沒填停止殘差時命令列改用 [plan_room] 那一格（#1503），這裡顯示的預設跟它同一份。
        plan_room = is_plan_room(Scheme.model_validate_json(text).scene)
        reduced = load_reduced_model_settings(config_path("fem_reduced.toml"), plan_room=plan_room)
        with self.jobs.lock:
            busy = self.jobs.active_job()
            latest = self._latest(key)
            history = self._history()
        return {"slot": str(slot), "slot_key": key, "found": not missing_parts(slot / SURROGATE_FILE),
                "exists": slot.exists(), "latest": latest, "busy": busy, "request": request.model_dump(mode="json"),
                "defaults": {"max_full_solves": reduced.max_full_solves, "stop_residual": reduced.stop_residual,
                             "workers": sampling.compute.workers},
                "history": history,
                "estimate_note": (f"{ESTIMATE_LABEL}：開建前只有這台機器前幾次的實際花費可參考（面片、網格、頻率點數不同就不能直接套）；"
                                  "開建後照這一跑量到的速度推")}

    def _launch_build(self, build: SurrogateBuild, argv: tuple[str, ...]) -> None:
        try:
            self.jobs.launcher.launch(build.step.unit, argv, env=child_process_env(threads=1), cwd=REPO_ROOT)
        except (LaunchFailed, OSError, subprocess.TimeoutExpired) as error:
            verdict = classify_launch_error(
                error, is_active=lambda: self.jobs.launcher.is_active(build.step.unit),
                has_exit=lambda: self._exit(build) is not None)
            if verdict == "running":
                return
            message = "啟動服務逾時，沒有回應" if isinstance(error, subprocess.TimeoutExpired) else str(error)
            if verdict == "failed":
                write_exit(self._exit_path(build.build_id), StepExit(exit_code=None, error=message, finished_at=time.time()))
            raise LaunchFailed(message) from error

    def start(self, scheme_id: str, request: SurrogateRequest) -> dict[str, object]:
        text, slot, key, entries, allowed, configuration = self._checked(scheme_id, request.search)
        if request.search is None and any(is_fixed_target(target) for targets in allowed.values() for target in targets):
            # #1127 審查第 8 條（#1128）：沒帶開跑選項就照預設算起跑配置，核的不是搜尋要用的那一組，建好開跑照樣被拒。
            raise PlanRefused(NO_SEARCH_TEXT)
        if slot.exists() and not request.replace:
            found = not missing_parts(slot / SURROGATE_FILE)
            raise ActionRefused("這份切法已經有替身了" + ("" if found else "（但缺件）") +
                                "：要換掉它（例如開跑說替身核不過）請求裡給 replace=true；新的建好、核過才換")
        with self.jobs.launching():
            if request.search is not None:
                self.jobs.cards.check(request.search)  # 建好要接著在那張卡上開搜尋：卡不在就先不建（#2080）
            busy = self.jobs.active_job()
            if busy is not None:
                raise JobBusy(busy)
            build_id = uuid.uuid4().hex
            directory = self._dir(build_id)
            (directory / "steps").mkdir(parents=True)
            snapshot = directory / "scheme.json"
            write_snapshot_atomic(snapshot, text)
            arguments = ["--scheme", str(snapshot), "--work", str(directory / "work"), "--slot", str(slot),
                         "--capabilities", str(self.jobs.capabilities)]
            if self.jobs.settings_path is not None:
                arguments.extend(("--settings", str(self.jobs.settings_path)))
            if entries:
                library = directory / USER_LIBRARY_NAME
                write_text_atomic(library, dump_user_library(entries))
                arguments.extend(("--materials", str(library)))
            for surface, targets in allowed.items():
                arguments.extend(("--allowed", f"{surface}={','.join(targets)}"))
            arguments.extend(configuration)
            if request.replace:
                arguments.extend(("--replace", str(self.data_dir / SLOTS_DIR / RETIRED_DIR / f"{key}-{build_id}")))
            if request.max_full_solves is not None:
                arguments.extend(("--max-full-solves", str(request.max_full_solves)))
            if request.stop_residual is not None:
                arguments.extend(("--stop-residual", repr(request.stop_residual)))
            if request.workers is not None:
                arguments.extend(("--workers", str(request.workers)))
            if request.dense_threads is not None:
                arguments.extend(("--dense-threads", str(request.dense_threads)))
            if request.device != "auto":
                arguments.extend(("--device", request.device))
            argv = (self.python, "-m", "aosr.gui.gradient_exec", str(self._exit_path(build_id)), str(self._log_path(build_id)),
                    "--", self.python, "-m", "aosr.gradient.surrogate_build", *arguments)
            build = SurrogateBuild(build_id=build_id, scheme_id=scheme_id, slot_key=key, slot=str(slot),
                                   created_at=time.time(), request=request,
                                   step=BuildStep(unit=f"{BUILD_UNIT_PREFIX}{build_id}", launched_at=time.time(), argv=argv))
            self._save(build)
            self._launch_build(build, argv)
            return self.view(build)

    def get(self, build_id: str) -> dict[str, object]:
        with self.jobs.lock:
            return self.view(self._build(build_id))

    def listing(self) -> dict[str, object]:
        with self.jobs.lock:
            return {"builds": [self.view(build) for build in self._builds()]}

    def stop(self, build_id: str) -> dict[str, object]:
        """停服務（最外層轉一次 SIGTERM，命令列收好工作行程、離開碼 3）；建到一半的不接續。"""
        with self.jobs.lock:
            build = self._build(build_id)
            if self._status(build)[0] != "running":
                raise ActionRefused("這一次建模沒有在算，不用停")
            try:
                self.jobs.launcher.stop(build.step.unit)
            except (LaunchFailed, subprocess.TimeoutExpired) as error:
                # 查到還在跑與送停止命令之間服務剛好自己結束並卸載（#1742 複查 A6）：重查狀態，已不在跑就照沒有在算回。
                try:
                    if self._status(build)[0] != "running":
                        raise ActionRefused("這一次建模沒有在算，不用停") from None
                except (LaunchFailed, subprocess.TimeoutExpired):
                    pass
                if isinstance(error, subprocess.TimeoutExpired):
                    raise LaunchFailed("停止服務逾時，沒有回應") from error
                raise
            build = build.model_copy(update={"step": build.step.model_copy(update={"stop_requested": True})})
            self._save(build)
            return self.view(build)

    def reason(self, body: object) -> dict[str, object]:
        """開始鍵左邊那一行與「看原因」那張卡（#2010，:mod:`aosr.gui.surrogate_reason`）：帶 ``scheme_id`` 讀存好的那一份，
        帶 ``scheme`` 是畫面上還沒存的草稿（03 貼什麼頁底）。草稿還驗不過回 ``{"state": None}``（還不能判斷、網頁就不寫這一行）：
        那是頁面在改的過程，不是請求錯，不回 400 讓瀏覽器記成失敗（方案檢查那一句由平面圖檢查講）。"""
        given = body if isinstance(body, dict) else {}
        name = given.get("scheme_id")
        if isinstance(name, str):
            own_files(self.data_dir, scheme_files(self.data_dir, name))  # 讀之前先核沒有往外連（第 1 輪 F6）
            scheme = self.jobs.inputs(name)[1]
        else:
            try:
                scheme = checked_scheme(given.get("scheme"))
            except SchemeProblemsError:
                return {"state": None}
            try:
                # 草稿跟存好的那一份同一套補法（低頻軸、斜牆），才算得出同一個格子（第 1 輪 F2）。斜牆照側牆補不了
                # （例如側牆在改到一半時分了區）也是頁面還在改的過程：照樣回「還不能判斷」，不回 400。
                scheme = snapshot_scheme(scheme, self.jobs.capabilities)
            except ValueError:
                return {"state": None}
        own_files(self.data_dir, surrogate_files(self.data_dir, scheme))  # 三件與別的用途那幾格都先核（第 2 輪 F6）
        return dict(reason_card(self.data_dir, scheme))


# ---- 網址 ----

def _error(message: str, code: int, **extra: object) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=code)


def _answer(call: Callable[[], dict[str, object]]) -> dict[str, object] | JSONResponse:
    try:
        return call()
    except FileNotFoundError as error:
        return _error(str(error), 404)
    except JobBusy as error:
        return _error(str(error), 409, busy=error.job_id)
    except ActionRefused as error:
        return _error(str(error), 409)
    except LaunchFailed as error:
        return _error(str(error), 503)
    except subprocess.TimeoutExpired:
        return _error("服務指令逾時，沒有回應，請稍後再試", 503)
    except (PlanRefused, ValueError) as error:
        return _error(str(error), 400)


class SurrogateHandlers:
    def __init__(self, builds: SurrogateBuilds) -> None:
        self.builds = builds

    async def _respond(self, call: Callable[[], dict[str, object]]) -> Response:
        answer = await run_in_threadpool(_answer, call)
        return answer if isinstance(answer, JSONResponse) else JSONResponse(answer)

    async def _with_body(self, request: Request,
                         call: Callable[[str, SurrogateRequest], dict[str, object]]) -> Response:
        raw = await request.body()
        try:
            body = SurrogateRequest.model_validate(json.loads(raw) if raw.strip() else {})
        except ValidationError as error:
            return _error("建替身選項格式不對：" + "；".join(str(item["msg"]) for item in error.errors()), 400)
        except ValueError:
            return _error("建替身選項不是 JSON", 400)
        name = request.path_params["name"]
        return await self._respond(lambda: call(name, body))

    async def preview(self, request: Request) -> Response:
        return await self._with_body(request, self.builds.preview)

    async def start(self, request: Request) -> Response:
        return await self._with_body(request, self.builds.start)

    async def listing(self, request: Request) -> Response:
        return await self._respond(self.builds.listing)

    async def reason(self, request: Request) -> Response:
        raw = await request.body()
        try:
            body = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return _error("要看重建原因的方案不是 JSON", 400)
        return await self._respond(lambda: self.builds.reason(body))

    async def item(self, request: Request) -> Response:
        build_id = request.path_params["build_id"]
        return await self._respond(lambda: self.builds.get(build_id))

    async def stop(self, request: Request) -> Response:
        build_id = request.path_params["build_id"]
        return await self._respond(lambda: self.builds.stop(build_id))


def surrogate_routes(builds: SurrogateBuilds) -> list[Route]:
    handlers = SurrogateHandlers(builds)
    return [Route("/api/gradient/surrogates", handlers.listing),
            Route("/api/gradient/surrogates/{build_id}", handlers.item),
            Route("/api/gradient/surrogates/{build_id}/stop", handlers.stop, methods=["POST"]),
            Route("/api/gradient/surrogate-reason", handlers.reason, methods=["POST"]),
            Route("/api/gradient/schemes/{name}/surrogate/plan", handlers.preview, methods=["POST"]),
            Route("/api/gradient/schemes/{name}/surrogate", handlers.start, methods=["POST"])]
