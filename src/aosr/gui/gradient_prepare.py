"""第三階段搜尋自動準備替身並接續開跑（#1742）。

按「開始最佳化材料」時若這份切法還沒有能用的替身（缺件、沒訓練過新材料、未核對、或曾被開跑閘門拒收），
伺服器自己先建替身（格子裡已有舊替身就 ``replace=True`` 重建）；建好、留出驗證兩把尺都過、准用閘門核過放進格子後，
伺服器在背景自動接著開跑最佳化材料，不靠瀏覽器活著（關頁、換頁、重整都不斷）。

待接續的那一筆（方案代號、開跑選項、輸入版本指紋、建模代號）寫進工作目錄的 ``prepare.json``：
- 伺服器重開後讀到上次還在準備的那一筆，立刻改標 ``interrupted``（「上次準備到一半被中斷」），不自己再開；
- 建好時輸入版本對不上（方案、設計設定或材料庫改過）就不自動開，回「準備好了，但方案在準備時改過，看過再按一次」；
- 建替身失敗、留出驗證沒過、閘門不收、被停掉或中斷都不自動開，回一句純白話原因（不含檔名、路徑、英文代號）；
- 準備中按停止停的是那個建替身，並記下已要求停止，停了就絕不接續。
"""
from __future__ import annotations

import fcntl
import functools
import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from stat import S_ISREG
from typing import IO, Final, Literal, NoReturn, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.material_gradient import Mount, fixed_target_id, is_fixed_target
from aosr.config.paths import config_path
from aosr.gradient.start_config import SETTINGS_CHANGED_TEXT
from aosr.gradient.surrogate_coverage import (
    FixedTarget, SurrogateNotTrainedOn, check_covers, check_original_walls, fixed_targets, held_walls, kept_walls, original_walls_of,
    scheme_saved_walls,
)
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.gradient.surrogate_fixed_checks import configuration_document
from aosr.gui import reference_only
from aosr.gui.gradient_cards import CardRefused
from aosr.gui.gradient_jobs import (
    ActionRefused, GradientJobs, JobBusy, LaunchFailed, NeedsSurrogate, input_version, write_text_atomic,
)
from aosr.gui.gradient_plan import (
    DEFAULT_DEVICE, DEFAULT_MOUNT, Device, GradientRequest, PlanRefused, SearchPlan, library_depth_targets, start_arguments, used_ranges,
)
from aosr.gui.gradient_records import JOB_VERSION, only_settings_changed, refuse_old_writer
from aosr.gui.gradient_launch import plan_reachable, plan_view, refuse_changed_input
from aosr.gui.gradient_start import Asked, Opening, Repeat, RepeatFound, SeenRun, auto_view, open_searches, seen_before_build
from aosr.gui.material_names import family_display_name
from aosr.gui.surrogate_builds import RUNNING_STATES, SurrogateBuilds, SurrogateRequest
from aosr.gui.surrogate_slots import SURROGATE_FILE, missing_parts, rebuild_reason, slot_dir, surrogate_path, unchecked
from aosr.gui.wall_words import face_words
from aosr.gui.zone_design import WHOLE_WALL_KEY
from aosr.gui.zone_limits import zone_words
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.library import LibraryEntry, builtin_entries
from aosr.materials.search_library import MaterialsRefused, SearchMaterials, fixed_candidates, user_fixed_entries
from aosr.reporting.scheme import Scheme

_LOG = logging.getLogger(__name__)

PREPARE_FILE: Final = "prepare.json"
PREPARE_LOCK_FILE: Final = "prepare.lock"
PREPARE_VERSION: Final = "aosr.gui.gradient_prepare.v1"
STALE_MESSAGE: Final = "準備好了，但方案在準備時改過，看過再按一次"
MOVED_MESSAGE: Final = "準備好了，但能開的跟按下去時列的不一樣了，沒有開跑；看過現在列的再按一次"
RESTART_INTERRUPTED_MESSAGE: Final = "上次準備到一半被中斷"
LAUNCH_BUILD_FAILED_MESSAGE: Final = "準備服務啟動失敗，沒有開跑；請稍後再試或請維護的人檢查服務設定"
LAUNCH_BUILD_STILL_RUNNING_MESSAGE: Final = "寫入準備紀錄失敗，且停不掉剛啟動的準備服務；建替身還在跑，不會自動接續最佳化材料"
LAUNCH_SEARCH_FAILED_MESSAGE: Final = "最佳化材料的服務啟動失敗，沒有開跑；請稍後再試或請維護的人檢查服務設定"
STOP_BUILD_FAILED_MESSAGE: Final = "目前停不掉準備中的服務，請稍後再試"
CLAIM_WRITE_FAILED_MESSAGE: Final = "準備好了，但寫入接續紀錄失敗，為避免重複開跑不再自動開"
SERVICE_TIMEOUT_MESSAGE: Final = "服務指令逾時，沒有回應，請稍後再試"
RECHECK_READ_ATTEMPTS: Final = 3  # 再核時讀不到準備紀錄最多試幾次（#1746 L1）
RECHECK_READ_DELAY_S: Final = 0.05  # 兩次之間等多久

_INTERRUPTED_LOCK = threading.Lock()
_INTERRUPTED_BUILDS: set[tuple[Path, str]] = set()


class _AutoStartAborted(Exception):
    """拿到整機開跑鎖後重查發現已被中斷、停止、過期或關閉，放棄自動開跑。"""

PrepareState = Literal["preparing", "started", "stale", "failed", "interrupted"]

PREPARE_PHASE_SHORT: Final[dict[str, str]] = {
    "preparing": "匯出完整模型、準備訓練材料",
    "building": "完整解快照、補點、投影",
    "fixed_checking": "固定材料核對",
    "validating": "留出驗證",
    "checking": "准用閘門核對",
    "installing": "放進這份切法的格子",
    "stopping": "停止中",
}

PREPARE_FAIL_TEXTS: Final[dict[str, str]] = {
    "failed": "準備失敗，沒有開跑",
    "not_validated": "準備好了但留出驗證沒過，這份模型不能用",
    "gate_refused": "準備好也驗過，但開跑前的准用檢查沒過",
    "stopped": "已停止準備，沒有開跑",
    "interrupted": "準備到一半被中斷，沒有開跑",
}


class PendingPrepare(BaseModel):
    """寫在 ``prepare.json`` 裡的待接續紀錄。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal["aosr.gui.gradient_prepare.v1"] = PREPARE_VERSION
    scheme_id: str
    request: GradientRequest
    input_version: str
    build_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    created_at: float
    state: PrepareState = "preparing"
    stop_requested: bool = False
    start_attempted: bool = False
    auto_cards: bool = Field(default=False, exclude_if=lambda value: not value)  # 建好照空著的卡開一份或兩份（#2081）
    seen: tuple[SeenRun, ...] | None = Field(default=None, exclude_if=lambda value: value is None)  # 按下去時畫面列的那幾份（#2097）
    carry_on: bool = Field(default=False, exclude_if=lambda value: not value)  # 做完自動接著做（#2114），原樣交給開跑
    job_id: str | None = None
    message: str = ""
    build_state: str | None = None
    log_tail: tuple[str, ...] = ()
    max_full_solves: int | None = None
    stop_residual: float | None = None


class PrepareStopBody(BaseModel):
    """``POST /api/gradient/prepare/stop`` 的請求內文：必須指名要停的那一筆準備代號（#1742 審查 A1）。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    build_id: str = Field(pattern=r"^[0-9a-f]{32}$")


class PrepareStartBody(BaseModel):
    """``POST /api/gradient/schemes/{name}/start`` 的請求內文（相容舊呼叫與帶 ``prepare=True`` 的新呼叫）。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    family: str | None = Field(default=None, min_length=1)
    mount: Mount = DEFAULT_MOUNT
    device: Device = DEFAULT_DEVICE
    max_steps: int | None = Field(default=None, ge=1, strict=True)
    frequency_batch: int | None = Field(default=None, ge=1, strict=True)
    max_depths: dict[str, dict[str, float]] = Field(default_factory=dict)
    gpu_index: int | None = Field(default=None, ge=0, strict=True)  # 只用第幾張顯卡（#2080），檢查在 GradientRequest
    auto_cards: bool = False  # 照空著的卡開一份或兩份起點不同的（#2081）
    repeat: Repeat = "all"  # 同樣的搜尋已經跑完時：先問、只跑沒跑過的、照樣再跑
    seen: tuple[SeenRun, ...] | None = None  # 畫面列給人看的那幾份：現在分到的不一樣就再問一次；自動分卡一定要帶
    carry_on: bool = False  # 做完自動接著完整重算、放進 04 結果（#2114）
    prepare: bool = False
    max_full_solves: int | None = Field(default=None, ge=1, strict=True)
    stop_residual: float | None = Field(default=None, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _auto_picks_the_card(self) -> Self:
        if self.auto_cards and (self.gpu_index is not None or self.device != "gpu"):
            raise ValueError("「自動」分卡只能用顯卡算，也不能同時指定第幾張")
        if self.auto_cards and not self.seen:
            raise ValueError("「自動」分卡要帶畫面列的那幾份，伺服器才核對得了")
        return self

    def gradient_request(self) -> GradientRequest:
        return GradientRequest(
            family=self.family, mount=self.mount, device=self.device,
            max_steps=self.max_steps, frequency_batch=self.frequency_batch, max_depths=self.max_depths,
            gpu_index=self.gpu_index,
        )


def _progress_text(build_view: dict[str, object]) -> str:
    state = str(build_view.get("state", "preparing"))
    short = PREPARE_PHASE_SHORT.get(state, "準備中")
    progress = build_view.get("progress")
    ratio = ""
    if isinstance(progress, dict):
        if state == "building":
            done, total = progress.get("full_solves"), progress.get("max_full_solves")
            if isinstance(done, int) and isinstance(total, int) and total > 0:
                ratio = f" {done}/{total}"
        elif state in ("fixed_checking", "validating"):
            done, total = progress.get("validation_done"), progress.get("validation_total")
            if isinstance(done, int) and isinstance(total, int) and total > 0:
                ratio = f" {done}/{total}"
    return f"先準備中：{short}{ratio}"


def _failure_text(build_state: str) -> str:
    return PREPARE_FAIL_TEXTS.get(build_state, "準備失敗，沒有開跑")


class GradientPrepare:
    """管理「缺替身先建、建好自動開最佳化材料」的伺服器端接續與背景監視。"""

    def __init__(self, jobs: GradientJobs, builds: SurrogateBuilds, *, poll_interval: float = 1.0) -> None:
        self.jobs = jobs
        self.builds = builds
        self.path = jobs.root / PREPARE_FILE
        self._lock_path = jobs.root / PREPARE_LOCK_FILE
        self._poll_interval = poll_interval
        self._lock = threading.RLock()
        self._watcher_lock = threading.Lock()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._committed: PendingPrepare | None = None
        self._launching_build_id: str | None = None
        self._stop_requested_builds: set[str] = set()
        self._mark_interrupted_on_startup()

    def close(self) -> None:
        """停止並等待背景監視執行緒結束（最多等 5 秒，不被準備鎖或開跑鎖卡住）。"""
        self._stop.set()
        with self._watcher_lock:
            watcher = self._watcher
        if watcher is not None and watcher.is_alive():
            watcher.join(timeout=5.0)
        with self._watcher_lock:
            if watcher is not None and self._watcher is watcher and not watcher.is_alive():
                self._watcher = None

    @contextmanager
    def _file_lock(self) -> Iterator[IO[str]]:
        """跨行程檔案鎖：讓重開交接的新舊伺服器與停止／接續不會互相踩過 ``prepare.json``。"""
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield handle
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _record_interrupted_fence(self, build_id: str) -> None:
        with _INTERRUPTED_LOCK:
            _INTERRUPTED_BUILDS.add((self.path.resolve(), build_id))

    def _is_fenced_interrupted(self, build_id: str, lock_handle: IO[str] | None = None) -> bool:
        with _INTERRUPTED_LOCK:
            if (self.path.resolve(), build_id) in _INTERRUPTED_BUILDS:
                return True
        target = f"interrupted:{build_id}"
        try:
            if lock_handle is not None:
                lock_handle.seek(0)
                return any(line.strip() == target for line in lock_handle)
            if self._lock_path.is_file():
                return any(line.strip() == target for line in self._lock_path.read_text(encoding="utf-8").splitlines())
        except OSError:
            return False
        return False

    def _invalidate_disk_on_interrupt(self, interrupted: PendingPrepare, lock_handle: IO[str]) -> bool:
        """確保磁碟不再留著可被舊行程讀成 preparing 的紀錄；逐層退路任一層成功即守住磁碟。"""
        try:
            self._write(interrupted)
            return True
        except OSError:
            _LOG.warning("寫入重開中斷紀錄 %s 失敗，改嘗試移除或寫入中斷圍欄以防舊行程接續", self.path)
        try:
            self.path.unlink(missing_ok=True)
            return True
        except OSError:
            pass
        try:
            self.path.write_text(interrupted.model_dump_json(), encoding="utf-8")
            return True
        except OSError:
            pass
        try:
            with self.path.open("wb"):
                pass
            return True
        except OSError:
            pass
        try:
            lock_handle.seek(0, os.SEEK_END)
            lock_handle.write(f"interrupted:{interrupted.build_id}\n")
            lock_handle.flush()
            return True
        except OSError:
            return False

    def _read(self, *, attempts: int = 1) -> PendingPrepare | None:
        for attempt in range(attempts):
            try:
                if not S_ISREG(self.path.stat().st_mode):
                    return None
                return PendingPrepare.model_validate_json(self.path.read_text(encoding="utf-8"))
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
                return None
            except (OSError, ValueError) as error:
                _LOG.warning("無法讀取準備紀錄 %s：%s", self.path, error)
            if attempt + 1 < attempts:
                time.sleep(RECHECK_READ_DELAY_S)
        return None

    def _read_for_recheck(self) -> PendingPrepare | None:
        """再核時允許重試暫時讀不到的準備紀錄，檔案已被清除就立即放棄接續（#1746 L1）。"""
        return self._read(attempts=RECHECK_READ_ATTEMPTS)

    def _write(self, record: PendingPrepare) -> None:
        write_text_atomic(self.path, record.model_dump_json())

    def _clear(self) -> None:
        self._committed = None
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            _LOG.warning("清除舊準備紀錄 %s 失敗，略過", self.path)

    def _read_current(self) -> PendingPrepare | None:
        """讀最新準備紀錄；若先前的終態因暫時磁碟錯未落盤，先補寫再回記憶體中的終態。"""
        disk = self._read()
        committed = self._committed
        if committed is not None:
            if disk is None or (disk.build_id == committed.build_id and disk.state == "preparing"):
                try:
                    self._write(committed)
                except OSError:
                    _LOG.warning("補寫準備終態紀錄 %s 失敗，暫時沿用記憶體狀態", self.path)
                return committed
            self._committed = None
        return disk

    def _commit(self, record: PendingPrepare) -> None:
        """記下終態（先存記憶體防二次開跑，再盡力落盤）。"""
        self._committed = record
        try:
            self._write(record)
        except OSError:
            _LOG.warning("寫入準備終態紀錄 %s 失敗，已保留記憶體狀態避免重複開跑", self.path)

    def _mark_interrupted_on_startup(self) -> None:
        """伺服器重開時，若上次還留著準備中那一筆，照實改標中斷，不自動再開。"""
        with self._lock:
            if not self.path.is_file():
                return
            with self._file_lock() as lock_handle:
                record = self._read()
                if record is not None and record.state == "preparing":
                    interrupted = record.model_copy(update={
                        "state": "interrupted",
                        "build_state": "interrupted",
                        "message": RESTART_INTERRUPTED_MESSAGE,
                    })
                    self._record_interrupted_fence(record.build_id)
                    self._committed = interrupted
                    if not self._invalidate_disk_on_interrupt(interrupted, lock_handle):
                        raise OSError(f"無法將先前的準備紀錄 {self.path} 標記為中斷")

    def _ensure_watcher(self) -> None:
        with self._lock, self._watcher_lock:
            if self._stop.is_set():
                return
            if self._watcher is not None and self._watcher.is_alive():
                return
            self._watcher = threading.Thread(target=self._watch_loop, name="gradient-prepare", daemon=True)
            self._watcher.start()

    def _watch_loop(self) -> None:
        me = threading.current_thread()
        try:
            while not self._stop.wait(self._poll_interval):
                try:
                    keep_watching = self.advance()
                except Exception:
                    _LOG.exception("背景監視替身準備接續時發生錯誤")
                    continue
                if not keep_watching:
                    with self._lock:
                        latest = self._read_current()
                        if (latest is not None and latest.state == "preparing"
                                and not latest.start_attempted and not self._stop.is_set()):
                            continue
                        with self._watcher_lock:
                            if self._watcher is me:
                                self._watcher = None
                        return
        finally:
            with self._watcher_lock:
                if self._watcher is me:
                    self._watcher = None

    def slot_refused(self, slot: Path) -> bool:
        """這份切法的替身是否最近一次被開跑閘門拒收、且之後尚未安裝新替身。"""
        surrogate_file = str(slot / SURROGATE_FILE)
        if not (slot / SURROGATE_FILE).is_file():
            return False
        latest_refused: float | None = None
        for job in self.jobs._jobs():
            if job.surrogate != surrogate_file:
                continue
            state = self.jobs._state(job, self.jobs.folder(job))
            if state == "surrogate_refused":
                rec = self.jobs._exit(job.job_id, len(job.steps) - 1) if job.steps else None
                latest_refused = rec.finished_at if rec is not None and rec.finished_at is not None else job.created_at
                break
            if state in ("checking", "searching", "stopping", "searched", "endpoint_running",
                         "endpoint_stopping", "done"):
                return False
        if latest_refused is None:
            return False
        for build in self.builds._builds():
            if build.slot != str(slot):
                continue
            view = self.builds.view(build)
            if view["state"] == "installed":
                result = view.get("result")
                finished = result.get("finished_at") if isinstance(result, dict) else None
                built_at = float(str(finished)) if finished is not None else build.created_at
                if built_at >= latest_refused:
                    return False
                break
        return True

    def preview(self, scheme_id: str, request: GradientRequest) -> dict[str, object]:
        """開跑預覽：若該切法最近一次曾被閘門拒收且尚未重建，標明需要重建。"""
        result = old_preview(self.jobs, scheme_id, request)
        surrogate = result.get("surrogate")
        if isinstance(surrogate, dict) and surrogate.get("found") is True:
            slot = Path(str(surrogate["slot"]))
            if self.slot_refused(slot):
                result["surrogate"] = {**surrogate, "found": False, "needs_rebuild": True, "message": "替身要重建"}
        return result

    def _current_input_version(self, scheme_id: str) -> str | None:
        try:
            text, _scheme, design = self.jobs.inputs(scheme_id)
            entries = self.jobs._library_entries()
            return input_version(text, design, entries, self.jobs.search_settings())
        except (OSError, ValueError, PlanRefused, FileNotFoundError):
            return None

    def _build_view(self, build_id: str) -> dict[str, object] | None:
        try:
            return self.builds.get(build_id)
        except FileNotFoundError:
            return None

    def _view(self, record: PendingPrepare, build_view: dict[str, object] | None) -> dict[str, object]:
        live_state = str(build_view["state"]) if build_view is not None else None
        build_state = live_state if record.state == "preparing" and live_state is not None else (
            record.build_state if record.build_state is not None else live_state
        )
        stopped = record.stop_requested or record.build_id in self._stop_requested_builds
        can_stop = (record.state == "preparing" and not record.start_attempted
                    and build_state in RUNNING_STATES and build_state != "stopping" and not stopped)
        progress_text = _progress_text(build_view) if record.state == "preparing" and build_view is not None else ""
        raw_tail = None if build_view is None else build_view.get("log_tail")
        log_tail = list(raw_tail) if isinstance(raw_tail, list) else list(record.log_tail)
        return {
            "scheme_id": record.scheme_id,
            "build_id": record.build_id,
            "state": record.state,
            "build_state": build_state,
            "created_at": record.created_at,
            "can_stop": can_stop,
            "job_id": record.job_id,
            "message": record.message,
            "progress_text": progress_text,
            "log_tail": log_tail,
            "request": {"max_full_solves": record.max_full_solves, "stop_residual": record.stop_residual},
            "progress": None if build_view is None else build_view.get("progress"),
        }

    def _ready_to_auto_start(self) -> tuple[bool, PendingPrepare | None, tuple[str, ...]]:
        """在鎖內檢查準備中的建模是否完工；未完工回 ``(True, None, ())``，不需續監回 ``(False, None, ())``，
        剛安裝完成準備接續則回 ``(False, record, log_tail)``。"""
        with self._lock:
            if not self.path.is_file() and self._committed is None:
                return False, None, ()
            with self._file_lock() as lock_handle:
                record = self._read_current()
                if record is None or record.state != "preparing":
                    return False, None, ()
                if self._is_fenced_interrupted(record.build_id, lock_handle):
                    self._commit(record.model_copy(update={
                        "state": "interrupted", "build_state": "interrupted",
                        "message": RESTART_INTERRUPTED_MESSAGE,
                    }))
                    return False, None, ()
                if record.start_attempted:
                    if self._launching_build_id == record.build_id:
                        return False, None, ()
                    self._commit(record.model_copy(update={
                        "state": "interrupted", "build_state": "interrupted",
                        "message": "準備好了，但上次接續紀錄沒寫完，為避免重複開跑不再自動開",
                    }))
                    return False, None, ()
                build_view = self._build_view(record.build_id)
                if build_view is None:
                    self._commit(record.model_copy(update={
                        "state": "failed", "build_state": "interrupted", "message": _failure_text("interrupted"),
                    }))
                    return False, None, ()
                build_state = str(build_view["state"])
                if build_state in RUNNING_STATES:
                    return True, None, ()
                raw_tail = build_view.get("log_tail")
                log_tail = tuple(str(line) for line in raw_tail) if isinstance(raw_tail, list) else ()
                if record.stop_requested or record.build_id in self._stop_requested_builds:
                    self._commit(record.model_copy(update={
                        "state": "failed", "build_state": "stopped",
                        "message": _failure_text("stopped"), "log_tail": log_tail,
                    }))
                    return False, None, ()
                if build_state != "installed":
                    self._commit(record.model_copy(update={
                        "state": "failed", "build_state": build_state,
                        "message": _failure_text(build_state), "log_tail": log_tail,
                    }))
                    return False, None, ()
                return False, record, log_tail

    def advance(self) -> bool:
        """檢查準備中的替身是否結束；結束就依結果自動開跑一次或寫明停止／失敗原因。回傳是否還需繼續監視。"""
        keep_watching, ready, log_tail = self._ready_to_auto_start()
        if ready is None:
            return keep_watching
        return self._auto_start_after_install(ready, log_tail)

    def _check_auto_start_ready(
        self,
        record: PendingPrepare,
        log_tail: tuple[str, ...],
        current: str | None,
        lock_handle: IO[str],
    ) -> PendingPrepare | None:
        if self._stop.is_set():
            return None
        fresh = self._read_current()
        if (fresh is None or fresh.build_id != record.build_id
                or fresh.state != "preparing" or fresh.start_attempted):
            return None
        if self._is_fenced_interrupted(fresh.build_id, lock_handle):
            self._commit(fresh.model_copy(update={
                "state": "interrupted", "build_state": "interrupted",
                "message": RESTART_INTERRUPTED_MESSAGE,
            }))
            return None
        if fresh.stop_requested or fresh.build_id in self._stop_requested_builds:
            self._commit(fresh.model_copy(update={
                "state": "failed", "build_state": "stopped",
                "message": _failure_text("stopped"), "log_tail": log_tail,
            }))
            return None
        if current != fresh.input_version:
            self._commit(fresh.model_copy(update={
                "state": "stale", "build_state": "installed", "log_tail": log_tail,
                "message": SETTINGS_CHANGED_TEXT if only_settings_changed(fresh.input_version, current) else STALE_MESSAGE,
            }))
            return None
        return fresh

    def _commit_after_launch(self, target_build_id: str, updated: PendingPrepare, *, claimed: bool) -> None:
        with self._lock, self._file_lock():
            fresh = self._read_current()
            if fresh is None or fresh.build_id != target_build_id:
                return
            if not claimed and fresh.state != "preparing":
                return
            if fresh.state == "interrupted" and updated.state != "started":
                return
            self._commit(updated)

    def _launch_after_claim(
        self,
        record: PendingPrepare,
        log_tail: tuple[str, ...],
        claimed_box: list[PendingPrepare],
        before_launch: Callable[[], None],
        after_job_lock: Callable[[], None],
    ) -> None:
        # 自動分卡開不了多半是列的那幾份變了：不說「準備失敗」，讓畫面重列、人看過再按（#2097）。
        blocked = "stale" if record.auto_cards else "failed"
        try:
            try:
                # 沒開自動接著做的，開跑的叫法跟以前一樣。
                opening = partial(old_start, self.jobs, carry_on=record.carry_on)
                job_view = opening(
                    record.scheme_id, record.request, checked=record.input_version,
                    before_launch=before_launch, after_job_lock=after_job_lock, auto=record.auto_cards, seen=record.seen,
                )
            except _AutoStartAborted:
                return
            except (CardRefused, RepeatFound) as error:  # 建替身的這段時間卡不見了（#2080）、分到的不一樣了：不講「方案改過」
                base = claimed_box[0] if claimed_box else record
                self._commit_after_launch(record.build_id, base.model_copy(update={
                    "state": blocked, "build_state": "installed",
                    "message": MOVED_MESSAGE if isinstance(error, RepeatFound) else f"準備好了，但沒有自動開跑：{error}",
                    "log_tail": log_tail,
                }), claimed=bool(claimed_box))
                return
            except ActionRefused as error:
                base = claimed_box[0] if claimed_box else record
                self._commit_after_launch(record.build_id, base.model_copy(update={
                    "state": "stale", "build_state": "installed",
                    "message": SETTINGS_CHANGED_TEXT if str(error) == SETTINGS_CHANGED_TEXT else STALE_MESSAGE, "log_tail": log_tail,
                }), claimed=bool(claimed_box))
                return
            except NeedsSurrogate:
                base = claimed_box[0] if claimed_box else record
                self._commit_after_launch(record.build_id, base.model_copy(update={
                    "state": "failed", "build_state": "installed",
                    "message": "準備好了，但還是缺能用的模型，沒有開跑", "log_tail": log_tail,
                }), claimed=bool(claimed_box))
                return
            except JobBusy as error:
                base = claimed_box[0] if claimed_box else record
                self._commit_after_launch(record.build_id, base.model_copy(update={
                    "state": blocked, "build_state": "installed",
                    "message": (f"準備好了，但沒有自動開跑：{error.text}" if error.text
                                else "整台機器同時只跑一件，現在別的計算在算，沒有自動開跑"), "log_tail": log_tail,
                }), claimed=bool(claimed_box))
                return
            except (PlanRefused, LaunchFailed, subprocess.TimeoutExpired, ValueError, FileNotFoundError):
                base = claimed_box[0] if claimed_box else record
                self._commit_after_launch(record.build_id, base.model_copy(update={
                    "state": "failed", "build_state": "installed",
                    "message": "準備好了，但自動開跑失敗，請看過再按一次", "log_tail": log_tail,
                }), claimed=bool(claimed_box))
                return
            base = claimed_box[0] if claimed_box else record
            self._commit_after_launch(record.build_id, base.model_copy(update={
                "state": "started", "build_state": "installed",
                "job_id": str(job_view["job_id"]), "message": "", "log_tail": log_tail,
            }), claimed=True)
        finally:
            with self._lock:
                if self._launching_build_id == record.build_id:
                    self._launching_build_id = None

    def _auto_start_after_install(self, record: PendingPrepare, log_tail: tuple[str, ...]) -> bool:
        if self._stop.is_set():
            return False
        current = self._current_input_version(record.scheme_id)
        if self._stop.is_set():
            return False
        # 先在準備鎖內快篩，篩完立刻放鎖再等整機開跑鎖，避免 close() 被卡超過 5 秒（#1742 複查 N2）。
        with self._lock, self._file_lock() as lock_handle:
            if self._check_auto_start_ready(record, log_tail, current, lock_handle) is None:
                return False

        claimed_box: list[PendingPrepare] = []

        def _claim_after_start_lock() -> None:
            if self._stop.is_set():
                raise _AutoStartAborted()
            latest_version = self._current_input_version(record.scheme_id)
            if self._stop.is_set():
                raise _AutoStartAborted()
            with self._lock, self._file_lock() as lock_handle:
                fresh = self._check_auto_start_ready(record, log_tail, latest_version, lock_handle)
                if fresh is None:
                    raise _AutoStartAborted()
                # 先把 start_attempted=True 落盤才開跑（#1742 A2／N1）：寫不進去就當成不能自動開，不硬開。
                claimed = fresh.model_copy(update={"start_attempted": True})
                try:
                    self._write(claimed)
                except OSError:
                    _LOG.warning("寫入接續鎖定狀態失敗，當成不能自動開")
                    self._commit(fresh.model_copy(update={
                        "state": "interrupted", "build_state": "interrupted",
                        "message": CLAIM_WRITE_FAILED_MESSAGE, "log_tail": log_tail,
                    }))
                    raise _AutoStartAborted() from None
                self._launching_build_id = record.build_id
                claimed_box.append(claimed)

        def _recheck_after_job_lock() -> None:
            # 拿到工作鎖之後、真的開跑之前再核一次關閉旗標與中斷記號，不重拿準備鎖以避免與輪詢互卡（#1742 複查 HIGH-1）。
            if self._stop.is_set():
                raise _AutoStartAborted()
            if self._is_fenced_interrupted(record.build_id) or record.build_id in self._stop_requested_builds:
                raise _AutoStartAborted()
            disk = self._read_for_recheck()
            if (disk is None or disk.build_id != record.build_id
                    or disk.state != "preparing" or disk.stop_requested
                    or self._stop.is_set() or self._is_fenced_interrupted(record.build_id)
                    or record.build_id in self._stop_requested_builds):
                raise _AutoStartAborted()

        self._launch_after_claim(record, log_tail, claimed_box, _claim_after_start_lock, _recheck_after_job_lock)
        return False

    def _rollback_launched_build(self, build_id: str, error: OSError) -> NoReturn:
        _LOG.warning("寫入準備紀錄失敗，回頭停止剛啟動的建替身 %s：%s", build_id, error)
        stop_ok = False
        try:
            self.builds.stop(build_id)
            stop_ok = True
        except (ActionRefused, FileNotFoundError):
            view = self._build_view(build_id)
            stop_ok = view is None or str(view.get("state")) not in RUNNING_STATES
        except Exception:
            _LOG.exception("回頭停止建替身 %s 時發生錯誤", build_id)
        if stop_ok:
            raise LaunchFailed("寫入準備紀錄失敗，已取消這次準備") from error
        raise LaunchFailed(LAUNCH_BUILD_STILL_RUNNING_MESSAGE) from error

    def _start_build(
        self,
        scheme_id: str,
        request: GradientRequest,
        *,
        current_version: str,
        replace: bool,
        max_full_solves: int | None,
        stop_residual: float | None,
        auto: bool,
        seen: tuple[SeenRun, ...] | None,
        carry_on: bool,
    ) -> dict[str, object]:
        surrogate_request = SurrogateRequest(
            max_full_solves=max_full_solves,
            stop_residual=stop_residual,
            replace=replace,
            search=request,
        )
        # 啟動建模會拿整機開跑鎖：在準備鎖外啟動，維持「開跑鎖 → 準備鎖 → 工作鎖」的鎖順序（#1742 N2）。
        try:
            build_view = self.builds.start(scheme_id, surrogate_request)
        except (LaunchFailed, subprocess.TimeoutExpired) as error:
            _LOG.warning("啟動建替身服務失敗：%s", error)
            raise LaunchFailed(LAUNCH_BUILD_FAILED_MESSAGE) from error
        build_id = str(build_view["build_id"])
        record = PendingPrepare(
            scheme_id=scheme_id,
            request=request,
            input_version=current_version,
            build_id=build_id,
            created_at=time.time(),
            state="preparing",
            build_state=str(build_view["state"]),
            auto_cards=auto,
            seen=seen if auto else None,
            carry_on=carry_on,
            max_full_solves=max_full_solves,
            stop_residual=stop_residual,
        )
        with self._lock:
            try:
                with self._file_lock():
                    self._write(record)
                    self._committed = None
                    self._stop_requested_builds.discard(build_id)
                    self._ensure_watcher()
            except OSError as error:
                self._rollback_launched_build(build_id, error)
            return {"preparing": True, "scheme_id": scheme_id, "build": build_view, "prepare": self._view(record, build_view)}

    def start(
        self,
        scheme_id: str,
        request: GradientRequest,
        *,
        checked: str | None = None,
        max_full_solves: int | None = None,
        stop_residual: float | None = None,
        auto: bool = False,
        repeat: Repeat = "all",
        seen: tuple[SeenRun, ...] | None = None,
        carry_on: bool = False,
    ) -> dict[str, object]:
        """有能用的替身就直接開最佳化材料；沒有或需要重建就先建替身並排定伺服器端自動接續。``auto``、``repeat``、``seen`` 見
        :meth:`GradientJobs.start`；替身重建過就不算跑過同樣的，建好接續時不再問。要重建時，畫面列的就是建好會開的那幾份才先建；
        沒列、列的不一樣、或按的是提醒裡的選法（不是第一次按），不建也不開，請人重看再按。列的那幾份跟著準備紀錄走，建好開跑前
        在開跑鎖裡再核一次：不一樣就一份都不開，替身留著，請人看過現在列的再按。"""
        self.advance()
        text, scheme, design = self.jobs.inputs(scheme_id)
        self.jobs.cards.check(request)  # 指定了不存在的卡（#2080）：建替身之前就講，不建完才說
        settings, entries_pre = self.jobs.search_settings(), self.jobs._library_entries()
        refuse_changed_input(checked, input_version(text, design, entries_pre, settings), auto)
        plan, materials, entries = self.jobs.plan(scheme, design, request, settings=settings)
        current_version = input_version(text, design, entries, settings)
        refuse_changed_input(checked, current_version, auto)
        reference_only.scheme_stage_three_block(scheme)
        slot = slot_dir(self.jobs.data_dir, scheme)
        if not self.slot_refused(slot):
            try:
                # 沒帶預覽版本的也用這裡剛讀的那一版核：兩次讀檔之間改過就不開（#2102）
                started = old_start(self.jobs, scheme_id, request, checked=current_version, auto=auto, repeat=repeat, seen=seen, carry_on=carry_on)
                with self._lock:
                    if self.path.is_file() or self._committed is not None:
                        with self._file_lock():
                            self._clear()
                return started
            except NeedsSurrogate:
                pass
            except (LaunchFailed, subprocess.TimeoutExpired) as error:
                _LOG.warning("啟動最佳化材料服務失敗：%s", error)
                raise LaunchFailed(LAUNCH_SEARCH_FAILED_MESSAGE) from error
        if (auto and not seen) or repeat == "new" or (seen is not None and (repeat != "ask" or seen != seen_before_build(self.jobs, plan, materials.settings))):
            raise ActionRefused("替身要重建，這次沒有開跑；重新看過再按一次")
        return self._start_build(
            scheme_id, request, current_version=current_version, replace=slot.exists(),
            max_full_solves=max_full_solves, stop_residual=stop_residual, auto=auto, seen=seen, carry_on=carry_on,
        )

    def _mark_stopped(self, record: PendingPrepare, final_view: dict[str, object] | None = None) -> dict[str, object]:
        view = final_view if final_view is not None else self._build_view(record.build_id)
        raw_tail = None if view is None else view.get("log_tail")
        log_tail = tuple(str(line) for line in raw_tail) if isinstance(raw_tail, list) else record.log_tail
        updated = record.model_copy(update={
            "state": "failed", "stop_requested": True, "build_state": "stopped",
            "message": _failure_text("stopped"), "log_tail": log_tail,
        })
        self._stop_requested_builds.add(record.build_id)
        self._commit(updated)
        return {"prepare": self._view(updated, view), "build": view}

    def stop(self, build_id: str) -> dict[str, object]:
        """停止指定的準備中建替身；代號對不上就拒絕，停了就不再接續開跑。"""
        with self._lock, self._file_lock():
            record = self._read_current()
            if record is None or record.state != "preparing":
                if record is not None and record.build_id != build_id:
                    raise ActionRefused("那一筆準備已經結束了，畫面上的是舊資料，沒有停掉正在跑的那一筆")
                raise ActionRefused("現在沒有在先準備，不用停")
            if record.build_id != build_id:
                raise ActionRefused("那一筆準備已經結束了，畫面上的是舊資料，沒有停掉正在跑的那一筆")
            if record.start_attempted:
                raise ActionRefused("準備已經結束並開始接續，請改停搜尋那一跑")
            try:
                build_view = self.builds.stop(record.build_id)
            except (ActionRefused, FileNotFoundError):
                # 建模剛結束、背景接續還沒跑就收到停止（#1742 審查 A6）：直接標為已停止、絕不再開跑。
                return self._mark_stopped(record)
            except (LaunchFailed, subprocess.TimeoutExpired) as error:
                # 停止命令遇錯時再核一次建模狀態：若服務已結束卸載，照已取消處理、絕不再接續（#1742 複查 A6）。
                try:
                    final_view = self._build_view(record.build_id)
                except (LaunchFailed, subprocess.TimeoutExpired):
                    final_view = None
                if final_view is not None and str(final_view.get("state")) not in RUNNING_STATES:
                    return self._mark_stopped(record, final_view)
                _LOG.warning("停止建替身服務失敗：%s", error)
                raise LaunchFailed(STOP_BUILD_FAILED_MESSAGE) from error
            self._stop_requested_builds.add(record.build_id)
            updated = record.model_copy(update={"stop_requested": True, "build_state": str(build_view["state"])})
            try:
                self._write(updated)
            except OSError:
                _LOG.warning("寫入停止準備記號失敗，已保留記憶體停止旗標")
            return {"prepare": self._view(updated, build_view), "build": build_view}

    def status_view(self) -> dict[str, object] | None:
        self.advance()
        with self._lock:
            if not self.path.is_file() and self._committed is None:
                return None
            with self._file_lock():
                record = self._read_current()
                if record is None:
                    return None
                return self._view(record, self._build_view(record.build_id))

    def status(self) -> dict[str, object]:
        view = self.status_view()
        with self.jobs.lock:
            try:
                busy = self.jobs.active_job()
            except LaunchFailed:
                busy = None
        return {"prepare": view, "busy": busy}

    def listing(self) -> dict[str, object]:
        view = self.status_view()
        listed = self.jobs.listing()
        raw_builds = self.builds.listing().get("builds")
        builds_list = raw_builds if isinstance(raw_builds, list) else []
        running_builds = [
            {"build_id": item["build_id"], "scheme_id": item["scheme_id"], "state": item["state"],
             "state_text": item["state_text"], "created_at": item["created_at"]}
            for item in builds_list
            if isinstance(item, dict) and item.get("state") in RUNNING_STATES
        ]
        return {**listed, "prepare": view, "running_builds": running_builds}


def _error(message: str, code: int, **extra: object) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=code)


def _answer(call: Callable[[], dict[str, object]]) -> dict[str, object] | JSONResponse:
    try:
        return call()
    except FileNotFoundError as error:
        return _error(str(error), 404)
    except NeedsSurrogate as error:
        return _error(str(error), 409, needs="surrogate", slot=str(error.slot))
    except JobBusy as error:
        return _error(str(error), 409, **error.extra())
    except RepeatFound as error:
        return _error(str(error), 409, **error.extra())
    except ActionRefused as error:
        return _error(str(error), 409)
    except LaunchFailed as error:
        return _error(str(error), 503)
    except subprocess.TimeoutExpired:
        return _error(SERVICE_TIMEOUT_MESSAGE, 503)
    except (PlanRefused, ValueError) as error:
        return _error(str(error), 400)


class GradientPrepareHandlers:
    def __init__(self, prepare: GradientPrepare) -> None:
        self.prepare = prepare

    async def _respond(self, call: Callable[[], dict[str, object]]) -> Response:
        answer = await run_in_threadpool(_answer, call)
        return answer if isinstance(answer, JSONResponse) else JSONResponse(answer, headers={"Cache-Control": "no-store"})

    async def status(self, request: Request) -> Response:
        return await self._respond(self.prepare.status)

    async def stop(self, request: Request) -> Response:
        raw = await request.body()
        try:
            parsed = json.loads(raw) if raw.strip() else {}
            if not isinstance(parsed, dict):
                return _error("停止請求格式不對，沒有停掉任何準備", 400)
            body = PrepareStopBody.model_validate(parsed)
        except (ValidationError, ValueError):
            return _error("停止請求缺少要停的那一筆，沒有停掉任何準備", 400)
        return await self._respond(lambda: self.prepare.stop(body.build_id))

    async def listing(self, request: Request) -> Response:
        return await self._respond(self.prepare.listing)

    async def preview(self, request: Request) -> Response:
        raw = await request.body()
        try:
            body = GradientRequest.model_validate(json.loads(raw) if raw.strip() else {})
        except ValidationError as error:
            return _error("開跑選項格式不對：" + "；".join(str(item["msg"]) for item in error.errors()), 400)
        except ValueError:
            return _error("開跑選項不是 JSON", 400)
        name = request.path_params["name"]
        return await self._respond(lambda: self.prepare.preview(name, body))

    async def start(self, request: Request) -> Response:
        raw = await request.body()
        try:
            parsed = json.loads(raw) if raw.strip() else {}
            if not isinstance(parsed, dict):
                return _error("開跑選項格式不對：內文必須是物件", 400)
            body = PrepareStartBody.model_validate(parsed)
            grad_request = body.gradient_request()
        except ValidationError as error:
            return _error("開跑選項格式不對：" + "；".join(str(item["msg"]) for item in error.errors()), 400)
        except ValueError:
            return _error("開跑選項不是 JSON", 400)
        name = request.path_params["name"]
        checked = request.query_params.get("checked")
        if body.prepare:
            return await self._respond(lambda: self.prepare.start(
                name, grad_request, checked=checked,
                max_full_solves=body.max_full_solves, stop_residual=body.stop_residual,
                auto=body.auto_cards, repeat=body.repeat, seen=body.seen, carry_on=body.carry_on,
            ))
        return await self._respond(lambda: old_start(self.prepare.jobs,
            name, grad_request, checked, auto=body.auto_cards, repeat=body.repeat, seen=body.seen, carry_on=body.carry_on))


def gradient_prepare_routes(prepare: GradientPrepare) -> list[Route]:
    handlers = GradientPrepareHandlers(prepare)
    return [
        Route("/api/gradient/prepare", handlers.status),
        Route("/api/gradient/prepare/stop", handlers.stop, methods=["POST"]),
        Route("/api/gradient/jobs", handlers.listing),
        Route("/api/gradient/schemes/{name}/plan", handlers.preview, methods=["POST"]),
        Route("/api/gradient/schemes/{name}/start", handlers.start, methods=["POST"]),
    ]


# ---- 舊流程的預覽與開跑（#2208 M1 從 ``GradientJobs`` 搬出；網頁不再走到這裡，波 3B 跟舊替身一起撤） ----

def plan_fixed(plan: SearchPlan, materials: SearchMaterials, entries: tuple[LibraryEntry, ...]) -> tuple[FixedTarget, ...]:
    """計畫准用清單裡的固定材料候選（材料照命令列開跑同一條 ``fixed_candidates`` 取；網頁的清單本來就是逐片）。"""
    targets = sorted({target for targets in plan.allowed.values() for target in targets if is_fixed_target(target)})
    try:
        user = user_fixed_entries([fixed_target_id(target) for target in targets], entries)
        return fixed_targets(plan.allowed, fixed_candidates(targets, materials.presets, user))
    except MaterialsRefused as error:
        raise PlanRefused(str(error)) from error


def _not_trained(surrogate: Path, materials: SearchMaterials, fixed: tuple[FixedTarget, ...],
                 reachable: frozenset[str], fixed_surfaces: Mapping[str, str] | None = None,
                 saved: Mapping[str, SurfaceMaterial | MountedOnWall] | None = None, plan: SearchPlan | None = None,
                 scheme: Scheme | None = None) -> str | None:
    """這一場走得到的家族（``reachable``）或固定材料候選超出替身訓練過的就回拒收原因（跟命令列開跑同一支 ``check_covers``；
    網頁先講，不等背景開跑才失敗）。``saved`` 是這一次方案每一片存的材料：原牆、固定區存的換過就照「要重建」講（#1100，同一支 ``check_original_walls``）；
    給了 ``plan`` 再核它交給搜尋、走得到不貼的片存的貼面構造（3a 替-03，同命令列）；給了 ``scheme`` 那幾句的片名照分區頁的
    牆名區名（``wall_words``、``zone_words``）、材料照材料庫顯示名，不露代號（協調方 12-04）。"""
    try:
        check_covers(surrogate.parent / TRAINING_FILE, materials, fixed, reachable=reachable, fixed_surfaces=fixed_surfaces,
                     model=surrogate)
        if saved is not None:
            search = [] if plan is None else [name for name, mode in zip(plan.surfaces, plan.modes, strict=True) if mode == "search"]
            walls = {} if scheme is None else face_words(scheme)
            names = {name: zone_words(name.partition("@")[0], name.partition("@")[2] or WHOLE_WALL_KEY, walls) for name in saved}
            labels = {entry.id: family_display_name(entry.label) for entry in (*builtin_entries(), *materials.entries)}
            check_original_walls(surrogate.parent / TRAINING_FILE, original_walls_of(saved),
                                 held_walls(saved, fixed_surfaces or {}), kept_walls(saved, search, {} if plan is None else plan.allowed),
                                 materials, names if scheme is not None else None, labels, model=surrogate)
    except SurrogateNotTrainedOn as error:
        return str(error)
    return None


def plan_configuration(plan: SearchPlan, scheme: Scheme) -> dict[str, object]:
    """這一份搜尋計畫交給開跑的那一組起跑配置（正規寫法，跟建替身寫進核對紀錄的同一支 ``configuration_document``）。"""
    return configuration_document(presets=plan.presets, mount=plan.request.mount, fixed_surfaces=plan.fixed_surfaces,
                                  max_depths=plan.max_depths, allowed=plan.allowed, scene_json=scheme.scene.model_dump_json(),
                                  ranges=plan.ranges)


def _saved(jobs: GradientJobs, scheme: Scheme) -> dict[str, SurfaceMaterial | MountedOnWall]:
    """這一次方案（快照）每一片存的材料，原牆與固定區的跟替身訓練時的比（#1100）。"""
    return scheme_saved_walls(scheme, capabilities=load_capabilities(jobs.capabilities),
                              directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))


def _surrogate(jobs: GradientJobs, scheme: Scheme) -> Path:
    path = surrogate_path(jobs.data_dir, scheme)
    rebuild = rebuild_reason(jobs.data_dir, scheme)
    if rebuild is not None:
        raise NeedsSurrogate(rebuild, path.parent)
    missing = missing_parts(path)
    if missing:
        raise NeedsSurrogate(f"要先建替身：這一份切法還沒有替身（缺{'、'.join(missing)}），"
                             "不拿別份切法的替身頂替；建好的替身放在這一格", path.parent)
    return path


def old_preview(jobs: GradientJobs, scheme_id: str, request: GradientRequest) -> dict[str, object]:
    """不開跑：轉好的參數、替身在不在、預設值、現在有沒有一跑在算。"""
    text, scheme, design = jobs.inputs(scheme_id)
    # 一次預覽只讀一份原方案（#1285-3）：計畫、固定區深度明細、房間圖共用這一份，兩讀之間原方案被存回別的內容也不會前後矛盾。
    reader = functools.cache(jobs._read_original)
    warnings: list[str] = []
    on_file = jobs.search_settings()
    plan, materials, entries = jobs.plan(scheme, design, request, read_original=reader, settings=on_file, material_warnings=warnings)
    settings = materials.settings
    path = surrogate_path(jobs.data_dir, scheme)
    missing = missing_parts(path)
    fixed = plan_fixed(plan, materials, entries)
    rebuild = rebuild_reason(jobs.data_dir, scheme)
    refused = rebuild if missing or rebuild is not None else (
        _not_trained(path, materials, fixed, plan_reachable(plan, materials.settings), plan.fixed_surfaces, _saved(jobs, scheme), plan, scheme)
        or unchecked(path, plan_configuration(plan, scheme), fixed, plan.ties))
    jobs.cards.refresh()  # 要問 nvidia-smi 就在鎖外問
    opening = Opening(scheme_id=scheme_id, text=text, scheme=scheme, design=design, plan=plan, entries=entries, surrogate=path,
                      settings=settings, settings_fingerprint=on_file.full_fingerprint)
    with jobs.lock:
        busy, cards = jobs.active_job(), jobs.cards.view()
        auto = auto_view(jobs, opening, built=not missing and refused is None) if cards else {}  # 兩張卡才有（#2081）
    # 代號 → 材料庫顯示名（內建構造預設、家族、使用者材料），只給預覽表看；計畫本身照舊只存代號（#1119）。
    targets = library_depth_targets(settings, entries, read_original=reader)
    # 方案裡有「鋼板直接貼在棉上」的構造才多這一格（#1208 第 3 支；沒命中時回覆逐位不變）。
    reference = reference_only.scheme_stage_three_block(scheme)
    # 有一區寫了自己的可調範圍才多這一格（#1199，給分區頁畫實際用的範圍；沒有時回覆逐位不變）。
    ranges = {"ranges": used_ranges(plan, settings)} if plan.ranges else {}
    return {**({} if reference is None else {"reference_only": reference}), **ranges,
            **({"material_warnings": warnings} if warnings else {}),
            **auto,
            "plan": plan.model_dump(mode="json"), "arguments": start_arguments(plan),
            **plan_view(scheme, design, plan, entries, targets, targets.labels, reader),
            "surrogate": {"found": not missing and refused is None, "slot": str(path.parent), "missing": missing,
                          "message": "要先建替身" if missing and rebuild is None else refused,
                          **({} if rebuild is None else {"needs_rebuild": True})},
            "defaults": {"max_steps": settings.descent.max_steps, "family": settings.family[0].id,
                         "families": [family.id for family in settings.family], "mount": GradientRequest().mount,
                         "device": GradientRequest().device},
            # 預覽的是方案、設計設定與搜尋設定的哪一版：開跑時帶回來核（:func:`old_start` 的 ``checked``）。
            "input_version": input_version(text, design, entries, on_file),
            "busy": busy, **cards}


def old_start(jobs: GradientJobs, scheme_id: str, request: GradientRequest, checked: str | None = None, *, auto: bool = False,
              repeat: Repeat = "all", seen: Sequence[SeenRun] | None = None, carry_on: bool = False,
              before_launch: Callable[[], None] | None = None, after_job_lock: Callable[[], None] | None = None) -> dict[str, object]:
    """``auto``：系統照空著的卡開一份或兩份起點不同的（#2081）；``repeat``：同樣的搜尋已經跑完時怎麼辦（:data:`Repeat`）；
    ``seen``：畫面當時列給人看的那幾份，跟這一刻分到的不一樣就不開、照現在的再問；``carry_on``：做完自動接著做（#2114）。

    搜尋設定檔只在這裡讀一次，之後（排隊、送出之前、引擎讀檔時）跟這一份不同就不跑（#2102）。
    ``checked``：網頁預覽時拿到的輸入版本（``preview`` 的 ``input_version``）。給了而方案或設計設定已經不是那一版
    （別的分頁改存了搜尋區）就不開跑（Astra 補審第十一批 #1108 r1-2：預覽只搜天花，開跑的快照卻是地板）；沒給的照舊。"""
    refuse_old_writer(JOB_VERSION)  # 這一支開的是舊流程：已經停用，一開始就拒絕
    text, scheme, design = jobs.inputs(scheme_id)
    jobs.cards.check(request)
    settings = jobs.search_settings()

    def stale(entries: tuple[LibraryEntry, ...]) -> None:
        refuse_changed_input(checked, input_version(text, design, entries, settings), auto)
    # 先核一次：別的分頁改的東西讓組搜尋參數本身被拒時，也照「改過了」回（網頁才會重新預覽）；組好再用那一份核一次。
    stale(jobs._library_entries())
    warnings: list[str] = []
    plan, materials, entries = jobs.plan(scheme, design, request, settings=settings, material_warnings=warnings)
    stale(entries)
    # 用途沒登記的 VPR 方案：跟預覽同一支、同一句拒收（#1468 結果頁線審查第 2 條），排在要不要先建替身之前，
    # 不讓人建完替身才知道開不了；什麼都還沒寫。
    reference_only.scheme_stage_three_block(scheme)
    surrogate = _surrogate(jobs, scheme)
    fixed = plan_fixed(plan, materials, entries)
    refused = (_not_trained(surrogate, materials, fixed, plan_reachable(plan, materials.settings), plan.fixed_surfaces, _saved(jobs, scheme),
                            plan, scheme)
               or unchecked(surrogate, plan_configuration(plan, scheme), fixed, plan.ties))
    if refused is not None:
        raise NeedsSurrogate(refused, surrogate.parent)
    opening = Opening(scheme_id=scheme_id, text=text, scheme=scheme, design=design, plan=plan, entries=entries,
                      surrogate=surrogate, settings=materials.settings, settings_fingerprint=settings.full_fingerprint)
    with jobs.launcher.starting():
        if before_launch is not None:
            before_launch()
        with jobs.lock:  # 數卡、查忙、分卡、寫工作、開服務都在這兩把鎖裡（:mod:`aosr.gui.gradient_start`）
            return {**open_searches(jobs, opening, auto=auto, asked=Asked(repeat, seen), after_job_lock=after_job_lock, carry_on=carry_on),
                    **({"material_warnings": warnings} if warnings else {})}
