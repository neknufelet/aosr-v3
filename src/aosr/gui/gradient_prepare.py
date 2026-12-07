"""第三階段搜尋自動準備替身並接續開跑（#1742）。

按「開始挑材料」時若這份切法還沒有能用的替身（缺件、沒訓練過新材料、未核對、或曾被開跑閘門拒收），
伺服器自己先建替身（格子裡已有舊替身就 ``replace=True`` 重建）；建好、留出驗證兩把尺都過、准用閘門核過放進格子後，
伺服器在背景自動接著開跑挑材料，不靠瀏覽器活著（關頁、換頁、重整都不斷）。

待接續的那一筆（方案代號、開跑選項、輸入版本指紋、建模代號）寫進工作目錄的 ``prepare.json``：
- 伺服器重開後讀到上次還在準備的那一筆，立刻改標 ``interrupted``（「上次準備到一半被中斷」），不自己再開；
- 建好時輸入版本對不上（方案、設計設定或材料庫改過）就不自動開，回「準備好了，但方案在準備時改過，看過再按一次」；
- 建替身失敗、留出驗證沒過、閘門不收、被停掉或中斷都不自動開，回一句純白話原因（不含檔名、路徑、英文代號）；
- 準備中按停止停的是那個建替身，並記下已要求停止，停了就絕不接續。
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.config.material_gradient import Mount
from aosr.gui import reference_only
from aosr.gui.gradient_jobs import (
    ActionRefused, GradientJobs, JobBusy, LaunchFailed, NeedsSurrogate, input_version, write_text_atomic,
)
from aosr.gui.gradient_plan import DEFAULT_DEVICE, DEFAULT_MOUNT, Device, GradientRequest, PlanRefused
from aosr.gui.surrogate_builds import RUNNING_STATES, SurrogateBuilds, SurrogateRequest
from aosr.gui.surrogate_slots import SURROGATE_FILE, slot_dir

_LOG = logging.getLogger(__name__)

PREPARE_FILE: Final = "prepare.json"
PREPARE_VERSION: Final = "aosr.gui.gradient_prepare.v1"
STALE_MESSAGE: Final = "準備好了，但方案在準備時改過，看過再按一次"
RESTART_INTERRUPTED_MESSAGE: Final = "上次準備到一半被中斷"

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
    job_id: str | None = None
    message: str = ""
    build_state: str | None = None
    log_tail: tuple[str, ...] = ()
    max_full_solves: int | None = None
    stop_residual: float | None = None


class PrepareStartBody(BaseModel):
    """``POST /api/gradient/schemes/{name}/start`` 的請求內文（相容舊呼叫與帶 ``prepare=True`` 的新呼叫）。"""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    family: str | None = Field(default=None, min_length=1)
    mount: Mount = DEFAULT_MOUNT
    device: Device = DEFAULT_DEVICE
    max_steps: int | None = Field(default=None, ge=1, strict=True)
    frequency_batch: int | None = Field(default=None, ge=1, strict=True)
    max_depths: dict[str, dict[str, float]] = Field(default_factory=dict)
    prepare: bool = False
    max_full_solves: int | None = Field(default=None, ge=1, strict=True)
    stop_residual: float | None = Field(default=None, gt=0.0, lt=1.0)

    def gradient_request(self) -> GradientRequest:
        return GradientRequest(
            family=self.family, mount=self.mount, device=self.device,
            max_steps=self.max_steps, frequency_batch=self.frequency_batch, max_depths=self.max_depths,
        )


def _progress_text(build_view: dict[str, object]) -> str:
    state = str(build_view.get("state", "preparing"))
    short = PREPARE_PHASE_SHORT.get(state, "準備中")
    progress = build_view.get("progress")
    ratio = ""
    if isinstance(progress, dict):
        if state in ("building", "fixed_checking"):
            done, total = progress.get("full_solves"), progress.get("max_full_solves")
            if isinstance(done, int) and isinstance(total, int) and total > 0:
                ratio = f" {done}/{total}"
        elif state == "validating":
            done, total = progress.get("validation_done"), progress.get("validation_total")
            if isinstance(done, int) and isinstance(total, int) and total > 0:
                ratio = f" {done}/{total}"
    return f"先準備中：{short}{ratio}"


def _failure_text(build_state: str) -> str:
    return PREPARE_FAIL_TEXTS.get(build_state, "準備失敗，沒有開跑")


class GradientPrepare:
    """管理「缺替身先建、建好自動開挑材料」的伺服器端接續與背景監視。"""

    def __init__(self, jobs: GradientJobs, builds: SurrogateBuilds, *, poll_interval: float = 1.0) -> None:
        self.jobs = jobs
        self.builds = builds
        self.path = jobs.root / PREPARE_FILE
        self._poll_interval = poll_interval
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._mark_interrupted_on_startup()

    def close(self) -> None:
        """停止並等待背景監視執行緒結束。"""
        self._stop.set()
        watcher = self._watcher
        if watcher is not None and watcher.is_alive():
            watcher.join(timeout=5.0)
        self._watcher = None

    def _read(self) -> PendingPrepare | None:
        if not self.path.is_file():
            return None
        try:
            return PendingPrepare.model_validate_json(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _LOG.warning("無法讀取準備紀錄 %s，略過", self.path)
            return None

    def _write(self, record: PendingPrepare) -> None:
        write_text_atomic(self.path, record.model_dump_json())

    def _clear(self) -> None:
        self.path.unlink(missing_ok=True)

    def _mark_interrupted_on_startup(self) -> None:
        """伺服器重開時，若上次還留著準備中那一筆，照實改標中斷，不自動再開。"""
        with self._lock:
            record = self._read()
            if record is not None and record.state == "preparing":
                self._write(record.model_copy(update={
                    "state": "interrupted",
                    "build_state": "interrupted",
                    "message": RESTART_INTERRUPTED_MESSAGE,
                }))

    def _ensure_watcher(self) -> None:
        if self._stop.is_set():
            return
        if self._watcher is not None and self._watcher.is_alive():
            return
        self._watcher = threading.Thread(target=self._watch_loop, name="gradient-prepare", daemon=True)
        self._watcher.start()

    def _watch_loop(self) -> None:
        while not self._stop.wait(self._poll_interval):
            try:
                if not self.advance():
                    return
            except Exception:
                _LOG.exception("背景監視替身準備接續時發生錯誤")
                return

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
        result = self.jobs.preview(scheme_id, request)
        surrogate = result.get("surrogate")
        if isinstance(surrogate, dict) and surrogate.get("found") is True:
            slot = Path(str(surrogate["slot"]))
            if self.slot_refused(slot):
                result["surrogate"] = {**surrogate, "found": False, "needs_rebuild": True, "message": "替身要重建"}
        return result

    def _current_input_version(self, scheme_id: str) -> str | None:
        try:
            text, _scheme, design = self.jobs.inputs(scheme_id)
            _materials, entries = self.jobs._materials()
            return input_version(text, design, entries)
        except (OSError, ValueError, PlanRefused, FileNotFoundError):
            return None

    def _build_view(self, build_id: str) -> dict[str, object] | None:
        try:
            return self.builds.get(build_id)
        except FileNotFoundError:
            return None

    def _view(self, record: PendingPrepare, build_view: dict[str, object] | None) -> dict[str, object]:
        build_state = str(build_view["state"]) if build_view is not None else record.build_state
        can_stop = (record.state == "preparing" and build_state in RUNNING_STATES
                    and build_state != "stopping" and not record.stop_requested)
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

    def advance(self) -> bool:
        """檢查準備中的替身是否結束；結束就依結果自動開跑一次或寫明停止／失敗原因。回傳是否還需繼續監視。"""
        with self._lock:
            record = self._read()
            if record is None or record.state != "preparing":
                return False
            build_view = self._build_view(record.build_id)
            if build_view is None:
                self._write(record.model_copy(update={
                    "state": "failed", "build_state": "interrupted", "message": _failure_text("interrupted"),
                }))
                return False
            build_state = str(build_view["state"])
            if build_state in RUNNING_STATES:
                return True
            raw_tail = build_view.get("log_tail")
            log_tail = tuple(str(line) for line in raw_tail) if isinstance(raw_tail, list) else ()
            if record.stop_requested:
                self._write(record.model_copy(update={
                    "state": "failed", "build_state": "stopped",
                    "message": _failure_text("stopped"), "log_tail": log_tail,
                }))
                return False
            if build_state != "installed":
                self._write(record.model_copy(update={
                    "state": "failed", "build_state": build_state,
                    "message": _failure_text(build_state), "log_tail": log_tail,
                }))
                return False
            return self._auto_start_after_install(record, log_tail)

    def _auto_start_after_install(self, record: PendingPrepare, log_tail: tuple[str, ...]) -> bool:
        current = self._current_input_version(record.scheme_id)
        if current != record.input_version:
            self._write(record.model_copy(update={
                "state": "stale", "build_state": "installed",
                "message": STALE_MESSAGE, "log_tail": log_tail,
            }))
            return False
        try:
            job_view = self.jobs.start(record.scheme_id, record.request, checked=record.input_version)
        except ActionRefused:
            self._write(record.model_copy(update={
                "state": "stale", "build_state": "installed",
                "message": STALE_MESSAGE, "log_tail": log_tail,
            }))
            return False
        except NeedsSurrogate:
            self._write(record.model_copy(update={
                "state": "failed", "build_state": "installed",
                "message": "準備好了，但還是缺能用的模型，沒有開跑", "log_tail": log_tail,
            }))
            return False
        except JobBusy:
            self._write(record.model_copy(update={
                "state": "failed", "build_state": "installed",
                "message": "整台機器同時只跑一件，現在別的計算在算，沒有自動開跑", "log_tail": log_tail,
            }))
            return False
        except (PlanRefused, LaunchFailed, ValueError, FileNotFoundError):
            self._write(record.model_copy(update={
                "state": "failed", "build_state": "installed",
                "message": "準備好了，但自動開跑失敗，請看過再按一次", "log_tail": log_tail,
            }))
            return False
        self._write(record.model_copy(update={
            "state": "started", "build_state": "installed",
            "job_id": str(job_view["job_id"]), "message": "", "log_tail": log_tail,
        }))
        return False

    def start(
        self,
        scheme_id: str,
        request: GradientRequest,
        *,
        checked: str | None = None,
        max_full_solves: int | None = None,
        stop_residual: float | None = None,
    ) -> dict[str, object]:
        """有能用的替身就直接開挑材料；沒有或需要重建就先建替身並排定伺服器端自動接續。"""
        self.advance()
        text, scheme, design = self.jobs.inputs(scheme_id)
        _materials_pre, entries_pre = self.jobs._materials()
        if checked is not None and checked != input_version(text, design, entries_pre):
            raise ActionRefused("方案、每一區的做法或材料庫在預覽之後改過了（可能是別的分頁存的），這次沒有開跑；"
                                "已照現在的內容重新預覽，看過再按一次")
        _plan, _materials, entries = self.jobs.plan(scheme, design, request)
        if checked is not None and checked != input_version(text, design, entries):
            raise ActionRefused("方案、每一區的做法或材料庫在預覽之後改過了（可能是別的分頁存的），這次沒有開跑；"
                                "已照現在的內容重新預覽，看過再按一次")
        reference_only.scheme_stage_three_block(scheme)
        current_version = input_version(text, design, entries)
        slot = slot_dir(self.jobs.data_dir, scheme)
        if not self.slot_refused(slot):
            try:
                started = self.jobs.start(scheme_id, request, checked=checked)
                with self._lock:
                    self._clear()
                return started
            except NeedsSurrogate:
                pass
        surrogate_request = SurrogateRequest(
            max_full_solves=max_full_solves,
            stop_residual=stop_residual,
            replace=slot.exists(),
            search=request,
        )
        build_view = self.builds.start(scheme_id, surrogate_request)
        record = PendingPrepare(
            scheme_id=scheme_id,
            request=request,
            input_version=current_version,
            build_id=str(build_view["build_id"]),
            created_at=time.time(),
            state="preparing",
            build_state=str(build_view["state"]),
            max_full_solves=max_full_solves,
            stop_residual=stop_residual,
        )
        with self._lock:
            self._write(record)
            self._ensure_watcher()
        return {"preparing": True, "scheme_id": scheme_id, "build": build_view, "prepare": self._view(record, build_view)}

    def stop(self) -> dict[str, object]:
        """停止正在準備的建替身；停了就不再接續開跑。"""
        with self._lock:
            record = self._read()
            if record is None or record.state != "preparing":
                raise ActionRefused("現在沒有在先準備，不用停")
            build_view = self.builds.stop(record.build_id)
            updated = record.model_copy(update={"stop_requested": True, "build_state": str(build_view["state"])})
            self._write(updated)
            return {"prepare": self._view(updated, build_view), "build": build_view}

    def status_view(self) -> dict[str, object] | None:
        self.advance()
        with self._lock:
            record = self._read()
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
        return _error(str(error), 409, busy=error.job_id)
    except ActionRefused as error:
        return _error(str(error), 409)
    except LaunchFailed as error:
        return _error(str(error), 503)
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
        return await self._respond(self.prepare.stop)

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
            ))
        return await self._respond(lambda: self.prepare.jobs.start(name, grad_request, checked))


def gradient_prepare_routes(prepare: GradientPrepare) -> list[Route]:
    handlers = GradientPrepareHandlers(prepare)
    return [
        Route("/api/gradient/prepare", handlers.status),
        Route("/api/gradient/prepare/stop", handlers.stop, methods=["POST"]),
        Route("/api/gradient/jobs", handlers.listing),
        Route("/api/gradient/schemes/{name}/plan", handlers.preview, methods=["POST"]),
        Route("/api/gradient/schemes/{name}/start", handlers.start, methods=["POST"]),
    ]
