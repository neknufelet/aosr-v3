"""網頁開第一、二階段擺位搜尋的工作（#700）：預覽設定、開跑、停止、接續、讀進度、放進結果清單。

一跑＝ ``data_dir/search-jobs/<工作代號>/`` 一個資料夾：
- ``job.json``：方案代號、階段、每一步（開跑／接續）的服務名與鏈檔；
- ``scheme.json``、``settings.json``：開跑那一刻方案的快照與補好的搜尋設定（命令列 ``start`` 吃的就是這兩份）；
- ``search.id``：命令列建好的搜尋資料夾代號（``start --id-file``）；搜尋資料夾本身開在 ``data_dir/searches/`` 底下，
  現成的搜尋進度頁（``/searches/<代號>``）就看得到；
- ``steps/<n>.chain.json``、``steps/<n>.log``、``steps/<n>.<步>.exit.json``、``steps/<n>.exit.json``：
  每一步的鏈檔、輸出、每一小步與整條的離開碼（``search_exec`` 寫）。

開跑＝一個使用者層獨立服務依序跑 ``start`` 與 ``auto``（細算、外圈結論、低頻診斷等附件）；接續＝只跑 ``auto``（它遇到
搜尋狀態還是「進行中」會自己接續）。網頁不記任何行程狀態在記憶體裡：照離開碼檔在不在、服務還在不在現算，網頁重開也接得回來。

停止接既有的停止記號（語意不改）：搜尋與細算兩個記號都放，批界才停；外圈已經有結論、正在補附件時記號停不到
（命令列 ``stop`` 的提示原文），或搜尋資料夾還沒建好，就停服務（最外層轉一次 SIGTERM，命令列轉成中斷、收好工作行程）。

整台機器同時只准一件重計算：跟第三階段搜尋、建替身共用同一把開跑鎖，服務清單互相看得到；命令列開的搜尋不是服務，
另讀 /proc/locks 看 ``data_dir/searches/`` 底下有沒有資料夾正被計算行程拿著。
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from aosr.config.paths import config_path
from aosr.geometry.furniture import FurnitureKind
from aosr.geometry.shoebox import Wall
from aosr.gui.gradient_exec import StepExit, write_exit
from aosr.gui.input_setup import current_posture, mode_ears, mode_ranges
from aosr.gui.gradient_jobs import (
    REPO_ROOT, SEARCH_UNIT_PREFIX, ActionRefused, LaunchFailed, Launcher, tail_lines, write_text_atomic,
)
from copy import deepcopy
from aosr.gui.construction_input import drop_optional_nulls
from aosr.gui.material_editor import plain_error, user_library_path
from aosr.gui.placement_history import (
    CONCLUSION_STATES, current_conclusion, linked_folder, placement_history_routes, saved_records, unavailable_record, web_record,
)
from aosr.gui.placement_rows import PlacementRefused, placement_for_trial, placement_rows
from aosr.gui.plan_corners import fill_corner_materials
from aosr.gui.plan_view import plan_outline
from aosr.gui.room_search import (
    RoomSearchRefused, adopt_placed, best_curve, room_curve, room_rows, room_search_request, stage_one_snapshot,
)
from aosr.gui.scheme_store import DESIGN_FIELD, take_design
from aosr.gui.search_exec import Chain, ChainStep, StepName
from aosr.gui.search_view import SEARCH_ID, held_search, search_line
from aosr.gui.stage_one_handoff import reminders, remember_adoption, retire_handoffs, revive_handoffs
from aosr.gui.wall_words import front_wall_guess
from aosr.gui.zone_design import NAME, DesignSettings, read_design
from aosr.materials.library import LibraryEntry, full_library
from aosr.reporting.evaluation import purpose_settings
from aosr.reporting.scheme import RoomPlacement, Scheme, project_facing, scheme_from_document, speaker_pair_ids
from aosr.reporting.validation import SchemeValidationError
from aosr.runtime import FemCompute, child_process_env, default_jax_cache_dir
from aosr.scoring.receiver_set import ReceiverRole
from aosr.search.labels import SEAT_LOCKED_NOTE, speaker_setup_text
from aosr.search.layout import cloud_tilt_stored
from aosr.search.layout_settings import DEFAULT_CLOUD_TILT_DEG
from aosr.search.run import IDENTITY_RESTART_NOTICE, SearchStatus
from aosr.search.select import select_refined
from aosr.search.settings import SearchSettings
from aosr.search.store import (
    REFINE_STOP_FILE, STOP_FILE, SearchStore, check_search_axis, checked_inputs, fill_settings_document,
)

JOBS_DIR: Final = "search-jobs"
PAGE: Final = Path(__file__).resolve().parent / "static" / "search_start.html"
SEARCHES_DIR: Final = "searches"
MODAL_CACHE_DIR: Final = "modal-cache"
JOB_ID = re.compile(r"[0-9a-f]{32}\Z")
# 方案封存時寫進那個名字底下每一場的工作資料夾，內容是封存包代號：清單不再列（逐塊審主線第一步 #5）。
ARCHIVED_MARK: Final = "archived-with.txt"
# 還在算的那幾種狀態：封存後仍列在清單上，人才停得到；算完就不列。
LIVE_STATES: Final = frozenset({"starting", "searching", "finishing", "stopping"})
UNIT_PREFIX: Final = SEARCH_UNIT_PREFIX
# 實量尖峰：第二階段 109 受控試跑 11.3 GB、第一階段第一批 8.8 GB（6 支工作行程）；上限約兩倍。
MEMORY_MAX: Final = "24G"
ID_FILE: Final = "search.id"
StepKind = Literal["start", "resume"]

STATE_TEXTS: Final[dict[str, str]] = {
    "starting": "開跑中（建搜尋資料夾、核方案與設定）",
    "searching": "搜尋中",
    "finishing": "細算與收尾中（細算、外圈結論、低頻診斷、交接敏感度、擺位穩定性）",
    "stopping": "停止中（這一批算完才停；收尾附件中按停會中斷附件）",
    "stopped": "已停止",
    "interrupted": "中斷了（服務不見了、被外面送了停止訊號，或命令列回報中斷）",
    # #1646 起單題超時只跳過那一題、不再整場暫停；舊的暫停換了程式就接不下去（身分守門），只能重開。
    "paused_time_limit": "因單題時間上限暫停（這是舊版的停法，程式已更新，請重開一場搜尋）",
    "failed": "失敗（原因看下面的輸出）",
    "concluded": "收尾了，但沒有完成（原因看外圈結論）",
    "done": "做完了：細算完成",
}


class SettingsRefused(ValueError):
    """設定或方案過不了建搜尋資料夾前的檢查；訊息是哪一格、為什麼。"""


class SearchBusy(ValueError):
    def __init__(self, what: str) -> None:
        super().__init__(f"已經有一件重計算在跑（{what}）：整台機器同時只跑一件，等它做完或先停掉")
        self.what = what


class SearchJobStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: StepKind
    unit: str = Field(min_length=1)
    launched_at: float
    chain: str
    stop_requested: bool = False


class SearchJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal["aosr.gui.search_job.v1"] = "aosr.gui.search_job.v1"
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    scheme_id: str
    created_at: float
    stage_one: bool
    steps: tuple[SearchJobStep, ...] = ()


def _plain(error: Exception) -> str:
    if isinstance(error, SchemeValidationError):
        return "；".join(str(problem) for problem in error.problems)
    return plain_error(error)


def current_layout(scheme: Scheme, front: str) -> dict[str, float]:
    """兩支喇叭與主位現在在哪，換成搜尋的三個距離（從 front 那面牆量）：02 的範圍從這裡往外各放一段。

    算法照 ``place`` 倒推：離前牆取兩支的平均、間距是兩支沿前牆的距離、離喇叭是主位到兩支連線（沿面向軸）。"""
    wall = Wall.from_name(front)
    axis, plane = wall.axis(), wall.plane(scheme.scene.room_m)
    inward = 1.0 if wall.kind() == "zero" else -1.0
    left, right = (scheme.speakers[name].as_tuple() for name in speaker_pair_ids(scheme))
    along = ((left[axis] - plane) * inward + (right[axis] - plane) * inward) / 2.0
    seat = (scheme.receiver_set.primary.position_m[axis] - plane) * inward
    return {"front_distance_m": along, "spacing_m": abs(left[1 - axis] - right[1 - axis]), "listening_distance_m": seat - along}


def surrounding_offsets(scheme: Scheme) -> list[dict[str, object]]:
    """周圍座位離主位的位移（02 寫「周圍點離主位多遠」、平面圖畫小點；房間外的標出來）。"""
    primary = scheme.receiver_set.primary.position_m
    return [{"receiver_id": point.receiver_id, "direction": point.direction_relative_to_primary,
             "offset_m": [a - b for a, b in zip(point.position_m, primary, strict=True)]}
            for point in scheme.receiver_set.points if point.role == ReceiverRole.SURROUNDING]


def spoken_cloud_tilt(scheme: Scheme) -> float | None:
    """天雲現在的傾角，照搜尋那一格的講法（相對聆聽方向，layout.cloud_tilt_stored；±1 的換算來回同一式）：02 固定角度那一格顯示這個。
    沒有天雲或定不出前後時回 None。"""
    cloud = next((item for item in scheme.furniture or () if item.kind == FurnitureKind.CEILING_CLOUD), None)
    if cloud is None or not isinstance(cloud.placement, RoomPlacement):
        return None
    try:
        return cloud_tilt_stored(cloud.placement.yaw_deg, project_facing(scheme), cloud.placement.tilt_deg)
    except ValueError:
        return None


def scheme_facts(scheme: Scheme) -> dict[str, object]:
    """表單旁邊要給人看的方案事實：房間、主位、兩支喇叭現在在哪、喇叭類型、有沒有家具。

    非長方形房間（``scene.plan``，切角或推牆的地板）另給 ``plan_m``：地板的角（房間座標、逆時針），02 平面圖照它畫外框、
    判周圍點出界（主線審查第一步第 34 條：修前只給外框，切掉的角畫成房內）；長方形房間不給這一鍵。"""
    room = scheme.scene.room_m
    front = front_wall_guess(scheme)
    setup = scheme.speaker_setup
    heights = {point.z for point in scheme.speakers.values()}
    posture = current_posture(json.loads(scheme.model_dump_json()))
    try:
        scheme.scene.require_whole_walls()
        zoned = None
    except ValueError:
        zoned = "牆面有分區：第二階段照分區原樣算；第一階段只收整面牆"
    return {"scheme_id": scheme.scheme_id, "purpose": scheme.purpose,
            "speaker_height_m": heights.pop() if len(heights) == 1 else None,
            "room_m": {"Lx": room.Lx, "Ly": room.Ly, "Lz": room.Lz},
            "primary_m": list(scheme.receiver_set.primary.position_m),
            "speaker_setup": None if scheme.speaker_setup is None else speaker_setup_text(scheme.speaker_setup),
            "has_speaker_setup": setup is not None,
            "speaker_kind": None if setup is None else setup.kind, "speaker_mount": None if setup is None else setup.mount,
            "cabinet_m": None if setup is None else {"width_m": setup.cabinet.width_m, "depth_m": setup.cabinet.depth_m},
            "speakers_m": [list(scheme.speakers[name].as_tuple()) for name in speaker_pair_ids(scheme)],
            "now": current_layout(scheme, front),
            "posture": posture, "mode_ranges": mode_ranges(posture), "mode_ears": mode_ears(),
            "surrounding_m": surrounding_offsets(scheme),
            "furniture": len(scheme.furniture or ()),
            "has_cloud": any(item.kind == FurnitureKind.CEILING_CLOUD for item in scheme.furniture or ()),
            "cloud_tilt_default": DEFAULT_CLOUD_TILT_DEG.model_dump(), "cloud_tilt_deg": spoken_cloud_tilt(scheme),
            "front_wall_guess": front, "seat_locked_note": SEAT_LOCKED_NOTE, "zoned": zoned,
            **({"plan_m": outline} if (outline := plan_outline(scheme)) is not None else {})}


class SearchJobs:
    """``scheme_lock`` 是網頁存方案共用的那一把：只在讀方案做快照時拿；工作狀態另一把。"""

    def __init__(self, data_dir: Path, *, launcher: Launcher, engine_commit: str, capabilities: Path,
                 scheme_lock: AbstractContextManager[object], others: Callable[[], str | None] = lambda: None,
                 python: str = sys.executable, fem: Callable[[], FemCompute] | None = None,
                 program_fingerprint: str | None = None) -> None:
        # 低頻有限元素用哪個裝置（#1639）：每開一步現讀網頁那一個設定，經環境交給搜尋行程，由它排分片。
        self.fem = fem
        self.data_dir = data_dir.resolve()
        self.root = self.data_dir / JOBS_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        self.searches = self.data_dir / SEARCHES_DIR
        self.modal_cache = self.data_dir / MODAL_CACHE_DIR
        self.launcher = launcher
        self.engine_commit = engine_commit
        self.program_fingerprint = program_fingerprint
        self.capabilities = capabilities.resolve()
        self.scheme_lock = scheme_lock
        # 同一個網頁裡別的重計算（第三階段搜尋、建替身）有沒有在跑；它們的服務也在共用的服務清單裡，這裡只多看自己的工作檔。
        self.others = others
        self.python = python
        self.lock = threading.RLock()
        # 讀走了方案、還沒登記成一場的開跑（照方案代號計數）：封存要看得到它（第 1 組 2-15）。
        self._preparing: dict[str, int] = {}

    # ---- 讀輸入 ----

    def _text(self, scheme_id: str) -> str:
        """呼叫端持 ``scheme_lock``。"""
        if not NAME.fullmatch(scheme_id):
            raise ValueError("方案代號只收英數字、底線與連字號")
        path = self.data_dir / "schemes" / f"{scheme_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"沒有方案「{scheme_id}」")
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _parsed(text: str) -> Scheme:
        try:
            return scheme_from_document(json.loads(text))
        except (ValueError, ValidationError) as error:
            raise SettingsRefused(f"方案讀不進來：{_plain(error)}") from error

    def inputs(self, scheme_id: str) -> tuple[str, Scheme]:
        with self.scheme_lock:
            text = self._text(scheme_id)
        return text, self._parsed(text)

    @contextmanager
    def _preparing_inputs(self, scheme_id: str) -> Iterator[tuple[str, Scheme]]:
        """開跑讀方案：讀的那一刻（還拿著存方案那一把鎖）就記「準備開跑」，到登記完或沒開成才拿掉。
        讀走方案、還在組設定時封存同一份，修前封存看不到這一場，照樣封存，那一場隨後掛在已封存的名字底下（第 1 組 2-15）。"""
        with self.scheme_lock:
            text = self._text(scheme_id)
            with self.lock:
                self._preparing[scheme_id] = self._preparing.get(scheme_id, 0) + 1
        try:
            yield text, self._parsed(text)
        finally:
            with self.lock:
                left = self._preparing.pop(scheme_id) - 1
                if left:
                    self._preparing[scheme_id] = left

    def settings(self, scheme: Scheme, body: object) -> SearchSettings:
        """表單 → 搜尋設定：用途照方案；可從方案推出的三格照命令列同一支補；再過建資料夾前的全部檢查（不寫檔）。"""
        if not isinstance(body, dict):
            raise SettingsRefused("搜尋設定要是一個 JSON 物件")
        document = fill_settings_document(scheme, {**body, "purpose": scheme.purpose})
        try:
            settings = SearchSettings.model_validate(document)
            project, settings = checked_inputs(scheme, settings)
            purpose_settings(config_path("quality_targets.toml"), project.purpose)
            check_search_axis(project)
        except (ValueError, ValidationError) as error:
            raise SettingsRefused(_plain(error)) from error
        return settings

    def previous(self) -> dict[str, object]:
        """``data_dir/searches/`` 底下每一場的設定（新的在前）：表單「從上一場帶入」用；讀不懂的那場略過、照講。"""
        found: list[tuple[float, dict[str, object]]] = []
        skipped: list[str] = []
        if self.searches.is_dir():
            for path in self.searches.iterdir():
                if not (SEARCH_ID.fullmatch(path.name) and path.is_dir() and not path.is_symlink()):
                    continue
                try:
                    store = SearchStore.open(path)
                    created = (path / "project.json").stat().st_mtime
                except (OSError, ValueError) as error:
                    skipped.append(f"{path.name}：{_plain(error)}")
                    continue
                settings = store.settings.model_dump(mode="json")
                settings.pop("purpose", None)
                found.append((created, {"search_id": path.name, "scheme_id": store.project.scheme_id,
                                        "created_at": created, "stage_one": store.settings.stage is not None,
                                        "settings": settings}))
        return {"searches": [item for _, item in sorted(found, key=lambda pair: pair[0], reverse=True)],
                "skipped": skipped}

    # ---- 工作檔 ----

    def _dir(self, job_id: str) -> Path:
        if not JOB_ID.fullmatch(job_id):
            raise FileNotFoundError(job_id)
        return self.root / job_id

    def _job(self, job_id: str) -> SearchJob:
        path = self._dir(job_id) / "job.json"
        if not path.is_file():
            raise FileNotFoundError(f"沒有這一跑：{job_id}")
        return SearchJob.model_validate_json(path.read_text(encoding="utf-8"))

    def _save(self, job: SearchJob) -> None:
        write_text_atomic(self._dir(job.job_id) / "job.json", job.model_dump_json())

    def _steps(self, job_id: str) -> Path:
        return self._dir(job_id) / "steps"

    @staticmethod
    def _record(path: Path) -> StepExit | None:
        return StepExit.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None

    def folder(self, job: SearchJob) -> Path | None:
        """命令列建好的搜尋資料夾（照代號檔）；還沒建好、或代號檔指的不是合法的資料夾就是 None。"""
        return linked_folder(self.searches, self._dir(job.job_id) / ID_FILE)

    def _jobs(self, *, invalid: dict[str, Exception] | None = None) -> list[SearchJob]:
        found = []
        for path in self.root.iterdir():
            if JOB_ID.fullmatch(path.name) and (path / "job.json").is_file():
                try:
                    found.append(self._job(path.name))
                except (OSError, ValueError) as error:
                    if invalid is None:
                        raise
                    invalid[path.name] = error
        return sorted(found, key=lambda job: job.created_at, reverse=True)

    # ---- 狀態 ----

    def _step_state(self, job: SearchJob, index: int) -> tuple[str, StepExit | None]:
        """running／finished／vanished：先看整條的離開碼檔，再看服務；服務不在時再讀一次（剛好在兩次之間結束）。"""
        done = self._steps(job.job_id) / f"{index}.exit.json"
        record = self._record(done)
        if record is not None:
            return "finished", record
        if self.launcher.is_active(job.steps[index].unit):
            return "running", None
        record = self._record(done)
        return ("finished", record) if record is not None else ("vanished", None)

    def _status(self, folder: Path | None) -> SearchStatus | None:
        if folder is None:
            return None
        try:
            return SearchStatus.model_validate_json((folder / "status.json").read_bytes())
        except (OSError, ValueError):
            return None

    def _state(self, job: SearchJob, folder: Path | None) -> str:
        if not job.steps:
            return "failed"
        index = len(job.steps) - 1
        step = job.steps[index]
        status, record = self._step_state(job, index)
        auto_ran = (self._steps(job.job_id) / f"{index}.auto.exit.json").is_file()
        if status == "running":
            if step.stop_requested:
                return "stopping"
            if folder is None:
                return "starting"
            current = self._status(folder)
            if current is not None and current.state == "running":
                return "searching"  # auto 遇到進行中的搜尋先接完（接續那一步、回饋開的下一輪）才細算（#1136）
            start_done = (self._steps(job.job_id) / f"{index}.start.exit.json").is_file()
            return "finishing" if step.kind == "resume" or start_done else "searching"
        if status == "vanished":
            if step.stop_requested:
                return "stopped"
            # 整條的離開碼檔還沒寫、服務就不見了：auto 那一小步已經正常結束、外圈也有對得上的結論，照結論判
            # （修前一律判中斷、又不給接續，頁面卡住；主線審查第一步第 46 條）。
            auto = self._record(self._steps(job.job_id) / f"{index}.auto.exit.json") if auto_ran else None
            concluded = auto is not None and auto.exit_code == 0 and not auto.signals
            conclusion = current_conclusion(self._status(folder)) if concluded else None
            return "interrupted" if conclusion is None else CONCLUSION_STATES.get(conclusion, "concluded")
        code = None if record is None else record.exit_code
        if step.stop_requested:
            return "stopped"
        if record is not None and record.signals:
            return "interrupted"  # 不是網頁按停：外面停了服務、登出或關機
        conclusion = current_conclusion(self._status(folder))
        if auto_ran and conclusion is not None:
            return CONCLUSION_STATES.get(conclusion, "concluded")
        if code == 0:
            return "failed" if auto_ran else "stopped"  # start 正常結束卻沒接 auto：有人放了停止記號
        if code == 4:
            return "paused_time_limit"
        if code == 3:
            return "interrupted"
        return "failed"

    def _snapshot_refusal(self, folder: Path | None) -> str | None:
        """只預檢接續；讀舊結果可繼續用它自己的快照。"""
        if folder is None:
            return None
        try:
            store = SearchStore.open(folder)
            store.settings.require_execution()
        except (OSError, ValueError) as error:
            return str(error) or type(error).__name__
        if self.program_fingerprint is not None and store.identity.program_fingerprint != self.program_fingerprint:
            return f"這場搜尋用的是舊版程式。{IDENTITY_RESTART_NOTICE}"
        return None

    def _actions(self, job: SearchJob, state: str, folder: Path | None, status: SearchStatus | None,
                 *, refusal: str | None = None) -> dict[str, bool]:
        """接續：外圈還沒結論、搜尋與細算都沒判失敗或中斷、也沒放停止記號——auto 接得下去才給。
        放進結果清單：外圈有結論、細算有第一名就給（收尾附件被停或被殺，搜尋結果照樣拿得出來）；第一階段還沒接入選。"""
        running = state in ("starting", "searching", "finishing", "stopping")
        conclusion = current_conclusion(status)
        resumable = (refusal is None and folder is not None and status is not None and conclusion is None
                     and status.state not in ("failed", "interrupted", "user_stopped", "paused_time_limit")
                     and status.refine.state not in ("failed", "interrupted")
                     and not (folder / STOP_FILE).exists() and not (folder / REFINE_STOP_FILE).exists())
        return {"stop": running,
                "resume": resumable and (state == "interrupted" or (job.stage_one and state == "failed")),
                "select": (not running and not job.stage_one and status is not None and conclusion is not None
                           and status.refine.best is not None)}

    def view(self, job: SearchJob) -> dict[str, object]:
        folder = self.folder(job)
        state = self._state(job, folder)
        status = self._status(folder)
        refusal = self._snapshot_refusal(folder) if state in ("interrupted", "failed") and current_conclusion(status) is None else None
        steps = []
        for index, step in enumerate(job.steps):
            kind, record = self._step_state(job, index)
            steps.append({"kind": step.kind, "unit": step.unit, "launched_at": step.launched_at, "state": kind,
                          "stop_requested": step.stop_requested,
                          "exit_code": None if record is None else record.exit_code,
                          "error": None if record is None else record.error,
                          "finished_at": None if record is None else record.finished_at,
                          "log_tail": tail_lines(self._steps(job.job_id) / f"{index}.log")})
        summary = None if folder is None else search_line(folder)
        best = None if status is None else status.refine.best
        return {"job_id": job.job_id, "scheme_id": job.scheme_id, "created_at": job.created_at,
                "stage_one": job.stage_one, "state": state, "state_text": STATE_TEXTS[state],
                "actions": self._actions(job, state, folder, status, refusal=refusal),
                "resume_refusal": refusal,
                "search_id": None if folder is None else folder.name,
                "search_url": None if folder is None else f"/searches/{folder.name}",
                "summary": summary,
                "outer": None if status is None else status.outer.message,
                "refine_best": best, "steps": steps}

    def _held_search(self) -> str | None:
        """``data_dir/searches/`` 底下正被計算行程拿著的搜尋資料夾（命令列開的也算）；判不出就丟錯，不當成沒有。"""
        try:
            return held_search(self.searches)
        except ValueError as error:
            raise LaunchFailed(str(error)) from error

    def active(self) -> str | None:
        """還在算的那一件：這個資料夾的搜尋工作、整台機器的重計算服務（第三階段、建替身、別處開的搜尋）、
        網頁裡別的重計算、命令列開著的搜尋。"""
        # 工作檔讀不到的服務仍會出現在整台機器的服務清單，命令列則照資料夾鎖判斷。
        for job in self._jobs(invalid={}):
            if job.steps and self._step_state(job, len(job.steps) - 1)[0] == "running":
                return job.job_id
        units = sorted(self.launcher.active_units())
        if units:
            return units[0]
        return self.others() or self._held_search()

    @contextmanager
    def launching(self) -> Iterator[None]:
        with self.lock, self.launcher.starting():
            yield

    # ---- 動作 ----

    def _launch(self, job: SearchJob, kind: StepKind, chain_steps: tuple[tuple[StepName, list[str], bool], ...],
                folder: Path | None) -> SearchJob:
        index = len(job.steps)
        steps_dir = self._steps(job.job_id)
        chain = Chain(log=str(steps_dir / f"{index}.log"), done=str(steps_dir / f"{index}.exit.json"),
                      steps=tuple(ChainStep(name=name, argv=(self.python, "-m", "aosr.search.cli", *arguments),
                                            record=str(steps_dir / f"{index}.{name}.exit.json"), append_folder=append)
                                  for name, arguments, append in chain_steps),
                      folder=None if folder is None else str(folder), search_root=str(self.searches),
                      id_file=str(self._dir(job.job_id) / ID_FILE))
        chain_path = steps_dir / f"{index}.chain.json"
        write_text_atomic(chain_path, chain.model_dump_json())
        argv = (self.python, "-m", "aosr.gui.search_exec", str(chain_path))
        step = SearchJobStep(kind=kind, unit=f"{UNIT_PREFIX}{job.job_id}-{index}", launched_at=time.time(),
                             chain=str(chain_path))
        job = job.model_copy(update={"steps": (*job.steps, step)})
        self._save(job)
        try:
            env = child_process_env(threads=1, fem=None if self.fem is None else self.fem(),
                                    jax_cache_dir=default_jax_cache_dir())
            self.launcher.launch(step.unit, argv, env=env, cwd=REPO_ROOT)
        except (LaunchFailed, OSError) as error:
            write_exit(steps_dir / f"{index}.exit.json", StepExit(exit_code=None, error=str(error), finished_at=time.time()))
            raise LaunchFailed(str(error)) from error
        return job

    def _auto_arguments(self) -> list[str]:
        return ["auto", "--modal-cache-dir", str(self.modal_cache), "--capabilities", str(self.capabilities),
                "--engine-commit", self.engine_commit]

    def preview(self, scheme_id: str, body: object) -> dict[str, object]:
        """不開跑：補好、驗過的設定，方案事實，現在整台忙不忙，與檢查的是方案檔的哪一版（``scheme_version``，
        內容的 SHA-256；開跑時帶回來核，見 :meth:`start`）。"""
        text, scheme = self.inputs(scheme_id)
        facts = scheme_facts(scheme)
        settings = self.settings(scheme, body)
        with self.lock:
            busy = self.active()
        return {"settings": settings.model_dump(mode="json"), "facts": facts, "busy": busy, "scheme_version": _version(text)}

    def facts(self, scheme_id: str) -> dict[str, object]:
        """方案事實＋讀到的是方案檔哪一版（同 :meth:`preview` 的 ``scheme_version``）：網頁檢查時拿來核，讀進來之後被別處
        改存過就不拿新的那一份檢查、開跑（逐塊審主線第一步 #4）。另給 02 的兩份提醒（#1991，``stage_one_handoff``）。"""
        text, scheme = self.inputs(scheme_id)
        return {**scheme_facts(scheme), "scheme_version": _version(text), **reminders(self.data_dir, scheme)}

    def start(self, scheme_id: str, body: object, checked: str | None = None) -> dict[str, object]:
        """``checked``：網頁檢查時拿到的方案版本（``preview`` 的 ``scheme_version``）。給了而方案檔已經不是那一版（別的分頁
        改存了同名方案）就不開跑（Astra 補審 #1130 r1-1：檢查的是 6.3 m 的房、開跑的是 7.25 m 的）；沒給的照舊（命令列、搜房型）。"""
        with self._preparing_inputs(scheme_id) as (text, scheme):
            if checked is not None and checked != _version(text):
                raise ActionRefused("方案在檢查之後改過了（可能是別的分頁存了同名方案），這次沒有開跑；再按一次會照現在的方案重新檢查")
            return self._start(scheme_id, text, scheme, body)

    def _start(self, scheme_id: str, text: str, scheme: Scheme, body: object) -> dict[str, object]:
        settings = self.settings(scheme, body)
        with self.launching():
            busy = self.active()
            if busy is not None:
                raise SearchBusy(busy)
            job_id = uuid.uuid4().hex
            directory = self._dir(job_id)
            (directory / "steps").mkdir(parents=True)
            write_text_atomic(directory / "scheme.json", text)
            write_text_atomic(directory / "settings.json", settings.model_dump_json(indent=1))
            self.searches.mkdir(parents=True, exist_ok=True)
            self.modal_cache.mkdir(parents=True, exist_ok=True)
            start = ["start", "--project", str(directory / "scheme.json"), "--settings", str(directory / "settings.json"),
                     "--root", str(self.searches), "--id-file", str(directory / ID_FILE),
                     "--capabilities", str(self.capabilities), "--engine-commit", self.engine_commit]
            job = SearchJob(job_id=job_id, scheme_id=scheme_id, created_at=time.time(), stage_one=settings.stage is not None)
            self._save(job)
            return self.view(self._launch(job, "start", (("start", start, False), ("auto", self._auto_arguments(), True)),
                                          None))

    def room_search(self, scheme_id: str, body: object) -> dict[str, object]:
        """01 一鍵搜房型：整間房的第一階段設定照進階參數清單補齊（room_search.py），其餘跟「開始」同一條路。"""
        with self._preparing_inputs(scheme_id) as (_, scheme):
            try:
                # 認門窗與原牆先讀同一份材料庫、設計設定，縮切角上限與開跑快照才不會各認各的。
                try:
                    library: tuple[LibraryEntry, ...] = tuple(full_library(user_library_path(self.data_dir)))
                except (OSError, ValueError) as error:
                    # 只比內建會把自製門窗當成牆換掉、悄悄算錯房間：讀不進來就停（同設計設定）。
                    raise RoomSearchRefused(f"材料庫讀不進來，認不出哪幾塊是門窗：{_plain(error)}") from error
                try:
                    design = read_design(self.data_dir, scheme.scheme_id)
                except (OSError, ValueError) as error:
                    raise RoomSearchRefused(f"設計設定讀不進來，認不出哪一塊是原牆：{_plain(error)}") from error
                refreshed_doc = fill_corner_materials(scheme.model_dump(mode="json"), library=library, settings=design)
                try:
                    scheme = Scheme.model_validate(refreshed_doc)
                except ValueError as error:
                    raise RoomSearchRefused(f"斜牆材質對不上側牆設定：{_plain(error)}") from error
                settings, plan_caps = room_search_request(scheme, body, today=datetime.date.today(),
                                                           library=library, settings=design)
                snapshot = stage_one_snapshot(scheme, library=library, settings=design)
            except RoomSearchRefused as error:
                raise SettingsRefused(str(error)) from error
            return self._start(scheme_id, snapshot.model_dump_json(), snapshot, settings) | {"plan_caps": plan_caps}

    def _done_folder(self, job_id: str) -> Path:
        with self.lock:
            job = self._job(job_id)
            folder = self.folder(job)
        if not job.stage_one or folder is None:
            raise ActionRefused("這一跑不是搜房型，或搜尋資料夾還沒建好")
        return folder

    def _elapsed(self, job_id: str) -> dict[str, object]:
        """這一場這一次開跑（接續就從接續那一刻）到現在跑了幾秒（頁底「跑了多久」）；照伺服器的鐘，不信瀏覽器的鐘。
        不從開場算：停了隔天才接續，中間停著的那段不算跑。"""
        with self.lock:
            job = self._job(job_id)
        start = job.steps[-1].launched_at if job.steps else job.created_at
        return {"elapsed_s": round(max(0.0, time.time() - start))}

    def rooms(self, job_id: str) -> dict[str, object]:
        try:
            return room_rows(self._done_folder(job_id)) | self._elapsed(job_id)
        except OSError as error:
            raise ActionRefused(f"搜房型結果讀不到：{_plain(error)}") from error

    def room_curve(self, job_id: str, trial: str) -> dict[str, object]:
        if not trial.isdigit():
            raise ActionRefused("試算編號要是整數")
        try:
            return room_curve(self._done_folder(job_id), int(trial))
        except (RoomSearchRefused, OSError, KeyError) as error:
            raise ActionRefused(str(error)) from error

    def _adopt_design(self, scheme_id: str, body: dict[str, object]) -> DesignSettings | None:
        """採用時優先用畫面一起送來的設計設定（頂層或 scheme 裡的 zone_design），沒帶才讀磁碟。"""
        part = None
        if DESIGN_FIELD in body:
            part = take_design({DESIGN_FIELD: body[DESIGN_FIELD]})
        elif isinstance(raw_scheme := body.get("scheme"), dict) and DESIGN_FIELD in raw_scheme:
            part = take_design({DESIGN_FIELD: raw_scheme[DESIGN_FIELD]})
        if part is not None:
            if part.settings.scheme_id != scheme_id:
                raise ActionRefused(f"送來的設計設定跟這一場搜房型的方案「{scheme_id}」不同，請重新整理後再試")
            return part.settings
        try:
            return read_design(self.data_dir, scheme_id)
        except (OSError, ValueError) as error:
            raise RoomSearchRefused(f"設計設定讀不進來，認不出哪一塊是原牆：{_plain(error)}") from error

    def _adopt_user_scheme(
        self,
        scheme_id: str,
        body: dict[str, object],
        *,
        library: tuple[LibraryEntry, ...],
        settings: DesignSettings | None,
    ) -> Scheme:
        """從採用請求或磁碟取出使用者完整方案，核對方案名並先清掉選填 null。"""
        if "scheme" in body:
            raw_scheme = body["scheme"]
            if not isinstance(raw_scheme, dict):
                raise ValueError("採用請求裡的方案資料格式不對")
            if raw_scheme.get("scheme_id") != scheme_id:
                raise ActionRefused(f"送來的方案跟這一場搜房型的方案「{scheme_id}」不同，請重新整理後再試")
            cleaned = deepcopy(raw_scheme)
            cleaned.pop(DESIGN_FIELD, None)
            drop_optional_nulls(cleaned)
            return Scheme.model_validate(fill_corner_materials(cleaned, library=library, settings=settings))
        path = self.data_dir / "schemes" / f"{scheme_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"找不到方案「{scheme_id}」")
        return Scheme.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def adopt_room(self, job_id: str, trial: str, body: object) -> dict[str, object]:
        """採用搜房型細算的第 N 間：核對工作與方案同一份，先清選填 null 再拿使用者完整方案套上候選房型。"""
        if not trial.isdigit():
            raise ActionRefused("試算編號要是整數")
        if not isinstance(body, dict):
            raise ValueError("採用候選房的資料格式不對")
        sent_job = body.get("job_id")
        if not isinstance(sent_job, str) or sent_job != job_id:
            raise ActionRefused("採用請求的搜尋工作代號跟這一場對不上，請重新整理後再試")
        with self.lock:
            job = self._job(job_id)
            folder = self.folder(job)
        if not job.stage_one or folder is None:
            raise ActionRefused("這一跑不是搜房型，或搜尋資料夾還沒建好")
        sent_scheme_id = body.get("scheme_id")
        if not isinstance(sent_scheme_id, str) or sent_scheme_id != job.scheme_id:
            raise ActionRefused(f"採用請求的方案名跟這一場搜房型的方案「{job.scheme_id}」不同，請重新整理後再試")
        try:
            store, number = SearchStore.open(folder), int(trial)
            from aosr.search.stage_one_shortlist import stage_one_shortlist
            from aosr.search.stage_one_trial import adoption_scheme
            shortlist = stage_one_shortlist(store)
            if shortlist is None or not any(row.trial_number == number and row.values is not None for row in shortlist.rows):
                raise RoomSearchRefused(f"試算 {number} 沒有細算結果")
            candidate = adoption_scheme(store, number)
            try:
                library: tuple[LibraryEntry, ...] = tuple(full_library(user_library_path(self.data_dir)))
            except (OSError, ValueError) as error:
                raise RoomSearchRefused(f"材料庫讀不進來，認不出哪幾塊是門窗：{_plain(error)}") from error
            design = self._adopt_design(job.scheme_id, body)
            user = self._adopt_user_scheme(job.scheme_id, body, library=library, settings=design)
            adopted = adopt_placed(user, candidate, library=library, settings=design)
            remember_adoption(self.data_dir, (job_id, store.search_id, number), user, candidate, adopted, library=library, settings=design)
            return adopted
        except (RoomSearchRefused, OSError, KeyError) as error:
            raise ActionRefused(str(error)) from error
        except ValueError as error:
            raise ActionRefused(_plain(error)) from error

    def best_curve(self, job_id: str, trial: str) -> dict[str, object]:
        """搜房型中目前第一名那一題的兩張曲線（01 房間圖下面）；第一名換了頁面才來問一次。"""
        if not trial.isdigit():
            raise ActionRefused("試算編號要是整數")
        try:
            return best_curve(self._done_folder(job_id), int(trial))
        except (RoomSearchRefused, OSError, ValueError, KeyError) as error:
            raise ActionRefused(str(error)) from error

    def _placement_folder(self, job_id: str) -> Path:
        with self.lock:
            job = self._job(job_id)
            folder = self.folder(job)
        if job.stage_one or folder is None:
            raise ActionRefused("這一跑不是搜擺位，或搜尋資料夾還沒建好")
        return folder

    def placements(self, job_id: str) -> dict[str, object]:
        """02 搜擺位結果帶：收斂與細算前 5 組。"""
        try:
            return placement_rows(self._placement_folder(job_id)) | self._elapsed(job_id)
        except (PlacementRefused, OSError, ValueError) as error:
            raise ActionRefused(f"搜擺位結果讀不到：{_plain(error)}") from error

    def placement(self, job_id: str, trial: str) -> dict[str, object]:
        """選中那一組的曲線與位置。"""
        try:
            return placement_for_trial(self._placement_folder(job_id), trial)
        except (OSError, ValueError, KeyError) as error:
            raise ActionRefused(str(error)) from error

    def placement_history(self) -> dict[str, object]:
        with self.lock:
            invalid: dict[str, Exception] = {}
            jobs = [job for job in self._jobs(invalid=invalid) if not job.stage_one]
            folders = [(job, self.folder(job)) for job in jobs]
            linked = {folder.name for _, folder in folders if folder is not None}
            records = []
            for job, folder in folders:
                view = self.view(job)
                if view["state"] in LIVE_STATES or not (self._dir(job.job_id) / ARCHIVED_MARK).exists():
                    records.append(web_record(view, folder))
            for job_id, error in invalid.items():
                path = self._dir(job_id)
                folder = linked_folder(self.searches, path / ID_FILE)
                if folder is not None:
                    linked.add(folder.name)
                if not (path / ARCHIVED_MARK).exists():
                    records.append(unavailable_record(error, job_id=job_id))
        return {"runs": records + saved_records(self.searches, linked, self._history_held())}

    def _history_held(self) -> str | None:
        try:
            return self._held_search()
        except LaunchFailed:
            return ""

    def get(self, job_id: str) -> dict[str, object]:
        with self.lock:
            return self.view(self._job(job_id))

    def listing(self) -> dict[str, object]:
        """清單＋整台忙不忙；查不到服務清單或鎖清單時清單照給，``busy_problem`` 照講原因、網頁照樣不准開。
        跟著方案封存掉的那幾場不列（還在算的照列，人才停得到）。"""
        with self.lock:
            views = [(self.view(job), (self._dir(job.job_id) / ARCHIVED_MARK).exists()) for job in self._jobs(invalid={})]
            jobs = [view for view, archived in views if not archived or view["state"] in LIVE_STATES]
            try:
                busy, problem = self.active(), None
            except LaunchFailed as error:
                busy, problem = None, f"查不到整台機器現在忙不忙，先不開新的一跑：{error}"
            return {"jobs": jobs, "busy": busy, "busy_problem": problem}

    def retire(self, scheme_id: str, package_id: str) -> str:
        """方案封存了：這個名字底下還沒記號的每一場都記上封存包代號，清單不再列。之後建同名的新方案，01／02 照名字找最新
        一場，修前會撿到封存前那一場、把舊房型或舊擺位寫進新方案（逐塊審主線第一步 #5）。救回那一包時拿掉（``revive``）；
        永久刪掉那一包就一直不列。已經記著別的包的不改：那是更早封存的同名方案的。
        回給封存訊息接在後面的一句：寫不進去時照講（封存本身已經做完，不倒回）。"""
        retire_handoffs(self.data_dir, scheme_id, package_id)
        try:
            with self.lock:
                for job in self._jobs():
                    mark = self._dir(job.job_id) / ARCHIVED_MARK
                    if job.scheme_id == scheme_id and not mark.exists():
                        mark.write_text(package_id + "\n", encoding="utf-8")
        except (OSError, ValueError) as error:
            return f"；但這個方案的舊搜尋沒能標成已刪（{_plain(error)}），建同名的新方案前請助理檢查"
        return ""

    def live(self, scheme_id: str) -> bool:
        """這個名字底下有沒有還在算的搜尋：封存要先擋（算到一半的那一場封存後還照名字列著，建回同名方案會被當成新方案的）。"""
        with self.lock:
            return scheme_id in self._preparing or any(
                self._state(job, self.folder(job)) in LIVE_STATES for job in self._jobs() if job.scheme_id == scheme_id)

    def revive(self, package_id: str) -> str:
        """救回封存包：記著這一包的那幾場拿掉記號，清單照列。回給救回訊息接在後面的一句（同 ``retire``）。"""
        revive_handoffs(self.data_dir, package_id)
        try:
            with self.lock:
                for mark in self.root.glob(f"*/{ARCHIVED_MARK}"):
                    if JOB_ID.fullmatch(mark.parent.name) and mark.read_text(encoding="utf-8").strip() == package_id:
                        mark.unlink()
        except (OSError, ValueError) as error:
            return f"；但這個方案的舊搜尋沒能列回來（{_plain(error)}），請助理檢查"
        return ""

    def stop(self, job_id: str) -> dict[str, object]:
        """外圈還沒結論就放搜尋與細算兩個停止記號（批界才停）；資料夾還沒建好、或外圈已有結論（正在補附件）就停服務。"""
        with self.lock:
            job = self._job(job_id)
            if not job.steps or self._step_state(job, len(job.steps) - 1)[0] != "running":
                raise ActionRefused("這一跑沒有在算，不用停")
            step, folder = job.steps[-1], self.folder(job)
            if not self._stop_by_marker(folder):
                self.launcher.stop(step.unit)
            job = job.model_copy(update={"steps": (*job.steps[:-1], step.model_copy(update={"stop_requested": True}))})
            self._save(job)
            return self.view(job)

    def _stop_by_marker(self, folder: Path | None) -> bool:
        """外圈還沒結論就放兩個記號；放完再讀一次狀態——這中間剛好下了結論（開始補附件，記號停不到）就回假、改停服務。
        資料夾還沒建好、狀態讀不到、記號放不下去，一樣回假。"""
        status = self._status(folder)
        if folder is None or status is None or current_conclusion(status) is not None:
            return False
        try:
            (folder / STOP_FILE).touch()
            (folder / REFINE_STOP_FILE).touch()
        except OSError:
            return False
        return current_conclusion(self._status(folder)) is None

    def resume(self, job_id: str) -> dict[str, object]:
        with self.launching():
            job = self._job(job_id)
            folder = self.folder(job)
            state = self._state(job, folder)
            status = self._status(folder)
            refusal = self._snapshot_refusal(folder) if current_conclusion(status) is None else None
            if not self._actions(job, state, folder, status, refusal=refusal)["resume"] or folder is None:
                # 舊快照被拒的原因照命令列同一句話帶出來；其餘就是這個狀態不能接續（#1811：訊息要有「…失敗：」開頭）。
                reason = refusal if refusal is not None else f"現在是「{STATE_TEXTS[state]}」，不能接續"
                raise ActionRefused(f"接續失敗：{reason}")
            busy = self.active()
            if busy is not None:
                raise SearchBusy(busy)
            return self.view(self._launch(job, "resume", (("auto", [*self._auto_arguments(), str(folder)], False),), folder))

    def select(self, job_id: str) -> dict[str, object]:
        """細算第一名放進結果清單（命令列 ``select`` 同一支；同一個已放過就回原來那一份）。"""
        with self.lock:
            job = self._job(job_id)
            folder = self.folder(job)
            status = self._status(folder)
            state = self._state(job, folder)
            if not self._actions(job, state, folder, status)["select"] or folder is None or status is None:
                raise ActionRefused(f"現在是「{STATE_TEXTS[state]}」，沒有可以放進結果清單的細算第一名")
            best = status.refine.best
            outcome = select_refined(SearchStore.open(folder), None if best == "baseline" else best, self.data_dir)
            return {"run_id": outcome.run_id, "url": f"/results/{outcome.run_id}", "is_new": outcome.is_new,
                    "candidate": "原方案" if best == "baseline" else f"{best} 號"}


# ---- 網址 ----

def _error(message: str, code: int, **extra: object) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=code)


def _version(text: str) -> str:
    """方案檔這一版的指紋（內容的 SHA-256）：檢查與開跑之間有沒有被改存，就比這一格。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _answer(call: Callable[[], dict[str, object]]) -> dict[str, object] | JSONResponse:
    try:
        return call()
    except FileNotFoundError as error:
        return _error(str(error), 404)
    except SearchBusy as error:
        return _error(str(error), 409, busy=error.what)
    except ActionRefused as error:
        return _error(str(error), 409)
    except LaunchFailed as error:
        return _error(str(error), 503)
    except ValueError as error:
        return _error(str(error), 400)


class SearchJobHandlers:
    def __init__(self, jobs: SearchJobs) -> None:
        self.jobs = jobs

    async def _respond(self, call: Callable[[], dict[str, object]]) -> Response:
        answer = await run_in_threadpool(_answer, call)
        return answer if isinstance(answer, JSONResponse) else JSONResponse(answer)

    async def _with_body(self, request: Request, call: Callable[[str, object], dict[str, object]]) -> Response:
        raw = await request.body()
        try:
            body: object = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return _error("搜尋設定不是 JSON", 400)
        name = request.path_params["name"]
        return await self._respond(lambda: call(name, body))

    async def preview(self, request: Request) -> Response:
        return await self._with_body(request, self.jobs.preview)

    async def start(self, request: Request) -> Response:
        checked = request.query_params.get("checked")
        return await self._with_body(request, lambda name, body: self.jobs.start(name, body, checked))

    async def facts(self, request: Request) -> Response:
        name = request.path_params["name"]
        return await self._respond(lambda: self.jobs.facts(name))

    async def listing(self, request: Request) -> Response:
        return await self._respond(self.jobs.listing)

    async def previous(self, request: Request) -> Response:
        return await self._respond(self.jobs.previous)

    async def room_search(self, request: Request) -> Response:
        return await self._with_body(request, self.jobs.room_search)

    async def rooms(self, request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await self._respond(lambda: self.jobs.rooms(job_id))

    async def room_curve(self, request: Request) -> Response:
        job_id, trial = request.path_params["job_id"], request.path_params["trial"]
        return await self._respond(lambda: self.jobs.room_curve(job_id, trial))

    async def adopt_room(self, request: Request) -> Response:
        raw = await request.body()
        try:
            body: object = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return _error("採用候選房的資料不是 JSON", 400)
        job_id, trial = request.path_params["job_id"], request.path_params["trial"]
        return await self._respond(lambda: self.jobs.adopt_room(job_id, trial, body))

    async def best_curve(self, request: Request) -> Response:
        job_id, trial = request.path_params["job_id"], request.path_params["trial"]
        return await self._respond(lambda: self.jobs.best_curve(job_id, trial))

    async def placements(self, request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await self._respond(lambda: self.jobs.placements(job_id))

    async def placement(self, request: Request) -> Response:
        job_id, trial = request.path_params["job_id"], request.path_params["trial"]
        return await self._respond(lambda: self.jobs.placement(job_id, trial))

    async def item(self, request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await self._respond(lambda: self.jobs.get(job_id))

    async def action(self, request: Request) -> Response:
        job_id, action = request.path_params["job_id"], request.path_params["action"]
        calls = {"stop": self.jobs.stop, "resume": self.jobs.resume, "select": self.jobs.select}
        if action not in calls:
            return _error(f"不認識的動作：{action}", 404)
        call = calls[action]
        return await self._respond(lambda: call(job_id))


async def _page(request: Request) -> Response:
    return FileResponse(PAGE, media_type="text/html")


def search_job_routes(jobs: SearchJobs) -> list[Route]:
    handlers = SearchJobHandlers(jobs)
    return [Route("/search-start", _page),
            *placement_history_routes(jobs.searches, jobs.placement_history, jobs._history_held, handlers._respond),
            Route("/api/search-jobs", handlers.listing),
            Route("/api/search-jobs/previous", handlers.previous),
            Route("/api/search-jobs/schemes/{name}", handlers.facts),
            Route("/api/search-jobs/schemes/{name}/preview", handlers.preview, methods=["POST"]),
            Route("/api/search-jobs/schemes/{name}/start", handlers.start, methods=["POST"]),
            Route("/api/search-jobs/schemes/{name}/room-search", handlers.room_search, methods=["POST"]),
            Route("/api/search-jobs/{job_id}", handlers.item),
            Route("/api/search-jobs/{job_id}/rooms", handlers.rooms),
            Route("/api/search-jobs/{job_id}/rooms/{trial}", handlers.room_curve),
            Route("/api/search-jobs/{job_id}/rooms/{trial}/adopt", handlers.adopt_room, methods=["POST"]),
            Route("/api/search-jobs/{job_id}/best/{trial}", handlers.best_curve),
            Route("/api/search-jobs/{job_id}/placements", handlers.placements),
            Route("/api/search-jobs/{job_id}/placements/{trial}", handlers.placement),
            Route("/api/search-jobs/{job_id}/{action}", handlers.action, methods=["POST"])]
