"""網頁開第三階段梯度搜尋的工作（#1093）：開跑、停止、接續、終點、讀進度。

一跑＝ ``data_dir/gradient/<工作代號>/`` 一個資料夾：
- ``job.json``：方案代號、請求、轉好的搜尋參數、替身路徑、每一步（開始／接續／終點）的服務名與命令列；
- ``scheme.json``、``design.json``：開跑那一刻方案與設計設定的快照。接續與終點要求方案檔逐位不變，命令列指向快照，
  不指向網頁之後還會再存的那一份；
- ``root/<搜尋代號>/``：搜尋命令列自己的資料夾（``project.json``、``status.json``、帳本、``result.json``、``endpoint.json``…）；
- ``steps/<n>.log``、``steps/<n>.exit.json``：每一步的輸出與離開碼（``gradient_exec`` 寫）。

每一步開一個使用者層的獨立服務（``systemd-run --user``，有記憶體上限；不是 ``--scope``，網頁重開、分頁被收都不連坐）。
網頁不記任何行程狀態在記憶體裡：狀態照「離開碼檔在不在、服務還在不在」現算，網頁重開也接得回來。
服務不見了又沒留下離開碼（被強殺、機器重開）照實講「中斷」，可以接續。
整台機器同時只准一跑（一張 12 GB 顯卡、46 GB 記憶體；搜尋最多約 16 GB、終點約 21 GB）。
例外只有一種（#2080，兩張卡）：兩個搜尋步驟（開始或接續）都指定了卡、而且是不同張，才准同時跑；卡號記在服務名尾巴
（``-gpu<N>``，:func:`unit_card`），別的網頁資料夾開的也看得出來。沒指定卡的、用處理器的、終點、建替身、
第一二階段搜尋、看不出卡號的服務照舊整台一次一件（:meth:`GradientJobs.conflicting_job`）。

終點那一份 ``endpoint.json`` 的基準是「方案存檔那一份材料」（固定的區已經算貼上），不是「同一套切法、每區都不貼」；
「改善多少」要用後者，由結果頁那一段算（#1092），這裡只交路徑、不把終點的改善數字當成改善多少講。
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import (
    MOUNT_RIGID, MaterialGradientSettings, fixed_target_id, is_fixed_target, load_material_gradient_settings,
)
from aosr.config.paths import config_path
from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.gradient.cli import EXIT_STOPPED
from aosr.gradient.gpu_cards import card_problem
from aosr.gradient.surrogate_coverage import (
    NOT_TRAINED_TEXT, FixedTarget, SurrogateNotTrainedOn, check_covers, check_original_walls, fixed_targets, held_walls,
    kept_walls, original_walls_of, reachable_families, scheme_saved_walls,
)
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.gradient.surrogate_fixed_checks import (
    INACCURATE_STATE_TEXT, FixedCandidateInaccurate, configuration_document, unchecked_reason,
)
from aosr.gradient.surrogate_scoring_change import SurrogateScoringChanged, before_gate_words, scoring_state_text
from aosr.gradient.folder_files import (
    ENDPOINT_FILE, ENDPOINT_PHASE_FILE, ENDPOINT_PHASE_TEXTS, EXPORTED_SCHEME_FILE, PROJECT_FILE, STATUS_FILE, STOP_FILE, EndpointPhase,
    GradientStatus,
)
from aosr.gui.gradient_completion import (
    FolderChecks, FolderSnapshot, _completed_files as _completed_files, export_retry_reason as export_retry_reason, folder_snapshot,
)
from aosr.gui.gradient_exec import StepExit, classify_launch_error, write_exit
from aosr.gui.gradient_progress import live_progress
from aosr.gui.gradient_plan import (
    Device, GradientRequest, PlanRefused, SearchPlan, TieInputs, draft_symmetry, fixed_depths, gpu_arguments, library_depth_targets,
    plan_search, start_arguments, used_ranges,
)
from aosr.gui.material_curves import range_check
from aosr.gui.material_editor import USER_LIBRARY_NAME, plain_error, user_library_path
from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.gui.problem_text import checked_scheme
from aosr.gui.scheme_snapshot import snapshot_scheme
from aosr.gui.search_view import held_search
from aosr.gui.surrogate_slots import missing_parts, rebuild_reason, surrogate_path
from aosr.gui.systemd_launcher import (
    GONE_UNIT_STATES as GONE_UNIT_STATES,
    MEMORY_MAX as MEMORY_MAX,
    RUNNING_UNIT_STATES as RUNNING_UNIT_STATES,
    SEARCH_UNIT_PREFIX as SEARCH_UNIT_PREFIX,
    START_LOCK as START_LOCK,
    UNIT_PREFIX as UNIT_PREFIX,
    USER_RUNTIME_ROOT as USER_RUNTIME_ROOT,
    Launcher as Launcher,
    LaunchFailed as LaunchFailed,
    Runner as Runner,
    SystemdLauncher as SystemdLauncher,
    _run as _run,
)
from aosr.gui.labels import WALLS
from aosr.gui.wall_words import face_words
from aosr.physics.fem_reduced_store import manifest_path
from aosr.gui.zone_construction import ComparisonWalls, OriginalReader, comparison_walls, read_original
from aosr.gui.zone_design import NAME, WHOLE_WALL_KEY, DesignSettings, moved_text, moved_zones, read_design, read_places, write_design
from aosr.gui import reference_only
from aosr.gui.zone_result import baseline_warning
from aosr.gui.zone_limits import DepthTargets, zone_words
from aosr.gui.zone_map import zone_map
from aosr.gui.material_names import family_display_name
from aosr.materials.library import LibraryEntry, builtin_entries, dump_user_library, fixed_surface, load_user_library
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial
from aosr.materials.search_library import (
    MaterialsRefused, SearchMaterials, fixed_candidates, refuse_family_clash, refuse_fixed_as_family, refuse_zone_wall,
    user_fixed_entries, with_user_materials,
)
from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated
from aosr.reporting.scheme import Scheme
from aosr.runtime import child_process_env, default_jax_cache_dir

JOBS_DIR: Final = "gradient"
JOB_ID = re.compile(r"[0-9a-f]{32}\Z")
JOB_VERSION: Final = "aosr.gui.gradient_job.v1"
LOG_TAIL_LINES: Final = 8
REPO_ROOT = Path(__file__).resolve().parents[3]
StepKind = Literal["start", "resume", "endpoint"]
# 指定了卡的搜尋步驟，服務名是「工作代號-第幾步-gpu卡號」（#2080）；建替身（aosr-gradient-surrogate-…）對不上這一條。
CARD_UNIT = re.compile(rf"{re.escape(UNIT_PREFIX)}[0-9a-f]{{32}}-[0-9]+-gpu([0-9]+)\Z")
UNKNOWN_CARDS_TEXT: Final = "不知道這台有幾張顯卡（網頁沒查），不能指定用第幾張"
GpuCards = Callable[[], int | None]

STATE_TEXTS: Final[dict[str, str]] = {
    "checking": "開跑前核對中（匯出完整模型、核替身）",
    "searching": "搜尋中",
    "stopping": "停止中（下一次求值之前停）",
    "stopped": "已停止，可以接續",
    "interrupted": "服務不見了、沒留下離開碼（可能被強制結束或機器重開），可以接續",
    "failed": "搜尋失敗",
    "surrogate_refused": "替身核不過（例如用途或評分設定改過、程式換了物理身分、或替身跟這份切法對不上），要重建替身",
    "searched": "搜尋做完了，可以跑終點",
    "endpoint_running": "終點計算中（完整模型重算）",
    "endpoint_stopping": "終點停止中",
    "endpoint_stopped": "終點已停止，可以重跑終點",
    "endpoint_interrupted": "終點的服務不見了、沒留下離開碼，可以重跑終點",
    "endpoint_failed": "終點失敗，可以重跑終點",
    "endpoint_blocked": "已有終點檔但核對不過；請將 endpoint.json 與 scheme-endpoint.json 改名保留後再重試終點",
    "done": "做完了：終點算好、方案已匯出",
}
# 替身核不過的一種（#1082 段 2-3c）：這一場的家族有替身建模時沒訓練過的；狀態照舊是 surrogate_refused（畫面有重建的路），字換這一句。
NOT_TRAINED_STATE_TEXT: Final = f"{NOT_TRAINED_TEXT}（搜尋要用的材料有替身建模時沒訓練過的；重建時會一起訓練）"
ENDPOINT_BASELINE_TEXT: Final = ("終點檔裡的基準是方案存檔那一份材料（固定的區已經算貼上），不是「同一套切法、每區都不貼」；"
                                 "改善多少以結果頁算的為準")


def endpoint_phase_text(folder: Path | None) -> str | None:
    """終點現在跑的那一段給人看的字（#1384）；沒有段落檔、讀不懂或正在換寫就回 None，照舊寫「完整模型重算」。"""
    if folder is None:
        return None
    try:
        phase = EndpointPhase.model_validate_json((folder / ENDPOINT_PHASE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return ENDPOINT_PHASE_TEXTS[phase.phase]


class NeedsSurrogate(ValueError):
    """這份切法還沒有替身；``slot`` 是該放的位置（1-6c 建好放進去）。"""

    def __init__(self, message: str, slot: Path) -> None:
        super().__init__(message)
        self.slot = slot


class JobBusy(ValueError):
    def __init__(self, job_id: str) -> None:
        super().__init__(f"已經有一跑在算（{job_id}）：整台機器同時只跑一跑，等它做完或先停掉")
        self.job_id = job_id


class ActionRefused(ValueError):
    """這一跑現在的狀態不能做這件事。"""


class JobStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: StepKind
    unit: str = Field(min_length=1)
    launched_at: float
    argv: tuple[str, ...]
    stop_requested: bool = False


class GradientJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal["aosr.gui.gradient_job.v1"] = JOB_VERSION
    job_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    scheme_id: str
    created_at: float
    plan: SearchPlan
    surrogate: str
    steps: tuple[JobStep, ...] = ()


def unit_card(unit: str) -> int | None:
    """服務用哪張卡（#2080）：指定了卡的搜尋步驟服務名尾巴是 ``-gpu<N>``；其餘回 None（沒指定或看不出來，當成佔了每一張）。"""
    found = CARD_UNIT.fullmatch(unit)
    return None if found is None else int(found.group(1))


def write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_snapshot_atomic(path: Path, text: str) -> None:
    """方案快照照位元組寫：不論哪個平台都不轉換行，網頁存的方案原樣進快照（命令列記的 scheme_sha256 對得回原檔）。"""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(text.encode("utf-8"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def public_coverage_failure(text: str) -> str:
    """涵蓋拒收的回覆保留白話原因，原始紀錄留給工作狀態判定。"""
    return text.replace(f"失敗：{SurrogateNotTrainedOn.__name__}：", "失敗：", 1)


def tail_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_TAIL_LINES:]


def plan_fixed(plan: SearchPlan, materials: SearchMaterials, entries: tuple[LibraryEntry, ...]) -> tuple[FixedTarget, ...]:
    """計畫准用清單裡的固定材料候選（材料照命令列開跑同一條 ``fixed_candidates`` 取；網頁的清單本來就是逐片）。"""
    targets = sorted({target for targets in plan.allowed.values() for target in targets if is_fixed_target(target)})
    try:
        user = user_fixed_entries([fixed_target_id(target) for target in targets], entries)
        return fixed_targets(plan.allowed, fixed_candidates(targets, materials.presets, user))
    except MaterialsRefused as error:
        raise PlanRefused(str(error)) from error


def plan_reachable(plan: SearchPlan, settings: MaterialGradientSettings) -> frozenset[str]:
    """這一跑搜尋走得到的家族：交給搜尋的每一片照計畫的准用清單（就是交給命令列的 ``--allowed``），沒清單的片＝全部家族
    （:func:`~aosr.gradient.surrogate_coverage.reachable_families`，命令列開跑同一支）。"""
    search = [surface for surface, mode in zip(plan.surfaces, plan.modes, strict=True) if mode == "search"]
    return reachable_families(settings, search, plan.allowed, plan.fixed_surfaces.values())


def _listed_families(design: DesignSettings | None) -> frozenset[str] | None:
    """每個搜尋區都明列准用材料時，組計畫前就知道哪些使用者家族可能用到。"""
    if design is None:
        return None
    selected: set[str] = set()
    for zones in design.zones.values():
        for zone in zones.values():
            if zone.mode == "search":
                if zone.allowed is None:
                    return None
                selected.update(zone.allowed)
    return frozenset(selected)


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


def _unchecked(surrogate: Path, plan: SearchPlan, scheme: Scheme, fixed: tuple[FixedTarget, ...]) -> str | None:
    """准用清單有固定材料時：替身裝進格子之前有沒有用這一組起跑配置核過每個候選（#1082 段 2-8）；沒有就回原因、要重建
    （開跑那一道自己再比一次身分：逐欄相同才沿用紀錄的數字、否則照舊重核，#1142；這裡只讓網頁先講、不說「可以直接開搜尋」）。"""
    return unchecked_reason(surrogate.parent, manifest_path(surrogate), plan_configuration(plan, scheme), fixed, plan.ties)


class GradientJobs:
    """``scheme_lock`` 是網頁存方案、設計設定、封存共用的那一把：只在讀方案與設計設定做快照時拿；工作狀態另一把。"""

    def __init__(self, data_dir: Path, *, launcher: Launcher, engine_commit: str, capabilities: Path,
                 scheme_lock: AbstractContextManager[object], settings_path: Path | None = None,
                 python: str = sys.executable, gpu_cards: GpuCards | None = None) -> None:
        """``gpu_cards``：數這台有幾張顯卡（正式入口交 :func:`aosr.gradient.gpu_cards.card_count`，#2080）；第一次用到才數、
        之後沿用（卡不會在網頁開著時換）。不給就不數：不能指定卡，回覆裡也不多「每張卡忙不忙」那一格。"""
        # 服務的工作目錄是 repo 根，交給命令列的路徑一律先換成絕對路徑（相對路徑在服務裡會指到別處）。
        self.data_dir = data_dir.resolve()
        self.root = self.data_dir / JOBS_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        self.launcher = launcher
        self.engine_commit = engine_commit
        self.capabilities = capabilities.resolve()
        self.scheme_lock = scheme_lock
        self.settings_path = None if settings_path is None else settings_path.resolve()
        self.python = python
        self.lock = threading.RLock()
        self._completion = FolderChecks(self.lock)
        self._gpu_cards = None if gpu_cards is None else functools.cache(gpu_cards)

    # ---- 讀輸入 ----

    def _library_entries(self) -> tuple[LibraryEntry, ...]:
        try:
            return load_user_library(user_library_path(self.data_dir))
        except (OSError, ValueError, ValidationError) as error:
            raise PlanRefused(f"使用者材料庫（{USER_LIBRARY_NAME}）讀不進來，搜尋不開：{plain_error(error)}") from error

    def _materials(self, *, required: frozenset[str] | None = None) -> tuple[SearchMaterials, tuple[LibraryEntry, ...]]:
        """搜尋設定接上使用者材料庫的可最佳化材料（#1082 段 2-3a），與使用者材料本身；材料庫讀不進來照講原因、不開。

        接材料庫之前先比材料代號與家族代號的重疊（#1202-2）：撞名就拒收（判斷住材料層 ``refuse_family_clash``，命令列叫同一支）。
        擋在這裡，``plan`` 與 ``depth_targets`` 都拿到同一句話，也走在 ``with_user_materials`` 的家族驗證之前——可最佳化材料撞名才不會先丟出 pydantic 的原始錯誤。"""
        settings = self.search_settings()
        entries = self._library_entries()
        try:
            refuse_family_clash(settings, entries)
            return with_user_materials(settings, load_construction_presets(config_path("construction_presets.toml")),
                                       entries, required=required), entries
        except MaterialsRefused as error:
            raise PlanRefused(str(error)) from error

    def plan(self, scheme: Scheme, design: DesignSettings | None, request: GradientRequest, *,
             pair: bool = True, read_original: OriginalReader | None = None,
             material_warnings: list[str] | None = None) -> tuple[SearchPlan, SearchMaterials, tuple[LibraryEntry, ...]]:
        """設計設定轉成搜尋參數，跟這一場的材料（設定檔家族＋材料庫）與使用者材料本身；建替身（``surrogate_builds``）走同一支。
        ``pair=False`` 不配左右對稱（分區頁自己拿整份配對結果時用）。``read_original``：讀原方案用哪一支（預覽交它自己那份
        只讀一次的，#1285-3）；沒給就每次現讀。"""
        from aosr.gradient.material_checks import check_reachable_materials

        required = _listed_families(design)
        materials, entries = self._materials(required=required)
        listed = () if design is None else tuple(target for zones in design.zones.values() for item in zones.values()
                                                 for target in item.allowed or ())
        try:
            refuse_fixed_as_family((request.family,), entries)
            refuse_zone_wall(listed, entries)
        except MaterialsRefused as error:
            raise PlanRefused(str(error)) from error
        fixed_ids = frozenset((*(preset.id for preset in load_construction_presets(config_path("construction_presets.toml"))),
                               *(entry.id for entry in entries if fixed_surface(entry) is not None)))
        family_ids = {family.id for family in materials.settings.family} | {entry.id for entry in entries}
        effective = (request.model_copy(update={"family": None})
                     if required is not None and request.family not in required and request.family in family_ids else request)
        plan = plan_search(scheme, design, effective, materials.settings, fixed_ids, range_check=range_check,
                           depth_targets=library_depth_targets(materials.settings, entries,
                                                               read_original=read_original or self._read_original),
                           tie_inputs=TieInputs(materials.presets, entries, self.capabilities), pair=pair)
        # 空使用者材料庫（資料目錄沒有 materials.json）沒有材料要核對：不讀頻點，也不叫材料檢查（#1813）。
        # 有材料庫時照舊讀軸、照舊核對，行為不變。
        notes: Sequence[str] = ()
        if entries:
            axis = low_frequency_axis_frequencies(scheme.scene.low_frequency_axis or LowFrequencyAxis.SEARCH_48)[0]
            try:
                notes = check_reachable_materials(materials, axis, reachable=plan_reachable(plan, materials.settings),
                                                  entries=entries, density_kg_m3=scheme.scene.density_kg_m3,
                                                  sound_speed_m_s=scheme.scene.sound_speed_m_s)
            except MaterialsRefused as error:
                raise PlanRefused(str(error)) from error
        if material_warnings is not None:
            material_warnings.extend(notes)
        return plan, materials, entries

    def symmetry(self, document: object, design_value: object) -> dict[str, object]:
        """分區頁的左右對稱配對（#1206；表單草稿與還沒存的設計設定，同開跑那一支算法與引擎檢查）。"""
        def planned(scheme: Scheme, design: DesignSettings | None) -> tuple[SearchPlan, MaterialGradientSettings, TieInputs]:
            plan, materials, entries = self.plan(scheme, design, GradientRequest(), pair=False)
            return plan, materials.settings, TieInputs(materials.presets, entries, self.capabilities)

        return draft_symmetry(document, design_value, planned)

    def _read_original(self, name: str) -> ComparisonWalls:
        # 原牆六面數字照這一份網頁交進來的能力表（capabilities，能力與驗證範圍表）驗，不讓它自己讀預設那一張（#1532-L4）。
        return read_original(self.data_dir, name, self.scheme_lock,
                             lambda scheme: comparison_walls(scheme, capabilities=load_capabilities(self.capabilities)))

    def depth_targets(self) -> DepthTargets:
        """立面圖限制檢查判准用材料組放不放得下用的那一份（跟開跑同一份材料庫）；材料庫讀不進來丟 :class:`PlanRefused`。"""
        materials, entries = self._materials()
        return library_depth_targets(materials.settings, entries, read_original=self._read_original)

    def search_settings(self) -> MaterialGradientSettings:
        return load_material_gradient_settings(self.settings_path or config_path("material_gradient.toml"))

    def inputs(self, scheme_id: str) -> tuple[str, Scheme, DesignSettings | None]:
        if not NAME.fullmatch(scheme_id):
            raise ValueError("方案代號只收英數字、底線與連字號")
        with self.scheme_lock:
            path = self.data_dir / "schemes" / f"{scheme_id}.json"
            if not path.is_file():
                raise FileNotFoundError(f"沒有方案「{scheme_id}」")
            # 照位元組讀：CRLF 換行的方案檔，快照也要逐位元組相同（read_text 會把 \r\n 換成 \n，快照雜湊就跟原檔不同）。
            text = path.read_bytes().decode("utf-8")
            design = read_design(self.data_dir, scheme_id)
            places = read_places(self.data_dir, scheme_id) if design is not None else None
        scheme = checked_scheme(json.loads(text))
        moved = moved_zones(design, scheme, places) if design is not None else []
        if moved:
            # 重新切過區、設計設定還沒跟著重存：舊做法不照名字套到別處那一區（Astra 補審 #1087，第十二批第 16 條）。
            raise ValueError("設計設定跟方案對不上（" + "；".join(moved_text(*pair) for pair in moved) + "），先在立面圖重存每一區的做法")
        # 沒填低頻軸補正式擺位搜尋軸、斜牆照側牆補材質（:mod:`aosr.gui.scheme_snapshot`，03 頁底的草稿也走這一套）；
        # 都不用補就是同一個物件，快照照原檔位元組。方案檔本身不改。
        if (snapshot := snapshot_scheme(scheme, self.capabilities)) is not scheme:
            scheme, text = snapshot, snapshot.model_dump_json()
        return text, scheme, design

    def _saved(self, scheme: Scheme) -> dict[str, SurfaceMaterial | MountedOnWall]:
        """這一次方案（快照）每一片存的材料，原牆與固定區的跟替身訓練時的比（#1100）。"""
        return scheme_saved_walls(scheme, capabilities=load_capabilities(self.capabilities),
                                     directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))

    def _surrogate(self, scheme: Scheme) -> Path:
        path = surrogate_path(self.data_dir, scheme)
        rebuild = rebuild_reason(self.data_dir, scheme)
        if rebuild is not None:
            raise NeedsSurrogate(rebuild, path.parent)
        missing = missing_parts(path)
        if missing:
            raise NeedsSurrogate(f"要先建替身：這一份切法還沒有替身（缺{'、'.join(missing)}），"
                                 "不拿別份切法的替身頂替；建好的替身放在這一格", path.parent)
        return path

    # ---- 工作檔 ----

    def _dir(self, job_id: str) -> Path:
        if not JOB_ID.fullmatch(job_id):
            raise FileNotFoundError(job_id)
        return self.root / job_id

    def _job(self, job_id: str) -> GradientJob:
        path = self._dir(job_id) / "job.json"
        if not path.is_file():
            raise FileNotFoundError(f"沒有這一跑：{job_id}")
        return GradientJob.model_validate_json(path.read_text(encoding="utf-8"))

    def started_with_materials(self, job_id: str) -> bool:
        """這一跑開跑那一步有沒有帶使用者材料庫（``--materials``，工作資料夾會留一份快照）：分得出「開跑時材料庫是空的」
        與「應該有的快照不見了」（#1201-a）。"""
        steps = self._job(job_id).steps
        return bool(steps) and steps[0].kind == "start" and "--materials" in steps[0].argv

    def _save(self, job: GradientJob) -> None:
        write_text_atomic(self._dir(job.job_id) / "job.json", job.model_dump_json())

    def _exit_path(self, job_id: str, index: int) -> Path:
        return self._dir(job_id) / "steps" / f"{index}.exit.json"

    def _log_path(self, job_id: str, index: int) -> Path:
        return self._dir(job_id) / "steps" / f"{index}.log"

    def _exit(self, job_id: str, index: int) -> StepExit | None:
        path = self._exit_path(job_id, index)
        return StepExit.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None

    def folder(self, job: GradientJob) -> Path | None:
        """搜尋命令列在 ``root`` 底下開的那一個資料夾；開跑前核對那一段還沒有。"""
        root = self._dir(job.job_id) / "root"
        found = sorted(path for path in root.iterdir() if not path.name.startswith(".") and (path / PROJECT_FILE).is_file()) if root.is_dir() else []
        if len(found) > 1:
            raise RuntimeError(f"{root} 底下有 {len(found)} 個搜尋資料夾，一跑只該有一個")
        return found[0] if found else None

    # ---- 狀態 ----

    def _step_state(self, job: GradientJob, index: int) -> tuple[str, StepExit | None]:
        """running／finished／vanished：先看離開碼檔，再看服務；服務不在時再讀一次（剛好在兩次之間結束）。"""
        record = self._exit(job.job_id, index)
        if record is not None:
            return "finished", record
        if self.launcher.is_active(job.steps[index].unit):
            return "running", None
        record = self._exit(job.job_id, index)
        return ("finished", record) if record is not None else ("vanished", None)

    def _state(self, job: GradientJob, folder: Path | None, *, probe: bool = True) -> str:
        if not job.steps:
            return "failed"
        step = job.steps[-1]
        status, record = self._step_state(job, len(job.steps) - 1)
        endpoint = step.kind == "endpoint"
        if status == "running":
            if step.stop_requested:
                return "endpoint_stopping" if endpoint else "stopping"
            return "endpoint_running" if endpoint else ("searching" if folder is not None else "checking")
        code = None if record is None else record.exit_code
        if code == 0:
            return "done" if endpoint else "searched"
        check = self._completion.check(folder_snapshot(folder, endpoint=endpoint), probe=probe)
        if check.completed:
            return "done" if endpoint else "searched"
        if endpoint and folder is not None and not check.unavailable and ((folder / ENDPOINT_FILE).exists() or check.reason is not None):
            return "endpoint_blocked"
        if status == "vanished":
            if step.stop_requested:
                return "endpoint_stopped" if endpoint else "stopped"
            return "endpoint_interrupted" if endpoint else "interrupted"
        if code == EXIT_STOPPED:
            return "endpoint_stopped" if endpoint else "stopped"
        if endpoint:
            return "endpoint_failed"
        if step.kind == "start" and self._refusal(job) is not None:
            return "surrogate_refused"
        return "failed"

    def _refusal(self, job: GradientJob) -> type[ValueError] | None:
        """最後一步的輸出裡命令列印的是哪一種替身核不過（「梯度搜尋開始失敗：<例外名>：<原因>」）；不是就是 None。"""
        text = before_gate_words(self._last_log(job))
        for kind in (SurrogateNotTrainedOn, FixedCandidateInaccurate, SurrogateScoringChanged, ReducedModelNotValidated):
            if f"失敗：{kind.__name__}：" in text:
                return kind
        return None

    def _last_log(self, job: GradientJob) -> str:
        log = self._log_path(job.job_id, len(job.steps) - 1)
        return log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""

    def _actions(self, job: GradientJob, state: str, folder: Path | None) -> dict[str, bool]:
        running = state in ("checking", "searching", "stopping", "endpoint_running", "endpoint_stopping")
        return {"stop": running,
                "resume": folder is not None and state in ("stopped", "interrupted", "failed"),
                "endpoint": folder is not None and state in ("searched", "endpoint_stopped", "endpoint_interrupted",
                                                             "endpoint_failed")}

    def _progress(self, folder: Path | None) -> tuple[dict[str, object] | None, str | None]:
        if folder is None or not (folder / STATUS_FILE).is_file():
            return None, None
        try:
            status = GradientStatus.model_validate_json((folder / STATUS_FILE).read_text(encoding="utf-8")).model_dump(mode="json")
        except (OSError, ValueError) as error:
            return None, f"狀態檔讀不懂：{type(error).__name__}"
        if isinstance(message := status.get("message"), str):
            status["message"] = public_coverage_failure(message)
        try:
            return live_progress(folder, status), None
        except OSError:
            # 帳本這一刻讀不開（正在換檔、權限）：照狀態檔寫的那份，下一次輪詢再讀帳本。
            return status, None

    def view(self, job: GradientJob) -> dict[str, object]:
        folder = self.folder(job)
        state = self._state(job, folder, probe=False)
        progress, note = self._progress(folder)
        steps = []
        for index, step in enumerate(job.steps):
            status, record = self._step_state(job, index)
            steps.append({"kind": step.kind, "unit": step.unit, "launched_at": step.launched_at, "state": status,
                          "stop_requested": step.stop_requested,
                          "exit_code": None if record is None else record.exit_code,
                          "error": None if record is None else record.error,
                          "finished_at": None if record is None else record.finished_at,
                          "log_tail": [public_coverage_failure(line) for line in tail_lines(self._log_path(job.job_id, index))]})
        endpoint = None
        if folder is not None and (folder / ENDPOINT_FILE).is_file():
            endpoint = {"file": str(folder / ENDPOINT_FILE), "exported_scheme": str(folder / EXPORTED_SCHEME_FILE),
                        "baseline_note": ENDPOINT_BASELINE_TEXT}
        return {"job_id": job.job_id, "scheme_id": job.scheme_id, "created_at": job.created_at,
                # 這一次開跑（接續就從接續那一刻）到現在幾秒：停著的那段不算跑。
                "elapsed_s": round(max(0.0, time.time() - (job.steps[-1].launched_at if job.steps else job.created_at))),
                "state": state, "state_text": self._state_text(job, state), "actions": self._actions(job, state, folder),
                "plan": job.plan.model_dump(mode="json"), "max_steps": job.plan.max_steps,
                "folder": None if folder is None else str(folder), "progress": progress, "progress_note": note,
                "steps": steps, "endpoint": endpoint, "wall_names": self._wall_names(job)}

    def _wall_names(self, job: GradientJob) -> dict[str, str]:
        """這一跑自己那份方案快照的牆名（#1134）：清單跨方案，不能借頁面上現在選的那一份；快照讀不出照座標名。"""
        try:
            return face_words(Scheme.model_validate_json(
                (self._dir(job.job_id) / "scheme.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return dict(WALLS)

    def _state_text(self, job: GradientJob, state: str) -> str:
        if state == "endpoint_blocked":
            folder = self.folder(job)
            if folder is not None and not (folder / ENDPOINT_FILE).exists():
                return self._completion.check(folder_snapshot(folder, endpoint=True), probe=False).reason or STATE_TEXTS[state]
        if state == "endpoint_running":
            phase = endpoint_phase_text(self.folder(job))
            if phase is not None:
                return f"終點計算中（{phase}）"
        text = STATE_TEXTS[state]
        if state == "surrogate_refused":
            refusal = self._refusal(job)
            if refusal is SurrogateNotTrainedOn:
                text = NOT_TRAINED_STATE_TEXT
            if refusal is FixedCandidateInaccurate:
                text = INACCURATE_STATE_TEXT
            if refusal is SurrogateScoringChanged:
                text = scoring_state_text(self._last_log(job))
        if job.steps and state in ("failed", "interrupted", "stopped", "endpoint_failed", "endpoint_interrupted", "endpoint_stopped", "surrogate_refused"):
            check = self._completion.check(folder_snapshot(self.folder(job), endpoint=job.steps[-1].kind == "endpoint"), probe=False)
            if check.unavailable:
                return f"{text}；完成狀態一時核不出來"
        return text

    def _jobs(self) -> list[GradientJob]:
        found = []
        for path in self.root.iterdir():
            if JOB_ID.fullmatch(path.name) and (path / "job.json").is_file():
                found.append(GradientJob.model_validate_json((path / "job.json").read_text(encoding="utf-8")))
        return sorted(found, key=lambda job: job.created_at, reverse=True)

    def active_job(self) -> str | None:
        """還在算的那一跑：先看這個資料夾的工作，再看整台機器有沒有別處開的重計算服務，最後看命令列開著的搜尋。"""
        for job in self._jobs():
            if job.steps and self._step_state(job, len(job.steps) - 1)[0] == "running":
                return job.job_id
        units = sorted(self.launcher.active_units())
        if units:
            return units[0]
        # 命令列開的第一、二階段搜尋不是服務，讀鎖清單看網頁的搜尋區有沒有資料夾正被拿著（#700）。
        try:
            return held_search(self.data_dir / "searches")
        except ValueError as error:
            raise LaunchFailed(str(error)) from error

    def _running_cards(self) -> list[tuple[str, int | None]]:
        """還在算的每一件（代號或服務名）與它用哪張卡（None＝沒指定或看不出來）；跟 :meth:`active_job` 看同三處、同順序。"""
        found: list[tuple[str, int | None]] = []
        for job in self._jobs():
            if job.steps and self._step_state(job, len(job.steps) - 1)[0] == "running":
                found.append((job.job_id, unit_card(job.steps[-1].unit)))
        found.extend((unit, unit_card(unit)) for unit in sorted(self.launcher.active_units()))
        try:
            held = held_search(self.data_dir / "searches")
        except ValueError as error:
            raise LaunchFailed(str(error)) from error
        if held is not None:
            found.append((held, None))
        return found

    def conflicting_job(self, card: int | None) -> str | None:
        """要在第 ``card`` 號卡上開一個搜尋步驟，擋住它的那一件（#2080）。沒指定卡就是 :meth:`active_job`（整台一次一件，跟以前
        一樣）；指定了卡，只有「別的搜尋步驟也指定了卡、而且是別張」不擋，其餘（沒指定卡、看不出卡號、別種計算）照舊擋。"""
        if card is None:
            return self.active_job()
        return next((who for who, used in self._running_cards() if used is None or used == card), None)

    def card_count(self) -> int | None:
        """這台有幾張顯卡；網頁沒交數法、或數不出來回 None。"""
        return None if self._gpu_cards is None else self._gpu_cards()

    def check_card(self, request: GradientRequest) -> None:
        """請求指定的卡用不用得了（#2080）：沒指定什麼都不做；用不了丟 :class:`ActionRefused`，什麼都還沒寫。"""
        if request.gpu_index is None:
            return
        problem = UNKNOWN_CARDS_TEXT if self._gpu_cards is None else card_problem(request.gpu_index, self.card_count())
        if problem is not None:
            raise ActionRefused(problem)

    def card_view(self) -> dict[str, object]:
        """兩張卡以上才多一格 ``gpu_cards``：每張卡要開搜尋會被哪一件擋（:meth:`conflicting_job`），給畫面照選的卡停用「開始」。
        一張卡、不知道幾張、或查不到服務清單（清單那一格已經照講原因、不准開）都不多這一格，回覆跟以前一樣。"""
        count = self.card_count()
        if count is None or count < 2:
            return {}
        try:
            running = self._running_cards()
        except LaunchFailed:
            return {}
        busy = [next((who for who, used in running if used is None or used == card), None) for card in range(count)]
        return {"gpu_cards": {"count": count, "busy": busy}}

    @contextmanager
    def launching(self) -> Iterator[None]:
        """查忙到開好服務整段拿開服務那一層給的鎖（:meth:`Launcher.starting`，整台共用）：同一個資料夾的兩個網頁行程
        （重開交接那一瞬間）、或兩個不同資料夾的網頁，都不會同時查到空閒而各開一跑；鎖放掉時服務已經在服務清單裡了。"""
        with self.launcher.starting(), self.lock:
            yield

    # ---- 動作 ----

    def _launch(self, job: GradientJob, kind: StepKind, arguments: Sequence[str], card: int | None = None) -> GradientJob:
        """``card``：這一步只用第幾張卡（#2080），記在服務名尾巴；沒指定服務名跟以前一樣。"""
        index = len(job.steps)
        argv = (self.python, "-m", "aosr.gui.gradient_exec", str(self._exit_path(job.job_id, index)),
                str(self._log_path(job.job_id, index)), "--", self.python, "-m", "aosr.gradient.cli", *arguments)
        unit = f"{UNIT_PREFIX}{job.job_id}-{index}" + ("" if card is None else f"-gpu{card}")
        step = JobStep(kind=kind, unit=unit, launched_at=time.time(), argv=argv)
        job = job.model_copy(update={"steps": (*job.steps, step)})
        self._save(job)
        env = child_process_env(threads=1, jax_cache_dir=default_jax_cache_dir())
        try:
            self.launcher.launch(step.unit, argv, env=env, cwd=REPO_ROOT)
        except (LaunchFailed, OSError, subprocess.TimeoutExpired) as error:
            verdict = classify_launch_error(
                error, is_active=lambda: self.launcher.is_active(step.unit),
                has_exit=lambda: self._exit(job.job_id, index) is not None)
            if verdict == "running":
                return job
            message = "啟動服務逾時，沒有回應" if isinstance(error, subprocess.TimeoutExpired) else str(error)
            if verdict == "failed":
                write_exit(self._exit_path(job.job_id, index), StepExit(exit_code=None, error=message,
                                                                       finished_at=time.time()))
            raise LaunchFailed(message) from error
        return job

    def set_baseline(self, scheme_id: str, original: str) -> dict[str, object]:
        """挑材料頁「原本的房間」那一格：只改設計設定的 ``original_scheme_id``，在存檔那一把鎖裡讀、改、寫——
        頁面手上那一份設計設定可能已經舊了（別的分頁剛存了深度、准用），整份送回去會把它蓋掉（審查 #1374）。"""
        for name in (scheme_id, original):
            if not NAME.fullmatch(name):
                raise ValueError("方案代號只收英數字、底線與連字號")
        if original == scheme_id:
            raise ValueError("原本的房間不能是這一份自己")
        with self.scheme_lock:
            schemes = self.data_dir / "schemes"
            for name in (scheme_id, original):
                if not (schemes / f"{name}.json").is_file():
                    raise FileNotFoundError(f"沒有方案「{name}」")
            scheme = checked_scheme(json.loads((schemes / f"{scheme_id}.json").read_text(encoding="utf-8")))
            design = read_design(self.data_dir, scheme_id) or DesignSettings(scheme_id=scheme_id)
            # 只改原方案這一格：每一區的位置那一份原樣不動，不替沒重看過的做法蓋上現在的切法。
            write_design(self.data_dir, design.model_copy(update={"original_scheme_id": original}), scheme, stamp=False)
        return {"scheme_id": scheme_id, "original_scheme_id": original}

    def preview(self, scheme_id: str, request: GradientRequest) -> dict[str, object]:
        """不開跑：轉好的參數、替身在不在、預設值、現在有沒有一跑在算。"""
        text, scheme, design = self.inputs(scheme_id)
        # 一次預覽只讀一份原方案（#1285-3）：計畫、固定區深度明細、房間圖共用這一份，兩讀之間原方案被存回別的內容也不會前後矛盾。
        reader = functools.cache(self._read_original)
        warnings: list[str] = []
        plan, materials, entries = self.plan(scheme, design, request, read_original=reader, material_warnings=warnings)
        settings = materials.settings
        path = surrogate_path(self.data_dir, scheme)
        missing = missing_parts(path)
        fixed = plan_fixed(plan, materials, entries)
        rebuild = rebuild_reason(self.data_dir, scheme)
        refused = rebuild if missing or rebuild is not None else (
            _not_trained(path, materials, fixed, plan_reachable(plan, materials.settings),
                         plan.fixed_surfaces, self._saved(scheme), plan, scheme)
            or _unchecked(path, plan, scheme, fixed))
        with self.lock:
            busy = self.active_job()
            cards = self.card_view()
        # 代號 → 材料庫顯示名（內建構造預設、家族、使用者材料），只給預覽表看；計畫本身照舊只存代號（#1119）。
        targets = library_depth_targets(settings, entries, read_original=reader)
        labels = dict(targets.labels)
        # 方案裡有「鋼板直接貼在棉上」的構造才多這一格（#1208 第 3 支；沒命中時回覆逐位不變）。
        reference = reference_only.scheme_stage_three_block(scheme)
        # 有一區寫了自己的可調範圍才多這一格（#1199，給分區頁畫實際用的範圍；沒有時回覆逐位不變）。
        ranges = {"ranges": used_ranges(plan, settings)} if plan.ranges else {}
        return {**({} if reference is None else {"reference_only": reference}), **ranges,
                **({"material_warnings": warnings} if warnings else {}),
                "plan": plan.model_dump(mode="json"), "arguments": start_arguments(plan), "labels": labels,
                # 牆名跟著方案走（#1134）：定得出前牆時叫前後左右。
                "wall_names": face_words(scheme),
                "fixed_depths": fixed_depths(plan, scheme, design, targets),
                # 開跑之前先講結果頁會把哪些區當成沒動（#1128）：要指原方案就在跑幾個小時之前指。
                "baseline_warning": baseline_warning(scheme, design, rigid=request.mount == MOUNT_RIGID,
                                                     library=(*builtin_entries(), *entries), planned=plan.allowed),
                # 原本的房間指了哪一份（挑材料頁左欄那一行；沒指是 None）。
                "original_scheme_id": design.original_scheme_id if design is not None else None,
                # 房間圖（跟「這間房貼什麼」同一套號碼，取代代號表；老闆 11-29）。
                "zone_map": zone_map(scheme, design, plan, (*builtin_entries(), *entries),
                                     frozenset(entry.id for entry in builtin_entries()), labels,
                                     reader(design.original_scheme_id)
                                     if design is not None and design.original_scheme_id else None),
                "surrogate": {"found": not missing and refused is None, "slot": str(path.parent), "missing": missing,
                              "message": "要先建替身" if missing and rebuild is None else refused,
                              **({} if rebuild is None else {"needs_rebuild": True})},
                "defaults": {"max_steps": settings.descent.max_steps, "family": settings.family[0].id,
                             "families": [family.id for family in settings.family], "mount": GradientRequest().mount,
                             "device": GradientRequest().device},
                # 預覽的是方案與設計設定的哪一版：開跑時帶回來核（:meth:`start` 的 ``checked``）。
                "input_version": input_version(text, design, entries),
                "busy": busy, **cards}

    def start(self, scheme_id: str, request: GradientRequest, checked: str | None = None,
              *, before_launch: Callable[[], None] | None = None,
              after_job_lock: Callable[[], None] | None = None) -> dict[str, object]:
        """``checked``：網頁預覽時拿到的輸入版本（``preview`` 的 ``input_version``）。給了而方案或設計設定已經不是那一版
        （別的分頁改存了搜尋區）就不開跑（Astra 補審第十一批 #1108 r1-2：預覽只搜天花，開跑的快照卻是地板）；沒給的照舊。"""
        text, scheme, design = self.inputs(scheme_id)
        self.check_card(request)

        def stale(entries: tuple[LibraryEntry, ...]) -> None:
            if checked is not None and checked != input_version(text, design, entries):
                raise ActionRefused("方案、每一區的做法或材料庫在預覽之後改過了（可能是別的分頁存的），這次沒有開跑；"
                                    "已照現在的內容重新預覽，看過再按一次")
        # 先核一次：別的分頁改的東西讓組搜尋參數本身被拒時，也照「改過了」回（網頁才會重新預覽）；組好再用那一份核一次。
        stale(self._library_entries())
        warnings: list[str] = []
        plan, materials, entries = self.plan(scheme, design, request, material_warnings=warnings)
        stale(entries)
        # 用途沒登記的 VPR 方案：跟預覽同一支、同一句拒收（#1468 結果頁線審查第 2 條），排在要不要先建替身之前，
        # 不讓人建完替身才知道開不了；什麼都還沒寫。
        reference_only.scheme_stage_three_block(scheme)
        surrogate = self._surrogate(scheme)
        fixed = plan_fixed(plan, materials, entries)
        refused = (_not_trained(surrogate, materials, fixed, plan_reachable(plan, materials.settings),
                                  plan.fixed_surfaces, self._saved(scheme), plan, scheme)
                   or _unchecked(surrogate, plan, scheme, fixed))
        if refused is not None:
            raise NeedsSurrogate(refused, surrogate.parent)
        with self.launcher.starting():
            if before_launch is not None:
                before_launch()
            with self.lock:
                busy = self.conflicting_job(request.gpu_index)
                if busy is not None:
                    raise JobBusy(busy)
                job_id = uuid.uuid4().hex
                directory = self._dir(job_id)
                (directory / "root").mkdir(parents=True)
                (directory / "steps").mkdir()
                snapshot = directory / "scheme.json"
                write_snapshot_atomic(snapshot, text)
                if design is not None:
                    write_text_atomic(directory / "design.json", design.model_dump_json())
                # 每一跑都照規定表比對實際用什麼跑，不合就停下報錯（老闆 12-04，compute_devices.toml）。
                arguments = ["start", "--scheme", str(snapshot), "--surrogate", str(surrogate), "--purpose", scheme.purpose,
                             "--root", str(directory / "root"), "--capabilities", str(self.capabilities),
                             "--engine-commit", self.engine_commit, "--compute-check"]
                if self.settings_path is not None:
                    arguments.extend(("--settings", str(self.settings_path)))
                if entries:
                    library = directory / USER_LIBRARY_NAME
                    write_text_atomic(library, dump_user_library(entries))
                    arguments.extend(("--materials", str(library)))
                if any(is_fixed_target(target) for targets in plan.allowed.values() for target in targets):
                    # 准用清單有固定材料：開跑前每個各做一組完整解留出驗證。顯卡一律 1 個工人（命令列自己定）；
                    # 人選了退回處理器時照規定表開多核（109 實量 4 行程，#1036；老闆 12-04 不准單核）。
                    from aosr.config.compute_devices import stage_cpu_cores

                    arguments.extend(("--workers", str(stage_cpu_cores("fixed_material_check"))))
                job = GradientJob(job_id=job_id, scheme_id=scheme_id, created_at=time.time(), plan=plan,
                                  surrogate=str(surrogate))
                try:  # 緊貼開跑前再核（查忙、寫快照的空檔裡關站或被判中斷就不開，#1742 HIGH-1 尾巴）
                    if after_job_lock is not None:
                        after_job_lock()
                except BaseException:
                    shutil.rmtree(directory, ignore_errors=True)  # 沒有 job.json 的資料夾清單不收，清掉不留半套
                    raise
                self._save(job)
                return {**self.view(self._launch(job, "start", [*arguments, *start_arguments(plan)], card=request.gpu_index)),
                        **({"material_warnings": warnings} if warnings else {})}

    def _completion_snapshot(self, job: GradientJob) -> FolderSnapshot:
        status, record = self._step_state(job, len(job.steps) - 1) if job.steps else ("vanished", None)
        needed = bool(job.steps) and status != "running" and (record is None or record.exit_code != 0)
        return folder_snapshot(self.folder(job) if needed else None,
                               endpoint=bool(job.steps) and job.steps[-1].kind == "endpoint")

    def get(self, job_id: str) -> dict[str, object]:
        with self.lock:
            snapshot = self._completion_snapshot(self._job(job_id))
        self._completion.check(snapshot)
        with self.lock:
            return self.view(self._job(job_id))

    def listing(self) -> dict[str, object]:
        """清單＋整台機器現在忙不忙（同開跑鎖的 :meth:`active_job`）：網頁每次輪詢靠它停用「開始搜尋」（#1119）。
        查不到服務清單時不讓整張清單失敗，``busy_problem`` 照講原因、網頁照樣不准開。"""
        with self.lock:
            snapshots = [self._completion_snapshot(job) for job in self._jobs()]
        for snapshot in snapshots:
            self._completion.check(snapshot)
        with self.lock:
            jobs = [self.view(job) for job in self._jobs()]
            try:
                busy, problem = self.active_job(), None
            except LaunchFailed as error:
                busy, problem = None, f"查不到整台機器現在忙不忙，先不開新的一跑：{error}"
            return {"jobs": jobs, "busy": busy, "busy_problem": problem, **({} if problem else self.card_view())}

    def _marker_holds(self, step: JobStep, folder: Path) -> bool:
        """放停止記號停得到嗎：搜尋的步驟才看記號；接續那一步還要等工作行程已經起來（狀態檔是這一步之後寫的）——
        命令列接續開頭會先清掉舊記號，在那之前放的記號會被一起清掉。"""
        if step.kind == "start":
            return True
        if step.kind != "resume":
            return False
        try:
            status = GradientStatus.model_validate_json((folder / STATUS_FILE).read_text(encoding="utf-8"))
            return datetime.fromisoformat(status.started_at).timestamp() >= step.launched_at
        except (OSError, ValueError):
            return False

    def stop(self, job_id: str) -> dict[str, object]:
        """記號停得到（:meth:`_marker_holds`）就放停止記號（下一次求值之前停、回「已停止」）；其餘（開跑前核對、
        接續剛開、終點）停服務：最外層轉一次 SIGTERM，命令列轉成中斷、收好工作行程，一樣回「已停止」。"""
        with self.lock:
            job = self._job(job_id)
            if not job.steps or self._step_state(job, len(job.steps) - 1)[0] != "running":
                raise ActionRefused("這一跑沒有在算，不用停")
            step, folder = job.steps[-1], self.folder(job)
            if folder is not None and self._marker_holds(step, folder):
                (folder / STOP_FILE).touch()
            else:
                self.launcher.stop(step.unit)
            job = job.model_copy(update={"steps": (*job.steps[:-1], step.model_copy(update={"stop_requested": True}))})
            self._save(job)
            return self.view(job)

    def _follow_up(self, job_id: str, action: Literal["resume", "endpoint"]) -> dict[str, object]:
        self.get(job_id)  # 完成核對在開服務與工作鎖之外；鎖內只採用仍符合內容鍵的快取。
        with self.launching():
            job = self._job(job_id)
            folder = self.folder(job)
            state = self._state(job, folder, probe=False)
            if not self._actions(job, state, folder)[action] or folder is None:
                word = "接續" if action == "resume" else "跑終點"
                raise ActionRefused(f"現在是「{STATE_TEXTS[state]}」，不能{word}")
            # 接續沿用開跑那張卡（卡號不進搜尋身分，要再給一次）；終點照舊整台一次一件（吃記憶體約 21 GB）。
            card = job.plan.request.gpu_index if action == "resume" else None
            busy = self.conflicting_job(card)
            if busy is not None:
                raise JobBusy(busy)
            if action == "resume":
                return self.view(self._launch(job, "resume", ["resume", str(folder), "--compute-check", *gpu_arguments(card)],
                                              card=card))
            # 上一跑留下的段落檔先清：新行程走到它自己清檔之前，網頁不准讀到舊段落（#1384 審查中 2）。
            (folder / ENDPOINT_PHASE_FILE).unlink(missing_ok=True)
            return self.view(self._launch(job, "endpoint", endpoint_arguments(folder, job.plan.request.device)))

    def resume(self, job_id: str) -> dict[str, object]:
        return self._follow_up(job_id, "resume")

    def endpoint(self, job_id: str) -> dict[str, object]:
        return self._follow_up(job_id, "endpoint")


def endpoint_arguments(folder: Path, device: Device) -> list[str]:
    """算終點的命令列：每一跑都比對規定表；人選了退回處理器時照規定表開多核（老闆 12-04：不准單核）。"""
    from aosr.config.compute_devices import stage_cpu_cores

    arguments = ["endpoint", str(folder), "--device", device, "--compute-check"]
    if device == "cpu":
        arguments.extend(("--workers", str(stage_cpu_cores("endpoint"))))
    return arguments


# ---- 網址 ----

def input_version(text: str, design: DesignSettings | None, entries: tuple[LibraryEntry, ...] = ()) -> str:
    """開跑輸入這一版的指紋：方案快照、設計設定（沒有就空字串）與使用者材料庫的 SHA-256。預覽與開跑之間有沒有被改存，
    就比這一格；材料庫也算（別的分頁收窄了材料的可調範圍，開跑就搜另一組範圍，逐塊審主線第一步 #7）。
    沒有使用者材料時不多放那一格，指紋跟以前逐位相同。"""
    parts = [text, None if design is None else design.model_dump_json(), *((dump_user_library(entries),) if entries else ())]
    payload = json.dumps(parts, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _error(message: str, code: int, **extra: object) -> JSONResponse:
    return JSONResponse({"error": message, **extra}, status_code=code)


async def _request_body(request: Request) -> GradientRequest:
    raw = await request.body()
    return GradientRequest.model_validate(json.loads(raw) if raw.strip() else {})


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
    except subprocess.TimeoutExpired:
        return _error("服務指令逾時，沒有回應，請稍後再試", 503)
    except (PlanRefused, ValueError) as error:
        return _error(str(error), 400)


class GradientHandlers:
    def __init__(self, jobs: GradientJobs) -> None:
        self.jobs = jobs

    async def _respond(self, call: Callable[[], dict[str, object]]) -> Response:
        answer = await run_in_threadpool(_answer, call)
        return answer if isinstance(answer, JSONResponse) else JSONResponse(answer)

    async def _with_body(self, request: Request,
                         call: Callable[[str, GradientRequest], dict[str, object]]) -> Response:
        try:
            body = await _request_body(request)
        except ValidationError as error:
            return _error("開跑選項格式不對：" + "；".join(str(item["msg"]) for item in error.errors()), 400)
        except ValueError:
            return _error("開跑選項不是 JSON", 400)
        name = request.path_params["name"]
        return await self._respond(lambda: call(name, body))

    async def preview(self, request: Request) -> Response:
        return await self._with_body(request, self.jobs.preview)

    async def start(self, request: Request) -> Response:
        checked = request.query_params.get("checked")
        return await self._with_body(request, lambda name, body: self.jobs.start(name, body, checked))

    async def baseline(self, request: Request) -> Response:
        try:
            body = json.loads(await request.body() or b"{}")
        except ValueError:
            return _error("不是 JSON", 400)
        original = body.get("original_scheme_id") if isinstance(body, dict) else None
        if not isinstance(original, str):
            return _error("要給 original_scheme_id（原本的房間是哪一份方案）", 400)
        name = request.path_params["name"]
        return await self._respond(lambda: self.jobs.set_baseline(name, original))

    async def listing(self, request: Request) -> Response:
        return await self._respond(self.jobs.listing)

    async def item(self, request: Request) -> Response:
        job_id = request.path_params["job_id"]
        return await self._respond(lambda: self.jobs.get(job_id))

    async def action(self, request: Request) -> Response:
        job_id, action = request.path_params["job_id"], request.path_params["action"]
        calls = {"stop": self.jobs.stop, "resume": self.jobs.resume, "endpoint": self.jobs.endpoint}
        if action not in calls:
            return _error(f"不認識的動作：{action}", 404)
        call = calls[action]
        return await self._respond(lambda: call(job_id))


def gradient_routes(jobs: GradientJobs, *, include_managed: bool = True) -> list[Route]:
    handlers = GradientHandlers(jobs)
    managed = [Route("/api/gradient/jobs", handlers.listing),
               Route("/api/gradient/schemes/{name}/plan", handlers.preview, methods=["POST"]),
               Route("/api/gradient/schemes/{name}/start", handlers.start, methods=["POST"])] if include_managed else []
    return [*managed,
            Route("/api/gradient/jobs/{job_id}", handlers.item),
            Route("/api/gradient/jobs/{job_id}/{action}", handlers.action, methods=["POST"]),
            Route("/api/gradient/schemes/{name}/baseline", handlers.baseline, methods=["POST"])]
