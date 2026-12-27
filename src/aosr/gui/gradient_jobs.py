"""網頁開第三階段梯度搜尋的工作（#1093）：開跑、停止、接續、終點、讀進度。

一跑＝ ``data_dir/gradient/<工作代號>/`` 一個資料夾：
- ``job.json``：方案代號、請求、轉好的搜尋參數、替身路徑、每一步（開始／接續／終點）的服務名與命令列；
- ``scheme.json``、``design.json``：開跑那一刻方案與設計設定的快照。接續與終點要求方案檔逐位不變，命令列指向快照，
  不指向網頁之後還會再存的那一份；
- ``root/<搜尋代號>/``：搜尋命令列自己的資料夾（``project.json``、``status.json``、帳本、``result.json``、``endpoint.json``…）；
- ``steps/<n>.log``、``steps/<n>.exit.json``：每一步的輸出與離開碼（``gradient_exec`` 寫）；准跑記號不在這裡，在整台共用的執行期資料夾（#2095）。

每一步開一個使用者層的獨立服務（``systemd-run --user``，有記憶體上限；不是 ``--scope``，網頁重開、分頁被收都不連坐）。
網頁不記任何行程狀態在記憶體裡：狀態照「離開碼檔在不在、服務還在不在」現算，網頁重開也接得回來。
服務不見了又沒留下離開碼（被強殺、機器重開）照實講「中斷」，可以接續。
整台機器同時只准一跑（一張 12 GB 顯卡、46 GB 記憶體；搜尋最多約 16 GB、終點約 21 GB）。
例外只有兩張卡各跑一份搜尋（#2080，``gradient_cards``）。

舊替身流程留下的工作只准看（#2208）：清單與單筆只讀不寫，開跑、停止、接續、終點與改紀錄一律在動任何檔、放准跑記號之前就拒絕，
拿到鎖之後再核一次。清單有兩種：帶 ``X-AOSR-View: 1`` 的是最佳化材料新頁的投影（不送資料夾、內部路徑與裝置，舊工作列出來、標唯讀）；
沒帶的是共用頁照舊的格式，不列只准看的工作（``finish_steps.js`` 對做完而沒採用的會自己畫採用鍵）。

終點那一份 ``endpoint.json`` 的基準是「方案存檔那一份材料」（固定的區已經算貼上），不是「同一套切法、每區都不貼」；
「改善多少」要用後者，由結果頁那一段算（#1092），這裡只交路徑、不把終點的改善數字當成改善多少講。
"""
from __future__ import annotations

import functools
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
from aosr.gradient import folder_files
from aosr.gradient.cli import EXIT_STOPPED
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
from aosr.gui.gradient_carry import ADOPTED_FILE, GOING_TEXT, between_steps, carry_extras, hold_waiting, new_round, read_carry, stop_target, then_arguments
from aosr.gui.gradient_cards import ActionRefused as ActionRefused, CardRules, GpuCards as GpuCards, Running, running_cards, step_unit
from aosr.gui.gradient_records import (
    GradientJob as GradientJob, JobBusy as JobBusy, JobStep as JobStep, NeedsSurrogate as NeedsSurrogate, StepKind as StepKind,
    ReadOnlyJob as ReadOnlyJob, editing, input_version as input_version, job_admitted, refuse_old_writer, refuse_read_only, JOB_VERSION,
    write_snapshot_atomic as write_snapshot_atomic, write_text_atomic as write_text_atomic,
)
from aosr.gui.gradient_resumable import RESUMABLE_STATES, UNCHECKED_TEXT, CannotResume, DeadEnd, dead_end, dead_text, program_now
from aosr.gui.gradient_start import (
    UNSETTLED_TEXT, Asked, Groups, Opening, Repeat, RepeatFound, SeenRun, auto_view, grant, job_extras, open_searches, read_groups, refuse_busy,
    refuse_changed_input, refuse_unsettled, turned_out_running,
)
from aosr.gui.gradient_exec import StepExit
from aosr.gui.gradient_progress import StopAsks, ask_before_stop, final_score, live_progress
from aosr.gui.gradient_plan import (
    GradientRequest, PlanRefused, SearchPlan, TieInputs, draft_symmetry, endpoint_arguments as endpoint_arguments, fixed_depths,
    gpu_arguments, library_depth_targets, plan_search, start_arguments, used_ranges,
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
from aosr.gui.zone_block_names import face_labels
from aosr.gui.zone_map import zone_map
from aosr.gui.material_names import family_display_name
from aosr.materials.library import LibraryEntry, builtin_entries, fixed_surface, load_user_library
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
LOG_TAIL_LINES: Final = 8
REPO_ROOT = Path(__file__).resolve().parents[3]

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
    "unknown": UNSETTLED_TEXT,
}
VIEW_HEADER: Final = "X-AOSR-View"
_RUNNING_STATES: Final = frozenset(("checking", "searching", "stopping", "endpoint_running", "endpoint_stopping"))
_BROKEN_STATES: Final = frozenset(("failed", "surrogate_refused", "endpoint_failed", "endpoint_blocked"))
_ACTION_LABELS: Final[dict[str, str]] = {"stop": "停止", "resume": "接著跑", "endpoint": "跑終點", "recompute": "另外算 04"}
# 指定了卡的搜尋還沒算出任何東西就停下（#2081）：沒有搜尋資料夾，接續不了，不說「可以接續」。
NO_DATA_TEXTS: Final[dict[str, str]] = {
    "stopped": "停下了，還沒算出東西，請重新開始",
    "interrupted": "中斷了，還沒算出東西，請重新開始",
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
        # 每次現查方法（不先綁住）：考卷換掉這個物件的 active_job 時，選卡規則也看得到（#2080）
        self.cards = CardRules(gpu_cards, lambda: self._running_cards(), lambda: self.active_job())

    # ---- 讀輸入 ----

    def _library_entries(self) -> tuple[LibraryEntry, ...]:
        try:
            return load_user_library(user_library_path(self.data_dir))
        except (OSError, ValueError, ValidationError) as error:
            raise PlanRefused(f"使用者材料庫（{USER_LIBRARY_NAME}）讀不進來，搜尋不開：{plain_error(error)}") from error

    def _materials(self, settings: MaterialGradientSettings, *,
                   required: frozenset[str] | None = None) -> tuple[SearchMaterials, tuple[LibraryEntry, ...]]:
        """搜尋設定接上使用者材料庫的可最佳化材料（#1082 段 2-3a），與使用者材料本身；材料庫讀不進來照講原因、不開。

        接材料庫之前先比材料代號與家族代號的重疊（#1202-2）：撞名就拒收（判斷住材料層 ``refuse_family_clash``，命令列叫同一支）。
        擋在這裡，``plan`` 與 ``depth_targets`` 都拿到同一句話，也走在 ``with_user_materials`` 的家族驗證之前——可最佳化材料撞名才不會先丟出 pydantic 的原始錯誤。"""
        entries = self._library_entries()
        try:
            refuse_family_clash(settings, entries)
            return with_user_materials(settings, load_construction_presets(config_path("construction_presets.toml")),
                                       entries, required=required), entries
        except MaterialsRefused as error:
            raise PlanRefused(str(error)) from error

    def plan(self, scheme: Scheme, design: DesignSettings | None, request: GradientRequest, *,
             pair: bool = True, read_original: OriginalReader | None = None, settings: MaterialGradientSettings | None = None,
             material_warnings: list[str] | None = None) -> tuple[SearchPlan, SearchMaterials, tuple[LibraryEntry, ...]]:
        """設計設定轉成搜尋參數，跟這一場的材料（設定檔家族＋材料庫）與使用者材料本身；建替身（``surrogate_builds``）走同一支。
        ``pair=False`` 不配左右對稱（分區頁自己拿整份配對結果時用）。``read_original``：讀原方案用哪一支（預覽交它自己那份
        只讀一次的，#1285-3）；沒給就每次現讀。``settings``：已經讀好的搜尋設定，沒給就現讀。"""
        from aosr.gradient.material_checks import check_reachable_materials

        required = _listed_families(design)
        materials, entries = self._materials(settings or self.search_settings(), required=required)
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
        materials, entries = self._materials(self.search_settings())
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
        if folder_files.read_standing("job", path) == "unknown":  # 版本不認得：不拿任何一版的格式硬讀
            raise ReadOnlyJob(folder_files.UNKNOWN_TEXT)
        return GradientJob.model_validate_json(path.read_text(encoding="utf-8"))

    def started_with_materials(self, job_id: str) -> bool:
        """這一跑開跑那一步有沒有帶使用者材料庫（``--materials``，工作資料夾會留一份快照）：分得出「開跑時材料庫是空的」
        與「應該有的快照不見了」（#1201-a）。"""
        steps = self._job(job_id).steps
        return bool(steps) and steps[0].kind == "start" and "--materials" in steps[0].argv

    def _save(self, job: GradientJob) -> None:
        """整份寫回。別的網頁剛記下的「要停」留著：停止不拿開跑鎖，``job`` 可能是它記之前讀的（#2095）。
        鎖前、鎖後各判一次權：舊的工作不改、也不寫新的舊版紀錄（#2208）。"""
        self._refuse_write(job)
        with editing(self._dir(job.job_id)):
            self._refuse_write(job)
            path = self._dir(job.job_id) / "job.json"
            asked = {step.unit for step in self._job(job.job_id).steps if step.stop_requested} if path.is_file() else set()
            write_text_atomic(path, job.with_stop(asked).model_dump_json())

    def _refuse_write(self, job: GradientJob) -> None:
        refuse_old_writer(job.schema_version)
        refuse_read_only(self._dir(job.job_id), new=True)

    def _refuse_fixed(self, job_id: str) -> None:
        """要動已經在的一份工作之前：沒有這一跑照講沒有，只准看的就拒絕。"""
        self._job(job_id)
        refuse_read_only(self._dir(job_id))

    def _ask_stop(self, job_id: str, unit: str) -> GradientJob:
        """只在這一步記下「要停」，其餘照磁碟上現在的。"""
        self._refuse_fixed(job_id)
        with editing(self._dir(job_id)):
            self._refuse_fixed(job_id)
            job = self._job(job_id).with_stop({unit})
            write_text_atomic(self._dir(job_id) / "job.json", job.model_dump_json())
        return job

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
        """running／finished／vanished：先看離開碼檔，再看服務；服務不在時再讀一次（剛好在兩次之間結束）。
        明確被拒的就是失敗；記著「逾時沒回應」的才再問服務，它可能晚一點才起來（#2081、#2097）。"""
        record = self._exit(job.job_id, index)
        if record is not None and not record.unanswered:
            return "finished", record
        if self.launcher.is_active(job.steps[index].unit):
            return "running", None
        record = self._exit(job.job_id, index)
        return ("finished", record) if record is not None else ("vanished", None)

    def _state(self, job: GradientJob, folder: Path | None, *, probe: bool = True, last: tuple[str, StepExit | None] | None = None) -> str:
        """``last``：最後一步剛查過的 :meth:`_step_state`；沒給就現查。"""
        if not job.steps:
            return "failed"
        step = job.steps[-1]
        status, record = last or self._step_state(job, len(job.steps) - 1)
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

    def _actions(self, job: GradientJob, state: str, folder: Path | None, dead: DeadEnd | None = None) -> dict[str, bool]:
        """``dead``：注定接不起來的原因（:func:`dead_end`）；有就不給接續。"""
        running = state in _RUNNING_STATES
        return {"stop": running,
                "resume": folder is not None and state in RESUMABLE_STATES and dead is None,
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

    def _shown(self, job: GradientJob, folder: Path | None) -> tuple[str, list[tuple[str, StepExit | None]]]:
        """給畫面的狀態與每一步的狀態。指定了卡的那一份查不到服務在不在時寫 ``unknown``，不讓一份拖垮整張清單（#2081）；
        整份只看最後一步，較早的步驟查不到只寫在它自己那一行（#2097）。開跑、接續、停止不走這一支，查不到照舊丟錯、不准開。"""
        steps: list[tuple[str, StepExit | None]] = []
        for index in range(len(job.steps)):
            try:
                steps.append(self._step_state(job, index))
            except (LaunchFailed, subprocess.TimeoutExpired):
                if job.plan.request.gpu_index is None:
                    raise
                steps.append(("unknown", self._exit(job.job_id, index)))
        last = steps[-1] if steps else None
        return "unknown" if last is not None and last[0] == "unknown" else self._state(job, folder, probe=False, last=last), steps

    def view(self, job: GradientJob, groups: Groups | None = None) -> dict[str, object]:
        """``groups``：清單一次算好的「哪幾份是同一次」；沒給就現算。"""
        folder = self.folder(job)
        state, shown = self._shown(job, folder)
        progress, note = self._progress(folder)
        steps = []
        for index, (step, (status, record)) in enumerate(zip(job.steps, shown, strict=True)):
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
        dead, text = dead_end(job, state, folder, self._completion), self._state_text(job, state)
        groups, text, actions = groups or read_groups(self, self._jobs()), dead_text(text, dead) if dead else text, self._actions(job, state, folder, dead)
        found: dict[str, object] = {"job_id": job.job_id, "scheme_id": job.scheme_id, "created_at": job.created_at,
                # 這一次開跑（接續就從接續那一刻）到現在幾秒：停著的那段不算跑。
                "elapsed_s": round(max(0.0, time.time() - (job.steps[-1].launched_at if job.steps else job.created_at))),
                "state": state, "state_text": text, "actions": actions,
                "plan": job.plan.model_dump(mode="json"), "max_steps": job.plan.max_steps,
                "folder": None if folder is None else str(folder), "progress": progress, "progress_note": note,
                "steps": steps, "endpoint": endpoint, "wall_names": self._wall_names(job), **(dead.fields() if dead else {}),
                **job_extras(self, job, folder, progress, state, groups), **carry_extras(self, job, state, text, actions, groups)}
        if job_admitted(directory := self._dir(job.job_id)):
            return found
        # 只准看的：每個動作都關掉、不講「可以接續」，也不留自動接續那一格（畫面會照它畫下一步）。放在最後才蓋得過上面每一格。
        found.pop("carry", None)
        return {**found, "actions": dict.fromkeys(actions, False), "read_only": True,
                "state_text": str(folder_files.ReadOnlyFolder(folder_files.job_standing(directory)))}

    def _wall_names(self, job: GradientJob) -> dict[str, str]:
        """這一跑自己那份方案快照的牆名（#1134）：清單跨方案，不能借頁面上現在選的那一份；快照讀不出照座標名。"""
        try:
            return face_words(Scheme.model_validate_json(
                (self._dir(job.job_id) / "scheme.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return dict(WALLS)

    def _plain_text(self, job: GradientJob, state: str) -> str:
        """狀態那一句；指定了卡的還沒算出東西就停下，不說可以接續。"""
        empty = job.plan.request.gpu_index is not None and self.folder(job) is None
        return NO_DATA_TEXTS.get(state, STATE_TEXTS[state]) if empty else STATE_TEXTS[state]

    def _state_text(self, job: GradientJob, state: str) -> str:
        if state == "endpoint_blocked":
            folder = self.folder(job)
            if folder is not None and not (folder / ENDPOINT_FILE).exists():
                return self._completion.check(folder_snapshot(folder, endpoint=True), probe=False).reason or STATE_TEXTS[state]
        if state == "endpoint_running":
            phase = endpoint_phase_text(self.folder(job))
            if phase is not None:
                return f"終點計算中（{phase}）"
        text = self._plain_text(job, state)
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
                return f"{text}；{UNCHECKED_TEXT}"
        return text

    def _jobs(self) -> list[GradientJob]:
        found = []
        for path in self.root.iterdir():
            if (JOB_ID.fullmatch(path.name) and (path / "job.json").is_file()
                    and folder_files.read_standing("job", path / "job.json") != "unknown"):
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
        return self._held()

    def _held(self) -> str | None:
        """命令列開的第一、二階段搜尋不是服務，讀鎖清單看網頁的搜尋區有沒有資料夾正被拿著（#700）。"""
        try:
            return held_search(self.data_dir / "searches")
        except ValueError as error:
            raise LaunchFailed(str(error)) from error

    def _running_cards(self) -> Running:
        """還在算的每一件與它用哪張卡（#2080），看的跟 :meth:`active_job` 同三處、同順序。"""
        steps = [(job.job_id, job.steps[-1].unit) for job in self._jobs() if job.steps and self._step_state(job, len(job.steps) - 1)[0] == "running"]
        return running_cards(steps, self.launcher.active_units(), self._held())

    @contextmanager
    def launching(self) -> Iterator[None]:
        """查忙到開好服務整段拿開服務那一層給的鎖（:meth:`Launcher.starting`，整台共用）：同一個資料夾的兩個網頁行程
        （重開交接那一瞬間）、或兩個不同資料夾的網頁，都不會同時查到空閒而各開一跑；鎖放掉時服務已經在服務清單裡了。"""
        with self.launcher.starting(), self.lock:
            yield

    # ---- 動作 ----

    def _launch(self, job: GradientJob, kind: StepKind, arguments: Sequence[str], card: int | None = None) -> GradientJob:
        self._refuse_write(job)  # 准跑記號也是一個檔：放它之前就判
        index = len(job.steps)
        unit = step_unit(job.job_id, index, card)
        argv = (self.python, "-m", "aosr.gui.gradient_exec", str(self._exit_path(job.job_id, index)),
                str(self._log_path(job.job_id, index)), "--permit", str(grant(self, unit)), *then_arguments(self, job.job_id, index), "--", self.python, "-m", "aosr.gradient.cli", *arguments)
        step = JobStep(kind=kind, unit=unit, launched_at=time.time(), argv=argv)
        job = job.model_copy(update={"steps": (*job.steps, step)})
        self._save(job)
        env = child_process_env(threads=1, jax_cache_dir=default_jax_cache_dir())
        try:
            self.launcher.launch(step.unit, argv, env=env, cwd=REPO_ROOT)
        except (LaunchFailed, OSError, subprocess.TimeoutExpired) as error:
            if not turned_out_running(self, job, error):
                raise LaunchFailed("啟動服務逾時，沒有回應" if isinstance(error, subprocess.TimeoutExpired) else str(error)) from error
        return job

    def set_baseline(self, scheme_id: str, original: str) -> dict[str, object]:
        """最佳化材料頁「原本的房間」那一格：只改設計設定的 ``original_scheme_id``，在存檔那一把鎖裡讀、改、寫——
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
        on_file = self.search_settings()
        plan, materials, entries = self.plan(scheme, design, request, read_original=reader, settings=on_file, material_warnings=warnings)
        settings = materials.settings
        path = surrogate_path(self.data_dir, scheme)
        missing = missing_parts(path)
        fixed = plan_fixed(plan, materials, entries)
        rebuild = rebuild_reason(self.data_dir, scheme)
        refused = rebuild if missing or rebuild is not None else (
            _not_trained(path, materials, fixed, plan_reachable(plan, materials.settings),
                         plan.fixed_surfaces, self._saved(scheme), plan, scheme)
            or _unchecked(path, plan, scheme, fixed))
        self.cards.refresh()  # 要問 nvidia-smi 就在鎖外問
        opening = Opening(scheme_id=scheme_id, text=text, scheme=scheme, design=design, plan=plan, entries=entries, surrogate=path,
                          settings=settings, settings_fingerprint=on_file.full_fingerprint)
        with self.lock:
            busy, cards = self.active_job(), self.cards.view()
            auto = auto_view(self, opening, built=not missing and refused is None) if cards else {}  # 兩張卡才有（#2081）
        # 代號 → 材料庫顯示名（內建構造預設、家族、使用者材料），只給預覽表看；計畫本身照舊只存代號（#1119）。
        targets = library_depth_targets(settings, entries, read_original=reader)
        labels = dict(targets.labels)
        # 方案裡有「鋼板直接貼在棉上」的構造才多這一格（#1208 第 3 支；沒命中時回覆逐位不變）。
        reference = reference_only.scheme_stage_three_block(scheme)
        # 有一區寫了自己的可調範圍才多這一格（#1199，給分區頁畫實際用的範圍；沒有時回覆逐位不變）。
        ranges = {"ranges": used_ranges(plan, settings)} if plan.ranges else {}
        return {**({} if reference is None else {"reference_only": reference}), **ranges,
                **({"material_warnings": warnings} if warnings else {}),
                **auto,
                "plan": plan.model_dump(mode="json"), "arguments": start_arguments(plan), "labels": labels,
                # 牆名跟著方案走（#1134）：定得出前牆時叫前後左右。
                "wall_names": face_words(scheme),
                # 每一面的字母、名字與在平面上的那一段（#2110）：小俯視圖與可轉的 3D 用，跟 03 同一份。
                "face_labels": face_labels(scheme.model_dump(mode="json"), scheme.scene.room_m),
                "fixed_depths": fixed_depths(plan, scheme, design, targets),
                # 開跑之前先講結果頁會把哪些區當成沒動（#1128）：要指原方案就在跑幾個小時之前指。
                "baseline_warning": baseline_warning(scheme, design, rigid=request.mount == MOUNT_RIGID,
                                                     library=(*builtin_entries(), *entries), planned=plan.allowed),
                # 原本的房間指了哪一份（最佳化材料頁左欄那一行；沒指是 None）。
                "original_scheme_id": design.original_scheme_id if design is not None else None,
                # 房間圖（跟「03 材料」同一套號碼，取代代號表；老闆 11-29）。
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
                # 預覽的是方案、設計設定與搜尋設定的哪一版：開跑時帶回來核（:meth:`start` 的 ``checked``）。
                "input_version": input_version(text, design, entries, on_file),
                "busy": busy, **cards}

    def start(self, scheme_id: str, request: GradientRequest, checked: str | None = None,
              *, auto: bool = False, repeat: Repeat = "all", seen: Sequence[SeenRun] | None = None, carry_on: bool = False,
              before_launch: Callable[[], None] | None = None,
              after_job_lock: Callable[[], None] | None = None) -> dict[str, object]:
        """``auto``：系統照空著的卡開一份或兩份起點不同的（#2081）；``repeat``：同樣的搜尋已經跑完時怎麼辦（:data:`Repeat`）；
        ``seen``：畫面當時列給人看的那幾份，跟這一刻分到的不一樣就不開、照現在的再問；``carry_on``：做完自動接著做（#2114）。

        搜尋設定檔只在這裡讀一次，之後（排隊、送出之前、引擎讀檔時）跟這一份不同就不跑（#2102）。
        ``checked``：網頁預覽時拿到的輸入版本（``preview`` 的 ``input_version``）。給了而方案或設計設定已經不是那一版
        （別的分頁改存了搜尋區）就不開跑（Astra 補審第十一批 #1108 r1-2：預覽只搜天花，開跑的快照卻是地板）；沒給的照舊。"""
        refuse_old_writer(JOB_VERSION)  # 這一支開的是舊流程：停用了，直解的開跑由整合時換上
        text, scheme, design = self.inputs(scheme_id)
        self.cards.check(request)
        settings = self.search_settings()

        def stale(entries: tuple[LibraryEntry, ...]) -> None:
            refuse_changed_input(checked, input_version(text, design, entries, settings), auto)
        # 先核一次：別的分頁改的東西讓組搜尋參數本身被拒時，也照「改過了」回（網頁才會重新預覽）；組好再用那一份核一次。
        stale(self._library_entries())
        warnings: list[str] = []
        plan, materials, entries = self.plan(scheme, design, request, settings=settings, material_warnings=warnings)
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
        opening = Opening(scheme_id=scheme_id, text=text, scheme=scheme, design=design, plan=plan, entries=entries,
                          surrogate=surrogate, settings=materials.settings, settings_fingerprint=settings.full_fingerprint)
        with self.launcher.starting():
            if before_launch is not None:
                before_launch()
            with self.lock:  # 數卡、查忙、分卡、寫工作、開服務都在這兩把鎖裡（:mod:`aosr.gui.gradient_start`）
                return {**open_searches(self, opening, auto=auto, asked=Asked(repeat, seen), after_job_lock=after_job_lock, carry_on=carry_on),
                        **({"material_warnings": warnings} if warnings else {})}

    def _completion_snapshot(self, job: GradientJob) -> FolderSnapshot:
        try:
            status, record = self._step_state(job, len(job.steps) - 1) if job.steps else ("vanished", None)
        except (LaunchFailed, subprocess.TimeoutExpired):
            if job.plan.request.gpu_index is None:
                raise
            status, record = "running", None  # 查不到在不在：先不核完成沒有（畫面寫 unknown，見 _shown）
        needed = bool(job.steps) and status != "running" and (record is None or record.exit_code != 0)
        return folder_snapshot(self.folder(job) if needed else None,
                               endpoint=bool(job.steps) and job.steps[-1].kind == "endpoint")

    def get(self, job_id: str) -> dict[str, object]:
        with self.lock:
            snapshot = self._completion_snapshot(self._job(job_id))
        self._completion.check(snapshot)
        with self.lock:
            view = self.view(self._job(job_id))
        return {**view, "edited_since": self._edited_since(job_id, str(view["scheme_id"]))}

    def _edited_since(self, job_id: str, scheme_id: str) -> bool | None:
        """開跑之後那一份方案或設計設定改過沒有（#2110）：跟這一次的快照比，只讀；原本那份或快照讀不到就是 None（不知道）。"""
        directory = self._dir(job_id)
        try:
            text, _, design = self.inputs(scheme_id)
            kept = (directory / "design.json").read_bytes() if (directory / "design.json").is_file() else None
            now = None if design is None else design.model_dump_json().encode("utf-8")
            return (directory / "scheme.json").read_bytes() != text.encode("utf-8") or kept != now
        except (OSError, ValueError):
            return None

    def listing(self) -> dict[str, object]:
        """共用頁（沒帶標頭）的清單：格式照舊，只准看的工作不列，免得收尾清單替它畫出按不動的採用鍵。"""
        listed, views = self._listed()
        return {**listed, "jobs": [view for view in views if not view.get("read_only")]}

    def _listed(self) -> tuple[dict[str, object], list[dict[str, object]]]:
        """（除了工作以外的幾格, 每一份工作的檢視）。清單＋整台機器現在忙不忙（同開跑鎖的 :meth:`active_job`）：網頁每次輪詢靠它停用「開始搜尋」（#1119）。
        查不到服務清單時不讓整張清單失敗，``busy_problem`` 照講原因、網頁照樣不准開。
        只讀：一個檔都不寫，殘留的記號留給真的要開跑時清（#2208）。"""
        with self.lock:
            found = self._jobs()
            snapshots = [self._completion_snapshot(job) for job in found]
        for snapshot in snapshots:
            self._completion.check(snapshot)
        self.cards.refresh()  # 要問 nvidia-smi 就在鎖外問
        if any(snapshot.folder is not None for snapshot in snapshots):
            program_now(self.capabilities)  # 程式檔變過要重量身分，也在鎖外（#2132）
        with self.lock:
            found = self._jobs()
            groups = read_groups(self, found)
            jobs = [self.view(job, groups) for job in found if job.job_id not in groups.hidden]
            try:
                busy, problem = self.active_job(), None
            except LaunchFailed as error:
                busy, problem = None, f"查不到整台機器現在忙不忙，先不開新的一跑：{error}"
            if problem is None and any(view["state"] == "unknown" for view in jobs):  # 別份在跑時上面不會問到這一份
                busy, problem = None, "有一份一時查不到有沒有在跑，先不開新的一跑"
            return {"busy": busy, "busy_problem": problem, **({} if problem else self.cards.view())}, jobs

    # ---- 最佳化材料新頁的投影（X-AOSR-View: 1） ----

    def page_listing(self) -> dict[str, object]:
        """新頁的清單：只准看的也列；認不出版本的列成一筆看得到、動不了的。"""
        listed, views = self._listed()
        receipts = folder_files.read_receipts(self.recompute_store)
        jobs = [self._page_item(view, receipts) for view in views]
        jobs += [self._unknown_item(path.name) for path in sorted(self.root.iterdir()) if JOB_ID.fullmatch(path.name)
                 and folder_files.read_standing("job", path / "job.json") == "unknown"]
        return {"version": 1, "jobs": jobs, "busy": listed["busy"] is not None, "busy_problem": listed["busy_problem"]}

    def page_item(self, job_id: str) -> dict[str, object]:
        """新頁的單筆。"""
        if folder_files.read_standing("job", self._dir(job_id) / "job.json") == "unknown":
            return {"version": 1, **self._unknown_item(job_id)}
        return {"version": 1, **self._page_item(self.get(job_id), folder_files.read_receipts(self.recompute_store))}

    @property
    def recompute_store(self) -> Path:
        """舊工作另算 04 的新位置，跟工作總夾並排，不在任何一份工作裡面。"""
        return self.data_dir / folder_files.RECOMPUTE_DIR

    def _unknown_item(self, job_id: str) -> dict[str, object]:
        return {"scheme_id": None, "job_id": job_id, "state": "unknown", "state_text": folder_files.UNKNOWN_TEXT, "read_only": True,
                "progress": None, "scores": None, "actions": dict.fromkeys(_ACTION_LABELS, False), "action_labels": {}, "error": None,
                "result_url": None}

    def _page_item(self, view: Mapping[str, object], receipts: Mapping[str, folder_files.RecomputeReceipt]) -> dict[str, object]:
        """從同一份工作檢視轉出新頁要的那幾格：不送資料夾、內部路徑、命令列與裝置。不知道的寫 None，不用 0 頂替。"""
        job_id, state = str(view["job_id"]), str(view["state"])
        directory, read_only = self._dir(job_id), bool(view.get("read_only"))
        given, progress, folder = view["actions"], view["progress"], view["folder"]
        actions = {**(given if isinstance(given, dict) else {}), "recompute": read_only and state not in _RUNNING_STATES
                   and folder_files.job_standing(directory) == "legacy" and not folder_files.missing_parts(directory)}
        value = None if folder is None else final_score(Path(str(folder)))[1]
        receipt = receipts.get(job_id)
        run_id = self._adopted_run(directory) if receipt is None else receipt.run_id
        done = progress.get("evaluations") if isinstance(progress, dict) else None
        return {"scheme_id": view["scheme_id"], "job_id": job_id, "state": state, "state_text": view["state_text"], "read_only": read_only,
                "progress": None if done is None else {"done": done, "total": None},
                "scores": None if value is None else {"search": value, "stage_four": None, "original": None},
                "actions": actions, "action_labels": {name: _ACTION_LABELS[name] for name, given in actions.items() if given},
                "error": {"code": state, "message": view["state_text"]} if state in _BROKEN_STATES else None,
                "result_url": None if run_id is None else f"/results/{run_id}"}

    @staticmethod
    def _adopted_run(directory: Path) -> str | None:
        try:
            found = json.loads((directory / ADOPTED_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        run_id = found.get("run_id") if isinstance(found, dict) else None
        return run_id if isinstance(run_id, str) and JOB_ID.fullmatch(run_id) else None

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

    def stop(self, job_id: str, *, confirmed: str | None = None) -> dict[str, object]:
        """記號停得到（:meth:`_marker_holds`）就放停止記號（下一次求值之前停、回「已停止」）；其餘（開跑前核對、
        接續剛開、終點）停服務：最外層轉一次 SIGTERM，命令列轉成中斷、收好工作行程，一樣回「已停止」。
        自動接著做的（#2114）拿開跑鎖，跟接下一步的那一支排隊；剛好在兩步之間就只在正要接的那一份記下要停，下一步不會開。
        會丟掉算到一半的那一段時先問；``confirmed`` 是問的時候給的那一格，跟現在算到的對得上才停（#2137）。"""
        self._refuse_fixed(job_id)
        with self.launching() if read_carry(self._dir(job_id)) is not None else self.lock:
            self._refuse_fixed(job_id)
            job = self._job(job_id)
            going = bool(job.steps) and self._step_state(job, len(job.steps) - 1)[0] == "running"
            groups = read_groups(self, self._jobs())
            target = job if going else stop_target(self, job, groups)
            if target is None:
                raise ActionRefused("這一跑沒有在算，不用停")
            job = target
            self._refuse_fixed(job.job_id)
            step, folder = job.steps[-1], self.folder(job)
            ask_before_stop(step if going else None, folder, self._progress(folder)[0], confirmed)
            if not going:
                pass
            elif folder is not None and self._marker_holds(step, folder):
                (folder / STOP_FILE).touch()
            else:
                self.launcher.stop(step.unit)
            hold_waiting(self, self._ask_stop(job.job_id, step.unit), groups)
            return self.view(self._job(job_id))

    def _follow_up(self, job_id: str, action: Literal["resume", "endpoint"]) -> dict[str, object]:
        self._refuse_fixed(job_id)  # 鎖前、鎖後各判一次：段落檔、准跑記號與新的一步都在這之後
        self.get(job_id)  # 完成核對在開服務與工作鎖之外；鎖內只採用仍符合內容鍵的快取。
        with self.launching():
            self._refuse_fixed(job_id)
            job = self._job(job_id)
            if between_steps(self, job):
                raise ActionRefused(GOING_TEXT)
            folder = self.folder(job)
            state = self._state(job, folder, probe=False)
            if action == "resume" and (dead := dead_end(job, state, folder, self._completion)) is not None:
                raise CannotResume(dead)
            if not self._actions(job, state, folder)[action] or folder is None:
                word = "接續" if action == "resume" else "跑終點"
                raise ActionRefused(f"現在是「{self._plain_text(job, state)}」，不能{word}")
            card = job.plan.request.gpu_index if action == "resume" else None  # 接續沿用開跑那張卡；終點照舊整台一次一件
            if action == "resume":
                self.cards.check(job.plan.request)  # 那張卡現在不在就不接續：不記新的一步、不開服務（#2080）
            refuse_unsettled(self, card)
            refuse_busy(self, card)
            if action == "resume":
                job = self._launch(job, "resume", ["resume", str(folder), "--compute-check", *gpu_arguments(card)], card=card)
                new_round(self, job, read_groups(self, self._jobs()))
                return self.view(job)
            # 上一跑留下的段落檔先清：新行程走到它自己清檔之前，網頁不准讀到舊段落（#1384 審查中 2）。
            (folder / ENDPOINT_PHASE_FILE).unlink(missing_ok=True)
            return self.view(self._launch(job, "endpoint", endpoint_arguments(folder, job.plan.request.device)))

    def resume(self, job_id: str) -> dict[str, object]:
        return self._follow_up(job_id, "resume")

    def endpoint(self, job_id: str) -> dict[str, object]:
        return self._follow_up(job_id, "endpoint")


# ---- 網址 ----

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
    except (JobBusy, RepeatFound, StopAsks) as error:
        return _error(str(error), 409, **error.extra())
    except CannotResume as error:
        return _error(str(error), 409, **error.dead.fields())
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

    async def _read(self, call: Callable[[], dict[str, object]]) -> Response:
        """會變的狀態：不准存、而且兩種格式分開（同一個網址看標頭回兩種）。"""
        answer = await self._respond(call)
        answer.headers["Vary"], answer.headers["Cache-Control"] = VIEW_HEADER, "no-store"
        return answer

    async def listing(self, request: Request) -> Response:
        return await self._read(self.jobs.page_listing if request.headers.get(VIEW_HEADER) == "1" else self.jobs.listing)

    async def item(self, request: Request) -> Response:
        job_id = request.path_params["job_id"]
        page = request.headers.get(VIEW_HEADER) == "1"
        return await self._read(lambda: self.jobs.page_item(job_id) if page else self.jobs.get(job_id))

    async def action(self, request: Request) -> Response:
        job_id, action, confirmed = request.path_params["job_id"], request.path_params["action"], request.query_params.get("confirmed")
        calls = {"stop": lambda which: self.jobs.stop(which, confirmed=confirmed), "resume": self.jobs.resume, "endpoint": self.jobs.endpoint}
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
