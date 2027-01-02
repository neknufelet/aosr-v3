"""本機單人網頁：輸入、驗證、存檔、2D 圖與獨立計算。"""
from __future__ import annotations

import contextlib
import ipaddress
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import cast

from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from aosr.geometry.report_whole_walls import whole_wall_entries
from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.gui.listen import (
    HOST_NAME as HOST_NAME, LOCAL_HOSTS as LOCAL_HOSTS, LOOPBACK as LOOPBACK, TAILNET_CLIENTS as TAILNET_CLIENTS,
    TAILSCALE_NET as TAILSCALE_NET, allowed_hosts, client_allowed as client_allowed, listen_address as listen_address,
)
from aosr.gui.archive_delete import ArchiveDelete, delete_response
from aosr.gui.cache_policy import FileDelivery, ask_every_time
from aosr.gui.gpu_status import GpuCheck, GpuWatch
from aosr.gui.gradient_jobs import GpuCards, GradientJobs, Launcher, SystemdLauncher, gradient_routes
from aosr.gui.gradient_resumable import _WEIGHING
from aosr.gui.search_job_routes import SEARCH_MEMORY_MAX, SearchJobs, search_job_routes
from aosr.gui.gradient_follow import GradientFollow, gradient_follow_routes
from aosr.gui.jobs import JobManager, ResultMoveConflict, ResultStatus
from aosr.gui.modal_jobs import ModalJobs, scheme_snapshot, stop_request_page
from aosr.gui.compare_view import CompareView, build_compare_view, compare_run_notices, curves_csv, summary_csv
from aosr.gui.capability_view import capability_lists
from aosr.gui.search_view import build_search_view, list_searches, search_path
from aosr.gui.search_best import BestCache, build_best_view
from aosr.gui.home_view import home_routes
from aosr.gui.room_model import RoomModels, room_model_routes
from aosr.gui.room_model_high import RoomModelHigh, room_model_high_routes
from aosr.gui.labels import RESULT_SCHEME_CHANGED_TEXT, label_tables
from aosr.gui.material_curves import material_curve_routes, range_check
from aosr.gui.material_preferences import material_preference_routes
from aosr.gui.material_editor import material_routes, user_library_path
from aosr.gui.fem_device import FemDeviceSetting, fem_device_routes
from aosr.gui.params_view import params_routes
from aosr.gui.input_setup import (
    INPUT_SHAPE_ERROR, CloudLayouts, InputEdit, InputShapeError, cloud_layout_centers, edit_input,
    input_defaults, input_preview, new_room,
)
from aosr.gui.construction_input import web_scheme_problems
from aosr.gui.result_cache import OpenedResult, ResultCache, calculation_fingerprint
from aosr.gui.result_list import ResultList, ResultSummary
from aosr.gui.result_missing import _older_result_format, _rejection_reason as _rejection_reason, _rejected_response, missing_result_response
from aosr.gui.zone_design import DesignSettings, design_routes, unfinished_refusal
from aosr.gui.scheme_store import read_scheme_and_version, read_stored_design, run_scheme_if_current, store_scheme, take_design
from aosr.gui.scheme_view import view_routes
from aosr.gui.zone_edit import zone_edit_routes
from aosr.gui.zone_limits import zone_limit_routes
from aosr.gui.zone_opening_treat import zone_change_routes
from aosr.gui.result_views import result_views_routes
from aosr.gui.result_reading import reading_routes
from aosr.gui.zone_result_routes import BaselineDeps, ZoneResultDeps, start_baseline_alongside, with_baseline, zone_result_routes
from aosr.gui.scheme_archive import SchemeArchive
from aosr.gui.plan_view import out_of_room_scheme, plan_for
from aosr.gui.plan_corners import fill_corners_with_auto
from aosr.geometry.report_plan import CornerName
from aosr.gui.problem_text import SchemeProblemsError, checked_scheme, plain_problems, plan_problems
from aosr.reporting.display import impedance_multiple
from aosr.reporting.compare import comparison_problems
from aosr.reporting.calculation_fingerprint import short_fingerprint
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.library import LibraryEntry, full_library
from aosr.scoring.scheme import Scheme
from aosr.reporting.evaluation import LoadedResult, ResultStanding, load_result
from aosr.reporting.physics_identity import physics_identity
from aosr.reporting.result import SchemeResult
from aosr.gui.result_view import ResultView, build_result_view
from aosr.gui.result_choices import result_summary_fields
from aosr.config.quality_targets import load_quality_targets
from aosr.reporting.validation import SchemeProblem, SchemeValidationError, validate_scheme


STATIC = Path(__file__).parent / "static"
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
RUN_ID = re.compile(r"[0-9a-f]{32}\Z")
SERVER_UPDATED = "程式已更新，網頁伺服器要重開才看得了結果（請助理重開）"
STANDING_TEXT = {
    ResultStanding.CURRENT: "物理與評分設定都跟現在相同",
    ResultStanding.RERANKED: "評分的權重或設定改過：已用存下的指標重新排名，數字跟存檔時相同，不用再計算完整數據",
    ResultStanding.REMEASURED: "評分的量法或設定改過：已用存下的物理結果重新量過再排名，不用再計算完整數據",
    ResultStanding.NEEDS_PHYSICS: "物理計算的程式或設定改過：畫面上是舊的物理結果配現在的評分，要再計算完整數據（約 6 分鐘）才能跟現在算的結果比較",
}
STATIC_NAMES = {"material-tuning.js", "app.js", "home.js", "room_facts.js", "room3d.js", "room_range.js", "room_search.js", "initial_materials.js", "setup_tabs.js", "custom_mode.js", "seat_rear.js", "speaker_sketch.js", "furniture_edit.js", "opening_elevation.js", "room_shape.js", "plan_shape.js", "input_steps.js", "wall_section.js", "walls.js", "elevation.js", "zone_names.js", "zone_block_names.js", "zone_corners.js", "zone_map_view.js", "zone_modes.js", "zone_limits.js", "check_state.js", "zone_rules.js", "zone_overview.js", "zone_3d.js", "zone_depth_ruler.js", "zone_frame.js", "zone_cut_flow.js", "zone_mini_plan.js", "zone_openings.js", "zone_opening_panel.js", "finish_steps.js", "zone_overview.css", "zone-material-picker.js", "zone-material-picker.css", "material-preferences.js", "measured.js", "results.js", "compare.js", "plan.js",
                "style.css", "home.css", "result.css", "compare.css",
                "searches.html", "searches.js", "searches.css", "search_best.js", "capabilities.js", "modal.js",
                "material-ui.js", "material-designer.js", "material-designer.css", "material-cutaway.js", "material-kind.js", "material-list.js", "material-elements.js", "materials.js", "materials.css", "zone_result.js", "gradient.js", "gradient_pair.js", "gradient.css", "search_start.js", "search_plan.js", "search_source.js", "search_cloud.js", "search_results.js", "placement_view.js", "search_openings.js", "search_tabs.js", "search_start.css", "placement_progress.js", "placement_history.js",
                "room_model.js", "room_model.css", "room_model_high.js", "room_model_high.css", "app.css", "app_shell.js",
                "report_frame.css", "params.js", "params.css", "result_summary.js", "frequency_chart.js"}


def repo_root() -> Path:
    """從本套件往上找到本專案 pyproject.toml。"""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("找不到 repo 根目錄")


@dataclass(frozen=True)
class GuiSettings:
    engine_commit: str
    data_dir: Path = Path.home() / "room-acoustic-data"
    runner: tuple[str, ...] | None = None
    modal_runner: tuple[str, ...] | None = None
    room_model_runner: tuple[str, ...] | None = None
    room_model_high_runner: tuple[str, ...] | None = None
    # 另外准許的網址主機名：從自己其他 Tailscale 裝置直接連進來時，瀏覽器帶的是這台的 Tailscale 名字；預設空的＝只認本機。
    extra_hosts: tuple[str, ...] = ()
    # 連線來源只准這幾個網段；空的＝不看來源（只聽 127.0.0.1 時外面本來就連不進來）。
    client_networks: tuple[ipaddress.IPv4Network, ...] = ()
    startup_fingerprint: str | None = None
    startup_physics_identity: str | None = None
    # 第三階段搜尋開服務的那一層（#1093）；不給就是 systemd 使用者層服務。考卷換成本機行程或假的。
    gradient_launcher: Launcher | None = None
    gradient_settings: Path | None = None
    search_launcher: Launcher | None = None  # 第一、二階段搜尋（#700）；不給就跟第三階段共用，整台一次一件才看得到彼此
    # 開機查顯卡（#1591）：正式入口交 gpu_status.probe_gpu；不給就不查、頂列不提醒（考卷交假的查法）。
    gpu_check: GpuCheck | None = None
    gpu_cards: GpuCards | None = None  # 數幾張顯卡（#2080）：正式入口交 gpu_cards.card_numbers；不給就不能指定卡、畫面沒有選卡那一格


def _scheme_path(data_dir: Path, name: str) -> Path:
    if not SAFE_ID.fullmatch(name) or len(name) > 200:
        raise ValueError("方案代號只收英數字、底線與連字號")
    return data_dir / "schemes" / f"{name}.json"


def _read_scheme(path: Path) -> Scheme:
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    return checked_scheme(loaded)


def _require_scheme_id(path: Path, document: object) -> None:
    if isinstance(document, dict) and document.get("scheme_id") != path.stem:
        raise ValueError("內文 scheme_id 必須等於路徑方案代號")


def _is_json_media_type(value: str) -> bool:
    return value.split(";", 1)[0].strip().lower() == "application/json"


def _problems_response(problems: tuple[SchemeProblem, ...], document: object) -> JSONResponse:
    """方案檢查不過：每條問題寫表單上的中文欄名與白話，同一句只一條（原路徑另外留著）。"""
    return JSONResponse({"problems": plain_problems(problems, document)}, status_code=422)


# 輸入頁「範本」選單的兩份：第二階段的參考房（網頁用置中那份，#1276；考卷與計算身分用的原檔不動）、第一階段的六面 30ρc 範本（#558）。
TEMPLATES = {"reference": "scheme_reference_room_centred.json", "stage_one": "scheme_stage_one_template.json"}


def _bad(exc: Exception, code: int = 400) -> JSONResponse:
    if isinstance(exc, SchemeValidationError):
        document = exc.document if isinstance(exc, SchemeProblemsError) else None
        return _problems_response(exc.problems, document)
    message = f"{type(exc).__name__}: {exc}" if code == 500 else str(exc)
    return JSONResponse({"error": message}, status_code=code)


def _compare_export_response(view: CompareView, a_id: str, b_id: str, kind: str) -> Response:
    content = curves_csv(view) if kind == "curves" else summary_csv(view)
    return Response(content, media_type="text/csv; charset=utf-8", headers={
        "Content-Disposition":
            f'attachment; filename="compare-{a_id[:8]}-{b_id[:8]}-{kind}.csv"'})


def _compare_json_response(compare: CompareView, plans: object, scale_room: dict[str, float],
                           results: dict[str, SchemeResult], current: str) -> JSONResponse:
    return JSONResponse({**compare.model_dump(mode="json", exclude_none=True),
                         "plans": plans, "plan_scale_room": scale_room,
                         "outdated_schemes": _outdated_schemes(results, current)})


def _problem_response(problems: tuple[str, ...], results: dict[str, SchemeResult],
                      current: str, rerun_urls: dict[str, str],
                      run_notices: tuple[str, ...] = ()) -> JSONResponse:
    outdated = [side for side, result in results.items()
                if result.physics_identity != current]
    updated = tuple(result.model_copy(update={"physics_identity": current})
                    if side in outdated else result for side, result in results.items())
    useful_urls = ({side: rerun_urls[side] for side in outdated}
                   if not comparison_problems(updated) else {})
    return JSONResponse({"problems": problems, "rerun_urls": useful_urls,
                         "outdated_sides": outdated,
                         **({"run_notices": run_notices} if run_notices else {}),
                         "outdated_schemes": _outdated_schemes(results, current)}, status_code=409)


def _outdated_schemes(results: dict[str, SchemeResult], current: str) -> dict[str, str]:
    return {side: result.scheme.scheme_id for side, result in results.items()
            if result.physics_identity != current}


def _plan_scale_room(results: dict[str, SchemeResult]) -> dict[str, float]:
    return {axis: max(getattr(result.scheme.scene.room_m, axis) for result in results.values())
            for axis in ("Lx", "Ly", "Lz")}


def _result_paths(data_dir: Path) -> list[Path]:
    return sorted((path for path in (data_dir / "results").glob("*.json")
                   if RUN_ID.fullmatch(path.stem)),
                  key=lambda item: item.stat().st_mtime_ns, reverse=True)


def _load_jax_whole() -> str:
    """第一次讀回結果會載入 JAX（要一兩秒）。拿著量程式身分的那把鎖先載完：別的請求那時去量，會看到載到一半的 JAX、
    當成量不出來，最佳化材料那一頁就停在「程式正在更新」（#2261 把讀回提早到一開頁，正好撞上）。回載到的版本。"""
    with _WEIGHING:
        import jax

        return jax.__version__


class GuiHandlers:
    """路由共用已載設定和資料目錄；單人本機使用。"""

    def __init__(self, settings: GuiSettings) -> None:
        if not COMMIT.fullmatch(settings.engine_commit):
            raise ValueError("engine_commit 必須是 40 位十六進位提交 id")
        self.data_dir = settings.data_dir.expanduser().resolve()
        if self.data_dir.is_relative_to(repo_root()):
            raise ValueError("data_dir 不准在 repo 內")
        for name in ("schemes", "designs", "runs", "results", "searches", "modal-cache", "modal-jobs"):
            child = self.data_dir / name
            child.mkdir(parents=True, exist_ok=True)
            if child.resolve().is_relative_to(repo_root()):
                raise ValueError(f"{name} 不准在 repo 內")
        capabilities_path = config_path("capabilities.toml")
        self.capabilities: CapabilityTable = load_capabilities(capabilities_path)
        self.gpu = GpuWatch(settings.gpu_check)
        self.directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
        self.best_cache = BestCache()
        self.result_cache = ResultCache()  # 結果頁、逐區結果與比較頁共用（#2261）
        runner = settings.runner or (sys.executable, "-m", "aosr.reporting.scheme_cli", "run")
        # 低頻有限元素用哪個裝置（#1639）：整個網頁一個設定，每次開計算現讀、交給子行程。
        self.fem_device = FemDeviceSetting(self.data_dir)
        self.jobs = JobManager(self.data_dir, runner, settings.engine_commit, capabilities_path, save_views=True,
                               fem=lambda: self.fem_device.compute("room_run_fem"))
        self.archive_jobs = JobManager(self.data_dir / "archive", runner,
                                       settings.engine_commit, capabilities_path, save_views=True,
                                       fem=lambda: self.fem_device.compute("room_run_fem"))
        # 兩區共用同一把鎖：讀清單、查狀態與搬動互斥，封存區只讀自己的計算紀錄。
        self.archive_jobs._lock = self.jobs._lock
        self.scheme_archive = SchemeArchive(self.jobs, searching=lambda name: self.search_jobs.live(name))
        self.archive_delete = ArchiveDelete(self.scheme_archive)
        modal_runner = settings.modal_runner or (sys.executable, "-m", "aosr.reporting.scheme_cli", "modal")
        self.modal_jobs = ModalJobs(self.data_dir, modal_runner, settings.engine_commit, capabilities_path,
                                    fem=FemDeviceSetting.modal)
        room_model_runner = settings.room_model_runner or (sys.executable, "-m", "aosr.reporting.room_shell_run")
        self.room_models = RoomModels(self.data_dir, room_model_runner, settings.engine_commit, capabilities_path,
                                      fem=lambda: self.fem_device.compute("room_model_fem"))
        high_runner = settings.room_model_high_runner or (sys.executable, "-m", "aosr.reporting.room_shell_high_run")
        self.room_model_high = RoomModelHigh(self.room_models, self.data_dir, high_runner, settings.engine_commit,
                                             capabilities_path)
        self.gradient = GradientJobs(self.data_dir, launcher=settings.gradient_launcher or SystemdLauncher(),
                                     engine_commit=settings.engine_commit, capabilities=capabilities_path, gpu_cards=settings.gpu_cards,
                                     scheme_lock=self.jobs._lock, settings_path=settings.gradient_settings)
        self.startup_fingerprint = settings.startup_fingerprint or calculation_fingerprint(capabilities_path=capabilities_path)
        search_launcher = settings.search_launcher or settings.gradient_launcher or SystemdLauncher(memory_max=SEARCH_MEMORY_MAX)
        self.search_jobs = SearchJobs(self.data_dir, launcher=search_launcher, engine_commit=settings.engine_commit,
                                      capabilities=capabilities_path, scheme_lock=self.jobs._lock, others=lambda: self.gradient.active_job(),
                                      fem=lambda: self.fem_device.compute("placement_search_fem"),
                                      program_fingerprint=self.startup_fingerprint)
        self.startup_physics_identity = (settings.startup_physics_identity or
                                         physics_identity(capabilities=self.capabilities,
                                                          directivity=self.directivity))
        self.baseline_deps = BaselineDeps(self.data_dir, self.jobs, self.capabilities, self.directivity,
                                          self.startup_physics_identity)
        self.gradient_follow = GradientFollow(self.gradient, self.jobs, self._web_problem_texts,
                                              lambda scheme, run_id: start_baseline_alongside(self.baseline_deps, scheme, run_id))
        self.result_list = ResultList(self.startup_physics_identity,
                                      config_path("quality_targets.toml"))
        self.capabilities_path = capabilities_path

    def _web_problem_texts(self, document: object) -> list[str]:
        """網頁存方案那一套檢查的白話（第三階段終點方案存成新方案時用）；過了回空的。"""
        problems = web_scheme_problems(document, capabilities=self.capabilities, directivity=self.directivity)
        return [str(item["text"]) for item in plain_problems(problems, document)] if problems else []

    def _server_stale(self) -> bool:
        return calculation_fingerprint(capabilities_path=self.capabilities_path) != self.startup_fingerprint

    def _updated_response(self) -> JSONResponse:
        return JSONResponse({"server_notice": SERVER_UPDATED, "error": SERVER_UPDATED}, status_code=409)

    async def index(self, request: Request) -> Response:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    async def asset(self, request: Request) -> Response:
        name = request.path_params["name"]
        if name not in STATIC_NAMES:
            return _bad(ValueError("沒有這個靜態檔"), 404)
        return FileResponse(STATIC / name)

    async def vendor(self, request: Request) -> Response:
        name = request.path_params["name"]
        if name not in {"uPlot.iife.min.js", "uPlot.min.css"}:
            return _bad(ValueError("沒有這個靜態檔"), 404)
        return FileResponse(STATIC / "vendor" / "uplot" / name)


    async def searches_page(self, request: Request) -> Response:
        if "search_id" in request.path_params:
            try:
                search_path(self.data_dir / "searches", request.path_params["search_id"])
            except (ValueError, OSError) as exc:
                return _bad(exc, 404)
        return FileResponse(STATIC / "searches.html", media_type="text/html")

    async def searches(self, request: Request) -> Response:
        data = await run_in_threadpool(list_searches, self.data_dir / "searches")
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    async def search_item(self, request: Request) -> Response:
        try:
            path = search_path(self.data_dir / "searches", request.path_params["search_id"])
        except (ValueError, OSError) as exc:
            return _bad(exc, 404)
        view = await run_in_threadpool(build_search_view, path,
                                      server_physics=self.startup_physics_identity,
                                      server_program=self.startup_fingerprint)
        return JSONResponse(view.model_dump(mode="json"), headers={"Cache-Control": "no-store"})

    async def search_best(self, request: Request) -> Response:
        try:
            path = search_path(self.data_dir / "searches", request.path_params["search_id"])
        except (ValueError, OSError) as exc:
            return _bad(exc, 404)
        try:
            data = await run_in_threadpool(build_best_view, path, which=request.query_params.get("which"),
                                           cache=self.best_cache, directivity=self.directivity)
        except ValueError as exc:
            return _bad(exc)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    async def result_page(self, request: Request) -> Response:
        if not RUN_ID.fullmatch(request.path_params["run_id"]):
            return _bad(ValueError("計算代號無效"))
        return FileResponse(STATIC / "results.html", media_type="text/html")

    async def compare_page(self, request: Request) -> Response:
        return FileResponse(STATIC / "compare.html", media_type="text/html")

    async def labels(self, request: Request) -> Response:
        return JSONResponse(label_tables())

    async def gpu_status(self, request: Request) -> Response:
        return JSONResponse(self.gpu.view())

    async def input_defaults(self, request: Request) -> Response:
        return JSONResponse(input_defaults(self.data_dir))

    # 下面幾支檢查與預覽要算一陣子：收完內文就放到執行緒算，主迴圈照樣回別的請求（#2261）。
    async def input_edit(self, request: Request) -> Response:
        return await run_in_threadpool(self._input_edit, await request.json())

    def _input_edit(self, document: object) -> Response:
        try:
            data = InputEdit.model_validate(document)
            return JSONResponse({"scheme": edit_input(data, self.capabilities, self.directivity)})
        except ValidationError:
            return _bad(ValueError("填值請求格式不完整，請先填好房間、喇叭與座位"))
        except InputShapeError as exc:
            return _bad(exc)

    async def input_preview(self, request: Request) -> Response:
        return await run_in_threadpool(self._input_preview, await request.json())

    def _input_preview(self, document: object) -> Response:
        if not isinstance(document, dict):
            return _bad(ValueError("需要一份方案"))
        try:
            return JSONResponse(input_preview(document, self.capabilities, self.directivity))
        except InputShapeError as exc:
            return _bad(exc)
        except ValidationError:
            return _bad(ValueError(INPUT_SHAPE_ERROR))

    async def cloud_centers(self, request: Request) -> Response:
        try:
            layouts = CloudLayouts.model_validate(await request.json())
            return JSONResponse(await run_in_threadpool(cloud_layout_centers, layouts))
        except (ValidationError, json.JSONDecodeError):
            return _bad(ValueError(INPUT_SHAPE_ERROR))
        except (SchemeValidationError, ValueError) as exc:
            return _bad(exc)

    async def example(self, request: Request) -> Response:
        # 範本只認登記的名字，不收路徑；沒給就是參考房（開頁預設）。
        name = request.query_params.get("template", "reference")
        if name not in TEMPLATES:
            return _bad(ValueError(f"不認得的範本：{name}"))
        return await run_in_threadpool(self._example, name, new=request.query_params.get("new") == "1")

    def _example(self, name: str, *, new: bool) -> Response:
        loaded: object = json.loads((repo_root() / "blueprint" / TEMPLATES[name]).read_text(encoding="utf-8"))
        scheme = Scheme.model_validate(loaded)
        scheme = new_room(scheme) if name == "reference" and new else scheme  # 開新房間
        # 峰谷配對容差：同種的兩個峰（或兩個谷）中心頻率相差不超過它就算同一個，
        # 左右聲道之間（src/aosr/scoring/channel_matching.py::_matched_features）與
        # 座位之間（src/aosr/scoring/listening_area.py::_matched_pairs）都用它；
        # 值照範例方案填、未查證為產品預設（docs/decisions/gui-first-local-2d.md 表單那一段）。
        tolerance = scheme.channel_group.feature_match_tolerance_hz
        return JSONResponse({"scheme": scheme.model_dump(mode="json"),
                             "rho_c": scheme.scene.density_kg_m3 * scheme.scene.sound_speed_m_s,
                             "rho_c_label": f"ρc：{scheme.scene.density_kg_m3 * scheme.scene.sound_speed_m_s:.1f} 帕·秒／公尺",
                             "feature_match_note": (
                                 f"峰谷配對容差 {tolerance:g} Hz：比較左右聲道、比較主位與周圍點時，"
                                 f"兩個峰（或兩個谷）中心頻率相差 {tolerance:g} Hz 以內就算同一個；"
                                 "這個值是照範例方案填的，還沒查證適不適合當產品預設")})

    async def validate(self, request: Request) -> Response:
        return await run_in_threadpool(self._validate, await request.json())

    def _validate(self, document: object) -> Response:
        problems = web_scheme_problems(document, capabilities=self.capabilities,
                                   directivity=self.directivity)
        multiples: dict[str, float | None] = {}
        try:
            scene = Scheme.model_validate(document).scene
            multiples = {wall: impedance_multiple(value, scene.density_kg_m3,
                                                    scene.sound_speed_m_s)
                         for wall, value in (scene.impedance_pa_s_per_m_by_wall or {}).items()}
            if scene.surface_zones_by_wall is not None:
                # 分區的牆不在表單的「約 ρc 幾倍」那一格（那面在立面圖上看），只算整面一區的牆。
                for wall, material in whole_wall_entries(scene.surface_zones_by_wall).items():
                    if isinstance(material, ConstantImpedance):
                        multiples[wall] = impedance_multiple(material.impedance_pa_s_m,
                            scene.density_kg_m3, scene.sound_speed_m_s)
        except ValidationError:
            pass
        labels = {wall: f"約 ρc 的 {multiple:.2f} 倍" if multiple is not None else ""
                  for wall, multiple in multiples.items()}
        return JSONResponse({"problems": plain_problems(problems, document),
                             "impedance_multiples": multiples,
                             "impedance_labels": labels})

    async def schemes(self, request: Request) -> Response:
        # 要拿工作鎖的路由放到執行緒等鎖：結果清單在執行緒裡持鎖慢讀時，主迴圈不能卡在這裡（#796）。
        saved_at = await run_in_threadpool(self._scheme_times)
        return JSONResponse({"schemes": sorted(saved_at), "saved_at": saved_at})

    def _scheme_times(self) -> dict[str, float]:
        with self.jobs._lock:
            return {path.stem: path.stat().st_mtime for path in (self.data_dir / "schemes").glob("*.json")
                    if SAFE_ID.fullmatch(path.stem)}

    def _scheme_names(self) -> list[str]:
        with self.jobs._lock:
            return sorted(path.stem for path in (self.data_dir / "schemes").glob("*.json")
                          if SAFE_ID.fullmatch(path.stem))

    async def scheme_item(self, request: Request) -> Response:
        try:
            path = _scheme_path(self.data_dir, request.path_params["name"])
            refused = await run_in_threadpool(unfinished_refusal, self.data_dir, path.stem)
            if refused is not None:  # 還留著「換到一半」紀錄（或讀不懂）就回 409 白話一句
                return refused
            if request.method == "GET":
                opened, version = await run_in_threadpool(read_scheme_and_version, path)
                return JSONResponse({"scheme": opened.model_dump(mode="json"), "version": version})
            document = cast(object, await request.json())
            return await run_in_threadpool(self._save_scheme, path, document, save_as=request.headers.get("if-none-match") == "*",
                                           wanted=request.headers.get("if-match"))
        except (ValueError, FileNotFoundError, OSError) as exc:
            return _bad(exc, 404 if isinstance(exc, FileNotFoundError) else 400)

    def _save_scheme(self, path: Path, document: object, *, save_as: bool, wanted: str | None) -> Response:
        design = take_design(document)  # 跟著一起存的每一區做法（scheme_store 檔頭）；方案照原本的驗
        active = design.settings if design is not None else read_stored_design(self.data_dir, self.jobs._lock, path.stem, save_as=save_as)
        document, auto_picked = self._fill_corners(document, active)
        _require_scheme_id(path, document)
        problems = web_scheme_problems(document, capabilities=self.capabilities, directivity=self.directivity)
        # 流阻超出登記範圍跟其他驗證問題同一種回應（422 問題清單），跟底版存檔壞文件一樣。
        if problems:
            return _problems_response(problems, document)
        scheme = Scheme.model_validate(document)
        return store_scheme(self.jobs._lock, self._scheme_in_use, path, scheme, save_as, wanted, design, auto_picked_corners=auto_picked)

    def _fill_corners(self, document: object, settings: DesignSettings | None) -> tuple[object, tuple[CornerName, ...] | None]:
        """補斜牆材質前認門窗要跟搜房型同一套：使用者材料庫（含自製門窗）＋傳入的設計設定；材料庫讀不到只用內建。"""
        try:
            library: tuple[LibraryEntry, ...] | None = tuple(full_library(user_library_path(self.data_dir)))
        except (OSError, ValueError):
            library = None
        return fill_corners_with_auto(document, library=library, settings=settings)

    def _scheme_in_use(self, name: str) -> str | None:
        """這個代號正在算或已有正常完成的結果就凍結；失敗與停止產物留作診斷。"""
        running = self.jobs.list_recent()["running"]
        if isinstance(running, list) and any(
                isinstance(item, dict) and item.get("scheme_id") == name for item in running):
            return "正在計算"
        # #755（老闆選 A）：封存後放開名字，只看清單上（沒封存）正常完成的結果。
        if any(item.scheme_id == name and item.run_status in {"done", "none"}
               for item in self._result_summaries(False)):
            return "已經有算好的結果"
        return None

    async def plan(self, request: Request) -> Response:
        try:
            if request.method == "POST":
                return await run_in_threadpool(self._plan_document, cast(object, await request.json()))
            return await run_in_threadpool(self._plan_saved, _scheme_path(self.data_dir, request.path_params["name"]))
        except (ValueError, FileNotFoundError, OSError) as exc:
            return _bad(exc, 404 if isinstance(exc, FileNotFoundError) else 400)

    def _plan_saved(self, path: Path) -> Response:
        return JSONResponse(plan_for(_read_scheme(path), self.directivity, mark_blockers=True))

    def _plan_document(self, document: object) -> Response:
        design = take_design(document)
        document, _ = self._fill_corners(document, design.settings if design is not None else None)
        problems = web_scheme_problems(document, capabilities=self.capabilities,
                                       directivity=self.directivity, check_material_range=False)
        if problems:
            data: dict[str, object] = {"problems": plain_problems(problems, document)}
            if isinstance(document, dict) and isinstance(document.get("scene"), dict):
                scene = cast(dict[str, object], document["scene"])
                if isinstance(scene.get("plan"), dict):
                    plan_document = cast(dict[str, object], scene["plan"])
                    data["corner_materials"] = plan_document.get("corner_materials", {})
            try:
                plan = plan_for(Scheme.model_validate(document), self.directivity, mark_blockers=True)
                data.update(plan=plan, problems=plan_problems(problems, document, plan))
            except ValueError:
                # 座標跑出房間也照樣帶圖（#1265）：超出的點列在 outside_keys、圖上標紅；問題清單照舊，不另判擋路。
                with contextlib.suppress(ValueError):
                    data["plan"] = plan_for(out_of_room_scheme(document), self.directivity)
            return JSONResponse(data, status_code=422)
        scheme = Scheme.model_validate(document)
        data = {**plan_for(scheme, self.directivity), "message": "檢查通過"}
        if scheme.scene.plan is not None:
            data["corner_materials"] = {corner: item.model_dump(mode="json")
                                        for corner, item in (scheme.scene.plan.corner_materials or {}).items()}
        return JSONResponse(data)

    async def runs(self, request: Request) -> Response:
        if request.method == "GET":
            # 首頁輪詢會打這裡；同上，放到執行緒等鎖（#796）。
            return JSONResponse(await run_in_threadpool(self.jobs.list_recent))
        body = cast(object, await request.json())
        if not isinstance(body, dict) or not isinstance(body.get("scheme_id"), str):
            return _bad(ValueError("需要 scheme_id"))
        try:
            path = _scheme_path(self.data_dir, body["scheme_id"])
            return await run_in_threadpool(
                run_scheme_if_current, self.jobs._lock, self.data_dir, path, body, request.headers.get("if-match"),
                lambda scheme: self._start_checked_run(path, scheme))
        except (ValueError, FileNotFoundError, OSError) as exc:
            return _bad(exc, 404 if isinstance(exc, FileNotFoundError) else 400)

    def _start_checked_run(self, path: Path, scheme: Scheme) -> Response:
        if (problems := validate_scheme(scheme, capabilities=self.capabilities, directivity=self.directivity)):
            return _problems_response(problems, scheme)
        return JSONResponse(with_baseline(self.baseline_deps, scheme, self.jobs.start(path)))

    async def run_item(self, request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            return _bad(ValueError("計算代號無效"))
        try:
            # 停與查都拿工作鎖，一律在執行緒裡等（#796）。
            state = await run_in_threadpool(self.jobs.stop if request.method == "POST" else self.jobs.get, run_id)
            return JSONResponse(state)
        except (ValueError, KeyError, OSError) as exc:
            return _bad(exc, 404 if isinstance(exc, FileNotFoundError) else 400)

    def _result_path(self, run_id: str) -> Path:
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("計算代號無效")
        return self.data_dir / "results" / f"{run_id}.json"

    async def results(self, request: Request) -> Response:
        # 結果檔多或大時解析要一陣子：放到執行緒讀，主迴圈照樣回別的請求（#796）。
        found = await run_in_threadpool(self._result_summaries)
        data: dict[str, object] = {"results": [item.model_dump() for item in found]}
        if await run_in_threadpool(self._server_stale):
            data["server_notice"] = SERVER_UPDATED
        return JSONResponse(data)

    def _saved_scheme(self, name: str) -> dict[str, object] | None:
        """現在存著的同名方案（照方案模型整理）；沒有檔、代號不合法、讀不出都當成沒有，不標。"""
        try:
            return _read_scheme(_scheme_path(self.data_dir, name)).model_dump(mode="json")
        except (ValueError, OSError):
            return None

    def _result_summaries(self, archived: bool = False) -> list[ResultSummary]:
        manager = self.archive_jobs if archived else self.jobs
        with self.jobs._lock:
            found = self.result_list.list(_result_paths(manager.data_dir), manager.result_status,
                                          self._saved_scheme)
            return ([item.model_copy(update={"result_url": ""}) for item in found]
                    if archived else found)

    async def archive(self, request: Request) -> Response:
        # 封存清單一樣逐檔解析，跟結果清單同一個理由放到執行緒（#796）。
        return await run_in_threadpool(self._archive_listing)

    def _archive_listing(self) -> Response:
        try:
            with self.jobs._lock:
                return JSONResponse(self.archive_delete.listing(
                    [item.model_dump() for item in self._result_summaries(True)]))
        except (ValueError, OSError):
            return JSONResponse({"error": "「救回刪掉的」清單讀不出，請助理檢查資料夾"}, status_code=500)

    async def delete_archive(self, request: Request) -> Response:
        with self.jobs._lock:
            if "package_id" in request.path_params:
                data, code = delete_response(lambda: self.archive_delete.package(request.path_params["package_id"]))
            else:
                data, code = delete_response(lambda: self.archive_delete.result(
                    request.path_params["run_id"], [row.model_dump() for row in self._result_summaries(True)]))
            return JSONResponse(data, status_code=code)

    async def clear_archive(self, request: Request) -> Response:
        try:
            body = cast(object, await request.json())
        except ValueError:
            return _bad(ValueError("清除名單格式不對；沒有刪任何檔案"))
        with self.jobs._lock:
            data, code = delete_response(lambda: self.archive_delete.clear(
                body, [row.model_dump() for row in self._result_summaries(True)]))
            return JSONResponse(data, status_code=code)

    def _archive_scheme(self, name: str) -> dict[str, object]:
        _scheme_path(self.data_dir, name)
        with self.jobs._lock:
            package = self.scheme_archive.archive(name, [])
        note = self.search_jobs.retire(name, package.package_id)  # 舊搜尋跟著記上封存包（逐塊審主線第一步 #5）
        return {**package.summary(), "message": f"已刪掉方案「{name}」與 {len(package.result_ids)} 筆結果；在「救回刪掉的」可以救回{note}"}

    async def archive_preview(self, request: Request) -> Response:
        try:
            name = request.path_params["name"]
            _scheme_path(self.data_dir, name)
            with self.jobs._lock:
                return JSONResponse(self.scheme_archive.preview(name, []).summary())
        except (ValueError, OSError) as exc:
            return self._move_error(exc)

    async def archive_scheme(self, request: Request) -> Response:
        try:
            return JSONResponse(self._archive_scheme(request.path_params["name"]))
        except (ValueError, OSError) as exc:
            return self._move_error(exc)

    async def restore_package(self, request: Request) -> Response:
        try:
            package = self.scheme_archive.restore(request.path_params["package_id"])
            note = self.search_jobs.revive(package.package_id)
            return JSONResponse({**package.summary(), "message": f"已救回方案「{package.scheme_id}」與 {len(package.result_ids)} 筆結果{note}"})
        except (ValueError, OSError) as exc:
            return self._move_error(exc)

    def _move_error(self, exc: ValueError | OSError) -> JSONResponse:
        code = (409 if isinstance(exc, ResultMoveConflict) else 404 if isinstance(exc, FileNotFoundError)
                else 500 if isinstance(exc, OSError) else 400)
        message = str(exc)
        if isinstance(exc, OSError) and exc.errno is not None:
            message = "檔案讀寫失敗，沒有完成搬動；請助理檢查資料夾權限"
        return JSONResponse({"error": message}, status_code=code)

    async def archive_result(self, request: Request) -> Response:
        return self._move_result(request, restore=False)

    async def restore_result(self, request: Request) -> Response:
        return self._move_result(request, restore=True)

    def _move_result(self, request: Request, *, restore: bool) -> Response:
        run_id = request.path_params["run_id"]
        if not RUN_ID.fullmatch(run_id):
            return _bad(ValueError("計算代號無效"))
        try:
            with self.jobs._lock:
                item = next((row for row in self._result_summaries(restore)
                             if row.run_id == run_id), None)
                if restore:
                    self.jobs.restore_result(run_id)
                else:
                    if item is None:
                        raise FileNotFoundError("結果找不到")
                    return JSONResponse(self._archive_scheme(item.scheme_id))
                label = f"「{item.scheme_id}」" if item else "這一筆結果"
                if item and item.finished_text != "讀不出":
                    label += f"（{item.finished_text} 算完）"
                message = (f"已救回{label}；在「算過的結果與比較」裡可以查看" if restore else
                           f"已刪掉{label}；在「救回刪掉的」可以救回")
                return JSONResponse({"message": message})
        except ResultMoveConflict as exc:
            return _bad(exc, 409)
        except FileNotFoundError as exc:
            return _bad(exc, 404)
        except OSError as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    async def result_item(self, request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not RUN_ID.fullmatch(run_id):
            return _bad(ValueError("計算代號無效"))
        return await run_in_threadpool(self._result_item, run_id)

    def _result_item(self, run_id: str) -> Response:
        if self._server_stale():
            return self._updated_response()
        path = self._result_path(run_id)
        run_status = self.jobs.result_status(run_id)
        run_fields: dict[str, object] = dict(run_status.notice_fields())
        try:
            if not path.is_file():
                raise FileNotFoundError(run_id)
            targets = config_path("quality_targets.toml")
            start = time.perf_counter()
            opened = self._open_result(path, targets)
            result = opened.loaded.result
            loaded = time.perf_counter()
            view = opened.view(build_result_view)
            built = time.perf_counter()
            data = view.model_dump(mode="json")
            data["plan"] = plan_for(result.scheme, self.directivity)
            if result.scheme.speaker_setup is not None:
                data["speaker_setup"] = result.scheme.speaker_setup.model_dump(mode="json")
            data.update(result_summary_fields(self.data_dir, result, view, load_quality_targets(targets)))
            data.update(capability_lists(self.capabilities), **run_fields)
            data["fingerprint_text"] = short_fingerprint(result.physics_identity)
            data["standing"] = opened.loaded.standing.value
            data["standing_text"] = STANDING_TEXT[opened.loaded.standing]
            if opened.loaded.standing is ResultStanding.NEEDS_PHYSICS:
                data["rerun_url"] = f"/api/results/{run_id}/rerun"
            response = JSONResponse(data)
            encoded = time.perf_counter()
            response.headers["Server-Timing"] = (
                f"load;dur={(loaded - start) * 1000:.2f}, "
                f"view;dur={(built - loaded) * 1000:.2f}, "
                f"json;dur={(encoded - built) * 1000:.2f}")
            return response
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            return _rejected_response(exc, f"/api/results/{run_id}/rerun",
                                      old_format=_older_result_format(path), run_fields=run_fields)
        except FileNotFoundError as exc:
            return missing_result_response(run_id, run_status, run_fields, exc)
        except OSError as exc:
            return _bad(exc, 404)

    def _result_scheme(self, run_id: str) -> Scheme:
        """這一份結果帶的方案：結果頁讀過（或正在讀）就用那一份，沒有才自己讀檔。"""
        path = self._result_path(run_id)
        opened = self.result_cache.ready(path, config_path("quality_targets.toml"))
        return opened.loaded.result.scheme if opened is not None else scheme_snapshot(path)

    async def result_scheme_note(self, request: Request) -> Response:
        """回 01 之前核一次：現在存著的同名方案還是不是算這份結果的那一版（審查 4a 21）；比法同結果清單那一格。"""
        try:
            scheme = await run_in_threadpool(self._result_scheme, request.path_params["run_id"])
        except (ValueError, OSError) as exc:
            return _bad(exc, 404 if isinstance(exc, FileNotFoundError) else 400)
        saved = await run_in_threadpool(self._saved_scheme, scheme.scheme_id)
        changed = saved is not None and saved != scheme.model_dump(mode="json")
        return JSONResponse({"back_note": RESULT_SCHEME_CHANGED_TEXT.format(name=scheme.scheme_id) if changed else ""})

    async def result_modal(self, request: Request) -> Response:
        if await run_in_threadpool(self._server_stale):
            return self._updated_response()
        try:
            run_id = request.path_params["run_id"]
            scheme = await run_in_threadpool(self._result_scheme, run_id)
            body = await run_in_threadpool(self.modal_jobs.lookup, scheme,
                result_id=run_id, calculate=request.method == "POST", job_id=request.query_params.get("job_id"))
            return JSONResponse(body, headers={"Cache-Control": "no-store"})
        except (ValueError, OSError) as exc:
            return _bad(exc, 404 if isinstance(exc, FileNotFoundError) else 400)

    async def modal_job(self, request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not RUN_ID.fullmatch(run_id):
            return _bad(ValueError("模態工作代號無效"))
        try:
            if request.method == "GET":
                return JSONResponse(await run_in_threadpool(self.modal_jobs.manager.get, run_id))
            # 停止要說是哪一份結果頁送的；不是開這份工作的那一頁就白話拒收（審查 4a 06）。
            result_id = stop_request_page(await request.body())
            return JSONResponse(await run_in_threadpool(self.modal_jobs.stop, run_id, result_id=result_id))
        except (ValueError, OSError) as exc:
            return _bad(exc, 404 if isinstance(exc, FileNotFoundError) else 400)

    def _compare_statuses(self, a_id: str, b_id: str
                          ) -> tuple[dict[str, ResultStatus], tuple[str, ...], dict[str, object]]:
        """比較兩邊的計算狀態；成功、不能比、被拒收三條路共用同一組警語。"""
        statuses = {side: self.jobs.result_status(run_id)
                    for side, run_id in (("a", a_id), ("b", b_id))}
        notices = compare_run_notices(statuses["a"], statuses["b"])
        return statuses, notices, ({"run_notices": notices} if notices else {})

    def _load_result(self, path: Path, targets: Path) -> LoadedResult:
        _load_jax_whole()
        return load_result(path, capabilities=self.capabilities, directivity=self.directivity,
                           quality_targets_path=targets, physics_identity=self.startup_physics_identity)

    def _open_result(self, path: Path, targets: Path) -> OpenedResult:
        """結果頁、逐區結果與比較頁都從這裡拿：同一版檔案只讀回、重評一次（#2261）。"""
        return self.result_cache.open(path, targets, self._load_result)

    def _compare_load(self, paths: dict[str, Path], targets: Path,
                      rerun_urls: dict[str, str], run_fields: dict[str, object]
                      ) -> dict[str, OpenedResult] | Response:
        results: dict[str, OpenedResult] = {}
        for side, path in paths.items():
            try:
                results[side] = self._open_result(path, targets)
            except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                return _rejected_response(exc, rerun_urls[side], side=side, old_format=_older_result_format(path),
                                          run_fields=run_fields)
            except OSError as exc:
                # 跟結果頁一樣：讀不動檔回 404，不是結果本身被拒收，重算也解不了。
                return _bad(ValueError(f"{side.upper()} 的結果檔讀不動：{exc}"), 404)
        return results

    def _compare_views(self, results: dict[str, OpenedResult], rerun_urls: dict[str, str],
                       run_fields: dict[str, object]) -> dict[str, ResultView] | Response:
        views: dict[str, ResultView] = {}
        for side, opened in results.items():
            try:
                views[side] = opened.view(build_result_view)
            except (ValueError, ValidationError) as exc:
                return _rejected_response(exc, rerun_urls[side], side=side, run_fields=run_fields)
        return {side: view.model_copy(update=capability_lists(self.capabilities))
                for side, view in views.items()}

    async def compare_item(self, request: Request) -> Response:
        a_id, b_id = request.path_params["a"], request.path_params["b"]
        if (kind := request.path_params.get("kind")) not in (None, "curves", "summary"):
            return _bad(ValueError("匯出種類找不到"), 404)
        if not RUN_ID.fullmatch(a_id) or not RUN_ID.fullmatch(b_id):
            return _bad(ValueError("計算代號無效"))
        return await run_in_threadpool(self._compare_item, a_id, b_id, kind)

    def _compare_item(self, a_id: str, b_id: str, kind: str | None) -> Response:
        if self._server_stale():
            return self._updated_response()
        if a_id == b_id:
            return _bad(ValueError("A 和 B 是同一份結果"), 409)
        rerun_urls = {side: f"/api/results/{run_id}/rerun"
                      for side, run_id in (("a", a_id), ("b", b_id))}
        paths = {side: self._result_path(run_id)
                 for side, run_id in (("a", a_id), ("b", b_id))}
        statuses, run_notices, run_fields = self._compare_statuses(a_id, b_id)
        for side, path in paths.items():
            if not path.is_file():
                return _bad(ValueError(f"{side.upper()} 的結果檔找不到"), 404)
        targets = config_path("quality_targets.toml")
        start = time.perf_counter()
        found = self._compare_load(paths, targets, rerun_urls, run_fields)
        if isinstance(found, Response):
            return found
        results = {side: opened.loaded.result for side, opened in found.items()}
        loaded = time.perf_counter()
        a_result, b_result = results["a"], results["b"]
        problems = comparison_problems((a_result, b_result))
        if problems:
            return _problem_response(problems, results, self.startup_physics_identity, rerun_urls,
                                     run_notices)
        views = self._compare_views(found, rerun_urls, run_fields)
        if isinstance(views, Response):
            return views
        built = time.perf_counter()
        compare = build_compare_view(
            a_run_id=a_id, a=a_result, view_a=views["a"],
            b_run_id=b_id, b=b_result, view_b=views["b"],
            quality_targets=load_quality_targets(targets), run_date=date.today(),
            a_status=statuses["a"], b_status=statuses["b"])
        compared = time.perf_counter()
        if kind is not None:
            return _compare_export_response(compare, a_id, b_id, kind)
        # 比較文字資料除了頻響 dB 陣列不給 null：沿用結果頁模型的可空欄位直接不輸出；
        # 圖面照 /api/plan 的契約，全向點源的 aim 仍是 null。
        plans = {side: plan_for(result.scheme, self.directivity)
                 for side, result in results.items()}
        scale_room = _plan_scale_room(results)
        response = _compare_json_response(compare, plans, scale_room, results,
                                          self.startup_physics_identity)
        encoded = time.perf_counter()
        response.headers["Server-Timing"] = (
            f"load;dur={(loaded - start) * 1000:.2f}, "
            f"view;dur={(built - loaded) * 1000:.2f}, "
            f"compare;dur={(compared - built) * 1000:.2f}, "
            f"json;dur={(encoded - compared) * 1000:.2f}")
        return response

    async def rerun_result(self, request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not RUN_ID.fullmatch(run_id):
            return _bad(ValueError("計算代號無效"))

        def rerun() -> Response:
            if self._server_stale():
                return self._updated_response()
            result_path = self._result_path(run_id)
            if not result_path.is_file():
                raise FileNotFoundError(run_id)
            document: object = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(document, dict) or "scheme" not in document:
                raise ValueError("這份結果沒有方案快照")
            scheme = checked_scheme(document["scheme"])
            problems = validate_scheme(scheme, capabilities=self.capabilities,
                                       directivity=self.directivity)
            if problems:
                return _problems_response(problems, scheme)
            # 代號只拿來顯示：過白名單才照原樣記，不合格就記「代號無效」（路徑一律不用它）。
            label = (scheme.scheme_id if SAFE_ID.fullmatch(scheme.scheme_id) and len(scheme.scheme_id) <= 200
                     else "（代號無效）")
            return JSONResponse(with_baseline(self.baseline_deps, scheme, self.jobs.start_snapshot(scheme.model_dump_json(), label)))

        try:
            return await run_in_threadpool(rerun)
        except (ValueError, FileNotFoundError, OSError) as exc:
            return _bad(exc, 404 if isinstance(exc, FileNotFoundError) else 400)


def _zone_routes(handlers: GuiHandlers) -> list[Route]:
    """立面圖切一面（#1091）、每一區換材料（#1105）與超過限制的區（#1111；可信範圍跟材料頁同一個出處）。"""
    return [*zone_edit_routes(), *zone_change_routes(handlers.data_dir, handlers.jobs._lock,
                                                    capabilities=handlers.capabilities, directivity=handlers.directivity),
            *zone_limit_routes(range_check, handlers.gradient.depth_targets, handlers.gradient.symmetry)]


def _archive_routes(handlers: GuiHandlers) -> list[Route]:
    """封存的預覽、搬動與舊單筆入口集中登記。"""
    return [Route("/api/schemes/{name}/archive", handlers.archive_scheme, methods=["POST"]),
            Route("/api/schemes/{name}/archive-preview", handlers.archive_preview),
            Route("/api/archive", handlers.archive),
            Route("/api/archive/clear", handlers.clear_archive, methods=["POST"]),
            Route("/api/archive/packages/{package_id}/delete", handlers.delete_archive, methods=["POST"]),
            Route("/api/archive/{run_id}/delete", handlers.delete_archive, methods=["POST"]),
            Route("/api/archive/packages/{package_id}/restore", handlers.restore_package, methods=["POST"]),
            Route("/api/results/{run_id}/archive", handlers.archive_result, methods=["POST"]),
            Route("/api/archive/{run_id}/restore", handlers.restore_result, methods=["POST"])]


def _register_error_handlers(app: Starlette) -> None:
    """把三種例外與最外層的意外錯誤統一換成 JSON 回應。"""
    async def unexpected_error(request: Request, exc: Exception) -> Response:
        if isinstance(exc, HTTPException):
            return _bad(ValueError(str(exc.detail)), exc.status_code)
        if isinstance(exc, json.JSONDecodeError | UnicodeDecodeError):
            return _bad(ValueError("內文不是有效 JSON"))
        return _bad(exc, 500)

    app.add_exception_handler(HTTPException, unexpected_error)
    # 內文不是 JSON 是使用者輸入的錯：單獨登記，在路由那一層就換成 400 JSON，不冒到最外層當 500。
    app.add_exception_handler(json.JSONDecodeError, unexpected_error)
    app.add_exception_handler(UnicodeDecodeError, unexpected_error)
    app.add_exception_handler(Exception, unexpected_error)


def create_app(settings: GuiSettings) -> Starlette:
    """建立本機入口；不啟動網路伺服器。"""
    hosts = allowed_hosts(settings.extra_hosts)
    handlers = GuiHandlers(settings)
    app = Starlette(routes=[
        Route("/", handlers.index), Route("/static/{name}", handlers.asset),
        Route("/static/vendor/uplot/{name}", handlers.vendor),
        Route("/results/{run_id}", handlers.result_page),
        Route("/compare/{a}/{b}", handlers.compare_page),
        Route("/searches", handlers.searches_page),
        Route("/searches/{search_id}", handlers.searches_page),
        Route("/api/searches", handlers.searches),
        Route("/api/searches/{search_id}", handlers.search_item),
        Route("/api/searches/{search_id}/best", handlers.search_best),
        Route("/api/example", handlers.example),
        Route("/api/labels", handlers.labels), Route("/api/gpu-status", handlers.gpu_status),
        Route("/api/input-defaults", handlers.input_defaults),
        Route("/api/input-edit", handlers.input_edit, methods=["POST"]),
        Route("/api/input-preview", handlers.input_preview, methods=["POST"]),
        Route("/api/cloud-centers", handlers.cloud_centers, methods=["POST"]),
        Route("/api/validate", handlers.validate, methods=["POST"]),
        Route("/api/schemes", handlers.schemes),
        Route("/api/schemes/{name}", handlers.scheme_item, methods=["GET", "PUT"]), *view_routes(handlers.data_dir),  # 開門方向側檔（#1830）
        Route("/api/plan", handlers.plan, methods=["POST"]),
        Route("/api/plan/{name}", handlers.plan),
        Route("/api/runs", handlers.runs, methods=["GET", "POST"]),
        Route("/api/runs/{run_id}", handlers.run_item),
        Route("/api/runs/{run_id}/stop", handlers.run_item, methods=["POST"]),
        Route("/api/results", handlers.results),
        *_archive_routes(handlers), *home_routes(handlers), *design_routes(handlers.data_dir, handlers.jobs._lock, handlers._scheme_in_use), *gradient_routes(handlers.gradient), *search_job_routes(handlers.search_jobs), *gradient_follow_routes(handlers.gradient_follow), *_zone_routes(handlers),
        Route("/api/compare/{a}/{b}", handlers.compare_item),
        Route("/api/compare/{a}/{b}/export/{kind}", handlers.compare_item),
        Route("/api/results/{run_id}", handlers.result_item),
        Route("/api/results/{run_id}/modal", handlers.result_modal, methods=["GET", "POST"]),
        Route("/api/results/{run_id}/scheme-note", handlers.result_scheme_note),
        Route("/api/modal-jobs/{run_id}", handlers.modal_job),
        Route("/api/modal-jobs/{run_id}/stop", handlers.modal_job, methods=["POST"]),
        Route("/api/results/{run_id}/rerun", handlers.rerun_result, methods=["POST"]), *result_views_routes(handlers.data_dir), *reading_routes(handlers.data_dir, handlers._result_scheme),
        *material_routes(handlers.data_dir, handlers.gradient.search_settings), *material_preference_routes(handlers.data_dir),
        *material_curve_routes(), *params_routes(handlers.gradient.settings_path),
        *room_model_routes(handlers.room_models, STATIC), *room_model_high_routes(handlers.room_model_high),
        *fem_device_routes(handlers.fem_device), *zone_result_routes(ZoneResultDeps(handlers.data_dir, handlers.jobs, handlers.capabilities,
            handlers.directivity, handlers.startup_physics_identity, handlers._server_stale, handlers._updated_response, handlers._load_result, handlers._open_result)),
    ])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    async def json_requests(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if settings.client_networks and not client_allowed(
                request.client.host if request.client else None, settings.client_networks):
            return _bad(ValueError("只接受這台本機與 Tailscale 裝置的連線"), 403)
        if request.method in {"POST", "PUT"} and not _is_json_media_type(request.headers.get("content-type", "")):
            return _bad(ValueError("只收 application/json"), 415)
        response = await call_next(request)
        if response.status_code == 400 and response.headers.get("content-type", "").startswith("text/plain"):
            return _bad(ValueError("Host 不受信任"))
        return ask_every_time(request, response)  # #1181：沒設快取規則的 GET 一律 no-cache

    app.add_middleware(BaseHTTPMiddleware, dispatch=json_requests)
    app.add_middleware(FileDelivery)  # 包在最外面：看得到上一層補好的快取規則（#2261）

    _register_error_handlers(app)
    return app
