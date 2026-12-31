"""結果頁分區附表的兩個入口（#1092）：查（GET）與開算原牆基準（POST）。

原牆自動算（KKT 12-01 定）：開算設計的那一刻同時開原牆基準（:func:`start_baseline_alongside`，第三階段「拿去算結果頁」、
首頁開算與「用現在的程式計算完整數據」都走它）；結果頁打開時要是還沒有可比的那一份，頁面自己送一次 POST（``auto_start``），
沒有按鈕。查（GET）本身照舊不開算。同一份內容、同一版物理的原牆最多自動開 :data:`AUTO_ATTEMPTS` 次（紀錄記
``attempt`` 與 ``physics_identity``；次數在鎖裡再數一次），再不行就照講原因、不一直重開；使用者自己停掉的不自動重開。
頁面送來它看到的那一筆（``seen``），跟現在不同就不開。
開算前先核三件事：設計結果是現在這一版物理
算的（不然基準跟它比不得）、基準跟設計真的有一區不同、同一份基準沒有正在算或已經算好。開算用的就是查的那一次
推出來的基準；鎖裡再核一次最新一筆基準計算還是查的時候看到的那一筆，中間有人開了新的一份就不再開。基準方案過不過
得了檢查交給計算行程自己判，過不了會記成「上一次沒算完」並附上原因。

設計設定檔在、卻讀不出來時照實拒收：拿不準它有沒有指原方案，不能改用拆加貼層的基準。

找基準結果只看網頁資料夾裡每一筆計算的狀態紀錄（小檔）裡同一份內容的基準（方案代號等於基準代號，或是這個入口
開的、代號尾巴「-orig-<內容雜湊>」相同的別份名字；#1128），取最新一筆；算好的還要讀回核對：方案（除代號）逐欄等於
這一次推出來的基準、物理身分等於設計那一份，才拿來比。

讀檔分兩層：狀態判斷只看存檔那一份（方案、物理身分、計算時間）；真的要比的那一刻，兩份才看跟結果頁同一條讀回
（重驗輸入、重評、判物理），被拒收就照講。109 那種結果一份重評要好幾秒，不能每次查都做：兩層都從結果頁共用的快取拿
（:mod:`~aosr.gui.result_cache`，#2261），同一版檔案只讀回、重評一次；讀回被拒收時，存檔那一份才另外照格式讀。
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from aosr.config.capabilities import CapabilityTable
from aosr.config.directivity_defaults import DirectivityDefaults
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.config.quality_targets import QualityTargets, load_quality_targets
from aosr.gui.build_list import BuildList, build_list
from aosr.gui.jobs import JobManager
from aosr.gui.material_editor import plain_error, user_library_path
from aosr.gui.modal_jobs import scheme_snapshot
from aosr.gui.result_cache import OpenedResult
from aosr.gui.result_summary import ResultSummary, build_summary
from aosr.gui.result_view import FrequencyResponse, ResultView, _frequency_plot_data, build_result_view
from aosr.gui.zone_construction import OriginalProblem, read_original_document, resolve_original_walls
from aosr.gui.zone_design import DesignSettings, read_design
from aosr.gui.zone_result import (
    NO_ADVICE, PLACE_NOTE, SAFE, SUFFIX, Baseline, BaselineRefused, Improvement, OriginalWalls, WallVerdict, ZoneRow,
    derive_baseline, improvement, is_zoned, original_walls, replaced_unseen, replaced_unseen_note, wall_verdict, zone_rows)
from aosr.materials.library import LibraryEntry, builtin_entries, full_library
from aosr.reporting.compare import comparison_problems
from aosr.reporting.evaluation import LoadedResult
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_three_plan import pinned_corner_materials

RUN_ID_LENGTH = 32
# 設計那一跑開算時存進 runs/<代號>/ 的兩份：設計設定、它指的原方案（逐塊審主線第一步 #2，KKT 12-03「跟算的當時那份比」）。
DESIGN_SNAPSHOT = "design-settings.json"
ORIGINAL_SNAPSHOT = "original-scheme.json"
# 同一份內容、同一版物理的原牆基準自動開到第幾次為止（第一次＋自動再開一次）；到了就照講原因、不再自己開。
AUTO_ATTEMPTS = 2
State = Literal["same", "refused", "design_stale", "none", "running", "failed",
                "baseline_stale", "baseline_rejected", "cannot_compare", "done"]
BASELINE_LINE = ("原牆基準：同一套切法（每一區的位置與代號都不動，低頻網格才一樣）、每一區換回原牆，"
                 "跟設計用同一把尺比。每一區怎麼換回原牆寫在表的最後一欄。")
UNWRAP_NOTE = ("設計設定沒有指原方案：有加貼層的區拆掉加貼層當原牆；沒有加貼層的區當成沒動。"
               "如果有一區其實是整個換掉材料，要在設計設定指原方案，那一區的改善才算得進來。")


@dataclass(frozen=True)
class ZoneResultDeps:
    """入口要用的東西都由網頁伺服器交進來；這一支不自己讀設定、不自己開伺服器。"""

    data_dir: Path
    jobs: JobManager
    capabilities: CapabilityTable
    directivity: DirectivityDefaults
    physics_identity: str
    server_stale: Callable[[], bool]
    stale_response: Callable[[], JSONResponse]
    load_result: Callable[[Path, Path], LoadedResult]
    # 跟結果頁、比較頁共用的讀回快取（#2261）；不給就每次自己讀。
    open_result: Callable[[Path, Path], OpenedResult] | None = None


@dataclass(frozen=True)
class BaselineDeps:
    """推原牆基準、找同一份內容的基準計算要用的那幾樣（:class:`ZoneResultDeps` 的前五格）。"""

    data_dir: Path
    jobs: JobManager
    capabilities: CapabilityTable
    directivity: DirectivityDefaults
    physics_identity: str


def _open(deps: ZoneResultDeps, path: Path) -> OpenedResult:
    """跟結果頁同一條讀回；拒收、讀不動照原樣丟出去。"""
    targets = config_path("quality_targets.toml")
    if deps.open_result is not None:
        return deps.open_result(path, targets)
    return OpenedResult(deps.load_result(path, targets), targets)


def _saved(deps: ZoneResultDeps, path: Path) -> SchemeResult:
    """存檔那一份（候選包是存下的，不是重評的）。共用快取的讀回拿得到就用它；讀回被拒收或存下的候選包過不了核對，
    就照格式自己讀一次，成敗與原因都跟直接讀檔一樣。"""
    if deps.open_result is not None:
        try:
            saved = _open(deps, path).saved()
        except Exception:  # 重評那一條怎麼失敗都不算：這裡只要存檔那一份，下面自己讀
            saved = None
        if saved is not None:
            return saved
    return SchemeResult.model_validate_json(path.read_bytes())


class BaselinePreview(BaseModel):
    """沿用附表已驗過的原牆結果，給貼前貼後的數字與主位曲線。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    summary: ResultSummary
    frequency_responses: tuple[FrequencyResponse, ...]
    frequency_plot_data: dict[str, tuple[tuple[float | None, ...], ...]]


class ZoneResultView(BaseModel):
    """結果頁分區附表整份；``zoned`` 是假時其餘都是空的、頁面整節不出。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    zoned: bool
    rows: tuple[ZoneRow, ...] = ()
    notes: tuple[str, ...] = ()
    state: State | None = None
    state_text: str = ""
    can_start: bool = False
    # 結果頁打開時要不要自己送一次開算（沒有按鈕，KKT 12-01）：可以開、而且不是已經自動重開過還沒算成的那一份。
    auto_start: bool = False
    # 同一份內容、同一版物理的原牆已經開過幾次：頁面拿它跟看到的那一筆一起當「送過沒有」的記號（同一筆換了次數可以再送）。
    attempts: int = 0
    running: bool = False
    baseline_run_id: str | None = None
    baseline_result_url: str | None = None
    improvement: Improvement | None = None
    baseline_preview: BaselinePreview | None = None
    # 結果頁第一層的施工清單（#1342 04）：改過的區照做法併行；沒有改過的區時是 None。
    build: BuildList | None = None
    # 跟原牆比的結論（#2166）：04 第一句與最佳化材料頁照印；牆面跟原牆一樣、原牆沒在算也還沒算好、或搜尋那幾組自己有推薦時沒有，不寫出來。
    verdict: WallVerdict | None = Field(default=None, exclude_if=lambda value: value is None)


@dataclass(frozen=True)
class Found:
    """找到的最新一筆基準計算：狀態原文；算好時加上結果檔路徑與照格式讀到的結果（讀不出就是 None 與原因）。"""

    state: dict[str, object]
    path: Path | None = None
    result: SchemeResult | None = None
    rejected: str = ""


def _run_id_ok(run_id: str | None) -> bool:
    return run_id is not None and len(run_id) == RUN_ID_LENGTH and all(char in "0123456789abcdef" for char in run_id)


def _snapshot(deps: BaselineDeps | ZoneResultDeps, run_id: str | None, name: str) -> Path | None:
    """這一跑開算當時存的那一份（``snapshot_inputs``）；舊的結果沒有就回 None，照現在的檔。"""
    if not _run_id_ok(run_id):
        return None
    path = deps.data_dir / "runs" / str(run_id) / name
    return path if path.is_file() else None


def _keep(path: Path, data: bytes) -> None:
    """先寫暫存檔再換名：寫到一半斷掉不會留下半份快照（半份會讓這一跑永遠拒收）。"""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def snapshot_inputs(deps: BaselineDeps, scheme: Scheme, run_id: str) -> None:
    """設計那一跑開算時，把設計設定與它指的原方案各存一份到這一跑的資料夾（跟著結果一起封存、救回）。日後重開結果頁
    照開算當時那一份比；原方案後來改過只提醒，不換比較的對象（逐塊審主線第一步 #2，KKT 12-03 選「跟算的當時那份比」）。

    只寫一次：同一跑再叫（採用中斷後重按）不拿今天的檔蓋掉開算當時那一份。當時沒有設計設定、或指的原方案不在，也記下來
    （空的設計設定檔／原方案記號），之後才不會改照現在才出現的檔比。"""
    if not SAFE.fullmatch(scheme.scheme_id) or len(scheme.scheme_id) > 200 or not _run_id_ok(run_id):
        return
    folder = deps.data_dir / "runs" / run_id
    if (folder / DESIGN_SNAPSHOT).exists():
        return
    try:
        design = (deps.data_dir / "designs" / f"{scheme.scheme_id}.json").read_bytes()
    except FileNotFoundError:
        design = b""
    folder.mkdir(parents=True, exist_ok=True)
    try:
        settings = DesignSettings.model_validate_json(design) if design else None
    except ValueError:
        settings = None  # 讀不出來照存原文：重開時跟當時一樣拒收
    if settings is not None and settings.original_scheme_id is not None:
        try:
            original = (deps.data_dir / "schemes" / f"{settings.original_scheme_id}.json").read_bytes()
        except FileNotFoundError:
            original = b""
        _keep(folder / ORIGINAL_SNAPSHOT, original)
    _keep(folder / DESIGN_SNAPSHOT, design)  # 最後寫：有這一份就代表整組存好了


def _settings(deps: BaselineDeps | ZoneResultDeps, scheme: Scheme, run_id: str | None = None) -> DesignSettings | None:
    """設計設定；沒有這一份回 None；檔在卻讀不出來就拒收（拿不準有沒有指原方案）。``run_id`` 給了而那一跑存過開算當時那一份，
    就用那一份（``snapshot_inputs``）。

    代號不合方案檔名規矩（結果檔裡的代號可能被動過，例如 ``../``）就不拿它組路徑：設計設定只存給合格代號，當沒有。"""
    if not SAFE.fullmatch(scheme.scheme_id) or len(scheme.scheme_id) > 200:
        return None
    try:
        kept = _snapshot(deps, run_id, DESIGN_SNAPSHOT)
        if kept is not None:
            stored = kept.read_bytes()
            if not stored:
                return None  # 開算當時沒有設計設定
            settings = DesignSettings.model_validate_json(stored)
            if settings.scheme_id != scheme.scheme_id:
                raise ValueError(f"這一跑存的設計設定是方案「{settings.scheme_id}」的，不是「{scheme.scheme_id}」的")
            return settings
        return read_design(deps.data_dir, scheme.scheme_id)
    except (ValueError, OSError) as exc:
        first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise BaselineRefused(f"設計設定讀不出來（{first}），拿不準有沒有指原方案；到設計設定重存一次") from exc


class _OriginalContentRefused(BaselineRefused):
    """原方案檔讀得到，拒收時直接顯示與換料相同的原因。"""


def _original(deps: BaselineDeps | ZoneResultDeps, settings: DesignSettings | None, design: Scheme,
              run_id: str | None = None) -> OriginalWalls | None:
    """設計設定指的原方案；沒指回 None；指了卻讀不到、或過不了檢查就拒收。``run_id`` 那一跑存過開算當時那一份就用那一份。"""
    if settings is None or settings.original_scheme_id is None:
        return None
    name = settings.original_scheme_id
    kept = _snapshot(deps, run_id, DESIGN_SNAPSHOT) and _snapshot(deps, run_id, ORIGINAL_SNAPSHOT)
    path = kept or deps.data_dir / "schemes" / f"{name}.json"
    try:
        document = path.read_bytes()
    except OSError as exc:
        raise BaselineRefused(f"設計設定指的原方案「{name}」讀不到或不在了") from exc
    if kept and not document:
        raise BaselineRefused(f"這一跑開算時，設計設定指的原方案「{name}」就不在了；要跟現在那一份比，按「用現在的程式計算完整數據」")
    resolve = partial(resolve_original_walls, design=design, capabilities=deps.capabilities, directivity=deps.directivity)
    original = read_original_document(document, name, resolve)
    if isinstance(original, OriginalProblem):
        raise _OriginalContentRefused(original.reason)
    return original


def same_content(state: Mapping[str, object], baseline_id: str) -> bool:
    """這一筆計算是不是同一份內容的基準：方案代號等於基準代號；或是這個入口開的原牆基準（記了 ``zone_baseline_for``）、
    代號尾巴「-orig-<內容雜湊>」相同（雜湊只算內容、不含代號，見 ``zone_result.derive_baseline``）。兩份設計推出逐欄
    一樣的原牆基準（例如存成方案的那一份跟另存的那一份）就共用同一次計算，不用再算 21 分（#1128）；只收這個入口開的，
    名字剛好長得像基準的一般計算不算。收不收照樣在 ``_find`` 逐欄核整份方案。"""
    run_scheme_id = state.get("scheme_id")
    if not isinstance(run_scheme_id, str):
        return False
    if run_scheme_id == baseline_id:
        return True
    tail = baseline_id.rpartition(SUFFIX)[2]
    return (SUFFIX in baseline_id and isinstance(state.get("zone_baseline_for"), str)
            and run_scheme_id.endswith(SUFFIX + tail))


def _latest_run(deps: BaselineDeps | ZoneResultDeps, scheme_id: str) -> dict[str, object] | None:
    """計算紀錄裡同一份內容的基準（``same_content``）挑一筆給頁面看；算中的先走一次查狀態（真的結束才收屍）。

    從新到舊，先挑還在算或已算完的那一筆：較晚開的那筆失敗了、較早那筆還在算，頁面跟著較早那筆走，算完就拿它比
    （採用設計時自動開基準也是這樣判，見 :func:`_usable_run_exists`）。一筆都不是才回最新那筆（失敗的也照實給頁面講）。
    """
    found: list[tuple[float, str]] = []
    for path in (deps.jobs.data_dir / "runs").glob("*.json"):
        if len(path.stem) != RUN_ID_LENGTH:
            continue
        try:
            state = deps.jobs.read_state(path.stem)
        except (OSError, ValueError):
            continue
        if same_content(state, scheme_id):
            found.append((float(str(state.get("started_at", 0))), path.stem))
    found.sort(reverse=True)
    for _started, run_id in found:
        if deps.jobs.read_state(run_id).get("status") in ("running", "done"):
            state = deps.jobs.get(run_id)
            if state.get("status") in ("running", "done"):
                return state
    return None if not found else deps.jobs.get(found[0][1])


def _find(deps: ZoneResultDeps, baseline: Baseline) -> Found | None:
    state = _latest_run(deps, baseline.scheme.scheme_id)
    if state is None or state.get("status") != "done":
        return None if state is None else Found(state)
    path = deps.data_dir / "results" / f"{state['run_id']}.json"
    try:
        result = _saved(deps, path)
    except (ValueError, OSError) as exc:
        return Found(state, path, rejected=str(exc))
    if result.scheme.model_copy(update={"scheme_id": baseline.scheme.scheme_id}) != baseline.scheme:
        return Found(state, path, rejected="算好的基準方案跟這一次推出來的不一樣")
    return Found(state, path, result)


def _status(deps: ZoneResultDeps, design: SchemeResult, baseline: Baseline) -> tuple[State, str, Found | None]:
    """基準現在在哪一步；只讀不寫。"""
    if not baseline.changed:
        return "same", "每一區都跟原牆基準一樣，沒有東西可比。", None
    if design.physics_identity != deps.physics_identity:
        return ("design_stale", "這一份是舊版程式算的，原牆要跟它同一版才比得；按上面「用現在的程式計算完整數據」，原牆會跟著一起算。",
                None)
    found = _find(deps, baseline)
    if found is None:
        minutes = max(1, round(design.timings.total_s / 60)) if design.timings.total_s else None
        wait = f"估計跟設計這一次差不多久（這一次跑了約 {minutes} 分鐘）。" if minutes else ""
        return "none", f"原牆基準還沒算。{wait}", None
    status = found.state.get("status")
    if status == "running":
        return "running", str(found.state.get("display_text", "原牆基準計算中")), found
    if status != "done":
        device = device_failure(found)
        if device is not None:
            # 顯卡用不了（#1645）：重開也一樣，照那一句講怎麼改用處理器，不再自己重開、不顯示「計算中」。
            return "failed", f"原牆基準沒算成：{device}", found
        lines = found.state.get("stderr_tail")
        tail = "；".join(str(line) for line in lines) if isinstance(lines, list) else ""
        text = "原牆上一次的計算已停止。" if status == "stopped" else "原牆上一次沒算完。"
        return "failed", text + tail, found
    if found.result is None:
        return "baseline_rejected", f"原牆基準的結果讀不出來：{found.rejected}", found
    if found.result.physics_identity != design.physics_identity:
        return "baseline_stale", "原牆基準是舊版物理算的，要再計算完整數據才比得。", found
    shared = found.result.scheme.scheme_id
    if shared != baseline.scheme.scheme_id:
        return "done", (f"原牆基準跟「{shared}」那一份逐欄相同（同一套切法、同一份牆），共用它算好的那一次，不用再算。"), found
    return "done", "", found


def _compare(deps: ZoneResultDeps, view: ZoneResultView, design_path: Path, baseline_path: Path,
             attempts: int) -> ZoneResultView:
    """兩份走結果頁同一條讀回再比；讀回被拒收、或比較檢查不過，照講原因、不出數字。"""
    try:
        designed = _open(deps, design_path)
    except (ValueError, ValidationError, json.JSONDecodeError, OSError) as exc:
        return view.model_copy(update={"state": "cannot_compare", "state_text": f"設計結果讀回時被拒收，不比：{exc}"})
    try:
        opened = _open(deps, baseline_path)
    except (ValueError, ValidationError, json.JSONDecodeError, OSError) as exc:
        return view.model_copy(update={"state": "baseline_rejected", "can_start": True,
                                       "auto_start": attempts < AUTO_ATTEMPTS,
                                       "state_text": f"原牆基準的結果讀回時被拒收，不比：{exc}"})
    design, baseline = designed.loaded.result, opened.loaded.result
    problems = comparison_problems((design, baseline))
    if problems:
        return view.model_copy(update={"state": "cannot_compare", "state_text": "比不得：" + "；".join(problems)})
    registry = load_quality_targets(config_path("quality_targets.toml"))
    changes = designed.derived("improvement", lambda: improvement(design, baseline, registry), other=opened)
    preview: BaselinePreview | None
    try:
        baseline_view = opened.view(build_result_view)
        preview = opened.derived("baseline_preview", lambda: _baseline_preview(baseline, baseline_view, registry))
    except (OSError, ValueError):
        # 改善表已驗過，仍照出。原牆的個別明細由原入口講讀不出的原因。
        preview = None
    return view.model_copy(update={"improvement": changes, "baseline_preview": preview,
                                   "verdict": wall_verdict(design, baseline, changes, registry)})


def _baseline_preview(baseline: SchemeResult, view: ResultView, registry: QualityTargets) -> BaselinePreview:
    responses = tuple(item for item in view.frequency_responses if item.receiver_role == "primary")
    return BaselinePreview(summary=build_summary(baseline, view, registry), frequency_responses=responses,
                           frequency_plot_data=_frequency_plot_data(responses))


def with_verdict(view: ZoneResultView, origin: str) -> ZoneResultView:
    """補上還沒比、或比不出來那幾種的結論（#2166）：都不推薦。原牆真的在算才講還在算；還沒開始、沒算成、
    等 04 自動重開的都不是在算，不給結論，原因看原牆那一行（查附表不會開算，只開最佳化材料頁時會一直等下去）。

    ``origin`` 是設計那一份的出處：擺位搜尋挑出來的那幾組（不是 ``run``）另有自己的推薦與「只供查閱」的提示（#2161），
    只有輸給原牆才改推薦原牆，贏了或還沒比都不替它多推薦一組。"""
    verdict = view.verdict
    if verdict is None and view.running:
        verdict = WallVerdict(text=f"原牆還在算，{NO_ADVICE}", waiting=True)
    elif verdict is None and not view.auto_start and view.state not in (None, "same", "none", "running", "failed"):
        verdict = WallVerdict(text=f"原牆比不出來，{NO_ADVICE}")
    if origin != "run" and verdict is not None and verdict.recommend != "original":
        verdict = None
    return view.model_copy(update={"verdict": verdict})


def attempts_so_far(deps: BaselineDeps | ZoneResultDeps, baseline_id: str) -> int:
    """同一份內容、這一版物理的原牆基準開到第幾次：同內容而且紀錄的 ``physics_identity`` 是現在這一版的那幾筆，
    ``attempt`` 取最大；一筆都沒有是 0（沒記物理身分的舊紀錄、舊版物理開的都不算：物理換了要重算，重新數）。

    取最大、不只看頁面跟著走的那一筆：較舊那筆算好了（結果檔後來不見、或是舊版物理），較新那幾筆都沒算成時，
    頁面跟著較舊那筆，只看它會一直當成第一次、每次打開都再開一跑。"""
    most = 0
    for path in (deps.jobs.data_dir / "runs").glob("*.json"):
        if len(path.stem) != RUN_ID_LENGTH:
            continue
        try:
            state = deps.jobs.read_state(path.stem)
        except (OSError, ValueError):
            continue
        if same_content(state, baseline_id) and state.get("physics_identity") == deps.physics_identity:
            value = state.get("attempt")
            most = max(most, value if isinstance(value, int) and value > 0 else 1)
    return most


def auto_allowed(state: State, found: Found | None, attempts: int) -> bool:
    """頁面打開要不要自己開：還沒有、沒算成、拿不來比、舊版物理要重算，而且這一版物理開過的次數還沒到
    :data:`AUTO_ATTEMPTS`；使用者自己停掉的（紀錄是 stopped）不自己重開。"""
    if state not in ("none", "failed", "baseline_stale", "baseline_rejected"):
        return False
    if found is not None and (found.state.get("status") == "stopped" or device_failure(found) is not None):
        return False
    return attempts < AUTO_ATTEMPTS


# 計算程式在顯卡用不了時印的那一句的開頭（scheme_cli 的 FemDeviceUnavailable）；認得出來就不自己重開。
DEVICE_FAILURE_MARKS = ("顯卡不能用", "顯卡計算失敗")


def device_failure(found: Found) -> str | None:
    """這一筆是不是因為顯卡用不了而沒算成：是就回計算程式印的那一句（白話、含怎麼改用處理器），不是回 ``None``。"""
    lines = found.state.get("stderr_tail")
    if not isinstance(lines, list):
        return None
    return next((str(line) for line in reversed(lines) if str(line).startswith(DEVICE_FAILURE_MARKS)), None)


def build_zone_view(deps: ZoneResultDeps, design_path: Path, design: SchemeResult) -> ZoneResultView:
    """整份附表；任何一步拒收都照講原因，逐區表照樣出（表本身不靠基準算好）。"""
    return _build(deps, design_path, design)[0]


def _names(deps: ZoneResultDeps) -> tuple[tuple[LibraryEntry, ...], tuple[str, ...]]:
    """逐區表取名字用的材料庫（只讀）：使用者材料庫讀不進來就只比內建材料，並照講一句，不讓整頁失敗。"""
    try:
        return full_library(user_library_path(deps.data_dir)), ()
    except (OSError, ValueError, ValidationError) as exc:
        # 同 1-3 材料選單（zone_modes）的寫法：格式錯照欄位講中文，其餘照原句。
        detail = plain_error(exc) if isinstance(exc, (ValidationError, json.JSONDecodeError)) else str(exc)
        return builtin_entries(), (f"使用者材料庫讀不進來，材料名字只比內建材料：{detail}",)


def unwrap_notes(original: OriginalWalls | None, scheme: Scheme, settings: DesignSettings | None,
                 library: Sequence[LibraryEntry]) -> list[str]:
    """沒指原方案時的通則一句，再點名這一份當成沒動、其實整個換成材料庫材料的那幾區（#1128）；指了就沒有。"""
    if original is not None:
        return []
    unseen = replaced_unseen(scheme, settings, library)
    return [UNWRAP_NOTE, *((replaced_unseen_note(unseen),) if unseen else ())]


def _with_walls(deps: ZoneResultDeps, scheme: Scheme) -> Scheme:
    """六面都是整面固定阻抗、存成六個數字，又切了斜牆分區的方案：六面換成整面一區再推基準。那六面材料走計算同一條驗證拿
    （同 ``zone_modes`` 的 ``_walls``；固定阻抗只在已驗輸入出生），不在這裡自己建。修前推基準那一支只認分區清單，
    04 逐區表回 400「這一份方案沒有分區」（#2063 R1 第 6 項）。"""
    if scheme.scene.surface_zones_by_wall is not None:
        return scheme
    walls = original_walls(scheme, scheme, capabilities=deps.capabilities, directivity=deps.directivity).zones
    scene = scheme.scene.model_copy(update={"surface_zones_by_wall": dict(walls), "impedance_pa_s_per_m_by_wall": None})
    # 不重驗：方案的檢查會把六面整面固定阻抗收回六個數字；推出來的基準方案自己會重驗、存成同一種寫法。
    return scheme.model_copy(update={"scene": scene})


def _build(deps: ZoneResultDeps, design_path: Path, design: SchemeResult) -> tuple[ZoneResultView, Baseline | None]:
    """附表與它用的那一份基準（推不出來是 None）；開算只用這裡推出來的那一份。"""
    if not is_zoned(design.scheme):
        return ZoneResultView(zoned=False), None
    scheme = _with_walls(deps, design.scheme)
    library, library_notes = _names(deps)
    settings: DesignSettings | None = None
    try:
        settings = _settings(deps, scheme, design_path.stem)
        original = _original(deps, settings, scheme, design_path.stem)
        baseline = derive_baseline(scheme, original, settings=settings)
    except BaselineRefused as exc:
        try:
            unwrapped = derive_baseline(scheme, settings=settings)
        except BaselineRefused:  # 例如斜牆跟著側牆換回的那一面當不了斜牆材料：列表照拆加貼層的樣子列（審查）
            unwrapped = derive_baseline(scheme)
        rows = zone_rows(unwrapped, settings, scheme, baseline_known=False, library=library)
        text = str(exc) if isinstance(exc, _OriginalContentRefused) else f"原牆基準推不出來：{exc}"
        return ZoneResultView(zoned=True, rows=rows, notes=(PLACE_NOTE, *library_notes), state="refused",
                              state_text=text, build=build_list(unwrapped, scheme, library)), None
    notes = [PLACE_NOTE, BASELINE_LINE, *library_notes, *unwrap_notes(original, scheme, settings, library),
             *_original_moved(deps, settings, design_path.stem)]
    state, text, found = _status(deps, design, baseline)
    can_start = state in ("none", "failed", "baseline_stale", "baseline_rejected")
    attempts = attempts_so_far(deps, baseline.scheme.scheme_id)
    view = ZoneResultView(zoned=True, rows=zone_rows(baseline, settings, scheme, library=library), notes=tuple(notes),
                          state=state, build=build_list(baseline, scheme, library),
                          state_text=text, running=state == "running", can_start=can_start,
                          auto_start=auto_allowed(state, found, attempts), attempts=attempts,
                          baseline_run_id=str(found.state["run_id"]) if found is not None else None,
                          baseline_result_url=(f"/results/{found.state['run_id']}"
                                               if found is not None and found.result is not None else None))
    if state != "done" or found is None or found.path is None:
        return view, baseline
    return _compare(deps, view, design_path, found.path, attempts), baseline


def _same_original_scheme(now_bytes: bytes, kept_bytes: bytes, deps: ZoneResultDeps) -> bool | None:
    """原方案沒改但開跑快照自動補上預設低頻軸或固定斜牆材質時，語意仍為同一份原方案（#1742 審查 A12）。
    現行原方案過不了完整檢查而補不出斜牆材質時回 ``None``（比不出來），不讓整張分區附表失敗（#1742 複查 N3）。"""
    if now_bytes == kept_bytes:
        return True
    try:
        now_scheme = Scheme.model_validate_json(now_bytes)
        kept_scheme = Scheme.model_validate_json(kept_bytes)
    except ValueError:
        return False
    if now_scheme == kept_scheme:
        return True
    normalized = now_scheme
    if normalized.scene.low_frequency_axis is None and kept_scheme.scene.low_frequency_axis == LowFrequencyAxis.SEARCH_48:
        normalized = normalized.model_copy(update={"scene": normalized.scene.model_copy(
            update={"low_frequency_axis": LowFrequencyAxis.SEARCH_48})})
    try:
        normalized = pinned_corner_materials(normalized, capabilities=deps.capabilities, directivity=deps.directivity)
    except (ValueError, KeyError, RuntimeError, OSError):
        return None
    return normalized == kept_scheme


def _original_moved(deps: ZoneResultDeps, settings: DesignSettings | None, run_id: str) -> tuple[str, ...]:
    """照開算當時那一份比、而原方案現在的檔已經不一樣（改存過或刪掉）：提醒一句，比較的對象不換。"""
    kept = _snapshot(deps, run_id, ORIGINAL_SNAPSHOT)
    if kept is None or _snapshot(deps, run_id, DESIGN_SNAPSHOT) is None or settings is None or settings.original_scheme_id is None:
        return ()
    now = deps.data_dir / "schemes" / f"{settings.original_scheme_id}.json"
    try:
        same = _same_original_scheme(now.read_bytes(), kept.read_bytes(), deps)
    except OSError:
        same = False
    except (ValueError, KeyError, RuntimeError):
        same = None
    if same is True:
        return ()
    if same is None:
        return (f"原方案「{settings.original_scheme_id}」現在的檔案過不了完整檢查，比不出來有沒有改過；"
                "這裡照開算當時那一份比。",)
    return (f"原方案「{settings.original_scheme_id}」在這一跑開算之後改過或刪掉了；"
            "這裡照開算當時那一份比。要跟現在那一份比，按「用現在的程式計算完整數據」。",)


def start_baseline_alongside(deps: BaselineDeps, scheme: Scheme, design_run_id: str) -> str | None:
    """第三階段「拿去算結果頁」開設計那一跑的同時開原牆基準，結果頁一打開就有前後對照，不用再按一次、再等一場。

    兩跑同時算（各自單緒），等的時間跟只算設計那一跑差不多。推不出基準、每一區都跟原牆一樣、或同一份內容的基準已經在算
    或算好了，就不開（回 None）；那些情況照舊在結果頁看狀態，要重算時結果頁打開會自己開（``auto_start``）。
    """
    if not is_zoned(scheme):
        return None
    try:
        snapshot_inputs(deps, scheme, design_run_id)
    except OSError:
        pass  # 存不下不擋開算：重開時照現在的檔比（跟以前一樣）
    try:
        settings = _settings(deps, scheme, design_run_id)
        baseline = derive_baseline(scheme, _original(deps, settings, scheme, design_run_id), settings=settings)
    except BaselineRefused:
        return None
    if not baseline.changed:
        return None
    with deps.jobs._lock:
        if _usable_run_exists(deps, baseline):
            return None
        fields: dict[str, object] = {"display_label": f"原牆基準（{baseline.scheme.scheme_id}）",
                                     "zone_baseline_for": design_run_id, "attempt": attempts_so_far(deps, baseline.scheme.scheme_id) + 1,
                                     "physics_identity": deps.physics_identity}
        started = deps.jobs.start_snapshot(baseline.scheme.model_dump_json(), baseline.scheme.scheme_id,
                                           job_fields=fields)
        return str(started["run_id"])


def with_baseline(deps: BaselineDeps, scheme: Scheme, started: dict[str, object]) -> dict[str, object]:
    """首頁開算與「用現在的程式計算完整數據」開了設計那一跑之後同時開原牆基準（KKT 12-01：原牆自動算），回設計那一跑的狀態。
    沒開成不擋設計那一跑：結果頁打開時看到還沒有可比的那一份會自己再開（``auto_start``）。"""
    run_id = started.get("run_id")
    if isinstance(run_id, str):
        try:
            start_baseline_alongside(deps, scheme, run_id)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError):
            pass
    return started


def _usable_run_exists(deps: BaselineDeps, baseline: Baseline) -> bool:
    """同一份內容的基準計算裡，有沒有一筆還在算、或算好而且結果頁拿得來比（讀得出、方案逐欄相同、同一版物理）。

    看全部同內容的紀錄，不只最新一筆：較晚開的那筆失敗了，較早那筆還在算或已算好也算數。紀錄壞了（讀不出、缺欄位）
    就當沒有那一筆。
    """
    for path in (deps.jobs.data_dir / "runs").glob("*.json"):
        if len(path.stem) != RUN_ID_LENGTH:
            continue
        try:
            state = deps.jobs.read_state(path.stem)
            if not same_content(state, baseline.scheme.scheme_id):
                continue
            state = deps.jobs.get(path.stem)
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            continue
        if state.get("status") == "running":
            return True
        if state.get("status") == "done" and _usable_result(deps, path.stem, baseline):
            return True
    return False


def _usable_result(deps: BaselineDeps, run_id: str, baseline: Baseline) -> bool:
    try:
        result = SchemeResult.model_validate_json((deps.data_dir / "results" / f"{run_id}.json").read_bytes())
    except (ValueError, OSError):
        return False
    return (result.physics_identity == deps.physics_identity
            and result.scheme.model_copy(update={"scheme_id": baseline.scheme.scheme_id}) == baseline.scheme)


def lock_refusal(view: ZoneResultView, latest: dict[str, object] | None) -> dict[str, object] | None:
    """鎖裡最後一關：最新一筆基準計算要還是鎖外查的時候看到的那一筆（沒有就還是沒有），才准開。

    查完到拿到鎖之間有人開了新的一份（算中或已經算好），都不再開；原本那一筆壞了要重算照樣准。
    """
    if latest is not None and latest.get("status") == "running":
        return {"error": "原牆基準已經在算了", "state": "running"}
    if (None if latest is None else latest.get("run_id")) != view.baseline_run_id:
        return {"error": "原牆基準剛剛有人開了新的一份，重新整理這一頁就看得到",
                "state": None if latest is None else latest.get("status")}
    return None


class ZoneResultHandlers:
    def __init__(self, deps: ZoneResultDeps) -> None:
        self.deps = deps

    def _design(self, run_id: str) -> tuple[Path, SchemeResult | None]:
        """設計那一份；沒有分區的不必整份讀得過，回 ``None``。"""
        if len(run_id) != RUN_ID_LENGTH or any(char not in "0123456789abcdef" for char in run_id):
            raise ValueError("計算代號無效")
        path = self.deps.data_dir / "results" / f"{run_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"沒有這一份結果：{run_id}")
        try:
            design = _saved(self.deps, path)
        except ValueError:
            if not is_zoned(scheme_snapshot(path)):
                return path, None
            raise
        return path, design if is_zoned(design.scheme) else None

    def _view(self, run_id: str) -> tuple[ZoneResultView, Baseline | None]:
        path, design = self._design(run_id)
        if design is None:
            return ZoneResultView(zoned=False), None
        view, baseline = _build(self.deps, path, design)
        return with_verdict(view, design.origin.kind), baseline

    async def item(self, request: Request) -> Response:
        if await run_in_threadpool(self.deps.server_stale):
            return self.deps.stale_response()
        try:
            view, _ = await run_in_threadpool(self._view, request.path_params["run_id"])
            return JSONResponse(view.model_dump(mode="json"), headers={"Cache-Control": "no-store"})
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except (ValueError, ValidationError, json.JSONDecodeError, OSError) as exc:
            return JSONResponse({"error": f"分區附表讀不出來：{exc}"}, status_code=400)

    def _start(self, run_id: str, seen: object) -> tuple[int, dict[str, object]]:
        """重的檢查（讀回設計結果）在鎖外做；鎖裡只重查最新一筆基準計算再開：兩個人同時按，只開一份。

        只有頁面自動開這一條路（沒有按鈕）：現在不該自動開（在算、算好、沒算成已到次數、使用者停掉的）就不開；
        頁面帶來它看到的那一筆（``seen``，沒有是 None）跟現在不同，是過期的請求（另一個分頁剛開過），也不開。"""
        view, baseline = self._view(run_id)
        if not view.auto_start or baseline is None:
            return 409, {"error": view.state_text or "這一份不用算原牆基準", "state": view.state}
        if seen != view.baseline_run_id:
            return 409, {"error": "原牆剛剛有人開了新的一份，重新整理這一頁就看得到", "state": view.state}
        with self.deps.jobs._lock:
            refusal = lock_refusal(view, _latest_run(self.deps, baseline.scheme.scheme_id))
            if refusal is not None:
                return 409, refusal
            attempts = attempts_so_far(self.deps, baseline.scheme.scheme_id)  # 鎖裡再數：兩個請求交錯也不會超過次數
            if attempts >= AUTO_ATTEMPTS:
                return 409, {"error": view.state_text or "原牆已經自動開過，不再自己開", "state": view.state}
            fields: dict[str, object] = {"display_label": f"原牆基準（{baseline.scheme.scheme_id}）", "zone_baseline_for": run_id,
                                         "attempt": attempts + 1, "physics_identity": self.deps.physics_identity}
            # 參考時間照設計那一場量到的（同一套切法、同一間房；#1128：固定的 360 秒跟實際約 21 分差太多）。
            seconds = self.deps.jobs.run_seconds(run_id)
            if seconds is not None:
                fields.update(reference_seconds=seconds, reference_label="設計那一場量到的，同一套切法")
            return 200, self.deps.jobs.start_snapshot(
                baseline.scheme.model_dump_json(), baseline.scheme.scheme_id, job_fields=fields)

    async def start(self, request: Request) -> Response:
        if await run_in_threadpool(self.deps.server_stale):
            return self.deps.stale_response()
        try:
            sent: object = await request.json() if await request.body() else {}
            seen = sent.get("seen") if isinstance(sent, dict) else None
            code, body = await run_in_threadpool(self._start, request.path_params["run_id"], seen)
            return JSONResponse(body, status_code=code)
        except FileNotFoundError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except (ValueError, ValidationError, json.JSONDecodeError, OSError, RuntimeError) as exc:
            return JSONResponse({"error": f"原牆基準沒有開始：{exc}"}, status_code=400)


def zone_result_routes(deps: ZoneResultDeps) -> list[Route]:
    handlers = ZoneResultHandlers(deps)
    return [Route("/api/results/{run_id}/zones", handlers.item),
            Route("/api/results/{run_id}/zones/baseline", handlers.start, methods=["POST"])]
