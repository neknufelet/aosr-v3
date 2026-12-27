"""牆面材料梯度搜尋的終點接線（#561 辛三）：命令列 ``endpoint <資料夾>`` 的子行程那一段。

搜尋跑完（有 ``result.json``）之後，在雙精度子行程裡：輸入走同一道閘門（:func:`aosr.gradient.run.check_inputs`）；
``result.json`` 不只信它自己說的——從兩本帳（庚二帳本與換樣板帳本，標頭都等於這一次重建的）重建整份結果、跟檔裡整個相等才收，
用重建那份的**最後配置**與 θ（庚三：設計從結果的 ``surfaces`` 建，換過樣板的面用新家族的構造、不貼的面用方案原本的牆，
不再從 ``project.presets`` 建）；方案匯出完整模型算子，網格雜湊與物理身分要等於 ``project.json`` 記的；θ 交 ``endpoint.endpoint_check``
（替身值對完整模型值、差與上界、大峰）；基準是方案原本的六面（全部保留原牆）用完整模型解同一條軸、交同一份目標常數；
最後把終點那一套寫成完整方案檔 ``scheme-endpoint.json``，數字寫成 ``endpoint.json``（綁帳本檔、換樣板帳本檔與 ``result.json``
檔的摘要，任一變了它就過期）。兩個檔都整檔寫完再換名。不寫 ``status.json``：終點不是搜尋狀態機的一段。

六類三組數走 ``endpoint_six``：替身／完整聲壓各交同一份四路阻抗與六類 JAX 常數；完整聲壓的能量另注入正式 numpy 管線。
歷史低頻對照仍用 ``gradient_objective_from_pressures``，大峰仍用 ``endpoint.big_peaks``。要在雙精度已開的行程裡叫。

v3（#561 壬一）：梯度目標加了大峰代理項；終點報告、原牆基準與改善各自並列舊合分與新合分、代理（老闆 2026-10-30：
「第三場一定要同時列舊分數與新分數」）。v2 只准報告讀（``legacy``），終點不收 v3 之前的結果檔。
v4（#1032）：終點與原牆各加低於第三階段計分下界的觀察，改善另列；v3、v2 僅准報告讀。
#990：設計照 ``project.json`` 的安裝方式建（貼在原牆上時匯出的面是 ``MountedOnWall``，背後是方案原本那面牆）；
結果檔剛背是 v4（照舊，終點照收、讀成剛背）、貼在原牆上是 v5（每面帶安裝方式），兩種都要跟帳本重建的整份相等。
v5（#562 C）：接六類搜尋結果 v6／v7；三組數與原牆改善必填，交接頻率與截斷旗標各記一次；舊終點 v4／v3／v2 僅准報告讀。
v6（#2142）：接結果 v8／v9，搜尋跟正式評分同一把三項低頻尺，實作差六類與總分都直接相減；v5（舊低頻尺）僅准報告讀，
舊尺的結果 v6／v7 不補算終點（準用閘門也不收舊評分公式的替身收據）。舊合分、大峰代理與真大峰照舊當低頻歷史對照留著。
v7（#2208，:class:`DirectEndpointRecord`）：直接求解的終點，只記選定規格與原牆各自那一份正式 04。v6 與更舊的是舊替身
流程留下的，只准讀：舊資料夾補算終點一律在清階段檔之前就拒絕，要看 04 的走另算（:func:`rebuilt_choice`），寫在新位置。
"""
from __future__ import annotations

import json
import hashlib
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, Self, TypeVar

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aosr.config.capabilities import load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.geometry.gmsh_signals import keep_signal_handlers
from aosr.scoring.stage_one_score import stage_one_score_settings
from aosr.gradient.gpu import Device
from aosr.gradient.frequency_batch import frequency_batch_for
from aosr.physics.fem_full_batch import checked_device_workers
from aosr.gradient.fixed_surfaces import FixedSurfaces, MaxDepths, check_surface_left, expanded_ranges
from aosr.gradient.endpoint_six import EndpointSix, score_endpoint, scoring_context
from aosr.gradient.endpoint import (
    EndpointReport, EndpointResult, big_peaks, design_digest, endpoint_check, exported_scene, full_model_pressures,
    UnscoredBand, UnscoredImprovement, below_scoring_improvement, below_scoring_notes, require_audible, worst_big_peak,
)
from aosr.config.material_gradient import MaterialGradientSettings
from aosr.gradient.boundary import BoundaryKey
from aosr.gradient.material_gradient_ledger import MaterialGradientHeader, header_for
from aosr.gradient.material_gradient import SurfaceDesign, design_names
from aosr.gradient.run import (
    LEDGER_FILE, RESULT_FILE, RESULT_VERSION, MOUNTED_RESULT_VERSION, LOW_FREQUENCY_RESULT_VERSION,
    LOW_FREQUENCY_MOUNTED_RESULT_VERSION, GradientProject, GradientResult, check_inputs, designs_for, file_sha256, final_designs, now_text,
    parse_result, project_allowed, project_presets, project_settings, read_project, result_from_ledger, scene_wall_materials, search_objective_constants,
    search_objective_settings, template_header_for, write_json_atomic,
)
from aosr.materials.construction_models import SurfaceMaterial
from aosr.materials.search_library import PresetMaterial
from aosr.physics.report_surfaces import validation_content
from aosr.physics.fem_reduced import FullOperators, ReducedModel
from aosr.scoring.gradient_objective_settings import GradientObjectiveSettings
from aosr.reporting.fem_reduced_scheme import export_operators
from aosr.reporting.scheme import Scene, Scheme
from aosr.scoring.gradient_objective_jax import (
    GradientObjectiveConstants, ObjectiveReading, gradient_objective_constants, gradient_objective_from_pressures,
    objective_reading,
)

from aosr.gradient import folder_files
from aosr.gradient.folder_files import ENDPOINT_FILE as ENDPOINT_FILE, EXPORTED_SCHEME_FILE as EXPORTED_SCHEME_FILE
from aosr.gradient.folder_files import ENDPOINT_PHASE_FILE, ENDPOINT_PHASE_TEXTS, EndpointPhase, EndpointPhaseName
_T = TypeVar("_T")
ENDPOINT_VERSION: Final = "aosr.material_gradient_endpoint.v6"
# 直接求解寫的（#2208）；上面那一版與更舊的只准讀。
DIRECT_ENDPOINT_VERSION: Final = "aosr.material_gradient_endpoint.v7"
# 六類、舊低頻尺（#2142 之前）：只准報告讀並標明舊尺。
OLD_RULER_ENDPOINT_VERSION: Final = "aosr.material_gradient_endpoint.v5"
PRE_SIX_ENDPOINT_VERSION: Final = "aosr.material_gradient_endpoint.v4"
PRE_RANGE_ENDPOINT_VERSION: Final = "aosr.material_gradient_endpoint.v3"
# 上一版（梯度目標還沒有大峰代理項）：報告准讀。
LEGACY_ENDPOINT_VERSION: Final = "aosr.material_gradient_endpoint.v2"
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
_SHA256 = r"^[0-9a-f]{64}$"
EXPORT_PROOF_FILE: Final = "scheme-endpoint-written.json"


class _ExportProof(BaseModel):
    """寫匯出方案前保存預定內容摘要，供中斷後辨別原輸出與使用者修改。"""

    model_config = _FROZEN
    sha256: str = Field(pattern=_SHA256)


def export_retry_reason(folder: Path) -> str | None:
    """只認內容摘要，不憑時間或大小；舊輸出沒有寫入紀錄時也不冒險覆寫。"""
    exported = folder / EXPORTED_SCHEME_FILE
    if not exported.exists():
        return None
    try:
        proof = _ExportProof.model_validate_json((folder / EXPORT_PROOF_FILE).read_bytes())
        if file_sha256(exported) == proof.sha256:
            return None
    except (OSError, ValueError):
        pass
    return ("scheme-endpoint.json 與本程式上次寫出的內容不同，或寫入紀錄讀不到；"
            "請將 scheme-endpoint.json 改名保留後再重試終點")


def _write_export(folder: Path, exported: Scheme) -> str:
    """先記預定摘要再寫方案；核對期間有人換檔仍拒收，不替換入的檔背書。"""
    folder_files.require_direct(folder)
    reason = export_retry_reason(folder)
    if reason is not None:
        raise ValueError(reason)
    content = (json.dumps(exported.model_dump(mode="json"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    write_json_atomic(folder / EXPORT_PROOF_FILE, _ExportProof(sha256=digest))
    write_json_atomic(folder / EXPORTED_SCHEME_FILE, exported)
    return digest


class EndpointBaseline(BaseModel):
    """基準：方案原本六面（全部保留原牆）用完整模型解終點同一條軸、交同一份目標常數的值與分項、每支喇叭的大峰。

    ``full_total``／``full_components`` 是舊合分與兩分項；``full_objective_total``／``full_proxy_db`` 是新合分與大峰代理，
    ``full_interior_max_db`` 是代理夾擠的對象（內部最大殘差）（v3 起，v2 沒有、是 None）。"""

    model_config = _FROZEN
    full_total: float
    full_components: tuple[float, float]
    big_peak_db_by_speaker: dict[str, float | None]
    big_peak_db: float | None
    full_solves: int = Field(ge=1, strict=True)
    full_objective_total: float | None = None
    full_proxy_db: float | None = None
    full_interior_max_db: float | None = None
    below_scoring: UnscoredBand | None = None


class EndpointImprovement(BaseModel):
    """改善＝基準減終點（兩邊都是完整模型、同一把尺）；正數是終點比原本好（目標越小越好）。

    ``total``／``components`` 是舊合分與兩分項；``objective_total``／``proxy_db`` 是新合分與代理（v3 起）。"""

    model_config = _FROZEN
    total: float
    components: tuple[float, float]
    objective_total: float | None = None
    proxy_db: float | None = None
    below_scoring: dict[str, UnscoredImprovement] | None = None


class EndpointSeconds(BaseModel):
    """各段牆鐘秒數：匯出完整模型算子、終點重算（``endpoint_check``）、基準完整解、六類評分對照（``score_endpoint``，
    改後與原牆各重跑一次高頻報告；#1384 之前沒計，舊檔讀成 None）。"""

    model_config = _FROZEN
    export_operators: float = Field(ge=0.0)
    endpoint: float = Field(ge=0.0)
    baseline: float = Field(ge=0.0)
    six_category: float | None = Field(default=None, ge=0.0, exclude_if=lambda value: value is None)


class EndpointRecord(BaseModel):
    """``endpoint.json``：終點報告、原牆基準、改善、匯出方案檔與它的 SHA-256、各段秒數。

    ``result_ledger_sha256``、``result_template_ledger_sha256`` 抄 ``result.json`` 的 ``ledger_sha256``、``template_ledger_sha256``
    （終點已核兩者等於當時兩本帳的摘要），``result_sha256`` 是終點讀的那份 ``result.json`` 檔的摘要：報告拿現在的帳本檔、
    結果檔與搜尋身分逐件比，任一件變了就認得出這份過期。``engine_commit`` 是 ``project.json`` 記的（開始時給的那一個），終點不另量。
    v2（庚三）多了換樣板帳本摘要；v1 的檔報告當過期（要重跑 endpoint）。
    v3（#561 壬一）：報告、基準、改善都帶新合分與大峰代理（報告另帶上界 T·ln N）；v2 這幾格都沒有。
    v5 起 ``six_category`` 必須完整帶終點、原牆、改善；更舊的不准含此欄（包括空值）。
    v6（#2142）的六類分數帶低頻三軸（搜尋跟正式評分同一把尺）；v5 是舊低頻尺，沒有三軸。
    """

    model_config = _FROZEN
    format_version: Literal["aosr.material_gradient_endpoint.v6", "aosr.material_gradient_endpoint.v5", "aosr.material_gradient_endpoint.v4", "aosr.material_gradient_endpoint.v3",
                            "aosr.material_gradient_endpoint.v2"]
    gradient_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    result_ledger_sha256: str = Field(pattern=_SHA256)
    result_template_ledger_sha256: str = Field(pattern=_SHA256)
    result_sha256: str = Field(pattern=_SHA256)
    report: EndpointReport
    baseline: EndpointBaseline
    improvement: EndpointImprovement
    exported_scheme: str = Field(min_length=1)
    exported_scheme_sha256: str = Field(pattern=_SHA256)
    seconds: EndpointSeconds
    finished_at: str
    engine_commit: str | None
    six_category: EndpointSix | None = Field(default=None, exclude_if=lambda value: value is None)
    fixed_surfaces: FixedSurfaces = Field(default_factory=dict, exclude_if=lambda value: not value)
    max_depths: MaxDepths = Field(default_factory=dict, exclude_if=lambda value: not value)

    device: Device = Field(default="cpu", exclude_if=lambda value: value == "cpu")
    max_refinement_steps: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _version_matches_content(self) -> Self:
        check_surface_left(self.fixed_surfaces, [spec.surface_id for spec in self.report.surfaces])  # #2026 第二棒 R1
        proxy = self.format_version != LEGACY_ENDPOINT_VERSION
        fields = (*self.report.proxy_fields(), self.baseline.full_objective_total, self.baseline.full_proxy_db,
                  self.baseline.full_interior_max_db, self.improvement.objective_total, self.improvement.proxy_db)
        if any((value is not None) != proxy for value in fields):
            raise ValueError(f"{ENDPOINT_VERSION} 的報告、基準與改善都要帶新合分與大峰代理；"
                             f"{LEGACY_ENDPOINT_VERSION} 都沒有")
        notes = (self.report.below_scoring, self.baseline.below_scoring, self.improvement.below_scoring)
        if any((value is not None) != (self.format_version in (ENDPOINT_VERSION, OLD_RULER_ENDPOINT_VERSION, PRE_SIX_ENDPOINT_VERSION)) for value in notes):
            raise ValueError("v4 的報告、原牆與改善都要帶不計分低頻加註；v3、v2 都沒有")
        six = self.format_version in (ENDPOINT_VERSION, OLD_RULER_ENDPOINT_VERSION)
        if (self.six_category is not None) != six or not six and 'six_category' in self.model_fields_set:
            raise ValueError("v6、v5 必須帶六類終點三組數；v4、v3、v2 不准有六類終點欄位")
        if self.six_category is not None and self.six_category.same_ruler() != (self.format_version == ENDPOINT_VERSION):
            raise ValueError("v6 的六類分數必須帶低頻三軸；v5 是舊低頻尺，沒有三軸")
        if self.report.below_scoring is not None and self.baseline.below_scoring is not None:
            expected = below_scoring_improvement(self.baseline.below_scoring, self.report.below_scoring)
            if self.improvement.below_scoring != expected:
                raise ValueError("不計分低頻改善必須是原牆減終點")
            if set(self.report.below_scoring.by_speaker) != set(self.report.speaker_ids):
                raise ValueError("不計分低頻加註必須涵蓋報告每支喇叭")
        return self


def read_endpoint(folder: Path, *, legacy: bool = False) -> EndpointRecord:
    """讀 ``endpoint.json``：先看版本，不是這一版就拒收、訊息講明版本（要重跑 endpoint）；
    ``legacy=True`` 只給報告用，准讀 v5（舊低頻尺）／v4／v3／v2，舊檔不能當新版終點接續或重算的輸入。"""
    content = (folder / ENDPOINT_FILE).read_bytes()
    document = json.loads(content)
    version = document.get("format_version") if isinstance(document, dict) else None
    if version != ENDPOINT_VERSION and not (legacy and version in (OLD_RULER_ENDPOINT_VERSION, PRE_SIX_ENDPOINT_VERSION, PRE_RANGE_ENDPOINT_VERSION, LEGACY_ENDPOINT_VERSION)):
        raise ValueError(f"{ENDPOINT_FILE} 版本是 {version!r}，這一版只收 {ENDPOINT_VERSION}；舊版只准報告讀，不准接續或重算")
    return EndpointRecord.model_validate_json(content)


class FormalRun(BaseModel):
    """一份正式 04：算的是哪一份方案、報告檔放哪（相對於搜尋資料夾），各自整份的 SHA-256。"""

    model_config = _FROZEN
    scheme_file: str = Field(min_length=1)
    scheme_sha256: str = Field(pattern=_SHA256)
    report_file: str = Field(min_length=1)
    report_sha256: str = Field(pattern=_SHA256)


class DirectEndpointRecord(BaseModel):
    """``endpoint.json`` v7：直接求解的終點（#2208）。選定規格與原牆各有一份正式 04；分數看那兩份報告，這裡不另存一套。
    兩本帳與結果檔的摘要用來認過期，同 v6。"""

    model_config = _FROZEN
    format_version: Literal["aosr.material_gradient_endpoint.v7"]
    solver: Literal["direct"]
    gradient_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    result_ledger_sha256: str = Field(pattern=_SHA256)
    result_template_ledger_sha256: str = Field(pattern=_SHA256)
    result_sha256: str = Field(pattern=_SHA256)
    chosen: FormalRun
    original: FormalRun
    finished_at: str
    engine_commit: str | None
    device: Device = "cpu"

    @model_validator(mode="after")
    def _two_runs(self) -> Self:
        if self.chosen.scheme_sha256 == self.original.scheme_sha256 or self.chosen.report_file == self.original.report_file:
            raise ValueError("選定規格與原牆要各是一份方案、各有一份 04 報告")
        return self


def read_direct_endpoint(folder: Path) -> DirectEndpointRecord:
    """讀 v7 終點；舊的、混的、認不出的在讀內容之前就拒收。"""
    folder_files.require_direct(folder)
    return DirectEndpointRecord.model_validate_json((folder / ENDPOINT_FILE).read_bytes())


def read_result(folder: Path, *, legacy: bool = False) -> GradientResult:
    """讀六類結果 v8（剛背）／v9（貼牆）；歷史 v4／v5 仍核帳本，``legacy`` 另准報告讀 v7／v6（舊低頻尺）與 v3。"""
    content = (folder / RESULT_FILE).read_bytes()
    document = json.loads(content)
    version = document.get("format_version") if isinstance(document, dict) else None
    return parse_result(content, legacy=legacy or version in (
        LOW_FREQUENCY_RESULT_VERSION, LOW_FREQUENCY_MOUNTED_RESULT_VERSION))


def completed_files(folder: Path | None, *, endpoint: bool) -> bool:
    """異常離開時走正式讀檔與核帳入口；讀得過且摘要一致才把落地成果當完成，不求值。"""
    from aosr.gradient.descent_stop import rule_conflict
    from aosr.gradient.material_gradient_ledger import read_ledger
    from aosr.gradient.report import stale_reasons
    from aosr.gradient.run import TEMPLATES_FILE, ledger_closed
    from aosr.gradient.template_ledger import read_template_ledger, template_progress

    if folder is None:
        return False
    try:
        project, result = read_project(folder), read_result(folder, legacy=True)
        header, rows = read_ledger(folder / LEDGER_FILE, legacy=True)
        template, template_rows = read_template_ledger(folder / TEMPLATES_FILE, legacy=True)
        if result.gradient_id != project.gradient_id or not ledger_closed(rows) or template_progress(template_rows)[2] is None:
            return False
        if (result.ledger_sha256 != file_sha256(folder / LEDGER_FILE)
                or result.template_ledger_sha256 != file_sha256(folder / TEMPLATES_FILE)
                or template.base_ledger_sha256 != result.ledger_sha256 or template.ties != header.ties
                or rule_conflict(header, template) is not None):
            return False
        if not endpoint:
            return True
        record = read_endpoint(folder, legacy=True)
        if record.exported_scheme != EXPORTED_SCHEME_FILE:
            return False
        Scheme.model_validate_json((folder / EXPORTED_SCHEME_FILE).read_bytes())
        return not stale_reasons(folder, project, record)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def exported_scheme(scheme: Scheme, scene: Scene, gradient_id: str, *, purpose: str | None = None) -> Scheme:
    """原方案換場景、方案代號與本次評分用途；沒另給用途時沿用原方案。"""
    content = validation_content(scheme)
    if not isinstance(content, dict):
        raise TypeError("方案內容必須是欄位字典")
    return Scheme.model_validate({**content, "scene": scene, "scheme_id": f"{scheme.scheme_id}-gradient-{gradient_id[:8]}",
                                  "purpose": scheme.purpose if purpose is None else purpose})


def rebuilt_choice(folder: Path) -> Scheme:
    """舊工作另算 04 用（#2208）：只讀專案、選定結果、方案與材料快照，照選定的規格重建那一份方案；一個檔都不寫、不求值。

    結果檔要跟兩本帳現在的摘要對得上。設定或內建材料之後改過就可能重建成別的東西，所以重建出來每一面的構造摘要、
    變數名都要跟結果檔記的一樣才收；對不上就拒收，不拿現在的材料頂替。"""
    project, result = read_project(folder), read_result(folder, legacy=True)
    if result.gradient_id != project.gradient_id:
        raise ValueError(f"{RESULT_FILE} 跟搜尋的輸入紀錄不是同一次")
    if result.ledger_sha256 != file_sha256(folder / LEDGER_FILE) or result.template_ledger_sha256 != file_sha256(folder / folder_files.TEMPLATES_FILE):
        raise ValueError(f"{RESULT_FILE} 跟帳本對不上，不能照它另算")
    content = Path(project.scheme_path).read_bytes()
    if hashlib.sha256(content).hexdigest() != project.scheme_sha256:
        raise ValueError("開跑時的房間方案檔變了，不能照它另算")
    scheme = Scheme.model_validate_json(content)
    kept = scene_wall_materials(scheme, capabilities=load_capabilities(project.capabilities_path),
                                directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
    settings = project_settings(project)
    designs = final_designs([(spec.surface_id, spec.preset_id) for spec in result.surfaces], settings, kept, mount=project.mount,
                            fixed_surfaces=project.fixed_surfaces, max_depths=project.max_depths,
                            table=project_presets(project), ranges=project.ranges)
    recorded = {spec.surface_id: spec.material_digest for spec in result.surfaces}
    if design_names(designs) != result.variable_names or any(design_digest(design) != recorded[design.surface_id] for design in designs):
        raise ValueError("當時用的材料或設定後來改過，照現在的重建不出同一份選定結果")
    theta = np.asarray([float.fromhex(value) for value in result.theta_hex], dtype=np.float64)
    return exported_scheme(scheme, exported_scene(scheme.scene, designs, theta, settings), project.gradient_id, purpose=project.purpose)


def checked_result[K: BoundaryKey](folder: Path, given: GradientResult, header: MaterialGradientHeader,
                   settings: MaterialGradientSettings, kept: Mapping[K, SurfaceMaterial], *,
                   table: Sequence[PresetMaterial] | None = None,
                   allowed: Mapping[str, tuple[str, ...]] | None = None) -> GradientResult:
    """結果檔不能只信它自己說的：從兩本帳（庚二帳本標頭要等於 ``header``；換樣板帳本標頭要等於照它與現在的庚二帳本摘要
    重建的）重建整份結果，跟檔裡那份整個模型相等才收，回重建那一份；不等就拒收、列出哪幾格不同。"""
    template_header = template_header_for(header, settings, kept, base_ledger_sha256=file_sha256(folder / LEDGER_FILE),
                                          allowed=allowed, table=table)
    rebuilt = result_from_ledger(folder, settings, kept, expected_header=header, expected_template_header=template_header,
                                 legacy=given.format_version not in (RESULT_VERSION, MOUNTED_RESULT_VERSION), table=table)
    if rebuilt != given:
        actual, expected = given.model_dump(), rebuilt.model_dump()
        differing = sorted(name for name in expected if actual.get(name) != expected[name])
        raise ValueError(f"{RESULT_FILE} 跟帳本對不上（{differing} 不同）：結果檔要由帳本重建，先把搜尋跑完再跑 endpoint")
    return rebuilt


def _full_baseline(constants: GradientObjectiveConstants, pressures: NDArray[np.complex128],
                   peaks: dict[str, float | None]) -> tuple[EndpointBaseline, ObjectiveReading]:
    """原牆基準：完整模型聲壓 ``(F, 喇叭, 座位)`` 交同一份目標常數，記舊合分、兩分項、新合分、代理、內部最大殘差
    與每支喇叭的大峰；一頻一解，解的次數就是 F。

    原牆有喇叭在計分範圍內有座位收不到聲音，停在跟改後那一段同一句白話（:func:`aosr.gradient.endpoint.require_audible`，
    #1468 第三步 3b 04）。喇叭順序照 ``peaks`` 的鍵（:func:`aosr.gradient.endpoint.big_peaks` 照聲壓第二軸的喇叭順序寫）。"""
    arrays = gradient_objective_from_pressures(constants, jnp.asarray(pressures))
    require_audible(arrays, tuple(peaks), "原牆")
    base = objective_reading(arrays)
    baseline = EndpointBaseline(
        full_total=base.screening_total, full_components=(base.components[0], base.components[1]),
        big_peak_db_by_speaker=peaks, big_peak_db=worst_big_peak(peaks), full_solves=int(pressures.shape[0]),
        full_objective_total=base.objective_total, full_proxy_db=base.components[2],
        full_interior_max_db=float(arrays.interior_max_residual_db))
    return baseline, base


def _improvement(baseline: EndpointBaseline, report: EndpointReport, base: ObjectiveReading) -> EndpointImprovement:
    """同一把尺下基準減終點；數值與 CPU 既有順序相同。"""
    if report.full_objective_total is None or report.full_proxy_db is None:
        raise ValueError("終點報告沒有新合分或大峰代理")
    return EndpointImprovement(
        total=baseline.full_total - report.full_total,
        components=(baseline.full_components[0] - report.full_components[0],
                    baseline.full_components[1] - report.full_components[1]),
        objective_total=base.objective_total - report.full_objective_total,
        proxy_db=base.components[2] - report.full_proxy_db,
        below_scoring=(None if baseline.below_scoring is None or report.below_scoring is None
                       else below_scoring_improvement(baseline.below_scoring, report.below_scoring)))


def _annotate_endpoint(checked: EndpointResult, baseline: EndpointBaseline, pressures: NDArray[np.complex128],
                       model: ReducedModel, scheme: Scheme, objective: GradientObjectiveSettings,
                       ) -> tuple[EndpointReport, EndpointBaseline]:
    """把兩份已算好的完整聲壓各交純加註函式一次，不再解模型。"""
    axis_id = scheme.scene.low_frequency_axis
    if axis_id is None:
        raise ValueError("終點加註需要方案宣告的低頻軸")
    axis = tuple(float(value) for value in model.frequencies_hz)
    original = stage_one_score_settings(load_quality_targets(config_path("quality_targets.toml")), objective.stage_one.purpose)
    def notes(values: NDArray[np.complex128]) -> UnscoredBand:
        return below_scoring_notes(values, speaker_ids=model.source_names, receiver_set=scheme.receiver_set,
                                   frequencies_hz=axis, low_frequency_axis=axis_id,
                                   stage_one_range_hz=original.scored_range_hz,
                                   stage_three_lower_hz=objective.stage_one.scored_range_hz[0])
    report = checked.report.model_copy(update={"below_scoring": notes(checked.full_pressure)})
    baseline = baseline.model_copy(update={"below_scoring": notes(pressures)})
    return report, baseline


def check_operators_digest(project: GradientProject, operators: FullOperators) -> None:
    """沿用搜尋到終點時，用已匯出的完整算子再核開始時的指紋。"""
    from aosr.physics.fem_reduced import operators_digest

    if project.operators_digest is not None and operators_digest(operators) != project.operators_digest:
        raise ValueError("完整模型指紋跟開始時不同，拒收")


def _baseline_for[K: BoundaryKey](scheme: Scheme, model: ReducedModel, objective: GradientObjectiveSettings,
        operators: FullOperators, kept: Mapping[K, SurfaceMaterial], *, workers: int, device: Device,
        refinement_steps: list[int]) -> tuple[NDArray[np.complex128], EndpointBaseline, ObjectiveReading]:
    """原牆完整解一次，同一份聲壓供歷史低頻對照與六類三組數。"""
    _require_low_frequency_axis(scheme)
    if scheme.scene.low_frequency_axis is None:
        raise ValueError("方案沒有低頻軸")
    air, ranges = construction_environment(density_kg_m3=model.density_kg_m3, sound_speed_m_s=model.sound_speed_m_s)
    axis = tuple(float(value) for value in model.frequencies_hz)
    pressures = full_model_pressures(operators, kept, axis, air=air, ranges=ranges,
        max_relative_residual=model.ledger.settings.full_solve_max_relative_residual,
        workers=workers, device=device, refinement_steps=refinement_steps)
    constants = gradient_objective_constants(axis, objective, scheme.receiver_set, len(model.source_names),
                                            frequency_axis=scheme.scene.low_frequency_axis)
    peaks = big_peaks(pressures, speaker_ids=model.source_names, receiver_set=scheme.receiver_set,
        frequencies_hz=axis, low_frequency_axis=scheme.scene.low_frequency_axis, scoring_range_hz=objective.stage_one.scored_range_hz)
    baseline, reading = _full_baseline(constants, pressures, peaks)
    return pressures, baseline, reading


def _endpoint_for(project: GradientProject, scheme: Scheme, model: ReducedModel, settings: MaterialGradientSettings,
        designs: tuple[SurfaceDesign, ...], theta: NDArray[np.float64], operators: FullOperators, *,
        workers: int, device: Device, refinement_steps: list[int]) -> EndpointResult:
    """沿用既有終點聲壓與低頻診斷入口；這一套完整解同時供六類評分。"""
    _require_low_frequency_axis(scheme)
    if scheme.scene.low_frequency_axis is None:
        raise ValueError("方案沒有低頻軸")
    air, ranges = construction_environment(density_kg_m3=scheme.scene.density_kg_m3,
                                           sound_speed_m_s=scheme.scene.sound_speed_m_s)
    return endpoint_check(operators, designs, theta, model=model, objective_settings=search_objective_settings(project.purpose),
        receiver_set=scheme.receiver_set, low_frequency_axis=scheme.scene.low_frequency_axis,
        presets=project_presets(project), settings=settings, air=air, ranges=ranges,
        workers=workers, frequency_batch=frequency_batch_for(project.frequency_batch, model, single_precision=False),
        device=device, refinement_steps=refinement_steps)


def _ordered_operators(operators: FullOperators, model: ReducedModel) -> FullOperators:
    """指紋核對後才按替身聲源／座位序重排，不改任何矩陣或向量值。"""
    if set(operators.sources) != set(model.source_names) or set(operators.receivers) != set(model.receiver_names):
        raise ValueError('完整算子的聲源或座位名稱與替身不同')
    return replace(operators, sources={name: operators.sources[name] for name in model.source_names},
                   receivers={name: operators.receivers[name] for name in model.receiver_names})


def _require_low_frequency_axis(scheme: Scheme) -> None:
    if scheme.scene.low_frequency_axis is None:
        raise ValueError('方案場景沒有 low_frequency_axis（低頻軸），終點量大峰要它，拒收')


def _enter_phase(folder: Path, phase: EndpointPhaseName) -> float:
    """換寫 ``endpoint-phase.json``、印「開始」那行（網頁「終點計算中」接這一段的字，#1384）；回這一段的起點。

    寫檔與印字在取起點之前，不算進任何一段（跟改前的計時起點一致）。"""
    write_json_atomic(folder / ENDPOINT_PHASE_FILE, EndpointPhase(phase=phase, started_at=now_text()))
    sys.stderr.write(f"終點：開始{ENDPOINT_PHASE_TEXTS[phase]}\n")
    sys.stderr.flush()
    return time.perf_counter()


def _leave_phase(phase: EndpointPhaseName, start: float) -> float:
    """這一段算完當場結算：印的秒數就是回去存進 ``endpoint.json`` 的那個數（兩段之間的準備工作不算進去）。"""
    seconds = time.perf_counter() - start
    sys.stderr.write(f"終點：{ENDPOINT_PHASE_TEXTS[phase]}做完，{seconds:.1f} 秒\n")
    sys.stderr.flush()
    return seconds


@contextmanager
def _refusal_drops_phase(folder: Path) -> Iterator[None]:
    """匯出完整算子到核完結果檔這一段拒收（身分、摘要對不上、結果檔跟帳本對不上）時，收掉這一跑剛寫的段落檔：
    開跑已先清掉上一跑的段落檔，拒收的終點不在資料夾多留任何檔（#1922）。網頁只在「終點計算中」才讀段落檔。"""
    try:
        yield
    except ValueError:
        (folder / ENDPOINT_PHASE_FILE).unlink(missing_ok=True)
        raise


def _timed(folder: Path, phase: EndpointPhaseName, compute: Callable[[], _T]) -> tuple[_T, float]:
    """一段算完：進段（寫段落檔、印開始）、算、當場結算秒數（印做完）；回 (結果, 秒數)。"""
    start = _enter_phase(folder, phase)
    value = compute()
    return value, _leave_phase(phase, start)


def _endpoint_inputs(folder: Path, workers: int, device: Device) -> tuple[
        GradientProject, Scheme, ReducedModel, MaterialGradientSettings, str]:
    """先核輸入；上次匯出內容未變可重試，改過或沒有寫入證據則保留並交代解法。"""
    checked_device_workers(device, workers)
    folder_files.require_direct(folder)
    if (folder / ENDPOINT_FILE).exists():
        raise ValueError("已有 endpoint.json；要重算先把舊檔移走")
    reason = export_retry_reason(folder)
    if reason is not None:
        raise ValueError(reason)
    (folder / ENDPOINT_PHASE_FILE).unlink(missing_ok=True)  # 上一次終點留下的段落不准在這一跑開頭被網頁讀到
    project = read_project(folder)
    if not (folder / RESULT_FILE).exists():
        raise ValueError(f"資料夾 {folder} 沒有 {RESULT_FILE}：先把搜尋跑完（start 或 resume）再跑 endpoint")
    result = read_result(folder)
    legacy_result = result.format_version in (LOW_FREQUENCY_RESULT_VERSION, LOW_FREQUENCY_MOUNTED_RESULT_VERSION)
    scheme, model, settings = check_inputs(project, allow_legacy_objective=True,
                                           recheck_coverage="current_objective" if legacy_result else True)
    result_sha256 = file_sha256(folder / RESULT_FILE)
    _require_low_frequency_axis(scheme)
    return project, scheme, model, settings, result_sha256


def run_endpoint(folder: Path, *, workers: int = 1, device: Device = "cpu") -> EndpointRecord:
    """計算或重試終點；低頻結果 v4/v5 也算六類、寫 endpoint v6，既有終點或改過的匯出方案不覆寫。

    每區可調範圍同開跑：起跑與終點設計照 project.ranges 收窄，帳本標頭給展開到面片的範圍。"""
    project, scheme, model, settings, result_sha256 = _endpoint_inputs(folder, workers, device)
    refinement_steps: list[int] = []
    given = read_result(folder)
    current = given.format_version in (RESULT_VERSION, MOUNTED_RESULT_VERSION)
    capabilities = load_capabilities(project.capabilities_path)
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    kept = scene_wall_materials(scheme, capabilities=capabilities, directivity=directivity)
    with _refusal_drops_phase(folder):
        start = _enter_phase(folder, "export")
        with keep_signal_handlers():
            operators = export_operators(scheme, capabilities=capabilities, directivity=directivity)
        export_seconds = _leave_phase("export", start)
        if operators.mesh_hash != project.mesh_hash or operators.physics_identity != project.physics_identity:
            raise ValueError("方案匯出的完整模型跟開始時記的網格雜湊或物理身分不同，拒收")
        check_operators_digest(project, operators)
        operators = _ordered_operators(operators, model)
        context = scoring_context(scheme, model, project.purpose, capabilities=capabilities, directivity=directivity,
                                   capabilities_path=Path(project.capabilities_path), engine_commit=project.engine_commit)
        table = project_presets(project)
        initial = designs_for(project.presets, settings, kept=kept, mount=project.mount,
                              fixed_surfaces=project.fixed_surfaces, max_depths=project.max_depths, table=table, ranges=project.ranges)
        result = checked_result(folder, given, header_for(model, initial, settings,
            objective_constants=context.constants if current else search_objective_constants(project, scheme, model),
            ties=project.ties, ranges=expanded_ranges(project.ranges, tuple(design.surface_id for design in initial)), table=table,
            program_fingerprint=project.program_fingerprint),
            settings, kept,
            table=table, allowed=project_allowed(project, tuple(design.surface_id for design in initial)))
    designs = final_designs([(spec.surface_id, spec.preset_id) for spec in result.surfaces], settings, kept,
                            mount=project.mount, fixed_surfaces=project.fixed_surfaces, max_depths=project.max_depths,
                            table=table, ranges=project.ranges)
    theta = np.asarray([float.fromhex(value) for value in result.theta_hex], dtype=np.float64)
    objective = search_objective_settings(project.purpose)
    checked, endpoint_seconds = _timed(folder, "endpoint", lambda: _endpoint_for(project, scheme, model, settings, designs, theta,
        operators, workers=workers, device=device, refinement_steps=refinement_steps))
    (pressures, baseline, base), baseline_seconds = _timed(folder, "baseline", lambda: _baseline_for(scheme, model, objective,
        operators, kept, workers=workers, device=device, refinement_steps=refinement_steps))
    report, baseline = _annotate_endpoint(checked, baseline, pressures, model, scheme, objective)
    improvement = _improvement(baseline, report, base)
    exported = exported_scheme(scheme, exported_scene(scheme.scene, designs, theta, settings), project.gradient_id,
                               purpose=project.purpose)
    original_designs = designs_for((None,) * len(initial), settings, kept=kept, table=table)
    six, six_seconds = _timed(folder, "six_category", lambda: score_endpoint(context, model, designs,
        np.asarray(report.exported_theta), checked.full_pressure, checked.reduced_pressure, original_designs, pressures, exported))
    # 摘要只替本次算出的內容背書；寫出後檔案被換掉時，由讀取端核摘要判過期。
    exported_sha256 = _write_export(folder, exported)
    record = EndpointRecord(
        device=device, max_refinement_steps=max(refinement_steps) if device == "gpu" else None,
        format_version=ENDPOINT_VERSION, gradient_id=project.gradient_id, result_ledger_sha256=result.ledger_sha256,
        result_template_ledger_sha256=result.template_ledger_sha256, result_sha256=result_sha256,
        report=report, baseline=baseline, six_category=six,
        improvement=improvement,
        exported_scheme=EXPORTED_SCHEME_FILE,
        exported_scheme_sha256=exported_sha256,
        seconds=EndpointSeconds(export_operators=export_seconds, endpoint=endpoint_seconds, baseline=baseline_seconds,
                                six_category=six_seconds),
        finished_at=now_text(), engine_commit=project.engine_commit, fixed_surfaces=project.fixed_surfaces, max_depths=project.max_depths)
    write_json_atomic(folder / ENDPOINT_FILE, record)
    return record
