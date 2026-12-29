"""一次搜尋留下的檔長什麼樣：``project.json`` v2（這一次的輸入與身分）、``result.json``（選定的最後配置）與
``endpoint.json`` v7（選定規格與原牆各自的正式 04）；外加讀寫與摘要（#2208 M1 從 ``search_documents`` 與 ``endpoint_run`` 原樣搬出）。

這裡只認資料，不跑搜尋、不求解、不讀方案。直接求解寫的是專案 v2、結果 v10／v11、終點 v7；結果 v3～v9 是舊流程留下的，
只准讀。舊流程專案 v1 與終點 v6 以前的格式帶著舊替身的欄位，留在 ``search_documents`` 與 ``endpoint_run``。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aosr.config.compute_devices import Device
from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, Mount
from aosr.geometry.patch_keys import PointHex
from aosr.gradient.fixed_surfaces import (
    AllowedTargets, FixedSurfaces, MaxDepths, ZoneRanges, check_fixed_depth_conflicts, check_surface_left,
)
from aosr.gradient.folder_files import (
    DOCUMENTS, ENDPOINT_FILE, FOLDER_DOCUMENTS, LEDGER_FILE, OLD_RULER_RERUN_TEXT, PROJECT_FILE, PROXY_RERUN_TEXT, RESULT_FILE, TEMPLATES_FILE,
    refuse_write_into, require_direct, require_writable_version,
)
from aosr.gradient.formal_records import FormalComparisonIdentity, FormalScores, PressureGap
from aosr.gradient.ties import Ties

_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
_SHA256 = r"^[0-9a-f]{64}$"
# 直接求解寫的（#2208）；上面那一版與更舊的只准讀。
DIRECT_ENDPOINT_VERSION: Final = "aosr.material_gradient_endpoint.v7"
# 直接求解寫的專案與結果（#2208）；其他版本只准讀。
DIRECT_PROJECT_VERSION: Final = "aosr.material_gradient_project.v2"
DIRECT_RESULT_VERSION: Final = "aosr.material_gradient_result.v10"
DIRECT_MOUNTED_RESULT_VERSION: Final = "aosr.material_gradient_result.v11"
DIRECT_RESULT_VERSIONS: Final = (DIRECT_RESULT_VERSION, DIRECT_MOUNTED_RESULT_VERSION)
# 專案外殼仍向後相容、CPU 位元組不變；六類由目標指紋換版，舊顯卡比較另在接續閘門明拒。
RESULT_VERSION: Final = "aosr.material_gradient_result.v8"
# 六類、舊低頻尺（#2142 之前，剛背 v6、貼牆 v7）：報告准讀並標明舊尺，終點與接續不收。
OLD_RULER_RESULT_VERSION: Final = "aosr.material_gradient_result.v6"
OLD_RULER_MOUNTED_RESULT_VERSION: Final = "aosr.material_gradient_result.v7"
OLD_RULER_RESULT_VERSIONS: Final = (OLD_RULER_RESULT_VERSION, OLD_RULER_MOUNTED_RESULT_VERSION)
LOW_FREQUENCY_RESULT_VERSION: Final = "aosr.material_gradient_result.v4"
# 貼在原牆上（#990）的結果：每面帶安裝方式。剛背仍寫 RESULT_VERSION（安裝方式不改剛背的分數，位元組同加這一格之前）。
MOUNTED_RESULT_VERSION: Final = "aosr.material_gradient_result.v9"
LOW_FREQUENCY_MOUNTED_RESULT_VERSION: Final = "aosr.material_gradient_result.v5"
LEGACY_RESULT_VERSIONS: Final = (*OLD_RULER_RESULT_VERSIONS, LOW_FREQUENCY_RESULT_VERSION, LOW_FREQUENCY_MOUNTED_RESULT_VERSION, "aosr.material_gradient_result.v3")
# 上一版（梯度目標還沒有大峰代理項）：報告准讀，終點與接續不收。
LEGACY_RESULT_VERSION: Final = "aosr.material_gradient_result.v3"
_ON_WALL_VERSIONS: Final = (DIRECT_MOUNTED_RESULT_VERSION, MOUNTED_RESULT_VERSION, OLD_RULER_MOUNTED_RESULT_VERSION, LOW_FREQUENCY_MOUNTED_RESULT_VERSION)
_AXES: Final = ("low_frequency_axis_low", "low_frequency_axis_mid", "low_frequency_axis_seat")
_OLD_RULER_COMPONENTS: Final = ("own_line_ripple_rms_db", "seat_robustness_rms_db", "big_peak_proxy_db")
_CATEGORY_COMPONENTS: Final = ("timbre_cost", "listening_cost", "reflections_cost", "reverberation_cost", "matching_cost",
                               "low_frequency_cost", "objective_total", "product_total")
_SURROGATE_BUILD_FILES: Final = "aosr.gradient.surrogate_"
Sha256 = Annotated[str, Field(pattern=_SHA256)]


class StartCheck(BaseModel):
    """開跑前的試解：試了幾個頻點、最大殘差、最多修正幾步、花幾秒。沒過的不會寫出專案檔。"""

    model_config = _FROZEN
    frequencies: int = Field(ge=1, strict=True)
    max_residual: float = Field(ge=0.0)
    max_refinement_steps: int = Field(ge=0, strict=True)
    seconds: float = Field(ge=0.0)


class DirectProject(BaseModel):
    """``project.json`` v2：直接求解的一次搜尋的輸入與身分（#2208）。沒有替身、驗證收據與固定材料留出驗證那幾格。

    ``direct_model_digest`` 是固定模型的摘要，``slab_cuts`` 是每一片材料層的切面（片 → 離牆公尺，由小到大）；
    ``refinement_target``、``residual_limit`` 是這一次求解用的修正目標與殘差上限，``start_check`` 是開跑前的試解。
    其餘各格的意思同 v1；``input_version`` 是網頁開跑輸入那一版的指紋。資料夾名由 :func:`direct_gradient_id` 算。"""

    model_config = _FROZEN
    format_version: Literal["aosr.material_gradient_project.v2"]
    solver: Literal["direct"]
    gradient_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    input_version: str = Field(min_length=1)
    direct_model_digest: Sha256
    slab_cuts: dict[str, tuple[float, ...]]
    refinement_target: float = Field(gt=0.0)
    residual_limit: float = Field(gt=0.0)
    start_check: StartCheck
    scheme_path: str
    scheme_sha256: Sha256
    presets: tuple[str | None, ...] = Field(min_length=1)
    purpose: str = Field(min_length=1)
    settings_path: str
    settings_fingerprint: Sha256
    template_settings_fingerprint: Sha256
    objective_settings_fingerprint: Sha256
    program_fingerprint: str = Field(min_length=1)
    capabilities_path: str
    physics_identity: str = Field(min_length=1)
    mesh_hash: str = Field(min_length=1)
    source_points: dict[str, PointHex] = Field(min_length=1)
    receiver_points: dict[str, PointHex] = Field(min_length=1)
    boundary_patches: tuple[tuple[str, str], ...] = Field(default=(), exclude_if=lambda value: not value)
    engine_commit: str | None
    started_at: str
    mount: Mount = Field(default=MOUNT_RIGID, exclude_if=lambda value: value == MOUNT_RIGID)
    fixed_surfaces: FixedSurfaces = Field(default_factory=dict, exclude_if=lambda value: not value)
    max_depths: MaxDepths = Field(default_factory=dict, exclude_if=lambda value: not value)
    device: Device = "cpu"
    max_steps: int | None = Field(default=None, gt=0, strict=True, exclude_if=lambda value: value is None)
    materials_path: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    materials_sha256: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)
    allowed_targets: AllowedTargets = Field(default_factory=dict, exclude_if=lambda value: not value)
    ties: Ties = Field(default=(), exclude_if=lambda value: not value)
    ranges: ZoneRanges = Field(default_factory=dict, exclude_if=lambda value: not value)

    @field_validator("slab_cuts")
    @classmethod
    def _cuts(cls, value: dict[str, tuple[float, ...]]) -> dict[str, tuple[float, ...]]:
        if any(low >= high for cuts in value.values() for low, high in zip((0.0, *cuts), cuts)):
            raise ValueError("材料層的切面要大於 0、由小到大、不可重複")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_surface_left(self.fixed_surfaces, len(self.presets))
        check_fixed_depth_conflicts(self.fixed_surfaces, self.max_depths)
        if (self.materials_path is None) != (self.materials_sha256 is None):
            raise ValueError("材料快照的路徑與 SHA-256 要一起記，或都不記")
        if self.start_check.max_residual > self.residual_limit:
            raise ValueError("開跑前試解的殘差超過上限，不准開跑")
        if self.gradient_id != direct_gradient_id(self):
            raise ValueError("專案的資料夾名跟它記的輸入算出來的不同")
        return self


class StartRequest(BaseModel):
    """按下開始那一刻的全部輸入：父行程寫進還沒定名的資料夾，計算行程照它做前檢、寫 ``project.json``（#2208 M2）。

    各格的意思同 :class:`DirectProject`；``materials_path`` 是資料夾裡那份材料快照現在的位置，``model_cache`` 是固定模型的
    快取根（沒有就每次重切），``may_clean_cache`` 是那個根歸這個程式管、可以清舊的。
    ``physics_identity`` 是正式 04 會有的那一把，由命令列在它的環境（處理器＋雙精度）量好：這把連 JAX 用哪個平台都算在內，
    在顯卡上的計算行程自己量就跟 04 對不上。網頁預覽只拆設定、不開跑，不帶。"""

    model_config = _FROZEN
    format_version: Literal["aosr.material_gradient_start.v1"] = "aosr.material_gradient_start.v1"
    input_version: str = Field(min_length=1)
    scheme_path: str
    purpose: str = Field(min_length=1)
    settings_path: str
    settings_fingerprint: Sha256 | None = None
    capabilities_path: str
    engine_commit: str | None = None
    presets: tuple[str | None, ...] = Field(min_length=1)
    mount: Mount = MOUNT_RIGID
    fixed_surfaces: FixedSurfaces = Field(default_factory=dict)
    max_depths: MaxDepths = Field(default_factory=dict)
    device: Device = "cpu"
    max_steps: int | None = Field(default=None, gt=0, strict=True)
    materials_path: str | None = Field(default=None, min_length=1)
    materials_sha256: Sha256 | None = None
    allowed_targets: AllowedTargets = Field(default_factory=dict)
    ties: Ties = ()
    ranges: ZoneRanges = Field(default_factory=dict)
    model_cache: str | None = Field(default=None, min_length=1)
    may_clean_cache: bool = Field(default=False, strict=True)
    physics_identity: str | None = Field(default=None, min_length=1)


def direct_gradient_id(project: DirectProject) -> str:
    """直解搜尋的資料夾名：整份專案（扣掉名字本身、開始時刻、引擎提交、試解花的時間與檔案放哪）正規化 JSON 的 SHA-256
    前 32 位。求解方式、模型、輸入版本、切面、修正目標與殘差上限都算在內：換了任一樣就是另一個資料夾。"""
    identity = project.model_dump(mode="json", exclude={
        "gradient_id", "started_at", "engine_commit", "start_check", "scheme_path", "settings_path", "capabilities_path", "materials_path"})
    content = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]


def read_direct_project(folder: Path) -> DirectProject:
    """讀 v2 專案；舊的、混的、認不出的在讀內容之前就拒收。"""
    require_direct(folder)
    return DirectProject.model_validate_json((folder / PROJECT_FILE).read_bytes())


class SurfaceSpec(BaseModel):
    """一面的規格：面代號、preset（不貼的面 None）、棉板厚度與空腔（公尺；不貼的面都是 None、沒有空腔層的空腔是 None）、
    材料摘要（``endpoint.design_digest``：有樣板的面是換 θ 之前的樣板構造的——貼在原牆上是貼牆構造的、不貼的面是保留的
    原牆材料的；報告只要厚度與空腔時是 None）、安裝方式（只有貼在原牆上的 v5 每面記 ``on_wall``；剛背的 v4 與更舊的沒有
這一格，是 None、寫出時也不寫）。"""

    model_config = _FROZEN
    surface_id: str
    preset_id: str | None
    thickness_m: float | None
    cavity_m: float | None
    material_digest: str | None
    mount: Mount | None = Field(default=None, exclude_if=lambda value: value is None)
    fixed_material_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    extras: dict[str, float] | None = Field(default=None, exclude_if=lambda value: value is None)  # #1564 其他參數；舊家族不寫


class Components(BaseModel):
    """分項：v8／v9 是跟正式評分同一把的三項低頻尺（低段、中段、座位三軸代價，相加就是 ``low_frequency_cost``）加六類；
    舊低頻尺（v7 與更舊）是聲道平均的主位起伏、座位穩健性、大峰代理（v4 起；v3 沒有）。哪一組該有由結果檔版本核。"""

    model_config = _FROZEN
    own_line_ripple_rms_db: float | None = Field(default=None, exclude_if=lambda value: value is None)
    seat_robustness_rms_db: float | None = Field(default=None, exclude_if=lambda value: value is None)
    big_peak_proxy_db: float | None = Field(default=None, exclude_if=lambda value: value is None)
    low_frequency_axis_low: float | None = Field(default=None, exclude_if=lambda value: value is None)
    low_frequency_axis_mid: float | None = Field(default=None, exclude_if=lambda value: value is None)
    low_frequency_axis_seat: float | None = Field(default=None, exclude_if=lambda value: value is None)
    timbre_cost: float | None = Field(default=None, exclude_if=lambda value: value is None)
    listening_cost: float | None = Field(default=None, exclude_if=lambda value: value is None)
    reflections_cost: float | None = Field(default=None, exclude_if=lambda value: value is None)
    reverberation_cost: float | None = Field(default=None, exclude_if=lambda value: value is None)
    matching_cost: float | None = Field(default=None, exclude_if=lambda value: value is None)
    low_frequency_cost: float | None = Field(default=None, exclude_if=lambda value: value is None)
    objective_total: float | None = Field(default=None, exclude_if=lambda value: value is None)
    product_total: float | None = Field(default=None, exclude_if=lambda value: value is None)


class GradientResult(BaseModel):
    """``result.json``：交給終點的最後整房配置（換樣板帳本最後一列決定），與它出自哪兩本帳本（各自整份 SHA-256）。

    v3（#561 庚三）：``surfaces``／``variable_names``／``theta_hex``／``value``／``components`` 都是**最後配置**的；
    ``round_stop_reason``、``evaluations``、``rounds`` 是庚二候選確認迴圈的（求值次數照庚二帳本記的）；``stop_reason`` 是
    換樣板段的（整場的停止原因），``template_rounds``、``template_evaluations`` 是換樣板帳本記的。
    v4（#561 壬一）：``value`` 是新合分（第一階段兩分項合分＋權重 × 大峰代理），``screening_total`` 是舊合分，
    ``components`` 多了代理。v3 只准報告讀（:func:`parse_result` 的 ``legacy``），那時沒有舊合分與代理（v3 的值就是舊合分）。
    v5（#990）：貼在原牆上的搜尋寫這一版，每面多了安裝方式（``surfaces[].mount`` 都是 ``on_wall``），貼樣板的面摘要是
    貼牆構造的；剛背的搜尋照舊寫 v4（沒有安裝方式那一格就是剛背，終點照收）。v2 與更舊的檔不收。
    v8（剛背）／v9（貼在原牆上）（#2142）：低頻那一類是跟 02、04 同一把的三項低頻尺，``screening_total`` 就是低頻那一類的
    代價、``components`` 前三格換成三軸；v6／v7 是舊低頻尺，只准報告讀。
    v10（剛背）／v11（貼在原牆上）（#2208）：直接求解寫的，分項同 v8／v9，另記整場的最大殘差與最多修正幾步。
    """

    model_config = _FROZEN
    format_version: Literal["aosr.material_gradient_result.v11", "aosr.material_gradient_result.v10", "aosr.material_gradient_result.v9", "aosr.material_gradient_result.v8", "aosr.material_gradient_result.v7", "aosr.material_gradient_result.v6", "aosr.material_gradient_result.v5", "aosr.material_gradient_result.v4",
                            "aosr.material_gradient_result.v3"]
    gradient_id: str
    surfaces: tuple[SurfaceSpec, ...]
    variable_names: tuple[str, ...]
    theta_hex: tuple[str, ...]
    value: float
    screening_total: float | None = None
    components: Components
    round_stop_reason: str
    stop_reason: str
    evaluations: int = Field(ge=0, strict=True)
    rounds: int = Field(ge=1, strict=True)
    template_rounds: int = Field(ge=1, strict=True)
    template_evaluations: int = Field(ge=0, strict=True)
    ledger_sha256: str = Field(pattern=_SHA256)
    template_ledger_sha256: str = Field(pattern=_SHA256)
    max_residual: float | None = Field(default=None, ge=0.0, exclude_if=lambda value: value is None)
    max_refinement_steps: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _version_matches_content(self) -> Self:
        direct = self.format_version in DIRECT_RESULT_VERSIONS
        if any((value is not None) != direct for value in (self.max_residual, self.max_refinement_steps)):
            raise ValueError(f"{DIRECT_MOUNTED_RESULT_VERSION} 與 {DIRECT_RESULT_VERSION} 要記最大殘差與修正步數；更舊的沒有這兩格")
        current = direct or self.format_version in (RESULT_VERSION, MOUNTED_RESULT_VERSION)
        pre_proxy = self.format_version == LEGACY_RESULT_VERSION
        wanted = _AXES if current else _OLD_RULER_COMPONENTS[:2] if pre_proxy else _OLD_RULER_COMPONENTS
        present = tuple(name for name in (*_AXES, *_OLD_RULER_COMPONENTS) if getattr(self.components, name) is not None)
        if present != wanted or (self.screening_total is None) != pre_proxy:
            raise ValueError(f"{MOUNTED_RESULT_VERSION} 與 {RESULT_VERSION} 的低頻分項是三項低頻尺的三軸；更舊的是舊低頻尺的分項，"
                             f"{LEGACY_RESULT_VERSION} 沒有舊合分與大峰代理")
        expected = MOUNT_ON_WALL if self.format_version in _ON_WALL_VERSIONS else None
        if any(spec.mount != expected for spec in self.surfaces):
            raise ValueError(f"{MOUNTED_RESULT_VERSION} 每面要帶安裝方式 {MOUNT_ON_WALL}；"
                             f"{RESULT_VERSION}（剛背）與更舊的沒有這一格")
        if current or self.format_version in OLD_RULER_RESULT_VERSIONS:
            values = tuple(getattr(self.components, name) for name in _CATEGORY_COMPONENTS)
            if any(x is None for x in values) or self.components.objective_total != self.value:
                raise ValueError("六類結果缺類別或總分，或 objective_total 與 value 不同")
        return self

    @property
    def mount(self) -> Mount:
        """這份結果的安裝方式：v9（舊的 v7、v5）是貼在原牆上；v8（舊的 v6、v4、v3）沒有這一格，是剛背。"""
        return MOUNT_ON_WALL if self.format_version in _ON_WALL_VERSIONS else MOUNT_RIGID


def now_text() -> str:
    """UTC 現在時刻的 ISO 8601 文字（秒）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_result(content: bytes, *, legacy: bool = False) -> GradientResult:
    """讀 ``result.json`` 的內容：先看版本，不是這一版就拒收、訊息講明版本。v8（剛背）與 v9（貼在原牆上）都是這一版
    的正式結果。``legacy=True`` 准讀舊版；交給終點或接續時舊版一律拒收、講明是哪一種舊法要重跑（v6／v7 是舊低頻尺）。"""
    document = json.loads(content)
    version = document.get("format_version") if isinstance(document, dict) else None
    if version in OLD_RULER_RESULT_VERSIONS and not legacy:
        raise ValueError(f"{RESULT_FILE} 版本是 {version!r}，{OLD_RULER_RERUN_TEXT}")
    if version in LEGACY_RESULT_VERSIONS and not legacy:
        raise ValueError(f"{RESULT_FILE} 版本是 {version!r}（六類目標之前），{PROXY_RERUN_TEXT}；"
                         f"這一版只收 {RESULT_VERSION}（剛背）與 {MOUNTED_RESULT_VERSION}（貼在原牆上）")
    if version not in (*DIRECT_RESULT_VERSIONS, RESULT_VERSION, MOUNTED_RESULT_VERSION, *LEGACY_RESULT_VERSIONS):
        raise ValueError(f"{RESULT_FILE} 版本是 {version!r}，這一版只收 {RESULT_VERSION}（剛背）與 "
                         f"{MOUNTED_RESULT_VERSION}（貼在原牆上）；跑 resume 會從帳本重建、覆寫成這一版")
    return GradientResult.model_validate_json(content)


def write_json_atomic(path: Path, value: BaseModel) -> None:
    """同資料夾暫存檔寫完、flush 與 fsync 後換名：讀的人只會看到完整的舊檔或完整的新檔。

    建暫存檔之前先判權（#2208）：舊流程的資料夾、工作與裡面每一層都一個檔不寫；有版本的那幾種紀錄只准寫直解的版本。
    建舊替身的那個資料夾不是搜尋資料夾（它的 ``result.json`` 是另一種檔），不歸這一條管。"""
    if not str(getattr(value, "schema_version", "")).startswith(_SURROGATE_BUILD_FILES):
        kind = next((kind for kind in FOLDER_DOCUMENTS if DOCUMENTS[kind].file == path.name), None)
        if kind is not None:
            require_writable_version(kind, getattr(value, DOCUMENTS[kind].key, None))
        refuse_write_into(path.parent)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.stem}-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value.model_dump(mode="json"), ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class FormalRun(BaseModel):
    """一份正式 04：算的是哪一份方案、報告檔放哪（相對於搜尋資料夾），各自整份的 SHA-256。報告檔就是正式 04 的結果檔。

    ``key`` 是這一份的鑰匙（方案內容加哪一版 04），``scores`` 抄正式排名的結論，``reused`` 是沿用同版同內容算好的那一份、這次沒重算。"""

    model_config = _FROZEN
    scheme_file: str = Field(min_length=1)
    scheme_sha256: str = Field(pattern=_SHA256)
    report_file: str = Field(min_length=1)
    report_sha256: str = Field(pattern=_SHA256)
    key: str | None = Field(default=None, pattern=_SHA256, exclude_if=lambda value: value is None)
    scores: FormalScores | None = Field(default=None, exclude_if=lambda value: value is None)
    reused: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)


class DirectEndpointRecord(BaseModel):
    """``endpoint.json`` v7：直接求解的終點（#2208）。選定規格與原牆各有一份正式 04；分數以那兩份報告為準，這裡抄的只為了
    不必每次開報告檔。兩本帳與結果檔的摘要用來認過期，同 v6。

    ``comparison`` 是跟別份規格比之前要先對的身分；``search_total`` 是搜尋自己的總分，跟正式 04 的差只報不判；``pressure_gap`` 只有
    搜尋交得出複數聲壓時才有；``exported_scheme``／``exported_scheme_sha256`` 就是選定規格那一份方案，04 頁採用時照舊認這兩格。"""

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
    comparison: FormalComparisonIdentity | None = Field(default=None, exclude_if=lambda value: value is None)
    search_total: float | None = Field(default=None, exclude_if=lambda value: value is None)
    pressure_gap: PressureGap | None = Field(default=None, exclude_if=lambda value: value is None)
    exported_scheme: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    exported_scheme_sha256: str | None = Field(default=None, pattern=_SHA256, exclude_if=lambda value: value is None)
    seconds: float | None = Field(default=None, ge=0.0, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _two_runs(self) -> Self:
        if self.chosen.scheme_sha256 == self.original.scheme_sha256 or self.chosen.report_file == self.original.report_file:
            raise ValueError("選定規格與原牆要各是一份方案、各有一份 04 報告")
        full = (self.comparison, self.search_total, self.exported_scheme, self.exported_scheme_sha256, self.chosen.key, self.original.key,
                self.chosen.scores, self.original.scores)
        if len({value is None for value in full}) != 1:
            raise ValueError("比較身分、搜尋總分、匯出方案與兩份 04 的鑰匙、分數要一起記")
        if self.comparison is not None and self.comparison.original_key != self.original.key:
            raise ValueError("比較身分綁的原牆跟這裡的原牆 04 不是同一份")
        if self.exported_scheme is not None and (self.exported_scheme, self.exported_scheme_sha256) != (
                self.chosen.scheme_file, self.chosen.scheme_sha256):
            raise ValueError("匯出方案要就是選定規格那一份")
        return self


def read_direct_endpoint(folder: Path) -> DirectEndpointRecord:
    """讀 v7 終點；舊的、混的、認不出的在讀內容之前就拒收。"""
    require_direct(folder)
    return DirectEndpointRecord.model_validate_json((folder / ENDPOINT_FILE).read_bytes())


def endpoint_stale_reasons(folder: Path, gradient_id: str, record: DirectEndpointRecord) -> list[str]:
    """v7 終點對現在這個資料夾還算不算數：搜尋身分、兩本帳、結果檔、兩份方案與兩份 04 報告都要等於終點綁的；回對不上的那幾件。"""
    bound = [(LEDGER_FILE, record.result_ledger_sha256, "帳本檔"), (TEMPLATES_FILE, record.result_template_ledger_sha256, "換樣板帳本檔"),
             (RESULT_FILE, record.result_sha256, RESULT_FILE)]
    for run, words in ((record.chosen, "選定規格"), (record.original, "原牆")):
        bound += [(run.scheme_file, run.scheme_sha256, f"{words}的方案檔"), (run.report_file, run.report_sha256, f"{words}的 04 報告檔")]
    reasons = [] if record.gradient_id == gradient_id else [f"{ENDPOINT_FILE} 的 gradient_id 不是這次搜尋的"]
    for name, wanted, words in bound:
        try:
            if file_sha256(folder / name) != wanted:
                reasons.append(f"{words}跟終點綁的不同")
        except OSError:
            reasons.append(f"{words}讀不到")
    return reasons


def direct_finished(folder: Path, *, endpoint: bool) -> bool:
    """直解的搜尋（或它的終點）真的做完了：結果檔記的兩本帳、終點記的結果、兩份方案與兩份 04 報告，摘要全對得上。
    讀不懂、對不上都是沒做完。結果檔是兩本帳都收尾之後才寫的最後一個檔。"""
    try:
        project, result = read_direct_project(folder), read_result(folder)
        ledgers = (file_sha256(folder / LEDGER_FILE), file_sha256(folder / TEMPLATES_FILE))
        if result.gradient_id != project.gradient_id or ledgers != (result.ledger_sha256, result.template_ledger_sha256):
            return False
        return not endpoint or not endpoint_stale_reasons(folder, project.gradient_id, read_direct_endpoint(folder))
    except (OSError, ValueError):
        return False


def read_result(folder: Path, *, legacy: bool = False) -> GradientResult:
    """讀六類結果 v8（剛背）／v9（貼牆）；歷史 v4／v5 仍核帳本，``legacy`` 另准報告讀 v7／v6（舊低頻尺）與 v3。"""
    content = (folder / RESULT_FILE).read_bytes()
    document = json.loads(content)
    version = document.get("format_version") if isinstance(document, dict) else None
    return parse_result(content, legacy=legacy or version in (
        LOW_FREQUENCY_RESULT_VERSION, LOW_FREQUENCY_MOUNTED_RESULT_VERSION))
