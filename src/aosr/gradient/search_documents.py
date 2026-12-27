"""牆面材料梯度搜尋的兩份檔長什麼樣：``project.json``（這一次的輸入與身分）與 ``result.json``（交給終點的最後配置）。

從 ``aosr.gradient.run`` 拆出來（#1628，那一支貼著單檔行數上限）：版本代號、檔案內容的型別、資料夾名怎麼算、讀寫與各種摘要。
這裡只認資料，不跑搜尋、不開替身；各版本的來歷見 ``run`` 開頭。呼叫端照舊從 ``run`` 拿，那邊明示再匯出。

專案 v2（:class:`DirectProject`）與結果 v10／v11（#2208）是直接求解寫的；v1 與 v3～v9 是舊替身流程留下的，只准讀。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, Mount
from aosr.gradient.boundary import partition_identity, scheme_patch_keys
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.fixed_candidates import FixedCandidateCheck
from aosr.gradient.fixed_surfaces import (
    AllowedTargets, FixedSurfaces, MaxDepths, ZoneRanges, check_fixed_depth_conflicts, check_surface_left,
)
from aosr.gradient.folder_files import (
    DOCUMENTS, FOLDER_DOCUMENTS, PROJECT_FILE, RESULT_FILE, refuse_write_into, require_direct,
    require_writable_version,
)
from aosr.gradient.gpu import Device, LegacyPrecisionComparison, PrecisionComparison
from aosr.gradient.material_gradient_ledger import OLD_RULER_RERUN_TEXT, PROXY_RERUN_TEXT
from aosr.gradient.surrogate_fixed_checks import check_units_covered
from aosr.gradient.ties import Ties, checked_ties
from aosr.physics.fem_reduced import checked_axis
from aosr.physics.fem_reduced_boundary import PatchKeys, boundary_patches
from aosr.physics.fem_reduced_check import PointHex, SurrogateSpotCheck
from aosr.reporting.scheme import Scheme

PROJECT_VERSION: Final = "aosr.material_gradient_project.v1"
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
FREQUENCY_RULER: Final = "fem_reduced_holdout_frequency_db"
BAND_RULER: Final = "fem_reduced_holdout_band_db"
SCORE_RULER: Final = "fem_reduced_holdout_score"
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
_SHA256 = r"^[0-9a-f]{64}$"
Sha256 = Annotated[str, Field(pattern=_SHA256)]


class GradientProject(BaseModel):
    """``project.json``：這一次搜尋的輸入與身分。路徑一律絕對路徑；雜湊是開始時量的，接續時逐格再比。

    ``objective_settings_fingerprint`` 是梯度目標設定的指紋（#561 壬一）；加代理之前開始的資料夾沒有這一格（讀成 None，
    報告照讀），接續時一律拒收。``mount`` 是安裝方式（#990）：剛背不寫（寫出的檔逐位等於加這一格之前）、缺這一格讀成剛背。
    ``max_steps`` 是開跑時另外指定的往下走步數上限（#1073）：沒指定不寫、照設定檔；指定了，``settings_fingerprint``
    記的是套上之後的指紋，接續、終點、報告一律經 :func:`project_settings` 套回去再比。
    ``materials_path``／``materials_sha256`` 是材料快照（#1082 段 2-3a）：使用者的可最佳化材料接成家族的搜尋才寫
    （資料夾裡的 ``materials.json`` 與它整份的 SHA-256）；沒接的不寫、寫出的檔逐位等於加這兩格之前。
    ``allowed_targets`` 是每區准用清單（#1082 段 2-3b，面 → 目標，照開跑時給的面名，沒展開）；清單裡的固定材料
    每一個都有一筆 ``fixed_candidate_checks``（替身留出驗證，通過才開得了）。沒有清單兩格都不寫（逐位等於加這兩格之前）。
    使用者固定材料存在材料快照 v2 裡。``ties`` 是綁定表（#1206，成對的兩片）：空表不寫、缺這一格讀成不綁。
    ``ranges`` 是每一區自己的可調範圍（#1199，面 → 家族 → 範圍，照開跑時給的面名，沒展開）：沒有就不寫（逐位等於加這一格之前）。
    完整的換樣板設定與計算程式指紋跟著搜尋身分走（#1468 G乙）；舊資料夾缺欄仍可讀取。
    """

    model_config = _FROZEN
    format_version: Literal["aosr.material_gradient_project.v1"]
    gradient_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    scheme_path: str
    scheme_sha256: str = Field(pattern=_SHA256)
    surrogate_path: str
    surrogate_manifest_sha256: str = Field(pattern=_SHA256)
    receipt_path: str
    receipt_sha256: str = Field(pattern=_SHA256)
    presets: tuple[str | None, ...]
    purpose: str = Field(min_length=1)
    settings_path: str
    settings_fingerprint: str = Field(pattern=_SHA256)
    template_settings_fingerprint: str | None = Field(default=None, pattern=_SHA256, exclude_if=lambda value: value is None)
    program_fingerprint: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    capabilities_path: str
    physics_identity: str = Field(min_length=1)
    mesh_hash: str = Field(min_length=1)
    source_points: dict[str, PointHex]
    receiver_points: dict[str, PointHex]
    engine_commit: str | None
    started_at: str
    objective_settings_fingerprint: str | None = Field(default=None, pattern=_SHA256)
    mount: Mount = Field(default=MOUNT_RIGID, exclude_if=lambda value: value == MOUNT_RIGID)
    fixed_surfaces: FixedSurfaces = Field(default_factory=dict, exclude_if=lambda value: not value)
    max_depths: MaxDepths = Field(default_factory=dict, exclude_if=lambda value: not value)
    device: Device = Field(default="cpu", exclude_if=lambda value: value == "cpu")
    precision_check: PrecisionComparison | LegacyPrecisionComparison | None = Field(default=None, exclude_if=lambda value: value is None)
    frequency_batch: int | None = Field(default=None, gt=0, strict=True, exclude_if=lambda value: value is None)
    max_steps: int | None = Field(default=None, gt=0, strict=True, exclude_if=lambda value: value is None)
    surrogate_physics_identity: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    operators_digest: str | None = Field(default=None, pattern=_SHA256, exclude_if=lambda value: value is None)
    surrogate_spot_check: SurrogateSpotCheck | None = Field(default=None, exclude_if=lambda value: value is None)
    materials_path: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    materials_sha256: str | None = Field(default=None, pattern=_SHA256, exclude_if=lambda value: value is None)
    allowed_targets: AllowedTargets = Field(default_factory=dict, exclude_if=lambda value: not value)
    fixed_candidate_checks: tuple[FixedCandidateCheck, ...] = Field(default=(), exclude_if=lambda value: not value)
    ties: Ties = Field(default=(), exclude_if=lambda value: not value)
    ranges: ZoneRanges = Field(default_factory=dict, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _depth_not_fixed(self) -> Self:
        # 至少留一面可換：這一份只記面片數（presets 一片一個），切了斜牆分區的才可能六面外框全固定（#2026 第二棒 R1）。
        check_surface_left(self.fixed_surfaces, len(self.presets))
        check_fixed_depth_conflicts(self.fixed_surfaces, self.max_depths)
        check_units_covered(self.fixed_candidate_checks, self.allowed_targets, self.ties)
        if (self.materials_path is None) != (self.materials_sha256 is None):
            raise ValueError("材料快照的路徑與 SHA-256 要一起記（使用者材料接成家族的搜尋），或都不記")
        fields = (self.surrogate_physics_identity, self.operators_digest, self.surrogate_spot_check)
        if any(value is not None for value in fields):
            spot = self.surrogate_spot_check
            if any(value is None for value in fields) or self.surrogate_physics_identity == self.physics_identity:
                raise ValueError("沿用記錄必須完整包含替身原身分、完整模型指紋與抽查結果，且原身分不同")
            if (spot is None or not spot.passed or spot.ruler_name != FREQUENCY_RULER
                    or not all(math.isfinite(value) for value in (spot.max_db, spot.ruler_value, spot.seconds))
                    or not 0 <= spot.max_db <= spot.ruler_value or spot.seconds <= 0):
                raise ValueError("沿用抽查記錄未通過或數字、尺不合法")
            try:
                checked_axis(spot.frequencies_hz)
            except ValueError as exc:
                raise ValueError("沿用抽查頻點不合法") from exc
        return self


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


def manifest_sha256(npz_path: Path) -> str:
    """替身 manifest 記的整份摘要（manifest 自己核過才可信；呼叫端先過 :func:`load_validated_reduced`）。"""
    return manifest_sha256_of(npz_path.with_name(f"{npz_path.stem}.manifest.json").read_bytes())


def manifest_sha256_of(content: bytes) -> str:
    """:func:`manifest_sha256` 的那一格，從已經讀好的 manifest 位元組取（開跑開頭只讀一次格子時用）。"""
    document = json.loads(content.decode("utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("manifest_sha256"), str):
        raise ValueError("替身 manifest 沒有整份摘要")
    return str(document["manifest_sha256"])


def gradient_id(*, scheme_sha256: str, surrogate_manifest_sha256: str, presets: Sequence[str | None], purpose: str,
                settings_fingerprint: str, physics_identity: str, objective_settings_fingerprint: str,
                template_settings_fingerprint: str | None = None, program_fingerprint: str | None = None,
                mount: Mount = MOUNT_RIGID, fixed_surfaces: Mapping[str, str] | None = None,
                patch_keys: PatchKeys = boundary_patches(), max_depths: Mapping[str, float] | None = None,
                frequency_batch: int | None = None, device: Device = "cpu", materials_sha256: str | None = None,
                allowed_targets: Mapping[str, Sequence[str]] | None = None,
                ties: Sequence[tuple[str, str]] | None = None,
                ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None) -> str:
    """資料夾名：輸入（方案、替身、六面 preset、用途、設定、物理身分、梯度目標設定）正規化 JSON 的 SHA-256 前 32 位。

    同一組輸入一定落在同一個資料夾，兩個 ``start`` 同時跑同一組輸入會搶同一把資料夾鎖。梯度目標設定（#561 壬一：
    登記簿的代理三格與第一階段設定）算進來：只改那三格就是另一個資料夾，不會撞到加代理之前的那一個。
    安裝方式（#990）只在不是剛背時多一個 ``"mount"`` 鍵：剛背的資料夾名逐位等於加這一格之前，貼在原牆上落在另一個資料夾。
    材料快照（#1082 段 2-3a）只在使用者材料接成家族時多一個 ``"materials"`` 鍵（快照整份的 SHA-256）。
    綁定表（#1206）只在不是空的時多一個 ``"ties"`` 鍵（固定存法，``A=B`` 與 ``B=A`` 同一個名）。
    每一區的可調範圍（#1199）只在不是空的時多一個 ``"ranges"`` 鍵（整份照鍵排好再寫，面與家族的先後不影響）：
    換一份範圍就是另一個資料夾。
    """
    identity: dict[str, object] = {
        "scheme": scheme_sha256, "surrogate": surrogate_manifest_sha256, "presets": list(presets), "purpose": purpose,
        "settings": settings_fingerprint, "physics": physics_identity, "objective": objective_settings_fingerprint}
    if template_settings_fingerprint is not None:
        identity["template_settings"] = template_settings_fingerprint
    if program_fingerprint is not None:
        identity["program"] = program_fingerprint
    if mount != MOUNT_RIGID:
        identity["mount"] = mount
    if fixed_surfaces:
        identity["fixed_surfaces"] = dict(sorted(fixed_surfaces.items()))
    if max_depths:
        identity["max_depths"] = dict(sorted(max_depths.items()))
    if device == "gpu":
        identity["device"] = device
    if frequency_batch is not None:
        identity["frequency_batch"] = frequency_batch
    if materials_sha256 is not None:
        identity["materials"] = materials_sha256
    if allowed_targets:
        identity["allowed_targets"] = {face: list(targets) for face, targets in sorted(allowed_targets.items())}
    if ties:
        identity["ties"] = [list(pair) for pair in checked_ties(ties)]
    if ranges:
        identity["ranges"] = {face: {family: given.model_dump(mode="json") for family, given in families.items()}
                              for face, families in ranges.items()}
    if patches := partition_identity(patch_keys):
        identity["boundary_patches"] = patches
    content = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]


def _project_identity(project: GradientProject, scheme: Scheme) -> str:
    objective = project.objective_settings_fingerprint
    if objective is None:
        raise ValueError("沒有梯度目標設定指紋，無法重算搜尋身分")
    return gradient_id(scheme_sha256=project.scheme_sha256, surrogate_manifest_sha256=project.surrogate_manifest_sha256,
                       presets=project.presets, purpose=project.purpose, settings_fingerprint=project.settings_fingerprint,
                       physics_identity=project.physics_identity, objective_settings_fingerprint=objective, mount=project.mount,
                       template_settings_fingerprint=project.template_settings_fingerprint, program_fingerprint=project.program_fingerprint,
                       fixed_surfaces=project.fixed_surfaces, patch_keys=scheme_patch_keys(scheme), max_depths=project.max_depths,
                       frequency_batch=project.frequency_batch, device=project.device, materials_sha256=project.materials_sha256,
                       allowed_targets=project.allowed_targets, ties=project.ties, ranges=project.ranges)


def read_project(folder: Path) -> GradientProject:
    return GradientProject.model_validate_json((folder / PROJECT_FILE).read_bytes())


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

    建暫存檔之前先判權（#2208）：舊流程的資料夾一個檔都不寫；有版本的那幾種紀錄只准寫直解的版本。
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
