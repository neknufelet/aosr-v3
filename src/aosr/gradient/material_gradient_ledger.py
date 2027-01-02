"""牆面材料梯度搜尋的步驟帳本（#561）：JSONL，第一列標頭、之後每列一步。

手法照 ``src/aosr/search/ledger.py``（θ 存 float.hex 保存每一位、每列寫完 flush 與 fsync、讀回逐列驗型別），
但列型別是自己的，不套用擺位搜尋帳本的 V1／V2。標頭固定替身身分（輸入雜湊、網格雜湊、物理身分）、
每面的 preset、變數名順序與設定指紋；讀回時順序、θ 長度、停止原因的位置都要對，
給了預期標頭就逐格比，對不上一律拒收。

v2（庚二）：前段照舊是連續下降、取規格、重調（``descent``、``snap``、``retune``），之後是候選確認迴圈一輪一輪：
每一輪「基準重調（``baseline_retune``）→ 每個候選一列跳點（``candidate_jump``）接它的重調（``candidate_retune``）
→ 一列決定（``round_decision``）」；一個候選都沒有的輪只有決定那一列。每段下降的最後一列帶停止原因、
最後一次試的步長與這段求值次數；整場最後一列（決定列）帶迴圈的停止原因。v1 檔一律拒收、不做相容。

v3：標頭多一格評分常數指紋（``objective_fingerprint``）。目標函式吃的計分頻帶、權重、座位與喇叭索引、
頻率軸（:class:`StageOneObjectiveConstants`）改了，替身與搜尋設定都一樣也不准接續舊帳本；v2 標頭少這一格，一律拒收。

v4（#561 辛三）：標頭多一格 ``kept_digests``（不貼的面 → 保留的原牆材料摘要，``export_materials.design_digest``）。
preset 寫 none 的面從「剛性」改成「保留方案原本的牆」，方案檔位元組沒變、物理身分也沒變，舊語意的 v3 帳本只靠版本擋：
一律拒收、要重跑；原牆材料換了（同一方案、同一組 preset）標頭就不同，接續拒收。

v5（#561 壬一，老闆 2026-10-30 拍 B）：梯度目標加了大峰的平滑代理項。每列的 ``value`` 是新合分（梯度沿它走），
另帶 ``screening_total``（舊合分＝第一階段兩分項合分，原尺不動）與三分項 ``components``（主位起伏、座位穩健性、
代理）；評分常數指紋改雜湊 :class:`GradientObjectiveConstants`（多了內部點與代理的溫度、權重、較差參考）。
v4 帳本接續一律拒收（訊息講明梯度目標加了大峰代理項、要重跑）；只有報告（``legacy=True``）准讀 v4，
那時每列只有兩分項、沒有舊合分（v4 的值就是舊合分）。

v7（#2142，Florian 2026-12-24「改成一樣」）：低頻那一類換成跟正式評分同一把的三項低頻尺，J 不再含大峰代理。每列還是十一格，
前三格改成那把尺的三軸（超低頻、中低頻、座位），``screening_total`` 是三軸相加、等於低頻那一類的代價，J 與 product 同一個值；
標頭的分數常數換成三軸權重加六類權重。v6（六類、舊低頻尺）只准報告讀（``legacy=True``），接續拒收：新舊兩把尺的分數不能比。

#990（版本不升）：標頭多一格安裝方式 ``mount``（每次搜尋一個值）。剛背不寫這一格（寫出的標頭逐位等於加這一格之前），
缺這一格讀成剛背，所以舊帳本照舊接續；貼在原牆上寫 ``on_wall``，``kept_digests`` 另收貼樣板那幾面的原牆摘要
（六面都綁），安裝方式或任一面原牆換了標頭就不同、接續拒收。

#1795（版本不升）：每一列多一格 ``matching_floor_breached``（那一點的最差聲道差有沒有超過硬底線），決定另記重調後的基準與每個
候選各自的旗標，讀回時照同一條規則（``matching_floor.accepted_index``）重算接受了誰。沒有旗標的不寫、缺這一格讀成 None＝沒記：
舊帳本照舊規則讀得回，報告明講沒記，不當成沒超線。

#2146（版本不升、寫的內容不變）：同一點記了兩列的（例如取規格列與重調首列），讀回時分數與旗標要一樣（:func:`check_same_point`）。

#2176（版本不升）：標頭多兩格，單步改善早停的門檻 ``retune_improvement_stop`` 與重調步數上限 ``retune_max_steps``，成對、只收真正的
數值；重調段的停止原因多「單步改善早停」。讀回時照帳本自己記的值與步數逐步重算（:func:`check_retune_stops`），「單步改善早停」與
「步數到上限」互換、該停沒停都拒收。沒有這條規則的兩格都不寫、缺了讀成沒有：舊帳本照讀，接續由設定指紋擋。

v8（#2208）：直接求解寫的帳本。標頭多記求解方式、模型摘要、輸入版本與殘差上限，``input_hash`` 由前三樣算出來
（:func:`direct_input_hash`）；每一列多記那一次求值的最大殘差與修正步數。分數的形狀同 v7。v4～v7 是舊替身流程留下的：
只准讀，建檔、接續、截尾與補修尾行一律在動檔案之前就拒絕（:func:`require_writable_version`）。

#2217（版本不升）：連續下降每走完一步就寫一列，那幾列多一格 ``walk``（那一步的偏導與累計求值次數，:class:`DescentWalk`），停了再開
從最後一列接著走、前面的不重算。整段走完時 :func:`close_descent` 把這一段換成收好的樣子——停止原因寫進最後一列、``walk`` 全部拿掉，
所以收好的帳本跟加這一格之前一樣。沒有這一格的半段（舊程式斷電留下的）照舊讀得回，接續時那一段從起點重走。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import BinaryIO, Final, Literal, NamedTuple, Protocol, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aosr.config.material_gradient import MOUNT_ON_WALL, MOUNT_RIGID, MaterialGradientSettings, Mount
from aosr.geometry.patch_keys import PatchKeys, checked_patch_keys, design_patch_keys, partition_identity
from aosr.scoring.gradient_objective_jax import GradientObjectiveConstants
from aosr.scoring.six_category_jax import PLAN_ONLY_FIELDS, SixCategoryConstants

from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.folder_files import DIRECT_SOLVER, refuse_write_into, require_direct, require_writable_version
from aosr.gradient.folder_files import OLD_RULER_RERUN_TEXT as OLD_RULER_RERUN_TEXT, PROXY_RERUN_TEXT as PROXY_RERUN_TEXT
from aosr.gradient.fixed_surfaces import FixedSurfaces, MaxDepths, ZoneRanges, check_surface_left
from aosr.gradient.descent_stop import RETUNE_PHASES, STOP_REASONS, STOP_SMALL_GAIN, RuleSteps, RuleStop, check_retune_stops, check_rule_pair, refuse_null_rule, retune_rule
from aosr.gradient.matching_floor import accepted_index, check_decision_flags, check_flags_recorded
from aosr.gradient.ties import TieBroken, Ties, check_ties_in_surfaces
from aosr.gradient.descent import (
    LOOP_STOP_MAX_EVALUATIONS, LOOP_STOP_MAX_ROUNDS, LOOP_STOP_NO_CANDIDATES, LOOP_STOP_NO_IMPROVEMENT,
    LOOP_STOP_REASONS, Components, DescentProgress, DescentResult, DescentStep, SnapResult, SolveNote, SurfaceDesign, design_names,
)
from aosr.gradient.export_materials import design_digest, material_digest
from aosr.gradient.extra_depth import DepthSpan, InterfaceSlopes, KinkedGradient, checked_kinks
from aosr.gradient.surface_design import designs_mount
from aosr.materials.scattering import MaterialScattering


# 評分常數裡跟著 JAX 裝置變最後一位的欄（非長方形房間斜牆的固定材料；#1403 第四刀 e3 審查）。
DEVICE_DEPENDENT_FIELDS: Final = ("fixed_normal", "fixed_early", "fixed_late_alpha")
# 評分常數裡刻意不進指紋的欄：斜牆照哪一面繼承散射，由方案檔雜湊與標頭 ``scattering_digests`` 守（審查 M1，見 objective_fingerprint）。
FINGERPRINT_SKIPPED_FIELDS: Final = ("fixed_scattering_source",)
LEDGER_VERSION: Final = "aosr.material_gradient_ledger.v7"
# 直接求解寫的（#2208）；上面那一版與更舊的都是舊替身流程，只准讀。
DIRECT_LEDGER_VERSION: Final = "aosr.material_gradient_ledger.v8"
# 六類、舊低頻尺（低頻兩分項加大峰代理，#2142 之前）：唯讀，接續與寫入拒收。
OLD_RULER_LEDGER_VERSION: Final = "aosr.material_gradient_ledger.v6"
# 六類之前的低頻版（已有大峰代理項）：唯讀，接續與寫入拒收。
LEGACY_LEDGER_VERSION: Final = "aosr.material_gradient_ledger.v5"
PRE_PROXY_LEDGER_VERSION: Final = "aosr.material_gradient_ledger.v4"
LEGACY_LEDGER_VERSIONS: Final = (OLD_RULER_LEDGER_VERSION, LEGACY_LEDGER_VERSION, PRE_PROXY_LEDGER_VERSION)
_V2_VERSION: Final = "aosr.material_gradient_ledger.v2"
# 接續碰到上一版帳本、或標頭的評分常數指紋不同時，訊息要講明的那一句（另外兩句在 folder_files，結果檔也用）。
SCORED_RANGE_RERUN_TEXT: Final = "第三階段計分範圍改了（#1032），舊範圍資料夾要重新開始搜尋"
CONSTANTS_RERUN_TEXT: Final = (
    "評分常數指紋不同：方案、品質目標或設定變了，程式更新改了評分常數（例如殘響加了排名資格），"
    "或這台機器的指令集／處理器釘選跟寫帳本那台不同；要在同一台、同一環境、同一版程式接續，或重新開始")
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
Phase = Literal["descent", "snap", "retune", "baseline_retune", "candidate_jump", "candidate_retune", "round_decision"]
SegmentPhase = Literal["descent", "retune", "baseline_retune", "candidate_retune"]
_PRE_LOOP_ORDER: Final[dict[str, int]] = {"descent": 0, "snap": 1, "retune": 2}
_SEGMENT_PHASES: Final = frozenset(("descent", "retune", "baseline_retune", "candidate_retune"))
_ROUND_PHASES: Final = frozenset(("baseline_retune", "candidate_jump", "candidate_retune", "round_decision"))
_CANDIDATE_ID: Final = re.compile(r"^(?P<surface>.+):(?P<direction>thinner|thicker)$")
# 讀回帳本時重算兩個分數恆等式的容差：編譯後的新合分、舊合分跟 Python 浮點照同一組常數重算，差在幾個末位內
# （加法與乘除的次序、XLA 可合成融合乘加）。尺是那一格本身的這麼多個末位（``np.spacing``）；考卷用同一個數。
SCORE_IDENTITY_ULPS: Final = 4


def direct_input_hash(*, solver: str, model_digest: str, input_version: str) -> str:
    """直解帳本的 ``input_hash``：求解方式、模型摘要、輸入版本三樣一起算；任一樣換了就接不上。"""
    content = json.dumps({"input": input_version, "model": model_digest, "solver": solver}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class DirectSolve(BaseModel):
    """兩本帳標頭共用：直解的求解方式、模型摘要、輸入版本與殘差上限。直解的帳本四格都要有，舊帳本一格都不准有。"""

    model_config = _FROZEN
    solver: Literal["direct"] | None = Field(default=None, exclude_if=lambda value: value is None)
    direct_model_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None)
    input_version: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    residual_limit: float | None = Field(default=None, gt=0.0, exclude_if=lambda value: value is None)

    def check_direct(self, direct: bool, input_hash: str, program_fingerprint: str | None) -> None:
        """照標頭版本核這四格的有無，並重算 ``input_hash``。"""
        model, version = self.direct_model_digest, self.input_version
        if not direct:
            if any(item is not None for item in (self.solver, model, version, self.residual_limit)):
                raise ValueError("舊版帳本的標頭不可帶直接求解的格子")
            return
        if self.solver != DIRECT_SOLVER or model is None or version is None or self.residual_limit is None or program_fingerprint is None:
            raise ValueError("直接求解的帳本標頭要記求解方式、模型摘要、輸入版本、殘差上限與程式指紋")
        if input_hash != direct_input_hash(solver=self.solver, model_digest=model, input_version=version):
            raise ValueError("直接求解的帳本標頭：input_hash 不是由求解方式、模型摘要與輸入版本算出來的")


class SolvedRow(BaseModel):
    """兩本帳的列共用：那一次求值的最大殘差與修正步數；直解的列兩格都要有，舊帳本沒有。"""

    model_config = _FROZEN
    max_residual: float | None = Field(default=None, ge=0.0, exclude_if=lambda value: value is None)
    refinement_steps: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda value: value is None)

    def solve_note(self) -> SolveNote | None:
        """這一列記的殘差與修正步數；接續時從帳本讀回那一點，跟當時一樣帶著它。"""
        if self.max_residual is None or self.refinement_steps is None:
            return None
        return SolveNote(self.max_residual, self.refinement_steps)


def solved_fields(note: SolveNote | None) -> dict[str, object]:
    """寫列時的兩格；不是直接求解的沒有，列的位元組照舊。"""
    return {} if note is None else note._asdict()


def check_solved_rows(residual_limit: float | None, rows: Sequence[SolvedRow], where: str) -> None:
    """標頭有殘差上限（直解）的，每一列都要記殘差與修正步數、殘差不可超過上限；沒有的（舊帳本）每一列都不准記。"""
    for index, row in enumerate(rows):
        if residual_limit is None:
            if row.max_residual is not None or row.refinement_steps is not None:
                raise ValueError(f"{where}第 {index} 列：舊版帳本不可帶殘差與修正步數")
        elif row.max_residual is None or row.refinement_steps is None:
            raise ValueError(f"{where}第 {index} 列沒記最大殘差或修正步數")
        elif row.max_residual > residual_limit:
            raise ValueError(f"{where}第 {index} 列的最大殘差 {row.max_residual:g} 超過上限 {residual_limit:g}，那一次沒解好，不准記成分數")


class ScoreConstants(BaseModel):
    """帳本標頭記的分數常數。從這一次的目標常數抄（:func:`score_constants`），不從登記簿再讀一次；讀回時逐列重算恆等式。

    這一版（v7，#2142）是低頻三軸的權重與六類權重。v6 與更舊的低頻是舊尺：第一階段兩分項（主位起伏、座位穩健性）的權重與
    較差參考、大峰代理的權重、較差參考與溫度（v6 另有六類權重）。兩種形狀恰好一種，舊檔寫法一個字都沒動。"""

    model_config = _FROZEN
    component_weights: tuple[float, float] | None = Field(default=None, exclude_if=lambda value: value is None)
    worse_references: tuple[float, float] | None = Field(default=None, exclude_if=lambda value: value is None)
    proxy_weight: float | None = Field(default=None, ge=0.0, exclude_if=lambda value: value is None)
    proxy_worse_reference: float | None = Field(default=None, gt=0.0, exclude_if=lambda value: value is None)
    proxy_temperature_db: float | None = Field(default=None, gt=0.0, exclude_if=lambda value: value is None)
    low_frequency_axis_weights: tuple[float, float, float] | None = Field(default=None, exclude_if=lambda value: value is None)
    category_weights: tuple[float, ...] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _one_ruler(self) -> Self:
        old = (self.component_weights, self.worse_references, self.proxy_weight, self.proxy_worse_reference, self.proxy_temperature_db)
        if self.low_frequency_axis_weights is None:
            if any(item is None for item in old):
                raise ValueError("分數常數要嘛是三軸權重，要嘛是舊低頻尺的五格都在")
        elif any(item is not None for item in old) or self.category_weights is None:
            raise ValueError("三軸權重要跟六類權重一起記，而且不能混舊低頻尺的格子")
        return self

    @property
    def same_ruler(self) -> bool:
        """低頻那一類是不是跟正式評分同一把（三項低頻尺）。"""
        return self.low_frequency_axis_weights is not None

    @field_validator("low_frequency_axis_weights")
    @classmethod
    def _axis_weights(cls, value: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
        if value is not None and any(item < 0.0 for item in value):
            raise ValueError("三軸權重必須是非負有限數")
        return value

    @field_validator("category_weights")
    @classmethod
    def _six_weights(cls, value: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if value is not None and (len(value) != 6 or any(x < 0.0 for x in value)):
            raise ValueError("六類權重必須恰為六個非負有限數")
        return value

    @field_validator("worse_references")
    @classmethod
    def _positive(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and not all(item > 0.0 for item in value):
            raise ValueError("較差參考必須是正數")
        return value

    def screening(self, components: Sequence[float]) -> float:
        """照目標同一個次序重算低頻那一格：三軸加權相加；舊尺是兩分項 Σ w_i·(c_i／ref_i)。"""
        if self.low_frequency_axis_weights is not None:
            return float(np.sum(np.asarray(self.low_frequency_axis_weights) * np.asarray(components[:3])))
        total = 0.0
        for weight, value, reference in zip(self.component_weights or (), components[:2], self.worse_references or (), strict=True):
            total += weight * (value / reference)
        return total

    def objective(self, screening_total: float, proxy_db: float) -> float:
        """搜尋目標吃的低頻值：這一版就是低頻那一類的代價；舊尺另加 w_P·P／ref_P。"""
        if self.proxy_weight is None or self.proxy_worse_reference is None:
            return screening_total
        return screening_total + self.proxy_weight * proxy_db / self.proxy_worse_reference


def score_constants(constants: GradientObjectiveConstants | SixCategoryConstants) -> ScoreConstants:
    """從這一次的目標常數抄分數常數（標頭用）。"""
    if isinstance(constants, SixCategoryConstants):
        low, mid, seat = (float(x) for x in constants.low_axis_weights)
        return ScoreConstants(low_frequency_axis_weights=(low, mid, seat),
                              category_weights=tuple(float(x) for x in constants.category_weights))
    weights, references = np.asarray(constants.component_weights), np.asarray(constants.worse_references)
    return ScoreConstants(
        component_weights=(float(weights[0]), float(weights[1])),
        worse_references=(float(references[0]), float(references[1])),
        proxy_weight=float(constants.proxy_weight), proxy_worse_reference=float(constants.proxy_worse_reference),
        proxy_temperature_db=float(constants.proxy_temperature_db))


class ScoredRow(Protocol):
    """帳本列（兩本都是）：交（J, 低頻那一格, 分項）。"""

    def scores(self) -> tuple[float, float, Components]: ...


def _close(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= SCORE_IDENTITY_ULPS * float(np.spacing(max(abs(actual), abs(expected))))


def check_scores(constants: ScoreConstants, rows: Sequence[ScoredRow]) -> None:
    """逐列守低頻那一格、六類 J 與 product 的恆等式（兩本帳本共用）；舊版照舊尺的式子查。
    不等就拒收，訊息講哪一列哪一格。更舊的列（沒有篩選合分）不在這裡驗。"""
    for index, row in enumerate(rows):
        value, screening, components = row.scores()
        if any(x is None for x in components):
            raise ValueError(f"第 {index} 列不可估：有限的 J 與 product 才准寫列")
        finite = tuple(float(x) for x in components if x is not None)
        expected = constants.screening(finite)
        if not _close(screening, expected):
            raise ValueError(f"第 {index} 列的 screening_total 不等於低頻分項的加權和")
        low = constants.objective(screening, finite[2])
        if constants.category_weights is None:
            if len(finite) != 3 or not _close(value, low):
                raise ValueError(f"第 {index} 列的值 value 不等於舊合分加代理項")
            continue
        if len(finite) != 11:
            raise ValueError(f"第 {index} 列要帶六類、objective_total、product_total 與低頻三格")
        if constants.same_ruler and not _close(finite[8], screening):
            raise ValueError(f"第 {index} 列低頻那一類的代價不等於三軸相加：搜尋跟正式評分必須是同一把低頻尺")
        weights = constants.category_weights
        # numpy sum 與六類工廠的固定六格加總同序；只在雙精度檢查身分。
        five = float(np.sum(np.asarray(weights[:-1]) * np.asarray(finite[3:8])))
        objective = five + weights[-1] * low
        product = float(np.sum(np.asarray(weights) * np.asarray(finite[3:9])))
        if not (_close(value, objective) and _close(finite[9], value)):
            raise ValueError(f"第 {index} 列的值 value／objective_total 不等於六類搜尋加權和")
        if not _close(finite[10], product):
            raise ValueError(f"第 {index} 列的 product_total 不等於六類產品加權和")


class PointRow(Protocol):
    """帳本列（兩本都是）：核同一點要看的那幾格。"""

    @property
    def step(self) -> int: ...
    @property
    def phase(self) -> str: ...
    @property
    def value(self) -> float: ...
    @property
    def screening_total(self) -> float | None: ...
    @property
    def components(self) -> tuple[float | None, ...]: ...
    @property
    def matching_floor_breached(self) -> bool | None: ...


def neighbours_at_one_point[R: PointRow](rows: Sequence[R], point: Callable[[R], object]) -> list[tuple[R, R]]:
    """相鄰、而且 ``point``（θ 與評分設定）逐位相同的兩列（兩本帳本共用）。

    基準重調首列跟它前一列不算：一輪從這裡開始，中間可能停下來、換一個行程接續，顯卡換行程重算同一點末幾位會不同
    （同一個行程裡逐位相同，#2146 實量）；拿來比會擋掉程式自己寫的帳本。"""
    return [(first, second) for first, second in pairwise(rows) if point(first) == point(second)
            and not (second.phase == "baseline_retune" and first.phase != "baseline_retune")]


def check_same_point(pairs: Iterable[tuple[PointRow, PointRow]], where: str) -> None:
    """同一點記了兩列的，分數（J、低頻那一格、分項）逐位要一樣，超線旗標也要一樣（兩本帳本共用，#2146）；
    有一列沒記旗標（舊帳本）就只核分數。不一樣就拒收，訊息講哪兩列。"""
    for first, second in pairs:
        same = f"{where}第 {first.step} 列與第 {second.step} 列是同一點"
        if (first.value, first.screening_total, first.components) != (second.value, second.screening_total, second.components):
            raise ValueError(f"{same}，分數卻不同")
        flags = (first.matching_floor_breached, second.matching_floor_breached)
        if None not in flags and flags[0] != flags[1]:
            raise ValueError(f"{same}，左右聲道差有沒有超過硬底線卻記得不同")


class MaterialGradientHeader(DirectSolve):
    """帳本第一列：替身身分、每面（面代號, preset id 或 None）、θ 變數名順序、設定指紋、評分常數指紋、
    不貼的面各自保留的原牆材料摘要；安裝方式（剛背不寫、缺這一格讀成剛背；貼在原牆上時 ``kept_digests`` 也收
    貼樣板那幾面背後的原牆）。"""

    model_config = _FROZEN
    ledger_version: Literal["aosr.material_gradient_ledger.v8", "aosr.material_gradient_ledger.v7", "aosr.material_gradient_ledger.v6", "aosr.material_gradient_ledger.v5", "aosr.material_gradient_ledger.v4"]
    input_hash: str = Field(min_length=1)
    mesh_hash: str = Field(min_length=1)
    physics_identity: str = Field(min_length=1)
    surfaces: tuple[tuple[str, str | None], ...] = Field(min_length=1)
    variable_names: tuple[str, ...]
    settings_fingerprint: str = Field(min_length=1)
    objective_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    program_fingerprint: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    kept_digests: dict[str, str]
    # v5 必帶、v4 沒有（加代理之前的標頭沒記分數常數）。
    score_constants: ScoreConstants | None = None
    mount: Mount = Field(default=MOUNT_RIGID, exclude_if=lambda value: value == MOUNT_RIGID)
    fixed_surfaces: FixedSurfaces = Field(default_factory=dict, exclude_if=lambda value: not value)
    max_depths: MaxDepths = Field(default_factory=dict, exclude_if=lambda value: not value)

    boundary_patches: tuple[tuple[str, str], ...] = Field(default=(), exclude_if=lambda value: not value)
    # #1206（版本不升）：綁定表（成對的兩片）；空表不寫（逐位等於加這一格之前）、缺這一格讀成不綁。
    ties: Ties = Field(default=(), exclude_if=lambda value: not value)
    # #1199（版本不升）：每一區自己的可調範圍（已展開到面片，面 → 家族 → 範圍）；沒有不寫（逐位等於加這一格之前）。
    ranges: ZoneRanges = Field(default_factory=dict, exclude_if=lambda value: not value)
    # 逐塊審主線第三步高 3b-02（版本不升）：這一場帶自己散射的材料（構造代號 → 散射摘要，:func:`scattering_digests`）。
    # 評分常數指紋取方案原牆的散射，材料自己的散射是評分時才套上（#1606、替-01）：不記它，換了散射、或這一版起才算進評分的
    # 舊帳本接續與交終點照收。沒有帶散射的材料不寫（逐位等於加這一格之前）；舊帳本缺這一格、這一場有，就對不上要重跑。
    scattering_digests: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    # #2176（版本不升）：這一場單步改善早停的門檻與重調步數上限，成對，讀回時照它們重算；沒有這條規則兩格都不寫（逐位等於加這一格之前）。
    retune_improvement_stop: RuleStop | None = Field(default=None, exclude_if=lambda value: value is None)
    retune_max_steps: RuleSteps | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _score_constants_by_version(self) -> Self:
        check_ties_in_surfaces(self.ties, [surface_id for surface_id, _ in self.surfaces], "標頭")
        check_surface_left(self.fixed_surfaces, [surface_id for surface_id, _ in self.surfaces])  # #2026 第二棒 R1
        if any(face not in [surface_id for surface_id, _ in self.surfaces] or face in self.fixed_surfaces for face in self.ranges):
            raise ValueError("可調範圍的面要在標頭的面裡、而且不是固定面")
        if (self.score_constants is None) != (self.ledger_version == PRE_PROXY_LEDGER_VERSION):
            raise ValueError(f"{LEDGER_VERSION} 的標頭要記分數常數（score_constants），上一版沒有")
        if self.ledger_version == LEGACY_LEDGER_VERSION and self.score_constants is not None and self.score_constants.category_weights is not None:
            raise ValueError("舊 v5 標頭沒有六類 category_weights")
        if self.ledger_version in (DIRECT_LEDGER_VERSION, LEDGER_VERSION, OLD_RULER_LEDGER_VERSION) and (
                self.score_constants is None or self.score_constants.category_weights is None):
            raise ValueError("六類 v8／v7／v6 標頭缺 category_weights")
        if self.score_constants is not None and self.score_constants.same_ruler != (self.ledger_version in (DIRECT_LEDGER_VERSION, LEDGER_VERSION)):
            raise ValueError("v8、v7 標頭記三項低頻尺的三軸權重；v6 與更舊的是舊低頻尺")
        self.check_direct(self.ledger_version == DIRECT_LEDGER_VERSION, self.input_hash, self.program_fingerprint)
        check_rule_pair(self)
        return self

    @field_validator("variable_names")
    @classmethod
    def _unique_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value) or any(not name.strip() for name in value):
            raise ValueError("變數名必須不重複且非空白")
        return value


class SnapChoice(BaseModel):
    """取規格那一列記的每面取法；剛性面四格都是 None／False。"""

    model_config = _FROZEN
    surface_id: str = Field(min_length=1)
    nearest_thickness_m: float | None
    thickness_m: float | None
    cavity_m: float | None
    cavity_clipped: bool
    thickness_retreated: bool


def _canonical_hex(value: tuple[str, ...]) -> tuple[str, ...]:
    for encoded in value:
        try:
            number = float.fromhex(encoded)
        except (OverflowError, ValueError) as error:
            raise ValueError("必須是有限的 float.hex") from error
        if not math.isfinite(number) or number.hex() != encoded:
            raise ValueError("必須是正規化的有限 float.hex")
    return value


class CandidateJump(BaseModel):
    """跳點那一列：往哪個方向、跳到的厚度與空腔（沒有空腔層是 None）、Δθ（float.hex）、預測變化（梯度 · Δθ）。"""

    model_config = _FROZEN
    direction: Literal["thinner", "thicker"]
    thickness_m: float
    cavity_m: float | None
    delta_hex: tuple[str, ...]
    predicted_change: float

    @field_validator("delta_hex")
    @classmethod
    def _delta(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _canonical_hex(value)


class CandidateOutcome(BaseModel):
    """一個候選確認完的結果：代號、預測變化、重調後的值、改善（基準重調後的值減它）。"""

    model_config = _FROZEN
    candidate: str = Field(pattern=_CANDIDATE_ID.pattern)
    predicted_change: float
    value: float | None
    improvement: float | None
    rejection: str | None = None
    rejected_evaluations: int = Field(default=0, ge=0, strict=True)
    matching_floor_breached: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _estimable(self) -> Self:
        invalid = self.rejection is not None
        if (self.value is None) != invalid or (self.improvement is None) != invalid or (self.rejected_evaluations > 0) != invalid:
            raise ValueError("不可估候選要記原因與求值次數，值與改善只能是 None")
        return self


class RoundDecision(BaseModel):
    """一輪的決定：基準重調後的值（沒開基準是 None）、每個候選的結果（照確認順序）、門檻、接受了誰、
    這一輪與累計的求值次數、下一輪最壞情況要幾次（有算才記；記「求值到上限」時一定有）。"""

    model_config = _FROZEN
    baseline_value: float | None
    outcomes: tuple[CandidateOutcome, ...]
    threshold: float = Field(gt=0.0)
    accepted: str | None
    round_evaluations: int = Field(ge=0, strict=True)
    total_evaluations: int = Field(ge=0, strict=True)
    next_round_bound: int | None = Field(ge=1, strict=True)
    baseline_floor_breached: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [outcome.candidate for outcome in self.outcomes]
        if len(set(names)) != len(names):
            raise ValueError("同一輪的候選不可重複")
        if (self.baseline_value is None) != (not self.outcomes):
            raise ValueError("有候選才有基準重調，沒有候選就沒有基準值")
        if self.round_evaluations > self.total_evaluations:
            raise ValueError("這一輪的求值次數不可大於累計")
        if not self.outcomes and self.round_evaluations not in (0, 1):
            raise ValueError("沒有候選結果的輪求值只能是 0 次（沒開）或 1 次（只算了梯度、沒有候選）")
        if self.baseline_value is not None and any(
                outcome.improvement != self.baseline_value - outcome.value for outcome in self.outcomes if outcome.value is not None):
            raise ValueError("改善必須等於基準重調後的值減候選重調後的值")
        check_decision_flags(self.baseline_floor_breached, [
            (outcome.improvement is not None, outcome.matching_floor_breached) for outcome in self.outcomes])
        index = accepted_index(self.baseline_floor_breached, [
            (outcome.improvement, outcome.matching_floor_breached) for outcome in self.outcomes], self.threshold)
        expected = None if index is None else self.outcomes[index].candidate
        if self.accepted != expected:
            raise ValueError(f"接受的候選必須是沒有從沒超線換進超線、改善最大且超過門檻的那一個（{expected}），記的是 {self.accepted}")
        return self


class DescentWalk(BaseModel):
    """連續下降還沒走完時，每一列另外記的那一格（#2217）：到這一步為止求了幾次、幾次不可估，與這一步的偏導（
    :class:`~aosr.gradient.extra_depth.KinkedGradient` 原樣攤開）。JSON 的數字讀回來逐位相同。

    整格都嚴格收型別：格號寫成 ``true`` 不准當成 1；格號在不在 θ 內、重不重複由 :meth:`slope` 的形狀核對擋，讀回那一刻就擋。"""

    model_config = ConfigDict(**_FROZEN, strict=True)
    evaluations: int = Field(ge=1)
    unestimable_trials: int = Field(ge=0)
    direct: tuple[float, ...]
    interfaces: tuple[InterfaceSlopes, ...]
    spans: tuple[DepthSpan, ...]
    pinned: tuple[int, ...]

    def slope(self) -> KinkedGradient:
        return checked_kinks(KinkedGradient(np.asarray(self.direct, dtype=np.float64), self.interfaces, self.spans, self.pinned), len(self.direct))


class MaterialGradientRow(SolvedRow):
    """一列：全帳本第幾列（從 0 起連號）、階段、第幾輪、哪個候選、θ（float.hex）、值（新合分）、舊合分、三分項、
    梯度範數、步長、秒數、停止原因、最後一次試的步長、這段求值次數、取法、跳點、決定。

    v5 列帶 ``screening_total`` 與三分項（主位起伏、座位穩健性、大峰代理）；上一版（v4，只准報告讀）沒有舊合分、
    只有兩分項。哪一種由標頭版本決定（:func:`check_rows` 逐列守），同一列兩種形狀不准混。

    ``snap`` 列沒有梯度範數與步長、要帶每面取法；四種下降段（``descent``、``retune``、``baseline_retune``、
    ``candidate_retune``）帶梯度範數與步長，停止原因、最後一次試的步長與這段求值次數三格同進同出、只在每段的最後一列；
    ``candidate_jump`` 帶跳點、``round_decision`` 帶決定，停止原因只認迴圈的那一組、只在整場最後一列。
    前段三種沒有輪與候選；迴圈四種都有輪，候選只在跳點與候選重調。
    """

    model_config = _FROZEN
    step: int = Field(ge=0, strict=True)
    phase: Phase
    round: int | None = Field(ge=0, strict=True)
    candidate: str | None
    theta_hex: tuple[str, ...]
    value: float
    screening_total: float | None = None
    components: tuple[float | None, ...]
    gradient_norm: float | None = Field(ge=0.0)
    step_size: float | None = Field(ge=0.0)
    seconds: float = Field(ge=0.0)
    stop_reason: str | None
    final_trial_step: float | None = Field(ge=0.0)
    evaluations: int | None = Field(ge=1, strict=True)
    snap: tuple[SnapChoice, ...] | None
    jump: CandidateJump | None
    decision: RoundDecision | None
    unestimable_trials: int = Field(default=0, ge=0, strict=True)
    matching_floor_breached: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)
    walk: DescentWalk | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("theta_hex")
    @classmethod
    def _theta(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _canonical_hex(value)

    @model_validator(mode="after")
    def _phase_fields(self) -> Self:
        if len(self.components) not in (2, 3, 11):
            raise ValueError("分項長度只收舊版兩／三項或六類的十一項")
        if len(self.components) != 11 and any(value is None for value in self.components):
            raise ValueError("舊版分項不可估（None），不收這一列")
        if (self.screening_total is None) != (len(self.components) == 2):
            raise ValueError("舊合分與三分項同進同出（v5）；上一版的列只有兩分項、沒有舊合分")
        in_round = self.phase in _ROUND_PHASES
        if (self.round is not None) != in_round:
            raise ValueError(f"{self.phase} 列{'要' if in_round else '不'}帶輪號")
        with_candidate = self.phase in ("candidate_jump", "candidate_retune")
        if (self.candidate is not None) != with_candidate:
            raise ValueError(f"{self.phase} 列{'要' if with_candidate else '不'}帶候選代號")
        if self.candidate is not None and not _CANDIDATE_ID.match(self.candidate):
            raise ValueError(f"候選代號必須是「面代號:thinner|thicker」，收到 {self.candidate}")
        if (self.snap is not None) != (self.phase == "snap") or (self.jump is not None) != (self.phase == "candidate_jump"):
            raise ValueError("取法只在取規格列、跳點只在跳點列")
        if (self.decision is not None) != (self.phase == "round_decision"):
            raise ValueError("決定只在決定列")
        segment = self.phase in _SEGMENT_PHASES
        if (self.gradient_norm is not None) != segment or (self.step_size is not None) != segment:
            raise ValueError("梯度範數與步長只在下降段的列")
        if segment:
            if self.stop_reason is not None and self.stop_reason not in STOP_REASONS:
                raise ValueError(f"下降段的停止原因只認 {list(STOP_REASONS)}")
            if self.stop_reason == STOP_SMALL_GAIN and self.phase not in RETUNE_PHASES:
                raise ValueError(f"連續下降沒有單步改善早停，不可記「{STOP_SMALL_GAIN}」")
            if len({self.stop_reason is None, self.final_trial_step is None, self.evaluations is None}) != 1:
                raise ValueError("停止原因、最後一次試的步長與這段求值次數要同在一列")
        else:
            if self.final_trial_step is not None or self.evaluations is not None:
                raise ValueError("最後一次試的步長與求值次數只在下降段的最後一列")
            allowed = LOOP_STOP_REASONS if self.phase == "round_decision" else ()
            if self.stop_reason is not None and self.stop_reason not in allowed:
                raise ValueError(f"{self.phase} 列的停止原因只認 {list(allowed)}")
        if self.walk is not None:
            if self.phase != "descent" or self.stop_reason is not None:
                raise ValueError("走到一半的偏導只在還沒走完的連續下降列")
            if len(self.walk.slope().direct) != len(self.theta_hex) or not self.step < self.walk.evaluations - self.walk.unestimable_trials:
                raise ValueError("走到一半的偏導長度要等於 θ，求值次數要夠走到這一步")
        if self.jump is not None and self.candidate is not None and not self.candidate.endswith(f":{self.jump.direction}"):
            raise ValueError("候選代號的方向要等於跳點的方向")
        return self

    def theta(self) -> tuple[float, ...]:
        return tuple(float.fromhex(encoded) for encoded in self.theta_hex)

    def is_legacy(self) -> bool:
        """六類之前的 v4／v5 列：兩／三個低頻分項；六類是哪一把低頻尺看標頭版本，不看列。"""
        return len(self.components) != 11

    def scores(self) -> tuple[float, float, Components]:
        """v5 列的（新合分, 舊合分, 三分項）；上一版的列拒收（接續與起點只用這一版的列）。"""
        components = self.components
        if self.screening_total is None or len(components) not in (3, 11):
            raise ValueError(f"第 {self.step} 列是上一版帳本的列（沒有大峰代理）；{PROXY_RERUN_TEXT}")
        if any(x is None for x in components):
            raise ValueError("不可估類別不可寫列：J 與 product 必須有限")
        return self.value, self.screening_total, tuple(x for x in components if x is not None)

    def proxy_db(self) -> float | None:
        """舊低頻帳本（v5）的大峰代理（dB）；更舊的沒有，六類的列看分項自己那幾格，都是 None。"""
        return self.components[2] if self.screening_total is not None and self.is_legacy() else None


# ---- 造列 ----

def objective_fingerprint(constants: GradientObjectiveConstants | SixCategoryConstants) -> str:
    """評分常數的 SHA-256（十六進位）：照 NamedTuple 欄位順序，每欄餵欄位名、dtype、形狀與連續排列的原始位元組。

    每一段前面帶長度，段界不會混；不餵 Python 的 repr（印法會變）。欄位數不寫死，NamedTuple 加欄位自動算進來。
    dtype 與形狀取自原陣列，不取轉成連續排列之後的：``np.ascontiguousarray`` 會把純量 ``()`` 變成 ``(1,)``，
    而主位索引是純量或一個元素的向量，算出來的分數不同（#561 審查 P2）。
    """
    digest = hashlib.sha256()
    for name, value in zip(constants._fields, constants, strict=True):
        array = np.asarray(value)
        if name in PLAN_ONLY_FIELDS and array.size == 0:
            continue  # 長方體沒有斜牆：空欄不餵，指紋跟加欄之前一樣
        if name in FINGERPRINT_SKIPPED_FIELDS:
            # 斜牆照哪一面繼承散射（替-01）只由方案的形狀與斜牆材質決定（方案檔雜湊已守），只在那一面的材料自己帶散射時
            # 才改分數，那時標頭的 ``scattering_digests`` 不同；餵進來會讓沒有帶散射材料的切角房舊帳本無故被拒（審查 M1）。
            continue
        # 斜牆的阻抗與吸音率是材料模型在當下的 JAX 裝置上算的：顯卡工人（搜尋）跟 CPU 的終點最後一位會不同，只餵名字、
        # dtype 與形狀。斜牆材質換了另有兩道擋：方案檔雜湊（project.json）與替身配方案時比的斜牆阻抗（CPU 上比）。
        values = b"" if name in DEVICE_DEPENDENT_FIELDS else np.ascontiguousarray(array).tobytes()
        for part in (name.encode("utf-8"), str(array.dtype).encode("ascii"),
                     ",".join(str(size) for size in array.shape).encode("ascii"), values):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


def scattering_digests(designs: Sequence[SurfaceDesign], table: Iterable[object] = ()) -> dict[str, str]:
    """構造代號 → 散射摘要（SHA-256）：起跑設計與構造清單 ``table`` 裡每一個帶自己散射的材料（使用者可最佳化材料、
    准用清單的固定材料）；換樣板換得到的也算，換上去那一片的評分就用它（逐塊審主線第三步高 3b-02）。沒有就是空的。"""
    found: dict[str, MaterialScattering] = {design.preset_id: design.scattering for design in designs
                                            if design.preset_id is not None and design.scattering is not None}
    for preset in table:
        scattering = getattr(preset, "scattering", None)
        if isinstance(scattering, MaterialScattering):
            found[str(getattr(preset, "id"))] = scattering
    return {key: hashlib.sha256(found[key].model_dump_json().encode("utf-8")).hexdigest() for key in sorted(found)}


class SolvedModel(Protocol):
    """標頭綁的那個求解模型：三個身分與完整有序的面片清單。舊替身與直解的固定模型都給得出這幾格。"""

    @property
    def input_hash(self) -> str: ...
    @property
    def mesh_hash(self) -> str: ...
    @property
    def physics_identity(self) -> str: ...
    @property
    def patch_keys(self) -> PatchKeys: ...


class DirectModel(NamedTuple):
    """直接求解的固定模型在帳本標頭裡的身分；``input_hash`` 由求解方式、模型摘要與輸入版本算出來。"""

    model_digest: str
    input_version: str
    residual_limit: float
    mesh_hash: str
    physics_identity: str
    patch_keys: PatchKeys

    @property
    def input_hash(self) -> str:
        return direct_input_hash(solver=DIRECT_SOLVER, model_digest=self.model_digest, input_version=self.input_version)


def _check_model_patches(model: SolvedModel, designs: Sequence[SurfaceDesign]) -> None:
    """設計清單的面片要跟模型的逐一相同（含順序）。"""
    try:
        wanted = design_patch_keys(tuple(design.surface_id for design in designs))
    except ValueError as error:
        raise ValueError(f"搜尋的面片清單必須等於模型的面片清單（含順序；整面照 Wall.all()）：{error}") from error
    if checked_patch_keys(model.patch_keys) != wanted:
        raise ValueError("搜尋的面片清單必須等於模型的面片清單（含順序；整面照 Wall.all()）")


def header_for(model: SolvedModel, designs: Sequence[SurfaceDesign], settings: MaterialGradientSettings, *,
               objective_constants: GradientObjectiveConstants | SixCategoryConstants,
               ties: Sequence[tuple[str, str]] = (),
               ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None,
               table: Iterable[object] = (), program_fingerprint: str | None = None) -> MaterialGradientHeader:
    """這一次搜尋的標頭：綁模型身分（輸入雜湊、網格雜湊、物理身分）、設計清單、搜尋設定與評分常數；有綁定表就記綁定表；
    有每一區的可調範圍（#1199，已展開到面片）就記範圍（接續換一份範圍，標頭不同就拒收）；起跑設計與構造清單 ``table``
    裡帶自己散射的材料記散射摘要（3b-02）。

    呼叫端另外注入目標函式的空氣常數（``air``）與多孔材範圍（``ranges``）不在標頭內，只靠替身物理身分裡
    那幾份資料檔的雜湊守：沿用舊替身、另外注入新的常數時，標頭照樣相同、守不到（#561 審查另記的既存缺口）。
    ``model`` 是 :class:`DirectModel` 時寫直接求解那一版（v8），另記求解方式、模型摘要、輸入版本與殘差上限。
    """
    _check_model_patches(model, designs)
    direct = model if isinstance(model, DirectModel) else None
    six = isinstance(objective_constants, SixCategoryConstants)
    if direct is not None and not six:
        raise ValueError("直接求解的帳本只收六類評分常數")
    return MaterialGradientHeader(
        ledger_version=DIRECT_LEDGER_VERSION if direct is not None else LEDGER_VERSION if six else LEGACY_LEDGER_VERSION,
        solver=None if direct is None else "direct", direct_model_digest=None if direct is None else direct.model_digest,
        input_version=None if direct is None else direct.input_version, residual_limit=None if direct is None else direct.residual_limit,
        input_hash=model.input_hash, mesh_hash=model.mesh_hash,
        physics_identity=model.physics_identity, boundary_patches=partition_identity(model.patch_keys),
        surfaces=tuple((design.surface_id, design.preset_id) for design in designs),
        variable_names=design_names(designs), settings_fingerprint=settings.fingerprint,
        objective_fingerprint=objective_fingerprint(objective_constants), program_fingerprint=program_fingerprint,
        score_constants=score_constants(objective_constants),
        kept_digests=_kept_digests(designs), mount=designs_mount(designs),
        fixed_surfaces=dict(sorted((d.surface_id, d.fixed_material_id) for d in designs if d.fixed_material_id is not None)),
        max_depths=dict(sorted((d.surface_id, d.max_depth_m) for d in designs if d.max_depth_m is not None)),
        ties=tuple(ties), ranges={face: dict(families) for face, families in (ranges or {}).items()},
        scattering_digests=scattering_digests(designs, table), retune_improvement_stop=retune_rule(settings)[0], retune_max_steps=retune_rule(settings)[1])


def _kept_digests(designs: Sequence[SurfaceDesign]) -> dict[str, str]:
    """面 → 原牆材料摘要：不貼的面（保留原牆）；貼在原牆上時另加貼樣板那幾面背後的原牆。剛背只有不貼的面（同加安裝方式之前）。"""
    digests = {design.surface_id: digest for design in designs
               if design.kept_material is not None and (digest := design_digest(design)) is not None}
    for design in designs:
        if design.mount == MOUNT_ON_WALL and design.backing_material is not None:
            digests[design.surface_id] = material_digest(design.backing_material)
    return {design.surface_id: digests[design.surface_id] for design in designs if design.surface_id in digests}


def _row(**fields: object) -> MaterialGradientRow:
    blank: dict[str, object] = {
        "round": None, "candidate": None, "gradient_norm": None, "step_size": None, "stop_reason": None,
        "final_trial_step": None, "evaluations": None, "snap": None, "jump": None, "decision": None}
    return MaterialGradientRow.model_validate({**blank, **fields})


def descent_rows(result: DescentResult, phase: SegmentPhase, first_step: int, *, round: int | None = None,
                 candidate: str | None = None) -> tuple[MaterialGradientRow, ...]:
    """一段下降的每一步換成帳本列；停止原因、最後一次試的步長與求值次數只放在這一段的最後一列。"""
    last = len(result.steps) - 1
    return tuple(_row(
        **_step_fields(item, phase, first_step + offset), round=round, candidate=candidate,
        stop_reason=result.stop_reason if offset == last else None,
        final_trial_step=result.final_trial_step if offset == last else None,
        evaluations=result.evaluations if offset == last else None,
        unestimable_trials=result.unestimable_trials if offset == last else 0,
    ) for offset, item in enumerate(result.steps))


def _step_fields(item: DescentStep, phase: SegmentPhase, step: int) -> dict[str, object]:
    return {"step": step, "phase": phase, "theta_hex": tuple(value.hex() for value in item.theta), "value": item.value,
            "screening_total": item.screening_total, "components": item.components, "gradient_norm": item.gradient_norm,
            "step_size": item.step_size, "seconds": item.seconds, "matching_floor_breached": item.matching_floor_breached,
            **solved_fields(item.solve)}


def walking_row(progress: DescentProgress) -> MaterialGradientRow:
    """連續下降剛走完的那一步（#2217）：還不知道會停在哪，沒有停止原因，另外記著接著走要用的偏導與次數。"""
    last, slope = len(progress.steps) - 1, progress.slope
    walk = DescentWalk(evaluations=progress.evaluations, unestimable_trials=progress.unestimable_trials,
                       direct=tuple(float(value) for value in slope.direct), interfaces=slope.interfaces, spans=slope.spans, pinned=slope.pinned)
    return _row(**_step_fields(progress.steps[last], "descent", last), walk=walk)


def walked(rows: Sequence[MaterialGradientRow]) -> DescentProgress | None:
    """還沒走完的連續下降列 → 接著走要的那一包；一列都沒有，或最後一列沒記偏導（舊程式留下的）是 None。"""
    if not rows or rows[-1].walk is None:
        return None
    steps = []
    for row in rows:
        if row.phase != "descent" or row.gradient_norm is None or row.step_size is None:
            raise ValueError(f"第 {row.step} 列不是連續下降走的一步")
        steps.append(DescentStep(row.step, row.theta(), *row.scores(), row.gradient_norm, row.step_size, row.seconds,
                                 row.matching_floor_breached, row.solve_note()))
    walk = rows[-1].walk
    return DescentProgress(tuple(steps), walk.slope(), walk.evaluations, walk.unestimable_trials)


def snap_row(snapped: SnapResult, value: float, screening_total: float, components: Components, seconds: float,
             step: int, *, breached: bool | None = None, solve: SolveNote | None = None) -> MaterialGradientRow:
    """取規格一列：取到的 θ、在那裡重算的值、舊合分與分項、每面取法、那裡超線沒有（下同：沒有六類是 None、不寫）、
    那一次求解的殘差與修正步數（下同：不是直接求解是 None、不寫）。"""
    return _row(step=step, phase="snap", theta_hex=tuple(float(value).hex() for value in snapped.theta),
                value=value, screening_total=screening_total, components=components, seconds=seconds,
                matching_floor_breached=breached, **solved_fields(solve),
                snap=tuple(SnapChoice(**choice._asdict()) for choice in snapped.surfaces))


def jump_row(step: int, round: int, candidate: str, theta: Sequence[float], value: float, screening_total: float,
             components: Components, jump: CandidateJump, *, breached: bool | None = None,
             solve: SolveNote | None = None) -> MaterialGradientRow:
    """跳點一列：跳到的 θ 與那裡的值（就是候選重調的起點那一次求值，不另外求）。"""
    return _row(step=step, phase="candidate_jump", round=round, candidate=candidate,
                theta_hex=tuple(float(value).hex() for value in theta), value=value, screening_total=screening_total,
                components=components, seconds=0.0, jump=jump, matching_floor_breached=breached, **solved_fields(solve))


def decision_row(step: int, round: int, theta: Sequence[float], value: float, screening_total: float,
                 components: Components, seconds: float, decision: RoundDecision,
                 stop_reason: str | None, *, breached: bool | None = None, solve: SolveNote | None = None) -> MaterialGradientRow:
    """決定一列：這一輪交出去的 θ、值、舊合分與分項、決定內容；整場停在這一輪時帶迴圈的停止原因。"""
    return _row(step=step, phase="round_decision", round=round,
                theta_hex=tuple(float(value).hex() for value in theta), value=value, screening_total=screening_total,
                components=components, seconds=seconds, stop_reason=stop_reason, decision=decision,
                matching_floor_breached=breached, **solved_fields(solve))


# ---- 讀回驗證 ----

def _check_segments(rows: Sequence[MaterialGradientRow]) -> None:
    """下降段（同階段、同輪、同候選連在一起的列）的停止原因恰在最後一列。

    每一列寫完就 fsync，寫到一半斷掉的帳本最後一段可能還沒寫到停止原因：只有整本帳的最後一列可以缺。
    """
    for index, row in enumerate(rows):
        if row.phase not in _SEGMENT_PHASES:
            continue
        following = rows[index + 1] if index + 1 < len(rows) else None
        if following is None and row.stop_reason is None:
            continue
        segment_ends = following is None or (following.phase, following.round, following.candidate) != (
            row.phase, row.round, row.candidate)
        if (row.stop_reason is not None) != segment_ends:
            raise ValueError(f"第 {index} 列：停止原因只能、而且一定要在每段下降的最後一列")


def _check_pre_loop(rows: Sequence[MaterialGradientRow], surface_ids: tuple[str, ...]) -> int:
    """前段（下降、取規格、重調）階段不倒退；回前段有幾列。迴圈開始後不准再出現前段的列。"""
    count = 0
    while count < len(rows) and rows[count].phase in _PRE_LOOP_ORDER:
        row = rows[count]
        if count and _PRE_LOOP_ORDER[row.phase] < _PRE_LOOP_ORDER[rows[count - 1].phase]:
            raise ValueError(f"第 {count} 列的階段 {row.phase} 倒退，順序必須是 descent、snap、retune")
        if row.snap is not None and tuple(choice.surface_id for choice in row.snap) != surface_ids:
            raise ValueError(f"第 {count} 列的取法面序跟標頭不同")
        count += 1
    if any(row.phase in _PRE_LOOP_ORDER for row in rows[count:]):
        raise ValueError("候選確認迴圈開始之後不准再出現 descent、snap、retune 列")
    return count


def _round_blocks(rows: Sequence[MaterialGradientRow], first: int) -> list[list[MaterialGradientRow]]:
    """迴圈部分照輪切塊；輪號從 0 起、每一輪結束（決定列）後下一列的輪號恰好加一，同一輪裡決定是最後一列。"""
    blocks: list[list[MaterialGradientRow]] = []
    for index in range(first, len(rows)):
        row = rows[index]
        expected = 0 if not blocks else blocks[-1][0].round
        if blocks and blocks[-1][-1].phase == "round_decision":
            expected = (blocks[-1][0].round or 0) + 1
        if row.round != expected:
            raise ValueError(f"第 {index} 列的輪號 {row.round}，這裡應是第 {expected} 輪（輪號不可跳、不可退，"
                             "決定列必須是那一輪的最後一列）")
        if not blocks or blocks[-1][-1].phase == "round_decision":
            blocks.append([row])
        else:
            blocks[-1].append(row)
    return blocks


def _check_round(block: Sequence[MaterialGradientRow], start: MaterialGradientRow | None,
                 is_last_row_of_ledger: bool) -> MaterialGradientRow | None:
    """一輪的列序：（基準重調＋（跳點＋候選重調）×n＋決定）或只有決定；最後一輪可以沒寫完。

    ``start`` 是這一輪的起點列（上一輪的決定列，第 0 輪是前段最後一列）。基準的起點要等於它的 θ；
    跳點的 θ 要等於它的重調起點；決定列跟前面的列一致（見 :func:`_check_decision`）。回這一輪的決定列（沒寫完回 None）。
    """
    start_theta = start.theta_hex if start is not None else None
    label = f"第 {block[0].round} 輪"
    decision_row_ = block[-1] if block[-1].phase == "round_decision" else None
    body = block[:-1] if decision_row_ is not None else block
    position = 0
    baseline: list[MaterialGradientRow] = []
    while position < len(body) and body[position].phase == "baseline_retune":
        baseline.append(body[position])
        position += 1
    if baseline and start_theta is not None and baseline[0].theta_hex != start_theta:
        raise ValueError(f"{label}的基準重調起點不是上一輪交出去的 θ")
    if not baseline and position < len(body):
        raise ValueError(f"{label}要先有基準重調才有候選")
    candidates: list[tuple[str, MaterialGradientRow, list[MaterialGradientRow]]] = []
    while position < len(body):
        jump = body[position]
        if jump.phase != "candidate_jump":
            raise ValueError(f"{label}：候選重調前面必須是它的跳點列，第 {jump.step} 列是 {jump.phase}")
        position += 1
        retune: list[MaterialGradientRow] = []
        while position < len(body) and body[position].phase == "candidate_retune":
            if body[position].candidate != jump.candidate:
                raise ValueError(f"{label}：第 {body[position].step} 列的候選跟它前面的跳點不同")
            retune.append(body[position])
            position += 1
        if retune and retune[0].theta_hex != jump.theta_hex:
            raise ValueError(f"{label}：候選 {jump.candidate} 的重調起點不是它的跳點")
        if not retune and (position < len(body) or decision_row_ is not None):
            raise ValueError(f"{label}：候選 {jump.candidate} 有跳點沒有重調")
        candidates.append((str(jump.candidate), jump, retune))
    if decision_row_ is None:
        return None
    _check_decision(label, decision_row_, start, baseline, candidates, is_last_row_of_ledger)
    return decision_row_


def _check_stop_reason(label: str, row: MaterialGradientRow, decision: RoundDecision) -> None:
    """停止原因要跟決定內容對得上（#561 審查 B3）：

    「沒有候選」⇔ 沒有候選結果、沒有基準值、這一輪求值恰 1 次（梯度那一次）；
    「求值到上限」而這一輪沒開 ⇔ 沒有候選結果、求值 0 次、記了下一輪最壞值；
    「已確認候選內沒有超過門檻」⇔ 有候選結果、沒接受；接受了候選時停止原因只准沒有、「輪數到上限」或「求值到上限」，
    沒有停止原因與「求值到上限」要記下一輪最壞值（判預算用的那個數）。
    """
    reason, empty = row.stop_reason, not decision.outcomes
    if (reason == LOOP_STOP_NO_CANDIDATES) != (empty and decision.round_evaluations == 1):
        raise ValueError(f"{label}：「{LOOP_STOP_NO_CANDIDATES}」只配沒有候選結果、求值恰 1 次的輪，記的是「{reason}」")
    not_opened = empty and decision.round_evaluations == 0
    if not_opened and (reason != LOOP_STOP_MAX_EVALUATIONS or decision.next_round_bound is None):
        raise ValueError(f"{label}：沒開的輪只能記「{LOOP_STOP_MAX_EVALUATIONS}」並帶下一輪最壞值")
    if (reason == LOOP_STOP_NO_IMPROVEMENT) != (not empty and decision.accepted is None):
        raise ValueError(f"{label}：「{LOOP_STOP_NO_IMPROVEMENT}」只配有候選結果、沒有接受的輪，記的是「{reason}」")
    if decision.accepted is not None:
        if reason not in (None, LOOP_STOP_MAX_ROUNDS, LOOP_STOP_MAX_EVALUATIONS):
            raise ValueError(f"{label}：接受了候選的輪不可記「{reason}」")
        if (decision.next_round_bound is None) != (reason == LOOP_STOP_MAX_ROUNDS):
            raise ValueError(f"{label}：接受了候選而沒停或停在求值上限的輪要記下一輪最壞值，停在輪數上限的不記")


def _point(row: MaterialGradientRow) -> tuple[object, ...]:
    return (row.theta_hex, row.value, row.screening_total, row.components, row.matching_floor_breached)


def _check_decision(label: str, row: MaterialGradientRow, start: MaterialGradientRow | None,
                    baseline: Sequence[MaterialGradientRow],
                    candidates: Sequence[tuple[str, MaterialGradientRow, Sequence[MaterialGradientRow]]],
                    is_last_row_of_ledger: bool) -> None:
    decision = row.decision
    if decision is None:
        raise ValueError(f"{label}的決定列沒有決定")
    valid_outcomes = [outcome for outcome in decision.outcomes if outcome.rejection is None]
    if [outcome.candidate for outcome in valid_outcomes] != [name for name, _, _ in candidates]:
        raise ValueError(f"{label}：決定列記的候選與順序跟前面的跳點列不同")
    if any(outcome.predicted_change != (jump.jump.predicted_change if jump.jump else None)
           or outcome.value != retune[-1].value or outcome.matching_floor_breached != retune[-1].matching_floor_breached
           for outcome, (_, jump, retune) in zip(valid_outcomes, candidates, strict=True)):
        raise ValueError(f"{label}：決定列記的預測變化、候選值或超線旗標跟跳點與重調列不同")
    if baseline and (decision.baseline_value, decision.baseline_floor_breached) != (
            baseline[-1].value, baseline[-1].matching_floor_breached):
        raise ValueError(f"{label}：決定列的基準值或超線旗標不是基準重調最後一列的值")
    if baseline:
        chosen = next((retune for name, _, retune in candidates if name == decision.accepted), baseline)
        if _point(row) != _point(chosen[-1]):
            raise ValueError(f"{label}：決定列交出去的 θ、值、舊合分、分項或超線旗標不是"
                             f"{'接受的候選' if decision.accepted else '基準'}重調末列的")
    elif start is not None and _point(row) != _point(start):
        raise ValueError(f"{label}：沒有重調的輪交出去的 θ、值、舊合分、分項與超線旗標必須是起點那一列的原樣")
    _check_stop_reason(label, row, decision)
    if row.stop_reason is not None and not is_last_row_of_ledger:
        raise ValueError(f"{label}：帶迴圈停止原因的決定列必須是整本帳的最後一列")
    if row.stop_reason is None and decision.accepted is None:
        raise ValueError(f"{label}：沒有接受任何候選的輪一定要停、要帶停止原因")


def check_row_ties(ties: Ties, names: Sequence[str], theta_hex: Sequence[str], where: str) -> None:
    """依這一列的變數名配對，比對保留每一位的十六進位數字。"""
    by_face: dict[str, list[tuple[str, str]]] = {}
    for name, value in zip(names, theta_hex, strict=True):
        face, _, variable = name.partition(".")
        by_face.setdefault(face, []).append((variable, value))
    for left, right in ties:
        mine, theirs = by_face.get(left, []), by_face.get(right, [])
        if [name for name, _ in mine] != [name for name, _ in theirs]:
            raise TieBroken(f"{where}：成對的 {left} 與 {right} 的變數不同")
        for (variable, value), (_, paired_value) in zip(mine, theirs, strict=True):
            if value != paired_value:
                raise TieBroken(f"{where}：成對的 {left}.{variable} 與 {right}.{variable}不相等"
                                f"（{value} 對 {paired_value}）；成對兩片每一步都要逐位相等")


def check_rows(header: MaterialGradientHeader, rows: Sequence[MaterialGradientRow]) -> None:
    """全帳本連號、θ 長度等於變數數、前段階段不倒退、每段下降的停止原因恰在最後一列、迴圈一輪一輪的列序與決定一致、
    累計求值次數逐輪相加。最後一輪可以沒寫完（寫到一半斷掉的帳本，接續時丟掉那半輪）。"""
    surface_ids = tuple(surface_id for surface_id, _ in header.surfaces)
    component_count = {DIRECT_LEDGER_VERSION: 11, LEDGER_VERSION: 11, OLD_RULER_LEDGER_VERSION: 11, LEGACY_LEDGER_VERSION: 3, PRE_PROXY_LEDGER_VERSION: 2}[header.ledger_version]
    for index, row in enumerate(rows):
        if len(row.components) != component_count:
            raise ValueError(f"第 {index} 列的形狀跟標頭版本 {header.ledger_version} 不同"
                             f"（分項必須是 {component_count} 格）")
        if row.step != index:
            raise ValueError(f"第 {index} 列的步序是 {row.step}，帳本列必須從 0 連號")
        if len(row.theta_hex) != len(header.variable_names):
            raise ValueError(f"第 {index} 列的 θ 長度 {len(row.theta_hex)} 不等於變數數 {len(header.variable_names)}")
        if row.jump is not None and len(row.jump.delta_hex) != len(header.variable_names):
            raise ValueError(f"第 {index} 列的 Δθ 長度不等於變數數")
        if header.ties:
            where = f"第 {index} 列"
            if row.phase == "retune" and row.stop_reason is not None:
                where = f"帳本前段最後一列（重播與接續都從這一點開始）{where}"
            check_row_ties(header.ties, header.variable_names, row.theta_hex, where)
    check_flags_recorded([row.matching_floor_breached for row in rows], "帳本")
    _check_segments(rows)
    pre_loop = _check_pre_loop(rows, surface_ids)
    start = rows[pre_loop - 1] if pre_loop else None
    total = 0
    for block in _round_blocks(rows, pre_loop):
        start = _check_round(block, start, block[-1] is rows[-1])
        last = block[-1]
        if last.decision is not None:
            spent = 1 + sum(row.evaluations or 0 for row in block) + sum(
                item.rejected_evaluations for item in last.decision.outcomes) if last.decision.outcomes else (
                last.decision.round_evaluations)
            if last.decision.round_evaluations != spent or last.decision.total_evaluations != total + spent:
                raise ValueError(f"第 {last.round} 輪的求值次數跟各段下降記的對不上（或累計沒有逐輪相加）")
            total = last.decision.total_evaluations
    if header.score_constants is not None:
        check_scores(header.score_constants, rows)
    check_solved_rows(header.residual_limit, rows, "帳本")
    twice = neighbours_at_one_point(rows, lambda row: row.theta_hex)
    check_same_point(twice, "帳本")
    check_retune_stops(rows, header, "帳本")


# ---- 寫與讀 ----

def _write_line(handle: BinaryIO, value: BaseModel) -> None:
    handle.write((json.dumps(value.model_dump(mode="json"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    handle.flush()
    os.fsync(handle.fileno())


def _rerun_text(version: object) -> str:
    """舊版帳本不能接續的那一句：v6 只差低頻那把尺（#2142），更舊的是六類目標之前。"""
    return OLD_RULER_RERUN_TEXT if version == OLD_RULER_LEDGER_VERSION else f"六類目標之前的帳本；{PROXY_RERUN_TEXT}"


def _current(path: Path, header: MaterialGradientHeader) -> None:
    """動檔案之前先判權：只寫直解的版本，而且不寫進已經有舊紀錄的資料夾（#2208）。"""
    if header.ledger_version not in (LEDGER_VERSION, DIRECT_LEDGER_VERSION):
        raise ValueError(f"只寫 {LEDGER_VERSION} 的帳本，收到 {header.ledger_version}；{_rerun_text(header.ledger_version)}")
    require_writable_version("ledger", header.ledger_version)
    refuse_write_into(path.parent)


def write_ledger(path: Path, header: MaterialGradientHeader, rows: Sequence[MaterialGradientRow]) -> None:
    """獨佔建檔（已有檔案即丟錯），先驗整段再逐列寫，每列 flush 與 fsync；只寫這一版。"""
    _current(path, header)
    checked_header = MaterialGradientHeader.model_validate(header.model_dump())
    checked = tuple(MaterialGradientRow.model_validate(row.model_dump()) for row in rows)
    check_rows(checked_header, checked)
    with path.open("xb") as handle:
        _write_line(handle, checked_header)
        for row in checked:
            _write_line(handle, row)


def append_rows(path: Path, header: MaterialGradientHeader, rows: Sequence[MaterialGradientRow]) -> None:
    """接在既有帳本後面寫：先讀回整本（標頭要等於 ``header``），連同新列一起驗，再逐列寫、每列 flush 與 fsync。"""
    _current(path, header)
    _, existing = read_ledger(path, expected_header=header)
    checked = tuple(MaterialGradientRow.model_validate(row.model_dump()) for row in rows)
    check_rows(header, (*existing, *checked))
    with path.open("ab") as handle:
        for row in checked:
            _write_line(handle, row)


def close_descent(path: Path, header: MaterialGradientHeader, rows: Sequence[MaterialGradientRow]) -> None:
    """連續下降走完：整本（這時只有這一段）換成收好的 ``rows``。先在旁邊寫完、flush 與 fsync 再換名，斷在哪裡都不會少掉
    已經寫下的任何一步：讀到的不是一步一步的那一本，就是收好的這一本。"""
    _current(path, header)
    _, existing = read_ledger(path, expected_header=header)
    checked = tuple(MaterialGradientRow.model_validate(row.model_dump()) for row in rows)
    check_rows(header, checked)
    if any(row.phase != "descent" for row in (*existing, *checked)) or not checked or checked[-1].stop_reason is None:
        raise ValueError("只收連續下降那一段：帳本裡只能有它的列，換上去的最後一列要帶停止原因")
    if [(row.theta_hex, *row.scores()) for row in existing] != [(row.theta_hex, *row.scores()) for row in checked[:len(existing)]]:
        raise ValueError("收好的連續下降跟帳本已經記的那幾步不同，不換")
    descriptor, name = tempfile.mkstemp(prefix=f".{path.stem}-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            for value in (header, *checked):
                _write_line(handle, value)
        shutil.copymode(path, temporary)
        temporary.replace(path)
        _sync_folder(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _sync_folder(folder: Path) -> None:
    """換名也要落到磁碟上。"""
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _split_complete_lines(path: Path, *, allow_partial_tail: bool) -> tuple[list[bytes], bytes | None]:
    """把帳本切成完整列與可選的沒換行尾巴；標頭缺換行或中間列缺換行一律拒收。"""
    with path.open("rb") as handle:
        lines = handle.readlines()
    if not lines or not lines[0].endswith(b"\n") or any(not line.endswith(b"\n") for line in lines[:-1]):
        raise ValueError("帳本是空的或有一列沒寫完")
    if not lines[-1].endswith(b"\n"):
        if not allow_partial_tail:
            raise ValueError("帳本是空的或有一列沒寫完")
        return lines[:-1], lines[-1]
    return lines, None


def _save_partial_tail(path: Path, tail: bytes) -> None:
    """斷電留下的沒寫完尾巴先存成旁檔再截除，保留破尾證據（3b 07）。"""
    evidence = path.with_name(f"{path.name}.partial-tail")
    with evidence.open("ab") as handle:
        handle.write(tail + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def truncate_rows(path: Path, header: MaterialGradientHeader, keep: int) -> None:
    """只留標頭與前 ``keep`` 列（接續時丟掉沒寫完的半輪或斷電半列）；破尾先留證據，截完整本再驗一次。"""
    _current(path, header)
    require_direct(path.parent)
    lines, tail = _split_complete_lines(path, allow_partial_tail=True)
    _, rows = read_ledger(path, expected_header=header, allow_partial_tail=True)
    if not 0 <= keep <= len(rows):
        raise ValueError(f"要留的列數 {keep} 不在 0～{len(rows)}")
    if tail is not None:
        _save_partial_tail(path, tail)
    size = sum(len(line) for line in lines[:keep + 1])
    with path.open("r+b") as handle:
        handle.truncate(size)
        handle.flush()
        os.fsync(handle.fileno())
    read_ledger(path, expected_header=header)


def trim_partial_tail(path: Path, header: MaterialGradientHeader) -> tuple[MaterialGradientHeader, tuple[MaterialGradientRow, ...]]:
    """接續讀回前若尾端有斷電半列，先驗前面所有完整列、存證並截除破尾，再回完整列。截尾是寫檔：舊帳本連讀都不往下走。"""
    _current(path, header)
    parsed = read_ledger(path, expected_header=header, allow_partial_tail=True)
    if not path.read_bytes().endswith(b"\n"):
        truncate_rows(path, header, len(parsed[1]))
    return parsed


def read_ledger(path: Path, *, expected_header: MaterialGradientHeader | None = None, legacy: bool = False,
                allow_partial_tail: bool = False) -> tuple[MaterialGradientHeader, tuple[MaterialGradientRow, ...]]:
    """逐列驗型別與順序；給了預期標頭就逐格比（替身換了、設定換了、評分常數換了都拒收）。壞列一律報錯，不捨棄。

    標頭先看版本：不是這一版（例如 v1）就拒收、訊息講明版本，不做舊版相容；v2 另外講明少了評分常數指紋；
    v4／v5 是六類目標之前的帳本、v6 是舊低頻尺，都講明要重跑。``legacy=True`` 供報告與舊終點唯讀重建，照舊版列形狀驗。
    現行版評分常數指紋不同時，說明輸入、程式版本或處理器環境不同；舊版才說明六類目標換版。
    ``allow_partial_tail=True`` 只供接續截回時驗前面所有完整列（斷電留下的沒換行尾列交由 :func:`truncate_rows` 存證並截除）。
    """
    lines, _ = _split_complete_lines(path, allow_partial_tail=allow_partial_tail)
    document = json.loads(lines[0])
    version = document.get("ledger_version") if isinstance(document, dict) else None
    if version == _V2_VERSION:
        raise ValueError(f"帳本版本是 {version!r}，標頭少了評分常數指紋（objective_fingerprint）：計分頻帶或權重改了也認不出來，"
                         f"不能接續；這一版只收 {LEDGER_VERSION}，要重跑")
    if version in LEGACY_LEDGER_VERSIONS and not (legacy and (expected_header is None or expected_header.ledger_version == version)):
        raise ValueError(f"帳本版本是 {version!r}，{_rerun_text(version)}；這一版只收 {LEDGER_VERSION}")
    if version not in (DIRECT_LEDGER_VERSION, LEDGER_VERSION, *LEGACY_LEDGER_VERSIONS):
        raise ValueError(f"帳本版本是 {version!r}，這一版只收 {LEDGER_VERSION}；舊版帳本不做相容，要重跑")
    refuse_null_rule(document, "帳本")
    header = MaterialGradientHeader.model_validate_json(lines[0])
    if expected_header is not None and header != expected_header:
        differing = sorted(name for name in MaterialGradientHeader.model_fields
                           if getattr(header, name) != getattr(expected_header, name))
        reason = _rerun_text(version) if version in LEGACY_LEDGER_VERSIONS else CONSTANTS_RERUN_TEXT
        # 點名散射換過的是哪幾筆（Fable L2：摘要收整份構造清單，含這一場走不到的，不點名看不出是哪一筆擋住）。
        moved = sorted(key for key in {**header.scattering_digests, **expected_header.scattering_digests}
                       if header.scattering_digests.get(key) != expected_header.scattering_digests.get(key))
        note = ("；搜尋用的評分程式跟當時不同或舊帳本還沒記錄，要從頭重跑" if "program_fingerprint" in differing else
                f"；{reason}" if "objective_fingerprint" in differing else
                f"；材料自己帶的散射換過（{'、'.join(moved)}；或這一版起才算進評分），要重跑" if "scattering_digests" in differing else "")
        raise ValueError(f"帳本標頭跟這一次對不上：{differing}{note}")
    rows = tuple(MaterialGradientRow.model_validate_json(line) for line in lines[1:])
    check_rows(header, rows)
    return header, rows
