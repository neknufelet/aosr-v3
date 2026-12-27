"""換樣板的帳本 ``templates.jsonl``（#561 庚三）：JSONL，第一列標頭、之後每列一步；現在的整房配置只住這裡。

手法照庚二帳本（θ 存 float.hex、每列寫完 flush 與 fsync、讀回逐列驗型別與列序、給了預期標頭就逐格比），
但庚二的 v4 帳本 ``ledger.jsonl`` 一個位元都不動：換樣板會換掉一面的構造，θ 的版面（變數名與個數）跟著變，所以這裡的
**每一列都自帶**配置 ``surfaces``（每面面代號與 preset id，不貼是 None）、``variable_names`` 與 ``theta_hex``，讀回不靠標頭的版面。

標頭綁替身身分（輸入雜湊、網格雜湊、物理身分）、完整設定指紋（含 ``[templates]``，``full_fingerprint``）、評分常數指紋、
開始換樣板時 ``ledger.jsonl`` 整份的 SHA-256（庚二帳本已收尾才准開始；它變了就接不上）、起點配置，與六面方案原本那面牆的
材料摘要（任何一面都可能換成「不貼」，所以六面都綁；這一格比派工單多，理由同辛三審查補的 ``kept_digests``）。

每一輪：快速評分（``quick_score``，每個（面, 目標）一列）→ 基準重調（``baseline_retune``）→ 每個進重調的候選一段重調
（``candidate_retune``，第一列就是它快速評分那一點）→ 一列決定（``template_decision``）；沒開的輪只有決定那一列。
每段重調的最後一列帶停止原因、最後一次試的步長與這段求值次數；整段最後一列（決定列）帶換樣板的停止原因。
快速評分列另帶 ``swapped_retunable``：換過去那一面有沒有空腔變數（24K、96K 的樣板沒有空氣層、「不貼」沒有變數，都是 false
＝「無可重調變數」）；讀回時從那一列自己的變數名重算比對，記錯就拒收。
決定列的 ``seconds`` 是整輪的牆鐘秒數，總時間＝各決定列 ``seconds`` 加總（只在一輪寫完決定列時比上限、不看牆鐘）。

v2（#561 壬一，老闆 2026-10-30 拍 B）：梯度目標加了大峰的平滑代理項。每列的 ``value`` 是新合分，另帶
``screening_total``（舊合分）與三分項（主位起伏、座位穩健性、代理），跟庚二帳本 v5 同一個形狀；評分常數指紋跟著換。
v1 帳本接續一律拒收（訊息講明梯度目標加了大峰代理項）；只有報告（``legacy=True``）准讀 v1（兩分項、沒有舊合分）。

v4（#2142）：低頻那一類換成跟正式評分同一把的三項低頻尺，跟庚二帳本 v7 同一個形狀；v3（六類、舊低頻尺）只准報告讀。

#990（版本不升）：標頭多一格安裝方式 ``mount``，抄庚二帳本標頭；剛背不寫（逐位等於加這一格之前）、缺這一格讀成剛背。
換樣板沿用這一次搜尋的安裝方式（不列舉安裝方式）。

#1795（版本不升）：每一列、每個進重調的候選與重調後的基準多一格左右聲道差的超線旗標，同庚二帳本；沒有不寫、缺了讀成沒記。
#2176（版本不升）：標頭抄庚二帳本的單步改善早停門檻與重調步數上限，重調段照它逐步重算（``check_retune_stops``）；沒有不寫、缺了讀成沒有這條規則。

#2146（版本不升）：候選的快速評分列與它的重調首列是同一點，讀回時分數與旗標要一樣，同庚二帳本共用一支核對。

v5（#2208）：直接求解寫的帳本，標頭與每一列多的格子同庚二帳本 v8；v1～v4 是舊替身流程留下的，只准讀。
"""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, Final, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from aosr.config.material_gradient import MOUNT_RIGID, NONE_TARGET, MaterialGradientSettings, Mount, is_fixed_target
from aosr.gradient.descent_stop import STOP_REASONS, RuleSteps, RuleStop, check_retune_stops, check_rule_pair, refuse_null_rule
from aosr.gradient.descent import Components, DescentResult, SolveNote
from aosr.gradient.material_gradient_ledger import (
    CONSTANTS_RERUN_TEXT, OLD_RULER_RERUN_TEXT, PROXY_RERUN_TEXT, DirectSolve, ScoreConstants, SolvedRow, check_row_ties, check_same_point,
    check_scores, check_solved_rows, neighbours_at_one_point, solved_fields,
)
from aosr.gradient.folder_files import TEMPLATES_FILE, refuse_write_into, require_direct, require_writable_version
from aosr.gradient.matching_floor import accepted_index, check_decision_flags, check_flags_recorded
from aosr.gradient.fixed_surfaces import (
    AllowedTargets, FixedSurfaces, MaxDepths, ZoneRanges, check_surface_left, fixed_targets_of,
)
from aosr.gradient.ties import Ties, check_ties_in_surfaces, tie_followers
from aosr.gradient.template_rules import (
    CANDIDATE_SEPARATOR, TEMPLATE_STOP_MAX_EVALUATIONS, TEMPLATE_STOP_MAX_ROUNDS,
    TEMPLATE_STOP_MAX_SECONDS, TEMPLATE_STOP_NO_ALTERNATIVES, TEMPLATE_STOP_NO_IMPROVEMENT,
    TEMPLATE_STOP_NO_IMPROVEMENT_TIED, TEMPLATE_STOP_REASONS,
    QuickScore, Surfaces, alternatives, next_round_bound, preset_for_target, retune_count, target_of,
)


TEMPLATE_LEDGER_VERSION: Final = "aosr.material_gradient_templates.v4"
# 直接求解寫的（#2208）；上面那一版與更舊的都是舊替身流程，只准讀。
DIRECT_TEMPLATE_LEDGER_VERSION: Final = "aosr.material_gradient_templates.v5"
# 六類、舊低頻尺（#2142 之前）：唯讀，接續與寫入拒收。
OLD_RULER_TEMPLATE_LEDGER_VERSION: Final = "aosr.material_gradient_templates.v3"
# 六類之前的低頻版（已有大峰代理項）：唯讀，接續與寫入拒收。
LEGACY_TEMPLATE_LEDGER_VERSION: Final = "aosr.material_gradient_templates.v2"
PRE_PROXY_TEMPLATE_LEDGER_VERSION: Final = "aosr.material_gradient_templates.v1"
LEGACY_TEMPLATE_LEDGER_VERSIONS: Final = (OLD_RULER_TEMPLATE_LEDGER_VERSION, LEGACY_TEMPLATE_LEDGER_VERSION, PRE_PROXY_TEMPLATE_LEDGER_VERSION)
_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
_SHA256 = r"^[0-9a-f]{64}$"
TemplatePhase = Literal["quick_score", "baseline_retune", "candidate_retune", "template_decision"]
SegmentPhase = Literal["baseline_retune", "candidate_retune"]
_SEGMENTS: Final = frozenset(("baseline_retune", "candidate_retune"))
_CANDIDATE: Final = re.compile(rf"^(?P<surface>.+){re.escape(CANDIDATE_SEPARATOR)}(?P<target>(?:fixed:)?[a-z][a-z0-9_]*)$")


def _rerun_text(version: object) -> str:
    """舊版換樣板帳本不能接續的那一句（同庚二帳本）：v3 只差低頻那把尺，更舊的是六類目標之前。"""
    return OLD_RULER_RERUN_TEXT if version == OLD_RULER_TEMPLATE_LEDGER_VERSION else f"六類目標之前的帳本；{PROXY_RERUN_TEXT}"


class TemplateHeader(DirectSolve):
    """帳本第一列：替身身分、完整設定指紋、評分常數指紋、庚二帳本摘要、起點配置、六面原牆材料摘要、安裝方式
    （剛背不寫、缺這一格讀成剛背）。"""

    model_config = _FROZEN
    ledger_version: Literal["aosr.material_gradient_templates.v5", "aosr.material_gradient_templates.v4", "aosr.material_gradient_templates.v3", "aosr.material_gradient_templates.v2", "aosr.material_gradient_templates.v1"]
    input_hash: str = Field(min_length=1)
    mesh_hash: str = Field(min_length=1)
    physics_identity: str = Field(min_length=1)
    settings_fingerprint: str = Field(pattern=_SHA256)
    objective_fingerprint: str = Field(pattern=_SHA256)
    program_fingerprint: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    base_ledger_sha256: str = Field(pattern=_SHA256)
    initial_surfaces: tuple[tuple[str, str | None], ...] = Field(min_length=1)
    kept_digests: dict[str, str]
    # v2 必帶、v1 沒有：分數常數抄庚二帳本標頭那一份（讀回時逐列重算兩個分數恆等式）。
    score_constants: ScoreConstants | None = None
    mount: Mount = Field(default=MOUNT_RIGID, exclude_if=lambda value: value == MOUNT_RIGID)
    fixed_surfaces: FixedSurfaces = Field(default_factory=dict, exclude_if=lambda value: not value)
    max_depths: MaxDepths = Field(default_factory=dict, exclude_if=lambda value: not value)

    boundary_patches: tuple[tuple[str, str], ...] = Field(default=(), exclude_if=lambda value: not value)
    # #1082 段 2-3b（版本不升）：每區准用清單（已展開到面片）與清單裡固定材料的材料摘要；沒有清單不寫（逐位等於加這兩格之前）。
    allowed_targets: AllowedTargets = Field(default_factory=dict, exclude_if=lambda value: not value)
    fixed_candidate_digests: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    # #1206（版本不升）：綁定表抄庚二帳本標頭；空表不寫（逐位等於加這一格之前）、缺這一格讀成不綁。重播照這一格算單位。
    ties: Ties = Field(default=(), exclude_if=lambda value: not value)
    # #1199（版本不升）：每一區自己的可調範圍抄庚二帳本標頭（已展開到面片）；沒有不寫（逐位等於加這一格之前）。
    ranges: ZoneRanges = Field(default_factory=dict, exclude_if=lambda value: not value)
    # 逐塊審主線第三步高 3b-02（版本不升）：帶自己散射的材料的散射摘要抄庚二帳本標頭；沒有不寫（逐位等於加這一格之前）。
    scattering_digests: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    # #2176（版本不升）：單步改善早停的門檻與重調步數上限抄庚二帳本標頭；沒有這條規則不寫（逐位等於加這一格之前）。
    retune_improvement_stop: RuleStop | None = Field(default=None, exclude_if=lambda value: value is None)
    retune_max_steps: RuleSteps | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _surfaces(self) -> Self:
        ids = [surface_id for surface_id, _ in self.initial_surfaces]
        if len(set(ids)) != len(ids) or sorted(self.kept_digests) != sorted(ids):
            raise ValueError("起點配置的面代號不可重複，原牆摘要要恰好每一面一個")
        check_surface_left(self.fixed_surfaces, ids)  # 至少留一面可換，照起點配置的面片核（#2026 第二棒 R1）
        if (self.score_constants is None) != (self.ledger_version == PRE_PROXY_TEMPLATE_LEDGER_VERSION):
            raise ValueError(f"{TEMPLATE_LEDGER_VERSION} 的標頭要記分數常數（score_constants），上一版沒有")
        if self.ledger_version == LEGACY_TEMPLATE_LEDGER_VERSION and self.score_constants is not None and self.score_constants.category_weights is not None:
            raise ValueError("舊 v2 標頭沒有六類 category_weights")
        if self.ledger_version in (DIRECT_TEMPLATE_LEDGER_VERSION, TEMPLATE_LEDGER_VERSION, OLD_RULER_TEMPLATE_LEDGER_VERSION) and (
                self.score_constants is None or self.score_constants.category_weights is None):
            raise ValueError("六類 v5／v4／v3 標頭缺 category_weights")
        if self.score_constants is not None and self.score_constants.same_ruler != (
                self.ledger_version in (DIRECT_TEMPLATE_LEDGER_VERSION, TEMPLATE_LEDGER_VERSION)):
            raise ValueError("v5、v4 標頭記三項低頻尺的三軸權重；v3 與更舊的是舊低頻尺")
        self.check_direct(self.ledger_version == DIRECT_TEMPLATE_LEDGER_VERSION, self.input_hash, self.program_fingerprint)
        if set(fixed_targets_of(self.allowed_targets)) != set(self.fixed_candidate_digests):
            raise ValueError("標頭的固定材料摘要要恰好是准用清單裡每一個 fixed:<代號> 各一個")
        if any(face not in ids or face in self.fixed_surfaces for face in self.allowed_targets):
            raise ValueError("准用清單的面要在起點配置裡、而且不是固定面")
        check_ties_in_surfaces(self.ties, [name for name in ids if name not in self.fixed_surfaces], "起點配置可換")
        if any(face not in ids or face in self.fixed_surfaces for face in self.ranges):
            raise ValueError("可調範圍的面要在起點配置裡、而且不是固定面")
        check_rule_pair(self)
        return self


class TemplateOutcome(BaseModel):
    """一個進重調的候選：代號、快速評分的值、重調後的值、改善（基準重調後的值減它）。"""

    model_config = _FROZEN
    candidate: str = Field(pattern=_CANDIDATE.pattern)
    quick_value: float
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


class TemplateDecision(BaseModel):
    """一輪的決定：基準重調後的值（沒開是 None）、快速評分幾個、進重調的候選結果（照重調順序）、門檻、接受了誰、
    這一輪與累計的求值次數、下一輪最壞要幾次（有算才記）。"""

    model_config = _FROZEN
    baseline_value: float | None
    quick_count: int = Field(ge=0, strict=True)
    outcomes: tuple[TemplateOutcome, ...]
    threshold: float = Field(gt=0.0)
    accepted: str | None
    round_evaluations: int = Field(ge=0, strict=True)
    total_evaluations: int = Field(ge=0, strict=True)
    next_round_bound: int | None = Field(ge=1, strict=True)
    rejected_quick: tuple[str, ...] = ()
    baseline_floor_breached: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [outcome.candidate for outcome in self.outcomes]
        if len(set(names)) != len(names):
            raise ValueError("同一輪進重調的候選不可重複")
        opened = self.quick_count > 0
        if (self.baseline_value is not None) != opened or (bool(self.outcomes) != opened and len(self.rejected_quick) != self.quick_count):
            raise ValueError("開了的輪（快速評分至少一個）才有基準與候選結果，沒開的輪都沒有")
        if not 0 <= self.round_evaluations <= self.total_evaluations:
            raise ValueError("這一輪的求值次數不可大於累計")
        if not opened and self.round_evaluations != 0:
            raise ValueError("沒開的輪求值只能是 0 次")
        if len(set(self.rejected_quick)) != len(self.rejected_quick) or len(self.rejected_quick) > self.quick_count:
            raise ValueError("不可估快速評分代號重複或多於快速評分總數")
        if len(self.outcomes) > self.quick_count - len(self.rejected_quick):
            raise ValueError("進重調的候選不可多於快速評分的個數")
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


def _canonical_hex(value: tuple[str, ...]) -> tuple[str, ...]:
    for encoded in value:
        try:
            number = float.fromhex(encoded)
        except (OverflowError, ValueError) as error:
            raise ValueError("必須是有限的 float.hex") from error
        if not math.isfinite(number) or number.hex() != encoded:
            raise ValueError("必須是正規化的有限 float.hex")
    return value


class TemplateRow(SolvedRow):
    """一列：全帳本第幾列（從 0 起連號）、階段、第幾輪、哪個候選、這一列的配置與變數名、θ（float.hex）、值（新合分）、
    舊合分與三分項、梯度範數、步長、秒數、停止原因、最後一次試的步長、這段求值次數、決定。

    v2 列帶 ``screening_total`` 與三分項；上一版（v1，只准報告讀）沒有舊合分、只有兩分項，由標頭版本決定。

    快速評分列帶候選、不帶梯度範數與步長；兩種重調段帶梯度範數與步長，停止原因、最後一次試的步長與這段求值次數三格
    同進同出、只在每段的最後一列；候選重調帶候選；決定列帶決定，停止原因只認換樣板那一組、只在整段最後一列。
    """

    model_config = _FROZEN
    step: int = Field(ge=0, strict=True)
    phase: TemplatePhase
    round: int = Field(ge=0, strict=True)
    candidate: str | None
    surfaces: tuple[tuple[str, str | None], ...] = Field(min_length=1)
    variable_names: tuple[str, ...]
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
    decision: TemplateDecision | None
    swapped_retunable: bool | None = Field(strict=True)
    unestimable_trials: int = Field(default=0, ge=0, strict=True)
    rejected_quick: tuple[str, ...] = ()
    rejected_candidates: tuple[str, ...] = ()
    matching_floor_breached: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)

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
            raise ValueError("舊合分與三分項同進同出（v2）；上一版的列只有兩分項、沒有舊合分")
        with_candidate = self.phase in ("quick_score", "candidate_retune")
        if (self.candidate is not None) != with_candidate:
            raise ValueError(f"{self.phase} 列{'要' if with_candidate else '不'}帶候選代號")
        if (self.decision is not None) != (self.phase == "template_decision"):
            raise ValueError("決定只在決定列")
        if len(self.theta_hex) != len(self.variable_names):
            raise ValueError(f"θ 長度 {len(self.theta_hex)} 不等於變數數 {len(self.variable_names)}")
        _check_layout(self.surfaces, self.variable_names)
        if self.phase == "quick_score":
            expected = swapped_retunable(self.candidate, self.variable_names)
            ambiguous = self.swapped_retunable is False and _has_ambiguous_non_depth_extra(self.candidate, self.variable_names)
            legacy_plate = self.swapped_retunable is True and _legacy_two_var_plate(self.candidate, self.variable_names)
            if self.swapped_retunable != expected and not legacy_plate and not ambiguous:
                raise ValueError(f"{self.phase} 列的「換過去那面有沒有可重調變數」要是 {expected}，記的是 {self.swapped_retunable}")
        elif self.swapped_retunable is not None:
            raise ValueError(f"{self.phase} 列的「換過去那面有沒有可重調變數」要是 None，記的是 {self.swapped_retunable}")
        segment = self.phase in _SEGMENTS
        if (self.gradient_norm is not None) != segment or (self.step_size is not None) != segment:
            raise ValueError("梯度範數與步長只在重調段的列")
        if segment:
            if self.stop_reason is not None and self.stop_reason not in STOP_REASONS:
                raise ValueError(f"重調段的停止原因只認 {list(STOP_REASONS)}")
            if len({self.stop_reason is None, self.final_trial_step is None, self.evaluations is None}) != 1:
                raise ValueError("停止原因、最後一次試的步長與這段求值次數要同在一列")
            return self
        if self.final_trial_step is not None or self.evaluations is not None:
            raise ValueError("最後一次試的步長與求值次數只在重調段的最後一列")
        allowed = TEMPLATE_STOP_REASONS if self.phase == "template_decision" else ()
        if self.stop_reason is not None and self.stop_reason not in allowed:
            raise ValueError(f"{self.phase} 列的停止原因只認 {list(allowed)}")
        return self

    def theta(self) -> tuple[float, ...]:
        return tuple(float.fromhex(encoded) for encoded in self.theta_hex)

    def is_legacy(self) -> bool:
        """六類之前的 v1／v2 列：兩／三個低頻分項。"""
        return len(self.components) != 11

    def scores(self) -> tuple[float, float, Components]:
        """v2 列的（新合分, 舊合分, 三分項）；上一版的列拒收。"""
        components = self.components
        if self.screening_total is None or len(components) not in (3, 11):
            raise ValueError(f"第 {self.step} 列是上一版換樣板帳本的列（沒有大峰代理）；{PROXY_RERUN_TEXT}")
        if any(x is None for x in components):
            raise ValueError("不可估類別不可寫列：J 與 product 必須有限")
        return self.value, self.screening_total, tuple(x for x in components if x is not None)

    def proxy_db(self) -> float | None:
        """舊低頻帳本（v2）的大峰代理（dB）；更舊的沒有，六類的列看分項自己那幾格，都是 None。"""
        return self.components[2] if self.screening_total is not None and self.is_legacy() else None


def _surface_vars(candidate: str | None, names: Sequence[str]) -> tuple[str, list[str]]:
    match = _CANDIDATE.match(str(candidate))
    if match is None:
        raise ValueError(f"候選代號 {candidate} 不是「面代號->目標」")
    surface = match.group("surface")
    return match.group("target"), [name.split(".", 1)[1] for name in names if name.split(".", 1)[0] == surface]


def _layer_and_field(variable: str) -> tuple[int | None, str]:
    layer_part, _, field = variable.partition(".")
    if layer_part.startswith("layer") and layer_part[5:].isdigit():
        return int(layer_part[5:]), field
    return None, field


def _legacy_two_var_plate(candidate: str | None, names: Sequence[str], *,
                          settings: MaterialGradientSettings | None = None) -> bool:
    """舊版換樣板帳本把兩格（無空腔、第二格不可重調）誤記成 swapped_retunable=True 的情況（3b 16 相容判別）。"""
    _, surface_vars = _surface_vars(candidate, names)
    return len(surface_vars) == 2 and not swapped_retunable(candidate, names, settings=settings)


def _has_ambiguous_non_depth_extra(candidate: str | None, names: Sequence[str]) -> bool:
    """無空腔但有非板厚其他參數（如縫寬、孔徑）時，沒給 settings 無法分辨該參數是否離散（有 choices_m 時不可重調）。"""
    target, surface_vars = _surface_vars(candidate, names)
    if len(surface_vars) <= 1 or target == NONE_TARGET or is_fixed_target(target):
        return False
    wool_layer, _ = _layer_and_field(surface_vars[0])
    has_non_depth = False
    for variable in surface_vars[1:]:
        layer_index, field = _layer_and_field(variable)
        if field == "thickness_m" and wool_layer is not None and layer_index is not None and layer_index > wool_layer:
            return False
        if field != "thickness_m":
            has_non_depth = True
    return has_non_depth


def swapped_retunable(candidate: str | None, names: Sequence[str], *,
                      settings: MaterialGradientSettings | None = None) -> bool:
    """候選換過去的那一面在重調階段有沒有可重調變數（空腔，或連續且不佔深度的其他參數；3b 16）。候選代號不合格式就拒收。"""
    target, surface_vars = _surface_vars(candidate, names)
    if len(surface_vars) <= 1 or target == NONE_TARGET or is_fixed_target(target):
        return False
    if settings is not None:
        family = settings.family_by_id(target)
        core = len(surface_vars) - len(family.extra)
        return core == 2 or any(item.choices_m is None and not item.counts_depth for item in family.extra)
    wool_layer, _ = _layer_and_field(surface_vars[0])
    for variable in surface_vars[1:]:
        layer_index, field = _layer_and_field(variable)
        if field != "thickness_m" or (wool_layer is not None and layer_index is not None and layer_index > wool_layer):
            return True
    return False


def _check_layout(surfaces: Surfaces, names: Sequence[str]) -> None:
    """變數名的版面：照面序、不貼與固定面沒有變數、有樣板的面至少一格（棉厚，後接空腔與其他可調參數；3a 替-16、3b 03）。"""
    ids = [surface_id for surface_id, _ in surfaces]
    if len(set(ids)) != len(ids):
        raise ValueError(f"面代號重複：{ids}")
    position = 0
    for surface_id, preset_id in surfaces:
        count = 0
        while position < len(names) and names[position].startswith(f"{surface_id}."):
            position += 1
            count += 1
        constant = preset_id is None or is_fixed_target(preset_id)
        if (constant and count) or (not constant and count < 1):
            raise ValueError(f"面 {surface_id}（preset {preset_id}）的變數個數 {count} 不合：不貼與整塊換成固定材料的面"
                             "沒有變數，有樣板的面至少要有厚度變數")
    if position != len(names):
        raise ValueError(f"變數名沒有照面序排、或有不屬於任何面的變數：{list(names)}")


class TemplateStart(NamedTuple):
    """換樣板的起點：庚二帳本收尾那一列的配置、θ（float.hex）、值（新合分）、舊合分、三分項與超線旗標（沒記是 None）、
    直接求解的殘差與修正步數（不是直接求解是 None）。"""

    surfaces: Surfaces
    theta_hex: tuple[str, ...]
    value: float
    screening_total: float
    components: Components
    matching_floor_breached: bool | None = None
    solve: SolveNote | None = None


# ---- 造列 ----

def _row(**fields: object) -> TemplateRow:
    blank: dict[str, object] = {"candidate": None, "gradient_norm": None, "step_size": None, "stop_reason": None,
                                "final_trial_step": None, "evaluations": None, "decision": None,
                                "swapped_retunable": None}
    return TemplateRow.model_validate({**blank, **fields})


def quick_row(step: int, round: int, score: QuickScore, *,
              settings: MaterialGradientSettings | None = None) -> TemplateRow:
    """快速評分一列：換過去的配置、變數名、θ、值、舊合分與三分項、秒數。"""
    return _row(step=step, phase="quick_score", round=round, candidate=score.candidate_id, surfaces=score.surfaces,
                variable_names=score.variable_names, theta_hex=tuple(float(value).hex() for value in score.theta),
                value=score.value, screening_total=score.screening_total, components=score.components,
                seconds=score.seconds, matching_floor_breached=score.matching_floor_breached, **solved_fields(score.solve),
                swapped_retunable=swapped_retunable(score.candidate_id, score.variable_names, settings=settings))


def segment_rows(result: DescentResult, phase: SegmentPhase, first_step: int, *, round: int, surfaces: Surfaces,
                 variable_names: tuple[str, ...], candidate: str | None = None) -> tuple[TemplateRow, ...]:
    """一段重調的每一步換成帳本列；停止原因、最後一次試的步長與求值次數只放在這一段的最後一列。"""
    last = len(result.steps) - 1
    return tuple(_row(
        step=first_step + offset, phase=phase, round=round, candidate=candidate, surfaces=surfaces,
        variable_names=variable_names, theta_hex=tuple(value.hex() for value in item.theta), value=item.value,
        screening_total=item.screening_total, components=item.components, gradient_norm=item.gradient_norm, step_size=item.step_size, seconds=item.seconds,
        stop_reason=result.stop_reason if offset == last else None,
        final_trial_step=result.final_trial_step if offset == last else None,
        evaluations=result.evaluations if offset == last else None,
        unestimable_trials=result.unestimable_trials if offset == last else 0,
        matching_floor_breached=item.matching_floor_breached, **solved_fields(item.solve),
    ) for offset, item in enumerate(result.steps))


def decision_row(step: int, round: int, *, surfaces: Surfaces, variable_names: tuple[str, ...],
                 theta_hex: tuple[str, ...], value: float, screening_total: float, components: Components,
                 seconds: float, decision: TemplateDecision, stop_reason: str | None,
                 breached: bool | None = None, solve: SolveNote | None = None) -> TemplateRow:
    """決定一列：這一輪交出去的配置、θ、值、舊合分與分項、整輪秒數、決定內容；整段停在這一輪時帶換樣板的停止原因。"""
    return _row(step=step, phase="template_decision", round=round, surfaces=surfaces, variable_names=variable_names,
                theta_hex=theta_hex, value=value, screening_total=screening_total, components=components,
                seconds=seconds, stop_reason=stop_reason, decision=decision, matching_floor_breached=breached, **solved_fields(solve))


# ---- 讀回驗證 ----

def _point(row: TemplateRow | TemplateStart) -> tuple[object, ...]:
    return (row.surfaces, row.theta_hex, row.value, row.screening_total, row.components, row.matching_floor_breached)


def _check_segments(rows: Sequence[TemplateRow]) -> None:
    """重調段（同階段、同輪、同候選連在一起的列）的停止原因恰在最後一列（整本帳最後一列可以缺：寫到一半斷掉）；
    同一段的配置與變數名不變。"""
    for index, row in enumerate(rows):
        if row.phase not in _SEGMENTS:
            continue
        following = rows[index + 1] if index + 1 < len(rows) else None
        same = following is not None and (following.phase, following.round, following.candidate) == (
            row.phase, row.round, row.candidate)
        if same and following is not None and (following.surfaces, following.variable_names) != (
                row.surfaces, row.variable_names):
            raise ValueError(f"第 {index + 1} 列：同一段重調的配置或變數名變了")
        if following is None and row.stop_reason is None:
            continue
        if (row.stop_reason is not None) == same:
            raise ValueError(f"第 {index} 列：停止原因只能、而且一定要在每段重調的最後一列")


def _round_blocks(rows: Sequence[TemplateRow]) -> list[list[TemplateRow]]:
    """照輪切塊；輪號從 0 起、每一輪結束（決定列）後下一列的輪號恰好加一。"""
    blocks: list[list[TemplateRow]] = []
    for index, row in enumerate(rows):
        closed = not blocks or blocks[-1][-1].phase == "template_decision"
        expected = (blocks[-1][0].round + 1 if blocks else 0) if closed else blocks[-1][0].round
        if row.round != expected:
            raise ValueError(f"第 {index} 列的輪號 {row.round}，這裡應是第 {expected} 輪（輪號不可跳、不可退，"
                             "決定列必須是那一輪的最後一列）")
        if closed:
            blocks.append([row])
        else:
            blocks[-1].append(row)
    return blocks


def _swapped_surface(start: Surfaces, row: TemplateRow, label: str, settings: MaterialGradientSettings | None,
                     ties: Sequence[tuple[str, str]] = ()) -> None:
    """快速評分列的配置＝起點配置只換候選代號那一個單位：不貼 ⇔ preset 是 None；給了設定還要是那個家族的樣板。
    單位照標頭的綁定表（#1206）：成對兩片是一個單位、代號是面序在前那一片、兩片換成同一個 preset；沒成對的片自己一個單位。"""
    match = _CANDIDATE.match(str(row.candidate))
    if match is None:
        raise ValueError(f"{label}：候選代號 {row.candidate} 不是「面代號->目標」")
    surface, target = match.group("surface"), match.group("target")
    changed = [index for index, (old, new) in enumerate(zip(start, row.surfaces, strict=True)) if old != new]
    ids = [surface_id for surface_id, _ in start]
    followers = tie_followers(ties, ids) if ties else {}
    unit = sorted(index for index, name in enumerate(ids) if name == surface or followers.get(name) == surface)
    preset = row.surfaces[ids.index(surface)][1] if surface in ids and len(row.surfaces) == len(ids) else None
    if ([item[0] for item in row.surfaces] != ids or surface not in ids or surface in followers or changed != unit
            or any(row.surfaces[index][1] != preset for index in unit)):
        raise ValueError(f"{label}：候選 {row.candidate} 的配置不是起點配置只換那一{'個單位' if ties else '面'}")
    if (preset is None) != (target == NONE_TARGET):
        raise ValueError(f"{label}：候選 {row.candidate} 的目標與換上去的 preset {preset} 對不上")
    if settings is not None and preset != preset_for_target(target, settings):
        raise ValueError(f"{label}：候選 {row.candidate} 換上去的 preset {preset} 不是家族 {target} 的樣板")


class _Round(NamedTuple):
    quick: list[TemplateRow]
    baseline: list[TemplateRow]
    candidates: list[tuple[str, list[TemplateRow]]]
    decision: TemplateRow | None


def _split_round(block: Sequence[TemplateRow], label: str) -> _Round:
    """一輪的列序：快速評分×n →（基準重調 →（候選重調）×k）→ 決定，或只有決定；最後一輪可以沒寫完。"""
    decision = block[-1] if block[-1].phase == "template_decision" else None
    body = list(block[:-1] if decision is not None else block)
    quick = []
    while body and body[0].phase == "quick_score":
        quick.append(body.pop(0))
    baseline = []
    while body and body[0].phase == "baseline_retune":
        baseline.append(body.pop(0))
    candidates: list[tuple[str, list[TemplateRow]]] = []
    while body and body[0].phase == "candidate_retune":
        name = str(body[0].candidate)
        segment = []
        while body and body[0].phase == "candidate_retune" and body[0].candidate == name:
            segment.append(body.pop(0))
        candidates.append((name, segment))
    if body:
        raise ValueError(f"{label}：列序必須是快速評分、基準重調、候選重調、決定，第 {body[0].step} 列是 {body[0].phase}")
    rejected = block[0].rejected_quick
    if ((baseline or candidates) and not quick and not rejected) or (candidates and not baseline):
        raise ValueError(f"{label}：要先有快速評分才有基準重調、先有基準重調才有候選重調")
    if decision is not None and quick and not candidates and decision.decision is not None and not decision.decision.outcomes:
        raise ValueError(f"{label}：快速評分過的輪要有候選重調才能決定")
    return _Round(quick, baseline, candidates, decision)


def _check_round(block: Sequence[TemplateRow], start: TemplateRow | TemplateStart | None, start_surfaces: Surfaces,
                 settings: MaterialGradientSettings | None, fixed_surfaces: Mapping[str, str],
                 allowed: Mapping[str, Sequence[str]] | None = None,
                 max_depths: Mapping[str, float] | None = None, ties: Sequence[tuple[str, str]] = ()) -> _Round:
    """一輪的內容：快速評分照「可換的目標」（給了設定）、候選是快速評分前 k 名、各段起點對得上。"""
    label = f"第 {block[0].round} 輪"
    parts = _split_round(block, label)
    if any(row.rejected_quick or row.rejected_candidates for row in block[1:]):
        raise ValueError(f"{label}：不可估證據只能記在本輪第一個有限列")
    names = [str(row.candidate) for row in parts.quick]
    if len(set(names)) != len(names):
        raise ValueError(f"{label}：快速評分的候選重複")
    for row in parts.quick:
        _swapped_surface(start_surfaces, row, label, settings, ties)
    decided = parts.decision.decision if parts.decision is not None else None
    complete = (decided is not None and decided.quick_count > 0) or bool(parts.baseline)
    ranking_available = complete
    if settings is not None:
        wanted = [f"{surface}{CANDIDATE_SEPARATOR}{target}" for surface, target in alternatives(start_surfaces, settings, fixed_surfaces, allowed, max_depths, ties)]
        rejected = block[0].rejected_quick
        if len(set(rejected)) != len(rejected) or any(name not in wanted or name in names for name in rejected):
            raise ValueError(f"{label}：不可估快速評分不是可換目標，或與有效列重複")
        wanted = [name for name in wanted if name not in rejected]
        if names != (wanted if complete else wanted[:len(names)]):
            raise ValueError(f"{label}：快速評分的候選與順序不是這個配置所有可換的目標")
        ranking_available = complete or names == wanted
    if parts.baseline and start is not None and _point(parts.baseline[0])[:2] != _point(start)[:2]:
        raise ValueError(f"{label}：基準重調的起點不是這一輪起點的配置與 θ")
    if parts.baseline and parts.baseline[0].surfaces != start_surfaces:
        raise ValueError(f"{label}：基準重調的配置不是這一輪起點的配置")
    order = sorted(range(len(parts.quick)), key=lambda index: (parts.quick[index].value, index))
    top = [parts.quick[index] for index in order]
    rejected_candidates = block[0].rejected_candidates
    invalid_retune = set(rejected_candidates)
    count = retune_count(settings, len(top)) if settings is not None else (
        len(decided.outcomes) if decided is not None else len(top))
    selected = top[:count]
    if len(invalid_retune) != len(rejected_candidates) or (ranking_available and not invalid_retune.issubset(
            {str(row.candidate) for row in selected})):
        raise ValueError(f"{label}：不可估重調候選不是快速評分前幾名")
    if decided is not None and [(item.candidate, item.quick_value) for item in decided.outcomes] != [
            (str(row.candidate), row.value) for row in selected]:
        raise ValueError(f"{label}：含不可估的候選與快速評分前幾名或數值不同")
    valid_top = [item for item in top if item.candidate not in invalid_retune]
    if [name for name, _ in parts.candidates] != [str(row.candidate) for row in valid_top[:len(parts.candidates)]]:
        raise ValueError(f"{label}：進重調的候選不是快速評分照值由小到大的前幾名")
    if settings is not None and parts.decision is not None and parts.quick and len(parts.candidates) + len(invalid_retune) != retune_count(
            settings, len(parts.quick)):
        raise ValueError(f"{label}：進重調的候選數不是 max_per_round 與快速評分數取小")
    for (name, segment), quick in zip(parts.candidates, valid_top, strict=False):
        if (segment[0].surfaces, segment[0].variable_names, segment[0].theta_hex) != (
                quick.surfaces, quick.variable_names, quick.theta_hex):
            raise ValueError(f"{label}：候選 {name} 的重調起點不是它快速評分那一點")
    return parts


def _check_decision(label: str, parts: _Round, start: TemplateRow | TemplateStart | None, previous_total: int,
                    is_last: bool, ties: Ties) -> TemplateDecision:
    """決定列跟前面的列一致：快速評分數、候選結果、基準值、交出去的點、求值次數、停止原因與下一輪最壞值。"""
    row = parts.decision
    if row is None or row.decision is None:
        raise ValueError(f"{label}的決定列沒有決定")
    decision = row.decision
    first = (parts.quick or parts.baseline or [row])[0]
    invalid_retune = tuple(item.candidate for item in decision.outcomes if item.rejection is not None)
    if first.rejected_quick != decision.rejected_quick or first.rejected_candidates != invalid_retune:
        raise ValueError(f"{label}：不可估候選證據與決定列不同")
    if decision.quick_count != len(parts.quick) + len(decision.rejected_quick):
        raise ValueError(f"{label}：決定列記的快速評分數跟快速評分列數不同")
    quick_values = {str(item.candidate): item.value for item in parts.quick}
    if [(item.candidate, item.quick_value, item.value, item.matching_floor_breached)
            for item in decision.outcomes if item.rejection is None] != [
            (name, quick_values[name], segment[-1].value, segment[-1].matching_floor_breached) for name, segment in parts.candidates]:
        raise ValueError(f"{label}：決定列記的候選、快速評分值、重調後的值或超線旗標跟前面的列不同")
    if parts.baseline and (decision.baseline_value, decision.baseline_floor_breached) != (
            parts.baseline[-1].value, parts.baseline[-1].matching_floor_breached):
        raise ValueError(f"{label}：決定列的基準值或超線旗標不是基準重調最後一列的值")
    if parts.baseline:
        chosen = next((segment for name, segment in parts.candidates if name == decision.accepted), parts.baseline)
        if (*_point(row), row.variable_names) != (*_point(chosen[-1]), chosen[-1].variable_names):
            raise ValueError(f"{label}：決定列交出去的配置、θ、值、舊合分、分項或超線旗標不是"
                             f"{'接受的候選' if decision.accepted else '基準'}重調末列的")
    elif start is not None and _point(row) != _point(start):
        raise ValueError(f"{label}：沒開的輪交出去的配置、θ、值、舊合分、分項與超線旗標必須是起點原樣")
    spent = decision.quick_count + sum(item.rejected_evaluations for item in decision.outcomes) + sum(item[-1].evaluations or 0 for item in (
        parts.baseline, *(segment for _, segment in parts.candidates)) if item)
    if decision.round_evaluations != spent or decision.total_evaluations != previous_total + spent:
        raise ValueError(f"{label}：求值次數跟快速評分數加各段重調記的對不上（或累計沒有逐輪相加）")
    _check_stop_reason(label, row, decision, ties)
    if row.stop_reason is not None and not is_last:
        raise ValueError(f"{label}：帶停止原因的決定列必須是整本帳的最後一列")
    return decision


def _check_stop_reason(label: str, row: TemplateRow, decision: TemplateDecision, ties: Ties) -> None:
    """停止原因要跟決定內容對得上：沒開的輪只能是「沒有可換的樣板」（不記下一輪最壞值）或「求值到上限」（記）；
    開了沒接受只能是「未找到超過門檻」；接受了只能沒有、輪數、總時間、沒有可換的樣板（新配置沒得換，N1）或求值到上限，
    沒停與停在求值上限要記下一輪最壞值。"""
    reason, opened = row.stop_reason, decision.quick_count > 0
    allowed: dict[str | None, bool]
    if not opened:
        allowed = {TEMPLATE_STOP_NO_ALTERNATIVES: False, TEMPLATE_STOP_MAX_EVALUATIONS: True}
    elif decision.accepted is None:
        allowed = {TEMPLATE_STOP_NO_IMPROVEMENT: False}
        if ties:
            allowed[TEMPLATE_STOP_NO_IMPROVEMENT_TIED] = False
    else:
        allowed = {None: True, TEMPLATE_STOP_MAX_ROUNDS: False, TEMPLATE_STOP_MAX_SECONDS: False,
                   TEMPLATE_STOP_NO_ALTERNATIVES: False, TEMPLATE_STOP_MAX_EVALUATIONS: True}
    if reason not in allowed:
        raise ValueError(f"{label}：{'沒開' if not opened else '沒接受' if decision.accepted is None else '接受了候選'}"
                         f"的輪不可記停止原因「{reason}」")
    if (decision.next_round_bound is not None) != allowed[reason]:
        raise ValueError(f"{label}：停止原因「{reason}」{'要' if allowed[reason] else '不'}記下一輪最壞值")


def _check_settings(label: str, row: TemplateRow, decision: TemplateDecision, previous_total: int, seconds: float,
                    settings: MaterialGradientSettings, fixed_surfaces: Mapping[str, str],
                    allowed: Mapping[str, Sequence[str]] | None = None,
                    max_depths: Mapping[str, float] | None = None, ties: Sequence[tuple[str, str]] = ()) -> None:
    """給了設定：門檻、停止原因與下一輪最壞值都要照設定重算得出來，帳本跟設定矛盾就拒收。

    接受了候選的輪照「輪數 → 總時間（各決定列秒數加總，含這一輪）→ 下一輪最壞值放不放得進預算」的順序判停，
    該停沒記（或記了不該記的）都拒收；沒開的輪「沒有可換的樣板」要真的沒有、「求值到上限」要真的放不進。
    """
    reason, limits = row.stop_reason, settings.templates
    if decision.threshold != settings.candidates.improvement_threshold:
        raise ValueError(f"{label}：決定列記的門檻不是設定檔的改善門檻")
    count = len(alternatives(row.surfaces, settings, fixed_surfaces, allowed, max_depths, ties))
    bound = next_round_bound(row.surfaces, settings, fixed_surfaces, allowed, max_depths, ties)
    if decision.quick_count == 0:
        expected = TEMPLATE_STOP_NO_ALTERNATIVES if count == 0 else (
            TEMPLATE_STOP_MAX_EVALUATIONS if bound > limits.max_evaluations - previous_total else None)
    elif decision.accepted is None:
        # 舊帳本有綁定時也寫「單牆候選」，讀回時照收。
        expected = TEMPLATE_STOP_NO_IMPROVEMENT_TIED if ties and reason != TEMPLATE_STOP_NO_IMPROVEMENT else TEMPLATE_STOP_NO_IMPROVEMENT
    elif row.round + 1 >= limits.max_rounds:
        expected = TEMPLATE_STOP_MAX_ROUNDS
    elif seconds > limits.max_seconds:
        expected = TEMPLATE_STOP_MAX_SECONDS
    elif count == 0:  # 接受了候選、新配置沒得換（N1）
        expected = TEMPLATE_STOP_NO_ALTERNATIVES
    else:
        expected = TEMPLATE_STOP_MAX_EVALUATIONS if bound > limits.max_evaluations - decision.total_evaluations else None
    if reason != expected:
        raise ValueError(f"{label}：照設定（輪數上限 {limits.max_rounds}、帳本秒數加總 {seconds} 對上限 {limits.max_seconds}、"
                         f"求值上限 {limits.max_evaluations}）這一輪該記「{expected}」，帳本記的是「{reason}」；帳本與設定矛盾")
    if decision.next_round_bound is not None and decision.next_round_bound != bound:
        raise ValueError(f"{label}：記的下一輪最壞求值次數 {decision.next_round_bound} 跟照設定重算的 {bound} 不同")


def _check_numbers(header: TemplateHeader, rows: Sequence[TemplateRow]) -> None:
    """每一列的分數恆等式，與直解才有的殘差、修正步數。"""
    if header.score_constants is not None:
        check_scores(header.score_constants, rows)
    check_solved_rows(header.residual_limit, rows, "換樣板帳本")


def check_template_rows(header: TemplateHeader, rows: Sequence[TemplateRow], *,
                        settings: MaterialGradientSettings | None = None, start: TemplateStart | None = None,
                        legacy: bool = False) -> None:
    """全帳本連號、面序跟標頭同、每段重調的停止原因恰在最後一列、一輪一輪的列序與決定一致、累計求值次數逐輪相加。
    最後一輪可以沒寫完（接續時丟掉那半輪）。

    給了 ``settings``：快速評分要恰是起點配置所有可換的目標（照順序）、換上去的 preset 是那個家族的樣板、進重調的數目、
    門檻、停止原因、下一輪最壞值與標頭的重調停止規則都要跟設定一致。給了 ``start``（庚二收尾那一點）：配置要等於標頭的起點配置，
    第 0 輪的基準起點（或沒開時交出去的點）要等於它。
    """
    ids = [surface_id for surface_id, _ in header.initial_surfaces]
    if start is not None and start.surfaces != header.initial_surfaces:
        raise ValueError("起點配置跟標頭記的不同")
    component_count = {DIRECT_TEMPLATE_LEDGER_VERSION: 11, TEMPLATE_LEDGER_VERSION: 11, OLD_RULER_TEMPLATE_LEDGER_VERSION: 11, LEGACY_TEMPLATE_LEDGER_VERSION: 3, PRE_PROXY_TEMPLATE_LEDGER_VERSION: 2}[header.ledger_version]
    for index, row in enumerate(rows):
        if len(row.components) != component_count:
            raise ValueError(f"第 {index} 列的形狀跟標頭版本 {header.ledger_version} 不同"
                             f"（分項必須是 {component_count} 格）")
        if row.step != index:
            raise ValueError(f"第 {index} 列的步序是 {row.step}，帳本列必須從 0 連號")
        if any(preset is not None for face, preset in row.surfaces if face in header.fixed_surfaces):
            raise ValueError(f"第 {index} 列的固定面不可換樣板")
        for face, preset in row.surfaces:
            listed = header.allowed_targets.get(face)
            if is_fixed_target(preset) and preset not in header.fixed_candidate_digests:
                raise ValueError(f"第 {index} 列的面 {face} 換成 {preset}，標頭沒記這份固定材料")
            if listed is not None and settings is not None and target_of(preset, settings) not in listed:
                raise ValueError(f"第 {index} 列的面 {face} 不在准用清單 {list(listed)} 裡")
        if [surface_id for surface_id, _ in row.surfaces] != ids:
            raise ValueError(f"第 {index} 列的面序跟標頭的起點配置不同")
        if row.phase == "quick_score":
            if settings is None and _has_ambiguous_non_depth_extra(row.candidate, row.variable_names):
                continue  # 列裡沒有規格選項；唯讀時只能照出帳時的標記顯示。
            expected_retunable = swapped_retunable(row.candidate, row.variable_names, settings=settings)
            if row.swapped_retunable != expected_retunable:
                is_legacy_two = row.swapped_retunable is True and _legacy_two_var_plate(
                    row.candidate, row.variable_names, settings=settings)
                if legacy and is_legacy_two:
                    pass
                elif is_legacy_two:
                    raise ValueError(f"第 {index} 列（{row.candidate}）的可重調標記是舊版格式：這份是舊版算的，要從頭重跑")
                else:
                    raise ValueError(f"第 {index} 列的 swapped_retunable 要是 {expected_retunable}，記的是 {row.swapped_retunable}")
    check_flags_recorded([row.matching_floor_breached for row in rows], "換樣板帳本")
    _check_segments(rows)
    previous: TemplateRow | TemplateStart | None = start
    surfaces, total, seconds = header.initial_surfaces, 0, 0.0
    twice = neighbours_at_one_point(rows, lambda row: (row.surfaces, row.variable_names, row.theta_hex))
    for block in _round_blocks(rows):
        label = f"第 {block[0].round} 輪"
        parts = _check_round(block, previous, surfaces, settings, header.fixed_surfaces, header.allowed_targets,
                             header.max_depths, header.ties)
        # 換樣板沒有取規格列：候選的快速評分列就是它重調首列那一點（_check_round 核過），中間只隔著同一輪別的列。
        twice.extend((row, segment[0]) for row in parts.quick for name, segment in parts.candidates if name == row.candidate)
        if parts.decision is None:
            continue
        decision = _check_decision(label, parts, previous, total, parts.decision is rows[-1], header.ties)
        seconds += parts.decision.seconds
        if settings is not None:
            _check_settings(label, parts.decision, decision, total, seconds, settings, header.fixed_surfaces,
                            header.allowed_targets, header.max_depths, header.ties)
        previous, surfaces, total = parts.decision, parts.decision.surfaces, decision.total_evaluations
    for row in rows if header.ties else ():
        check_row_ties(header.ties, row.variable_names, row.theta_hex, f"換樣板帳本第 {row.step} 列")
    _check_numbers(header, rows)
    check_same_point(twice, "換樣板帳本")
    check_retune_stops(rows, header, "換樣板帳本", settings=settings, legacy=legacy)


def decisions_seconds(rows: Sequence[TemplateRow]) -> float:
    """帳本記的總時間：各決定列的整輪秒數加總（照列序加）。"""
    total = 0.0
    for row in rows:
        if row.decision is not None:
            total += row.seconds
    return total


# ---- 寫與讀 ----

def _write_line(handle: BinaryIO, value: BaseModel) -> None:
    handle.write((json.dumps(value.model_dump(mode="json"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    handle.flush()
    os.fsync(handle.fileno())


def _current(path: Path, header: TemplateHeader) -> None:
    """動檔案之前先判權，同庚二帳本（#2208）。"""
    if header.ledger_version not in (TEMPLATE_LEDGER_VERSION, DIRECT_TEMPLATE_LEDGER_VERSION):
        raise ValueError(f"只寫 {TEMPLATE_LEDGER_VERSION} 的換樣板帳本，收到 {header.ledger_version}；{_rerun_text(header.ledger_version)}")
    require_writable_version("templates", header.ledger_version)
    refuse_write_into(path.parent)


def create_template_ledger(path: Path, header: TemplateHeader) -> None:
    """獨佔建檔（已有檔案即丟錯），只寫標頭；只寫這一版。"""
    _current(path, header)
    checked = TemplateHeader.model_validate(header.model_dump())
    with path.open("xb") as handle:
        _write_line(handle, checked)


def append_template_rows(path: Path, header: TemplateHeader, rows: Sequence[TemplateRow], *,
                         settings: MaterialGradientSettings | None = None, start: TemplateStart | None = None) -> None:
    """接在既有帳本後面寫：先讀回整本（標頭要等於 ``header``），連同新列一起驗，再逐列寫、每列 flush 與 fsync。"""
    _current(path, header)
    _, existing = read_template_ledger(path, expected_header=header, settings=settings, start=start)
    checked = tuple(TemplateRow.model_validate(row.model_dump()) for row in rows)
    check_template_rows(header, (*existing, *checked), settings=settings, start=start)
    with path.open("ab") as handle:
        for row in checked:
            _write_line(handle, row)


def _split_complete_lines(path: Path, *, allow_partial_tail: bool) -> tuple[list[bytes], bytes | None]:
    """把換樣板帳本切成完整列與可選的沒換行尾巴；標頭缺換行或中間列缺換行一律拒收。"""
    with path.open("rb") as handle:
        lines = handle.readlines()
    if not lines or not lines[0].endswith(b"\n") or any(not line.endswith(b"\n") for line in lines[:-1]):
        raise ValueError("換樣板帳本是空的或有一列沒寫完")
    if not lines[-1].endswith(b"\n"):
        if not allow_partial_tail:
            raise ValueError("換樣板帳本是空的或有一列沒寫完")
        return lines[:-1], lines[-1]
    return lines, None


def _save_partial_tail(path: Path, tail: bytes) -> None:
    """斷電留下的沒寫完尾巴先存成旁檔再截除，保留破尾證據（3b 07）。"""
    evidence = path.with_name(f"{path.name}.partial-tail")
    with evidence.open("ab") as handle:
        handle.write(tail + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def truncate_template_rows(path: Path, header: TemplateHeader, keep: int, *,
                           settings: MaterialGradientSettings | None = None, start: TemplateStart | None = None) -> None:
    """只留標頭與前 ``keep`` 列（接續時丟掉沒寫完的半輪或斷電半列）；破尾先留證據，截完整本再驗一次。"""
    _current(path, header)
    require_direct(path.parent)
    lines, tail = _split_complete_lines(path, allow_partial_tail=True)
    _, rows = read_template_ledger(path, expected_header=header, settings=settings, start=start, allow_partial_tail=True)
    if not 0 <= keep <= len(rows):
        raise ValueError(f"要留的列數 {keep} 不在 0～{len(rows)}")
    if tail is not None:
        _save_partial_tail(path, tail)
    size = sum(len(line) for line in lines[:keep + 1])
    with path.open("r+b") as handle:
        handle.truncate(size)
        handle.flush()
        os.fsync(handle.fileno())
    read_template_ledger(path, expected_header=header, settings=settings, start=start)


def read_template_ledger(path: Path, *, expected_header: TemplateHeader | None = None,
                         settings: MaterialGradientSettings | None = None, start: TemplateStart | None = None,
                         legacy: bool = False, allow_partial_tail: bool = False) -> tuple[TemplateHeader, tuple[TemplateRow, ...]]:
    """逐列驗型別與順序；給了預期標頭就逐格比（替身、設定、評分常數、庚二帳本、起點配置、原牆換了都拒收）。
    壞列一律報錯，不捨棄；版本不是這一版就拒收、訊息講明版本（v1 講明梯度目標加了大峰代理項）。
    ``legacy=True`` 供報告與舊終點唯讀重建：v1 不帶預期標頭與起點；v2 可核對預期標頭與起點。``settings``、``start`` 同 :func:`check_template_rows`。
    ``allow_partial_tail=True`` 只供接續截回時驗前面所有完整列（斷電留下的沒換行尾列交由 :func:`truncate_template_rows` 存證並截除）。"""
    lines, _ = _split_complete_lines(path, allow_partial_tail=allow_partial_tail)
    document = json.loads(lines[0])
    version = document.get("ledger_version") if isinstance(document, dict) else None
    legacy_read = legacy and (expected_header is None or expected_header.ledger_version == version)
    # 前代理 v1 保留原本的報告限定；v2 才供既有終點帶起點唯讀重建。
    if version == PRE_PROXY_TEMPLATE_LEDGER_VERSION and (expected_header is not None or start is not None):
        legacy_read = False
    if version in LEGACY_TEMPLATE_LEDGER_VERSIONS and not legacy_read:
        raise ValueError(f"換樣板帳本版本是 {version!r}，{_rerun_text(version)}；這一版只收 {TEMPLATE_LEDGER_VERSION}")
    if version not in (DIRECT_TEMPLATE_LEDGER_VERSION, TEMPLATE_LEDGER_VERSION, *LEGACY_TEMPLATE_LEDGER_VERSIONS):
        raise ValueError(f"換樣板帳本版本是 {version!r}，這一版只收 {TEMPLATE_LEDGER_VERSION}")
    refuse_null_rule(document, "換樣板帳本")
    header = TemplateHeader.model_validate_json(lines[0])
    if expected_header is not None and header != expected_header:
        differing = sorted(name for name in TemplateHeader.model_fields
                           if getattr(header, name) != getattr(expected_header, name))
        reason = _rerun_text(version) if version in LEGACY_TEMPLATE_LEDGER_VERSIONS else CONSTANTS_RERUN_TEXT
        note = ("；搜尋用的評分程式跟當時不同或舊帳本還沒記錄，要從頭重跑" if "program_fingerprint" in differing else
                f"；{reason}" if "objective_fingerprint" in differing else "")
        raise ValueError(f"換樣板帳本標頭跟這一次對不上：{differing}{note}")
    rows = tuple(TemplateRow.model_validate_json(line) for line in lines[1:])
    check_template_rows(header, rows, settings=settings, start=start, legacy=legacy)
    return header, rows


def template_progress(rows: Sequence[TemplateRow]) -> tuple[int, int, str | None]:
    """帳本記的累計求值次數、做完幾輪、收尾的停止原因（沒收尾是 None）。"""
    decisions = [row.decision for row in rows if row.decision is not None]
    stop = rows[-1].stop_reason if rows and rows[-1].phase == "template_decision" else None
    return (decisions[-1].total_evaluations if decisions else 0), len(decisions), stop


def template_ledger_progress(folder: Path) -> tuple[int, int, str | None]:
    """換樣板帳本記的累計求值次數、做完幾輪、收尾的停止原因；沒有帳本是 (0, 0, None)。"""
    path = folder / TEMPLATES_FILE
    if not path.exists():
        return 0, 0, None
    return template_progress(read_template_ledger(path)[1])
