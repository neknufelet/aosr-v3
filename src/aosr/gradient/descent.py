"""第三階段牆面材料的找法：投影梯度下降、取規格與聯合重調空腔（#561；#2208 M1 從 ``material_gradient`` 原樣搬出）。

目標函數由呼叫端給：交回「值與六類讀數、梯度」就能找，不管聲壓是誰算的（完整直解或舊替身）。
連續下降每一步投影到「盒界 ∩ 每面厚度＋空腔 ≤ 總深度上限」（老闆 2026-10-28 回 A）；連續厚度轉合法規格時，
總深度限制在取規格時一起滿足、之後空腔聯合重調，不准各面各自取最近就交付。

設計以「一串面（surfaces）」寫，長度不寫死。θ 是一維浮點陣列，順序照面序、每面先厚度後空腔再接其餘變數，
:func:`design_names` 列出來。精度跟 θ 走；本模組不碰 JAX 全域設定。純函式，沒有命令列、沒有行程、不印東西。
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.material_gradient import DescentSettings, MaterialGradientSettings, exceeds_depth_cap, room_under_fixed
from aosr.gradient.descent_stop import (
    STOP_GRADIENT as STOP_GRADIENT, STOP_MAX_STEPS as STOP_MAX_STEPS, STOP_REASONS as STOP_REASONS, STOP_SMALL_GAIN as STOP_SMALL_GAIN,
    STOP_STEP as STOP_STEP, STOP_UNESTIMABLE as STOP_UNESTIMABLE, StopReason, descent_ended, gains_too_little as gains_too_little,
)
from aosr.gradient.extra_depth import (
    InterfaceMove, KinkedGradient, KinkStep, cavity_with_extras, checked_kinks, cone_projection_any, depth_extras, depth_ranges,
    design_top as design_top, extra_start, extras_total, fits_with_extras, floor_choice, kink_step, layered as layered,
    nearest_choice, project_sum, split_extras as split_extras, stack_exceeds_cap, start_is_moved, within_span,
)
from aosr.gradient.matching_floor import crosses_matching_floor, floor_state
from aosr.gradient.surface_design import SurfaceDesign as SurfaceDesign
from aosr.gradient.ties import Cells, check_tied_equal, check_ties_hold, tied_cells
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays, objective_reading as low_frequency_reading


if TYPE_CHECKING:
    from aosr.gradient.six_category_gpu import SixCategoryChainAux
    from aosr.scoring.six_category_jax import SixCategoryArrays


class SolveNote(NamedTuple):
    """這一次求值的直接求解結果：所有頻點裡最差的相對殘差、最多修正幾步（帳本每列要記）。"""

    max_residual: float
    refinement_steps: int


class SolvedAux(NamedTuple):
    """直接求解的目標交回的分項：六類與兩個總分，外加這一次求解的殘差與修正步數。"""

    categories: SixCategoryArrays
    objective_total: jax.Array
    product_total: jax.Array
    solve: SolveNote


# 候選確認迴圈（``material_gradient_loop``）整場的停止原因，封閉集合；字面只說做過的事：
# 「已確認」只指重調過、跟同上限、同早停重調的基準比過的候選。
LOOP_STOP_NO_IMPROVEMENT: Final = "已確認候選內沒有超過門檻"
LOOP_STOP_NO_CANDIDATES: Final = "沒有候選"
LOOP_STOP_MAX_ROUNDS: Final = "輪數到上限"
LOOP_STOP_MAX_EVALUATIONS: Final = "求值到上限"
LoopStopReason = Literal["已確認候選內沒有超過門檻", "沒有候選", "輪數到上限", "求值到上限"]
LOOP_STOP_REASONS: Final[tuple[LoopStopReason, ...]] = (
    LOOP_STOP_NO_IMPROVEMENT, LOOP_STOP_NO_CANDIDATES, LOOP_STOP_MAX_ROUNDS, LOOP_STOP_MAX_EVALUATIONS)
# 舊鏈仍供低頻控制與既有顯卡入口；正式搜尋只建六類工廠。
type ObjectiveAux = GradientObjectiveArrays | SixCategoryChainAux | SolvedAux
ChainObjective = Callable[[jax.Array], tuple[jax.Array, ObjectiveAux]]
Evaluator = Callable[[jax.Array], tuple[tuple[jax.Array, ObjectiveAux], jax.Array]]
# 低頻控制回舊尺三分項；正式搜尋回低頻三軸、六類與兩個總分。
Components = tuple[float, ...]
# 前三格是低頻那一類的三軸（#2142 起；之前是舊尺的主位起伏、座位穩健性、大峰代理），之後是六類代價、搜尋總分、產品總分。
COMPONENT_NAMES: Final = ("low_frequency_axis_low", "low_frequency_axis_mid", "low_frequency_axis_seat",
    "timbre_cost", "listening_cost", "reflections_cost", "reverberation_cost", "matching_cost",
    "low_frequency_cost", "objective_total", "product_total")


class ObjectiveReading(NamedTuple):
    screening_total: float
    components: Components
    objective_total: float


def objective_reading(aux: ObjectiveAux) -> ObjectiveReading:
    """同次求值讀出低頻三軸與六類；不可估值留在記憶體，有限性閘門擋在寫列之前。

    六類的 ``screening_total`` 是低頻那一類的代價（三項低頻尺三軸相加，跟正式評分同一把）；舊鏈照舊是第一階段兩分項合分。"""
    if isinstance(aux, GradientObjectiveArrays):
        old = low_frequency_reading(aux)
        return ObjectiveReading(old.screening_total, old.components, old.objective_total)
    values = (*aux.categories.low_frequency_axes, *aux.categories[:6], aux.objective_total, aux.product_total)
    components = tuple(float(x) for x in values)
    return ObjectiveReading(float(aux.categories.low_frequency_cost), components, float(aux.objective_total))


def solve_note(aux: ObjectiveAux) -> SolveNote | None:
    """這一次求值的殘差與修正步數；不是直接求解的目標沒有這一格，回 None。"""
    return aux.solve if isinstance(aux, SolvedAux) else None


def estimable(value: jax.Array, aux: ObjectiveAux) -> bool:
    """總值與每個類別都有限，才可接受或落帳；不把 NaN 類別藏在有限總分後。"""
    reading = objective_reading(aux)
    return math.isfinite(float(value)) and math.isfinite(reading.screening_total) and all(
        x is not None and math.isfinite(x) for x in reading.components)


FloatVector = NDArray[np.floating]
StopCheck = Callable[[], bool]
# 一段下降每走完一步叫一次（起點也算一步）；要寫哪裡是外層的事，這裡不認得帳本。
type StepWatch = Callable[[DescentProgress], None]


class Unestimable(ValueError):
    """目前階段不可估，保留已完成的有限列並停止；不寫虛假的候選值。"""


class SearchStopped(Exception):
    """人叫停（停止記號）：在兩次求值之間查到 ``should_stop`` 為真就拋這個，不是停止原因。

    迴圈的停止原因是封閉集合（``LOOP_STOP_REASONS``），「人叫停」不在裡面、不寫進帳本；
    拋出時帳本停在最後一列寫完整的地方，接續照既有規則丟掉沒寫完的半輪重跑。
    """


def check_stop(should_stop: StopCheck | None) -> None:
    """每次求值之前叫一次：給了 ``should_stop`` 而它回真就拋 :class:`SearchStopped`。"""
    if should_stop is not None and should_stop():
        raise SearchStopped("停止記號：在兩次求值之間停下")


class SurfaceSnap(NamedTuple):
    """一個面取了哪個規格：最近的合法厚度、實際取的厚度與空腔、空腔有沒有被切、厚度有沒有退。"""

    surface_id: str
    nearest_thickness_m: float | None
    thickness_m: float | None
    cavity_m: float | None
    cavity_clipped: bool
    thickness_retreated: bool

    @property
    def blocked_by_total_depth(self) -> bool:
        """被總深度上限擋過（空腔被切或厚度退到較薄）。"""
        return self.cavity_clipped or self.thickness_retreated


class SnapResult(NamedTuple):
    """取規格後的可行 θ（與輸入同精度）與每面的取法。"""

    theta: FloatVector
    surfaces: tuple[SurfaceSnap, ...]


class DescentStep(NamedTuple):
    """第幾步（0 是起點）、θ、新合分、舊合分、三分項、投影梯度範數、步長、秒數、左右聲道差超線沒有（沒有六類是 None）、
    直接求解的殘差與修正步數（不是直接求解的是 None）。"""

    step: int
    theta: tuple[float, ...]
    value: float
    screening_total: float
    components: Components
    gradient_norm: float
    step_size: float
    seconds: float
    matching_floor_breached: bool | None = None
    solve: SolveNote | None = None


# 直解下降每一次試探的結果，封閉集合（給外層寫紀錄用；3.2 自己不寫帳）。
TRIAL_ACCEPTED: Final = "收下"
TRIAL_NO_DIRECTION: Final = "沒有會變好的方向"
TRIAL_UNESTIMABLE: Final = "試探點不可估"
TRIAL_CROSSES_FLOOR: Final = "左右聲道會超線"
TRIAL_TOO_SMALL: Final = "真分數降得不夠"
TrialOutcome = Literal["收下", "沒有會變好的方向", "試探點不可估", "左右聲道會超線", "真分數降得不夠"]


class TrialDecision(NamedTuple):
    """直解下降的一次試探：要走第幾步、步長、試探點、預測變化、真分數（沒求值是 None）、結果、每個界面怎麼動、沒動的格。"""

    step: int
    trial: float
    theta: tuple[float, ...]
    predicted: float
    value: float | None
    outcome: TrialOutcome
    moves: tuple[InterfaceMove, ...]
    frozen: tuple[int, ...]


class DescentResult(NamedTuple):
    """最後的 θ（與起點同精度）、每一步紀錄、停止原因、最後一次試的步長、這段一共求了幾次目標。

    ``evaluations`` 數的是真的叫目標（值＋梯度一起算）的次數：起點一次、線搜尋每一個試探一次
    （過了的與沒過的都算）。``decisions`` 是直解下降的每一次試探（:class:`TrialDecision`）；平滑目標那條路不記，是空的。
    """

    theta: FloatVector
    steps: tuple[DescentStep, ...]
    stop_reason: StopReason
    final_trial_step: float
    evaluations: int
    unestimable_trials: int = 0
    decisions: tuple[TrialDecision, ...] = ()


class DescentProgress(NamedTuple):
    """一段下降走到一半：到目前為止的每一步、最後那一步的偏導，與到那一步為止求了幾次、幾次不可估（#2217）。

    從這裡接著走（``resume``）不必再求任何一步：下一步的試探點只看最後那一步的 θ、值、步長、超線旗標與這條偏導。
    平滑目標的那條梯度放在 ``slope.direct``（雙精度存得下每一位），沒有界面。"""

    steps: tuple[DescentStep, ...]
    slope: KinkedGradient
    evaluations: int
    unestimable_trials: int


class DepthLimit(NamedTuple):
    """一面的總深度限制：θ 裡厚度那一格、空腔那一格（沒有空腔層是 None）、「厚度＋空腔」上限（公尺）。

    ``extra_indices``（#1564）是同一面算進總深度的其他參數（板厚）那幾格：上限管「厚度＋空腔＋板厚」，
    加法照「厚度＋空腔」先加、再依序加板厚（:func:`limit_total`）。舊家族是空的，判法逐位照舊；
    ``max_total_m`` 已扣掉不調的層（:attr:`SurfaceDesign.fixed_depth_m`），只拿來產生數值（投影、切空腔），照嚴格比。
    ``fixed_m``／``cap_m`` 是不調的層與原上限（#1468 審查 M1）：收不收由 :func:`limit_exceeds` 把不調的層加回去對原上限判；
    沒有不調的層時 ``cap_m`` 是 None，就拿 ``max_total_m`` 比。"""

    thickness_index: int
    cavity_index: int | None
    max_total_m: float
    extra_indices: tuple[int, ...] = ()
    fixed_m: float = 0.0
    cap_m: float | None = None


def limit_total(values: FloatVector, limit: DepthLimit) -> np.floating:
    """這一面算進總深度的那幾格加起來（在 θ 的精度下）：先厚度＋空腔（沒有空腔層就是厚度），再依序加板厚。"""
    dtype = values.dtype.type
    total: np.floating = values[limit.thickness_index] + (values[limit.cavity_index] if limit.cavity_index is not None
                                                          else dtype(0.0))
    for index in limit.extra_indices:
        total = total + values[index]
    return total


def limit_exceeds(total: np.floating, limit: DepthLimit) -> bool:
    """收不收（#1468 審查 M1）：這一面算進總深度的那幾格加起來（:func:`limit_total`，θ 的精度）加上不調的層，照共用比法
    （:func:`~aosr.gradient.extra_depth.stack_exceeds_cap`）對原上限判；不拿扣過不調的層的 ``max_total_m`` 比。"""
    dtype = total.dtype.type
    return stack_exceeds_cap(total, limit.fixed_m, float(dtype(limit.max_total_m if limit.cap_m is None else limit.cap_m)))


def design_names(designs: Sequence[SurfaceDesign]) -> tuple[str, ...]:
    """θ 每一格的名字 ``<面代號>.<樣板變數名>``，照面序、每面先厚度後空腔；沒有樣板的面不占格。"""
    return tuple(f"{design.surface_id}.{name}" for design in designs for name in design.variables)


def design_bounds(designs: Sequence[SurfaceDesign]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """θ 的盒界（下界, 上界），雙精度；呼叫端照 θ 的精度轉。"""
    lower = [value for design in designs for value in design.lower]
    upper = [value for design in designs for value in design.upper]
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)


def depth_limits(designs: Sequence[SurfaceDesign]) -> tuple[DepthLimit, ...]:
    """每個有樣板的面一條總深度限制（θ 的格號照 :func:`design_names`）；剛性面沒有。"""
    limits = []
    offset = 0
    for design in designs:
        if design.material is None or design.max_total_depth_m is None:
            continue
        cavity = offset + 1 if design.cavity_variable is not None else None
        first = offset + len(design.variables) - len(design.extras)
        extras = tuple(first + index for index, extra in enumerate(design.extras) if extra.depth)
        top = room_under_fixed(design.max_total_depth_m, design.fixed_depth_m)
        fixed = design.fixed_depth_m
        limits.append(DepthLimit(offset, cavity, top, extras, fixed, design.max_total_depth_m if fixed else None))
        offset += len(design.variables)
    return tuple(limits)


def baseline_theta(designs: Sequence[SurfaceDesign], ranged: Collection[str] = ()) -> FloatVector:
    """每面樣板本身的厚度與空腔當起點；超出盒界就拒收（例如 preset 的空腔比家族範圍深）。

    ``ranged`` 是起跑那一族有可調範圍的面片（#1199，``fixed_surfaces.ranged_starts``）：這幾面的樣板值先用換樣板那一把
    （:func:`project_initial`：盒界 ∩ 總深，再取規格）投影進收窄後的範圍，不拒收；樣板本來就在範圍裡、總深也放得下時
    投影不動它（逐位等於樣板）。樣板本來合這一族、只是棉厚被深度切到盒外的（#2162）也這樣投影；本來就不合的照舊拒收。"""
    values: list[float] = []
    for design in designs:
        if design.material is None:
            continue
        own = []
        for name in design.variables:
            layer, field = name.split(".", 1)
            own.append(float(getattr(design.material.layers[int(layer.removeprefix("layer")) - 1], field)))
        moved = start_is_moved(design, own, design.surface_id in ranged)
        values.extend(project_initial(np.asarray(own, dtype=np.float64), design) if moved else own)
    theta = np.asarray(values, dtype=np.float64)
    return checked_theta(theta, designs)


def project_initial(values: FloatVector, design: SurfaceDesign) -> FloatVector:
    """一面的初值（照 ``design.variables`` 的格序）投影進這一面的可行域：盒界 ∩ 總深（:func:`project_to_limits`，精確最近點），
    再取規格（:func:`snap_to_specs`：棉取合法厚度、空腔照總深切）；在 ``values`` 的精度下算、回同精度。

    換樣板（有深度上限或範圍時把家族初值投進新那一面）與有範圍的起跑（:func:`baseline_theta` 的 ``ranged``）共用這一把（#1199）。"""
    values = np.asarray(values)
    selected = (design,)
    lower, upper = design_bounds(selected)
    return snap_to_specs(project_to_limits(values, lower.astype(values.dtype), upper.astype(values.dtype),
                                           depth_limits(selected)), selected).theta


def checked_theta(theta: jax.Array | FloatVector, designs: Sequence[SurfaceDesign]) -> FloatVector:
    """具體值的 θ：一維、長度等於設計變數數、浮點、有限、在盒界內；回 numpy 陣列（精度不變）。"""
    values = np.asarray(theta)
    names = design_names(designs)
    if values.ndim != 1 or values.shape[0] != len(names):
        raise ValueError(f"θ 必須是一維、長度 {len(names)}（{list(names)}），收到形狀 {values.shape}")
    if not np.issubdtype(values.dtype, np.floating):
        raise TypeError(f"θ 必須是浮點陣列，收到 {values.dtype}")
    if not np.all(np.isfinite(values)):
        raise ValueError("θ 必須全是有限數")
    lower, upper = design_bounds(designs)
    outside = [name for name, value, low, high in zip(names, values, lower.astype(values.dtype),
                                                      upper.astype(values.dtype), strict=True)
               if not low <= value <= high]
    if outside:
        raise ValueError(f"θ 超出盒界：{outside}")
    return values


type KinkedEvaluation = tuple[tuple[jax.Array, ObjectiveAux], KinkedGradient]


@dataclass(frozen=True)
class KinkedObjective:
    """直解的求值函式（3.1 交給 3.2 的那一份）：吃雙精度 θ，``evaluate`` 回（（值, 分項）, 帶左右斜率的偏導）。

    外層把求值包好交進來；這裡不知道求解器、裝置或帳本，也不編譯它。``score`` 是只求值不求導的那一支（快速評分用，少解伴隨），
    沒給就用 ``evaluate`` 的值。放得進任何收 :data:`ChainObjective` 的地方：下降（:func:`projected_descent`）、
    空腔重調（:func:`retune_cavities`）與換樣板看到它就走折點選邊那條路。求解資源在外層手上，淘汰的那一份用完就放（:func:`holds_device`）。"""

    aosr_holds_device: ClassVar[bool] = True
    evaluate: Callable[[FloatVector], KinkedEvaluation]
    score: Callable[[FloatVector], tuple[jax.Array, ObjectiveAux]] | None = None

    def __call__(self, theta: jax.Array | FloatVector) -> tuple[jax.Array, ObjectiveAux]:
        values = np.asarray(theta)
        return self.evaluate(values)[0] if self.score is None else self.score(values)


def point_score(objective: ChainObjective, theta: FloatVector) -> tuple[jax.Array, ObjectiveAux]:
    """一個點的（值, 分項）：直解只求值，其他目標照舊用編譯好的值＋梯度那一份。"""
    return objective(theta) if isinstance(objective, KinkedObjective) else compiled_evaluator(objective)(jnp.asarray(theta))[0]


def value_and_slope(objective: ChainObjective, theta: FloatVector) -> tuple[tuple[jax.Array, ObjectiveAux], FloatVector | KinkedGradient]:
    """一個點的（值, 分項）與它的偏導：直解是帶左右斜率的 :class:`~aosr.gradient.extra_depth.KinkedGradient`，其他目標是一條梯度。"""
    if isinstance(objective, KinkedObjective):
        output, kinked = objective.evaluate(theta.copy())
        return output, checked_kinks(kinked, theta.size)
    output, gradient = compiled_evaluator(objective)(jnp.asarray(theta))
    return output, np.asarray(gradient)


def finite_slope(slope: FloatVector | KinkedGradient) -> bool:
    return slope.finite() if isinstance(slope, KinkedGradient) else bool(np.all(np.isfinite(slope)))


# 編譯好的評估函式掛在目標函式物件自己身上的屬性名。
_EVALUATOR_ATTRIBUTE: Final = "aosr_compiled_evaluator"
_DEVICE_ATTRIBUTE: Final = "aosr_holds_device"


def holds_device(objective: ChainObjective) -> bool:
    """這個目標自己佔著顯卡記憶體（淘汰的候選要馬上放掉）；目標類別自己講，這裡不認型別。"""
    return bool(getattr(objective, _DEVICE_ATTRIBUTE, False))


def compiled_evaluator(objective: ChainObjective) -> Evaluator:
    """``θ → ((值, 分項), 梯度)`` 的編譯版；同一個目標函式物件只包一次 ``jax.jit``，之後每段下降共用同一份編譯。

    每段下降都重新包一次會每段重新追蹤、重新編譯（候選確認一輪最多四段）；共用不改數值：同一個函式、
    同一個形狀與精度，編譯出同一份程式。編譯版掛在目標函式自己的屬性上，不放模組層的表：編譯版強抓著目標，
    放在以目標為鍵的弱參照表裡鍵永遠不會死（#561 審查）；掛在自己身上是「目標 → 編譯版 → 目標」的循環，
    外面沒人抓著目標時垃圾回收連編譯版一起收。目標必須是能掛屬性的函式物件（``def`` 或 lambda）。
    自己就帶值與梯度的目標（單精度包裝、完整直解）在那個屬性上放自己的求值入口，這裡直接拿，不再包一次。
    直解的求值（:class:`KinkedObjective`）拒收：它的偏導在切面上分左右，不是一條平滑梯度。
    """
    if isinstance(objective, KinkedObjective):
        raise TypeError("直解的求值帶左右斜率，不能當平滑梯度編譯；下降與重調會自己認，規格跳點用 KinkedGradient.predicted")
    cached: Evaluator | None = getattr(objective, _EVALUATOR_ATTRIBUTE, None)
    if cached is not None:
        return cached
    evaluator: Evaluator = jax.jit(jax.value_and_grad(objective, has_aux=True))
    setattr(objective, _EVALUATOR_ATTRIBUTE, evaluator)
    return evaluator


DEPTH_EDGE_ULPS: Final = 4


def on_depth_edge(values: FloatVector, limit: DepthLimit) -> bool:
    """這一面貼在總深度那條邊上：「厚度＋空腔」（沒有空腔層就是厚度）不小於上限減 ``DEPTH_EDGE_ULPS`` 個
    上限的浮點間距（在 θ 的精度下算）。

    投影與投影梯度共用這一個契約：:func:`project_to_limits` 投到斜邊上的點（含空腔切到下界的那個角）
    一定滿足它，:func:`_projected_gradient_norm` 也只用它判哪一面貼邊。容差是浮點捨入的量級：斜邊上的點
    「上限減厚度」往下退成可行時離上限一兩個間距；離邊超過容差的內點不算貼邊（#561 審查 B1）。
    """
    dtype = values.dtype.type
    top = dtype(limit.max_total_m)
    return bool(limit_total(values, limit) >= top - dtype(DEPTH_EDGE_ULPS) * np.spacing(top))


def _within_limits(values: FloatVector, limits: Sequence[DepthLimit]) -> bool:
    """每面「厚度＋空腔（＋板厚）≤ 上限」，在 θ 的精度下算、**嚴格比**：不放過剛好等於上限多出的那一格浮點尾數，
    跟 :func:`is_feasible` 用的共用比法（:func:`~aosr.config.material_gradient.exceeds_depth_cap`，#1202-1、#1468）不同。
    只給 :func:`descent_start` 判要不要先投回：嚴格比超過就交 :func:`project_to_limits`（嚴格比有交集時投到精確最近點；
    沒有交集、只有盒界最淺那一角多上限一格尾數時放在那一角），嚴格放得下的起點不動（#1468 L1：只改說明字寫實，判法不動）。"""
    dtype = values.dtype.type
    return all(limit_total(values, limit) <= dtype(limit.max_total_m) for limit in limits)


def _checked_limits(limits: Sequence[DepthLimit], size: int) -> tuple[DepthLimit, ...]:
    used: list[int] = []
    for limit in limits:
        indices = _limit_indices(limit)
        if any(not 0 <= index < size for index in indices) or not limit.max_total_m > 0.0:
            raise ValueError(f"總深度限制的格號要在 θ 長度 {size} 內、上限要是正數：{limit}")
        used.extend(indices)
    if len(set(used)) != len(used):
        raise ValueError("一格 θ 最多屬於一條總深度限制")
    return tuple(limits)


def _limit_indices(limit: DepthLimit) -> list[int]:
    """這條限制管的 θ 格號：厚度、空腔（有的話）、板厚。"""
    return [limit.thickness_index, *([] if limit.cavity_index is None else [limit.cavity_index]), *limit.extra_indices]


def project_to_limits(moved: FloatVector, lower: FloatVector, upper: FloatVector,
                      limits: Sequence[DepthLimit]) -> FloatVector:
    """盒界 ∩ 每面「厚度＋空腔 ≤ 上限」的精確最近點（在 ``moved`` 的精度下算，回同精度）。

    每面是一個二維凸多邊形，面與面之間沒有共用變數，所以逐面各自投。先投到盒界；盒界上的點已在斜邊內，
    它就是答案（多邊形是盒的子集）。否則最近點一定在斜邊上（盒的最近點不在半平面裡，最近點就落在半平面的邊界），
    在「斜邊 ∩ 盒界」那一段線段上找：原點投到直線 t＋c＝上限、再夾到線段的兩個端點之間（端點也收）。
    空腔取「上限減厚度」在這個精度下不超過上限的最大值；沒有空腔層的面只把厚度夾到上限。
    """
    values = np.asarray(moved)
    dtype = values.dtype.type
    low = np.asarray(lower, dtype=values.dtype)
    high = np.asarray(upper, dtype=values.dtype)
    result = np.clip(values, low, high)
    for limit in limits:
        if limit.extra_indices:
            indices = _limit_indices(limit)
            if limit_total(result, limit) > dtype(limit.max_total_m):
                # 多軸溢位失去相對方向；有限輸入照舊，溢位退路仍須在求值前通過下降內積檢查。
                finite = np.where(np.isposinf(values), high, np.where(np.isneginf(values), low, values))
                result[indices] = project_sum(finite, low, high, indices, dtype(limit.max_total_m),
                                              lambda point: limit_total(point, limit), result,
                                              lambda total: limit_exceeds(total, limit))[indices]
            continue
        thickness_index, cavity_index, top = limit.thickness_index, limit.cavity_index, dtype(limit.max_total_m)
        if cavity_index is None:
            # 嚴格切到上限；盒界下限嚴格比超過、照共用比法放得下（:func:`limit_exceeds` 把不調的層加回去對原上限判，例如可調 VPR
            # 只調背襯、上限扣掉不調的鋼板）時，下限就是可行域裡唯一的點，放在下限、不切到盒界外（#1468）。其餘情形投影結果逐位不變。
            clamped = min(result[thickness_index], top)
            if clamped < low[thickness_index] and not limit_exceeds(low[thickness_index], limit):
                clamped = low[thickness_index]
            result[thickness_index] = clamped
            continue
        if result[thickness_index] + result[cavity_index] <= top:
            continue
        # 厚度下端也用加法判準：空腔上下界相同（範圍把空腔定死）時，相減的捨入會讓下端比上端多一格，把可行的點判成沒有交集。
        thickness_low = max(low[thickness_index], min(top - high[cavity_index], _largest_part(top, high[cavity_index])))
        # 厚度上端用「加上空腔下界不超過上限的最大厚度」，跟 :func:`is_feasible` 同一條加法判準；直接相減會差一個捨入
        # （0.25 − 0.20 ＝ 0.04999999999999999），把 5 cm 棉＋20 cm 空腔這種剛好貼上限的可行角判成沒有交集（#1224 審查）。
        corner = _largest_part(top, low[cavity_index])
        thickness_high = min(high[thickness_index], corner)
        if thickness_low > thickness_high:
            # 嚴格比沒有交集時，盒界最淺那一角（厚度下界＋空腔下界）照共用比法放得下就是可行域裡唯一的點：
            # 照 :func:`is_feasible` 同一條比法（:func:`limit_exceeds`，不調的層加回去對原上限判，#1202-1、#1468）收它；
            # 多出更多照舊拒收。嚴格比有交集的情形不走到這裡，投影結果逐位不變。
            if limit_exceeds(low[thickness_index] + low[cavity_index], limit):
                raise ValueError(f"總深度限制 {limit} 跟盒界沒有交集")
            result[thickness_index], result[cavity_index] = low[thickness_index], low[cavity_index]
            continue
        with np.errstate(invalid="ignore"):
            along = (values[thickness_index] + top - values[cavity_index]) / dtype(2.0)
        if np.isnan(along):  # 單軸 ±inf 原本投得對，照舊；只補雙軸相減失去方向的情形。
            along = thickness_high
        thickness = min(max(along, thickness_low), thickness_high)
        cavity = min(_depth_room(top, thickness), high[cavity_index])
        if thickness == corner:
            # 厚度停在空腔下界那條邊的角上：空腔就是下界（不讓「上限減厚度」的捨入多出一格，角要恰好落在下界上）。
            cavity = low[cavity_index]
        if cavity < low[cavity_index]:
            # 空腔切到下界：空腔就放在下界（角上，下界那條限制也要判得到作用），厚度取「加上下界不超過上限」的
            # 最大可行值（就是上面那個角，已夾進盒界）；這個角離上限在捨入量級內，on_depth_edge 判得到貼斜邊（#561 審查 B1）。
            # 不用減法回算：0.25 − 0.225 會捨到 0.024999999999999994，把厚度推出 0.025 的下界（#1224 補審再審）。
            cavity = low[cavity_index]
            thickness = thickness_high
        result[thickness_index], result[cavity_index] = thickness, cavity
    return result


def _cone_projection(direction: NDArray[np.float64], normals: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """把一個方向投到「每條作用中限制的法向 · 方向 ≤ 0」的錐上（二維，逐一試每條邊與頂點、取最近的可行點）。"""
    if all(float(normal @ direction) <= 0.0 for normal in normals):
        return direction
    best, best_distance = np.zeros_like(direction), float(direction @ direction)
    for index, normal in enumerate(normals):
        point = direction - float(normal @ direction) / float(normal @ normal) * normal
        feasible = all(float(other @ point) <= 0.0 for position, other in enumerate(normals) if position != index)
        distance = float((direction - point) @ (direction - point))
        if feasible and distance < best_distance:
            best, best_distance = point, distance
    return best


def _projected_gradient_norm(theta: jax.Array, gradient: jax.Array, lower: jax.Array, upper: jax.Array,
                             limits: Sequence[DepthLimit] = ()) -> float:
    """可下降方向的梯度範數：貼著界還往外推的分量去掉。

    盒界逐格：貼著下界還往外推（梯度為正）、貼著上界還往外推（梯度為負）的分量歸零。貼在斜邊上的面
    （空腔已是「上限減厚度」）改成整面一起投：負梯度投到那一面作用中限制（盒界與斜邊，法向 (1,1)/√2）
    圍成的錐上，往外推的法向分量去掉——不然在斜邊上永遠停不下來。沒有任何一面貼斜邊時跟只守盒界逐位相同。
    """
    blocked = ((theta <= lower) & (gradient > 0)) | ((theta >= upper) & (gradient < 0))
    masked = jnp.where(blocked, jnp.zeros_like(gradient), gradient)
    values, raw = np.asarray(theta), np.asarray(gradient)
    on_edge = [limit for limit in limits if on_depth_edge(values, limit)]
    if not on_edge:
        return float(jnp.linalg.norm(masked))
    adjusted = np.asarray(masked).copy()
    low, high = np.asarray(lower), np.asarray(upper)
    for limit in on_edge:
        indices = _limit_indices(limit)
        normals = [np.ones(len(indices))]
        for axis, index in enumerate(indices):
            unit = np.zeros(len(indices))
            unit[axis] = 1.0
            if values[index] <= low[index]:
                normals.append(-unit)
            if values[index] >= high[index]:
                normals.append(unit)
        descent = -np.asarray(raw[indices], dtype=np.float64)
        adjusted[indices] = -(_cone_projection(descent, normals) if not limit.extra_indices
                              else cone_projection_any(descent, normals))
    return float(jnp.linalg.norm(jnp.asarray(adjusted)))


def tied_evaluator(evaluate: Evaluator, cells: Cells) -> Evaluator:
    """把求值器包一層（#1206）：成對兩格的梯度換成兩格的**平均**（把梯度投到「兩格相等」的子空間；不是相加——相加是
    共用一格的鏈鎖律，在各片保留自己那一格的這裡會讓步長變兩倍）。沒有成對的格就原樣交回，不多一層。"""
    if not cells:
        return evaluate
    firsts, seconds = np.asarray([cell[0] for cell in cells]), np.asarray([cell[1] for cell in cells])

    def averaged(theta: jax.Array) -> tuple[tuple[jax.Array, ObjectiveAux], jax.Array]:
        output, raw = evaluate(theta)
        gradient = jnp.asarray(raw)
        first, second = gradient[firsts], gradient[seconds]
        # 可能溢位的配對先各除以二，其他照原本先加後除的捨入。
        half_max = np.finfo(gradient.dtype).max / 2
        large = (jnp.abs(first) > half_max) | (jnp.abs(second) > half_max)
        total = jnp.where(large, first / 2, first) + jnp.where(large, second / 2, second)
        mean = jnp.where(large, total, total / 2)
        return output, gradient.at[firsts].set(mean).at[seconds].set(mean)

    return averaged


def _descent_step(index: int, theta: jax.Array | FloatVector, value: jax.Array, aux: ObjectiveAux, gradient_norm: float,
                  step: float, seconds: float) -> DescentStep:
    """一步的紀錄：值（新合分）照目標函式交回的那一個，舊合分與三分項從同一次求值的分項讀。"""
    reading = objective_reading(aux)
    return DescentStep(index, tuple(float(x) for x in np.asarray(theta)), float(value), reading.screening_total,
                       reading.components, gradient_norm, step, seconds, floor_state(aux), solve_note(aux))


def descent_start(theta0: jax.Array | FloatVector, bounds: tuple[FloatVector, FloatVector],
                  limits: Sequence[DepthLimit] = ()) -> jax.Array:
    """實際第一次求值的 θ：保留輸入精度、檢查盒界，超過總深度才投回；把關與下降共用。"""
    return jnp.asarray(_feasible_start(np.asarray(jnp.asarray(theta0)), bounds, limits))


def _feasible_start(start: FloatVector, bounds: tuple[FloatVector, FloatVector], limits: Sequence[DepthLimit]) -> FloatVector:
    """:func:`descent_start` 的檢查與投回，不經 JAX（直解那條路的 θ 一直是雙精度，不隨 JAX 的精度開關變）。"""
    if start.ndim != 1 or not np.issubdtype(start.dtype, np.floating):
        raise ValueError("θ 起點必須是一維浮點陣列")
    lower, upper = (np.asarray(bound).astype(start.dtype) for bound in bounds)
    if lower.shape != start.shape or upper.shape != start.shape:
        raise ValueError(f"盒界長度必須等於 θ 長度 {start.shape[0]}")
    if not np.all(np.isfinite(start)) or not np.all((lower <= start) & (start <= upper)):
        raise ValueError("θ 起點必須有限且在盒界內")
    limits = _checked_limits(limits, start.shape[0])
    if not _within_limits(start, limits):
        # 起點超過總深度上限就先投回可行域（精確最近點）：預設樣板「50 mm 棉板＋100 mm 空腔」在雙精度是
        # 0.15000000000000002，比上限多一個末位；盒界外仍照舊拒收。
        return project_to_limits(start, lower, upper, limits)
    return start


def first_trial(settings: DescentSettings, accepted_step: float | None) -> float:
    """一步線搜尋的第一個試探步長（#1050）。

    沒開暖啟動、或這一段還沒有接受過的步：``initial_step``。開了：上一步接受的步長 ÷ ``backtrack_ratio``，以
    ``initial_step`` 封頂——上一步一次就過，這一步就試大一格；上一步回溯了幾次，這一步就從那附近起。
    封頂讓第一個試探不大於 ``initial_step``；乘 ``backtrack_ratio`` 的浮點捨入對被乘數單調，所以往下的每一個試探
    都不大於從 ``initial_step`` 起的同一個序號，:func:`aosr.gradient.material_gradient_loop.line_search_trials` 的
    每步試探數上界照舊成立。
    """
    if not settings.warm_start or accepted_step is None:
        return settings.initial_step
    return min(settings.initial_step, accepted_step / settings.backtrack_ratio)


class _Trial[ThetaT](NamedTuple):
    """一個試探點與它的預測變化；``kink`` 是直解那條路的選邊紀錄（平滑那條路是 None）。"""

    theta: ThetaT
    predicted: float
    kink: KinkStep | None = None


class _Walk[ThetaT, GradientT](NamedTuple):
    """下降迴圈要的幾件事。平滑目標與直解各有一份，停止、早停、驗收與計數都在 :func:`_walk_down` 同一段。

    ``slope`` 把偏導換成紀錄的樣子，``recall`` 把紀錄裡的（θ, 偏導）換回這條路自己用的型別，接著走時用。"""

    start: ThetaT
    evaluate: Callable[[ThetaT], tuple[tuple[jax.Array, ObjectiveAux], GradientT]]
    finite: Callable[[GradientT], bool]
    norm: Callable[[ThetaT, GradientT], float]
    propose: Callable[[ThetaT, GradientT, float], tuple[_Trial[ThetaT], bool]]  # 第二格：值不值得求值
    slope: Callable[[GradientT], KinkedGradient]
    recall: Callable[[tuple[float, ...], KinkedGradient], tuple[ThetaT, GradientT]]


def _smooth_walk(objective: ChainObjective, theta0: jax.Array | FloatVector, bounds: tuple[FloatVector, FloatVector],
                 limits: Sequence[DepthLimit], tied_cells: Cells, *, skip_still: bool) -> _Walk[jax.Array, jax.Array]:
    """平滑目標：一條梯度、整個向量一起投影。``skip_still``：投影後位置完全沒變就不求值（重調段，#995）。"""
    start = descent_start(theta0, bounds, limits)
    lower = jnp.asarray(np.asarray(bounds[0]), dtype=start.dtype)
    upper = jnp.asarray(np.asarray(bounds[1]), dtype=start.dtype)

    def propose(theta: jax.Array, gradient: jax.Array, trial: float) -> tuple[_Trial[jax.Array], bool]:
        moved = theta - jnp.asarray(trial, dtype=start.dtype) * gradient
        candidate = (jnp.clip(moved, lower, upper) if not limits else
                     jnp.asarray(project_to_limits(np.asarray(moved), np.asarray(lower), np.asarray(upper), limits)))
        predicted = float(jnp.sum(gradient * (candidate - theta)))
        # 重調段投影後位置完全沒變（走不動）：不求值、不算一步（#995）；一般下降不走這一條。
        still = skip_still and not bool(jnp.any(candidate != theta))
        overflowed = not bool(jnp.all(jnp.isfinite(moved))) and not predicted < 0.0
        return _Trial(candidate, predicted), not still and not overflowed

    def recall(theta: tuple[float, ...], slope: KinkedGradient) -> tuple[jax.Array, jax.Array]:
        if slope.interfaces or slope.spans or slope.pinned:
            raise TypeError("平滑目標接著走要一條梯度，紀錄裡是帶左右斜率的")
        return jnp.asarray(theta, dtype=start.dtype), jnp.asarray(slope.direct, dtype=start.dtype)

    return _Walk(start, tied_evaluator(compiled_evaluator(objective), tied_cells),
                 lambda gradient: bool(np.all(np.isfinite(np.asarray(gradient)))),
                 lambda theta, gradient: _projected_gradient_norm(theta, gradient, lower, upper, limits), propose,
                 lambda gradient: KinkedGradient(np.asarray(gradient, dtype=np.float64)), recall)


def _direct_walk(objective: KinkedObjective, theta0: jax.Array | FloatVector, bounds: tuple[FloatVector, FloatVector],
                 limits: Sequence[DepthLimit], tied_cells: Cells, *, smallest: float) -> _Walk[FloatVector, KinkedGradient]:
    """直解：每一個試探步長都重新投影、綁定、選邊（:func:`~aosr.gradient.extra_depth.kink_step`）；沒有會變好的方向就不求值。
    投影除了盒界與總深上限，還守這一點的斜率管得到的總深範圍（:func:`~aosr.gradient.extra_depth.depth_ranges`）：回溯縮步也守，
    所以沒有一次求值落在跨刀或沒驗過的深度上。

    可下降方向的範數用最小步長 ``smallest`` 真的試走一次的位移除以步長：折點兩側斜率不同，沒有單一條梯度可以取範數；
    左右都不會變好（也沒有沿著折走的路）時是 0。"""
    start = _feasible_start(np.asarray(theta0), bounds, limits)
    if start.dtype != np.float64:
        raise ValueError(f"直解的 θ 要是雙精度，收到 {start.dtype}")
    lower, upper = (np.asarray(bound, dtype=np.float64) for bound in bounds)
    free, links = lower < upper, [_limit_indices(limit) for limit in limits]

    def step(theta: FloatVector, gradient: KinkedGradient, trial: float) -> KinkStep:
        held, spans = depth_ranges(gradient, theta, tied_cells)
        low, high = np.where(held, theta, lower), np.where(held, theta, upper)

        def project(moved: FloatVector) -> FloatVector:
            point = project_to_limits(moved, low, high, limits)
            for span in spans:
                point = within_span(moved, point, low, high, span)
            return point
        return kink_step(theta, gradient, trial, project, free=free & ~held, links=[*links, *(span.cells for span in spans)], tied=tied_cells)

    def evaluate(theta: FloatVector) -> KinkedEvaluation:
        output, gradient = objective.evaluate(theta.copy())
        return output, checked_kinks(gradient, theta.size)

    def propose(theta: FloatVector, gradient: KinkedGradient, trial: float) -> tuple[_Trial[FloatVector], bool]:
        found = step(theta, gradient, trial)
        return _Trial(found.theta, found.predicted, found), found.predicted < 0.0

    def recall(theta: tuple[float, ...], slope: KinkedGradient) -> tuple[FloatVector, KinkedGradient]:
        return np.asarray(theta, dtype=np.float64), checked_kinks(slope, len(theta))

    return _Walk(start, evaluate, lambda gradient: gradient.finite(),
                 lambda theta, gradient: float(np.linalg.norm(step(theta, gradient, smallest).theta - theta)) / smallest, propose,
                 lambda gradient: gradient, recall)


def _descend(objective: ChainObjective, theta0: jax.Array | FloatVector,
             bounds: tuple[FloatVector, FloatVector], settings: DescentSettings, *,
             max_steps: int, stop_on_gradient: bool, limits: Sequence[DepthLimit] = (),
             should_stop: StopCheck | None = None, tied_cells: Cells = (),
             improvement_stop: float | None = None, on_step: StepWatch | None = None,
             resume: DescentProgress | None = None) -> DescentResult:
    """平滑目標與直解共用的一段下降：只有「怎麼提試探點」不同，停止與驗收是同一段程式。"""
    limits = tuple(limits)
    gradient_stop = settings.gradient_norm_stop if stop_on_gradient else None
    if isinstance(objective, KinkedObjective):
        return _walk_down(_direct_walk(objective, theta0, bounds, limits, tied_cells, smallest=settings.min_step), settings,
                          max_steps, gradient_stop, improvement_stop, tied_cells, should_stop, on_step, resume)
    return _walk_down(_smooth_walk(objective, theta0, bounds, limits, tied_cells, skip_still=not stop_on_gradient), settings,
                      max_steps, gradient_stop, improvement_stop, tied_cells, should_stop, on_step, resume)


def _walk_down[ThetaT: (jax.Array, FloatVector), GradientT](
        walk: _Walk[ThetaT, GradientT], settings: DescentSettings, max_steps: int, gradient_stop: float | None,
        improvement_stop: float | None, tied_cells: Cells, should_stop: StopCheck | None,
        on_step: StepWatch | None, resume: DescentProgress | None) -> DescentResult:
    check_tied_equal(np.asarray(walk.start), tied_cells, "下降起點")
    steps: list[DescentStep] = []
    evaluations = unestimable_trials = 0

    def arrive(theta: ThetaT, value: jax.Array, aux: ObjectiveAux, gradient: GradientT, step: float, seconds: float) -> None:
        check_tied_equal(np.asarray(theta), tied_cells, f"下降第 {len(steps)} 步")
        steps.append(_descent_step(len(steps), theta, value, aux, walk.norm(theta, gradient), step, seconds))
        if on_step is not None:
            on_step(DescentProgress(tuple(steps), walk.slope(gradient), evaluations, unestimable_trials))

    if resume is None:
        check_stop(should_stop)
        clock = time.perf_counter()
        theta = walk.start
        (value, aux), gradient = walk.evaluate(theta)
        evaluations = 1
        if not estimable(value, aux) or not walk.finite(gradient):
            return DescentResult(np.asarray(theta), (), STOP_UNESTIMABLE, 0.0, evaluations)
        arrive(theta, value, aux, gradient, 0.0, time.perf_counter() - clock)
    else:
        theta, gradient = _resumed(walk, resume)
        steps += resume.steps
        evaluations, unestimable_trials = resume.evaluations, resume.unestimable_trials
    decisions: list[TrialDecision] = []
    trial = steps[-1].step_size  # 最後收下的那一步試的步長；只有起點那一步是 0
    while (reason := descent_ended(steps, max_steps, gradient_stop, improvement_stop)) is None:
        clock = time.perf_counter()
        # 上一步接受的步長就是帳本那一列記的步長；這一段還沒走過步（只有起點那一列）是 None。
        trial = first_trial(settings, steps[-1].step_size if len(steps) > 1 else None)
        accepted = False
        while trial >= settings.min_step:
            proposal, worth = walk.propose(theta, gradient, trial)
            if not worth:
                _note(decisions, len(steps), trial, proposal, None, TRIAL_NO_DIRECTION)
                trial = settings.backtracked(trial)
                continue
            check_stop(should_stop)
            (value, aux), new_gradient = walk.evaluate(proposal.theta)
            evaluations += 1
            outcome = _trial_outcome(steps[-1], value, aux, walk.finite(new_gradient), settings.armijo_constant * proposal.predicted)
            unestimable_trials += outcome == TRIAL_UNESTIMABLE
            _note(decisions, len(steps), trial, proposal, float(value), outcome)
            accepted = outcome == TRIAL_ACCEPTED
            if accepted:
                break
            trial = settings.backtracked(trial)
        if not accepted:
            reason = STOP_STEP
            break
        theta, gradient = proposal.theta, new_gradient
        arrive(theta, value, aux, gradient, trial, time.perf_counter() - clock)
    return DescentResult(np.asarray(theta), tuple(steps), reason, trial, evaluations, unestimable_trials, tuple(decisions))


def _trial_outcome(last: DescentStep, value: jax.Array, aux: ObjectiveAux, finite: bool, enough_by: float) -> TrialOutcome:
    """一個試探點收不收：``last`` 是現在站的那一步，``enough_by`` 是投影弧上 Armijo 要求的變化（係數乘預測變化）。

    梯度乘實際位移：投到凸集合上的位移跟梯度的內積不大於零（投影的性質），所以右邊不大於舊值；只守盒界時每一格位移與梯度
    異號或為零。直解的預測變化照淨位移選邊，只收小於零的試探。"""
    if not (estimable(value, aux) and finite):  # 3b 11：梯度非有限也退步
        return TRIAL_UNESTIMABLE
    if crosses_matching_floor(last.matching_floor_breached, floor_state(aux)):  # 6-25：沒超線的位置不走進聲道匹配超線（CPU 排名會淘汰），旗標見 matching_floor。
        return TRIAL_CROSSES_FLOOR
    return TRIAL_ACCEPTED if float(value) <= last.value + enough_by else TRIAL_TOO_SMALL


def _resumed[ThetaT, GradientT](walk: _Walk[ThetaT, GradientT], resume: DescentProgress) -> tuple[ThetaT, GradientT]:
    """從紀錄接著走的那一點與它的偏導；紀錄是空的、起點跟這一次的不是逐位同一點、或偏導不是有限數，都不接。"""
    if not resume.steps:
        raise ValueError("接著走要至少有起點那一步")
    if resume.steps[0].theta != tuple(float(x) for x in np.asarray(walk.start)):
        raise ValueError("紀錄的起點跟這一次的不同，不接著走")
    theta, gradient = walk.recall(resume.steps[-1].theta, resume.slope)
    if not walk.finite(gradient):
        raise ValueError("紀錄的偏導不是有限數，不接著走")
    return theta, gradient


def _note[ThetaT](decisions: list[TrialDecision], step: int, trial: float, proposal: _Trial[ThetaT], value: float | None,
                  outcome: TrialOutcome) -> None:
    """直解那條路的一次試探記成事件；平滑那條路沒有選邊，不記。"""
    if proposal.kink is not None:
        decisions.append(TrialDecision(step, trial, tuple(float(x) for x in proposal.kink.theta), proposal.predicted, value,
                                       outcome, proposal.kink.moves, proposal.kink.frozen))


def projected_descent(objective: ChainObjective, theta0: jax.Array | FloatVector,
                      bounds: tuple[FloatVector, FloatVector], settings: DescentSettings, *,
                      limits: Sequence[DepthLimit], should_stop: StopCheck | None = None,
                      tied_cells: Cells = (), on_step: StepWatch | None = None,
                      resume: DescentProgress | None = None) -> DescentResult:
    """投影到「盒界 ∩ 每面厚度＋空腔 ≤ 總深度上限」的梯度下降＋回溯線搜尋（Armijo）。

    ``limits`` 一般是 :func:`depth_limits` 由設計清單算出來的；空的就只守盒界（合成目標的考卷用）。
    每一步的試探點用 :func:`project_to_limits` 投回可行域（精確最近點）；起點要在盒界內，超過總深度上限的先投回。
    每一步從 :func:`first_trial` 起試（暖啟動開著是上一步接受的步長 ÷ ``backtrack_ratio``、以 ``initial_step`` 封頂，
    關著或第一步是 ``initial_step``）、沒過就乘 ``backtrack_ratio``；步長小於 ``min_step`` 仍沒過就不走這一步、
    停在「步長到下限」。投影梯度範數（貼界、貼斜邊還往外推的分量去掉）小於 ``gradient_norm_stop`` 停在
    「梯度夠小」；走滿 ``max_steps`` 停在「步數到上限」。值單調不增；同一起點重跑逐位相同（秒數除外）。
    取規格那一步照舊保留：厚度仍要取合法值，連續段只是不再跑到總深度外面。
    給了 ``should_stop`` 就在每次求值之前查一次，為真拋 :class:`SearchStopped`（這一段不交出結果）。
    直解的求值（:class:`KinkedObjective`）走同一個迴圈，只有試探點改由 :func:`~aosr.gradient.extra_depth.kink_step` 提：
    先投影、綁定，再照每個界面的淨位移選左右斜率，每次縮步重選；沒有會變好的方向就不求值。每次試探記在 ``decisions``。
    ``tied_cells``（#1206，:func:`aosr.gradient.ties.tied_cells`）是成對的 θ 格：那兩格的梯度換成兩格的平均，試探點、
    預測降幅、投影梯度範數都用它；起點與每一步都檢查成對的格逐位相等，不等拋 ``TieBroken``。空的就跟沒有這一格一樣。
    ``on_step``（#2217）每走完一步（起點也算）叫一次，交出到那一步為止的 :class:`DescentProgress`；把它原樣從 ``resume`` 交回來，
    就從那一步往下走、前面的一步都不再求，走完跟沒停過的逐位相同（秒數除外；``decisions`` 只有接著走之後的）。
    """
    return _descend(objective, theta0, bounds, settings, max_steps=settings.max_steps, stop_on_gradient=True,
                    limits=limits, should_stop=should_stop, tied_cells=tied_cells, on_step=on_step, resume=resume)


def _depth_room(max_total: np.floating, thickness: np.floating) -> np.floating:
    """在 θ 的精度下，厚度加上它不超過總深度上限的最大空腔（可能是負的）。"""
    room = max_total - thickness
    while thickness + room > max_total:
        room = np.nextafter(room, -np.inf)
    return room


def _largest_part(max_total: np.floating, other: np.floating) -> np.floating:
    """在 θ 的精度下，加上 ``other`` 不超過總深度上限的最大值（:func:`_depth_room` 只往下找，這裡再往上補到最大）。

    往上補的步子從上限那一格的間距起、每次不成就減半，減到 ``part`` 自己那一格的間距為止：步數有上限。
    逐格 ``nextafter`` 在 ``part`` 接近 0 時（空腔下界等於總深）要走天文數字那麼多格（#1224 補審再審）。
    ``part`` 不是負的時是精確的最大值；負的時可能差一格（呼叫端遇到負的角一律拒收，不靠這一格）。"""
    part = _depth_room(max_total, other)
    step = np.spacing(max_total)
    while step > 0 and step >= abs(np.spacing(part)):
        if (bigger := part + step) + other <= max_total:
            part = bigger
        else:
            step = step / 2
    return part


def depth_room(max_total: np.floating, thickness: np.floating) -> np.floating:
    """公開版的 :func:`_depth_room`：給候選產生用同一條「空腔切到上限減厚度」的規則（在 θ 的精度下算）。"""
    return _depth_room(max_total, thickness)


def thickness_fits(max_total: np.floating, thickness: np.floating, cavity_low: np.floating) -> bool:
    """這個厚度放不放得進總深度上限：「厚度＋空腔下界 ≤ 上限」，跟 :func:`is_feasible` 同一條加法判準（在 θ 的精度下算）。

    不用「上限減厚度 ≥ 空腔下界」：0.12 − 0.11 ＝ 0.009999999999999995 小於 0.01，11 cm 棉＋1 cm 空腔、上限 12 cm 本來
    可行（0.11 ＋ 0.01 ≤ 0.12），取規格卻退到較薄的、相鄰候選也找不到（Astra 補審第十二批 #1101 第 1 條）。
    「不超過」照材料庫同一條比法（:func:`~aosr.config.material_gradient.exceeds_depth_cap`，#1202-1）：十進位剛好等於上限、
    相加多出的那一格浮點尾數照收（0.05＋0.0015 對 0.0515）。"""
    return not exceeds_depth_cap(float(thickness + cavity_low), float(max_total))


def fitted_cavity(max_total: np.floating, thickness: np.floating, cavity: np.floating,
                  cavity_low: np.floating) -> np.floating:
    """厚度放得進時的空腔：切到「上限減厚度」（:func:`_depth_room`）；那一格因捨入掉到下界以下時就放在下界——
    :func:`thickness_fits` 判過厚度＋下界不超過上限，下界那一格一定可行。"""
    return min(cavity, max(_depth_room(max_total, thickness), cavity_low))


def fits_with(top: np.floating, thickness: np.floating, cavity_low: np.floating, extras: Sequence[np.floating],
              fixed: float = 0.0, cap: float | None = None) -> bool:
    """:func:`thickness_fits` 加上板厚與不調的層（#1564，:func:`~aosr.gradient.extra_depth.fits_with_extras`：不調的層 ``fixed``
    加回去對原上限 ``cap`` 判，#1468 審查 M1）；沒有板厚也沒有不調的層就是原判法。"""
    if extras or fixed:
        return fits_with_extras(top, thickness, cavity_low, extras, fixed, cap)
    return thickness_fits(top, thickness, cavity_low)


def cavity_with(top: np.floating, thickness: np.floating, cavity: np.floating, cavity_low: np.floating,
                extras: Sequence[np.floating]) -> np.floating:
    """:func:`fitted_cavity` 加上板厚（#1564，:func:`~aosr.gradient.extra_depth.cavity_with_extras`）；沒有板厚就是原判法、逐位照舊。"""
    if not extras:
        return fitted_cavity(top, thickness, cavity, cavity_low)
    return cavity_with_extras(top, thickness, cavity, cavity_low, extras)


def _snap_with_extras(values: FloatVector, design: SurfaceDesign, offset: int) -> SurfaceSnap:
    """有其他參數的面（#1564）取規格，就地改 ``values``：其他參數有規格的取最近（一樣近取較小）、連續的不動；
    棉板厚度與空腔照原規則，只是上限裡多扣板厚（:func:`fits_with`、:func:`cavity_with`）。最薄的棉都放不下時，
    有規格的板厚退到不大於連續值的那一個再試一次；還是放不下就拒收。"""
    dtype = values.dtype.type
    first = extra_start(design, offset)
    original = values.copy()
    for index, extra in enumerate(design.extras):
        if extra.choices is not None:
            values[first + index] = nearest_choice(original[first + index], extra.choices, dtype)
    has_cavity = design.cavity_variable is not None
    thickness = values[offset]
    legal = [dtype(value) for value in design.legal_thicknesses_m]
    nearest = min(range(len(legal)), key=lambda index: (abs(legal[index] - thickness), index))
    top = design_top(design, dtype)
    assert design.max_total_depth_m is not None
    cap = float(dtype(design.max_total_depth_m))
    cavity = values[offset + 1] if has_cavity else dtype(0.0)
    cavity_low = dtype(design.lower[1]) if has_cavity else dtype(0.0)
    for attempt in range(2):
        extras = depth_extras(values, design, offset)
        chosen: int | None = None
        new_cavity = cavity
        for index in range(nearest, -1, -1):
            if fits_with(top, legal[index], cavity_low, extras, design.fixed_depth_m, cap):
                chosen, new_cavity = index, cavity_with(top, legal[index], cavity, cavity_low, extras)
                break
        if chosen is not None:
            break
        if attempt == 0:
            for index, extra in enumerate(design.extras):
                if extra.choices is not None and extra.depth:
                    values[first + index] = floor_choice(original[first + index], extra.choices, dtype)
    if chosen is None:
        raise ValueError(f"面 {design.surface_id} 沒有一個合法厚度放得進總深度上限")
    values[offset] = legal[chosen]
    if has_cavity:
        values[offset + 1] = new_cavity
    return SurfaceSnap(design.surface_id, float(legal[nearest]), float(legal[chosen]),
                       float(new_cavity) if has_cavity else None, bool(has_cavity and new_cavity < cavity), chosen != nearest)


def snap_to_specs(theta: jax.Array | FloatVector, designs: Sequence[SurfaceDesign],
                  ties: Sequence[tuple[str, str]] = ()) -> SnapResult:
    """棉板厚度取可行的最近合法值，空腔維持連續、總深度上限在取規格時一起滿足。

    先取最近（一樣近取較薄）；「厚度＋空腔」超過那面的總深度上限就把空腔切到上限減厚度；
    空腔切到下界仍超過（或沒有空腔層、厚度本身就超過）就退到下一個較薄的合法厚度。
    不是各面各自取最近就交付：取完之後由 :func:`retune_cavities` 聯合重調空腔。
    ``ties`` 是綁定表（#1206）：取完之後成對兩片的格要逐位相等，不等拋 ``TieBroken``。
    """
    values = checked_theta(theta, designs).copy()
    dtype = values.dtype.type
    choices = []
    offset = 0
    for design in designs:
        if design.material is None or design.max_total_depth_m is None:
            choices.append(SurfaceSnap(design.surface_id, None, None, None, False, False))
            continue
        if layered(design):
            choices.append(_snap_with_extras(values, design, offset))
            offset += len(design.variables)
            continue
        has_cavity = design.cavity_variable is not None
        thickness = values[offset]
        legal = [dtype(value) for value in design.legal_thicknesses_m]
        nearest = min(range(len(legal)), key=lambda index: (abs(legal[index] - thickness), index))
        max_total = dtype(design.max_total_depth_m)
        cavity = values[offset + 1] if has_cavity else dtype(0.0)
        cavity_low = dtype(design.lower[1]) if has_cavity else dtype(0.0)
        chosen: int | None = None
        new_cavity = cavity
        for index in range(nearest, -1, -1):
            if thickness_fits(max_total, legal[index], cavity_low):
                chosen, new_cavity = index, fitted_cavity(max_total, legal[index], cavity, cavity_low)
                break
        if chosen is None:
            raise ValueError(f"面 {design.surface_id} 沒有一個合法厚度放得進總深度上限")
        values[offset] = legal[chosen]
        if has_cavity:
            values[offset + 1] = new_cavity
        choices.append(SurfaceSnap(
            design.surface_id, float(legal[nearest]), float(legal[chosen]),
            float(new_cavity) if has_cavity else None, bool(has_cavity and new_cavity < cavity), chosen != nearest))
        offset += len(design.variables)
    check_ties_hold(values, designs, ties, "取規格之後")
    return SnapResult(values, tuple(choices))


def is_feasible(theta: jax.Array | FloatVector, designs: Sequence[SurfaceDesign]) -> bool:
    """θ 在盒界內、每面厚度恰是合法值、厚度＋空腔不超過總深度上限（在 θ 的精度下加，「不超過」照材料庫同一條比法
    :func:`~aosr.config.material_gradient.exceeds_depth_cap`，#1202-1：剛好等於上限多出的那一格浮點尾數照收；
    #1564 多層的面（其他可調參數或不調的層）同一把：不調的層加回去對原上限判，#1468 審查 M1）。"""
    values = checked_theta(theta, designs)
    dtype = values.dtype.type
    offset = 0
    for design in designs:
        if design.material is None or design.max_total_depth_m is None:
            continue
        thickness = values[offset]
        cavity = values[offset + 1] if design.cavity_variable is not None else dtype(0.0)
        if thickness not in [dtype(value) for value in design.legal_thicknesses_m]:
            return False
        if layered(design):
            first = extra_start(design, offset)
            if any(extra.choices is not None and values[first + index] not in [dtype(item) for item in extra.choices]
                   for index, extra in enumerate(design.extras)):
                return False
            if stack_exceeds_cap(extras_total(thickness, cavity, depth_extras(values, design, offset)), design.fixed_depth_m,
                                 float(dtype(design.max_total_depth_m))):
                return False
        elif exceeds_depth_cap(float(thickness + cavity), float(dtype(design.max_total_depth_m))):
            return False
        offset += len(design.variables)
    return True


def retune_bounds(theta_feasible: jax.Array | FloatVector,
                  designs: Sequence[SurfaceDesign]) -> tuple[FloatVector, FloatVector]:
    """重調用的盒界（與 θ 同精度）：厚度上下界都釘在取到的規格；空腔上界再收到「總深度上限減厚度」，但不低於起點自己的空腔。"""
    values = checked_theta(theta_feasible, designs)
    if not is_feasible(values, designs):
        raise ValueError("重調的起點必須是取過規格的可行 θ")
    dtype = values.dtype.type
    lower, upper = (bound.astype(values.dtype) for bound in design_bounds(designs))
    offset = 0
    for design in designs:
        if design.material is None or design.max_total_depth_m is None:
            continue
        lower[offset] = upper[offset] = values[offset]
        if layered(design):
            # #1564：有規格的與算進總深度的其他參數（板厚）釘在取到的值；連續、不佔深度的（槽寬、槽距、孔徑、孔距）照盒界重調。
            first = extra_start(design, offset)
            for index, extra in enumerate(design.extras):
                if extra.choices is not None or extra.depth:
                    lower[first + index] = upper[first + index] = values[first + index]
            if design.cavity_variable is not None:
                room = cavity_with(design_top(design, dtype), values[offset], upper[offset + 1], lower[offset + 1],
                                   depth_extras(values, design, offset))
                upper[offset + 1] = min(upper[offset + 1], max(room, values[offset + 1]))
        elif design.cavity_variable is not None:
            # 上界不低於起點自己的空腔（起點已核可行；「上限減厚度」捨入掉一格時不把起點擠出盒界，#1101 第 1 條）。
            upper[offset + 1] = min(upper[offset + 1], max(_depth_room(dtype(design.max_total_depth_m), values[offset]),
                                                           values[offset + 1]))
        offset += len(design.variables)
    return lower, upper


def retune_cavities(objective: ChainObjective, theta_feasible: jax.Array | FloatVector,
                    designs: Sequence[SurfaceDesign], settings: MaterialGradientSettings, *,
                    should_stop: StopCheck | None = None, ties: Sequence[tuple[str, str]] = ()) -> DescentResult:
    """厚度固定在規格、所有面的空腔一起走同一個投影下降，**最多** ``[retune].steps`` 步。

    不因梯度小提早停；線搜尋退到步長下限仍沒過就不走這一步、停在「步長到下限」（起點就不可下降時是 0 步、
    θ 原樣），停止原因與最後一次試的步長都交回、進帳本；走滿上限停在「步數到上限」。不硬湊步數：位置沒變的試探不求值、不算一步。
    單步改善早停（#2176）：剛走完那一步的改善不超過 ``[retune].improvement_stop``（:func:`gains_too_little`）就停在那一步、記
    「單步改善早停」；那一步照收。同時走滿上限的記「步數到上限」（沒有提早）。基準與候選都走這裡，所以是同一條規則。
    厚度的上下界相等，投影把它釘回原值、逐位不變；空腔上界收在總深度內，所以每一步都可行。
    ``should_stop`` 同 :func:`projected_descent`：每次求值之前查一次。``ties`` 是綁定表（#1206）：成對兩片的空腔用平均梯度
    一起走，進來時與每一步都檢查逐位相等。
    """
    bounds = retune_bounds(theta_feasible, designs)
    check_ties_hold(np.asarray(theta_feasible), designs, ties, "空腔重調起點")
    return _descend(objective, np.asarray(theta_feasible), bounds, settings.descent, max_steps=settings.retune.steps,
                    stop_on_gradient=False, should_stop=should_stop, tied_cells=tied_cells(designs, ties),
                    improvement_stop=settings.retune.improvement_stop)


def line_search_trials(settings: DescentSettings) -> int:
    """一步線搜尋最多試幾次：從 ``initial_step`` 起每次乘 ``backtrack_ratio``、不小於 ``min_step`` 的試探個數。

    暖啟動（#1050）的第一個試探以 ``initial_step`` 封頂、往下每一個不大於這裡同序號的那一個
    （:func:`aosr.gradient.material_gradient.first_trial`），所以開著暖啟動這仍是上界。"""
    trials, trial = 0, settings.initial_step
    while trial >= settings.min_step:
        trials += 1
        trial = settings.backtracked(trial)
    return trials


def retune_evaluation_bound(settings: MaterialGradientSettings) -> int:
    """一段空腔重調最壞要求幾次目標：起點一次＋最多 K 步 × 每步最多試探數（庚二候選確認與庚三換樣板共用）。"""
    return 1 + settings.retune.steps * line_search_trials(settings.descent)
