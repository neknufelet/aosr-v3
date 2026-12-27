"""換樣板的純規則（#561 庚三；#2208 M1 從 ``template_rounds`` 原樣搬出）：停止原因、候選代號、每一面可換的目標、
排名、進重調的個數與一輪最壞要幾次求值。

只看配置與設定，不建目標、不算聲壓、不重調；帳本讀回重算與開跑前估預算都用這一份。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal, NamedTuple

from aosr.config.material_gradient import NONE_TARGET, MaterialGradientSettings, is_fixed_target, target_order
from aosr.gradient.depth_fit import family_fits
from aosr.gradient.descent import Components, FloatVector, SolveNote, retune_evaluation_bound
from aosr.gradient.fixed_surfaces import expanded_max_depths
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gradient.ties import tie_followers


TEMPLATE_STOP_NO_ALTERNATIVES: Final = "沒有可換的樣板"
TEMPLATE_STOP_NO_IMPROVEMENT: Final = "在本輪已確認的單牆候選與計算預算內，未找到超過改善門檻的方案"
TEMPLATE_STOP_NO_IMPROVEMENT_TIED: Final = "在本輪已確認的換樣板候選與計算預算內，未找到超過改善門檻的方案"
TEMPLATE_STOP_MAX_EVALUATIONS: Final = "換樣板求值到上限"
TEMPLATE_STOP_MAX_ROUNDS: Final = "換樣板輪數到上限"
TEMPLATE_STOP_MAX_SECONDS: Final = "換樣板總時間到上限"
TemplateStopReason = Literal[
    "沒有可換的樣板", "在本輪已確認的單牆候選與計算預算內，未找到超過改善門檻的方案", "換樣板求值到上限",
    "換樣板輪數到上限", "換樣板總時間到上限", "在本輪已確認的換樣板候選與計算預算內，未找到超過改善門檻的方案"]
TEMPLATE_STOP_REASONS: Final[tuple[TemplateStopReason, ...]] = (
    TEMPLATE_STOP_NO_ALTERNATIVES, TEMPLATE_STOP_NO_IMPROVEMENT, TEMPLATE_STOP_MAX_EVALUATIONS,
    TEMPLATE_STOP_MAX_ROUNDS, TEMPLATE_STOP_MAX_SECONDS, TEMPLATE_STOP_NO_IMPROVEMENT_TIED)
CANDIDATE_SEPARATOR: Final = "->"
Surfaces = tuple[tuple[str, str | None], ...]


class QuickScore(NamedTuple):
    """一個（面, 目標）的快速評分：換過去的配置、變數名、θ、值（六類合分）、低頻那一類的代價、11 格分項（三軸、六類、兩個總分）、秒數
    （重建目標、編譯與求值一起量）。"""

    surface_id: str
    target: str
    surfaces: Surfaces
    variable_names: tuple[str, ...]
    theta: FloatVector
    value: float | None
    screening_total: float
    components: Components
    seconds: float
    matching_floor_breached: bool | None = None
    solve: SolveNote | None = None

    @property
    def candidate_id(self) -> str:
        """帳本用的代號，例如 ``x0->glass_wool_24k``、``ceiling->none``。"""
        return candidate_id(self.surface_id, self.target)


def candidate_id(surface_id: str, target: str) -> str:
    return f"{surface_id}{CANDIDATE_SEPARATOR}{target}"


def surfaces_of(designs: Sequence[SurfaceDesign]) -> Surfaces:
    """設計清單的配置：每面（面代號, preset id 或 None）。"""
    return tuple((design.surface_id, design.preset_id) for design in designs)


def target_of(preset_id: str | None, settings: MaterialGradientSettings) -> str:
    """一面現在的目標代號：不貼是 :data:`NONE_TARGET`，整塊換成固定材料是那個 ``fixed:<代號>`` 本身，
    有 preset 是它所屬的家族；不在任何家族就拒收。"""
    if preset_id is None:
        return NONE_TARGET
    if is_fixed_target(preset_id):
        return preset_id
    family = settings.family_of(preset_id)
    if family is None:
        raise ValueError(f"preset {preset_id} 不在家族清單裡（設定檔 [[family]]），不知道它是哪一個家族")
    return family.id


def alternatives(surfaces: Surfaces, settings: MaterialGradientSettings,
                 fixed_surfaces: Mapping[str, str] | None = None,
                 allowed: Mapping[str, Sequence[str]] | None = None,
                 max_depths: Mapping[str, float] | None = None,
                 ties: Sequence[tuple[str, str]] = ()) -> tuple[tuple[str, str], ...]:
    """每一面可換的（面代號, 目標）：沒有准用清單的面是所有家族扣掉它現在的、再加不貼（它現在不是不貼時）；
    有清單的面（``allowed``，面片代號 → 目標）是清單扣掉它現在的、照清單的存法順序。照面序、再照目標序。

    ``max_depths``（個案上限，同命令列的寫法，整面或面片）給了時，比那一面上限還深排不下的家族不列
    （#1082 段 2-4，那一組在那一面不可用）；每個家族都放得下時清單逐位跟沒給一樣。固定材料放不放得下在開跑前核
    （:func:`~aosr.gradient.fixed_surfaces.check_depth_targets`，放不下就拒收），這裡不再判。
    ``ties`` 是綁定表（#1206）：成對兩片算一個單位，只列面序在前那一片的目標（換的時候兩片一起換）。

    可調範圍（#1199）這裡不收：放不放得下照沒收窄的家族判。寫了範圍、收窄後放不下的家族，開跑閘門
    （:func:`~aosr.gradient.fixed_surfaces.check_depth_targets`，``depth_fit.ranged_misfits``）一律拒收，所以這裡列出的家族
    換過去（:func:`~aosr.gradient.template_rounds.swap` 照範圍收窄）都放得下。接續（``run.load_problem``）不重跑那一道閘門，一致性全靠開跑那一次；
    哪天閘門放寬（收窄後放不下只列不可用），這裡要改成照 ``depth_fit.target_fit(..., ranges)`` 判。"""
    caps = expanded_max_depths(max_depths, tuple(surface_id for surface_id, _ in surfaces)) if max_depths else {}
    followers = tie_followers(ties, [surface_id for surface_id, _ in surfaces]) if ties else {}
    found: list[tuple[str, str]] = []
    for surface_id, preset_id in surfaces:
        if surface_id in (fixed_surfaces or {}) or surface_id in followers:
            continue
        current = target_of(preset_id, settings)
        targets = (allowed or {}).get(surface_id)
        cap = caps.get(surface_id)
        found.extend((surface_id, target) for target in (target_order(settings) if targets is None else targets)
                     if target != current and (cap is None or target == NONE_TARGET or is_fixed_target(target)
                                               or family_fits(settings.family_by_id(target), cap)))
    return tuple(found)


def preset_for_target(target: str, settings: MaterialGradientSettings) -> str | None:
    """目標換成哪個 preset：不貼是 None，固定材料是目標字串本身（``fixed:<代號>``），家族是它的 ``template_preset``。"""
    if target == NONE_TARGET:
        return None
    return target if is_fixed_target(target) else settings.family_by_id(target).template_preset


def ranked(scores: Sequence[QuickScore], count: int) -> tuple[QuickScore, ...]:
    """照值由小到大取前 ``count`` 個；同值照快速評分的順序（＝面序、再目標序）。"""
    order = sorted((index for index in range(len(scores)) if scores[index].value is not None),
                   key=lambda index: (float(scores[index].value or 0.0), index))
    return tuple(scores[index] for index in order[:count])


def retune_count(settings: MaterialGradientSettings, quick_count: int) -> int:
    """一輪進重調的候選數：``max_per_round`` 與快速評分數取小。"""
    return min(settings.templates.max_per_round, quick_count)


def template_round_bound(settings: MaterialGradientSettings, quick_count: int, retune_count: int) -> int:
    """一輪最壞要求幾次目標：快速評分每個一次；基準與每個進重調的候選各一段重調，每段照 :func:`retune_evaluation_bound`
    （起點一次＋最多 K 步 × 每步最多試探數，跟庚二同一個算法）。沒有可換的（快速評分 0 個）是 0。

    ``retune_count`` 要是這一輪真的會進重調的數目（:func:`retune_count`），不在 0～快速評分數之間就拒收。
    預算照這個最壞值判：開得了的輪一定跑得完，帳本記的求值次數不會超過上限。
    """
    if quick_count < 0 or not (0 < retune_count <= quick_count or retune_count == quick_count == 0):
        raise ValueError(f"快速評分數 {quick_count} 與進重調數 {retune_count} 不合（要 1 ≤ 進重調數 ≤ 快速評分數，或兩個都 0）")
    if quick_count == 0:
        return 0
    return quick_count + (retune_count + 1) * retune_evaluation_bound(settings)


def next_round_bound(surfaces: Surfaces, settings: MaterialGradientSettings,
                     fixed_surfaces: Mapping[str, str] | None = None,
                     allowed: Mapping[str, Sequence[str]] | None = None,
                     max_depths: Mapping[str, float] | None = None, ties: Sequence[tuple[str, str]] = ()) -> int:
    """這個配置開下一輪的最壞求值數（候選有沒有只看配置、准用清單、個案上限與綁定表，不求值）。"""
    count = len(alternatives(surfaces, settings, fixed_surfaces, allowed, max_depths, ties))
    return template_round_bound(settings, count, retune_count(settings, count))
