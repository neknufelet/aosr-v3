"""換樣板的候選確認迴圈的一輪（#561 庚三）：單牆換到別的家族或「不貼」、快速評分、少數候選進空腔重調、跟同預算的基準比。

老闆 2026-10-28 回「B 的候選範圍，但把重調次數、輪數和總時間限住」、2026-10-30 再定「保留原牆」要納入正式候選：
起點是庚二交出的整房方案；每一面列出所有可換的目標——別的家族（設定檔 ``[[family]]``，換過去用家族的
``template_preset`` 當構造、``initial_thickness_m``／``initial_cavity_m`` 當初值）加「不貼」（``SurfaceDesign.kept_material``，
方案原本那面的牆，不是剛性）——每個（面, 目標）各求值一次（快速評分、不重調），照值由小到大取前
``[templates].max_per_round`` 個進重調。基準＝目前配置 :func:`retune_cavities`；每個候選＝換過去再 :func:`retune_cavities`
（同上限、同早停）。重調是全部面的空腔一起走（決策紙「決定」第 3 條：所有牆的空腔做有限步數的梯度重調、基準同上限、同早停），
換過去那面若沒有空腔變數（24K、96K 的樣板沒有空氣層；「不貼」沒有變數），它本身沒有可重調的變數，
重調只調整其他面的可調參數，走不動就停（#995；整房都沒有可調參數時只求起點那一次）。改善＝基準重調後的值減候選重調後的值，最好的「超過」``[candidates].improvement_threshold``
才接受、交出它重調後的配置與 θ；都沒超過就交出重調後的基準。停止字樣字面照老闆的話、只說在本輪已確認的候選與預算內
沒找到，不說排除了換樣板：空表寫「單牆候選」（2026-10-28），有綁定表寫「換樣板候選」（老闆 2026-12-03 回「對，用換樣板候選」）。

不同配置是不同的設計清單、不同的目標函式：每個（面, 目標）用 ``TemplateContext.objective_for`` 重建一份
``chain_objective``，編譯版掛在那份目標函式自己身上（``compiled_evaluator``），配置之間不共用快取、不會撞；
直解的快速評分只求值不求導（:func:`~aosr.gradient.descent.point_score`）。快速評分只留目前排在前 ``max_per_round`` 名的那幾份目標，
名次被擠掉的當場放掉；進重調的直接用留著的那一份，不重建、不重編（#2286）。同時在手最多 ``max_per_round`` 份，加上剛評完那一份與目前配置那一份。
「不貼」的保留代號 :data:`~aosr.config.material_gradient.NONE_TARGET` 只住在設定層（載入器拒收叫這個名字的家族）。

純函式，沒有命令列、沒有行程、不印東西；給了 ``should_stop`` 就在每次求值之前查一次。精度跟 θ 走。
整段、帳本與接續在 ``template_segment``、帳本格式在 ``template_ledger``；候選代號、可換目標與預算那些純規則在 ``template_rules``，
這裡照原名接出去。
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, cast

import numpy as np

from aosr.config.material_gradient import MOUNT_RIGID, MaterialGradientSettings, Mount
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.descent import (
    ChainObjective, Components, DescentResult, FloatVector, SolveNote, StopCheck, SurfaceDesign, Unestimable, check_stop,
    checked_theta, design_names, estimable, holds_device, is_feasible, objective_reading, point_score, project_initial,
    retune_cavities, solve_note,
)
from aosr.gradient.export_materials import checked_wall_designs
from aosr.gradient.fixed_surfaces import designs_with_fixed, designs_with_max_depths, designs_with_ranges
from aosr.gradient.matching_floor import accepted_index, floor_state
from aosr.gradient.surface_design import designs_from_presets
from aosr.gradient.template_rules import (
    alternatives as alternatives, candidate_id as candidate_id, CANDIDATE_SEPARATOR as CANDIDATE_SEPARATOR,
    next_round_bound as next_round_bound, preset_for_target as preset_for_target, QuickScore as QuickScore, ranked as ranked,
    retune_count as retune_count, Surfaces as Surfaces, surfaces_of as surfaces_of, target_of as target_of,
    template_round_bound as template_round_bound, TEMPLATE_STOP_MAX_EVALUATIONS as TEMPLATE_STOP_MAX_EVALUATIONS,
    TEMPLATE_STOP_MAX_ROUNDS as TEMPLATE_STOP_MAX_ROUNDS, TEMPLATE_STOP_MAX_SECONDS as TEMPLATE_STOP_MAX_SECONDS,
    TEMPLATE_STOP_NO_ALTERNATIVES as TEMPLATE_STOP_NO_ALTERNATIVES, TEMPLATE_STOP_NO_IMPROVEMENT as TEMPLATE_STOP_NO_IMPROVEMENT,
    TEMPLATE_STOP_NO_IMPROVEMENT_TIED as TEMPLATE_STOP_NO_IMPROVEMENT_TIED, TEMPLATE_STOP_REASONS as TEMPLATE_STOP_REASONS,
    TemplateStopReason as TemplateStopReason,
)
from aosr.gradient.ties import check_ties_hold, tie_followers
from aosr.materials.search_library import PresetMaterial
from aosr.materials.construction_models import SurfaceMaterial


ObjectiveFactory = Callable[[tuple[SurfaceDesign, ...]], ChainObjective]


class TemplateContext(NamedTuple):
    """換樣板要的固定材料：搜尋設定、構造預設清單、每一面方案原本的牆（面代號 → 材料，六面都要有）、
    設計清單 → 目標函式的工廠（產品是 ``chain_objective``；考卷可給合成目標）、這一次搜尋的安裝方式（#990：換樣板沿用它，
    不列舉安裝方式；貼在原牆上時換過去的樣板背後接的仍是那一面原牆）。"""

    settings: MaterialGradientSettings
    presets: tuple[PresetMaterial, ...]
    kept: Mapping[str, SurfaceMaterial]
    objective_for: ObjectiveFactory
    mount: Mount = MOUNT_RIGID
    # 固定面不列候選；重建時也使用同一份指定材料。
    fixed_surfaces: Mapping[str, str] | None = None
    max_depths: Mapping[str, float] | None = None
    # 每區准用清單（#1082 段 2-3b；面片代號 → 目標，已展開到面片）：列了的面只換到清單裡的目標，沒列的照舊。
    # 清單裡的 ``fixed:<代號>`` 要在 ``presets`` 裡有同名那一筆（:func:`aosr.materials.search_library.fixed_candidates`）。
    allowed: Mapping[str, tuple[str, ...]] | None = None
    # 綁定表（#1206）：成對兩片算一個單位，一起換成同一個目標；空表時每一片自己一個單位。
    ties: tuple[tuple[str, str], ...] = ()
    # 每一區自己的可調範圍（#1199；面片代號 → 家族 → 範圍，已展開到面片）：換到有範圍的那一族就照範圍收窄、初值投影進範圍。
    ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None


class TemplatePoint(NamedTuple):
    """一個整房配置：每面設計、可行 θ、值（新合分）、舊合分、三分項（主位起伏、座位穩健性的聲道平均、大峰代理）與
    左右聲道差超線沒有（沒記是 None；下同）。"""

    designs: tuple[SurfaceDesign, ...]
    theta: FloatVector
    value: float
    screening_total: float
    components: Components
    matching_floor_breached: bool | None = None
    solve: SolveNote | None = None


class RetunedTemplate(NamedTuple):
    """進重調的候選；單精度淘汰目標在一輪決定後清空，只留重調數值與改善供寫帳本。"""

    quick: QuickScore
    designs: tuple[SurfaceDesign, ...]
    objective: ChainObjective | None
    retune: DescentResult
    value: float | None
    improvement: float | None
    matching_floor_breached: bool | None = None


class TemplateRoundResult(NamedTuple):
    """一輪的結果。``opened`` 為假時這一輪沒開（沒有可換的、或最壞求值數放不進剩下的預算），沒有求值、配置原樣。

    ``point``／``objective`` 是這一輪交出去的：接受了就是那個候選重調後的、沒接受就是重調後的基準、沒開就是原樣。
    ``stop_reason`` 是這一輪自己的結論（沒開的兩種、或沒接受），接受了是 None。``bound`` 是開這一輪前算的最壞求值數。
    """

    opened: bool
    bound: int
    quick: tuple[QuickScore, ...]
    baseline: DescentResult | None
    retuned: tuple[RetunedTemplate, ...]
    accepted: RetunedTemplate | None
    point: TemplatePoint
    objective: ChainObjective
    evaluations: int
    seconds: float
    stop_reason: TemplateStopReason | None


# ---- 候選代號與可換的目標 ----


def designs_for_surfaces(surfaces: Surfaces, context: TemplateContext) -> tuple[SurfaceDesign, ...]:
    """配置 → 每面設計：有 preset 照家族建樣板設計、不貼片帶方案該片原材料；分區照完整面片序，整面照 Wall.all()。"""
    if context.fixed_surfaces:
        designs = designs_with_fixed(surfaces, context.settings, context.presets, kept=context.kept,
                                     mount=context.mount, fixed_surfaces=context.fixed_surfaces)
    else:
        designs = designs_from_presets(surfaces, context.settings, context.presets, kept=context.kept, mount=context.mount)
    designs = designs_with_ranges(designs, context.settings, context.ranges)
    designs = designs_with_max_depths(designs, context.settings, context.max_depths or {}, context.ranges)
    return checked_wall_designs(designs)


# ---- 換一面 ----

def swap(designs: Sequence[SurfaceDesign], theta: FloatVector, surface_id: str, target: str,
         context: TemplateContext) -> tuple[tuple[SurfaceDesign, ...], FloatVector]:
    """一面換成目標：家族就用它的 ``template_preset`` 構造（變數照 ``_surface_design`` 的規則）、初值用家族的
    ``initial_thickness_m``／``initial_cavity_m``；不貼就是方案原本的牆、沒有變數。其他面的變數值逐位照搬、精度不變。

    樣板有空氣層、家族卻沒寫空腔初值（或反過來）拒收；新 θ 要在盒界內、可行（:func:`is_feasible`），不然拒收。
    換成它現在的家族（或現在就不貼還換不貼）不是替換，拒收。
    綁定表（#1206，``context.ties``）裡成對的片兩片一起換成同一個目標、同一組初值；要給面序在前的那一片，
    換完整張表檢查一次成對逐位相等。
    ``context.ranges``（#1199）裡那一面有目標那一族的範圍時，新設計照範圍收窄（:func:`designs_for_surfaces`），
    家族初值照有深度上限時那一把投影（:func:`~aosr.gradient.material_gradient.project_initial`：盒界 ∩ 總深，再取規格）
    進範圍；換回來也是同一條（有範圍的起跑也用這一把）。
    """
    if surface_id in (context.fixed_surfaces or {}):
        raise ValueError(f"固定面 {surface_id} 不參與換樣板")
    listed = (context.allowed or {}).get(surface_id)
    if listed is not None and target not in listed:
        raise ValueError(f"面 {surface_id} 的准用清單 {list(listed)} 沒有 {target}，不能換過去")
    values = checked_theta(theta, designs)
    surfaces = surfaces_of(designs)
    ids = [item[0] for item in surfaces]
    if surface_id not in ids:
        raise ValueError(f"面 {surface_id} 不在設計清單裡")
    index = ids.index(surface_id)
    if target_of(surfaces[index][1], context.settings) == target:
        raise ValueError(f"面 {surface_id} 現在就是 {target}，換成自己不是替換")
    followers = tie_followers(context.ties, ids) if context.ties else {}
    if surface_id in followers:
        raise ValueError(f"面 {surface_id} 跟 {followers[surface_id]} 成對，換樣板要給 {followers[surface_id]}（兩片一起換）")
    unit = [surface_id, *(name for name, leader in followers.items() if leader == surface_id)]
    preset = preset_for_target(target, context.settings)
    new_surfaces = tuple((name, preset if name in unit else old) for name, old in surfaces)
    new_designs = designs_for_surfaces(new_surfaces, context)
    dtype = values.dtype.type
    pieces: list[np.floating] = []
    offset = 0
    for old, new in zip(designs, new_designs, strict=True):
        size = len(old.variables)
        if old.surface_id not in unit:
            pieces.extend(values[offset:offset + size])
        elif new.material is not None:
            family = context.settings.family_by_id(target)
            if (new.cavity_variable is None) != (family.initial_cavity_m is None):
                raise ValueError(f"家族 {target} 的樣板 {family.template_preset} "
                                 f"{'沒有' if new.cavity_variable is None else '有'}空氣層，空腔初值要"
                                 f"{'不寫' if new.cavity_variable is None else '寫'}")
            pieces.append(dtype(family.initial_thickness_m))
            if family.initial_cavity_m is not None:
                pieces.append(dtype(family.initial_cavity_m))
            pieces.extend(dtype(item.initial_m) for item in family.extra)  # 其他可調參數的初值（#1564），照家族列的順序
        offset += size
    raw = np.asarray(pieces, dtype=values.dtype)
    ranged = any(target in (context.ranges or {}).get(name, {}) for name in unit)
    # 有範圍或深度上限時初值可能在收窄後的盒界外（上限把厚度上界切到放得下的最厚規格，#2162）：先投影再核；都沒有照舊先核。
    moved = bool(context.max_depths or ranged) and new_designs[index].material is not None
    new_theta = raw if moved else checked_theta(raw, new_designs)
    if moved:
        # 家族初值不改；只投影新換那一面（成對就兩片各投一次），其他面的 θ 逐位照搬。
        for member in (ids.index(name) for name in unit):
            start = sum(len(design.variables) for design in new_designs[:member])
            stop = start + len(new_designs[member].variables)
            new_theta[start:stop] = project_initial(new_theta[start:stop], new_designs[member])
        new_theta = checked_theta(new_theta, new_designs)
    if not is_feasible(new_theta, new_designs):
        raise ValueError(f"面 {surface_id} 換成 {target} 的初值不可行（厚度不是合法值或厚度＋空腔超過總深度上限）")
    check_ties_hold(new_theta, new_designs, context.ties, "換樣板之後")
    return new_designs, new_theta


# ---- 快速評分與取前幾個 ----

class _Shortlisted(NamedTuple):
    """快速評分排在前面的候選：分數，與評分時就建好、重調接著用的配置、起點與目標。"""

    score: QuickScore
    designs: tuple[SurfaceDesign, ...]
    theta: FloatVector
    objective: ChainObjective


def quick_scores(point: TemplatePoint, context: TemplateContext, *,
                 should_stop: StopCheck | None = None) -> tuple[QuickScore, ...]:
    """每個（面, 目標）各求值一次（不重調）：換過去、重建目標、求值；記值、低頻那一類的代價、分項與秒數。目標用完就丟。

    非有限的值拒收（帳本不收、也排不出名次）。順序照 :func:`alternatives`。
    """
    return _quick_round(point, context, 0, should_stop)[0]


def _quick_round(point: TemplatePoint, context: TemplateContext, top: int,
                 should_stop: StopCheck | None) -> tuple[tuple[QuickScore, ...], tuple[_Shortlisted, ...]]:
    """:func:`quick_scores`，另把前 ``top`` 名評分時建好的東西照名次交出去；被擠出前 ``top`` 名的當場放掉，不等整輪評完。"""
    found = list[QuickScore]()
    shortlist = tuple[_Shortlisted, ...]()
    for surface_id, target in alternatives(surfaces_of(point.designs), context.settings, context.fixed_surfaces, context.allowed,
                                           context.max_depths, context.ties):
        check_stop(should_stop)
        clock = time.perf_counter()
        designs, theta = swap(point.designs, point.theta, surface_id, target, context)
        objective = context.objective_for(designs)
        value, aux = point_score(objective, theta)
        number = float(value)
        estimable_number = number if estimable(value, aux) else None
        reading = objective_reading(aux)
        found.append(QuickScore(surface_id, target, surfaces_of(designs), design_names(designs), theta, estimable_number,
                                reading.screening_total, reading.components, time.perf_counter() - clock, floor_state(aux), solve_note(aux)))
        held = {(item.score.surface_id, item.score.target): item
                for item in (*shortlist, _Shortlisted(found[-1], designs, theta, objective))}
        shortlist = tuple(held[score.surface_id, score.target] for score in ranked([item.score for item in held.values()], top))
        del objective, held
    return tuple(found), shortlist


# ---- 一輪 ----

def _end_point(designs: tuple[SurfaceDesign, ...], retuned: DescentResult) -> TemplatePoint:
    """一段重調的末點：交出去的那一點逐位等於它。"""
    last = retuned.steps[-1]
    return TemplatePoint(designs, retuned.theta, last.value, last.screening_total, last.components, last.matching_floor_breached, last.solve)


def template_round(objective: ChainObjective, point: TemplatePoint, context: TemplateContext, *,
                   budget_left: int, should_stop: StopCheck | None = None) -> TemplateRoundResult:
    """在目前配置做一輪：快速評分全部可換的、取前 N 個；基準與每個候選各自從自己的起點做最多 K 步空腔重調再比。

    ``objective`` 是 ``point`` 那個配置的目標函式。沒有可換的就不開、記 :data:`TEMPLATE_STOP_NO_ALTERNATIVES`；
    最壞求值數（:func:`template_round_bound`）大於 ``budget_left`` 就不開、不求值，記 :data:`TEMPLATE_STOP_MAX_EVALUATIONS`。
    沒有從「基準沒超線」換進超線的候選裡（#1795），最好的改善「超過」門檻才接受；都沒有就交出重調後的基準，停止字樣依綁定表
    記候選的範圍。快速評分只排誰進重調，不看超線（重調可能走得出來）。
    """
    if isinstance(budget_left, bool) or budget_left < 0:
        raise ValueError("剩下的求值次數必須是非負整數")
    settings = context.settings
    designs = checked_wall_designs(point.designs)
    if not is_feasible(point.theta, designs):
        raise ValueError("換樣板要從可行的整房配置開始")
    check_ties_hold(point.theta, designs, context.ties, "換樣板這一輪的起點")
    count = len(alternatives(surfaces_of(designs), settings, context.fixed_surfaces, context.allowed, context.max_depths,
                             context.ties))
    top = retune_count(settings, count)
    bound = template_round_bound(settings, count, top)
    if count == 0 or bound > budget_left:
        reason: TemplateStopReason = TEMPLATE_STOP_NO_ALTERNATIVES if count == 0 else TEMPLATE_STOP_MAX_EVALUATIONS
        return TemplateRoundResult(False, bound, (), None, (), None, point, objective, 0, 0.0, reason)
    clock = time.perf_counter()
    scores, shortlist = _quick_round(point, context, top, should_stop)
    baseline = retune_cavities(objective, point.theta, designs, settings, should_stop=should_stop, ties=context.ties)
    if not baseline.steps:
        raise Unestimable("換樣板基準重調起點不可估")
    base_value = baseline.steps[-1].value
    retuned = []
    for score, swapped, theta, candidate_objective in shortlist:
        result = retune_cavities(candidate_objective, theta, swapped, settings, should_stop=should_stop, ties=context.ties)
        value = result.steps[-1].value if result.steps else None
        retuned.append(RetunedTemplate(score, swapped, candidate_objective, result, value,
                                       None if value is None else base_value - value,
                                       result.steps[-1].matching_floor_breached if result.steps else None))
    index = accepted_index(baseline.steps[-1].matching_floor_breached,
                           [(item.improvement, item.matching_floor_breached) for item in retuned],
                           settings.candidates.improvement_threshold)
    accepted = None if index is None else retuned[index]
    evaluations = len(scores) + baseline.evaluations + sum(item.retune.evaluations for item in retuned)
    if accepted is None:
        chosen, chosen_objective = _end_point(designs, baseline), objective
    else:
        chosen, chosen_objective = _end_point(accepted.designs, accepted.retune), cast(ChainObjective, accepted.objective)
    if holds_device(objective):
        # 淘汰目標不必隨帳本數值活到下一輪；勝出者由 accepted 與 objective 繼續持有。
        retuned = [item if item is accepted else item._replace(objective=None) for item in retuned]
    no_improvement: TemplateStopReason = TEMPLATE_STOP_NO_IMPROVEMENT_TIED if context.ties else TEMPLATE_STOP_NO_IMPROVEMENT
    return TemplateRoundResult(True, bound, scores, baseline, tuple(retuned), accepted, chosen, chosen_objective,
                               evaluations, time.perf_counter() - clock,
                               None if accepted is not None else no_improvement)
