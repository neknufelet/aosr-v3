"""第三階段牆面材料舊替身的可微鏈（#561）：設計變數 → 逐面阻抗 → 替身聲壓 → 低頻目標。

投影梯度下降、取規格與聯合重調是跟聲壓怎麼來無關的找法，正本在 :mod:`~aosr.gradient.descent`（#2208 M1 搬出），
這裡照原名接出去；完整直解不經過這一檔。:func:`chain_objective` 核對完整有序面片清單；整面仍照 ``Wall.all()``，分區各有一個設計。

設計變數只有每面棉板厚度（多孔層）與空腔深度（空氣層），樣板有那一層才有那個變數；
流阻與板材幾何固定、每面樣板固定、沒有樣板的面沒有變數。沒有樣板的面有兩種：帶 ``kept_material``
（保留方案原本的牆，#561 辛三：產品路徑 preset 寫 none 的面一律是這種）整條鏈用那份材料的垂直入射阻抗（常數）；
兩個都沒有才是剛性（合成題用）。
安裝方式（#990，``Mount``）每次搜尋一個值：``rigid`` 是樣板照原樣剛背；``on_wall`` 是「貼在原牆上」——貼樣板的面
新增層背後接那面牆在方案裡原本的材料（``SurfaceDesign.backing_material``），整條鏈與終點都用
``MountedOnWall(layers=樣板的層, wall=原牆)``（:func:`design_template_material`）；不貼的面照舊保留原牆。θ 是一維浮點陣列，順序照面序、
每面先厚度後空腔，:func:`design_names` 列出來。精度跟 θ 走：雙精度 θ 給雙精度目標，
單精度 θ 給單精度；本模組不碰 JAX 全域設定。純函式，沒有命令列、沒有行程、不印東西。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.gradient.descent import (
    baseline_theta as baseline_theta, cavity_with as cavity_with, ChainObjective as ChainObjective, check_stop as check_stop,
    _checked_limits as _checked_limits, checked_theta as checked_theta, compiled_evaluator as compiled_evaluator,
    COMPONENT_NAMES as COMPONENT_NAMES, Components as Components, _cone_projection as _cone_projection,
    DEPTH_EDGE_ULPS as DEPTH_EDGE_ULPS, depth_limits as depth_limits, _depth_room as _depth_room, depth_room as depth_room,
    DepthLimit as DepthLimit, _descend as _descend, descent_start as descent_start, _descent_step as _descent_step,
    DescentResult as DescentResult, DescentStep as DescentStep, design_bounds as design_bounds, design_names as design_names,
    design_top as design_top, estimable as estimable, Evaluator as Evaluator, _EVALUATOR_ATTRIBUTE as _EVALUATOR_ATTRIBUTE,
    first_trial as first_trial, fits_with as fits_with, fitted_cavity as fitted_cavity, FloatVector as FloatVector,
    gains_too_little as gains_too_little, is_feasible as is_feasible, _largest_part as _largest_part, layered as layered,
    limit_exceeds as limit_exceeds, _limit_indices as _limit_indices, limit_total as limit_total,
    LOOP_STOP_MAX_EVALUATIONS as LOOP_STOP_MAX_EVALUATIONS, LOOP_STOP_MAX_ROUNDS as LOOP_STOP_MAX_ROUNDS,
    LOOP_STOP_NO_CANDIDATES as LOOP_STOP_NO_CANDIDATES, LOOP_STOP_NO_IMPROVEMENT as LOOP_STOP_NO_IMPROVEMENT,
    LOOP_STOP_REASONS as LOOP_STOP_REASONS, LoopStopReason as LoopStopReason, objective_reading as objective_reading,
    ObjectiveAux as ObjectiveAux, ObjectiveReading as ObjectiveReading, on_depth_edge as on_depth_edge,
    project_initial as project_initial, project_to_limits as project_to_limits, projected_descent as projected_descent,
    _projected_gradient_norm as _projected_gradient_norm, retune_bounds as retune_bounds, retune_cavities as retune_cavities,
    SearchStopped as SearchStopped, snap_to_specs as snap_to_specs, _snap_with_extras as _snap_with_extras,
    SnapResult as SnapResult, split_extras as split_extras, STOP_GRADIENT as STOP_GRADIENT, STOP_MAX_STEPS as STOP_MAX_STEPS,
    STOP_REASONS as STOP_REASONS, STOP_SMALL_GAIN as STOP_SMALL_GAIN, STOP_STEP as STOP_STEP, STOP_UNESTIMABLE as STOP_UNESTIMABLE,
    StopCheck as StopCheck, SurfaceSnap as SurfaceSnap, thickness_fits as thickness_fits, tied_evaluator as tied_evaluator,
    Unestimable as Unestimable, _within_limits as _within_limits,
)
from aosr.gradient.gpu import SinglePrecisionObjective
from aosr.gradient.surface_design import (
    SurfaceDesign as SurfaceDesign, WallMaterial as WallMaterial, design_template_material as design_template_material,
    designs_from_presets as designs_from_presets, designs_mount as designs_mount,
    fixed_candidate_design as fixed_candidate_design, wall_designs_from_presets as wall_designs_from_presets,
    wall_surface_ids as wall_surface_ids,
)
from aosr.gradient.surrogate_guard import require_matching_patches
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_diff import ConstructionTemplate, build_template, on_axis, surface_impedance_from_parameters
from aosr.materials.construction_models import SurfaceMaterial
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_jax import ReducedConstants, TemplateImpedances, reduced_constants, reduced_pressures, wall_impedances_from_templates
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays, GradientObjectiveConstants, gradient_objective_from_pressures


def surface_parameters(designs: Sequence[SurfaceDesign], theta: jax.Array) -> tuple[dict[str, jax.Array], ...]:
    """θ 切回每面的參數字典（零維陣列、與 θ 同精度）；剛性面是空字典。可在追蹤中用。"""
    values = jnp.asarray(theta)
    names = design_names(designs)
    if values.ndim != 1 or values.shape[0] != len(names):
        raise ValueError(f"θ 必須是一維、長度 {len(names)}，收到形狀 {values.shape}")
    if not jnp.issubdtype(values.dtype, jnp.floating):
        raise TypeError(f"θ 必須是浮點陣列，收到 {values.dtype}")
    parameters = []
    offset = 0
    for design in designs:
        parameters.append({name: values[offset + index] for index, name in enumerate(design.variables)})
        offset += len(design.variables)
    return tuple(parameters)


# ---- 整條可微鏈（替身那一層：今天只有六面） ----

def kept_impedance_rows(designs: Sequence[SurfaceDesign], frequencies: Sequence[float] | NDArray[np.float64], *,
                        air: PhysicsConstants, ranges: PorousModelRanges) -> tuple[NDArray[np.complex128] | None, ...]:
    """每面「保留原牆」那一列垂直入射阻抗（雙精度複數，``(F,)``）；其餘面 None。

    走產品 ``surface_impedance``（非可微入口），頻率軸照終點 ``material_impedances`` 同一個寫法轉成雙精度 JAX 陣列：
    替身鏈建目標時用的常數列與終點完整模型用的阻抗是同一支函式、同一個輸入算的，雙精度行程下逐位相同（θ 是單精度時，
    目標函式裡換進去的是這一列轉成 complex64 的版本）。要在雙精度已開的行程裡呼叫。
    """
    axis = jnp.asarray(np.asarray(frequencies, dtype=np.float64))
    rows: list[NDArray[np.complex128] | None] = []
    for design in designs:
        if design.kept_material is None:
            rows.append(None)
            continue
        values, _ = surface_impedance(design.kept_material, axis, air=air, ranges=ranges)
        rows.append(np.asarray(values, dtype=np.complex128))
    return tuple(rows)


def design_templates(designs: Sequence[SurfaceDesign], frequencies_hz: jax.Array, *, air: PhysicsConstants,
                     ranges: PorousModelRanges) -> tuple[ConstructionTemplate | None, ...]:
    """每面的可微樣板（:func:`design_template_material` 那份構造、設計變數照 ``design.variables``）；沒有樣板的面 None。
    用具體值建，要在雙精度已開的行程裡呼叫。樣板綁在建它的這條軸上（:func:`on_axis`：實測表原牆的表內外照雙精度判，
    單精度求值不換邊，Astra 補審第十批 #1121 r1-1）；在別條軸上求值要重綁。"""
    return tuple(
        None if (material := design_template_material(design)) is None
        else on_axis(_design_template(material, design, frequencies_hz, air=air, ranges=ranges), frequencies_hz)
        for design in designs)


def _design_template(material: SurfaceMaterial, design: SurfaceDesign, frequencies_hz: jax.Array, *, air: PhysicsConstants,
                     ranges: PorousModelRanges) -> ConstructionTemplate:
    """有其他可調參數（#1564）的面板厚當變數時板重跟著走；舊家族照原本那一個呼叫（逐位同一條路）。"""
    if design.extras:
        return build_template(material, frequencies_hz, air=air, ranges=ranges, variables=design.variables, linked_mass=True)
    return build_template(material, frequencies_hz, air=air, ranges=ranges, variables=design.variables)


def _patch_impedances(templates: Sequence[ConstructionTemplate | None], parameters: Sequence[Mapping[str, jax.Array]],
                      axis: jax.Array, *, air: PhysicsConstants) -> TemplateImpedances:
    """面片樣板的阻抗；不貼片的零只作佔位，呼叫端隨後換入已驗過的原材料常數列。"""
    rows = tuple(jnp.zeros(axis.shape, dtype=jnp.result_type(axis.dtype, jnp.complex64)) if template is None else
                 surface_impedance_from_parameters(template, values, axis, air=air)
                 for template, values in zip(templates, parameters, strict=True))
    return TemplateImpedances(jnp.stack(rows), jnp.asarray([template is None for template in templates], dtype=bool))


# 面片阻抗的公開別名；原搜尋仍使用同一份既有實作與私名。
patch_impedances = _patch_impedances


def chain_objective(model: ReducedModel, designs: Sequence[SurfaceDesign],
                    objective_constants: GradientObjectiveConstants, *, air: PhysicsConstants,
                    ranges: PorousModelRanges, frequencies: Sequence[float] | NDArray[np.float64],
                    frequency_batch: int | None = None, single_precision: bool = False,
                    device_constants: ReducedConstants | None = None) -> Callable[[jax.Array], tuple[jax.Array, GradientObjectiveArrays]]:
    """回 ``θ → (objective_total, 各分項)`` 的純函式，可 ``jax.jit``／``jax.grad``、預設精度跟 θ 走。

    顯卡模式的材料與替身求解維持單精度，聲壓轉成 complex128 後才進既有評分；帳本恆等式仍用雙精度守。
    ``device_constants`` 是同一替身已轉單精度的裝置常數；搜尋工廠明確傳入，所有配置共用。

    θ → 每面參數 → 垂直入射阻抗（``wall_impedances_from_templates``）→ 替身聲壓（``reduced_pressures``）
    → 梯度目標（``gradient_objective_from_pressures``：第一階段兩分項合分原樣，加權重 × 大峰代理；#561 壬一）。
    梯度沿新合分走；舊合分（``screening_total``）同一次求值一起交回。樣板用具體值建，要在雙精度已開的行程裡呼叫；
    設計清單照替身的有序面片清單、只有一種安裝方式（:func:`designs_mount`，混了拒收）。
    樣板照 :func:`design_templates`（貼在原牆上的面背後接原牆）。保留原牆的面：建目標時用 :func:`kept_impedance_rows` 算一次當常數列，
    目標函式裡轉成 θ 對應的複數精度、換進那一列，剛性遮罩那一格是 False；求值入口的語意（None 樣板＝剛性）不動。
    """
    require_matching_patches(model, tuple(d.surface_id for d in designs))
    for design, (_, zone) in zip(designs, model.patch_keys, strict=True):
        if zone and design.material is None and design.kept_material is None:
            raise ValueError(f"分區面片 {design.surface_id} 一定要有材料")
    designs_mount(designs)
    axis = np.asarray(frequencies, dtype=np.float64)
    if axis.shape != (len(model.frequencies_hz),) or not np.array_equal(axis, np.asarray(model.frequencies_hz)):
        raise ValueError("頻率軸必須等於替身的頻率軸")
    if objective_constants.log2_frequencies.shape != axis.shape:
        raise ValueError("目標常數的頻率軸長度跟替身不同")
    constants = reduced_constants(model)
    double_axis = jnp.asarray(axis)
    templates = design_templates(designs, double_axis, air=air, ranges=ranges)
    frozen_designs = tuple(designs)
    kept_rows = tuple((index, row) for index, row in enumerate(kept_impedance_rows(designs, axis, air=air, ranges=ranges))
                      if row is not None)
    not_kept = jnp.asarray([design.kept_material is None for design in designs], dtype=bool)

    def objective(theta: jax.Array, reduced: ReducedConstants = constants) -> tuple[jax.Array, GradientObjectiveArrays]:
        values = jnp.asarray(theta)
        parameters = surface_parameters(frozen_designs, values)
        frequency_axis = jnp.asarray(reduced.frequencies_hz, dtype=values.dtype)
        impedances = (_patch_impedances(templates, parameters, frequency_axis, air=air)
                      if any(zone for _, zone in model.patch_keys) else
                      wall_impedances_from_templates(templates, parameters, frequency_axis, air=air))
        walls = impedances.values
        for index, row in kept_rows:
            walls = walls.at[index].set(jnp.asarray(row, dtype=walls.dtype))
        rigid = jnp.logical_and(impedances.rigid_mask, not_kept)
        pressures = reduced_pressures(reduced, walls, rigid_mask=rigid, frequency_batch=frequency_batch)
        if single_precision:
            pressures = pressures.astype(jnp.complex128)
        result = gradient_objective_from_pressures(objective_constants, pressures)
        return result.objective_total, result

    return SinglePrecisionObjective(objective, constants, device_constants=device_constants) if single_precision else objective
