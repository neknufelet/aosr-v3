"""θ → 材料四路阻抗 → 替身聲壓 → 六類；聲源與面片必須跟替身同序。

呼叫端先建一份 SixCategoryConstants（六類幾何與評分常數），所有候選共用。
工廠只建材料樣板與保留牆常數，不重建幾何；精度跟 θ 走。
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import nullcontext
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.gradient.boundary import is_corner_surface
from aosr.gradient.material_gradient import (
    SurfaceDesign, design_template_material, design_templates, designs_mount,
    kept_impedance_rows, patch_impedances, surface_parameters,
)
from aosr.gradient.patch_merge import (
    MergedDeviceConstants, PatchGroups, bound_device_constants, check_patch_groups, merged_constants,
)
from aosr.gradient.surrogate_guard import require_matching_frequencies, require_matching_patches, require_matching_sources
from aosr.gradient.impedance_angles import impedance_at_angles_or_empty
from aosr.gradient.six_category_gpu import (
    ScoreArrays, SixCategorySinglePrecisionObjective, _is_trusted_score_angle,
    score_array_names, validate_score_angles,
)
from aosr.materials import transfer_matrix as tmm
from aosr.materials.construction_diff import (
    ConstructionTemplate, build_template, measured_table_impedance, measured_table_template, on_axis,
    surface_impedance_from_parameters, table_hits,
)
from aosr.materials.construction import _outside_table
from aosr.materials.construction_models import ConstantImpedance, MeasuredImpedance, SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_jax import ReducedConstants, reduced_constants, reduced_pressures, wall_impedances_from_templates
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays, GradientObjectiveConstants, gradient_objective_from_pressures
from aosr.scoring.six_category_jax import SixCategoryArrays, SixCategoryConstants, constant_absorption_mask, six_category_costs, _six_category_costs


class SixCategoryChainAux(NamedTuple):
    """六類代價與旗標、兩個總分，以及舊低頻的 screening／proxy／objective_total（篩選／代理／目標）。"""

    categories: SixCategoryArrays
    low_frequency: GradientObjectiveArrays
    objective_total: jax.Array
    product_total: jax.Array


type SixCategoryChainObjective = Callable[[jax.Array], tuple[jax.Array, SixCategoryChainAux]]
type ImpedanceFunction = Callable[[jax.Array, SixCategoryConstants], tuple[jax.Array, jax.Array, jax.Array, jax.Array]]


def _materials(designs: Sequence[SurfaceDesign]) -> tuple[SurfaceMaterial, ...]:
    materials = []
    for design in designs:
        material = design_template_material(design) if design.material is not None else design.kept_material
        if material is None:
            raise ValueError(f"六類面片 {design.surface_id} 必須有材料；無材料的合成剛性面沒有六類阻抗")
        materials.append(material)
    return tuple(materials)


design_materials = _materials


def _angle_impedance(material: SurfaceMaterial, template: ConstructionTemplate | None,
                     parameters: dict[str, jax.Array], axis: jax.Array, angles: jax.Array | None,
                     *, air: PhysicsConstants, outside: NDArray[np.bool_] | None = None,
                     hits: NDArray[np.intp] | None = None) -> jax.Array:
    def calculate() -> jax.Array:
        if isinstance(material, ConstantImpedance):
            shape = axis.shape if angles is None else (axis.size, angles.size)
            return jnp.full(shape, complex(material.impedance_pa_s_m), dtype=jnp.result_type(axis.dtype, jnp.complex64))
        assert template is not None
        if isinstance(material, MeasuredImpedance):
            # 實測表：表內照局部反應攤開、表外底構造（template 是底構造的無變數樣板），跟貼牆背後實測表同一支；
            # 表外遮罩與命中列由呼叫端在雙精度原始軸上判（遮罩跟晚期吸音遮罩同一支），單精度捨入不換邊、不丟命中（2-19）。
            return measured_table_impedance(material, template, axis, air=air, incidence_angles_deg=angles, outside=outside, hits=hits)
        return surface_impedance_from_parameters(template, parameters, axis, air=air, incidence_angles_deg=angles)
    return impedance_at_angles_or_empty(axis, angles, calculate)


def _angles(values: NDArray[np.float64], dtype: np.dtype) -> jax.Array:
    """沿用 Paris 角生成器護欄；90 度前一格轉單精度時不可變成 90 度。"""
    if not tmm._has_tracer(values):
        target = np.dtype(dtype)
        edge = np.nextafter(target.type(90.0), target.type(0.0))
        return cast(jax.Array, np.minimum(np.asarray(values, dtype=target), edge))
    edge = jnp.nextafter(jnp.asarray(90., dtype=dtype), jnp.asarray(0., dtype=dtype))
    return jnp.minimum(jnp.asarray(values, dtype=dtype), edge)


def _impedance_function(designs: tuple[SurfaceDesign, ...], c: SixCategoryConstants, *,
                        air: PhysicsConstants, ranges: PorousModelRanges, single_precision: bool = False) -> ImpedanceFunction:
    # _impedance_function 只計算各角度阻抗（不做積分），故 paris_angles_deg 僅驗角度範圍；
    # 公開入口 six_category_chain_objective 與 six_category_gpu 另行嚴格驗證至少兩點且嚴格遞增。
    tmm._validate_angles_deg(c.angles_deg, allow_empty=True)
    tmm._validate_angles_deg(c.paris_angles_deg)
    materials = _materials(designs)
    templates = design_templates(designs, jnp.asarray(c.union_frequencies_hz), air=air, ranges=ranges)
    union = jnp.asarray(c.union_frequencies_hz)
    angle_templates = tuple(template if template is not None or isinstance(material, ConstantImpedance) else
        measured_table_template(material, union, air=air, ranges=ranges) if isinstance(material, MeasuredImpedance) else
        build_template(material, union, air=air, ranges=ranges, variables=())
        for material, template in zip(materials, templates, strict=True))
    kept = tuple((i, row) for i, row in enumerate(kept_impedance_rows(designs, c.fem_frequencies_hz, air=air, ranges=ranges)) if row is not None)
    zoned = any('@' in d.surface_id for d in designs)

    def sides(axis: NDArray[np.float64]) -> tuple[NDArray[np.bool_] | None, ...]:
        # 表內外照原始雙精度頻率判一次（產品入口 construction._outside_table；constant_absorption_mask 也是這一支），不讓 float32 捨入後重判。
        return tuple(_outside_table(m, cast(jax.Array, np.asarray(axis, dtype=np.float64))) if isinstance(m, MeasuredImpedance) else None
                     for m in materials)

    def rows(axis: NDArray[np.float64]) -> tuple[NDArray[np.intp] | None, ...]:
        # 命中實測表哪一列也照原始雙精度頻率判一次（#1468 第二步 2-19：單精度存不下的表列頻率捨入後判不出命中）。
        return tuple(table_hits(m, axis) if isinstance(m, MeasuredImpedance) else None for m in materials)

    fem_sides, report_sides, union_sides = (sides(c.fem_frequencies_hz), sides(c.frequencies_hz), sides(c.union_frequencies_hz))
    fem_hits, report_hits, union_hits = (rows(c.fem_frequencies_hz), rows(c.frequencies_hz), rows(c.union_frequencies_hz))

    def bound(group: Sequence[ConstructionTemplate | None], axis: NDArray[np.float64]) -> tuple[ConstructionTemplate | None, ...]:
        # 貼在實測表原牆上的樣板：原牆表內外也照這條軸的雙精度值判一次（Astra 補審第十批 #1121 r1-1），三條軸各綁各的。
        return tuple(None if template is None else on_axis(template, axis) for template in group)

    fem_templates, fem_angle = bound(templates, c.fem_frequencies_hz), bound(angle_templates, c.fem_frequencies_hz)
    report_angle, union_angle = bound(angle_templates, c.frequencies_hz), bound(angle_templates, c.union_frequencies_hz)

    def impedances(theta: jax.Array, arrays: SixCategoryConstants = c) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        parameters = surface_parameters(designs, theta)
        fem_axis = jnp.asarray(arrays.fem_frequencies_hz, dtype=theta.dtype)
        fem = (patch_impedances(fem_templates, parameters, fem_axis, air=air) if zoned else
               wall_impedances_from_templates(fem_templates, parameters, fem_axis, air=air)).values
        for index, row in kept:
            # 舊 CPU 雙精度沿用預算列；新單精度鏈的保留構造也實跑 float32 TMM，不能只降型。
            value = (_angle_impedance(materials[index],fem_angle[index],parameters[index],fem_axis,None,air=air,outside=fem_sides[index],
                                      hits=fem_hits[index])
                     if single_precision and not isinstance(materials[index],ConstantImpedance) else jnp.asarray(row,dtype=fem.dtype))
            fem = fem.at[index].set(value)
        report_axis = jnp.asarray(arrays.frequencies_hz, dtype=theta.dtype)
        union_axis = jnp.asarray(arrays.union_frequencies_hz, dtype=theta.dtype)
        oblique_trusted = _is_trusted_score_angle(arrays.angles_deg, kind="angles")
        paris_trusted = _is_trusted_score_angle(arrays.paris_angles_deg, kind="paris")
        normal, oblique, paris = [], [], []
        for i, (material, template, values) in enumerate(zip(materials, report_angle, parameters, strict=True)):
            a, b = (int(x) for x in c.angle_offsets[i:i+2])
            normal.append(_angle_impedance(material, template, values, report_axis, None, air=air, outside=report_sides[i],
                                           hits=report_hits[i]))
            oblique_angles = _angles(arrays.angles_deg[a:b], theta.dtype)
            with tmm._prevalidated_angles(oblique_angles) if oblique_trusted else nullcontext():
                oblique.append(_angle_impedance(material, template, values, report_axis, oblique_angles, air=air,
                                                outside=report_sides[i], hits=report_hits[i]))
            paris_angles = _angles(arrays.paris_angles_deg, theta.dtype)
            with tmm._prevalidated_angles(paris_angles) if paris_trusted else nullcontext():
                paris.append(_angle_impedance(material, union_angle[i], values, union_axis, paris_angles,
                                              air=air, outside=union_sides[i], hits=union_hits[i]))
        return fem, jnp.stack(normal), jnp.concatenate(oblique, axis=1), jnp.stack(paris)

    return impedances


impedance_function = _impedance_function


def patched_scattering(rows: NDArray[np.float64], report_hz: Sequence[float],
                       overrides: Mapping[int, MaterialScattering]) -> NDArray[np.float64]:
    """六類常數的面片散射（一維每片一個數，或「面片 × 報表頻率」二維）換掉 ``overrides`` 那幾片（鍵是面片序）。

    寫法同 ``_six_category_build._scattering_by_patch``：換上去的都只帶一個數、原本又是一維時照舊一維，其餘攤成二維、
    逐頻帶的照材料自己的頻帶在報表頻率上取值（:meth:`MaterialScattering.on_axis`）。沒有要換的就原樣交回。"""
    if not overrides:
        return rows
    current = np.asarray(rows, dtype=np.float64)
    if current.ndim == 1 and all(item.value is not None for item in overrides.values()):
        result = current.copy()
        for index, item in overrides.items():
            result[index] = cast(float, item.value)
        return result
    axis = tuple(float(f) for f in report_hz)
    result = current.copy() if current.ndim == 2 else np.repeat(current[:, None], len(axis), axis=1)
    for index, item in overrides.items():
        result[index] = item.on_axis(axis)
    return result


def design_scattering_overrides(designs: Sequence[SurfaceDesign]) -> dict[int, MaterialScattering | None]:
    """以面片序點名散射變更：新材料沒帶就清掉（None），保留原牆的片不列入。

    正式建構入口以 preset_id 表示換家族或固定候選，保留原牆時是 None，不必讀材料內容；
    留出評分把換材面攤成無樣板 kept_material 時以 replaced_scattering 標記（#1841）。
    已帶材料散射的仍沿用舊入口直接套用；候選身分是額外資訊，沒有時只套用明帶的材料散射。
    搜尋、終點與匯出共用這一支判法；按面片序對齊，不要求舊入口額外提供面片身分欄位。
    """
    return {
        index: getattr(design, "scattering", None)
        for index, design in enumerate(designs)
        if getattr(design, "scattering", None) is not None
        or getattr(design, "preset_id", None) is not None
        or bool(getattr(design, "replaced_scattering", False))
    }


def scattering_wall(surface_id: str, corner_walls: Mapping[str, str] | None) -> str:
    """面片換了材料又沒帶散射時，退回哪一面外框牆的整面值：外框牆與它的分區照自己那一面；斜牆分區（「角名@區代號」，
    #2026 第二棒）照那一角對到的側牆（``corner_walls``，方案取 :func:`~aosr.gradient.boundary.scheme_corner_walls`）。
    斜牆分區查不到側牆就停：角名不是外框牆名，查不到會默默退回產品預設。"""
    base = surface_id.partition('@')[0]
    if not is_corner_surface(surface_id):
        return base
    if corner_walls is None or base not in corner_walls:
        raise ValueError(f"斜牆分區 {surface_id} 沒帶散射要照側牆的整面值：要給這一角對到哪一面外框牆（corner_walls）")
    return corner_walls[base]


def _wall_value(walls: Mapping[str, float], name: str) -> MaterialScattering:
    return MaterialScattering(value=walls.get(name, MATERIAL_SCATTERING_DEFAULT_S), source='未指定材料散射：沿用整面牆或產品預設值')


def _corner_scattering(names: Sequence[str], changed: Mapping[int, MaterialScattering | None],
                       frame: Mapping[int, MaterialScattering], walls: Mapping[str, float],
                       corner_walls: Mapping[str, str] | None, inherited_corners: Collection[str] | None,
                       ) -> tuple[dict[int, MaterialScattering], dict[int, int]]:
    """斜牆分區的散射（#2026 第二棒 R1）：回（要換的片 → 散射, 照抄哪一片那一列）。

    換了材料：材料帶了散射照用；沒帶就跟側牆，側牆整面那一片這次換了取它的新值、沒換照抄它現在那一列（整面材料自帶的
    散射也在那一列裡）、分了區（沒有整面那一片）照場景那面填的數或產品預設。沒換材料、方案裡也沒自帶散射的區，側牆整面
    那一片這次換了就跟著換成它的新值。匯出方案重建六類常數時斜牆分區就是這樣繼承側牆（同 ``PlanLayerMaterials.scattering_on_axis``）。
    """
    position = {name: index for index, name in enumerate(names)}
    overrides: dict[int, MaterialScattering] = {}
    copies: dict[int, int] = {}
    for index, name in enumerate(names):
        if not is_corner_surface(name) or (index not in changed and not frame):
            continue
        if (item := changed.get(index)) is not None:
            overrides[index] = item
            continue
        side = scattering_wall(name, corner_walls)
        source = position.get(side)
        if index in changed:
            if source is not None and source in frame:
                overrides[index] = frame[source]
            elif source is not None:
                copies[index] = source
            else:
                overrides[index] = _wall_value(walls, side)
            continue
        if source is None or source not in frame:
            continue
        if inherited_corners is None:
            raise ValueError(f"側牆 {side} 換了材料，斜牆分區 {name} 要不要跟著換看它有沒有自帶散射："
                             "要給方案裡哪幾區沒帶散射（inherited_corners）")
        if name in inherited_corners:
            overrides[index] = frame[source]
    return overrides, copies


def design_scattering(designs: Sequence[SurfaceDesign], c: SixCategoryConstants, *,
                      scattering_by_wall: Mapping[str, float] | None,
                      corner_walls: Mapping[str, str] | None = None,
                      inherited_corners: Collection[str] | None = None) -> SixCategoryConstants:
    """只改共用判法點名的片：材料沒帶散射就退回整面牆，再退回產品預設，不能繼承舊材料的數字。斜牆分區沒帶自己的散射時
    跟它的側牆當下的散射走（:func:`_corner_scattering`）；``corner_walls``、``inherited_corners`` 由
    :func:`~aosr.gradient.boundary.scheme_corner_scattering` 一起給，要用到卻沒給就停。沒有斜牆分區時照舊。"""
    changed = design_scattering_overrides(designs)
    walls = scattering_by_wall or {}
    # 面片代號只在要退回牆值或斜牆分區時讀；舊入口的替身可以只帶判法那幾格（同 design_scattering_overrides）。
    names = [str(getattr(design, 'surface_id', '')) for design in designs]
    overrides: dict[int, MaterialScattering] = {}
    for index, item in changed.items():
        if not is_corner_surface(names[index]):
            overrides[index] = item if item is not None else _wall_value(walls, scattering_wall(names[index], corner_walls))
    frame = dict(overrides)
    # 沒給自己散射的斜牆跟著外框那面整面一區換；材料散射清掉時也跟著退回牆值或產品預設。
    overrides |= {len(designs) + slot: overrides[int(source)]
                  for slot, source in enumerate(np.asarray(c.fixed_scattering_source)) if int(source) in overrides}
    corner, copies = _corner_scattering(names, changed, frame, walls, corner_walls, inherited_corners)
    overrides |= corner
    if not overrides and not copies:
        return c
    report = tuple(float(f) for f in np.asarray(c.union_frequencies_hz)[np.asarray(c.report_indices)])
    rows = c.scattering_by_patch
    # 精確值沒變就不複製散射列或常數，單精度工廠也不會為同一份散射另建裝置陣列。
    overrides = {index: item for index, item in overrides.items()
                 if not np.array_equal(np.broadcast_to(rows[index], (len(report),)), item.on_axis(report))}
    copies = {index: source for index, source in copies.items() if not np.array_equal(rows[index], rows[source])}
    if not overrides and not copies:
        return c
    patched = patched_scattering(rows, report, overrides)
    if copies:
        # 照抄側牆那一列（逐頻的整列抄，不攤成一個數）；側牆那一片沒換，抄的是它原本那一列。
        patched = np.array(patched, dtype=np.float64, copy=True)
        for index, source in copies.items():
            patched[index] = patched[source]
    return c._replace(scattering_by_patch=patched)


def _check_inputs(model: ReducedModel, designs: tuple[SurfaceDesign, ...], objective: GradientObjectiveConstants,
                  c: SixCategoryConstants, frequencies: Sequence[float] | NDArray[np.float64]) -> None:
    ids = tuple(d.surface_id for d in designs)
    require_matching_sources(model, c.source_ids)
    require_matching_patches(model, ids)
    if ids != tuple(str(x) for x in c.patch_ids):
        raise ValueError('六類常數與設計的有序面片清單不同')
    designs_mount(designs)
    require_matching_frequencies(model, frequencies, c.fem_frequencies_hz)
    if any(not np.array_equal(a, b) for a, b in zip(objective, c.objective(), strict=True)):
        raise ValueError('低頻目標常數必須等於六類常數的搜尋低頻定義')
    if c.direct_distances_m.shape != (len(model.source_names), len(model.receiver_names)):
        raise ValueError('六類常數的聲源／座位數與替身不同')


def _reduced_for(model: ReducedModel, designs: tuple[SurfaceDesign, ...], groups: PatchGroups | None,
                 device_constants: ReducedConstants | MergedDeviceConstants | None
                 ) -> tuple[ReducedConstants, ReducedConstants | None]:
    """這一個目標用的（替身常數, 交給單精度包裝的裝置常數）。

    沒分組照舊、不收合併包；有分組先核這一組設計，裝置常數只收 :func:`~aosr.gradient.patch_merge.merged_device_constants`
    綁成的那一包，而且要是這一份替身、這一組分組建的（份數相同、組員不同也拒收，審查第 1 輪）。"""
    if groups is None:
        if isinstance(device_constants, MergedDeviceConstants):
            raise ValueError("合併過的裝置常數要連同建立它的面片合併分組一起交（patch_groups），不能當沒合併的常數用")
        return reduced_constants(model), device_constants
    check_patch_groups(groups, designs, fixed_layer_count=len(model.fixed_layers))
    if device_constants is None:
        return merged_constants(model, groups), None
    if not isinstance(device_constants, MergedDeviceConstants):
        raise ValueError("有面片合併分組時，裝置常數要是 merged_device_constants 綁成的那一包（帶著建立時的分組與來源替身）；"
                         "不收單獨一份常數，份數對得上也不收")
    bound = bound_device_constants(device_constants, model, groups)
    return bound, bound


def six_category_chain_objective(model: ReducedModel, designs: Sequence[SurfaceDesign],
                                 objective_constants: GradientObjectiveConstants, six_category_constants: SixCategoryConstants,
                                 *, air: PhysicsConstants, ranges: PorousModelRanges,
                                 frequencies: Sequence[float] | NDArray[np.float64], frequency_batch: int | None = None,
                                 single_precision: bool = False,
                                 device_constants: ReducedConstants | MergedDeviceConstants | None = None,
                                 score_arrays: ScoreArrays | None = None,
                                 scattering_by_wall: Mapping[str, float] | None,
                                 patch_groups: PatchGroups | None = None,
                                 corner_walls: Mapping[str, str] | None = None,
                                 inherited_corners: Collection[str] | None = None) -> SixCategoryChainObjective:
    """回 θ → (六類搜尋目標, aux 分項)；可 jit／grad（編譯／微分），精度跟 θ 走。

    工廠必須在雙精度已開的行程裡呼叫，讓樣板在涵蓋四路頻率的聯集軸上驗合法性。
    六類常數必須由呼叫端事先 build_constants 建一次；候選只改樣板與 constant_material（常數材料旗標）。
    保留構造用無變數樣板算角度阻抗，固定阻抗廣播；裸實測表（保留牆或准用清單的實測固定材料，#1082 段 2-3d）
    四路走 construction_diff.measured_table_impedance（表內攤開、表外底構造），晚期吸音照產品入口逐頻分流
    （constant_absorption_mask：表內固定阻抗換算、表外底構造 Paris）。
    單精度的保留 Assembly 連 FEM 列也實跑 float32 TMM；舊鏈則把雙精度預算 FEM 列降型。
    這讓四路材料計算都守單精度界線，包含保留構造；J 的單雙精度差由開跑閘門守，各類差另記錄。
    貼牆背後是實測表、或保留 MountedOnWall(wall=實測表) 照收，走 construction_diff 的 JAX 內插。
    舊低頻直接呼叫原評分入口，aux.low_frequency 保留篩選、代理與目標原值。
    single_precision=True 時 θ／四路材料阻抗／替身聲壓單精度；五個數值輸入升 complex128 才進六類。
    低頻分項也先升 complex128，沿用舊單精度包裝的評分界線；帳本恆等式仍用雙精度守。
    device_constants／score_arrays 讓所有候選共用裝置常數；六類評分常數不降精度。
    scattering_by_wall 傳場景原有的牆面散射；新材料沒帶散射就退回它，牆也沒填才用產品預設。
    corner_walls（#2026 第二棒）是斜牆分區那幾角對到的側牆（:func:`~aosr.gradient.boundary.scheme_corner_walls`），
    斜牆分區沒帶散射時照側牆的整面值；有斜牆分區換材料卻沒給就停（:func:`scattering_wall`）。
    inherited_corners（#2026 第二棒 R1）是方案裡沒自帶散射的斜牆分區：側牆換了材料，它們跟著換（:func:`design_scattering`）。
    aux 的舊低頻小向量常數仍沿用原閉包，保留既有常量折疊的運算順序以守逐位控制；
    單精度六類低頻格與 J 共用這份低頻目標，不再建立另一份低頻目標圖。
    六類評分的大幾何、路徑、平滑矩陣與各浮點向量則由包裝明確動態傳入。
    未包裝的 float32 θ 仍沿用原本精度跟輸入走的純函式介面。
    patch_groups（#2024，:mod:`~aosr.gradient.patch_merge`）給了時，替身求解只交每組代表片的阻抗，裝置常數是合併後那一份：
    沒給 device_constants 就在主機上照分組相加；給了就要是 merged_device_constants 綁成的那一包，來源替身與分組逐組相同才收
    （審查第 1 輪：只核份數時，份數相同、組員不同的舊常數會靜默算錯）。評分照舊吃每一片的四路阻抗。
    """
    if not single_precision and (device_constants is not None or score_arrays is not None):
        raise ValueError('裝置常數只供六類單精度包裝使用')
    frozen_designs = tuple(designs)
    _check_inputs(model, frozen_designs, objective_constants, six_category_constants, frequencies)
    validate_score_angles(six_category_constants)
    c = design_scattering(frozen_designs, six_category_constants, scattering_by_wall=scattering_by_wall,
                          corner_walls=corner_walls, inherited_corners=inherited_corners)
    if score_arrays is not None and c is not six_category_constants:
        # 單精度包裝在呼叫時用共用的雙精度陣列重綁每一個數值欄：散射換過的這一份要換成自己的那一格，不然又被共用的
        # 原牆散射蓋回去（審查：顯卡那條搜尋照舊用原區散射、匯出卻寫材料的）。其餘欄照共用。
        score_arrays = tuple(jax.device_put(c.scattering_by_patch) if name == 'scattering_by_patch' else array
                             for name, array in zip(score_array_names(c), score_arrays, strict=True))
    impedance_for = _impedance_function(frozen_designs, c, air=air, ranges=ranges, single_precision=single_precision)
    flags = constant_absorption_mask(_materials(frozen_designs), c.union_frequencies_hz)
    constants, device = _reduced_for(model, frozen_designs, patch_groups, device_constants)
    representatives = None if patch_groups is None else np.asarray(patch_groups.representatives(), dtype=np.intp)

    def objective(theta: jax.Array, reduced: ReducedConstants = constants,
                  scoring: SixCategoryConstants = c) -> tuple[jax.Array, SixCategoryChainAux]:
        values = jnp.asarray(theta)
        fem, normal, early, paris = impedance_for(values, scoring)
        walls = fem if representatives is None else fem[representatives]
        pressures = reduced_pressures(reduced, walls, rigid_mask=jnp.zeros(walls.shape[0], dtype=bool), frequency_batch=frequency_batch)
        dtype = jnp.complex128 if single_precision else jnp.result_type(values.dtype, jnp.complex64)
        z_fem, z_normal, z_early, z_paris, p = (jnp.asarray(x, dtype=dtype)
            for x in (fem, normal, early, paris, jnp.transpose(pressures, (1, 2, 0))))
        if single_precision:
            low = gradient_objective_from_pressures(objective_constants, pressures.astype(jnp.complex128))
            categories = _six_category_costs(scoring, z_fem, z_normal, z_early, z_paris, p, jnp.asarray(flags),
                                             low_frequency=lambda _: low.objective_total)
        else:
            categories = six_category_costs(scoring, z_fem, z_normal, z_early, z_paris, p, jnp.asarray(flags))
            low = gradient_objective_from_pressures(objective_constants, pressures)
        aux = SixCategoryChainAux(categories, low, categories.objective_total, categories.product_total)
        return aux.objective_total, aux

    return SixCategorySinglePrecisionObjective(objective, constants, c, device_constants=device,
                                               score_arrays=score_arrays,
                                               _trusted_angle_fields=True) if single_precision else objective
