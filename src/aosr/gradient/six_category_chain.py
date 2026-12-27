"""θ → 材料四路阻抗 → 替身聲壓 → 六類；聲源與面片必須跟替身同序。直解不走這裡（:mod:`~aosr.gradient.direct_objective`）。

四路阻抗與散射住 :mod:`~aosr.gradient.impedance_angles`，這裡只接替身聲壓與評分，並照原名接出舊讀者要的名字。

呼叫端先建一份 SixCategoryConstants（六類幾何與評分常數），所有候選共用。
工廠只建材料樣板與保留牆常數，不重建幾何；精度跟 θ 走。
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.gradient.impedance_angles import (
    ImpedanceFunction as ImpedanceFunction, ImpedanceParts, Routes, angle_impedance,
    design_materials as design_materials, design_scattering as design_scattering,
    design_scattering_overrides as design_scattering_overrides, four_route_impedances,
    patched_scattering as patched_scattering, scattering_wall as scattering_wall,
)
from aosr.gradient.patch_merge import (
    MergedDeviceConstants, PatchGroups, bound_device_constants, check_patch_groups, merged_constants,
)
from aosr.gradient.six_category_gpu import (
    ScoreArrays, SixCategoryChainAux as SixCategoryChainAux, SixCategorySinglePrecisionObjective,
    score_array_names, validate_score_angles,
)
from aosr.gradient.surface_design import SurfaceDesign, designs_mount
from aosr.gradient.surrogate_guard import require_matching_frequencies, require_matching_patches, require_matching_sources
from aosr.materials.construction_diff import build_template
from aosr.physics.fem_reduced import ReducedModel
from aosr.physics.fem_reduced_jax import ReducedConstants, reduced_constants, reduced_pressures
from aosr.scoring.six_category_jax import SixCategoryConstants, constant_absorption_mask, six_category_costs


type SixCategoryChainObjective = Callable[[jax.Array], tuple[jax.Array, SixCategoryChainAux]]

_angle_impedance = angle_impedance


def _impedance_function(designs: tuple[SurfaceDesign, ...], c: SixCategoryConstants, *,
                        air: PhysicsConstants, ranges: PorousModelRanges, single_precision: bool = False) -> ImpedanceFunction:
    """四路阻抗的舊名入口；算式只有 :func:`~aosr.gradient.impedance_angles.four_route_impedances` 那一份。

    建樣板與逐角求值用本模組當下的名字交進去，旁聽或替換這兩個名字的呼叫端照舊有效。"""
    return four_route_impedances(designs, c, air=air, ranges=ranges, single_precision=single_precision,
                                 parts=ImpedanceParts(build_template, _angle_impedance))


impedance_function = _impedance_function


def _score(scoring: SixCategoryConstants, routes: Routes, pressures: jax.Array, flags: jax.Array,
           dtype: jnp.dtype) -> tuple[jax.Array, SixCategoryChainAux]:
    """四路阻抗與（聲源、座位、頻率）聲壓 → 搜尋目標與分項；五個數值輸入先統一精度。"""
    z_fem, z_normal, z_early, z_paris, p = (jnp.asarray(x, dtype=dtype) for x in (*routes, pressures))
    categories = six_category_costs(scoring, z_fem, z_normal, z_early, z_paris, p, flags)
    aux = SixCategoryChainAux(categories, categories.objective_total, categories.product_total)
    return aux.objective_total, aux


def _check_inputs(model: ReducedModel, designs: tuple[SurfaceDesign, ...], c: SixCategoryConstants,
                  frequencies: Sequence[float] | NDArray[np.float64]) -> None:
    ids = tuple(d.surface_id for d in designs)
    require_matching_sources(model, c.source_ids)
    require_matching_patches(model, ids)
    if ids != tuple(str(x) for x in c.patch_ids):
        raise ValueError('六類常數與設計的有序面片清單不同')
    designs_mount(designs)
    require_matching_frequencies(model, frequencies, c.fem_frequencies_hz)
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
                                 six_category_constants: SixCategoryConstants, *, air: PhysicsConstants, ranges: PorousModelRanges,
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
    低頻那一類是三項低頻尺（#2142），在六類組裝裡算；aux.categories.low_frequency_axes 是它的三軸。
    single_precision=True 時 θ／四路材料阻抗／替身聲壓單精度；五個數值輸入升 complex128 才進六類。
    低頻那一類在六類裡，同樣先升 complex128；帳本恆等式用雙精度守。
    device_constants／score_arrays 讓所有候選共用裝置常數；六類評分常數不降精度。
    scattering_by_wall 傳場景原有的牆面散射；新材料沒帶散射就退回它，牆也沒填才用產品預設。
    corner_walls（#2026 第二棒）是斜牆分區那幾角對到的側牆（:func:`~aosr.gradient.boundary.scheme_corner_walls`），
    斜牆分區沒帶散射時照側牆的整面值；有斜牆分區換材料卻沒給就停（:func:`scattering_wall`）。
    inherited_corners（#2026 第二棒 R1）是方案裡沒自帶散射的斜牆分區：側牆換了材料，它們跟著換（:func:`design_scattering`）。
    六類評分的大幾何、路徑、平滑矩陣與各浮點向量則由包裝明確動態傳入。
    未包裝的 float32 θ 仍沿用原本精度跟輸入走的純函式介面。
    patch_groups（#2024，:mod:`~aosr.gradient.patch_merge`）給了時，替身求解只交每組代表片的阻抗，裝置常數是合併後那一份：
    沒給 device_constants 就在主機上照分組相加；給了就要是 merged_device_constants 綁成的那一包，來源替身與分組逐組相同才收
    （審查第 1 輪：只核份數時，份數相同、組員不同的舊常數會靜默算錯）。評分照舊吃每一片的四路阻抗。
    """
    if not single_precision and (device_constants is not None or score_arrays is not None):
        raise ValueError('裝置常數只供六類單精度包裝使用')
    frozen_designs = tuple(designs)
    _check_inputs(model, frozen_designs, six_category_constants, frequencies)
    validate_score_angles(six_category_constants)
    c = design_scattering(frozen_designs, six_category_constants, scattering_by_wall=scattering_by_wall,
                          corner_walls=corner_walls, inherited_corners=inherited_corners)
    if score_arrays is not None and c is not six_category_constants:
        # 單精度包裝在呼叫時用共用的雙精度陣列重綁每一個數值欄：散射換過的這一份要換成自己的那一格，不然又被共用的
        # 原牆散射蓋回去（審查：顯卡那條搜尋照舊用原區散射、匯出卻寫材料的）。其餘欄照共用。
        score_arrays = tuple(jax.device_put(c.scattering_by_patch) if name == 'scattering_by_patch' else array
                             for name, array in zip(score_array_names(c), score_arrays, strict=True))
    impedance_for = _impedance_function(frozen_designs, c, air=air, ranges=ranges, single_precision=single_precision)
    flags = constant_absorption_mask(design_materials(frozen_designs), c.union_frequencies_hz)
    constants, device = _reduced_for(model, frozen_designs, patch_groups, device_constants)
    representatives = None if patch_groups is None else np.asarray(patch_groups.representatives(), dtype=np.intp)

    def objective(theta: jax.Array, reduced: ReducedConstants = constants,
                  scoring: SixCategoryConstants = c) -> tuple[jax.Array, SixCategoryChainAux]:
        values = jnp.asarray(theta)
        routes = impedance_for(values, scoring)
        walls = routes[0] if representatives is None else routes[0][representatives]
        pressures = reduced_pressures(reduced, walls, rigid_mask=jnp.zeros(walls.shape[0], dtype=bool), frequency_batch=frequency_batch)
        dtype = jnp.complex128 if single_precision else jnp.result_type(values.dtype, jnp.complex64)
        return _score(scoring, routes, jnp.transpose(pressures, (1, 2, 0)), jnp.asarray(flags), dtype)

    return SixCategorySinglePrecisionObjective(objective, constants, c, device_constants=device,
                                               score_arrays=score_arrays,
                                               _trusted_angle_fields=True) if single_precision else objective
