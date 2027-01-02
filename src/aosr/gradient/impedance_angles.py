"""3.1 評分的材料那一側：設計 → 四路阻抗、散射；只取設計、材料與純計算，不碰找法、求解器。

四路是有限元素、正入射、逐角早反射、
Paris，順序照 :func:`~aosr.scoring.six_category_jax.six_category_costs`；逐角求值遇到空角表不呼叫材料求值器。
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
from aosr.geometry.plan_walls import CORNERS
from aosr.geometry.shoebox import Wall
from aosr.gradient.six_category_gpu import _is_trusted_score_angle
from aosr.gradient.surface_design import SurfaceDesign, design_template_material
from aosr.materials import transfer_matrix as tmm
from aosr.materials.construction import _outside_table, surface_impedance
from aosr.materials.construction_diff import (
    ConstructionTemplate, build_template, measured_table_impedance, measured_table_template, on_axis,
    surface_impedance_from_parameters, table_hits,
)
from aosr.materials.construction_models import ConstantImpedance, MeasuredImpedance, SurfaceMaterial
from aosr.materials.scattering import MaterialScattering
from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S
from aosr.scoring.six_category_jax import SixCategoryConstants

type Routes = tuple[jax.Array, jax.Array, jax.Array, jax.Array]
type ImpedanceFunction = Callable[[jax.Array, SixCategoryConstants], Routes]
type HostRoutes = tuple[NDArray[np.complexfloating], NDArray[np.complexfloating], NDArray[np.complexfloating], NDArray[np.complexfloating]]
type Pullback = Callable[[Sequence[jax.Array | NDArray[np.complex128]]], NDArray[np.float64]]


def impedance_at_angles_or_empty(axis: jax.Array, angles: jax.Array | None,
                                 calculate: Callable[[], jax.Array]) -> jax.Array:
    """空角表回 (F, 0) 複數列，精度跟頻率軸走；非空與法向入口原樣求值。"""
    if angles is not None and angles.size == 0:
        return jnp.empty((axis.size, 0), dtype=jnp.result_type(axis.dtype, jnp.complex64))
    return calculate()


# ---- 設計 → 參數與樣板 ----

def surface_parameters(designs: Sequence[SurfaceDesign], theta: jax.Array) -> tuple[dict[str, jax.Array], ...]:
    """θ 照面序、每面照 ``design.variables`` 切回參數字典（零維、與 θ 同精度）；沒有變數的面是空字典。可在追蹤中用。"""
    values = jnp.asarray(theta)
    count = sum(len(design.variables) for design in designs)
    if values.ndim != 1 or values.shape[0] != count:
        raise ValueError(f"θ 必須是一維、長度 {count}，收到形狀 {values.shape}")
    if not jnp.issubdtype(values.dtype, jnp.floating):
        raise TypeError(f"θ 必須是浮點陣列，收到 {values.dtype}")
    cells = iter(range(count))
    return tuple({name: values[next(cells)] for name in design.variables} for design in designs)


def design_templates(designs: Sequence[SurfaceDesign], frequencies_hz: jax.Array, *, air: PhysicsConstants,
                     ranges: PorousModelRanges, build: Callable[..., ConstructionTemplate] = build_template,
                     ) -> tuple[ConstructionTemplate | None, ...]:
    """每面的可微樣板；沒有樣板的面 None。用具體值建，要在雙精度已開的行程裡呼叫。

    樣板綁在建它的這條軸上（:func:`~aosr.materials.construction_diff.on_axis`），在別條軸上求值要重綁。
    有其他可調參數（#1564）的面板厚當變數時板重跟著走。"""
    templates: list[ConstructionTemplate | None] = []
    for design in designs:
        material = design_template_material(design)
        if material is None:
            templates.append(None)
            continue
        linked = {"linked_mass": True} if design.extras else {}
        templates.append(on_axis(build(material, frequencies_hz, air=air, ranges=ranges, variables=design.variables, **linked), frequencies_hz))
    return tuple(templates)


def kept_impedance_rows(designs: Sequence[SurfaceDesign], frequencies: Sequence[float] | NDArray[np.float64], *,
                        air: PhysicsConstants, ranges: PorousModelRanges) -> tuple[NDArray[np.complex128] | None, ...]:
    """每面「保留原牆」那一列垂直入射阻抗（雙精度，``(F,)``）；其餘面 None。

    走產品 ``surface_impedance``（非可微入口），跟終點完整模型用同一支函式、同一個輸入，雙精度行程下逐位相同。"""
    axis = jnp.asarray(np.asarray(frequencies, dtype=np.float64))
    return tuple(None if design.kept_material is None else
                 np.asarray(surface_impedance(design.kept_material, axis, air=air, ranges=ranges)[0], dtype=np.complex128)
                 for design in designs)


def _fem_rows(templates: Sequence[ConstructionTemplate | None], parameters: Sequence[Mapping[str, jax.Array]],
              axis: jax.Array, *, air: PhysicsConstants) -> jax.Array:
    """有限元素那一路 ``(P,F)``；沒有樣板的面先填零佔位，呼叫端隨後換入保留材料那一列。"""
    return jnp.stack([jnp.zeros(axis.shape, dtype=jnp.result_type(axis.dtype, jnp.complex64)) if template is None else
                      surface_impedance_from_parameters(template, values, axis, air=air)
                      for template, values in zip(templates, parameters, strict=True)])


# ---- 四路阻抗 ----

def design_materials(designs: Sequence[SurfaceDesign]) -> tuple[SurfaceMaterial, ...]:
    materials = []
    for design in designs:
        material = design_template_material(design) if design.material is not None else design.kept_material
        if material is None:
            raise ValueError(f"六類面片 {design.surface_id} 必須有材料；無材料的合成剛性面沒有六類阻抗")
        materials.append(material)
    return tuple(materials)


def angle_impedance(material: SurfaceMaterial, template: ConstructionTemplate | None,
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


class ImpedanceParts(NamedTuple):
    """四路阻抗的兩支求值零件：建樣板、照角度求一片的阻抗。呼叫端可換，數值規則仍只有材料層那一份。"""

    build: Callable[..., ConstructionTemplate] = build_template
    angle: Callable[..., jax.Array] = angle_impedance


def _angles(values: NDArray[np.float64], dtype: np.dtype) -> jax.Array:
    """沿用 Paris 角生成器護欄；90 度前一格轉單精度時不可變成 90 度。"""
    if not tmm._has_tracer(values):
        target = np.dtype(dtype)
        edge = np.nextafter(target.type(90.0), target.type(0.0))
        return cast(jax.Array, np.minimum(np.asarray(values, dtype=target), edge))
    edge = jnp.nextafter(jnp.asarray(90., dtype=dtype), jnp.asarray(0., dtype=dtype))
    return jnp.minimum(jnp.asarray(values, dtype=dtype), edge)


def _require_whole_room(designs: Sequence[SurfaceDesign]) -> None:
    if len(designs) != len(Wall.all()) and not any('@' in design.surface_id for design in designs):
        raise ValueError("樣板必須照 Wall.all() 給齊六面")


def four_route_impedances(designs: tuple[SurfaceDesign, ...], c: SixCategoryConstants, *,
                          air: PhysicsConstants, ranges: PorousModelRanges, single_precision: bool = False,
                          parts: ImpedanceParts | None = None, one_patch: bool = False) -> ImpedanceFunction:
    """回 θ → 四路阻抗（有限元素、正入射、逐角早反射、Paris）；只吃設計與六類常數，不碰求解器或替身。

    工廠要在雙精度已開的行程裡呼叫；求值精度跟 θ 走。``parts`` 換建樣板與逐角求值那兩支，沒給就是本模組與材料層的正本。
    ``one_patch`` 是 :class:`PatchRoutes` 一次只問一片：不要求湊齊整間房，那一關由它自己把。"""
    # 這裡只計算各角度阻抗（不做積分），故 paris_angles_deg 僅驗角度範圍；
    # 評分入口（六類鏈、六類單精度包裝、直解轉接點）另行嚴格驗證至少兩點且嚴格遞增。
    tmm._validate_angles_deg(c.angles_deg, allow_empty=True)
    tmm._validate_angles_deg(c.paris_angles_deg)
    build, angle = parts or ImpedanceParts()
    materials = design_materials(designs)
    templates = design_templates(designs, jnp.asarray(c.union_frequencies_hz), air=air, ranges=ranges, build=build)
    union = jnp.asarray(c.union_frequencies_hz)
    angle_templates = tuple(template if template is not None or isinstance(material, ConstantImpedance) else
        measured_table_template(material, union, air=air, ranges=ranges) if isinstance(material, MeasuredImpedance) else
        build(material, union, air=air, ranges=ranges, variables=())
        for material, template in zip(materials, templates, strict=True))
    kept = tuple((i, row) for i, row in enumerate(kept_impedance_rows(designs, c.fem_frequencies_hz, air=air, ranges=ranges)) if row is not None)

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

    def impedances(theta: jax.Array, arrays: SixCategoryConstants = c) -> Routes:
        parameters = surface_parameters(designs, theta)
        fem_axis = jnp.asarray(arrays.fem_frequencies_hz, dtype=theta.dtype)
        if not one_patch:
            _require_whole_room(designs)
        fem = _fem_rows(fem_templates, parameters, fem_axis, air=air)
        for index, row in kept:
            # 舊 CPU 雙精度沿用預算列；新單精度鏈的保留構造也實跑 float32 TMM，不能只降型。
            value = (angle(materials[index],fem_angle[index],parameters[index],fem_axis,None,air=air,outside=fem_sides[index],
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
            normal.append(angle(material, template, values, report_axis, None, air=air, outside=report_sides[i], hits=report_hits[i]))
            oblique_angles = _angles(arrays.angles_deg[a:b], theta.dtype)
            with tmm._prevalidated_angles(oblique_angles) if oblique_trusted else nullcontext():
                oblique.append(angle(material, template, values, report_axis, oblique_angles, air=air,
                                     outside=report_sides[i], hits=report_hits[i]))
            paris_angles = _angles(arrays.paris_angles_deg, theta.dtype)
            with tmm._prevalidated_angles(paris_angles) if paris_trusted else nullcontext():
                paris.append(angle(material, union_angle[i], values, union_axis, paris_angles,
                                   air=air, outside=union_sides[i], hits=union_hits[i]))
        return fem, jnp.stack(normal), jnp.concatenate(oblique, axis=1), jnp.stack(paris)

    return impedances


def route_evaluator(impedances: ImpedanceFunction, c: SixCategoryConstants) -> Callable[[jax.Array], tuple[Routes, Pullback]]:
    """θ → （四路阻抗, 「四路偏導 → θ 偏導」的反傳）；同一組設計只編譯一次，搜尋每一步共用。

    偏導的慣例是 ``dJ = Re(Σ g·dZ)``（不取共軛，同 ``jax.grad`` 對複數輸入）；單精度材料的反傳照單精度走，交出時升雙精度。"""
    compiled = jax.jit(lambda point: impedances(point, c))

    def evaluate(theta: jax.Array) -> tuple[Routes, Pullback]:
        routes, pull = jax.vjp(compiled, theta)

        def pullback(partials: Sequence[jax.Array | NDArray[np.complex128]]) -> NDArray[np.float64]:
            cotangents = tuple(jnp.asarray(g, dtype=z.dtype) for g, z in zip(partials, routes, strict=True))
            return np.asarray(pull(cotangents)[0], dtype=np.float64)

        return routes, pullback

    return evaluate


class _PatchProgram:
    """一片一份設計的四路阻抗：編一次，另留最近一次的值。值放在主記憶體，不佔顯示卡。"""

    def __init__(self, impedances: ImpedanceFunction, c: SixCategoryConstants, size: int, traced: Callable[[], None]) -> None:
        def routes(point: jax.Array) -> Routes:
            traced()  # 只在追蹤時執行
            return impedances(point, c)

        self.size = size
        self._compiled = jax.jit(routes)
        self._last: tuple[bytes, HostRoutes] | None = None

    def value(self, theta: jax.Array) -> HostRoutes:
        """只要值：尺寸沒動就沿用上一次的。要重算時走 ``jax.linearize``，不建反傳；不能直接叫編好的那一支——少了導數要留的
        中間量，XLA 融合的方式不同，同一點的末位會跟 :meth:`with_pullback` 差一兩格，帳本裡同一點就有兩個分數。"""
        place = np.asarray(theta).tobytes()
        if self._last is None or self._last[0] != place:
            found = jax.linearize(self._compiled, theta)[0] if self.size else self._compiled(theta)
            self._last = place, _on_host(found)
        return self._last[1]

    def with_pullback(self, theta: jax.Array) -> tuple[HostRoutes, Callable[[HostRoutes], tuple[jax.Array]]]:
        found, pull = jax.vjp(self._compiled, theta)
        self._last = np.asarray(theta).tobytes(), _on_host(found)

        def pullback(partials: HostRoutes) -> tuple[jax.Array]:
            return cast("tuple[jax.Array]", pull(tuple(jnp.asarray(g, dtype=z.dtype) for g, z in zip(partials, found, strict=True))))

        return self._last[1], pullback


def _on_host(routes: Routes) -> HostRoutes:
    fem, normal, oblique, paris = (np.asarray(z) for z in routes)
    return fem, normal, oblique, paris


class PatchRoutes:
    """一間房四路阻抗的求值，逐片各編一支（#2286）：同一片同一份設計整場只編一次，那一片的尺寸沒動連值都沿用。

    換樣板一次只換一片（成對的兩片），其他片跟基準同一份設計、同一組尺寸，不必為每個候選把整間房重編一次。四路裡各片互不相干，
    逐片算完照面片序排起來，值與反傳都跟 :func:`route_evaluator` 整房一支編譯的逐位相同（考卷逐位比）。"""

    def __init__(self, c: SixCategoryConstants, *, air: PhysicsConstants, ranges: PorousModelRanges, single_precision: bool) -> None:
        self._c, self._air, self._ranges, self._single = c, air, ranges, single_precision
        self._programs: dict[tuple[int, SurfaceDesign], _PatchProgram] = {}
        self._traces: dict[str, int] = {}

    @property
    def trace_counts(self) -> dict[str, int]:
        """每一片追蹤（編譯）過幾次；換別片、只換尺寸都不會增加。"""
        return dict(self._traces)

    def of(self, designs: tuple[SurfaceDesign, ...]) -> Callable[..., tuple[Routes, Pullback | None]]:
        """一組設計的求值：``(θ, need=要不要反傳)`` → （四路阻抗, 反傳或 None）。反傳的慣例同 :func:`route_evaluator`。"""
        _require_whole_room(designs)
        programs = tuple(self._program(index, design) for index, design in enumerate(designs))
        ends = np.cumsum([0, *(program.size for program in programs)]).tolist()
        dtype = jnp.float32 if self._single else jnp.float64

        def evaluate(theta: NDArray[np.float64], *, need: bool) -> tuple[Routes, Pullback | None]:
            if theta.shape != (ends[-1],):
                raise ValueError(f"θ 必須是一維、長度 {ends[-1]}，收到形狀 {theta.shape}")
            values, pulls = list[HostRoutes](), dict[int, Callable[[HostRoutes], tuple[jax.Array]]]()
            for index, program in enumerate(programs):
                own = jnp.asarray(theta[ends[index]:ends[index + 1]], dtype=dtype)
                if need and program.size:
                    found, pulls[index] = program.with_pullback(own)
                    values.append(found)
                else:
                    values.append(program.value(own))
            return _stacked(values), (lambda partials: self._pulled(partials, pulls)) if need else None

        return evaluate

    def _pulled(self, partials: Sequence[jax.Array | NDArray[np.complex128]],
                pulls: Mapping[int, Callable[[HostRoutes], tuple[jax.Array]]]) -> NDArray[np.float64]:
        fem, normal, oblique, paris = (np.asarray(part) for part in partials)
        pieces = [np.zeros(0)]
        for index, pull in pulls.items():
            first, last = (int(x) for x in self._c.angle_offsets[index:index + 2])
            own = fem[index:index + 1], normal[index:index + 1], oblique[:, first:last], paris[index:index + 1]
            pieces.append(np.asarray(pull(own)[0], dtype=np.float64))
        return np.concatenate(pieces)

    def _program(self, index: int, design: SurfaceDesign) -> _PatchProgram:
        key = index, design
        if key not in self._programs:
            first, last = (int(x) for x in self._c.angle_offsets[index:index + 2])
            own = self._c._replace(angles_deg=self._c.angles_deg[first:last], angle_offsets=np.asarray([0, last - first]))
            name = design.surface_id

            def traced() -> None:
                self._traces[name] = self._traces.get(name, 0) + 1

            impedances = four_route_impedances((design,), own, air=self._air, ranges=self._ranges, single_precision=self._single, one_patch=True)
            self._programs[key] = _PatchProgram(impedances, own, len(design.variables), traced)
        return self._programs[key]


def _stacked(values: Sequence[HostRoutes]) -> Routes:
    """逐片的四路照面片序排成整間房的：逐角那一路沿角度接，其餘沿面片接。"""
    return cast(Routes, tuple(np.concatenate([own[route] for own in values], axis=1 if route == 2 else 0) for route in range(4)))


# ---- 散射 ----

def _is_corner_patch(name: str) -> bool:
    """面片代號是不是斜牆分區（「角名@區代號」）。"""
    return name.partition('@')[0] in CORNERS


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
    if not _is_corner_patch(surface_id):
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
        if not _is_corner_patch(name) or (index not in changed and not frame):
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
        if not _is_corner_patch(names[index]):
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
