"""這一場搜尋走得到的每一種材料，與它們在範圍端點上生不生能量（#2208 B3，開跑前第 3 項）。

:func:`scheme_reach` 讀方案、起點、准用清單、深度上限與可調範圍，列出每一片每一個目標的每一個端點：棉厚的最薄與放得下的
最厚、空腔與其他可調參數的上下限，超過總深上限的角把空腔切短到剛好貼上限。固定不搜的牆與斜牆也各列一筆。家族收窄與放不放得下
照搜尋自己的那一套（:mod:`~aosr.gradient.depth_fit`、:mod:`~aosr.gradient.surface_design`），這裡不另寫判法。

:func:`passive_reading` 逐筆算整條頻軸的表面阻抗 Z 與牆面那一格真的會套的阻抗（板材是 ``Z′ = Z − jωρd``，d 是貼材總深；
算式在材料係數那一支）：任何一格非有限或實部為負就點名哪一片、哪一種材料、哪個頻率。貼在原牆上、每層都有體積模型的貼材另外核
體積係數（同 04 那一支，三木模型在高流阻的最低頻會在這裡停）。只核端點：範圍中間的形狀由搜尋逐步求值時照原本的檢查守。
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from aosr.config.construction_environment import construction_environment
from aosr.config.material_gradient import NONE_TARGET, FamilySettings, Mount, is_fixed_target
from aosr.config.physics_constants import PhysicsConstants
from aosr.config.porous_model_ranges import PorousModelRanges
from aosr.gradient.depth_fit import ZoneRange, family_fit, fit_words, fitting_family, fixed_fit, narrowed_family
from aosr.gradient.direct_cuts import layers_at
from aosr.gradient.surface_design import SurfaceDesign, design_template_material, designs_from_presets
from aosr.materials.construction import lining_volume_coefficients, surface_impedance
from aosr.materials.construction_models import MountedOnWall, SurfaceMaterial, layer_depth_m
from aosr.materials.search_library import SearchMaterials
from aosr.materials.slab_coefficients import SlabCoefficients, SlabDesign, SlabLayout
from aosr.reporting.scheme import Scheme

SCHEME_TARGET = "scheme"
"""方案原本就在牆上、這一場不換的材料。"""


class ReachRefused(ValueError):
    """可達材料列不出來，或有一個會生出能量；訊息點名哪一片、哪一種材料、哪個頻率。``surfaces`` 是那幾片的代號（跟哪一片無關是空的）。"""

    def __init__(self, text: str, *surfaces: str) -> None:
        super().__init__(text)
        self.surfaces = surfaces


@dataclass(frozen=True)
class ReachablePoint:
    """一片在一個目標的一個端點上的材料。``values`` 是調到的參數（公尺）；``depth_m`` 是貼上去的總深。"""

    surface_id: str
    target: str
    values: tuple[tuple[str, float], ...]
    material: SurfaceMaterial
    depth_m: float

    def words(self) -> str:
        sizes = "、".join(f"{name}={value:g} m" for name, value in self.values)
        return f"{self.surface_id} 的材料 {self.target}" + (f"（{sizes}）" if sizes else "")


@dataclass(frozen=True)
class MaterialReach:
    """全部可達端點、整條頻軸，與每一片會佔到的最大深度。"""

    frequencies_hz: tuple[float, ...]
    points: tuple[ReachablePoint, ...]
    max_depth_m: Mapping[str, float]


class ReachReading(NamedTuple):
    """第 3 項的讀數。"""

    point_count: int
    material_count: int
    frequency_count: int
    smallest_real_pa_s_m: float
    smallest_at: str


# ---- 方案 → 每一片原本的牆 ----

def _scheme_surfaces(scheme: Scheme) -> dict[str, SurfaceMaterial | None]:
    """每一片的代號 → 方案寫在那裡的材料；舊寫法只給六個數字的牆是 None（材料由呼叫端的 ``kept`` 交）。"""
    scene, found = scheme.scene, dict[str, SurfaceMaterial | None]()
    for wall in scene.impedance_pa_s_per_m_by_wall or {}:
        found[wall] = None
    for wall, zones in (scene.surface_zones_by_wall or {}).items():
        for zone in zones:
            found[f"{wall}@{zone.id}" if zone.area == "rectangle" else wall] = zone.material
    if scene.plan is not None:
        found.update({f"{corner}@{cell.id}": cell.material
                      for corner, cells in (scene.plan.corner_zones or {}).items() for cell in cells})
    return found


def _checked_walls(scheme: Scheme, kept: Mapping[str, SurfaceMaterial]) -> dict[str, SurfaceMaterial]:
    surfaces = _scheme_surfaces(scheme)
    if set(surfaces) != set(kept):
        raise ReachRefused(f"原牆的材料表跟方案的面片不同：{'、'.join(sorted(set(surfaces) ^ set(kept)))}")
    for name, material in surfaces.items():
        if material is not None and material != kept[name]:
            raise ReachRefused(f"{name} 的原牆材料跟方案寫的不同")
    return dict(kept)


# ---- 一個目標 → 端點 ----

def _corners(design: SurfaceDesign, cap_m: float) -> Iterator[dict[str, float]]:
    """每個參數上下限的全部組合；超過總深上限的角把空腔切短，切到零還放不下就是走不到。"""
    deep = {design.thickness_variable, *(extra.name for extra in design.extras if extra.depth)}
    seen = set[tuple[float, ...]]()
    for corner in itertools.product(*zip(design.lower, design.upper, strict=True)):
        values = dict(zip(design.variables, corner, strict=True))
        others = math.fsum(value for name, value in values.items() if name in deep) + design.fixed_depth_m
        cavity = design.cavity_variable
        if cavity is not None:
            low = design.lower[design.variables.index(cavity)]
            values[cavity] = max(low, min(values[cavity], cap_m - others))
        if tuple(values.values()) in seen or others + (values[cavity] if cavity else 0.0) > np.nextafter(cap_m, math.inf):
            continue
        seen.add(tuple(values.values()))
        yield values


def _mounted_depth(material: SurfaceMaterial) -> float:
    """貼在原牆上的那幾層佔的深度；剛背構造、固定阻抗與實測表只是牆面阻抗，不佔房間（同 04 的 ``plan_lining``）。"""
    return math.fsum(layer_depth_m(layer) for layer in material.layers) if isinstance(material, MountedOnWall) else 0.0


def _point(surface: str, target: str, values: Mapping[str, float], material: SurfaceMaterial, depth_m: float) -> ReachablePoint:
    return ReachablePoint(surface, target, tuple(values.items()), material, depth_m)


class _Zone(NamedTuple):
    """一片的搜尋條件：原本的牆、上限（沒有是無限大）與各家族自己的可調範圍。"""

    surface: str
    wall: SurfaceMaterial
    cap_m: float
    ranges: Mapping[str, ZoneRange]


def _family_points(zone: _Zone, family: FamilySettings, preset_id: str, materials: SearchMaterials, mount: Mount) -> list[ReachablePoint]:
    surface, given = zone.surface, zone.ranges.get(family.id)
    chosen = family if given is None else narrowed_family(family, given)
    fit = family_fit(chosen, zone.cap_m)
    if not fit.usable or fit.effective_m is None:
        raise ReachRefused(f"{surface} 的材料 {family.id} 放不下：{fit_words(fit, zone.cap_m)}")
    fitted = fitting_family(chosen, fit.effective_m)
    settings = materials.settings.model_copy(
        update={"family": tuple(fitted if item.id == family.id else item for item in materials.settings.family)})
    design, = designs_from_presets(((surface, preset_id),), settings, materials.presets, kept={surface: zone.wall}, mount=mount)
    points = []
    for values in _corners(design, fit.effective_m):
        layers = layers_at(design, values)
        template = design_template_material(design)
        assert template is not None
        material = template.model_copy(update={"layers": layers})
        points.append(_point(surface, family.id, values, material, _mounted_depth(material)))
    if not points:
        raise ReachRefused(f"{surface} 的材料 {family.id} 在上限 {zone.cap_m:g} m 之下沒有一個端點放得下")
    return points


def _fixed_point(zone: _Zone, target: str, materials: SearchMaterials) -> ReachablePoint:
    if all(preset.id != target for preset in materials.presets):
        raise ReachRefused(f"{zone.surface} 的 {target} 不在這一場的固定材料清單裡")
    design, = designs_from_presets(((zone.surface, target),), materials.settings, materials.presets)
    assert design.kept_material is not None
    if math.isfinite(zone.cap_m):
        fit = fixed_fit(target, design.kept_material, zone.cap_m)
        if not fit.usable:
            raise ReachRefused(f"{zone.surface}：{fit_words(fit, zone.cap_m)}")
    return _point(zone.surface, target, {}, design.kept_material, _mounted_depth(design.kept_material))


def _zone_points(zone: _Zone, start: str | None, allowed: Sequence[str] | None, materials: SearchMaterials,
                 mount: Mount) -> list[ReachablePoint]:
    """一片搜得到的全部目標：起點自己、准用清單（沒列就是全部家族與不貼）。"""
    settings, points = materials.settings, list[ReachablePoint]()
    known = {family.id: family for family in settings.family}
    targets = tuple(dict.fromkeys(allowed if allowed is not None else (*known, NONE_TARGET)))
    presets = {target: known[target].template_preset for target in targets if target in known}
    unknown = [target for target in targets if target not in known and target != NONE_TARGET and not is_fixed_target(target)]
    if unknown:
        raise ReachRefused(f"{zone.surface} 准用清單的 {'、'.join(unknown)} 不是這一場的材料家族")
    if start is not None and not is_fixed_target(start):
        family = settings.family_of(start)
        if family is None:
            raise ReachRefused(f"{zone.surface} 的起點 {start} 不屬於任何材料家族")
        points += _family_points(zone, family, start, materials, mount)
        if presets.get(family.id) == start:
            del presets[family.id]  # 起點就是換樣板那一份構造，不必再列一次
    for target, preset in presets.items():
        points += _family_points(zone, known[target], preset, materials, mount)
    fixed = dict.fromkeys(target for target in (*targets, *((start,) if start else ())) if is_fixed_target(target))
    points += [_fixed_point(zone, target, materials) for target in fixed]
    if NONE_TARGET in targets or start is None:
        points.append(_point(zone.surface, NONE_TARGET, {}, zone.wall, _mounted_depth(zone.wall)))
    return points


def scheme_reach(scheme: Scheme, *, kept: Mapping[str, SurfaceMaterial], materials: SearchMaterials,
                 starts: Mapping[str, str | None], allowed: Mapping[str, Sequence[str]], caps_m: Mapping[str, float],
                 frequencies_hz: Sequence[float], mount: Mount,
                 ranges: Mapping[str, Mapping[str, ZoneRange]] | None = None,
                 placed: Mapping[str, SurfaceMaterial] | None = None) -> MaterialReach:
    """方案裡每一片走得到的材料。

    ``kept`` 是每一片原本的牆（正式入口由方案驗證那一支建好；這裡逐片跟方案核過）。``starts`` 列要搜的片與它的起點構造，
    沒列的就是固定不動；``allowed`` 沒列到的片可以換成全部家族；``caps_m`` 是個案深度上限；``ranges`` 是片 → 家族 → 可調範圍；
    ``placed`` 是固定不動、但開跑時指定換成別種材料的片。"""
    axis = tuple(float(value) for value in frequencies_hz)
    if not axis or any(not math.isfinite(value) or value <= 0.0 for value in axis):
        raise ReachRefused("可達材料要有整條頻率軸（有限正數）")
    walls, narrowed, changed = _checked_walls(scheme, kept), ranges or {}, placed or {}
    for what, table in (("起點", starts), ("准用清單", allowed), ("深度上限", caps_m), ("可調範圍", narrowed), ("指定材料", changed)):
        stray = sorted(set(table) - set(walls))
        if stray:
            raise ReachRefused(f"{what}寫到方案沒有的面片：{'、'.join(stray)}")
    points = list[ReachablePoint]()
    for surface, wall in walls.items():
        if surface not in starts:
            material = changed.get(surface, wall)
            points.append(_point(surface, SCHEME_TARGET, {}, material, _mounted_depth(material)))
            continue
        zone = _Zone(surface, wall, caps_m.get(surface, math.inf), narrowed.get(surface, {}))
        try:
            points += _zone_points(zone, starts[surface], allowed.get(surface), materials, mount)
        except ReachRefused:
            raise
        except ValueError as exc:
            raise ReachRefused(f"{surface} 的可達材料列不出來：{exc}", surface) from exc
    plan = scheme.scene.plan
    for corner, item in ({} if plan is None else plan.corner_materials or {}).items():
        points.append(_point(corner, SCHEME_TARGET, {}, item.material, _mounted_depth(item.material)))
    deepest = dict[str, float]()
    for point in points:
        deepest[point.surface_id] = max(deepest.get(point.surface_id, 0.0), point.depth_m)
    return MaterialReach(axis, tuple(points), deepest)


# ---- 第 3 項：不生能量 ----

def _layer_faces(material: SurfaceMaterial) -> tuple[float, ...]:
    """貼在原牆上的每一層朝房間那一面離牆多遠，由小到大；沒有深度的材料是空的。"""
    if not isinstance(material, MountedOnWall):
        return ()
    depths = itertools.accumulate(layer_depth_m(layer) for layer in reversed(material.layers))
    return tuple(sorted({depth for depth in depths if depth > 0.0}))


def wall_impedance(point: ReachablePoint, axis: Sequence[float], air: PhysicsConstants, ranges: PorousModelRanges) -> NDArray[np.complex128]:
    """這一種材料在牆面那一格真的會套的阻抗：板材是 ``Z′ = Z目標 − jωρd``，棉與空腔是背後的原牆，其餘是材料自己。

    直接問搜尋用的那一支（:class:`~aosr.materials.slab_coefficients.SlabCoefficients`），切面放在每一層的面上，這裡不另抄算式。"""
    cuts = _layer_faces(point.material)
    keys = ("wall:zone", *(f"slab:zone:{index}:{part}" for index in range(len(cuts)) for part in ("normal", "tangent", "mass")),
            *(f"cut:zone:{index}" for index in range(len(cuts))))
    design = SlabDesign(point.material, point.target)
    found = SlabCoefficients(SlabLayout({"zone": cuts}, keys), {"zone": design}, axis, air=air, ranges=ranges).evaluate((), derivative=False)
    return np.asarray(1.0 / found.coefficients[:, 0], dtype=np.complex128)


def _require_passive(point: ReachablePoint, what: str, values: NDArray[np.complex128], axis: Sequence[float]) -> None:
    broken = np.flatnonzero(~np.isfinite(values))
    if broken.size:
        raise ReachRefused(f"{point.words()}：{axis[int(broken[0])]:g} Hz 的{what}不是有限數", point.surface_id)
    worst = int(np.argmin(values.real))
    if values.real[worst] < 0.0:
        raise ReachRefused(f"{point.words()}：{axis[worst]:g} Hz 的{what}實部是負的（{values.real[worst]:.6g} Pa·s/m），"
                           "材料會憑空生出能量，不開跑", point.surface_id)


def _impedance(point: ReachablePoint, axis: Sequence[float], air: PhysicsConstants, ranges: PorousModelRanges) -> NDArray[np.complex128]:
    """整條頻軸的垂直入射阻抗；貼在原牆上的另外照 04 那一支核體積係數。"""
    try:
        if isinstance(point.material, MountedOnWall):
            lining_volume_coefficients(point.material, jnp.asarray(axis), air=air, ranges=ranges)
        return np.asarray(surface_impedance(point.material, jnp.asarray(axis), air=air, ranges=ranges)[0], dtype=np.complex128)
    except ValueError as exc:
        raise ReachRefused(f"{point.words()}：{exc}", point.surface_id) from exc


def passive_reading(reach: MaterialReach, *, density_kg_m3: float, sound_speed_m_s: float) -> ReachReading:
    """全部可達端點逐頻核過；同一份材料只算一次。通過回最小的實部在哪裡。"""
    air, ranges = construction_environment(density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s)
    axis, solved = reach.frequencies_hz, dict[str, tuple[NDArray[np.complex128], NDArray[np.complex128]]]()
    if not reach.points:
        raise ReachRefused("沒有任何可達材料可以核")
    smallest, where = math.inf, ""
    for point in reach.points:
        key = f"{type(point.material).__name__}:{point.material.model_dump_json()}"
        if key not in solved:
            target = _impedance(point, axis, air, ranges)
            _require_passive(point, "表面阻抗", target, axis)
            try:
                solved[key] = target, wall_impedance(point, axis, air, ranges)
            except ValueError as exc:
                raise ReachRefused(f"{point.words()}：{exc}", point.surface_id) from exc
        target, moved = solved[key]
        _require_passive(point, "修正後阻抗 Z′", moved, axis)
        least = int(np.argmin(moved.real))
        if moved.real[least] < smallest:
            smallest, where = float(moved.real[least]), f"{point.words()}，{axis[least]:g} Hz"
    return ReachReading(len(reach.points), len(solved), len(axis), smallest, where)
