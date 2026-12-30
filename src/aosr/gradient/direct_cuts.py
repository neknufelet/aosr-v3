"""每一片牆的薄層要切在哪裡（#2208 M2）：這一場換得到的每一種材料都放得下、布剛好在切面上、緊鄰的分區切面對得齊。

網格只切一次，之後材料換來換去都用同一份，所以切面要在開跑前就照全部可達材料排好：

1. 每一片先收集自己要的：最深可以貼到多深（家族上限、個案上限與可調範圍取較嚴）、每一種合法棉厚、已經貼著的材料每一層的面、
   布會停在哪裡、有沒有調得動的空腔。貼在剛背上的樣板、固定阻抗、實測表與剛背構造只是牆面阻抗，不佔深度、不切。
2. 同一面牆的各片合成一份切面，緊鄰的兩片才會逐一對齊。布的位置動不得；深度上限只往深處挪，不往淺處挪；其餘由深到淺排，
   跟已經留下的、跟牆都隔得夠遠才留。
3. 有空腔的那一片至少要三片薄層，空腔調不調都一樣，固定不搜的貼材也算。不夠就把最厚那一片等分到夠；薄到不能再分的，
   材料的面不動，改在房間那一側多留一片空氣。

房間裡沒有牆面的那一片（整塊落在切角外，或窄到併進隔壁）什麼都不收：不切、沒有上限、不算有布或空腔，也不動隔壁（#2243）。
房間裡看得到、只是窄到撐不起貼材的那一片，牆上已經貼著、或這一場換得到有厚度的材料就拒收：正式 04 也不收，搜完才知道就白跑了。

排不出來（例如兩種布隔不到最小間距）就丟 :class:`~aosr.gradient.direct_plan.UnsupportedDirectScheme`，不移布、不換算法。
這裡只算位置，不載入 JAX、不切網格。
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator, Mapping
from typing import Final, NamedTuple

from aosr.config.material_gradient import MOUNT_ON_WALL, FamilySettings, is_fixed_target
from aosr.geometry.patch_keys import PatchKey, named_materials
from aosr.gradient.depth_fit import family_fit, fitting_family, narrowed_family
from aosr.gradient.direct_plan import SearchSetup, UnsupportedDirectScheme, reachable_targets
from aosr.gradient.surface_design import SurfaceDesign, designs_from_presets, layer_with_extras
from aosr.materials.construction_models import AirLayer, FabricLayer, Layer, MountedOnWall, PorousLayer, SurfaceMaterial, layer_depth_m
from aosr.materials.variable_names import variable_name

MIN_SLAB_M: Final = 0.020
"""一片薄層最少多厚；同 :data:`aosr.geometry.slab_room_mesh.MIN_SLAB_THICKNESS_M`（考卷核相等，這裡不載入網格那一支）。"""
CAVITY_SLABS: Final = 3
"""有空腔的那一片至少幾片薄層；同 :data:`aosr.geometry.slab_room_mesh.MIN_CAVITY_SLABS`。"""
_SAME_M: Final = 1e-9  # 只用來認同一個位置（浮點加總誤差），不是物理容差


class WallCuts(NamedTuple):
    """每一片的切面與深度上限（上限是 0＝不切），以及哪幾片有布、哪幾片可能有空腔（固定的也算）。"""

    slabs: dict[PatchKey, tuple[tuple[float, ...], float]]
    cloth: frozenset[PatchKey]
    cavity: frozenset[PatchKey]


class _Wants(NamedTuple):
    """一片要的切面：``deepest`` 是最深貼到哪裡，``cloth`` 是布停的位置，``faces`` 是其餘想切的面；``cavity`` 是可能有空腔，
    ``tuned`` 是那個空腔還調得動（材料的面會移動，上限先留足三片的深度）。"""

    deepest: float
    cloth: frozenset[float]
    faces: frozenset[float]
    cavity: bool
    tuned: bool = False


_NOTHING: Final = _Wants(0.0, frozenset(), frozenset(), False)
NARROW_TEXT: Final = ("這一區在房間裡太窄（或太矮），撐不起有厚度的材料，最後的正式計算會拒收；"
                      "請加寬或併進隔壁區，或留著沒貼東西的牆、不交給搜尋")


def mounted_depth_m(material: SurfaceMaterial) -> float:
    """貼在原牆上的那幾層佔的深度；剛背構造、固定阻抗與實測表只是牆面阻抗，不佔房間（同 04 的 ``plan_lining``）。"""
    return math.fsum(layer_depth_m(layer) for layer in material.layers) if isinstance(material, MountedOnWall) else 0.0


def _has_air(layers: Iterable[Layer]) -> bool:
    return any(isinstance(layer, AirLayer) and layer.thickness_m > _SAME_M for layer in layers)


# ---- 一種材料要的切面 ----

def layers_at(design: SurfaceDesign, values: Mapping[str, float]) -> tuple[Layer, ...]:
    """樣板換成這一組尺寸；空腔調到零就沒有那一層（跟匯出同義）。"""
    assert design.material is not None
    layers = []
    for index, layer in enumerate(design.material.layers, start=1):
        prefix = variable_name(index, "")
        changed = {name.removeprefix(prefix): value for name, value in values.items() if name.startswith(prefix)}
        if variable_name(index, "thickness_m") == design.cavity_variable and changed.get("thickness_m") == 0.0:
            continue
        extras = {variable for variable in changed if variable_name(index, variable) in {extra.name for extra in design.extras}}
        if extras:
            layer = layer_with_extras(layer, {name: changed[name] for name in extras})
        elif changed:
            layer = layer.model_copy(update=changed)
        layers.append(layer)
    return tuple(layers)


def _behind(layers: Iterable[Layer]) -> list[float]:
    """每一層背後（靠牆那一面）離牆多遠，照層的次序（由房間往牆）。"""
    depths = [layer_depth_m(layer) for layer in layers]
    return [math.fsum(depths[index + 1:]) for index in range(len(depths))]


def cloth_depths(layers: tuple[Layer, ...]) -> frozenset[float]:
    """要切面托住的布離牆多遠。整塊貼材每一層都照體積算時布才是切面上的跳躍；有板的整塊看前表面，布已經在裡面。"""
    if not all(isinstance(layer, AirLayer | FabricLayer) or (isinstance(layer, PorousLayer) and not layer.bonded()) for layer in layers):
        return frozenset()
    return frozenset(depth for layer, depth in zip(layers, _behind(layers), strict=True) if isinstance(layer, FabricLayer) and depth > _SAME_M)


def _fixed_wants(material: SurfaceMaterial) -> _Wants:
    """不調的材料：貼在原牆上的每一層各要一個面，其餘不佔深度。"""
    if not isinstance(material, MountedOnWall):
        return _NOTHING
    depths = tuple(itertools.accumulate(layer_depth_m(layer) for layer in reversed(material.layers)))
    if not depths or depths[-1] <= _SAME_M:
        return _NOTHING
    return _Wants(depths[-1], cloth_depths(material.layers), frozenset(depth for depth in depths if depth > _SAME_M),
                  _has_air(material.layers))


def _written(design: SurfaceDesign) -> dict[str, float]:
    """樣板自己寫的那一組尺寸。"""
    assert design.material is not None
    found = {}
    for name in design.variables:
        head, _, field = name.partition(".")
        found[name] = float(getattr(design.material.layers[int(head.removeprefix("layer")) - 1], field))
    return found


def _specs(design: SurfaceDesign, family: FamilySettings, cap_m: float) -> Iterator[dict[str, float]]:
    """布可能停在哪幾組尺寸：每一種合法棉厚，配樣板寫的空腔與家族換上去時的空腔（放不下就切短，跟找法同一條規則）。"""
    written, cavity = _written(design), design.cavity_variable
    bounds = {name: (low, high) for name, low, high in zip(design.variables, design.lower, design.upper, strict=True)}
    others = design.fixed_depth_m + math.fsum(written[extra.name] for extra in design.extras if extra.depth)
    starts = [None] if cavity is None else list(dict.fromkeys(
        value for value in (written[cavity], family.initial_cavity_m) if value is not None))
    assert design.thickness_variable is not None
    for thickness, start in itertools.product(design.legal_thicknesses_m, starts):
        values = {**written, design.thickness_variable: thickness}
        if cavity is not None and start is not None:
            low, high = bounds[cavity]
            values[cavity] = max(low, min(start, high, cap_m - others - thickness))
        yield values


def _family_wants(setup: SearchSetup, surface: str, family: FamilySettings, preset_id: str, wall: SurfaceMaterial) -> _Wants:
    """一片換成一個家族要的切面。"""
    given = setup.ranges.get(surface, {}).get(family.id)
    chosen, cap = family if given is None else narrowed_family(family, given), setup.caps.get(surface, math.inf)
    fit = family_fit(chosen, cap)
    if not fit.usable or fit.effective_m is None:
        return _NOTHING
    fitted = fitting_family(chosen, fit.effective_m)
    settings = setup.settings.model_copy(
        update={"family": tuple(fitted if item.id == family.id else item for item in setup.settings.family)})
    design, = designs_from_presets(((surface, preset_id),), settings, setup.table, kept={surface: wall}, mount=setup.mount)
    deep = {design.thickness_variable, design.cavity_variable, *(extra.name for extra in design.extras if extra.depth)}
    full = design.fixed_depth_m + math.fsum(high for name, high in zip(design.variables, design.upper, strict=True) if name in deep)
    cloth = frozenset(depth for values in _specs(design, fitted, fit.effective_m) for depth in cloth_depths(layers_at(design, values)))
    assert design.material is not None
    if design.cavity_variable is None:
        return _Wants(min(fit.effective_m, full), cloth, frozenset(design.legal_thicknesses_m), _has_air(design.material.layers))
    room = design.variables.index(design.cavity_variable)
    return _Wants(min(fit.effective_m, full), cloth, frozenset(design.legal_thicknesses_m), design.upper[room] > _SAME_M,
                  design.upper[room] > design.lower[room])


def _merged(wants: Iterable[_Wants]) -> _Wants:
    found = list(wants)
    return _Wants(max((item.deepest for item in found), default=0.0), frozenset[float]().union(*(item.cloth for item in found)),
                  frozenset[float]().union(*(item.faces for item in found)), any(item.cavity for item in found), any(item.tuned for item in found))


def _surface_wants(setup: SearchSetup, surface: str, targets: tuple[str, ...], wall: SurfaceMaterial) -> _Wants:
    """一片在這一場換得到的全部材料合起來要的切面。"""
    wants, known = [], {family.id: family for family in setup.settings.family}
    start = setup.starts[surface]
    presets = {(known[target].id, known[target].template_preset) for target in targets if target in known}
    if start is None or any(not is_fixed_target(target) and target not in known for target in targets):
        wants.append(_fixed_wants(wall))
    if start is not None and (family := setup.settings.family_of(start)) is not None:
        presets.add((family.id, start))
    if setup.mount == MOUNT_ON_WALL:
        wants += [_family_wants(setup, surface, known[name], preset, wall) for name, preset in sorted(presets)]
    fixed = [target for target in targets if is_fixed_target(target)]
    if fixed:
        wants += [_fixed_wants(design.kept_material) for target in fixed
                  for design in designs_from_presets(((surface, target),), setup.settings, setup.table) if design.kept_material is not None]
    return _merged(wants)


# ---- 一面牆的切面 ----

def _apart(values: Iterable[float], place: float) -> bool:
    return all(abs(value - place) >= MIN_SLAB_M - _SAME_M for value in values)


def _known(values: Iterable[float], place: float) -> bool:
    return any(abs(value - place) <= _SAME_M for value in values)


def _cloth_cuts(wants: Mapping[str, _Wants]) -> list[float]:
    """一面牆上全部的布；彼此或離牆不到最小間距就排不出來。"""
    kept: list[float] = []
    for name, item in wants.items():
        for place in sorted(item.cloth):
            if _known(kept, place):
                continue
            if place < MIN_SLAB_M - _SAME_M or not _apart(kept, place):
                near = min((abs(place - other) for other in (0.0, *kept)), default=place)
                raise UnsupportedDirectScheme(
                    f"有一種布會停在離牆 {place * 1000:g} mm 的地方，跟旁邊的面只隔 {near * 1000:g} mm；"
                    f"薄層至少要 {MIN_SLAB_M * 1000:g} mm 厚，排不出切面", surface=name)
            kept.append(place)
    return kept


def _cap_cut(item: _Wants, fixed: list[float], caps: list[float]) -> float:
    """這一片的深度上限：太薄或跟已經定下來的面太近，就往深處挪到放得下為止（只多切一點空氣，不改材料）。"""
    place = max(item.deepest, MIN_SLAB_M * (CAVITY_SLABS if item.tuned else 1))
    for other in sorted({*fixed, *caps}):
        if _known((place,), other):
            return other
        if abs(other - place) < MIN_SLAB_M - _SAME_M:
            place = other if other > place else other + MIN_SLAB_M
    return place


def _wall_cuts(wants: Mapping[str, _Wants]) -> tuple[list[float], dict[str, float]]:
    """一面牆共用的切面（由淺到深）與每一片的深度上限。"""
    lined = {name: item for name, item in wants.items() if item.deepest > _SAME_M}
    chosen, caps = _cloth_cuts(lined), dict[str, float]()
    for name in sorted(lined, key=lambda name: (-lined[name].deepest, name)):
        caps[name] = _cap_cut(lined[name], chosen, list(caps.values()))
    chosen += [place for place in sorted(set(caps.values())) if not _known(chosen, place)]
    for place in sorted({face for item in lined.values() for face in item.faces}, reverse=True):
        if place >= MIN_SLAB_M - _SAME_M and place < max(caps.values()) and _apart(chosen, place):
            chosen.append(place)
    for name, item in lined.items():
        while item.cavity and (short := CAVITY_SLABS - sum(place <= caps[name] + _SAME_M for place in chosen)) > 0:
            if added := _split([place for place in chosen if place <= caps[name] + _SAME_M], short):
                chosen += added
                continue
            caps[name] = _in_front(chosen, caps[name])
            if not _known(chosen, caps[name]):
                chosen.append(caps[name])
    return sorted(chosen), caps


def _in_front(chosen: list[float], cap: float) -> float:
    """這一片的上限往房間挪一片空氣：再過去就有別片的面、中間又塞不下兩片時，直接用那一個。"""
    beyond = min((place for place in chosen if place > cap + _SAME_M), default=math.inf)
    return cap + MIN_SLAB_M if beyond - cap >= 2 * MIN_SLAB_M - _SAME_M else beyond


def _split(inside: list[float], short: int) -> list[float]:
    """還差 ``short`` 片：把最厚那一片等分成剛好夠的片數；放不下就先對分，連對分都不到最小厚度就回空的。"""
    edges = [0.0, *sorted(inside)]
    low, high = max(itertools.pairwise(edges), key=lambda pair: pair[1] - pair[0])
    parts = next((count for count in range(short + 1, 1, -1) if high - low >= count * MIN_SLAB_M - _SAME_M), None)
    if parts is None:
        return []
    return [low + (high - low) * step / parts for step in range(1, parts)]


def _refuse_narrow(setup: SearchSetup, walls: Mapping[str, SurfaceMaterial], wants: Mapping[str, _Wants]) -> None:
    """窄到撐不起貼材的片有厚度就停（跟正式 04 同一批片、同一種厚度）。看原本的牆，也看這一場要在那裡排多深：
    終點拿原方案與選定規格各算一次 04，哪一份不收都不行。另外指定的固定構造都是剛背，不佔深度。"""
    for name in setup.room.names.values():
        if name in setup.room.narrow and (mounted_depth_m(walls[name]) > 0.0 or wants[name].deepest > 0.0):
            raise UnsupportedDirectScheme(NARROW_TEXT, name)


def wall_cuts(setup: SearchSetup) -> WallCuts:
    """整間房每一片的切面；沒有任何東西佔深度的片、房間裡沒有牆面的片，上限都是 0。"""
    walls, placed, targets = named_materials(setup.room.kept), setup.placed, reachable_targets(setup)
    wants = {name: _NOTHING if name in setup.room.absent else _fixed_wants(placed.get(name, walls[name])) if name in setup.fixed
             else _surface_wants(setup, name, targets[name], walls[name]) for name in setup.room.names.values()}
    _refuse_narrow(setup, walls, wants)
    slabs = {}
    for _, group in itertools.groupby(sorted(setup.room.names, key=lambda key: key[0].wall_name()), key=lambda key: key[0].wall_name()):
        keys = list(group)
        places, caps = _wall_cuts({setup.room.names[key]: wants[setup.room.names[key]] for key in keys})
        for key in keys:
            cap = caps.get(setup.room.names[key], 0.0)
            slabs[key] = (tuple(place for place in places if place <= cap + _SAME_M), cap)
    named = setup.room.names
    return WallCuts({key: slabs[key] for key in named},
                    frozenset(key for key, name in named.items() if wants[name].cloth),
                    frozenset(key for key, name in named.items() if wants[name].cavity and slabs[key][1] > 0.0))
