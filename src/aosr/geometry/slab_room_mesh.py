"""第三階段直解的固定薄層網格（#2208 A1）：房間殼加每區切面 → 只切一次的網格與要先分裂的介面，交出 ``SlabRoomTopology.v1``。

**切一次就不動。** 每一區從牆往房間切成幾片薄層，最外面那一刀是深度上限；材料、厚度變了只換薄層的係數，節點、四面體與
介面都不變。這一支只做幾何：材料是什麼、布多重、板有沒有佔滿一片，全部不知道，也不往上層拿東西。長方形房就是四面牆的
房間殼，跟切角房走同一條路。沒有一區要貼的房間照舊走 :func:`~aosr.geometry.room_shell_mesh.generate_room_shell_mesh`，逐位不變。

**切在哪裡。** 每區合法厚度的切面與深度上限由外層算好，放在 ``SlabRoomInput.patches``；兩刀太近時留靠房間那一刀，深度上限
那一刀一定留（:func:`zone_cuts`）。

**角落歸誰。** 兩面牆的薄層在牆角搶同一塊時，整塊歸 ``SlabRoomInput`` 面片次序在前的那一面（地板、天花、x0、xL、y0、yL、斜牆），
跟誰比較深無關。04 是厚的優先（:func:`~aosr.geometry.room_shell_mesh.lining_priority`），兩邊刻意不同：搜尋全程不能換主人。

**先分裂的介面。** 這些面兩側的聲壓要各自一份，求解那一層才能只靠係數決定接不接：

==========================================  =================================================  =========
鍵                                          哪一道面                                           占位等級
==========================================  =================================================  =========
``cut:<區>:<第幾刀>``                       有布的區，第幾片朝房間那一面（最後一刀是前表面）   1e-4
``side:<區>:<第幾片>``                      那一片的側面，另一側是空氣，或前一面牆的前表面     1e-2
``between:<區甲>|<區乙>:<第幾片>``          同一面牆緊鄰兩區、同一片對同一片                   1.0
``corner:<區甲>:<第幾片>|<區乙>:<第幾片>``  兩面牆的薄層在牆角側面相接，兩邊片號各寫各的       1.0
==========================================  =================================================  =========

- 片、刀都從 0 數，由牆往房間；區甲的名字排在區乙前面。沒有那道面就沒有那個鍵。
- ``side_of`` 寫這道面是哪幾片的側面：其中任一片被板材佔滿，這道面就不接。有布的切面是空的。
- 占位等級只給未知數排順序用（切面先接、再接房間空氣、最後才接隔壁貼材），不是阻抗。
- 前一面牆的前表面頂著後一面牆的側面時只算 ``side``；前一面牆在那裡有布，布不另外算在那一條上。
- 沒有布的區，切面與前表面不分裂。

**蓋住的邊界條。** 薄層側邊碰到別面牆的那一片外殼，鍵是 ``cover:<區>:<第幾片>:<被蓋住的面片>``。整面斜牆不是設計面片，寫角名。
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final

import gmsh
import numpy as np
from numpy.typing import NDArray

from aosr.geometry.patch_keys import PatchKey, SlabRoomInput, _canonical
from aosr.geometry.plan_zones import zone_layer
from aosr.geometry.room_shell import Vec3
from aosr.geometry.room_shell_mesh import (
    LINED_MESH_MIN_QUALITY, DomainInterface, LinedRoomMesh, LiningDomain, LiningSpace, ShellMesh, _check_lined_mesh, _check_wall_areas,
    _mesh_lined_volumes, _mesh_options, _plane_loop, _read_lined_mesh, _room_solid, _slab, _slabs_meet, _surface_names, _welded_volume,
    covered_layer, generate_room_shell_mesh, lining_space, points_in_linings, points_off_air, tetrahedron_quality,
)
from aosr.geometry.shoebox_mesh import gmsh_mesh_session

SLAB_ROOM_TOPOLOGY_VERSION: Final = "SlabRoomTopology.v1"
# 兩刀至少隔這麼遠（m），再近就併成一刀：更薄的一片會切出很扁的四面體。
MIN_SLAB_THICKNESS_M: Final = 0.020
# 有空腔的區至少幾片：只切兩片時空腔的梯度有兩到五成是錯的（設計書 1.2 節實測）。
MIN_CAVITY_SLABS: Final = 3
# 未知數排順序用的占位等級，小的先接；三份以上聲壓碰在同一條線上時，板材那幾道不接，剩下的一定還接得起來。
PLACE_CUT: Final = 1e-4
PLACE_ROOM: Final = 1e-2
PLACE_BETWEEN: Final = 1.0
# 深度相減的浮點捨入（m），與判斷節點在不在一個平面上的距離（m）；都遠小於焊接距離，不是放寬。
_ROUNDING_M = 1e-9
_ON_PLANE_M = 1e-7
_AIR = -1
_CUT, _SIDE, _BETWEEN, _CORNER = range(4)


def zone_key(key: PatchKey) -> str:
    """面片鍵寫成一個字串：整面是牆名，分區是「牆名.區代號」。"""
    surface, zone = key
    return zone_layer(surface.wall_name(), zone) if zone else surface.wall_name()


def _frozen[Scalar: np.generic](array: NDArray[Scalar]) -> NDArray[Scalar]:
    """另存一份、底下是 ``bytes`` 的陣列：連可寫旗標都翻不回來。"""
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _sha256(value: object) -> str:
    text = json.dumps(_canonical(value, "SlabRoomTopology"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SlabMeshRules:
    """切法設定。``cloth_zones`` 是切面要先分裂給布用的區，``cavity_zones`` 是材料可能帶空腔、至少要三片的區；都可以是空的。"""

    min_slab_thickness_m: float = MIN_SLAB_THICKNESS_M
    cloth_zones: frozenset[PatchKey] = frozenset()
    cavity_zones: frozenset[PatchKey] = frozenset()

    def __post_init__(self) -> None:
        if not (math.isfinite(self.min_slab_thickness_m) and self.min_slab_thickness_m > 0.0):
            raise ValueError(f"最小薄層間距必須是有限正數，拿到 {self.min_slab_thickness_m!r}")


@dataclass(frozen=True)
class ZoneCuts:
    """一區真的切在哪裡：每一片朝房間那一面離牆多遠，最後一個就是深度上限。``dropped_m`` 是太近而併掉的切面。"""

    patch_key: PatchKey
    zone_key: str
    layer: str
    cuts_m: tuple[float, ...]
    dropped_m: tuple[float, ...]
    cloth: bool


@dataclass(frozen=True)
class ZoneSlab:
    """一片薄層：離牆多深到多深，與那面牆朝房內的單位法向。"""

    zone_key: str
    slab_idx: int
    z_inner_m: float
    z_outer_m: float
    normal: Vec3

    @property
    def thickness_m(self) -> float:
        return self.z_outer_m - self.z_inner_m


@dataclass(frozen=True, eq=False)
class SplitFace:
    """一道要先分裂的面。``interface`` 的牆側是鍵裡先寫的那一片，另一側是隔壁那一片（-1 是房間空氣）。"""

    key: str
    place: float
    side_of: tuple[tuple[str, int], ...]
    interface: DomainInterface
    area_m2: float

    def __post_init__(self) -> None:
        face = self.interface
        object.__setattr__(self, "interface", DomainInterface(_frozen(face.triangles), _frozen(face.wall_side), _frozen(face.room_side)))


@dataclass(frozen=True, eq=False)
class CoveredStrip:
    """一片薄層蓋住別面牆的那一條外殼；``boundary_rows`` 是 ``mesh.boundary_triangles`` 的第幾列。"""

    key: str
    zone_key: str
    slab_idx: int
    covered_patch_key: str
    boundary_rows: NDArray[np.int64]
    area_m2: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "boundary_rows", _frozen(self.boundary_rows))


@dataclass(frozen=True, eq=False)
class SlabRoomTopology:
    """一間房切好、之後不再變的薄層網格；陣列都不可寫。

    ``tetrahedron_domain`` 逐四面體寫第幾片，-1 是房間空氣；第 i 片就是 ``domains[i]`` 與 ``zone_slabs[i]``。``layer_keys`` 是
    房間殼每個圖層對到哪個面片。``input_digest`` 是房間輸入的摘要；``build_digest`` 再加切法設定，切之前就算得出來
    （:func:`slab_build_digest`）。``topology_digest`` 是切完的節點、四面體、子域、介面與它們的次序，只搬喇叭座位不會變。
    """

    version: str
    input_digest: str
    build_digest: str
    mesh: ShellMesh
    domains: tuple[LiningDomain, ...]
    tetrahedron_domain: NDArray[np.int64]
    layer_keys: tuple[tuple[str, str], ...]
    zone_cuts: tuple[ZoneCuts, ...]
    zone_slabs: tuple[ZoneSlab, ...]
    split_faces: tuple[SplitFace, ...]
    covered_strips: tuple[CoveredStrip, ...]
    min_quality: float = field(init=False)
    topology_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if self.version != SLAB_ROOM_TOPOLOGY_VERSION:
            raise ValueError(f"只收 {SLAB_ROOM_TOPOLOGY_VERSION}，拿到 {self.version!r}")
        mesh = self.mesh
        object.__setattr__(self, "mesh", ShellMesh(_frozen(mesh.nodes), _frozen(mesh.tetrahedra), _frozen(mesh.boundary_triangles),
                                                   _frozen(mesh.boundary_layers), mesh.layer_names))
        object.__setattr__(self, "tetrahedron_domain", _frozen(self.tetrahedron_domain))
        object.__setattr__(self, "min_quality", float(tetrahedron_quality(mesh.nodes, mesh.tetrahedra).min()))
        object.__setattr__(self, "topology_digest", self._digest())

    def _digest(self) -> str:
        def array(value: NDArray[np.float64] | NDArray[np.int64]) -> tuple[str, tuple[int, ...], str]:
            little = value.astype(value.dtype.newbyteorder("<"))
            return little.dtype.str, value.shape, hashlib.sha256(little.tobytes()).hexdigest()

        mesh = self.mesh
        arrays = (mesh.nodes, mesh.tetrahedra, mesh.boundary_triangles, mesh.boundary_layers, self.tetrahedron_domain)
        return _sha256((
            self.version, tuple(array(item) for item in arrays), mesh.layer_names, self.domains, self.layer_keys, self.zone_cuts,
            self.zone_slabs,
            tuple((face.key, face.place, face.side_of, array(face.interface.triangles), array(face.interface.wall_side),
                   array(face.interface.room_side)) for face in self.split_faces),
            tuple((strip.key, array(strip.boundary_rows)) for strip in self.covered_strips)))

    def lined_mesh(self) -> LinedRoomMesh:
        """既有的貼材網格型別：求解那一層的組裝與分裂直接吃這個。"""
        return LinedRoomMesh(self.mesh, self.domains, self.tetrahedron_domain,
                             MappingProxyType({item.layer: item.cuts_m for item in self.zone_cuts}))

    def sheets(self) -> dict[str, DomainInterface]:
        """全部要先分裂的面，照 ``split_faces`` 的次序。"""
        return {face.key: face.interface for face in self.split_faces}

    def places(self) -> dict[str, tuple[float, ...]]:
        """每道分裂面的占位等級，鍵與次序同 :meth:`sheets`。"""
        return {face.key: (face.place,) for face in self.split_faces}


def slab_build_digest(room: SlabRoomInput, rules: SlabMeshRules) -> str:
    """房間輸入加切法設定的摘要；切網格之前就能拿它當快取的鑰匙。"""
    return _sha256((SLAB_ROOM_TOPOLOGY_VERSION, room.digest(), rules.min_slab_thickness_m,
                    *(tuple(sorted(zone_key(key) for key in keys)) for keys in (rules.cloth_zones, rules.cavity_zones))))


def zone_cuts(room: SlabRoomInput, rules: SlabMeshRules) -> tuple[ZoneCuts, ...]:
    """每個要貼的區真的切在哪裡，照面片次序；深度上限是 0 的面片不貼，不在裡面。

    從深度上限往牆走：跟已經留下的那一刀、跟牆面都隔得夠遠才留。剛好等於最小間距的留。
    """
    lined = {patch.key for patch in room.patches if patch.depth_limit_m > 0.0}
    for what, keys in (("有布", rules.cloth_zones), ("有空腔", rules.cavity_zones)):
        if stray := sorted(zone_key(key) for key in keys - lined):
            raise ValueError(f"{'、'.join(stray)} 標了{what}，可是那裡沒有薄層（不在這間房，或深度上限是 0）")
    least, found = rules.min_slab_thickness_m, []
    for patch in room.patches:
        name, limit = zone_key(patch.key), patch.depth_limit_m
        if patch.layer is None or limit <= 0.0:
            continue
        if limit < least - _ROUNDING_M:
            raise ValueError(f"{name} 的深度上限 {limit:g} m 比最小薄層間距 {least:g} m 還薄，切不出一片")
        kept: list[float] = [limit]
        for cut in reversed(patch.cuts_m):
            if min(kept[0] - cut, cut) >= least - _ROUNDING_M:
                kept.insert(0, cut)
        if patch.key in rules.cavity_zones and len(kept) < MIN_CAVITY_SLABS:
            raise ValueError(f"{name} 的材料可能有空腔，至少要三層薄層，合併過近的切面之後只有 {len(kept)} 層："
                             f"{tuple(kept)}；請多給這一區切面")
        dropped = tuple(cut for cut in patch.cuts_m if cut not in kept and limit - cut > _ROUNDING_M)
        found.append(ZoneCuts(patch.key, name, patch.layer, tuple(kept), dropped, patch.key in rules.cloth_zones))
    return tuple(found)


def build_slab_room_topology(room: SlabRoomInput, rules: SlabMeshRules = SlabMeshRules()) -> SlabRoomTopology:
    """切一間房的固定薄層網格。

    任何一項不過就停、不退回別的切法：緊鄰兩區的切面沒對齊、整片被前面的牆佔走、喇叭或座位在深度上限以內（切之前照幾何
    看一次，切完再照四面體看一次）、四面體太扁、體積或面積對不上實體。
    """
    cuts, weld_m = zone_cuts(room, rules), room.mesh.weld_m
    space = lining_space(room.shell, {item.layer: item.cuts_m for item in cuts}, weld_m=weld_m)
    _refuse_unaligned(cuts, space, weld_m)
    points = {f"{what} {name}": point.as_tuple() for what, group in (("喇叭", room.sources), ("座位", room.receivers))
              for name, point in group}
    by_layer = {item.layer: item for item in cuts}
    _refuse_points(points_in_linings(space, points, tol_m=weld_m), by_layer)
    volume = _sliced_mesh(room, space, by_layer) if cuts else _plain_mesh(room, space)
    off = points_off_air(volume, points)
    _refuse_points(((name, layer) for name, layer in off.items() if layer is not None), by_layer)
    if off:
        raise ValueError(f"喇叭與座位要在房間的空氣裡，這幾個不在切好的網格裡：{'、'.join(off)}")
    layer_keys = (*((patch.layer, zone_key(patch.key)) for patch in room.patches if patch.layer is not None),
                  *((layer, layer) for layer in room.fixed_layers))
    faces, beside, behind = _faces(volume)
    return SlabRoomTopology(
        version=SLAB_ROOM_TOPOLOGY_VERSION, input_digest=room.digest(), build_digest=slab_build_digest(room, rules),
        mesh=volume.mesh, domains=volume.domains, tetrahedron_domain=volume.tetrahedron_domain, layer_keys=layer_keys, zone_cuts=cuts,
        zone_slabs=tuple(ZoneSlab(by_layer[item.layer].zone_key, item.index, item.start_m, item.end_m, item.normal)
                         for item in volume.domains),
        split_faces=_split_faces(volume, by_layer, faces, beside), covered_strips=_covered_strips(volume, by_layer, dict(layer_keys), behind))


# ---- 切之前的拒收 ----

def _refuse_points(hits: Iterable[tuple[str, str]], cuts: Mapping[str, ZoneCuts]) -> None:
    """照深度上限拒收，不看目前貼多厚：搜尋途中材料會長到那裡。"""
    text = "；".join(f"{name} 在 {cuts[layer].zone_key} 的深度上限 {cuts[layer].cuts_m[-1]:g} m 以內" for name, layer in hits)
    if text:
        raise ValueError(f"喇叭與座位不能落在可以貼材料的深度裡：{text}。請往房間裡移，或調小那一區的深度上限")


def _refuse_unaligned(cuts: Sequence[ZoneCuts], space: LiningSpace, weld_m: float) -> None:
    """同一面牆緊鄰的兩區，在比較淺的那一塊的深度以內要用同一組切面，中間那道側面才能一片對一片。"""
    for one, two in itertools.combinations(cuts, 2):
        if one.patch_key[0] != two.patch_key[0]:
            continue
        if not _share_an_edge(space.faces[one.layer].points, space.faces[two.layer].points, weld_m):
            continue
        shallow, deep = sorted((one.cuts_m, two.cuts_m), key=lambda item: item[-1])
        if any(abs(a - b) > _ROUNDING_M for a, b in zip(shallow, deep)):  # 深的那區刀數較少時，它最後一刀一定對不上
            raise ValueError(f"{one.zone_key} 與 {two.zone_key} 緊鄰，薄層的切面沒有對齊：{one.cuts_m} 對 {two.cuts_m}；"
                             "比較淺的那一區，每一刀（連深度上限）都要是另一區的切面")


def _share_an_edge(one: NDArray[np.float64], two: NDArray[np.float64], weld_m: float) -> bool:
    """同一平面上的兩個多邊形，有沒有一段比焊接距離長的邊疊在一起。"""
    for a, b in zip(one, np.roll(one, -1, axis=0)):
        length = float(np.linalg.norm(b - a))
        along = (b - a) / length
        for p, q in zip(two, np.roll(two, -1, axis=0)):
            if max(float(np.linalg.norm(np.cross(end - a, along))) for end in (p, q)) > weld_m:
                continue
            low, high = sorted((float((p - a) @ along), float((q - a) @ along)))
            if min(high, length) - max(low, 0.0) > weld_m:
                return True
    return False


# ---- 切網格 ----

def _size_m(room: SlabRoomInput) -> float:
    return room.mesh.sound_speed_m_s / room.mesh.max_frequency_hz / room.mesh.elements_per_wavelength


def _plain_mesh(room: SlabRoomInput, space: LiningSpace) -> LinedRoomMesh:
    """沒有一區要貼：原來那支房間殼網格，逐位照舊，只多量品質。"""
    settings = room.mesh
    mesh = generate_room_shell_mesh(
        room.shell, weld_m=settings.weld_m, max_frequency_hz=settings.max_frequency_hz,
        elements_per_wavelength=settings.elements_per_wavelength, sound_speed_m_s=settings.sound_speed_m_s, random_seed=settings.random_seed)
    volume = LinedRoomMesh(mesh, (), np.full(len(mesh.tetrahedra), _AIR, dtype=np.int64), {})
    _accept(room, space, volume, mesh.nodes - space.origin, None, {})
    return volume


def _accept(room: SlabRoomInput, space: LiningSpace, volume: LinedRoomMesh, nodes: NDArray[np.float64],
            solid_volume: NDArray[np.float64] | None, solid_area: Mapping[str, float]) -> None:
    """跟 04 的貼材網格同一套核對：每個四面體的品質、整間房與每一片的體積、每一片外殼的面積。"""
    whole = -_welded_volume(room.shell.shell, room.mesh.weld_m, space.origin)[0]
    _check_lined_mesh(volume, nodes, np.array([whole]) if solid_volume is None else solid_volume, solid_area, expected_m3=whole,
                      carved_m3=0.0, weld_m=room.mesh.weld_m, min_quality=LINED_MESH_MIN_QUALITY)


def _owned_slabs(space: LiningSpace, body: list[tuple[int, int]], weld_m: float,
                 cuts: Mapping[str, ZoneCuts]) -> list[tuple[LiningDomain, list[tuple[int, int]]]]:
    """每一區的每一片長成實體：先讓給面片次序在前的（整個深度上限都讓），再裁到房間裡。

    跟 04 那一支（``_lining_solids``）只差先後：這裡照 ``space.depths_m`` 的次序，也就是固定牆序，不看誰比較厚。
    """
    occ, faces, depths_m = gmsh.model.occ, space.slabs, space.depths_m
    found: list[tuple[LiningDomain, list[tuple[int, int]]]] = []
    before: list[str] = []
    for layer, ends in depths_m.items():
        normal, base = ((float(v[0]), float(v[1]), float(v[2])) for v in (faces[layer].normal, space.faces[layer].points[0] + space.origin))
        rivals = [other for other in before if _slabs_meet(faces, depths_m, layer, other, weld_m)]
        for index, (start, end) in enumerate(zip((0.0, *ends), ends)):
            piece = _slab(faces[layer], start, end)
            if rivals:
                piece = occ.cut(piece, [item for other in rivals for item in _slab(faces[other], 0.0, depths_m[other][-1])])[0]
            if piece:
                piece = occ.intersect(piece, body, removeTool=False)[0]
            solids = [item for item in piece if item[0] == 3]
            if not solids:
                raise ValueError(f"{cuts[layer].zone_key} 離牆 {start:g}～{end:g} m 那一片整片被前面的牆佔走"
                                 f"（{'、'.join(cuts[other].zone_key for other in rivals)}），貼什麼都沒有作用；請把這一區的深度上限改成 0，"
                                 "或調小前面那幾塊的深度上限")
            found.append((LiningDomain(layer, index, start, end, normal, base), solids))
        before.append(layer)
    return found


def _sliced_mesh(room: SlabRoomInput, space: LiningSpace, cuts: Mapping[str, ZoneCuts]) -> LinedRoomMesh:
    """切出全部薄層的一張相合網格；切完照實體逐項核對，對不上就停。"""
    settings, names = room.mesh, list(space.faces)
    with gmsh_mesh_session():
        _mesh_options(_size_m(room), settings.random_seed)
        gmsh.model.add("slab_room")
        occ = gmsh.model.occ
        body = _room_solid(room.shell.shell, space.origin)
        slabs = _owned_slabs(space, body, settings.weld_m, cuts)
        solids = [(item, domain) for domain, items in slabs for item in items]
        outlines = [(2, _plane_loop(face.points)) for face in space.faces.values()]  # 每個圖層的界線印在外殼上
        _, mapping = occ.fragment(body, [item for item, _ in solids] + outlines)
        occ.synchronize()
        volumes = sorted(tag for dimension, tag in mapping[0] if dimension == 3)
        owner: dict[int, LiningDomain] = {}
        for (_, domain), pieces in zip(solids, mapping[len(body):len(body) + len(solids)], strict=True):
            for _, tag in pieces:
                if tag in owner or tag not in volumes:
                    raise ValueError(f"{cuts[domain.layer].zone_key} 的薄層跟別塊重疊，或跑到房間外面")
                owner[tag] = domain
        if sorted(tag for _, tag in gmsh.model.getEntities(3)) != volumes:
            raise ValueError("薄層切出不屬於房間的體積")
        if len(owner) == len(volumes):
            raise ValueError("薄層把整間房都佔滿了，沒有剩下的空氣")
        wall_pieces: dict[int, str] = {}
        for name, pieces in zip(names, mapping[len(body) + len(solids):], strict=True):
            for _, tag in pieces:
                if wall_pieces.setdefault(tag, name) != name:
                    raise ValueError(f"外殼有一片同時屬於 {name} 與 {wall_pieces[tag]}")
        _check_wall_areas(space, wall_pieces, settings.weld_m)
        surfaces = _surface_names(space, owner, volumes, (), wall_pieces)
        domains = tuple(domain for domain, _ in slabs)
        index_of = {tag: domains.index(owner[tag]) if tag in owner else _AIR for tag in volumes}
        solid_volume = np.zeros(len(domains) + 1, dtype=np.float64)  # 最後一格是房間空氣
        for tag in volumes:
            solid_volume[index_of[tag]] += occ.getMass(3, tag)
        layers = tuple(dict.fromkeys(surfaces.values()))
        solid_area = {name: math.fsum(occ.getMass(2, tag) for tag, own in surfaces.items() if own == name) for name in layers}
        _mesh_lined_volumes()
        nodes, tetrahedra, where, triangles, rows = _read_lined_mesh(index_of, {tag: layers.index(name) for tag, name in surfaces.items()})
    volume = LinedRoomMesh(ShellMesh(nodes + space.origin, tetrahedra, triangles, rows, layers), domains, where, space.depths_m)
    _accept(room, space, volume, nodes, solid_volume, solid_area)
    return volume


# ---- 切完：介面與邊界條 ----

def _faces(volume: LinedRoomMesh) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """（夾在兩塊不同子域之間的面, 它兩側的子域（小的在前）, 每個邊界三角形後面是第幾塊子域）。面照節點編號排，次序固定。"""
    tetrahedra, where = volume.mesh.tetrahedra, volume.tetrahedron_domain
    inner = 4 * len(tetrahedra)
    rows = np.sort(np.concatenate([*(np.delete(tetrahedra, k, axis=1) for k in range(4)), volume.mesh.boundary_triangles]), axis=1)
    order = np.lexsort(rows.T)  # 穩定排序：同一個面的四面體在前、邊界三角形在後
    twins = np.flatnonzero(np.all(rows[order[1:]] == rows[order[:-1]], axis=1))
    first, second = order[twins], order[twins + 1]
    skin = second >= inner
    behind = np.full(len(volume.mesh.boundary_triangles), _AIR, dtype=np.int64)
    behind[second[skin] - inner] = where[first[skin] % len(tetrahedra)]
    beside = np.sort(np.stack([where[item[~skin] % len(tetrahedra)] for item in (first, second)], axis=1), axis=1)
    mixed = beside[:, 0] != beside[:, 1]
    return rows[first[~skin]][mixed], beside[mixed], behind


def _area_m2(nodes: NDArray[np.float64], triangles: NDArray[np.int64]) -> float:
    corners = nodes[triangles]
    return float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2.0)


def _split_faces(volume: LinedRoomMesh, cuts: Mapping[str, ZoneCuts], faces: NDArray[np.int64],
                 beside: NDArray[np.int64]) -> tuple[SplitFace, ...]:
    """把每一個夾在兩塊子域之間的面歸到一個鍵；歸不進去的就停，不讓它悄悄共用節點。"""
    domains = volume.domains
    if not domains:
        return ()
    zones = [cuts[item.layer] for item in domains]
    rank = {name: index for index, name in enumerate(sorted({zone.zone_key for zone in zones}))}
    # 照（子域 0…n−1, 空氣）排；空氣那一格墊在最後，編號 -1 剛好取到它，那一側另外用 ``lined`` 排除。
    pad = [*domains, LiningDomain("", 0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))]
    ends = np.array([item.end_m for item in pad])
    names = np.array([*(rank[zone.zone_key] for zone in zones), _AIR])
    outermost = np.array([*(item.end_m == zone.cuts_m[-1] for item, zone in zip(domains, zones, strict=True)), False])
    cloth = np.array([*(zone.cloth for zone in zones), False])
    offset = volume.mesh.nodes[faces][:, None] - np.array([item.base for item in pad])[beside][:, :, None]
    depth = np.einsum("fski,fsi->fsk", offset, np.array([item.normal for item in pad])[beside])  # 面, 哪一側, 三個角：離那面牆多深
    lined = beside >= 0
    level = lined & (np.ptp(depth, axis=2) < _ON_PLANE_M)  # 這個面平行於那一側的牆
    top = level & (np.abs(depth[:, :, 0] - ends[beside]) < _ON_PLANE_M)  # 那一側朝房間的那一面
    front = top & outermost[beside]
    sideways = lined & ~front
    same = names[beside[:, 0]] == names[beside[:, 1]]
    apart = lined.all(axis=1) & ~same
    if np.any(facing := apart & level.all(axis=1)):
        one, two = beside[np.flatnonzero(facing)[0]]
        raise ValueError(f"{zones[one].zone_key} 與 {zones[two].zone_key} 的薄層面對面碰在一起，中間沒有空氣；請調小深度上限")
    stacked = same & top[:, 0] & (beside[:, 1] == beside[:, 0] + 1)
    if np.any(same & ~stacked) or np.any(~lined[:, 0] & level[:, 1] & ~front[:, 1]):
        raise ValueError("同一區的薄層沒有一片接一片疊好")
    # 每個面記（哪一種, 牆側子域, 另一側子域）。布的切面：同一區的上下兩片，或前表面對空氣。
    pairs = apart & sideways.all(axis=1)
    lone = sideways.any(axis=1) & ~same & ~pairs
    cut = (stacked | (~lined[:, 0] & front[:, 1])) & cloth[beside[:, 1]]
    swap = np.where(pairs, names[beside[:, 0]] > names[beside[:, 1]], np.where(stacked, False, sideways[:, 1] | ~lined[:, 0]))
    wall, room = (np.where(swap, beside[:, 1 - k], beside[:, k]) for k in (0, 1))
    surface = {zone.patch_key[0]: index for index, zone in enumerate(zones)}
    walls = np.array([*(surface[zone.patch_key[0]] for zone in zones), _AIR])
    kind = np.select([cut, lone, pairs & (walls[wall] == walls[room]), pairs], [_CUT, _SIDE, _BETWEEN, _CORNER], default=-1)
    group = np.stack([kind, wall, np.where(pairs, room, _AIR)], axis=1)
    found = []
    for code, one, two in np.unique(group[kind >= 0], axis=0).tolist():
        here = np.all(group == (code, one, two), axis=1)
        key, place, side_of = _named(code, zones[one], domains[one].index, zones[two], domains[two].index)
        found.append(SplitFace(key, place, side_of, DomainInterface(faces[here], wall[here], room[here]),
                               _area_m2(volume.mesh.nodes, faces[here])))
    return tuple(found)


def _named(code: int, one: ZoneCuts, i: int, two: ZoneCuts, k: int) -> tuple[str, float, tuple[tuple[str, int], ...]]:
    """一道分裂面的（鍵, 占位等級, 它是哪幾片的側面）；``two`` 只有兩區相接的那兩種才看。"""
    a, b = one.zone_key, two.zone_key
    if code == _CUT:
        return f"cut:{a}:{i}", PLACE_CUT, ()
    if code == _SIDE:
        return f"side:{a}:{i}", PLACE_ROOM, ((a, i),)
    if code == _CORNER:
        return f"corner:{a}:{i}|{b}:{k}", PLACE_BETWEEN, ((a, i), (b, k))
    if i != k:
        raise ValueError(f"{a} 第 {i + 1} 片的側面碰到 {b} 第 {k + 1} 片，兩區的薄層對不起來")
    return f"between:{a}|{b}:{i}", PLACE_BETWEEN, ((a, i), (b, i))


def _covered_strips(volume: LinedRoomMesh, cuts: Mapping[str, ZoneCuts], keys: Mapping[str, str],
                    behind: NDArray[np.int64]) -> tuple[CoveredStrip, ...]:
    """外殼上被別區薄層蓋住的每一條，照（第幾片, 面片次序）排。"""
    order = {layer: index for index, layer in enumerate(keys)}
    covered = {index: layer for index, name in enumerate(volume.mesh.layer_names)
               for layer, owner in (covered_layer(name),) if owner is not None}
    rows = np.flatnonzero(np.isin(volume.mesh.boundary_layers, list(covered)))
    grouped: dict[tuple[int, int], list[int]] = {}
    for row, layer, domain in zip(rows.tolist(), volume.mesh.boundary_layers[rows].tolist(), behind[rows].tolist(), strict=True):
        grouped.setdefault((domain, order[covered[layer]]), []).append(row)
    patches, found = tuple(keys.values()), []
    for (domain, patch), held in sorted(grouped.items()):
        item, where = volume.domains[domain], np.array(held, dtype=np.int64)
        zone = cuts[item.layer].zone_key
        found.append(CoveredStrip(f"cover:{zone}:{item.index}:{patches[patch]}", zone, item.index, patches[patch], where,
                                  _area_m2(volume.mesh.nodes, volume.mesh.boundary_triangles[where])))
    return tuple(found)
