"""第三階段直解的固定薄層網格（#2208 A1）：切面、角落歸屬、先分裂的介面、蓋住的邊界條、拒收與指紋。

期望值全部是手算的長寬高，或這支檔自己逐面數出來的，不拿產品的輸出回頭驗它自己。產品檔在每一題裡面才匯入：
還沒有這支檔的那一版逐題紅，不是整檔收不進來。
"""
from __future__ import annotations

import ast
import functools
import itertools
import math
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aosr.geometry.patch_keys import CornerWall, PatchKey, SlabMeshSettings, SlabRoomInput, boundary_patches, slab_room_input
from aosr.geometry.plan_walls import CORNERS, NO_CUT, CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.plan_zones import ZoneCell, zoned_room_shell
from aosr.geometry.room_shell_mesh import LINED_MESH_MIN_QUALITY, _read_lined_mesh, generate_room_shell_mesh, lining_priority
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins

if TYPE_CHECKING:
    from aosr.geometry.slab_room_mesh import SlabMeshRules, SlabRoomTopology

ROOT = Path(__file__).resolve().parents[2]
SMALL = Room(2.0, 1.5, 1.2)
WELD_M = 1e-4
LIMITS = PlanLimits(0.3, 1e-9)
SOURCES = {"left": Point(1.2, 0.6, 0.5)}
SEATS = {"main": Point(1.4, 0.9, 0.7)}
Slabs = Mapping[str, tuple[tuple[float, ...], float]]
Zones = Mapping[str, tuple[ZoneCell, ...]]
Triangle = tuple[int, ...]


def _key(name: str) -> PatchKey:
    """「牆名」或「牆名.區代號」→ 面片鍵。"""
    wall, _, zone = name.partition(".")
    return (CornerWall(wall) if wall in CORNERS else Wall.from_name(wall), zone)


def _keys(*names: str) -> frozenset[PatchKey]:
    return frozenset(_key(name) for name in names)


def _room(slabs: Slabs, *, zones: Zones | None = None, corner_zones: Zones | None = None, plan: PlanWalls | None = None,
          size: Room = SMALL, sources: Mapping[str, Point] = SOURCES, receivers: Mapping[str, Point] = SEATS,
          max_hz: float = 120.0) -> SlabRoomInput:
    """平面房加分區；``slabs`` 是「牆名.區代號 → （合法切面, 深度上限）」，沒寫的面片不貼。"""
    frame = PlanFrame("x0", size)
    zones, corner_zones = zones or {}, corner_zones or {}
    shell = zoned_room_shell(plan or PlanWalls.rectangle(*frame.depth_width()), size.Lz, LIMITS, frame, zones, snap_m=WELD_M,
                             corner_zones=corner_zones)
    keys = boundary_patches({Wall.from_name(wall): tuple(cell.id for cell in cells) for wall, cells in zones.items()},
                            {corner: tuple(cell.id for cell in cells) for corner, cells in corner_zones.items()})
    given = {_key(name): spec for name, spec in slabs.items()}
    assert set(given) <= set(keys)
    return slab_room_input(
        shell, source_version="scheme.v9", keys=keys, slabs={key: given.get(key, ((), 0.0)) for key in keys}, sources=sources,
        receivers=receivers, frequencies_hz=(20.0, 63.0, max_hz), length_unit="m", frequency_unit="Hz",
        mesh=SlabMeshSettings(max_frequency_hz=max_hz, elements_per_wavelength=6, sound_speed_m_s=343.0, random_seed=1,
                              weld_m=WELD_M))


def _build(room: SlabRoomInput, **rules: object) -> SlabRoomTopology:
    from aosr.geometry.slab_room_mesh import SlabMeshRules, build_slab_room_topology

    make: Callable[..., SlabMeshRules] = SlabMeshRules  # 逐格換欄位，連不合法的值也要塞得進去
    return build_slab_room_topology(room, make(**rules))


# ---- 量法：都從節點自己算 ----

def _volumes(built: SlabRoomTopology) -> dict[tuple[str, int], float]:
    corners = built.mesh.nodes[built.mesh.tetrahedra]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    assert volume.min() > 0.0
    return {(slab.zone_key, slab.slab_idx): float(volume[built.tetrahedron_domain == index].sum())
            for index, slab in enumerate(built.zone_slabs)}


def _area(built: SlabRoomTopology, triangles: Sequence[Sequence[int]] | np.ndarray) -> float:
    corners = built.mesh.nodes[np.asarray(triangles, dtype=np.int64).reshape(-1, 3)]
    return float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2.0)


def _split_areas(built: SlabRoomTopology) -> dict[str, float]:
    return {face.key: _area(built, face.interface.triangles) for face in built.split_faces}


def _strip_areas(built: SlabRoomTopology) -> dict[str, float]:
    return {strip.key: _area(built, built.mesh.boundary_triangles[strip.boundary_rows]) for strip in built.covered_strips}


def _inner_faces(built: SlabRoomTopology) -> Iterator[tuple[Triangle, int, int]]:
    """逐個四面體、逐面記帳，數出每一個夾在兩塊不同子域之間的面：（節點, 編號小的子域, 編號大的子域）。"""
    seen: dict[Triangle, int] = {}
    for tetrahedron, domain in zip(built.mesh.tetrahedra.tolist(), built.tetrahedron_domain.tolist(), strict=True):
        for face in itertools.combinations(sorted(tetrahedron), 3):
            if face not in seen:
                seen[face] = domain
            elif seen[face] != domain:
                yield face, min(seen[face], domain), max(seen[face], domain)


# ---- 共用的房間 ----

THREE = {"x0": (ZoneCell("c", (1.0, 1.5), (0.0, 1.2)), ZoneCell("b", (0.5, 1.0), (0.0, 1.2)), ZoneCell("a", (0.0, 0.5), (0.0, 1.2)))}
HEIGHTS = {"x0": (ZoneCell("low", (0.0, 1.5), (0.0, 0.7)), ZoneCell("top", (0.0, 1.5), (0.7, 1.2)))}
SLANT = 0.6 * math.sqrt(2.0)
CORNER_CUT = PlanWalls(2.0, 1.5, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (CornerCut(0.6, 0.6), NO_CUT, NO_CUT, NO_CUT))
CORNER_ZONES = {"front_left": (ZoneCell("b", (0.4, SLANT), (0.0, 1.2)), ZoneCell("a", (0.0, 0.4), (0.0, 1.2)))}


def _three_input(**changes: object) -> SlabRoomInput:
    """x0 三區（方案順序 c、b、a）：a、b 緊鄰都貼、b 比較深，c 不貼。"""
    make: Callable[..., SlabRoomInput] = _room
    return make({"x0.a": ((0.05,), 0.1), "x0.b": ((0.05, 0.1), 0.2)}, **{"zones": THREE, **changes})


def _corner_input(front_m: float, left_m: float) -> SlabRoomInput:
    return _room({"x0": ((front_m / 2.0,), front_m), "y0": ((left_m / 2.0,), left_m)})


def _heights_input() -> SlabRoomInput:
    """x0 只有下半貼、y0 整面貼：兩塊在牆角搶同一塊，而且 y0 在 x0 那塊的頭上還繼續往牆角長。"""
    return _room({"x0.low": ((0.05,), 0.1), "y0": ((0.05, 0.1), 0.2)}, zones=HEIGHTS)


def _slanted_input() -> SlabRoomInput:
    """前左斜牆兩區都貼，前牆與左牆整面也貼。"""
    return _room({"front_left.a": ((0.05,), 0.12), "front_left.b": ((0.05,), 0.12), "x0": ((0.05,), 0.1), "y0": ((), 0.08)},
                 corner_zones=CORNER_ZONES, plan=CORNER_CUT)


BUILDS: dict[str, tuple[Callable[[], SlabRoomInput], frozenset[PatchKey]]] = {
    "三區": (_three_input, frozenset()), "三區有布": (_three_input, _keys("x0.a", "x0.b")),
    "牆角": (functools.partial(_corner_input, 0.1, 0.3), frozenset()), "牆角有布": (functools.partial(_corner_input, 0.1, 0.3), _keys("x0", "y0")),
    "高度不同的牆角": (_heights_input, frozenset()), "高度不同的牆角有布": (_heights_input, _keys("x0.low", "y0")),
    "斜牆": (_slanted_input, frozenset()),
}


@functools.cache
def _built(name: str) -> SlabRoomTopology:
    make, cloth = BUILDS[name]
    return _build(make(), cloth_zones=cloth)


# ---- 長方形房：正式小房、三區 ----

def _scheme_input(slabs: Slabs) -> SlabRoomInput:
    """六類考卷那間公開小房（4.5×3.5×2.6 m、x0 兩區順序 b、a），照外層翻譯的寫法換成房間輸入。"""
    from tests.engine._six_category_jax_cases import scheme_case

    scheme = scheme_case("zoned")
    cells = tuple(ZoneCell(str(getattr(zone, "id")), getattr(zone, "u_m"), getattr(zone, "v_m"))
                  for zone in (scheme.scene.surface_zones_by_wall or {})["x0"])
    seats = {point.receiver_id: Point(*point.position_m) for point in scheme.receiver_set.points}
    return _room(slabs, zones={"x0": cells}, size=scheme.scene.room_m, sources=dict(scheme.speakers), receivers=seats, max_hz=300.0)


def test_public_scheme_room_matches_hand_computed_slabs() -> None:
    """b 區（寬 3.5/3 m、貼著右側牆）四片各 5 公分；a 區不貼。"""
    room = _scheme_input({"x0.b": ((0.05, 0.10, 0.15), 0.20)})
    built = _build(room)
    wide, tall = 3.5 / 3.0, 2.6
    assert (built.version, built.input_digest) == ("SlabRoomTopology.v1", room.digest())
    assert [(slab.zone_key, slab.slab_idx) for slab in built.zone_slabs] == [("x0.b", k) for k in range(4)]
    assert [(slab.z_inner_m, slab.z_outer_m) for slab in built.zone_slabs] == [(0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20)]
    assert _volumes(built) == pytest.approx({("x0.b", k): 0.05 * wide * tall for k in range(4)}, rel=1e-9)
    assert built.mesh.volume_m3() == pytest.approx(4.5 * 3.5 * 2.6, rel=1e-12)
    assert _split_areas(built) == pytest.approx({f"side:x0.b:{k}": 0.05 * tall for k in range(4)}, rel=1e-9)
    assert _strip_areas(built) == pytest.approx(
        {f"cover:x0.b:{k}:{wall}": 0.05 * span for k in range(4) for wall, span in (("floor", wide), ("ceiling", wide), ("yL", tall))},
        rel=1e-9)
    assert dict(built.layer_keys)["front.b"] == "x0.b" and dict(built.layer_keys)["right"] == "yL"
    assert built.min_quality >= LINED_MESH_MIN_QUALITY


def test_both_zones_of_the_scheme_room_share_one_split_side() -> None:
    """a、b 都貼、切面對齊：兩塊之間那道側面自己一個鍵，兩塊都沒有對空氣的側面。"""
    built = _build(_scheme_input({"x0.a": ((0.05, 0.10), 0.15), "x0.b": ((0.05, 0.10), 0.15)}))
    assert _split_areas(built) == pytest.approx({f"between:x0.a|x0.b:{k}": 0.05 * 2.6 for k in range(3)}, rel=1e-9)
    assert [slab.zone_key for slab in built.zone_slabs] == ["x0.b"] * 3 + ["x0.a"] * 3  # 照方案的區序，不照字母


def test_three_zones_split_every_side_and_keep_the_order() -> None:
    """a（0.1 m 深）緊鄰 b（0.2 m 深），c 不貼。b 比 a 深的那一片兩邊都碰空氣。"""
    built = _built("三區")
    assert _volumes(built) == pytest.approx({("x0.b", 0): 0.05 * 0.6, ("x0.b", 1): 0.05 * 0.6, ("x0.b", 2): 0.1 * 0.6,
                                             ("x0.a", 0): 0.05 * 0.6, ("x0.a", 1): 0.05 * 0.6}, rel=1e-9)
    expected = {"side:x0.b:0": 0.05 * 1.2, "side:x0.b:1": 0.05 * 1.2, "side:x0.b:2": 2 * 0.1 * 1.2,
                "between:x0.a|x0.b:0": 0.05 * 1.2, "between:x0.a|x0.b:1": 0.05 * 1.2}
    assert _split_areas(built) == pytest.approx(expected, rel=1e-9) and [face.key for face in built.split_faces] == list(expected)
    place = {face.key: face.place for face in built.split_faces}
    assert {place[key] for key in expected if key.startswith("side:")} == {1e-2}
    assert {place[key] for key in expected if key.startswith("between:")} == {1.0}
    strips = _strip_areas(built)
    assert strips["cover:x0.a:1:y0"] == pytest.approx(0.05 * 1.2, rel=1e-9)
    assert not any(key.startswith("cover:x0.b:") and key.endswith((":y0", ":yL")) for key in strips)


def test_split_faces_point_at_the_two_domains() -> None:
    """兩側子域編號：牆側是名字排前面那一區（布是靠牆那一片），另一側是隔壁那一片；-1 是房間空氣。"""
    built = _built("三區有布")
    where = {(slab.zone_key, slab.slab_idx): index for index, slab in enumerate(built.zone_slabs)}
    faces = {face.key: face for face in built.split_faces}

    def sides(key: str) -> tuple[set[int], set[int]]:
        interface = faces[key].interface
        return set(interface.wall_side.tolist()), set(interface.room_side.tolist())

    assert sides("between:x0.a|x0.b:1") == ({where["x0.a", 1]}, {where["x0.b", 1]})
    assert sides("side:x0.b:2") == ({where["x0.b", 2]}, {-1})
    assert sides("cut:x0.b:0") == ({where["x0.b", 0]}, {where["x0.b", 1]})
    assert sides("cut:x0.b:2") == ({where["x0.b", 2]}, {-1})
    assert faces["between:x0.a|x0.b:1"].side_of == (("x0.a", 1), ("x0.b", 1)) and faces["cut:x0.b:0"].side_of == ()
    assert faces["side:x0.b:2"].side_of == (("x0.b", 2),)


def test_only_cloth_zones_split_their_cuts() -> None:
    built = _build(_three_input(), cloth_zones=_keys("x0.b"))
    cuts = {key: area for key, area in _split_areas(built).items() if key.startswith("cut:")}
    assert cuts == pytest.approx({f"cut:x0.b:{k}": 0.5 * 1.2 for k in range(3)}, rel=1e-9)  # 第三刀是前表面
    assert {face.place for face in built.split_faces if face.key.startswith("cut:")} == {1e-4}
    assert [face.key for face in built.split_faces][:3] == list(cuts)
    assert set(_split_areas(built)) - set(cuts) == set(_split_areas(_built("三區")))


# ---- 斜牆、微斜接縫、鏡像、沒貼材 ----

def _taken_by_a_wall_at_45_degrees(low: float, high: float, limit: float) -> float:
    """斜牆離牆 ``low``～``high`` 那一片，在平面上被旁邊那面直牆（深度上限 ``limit``）佔走的面積。

    從牆角量，沿斜牆 s、離斜牆 d：直牆那塊佔的是 s ≤ d 而且 s + d ≤ √2·limit，所以每個 d 佔走 min(d, √2·limit − d)。
    """
    peak = limit / math.sqrt(2.0)

    def below(d: float) -> float:
        return d * d / 2.0 if d <= peak else peak * peak - max(2.0 * peak - d, 0.0) ** 2 / 2.0

    return below(high) - below(low)


def test_slanted_wall_zones_grow_along_their_own_normal() -> None:
    """45° 斜牆兩區、前牆 0.1 m、左牆 0.08 m。前牆、左牆排在斜牆前面，牆角歸它們；斜牆 a 區靠前牆、b 區靠左牆。"""
    built, root = _built("斜牆"), math.sqrt(2.0)
    near = {"front_left.a": (0.4, 0.1), "front_left.b": (SLANT - 0.4, 0.08)}  # 寬, 隔壁直牆的深度上限
    volumes = {(name, k): ((high - low) * wide - _taken_by_a_wall_at_45_degrees(low, high, limit)) * 1.2
               for name, (wide, limit) in near.items() for k, (low, high) in enumerate(((0.0, 0.05), (0.05, 0.12)))}
    assert _volumes(built) == pytest.approx(
        {**volumes, ("x0", 0): 0.05 * 0.9 * 1.2, ("x0", 1): 0.05 * 0.9 * 1.2, ("y0", 0): 0.08 * 1.4 * 1.2}, rel=1e-9)
    assert built.mesh.volume_m3() == pytest.approx((2.0 * 1.5 - 0.6 * 0.6 / 2.0) * 1.2, rel=1e-9)
    # 直牆那塊的側面上，離牆 x 的地方離斜牆 x/√2：斜牆的 0.05 m 那一刀落在 x = 0.05√2。
    bend = 0.05 * root
    lengths = {
        "side:front_left.a:1": (2.0 * 0.12 - 0.1 * root) / root,  # 頂在前牆那塊的前表面
        "side:front_left.b:1": 0.08 + (0.12 - 0.08 * root),  # 頂在左牆那塊的前表面，再加露在空氣裡的一小段
        "between:front_left.a|front_left.b:0": 0.05, "between:front_left.a|front_left.b:1": 0.07,
        "corner:front_left.a:0|x0:0": 0.05, "corner:front_left.a:0|x0:1": bend - 0.05, "corner:front_left.a:1|x0:1": 0.1 - bend,
        "corner:front_left.b:0|y0:0": bend, "corner:front_left.b:1|y0:0": 0.08 - bend,
    }
    assert _split_areas(built) == pytest.approx({key: length * 1.2 for key, length in lengths.items()}, rel=1e-6)
    for slab in (slab for slab in built.zone_slabs if slab.zone_key.startswith("front_left")):
        np.testing.assert_allclose(slab.normal, np.array([1.0, 1.0, 0.0]) / root, rtol=0, atol=1e-12)


def test_normals_are_unit_and_every_node_lies_between_its_two_depths() -> None:
    """法向由牆朝房內；每一片的節點離那面牆剛好在宣告的內外深度之間，而且兩端都碰得到。"""
    for name in ("三區", "牆角", "斜牆"):
        built = _built(name)
        for index, (slab, domain) in enumerate(zip(built.zone_slabs, built.domains, strict=True)):
            normal = np.array(slab.normal)
            assert np.linalg.norm(normal) == pytest.approx(1.0, abs=1e-12) and domain.normal == slab.normal
            nodes = built.mesh.nodes[np.unique(built.mesh.tetrahedra[built.tetrahedron_domain == index])]
            depth = (nodes - np.array(domain.base)) @ normal
            assert (depth.min(), depth.max()) == pytest.approx((slab.z_inner_m, slab.z_outer_m), abs=1e-9)
            assert slab.thickness_m == slab.z_outer_m - slab.z_inner_m > 0.0
            middle = np.array([1.2, 0.8, 0.6]) - np.array(domain.base)
            assert float(middle @ normal) > slab.z_outer_m  # 房間中央在它前面，不是在牆後面


@pytest.mark.parametrize("inset", [0.02, 0.002, 0.0002])
@pytest.mark.parametrize("ends_m,sides_m", [(0.15, 0.1), (0.1, 0.2)], ids=["前後厚", "左右厚"])
def test_barely_slanted_side_walls_close_the_seam_the_same_on_both_sides(inset: float, ends_m: float, sides_m: float) -> None:
    """側牆歪 2 公分到 0.2 公釐、前後左右都貼：不留楔形縫，左右鏡像，而且不管誰厚都是前後牆佔牆角。"""
    plan = PlanWalls(2.0, 1.5, SideWall(0.0, inset), SideWall(0.0, inset), (NO_CUT,) * 4)
    slabs = {"x0": ((ends_m / 2.0,), ends_m), "xL": ((ends_m / 2.0,), ends_m), "y0": ((), sides_m), "yL": ((), sides_m)}
    built = _build(_room(slabs, plan=plan))
    volumes, strips = _volumes(built), _strip_areas(built)
    assert built.mesh.volume_m3() == pytest.approx(2.0 * (1.5 - inset) * 1.2, rel=1e-9)
    assert volumes["y0", 0] == pytest.approx(volumes["yL", 0], rel=1e-9)
    along = math.hypot(2.0, inset) / 2.0  # 側牆每往後 1 m 的長度
    for wall, k in itertools.product(("x0", "xL"), (0, 1)):
        for side in ("y0", "yL"):
            assert strips[f"cover:{wall}:{k}:{side}"] == pytest.approx(ends_m / 2.0 * 1.2 * along, rel=1e-6)
    assert not any(key.startswith(("cover:y0:", "cover:yL:")) and key.endswith((":x0", ":xL")) for key in strips)
    assert built.min_quality >= LINED_MESH_MIN_QUALITY


def test_mirrored_slanted_corners_give_mirrored_slabs() -> None:
    plan = PlanWalls(2.0, 1.5, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (CornerCut(0.4, 0.5), CornerCut(0.4, 0.5), NO_CUT, NO_CUT))
    width = math.hypot(0.4, 0.5)
    zones = {corner: (ZoneCell("n", (0.0, 0.3), (0.0, 1.2)), ZoneCell("f", (0.3, width), (0.0, 1.2)))
             for corner in ("front_left", "front_right")}
    built = _build(_room({f"{corner}.{zone}": ((0.05,), 0.1) for corner in zones for zone in ("n", "f")}, corner_zones=zones, plan=plan))
    volumes, areas = _volumes(built), _split_areas(built)
    for zone, k in itertools.product(("n", "f"), (0, 1)):
        assert volumes[f"front_left.{zone}", k] == pytest.approx(volumes[f"front_right.{zone}", k], rel=1e-9)
        assert areas[f"side:front_left.{zone}:{k}"] == pytest.approx(areas[f"side:front_right.{zone}:{k}"], rel=1e-9)
    left, right = (next(slab.normal for slab in built.zone_slabs if slab.zone_key == f"{corner}.n") for corner in zones)
    assert left == pytest.approx((right[0], -right[1], right[2]), abs=1e-12)


@pytest.mark.parametrize("plan", [None, CORNER_CUT], ids=["長方形", "切角"])
def test_room_without_linings_keeps_the_plain_mesh_bit_for_bit(plan: PlanWalls | None) -> None:
    room = _room({}, plan=plan)
    built, mesh = _build(room), room.mesh
    plain = generate_room_shell_mesh(room.shell, weld_m=mesh.weld_m, max_frequency_hz=mesh.max_frequency_hz,
                                     elements_per_wavelength=mesh.elements_per_wavelength, sound_speed_m_s=mesh.sound_speed_m_s,
                                     random_seed=mesh.random_seed)
    for name in ("nodes", "tetrahedra", "boundary_triangles", "boundary_layers"):
        assert np.array_equal(getattr(built.mesh, name), getattr(plain, name)), name
    assert built.mesh.layer_names == plain.layer_names
    assert (built.domains, built.zone_slabs, built.zone_cuts, built.split_faces, built.covered_strips) == ((), (), (), (), ())
    assert set(built.tetrahedron_domain.tolist()) == {-1} and built.sheets() == {} and built.places() == {}


# ---- 合併過近的切面、有空腔至少三層 ----

@pytest.mark.parametrize("cuts,limit,least,kept,dropped", [
    ((0.05, 0.10, 0.15, 0.20), 0.21, 0.02, (0.05, 0.10, 0.15, 0.21), (0.20,)),
    ((0.05, 0.10, 0.15, 0.20), 0.22, 0.02, (0.05, 0.10, 0.15, 0.20, 0.22), ()),
    ((0.05, 0.10, 0.15, 0.20), 0.20, 0.02, (0.05, 0.10, 0.15, 0.20), ()),
    ((0.05, 0.06, 0.07), 0.10, 0.02, (0.05, 0.07, 0.10), (0.06,)),
    ((0.01, 0.05), 0.10, 0.02, (0.05, 0.10), (0.01,)),
    ((0.05, 0.10), 0.11, 0.05, (0.05, 0.11), (0.10,)),
    ((), 0.10, 0.02, (0.10,), ()),
], ids=["離上限太近", "剛好 20 公釐照留", "上限就是最後一刀", "擠在一起", "離牆太近", "自訂間距", "沒有切面"])
def test_close_cuts_merge_toward_the_depth_limit(
        cuts: tuple[float, ...], limit: float, least: float, kept: tuple[float, ...], dropped: tuple[float, ...]) -> None:
    from aosr.geometry.slab_room_mesh import SlabMeshRules, zone_cuts

    [found] = zone_cuts(_room({"x0": (cuts, limit)}), SlabMeshRules(min_slab_thickness_m=least))
    assert (found.zone_key, found.cuts_m, found.dropped_m) == ("x0", kept, dropped)


def test_default_spacing_is_twenty_millimetres_and_the_thin_slab_still_meshes() -> None:
    from aosr.geometry.slab_room_mesh import SlabMeshRules

    assert SlabMeshRules().min_slab_thickness_m == 0.020
    built = _build(_room({"x0": ((0.05, 0.10, 0.15, 0.20), 0.22)}))
    assert _volumes(built)["x0", 4] == pytest.approx((0.22 - 0.20) * 1.5 * 1.2, rel=1e-9)
    narrow = {"x0": (ZoneCell("w", (0.0, 1.0), (0.0, 1.2)), ZoneCell("s", (1.0, 1.1), (0.0, 1.2)), ZoneCell("r", (1.1, 1.5), (0.0, 1.2)))}
    strip = _build(_room({"x0.s": ((0.02,), 0.04)}, zones=narrow))  # 10 公分寬的狹條、兩片各 20 公釐
    assert _volumes(strip) == pytest.approx({("x0.s", k): 0.02 * 0.1 * 1.2 for k in (0, 1)}, rel=1e-9)
    assert min(built.min_quality, strip.min_quality) >= LINED_MESH_MIN_QUALITY


@pytest.mark.parametrize("least", [0.0, -0.02, math.nan, math.inf])
def test_spacing_must_be_a_positive_number(least: float) -> None:
    with pytest.raises(ValueError, match="最小薄層間距"):
        _build(_room({}), min_slab_thickness_m=least)


def test_limit_thinner_than_one_slab_is_refused() -> None:
    with pytest.raises(ValueError, match="x0 的深度上限 0.015 m"):
        _build(_room({"x0": ((), 0.015)}))


@pytest.mark.parametrize("cuts,limit", [((0.05,), 0.10), ((0.05, 0.10), 0.11)], ids=["本來就兩層", "合併後剩兩層"])
def test_cavity_zone_with_fewer_than_three_slabs_is_refused(cuts: tuple[float, ...], limit: float) -> None:
    room = _room({"x0": (cuts, limit)})
    with pytest.raises(ValueError, match="x0 .*空腔.*至少要三層.*只有 2 層"):
        _build(room, cavity_zones=_keys("x0"))
    assert len(_build(room).zone_slabs) == 2  # 沒說有空腔的照收
    assert len(_build(_room({"x0": ((0.025, 0.05), 0.10)}), cavity_zones=_keys("x0")).zone_slabs) == 3


@pytest.mark.parametrize("field", ["cloth_zones", "cavity_zones"])
@pytest.mark.parametrize("name", ["x0.c", "y0"], ids=["那一區不貼", "整面不貼"])
def test_rules_about_a_zone_without_slabs_are_refused(field: str, name: str) -> None:
    with pytest.raises(ValueError, match=f"{name} .*沒有薄層"):
        _build(_three_input(), **{field: _keys(name)})


# ---- 牆角歸屬 ----

@pytest.mark.parametrize("front_m,left_m", [(0.1, 0.3), (0.3, 0.1), (0.2, 0.2)])
def test_corner_always_belongs_to_the_earlier_wall(front_m: float, left_m: float) -> None:
    """x0 排在 y0 前面，牆角整條歸 x0，跟誰的上限深無關；04 是厚的優先，這裡刻意不同。兩塊體積不重算。"""
    built = _build(_corner_input(front_m, left_m))
    volumes = _volumes(built)
    assert volumes == pytest.approx({
        **{("x0", k): front_m / 2.0 * 1.5 * 1.2 for k in (0, 1)},
        **{("y0", k): left_m / 2.0 * (2.0 - front_m) * 1.2 for k in (0, 1)}}, rel=1e-9)
    air = float(built.mesh.volume_m3()) - math.fsum(volumes.values())
    assert air == pytest.approx((2.0 - front_m) * (1.5 - left_m) * 1.2, rel=1e-9)
    strips = _strip_areas(built)
    assert [strips[f"cover:x0:{k}:y0"] for k in (0, 1)] == pytest.approx([front_m / 2.0 * 1.2] * 2, rel=1e-9)
    assert not any(key.startswith("cover:y0:") and key.endswith(":x0") for key in strips)
    assert (lining_priority({"front": (front_m,), "left": (left_m,)})[0] == "left") == (left_m > front_m)


def test_floor_comes_before_every_wall_at_the_edge() -> None:
    built = _build(_room({"floor": ((), 0.05), "x0": ((0.05,), 0.2)}))
    assert _volumes(built) == pytest.approx({("floor", 0): 0.05 * 2.0 * 1.5, ("x0", 0): 0.05 * 1.5 * 1.15, ("x0", 1): 0.15 * 1.5 * 1.15}, rel=1e-9)


def test_corner_side_touching_the_owner_front_is_still_a_side() -> None:
    """y0 每一片的端面頂在 x0 的前表面上：照樣是 y0 自己的側面，另一側寫 x0 最外面那一片，不是空氣。"""
    built = _built("牆角")
    faces = {face.key: face for face in built.split_faces}
    assert _split_areas(built) == pytest.approx({f"side:y0:{k}": 0.15 * 1.2 for k in (0, 1)}, rel=1e-9)
    front = [(slab.zone_key, slab.slab_idx) for slab in built.zone_slabs].index(("x0", 1))
    for k in (0, 1):
        assert set(faces[f"side:y0:{k}"].interface.room_side.tolist()) == {front}
        assert faces[f"side:y0:{k}"].side_of == (("y0", k),)


def test_crossing_sides_at_a_corner_get_a_key_per_pair_of_slabs() -> None:
    """x0 只貼到 0.7 m 高、y0 整面貼：x0 那塊的頂面跟 y0 的側面在牆角交叉，一格一個鍵，片號各寫各的。"""
    built = _built("高度不同的牆角")
    low, side = (0.05, 0.05), (0.05, 0.05, 0.1)
    assert _split_areas(built) == pytest.approx({
        **{f"side:x0.low:{i}": t * 1.3 for i, t in enumerate(low)},  # 頂面對空氣：1.5 減掉 y0 佔的 0.2
        **{f"side:y0:{k}": t * 0.7 for k, t in enumerate(side)},  # 端面頂在 x0.low 的前表面
        **{f"corner:x0.low:{i}|y0:{k}": s * t for (i, s), (k, t) in itertools.product(enumerate(low), enumerate(side))}}, rel=1e-9)
    crossing = next(face for face in built.split_faces if face.key == "corner:x0.low:1|y0:2")
    assert crossing.side_of == (("x0.low", 1), ("y0", 2)) and crossing.place == 1.0
    strips = _strip_areas(built)
    assert [strips[f"cover:y0:{k}:x0.top"] for k in range(3)] == pytest.approx([t * 0.5 for t in side], rel=1e-9)


# ---- 完整：每個該分裂的面都分裂、只分裂一次 ----

@pytest.mark.parametrize("name", list(BUILDS))
def test_no_face_between_two_zones_is_left_sharing_nodes(name: str) -> None:
    """逐面數一遍：不同子域之間的每一面，要嘛剛好在一個分裂鍵裡，要嘛是「沒有布的切面」或「沒有布的前表面」。"""
    built, cloth = _built(name), BUILDS[name][1]
    held: dict[Triangle, str] = {}
    for face in built.split_faces:
        assert len(face.interface.triangles)
        for row, wall, room in zip(np.sort(face.interface.triangles, axis=1).tolist(), face.interface.wall_side.tolist(),
                                   face.interface.room_side.tolist(), strict=True):
            assert held.setdefault(tuple(row), face.key) == face.key and wall != room
    assert sum(len(face.interface.triangles) for face in built.split_faces) == len(held)
    last = {slab.zone_key: slab.slab_idx for slab in built.zone_slabs}
    seen = set()
    for triangle, low, high in _inner_faces(built):
        seen.add(triangle)
        above, below = built.zone_slabs[high], built.zone_slabs[low] if low >= 0 else None
        same = below is not None and below.zone_key == above.zone_key
        depth = (built.mesh.nodes[list(triangle)] - np.array(built.domains[high].base)) @ np.array(above.normal)
        front = below is None and above.slab_idx == last[above.zone_key] and np.allclose(depth, above.z_outer_m, rtol=0, atol=1e-7)
        shared = (same or front) and _key(above.zone_key) not in cloth
        assert (triangle in held) != shared, (triangle, below, above)
    assert set(held) <= seen


@pytest.mark.parametrize("name", list(BUILDS))
def test_covered_strips_hold_every_covered_wall_triangle_once(name: str) -> None:
    """外殼上每個三角形後面那個四面體自己說它屬於誰：在別塊薄層裡的，剛好在那一片的蓋住條裡；其餘都不在。"""
    built = _built(name)
    behind = {face: domain for tetrahedron, domain in zip(built.mesh.tetrahedra.tolist(), built.tetrahedron_domain.tolist(), strict=True)
              for face in itertools.combinations(sorted(tetrahedron), 3)}
    keys = dict(built.layer_keys)
    expected: dict[str, list[int]] = {}
    for row, (triangle, layer) in enumerate(zip(built.mesh.boundary_triangles.tolist(), built.mesh.boundary_layers.tolist(), strict=True)):
        domain, patch = behind[tuple(sorted(triangle))], keys[built.mesh.layer_names[layer].partition("@")[0]]
        if domain >= 0 and built.zone_slabs[domain].zone_key != patch:
            slab = built.zone_slabs[domain]
            expected.setdefault(f"cover:{slab.zone_key}:{slab.slab_idx}:{patch}", []).append(row)
    assert {strip.key: sorted(strip.boundary_rows.tolist()) for strip in built.covered_strips} == expected
    for strip in built.covered_strips:
        assert strip.key == f"cover:{strip.zone_key}:{strip.slab_idx}:{strip.covered_patch_key}"
        assert strip.area_m2 == pytest.approx(_strip_areas(built)[strip.key], rel=1e-12)


def test_whole_slanted_wall_can_be_covered_too() -> None:
    """整面斜牆不是設計面片，但貼材照樣會蓋到它：蓋住條寫角名。"""
    plan = PlanWalls(2.0, 1.5, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (CornerCut(0.6, 0.6), NO_CUT, NO_CUT, NO_CUT))
    built = _build(_room({"floor": ((), 0.05)}, plan=plan))
    assert _strip_areas(built)["cover:floor:0:front_left"] == pytest.approx(0.05 * SLANT, rel=1e-9)
    assert dict(built.layer_keys)["front_left"] == "front_left"


# ---- 拒收：切面沒對齊、整片被佔走、面對面碰到、太扁 ----

@pytest.mark.parametrize("a,b", [
    (((0.05,), 0.1), ((0.06,), 0.1)), (((0.05,), 0.12), ((0.05, 0.1), 0.2)), (((), 0.1), ((0.05,), 0.1)),
], ids=["第一刀差 1 公分", "淺的上限不在深的切面上", "一邊少切一刀"])
def test_neighbours_with_unaligned_cuts_are_refused(a: tuple[tuple[float, ...], float], b: tuple[tuple[float, ...], float]) -> None:
    with pytest.raises(ValueError, match="x0.b 與 x0.a 緊鄰.*沒有對齊"):
        _build(_room({"x0.a": a, "x0.b": b}, zones=THREE))
    apart = _build(_room({"x0.a": a, "x0.c": b}, zones=THREE))  # 中間隔著不貼的 b 就不相干
    assert not any(face.key.startswith("between:") for face in apart.split_faces)


def test_unaligned_slabs_are_caught_again_on_the_finished_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    """切前那一道對齊檢查失靈時，切完逐面再看一次：第 2 片碰到第 1 片就停，不寫出一個假的對齊鍵。"""
    from aosr.geometry import slab_room_mesh

    monkeypatch.setattr(slab_room_mesh, "_refuse_unaligned", lambda *args: None)
    with pytest.raises(ValueError, match="x0.a 第 . 片的側面碰到 x0.b 第 . 片，兩區的薄層對不起來"):
        _build(_room({"x0.a": ((), 0.1), "x0.b": ((0.05,), 0.1)}, zones=THREE))


def test_zone_swallowed_by_an_earlier_wall_is_refused() -> None:
    """y0 靠牆角那一區只有 0.25 m 寬，整塊落在 x0 的深度上限裡：這一區貼什麼都沒有作用，明講不默默丟。"""
    zones = {"y0": (ZoneCell("n", (0.0, 0.25), (0.0, 1.2)), ZoneCell("w", (0.25, 2.0), (0.0, 1.2)))}
    with pytest.raises(ValueError, match="y0.n .*被前面的牆佔走"):
        _build(_room({"x0": ((), 0.3), "y0.n": ((), 0.1)}, zones=zones))


def test_linings_meeting_face_to_face_are_refused() -> None:
    zones = {wall: (ZoneCell("low", (0.0, 1.5), (0.0, 0.3)), ZoneCell("top", (0.0, 1.5), (0.3, 1.2))) for wall in ("x0", "xL")}
    with pytest.raises(ValueError, match="x0.low 與 xL.low .*面對面"):
        _build(_room({"x0.low": ((), 1.1), "xL.low": ((), 1.1)}, zones=zones))


def test_flat_tetrahedra_are_refused_with_the_worst_place() -> None:
    """把間距放到幾乎沒有，切出 0.05 公釐的一片：品質低於下限就停，講最差多少、在哪裡。"""
    with pytest.raises(ValueError, match=r"品質 [0-9.e-]+，下限 0.01，在front 的貼材、座標約 \("):
        _build(_room({"x0": ((0.1,), 0.10005)}), min_slab_thickness_m=1e-5)


@pytest.mark.parametrize("make", [_three_input, functools.partial(_room, {})], ids=["有貼", "整間沒貼"])
def test_quality_gate_covers_every_road(monkeypatch: pytest.MonkeyPatch, make: Callable[[], SlabRoomInput]) -> None:
    """把下限抬到做不到的 0.99：有貼、沒貼兩條路都要停，沒有一條繞過品質檢核。"""
    from aosr.geometry import slab_room_mesh

    monkeypatch.setattr(slab_room_mesh, "LINED_MESH_MIN_QUALITY", 0.99)
    with pytest.raises(ValueError, match="網格品質不夠.*下限 0.99.*座標約"):
        _build(make())


@pytest.mark.parametrize("damage,match", [("少一個四面體", "房間體積.*對不上外殼"), ("一個四面體標錯片", "切出來的體積.*對不上實體"),
                                          ("一個外殼三角形標錯面", "切出來的面積.*對不上實體")])
def test_mesh_that_does_not_conserve_volume_or_area_is_refused(monkeypatch: pytest.MonkeyPatch, damage: str, match: str) -> None:
    """網格讀回來時故意弄壞一格：體積、每一片的體積、每一面的面積各有一道會停。"""
    from aosr.geometry import slab_room_mesh

    read: Callable[..., tuple[np.ndarray, ...]] = _read_lined_mesh

    def damaged(*args: object) -> tuple[np.ndarray, ...]:
        nodes, tetrahedra, where, triangles, rows = read(*args)
        if damage == "少一個四面體":
            return nodes, tetrahedra[1:], where[1:], triangles, rows
        if damage == "一個四面體標錯片":
            where[np.flatnonzero(where < 0)[0]] = 0
        else:
            rows[0] = (rows[0] + 1) % (rows.max() + 1)
        return nodes, tetrahedra, where, triangles, rows

    monkeypatch.setattr(slab_room_mesh, "_read_lined_mesh", damaged)
    with pytest.raises(ValueError, match=match):
        _build(_three_input())


# ---- 喇叭、座位落在深度上限裡 ----

DEEP: Slabs = {"x0.b": ((0.05,), 0.2)}
INSIDE = Point(0.15, 0.75, 0.6)  # 第一刀 0.05 之外、上限 0.2 之內


@pytest.mark.parametrize("what,sources,receivers", [
    ("喇叭 near", {"left": Point(1.2, 0.6, 0.5), "near": INSIDE}, SEATS), ("座位 near", SOURCES, {"main": Point(1.4, 0.9, 0.7), "near": INSIDE}),
])
@pytest.mark.parametrize("before", [True, False], ids=["切前", "切後"])
def test_points_inside_a_depth_limit_are_refused_before_and_after_meshing(
        monkeypatch: pytest.MonkeyPatch, what: str, sources: dict[str, Point], receivers: dict[str, Point], before: bool) -> None:
    from aosr.geometry import slab_room_mesh

    room = _room(DEEP, zones=THREE, sources=sources, receivers=receivers)

    def refuse_to_mesh() -> None:
        raise AssertionError("不該走到切網格")

    if before:
        monkeypatch.setattr(slab_room_mesh, "gmsh_mesh_session", refuse_to_mesh)
    else:
        monkeypatch.setattr(slab_room_mesh, "points_in_linings", lambda *args, **kwargs: [])  # 切前那一道失靈時
    with pytest.raises(ValueError, match=f"{what} 在 x0.b .*深度上限 0.2 m") as refused:
        _build(room)
    assert "left" not in str(refused.value) and "main" not in str(refused.value)


def test_same_name_for_a_speaker_and_a_seat_is_told_apart() -> None:
    with pytest.raises(ValueError, match="座位 one 在 x0.b") as refused:
        _build(_room(DEEP, zones=THREE, sources={"one": Point(1.2, 0.6, 0.5)}, receivers={"one": INSIDE}))
    assert "喇叭 one" not in str(refused.value)


def test_point_outside_the_finished_mesh_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """房間外的點 K1 就不收；萬一切好的網格少了一塊、有個點不在任何四面體裡，也要停。"""
    from aosr.geometry import slab_room_mesh

    monkeypatch.setattr(slab_room_mesh, "points_off_air", lambda *args: {"座位 main": None})
    with pytest.raises(ValueError, match="不在切好的網格裡：座位 main"):
        _build(_three_input())


@pytest.mark.parametrize("point,refused", [
    (Point(0.2, 0.75, 0.6), True), (Point(0.21, 0.75, 0.6), False), (Point(0.15, 1.25, 0.6), False),
], ids=["剛好碰到上限", "上限外 1 公分", "在不貼的那一區前面"])
def test_only_the_lined_depth_is_off_limits(point: Point, refused: bool) -> None:
    room = _room(DEEP, zones=THREE, sources={"s": point})
    if refused:
        with pytest.raises(ValueError, match="喇叭 s 在 x0.b"):
            _build(room)
    else:
        assert _build(room).zone_slabs


# ---- 指紋與不可變 ----

def test_topology_digest_is_the_same_in_another_process() -> None:
    """換行程、換雜湊種子重切一次：節點、四面體、子域、分裂介面與次序全在指紋裡，要一模一樣。"""
    names = ("高度不同的牆角有布", "斜牆")
    code = ("from tests.engine import test_slab_room_mesh as t\n"
            f"print(*(t._built(name).topology_digest for name in {names!r}))\n")
    env = forward_cpu_pins(child_process_env()) | {"PYTHONHASHSEED": "7"}
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", env=env, check=False,
                         timeout=300, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == [_built(name).topology_digest for name in names]


def test_anything_that_changes_the_slabs_changes_the_digest() -> None:
    base = _built("三區")
    others = {
        "區序": _build(_three_input(zones={"x0": THREE["x0"][::-1]})),
        "切面": _build(_room({"x0.a": ((0.06,), 0.1), "x0.b": ((0.06, 0.1), 0.2)}, zones=THREE)),
        "上限": _build(_room({"x0.a": ((0.05,), 0.1), "x0.b": ((0.05, 0.1), 0.21)}, zones=THREE)),
        "有布的區": _built("三區有布"), "只有一區有布": _build(_three_input(), cloth_zones=_keys("x0.b")),
        "種子": _build(replace(_three_input(), mesh=replace(_three_input().mesh, random_seed=2))),
    }
    assert len({built.topology_digest for built in (base, *others.values())}) == len(others) + 1
    assert _build(_three_input()).topology_digest == base.topology_digest
    moved = _build(_three_input(receivers={"main": Point(1.5, 0.9, 0.7)}))  # 搬座位不動網格：輸入摘要換、拓撲指紋不換
    assert moved.input_digest != base.input_digest and moved.topology_digest == base.topology_digest


def test_topology_digest_covers_every_part_it_hands_over() -> None:
    """交出去的每一格各動一下，指紋都要換；兩個輸入摘要不在裡面，搬座位才不會讓拓撲白白作廢。"""
    built = _built("三區有布")
    mesh, where, face = built.mesh, built.tetrahedron_domain.copy(), built.split_faces[0]
    where[0] = -1 if where[0] >= 0 else 0
    turned = replace(face, interface=replace(face.interface, wall_side=face.interface.room_side, room_side=face.interface.wall_side))
    parts: dict[str, dict[str, object]] = {
        "四面體": {"mesh": replace(mesh, tetrahedra=mesh.tetrahedra[::-1])}, "邊界三角形": {"mesh": replace(mesh, boundary_triangles=mesh.boundary_triangles[::-1])},
        "邊界圖層": {"mesh": replace(mesh, boundary_layers=mesh.boundary_layers[::-1])}, "圖層名": {"mesh": replace(mesh, layer_names=mesh.layer_names[::-1])},
        "子域": {"domains": built.domains[::-1]}, "四面體的子域": {"tetrahedron_domain": where}, "圖層對面片": {"layer_keys": built.layer_keys[::-1]},
        "切面": {"zone_cuts": built.zone_cuts[::-1]}, "薄層": {"zone_slabs": built.zone_slabs[::-1]}, "蓋住條": {"covered_strips": built.covered_strips[::-1]},
        "分裂面次序": {"split_faces": built.split_faces[::-1]}, "占位等級": {"split_faces": (replace(face, place=0.5), *built.split_faces[1:])},
        "兩側對調": {"split_faces": (turned, *built.split_faces[1:])},
        "誰的側面": {"split_faces": (replace(face, side_of=(("x0.a", 0),)), *built.split_faces[1:])},
    }
    change: Callable[..., SlabRoomTopology] = replace
    digests = {name: change(built, **fields).topology_digest for name, fields in parts.items()}
    assert len({built.topology_digest, *digests.values()}) == len(digests) + 1
    assert replace(built, input_digest="別的", build_digest="別的").topology_digest == built.topology_digest


def test_build_digest_is_known_before_meshing_and_covers_the_rules() -> None:
    """快取要在切之前就有鑰匙：同一份輸入、不同切法設定不能共用。"""
    from aosr.geometry.slab_room_mesh import SlabMeshRules, slab_build_digest

    room = _three_input()
    assert _built("三區").build_digest == slab_build_digest(room, SlabMeshRules())
    rules = [SlabMeshRules(), SlabMeshRules(min_slab_thickness_m=0.021), SlabMeshRules(cloth_zones=_keys("x0.a")),
             SlabMeshRules(cloth_zones=_keys("x0.b")), SlabMeshRules(cavity_zones=_keys("x0.b"))]
    digests = [slab_build_digest(room, rule) for rule in rules] + [slab_build_digest(_heights_input(), SlabMeshRules())]
    assert len(set(digests)) == len(digests)
    both = [SlabMeshRules(cloth_zones=frozenset(order)) for order in itertools.permutations(_keys("x0.a", "x0.b"))]
    assert len({slab_build_digest(room, rule) for rule in both}) == 1


@pytest.mark.parametrize("change,match", [
    (lambda patches: (*patches[:2], patches[5], patches[3], patches[4], *patches[6:]), "照牆序"),
    (lambda patches: tuple(replace(p, cuts_m=p.cuts_m[::-1]) for p in patches), "嚴格遞增"),
    (lambda patches: tuple(replace(p, cuts_m=tuple(1000 * c for c in p.cuts_m), depth_limit_m=1000 * p.depth_limit_m) for p in patches),
     "單位要用公尺"),
], ids=["牆序", "切面倒序", "填毫米"])
def test_reordered_walls_or_cuts_and_wrong_units_never_reach_the_mesher(change: Callable[..., object], match: str) -> None:
    room = _three_input()
    swap: Callable[..., SlabRoomInput] = replace
    with pytest.raises(ValueError, match=match):
        _build(swap(room, patches=change(room.patches)))


def test_topology_is_read_only_and_refuses_another_version() -> None:
    built = _built("三區有布")
    arrays = [built.mesh.nodes, built.mesh.tetrahedra, built.mesh.boundary_triangles, built.mesh.boundary_layers, built.tetrahedron_domain,
              *(strip.boundary_rows for strip in built.covered_strips),
              *(part for face in built.split_faces for part in (face.interface.triangles, face.interface.wall_side, face.interface.room_side))]
    for array in arrays:
        with pytest.raises(ValueError, match="read-only|WRITEABLE"):
            array.flags.writeable = True
            array[0] = 0
    with pytest.raises(FrozenInstanceError):
        setattr(built, "min_quality", 1.0)
    with pytest.raises(ValueError, match="只收 SlabRoomTopology.v1"):
        replace(built, version="SlabRoomTopology.v2")
    nodes = built.mesh.nodes.copy()
    nodes[0, 0] += 1e-12
    assert replace(built, mesh=replace(built.mesh, nodes=nodes)).topology_digest != built.topology_digest


# ---- 跟求解那一層接得上（只在考卷裡接，產品檔不往上拿）----

@pytest.mark.parametrize("name", ["三區", "三區有布", "高度不同的牆角有布", "斜牆"])
def test_sheets_give_each_side_its_own_unknowns(name: str) -> None:
    """照求解那一層的入口餵進去：每個鍵一張非空矩陣，面裡面（不在邊上）的自由度兩側各一份；蓋住條每一列都找得到對應的邊界面。"""
    from aosr.physics.fem_shell import assemble_shell_operators, facets_of
    from aosr.physics.fem_sheets import with_sheets

    built = _built(name)
    plain = assemble_shell_operators(built.mesh)
    split = with_sheets(plain, built.lined_mesh(), built.sheets(), built.places())
    assert split.split is not None and split.split.size > plain.basis.N
    numbers, apart = split.split.numbers, 0
    for face in built.split_faces:
        assert split.layer_mass[face.key].nnz > 0
        edges: dict[tuple[int, ...], list[tuple[int, int]]] = {}  # 這道面上的每一條稜 → 碰到它的三角形各自的（牆側, 另一側）
        for row, wall, room in zip(face.interface.triangles.tolist(), face.interface.wall_side.tolist(),
                                   face.interface.room_side.tolist(), strict=True):
            for start, end in itertools.combinations(sorted(row), 2):
                edges.setdefault((start, end), []).append((wall, room))
        for edge, sides in edges.items():
            if len(sides) != 2 or sides[0] != sides[1]:
                continue  # 這道面的邊，跟別道面共線：那裡不一定只有兩份
            wall, room = sides[0]
            middle = built.mesh.nodes[list(edge)].mean(axis=0)
            dof = int(np.argmin(np.linalg.norm(plain.basis.doflocs.T - middle, axis=1)))
            apart += 1
            assert numbers[wall + 1, dof] != numbers[room + 1, dof], (face.key, edge)
    assert apart > 0
    for strip in built.covered_strips:
        assert len(facets_of(plain.basis.mesh, built.mesh.boundary_triangles[strip.boundary_rows])) == len(strip.boundary_rows)


# ---- 層次 ----

FORBIDDEN = tuple(f"aosr.{name}" for name in ("materials", "physics", "scoring", "dsp", "records", "reporting", "calibration",
                                              "gradient", "search", "zoning", "gui"))


def _imports(path: Path) -> set[str]:
    """一支檔裡全部的匯入（函式裡面、型別檢查那一段也算），``from 包 import 檔`` 兩種寫法都列。"""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None, path
            found |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Call):
            assert not (isinstance(node.func, ast.Name) and node.func.id == "__import__"), path
    return found


def _source(module: str) -> Path | None:
    path = ROOT.joinpath("src", *module.split(".")).with_suffix(".py")
    return path if path.is_file() else None


def test_the_mesher_never_reaches_up_the_layers() -> None:
    """直接匯入只准標準函式庫、numpy、gmsh 與 aosr.config／aosr.geometry；一路追下去也碰不到上面任何一層。"""
    start = "aosr.geometry.slab_room_mesh"
    path = _source(start)
    assert path is not None
    outside = {name.partition(".")[0] for name in _imports(path)} - {"aosr"} - set(sys.stdlib_module_names)
    assert outside <= {"numpy", "gmsh"}
    assert all(name.startswith(("aosr.config.", "aosr.geometry.")) for name in _imports(path) if name.startswith("aosr"))
    seen, waiting = {start}, [start]
    while waiting:
        found = _source(waiting.pop())
        assert found is not None
        for name in _imports(found):
            assert not name.startswith(FORBIDDEN), (found.name, name)
            if name.startswith("aosr.") and name not in seen and _source(name) is not None:
                seen.add(name)
                waiting.append(name)
    assert "aosr.geometry.patch_keys" in seen


def test_rectangle_and_plan_rooms_take_the_same_road() -> None:
    """同一間長方形房，用「零切角的平面」描出來跟用長方形描出來，切出來逐位相同。"""
    plain = PlanWalls(2.0, 1.5, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (NO_CUT,) * 4)
    assert _three_input(plan=plain).shell == _three_input().shell
    assert _build(_three_input(plan=plain)).topology_digest == _built("三區").topology_digest
