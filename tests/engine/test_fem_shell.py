"""任意形狀房間的低頻有限元素（票 #1310）。

三道關：①同一張長方體網格，用「每圖層一份邊界」那一路算出來要跟舊的「每面牆一份」那一路
逐點相同（只差浮點加法次序）；②長方體畫成碎面走新的切網格那一路，硬牆模態要對上解析解；
③老闆的測試房切得出來、空氣體積等於外殼扣掉天雲、每個材料圖層都在邊界上。

後半是貼材佔真的厚度（#2167）：角落歸屬與斜牆法向看網格，物理對照（純空氣、解析盒、空腔、活塞）在子行程
``_plan_lining_probe`` 裡量，這裡只比數字。

最後一段（#2238）比每頻系統矩陣的填值：整個零件一次寫入，要跟逐格累加逐位相同。
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.config.physics_constants import PhysicsConstants, load_physics_constants
from aosr.config.room_shell_import import load_room_shell_import_settings
from aosr.geometry import room_shell_mesh
from aosr.geometry.plan_walls import CornerCut, PlanFrame, PlanLimits, PlanWalls, SideWall
from aosr.geometry.rhino_room import read_rhino_room
from aosr.geometry.room_shell import LayerTriangle, RoomShell, Solid, signed_volume
from aosr.geometry.room_shell_mesh import ShellMesh, generate_room_shell_mesh
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.geometry.shoebox_mesh import generate_shoebox_mesh
from aosr.physics import fem_shell
from aosr.physics.fem_helmholtz import solve_fem_helmholtz
from aosr.physics.fem_sheets import with_sheets
from aosr.physics.fem_shell import (
    MediumRegion, RegionOperators, ShellOperators, _Pattern, assemble_region, assemble_shell_operators, rigid_mode_frequencies,
    solve_shell_responses,
)
from tests.engine import _plan_lining_probe

TEST_ROOM = Path(__file__).parent / "data" / "room_shell_test_room.3dm"

LENGTHS = (5.0, 4.0, 3.0)
_IMPORT = load_room_shell_import_settings(config_path("room_shell_import.toml"))
WELD_M = _IMPORT.weld_m


def box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, layer: str,
        inward: bool) -> tuple[LayerTriangle, ...]:
    """長方體十二個三角形；``inward`` 為真時法線朝裡（外殼），否則朝外（房內造型）。"""
    c = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    triangles: list[LayerTriangle] = []
    for a, b, d, e in faces:
        p, q, r, s = (c[i] for i in ((a, e, d, b) if inward else (a, b, d, e)))
        triangles.extend((LayerTriangle(layer, p, q, r), LayerTriangle(layer, p, r, s)))
    return tuple(triangles)


@pytest.fixture(scope="module")
def air() -> PhysicsConstants:
    return load_physics_constants(config_path("physics_constants.toml"))


def _faceted_box_mesh(air: PhysicsConstants, max_frequency_hz: float) -> ShellMesh:
    shell = box(0, 0, 0, *LENGTHS, "Wall", inward=True)
    return generate_room_shell_mesh(RoomShell("m", shell, (), (), ()), weld_m=WELD_M,
                                    max_frequency_hz=max_frequency_hz, elements_per_wavelength=6,
                                    sound_speed_m_s=air.sound_speed_m_s, random_seed=1)


def test_layer_path_reproduces_the_wall_path_on_the_same_mesh(air: PhysicsConstants) -> None:
    """每面牆當成一個圖層：新的一路跟舊的一路在同一張網格上要算出同一個聲壓（含一面逐頻複數阻抗）。"""
    room = Room(*LENGTHS)
    old = generate_shoebox_mesh(room, max_frequency_hz=120.0, elements_per_wavelength=6,
                                sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    mesh = ShellMesh(old.nodes, old.tetrahedra, old.boundary_triangles, old.boundary_wall_indices,
                     Wall.wall_names())
    impedances: dict[Wall, float | None | list[complex]] = {
        Wall.FLOOR: 2000.0, Wall.CEILING: None, Wall.X0: [900 - 300j, 700 + 50j, 1200 - 800j, 650 + 0j],
        Wall.XL: None, Wall.Y0: 4000.0, Wall.YL: 1500.0}
    source, receiver = (1.1, 0.9, 1.2), (3.7, 2.6, 1.4)
    frequencies = [31.5, 47.0, 63.0, 88.0]
    expected = solve_fem_helmholtz(old, wall_impedances=impedances, source=Point(*source),
                                   receiver=Point(*receiver), frequencies_hz=frequencies,
                                   density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s)
    actual = solve_shell_responses(
        assemble_shell_operators(mesh), layer_impedances={w.wall_name(): z for w, z in impedances.items()},
        source=source, receivers=[receiver], frequencies_hz=frequencies,
        density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s)[:, 0]
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


def test_faceted_box_rigid_modes_match_the_closed_form(air: PhysicsConstants) -> None:
    """長方體只畫成十二個大三角形，切網格、組裝、求模態全走新路，前十個模態對上 c/2·√Σ(n/L)²。"""
    mesh = _faceted_box_mesh(air, 120.0)
    assert mesh.volume_m3() == pytest.approx(math.prod(LENGTHS), rel=1e-12)
    assert mesh.layer_area_m2("Wall") == pytest.approx(94.0, rel=1e-12)
    found = rigid_mode_frequencies(assemble_shell_operators(mesh), count=10, sound_speed_m_s=air.sound_speed_m_s)
    closed = sorted(air.sound_speed_m_s / 2 * math.sqrt(sum((n / length) ** 2 for n, length in zip(index, LENGTHS)))
                    for index in itertools.product(range(4), repeat=3))[:10]
    assert found[0] == pytest.approx(0.0, abs=1e-3)
    np.testing.assert_allclose(found[1:], closed[1:], rtol=1e-3)


@pytest.mark.parametrize("impedance", [None, 2000.0 - 600j])
def test_faceted_box_response_matches_the_old_mesh(air: PhysicsConstants, impedance: complex | None) -> None:
    """兩張不同的網格（gmsh 盒子 vs 碎面殼）算同一間房（硬牆、六面同一個吸音），離共振遠的頻點差不到千分之五。

    比的尺是「千分之五 × 這幾點最大的聲壓」：有吸音時 61 Hz 那點聲壓只有最大值的 3%，
    兩張網格的離散誤差在這種接近抵銷的點上換成相對誤差會被放大到 1.5%，不是新路錯。
    """
    source, receiver = (1.1, 0.9, 1.2), (3.7, 2.6, 1.4)
    frequencies = [25.0, 47.0, 61.0]
    old = generate_shoebox_mesh(Room(*LENGTHS), max_frequency_hz=120.0, elements_per_wavelength=6,
                                sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    expected = solve_fem_helmholtz(old, wall_impedances={w: impedance for w in Wall.all()}, source=Point(*source),
                                   receiver=Point(*receiver), frequencies_hz=frequencies,
                                   density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s)
    actual = solve_shell_responses(
        assemble_shell_operators(_faceted_box_mesh(air, 120.0)), layer_impedances={"Wall": impedance},
        source=source, receivers=[receiver], frequencies_hz=frequencies,
        density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s)[:, 0]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-3 * float(np.abs(expected).max()))
    # 離抵銷遠的兩點另外用相對誤差咬，免得低聲壓點的放寬把整題放鬆。
    np.testing.assert_allclose(actual[:2], expected[:2], rtol=5e-3)


def test_faceted_box_layers_follow_the_split_faces(air: PhysicsConstants) -> None:
    """碎面長方體的地板放自己的圖層：gmsh 把大三角形切碎後，吸音要跟著地板走，不能貼到別面。

    對照是舊網格「只有地板吸音」；音源與接收點的高度刻意不上下對稱（0.4 與 2.2 m，房高 3 m），
    吸音若錯貼到等面積的天花板，結果就會不同。
    """
    source, receiver = (1.1, 0.9, 0.4), (3.7, 2.6, 2.2)
    frequencies = [25.0, 47.0]
    shell = tuple(LayerTriangle("Floor", t.a, t.b, t.c) if max(t.a[2], t.b[2], t.c[2]) == 0.0 else t
                  for t in box(0, 0, 0, *LENGTHS, "Wall", inward=True))
    mesh = generate_room_shell_mesh(RoomShell("m", shell, (), (), ()), weld_m=WELD_M, max_frequency_hz=120.0,
                                    elements_per_wavelength=6, sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    assert mesh.layer_area_m2("Floor") == pytest.approx(LENGTHS[0] * LENGTHS[1], rel=1e-12)
    floor = 300.0 - 200j
    old = generate_shoebox_mesh(Room(*LENGTHS), max_frequency_hz=120.0, elements_per_wavelength=6,
                                sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    expected = solve_fem_helmholtz(old, wall_impedances={w: (floor if w is Wall.FLOOR else None) for w in Wall.all()},
                                   source=Point(*source), receiver=Point(*receiver), frequencies_hz=frequencies,
                                   density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s)
    def solve(impedances: dict[str, complex | None]) -> NDArray[np.complex128]:
        return solve_shell_responses(assemble_shell_operators(mesh), layer_impedances=impedances, source=source,
                                     receivers=[receiver], frequencies_hz=frequencies,
                                     density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s)[:, 0]

    np.testing.assert_allclose(solve({"Floor": floor, "Wall": None}), expected, rtol=5e-3)
    swapped = solve({"Floor": None, "Wall": floor})
    assert np.all(np.abs(swapped - expected) > 0.05 * np.abs(expected))
    ceiling = tuple(LayerTriangle("Floor", t.a, t.b, t.c) if min(t.a[2], t.b[2], t.c[2]) == LENGTHS[2]
                    else LayerTriangle("Wall", t.a, t.b, t.c) for t in shell)
    mirrored = generate_room_shell_mesh(RoomShell("m", ceiling, (), (), ()), weld_m=WELD_M, max_frequency_hz=120.0,
                                        elements_per_wavelength=6, sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    on_ceiling = solve_shell_responses(assemble_shell_operators(mirrored), layer_impedances={"Floor": floor, "Wall": None},
                                       source=source, receivers=[receiver], frequencies_hz=frequencies,
                                       density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s)[:, 0]
    assert np.any(np.abs(on_ceiling - expected) > 0.01 * np.abs(expected))


def test_a_cell_that_cancels_to_exactly_zero_keeps_its_slot() -> None:
    """某頻 K 與 k²M 在一格剛好抵銷成零：非零位置仍要跟其他頻一樣，PARDISO 才能沿用同一個分解結構。"""
    stiffness = csr_matrix(np.array([[1.0, 0.5], [0.5, 2.0]]))
    mass = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
    empty = csr_matrix((2, 2), dtype=np.float64)
    pattern = _Pattern(stiffness, mass, {"Hard": empty})
    # c = 2πf 讓 k² 恰為 1，(0, 0) 那格 1 − 1·1 精確為零。
    cancel = pattern.system({"Hard": None}, 1.0, 1.2, 2.0 * math.pi)
    other = pattern.system({"Hard": None}, 0.5, 1.2, 2.0 * math.pi)
    assert cancel.toarray()[0, 0] == 0.0
    assert np.array_equal(cancel.indptr, other.indptr) and np.array_equal(cancel.indices, other.indices)
    assert cancel.nnz == other.nnz == 4


def test_test_room_meshes_with_the_cloud_cut_out(air: PhysicsConstants) -> None:
    room = read_rhino_room(TEST_ROOM, 10**8, _IMPORT.coplanar_angle_deg, _IMPORT.weld_m)
    mesh = generate_room_shell_mesh(room, weld_m=WELD_M, max_frequency_hz=120.0, elements_per_wavelength=6,
                                    sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    cloud = sum(signed_volume(solid.triangles) for solid in room.solids)
    assert mesh.volume_m3() == pytest.approx(-signed_volume(room.shell) - cloud, rel=1e-9)
    shell_layers = {t.layer for t in room.shell} | {t.layer for s in room.solids for t in s.triangles}
    assert set(mesh.layer_names) == shell_layers
    for name in mesh.layer_names:
        source = [t for t in (*room.shell, *(t for s in room.solids for t in s.triangles)) if t.layer == name]
        area = sum(np.linalg.norm(np.cross(np.subtract(t.b, t.a), np.subtract(t.c, t.a))) / 2 for t in source)
        assert mesh.layer_area_m2(name) == pytest.approx(area, rel=1e-9)
    assert np.all(np.linalg.det(mesh.nodes[mesh.tetrahedra][:, 1:] - mesh.nodes[mesh.tetrahedra][:, :1]) > 0)


def test_missing_layer_impedance_and_source_inside_the_cloud_are_refused(air: PhysicsConstants) -> None:
    shell = box(0, 0, 0, *LENGTHS, "Wall", inward=True)
    cloud = Solid("cloud", box(1, 1, 2.0, 3, 3, 2.3, "Cloud", inward=False))
    mesh = generate_room_shell_mesh(RoomShell("m", shell, (cloud,), (), ()), weld_m=WELD_M,
                                    max_frequency_hz=80.0, elements_per_wavelength=6,
                                    sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    operators = assemble_shell_operators(mesh)
    def solve(impedances: dict[str, float | None], source: tuple[float, float, float]) -> None:
        solve_shell_responses(operators, layer_impedances=impedances, source=source, receivers=[(4.0, 3.0, 1.0)],
                              frequencies_hz=[40.0], density_kg_m3=air.air_density_kg_m3,
                              sound_speed_m_s=air.sound_speed_m_s)

    with pytest.raises(ValueError, match="Cloud"):
        solve({"Wall": None}, (1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        solve({"Wall": None, "Cloud": None}, (2.0, 2.0, 2.15))

def _subdivide(triangles: tuple[LayerTriangle, ...], n: int) -> tuple[LayerTriangle, ...]:
    """每個三角形用重心座標格切成 n² 個小三角形；共用的邊切法一樣，所以還是封閉的。"""
    result = []
    for t in triangles:
        a, b, c = (np.array(p) for p in (t.a, t.b, t.c))
        def at(i: int, j: int, a: NDArray[np.float64] = a, b: NDArray[np.float64] = b,
               c: NDArray[np.float64] = c) -> tuple[float, float, float]:
            p = a + (b - a) * i / n + (c - a) * j / n
            return float(p[0]), float(p[1]), float(p[2])
        for i in range(n):
            for j in range(n - i):
                result.append(LayerTriangle(t.layer, at(i, j), at(i + 1, j), at(i, j + 1)))
                if i + j < n - 1:
                    result.append(LayerTriangle(t.layer, at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)))
    return tuple(result)


def _shrink(triangles: tuple[LayerTriangle, ...], amount: float) -> tuple[LayerTriangle, ...]:
    """每個三角形的角往自己的中心挪 ``amount``：相鄰三角形之間留一條比焊點距離窄的縫。"""
    result = []
    for t in triangles:
        center = np.mean([t.a, t.b, t.c], axis=0)
        a, b, c = (np.add(p, amount * (center - p) / np.linalg.norm(center - p)) for p in (t.a, t.b, t.c))
        result.append(LayerTriangle(t.layer, (float(a[0]), float(a[1]), float(a[2])),
                                    (float(b[0]), float(b[1]), float(b[2])), (float(c[0]), float(c[1]), float(c[2]))))
    return tuple(result)


def _move(triangles: tuple[LayerTriangle, ...], degrees: float,
          offset: tuple[float, float, float]) -> tuple[LayerTriangle, ...]:
    """繞 z 軸轉 ``degrees`` 再平移 ``offset``（模擬測量座標裡沒對齊座標軸的房）。"""
    angle = math.radians(degrees)
    def place(p: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = p
        return (offset[0] + x * math.cos(angle) - y * math.sin(angle),
                offset[1] + x * math.sin(angle) + y * math.cos(angle), offset[2] + z)
    return tuple(LayerTriangle(t.layer, place(t.a), place(t.b), place(t.c)) for t in triangles)


@pytest.mark.parametrize("degrees, offset", [(0.0, (0.0, 0.0, 0.0)), (37.0, (1.0e6, -2.0e6, 50.0))])
def test_seams_narrower_than_the_weld_still_mesh(air: PhysicsConstants, degrees: float,
                                                 offset: tuple[float, float, float]) -> None:
    """面切成 144 塊、每個小三角形往中心縮 0.4 個焊點距離：焊完是封閉的合法房，體積核對不能把它擋掉；
    第二組再轉 37° 放到一百萬公尺外，遠座標也不能被浮點誤差誤擋。

    沒焊點的原始三角形之間有縫，拿它算應有體積會差出「縫的面積 × 房間尺寸」，比焊點距離 × 邊界面積還大。
    """
    def prepare(triangles: tuple[LayerTriangle, ...]) -> tuple[LayerTriangle, ...]:
        return _move(_shrink(_subdivide(triangles, 12), 0.4 * WELD_M), degrees, offset)

    shell = prepare(box(0, 0, 0, *LENGTHS, "Wall", inward=True))
    cloud = Solid("cloud", prepare(box(1, 1, 2.0, 3, 3, 2.3, "Cloud", inward=False)))
    area = 2 * (5 * 4 + 5 * 3 + 4 * 3) + 2 * (2 * 2 + 2 * 0.3 * 2)
    exact = math.prod(LENGTHS) - 2.0 * 2.0 * 0.3
    # 這組縫大到用沒焊點的三角形核對體積就會誤擋（考卷要能抓到那個錯）。
    unwelded = -signed_volume(shell) - signed_volume(cloud.triangles)
    assert abs(unwelded - exact) > WELD_M * area
    mesh = generate_room_shell_mesh(RoomShell("m", shell, (cloud,), (), ()), weld_m=WELD_M, max_frequency_hz=80.0,
                                    elements_per_wavelength=6, sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    local = mesh.nodes - mesh.nodes.min(axis=0)
    volume = float(np.linalg.det(local[mesh.tetrahedra][:, 1:] - local[mesh.tetrahedra][:, :1]).sum() / 6.0)
    # 焊點只把頂點挪到代表點，體積最多差「焊點距離 × 邊界面積」。
    assert volume == pytest.approx(exact, abs=WELD_M * area)
    corners = np.array([c for t in shell for c in (t.a, t.b, t.c)])
    np.testing.assert_allclose(mesh.nodes.min(axis=0), corners.min(axis=0), rtol=0, atol=WELD_M)
    np.testing.assert_allclose(mesh.nodes.max(axis=0), corners.max(axis=0), rtol=0, atol=WELD_M)


def test_a_large_room_far_from_the_origin_and_turned_still_meshes(air: PhysicsConstants) -> None:
    """50×40×30 m 的房轉 37° 放到一百萬公尺外：座標本身只準到 1e-10 m，不先搬回原點附近切，
    五萬個四面體的體積捨入就會超過「四面體數 × 焊點距離³」而誤擋一間合法的房。"""
    shell = _move(box(0, 0, 0, 50.0, 40.0, 30.0, "Wall", inward=True), 37.0, (1.0e6, 1.0e6, 0.0))
    mesh = generate_room_shell_mesh(RoomShell("m", shell, (), (), ()), weld_m=WELD_M, max_frequency_hz=20.0,
                                    elements_per_wavelength=6, sound_speed_m_s=air.sound_speed_m_s, random_seed=1)
    assert mesh.volume_m3() == pytest.approx(50.0 * 40.0 * 30.0, rel=1e-9)
    corners = np.array([c for t in shell for c in (t.a, t.b, t.c)])
    np.testing.assert_allclose(mesh.nodes.min(axis=0), corners.min(axis=0), rtol=0, atol=WELD_M)
    np.testing.assert_allclose(mesh.nodes.max(axis=0), corners.max(axis=0), rtol=0, atol=WELD_M)


def test_nested_solids_are_refused_instead_of_meshing_nothing(air: PhysicsConstants) -> None:
    """造型套在造型裡：gmsh 可能安靜切出零個四面體，切完核對空氣體積要擋下來。"""
    shell = box(0, 0, 0, 5.0, 5.0, 5.0, "Wall", inward=True)
    outer = Solid("outer", box(1, 1, 1, 4, 4, 4, "Outer", inward=False))
    inner = Solid("inner", box(2, 2, 2, 3, 3, 3, "Inner", inward=False))
    with pytest.raises(ValueError, match="空氣體積"):
        generate_room_shell_mesh(RoomShell("m", shell, (outer, inner), (), ()), weld_m=WELD_M,
                                 max_frequency_hz=80.0, elements_per_wavelength=6,
                                 sound_speed_m_s=air.sound_speed_m_s, random_seed=1)


# ---- 貼材佔真的厚度（#2167）---------------------------------------------------------------------------------------


def _lined(corner: CornerCut, depths_m: dict[str, tuple[float, ...]]) -> room_shell_mesh.LinedRoomMesh:
    """2.0×1.5×1.2 m、前左角照 ``corner`` 切的平面房貼上 ``depths_m``，用粗網格（只看幾何）。"""
    none = CornerCut(0.0, 0.0)
    plan = PlanWalls(2.0, 1.5, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (corner, none, none, none))
    shell = plan.room_shell(1.2, PlanLimits(0.3, 1e-9), frame=PlanFrame("x0", Room(2.0, 1.5, 1.2)))
    return room_shell_mesh.generate_lined_room_mesh(
        shell, depths_m=depths_m, weld_m=WELD_M, max_frequency_hz=120.0, elements_per_wavelength=6,
        sound_speed_m_s=343.0, random_seed=1)


def _domain_volumes(mesh: room_shell_mesh.LinedRoomMesh) -> dict[tuple[str, int], float]:
    corners = mesh.mesh.nodes[mesh.mesh.tetrahedra]
    volumes = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    assert volumes.min() > 0.0
    return {(domain.layer, domain.index): float(volumes[mesh.tetrahedron_domain == index].sum())
            for index, domain in enumerate(mesh.domains)}


@pytest.mark.parametrize("front, left, owner", [(0.10, 0.20, "left"), (0.20, 0.10, "front"), (0.15, 0.15, "front")])
def test_thicker_lining_owns_the_corner_and_ties_go_by_name(front: float, left: float, owner: str) -> None:
    """前牆與左牆的貼材在牆角重疊：較厚的佔走整條角柱，一樣厚照牆名順序（front 在 left 前面）；另一塊剛好少掉那一條。
    前牆那塊分兩層（空腔、棉），每一層各讓各的。整間房的體積不變：貼材長在房間裡，不是房間外。"""
    mesh = _lined(CornerCut(0.0, 0.0), {"front": (0.04, front), "left": (left,)})
    found = _domain_volumes(mesh)
    front_width = 1.5 - (left if owner == "left" else 0.0)
    left_length = 2.0 - (front if owner == "front" else 0.0)
    assert found == pytest.approx({("front", 0): 0.04 * front_width * 1.2, ("front", 1): (front - 0.04) * front_width * 1.2,
                                   ("left", 0): left * left_length * 1.2}, rel=1e-9)
    assert mesh.mesh.volume_m3() == pytest.approx(2.0 * 1.5 * 1.2, rel=1e-12)
    loser = "front" if owner == "left" else "left"
    covered = f"{loser}@{owner}"
    assert {name for name in mesh.mesh.layer_names if "@" in name and name.split("@")[0] in ("front", "left")} == {covered}
    assert mesh.mesh.layer_area_m2(covered) == pytest.approx((left if owner == "left" else front) * 1.2, rel=1e-9)


def test_lining_on_a_slanted_wall_grows_along_its_own_normal() -> None:
    """45° 斜牆貼 5 公分空腔加 7 公分棉：每一層沿斜牆自己的法線長，離斜牆多深到多深剛好是材料寫的，不是照外框的牆。"""
    mesh = _lined(CornerCut(0.6, 0.6), {"front_left": (0.05, 0.12)})
    normal = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    assert {domain.index: (domain.start_m, domain.end_m) for domain in mesh.domains} == {0: (0.0, 0.05), 1: (0.05, 0.12)}
    for index, domain in enumerate(mesh.domains):
        np.testing.assert_allclose(domain.normal, normal, rtol=0, atol=1e-12)
        nodes = mesh.mesh.nodes[mesh.mesh.tetrahedra[mesh.tetrahedron_domain == index]].reshape(-1, 3)
        depth = (nodes - np.array([0.6, 0.0, 0.0])) @ normal
        assert (depth.min(), depth.max()) == pytest.approx((domain.start_m, domain.end_m), abs=1e-9)
    width = 0.6 * math.sqrt(2.0)
    assert _domain_volumes(mesh) == pytest.approx({("front_left", 0): 0.05 * width * 1.2,
                                                   ("front_left", 1): 0.07 * width * 1.2}, rel=1e-9)


@pytest.mark.parametrize("inset", [0.02, 0.002, 0.0002])
def test_a_barely_slanted_side_wall_leaves_no_hairline_gap(inset: float) -> None:
    """側牆只歪 2 公分到 0.2 公釐的房間，前後左右都貼：貼材貼到隔壁牆為止，不留施工做不出來的楔形縫，網格切得出來。
    左後角的牆角比直角大：後牆的貼材較厚、佔走牆角，左牆離後牆不到貼材厚的那一條全被它蓋住，沒有一片碰到空氣或左牆的貼材。"""
    plan = PlanWalls(2.0, 1.5, SideWall(0.0, inset), SideWall(inset, 0.0), (CornerCut(0.0, 0.0),) * 4)
    shell = plan.room_shell(1.2, PlanLimits(0.3, 1e-9), frame=PlanFrame("x0", Room(2.0, 1.5, 1.2)))
    mesh = room_shell_mesh.generate_lined_room_mesh(
        shell, depths_m={"front": (0.15,), "back": (0.15,), "left": (0.1,), "right": (0.1,)}, weld_m=WELD_M,
        max_frequency_hz=120.0, elements_per_wavelength=6, sound_speed_m_s=343.0, random_seed=1)
    assert mesh.mesh.volume_m3() == pytest.approx(2.0 * (1.5 - inset) * 1.2, rel=1e-9)
    length = math.hypot(2.0, inset)
    for side in ("left", "right"):
        assert mesh.mesh.layer_area_m2(f"{side}@front") == pytest.approx(0.15 * 1.2 * length / 2.0, rel=1e-6)
        assert mesh.mesh.layer_area_m2(f"{side}@back") == pytest.approx(0.15 * 1.2 * length / 2.0, rel=1e-6)


@pytest.mark.parametrize(("offset_m", "filled"), [(-1e-6, True), (0.0, True), (1e-6, False)])
def test_mirrored_corners_close_the_same_gap(offset_m: float, filled: bool) -> None:
    """左右對稱的兩個牆角，縫一樣寬就一起補或一起留：剛好 1 公分算補，多 1 微米就留；點位檢查左右也要一樣。"""
    for length, thick, width in ((2.0, 0.1, 1.5), (2.0, 0.2, 1.5), (3.0, 0.15, 2.0), (2.0, 0.25, 1.5), (2.0, 0.1, 1.6),
                                 (2.0, 0.1, 2.0), (2.0, 0.1, 2.4), (4.0, 0.2, 3.0)):
        inset = (0.01 + offset_m) * length / thick
        slanted, straight = SideWall(0.0, inset), SideWall(0.0, 0.0)
        for left, right in ((slanted, straight), (straight, slanted), (slanted, slanted)):
            shell = PlanWalls(length, width, left, right, (CornerCut(0.0, 0.0),) * 4).room_shell(
                1.2, PlanLimits(0.3, 1e-9), frame=PlanFrame("x0", Room(length, width, 1.2)))
            space = room_shell_mesh.lining_space(shell, {"back": (thick,)}, weld_m=WELD_M)
            deep = length - 0.72 * thick
            points = {"left": (deep, inset - 0.003, 0.5), "right": (deep, width - inset + 0.003, 0.5)}
            wedges = {name: point for name, point in points.items() if {"left": left, "right": right}[name] is slanted}
            hits = {name for name, _ in room_shell_mesh.points_in_linings(space, wedges, tol_m=WELD_M)}
            assert hits == (set(wedges) if filled else set()), (length, thick, width, len(wedges))


def test_a_symmetric_room_with_exact_gaps_is_lined_symmetrically() -> None:
    """兩側都剛好 1 公分的縫：後牆 10 公分的棉左右都貼到側牆，體積照手算、兩邊各半。"""
    shell = PlanWalls(2.0, 1.5, SideWall(0.0, 0.2), SideWall(0.0, 0.2), (CornerCut(0.0, 0.0),) * 4).room_shell(
        1.2, PlanLimits(0.3, 1e-9), frame=PlanFrame("x0", Room(2.0, 1.5, 1.2)))
    mesh = room_shell_mesh.generate_lined_room_mesh(
        shell, depths_m={"back": (0.1,)}, weld_m=WELD_M, max_frequency_hz=120.0, elements_per_wavelength=6,
        sound_speed_m_s=343.0, random_seed=1)
    assert _domain_volumes(mesh) == pytest.approx({("back", 0): 0.1 * (1.1 + 0.01) * 1.2}, rel=1e-9)
    assert mesh.mesh.layer_area_m2("left@back") == pytest.approx(mesh.mesh.layer_area_m2("right@back"), rel=1e-9)


def test_an_undeclared_fabric_depth_is_refused() -> None:
    """要一片布的介面，深度不是那塊貼材任何一層的外緣，或根本沒有那塊貼材：停下來，不當成被蓋住。"""
    mesh = _lined(CornerCut(0.0, 0.0), {"front": (0.05, 0.12)})
    for wrong in ({"front": (0.06,)}, {"left": (0.05,)}):
        with pytest.raises(ValueError, match="沒有一層的外緣剛好離牆"):
            room_shell_mesh.lining_interfaces(mesh, wrong)


def test_every_wall_of_a_cut_corner_room_can_be_carved() -> None:
    """四角都切、十面都貼厚度不同的板類構造：八塊兩兩相接，挖掉之後網格照樣切得出來。"""
    plan = PlanWalls(4.0, 3.0, SideWall(0.0, 0.0), SideWall(0.0, 0.0), (CornerCut(0.7, 0.7),) * 4)
    depths = {"front": 0.12, "left": 0.1, "right": 0.1, "back": 0.15, "ceiling": 0.08, "floor": 0.03,
              "front_left": 0.1, "front_right": 0.05, "back_left": 0.2, "back_right": 0.12}
    shell = plan.room_shell(2.4, PlanLimits(0.3, 1e-9), frame=PlanFrame("x0", Room(4.0, 3.0, 2.4)))
    mesh = room_shell_mesh.generate_lined_room_mesh(
        shell, depths_m={name: (depth,) for name, depth in depths.items()}, weld_m=WELD_M, max_frequency_hz=120.0,
        elements_per_wavelength=6, sound_speed_m_s=343.0, random_seed=1, carved=set(depths))
    # 十塊全部挖掉：網格裡只剩房間空氣，每一面的前表面都還在，側邊歸到硬的那一片。
    assert mesh.domains == () and set(mesh.tetrahedron_domain.tolist()) == {-1}
    assert set(depths) <= set(mesh.mesh.layer_names) <= set(depths) | {room_shell_mesh.HARD_SIDE_LAYER}
    solid = 0.0
    for name, depth in depths.items():
        # 不重疊的那一份體積至少是前表面面積 × 厚度（角落讓出去或佔到的另計）
        solid += mesh.mesh.layer_area_m2(name) * depth
    whole = (4.0 * 3.0 - 4 * 0.7 * 0.7 / 2.0) * 2.4
    assert mesh.mesh.volume_m3() < whole - solid


def test_a_sliver_thin_enough_to_flatten_tetrahedra_is_refused() -> None:
    """兩塊貼材只差 0.05 公釐沒對齊，夾出一片很扁的四面體：停下來講是哪裡，不拿去算。"""
    with pytest.raises(ValueError, match="網格品質不夠"):
        _lined(CornerCut(0.0, 0.0), {"front": (0.1, 0.10005)})


@pytest.fixture(scope="module")
def lining(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    """物理對照全部在同一支子行程量一次。"""
    return _plan_lining_probe.measure(tmp_path_factory.mktemp("lining"), *PHYSICS_LIMITS, "points_inside_lining_are_refused",
                                      "cavity_step_moves_the_energy_the_same_way", "fabric_patches_under_a_thicker_lining",
                                      "porous_models_that_create_energy_are_refused")


# 題名 → 整組最大差 ÷ 整組最大聲壓的上限。
PHYSICS_LIMITS = {
    "air_equals_bare_wall": 0.02, "layered_wall_takes_no_room": 0.02, "full_wall_absorber_matches_exact": 0.02,
    "absorber_over_cavity_matches_exact": 0.02, "cavity_equals_longer_room": 0.02, "piston_equals_smaller_room": 0.02,
    "slanted_piston_equals_carved_room": 0.02, "piston_beside_absorber_equals_smaller_room": 0.02,
    "meeting_pistons_equal_carved_room": 0.02,
}


@pytest.mark.parametrize("name", PHYSICS_LIMITS)
def test_lining_volume_matches_an_independent_answer(lining: dict[str, dict[str, object]], name: str) -> None:
    """貼材佔真的厚度之後要對上的獨立答案，每一題的做法寫在 ``_plan_lining_probe`` 同名函式。"""
    assert "error" not in lining[name], lining[name]
    assert cast(float, lining[name]["relative"]) < PHYSICS_LIMITS[name]
    if "pointwise" in lining[name]:
        _plan_lining_probe.assert_pointwise(lining[name])


@pytest.mark.parametrize("name", ["full_wall_absorber_matches_exact", "absorber_over_cavity_matches_exact"])
def test_lined_box_resonances_match_the_exact_solution(lining: dict[str, dict[str, object]], name: str) -> None:
    """整面貼滿的長方盒，共振頻率（垂直打貼材的與沿貼材掠過的都在裡面）一個不少地對上解析解。"""
    assert "error" not in lining[name], lining[name]
    peaks, exact = cast(list[float], lining[name]["peaks"]), cast(list[float], lining[name]["exact_peaks"])
    assert len(exact) >= 3 and peaks == pytest.approx(exact, rel=5e-3)


def test_speakers_and_seats_inside_a_lining_are_refused(lining: dict[str, dict[str, object]]) -> None:
    """喇叭或座位落在貼材厚度裡就停、點名是哪一支與哪面牆；貼材外 1 公分照算。"""
    found = lining["points_inside_lining_are_refused"]
    assert "座位 seat" in str(found["seat"]) and "front" in str(found["seat"])
    assert "喇叭 main" in str(found["speaker"]) and "front" in str(found["speaker"])
    assert found["outside"] == ""
    assert found["before_meshing"] == found["seat"]


def test_the_finished_mesh_alone_also_refuses_points_inside_a_lining(lining: dict[str, dict[str, object]]) -> None:
    """切網格之前那道檢查關掉，切好的網格自己也要擋：棉裡的點說得出是哪塊貼材，挖掉的貼材裡的點不在任何四面體裡。"""
    found = lining["points_inside_lining_are_refused"]
    assert (found["mesh_seat"], found["mesh_speaker"], found["mesh_outside"]) == (found["seat"], found["speaker"], "")
    assert "不在低頻網格裡" in str(found["mesh_carved_seat"]) and "座位 seat" in str(found["mesh_carved_seat"])
    assert "不在低頻網格裡" in str(found["mesh_carved_speaker"]) and "喇叭 main" in str(found["mesh_carved_speaker"])


def test_fabric_buried_under_a_thicker_lining_disappears_with_it(lining: dict[str, dict[str, object]]) -> None:
    """靠角落的包布棉整條被較厚的貼材蓋住：照算，答案跟沒有那片布一樣；只蓋掉一段的，剩下的布剛好是露出來那一段。"""
    found = lining["fabric_patches_under_a_thicker_lining"]
    assert set(found) == {f"{front} {width}" for front in ("panel", "cotton") for width in ("0.08", "0.12", "0.2")}, found
    for name, row in found.items():
        measured = cast(dict[str, float], row)
        if name.endswith("0.2"):
            assert measured["fabric_m2"] == pytest.approx(0.08 * 1.2, rel=1e-9) and measured["change"] > 1e-4, (name, found)
        else:
            assert (measured["fabric_m2"], measured["change"]) == (0.0, 0.0), (name, found)


def test_porous_models_that_create_energy_are_refused(lining: dict[str, dict[str, object]]) -> None:
    """三木模型在高流阻的低頻算出負耗散就停，點名第幾層、哪個模型、哪個頻率、該怎麼改；另外三種模型同流阻、三木中流阻、
    空腔與只問正常頻段的都放行，表面阻抗那一路不受影響。係數三個方向各自都要守。"""
    found = {name: str(text) for name, text in lining["porous_models_that_create_energy_are_refused"].items()}
    refused = {name for name, text in found.items() if text}
    assert refused == {"miki 72900", "room", "normal", "tangential", "mass"}, found
    for words in ("第 2 層", "Miki", "負耗散", "20–31 Hz", "72900", "Komatsu", "調整材料"):
        assert words in found["miki 72900"], (words, found)
    assert found["room"].startswith("x0：") and "Miki" in found["room"] and "在 20 Hz 的 1 個頻點" in found["room"], found


def test_pistons_meeting_at_a_slanted_wall_expose_exactly_the_uncovered_faces(lining: dict[str, dict[str, object]]) -> None:
    """前牆與斜牆的活塞相接：兩面真正套到阻抗的面積照手算（各少掉頂在對方身上的 0.05 m），沒有一片三角形跨過交線。"""
    found = lining["meeting_pistons_equal_carved_room"]
    assert "error" not in found, found
    for name, area in (("front", 0.86 * 1.12), ("front_left", 0.55 * 1.12)):
        face = cast(dict[str, float], found[name])
        assert face["area_m2"] == pytest.approx(area, rel=1e-9) and face["nearest_m"] == pytest.approx(0.05, abs=1e-9), name


def test_moving_the_cavity_moves_the_energy_the_same_way_as_the_exact_solution(lining: dict[str, dict[str, object]]) -> None:
    found = lining["cavity_step_moves_the_energy_the_same_way"]
    count = len(_plan_lining_probe.FABRIC_AXIS)
    assert found == {"10": [True] * count, "5": [True] * count}


# ---- 每頻填值改成整個零件一次寫入（#2238）---------------------------------------------------------------------------


class _CellByCellPattern:
    """#2238 之前的 ``_Pattern``（提交 2f1bd5a06），逐字留下來當答案：每一格用 ``np.add.at`` 累加。"""

    def __init__(self, stiffness: csr_matrix[np.float64], mass: csr_matrix[np.float64],
                 layer_mass: Mapping[str, csr_matrix[np.float64]], media: Sequence[RegionOperators] = ()) -> None:
        union = abs(stiffness) + abs(mass)
        for name in sorted(layer_mass):
            union = union + abs(layer_mass[name])
        for medium in media:
            for part in (medium.stiffness, medium.mass):
                union = union + abs(part)
        union = fem_shell._csr(union)
        self.indices = np.array(union.indices, dtype=np.int32, order="C")
        self.indptr = np.array(union.indptr, dtype=np.int32, order="C")
        self.shape = union.shape
        position = csr_matrix((np.arange(1, union.nnz + 1, dtype=np.float64), union.indices, union.indptr),
                              shape=union.shape)

        def slots(matrix: csr_matrix[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
            coo = matrix.tocoo()
            if not coo.nnz:
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
            where = np.asarray(position[coo.row, coo.col], dtype=np.float64).ravel().astype(np.int64) - 1
            return where, np.asarray(coo.data, dtype=np.float64)

        self.stiffness = slots(stiffness)
        self.mass = slots(mass)
        self.layers = {name: slots(layer_mass[name]) for name in sorted(layer_mass)}
        self.media = [(slots(medium.stiffness), slots(medium.mass)) for medium in media]

    def system(self, impedances: Mapping[str, complex | None], frequency_hz: float,
               density_kg_m3: float, sound_speed_m_s: float,
               shifts: Sequence[tuple[complex, complex]] = ()) -> csr_matrix[np.complex128]:
        omega = 2.0 * math.pi * frequency_hz
        data = np.zeros(len(self.indices), dtype=np.complex128)
        np.add.at(data, self.stiffness[0], self.stiffness[1])
        np.add.at(data, self.mass[0], -((omega / sound_speed_m_s) ** 2) * self.mass[1])
        for name, (where, values) in self.layers.items():
            z = impedances[name]
            if z is not None:
                np.add.at(data, where, (1j * omega * density_kg_m3 / z) * values)
        for (stiffness, inertia), (a, m) in zip(self.media, shifts, strict=True):
            np.add.at(data, stiffness[0], a * stiffness[1])
            np.add.at(data, inertia[0], -((omega / sound_speed_m_s) ** 2) * m * inertia[1])
        return csr_matrix((data, self.indices.copy(), self.indptr.copy()), shape=self.shape)


def _assert_same_bits(actual: csr_matrix[np.complex128], expected: csr_matrix[np.complex128]) -> None:
    """非零位置一樣，數值連零的正負號都逐位一樣。"""
    assert actual.shape == expected.shape
    assert np.array_equal(actual.indptr, expected.indptr) and np.array_equal(actual.indices, expected.indices)
    assert np.array_equal(actual.data.view(np.uint64), expected.data.view(np.uint64))


FEM_AXIS = low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH_48)[0]


def _scene(name: str, air: PhysicsConstants) -> tuple[ShellOperators, tuple[RegionOperators, ...], dict[str, complex | None]]:
    """三類切角房的矩陣零件：六面同一個吸音的空殼、有硬牆也有各自阻抗的真牆、斜牆與前牆貼棉再蓋一片布。"""
    if name == "empty shell":
        mesh = _lined(CornerCut(0.6, 0.6), {}).mesh
        return assemble_shell_operators(mesh), (), {layer: complex(1900.0) for layer in mesh.layer_names}
    if name == "real walls":
        mesh = _lined(CornerCut(0.6, 0.6), {}).mesh
        walls: dict[str, complex | None] = {layer: 700.0 + 130.0 * k - 90.0j * k for k, layer in enumerate(mesh.layer_names)}
        return assemble_shell_operators(mesh), (), walls | {"floor": None, "front_left": None}
    volume = _lined(CornerCut(0.6, 0.6), {"front_left": (0.05, 0.12), "front": (0.1,)})
    sheets = {"cloth": room_shell_mesh.lining_interfaces(volume, {"front_left": (0.05,)})["front_left", 0]}
    cloth = 35.0 + 11.0j
    operators = with_sheets(assemble_shell_operators(volume.mesh), volume, sheets, {"cloth": [cloth]})
    factors = np.linspace(0.1, 0.9, len(FEM_AXIS))
    regions = tuple(assemble_region(operators, MediumRegion(
        np.flatnonzero(volume.tetrahedron_domain == index), tuple(complex(0.3 + f, 0.7 * f) for f in factors),
        tuple(complex(1.1 + f, -0.3 * f) for f in factors))) for index in range(1, len(volume.domains)))
    lined: dict[str, complex | None] = {layer: 900.0 - 40.0j * k for k, layer in enumerate(operators.layer_mass)}
    return operators, regions, lined | {"cloth": cloth, "floor": None}


@pytest.mark.parametrize("name", ["empty shell", "real walls", "lined with cloth"])
def test_every_frequency_matches_the_cell_by_cell_sum_bit_for_bit(air: PhysicsConstants, name: str) -> None:
    """三類房在搜尋用的整條低頻軸上，每一頻的系統矩陣都跟逐格累加逐位相同。"""
    operators, media, impedances = _scene(name, air)
    assert (operators.split is not None, len(media) >= 2) == ((True, True) if name == "lined with cloth" else (False, False))
    parts = (operators.stiffness, operators.mass, operators.layer_mass, media)
    actual, expected = _Pattern(*parts), _CellByCellPattern(*parts)
    for index, frequency in enumerate(FEM_AXIS):
        at = (impedances, frequency, air.air_density_kg_m3, air.sound_speed_m_s, [medium.shifts(index) for medium in media])
        _assert_same_bits(actual.system(*at), expected.system(*at))


def _cells(size: int, *cells: tuple[int, int, float]) -> csr_matrix[np.float64]:
    """照給的次序存進同一列（同一格可以存好幾筆、可以存零、欄不必排好）：不經過會自動合併的建構方式；位置是 32 位元整數。"""
    ordered = sorted(cells, key=lambda cell: cell[0])
    starts = np.cumsum(np.bincount([row + 1 for row, _, _ in ordered], minlength=size + 1)).astype(np.int32)
    return csr_matrix((np.array([value for _, _, value in ordered], dtype=np.float64),
                       np.array([column for _, column, _ in ordered], dtype=np.int32), starts), shape=(size, size))


Parts = tuple[csr_matrix[np.float64], csr_matrix[np.float64], dict[str, csr_matrix[np.float64]], tuple[RegionOperators, ...]]
# 每一種零件都存、可是沒有一個零件真的有值的格：零、負零、相加剛好是零的兩對；(5, 5) 排在所有有值的格後面。
HOLES = ((0, 3, 0.0), (1, 3, -0.0), (2, 0, 0.3), (2, 0, -0.3), (3, 0, 0.0), (5, 5, 0.4), (5, 5, -0.4))


def _messy_parts() -> Parts:
    """剛度、質量、圖層、介質的剛度與質量各有沒合併的重複格、沒排好的欄與 ``HOLES`` 那些零，也各有至少一格是別種零件沒有的。"""
    region = MediumRegion(np.zeros(0, dtype=np.int64), (1.3 + 0.7j,), (0.9 - 0.2j,))
    return (
        _cells(6, (0, 1, 0.1), (0, 0, 1 / 3), (0, 1, 0.7), (0, 1, 1e-17), (1, 1, 2.1), (2, 2, 0.3), (3, 3, 1.7), (3, 3, 0.1), *HOLES),
        _cells(6, (4, 1, 0.2), (0, 0, 0.1), (0, 0, 0.2), (0, 0, 0.7), (1, 1, 0.3), (2, 2, 0.6), (3, 3, 0.1), (3, 3, 0.2), *HOLES),
        {"b": _cells(6, (1, 2, 0.1), (1, 1, 0.3), (1, 2, 0.2), *HOLES), "a": _cells(6, (1, 2, 0.7), (1, 2, 0.1), *HOLES), "none": _cells(6)},
        (RegionOperators(region, _cells(6, (3, 3, 0.1), (3, 2, 0.4), (3, 3, 0.2), *HOLES),
                         _cells(6, (3, 3, 0.3), (3, 3, 0.6), (4, 0, 0.25), (4, 0, 0.1), *HOLES)),
         RegionOperators(region, _cells(6), _cells(6))))


def _stored_bytes(parts: Parts) -> dict[str, tuple[bytes, bytes, bytes]]:
    """每個輸入矩陣此刻存著的數值與兩個位置陣列，逐位元組。"""
    stiffness, mass, layers, media = parts
    named = {"stiffness": stiffness, "mass": mass, **{f"layer {name}": matrix for name, matrix in layers.items()}}
    for index, medium in enumerate(media):
        named |= {f"medium {index} stiffness": medium.stiffness, f"medium {index} mass": medium.mass}
    return {name: (matrix.data.tobytes(), matrix.indices.tobytes(), matrix.indptr.tobytes()) for name, matrix in named.items()}


def test_unmerged_repeated_cells_and_stored_zeros_match_the_cell_by_cell_sum() -> None:
    """五種零件裡同一格存了好幾筆、或存了別人都沒有的零：結果照舊逐位等於逐格累加，也不動到呼叫端的任何一個矩陣。

    整個零件一次寫入時，同一個位置出現兩次只留最後一筆；先證明這組輸入真的會因此算錯，免得考卷咬不到。"""
    parts = _messy_parts()
    before, stiffness = _stored_bytes(parts), parts[0]
    # 兩邊各拿一份新的輸入：舊寫法的 abs() 會把呼叫端的矩陣就地合併，共用同一份就看不出沒合併的下場。
    actual, expected = _Pattern(*parts), _CellByCellPattern(*_messy_parts())
    assert _stored_bytes(parts) == before
    for frequency in (31.7, 63.3, 117.9):
        for walls in ({"a": 410.0 - 77j, "b": 930.0 + 13j, "none": 500.0 + 0j}, {"a": None, "b": 610.0 + 0j, "none": None}):
            at = (walls, frequency, 1.2, 343.0, [(0.3 + 0.7j, -0.1 - 0.2j), (0.2 + 0j, 0.1 + 0j)])
            _assert_same_bits(actual.system(*at), expected.system(*at))
    assert _stored_bytes(parts) == before
    naive, stored = np.zeros((6, 6)), stiffness.tocoo()
    naive[stored.row, stored.col] += stored.data
    assert naive[0, 1] == 1e-17 and actual.system({"a": None, "b": None, "none": None}, 1e-9, 1.2, 343.0,
                                                  [(0j, 0j), (0j, 0j)]).toarray()[0, 1].real == pytest.approx(0.8)


def test_a_room_too_large_for_32_bit_cell_numbers_keeps_every_cell_in_place() -> None:
    """十萬多個自由度的房（112 m³ 切角房的大小），「列 × 欄數 ＋ 欄」超過 32 位元整數：每一格照舊落在自己的位置。

    矩陣只有幾格，位置陣列跟真的房一樣是 32 位元整數；46,340 是平方還放得進 32 位元整數的最後一個大小。"""
    size, last = 105_568, 105_567
    assert size**2 > np.iinfo(np.int32).max
    stiffness = _cells(size, (0, 0, 0.1), (46_341, 46_341, 0.7), (last, 12, 1 / 3), (last, last, 2.1))
    mass = _cells(size, (0, 0, 0.3), (30_000, last, 0.9), (last, last, 0.7))
    wall = _cells(size, (46_341, 46_341, 0.2), (90_000, 5, 0.6))
    assert stiffness.indices.dtype == stiffness.indptr.dtype == np.int32
    at = ({"wall": 700.0 - 90j}, 63.3, 1.2, 343.0)
    actual = _Pattern(stiffness, mass, {"wall": wall}).system(*at)
    _assert_same_bits(actual, _CellByCellPattern(stiffness, mass, {"wall": wall}).system(*at))
    assert actual.nnz == 6 and np.all(actual.data != 0.0)


def test_changing_a_returned_system_leaves_the_next_one_alone() -> None:
    """求解器或呼叫端改了交回去的矩陣（數值與兩個位置陣列），下一頻照舊。"""
    pattern = _Pattern(*_messy_parts())
    at = ({"a": 410.0 - 77j, "b": None, "none": None}, 63.3, 1.2, 343.0, [(0.3 + 0.7j, -0.1 - 0.2j), (0j, 0j)])
    first, untouched = pattern.system(*at), _CellByCellPattern(*_messy_parts()).system(*at)
    first.data[:], first.indices[:], first.indptr[:] = 9.0, 0, 0
    _assert_same_bits(pattern.system(*at), untouched)


def test_too_many_cells_for_32_bit_indices_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """非零格數到了 PARDISO 32 位元索引的上限就停；少一格照算。上限換成小數字來考，真的矩陣裝不下。"""
    parts = _messy_parts()
    count = len(_Pattern(*parts).indices)
    limit = SimpleNamespace(max=count)
    monkeypatch.setattr(fem_shell, "np", SimpleNamespace(**{**vars(np), "iinfo": lambda _: limit}))
    with pytest.raises(ValueError, match="32 位元索引的上限"):
        _Pattern(*parts)
    limit.max = count + 1
    assert len(_Pattern(*parts).indices) == count
