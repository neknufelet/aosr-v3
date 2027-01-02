"""分區網格、P2 邊界與逐區阻抗；小房間避免增加雲端重算成本。"""
from __future__ import annotations

import hashlib
from dataclasses import replace
from functools import lru_cache
from typing import cast

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve
from skfem import MeshTet

from aosr.config.paths import config_path
from aosr.config.physics_constants import load_physics_constants
from aosr.config.precision_contracts import default_precision_contracts_path, load_precision_contracts
from aosr.geometry.shoebox import Point, Room, Wall, wall_grid_cell
from aosr.geometry.shoebox_mesh import MeshRectangle, ShoeboxMesh, checked_partitions, generate_shoebox_mesh
from aosr.physics import fem_helmholtz as fem
from aosr.geometry import report_surfaces
from aosr.physics.fem_reduced import mesh_hash
from aosr.materials.construction_models import ConstantImpedance
from tests.engine import _box_lining_probe, _plan_lining_probe


ROOM = Room(3.0, 2.0, 1.5)
PHYSICS = load_physics_constants(config_path("physics_constants.toml"))
# 起點 c5817bcdf62402e36cd5f8d3d521e6fb0ab50ffd，2026-11-04 在乾淨樹實量。
CONTROL = {
    "nodes": "042039f693bcd800d617dbad6aa93f578a67f195e4be2c16c9842ea270a607ee",
    "tetrahedra": "80d02746eeb9daa85ce5e4263dda2c93074353f69487a8a64967ef30cac36453",
    "boundary_triangles": "7adeb85648b969a4cdb6c01b7afcb050e18fde13269d8f94d7f1b9ac99e5adc3",
    "boundary_wall_indices": "9102264066118e4c2cd48288eb0b06dd4f29666743efe99177858ca59869709f",
}
OPERATOR_CONTROL = {
    "stiffness": "1ccbbe41228c0866414ec4095c4c09f22b5ebeebf7528222c0afe48a045cc00d",
    "mass": "802a61902044048800efb2a652b3c7eefee0412df1e908c84eef1d7dd30536ba",
    "floor": "4fb3c0263202a51cf268b887ae8b0f63553e5014f65af6fe7c8838d433f22a24",
    "ceiling": "a72456a43605f7fae40cf23a5f63c664a11f5b8509cf946e832a52181788f613",
    "x0": "1a1453a11d76a7081ebf0b5753c991579f5c4a09bfb5cc3e2ccead0ecacf15ed",
    "xL": "e30e4e267a287300cdfdad208dbd102363a53a28842b5d204a1552c1507b52a9",
    "y0": "4fef4e7dd9016ff2fe19878a96d0f6bf41be1c2a219837297886d2ae581b0509",
    "yL": "d124b0b37ba6b37120615b26895fc33fe35a5127fc1dabc3a5abe82597544f62",
}


def _partitions() -> dict[Wall, tuple[MeshRectangle, ...]]:
    result = {}
    for wall in Wall.all():
        u_axis, v_axis = [axis for axis in range(3) if axis != wall.axis()]
        width, height = ROOM.length(u_axis), ROOM.length(v_axis)
        # 不對稱：u 三等分的第一條線、v 二等分；六面都考，避免側牆軸向漏驗。
        us, vs = (0.0, width / 3.0, width), (0.0, height / 2.0, height)
        result[wall] = tuple((f"r{row}c{col}", (us[col], us[col + 1]), (vs[row], vs[row + 1]))
                             for row in range(2) for col in range(2))
    return result


@lru_cache(maxsize=2)
def _mesh(zoned: bool) -> ShoeboxMesh:
    return generate_shoebox_mesh(ROOM, max_frequency_hz=80.0, elements_per_wavelength=5,
                                 sound_speed_m_s=PHYSICS.sound_speed_m_s, random_seed=1,
                                 partitions=_partitions() if zoned else None)


def test_unpartitioned_mesh_and_operators_are_bitwise_control() -> None:
    mesh = _mesh(False)
    for field, expected in CONTROL.items():
        assert hashlib.sha256(getattr(mesh, field).tobytes()).hexdigest() == expected
    assert mesh_hash(mesh) == "1843ddae3375da6e19ef773e72510928c3bcf9cbd67b40f0bd45ebf4de8e96ce"
    operators = fem.assemble_p2_operators(mesh)
    assert not operators.zone_boundary_mass
    for field, matrix in [("stiffness", operators.stiffness), ("mass", operators.mass),
                          *((wall.wall_name(), matrix) for wall, matrix in operators.boundary_mass.items())]:
        raw = matrix.indptr.tobytes() + matrix.indices.tobytes() + matrix.data.tobytes()
        assert hashlib.sha256(raw).hexdigest() == OPERATOR_CONTROL[field]
    assert mesh.boundary_zone_ids is not None
    assert mesh.boundary_zone_ids.tolist() == [""] * len(mesh.boundary_triangles)


# 分區網格的主線對照組：#1355 審查修補之前的主線（ef49e1bd）在雲端容器實量；沒撞到的分區網格合成規則改了也要逐位相同。
ZONED_CONTROL = {
    "nodes": ("float64", (135, 3), "45bfd2cdb6d1a75634da99bbc0ef03923aa397496f2af09a2ed57bf7ac19d8bb"),
    "tetrahedra": ("int64", (371, 4), "b8f913f11dd323f15e09b03d83f4276f7d6590ab449f63d5b4e74941cf4b8c30"),
    "boundary_triangles": ("int64", (248, 3), "0c2554e3a92f6d0421c3fc59ac656bfabea61c3631346b55da2fd0f47c7e78f4"),
    "boundary_wall_indices": ("int64", (248,), "1225b8483efdc47224f87b2d11ad58759e8eb02f1cb26233114ea20b89414f02"),
    "boundary_zone_ids": ("<U4", (248,), "743ccff837615d08d02f21fb7c88429a446f5eed69a702942af7f2f9a7fb4649"),
}


def test_partition_mesh_matches_the_mainline_control() -> None:
    """#1355 審查第二輪第 6 條：只比同一版本兩次輸出守不住「沒撞到的逐位不變」，改釘主線量到的型別、形狀與摘要。"""
    mesh = _mesh(True)
    for field, (dtype, shape, digest) in ZONED_CONTROL.items():
        value = getattr(mesh, field)
        assert (str(value.dtype), value.shape) == (dtype, shape), field
        assert hashlib.sha256(value.tobytes()).hexdigest() == digest, field


def test_partition_mesh_is_bitwise_deterministic() -> None:
    first = _mesh(True)
    second = generate_shoebox_mesh(ROOM, max_frequency_hz=80.0, elements_per_wavelength=5,
                                  sound_speed_m_s=PHYSICS.sound_speed_m_s, random_seed=1,
                                  partitions=_partitions())
    for field in (*CONTROL, "boundary_zone_ids"):
        left, right = getattr(first, field), getattr(second, field)
        assert left.dtype == right.dtype and left.shape == right.shape
        assert left.tobytes() == right.tobytes()


def test_asymmetric_partition_vertices_centroids_and_facets_are_exact() -> None:
    mesh = _mesh(True)
    assert mesh.boundary_zone_ids is not None
    assert mesh.boundary_zone_ids.shape == mesh.boundary_triangles.shape[:1]
    finite = MeshTet(mesh.nodes.T, mesh.tetrahedra.T, sort_t=False)
    facets = fem._boundary_facets(finite, mesh)
    for index, wall in enumerate(Wall.all()):
        triangles = mesh.boundary_triangles[mesh.boundary_wall_indices == index]
        labels = mesh.boundary_zone_ids[mesh.boundary_wall_indices == index]
        axes = [axis for axis in range(3) if axis != wall.axis()]
        vertices = mesh.nodes[triangles][:, :, axes]
        groups = []
        for name, (u0, u1), (v0, v1) in _partitions()[wall]:
            selected = labels == name
            assert np.any(selected)
            owned = vertices[selected]
            assert np.all((u0 <= owned[:, :, 0]) & (owned[:, :, 0] <= u1))
            assert np.all((v0 <= owned[:, :, 1]) & (owned[:, :, 1] <= v1))
            centers = vertices.mean(axis=1)
            inside = ((u0 < centers[:, 0]) & (centers[:, 0] < u1)
                      & (v0 < centers[:, 1]) & (centers[:, 1] < v1))
            assert np.array_equal(selected, inside)
            groups.append(set(facets[wall][selected]))
        assert set.union(*groups) == set(facets[wall])
        assert sum(map(len, groups)) == len(set.union(*groups)) == len(triangles)
        # 另用正式 wall_grid_cell（均勻二等分）獨立核實 u、v 對應的空間軸。
        for point in mesh.nodes[triangles].mean(axis=1):
            row, col = wall_grid_cell(ROOM, wall.wall_name(), tuple(point), rows=2, cols=2)
            assert row == int(point[axes[1]] >= ROOM.length(axes[1]) / 2.0)
            assert col == int(point[axes[0]] >= ROOM.length(axes[0]) / 2.0)


def test_zone_matrices_have_local_support_area_and_exact_wall_sum() -> None:
    mesh = _mesh(True)
    operators = fem.assemble_p2_operators(mesh)
    assert mesh.boundary_zone_ids is not None
    facets = fem._boundary_facets(operators.basis.mesh, mesh)
    # 沿用現有有限元素比較尺；不在此另立容差數字。
    limit = load_precision_contracts(default_precision_contracts_path())["fem_vs_fenics_frozen"].value
    ones = np.ones(operators.basis.N)
    # 同一張網格拿掉區標記，走整面那條組裝；各區相加要跟這份獨立積分一致。
    independent = fem.assemble_p2_operators(replace(mesh, boundary_zone_ids=None))
    assert independent.zone_boundary_mass == {}
    for index, wall in enumerate(Wall.all()):
        reference = independent.boundary_mass[wall]
        difference = abs(operators.boundary_mass[wall] - reference).max()
        assert difference <= limit * abs(reference).max()
        matrices = operators.zone_boundary_mass[wall]
        labels = mesh.boundary_zone_ids[mesh.boundary_wall_indices == index]
        sequence = iter(matrices.values())
        total = next(sequence).copy()
        for matrix in sequence:
            total = total + matrix
        assert (total - operators.boundary_mass[wall]).nnz == 0
        for name, (u0, u1), (v0, v1) in _partitions()[wall]:
            matrix = matrices[name]
            allowed = operators.basis.get_dofs(facets=facets[wall][labels == name]).all()
            rows, cols = matrix.nonzero()
            assert set(rows) <= set(allowed)
            assert set(cols) <= set(allowed)
            expected = (u1 - u0) * (v1 - v0)
            observed = float(np.asarray(ones @ matrix @ ones))
            assert abs(observed - expected) / expected <= limit


def test_same_zone_impedance_matches_whole_wall_and_changed_zone_changes_pressure() -> None:
    operators = fem.assemble_p2_operators(_mesh(True))
    independent = fem.assemble_p2_operators(replace(_mesh(True), boundary_zone_ids=None))
    impedance = complex(PHYSICS.rho_c * 4.0, PHYSICS.rho_c)
    walls = {wall: impedance for wall in Wall.all()}
    zones = {wall: dict.fromkeys(operators.zone_boundary_mass[wall], impedance) for wall in Wall.all()}
    arguments = dict(frequency_hz=37.0, density_kg_m3=PHYSICS.air_density_kg_m3,
                     sound_speed_m_s=PHYSICS.sound_speed_m_s)
    whole = fem.assemble_helmholtz_system(independent, wall_impedances=walls, **arguments)
    zoned = fem.assemble_zoned_helmholtz_system(operators, wall_impedances={}, zone_impedances=zones, **arguments)
    load = fem.point_source_load(operators, Point(0.7, 0.6, 0.5))
    receiver = Point(2.1, 1.3, 0.8)
    reference = fem.interpolate_pressure(independent, receiver,
                                         spsolve(whole, fem.point_source_load(independent, Point(0.7, 0.6, 0.5))))
    observed = fem.interpolate_pressure(operators, receiver, spsolve(zoned, load))
    limit = load_precision_contracts(default_precision_contracts_path())["fem_vs_fenics_frozen"].value
    assert abs(observed - reference) / abs(reference) <= limit
    zones[Wall.X0]["r0c0"] *= 0.5
    changed = fem.assemble_zoned_helmholtz_system(operators, wall_impedances={}, zone_impedances=zones, **arguments)
    assert fem.interpolate_pressure(operators, receiver, spsolve(changed, load)) != observed


def test_reverse_boundary_count_rejects_missing_or_duplicate_triangles() -> None:
    mesh = _mesh(False)
    missing = replace(mesh, boundary_triangles=mesh.boundary_triangles[:-1],
                      boundary_wall_indices=mesh.boundary_wall_indices[:-1], boundary_zone_ids=None)
    with pytest.raises(ValueError, match="邊界 facet 數"):
        fem.assemble_p2_operators(missing)
    triangles = mesh.boundary_triangles.copy()
    triangles[-1] = triangles[0]
    duplicate = replace(mesh, boundary_triangles=triangles)
    with pytest.raises(ValueError, match="邊界"):
        fem.assemble_p2_operators(duplicate)


def test_rectangle_adapter_only_passes_geometry_and_preserves_whole_wall_rejection() -> None:
    material = ConstantImpedance(impedance_pa_s_m=PHYSICS.rho_c)
    zones = {wall.wall_name(): tuple(report_surfaces.RectangleZone(
        area="rectangle", id=name, u_m=u, v_m=v, material=material)
        for name, u, v in rectangles) for wall, rectangles in _partitions().items()}
    assert report_surfaces.mesh_partitions(ROOM, zones) == _partitions()
    with pytest.raises(report_surfaces.RectangleZonesUnsupported):
        report_surfaces.whole_wall_materials(zones)


def test_partition_metadata_changes_mesh_hash_but_empty_metadata_does_not() -> None:
    mesh = _mesh(True)
    assert mesh.boundary_zone_ids is not None
    renamed = replace(mesh, boundary_zone_ids=np.char.add("new_", mesh.boundary_zone_ids))
    assert mesh_hash(renamed) != mesh_hash(mesh)
    whole = _mesh(False)
    assert mesh_hash(whole) == mesh_hash(replace(whole, boundary_zone_ids=None))


def test_partial_partition_keeps_other_walls_whole_and_checks_impedance_keys() -> None:
    partitions = {Wall.X0: _partitions()[Wall.X0]}
    mesh = generate_shoebox_mesh(ROOM, max_frequency_hz=80.0, elements_per_wavelength=5,
                                 sound_speed_m_s=PHYSICS.sound_speed_m_s, random_seed=1,
                                 partitions=partitions)
    operators = fem.assemble_p2_operators(mesh)
    assert set(operators.zone_boundary_mass) == {Wall.X0}
    assert mesh.boundary_zone_ids is not None
    for index, wall in enumerate(Wall.all()):
        if wall != Wall.X0:
            assert np.all(mesh.boundary_zone_ids[mesh.boundary_wall_indices == index] == "")
    arguments = dict(frequency_hz=37.0, density_kg_m3=PHYSICS.air_density_kg_m3,
                     sound_speed_m_s=PHYSICS.sound_speed_m_s)
    walls: dict[Wall, fem.Impedance | None] = {wall: None for wall in Wall.all() if wall != Wall.X0}
    zones = {Wall.X0: dict.fromkeys(operators.zone_boundary_mass[Wall.X0], PHYSICS.rho_c)}
    valid = fem.assemble_zoned_helmholtz_system(operators, wall_impedances=walls, zone_impedances=zones, **arguments)
    assert valid.shape == operators.mass.shape
    invalid: tuple[dict[Wall, dict[str, fem.Impedance]], ...] = ({}, {Wall.X0: {}}, {Wall.X0: {"extra": PHYSICS.rho_c}},
                      {Wall.X0: dict.fromkeys(zones[Wall.X0], 0.0)},
                      {Wall.X0: dict.fromkeys(zones[Wall.X0], -PHYSICS.rho_c)},
                      {Wall.X0: dict.fromkeys(zones[Wall.X0], complex(float("nan"), 0.0))})
    for bad_zones in invalid:
        with pytest.raises(ValueError):
            fem.assemble_zoned_helmholtz_system(operators, wall_impedances=walls,
                                               zone_impedances=bad_zones, **arguments)
    with pytest.raises(ValueError):
        fem.assemble_zoned_helmholtz_system(operators, wall_impedances={}, zone_impedances=zones, **arguments)


@pytest.mark.parametrize("bad", [
    (),
    (("a", (0.0, 1.0), (0.0, 1.0)),),
    (("a", (0.0, ROOM.Lx), (0.0, ROOM.Ly)), ("a", (0.0, ROOM.Lx), (0.0, ROOM.Ly))),
    (("a", (0.0, ROOM.Lx), (0.0, ROOM.Ly)), ("b", (0.0, ROOM.Lx), (0.0, ROOM.Ly))),
    (("a", (0.0, float("inf")), (0.0, ROOM.Ly)),),
])
def test_geometry_partition_rejects_empty_gapped_duplicate_overlapping_or_infinite_data(
    bad: tuple[tuple[str, tuple[float, float], tuple[float, float]], ...],
) -> None:
    with pytest.raises(ValueError):
        generate_shoebox_mesh(ROOM, max_frequency_hz=80.0, elements_per_wavelength=5,
                              sound_speed_m_s=PHYSICS.sound_speed_m_s, random_seed=1,
                              partitions={Wall.FLOOR: bad})


def test_nonbinary_rectangle_edges_have_exact_closed_vertex_membership() -> None:
    room = Room(6.98792656080558, 4.41988145469311, 3.1554034223396052)
    partitions: dict[Wall, tuple[MeshRectangle, ...]] = {}
    for wall in Wall.all():
        if wall == Wall.FLOOR:
            continue
        axes = [axis for axis in range(3) if axis != wall.axis()]
        width, height = (room.length(axis) for axis in axes)
        us, vs = (0.0, width / 3.0, width), (0.0, height / 2.0, height)
        partitions[wall] = tuple((f"r{row}c{col}", (us[col], us[col+1]), (vs[row], vs[row+1]))
                                 for row in range(2) for col in range(2))
    mesh = generate_shoebox_mesh(room, max_frequency_hz=50.0, elements_per_wavelength=5,
                                 sound_speed_m_s=PHYSICS.sound_speed_m_s, random_seed=1, partitions=partitions)
    assert mesh.boundary_zone_ids is not None
    for index, wall in enumerate(Wall.all()):
        axes = [axis for axis in range(3) if axis != wall.axis()]
        expected_names = {name for name, _, _ in partitions.get(wall, ())} or {""}
        assert set(mesh.boundary_zone_ids[mesh.boundary_wall_indices == index]) == expected_names
        for name, (u0, u1), (v0, v1) in partitions.get(wall, ()):
            selected = (mesh.boundary_wall_indices == index) & (mesh.boundary_zone_ids == name)
            vertices = mesh.nodes[mesh.boundary_triangles[selected]]
            assert np.all((u0 <= vertices[:, :, axes[0]]) & (vertices[:, :, axes[0]] <= u1))
            assert np.all((v0 <= vertices[:, :, axes[1]]) & (vertices[:, :, axes[1]] <= v1))
    # 修正幾何的共用節點後，仍必須是一張沒有裂縫的四面體／邊界網格。
    fem.assemble_p2_operators(mesh)


def test_zone_edges_off_by_rounding_on_neighbouring_walls_still_mesh() -> None:
    """#1354：地板切在 x=1.9、後牆切在 x=1.8999999999999986，兩點在牆角那條邊被網格合成同一點。

    改前這裡拋「分區曲面的共用節點具有互斥座標範圍」；改後兩個值合成 1.9，網格照建、分區照標。
    """
    room = Room(6.6, 4.3, 2.8)
    off = 6.6 - 4.7  # 1.8999999999999986，算出來的分界常見這種尾數
    assert off != 1.9 and abs(off - 1.9) < 1e-12
    partitions: dict[Wall, list[MeshRectangle]] = {
        Wall.FLOOR: [("a", (0.0, 1.9), (0.0, 4.3)), ("b", (1.9, 6.6), (0.0, 4.3))],
        Wall.YL: [("c", (0.0, off), (0.0, 2.8)), ("d", (off, 6.6), (0.0, 2.8))],
    }
    mesh = generate_shoebox_mesh(room, max_frequency_hz=80.0, elements_per_wavelength=5,
                                 sound_speed_m_s=343.0, random_seed=1, partitions=partitions)
    assert mesh.boundary_zone_ids is not None
    floor = mesh.boundary_wall_indices == Wall.all().index(Wall.FLOOR)
    back = mesh.boundary_wall_indices == Wall.all().index(Wall.YL)
    assert set(mesh.boundary_zone_ids[floor]) == {"a", "b"}
    assert set(mesh.boundary_zone_ids[back]) == {"c", "d"}
    corner = (np.abs(mesh.nodes[:, 1] - 4.3) < 1e-12) & (np.abs(mesh.nodes[:, 2]) < 1e-12) \
        & (np.abs(mesh.nodes[:, 0] - 1.9) < 1e-9)
    assert corner.sum() == 1
    assert mesh.nodes[corner, 0][0] == 1.9
    # 合成之後每一區仍在分界正確的那一側：區名對調就紅（#1355 審查）。
    _assert_zone_sides(mesh, Wall.FLOOR, 0, {"a": (0.0, 1.9), "b": (1.9, 6.6)})
    _assert_zone_sides(mesh, Wall.YL, 0, {"c": (0.0, 1.9), "d": (1.9, 6.6)})


BACK_ROOM = Room(6.6, 4.3, 2.8)
# 每一軸挑兩面共用一條邊的牆（兩面都沿這一軸切）：x 地板與後牆、y 地板與右牆、z 左牆與後牆。
NEIGHBOURS = {0: (Wall.FLOOR, Wall.YL), 1: (Wall.FLOOR, Wall.XL), 2: (Wall.X0, Wall.YL)}


def _cut(room: Room, wall: Wall, axis: int, cuts: list[float], prefix: str) -> list[MeshRectangle]:
    """沿 ``axis`` 把整面牆在 ``cuts`` 切成幾條，另一個方向整條。"""
    u_axis, v_axis = [a for a in range(3) if a != wall.axis()]
    edges = [0.0, *cuts, room.length(axis)]
    other = (0.0, room.length(v_axis if axis == u_axis else u_axis))
    return [(f"{prefix}{i}", (lo, hi), other) if axis == u_axis else (f"{prefix}{i}", other, (lo, hi))
            for i, (lo, hi) in enumerate(zip(edges, edges[1:]))]


def _assert_zone_sides(mesh: ShoeboxMesh, wall: Wall, axis: int,
                       spans: dict[str, tuple[float, float]], slack: float = 0.0) -> None:
    """某面牆每一區的三角形頂點沿 ``axis`` 落在該區的區間裡、碰得到兩端（取整最多移 ``slack``）。"""
    assert mesh.boundary_zone_ids is not None
    on_wall = mesh.boundary_wall_indices == Wall.all().index(wall)
    for name, (lo, hi) in spans.items():
        x = mesh.nodes[mesh.boundary_triangles[on_wall & (mesh.boundary_zone_ids == name)]][:, :, axis]
        assert x.size, name
        assert x.min() < x.max(), name
        assert abs(x.min() - lo) <= slack and abs(x.max() - hi) <= slack, (name, x.min(), x.max())


def _back_room_mesh(partitions: dict[Wall, list[MeshRectangle]], room: Room = BACK_ROOM) -> ShoeboxMesh:
    return generate_shoebox_mesh(room, max_frequency_hz=80.0, elements_per_wavelength=5,
                                 sound_speed_m_s=343.0, random_seed=1, partitions=partitions)


def _shared_edge_nodes(mesh: ShoeboxMesh, first: Wall, second: Wall, axis: int, near: float) -> list[float]:
    """兩面牆共用那條邊上、沿 ``axis`` 離 ``near`` 不到 1e-5 的節點座標。"""
    on_edge = np.ones(len(mesh.nodes), dtype=bool)
    for wall in (first, second):
        on_edge &= np.abs(mesh.nodes[:, wall.axis()] - wall.plane(BACK_ROOM)) < 1e-12
    return [float(x) for x in mesh.nodes[on_edge & (np.abs(mesh.nodes[:, axis] - near) < 1e-5), axis]]


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("gap", [2 * 2.2e-16, 5e-8])
def test_zone_edges_off_by_rounding_on_neighbouring_walls_still_mesh_on_every_axis(axis: int, gap: float) -> None:
    """#1354 那一類，三軸都考（#1355 審查：只修 x 軸要紅）：相鄰兩面牆在共用邊上差幾個尾數或 50 nm。

    兩個值合成同一點，共用邊上只有一個節點；門檻調小到 1e-8 時 50 nm 那幾題會紅。
    """
    first, second = NEIGHBOURS[axis]
    mesh = _back_room_mesh({first: _cut(BACK_ROOM, first, axis, [1.9], "a"),
                            second: _cut(BACK_ROOM, second, axis, [1.9 + gap], "b")})
    end = BACK_ROOM.length(axis)
    _assert_zone_sides(mesh, first, axis, {"a0": (0.0, 1.9), "a1": (1.9, end)})
    _assert_zone_sides(mesh, second, axis, {"b0": (0.0, 1.9), "b1": (1.9, end)})
    assert _shared_edge_nodes(mesh, first, second, axis, 1.9) == [1.9]


def test_a_third_wall_near_the_shared_edge_does_not_bring_back_1354() -> None:
    """#1355 審查第二輪第 1 條：地板 6.6−4.7、後牆 1.9、天花板 1.899999。

    只按整軸最小值分段時，天花板把地板拉進前一段、後牆落到下一段，#1354 復發；現在地板與後牆在共用邊上是同一點。
    """
    mesh = _back_room_mesh({Wall.FLOOR: _cut(BACK_ROOM, Wall.FLOOR, 0, [6.6 - 4.7], "f"),
                            Wall.YL: _cut(BACK_ROOM, Wall.YL, 0, [1.9], "b"),
                            Wall.CEILING: _cut(BACK_ROOM, Wall.CEILING, 0, [1.8999989999999998], "c")})
    assert _shared_edge_nodes(mesh, Wall.FLOOR, Wall.YL, 0, 1.9) == [1.9]
    _assert_zone_sides(mesh, Wall.CEILING, 0, {"c0": (0.0, 1.899999), "c1": (1.899999, 6.6)}, slack=5e-7)


def test_near_edges_do_not_chain_a_narrow_legal_zone_away() -> None:
    """#1355 審查：地板切 1.9 與 1.9000015（1.5 µm 寬的一區）、後牆切 1.90000075。

    改前三個值被一路串成一個，地板中間那區合成零寬而拒收；現在三區都在、各在自己那一側（取整最多移半個間距）。
    """
    far = 1.9000015
    mesh = _back_room_mesh({Wall.FLOOR: _cut(BACK_ROOM, Wall.FLOOR, 0, [1.9, far], "f"),
                            Wall.YL: _cut(BACK_ROOM, Wall.YL, 0, [1.90000075], "b")})
    _assert_zone_sides(mesh, Wall.FLOOR, 0, {"f0": (0.0, 1.9), "f1": (1.9, far), "f2": (far, 6.6)}, slack=5e-7)
    _assert_zone_sides(mesh, Wall.YL, 0, {"b0": (0.0, 1.90000075), "b1": (1.90000075, 6.6)}, slack=5e-7)


def test_a_legal_micron_zone_is_not_squeezed_by_a_neighbouring_cut() -> None:
    """#1355 審查第二輪第 2 條：地板切 1.9000000002 與 1.90000101（約 1 µm 寬）、後牆切 1.90000097。

    挑代表值時地板左界被拉到後牆那條，只剩 40 nm，網格工具建不出線；現在那一區至少還有半個間距寬。
    """
    mesh = _back_room_mesh({Wall.FLOOR: _cut(BACK_ROOM, Wall.FLOOR, 0, [1.9000000002, 1.90000101], "f"),
                            Wall.YL: _cut(BACK_ROOM, Wall.YL, 0, [1.90000097], "b")})
    _assert_zone_sides(mesh, Wall.FLOOR, 0, {"f1": (1.9000000002, 1.90000101)}, slack=5e-7)


def test_near_edges_on_opposite_walls_are_left_alone() -> None:
    """#1355 審查：地板切 1.9、天花板切 1.9000005；兩面沒有共用邊，兩條分界都一位不動。"""
    mesh = _back_room_mesh({Wall.FLOOR: _cut(BACK_ROOM, Wall.FLOOR, 0, [1.9], "a"),
                            Wall.CEILING: _cut(BACK_ROOM, Wall.CEILING, 0, [1.9000005], "c")})
    _assert_zone_sides(mesh, Wall.FLOOR, 0, {"a0": (0.0, 1.9), "a1": (1.9, 6.6)})
    _assert_zone_sides(mesh, Wall.CEILING, 0, {"c0": (0.0, 1.9000005), "c1": (1.9000005, 6.6)})


def test_a_third_wall_does_not_pull_the_opposite_wall_onto_the_floor() -> None:
    """#1355 審查第二輪第 3 條：地板 1.9、後牆 1.90000005、天花板 1.9000009；天花板不被拉到 1.9。"""
    mesh = _back_room_mesh({Wall.FLOOR: _cut(BACK_ROOM, Wall.FLOOR, 0, [1.9], "f"),
                            Wall.YL: _cut(BACK_ROOM, Wall.YL, 0, [1.90000005], "b"),
                            Wall.CEILING: _cut(BACK_ROOM, Wall.CEILING, 0, [1.9000009], "c")})
    assert _shared_edge_nodes(mesh, Wall.FLOOR, Wall.YL, 0, 1.9) == [1.9]
    ceiling = mesh.boundary_wall_indices == Wall.all().index(Wall.CEILING)
    assert mesh.boundary_zone_ids is not None
    x = mesh.nodes[mesh.boundary_triangles[ceiling & (mesh.boundary_zone_ids == "c0")]][:, :, 0]
    assert x.max() != 1.9 and abs(x.max() - 1.9000009) <= 5e-7


def test_cuts_in_different_bands_of_one_wall_keep_their_order() -> None:
    """#1355 審查第二輪第 4 條：地板 y=0..1 切 1.9、y=3..4.3 切 1.9000008，天花板切 1.9000004；整軸映射不反序。"""
    floor: list[MeshRectangle] = [("a", (0.0, 1.9), (0.0, 1.0)), ("b", (1.9, 6.6), (0.0, 1.0)),
                                  ("c", (0.0, 6.6), (1.0, 3.0)),
                                  ("d", (0.0, 1.9000008), (3.0, 4.3)), ("e", (1.9000008, 6.6), (3.0, 4.3))]
    mesh = _back_room_mesh({Wall.FLOOR: floor, Wall.CEILING: _cut(BACK_ROOM, Wall.CEILING, 0, [1.9000004], "c")})
    _assert_zone_sides(mesh, Wall.FLOOR, 0, {"a": (0.0, 1.9), "b": (1.9, 6.6),
                                             "d": (0.0, 1.9000008), "e": (1.9000008, 6.6)}, slack=5e-7)
    on_floor = mesh.boundary_wall_indices == Wall.all().index(Wall.FLOOR)
    assert mesh.boundary_zone_ids is not None
    a_right = mesh.nodes[mesh.boundary_triangles[on_floor & (mesh.boundary_zone_ids == "a")]][:, :, 0].max()
    d_right = mesh.nodes[mesh.boundary_triangles[on_floor & (mesh.boundary_zone_ids == "d")]][:, :, 0].max()
    assert a_right <= d_right


def test_integer_room_sizes_pin_like_float_ones() -> None:
    """#1355 審查第二輪第 5 條：Room(6, 4, 3) 地板切 1.9，釘點上限不能是整數陣列（1.9 會被截成 1）。"""
    room = Room(6, 4, 3)
    mesh = _back_room_mesh({Wall.FLOOR: [("a", (0.0, 1.9), (0.0, 4.0)), ("b", (1.9, 6.0), (0.0, 4.0))]}, room)
    _assert_zone_sides(mesh, Wall.FLOOR, 0, {"a": (0.0, 1.9), "b": (1.9, 6.0)})


def test_public_partition_check_refuses_what_the_mesh_would_refuse() -> None:
    """#1355 審查：地板切 1.9 與 1.9000003（兩條都取整到 1.9），公開驗證（分片鑰匙用的那一支）跟建網格一樣拒收。"""
    partitions: dict[Wall, list[MeshRectangle]] = {Wall.FLOOR: _cut(BACK_ROOM, Wall.FLOOR, 0, [1.9, 1.9000003], "f")}
    with pytest.raises(ValueError, match="分區邊界太近"):
        checked_partitions(BACK_ROOM, partitions)
    with pytest.raises(ValueError, match="分區邊界太近"):
        _back_room_mesh(partitions)


def test_zone_edges_that_collapse_a_zone_to_nothing_are_refused() -> None:
    """合成之後若某一區寬度變零，直接拒絕，不默默吃掉那一區。"""
    room = Room(6.6, 4.3, 2.8)
    partitions: dict[Wall, list[MeshRectangle]] = {
        Wall.FLOOR: [("a", (0.0, 1.9), (0.0, 4.3)), ("s", (1.9, 1.9 + 1e-9), (0.0, 4.3)),
                     ("b", (1.9 + 1e-9, 6.6), (0.0, 4.3))],
    }
    with pytest.raises(ValueError, match="分區邊界太近"):
        generate_shoebox_mesh(room, max_frequency_hz=80.0, elements_per_wavelength=5,
                              sound_speed_m_s=343.0, random_seed=1, partitions=partitions)


# ---- 長方形房間的貼材佔真的體積（#2168）：對獨立答案 ----
# 題目、參考答案與門檻都是非長方形房那一套（#2167），做法寫在 ``_plan_lining_probe`` 同名（去掉 ``box_``）的函式；這裡全部走長方形房
# 自己的入口，所以改動前的主線也跑得起來、只是數字不對。

BOX_ANSWERS = (
    "box_air_equals_bare_wall", "box_layered_wall_takes_no_room", "box_full_wall_absorber_matches_exact",
    "box_absorber_over_cavity_matches_exact", "box_cavity_equals_longer_room", "box_piston_equals_smaller_room",
    "box_piston_beside_absorber_equals_smaller_room", "box_fabric_over_absorber_and_cavity_matches_exact",
    "box_fabric_inside_and_behind_matches_exact")


@pytest.fixture(scope="module")
def box_lining(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    """全部在同一支子行程量一次。"""
    return _box_lining_probe.measure(
        tmp_path_factory.mktemp("lining"), *BOX_ANSWERS, "box_fabrics_from_nothing_to_solid_match_exact",
        "box_cavity_step_moves_the_energy_the_same_way", "box_mesh_volumes", "box_points_inside_lining_are_refused")


@pytest.mark.parametrize("name", BOX_ANSWERS)
def test_box_lining_matches_an_independent_answer(box_lining: dict[str, dict[str, object]], name: str) -> None:
    """純空氣等於空房、原牆多層構造不佔房間、棉與空腔與布對解析解、空腔等於加長的房間、挖掉等於縮短的房間。"""
    assert "error" not in box_lining[name], box_lining[name]
    assert cast(float, box_lining[name]["relative"]) < 0.02, box_lining[name]
    if "pointwise" in box_lining[name]:
        _plan_lining_probe.assert_pointwise(box_lining[name])
    if "peaks" in box_lining[name]:
        peaks, exact = cast(list[float], box_lining[name]["peaks"]), cast(list[float], box_lining[name]["exact_peaks"])
        assert len(exact) >= 3 and peaks == pytest.approx(exact, rel=5e-3)


def test_box_fabric_answers_hold_from_nothing_to_solid(box_lining: dict[str, dict[str, object]]) -> None:
    """布從近乎不存在到近乎實牆，都對得上解析解。"""
    found = box_lining["box_fabrics_from_nothing_to_solid_match_exact"]
    assert set(found) == {"1e-13", "1e-12", "1e-08", "PET_A", "PET_B", "1e+12"}, found
    for name, row in found.items():
        measured = cast(dict[str, float], row)
        assert measured["relative"] < 0.02, (name, found)
        _plan_lining_probe.assert_pointwise(measured)


def test_moving_the_cavity_in_a_box_moves_the_energy_like_the_exact_solution(box_lining: dict[str, dict[str, object]]) -> None:
    found = box_lining["box_cavity_step_moves_the_energy_the_same_way"]
    count = len(_plan_lining_probe.FABRIC_AXIS)
    assert found == {"10": [True] * count, "5": [True] * count}


def test_box_linings_take_exactly_their_own_volume(box_lining: dict[str, dict[str, object]]) -> None:
    """沒有體積模型的（圓孔板、黏住薄板的背襯）從房間裡挖掉、側邊是硬的；棉只佔沒被較厚那塊佔走的地方；
    原牆自己的多層構造與實測表不佔體積；比平面描法最短牆長還窄的房間照樣貼。"""
    found = dict(box_lining["box_mesh_volumes"])
    actual, expected = cast(dict[str, list[float]], found.pop("narrow"))["cotton"]
    assert actual == pytest.approx(expected, rel=1e-6)
    assert set(found) == {"carved", "bonded", "layered", "measured"}, found
    for name, row in found.items():
        measured = cast(dict[str, object], row)
        for item in ("room", "cotton", "front", "hard"):
            actual, expected = cast(list[float], measured[item])
            assert actual == pytest.approx(expected, rel=1e-6), (name, item)
        assert measured["hard_impedance"] is None, (name, found)  # 側邊不進聲


def test_speakers_and_seats_inside_a_box_lining_are_refused(box_lining: dict[str, dict[str, object]]) -> None:
    """切網格之前、只靠切好的網格各擋一次，點名是哪一支與哪面牆；貼材外 1 公分照算。"""
    found = {name: str(text) for name, text in box_lining["box_points_inside_lining_are_refused"].items()}
    assert "座位 seat" in found["seat"] and "x0" in found["seat"]
    assert "喇叭 main" in found["speaker"] and "x0" in found["speaker"]
    assert (found["outside"], found["mesh_outside"]) == ("", "")
    assert found["before_meshing"] == found["mesh_seat"] == found["seat"] and found["mesh_speaker"] == found["speaker"]
    for name, point in (("mesh_carved_seat", "座位 seat"), ("mesh_carved_speaker", "喇叭 main")):
        assert "不在低頻網格裡" in found[name] and point in found[name]
