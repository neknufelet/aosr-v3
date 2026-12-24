"""自訂房間（房間殼）高音那一路的考卷：逐面鏡像法、遮擋、晚期能量交換、接成報表四欄。

第一關是第五版計畫第 11 條的「長方體畫成碎面走新路線，要重現舊答案」：同一個長方體分別交給
長方體那一路（:mod:`aosr.physics.room_paths`、:mod:`aosr.physics.geometric_lane`）與房間殼這一路，
鏡像路徑逐階要一條不差、壓力要對到捨入量級；晚期混響兩路分格方式不同，只要求在同一個收斂值附近。
"""
from __future__ import annotations

import itertools
import math
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aosr import runtime
from aosr.config.paths import config_path
from aosr.config.room_shell_import import RoomShellImportSettings, load_room_shell_import_settings
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.rhino_room import read_rhino_room
from aosr.geometry.room_shell import LayerTriangle, Placement, RoomShell, Solid, check_room_shell
from aosr.geometry import shell_faces as shell_faces_module
from aosr.geometry.shell_faces import FloatArray, IntArray, ShellFaces, make_occluders, shell_faces
from aosr.geometry.shoebox import Point, Room
from aosr.materials.construction_models import Assembly, ConstantImpedance, MeasuredImpedance, SurfaceMaterial
from aosr.physics.amplitude import Materials
from aosr.physics.geometric_lane import solve_geometric_lane
from aosr.physics import late_energy
from aosr.physics.late_energy import LateEnergyInputs, solve_late_energy_by_order
from aosr.physics.report_source import SourceModelKind, SourceModelSpec
from aosr.physics.room_paths import image_source_paths
from aosr.physics.layer_impedance import normal_impedance
from aosr.physics.shell_bounce_impedance import BounceSurfaces
from aosr.physics.shell_geometric_lane import (
    Retention, ShellAcoustics, prepare_shell_acoustics, scattered_path_pressures, solve_shell_early_lane,
    solve_shell_geometric_lane,
)
from aosr.physics.shell_late_energy import (
    normalized_form_factors, shell_late_geometry, solve_shell_late_energy_by_order,
)
from aosr.physics.shell_paths import BounceImpedance, ShellPathTable, _Level, _Traced, _distinct, load_path_table, path_pressures, save_path_table, shell_path_table
from aosr.physics.wall_surfaces import impedance_absorption_rows
from tests.engine._bonded_backing_cases import MELAMINE_100


TEST_ROOM = Path(__file__).parent / "data" / "room_shell_test_room.3dm"
L, W, H = 6.0, 4.0, 3.0
SOURCE = (1.3, 1.7, 1.2)
RECEIVER = (4.1, 2.3, 1.1)
C = 343.0
RHO_C = 413.0
FREQUENCIES = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0)
IMPEDANCE = {"floor": 3000 + 100j, "ceiling": 800 - 300j, "x0": 5000.0 + 0j,
             "xL": 2000 + 50j, "y0": 1500.0 + 0j, "yL": 9000.0 + 0j}
OMNI = SourceModelSpec(SourceModelKind.OMNIDIRECTIONAL)
TOL = SHELL_GEOMETRY_TOL_M


@pytest.fixture(scope="module")
def settings() -> RoomShellImportSettings:
    return load_room_shell_import_settings(config_path("room_shell_import.toml"))


Corner = tuple[float, float, float]


def _quad(layer: str, origin: Corner, du: Corner, dv: Corner, n: int) -> list[LayerTriangle]:
    """一個矩形切成 n×n 格、每格兩個三角形；法線是 du×dv 的方向。"""
    p0, u, v = np.array(origin), np.array(du), np.array(dv)
    triangles = []
    for i in range(n):
        for j in range(n):
            a = p0 + u * i / n + v * j / n
            b, c, d = a + u / n, a + u / n + v / n, a + v / n
            triangles.append(LayerTriangle(layer, tuple(a), tuple(b), tuple(c)))
            triangles.append(LayerTriangle(layer, tuple(a), tuple(c), tuple(d)))
    return triangles


def _box(low: Corner, high: Corner, n: int, inward: bool, names: dict[str, str] | None = None) -> list[LayerTriangle]:
    """長方體六面：``inward`` 為真法線朝內（房間外殼），否則朝外（房內造型）。"""
    (x0, y0, z0), (x1, y1, z1) = low, high
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    faces = {  # 每一面：原點、兩個邊，du×dv 朝房內。
        "floor": ((x0, y0, z0), (dx, 0, 0), (0, dy, 0)), "ceiling": ((x0, y0, z1), (0, dy, 0), (dx, 0, 0)),
        "x0": ((x0, y0, z0), (0, dy, 0), (0, 0, dz)), "xL": ((x1, y0, z0), (0, 0, dz), (0, dy, 0)),
        "y0": ((x0, y0, z0), (0, 0, dz), (dx, 0, 0)), "yL": ((x0, y1, z0), (dx, 0, 0), (0, 0, dz)),
    }
    triangles = []
    for wall, (origin, du, dv) in faces.items():
        layer = (names or {}).get(wall, wall)
        triangles.extend(_quad(layer, origin, du, dv, n) if inward else _quad(layer, origin, dv, du, n))
    return triangles


def _shoebox_shell(n: int = 2, solids: tuple[Solid, ...] = ()) -> RoomShell:
    return RoomShell("m", tuple(_box((0, 0, 0), (L, W, H), n, inward=True)), solids, (), ())


def _faces(room: RoomShell, settings: RoomShellImportSettings) -> ShellFaces:
    return shell_faces(room, settings.coplanar_angle_deg, settings.coplanar_offset_m, TOL)


def _impedance_table(faces: ShellFaces) -> np.ndarray[tuple[int, int], np.dtype[np.complex128]]:
    return np.array([[IMPEDANCE[layer]] * len(FREQUENCIES) for layer in faces.layers], dtype=np.complex128)


def test_faceted_shoebox_reproduces_old_image_paths(settings: RoomShellImportSettings) -> None:
    """長方體每面切成 2×2 格（每面八個三角形）走新路線：逐階路徑數與壓力跟舊程式一樣。"""
    faces = _faces(_shoebox_shell(), settings)
    assert faces.plane_count == 6 and faces.shell_convex and not faces.occluders.groups
    table = shell_path_table(faces, SOURCE, RECEIVER, max_order=3, tol_m=TOL)
    old = image_source_paths(Room(L, W, H), Point(*SOURCE), Point(*RECEIVER), C, max_order=3,
                             materials=Materials(RHO_C, FREQUENCIES, {k: (v,) * len(FREQUENCIES)
                                                                      for k, v in IMPEDANCE.items()}))
    pressure = path_pressures(table, BounceImpedance.by_layer(table, _impedance_table(faces)), RHO_C, C, np.array(FREQUENCIES))
    assert table.path_count == len(old) == 63 and table.blocked_count == 0
    for order in range(4):
        expected = np.sum([path.path_pressure for path in old if path.order == order], axis=0)
        assert int((table.order == order).sum()) == sum(1 for path in old if path.order == order)
        assert np.allclose(pressure[table.order == order].sum(axis=0), expected, rtol=1e-11, atol=0)
    old_lengths = sorted(path.dist_m for path in old)
    assert np.allclose(np.sort(table.dist_m), old_lengths, rtol=1e-13, atol=0)


# 多孔材 100 mm、剛背：阻抗隨入射角變。
WOOL = Assembly.model_validate({"kind": "assembly", "backing": "rigid", "layers": [MELAMINE_100]})


def _bounce_room(settings: RoomShellImportSettings) -> tuple[ShellPathTable, tuple[str, ...]]:
    table = shell_path_table(_faces(_shoebox_shell(), settings), SOURCE, RECEIVER, max_order=3, tol_m=TOL)
    return table, table.layers


def _normal(material: SurfaceMaterial) -> np.ndarray[tuple[int, ...], np.dtype[np.complex128]]:
    values, _ = normal_impedance(material, FREQUENCIES, density_kg_m3=RHO_C / C, sound_speed_m_s=C)
    return np.asarray(np.broadcast_to(np.asarray(values, dtype=np.complex128), (len(FREQUENCIES),)))


def _along(table: ShellPathTable, materials: dict[str, SurfaceMaterial]) -> tuple[BounceImpedance, BounceImpedance]:
    """（照材料逐反彈求的, 每個圖層只用垂直入射那一列的）。"""
    rows = np.stack([_normal(materials[layer]) for layer in table.layers])
    surfaces = BounceSurfaces(table.layers, tuple(materials[layer] for layer in table.layers), table.layers, RHO_C / C, C)
    return surfaces.along(table, rows, FREQUENCIES), BounceImpedance.by_layer(table, rows)


def test_angle_free_materials_keep_their_row_at_every_bounce(settings: RoomShellImportSettings) -> None:
    """抓：固定阻抗、或整條軸都在表內的實測表被照入射角改寫（決策紙第 5 條：表內值不隨角度變）；逐位相同。"""
    with runtime.double_precision():
        table, layers = _bounce_room(settings)
        inside = MeasuredImpedance.model_validate({"points": [
            {"frequency_hz": 0.5 * FREQUENCIES[0], "real_pa_s_m": 900.0, "imag_pa_s_m": -700.0},
            {"frequency_hz": 2.0 * FREQUENCIES[-1], "real_pa_s_m": 500.0, "imag_pa_s_m": 90.0}],
            "base_assembly": WOOL.model_dump(), "source_and_conditions": "考卷自編"})
        flat: dict[str, SurfaceMaterial] = {layer: ConstantImpedance(impedance_pa_s_m=IMPEDANCE[layer].real) for layer in layers}
        each, normal = _along(table, flat | {"xL": inside})
    axis = np.array(FREQUENCIES)
    assert np.array_equal(path_pressures(table, each, RHO_C, C, axis), path_pressures(table, normal, RHO_C, C, axis))


def test_each_bounce_reads_its_own_angle_even_twice_on_one_wall(settings: RoomShellImportSettings) -> None:
    """抓：同一個圖層整條路徑只取一個角、或兩個圖層同一種材料時角度錯位；表只蓋一半的實測表，表內照表值、表外照角度。"""
    with runtime.double_precision():
        import jax.numpy as jnp
        from aosr.config.construction_environment import construction_environment
        from aosr.materials.construction import surface_impedance_at_angles

        table, layers = _bounce_room(settings)
        middle = FREQUENCIES[len(FREQUENCIES) // 2]
        half = MeasuredImpedance.model_validate({"points": [
            {"frequency_hz": 0.5 * FREQUENCIES[0], "real_pa_s_m": 900.0, "imag_pa_s_m": -700.0},
            {"frequency_hz": middle, "real_pa_s_m": 500.0, "imag_pa_s_m": 90.0}],
            "base_assembly": WOOL.model_dump(), "source_and_conditions": "考卷自編"})
        materials: dict[str, SurfaceMaterial] = {layer: half if layer == "floor" else WOOL for layer in layers}
        each, normal = _along(table, materials)
        air, ranges = construction_environment(density_kg_m3=RHO_C / C, sound_speed_m_s=C)
        for path in range(table.path_count):
            for bounce in range(int(table.order[path])):
                layer = table.layers[int(table.bounce_layer[path, bounce])]
                angle = math.degrees(math.acos(min(float(table.bounce_cos[path, bounce]), 1.0)))
                expected = np.asarray(surface_impedance_at_angles(materials[layer], jnp.asarray(FREQUENCIES), jnp.asarray([angle]),
                                                                  air=air, ranges=ranges)[0])[:, 0]
                assert np.allclose(each.values[each.row[path, bounce]], expected, rtol=1e-12, atol=0), (layer, angle)
    inside = np.array(FREQUENCIES) <= middle
    floor = each.row[table.bounce_layer == layers.index("floor")]
    assert np.array_equal(each.values[floor][:, inside], np.broadcast_to(normal.values[layers.index("floor")][inside], (len(floor), int(inside.sum()))))
    assert not np.allclose(each.values[floor][:, ~inside], normal.values[layers.index("floor")][~inside], rtol=1e-3, atol=0)


def test_frequency_dependent_impedance_without_the_material_is_refused(settings: RoomShellImportSettings) -> None:
    """抓：呼叫端漏交材料時，靜靜拿垂直入射的阻抗算斜著打的反射（#2077 之前的算法）。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings)
    with pytest.raises(ValueError, match="連材料一起交.*xL"):
        solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                   frequencies_hz=FREQUENCIES, impedance_by_layer=IMPEDANCE | {"xL": (900 - 500j,) * len(FREQUENCIES)})


def test_faceted_shoebox_lane_matches_old_lane(settings: RoomShellImportSettings) -> None:
    """整條高音路（散射全部 0.1）：直達逐位相同、早期兩欄對到捨入量級、晚期與總量只差分格。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings)
    new = solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C,
                                     rho_c_pa_s_per_m=RHO_C, frequencies_hz=FREQUENCIES,
                                     impedance_by_layer=IMPEDANCE)
    old = solve_geometric_lane(source_model=OMNI, room=Room(L, W, H), source=Point(*SOURCE),
                               receiver=Point(*RECEIVER), sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                               frequencies_hz=FREQUENCIES, impedance_by_wall=IMPEDANCE,
                               scattering_by_wall={wall: 0.1 for wall in IMPEDANCE})
    assert new.direct_energy == old.direct_energy
    assert new.scattering == old.scattering
    for name in ("reflected_energy", "interference_energy"):
        assert np.allclose(getattr(new, name), getattr(old, name), rtol=1e-10, atol=0)
    # 兩路分格不同：長方體每面 6×6 中心點、這一路約 1 公尺三角格多點積分，量到差 0.5% 左右。
    assert np.allclose(new.late_energy, old.late_energy, rtol=0.01, atol=0)
    assert np.allclose(new.geometric_energy, old.geometric_energy, rtol=0.005, atol=0)


def test_late_energy_converges_to_the_same_value_as_the_shoebox_lane(settings: RoomShellImportSettings) -> None:
    """吸音很不均勻的長方體：舊程式加密（每面 6→18 格）一路往下走，新路線比 6 格更接近 18 格。

    2026-11-27 量到：舊 6 格 1.13218、舊 18 格 1.12755、新路線 1.12705；新路線再加密（0.35 公尺）是 1.12456，
    兩路往同一個值收斂。
    """
    alpha = {"floor": (0.05,), "ceiling": (0.8,), "x0": (0.1,), "xL": (0.3,), "y0": (0.02,), "yL": (0.05,)}
    old = {n: solve_late_energy_by_order(LateEnergyInputs(Room(L, W, H), RHO_C, (250.0,), dict(alpha), n_per_wall=n,
                                                          domain_alpha_bar_max=math.inf), max_order=3)
           .bands[0].late_reverberant_energy for n in (6, 18)}
    faces = _faces(_shoebox_shell(1), settings)
    geometry = shell_late_geometry(faces)
    absorption = np.array([alpha[layer] for layer in faces.layers])
    new = solve_shell_late_energy_by_order(geometry, absorption, (250.0,), max_order=3).bands[0]
    assert new.late_reverberant_energy < old[6]
    assert math.isclose(new.late_reverberant_energy, old[18], rel_tol=1e-3)
    assert abs(new.late_reverberant_energy - old[18]) < abs(new.late_reverberant_energy - old[6])
    assert new.tail_energy >= 0.0
    assert math.isclose(sum(new.energy_by_order) + new.tail_energy, new.late_reverberant_energy, rel_tol=1e-12)


def test_form_factors_keep_reciprocity_and_closure(settings: RoomShellImportSettings) -> None:
    """交換後的形狀因子：每列加起來是 1、面積乘形狀因子對稱（互易）。"""
    geometry = shell_late_geometry(_faces(_shoebox_shell(1, (_cloud(),)), settings))
    exchange = geometry.areas[:, None] * geometry.form_factors
    assert np.allclose(geometry.form_factors.sum(axis=1), 1.0, rtol=0, atol=1e-9)
    assert np.allclose(exchange, exchange.T, rtol=1e-9, atol=1e-15)


def _cloud(low: Corner = (2.0, 1.0, 2.4), high: Corner = (4.5, 3.0, 2.5), name: str = "雲") -> Solid:
    return Solid(name, tuple(_box(low, high, 1, inward=False, names={w: "Cloud" for w in IMPEDANCE})))


def test_cloud_blocks_ceiling_reflection_and_adds_its_own(settings: RoomShellImportSettings) -> None:
    """天雲擋住天花板那一條一階反射（反射點在雲正上方），換成雲底面自己那一條。"""
    faces = _faces(_shoebox_shell(2, (_cloud(),)), settings)
    table = shell_path_table(faces, SOURCE, RECEIVER, max_order=1, tol_m=TOL)
    first = [faces.layers[int(layer)] for layer in table.bounce_layer[table.order == 1, 0]]
    assert sorted(first) == ["Cloud", "floor", "x0", "xL", "y0", "yL"]
    assert table.blocked_count >= 1
    cloud_path = int(np.flatnonzero(table.order == 1)[first.index("Cloud")])
    image = np.array([SOURCE[0], SOURCE[1], 2 * 2.4 - SOURCE[2]])
    assert table.dist_m[cloud_path] == pytest.approx(float(np.linalg.norm(image - np.array(RECEIVER))), rel=1e-12)
    assert table.bounce_points[cloud_path, 0, 2] == pytest.approx(2.4, abs=1e-12)


def test_direct_path_blocked_by_a_solid_is_refused(settings: RoomShellImportSettings) -> None:
    column = _cloud((2.5, 1.5, 0.0), (3.0, 2.5, 3.0), "柱子")
    faces = _faces(_shoebox_shell(2, (column,)), settings)
    with pytest.raises(ValueError, match="擋住"):
        shell_path_table(faces, SOURCE, RECEIVER, max_order=1, tol_m=TOL)


def test_panel_back_against_the_wall_is_hidden(settings: RoomShellImportSettings) -> None:
    """貼牆板子背面整片看不到任何一格，從交換裡拿掉，面積記下來。"""
    panel = _cloud((0.0, 1.0, 1.0), (0.1, 2.0, 2.0), "板子")
    geometry = shell_late_geometry(_faces(_shoebox_shell(1, (panel,)), settings))
    assert geometry.hidden_area_m2 >= 1.0 - 1e-9
    assert np.allclose(geometry.form_factors.sum(axis=1), 1.0, rtol=0, atol=1e-9)


def test_flush_panel_also_hides_the_wall_it_covers(settings: RoomShellImportSettings) -> None:
    """1×1 公尺貼牆板：背面 1 m² 加上被蓋住的牆 1 m² 都不算（只要有一個取樣點看得到就算整格的舊寫法只扣 1.375）。"""
    panel = _cloud((0.0, 1.0, 1.0), (0.1, 2.0, 2.0), "板子")
    geometry = shell_late_geometry(_faces(_shoebox_shell(1, (panel,)), settings))
    assert geometry.hidden_area_m2 == pytest.approx(2.0, abs=0.1)


def _panel_with_back(back: str) -> Solid:
    names = {wall: "Panel" for wall in IMPEDANCE} | {"x0": back}
    return Solid("板子", tuple(_box((0.0, 1.0, 1.0), (0.1, 2.0, 2.0), 1, inward=False, names=names)))


def test_partially_hidden_wall_visible_area_reaches_the_solve(settings: RoomShellImportSettings) -> None:
    """x0 牆 4×3 = 12 m²，1×1 m 的板子貼在上面：看得到的是 12 − 1 = 11 m²（手算，不拿輸出自己的 hidden_area_m2 反推）。"""
    faces = _faces(_shoebox_shell(1, (_panel_with_back("Back"),)), settings)
    original_areas = faces.layer_areas()
    geometry = shell_late_geometry(faces)
    visible_areas = geometry.layer_areas()
    wall = faces.layers.index("x0")
    assert visible_areas[wall] == pytest.approx(W * H - 1.0 * 1.0)
    assert visible_areas.sum() + geometry.hidden_area_m2 == pytest.approx(original_areas.sum())


def _slat_room(shift: float) -> tuple[RoomShell, float]:
    """x0 牆貼兩根 0.06×2.6 m 的細板條（審查用 8 根，兩根就重現同樣兩種錯、算得快）；回房間與板條貼牆的總面積。"""
    width, height, depth = 0.06, 2.6, 0.05
    starts = [0.01 + 0.5 * i + shift for i in range(2)]
    slats = (Solid("板條", tuple(triangle for y in starts
                                 for triangle in _box((0.0, y, 0.2), (depth, y + width, 0.2 + height), 1, inward=False,
                                                      names={wall: "Slat" for wall in IMPEDANCE}))),)
    return _shoebox_shell(1, slats), len(starts) * width * height


@pytest.mark.parametrize("shift", [0.0, 0.03])
def test_thin_slats_flush_on_a_wall_hide_exactly_their_footprint(settings: RoomShellImportSettings,
                                                                 shift: float) -> None:
    """#1319-4：牆可見面積要扣掉板條貼牆的那一塊，而且整排沿牆挪 3 cm 不變。修前用每格幾個取樣點看得到的比例估：
    板條落在取樣點之間就一根都沒扣（12.0），挪 3 cm 又扣錯（11.71875）。"""
    room, footprint = _slat_room(shift)
    faces = _faces(room, settings)
    visible = shell_late_geometry(faces).layer_areas()[faces.layers.index("x0")]
    assert visible == pytest.approx(W * H - footprint)


def test_thin_slats_hide_their_footprint_in_a_single_precision_room_away_from_the_origin(
        settings: RoomShellImportSettings) -> None:
    """#1319-4 第二版：同一排板條，整間房轉 30 度、離原點 20 m、座標存成單精度（Rhino 網格頂點）。第一版要求兩邊頂點
    都在對方平面 1 µm 內，6 cm 寬的板背法線被進位一歪、量到 4 m 外的牆角就超過，一對都配不到，退回取樣估的 12.0。"""
    room, footprint = _slat_room(0.0)
    angle = math.radians(30.0)

    def moved(point: Corner) -> Corner:
        x, y, z = point
        far = np.array((math.cos(angle) * x - math.sin(angle) * y + 20.3, math.sin(angle) * x + math.cos(angle) * y + 13.7,
                        z + 0.1)).astype(np.float32)
        return (float(far[0]), float(far[1]), float(far[2]))

    def placed(triangles: tuple[LayerTriangle, ...]) -> tuple[LayerTriangle, ...]:
        return tuple(LayerTriangle(t.layer, moved(t.a), moved(t.b), moved(t.c)) for t in triangles)

    faces = _faces(RoomShell("m", placed(room.shell), tuple(Solid(s.name, placed(s.triangles)) for s in room.solids),
                             (), ()), settings)
    visible = shell_late_geometry(faces).layer_areas()[faces.layers.index("x0")]
    assert visible == pytest.approx(W * H - footprint)



def _flush_plates(width: float, count: int) -> Solid:
    """x0 牆上一排 ``count`` 塊寬 ``width``、高 2.6 m、厚 5 cm 的板子，板間縫 6 cm，從 y = 0.01、z = 0.2 起。"""
    pitch = width + 0.06
    return Solid("寬板", tuple(triangle for i in range(count)
                              for triangle in _box((0.0, 0.01 + pitch * i, 0.2), (0.05, 0.01 + pitch * i + width, 2.8), 1,
                                                   inward=False, names={wall: "Plate" for wall in IMPEDANCE})))


@pytest.mark.parametrize(("solid", "expected"), [
    (_flush_plates(0.44, 6), W * H - 6 * 0.44 * 2.6),  # 12 − 6.864 = 5.136 m²
    (_flush_plates(0.94, 3), W * H - 3 * 0.94 * 2.6),  # 12 − 7.332 = 4.668 m²
    # 四周留一圈 2 cm 的大板：每一格的取樣點全落在板子後面，露出的只有那一圈 12 − 3.96 × 2.96 = 0.2784 m²
    (Solid("框", tuple(_box((0.0, 0.02, 0.02), (0.05, W - 0.02, H - 0.02), 1, inward=False,
                            names={wall: "Plate" for wall in IMPEDANCE}))), W * H - (W - 0.04) * (H - 0.04)),
], ids=["0.44m-plates", "0.94m-plates", "2cm-frame"])
def test_wide_flush_plates_leave_exactly_the_uncovered_wall(settings: RoomShellImportSettings, solid: Solid,
                                                            expected: float) -> None:
    """#1468 M1：寬板窄縫時，沒被蓋住的那一條縫落在取樣點之間，整格取樣點都在板子後面，修前把剩下的面積乘上
    「沒被蓋住的取樣點裡看得到的比例」＝0／0 當 0，整條縫都沒算（0.44 m 板 4.866、0.94 m 板 4.392、2 cm 框 0）。
    期望值是牆面積減板子貼牆的投影面積（手算）。"""
    faces = _faces(_shoebox_shell(1, (solid,)), settings)
    visible = shell_late_geometry(faces).layer_areas()[faces.layers.index("x0")]
    assert visible == pytest.approx(expected)

def test_scattering_of_a_layer_nobody_sees_does_not_move_the_room_average(settings: RoomShellImportSettings) -> None:
    """板子背面（整片貼牆、晚期已剔掉）換散射係數，全房平均散射與晚期能量都不動。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(2, (_panel_with_back("Back"),)), SOURCE, RECEIVER, settings,
                                       reflection_order_k=1)
    impedance = IMPEDANCE | {"Panel": 3000.0 + 0j, "Back": 3000.0 + 0j}
    lanes = [solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C,
                                        rho_c_pa_s_per_m=RHO_C, frequencies_hz=FREQUENCIES,
                                        impedance_by_layer=impedance,
                                        scattering_by_layer={layer: 0.0 for layer in impedance} | {"Back": value})
             for value in (0.0, 1.0)]
    assert lanes[0].scattering == lanes[1].scattering == (0.0,) * len(FREQUENCIES)
    assert lanes[0].late_energy == lanes[1].late_energy


@pytest.mark.parametrize("retention", ["room", "per_face"])
def test_hidden_layer_scattering_does_not_touch_the_last_bit_of_a_uniform_room(
        settings: RoomShellImportSettings, retention: Retention) -> None:
    """#1319-6：看得到的面散射全部同一個非零值，板背（面積 0、晚期已剔掉）換成別的值，合成散射要逐位就是那個值、
    晚期能量逐位不變；修前「全部相同」把面積 0 的板背也算進去，改走加權除法，末位跟著變。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(2, (_panel_with_back("Back"),)), SOURCE, RECEIVER, settings,
                                       reflection_order_k=1)
    impedance = IMPEDANCE | {"Panel": 3000.0 + 0j, "Back": 3000.0 + 0j}
    lanes = [solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C,
                                        rho_c_pa_s_per_m=RHO_C, frequencies_hz=FREQUENCIES,
                                        impedance_by_layer=impedance, retention=retention,
                                        scattering_by_layer={layer: 0.1 for layer in impedance} | {"Back": value})
             for value in (0.1, 0.7)]
    assert lanes[0].scattering == lanes[1].scattering == (0.1,) * len(FREQUENCIES)
    assert lanes[0].late_energy == lanes[1].late_energy


def test_fully_absorbing_room_scattering_is_zero_like_the_box_lane(settings: RoomShellImportSettings) -> None:
    """每一面阻抗都等於 ρc（垂直入射完全不反射）：早期、晚期共用房間合成散射的那一種（``room``，三路報表）權重和為 0，
    跟長方體那一路一樣回 0。逐面扣散射的那一種晚期照無規入射反射能量加權，斜入射照樣反射，回那個共同的 0.7。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings, reflection_order_k=1)
    matched = {k: RHO_C for k in IMPEDANCE}
    lane = solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                      frequencies_hz=FREQUENCIES, impedance_by_layer=matched,
                                      scattering_by_layer={k: 0.7 for k in IMPEDANCE}, retention="room")
    per_face = solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C,
                                          rho_c_pa_s_per_m=RHO_C, frequencies_hz=FREQUENCIES,
                                          impedance_by_layer=matched, scattering_by_layer={k: 0.7 for k in IMPEDANCE})
    assert per_face.scattering == (0.7,) * len(FREQUENCIES)
    old = solve_geometric_lane(source_model=OMNI, room=Room(L, W, H), source=Point(*SOURCE),
                               receiver=Point(*RECEIVER), sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                               frequencies_hz=FREQUENCIES, impedance_by_wall={k: RHO_C for k in IMPEDANCE},
                               scattering_by_wall={k: 0.7 for k in IMPEDANCE}, reflection_order_k=1)
    assert lane.scattering == old.scattering == (0.0,) * len(FREQUENCIES)


def test_nan_scattering_is_refused(settings: RoomShellImportSettings) -> None:
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings, reflection_order_k=1)
    with pytest.raises(ValueError, match="散射係數"):
        solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                   frequencies_hz=FREQUENCIES, impedance_by_layer=IMPEDANCE,
                                   scattering_by_layer={k: 0.1 for k in IMPEDANCE} | {"floor": math.nan})


def test_scattering_follows_each_bounce_material(settings: RoomShellImportSettings) -> None:
    """只有天花板散射 0.5、其他 0：鏡面那一路每條路徑留下 √0.5 的天花板次數次方。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings, reflection_order_k=2)
    scattering = {layer: 0.0 for layer in IMPEDANCE} | {"ceiling": 0.5}
    lane = solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C,
                                      rho_c_pa_s_per_m=RHO_C, frequencies_hz=FREQUENCIES,
                                      impedance_by_layer=IMPEDANCE, scattering_by_layer=scattering)
    paths = prepared.paths
    pressure = path_pressures(paths, BounceImpedance.by_layer(
        paths, np.array([[complex(IMPEDANCE[layer])] * len(FREQUENCIES) for layer in paths.layers])),
                              RHO_C, C, np.array(FREQUENCIES))
    ceiling = paths.layers.index("ceiling")
    hits = (paths.bounce_layer == ceiling).sum(axis=1)
    expected = (pressure[1:] * math.sqrt(0.5) ** hits[1:, None]).sum(axis=0)
    assert np.allclose(lane.reflected_energy, np.abs(expected) ** 2, rtol=1e-12, atol=0)
    assert 0.0 < lane.scattering[0] < 0.5


def test_missing_impedance_names_the_layers(settings: RoomShellImportSettings) -> None:
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings, reflection_order_k=1)
    with pytest.raises(ValueError, match="ceiling"):
        solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                   frequencies_hz=FREQUENCIES,
                                   impedance_by_layer={k: v for k, v in IMPEDANCE.items() if k != "ceiling"})


def test_path_table_round_trips_through_a_file(settings: RoomShellImportSettings, tmp_path: Path) -> None:
    table = shell_path_table(_faces(_shoebox_shell(2, (_cloud(),)), settings), SOURCE, RECEIVER, max_order=2,
                             tol_m=TOL)
    target = tmp_path / "paths.npz"
    save_path_table(table, target)
    loaded = load_path_table(target)
    assert loaded.layers == table.layers and loaded.max_order == table.max_order
    assert loaded.source == table.source and loaded.receiver == table.receiver
    for name in ("order", "dist_m", "bounce_layer", "bounce_plane", "bounce_cos", "bounce_points", "departure"):
        assert np.array_equal(getattr(loaded, name), getattr(table, name))


def test_owner_test_room_path_table(settings: RoomShellImportSettings) -> None:
    """KKT 的測試房（32 個平面、天雲、凸出的吸音板）：兩支喇叭到主聽位的有效路徑逐階數目釘住。"""
    room = read_rhino_room(TEST_ROOM, settings.max_file_bytes, settings.coplanar_angle_deg, settings.weld_m)
    faces = _faces(room, settings)
    assert faces.plane_count == 32 and not faces.shell_convex
    seat = room.seats[0].position
    counts = []
    for speaker in room.speakers:
        table = shell_path_table(faces, speaker.position, seat, max_order=3, tol_m=TOL)
        counts.append((np.bincount(table.order).tolist(), table.blocked_count))
        assert np.all(table.dist_m[1:] > table.dist_m[0])
        assert np.all((table.bounce_cos[table.bounce_layer >= 0] > 0) & (table.bounce_cos[table.bounce_layer >= 0] <= 1))
    assert counts == [([1, 6, 18, 34], 86), ([1, 6, 17, 32], 119)]


def _l_shaped_room() -> RoomShell:
    """6×4×3 公尺扣掉 x≥3、y≥2 那一角的 L 形外殼（不是凸的），法線朝內。"""
    outline = [(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (3.0, 2.0), (3.0, 4.0), (0.0, 4.0)]
    fan = [(outline[0], outline[i], outline[i + 1]) for i in range(1, len(outline) - 1)]
    triangles = []
    for a, b, c in fan:
        triangles.append(LayerTriangle("floor", (a[0], a[1], 0.0), (b[0], b[1], 0.0), (c[0], c[1], 0.0)))
        triangles.append(LayerTriangle("ceiling", (a[0], a[1], H), (c[0], c[1], H), (b[0], b[1], H)))
    for index, (p, q) in enumerate(zip(outline, outline[1:] + outline[:1], strict=True)):
        low_p, low_q, high_q, high_p = (p[0], p[1], 0.0), (q[0], q[1], 0.0), (q[0], q[1], H), (p[0], p[1], H)
        triangles.extend((LayerTriangle(f"w{index}", low_p, high_q, low_q),
                          LayerTriangle(f"w{index}", low_p, high_p, high_q)))
    return RoomShell("m", tuple(triangles), (), (), ())


def test_points_outside_a_non_convex_room_are_refused(settings: RoomShellImportSettings) -> None:
    """審查抓到的：L 形房的聲源放在牆外、貼在牆上、或放進缺掉的那一角，都要擋下，不能默默算。"""
    faces = _faces(_l_shaped_room(), settings)
    assert not faces.shell_convex
    table = shell_path_table(faces, (1.0, 1.0, 1.2), (4.5, 1.0, 1.1), max_order=2, tol_m=TOL)
    assert table.path_count > 1
    for outside in ((-0.2, 1.0, 1.2), (0.0, 1.0, 1.2), (4.5, 3.0, 1.2)):
        with pytest.raises(ValueError, match="不在房間裡面"):
            shell_path_table(faces, outside, (1.0, 1.0, 1.1), max_order=1, tol_m=TOL)


def test_thin_panel_on_a_wall_keeps_its_own_reflection(settings: RoomShellImportSettings) -> None:
    """審查抓到的：4 毫米薄板貼在 y=0 牆上，在共平面界線（5 毫米）以內也不准跟牆併成一面，板子正面的反射要在。"""
    panel = Solid("薄板", tuple(_box((1.0, 0.0, 0.5), (5.0, 0.004, 2.5), 1, inward=False,
                                     names={wall: "Panel" for wall in IMPEDANCE})))
    faces = _faces(_shoebox_shell(2, (panel,)), settings)
    table = shell_path_table(faces, SOURCE, RECEIVER, max_order=1, tol_m=TOL)
    first = [faces.layers[int(layer)] for layer in table.bounce_layer[table.order == 1, 0]]
    assert "Panel" in first


def test_floor_to_ceiling_pillar_hides_the_floor_and_ceiling_under_it(settings: RoomShellImportSettings) -> None:
    """審查抓到的：落地頂天的柱子，柱底下的地板與柱頂上的天花板彼此看得到是漏能量；它們要整片看不到任何一格。"""
    pillar = _cloud((2.0, 1.0, 0.0), (4.0, 3.0, H), "柱子")
    faces = _faces(_shoebox_shell(1, (pillar,)), settings)
    geometry = shell_late_geometry(faces)
    under = ((geometry.centroids[:, 0] > 2.0) & (geometry.centroids[:, 0] < 4.0) & (geometry.centroids[:, 1] > 1.0)
             & (geometry.centroids[:, 1] < 3.0) & ((geometry.centroids[:, 2] < 1e-9) | (geometry.centroids[:, 2] > H - 1e-9)))
    leaked = geometry.form_factors[np.ix_(under, under)].sum() if under.any() else 0.0
    assert leaked == pytest.approx(0.0, abs=1e-12)
    assert geometry.hidden_area_m2 >= 8.0 - 1e-9


def test_normalization_copy_matches_the_shoebox_lane_bit_for_bit() -> None:
    """正規化那一段是從長方體那一路抄來的：同一份中心點原始值餵兩邊，結果要逐位相同。"""
    patches = late_energy._patch_geometry(Room(L, W, H), 6)
    displacement = patches.centroids[None, :, :] - patches.centroids[:, None, :]
    distance_squared = np.sum(displacement * displacement, axis=-1)
    valid = distance_squared > 1e-12
    safe = np.where(valid, distance_squared, 1.0)
    direction = displacement * np.where(valid, 1.0 / np.sqrt(safe), 0.0)[..., None]
    cos_i = np.einsum("ik,ijk->ij", patches.normals, direction)
    cos_j = np.einsum("jk,ijk->ij", patches.normals, -direction)
    raw = cos_i * cos_j * patches.areas[None, :] / (np.pi * safe)
    raw = np.where(valid & (raw > 0.0), raw, 0.0)
    assert np.array_equal(normalized_form_factors(raw, patches.areas), late_energy._form_factors(patches))


# ── Astra 補審（12-01）自訂房間高音那一路的七個高風險洞，各一題 ─────────────────────


def _rotated(room: RoomShell, degrees: float) -> RoomShell:
    """整間房（外殼連同造型）繞垂直軸轉 ``degrees`` 度。"""
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)

    def turn(point: Corner) -> Corner:
        return (cos * point[0] - sin * point[1], sin * point[0] + cos * point[1], point[2])

    def moved(triangles: tuple[LayerTriangle, ...]) -> tuple[LayerTriangle, ...]:
        return tuple(LayerTriangle(t.layer, turn(t.a), turn(t.b), turn(t.c)) for t in triangles)

    return RoomShell(room.units, moved(room.shell), tuple(Solid(s.name, moved(s.triangles)) for s in room.solids),
                     (), ())


def test_panel_back_stays_hidden_when_the_room_is_rotated(settings: RoomShellImportSettings) -> None:
    """#1319-1：貼牆板連同房間轉 45°，板背跟牆共平面只差捨入，不准因此變成看得到（修前板背 1 m² 全算看得到）。"""
    room = _shoebox_shell(1, (_panel_with_back("Back"),))
    straight = shell_late_geometry(_faces(room, settings))
    turned = shell_late_geometry(_faces(_rotated(room, 45.0), settings))
    assert dict(zip(turned.layers, turned.layer_areas(), strict=True))["Back"] == 0.0
    assert turned.hidden_area_m2 == pytest.approx(straight.hidden_area_m2, rel=1e-12)


def test_scattering_off_faces_that_do_not_reflect_at_normal_incidence_goes_to_the_late_column(
        settings: RoomShellImportSettings) -> None:
    """#1319-2 要守的事：早期扣掉的反射不准憑空不見。六面阻抗都等於 ρc（垂直入射不反射、斜入射照樣反射），
    散射 0→1：一階反射全部散掉，晚期那一欄照合成散射 1 整份接手（修前合成散射 0、晚期不變，能量憑空不見；
    #1319-2 改成早期不扣，又讓反射跟著阻抗差 1e-6 整條出現或消失，見下一題）。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings, reflection_order_k=1)
    lanes = [solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C,
                                        rho_c_pa_s_per_m=RHO_C, frequencies_hz=FREQUENCIES,
                                        impedance_by_layer={k: RHO_C for k in IMPEDANCE},
                                        scattering_by_layer={k: value for k in IMPEDANCE})
             for value in (0.0, 1.0)]
    assert min(lanes[0].reflected_energy) > 0.0
    assert lanes[1].reflected_energy == (0.0,) * len(FREQUENCIES)
    assert lanes[1].scattering == (1.0,) * len(FREQUENCIES)
    assert all(after > before for before, after in zip(lanes[0].late_energy, lanes[1].late_energy, strict=True))


@pytest.mark.parametrize("matched", ["every-face", "floor-only"])
def test_scattering_handover_does_not_jump_when_the_impedance_crosses_rho_c(
        settings: RoomShellImportSettings, matched: str) -> None:
    """Astra 補審 #1480 第一輪第 4 條：只有地板散射 1，阻抗 413 與 413±1e-6 兩邊結果要連續。修前權重剛好是 0 的那一格
    早期不扣，反射整條出現或消失（六面都 413：幾何能量 0.2065 對 0.1656；只有地板 413：0.0629 對 0.0551）。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings, reflection_order_k=1)

    def lane(z: float) -> tuple[tuple[float, ...], ...]:
        impedance = {k: z for k in IMPEDANCE} if matched == "every-face" else IMPEDANCE | {"floor": z}
        result = solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C,
                                            rho_c_pa_s_per_m=RHO_C, frequencies_hz=FREQUENCIES,
                                            impedance_by_layer=impedance,
                                            scattering_by_layer={k: 0.0 for k in IMPEDANCE} | {"floor": 1.0})
        return result.reflected_energy, result.late_energy, result.geometric_energy

    exact = lane(RHO_C)
    for nearby in (lane(RHO_C + 1e-6), lane(RHO_C - 1e-6)):
        for column, near in zip(exact, nearby, strict=True):
            assert np.allclose(column, near, rtol=1e-6, atol=0.0)


def test_late_column_weights_scattering_by_diffuse_reflected_energy(settings: RoomShellImportSettings) -> None:
    """逐面扣散射時，晚期那一欄的合成散射照「晚期看得到的面積 × (1 − 無規入射吸音率)」加權——吸音率就是晚期那一欄
    自己用的那一個。阻抗剛好是 ρc 的地板垂直入射不反射，在漫射場裡照樣反射一成左右，它的散射要算進去。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings, reflection_order_k=1)
    impedance = IMPEDANCE | {"floor": RHO_C}
    scattering = {"floor": 1.0, "ceiling": 0.5, "x0": 0.0, "xL": 0.2, "y0": 0.0, "yL": 0.3}
    lane = solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                      frequencies_hz=FREQUENCIES, impedance_by_layer=impedance,
                                      scattering_by_layer=scattering)
    alpha = impedance_absorption_rows({k: (complex(z),) * len(FREQUENCIES) for k, z in impedance.items()}, RHO_C)
    areas = dict(zip(prepared.late.layers, prepared.late.layer_areas(), strict=True))
    for index, value in enumerate(lane.scattering):
        weights = {k: areas[k] * (1.0 - alpha[k][index]) for k in IMPEDANCE}
        assert value == pytest.approx(sum(weights[k] * scattering[k] for k in IMPEDANCE) / sum(weights.values()),
                                      rel=1e-12)
    assert weights["floor"] > 0.0
    early = solve_shell_early_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                   frequencies_hz=FREQUENCIES, impedance_by_layer=impedance,
                                   scattering_by_layer=scattering)
    assert early.scattering == lane.scattering
    assert early.reflected_energy == lane.reflected_energy


def test_bare_wall_the_late_sampling_misses_still_scatters_its_reflection(settings: RoomShellImportSettings) -> None:
    """Astra 補審 #1480 第一輪第 3 條：鏡像法路徑打到一塊裸牆，晚期取樣卻漏掉那一塊（Astra 的房是板背離牆 5 mm、
    喇叭與座位 y=0.025 的夾縫；那種房晚期分格平衡要算好幾分鐘，這裡直接把那一塊在晚期的面積記成 0 重現同一件事）。
    那一塊散射 0→1，打到它的那一條反射要散掉（修前不變）；它自己一個圖層、或跟整面牆同名，早期結果一樣
    （修前改圖層名反射就消失）。"""
    def room(name: str) -> RoomShell:
        # y0 那面牆左下那一格（x<3、z<1.5）是一階 y0 反射點所在的那一塊。
        triangles = tuple(
            LayerTriangle(name, t.a, t.b, t.c)
            if t.layer == "y0" and (t.a[0] + t.b[0] + t.c[0]) / 3 < 3.0 and (t.a[2] + t.b[2] + t.c[2]) / 3 < 1.5
            else t for t in _box((0, 0, 0), (L, W, H), 2, inward=True))
        return RoomShell("m", triangles, (), (), ())

    def missed(prepared: ShellAcoustics, layer: str) -> ShellAcoustics:
        late = prepared.late
        cell = ((late.patch_layer == late.layers.index(layer)) & (late.centroids[:, 0] < 3.0)
                & (late.centroids[:, 2] < 1.5))
        return replace(prepared, late=replace(late, areas=np.where(cell, 0.0, late.areas)))

    own = missed(prepare_shell_acoustics(room("Bare"), SOURCE, RECEIVER, settings, reflection_order_k=1), "Bare")
    shared = missed(prepare_shell_acoustics(room("y0"), SOURCE, RECEIVER, settings, reflection_order_k=1), "y0")
    assert dict(zip(own.late.layers, own.late.layer_areas(), strict=True))["Bare"] == 0.0
    bare = own.faces.layers.index("Bare")
    path = int(np.flatnonzero(own.paths.bounce_layer[:, 0] == bare)[0])

    def pressures(prepared: ShellAcoustics, layer: str,
                  value: float) -> np.ndarray[tuple[int, int], np.dtype[np.complex128]]:
        return scattered_path_pressures(prepared=prepared, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                        frequencies_hz=FREQUENCIES, impedance_by_layer=IMPEDANCE | {"Bare": 1500.0},
                                        scattering_by_layer={k: 0.1 for k in IMPEDANCE} | {layer: value})

    assert np.all(np.abs(pressures(own, "Bare", 0.0)[path]) > 0.0)
    assert np.all(pressures(own, "Bare", 1.0)[path] == 0.0)
    assert np.allclose(pressures(own, "Bare", 0.5)[path], pressures(own, "Bare", 0.0)[path] * math.sqrt(0.5),
                       rtol=1e-12, atol=0.0)
    shared_path = int(np.flatnonzero(shared.paths.bounce_layer[:, 0] == shared.faces.layers.index("y0"))[0])
    for value in (0.5, 1.0):
        assert np.array_equal(pressures(own, "Bare", value)[path], pressures(shared, "y0", value)[shared_path])


@pytest.mark.parametrize(("low", "high", "grid"), [(3.0, 3.1, 1), (2.75, 2.85, 2)], ids=["on-grid", "off-grid"])
def test_material_behind_a_sealed_partition_does_not_reach_the_seat(settings: RoomShellImportSettings, low: float,
                                                                     high: float, grid: int) -> None:
    """#1311-1：落地頂天、牆到牆的隔牆把房間封成兩半；隔牆另一側（xL 那面牆）換材料，聽位的晚期能量不准動
    （修前 2000→40000 Pa·s/m 晚期 0.0568→0.0855）。隔牆沒對齊分格線（地板同一格的取樣點落在兩側）也一樣
    （審查第二輪第 1 條：第一版按格判連通，0.0485→0.0763）。不給聽位就算不了，要說人話停下來。
    對齊格線時留下那一塊的空氣體積正好是 3×4×3＝36 m³（第二輪第 4 條：殘響時間要配這一塊的體積）。"""
    partition = _cloud((low, 0.0, 0.0), (high, W, H), "隔牆")
    room = _shoebox_shell(grid, (partition,))
    seat = (1.6, 2.1, 1.4)
    prepared = prepare_shell_acoustics(room, (1.0, 1.0, 1.0), seat, settings, reflection_order_k=1)
    late = [solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C,
                                       rho_c_pa_s_per_m=RHO_C, frequencies_hz=FREQUENCIES,
                                       impedance_by_layer=IMPEDANCE | {"xL": value, "Cloud": 3000.0}).late_energy
            for value in (2000.0, 40000.0)]
    assert late[0] == late[1]
    assert dict(zip(prepared.late.layers, prepared.late.layer_areas(), strict=True))["xL"] == 0.0
    if grid == 1:
        assert prepared.late.space_volume_m3 == pytest.approx(low * W * H, rel=1e-12)
    with pytest.raises(ValueError, match="互不相通"):
        shell_late_geometry(_faces(room, settings))
    assert _faces(_shoebox_shell(1), settings).plane_count == 6
    assert shell_late_geometry(_faces(_shoebox_shell(1), settings)).space_volume_m3 is None


def test_one_face_that_does_not_reflect_at_normal_incidence_hands_its_scattering_to_the_late_column(
        settings: RoomShellImportSettings) -> None:
    """#1319-2 審查第二輪第 5 條那一間：只有天花板會反射（3000），其餘五面阻抗等於 ρc。地板散射 0→1：地板那一條
    斜入射反射散掉，晚期那一欄的合成散射把地板算進去、接手那一份（第一版地板在合成散射裡權重是 0，反射不見、晚期
    不接；#1319-2 改成早期不扣，地板散射 1 反射照樣留著）。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings, reflection_order_k=1)
    impedance = {k: RHO_C for k in IMPEDANCE} | {"ceiling": 3000.0}
    scattering = [{k: 0.0 for k in IMPEDANCE} | {"floor": value} for value in (0.0, 1.0)]
    pressures = [scattered_path_pressures(prepared=prepared, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                          frequencies_hz=(250.0,), impedance_by_layer=impedance,
                                          scattering_by_layer=chosen) for chosen in scattering]
    lanes = [solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                        frequencies_hz=(250.0,), impedance_by_layer=impedance,
                                        scattering_by_layer=chosen) for chosen in scattering]
    floor = prepared.faces.layers.index("floor")
    path = int(np.flatnonzero(prepared.paths.bounce_layer[:, 0] == floor)[0])
    assert abs(pressures[0][path, 0]) > 0.0
    assert pressures[1][path, 0] == 0.0
    assert lanes[0].scattering == (0.0,) and lanes[1].scattering[0] > 0.0
    assert lanes[1].late_energy[0] > lanes[0].late_energy[0]


def test_form_factors_that_cannot_balance_are_refused() -> None:
    """#1311-2：只看得到彼此、面積又不相等的兩群格子平衡不了；修前默默交出列和 2 與 0.5 的形狀因子。"""
    raw = np.array([[0.0, 0.5, 0.5], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="平衡不了"):
        normalized_form_factors(raw, np.array([1.0, 2.0, 2.0]))


def _folded_front_wall(depth: float) -> RoomShell:
    """6×4×3 公尺的封閉房間，前牆（y=0）在 x=3 往房內折 ``depth`` 公尺（兩半夾角不到半度，照共平面界線會併成一面）。
    平面輪廓 (0,0)(3,depth)(6,0)(6,4)(0,4)，地板、天花板從折點扇形拆，邊都接得起來（審查第二輪：第一版有開邊）。"""
    outline = [(0.0, 0.0), (3.0, depth), (6.0, 0.0), (6.0, W), (0.0, W)]
    triangles = []
    for b, c in ((outline[2], outline[3]), (outline[3], outline[4]), (outline[4], outline[0])):
        a = outline[1]
        triangles.append(LayerTriangle("floor", (a[0], a[1], 0.0), (b[0], b[1], 0.0), (c[0], c[1], 0.0)))
        triangles.append(LayerTriangle("ceiling", (a[0], a[1], H), (c[0], c[1], H), (b[0], b[1], H)))
    for index, (p, q) in enumerate(zip(outline, outline[1:] + outline[:1], strict=True)):
        layer = "front" if index < 2 else f"w{index}"
        low_p, low_q, high_q, high_p = (p[0], p[1], 0.0), (q[0], q[1], 0.0), (q[0], q[1], H), (p[0], p[1], H)
        triangles.extend((LayerTriangle(layer, low_p, high_q, low_q), LayerTriangle(layer, low_p, high_p, high_q)))
    return RoomShell("m", tuple(triangles), (), (Placement("SPK_BOOKSHELF", (1.0, 1.0, 1.1), (0.0, 1.0, 0.0)),),
                     (Placement("SEAT_MAIN", (3.0, 3.0, 1.2), (0.0, -1.0, 0.0)),))


def test_shallow_fold_in_a_wall_keeps_points_in_front_of_the_real_wall(settings: RoomShellImportSettings) -> None:
    """#1311-3：前牆往房內折 3 mm，照共平面界線（5 mm）併成一面、擬合平面在折線中間。兩個點放在擬合平面前面、
    真牆後面那一段裡，直線從折進來的牆後面穿過去；修前 3.6 m 穿牆直達聲照算。現在聲源、聽位要在那一面成員頂點
    最凸出的地方前面，否則當成貼在牆上擋下。離牆遠的一般喇叭、聽位照常有路徑；淺折牆照設計當成一面平牆反射。"""
    room = _folded_front_wall(0.003)
    assert check_room_shell(room, settings).ok
    faces = _faces(room, settings)
    front = faces.plane_of[faces.layer_of == faces.layers.index("front")]
    assert len(set(front.tolist())) == 1
    assert float(faces.plane_front[front[0]]) == pytest.approx(0.0015, abs=1e-12)
    with pytest.raises(ValueError, match="不在房間裡面"):
        shell_path_table(faces, (1.0, 0.0025, 1.2), (5.0, 0.0025, 1.2), max_order=1, tol_m=TOL)
    assert shell_path_table(faces, SOURCE, RECEIVER, max_order=1, tol_m=TOL).path_count == 7


def test_finely_meshed_box_merges_back_to_whole_faces(settings: RoomShellImportSettings) -> None:
    """#1311-4：每面切 64×64 格的長方體（49,152 個三角形，修前第一個密集矩陣就 18 GiB）併回大面再切，
    格數跟每面一格的同一間房一樣；拼不成凸多邊形的碎面超過格數上限就說人話停下來。"""
    fine = shell_late_geometry(_faces(_shoebox_shell(64), settings))
    coarse = shell_late_geometry(_faces(_shoebox_shell(1), settings))
    assert fine.patch_count == coarse.patch_count
    assert np.array_equal(fine.layer_areas(), coarse.layer_areas())
    scattered = _shoebox_shell(8)
    every_own_layer = RoomShell("m", tuple(LayerTriangle(f"m{i}", t.a, t.b, t.c) for i, t in enumerate(scattered.shell)),
                                (), (), ())
    with pytest.raises(ValueError, match="超過上限 500 格"):
        shell_late_geometry(_faces(every_own_layer, settings), max_patches=500)


def test_huge_room_is_refused_before_it_is_cut(settings: RoomShellImportSettings) -> None:
    """審查第二輪第 8 條：200×200×3 公尺、只有 12 個三角形的房間，照 1 公尺分格至少要十幾萬格；
    不准先切到記憶體不夠，面積一算就知道超過上限。"""
    huge = RoomShell("m", tuple(_box((0, 0, 0), (200.0, 200.0, H), 1, inward=True)), (), (), ())
    with pytest.raises(ValueError, match="至少要切"):
        shell_late_geometry(_faces(huge, settings))


def _prism(sides: int, radius: float = 3.0) -> RoomShell:
    """正 ``sides`` 邊形底的直立柱形房間（每面牆一個平面），法線朝內。"""
    ring = [(radius * math.cos(2 * math.pi * k / sides), radius * math.sin(2 * math.pi * k / sides))
            for k in range(sides)]
    triangles = []
    for k in range(1, sides - 1):
        a, b, c = ring[0], ring[k], ring[k + 1]
        triangles.append(LayerTriangle("floor", (a[0], a[1], 0.0), (b[0], b[1], 0.0), (c[0], c[1], 0.0)))
        triangles.append(LayerTriangle("ceiling", (a[0], a[1], H), (c[0], c[1], H), (b[0], b[1], H)))
    for k in range(sides):
        p, q = ring[k], ring[(k + 1) % sides]
        triangles += [LayerTriangle("wall", (p[0], p[1], 0.0), (q[0], q[1], H), (q[0], q[1], 0.0)),
                      LayerTriangle("wall", (p[0], p[1], 0.0), (p[0], p[1], H), (q[0], q[1], H))]
    return RoomShell("m", tuple(triangles), (), (), ())


def test_image_source_fuse_trips_before_the_level_is_built(settings: RoomShellImportSettings) -> None:
    """#1311-5：102 面的柱形房第三階約一百萬個鏡像源；保險絲兩萬個時要在建那一階之前停，
    修前先把整階建好（峰值 110 MB）才數，面再多一點就是 MemoryError 而不是人話。"""
    faces = _faces(_prism(100), settings)
    assert faces.plane_count == 102
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="鏡像源超過 20000 個"):
            shell_path_table(faces, (0.3, 0.2, 1.2), (-0.5, 0.4, 1.1), max_order=3, tol_m=TOL, max_images=20_000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 40e6


# ── Astra 再審 #1480（12-02）：修補後還在的三個高風險洞，各一題 ──────────────────────────────


@pytest.mark.parametrize("lift", [-100.0, 0.0, 100.0])
def test_seat_side_volume_does_not_depend_on_where_the_room_sits(settings: RoomShellImportSettings,
                                                                 lift: float) -> None:
    """r1-1：3×2×1.5 公尺的房、隔牆封住 x=1.24 以外；天花板一個三角形改成三片扇形，地板與天花留下的取樣點就差一點、
    沒圍成封閉面。整間房上下平移 100 公尺，第一版留下那一塊的體積從 −0.10 跳到 7.19 m³（真值 1.24×2×1.5＝3.72），
    殘響時間跟著變負。體積跟座標系無關、而且離真值不遠。"""
    shell = _box((0.0, 0.0, lift), (3.0, 2.0, lift + 1.5), 1, inward=True)
    fan = next(triangle for triangle in shell if triangle.layer == "ceiling")
    shell.remove(fan)
    middle = np.mean((fan.a, fan.b, fan.c), axis=0)
    hub = (float(middle[0]), float(middle[1]), float(middle[2]))
    shell.extend(LayerTriangle("ceiling", first, second, hub)
                 for first, second in ((fan.a, fan.b), (fan.b, fan.c), (fan.c, fan.a)))
    partition = _cloud((1.24, 0.0, lift), (1.35, 2.0, lift + 1.5), "隔牆")
    room = RoomShell("m", tuple(shell), (partition,), (), ())
    geometry = shell_late_geometry(_faces(room, settings), listener=(0.65, 0.7, lift + 0.72))
    assert geometry.space_volume_m3 == pytest.approx(3.5171296, rel=1e-6)
    assert geometry.space_volume_m3 == pytest.approx(1.24 * 2.0 * 1.5, rel=0.06)


def test_seat_sealed_in_a_corner_too_small_to_sample_is_refused(settings: RoomShellImportSettings) -> None:
    """r1-2：原點角落一塊斜板把聲源與聽位封在 0.24 公尺的小角落裡，角落小到沒有取樣點落進去，看得到彼此的取樣點
    全在外面、只連成一塊；第一版就跳過聽位那一塊的檢查，拿外面那一間算，外面 xL 牆換材料聽位晚期 0.30→0.51。
    聽位看不到任何取樣點就要說人話停下來，不准拿外面那一間的牆算。"""
    low: list[Corner] = [(0.24, 0.0, 0.0), (0.0, 0.24, 0.0), (0.0, 0.0, 0.24)]
    high: list[Corner] = [(0.31, 0.0, 0.0), (0.0, 0.31, 0.0), (0.0, 0.0, 0.31)]
    plate = [LayerTriangle("inner", low[0], low[2], low[1]), LayerTriangle("outer", high[0], high[1], high[2])]
    for k in range(3):
        n = (k + 1) % 3
        plate += [LayerTriangle("rim", low[k], low[n], high[n]), LayerTriangle("rim", low[k], high[n], high[k])]
    room = RoomShell("m", tuple(_box((0.0, 0.0, 0.0), (3.0, 2.0, 1.5), 1, inward=True)),
                     (Solid("封角", tuple(plate)),),
                     (Placement("SPK_BOOKSHELF", (0.12, 0.02, 0.02), (0.0, 1.0, 0.0)),),
                     (Placement("SEAT_MAIN", (0.02, 0.12, 0.02), (0.0, -1.0, 0.0)),))
    assert check_room_shell(room, settings).ok
    with pytest.raises(ValueError, match="聽位看不到房間的任何一面"):
        shell_late_geometry(_faces(room, settings), listener=(0.02, 0.12, 0.02))


def test_merging_a_folded_wall_does_not_open_the_panel_behind_it(settings: RoomShellImportSettings) -> None:
    """r2-N1：前牆 3 mm 淺折（匯入時兩半照畫圖誤差併成一個平面），一塊板子斜斜貼著它（背面離牆 0.5～2.5 mm）。
    格數超過上限、走「併回大面」那一支時，第一版把折牆換成凸包的扇形三角形，從折線前面切過去、跑到板子背後，
    被封住的 4 m² 板背就跟房間交換能量，換板背材料聽位晚期 0.0759→0.0922。不真的平的那一組不准併：寧可說格數
    超過上限停下來，也不准把板背打開。"""
    def shear(point: Corner) -> Corner:
        return (point[0], point[1] + 0.001 * point[0], point[2])

    parts = _box((0.5, 0.0, 0.5), (2.5, 0.1, 2.5), 1, inward=False, names={"y0": "back", "yL": "face"})
    panel = Solid("板子", tuple(LayerTriangle(p.layer, shear(p.a), shear(p.b), shear(p.c)) for p in parts))
    room = RoomShell("m", _folded_front_wall(0.003).shell, (panel,), (), ())
    faces = _faces(room, settings)
    roomy = shell_late_geometry(faces, patch_edge_m=2.0, listener=(4.0, 2.0, 1.0))
    assert dict(zip(roomy.layers, roomy.layer_areas(), strict=True))["back"] == 0.0
    with pytest.raises(ValueError, match="超過上限 176 格"):
        shell_late_geometry(faces, patch_edge_m=2.0, max_patches=176, listener=(4.0, 2.0, 1.0))


def _hinged_front_wall(depth: float) -> RoomShell:
    """跟 :func:`_folded_front_wall` 同一個形狀，但前牆兩半是兩個圖層（兩種材料），每一半各自真的平。"""
    room = _folded_front_wall(depth)
    keep = tuple(triangle for triangle in room.shell if triangle.layer != "front")
    halves = (_quad("front_a", (0.0, 0.0, 0.0), (0.0, 0.0, H), (3.0, depth, 0.0), 2)
              + _quad("front_b", (3.0, depth, 0.0), (0.0, 0.0, H), (3.0, -depth, 0.0), 2))
    return RoomShell("m", keep + tuple(halves), (), (), ())


def test_each_flat_half_of_a_folded_wall_still_merges(settings: RoomShellImportSettings) -> None:
    """Fable 審 r2-N1 修補第 1 點：前牆 3 mm 淺折、兩半是兩種材料，匯入時兩半併成一個平面（法向是兩半平均）。
    上一版拿那個平均法向量每一組平不平，每一半各差 1.5 mm、都不准併：格數超過上限停下來，以前算得出來的房間被拒。
    每一組照它自己擬合的平面量，兩半各自是平的，照常併。"""
    faces = _faces(_hinged_front_wall(0.003), settings)
    assert faces.plane_count == 6
    shell_late_geometry(faces, patch_edge_m=4.0, max_patches=40)


def test_single_precision_room_away_from_the_origin_still_merges(settings: RoomShellImportSettings) -> None:
    """Fable 審 r2-N1 修補第 2 點：Rhino 網格頂點存單精度。每面切 16×16 的長方體轉一個角度、離原點 20 m，
    座標存成單精度：每一面的高低差有 3～4 µm（比長度容差 1 µm 大），上一版一組都不併，3072 格超過上限被拒。
    容差加上單精度進位，照常併到 832 格。"""
    a, b = math.radians(33.3), math.radians(17.0)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(b), -math.sin(b)], [0.0, math.sin(b), math.cos(b)]]) @ np.array(
        [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])

    def moved(point: Corner) -> Corner:
        x, y, z = (turn @ np.array(point) + np.array((20.1, 30.3, 0.7))).astype(np.float32)
        return (float(x), float(y), float(z))

    room = _shoebox_shell(16)
    shell = RoomShell("m", tuple(LayerTriangle(t.layer, moved(t.a), moved(t.b), moved(t.c)) for t in room.shell),
                      (), (), ())
    geometry = shell_late_geometry(_faces(shell, settings), patch_edge_m=2.0, max_patches=900)
    assert geometry.patch_count == 832


def _stacked_triangle_partitions(settings: RoomShellImportSettings, shift: float) -> set[frozenset[frozenset[float]]]:
    """同一物件三個等面積水平三角形，高 0.500、0.504、0.508；六種排列各分一次組，回每一種的分割（用高度認三角形）。"""
    heights = (0.500, 0.504, 0.508)
    corners = np.array([[[shift, shift, z + shift], [1 + shift, shift, z + shift], [shift, 1 + shift, z + shift]]
                        for z in heights])
    partitions = set()
    for order in itertools.permutations(range(3)):
        plane_of = shell_faces_module._group_planes(corners[list(order)], np.zeros(3, dtype=np.int64),
                                                    settings.coplanar_angle_deg, settings.coplanar_offset_m)
        groups: dict[int, set[float]] = {}
        for position, plane in zip(order, plane_of.tolist(), strict=True):
            groups.setdefault(plane, set()).add(heights[position])
        partitions.add(frozenset(frozenset(members) for members in groups.values()))
    return partitions


def test_plane_grouping_does_not_depend_on_triangle_order(settings: RoomShellImportSettings) -> None:
    """#1301-3：自訂房間那一路的共平面分組（只比分割、不比組號）跟三角形輸入順序無關（修前六種排列得 2、2、1、1、2、2 組）；
    整體平移 1000 公尺分割也一樣（控制組）。"""
    here = _stacked_triangle_partitions(settings, 0.0)
    assert len(here) == 1
    assert _stacked_triangle_partitions(settings, 1000.0) == here


_LOSSLESS = complex(0.0, 900.0)  # 實部 0（剛性背板加空氣腔那種只存不吸）：2-17 起吸音率恰為 0


def test_late_energy_refuses_a_frequency_where_no_visible_face_absorbs(settings: RoomShellImportSettings) -> None:
    """#1468 包戊 F1：每一個圖層都是實部 0 的阻抗，看得到的每一格吸音率都是 0，I−T 奇異。

    修前殼那一路默默回約 4.8e15 的假數字；要清楚說沒有任何一面會吸音，不准是 LinAlgError、不准回數字。
    """
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings)
    lossless = {layer: _LOSSLESS for layer in IMPEDANCE}
    with pytest.raises(ValueError, match="沒有任何一面會吸音，晚期能量算不出來") as excinfo:
        solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                   frequencies_hz=FREQUENCIES, impedance_by_layer=lossless)
    assert not isinstance(excinfo.value, np.linalg.LinAlgError)


def test_late_energy_with_one_lossless_layer_is_still_finite(settings: RoomShellImportSettings) -> None:
    """控制組（2-17 原題）：只有天花板實部 0、吸音率 0，其他圖層會吸音，殼那一路的晚期照樣是有限的正數。"""
    prepared = prepare_shell_acoustics(_shoebox_shell(), SOURCE, RECEIVER, settings)
    lane = solve_shell_geometric_lane(prepared=prepared, source_model=OMNI, sound_speed_m_s=C, rho_c_pa_s_per_m=RHO_C,
                                      frequencies_hz=FREQUENCIES, impedance_by_layer=IMPEDANCE | {"ceiling": _LOSSLESS})
    assert len(lane.late_energy) == len(FREQUENCIES)
    assert all(math.isfinite(energy) and energy > 0.0 for energy in lane.late_energy)



def test_r6e_coincident_images_across_rounding_boundary_are_one_path() -> None:
    from aosr.physics.shell_paths import _Level, _Traced, _distinct

    images = np.zeros((2, 2, 3), dtype=np.float64)
    images[:, -1, 0] = [1.5e-6 - 1e-15, 1.5e-6 + 1e-15]
    level = _Level(np.array([[0], [1]], dtype=np.int64), images)
    traced = _Traced(np.ones(2, dtype=np.bool_), np.zeros((2, 1), dtype=np.int64),
                     np.ones((2, 1)), np.zeros((2, 1, 3)), np.zeros(2, dtype=np.bool_))
    assert _distinct(level, traced, 1e-6).tolist() == [0]


def _mainline_distinct(level: "_Level", traced: "_Traced", tol_m: float) -> "IntArray":
    """控制組：主線 73d4c0390 的 shell_paths._distinct，取自審查 cmd0.sh 的 old。"""
    keep = np.flatnonzero(traced.valid)
    keep = keep[np.lexsort(level.chains[keep].T[::-1])]
    if len(keep) < 2:
        return keep
    _, first = np.unique(np.round(level.images[keep, -1, :] / tol_m).astype(np.int64),
                         axis=0, return_index=True)
    return keep[np.sort(first)]


def _rotated_cube() -> tuple[ShellFaces, "FloatArray"]:
    """審查 cmd0.sh 的 4×4×4 方盒與平面順序，整體繞 z 軸轉 0.1 弧度。"""
    c, s = math.cos(0.1), math.sin(0.1)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    corners, normals, offsets = [], [], []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for side in (0., 4.):
            q = np.zeros(3)
            q[axis] = side
            u, v = np.eye(3)[other[0]] * 4, np.eye(3)[other[1]] * 4
            normal = np.eye(3)[axis] * (1 if side == 0 else -1)
            if np.dot(np.cross(u, v), normal) < 0:
                u, v = v, u
            corners.extend([np.array([q, q + u, q + u + v]) @ rot.T,
                            np.array([q, q + u + v, q + v]) @ rot.T])
            normals.append(rot @ normal)
            offsets.append(float(normal @ q))
    faces = ShellFaces(np.array(corners), tuple("abcdef"), np.repeat(np.arange(6), 2),
                       np.repeat(np.arange(6), 2), np.array(normals), np.array(offsets),
                       make_occluders(()), True, 12, np.ones(6, dtype=bool), np.zeros(6))
    return faces, rot


def test_rotated_cube_keeps_mainline_paths_byte_for_byte(monkeypatch: pytest.MonkeyPatch) -> None:
    """相鄰點去重會把旋轉方盒的 63 條算成 65 條；代表列也必須逐位不變。"""
    from dataclasses import fields
    from aosr.physics import shell_paths

    faces, rot = _rotated_cube()
    source, receiver = tuple(rot @ (1., 1., 1.)), tuple(rot @ (3., 3., 1.))
    actual = shell_path_table(faces, source, receiver, max_order=3, tol_m=1e-6)
    monkeypatch.setattr(shell_paths, "_distinct", _mainline_distinct)
    control = shell_path_table(faces, source, receiver, max_order=3, tol_m=1e-6)
    assert control.path_count == actual.path_count == 63
    for item in fields(actual):
        left, right = getattr(actual, item.name), getattr(control, item.name)
        if isinstance(left, np.ndarray):
            assert left.shape == right.shape and left.dtype == right.dtype
            assert left.tobytes() == right.tobytes(), item.name
        else:
            assert left == right, item.name


@pytest.mark.parametrize("points, expected", [
    ([(0., 0., 0.), (0.5e-6, 1., 0.), (1e-6, 0., 0.)], [0, 1]),
    ([(0., 0., 0.), (1e-6, 0., 0.), (2e-6, 0., 0.)], [0]),
])
def test_distinct_merges_connected_images_despite_interleaving(
        points: list[Corner], expected: list[int]) -> None:
    """遠點插在 A、C 中間不能拆群；鏈式相連也須整群保留平面序列最小列。"""
    images = np.zeros((3, 2, 3), dtype=np.float64)
    images[:, -1, :] = points
    level = _Level(np.array([[2], [0], [1]], dtype=np.int64), images)
    traced = _Traced(np.ones(3, dtype=np.bool_), np.zeros((3, 1), dtype=np.int64),
                     np.ones((3, 1)), np.zeros((3, 1, 3)), np.zeros(3, dtype=np.bool_))
    # 預期位置以平面序列排好後計：插在中間的遠點是原列 1，A/C 群代表是原列 2。
    ordered = np.array([1, 2, 0], dtype=np.int64)
    assert _distinct(level, traced, 1e-6).tolist() == ordered[expected].tolist()
