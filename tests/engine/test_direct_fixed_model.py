"""薄層網格＋材料係數 → 固定模型 → 真的解一次（#2208 A1＋A2 接進第 2.1、2.2 塊）。

參照是手算的幾何、教科書算式與正式 04 的組裝，不拿這一支自己的輸出當答案。小房是 :mod:`tests.engine._direct_case` 那間公開合成房與它的
切角版，網格只切到 100 Hz。產品檔在每一題裡才匯入：還沒有這些檔的那一版逐題紅，不是整檔收不進來。
"""
from __future__ import annotations

import cmath
import functools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.geometry.shoebox import Point, Wall
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, ConstantImpedance, FabricLayer, MicroPerforatedLayer, MountedOnWall, PerforatedLayer, PorousLayer,
    SlottedLayer, SurfaceMaterial,
)
from tests.engine import _direct_case as case
from tests.engine.test_slab_room_mesh import CORNER_CUT, CORNER_ZONES, _built, _keys, _room

if TYPE_CHECKING:
    from aosr.geometry.patch_keys import SlabRoomInput
    from aosr.geometry.slab_room_mesh import SlabMeshRules, SlabRoomTopology
    from aosr.materials.slab_coefficients import SlabCoefficients, SlabDesign, SweepCoefficients
    from aosr.physics.direct_api import FixedModel, SweepResult

AXIS = (20.0, 63.0, 125.0, 300.0)
SOLVED = (40.0, 90.0)
WALL = ConstantImpedance(impedance_pa_s_m=case.WALLS[Wall.X0])
Complex = NDArray[np.complex128]


@pytest.fixture(autouse=True)
def _double_precision() -> Iterator[None]:
    """材料層只收雙精度；產品由執行環境層在載入前開，考卷只在這一檔的每一題裡開。"""
    with jax.enable_x64():
        yield


# ---- 共用：切房、組模型、交係數、解 ----

def _rules(**given: object) -> SlabMeshRules:
    from aosr.geometry.slab_room_mesh import SlabMeshRules

    make: Callable[..., SlabMeshRules] = SlabMeshRules
    return make(**given)


class Solved:
    """一間切好的房與它的固定模型；``answer`` 換一組材料解一次。"""

    def __init__(self, room: SlabRoomInput, rules: SlabMeshRules) -> None:
        from aosr.geometry.slab_room_mesh import build_slab_room_topology
        from aosr.physics.direct_api import slab_room_model

        self.room = room
        self.topology: SlabRoomTopology = build_slab_room_topology(room, rules)
        self.fixed: FixedModel = slab_room_model(room, self.topology, density_kg_m3=case.air().air_density_kg_m3)

    @property
    def cuts(self) -> dict[str, tuple[float, ...]]:
        lined = {item.zone_key: item.cuts_m for item in self.topology.zone_cuts}
        return {zone: lined.get(zone, ()) for _, zone in self.topology.layer_keys}

    def matrix(self, key: str) -> csr_matrix[np.float64]:
        """一個係數的固定矩陣，還原成稀疏矩陣。"""
        fixed, at = self.fixed, self.fixed.coefficient_keys.index(key)
        span = slice(fixed.basis_offsets[at], fixed.basis_offsets[at + 1])
        rows = np.repeat(np.arange(fixed.size), np.diff(fixed.indptr))
        slots = fixed.basis_slots[span]
        return csr_matrix((fixed.basis_values[span], (rows[slots], fixed.indices[slots])), shape=(fixed.size, fixed.size))

    def materials(self, designs: Mapping[str, SurfaceMaterial], variables: Mapping[str, tuple[str, ...]] | None = None,
                  axis: Sequence[float] = SOLVED) -> SlabCoefficients:
        from aosr.materials.slab_coefficients import SlabCoefficients, SlabDesign, SlabLayout

        chosen = variables or {}
        made: dict[str, SlabDesign] = {zone: SlabDesign(designs[zone], zone, chosen.get(zone, ())) for zone in self.cuts}
        return SlabCoefficients(SlabLayout(self.cuts, self.fixed.coefficient_keys), made, axis, air=case.air(), ranges=case.ranges())

    def solve(self, coefficients: Complex, *, derivative: bool = False) -> SweepResult:
        from aosr.physics.direct_api import BackendSettings, DirectSolver, SolverBackend, SweepInput

        fixed = self.fixed
        backend = BackendSettings(backend=SolverBackend.CPU_PYDISO, max_relative_residual=1e-9, cpu_threads=1)
        with DirectSolver() as solver:
            return solver.solve(SweepInput(
                model_id=solver.open_model(fixed), frequencies_hz=SOLVED, frequency_unit="Hz", sources=fixed.source_keys, receivers=fixed.receiver_keys,
                coefficient_keys=fixed.coefficient_keys, coefficient_units=fixed.coefficient_units, coefficients=coefficients,
                need_derivative=derivative, backend=backend))


def _named(materials: Mapping[str, SurfaceMaterial]) -> dict[str, SurfaceMaterial]:
    """面片代號「牆@區」→ 薄層那一側的區名「牆.區」。"""
    return {name.replace("@", "."): material for name, material in materials.items()}


@functools.cache
def _small(cloth: bool = False, cuts: tuple[float, ...] = (0.05, 0.1)) -> Solved:
    return Solved(case.room_input(SOLVED, cuts={"a": cuts}), _rules(cloth_zones=frozenset({(Wall.X0, "a")}) if cloth else frozenset()))


# ---- 材料係數：手寫的教科書算式 ----

def _komatsu(frequency: float, sigma: float) -> tuple[complex, complex]:
    """小松經驗式手寫一次（正時間指數），換成剛度比與壓縮比：ρ0/ρ有效、ρ0c²/K有效。"""
    air, y = case.air(), 2.0 - math.log10(frequency / sigma)
    k0, z0 = 2.0 * math.pi * frequency / air.sound_speed_m_s, air.air_density_kg_m3 * air.sound_speed_m_s
    kc, zc = k0 * (1 + 0.0004 * y**6.2 - 0.0069j * y**4.1), z0 * (1 + 0.00027 * y**6.2 - 0.0047j * y**4.1)
    omega = 2.0 * math.pi * frequency
    return air.air_density_kg_m3 * omega / (zc * kc), air.air_density_kg_m3 * air.sound_speed_m_s**2 * kc / (omega * zc)


def _one_zone(material: SurfaceMaterial, cuts: tuple[float, ...], variables: tuple[str, ...] = ()) -> tuple[SweepCoefficients, Callable[[str], int]]:
    from aosr.materials.slab_coefficients import SlabCoefficients, SlabDesign, SlabLayout

    keys = ("wall:x0", *(f"slab:x0:{index}:{part}" for index in range(len(cuts)) for part in ("normal", "tangent", "mass")))
    found = SlabCoefficients(SlabLayout({"x0": cuts}, keys), {"x0": SlabDesign(material, "考卷", variables)}, AXIS, air=case.air(), ranges=case.ranges())
    return found.evaluate(found.baseline, derivative=bool(variables)), keys.index


SIGMA = "layer1.flow_resistivity_pa_s_m2"


@pytest.mark.parametrize("sigma", [case.BASE_SIGMA, case.ALT_SIGMA])
def test_slab_coefficients_match_the_written_formula(sigma: float) -> None:
    found, at = _one_zone(case.mounted(sigma), (0.05, 0.1), (SIGMA,))
    wanted, slopes = np.array([_komatsu(f, sigma) for f in AXIS]), found.dc_dtheta()
    assert found.parameter_keys == (f"x0.{SIGMA}",)
    # 第 0 片靠牆是空腔：恰好是空氣、不隨流阻率變；第 1 片朝房間剛好填滿棉，法向與切向一樣。
    for part in ("normal", "tangent", "mass"):
        column = at(f"slab:x0:0:{part}")
        assert np.array_equal(found.coefficients[:, column], np.ones(4)) and not slopes[:, column].any()
    for part, row in (("normal", 0), ("tangent", 0), ("mass", 1)):
        np.testing.assert_allclose(found.coefficients[:, at(f"slab:x0:1:{part}")], wanted[:, row], rtol=1e-12)
    np.testing.assert_allclose(found.coefficients[:, at("wall:x0")], np.full(4, 1.0 / case.WALLS[Wall.X0]), rtol=1e-14)
    assert not slopes[:, at("wall:x0")].any()


@pytest.mark.parametrize("sigma", [case.BASE_SIGMA, case.ALT_SIGMA])
def test_slab_derivatives_match_an_independent_central_difference(sigma: float) -> None:
    """差分用上面手寫的算式，不是同一支程式差自己。"""
    found, at = _one_zone(case.mounted(sigma), (0.05, 0.1), (SIGMA,))
    step, slopes = sigma * 1e-5, found.dc_dtheta()
    rows = np.array([[(high - low) / (2.0 * step) for high, low in zip(_komatsu(f, sigma + step), _komatsu(f, sigma - step), strict=True)] for f in AXIS])
    for part, row in (("normal", 0), ("mass", 1)):
        given, wanted = slopes[:, at(f"slab:x0:1:{part}"), 0], rows[:, row]
        assert np.all(np.abs(given - wanted) <= 1e-6 * np.abs(wanted)) and np.all(np.abs(given) > 0.0)


def test_plain_walls_are_plain_admittances() -> None:
    hard, _ = _one_zone(ConstantImpedance(impedance_pa_s_m=40000.0), ())
    np.testing.assert_allclose(hard.coefficients[:, 0], np.full(4, 1.0 / 40000.0), rtol=1e-15)
    # 剛背只有空腔：Z = −j·ρc·cot(kd)，手算。
    air = case.air()
    cavity, _ = _one_zone(Assembly(layers=(AirLayer(thickness_m=0.05),), backing="rigid"), ())
    wanted = [1.0 / (-1j * air.rho_c / cmath.tan(2.0 * math.pi * f / air.sound_speed_m_s * 0.05)) for f in AXIS]
    np.testing.assert_allclose(cavity.coefficients[:, 0], wanted, rtol=1e-10)


GAP = AirLayer(thickness_m=0.05)
BOARD = BoardLayer(surface_mass_kg_m2=5.0, resistance_pa_s_m=0.0)
MIKI = PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=16000.0, material_class="fibrous", model="miki")


@pytest.mark.parametrize("material", [
    MountedOnWall(layers=(BOARD, GAP), wall=WALL), MountedOnWall(layers=(FabricLayer(surface_mass_kg_m2=0.2, flow_resistance_pa_s_m=400.0), case.wool(), GAP), wall=WALL),
    MountedOnWall(layers=(case.wool(),), wall=WALL), MountedOnWall(layers=(MIKI, GAP), wall=WALL), MountedOnWall(layers=(case.wool(), GAP), wall=case.control()),
    case.control(), Assembly(layers=(case.wool(),), backing="air"), Assembly(layers=(BOARD, GAP), backing="rigid"),
], ids=["板", "布", "只有棉", "別的多孔模型", "原牆是構造", "剛背", "空氣背", "剛背的板"])
def test_materials_the_first_version_refused_are_solved_now(material: SurfaceMaterial) -> None:
    """第一版每一種都明拒；現在每一種都真的進到求解，而且跟原牆的答案不同、殘差過收解上限。"""
    small = _small(cloth=True)
    others = _named(case.materials())
    lined = small.solve(small.materials(others | {"x0.a": material}).evaluate((), derivative=False).coefficients)
    bare = small.solve(small.materials(others | {"x0.a": WALL}).evaluate((), derivative=False).coefficients)
    assert lined.worst_residual <= 1e-9 and np.abs(lined.pressure - bare.pressure).max() > 1e-3 * np.abs(bare.pressure).max()


# ---- 固定矩陣：面積、體積、分向 ----

CORNER_ROOM = functools.partial(_room, {"front_left.a": ((0.05,), 0.12), "front_left.b": ((0.05,), 0.12), "x0": ((0.05,), 0.1)},
                                corner_zones=CORNER_ZONES, plan=CORNER_CUT)


@functools.cache
def _house(name: str) -> Solved:
    if name == "切角有布":
        return Solved(CORNER_ROOM(), _rules(cloth_zones=_keys("front_left.a", "front_left.b")))
    return _small() if name == "長方形" else _small(True, (0.05, 0.1, 0.15))


HOUSES = ("長方形", "長方形有布", "切角有布")


@pytest.mark.parametrize("name", HOUSES)
def test_directional_stiffness_adds_up_to_the_plain_stiffness(name: str) -> None:
    """每一片：法向＋切向＝一般剛度（另外用等向那一支組）；沿法向走的線性場只有法向那一份有能量，大小是體積。"""
    from aosr.physics.fem_shell import MediumRegion, assemble_region, assemble_shell_operators
    from aosr.physics.fem_sheets import with_sheets

    house = _house(name)
    topology = house.topology
    operators = with_sheets(assemble_shell_operators(topology.mesh), topology.lined_mesh(), topology.sheets(), topology.places())
    corners = topology.mesh.nodes[topology.mesh.tetrahedra]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    for index, slab in enumerate(topology.zone_slabs):
        normal, tangent, mass = (house.matrix(f"slab:{slab.zone_key}:{slab.slab_idx}:{part}") for part in ("normal", "tangent", "mass"))
        whole = assemble_region(operators, MediumRegion(np.flatnonzero(topology.tetrahedron_domain == index), (1.0,), (1.0,)))
        assert abs(normal + tangent - whole.stiffness).max() <= 1e-13 * abs(whole.stiffness).max()
        assert abs(mass - whole.mass).max() <= 1e-15 * abs(whole.mass).max() and abs(tangent).max() > 0.0
        field = house.fixed.dof_points @ np.array(slab.normal) * _shared_pressure(house)  # 跨過分裂面的差是 0：整間房連續的線性場
        own = float(volume[topology.tetrahedron_domain == index].sum())
        assert float(np.dot(field, _times(normal, field))) == pytest.approx(own, rel=1e-9)
        assert abs(float(np.dot(field, _times(tangent, field)))) <= 1e-9 * own


@pytest.mark.parametrize("name", HOUSES)
def test_every_wall_and_covered_strip_keeps_its_own_area(name: str) -> None:
    """每一區自己露著的牆加上被別塊蓋住的每一條，等於房間殼那一面的面積；每一條各有自己的鍵。"""
    house = _house(name)
    corner: dict[str, list[float]] = {}
    for triangle in house.room.shell.shell:
        a, b, c = (np.array(point, dtype=np.float64) for point in (triangle.a, triangle.b, triangle.c))
        corner.setdefault(triangle.layer, []).append(float(np.linalg.norm(np.cross(b - a, c - a))) / 2.0)
    wanted = {zone: math.fsum(corner[layer]) for layer, zone in house.topology.layer_keys}
    found = dict.fromkeys(wanted, 0.0)
    ones = _shared_pressure(house)
    for key in house.fixed.coefficient_keys:
        family, zone, *rest = key.split(":")
        if family in ("wall", "cover"):
            found[zone if family == "wall" else rest[1]] += float(np.dot(ones, _times(house.matrix(key), ones)))
    assert found == pytest.approx(wanted, rel=1e-9)
    assert [key for key in house.fixed.coefficient_keys if key.startswith("cover:")] == [strip.key for strip in house.topology.covered_strips]


def _times(matrix: csr_matrix[np.float64], vector: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(matrix @ vector, dtype=np.float64)


def _shared_pressure(house: Solved) -> NDArray[np.float64]:
    """整間房聲壓都是 1 的那一組未知數：原編號是 1，跨過分裂面的聲壓差是 0。"""
    ones = np.zeros(house.fixed.size)
    ones[:_plain_count(house)] = 1.0
    return ones


def _plain_count(house: Solved) -> int:
    from aosr.physics.fem_shell import assemble_shell_operators

    return int(assemble_shell_operators(house.topology.mesh).basis.N)


@pytest.mark.parametrize("name", HOUSES)
def test_joints_only_see_the_jump_and_unknowns_know_where_they_are(name: str) -> None:
    """分裂的面只看兩側的差：兩側相同時恰好是零；多出來的未知數跟原來那一點在同一個位置。"""
    house = _house(name)
    ones, count = _shared_pressure(house), _plain_count(house)
    joints = [face.key for face in house.topology.split_faces]
    assert joints and [key for key in house.fixed.coefficient_keys if key.partition(":")[0] in ("cut", "side", "between", "corner")] == joints
    for key in joints:
        matrix = house.matrix(key)
        assert not _times(matrix, ones).any() and matrix.nnz > 0 and matrix.diagonal().max() > 0.0
    points = house.fixed.dof_points
    assert len(points) > count
    plain = {tuple(row) for row in points[:count].tolist()}
    assert all(tuple(row) in plain for row in points[count:].tolist())


def test_layout_accepts_exactly_the_keys_of_the_mesh() -> None:
    """網格交出來的鍵與種類，材料那一側逐個認得；牆角兩面牆側邊相接的那一種也在裡面。"""
    from aosr.materials.slab_coefficients import SlabLayout
    from aosr.physics.direct_api import slab_room_model

    for name in ("三區有布", "高度不同的牆角有布", "斜牆"):
        topology = _built(name)
        lined = {item.zone_key: item.cuts_m for item in topology.zone_cuts}
        room = _input_of(name)
        fixed = slab_room_model(room, topology, density_kg_m3=1.2)
        layout = SlabLayout({zone: lined.get(zone, ()) for _, zone in topology.layer_keys}, fixed.coefficient_keys)
        assert layout.coefficient_kinds == tuple(kind.value for kind in fixed.coefficient_kinds)
    assert any(key.startswith("corner:") for key in fixed.coefficient_keys)


def _input_of(name: str) -> SlabRoomInput:
    from tests.engine.test_slab_room_mesh import BUILDS

    return BUILDS[name][0]()


# ---- 真的解一次 ----

def test_model_answers_like_stage_four_and_its_adjoint_matches_a_difference() -> None:
    """兩組流阻率真的解：跟正式 04 那一路（同一間房、同一張網格設定）逐點比，伴隨梯度跟獨立中央差分比。

    側邊先分裂、用 1e-3 Pa·s/m 接回去（W0 定案），跟 04 的共用節點只差在這一點，差距跟接縫成正比（實量 3.1e-8 與 1.5e-8）。
    所以兩條都考：照產品的接縫在 5e-8 內；同一個模型只把接縫收緊十萬倍，就要回到 1e-10 內——別的地方有錯，收緊接縫也救不回來。"""
    small = _small()
    others = _named(case.materials())

    def at(sigma: float, *, derivative: bool = False) -> tuple[SweepCoefficients, SweepResult]:
        given = small.materials(others, {"x0.a": (SIGMA,)}).evaluate((sigma,), derivative=derivative)
        return given, small.solve(given.coefficients, derivative=derivative)

    (slopes, base), (other, alt) = at(case.BASE_SIGMA, derivative=True), at(case.ALT_SIGMA)
    seams = [column for column, key in enumerate(small.fixed.coefficient_keys) if key.startswith("side:")]
    assert seams
    step = case.BASE_SIGMA * 1e-4
    wanted = (at(case.BASE_SIGMA + step)[1].pressure - at(case.BASE_SIGMA - step)[1].pressure) / (2.0 * step)
    for sigma, given, found in ((case.BASE_SIGMA, slopes, base), (case.ALT_SIGMA, other, alt)):
        reference = _stage_four(sigma, np.array(SOLVED))
        assert np.abs(found.pressure - reference).max() <= 5e-8 * np.abs(reference).max()
        tight = given.coefficients.copy()
        tight[:, seams] *= 1e5
        assert np.abs(small.solve(tight).pressure - reference).max() <= 1e-10 * np.abs(reference).max()
    assert np.abs(base.pressure - alt.pressure).max() > 1e-3 * np.abs(base.pressure).max()  # 換流阻率真的換了答案
    assert base.dp_dc is not None
    adjoint = np.einsum("fsrk,fkp->fsr", base.dp_dc, slopes.dc_dtheta())
    assert np.abs(adjoint - wanted).max() <= 1e-6 * np.abs(wanted).max()


def _stage_four(sigma: float, axis: NDArray[np.float64]) -> Complex:
    """正式 04 那一路的有限元素複數聲壓 ``[F,S,R]``：同一間房交給它自己的分區貼材入口，只把網格頻率上限改成考卷那個值。"""
    from aosr.materials.construction import surface_impedance
    from aosr.physics import fem_batch
    from aosr.physics.plan_linings import plan_lining

    air, ranges, found = case.air(), case.ranges(), case.materials(sigma)
    rows = {name: tuple(complex(z) for z in np.asarray(surface_impedance(item, jnp.asarray(axis), air=air, ranges=ranges)[0]))
            for name, item in found.items()}
    lining = plan_lining(found["x0@a"], tuple(axis.tolist()), density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s, label="a")
    assert lining is not None
    whole = (0.0, case.ROOM.Lz)
    with patch.object(fem_batch, "FEM_GEOMETRIC_CROSSOVER_CAP_HZ", 100.0):
        energies = fem_batch.solve_fem_energies_many(
            room=case.ROOM, candidates={"case": (case.SOURCES, case.SEATS)}, frequencies_hz=tuple(axis.tolist()),
            wall_impedances={wall: rows.get(wall.wall_name(), case.WALLS[wall]) for wall in Wall.all()},
            density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s,
            partitions={Wall.X0: (("b", (case.SPLIT, case.ROOM.Ly), whole), ("a", (0.0, case.SPLIT), whole))},
            zone_impedances={Wall.X0: {zone: rows[f"x0@{zone}"] for zone in ("b", "a")}}, linings={"x0.a": lining})["case"]
    pressures = {pair: value.pressures for pair, value in energies.items() if isinstance(value, fem_batch.FemEnergyValues)}
    return np.array([[[pressures[s, r][index] for r in case.SEATS] for s in case.SOURCES] for index in range(len(axis))])


FACES = {
    "棉": (case.mounted(), (SIGMA, "layer1.thickness_m", "layer2.thickness_m")),
    "微穿孔": (MountedOnWall(layers=(MicroPerforatedLayer(thickness_m=0.001, hole_diameter_m=0.0003, hole_spacing_m=0.003, hole_pattern="square"), AirLayer(thickness_m=0.119)), wall=WALL),
              ("layer1.hole_diameter_m", "layer1.hole_spacing_m", "layer2.thickness_m")),
    "穿孔": (MountedOnWall(layers=(PerforatedLayer(thickness_m=0.012, hole_diameter_m=0.008, hole_spacing_m=0.032, hole_pattern="square"), case.wool(), AirLayer(thickness_m=0.058)), wall=WALL),
            ("layer1.thickness_m", "layer1.hole_diameter_m", "layer2.thickness_m", "layer3.thickness_m")),
    "開槽": (MountedOnWall(layers=(SlottedLayer(thickness_m=0.012, slot_width_m=0.004, slot_spacing_m=0.03), case.wool(), AirLayer(thickness_m=0.058)), wall=WALL),
            ("layer1.thickness_m", "layer1.slot_width_m", "layer2.flow_resistivity_pa_s_m2", "layer3.thickness_m")),
}


@pytest.mark.parametrize("name", FACES)
def test_pressure_slope_through_every_family_matches_a_difference(name: str) -> None:
    """材料參數 → 係數 → 聲壓整條連起來：伴隨導數對每一格參數的獨立中央差分（步長照 W0：長度 0.02 mm、其餘 1e-4 相對）。"""
    material, variables = FACES[name]
    small, others = _small(cuts=(0.05, 0.1, 0.15)), _named(case.materials())
    chain = small.materials(others | {"x0.a": material}, {"x0.a": variables})
    theta = [value + (0.003 if field.endswith("thickness_m") and name == "棉" else 0.0) for value, field in zip(chain.baseline, variables, strict=True)]
    given = chain.evaluate(theta)
    assert not given.held_parameters
    found = small.solve(given.coefficients, derivative=True)
    assert found.dp_dc is not None
    adjoint = np.einsum("fsrk,fkp->fsrp", found.dp_dc, given.dc_dtheta())
    for index, field in enumerate(variables):
        step = 2e-5 if field.endswith("thickness_m") else theta[index] * 1e-4
        sides = [small.solve(chain.evaluate([*theta[:index], theta[index] + sign * step, *theta[index + 1:]], derivative=False).coefficients).pressure
                 for sign in (1.0, -1.0)]
        wanted = (sides[0] - sides[1]) / (2.0 * step)
        assert np.abs(adjoint[..., index] - wanted).max() <= 2e-6 * np.abs(wanted).max(), field


def test_full_board_cuts_the_side_and_the_covered_floor() -> None:
    """板材佔滿的那幾片：側邊不接、蓋住的地板條關掉；同一深度往下一丁點又接回來。"""
    small, others = _small(cuts=(0.05, 0.1, 0.15)), _named(case.materials())

    def at(depth_m: float) -> dict[str, complex]:
        board = MountedOnWall(layers=(MicroPerforatedLayer(thickness_m=0.001, hole_diameter_m=0.0003, hole_spacing_m=0.003, hole_pattern="square"), AirLayer(thickness_m=depth_m - 0.001)), wall=WALL)
        found = small.materials(others | {"x0.a": board}).evaluate((), derivative=False)
        return dict(zip(found.coefficient_keys, found.coefficients[0].tolist(), strict=True))

    full, short = at(0.1), at(0.09)
    assert [full[f"side:x0.a:{index}"] for index in range(3)] == [0.0, 0.0, 1000.0]
    assert [short[f"side:x0.a:{index}"] for index in range(3)] == [0.0, 1000.0, 1000.0]
    floor = 1.0 / case.WALLS[Wall.FLOOR]
    assert [full[f"cover:x0.a:{index}:floor"] for index in range(3)] == [0.0, 0.0, floor]
    assert short["cover:x0.a:1:floor"] == pytest.approx(floor * 0.2, rel=1e-12)


def test_three_pressures_on_one_line_stay_solvable_when_one_joint_is_open() -> None:
    """布的切面、側邊與隔壁區交在同一條線上：板材不接、其餘用極小阻抗接回去時，殘差仍過收解上限，結果跟不預留布的切法一樣。"""
    board = MountedOnWall(layers=(MicroPerforatedLayer(thickness_m=0.001, hole_diameter_m=0.0003, hole_spacing_m=0.003, hole_pattern="square"), AirLayer(thickness_m=0.049)), wall=WALL)
    others = _named(case.materials()) | {"x0.a": board, "x0.b": MountedOnWall(layers=(case.wool(), GAP), wall=WALL)}
    room = case.room_input(SOLVED, cuts={"a": (0.05, 0.1), "b": (0.05, 0.1)})
    both = frozenset({(Wall.X0, "a"), (Wall.X0, "b")})
    answers = []
    for rules in (_rules(cloth_zones=both), _rules()):
        house = Solved(room, rules)
        answers.append(house.solve(house.materials(others).evaluate((), derivative=False).coefficients))
        assert any(key.startswith("between:") for key in house.fixed.coefficient_keys)
        assert answers[-1].worst_residual <= 1e-9
    assert len(answers[0].coefficient_keys) == len(answers[1].coefficient_keys) + 4
    assert np.abs(answers[0].pressure - answers[1].pressure).max() <= 1e-5 * np.abs(answers[1].pressure).max()


# ---- 拒收與摘要 ----

def test_model_refuses_a_mesh_from_another_room() -> None:
    from aosr.physics.direct_api import FixedModelError, slab_room_model

    small = _small()
    with pytest.raises(FixedModelError, match="不是這一份房間輸入"):
        slab_room_model(replace(small.room, source_version="別間"), small.topology, density_kg_m3=1.2)


def test_model_remembers_the_cutting_rules_not_only_the_room() -> None:
    """同一間房、同一組切面，只差要不要預留布：模型的輸入摘要不同；同一份再建一次逐位相同。"""
    from aosr.geometry.slab_room_mesh import slab_build_digest

    plain, cloth = _small(), _small(cloth=True)
    assert plain.room.digest() == cloth.room.digest() and plain.fixed.input_digest != cloth.fixed.input_digest
    assert plain.fixed.input_digest == slab_build_digest(plain.room, _rules())
    again = Solved(plain.room, _rules())
    assert again.fixed.digest == plain.fixed.digest


def test_moving_a_seat_changes_only_what_the_seat_reads() -> None:
    """位置只進取樣那一列；網格、矩陣與分裂次序逐位不變。"""
    plain = _small()
    moved = Solved(case.room_input(SOLVED, seats={**case.SEATS, "front": Point(3.35, 1.9, 1.2)}), _rules())
    for name in ("mesh_points", "mesh_cells", "indptr", "indices", "stiffness", "mass", "basis_slots", "basis_values", "loads"):
        assert np.array_equal(getattr(plain.fixed, name), getattr(moved.fixed, name)), name
    assert not np.array_equal(plain.fixed.samples, moved.fixed.samples)
