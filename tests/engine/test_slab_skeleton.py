"""直解骨架三段（#2208 第 2.1 塊）：標準輸入 → 網格 → 固定模型，與材料係數；參照是手算的幾何、教科書算式與正式 04 的組裝。

只有這間公開合成小房（:mod:`tests.engine._direct_case`）。沒有支援的房間與材料一律明拒，不走別的算法。
"""
from __future__ import annotations

import cmath
import math
from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aosr.geometry.shoebox import Point, Wall
from aosr.materials.construction_models import (
    AirLayer, Assembly, BoardLayer, ConstantImpedance, FabricLayer, MountedOnWall, PorousLayer, SurfaceMaterial,
)
from tests.engine import _direct_case as case

if TYPE_CHECKING:
    from aosr.physics.direct_api import FixedModel, SweepResult

AXIS = np.array([20.0, 63.0, 125.0, 300.0])


@pytest.fixture(autouse=True)
def _double_precision() -> Iterator[None]:
    """材料層只收雙精度；產品由執行環境層在載入前開，考卷只在這一檔的每一題裡開。"""
    with jax.enable_x64():
        yield


# ---- 幾何 ----

def test_mesh_labels_each_slab_and_each_wall() -> None:
    from aosr.geometry.slab_room_mesh import slab_room_mesh

    room = case.room_input()
    found = slab_room_mesh(room)
    corners = found.mesh.nodes[found.mesh.tetrahedra]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    slab = case.SPLIT * case.ROOM.Lz
    assert [(region.key[1], region.index, region.start_m, region.end_m) for region in found.regions] == [
        ("a", 0, 0.0, 0.05), ("a", 1, 0.05, 0.1)]
    for region in found.regions:
        assert volume[region.tetrahedra].sum() == pytest.approx(slab * 0.05, rel=1e-9)
        inside = corners[region.tetrahedra][..., 0]
        assert inside.min() >= region.start_m - 1e-9 and inside.max() <= region.end_m + 1e-9
    assert volume.sum() == pytest.approx(4.5 * 3.5 * 2.6, rel=1e-9)
    # 蓋著薄層的側牆、地、天花板那幾片仍屬原牆；每一片的面積等於手算的整面。
    owners = {f"{key[0].wall_name()}@{key[1]}".rstrip("@"): 0.0 for _, key in found.boundary}
    for name, key in found.boundary:
        owners[f"{key[0].wall_name()}@{key[1]}".rstrip("@")] += found.mesh.layer_area_m2(name)
    assert owners == pytest.approx({
        "floor": 4.5 * 3.5, "ceiling": 4.5 * 3.5, "x0@b": (3.5 - case.SPLIT) * 2.6, "x0@a": slab, "xL": 3.5 * 2.6,
        "y0": 4.5 * 2.6, "yL": 4.5 * 2.6}, rel=1e-9)
    assert found.input_digest == room.digest()


@pytest.mark.parametrize("cuts,said", [
    ({}, "恰好一片"), ({"a": (0.05, 0.1), "b": (0.05, 0.1)}, "恰好一片"), ({"a": (0.1,)}, "2 層"), ({"a": (0.05, 0.08, 0.1)}, "2 層"),
])
def test_mesh_refuses_rooms_it_cannot_cut(cuts: dict[str, tuple[float, ...]], said: str) -> None:
    from aosr.geometry.slab_room_mesh import UnsupportedSlabRoom, slab_room_mesh

    with pytest.raises(UnsupportedSlabRoom, match=said):
        slab_room_mesh(case.room_input(cuts=cuts))


def test_mesh_refuses_a_seat_inside_the_wool() -> None:
    from aosr.geometry.slab_room_mesh import slab_room_mesh

    with pytest.raises(ValueError, match="座位 near.*空氣|空氣.*座位 near"):
        slab_room_mesh(case.room_input(seats={"main": case.SEATS["main"], "near": Point(0.08, 1.0, 1.2)}))


# ---- 材料係數 ----

def _komatsu(frequency: float, sigma: float) -> tuple[complex, complex]:
    """小松經驗式手寫一次（正時間指數），換成剛度比與壓縮比：ρ0/ρ有效、ρ0c²/K有效。"""
    air, y = case.air(), 2.0 - math.log10(frequency / sigma)
    k0, z0 = 2.0 * math.pi * frequency / air.sound_speed_m_s, air.air_density_kg_m3 * air.sound_speed_m_s
    kc, zc = k0 * (1 + 0.0004 * y**6.2 - 0.0069j * y**4.1), z0 * (1 + 0.00027 * y**6.2 - 0.0047j * y**4.1)
    omega = 2.0 * math.pi * frequency
    return air.air_density_kg_m3 * omega / (zc * kc), air.air_density_kg_m3 * air.sound_speed_m_s**2 * kc / (omega * zc)


@pytest.mark.parametrize("sigma", [case.BASE_SIGMA, case.ALT_SIGMA])
def test_slab_coefficients_match_the_written_formula(sigma: float) -> None:
    from aosr.materials.slab_coefficients import FLOW_RESISTIVITY_FIELD, slab_coefficients

    found = slab_coefficients(case.mounted(sigma), AXIS, air=case.air(), ranges=case.ranges())
    wanted = np.array([_komatsu(float(f), sigma) for f in AXIS])
    assert found.variables == (FLOW_RESISTIVITY_FIELD,)
    # 第 0 層靠牆是空腔：恰好是空氣、不隨流阻率變；第 1 層朝房間是棉。
    assert np.array_equal(found.stiffness[:, 0], np.ones(4)) and np.array_equal(found.mass[:, 0], np.ones(4))
    assert not found.d_stiffness[:, 0].any() and not found.d_mass[:, 0].any() and not found.d_admittance.any()
    np.testing.assert_allclose(found.stiffness[:, 1], wanted[:, 0], rtol=1e-12)
    np.testing.assert_allclose(found.mass[:, 1], wanted[:, 1], rtol=1e-12)
    np.testing.assert_allclose(found.admittance, np.full(4, 1.0 / case.WALLS[Wall.X0]), rtol=1e-14)


@pytest.mark.parametrize("sigma", [case.BASE_SIGMA, case.ALT_SIGMA])
def test_slab_derivatives_match_an_independent_central_difference(sigma: float) -> None:
    """差分用上面手寫的算式，不是同一支程式差自己。"""
    from aosr.materials.slab_coefficients import slab_coefficients

    found = slab_coefficients(case.mounted(sigma), AXIS, air=case.air(), ranges=case.ranges())
    step = sigma * 1e-5
    rows = np.array([[(high - low) / (2.0 * step) for high, low in zip(_komatsu(float(f), sigma + step), _komatsu(float(f), sigma - step), strict=True)]
                     for f in AXIS])
    for given, wanted in ((found.d_stiffness[:, 1, 0], rows[:, 0]), (found.d_mass[:, 1, 0], rows[:, 1])):
        assert np.all(np.abs(given - wanted) <= 1e-6 * np.abs(wanted))
        assert np.all(np.abs(given) > 0.0)


def test_surface_coefficients_are_plain_admittances() -> None:
    from aosr.materials.slab_coefficients import surface_coefficients

    hard = surface_coefficients(ConstantImpedance(impedance_pa_s_m=40000.0), AXIS, air=case.air(), ranges=case.ranges())
    np.testing.assert_allclose(hard.admittance, np.full(4, 1.0 / 40000.0), rtol=1e-15)
    assert hard.stiffness.shape == (4, 0) and hard.variables == ()
    # 剛背只有空腔：Z = −j·ρc·cot(kd)，手算。
    air = case.air()
    cavity = surface_coefficients(Assembly(layers=(AirLayer(thickness_m=0.05),), backing="rigid"), AXIS, air=air, ranges=case.ranges())
    wanted = [1.0 / (-1j * air.rho_c / cmath.tan(2.0 * math.pi * f / air.sound_speed_m_s * 0.05)) for f in AXIS]
    np.testing.assert_allclose(cavity.admittance, wanted, rtol=1e-10)


def _refused() -> list[tuple[str, SurfaceMaterial]]:
    wall, gap = ConstantImpedance(impedance_pa_s_m=40000.0), AirLayer(thickness_m=0.05)
    miki = PorousLayer(thickness_m=0.05, flow_resistivity_pa_s_m2=16000.0, material_class="fibrous", model="miki")
    return [
        ("板", MountedOnWall(layers=(BoardLayer(surface_mass_kg_m2=5.0, resistance_pa_s_m=0.0), gap), wall=wall)),
        ("布", MountedOnWall(layers=(FabricLayer(surface_mass_kg_m2=0.2, flow_resistance_pa_s_m=400.0), case.wool(), gap), wall=wall)),
        ("只有棉", MountedOnWall(layers=(case.wool(),), wall=wall)),
        ("別的多孔模型", MountedOnWall(layers=(miki, gap), wall=wall)),
        ("原牆是構造", MountedOnWall(layers=(case.wool(), gap), wall=case.control())),
        ("剛背", case.control()),
    ]


@pytest.mark.parametrize("material", [item for _, item in _refused()], ids=[name for name, _ in _refused()])
def test_unsupported_slab_materials_are_refused(material: SurfaceMaterial) -> None:
    from aosr.materials.slab_coefficients import UnsupportedSlabMaterial, slab_coefficients

    with pytest.raises(UnsupportedSlabMaterial, match="這一版直解"):
        slab_coefficients(material, AXIS, air=case.air(), ranges=case.ranges())


def test_only_the_flow_resistivity_may_vary_and_walls_stay_simple() -> None:
    from aosr.materials.slab_coefficients import UnsupportedSlabMaterial, slab_coefficients, surface_coefficients

    with pytest.raises(UnsupportedSlabMaterial, match="幾何固定"):
        slab_coefficients(case.mounted(), AXIS, air=case.air(), ranges=case.ranges(), variables=("thickness_m",))
    open_back = Assembly(layers=(case.wool(),), backing="air")
    board = Assembly(layers=(BoardLayer(surface_mass_kg_m2=5.0, resistance_pa_s_m=0.0), AirLayer(thickness_m=0.05)), backing="rigid")
    for material in (case.mounted(), open_back, board):
        with pytest.raises(UnsupportedSlabMaterial, match="這一版直解"):
            surface_coefficients(material, AXIS, air=case.air(), ranges=case.ranges())


# ---- 組成固定模型，真的解一次 ----

def _columns(fixed: FixedModel, sigma: float, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """照模型的鍵序排係數 ``[F,K]`` 與對流阻率的導數。"""
    from aosr.materials.slab_coefficients import slab_coefficients, surface_coefficients
    from aosr.physics.direct_api import CoefficientKind, slab_coefficient, wall_coefficient

    values, slopes = {}, {}
    for name, material in case.materials(sigma).items():
        slab = isinstance(material, MountedOnWall)
        found = (slab_coefficients if slab else surface_coefficients)(material, axis, air=case.air(), ranges=case.ranges())
        values[wall_coefficient(name)] = found.admittance
        for index in range(found.stiffness.shape[1]):
            for kind, value, slope in ((CoefficientKind.STIFFNESS, found.stiffness, found.d_stiffness), (CoefficientKind.MASS, found.mass, found.d_mass)):
                key = slab_coefficient(name, index, kind)
                values[key], slopes[key] = value[:, index], slope[:, index, 0]
    assert set(values) == set(fixed.coefficient_keys)
    return (np.stack([values[key] for key in fixed.coefficient_keys], axis=1),
            np.stack([slopes.get(key, np.zeros(len(axis), dtype=np.complex128)) for key in fixed.coefficient_keys], axis=1))


def test_model_answers_like_stage_four_and_its_adjoint_matches_a_difference() -> None:
    """兩組流阻率真的解：跟正式 04 那一路（同一間房、同一張網格設定）逐點比，伴隨梯度跟獨立中央差分比。"""
    from aosr.geometry.patch_keys import PatchKey
    from aosr.geometry.slab_room_mesh import slab_room_mesh
    from aosr.physics.direct_api import BackendSettings, DirectSolver, SolverBackend, SweepInput, slab_room_model

    axis = np.array([40.0, 90.0])
    room = case.room_input(tuple(axis.tolist()))
    names: dict[PatchKey, str] = dict(zip(room.patch_keys(), case.NAMES, strict=True))
    fixed = slab_room_model(room, slab_room_mesh(room), names=names, density_kg_m3=case.air().air_density_kg_m3)
    assert fixed.source_keys == tuple(case.SOURCES) and fixed.receiver_keys == tuple(case.SEATS)
    backend = BackendSettings(backend=SolverBackend.CPU_PYDISO, max_relative_residual=1e-9, cpu_threads=1)
    with DirectSolver() as solver:
        model_id = solver.open_model(fixed)

        def solve(sigma: float, derivative: bool = False) -> SweepResult:
            return solver.solve(SweepInput(
                model_id=model_id, frequencies_hz=tuple(axis.tolist()), frequency_unit="Hz", sources=fixed.source_keys, receivers=fixed.receiver_keys,
                coefficient_keys=fixed.coefficient_keys, coefficient_units=fixed.coefficient_units,
                coefficients=_columns(fixed, sigma, axis)[0], need_derivative=derivative, backend=backend))

        base, alt = solve(case.BASE_SIGMA, derivative=True), solve(case.ALT_SIGMA)
        step = case.BASE_SIGMA * 1e-4
        wanted = (solve(case.BASE_SIGMA + step).pressure - solve(case.BASE_SIGMA - step).pressure) / (2.0 * step)
    for sigma, found in ((case.BASE_SIGMA, base), (case.ALT_SIGMA, alt)):
        reference = _stage_four(sigma, axis)
        assert np.abs(found.pressure - reference).max() <= 1e-10 * np.abs(reference).max()
    assert np.abs(base.pressure - alt.pressure).max() > 1e-3 * np.abs(base.pressure).max()  # 換流阻率真的換了答案
    assert base.dp_dc is not None
    adjoint = np.einsum("fsrk,fk->fsr", base.dp_dc, _columns(fixed, case.BASE_SIGMA, axis)[1])
    assert np.abs(adjoint - wanted).max() <= 1e-6 * np.abs(wanted).max()


def _stage_four(sigma: float, axis: np.ndarray) -> np.ndarray:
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


def test_model_refuses_a_mesh_from_another_room() -> None:
    from aosr.geometry.slab_room_mesh import slab_room_mesh
    from aosr.physics.direct_api import FixedModelError, slab_room_model

    room = case.room_input()
    mesh = slab_room_mesh(room)
    names = dict(zip(room.patch_keys(), case.NAMES, strict=True))
    with pytest.raises(FixedModelError, match="不是這一份房間輸入"):
        slab_room_model(room, replace(mesh, input_digest="0" * 64), names=names, density_kg_m3=1.2)
    with pytest.raises(FixedModelError, match="恰好覆蓋"):
        slab_room_model(room, mesh, names={room.patch_keys()[0]: "floor"}, density_kg_m3=1.2)
