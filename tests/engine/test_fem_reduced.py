"""完整模型的兩個接點：面片係數照產品的相位慣例手算、方案入口拿到的喇叭、座位、空氣與身分都對得上（#561）。"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from aosr.geometry.shoebox import Point, Wall
from aosr.physics.fem_helmholtz import interpolate_pressure, point_source_load
from aosr.physics.fem_reduced import system_coefficients
from tests.engine._small_room_cases import DENSITY, SOUND_SPEED


def test_system_coefficients_follow_product_convention() -> None:
    """抓 k² 或 jωρ/Z 的符號、牆序、剛性牆沒歸零：逐面手算。"""
    walls: dict[Wall, complex | None] = {wall: 400.0 + 100.0j * index for index, wall in enumerate(Wall.all())}
    walls[Wall.Y0] = None
    k_squared, coefficients = system_coefficients(50.0, walls, density_kg_m3=DENSITY, sound_speed_m_s=SOUND_SPEED)
    omega = 2.0 * math.pi * 50.0
    assert k_squared == (omega / SOUND_SPEED) ** 2
    for wall, value in zip(Wall.all(), coefficients, strict=True):
        impedance = walls[wall]
        assert value == (0j if impedance is None else 1j * omega * DENSITY / impedance)


def test_export_from_scheme_matches_product_operators() -> None:
    """抓方案入口拿錯喇叭、座位、房間或空氣：右側逐位等於產品點源，取值列跟產品內插一致，身分照現行入口算。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.reporting.fem_reduced_scheme import export_operators
    from aosr.reporting.physics_identity import physics_identity
    from tests.engine import _fem_shared_cases as cases
    from tests.engine import _scoring_source_model_control as control
    from tests.engine._directivity import DIRECTIVITY

    scheme = cases.small_scheme()
    table = load_capabilities(control.TARGETS.with_stem("capabilities"))
    exported = export_operators(scheme, capabilities=table, directivity=DIRECTIVITY)
    assert exported.physics_identity == physics_identity(capabilities=table, directivity=DIRECTIVITY)
    assert set(exported.sources) == set(scheme.speakers)
    assert set(exported.receivers) == {point.receiver_id for point in scheme.receiver_set.points}
    assert (exported.density_kg_m3, exported.sound_speed_m_s) == (
        scheme.scene.density_kg_m3, scheme.scene.sound_speed_m_s)
    for name, point in scheme.speakers.items():
        assert exported.sources[name].tobytes() == point_source_load(exported.p2, point).tobytes()
    field = np.random.default_rng(561).normal(size=exported.p2.basis.N).astype(np.complex128)
    for seat in scheme.receiver_set.points:
        expected = interpolate_pressure(exported.p2, Point(*seat.position_m), field)
        assert abs(exported.receivers[seat.receiver_id] @ field - expected) <= 1e-12 * abs(expected)
    assert len(exported.mesh_hash) == len(hashlib.sha256().hexdigest()) and int(exported.mesh_hash, 16) >= 0
