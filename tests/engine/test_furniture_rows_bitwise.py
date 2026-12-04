"""家具路徑三支整列算法對逐格寫法逐位相同（老闆 12-04 高頻改整批算：密軸 22451 點逐格算太慢）。

整列算法只在每一格都是一般浮點數（反射係數是一般複數）時走；同一組值換成 numpy 純量就退回逐格寫法，
兩邊同一跑、同一台機器逐位比，不寫死別台機器的位元。
"""
from __future__ import annotations

import cmath

import numpy as np
import pytest

from aosr.geometry.furniture import FaceDirection, FurnitureFace
from aosr.physics import finite_reflector, furniture_paths
from aosr.physics.amplitude_jax import _phase_row
from aosr.physics.finite_reflector import finite_size_energy
from aosr.physics.furniture_paths import furniture_path_pressure, furniture_reflection_coefficients

AXIS = tuple(float(f) for f in np.arange(20.0, 4020.0, 0.5))
FACE = FurnitureFace(FaceDirection.TOP, (0.0, 0.0, 0.0), (1.6, 0.8))


def _scalars(values: tuple[float, ...]) -> tuple[float, ...]:
    """同值、換成 numpy 純量：整列算法不收，逼它走逐格寫法。"""
    return tuple(np.float64(v) for v in values)


def _bits(values: tuple[complex, ...] | tuple[float, ...]) -> list[tuple[str, str]]:
    return [(complex(v).real.hex(), complex(v).imag.hex()) for v in values]


def test_finite_size_energy_row_matches_scalar_bits() -> None:
    kwargs = {"d_inc": 1.3, "d_refl": 2.1, "c": 343.0}
    row = finite_reflector.plain_float_row(AXIS)
    assert row is not None and bool(np.all(row > 0.0))  # 前提：整列算法的條件成立（全是一般正浮點數）
    fast = finite_size_energy(AXIS, FACE, (0.3, -0.2, -0.9), **kwargs)
    slow = finite_size_energy(_scalars(AXIS), FACE, (0.3, -0.2, -0.9), **kwargs)
    assert any(0.0 < v < 1.0 for v in fast)  # 前提：截止頻率落在軸上，兩段都走到
    assert _bits(fast) == _bits(slow)


@pytest.mark.parametrize("cosine", (0.0, 0.37, 1.0))
def test_reflection_coefficient_row_matches_scalar_bits(monkeypatch: pytest.MonkeyPatch, cosine: float) -> None:
    impedances = tuple(float(z) for z in np.geomspace(50.0, 9.0e4, len(AXIS)))
    slow = furniture_reflection_coefficients(_scalars(impedances), cos_theta=cosine, rho_c=411.6)

    def scalar_path_used(*args: object) -> complex:
        raise AssertionError("整列算法沒走到，退回了逐格")
    monkeypatch.setattr(furniture_paths, "reflection_coefficient", scalar_path_used)
    fast = furniture_reflection_coefficients(impedances, cos_theta=cosine, rho_c=411.6)
    assert _bits(fast) == _bits(slow)


def test_path_pressure_row_matches_scalar_bits() -> None:
    rng = np.random.default_rng(1204)
    coefficients = tuple(complex(r, i) for r, i in rng.uniform(-1.0, 1.0, (len(AXIS), 2)))
    energy = tuple(float(e) for e in rng.uniform(0.0, 1.0, len(AXIS)))
    fast = furniture_path_pressure(AXIS, dist_m=3.71, c=343.0, refl_per_freq=coefficients, energy_factors=energy)
    slow = furniture_path_pressure(_scalars(AXIS), dist_m=3.71, c=343.0, refl_per_freq=coefficients,
                                   energy_factors=energy)
    assert furniture_paths._path_pressure_row(AXIS, 3.71, 343.0, coefficients, energy) == fast  # 前提：整列算法有走到
    assert _bits(fast) == _bits(slow)


def test_bad_cell_still_reports_the_first_bad_cell() -> None:
    """整列遇到壞格要退回逐格，第一個壞格照原本的訊息報（這裡是能量比超出一）。"""
    energy = (0.5,) * 10 + (1.5,) + (0.5,) * (len(AXIS) - 11)
    with pytest.raises(ValueError, match="有限尺寸能量比須在零到一之間"):
        furniture_path_pressure(AXIS, dist_m=3.0, c=343.0, refl_per_freq=(0.5 + 0j,) * len(AXIS),
                                energy_factors=energy)


def test_bad_frequency_and_impedance_cells_still_report_the_original_message() -> None:
    """另兩支整列算法遇到壞格（頻率零、阻抗負）也退回逐格，照原本的訊息報。"""
    axis = AXIS[:10] + (0.0,) + AXIS[11:]
    with pytest.raises(ValueError, match="頻率"):
        finite_size_energy(axis, FACE, (0.3, -0.2, -0.9), d_inc=1.3, d_refl=2.1, c=343.0)
    impedances = (400.0,) * 10 + (-1.0,) + (400.0,) * (len(AXIS) - 11)
    with pytest.raises(ValueError, match="家具阻抗"):
        furniture_reflection_coefficients(impedances, cos_theta=0.5, rho_c=411.6)


@pytest.mark.parametrize("delay_s", (3.71 / 343.0, 0.0123456789, 1.0e-4))
def test_phase_row_matches_cmath_exp_bits(delay_s: float) -> None:
    """鏡像路的相位整列算（純虛數指數）跟逐格 ``cmath.exp(complex(0, -ω·τ))`` 逐位相同。"""
    omega = 2.0 * np.pi * np.asarray(AXIS)
    slow = tuple(cmath.exp(complex(0.0, -float(w) * delay_s)) for w in omega)
    assert _bits(tuple(_phase_row(omega, delay_s).tolist())) == _bits(slow)
