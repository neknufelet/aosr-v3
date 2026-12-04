"""#1612 第三步：替身求值的邊界那一項不把整份邊界矩陣升成複數，跟原本的複數 tensordot 只差捨入。"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.physics.fem_reduced import boundary_sum, reduced_pressure
from aosr.physics.fem_reduced_build import build_reduced_model
from tests.engine import test_fem_reduced_plan as plan
from tests.engine import test_fem_reduced_zones as zones
from tests.engine._zone_rom_case import AXIS, SETTINGS

ROUNDING = 64 * np.finfo(np.float64).eps


def _case(patches: int, rank: int, seed: int) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    boundary = rng.normal(size=(patches, rank, rank))
    coefficients = rng.normal(size=patches) + 1j * rng.normal(size=patches)
    if patches > 1:
        coefficients[0] = 0j  # 剛性牆係數是 0
    return coefficients, boundary + boundary.transpose(0, 2, 1)


@pytest.mark.parametrize(("patches", "rank"), ((13, 120), (1, 9), (0, 5)))
def test_boundary_sum_matches_complex_tensordot(patches: int, rank: int) -> None:
    """抓實部、虛部接錯或漏乘：對原本的複數 tensordot 只差捨入；沒有面片時是全零。"""
    coefficients, boundary = _case(patches, rank, 1612)
    expected = np.tensordot(coefficients, boundary, axes=1)
    actual = boundary_sum(coefficients, boundary)
    assert actual.dtype == np.complex128 and actual.shape == (rank, rank)
    assert np.max(np.abs(actual - expected), initial=0.0) <= ROUNDING * np.max(np.abs(expected), initial=0.0)


def test_reduced_pressure_never_upcasts_the_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """抓退回複數 tensordot：牆面與斜牆兩份邊界矩陣都只用實數乘；聲壓對原本的算式只差捨入。"""
    rank = 40
    rng = np.random.default_rng(16123)
    walls, boundary = _case(13, rank, 1)
    fixed, fixed_boundary = _case(2, rank, 2)
    stiffness = rng.normal(size=(rank, rank)) + rank * np.eye(rank)
    mass = np.eye(rank)
    sources = rng.normal(size=(2, rank)) + 1j * rng.normal(size=(2, rank))
    receivers = rng.normal(size=(3, rank))
    system = (stiffness - 0.7 * mass + np.tensordot(walls, boundary, axes=1)
              + np.tensordot(fixed, fixed_boundary, axes=1))
    expected = (receivers @ np.linalg.solve(system, sources.T)).T
    original = np.tensordot

    def real_only(a: NDArray[np.float64], b: NDArray[np.float64], axes: int = 2) -> NDArray[np.float64]:
        assert not np.iscomplexobj(a) and not np.iscomplexobj(b), "邊界矩陣不應升成複數"
        return np.asarray(original(a, b, axes=axes), dtype=np.float64)

    monkeypatch.setattr(np, "tensordot", real_only)
    actual = reduced_pressure(stiffness, mass, boundary, sources, receivers, 0.7, walls, fixed_boundary, fixed)
    # 小系統解把捨入放大到條件數倍；這題對角占優，1e3 倍捨入尺足夠，只用來抓算式錯。
    assert np.max(np.abs(actual - expected)) <= 1e3 * ROUNDING * np.max(np.abs(expected))


@pytest.mark.parametrize("room", ("zones", "plan"))
def test_greedy_residual_never_upcasts_the_boundary(room: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓建模的貪婪殘差退回複數 tensordot：長方體分區與有斜牆的房間，整支小建模跑完都只用實數乘邊界矩陣。"""
    # 同 test_fem_reduced_build_fast 的 zones_greedy：起點小、停止值壓到 1e-12，一定會量候選殘差。
    greedy = {"initial_impedance_count": 2, "initial_frequency_count": 2, "max_full_solves": 12, "stop_residual": 1e-12}
    if room == "zones":
        operators, axis, training = zones._zoned_operators(), AXIS, zones._zoned_materials(1, 8)
        settings = SETTINGS.model_copy(update=greedy)
    else:
        operators, axis, training = plan._operators(), plan.AXIS, plan._materials(1, 8)
        settings = plan.SETTINGS.model_copy(update=greedy)
        assert operators.fixed_boundary
    original = np.tensordot
    calls = 0

    def real_only(a: NDArray[np.float64], b: NDArray[np.float64], axes: int = 2) -> NDArray[np.float64]:
        nonlocal calls
        calls += 1
        assert not np.iscomplexobj(a) and not np.iscomplexobj(b), "邊界矩陣不應升成複數"
        return np.asarray(original(a, b, axes=axes), dtype=np.float64)

    monkeypatch.setattr(np, "tensordot", real_only)
    build_reduced_model(operators, axis, training, settings=settings, dense_threads=1)
    assert calls
