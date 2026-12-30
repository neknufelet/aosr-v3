"""#1612 第三步：替身求值的邊界那一項不把整份邊界矩陣升成複數，跟原本的複數 tensordot 只差捨入。"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from aosr.physics.fem_reduced import boundary_sum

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
