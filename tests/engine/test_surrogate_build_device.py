"""#1591：開跑前的顯卡試解真的走分解器、解完一定釋放；雲端不需顯卡或 nvmath（假分解器真算 complex64）。"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr import runtime
from aosr.physics import gpu_factor
from tests.engine._full_gpu_fake import SingleFactor


@pytest.fixture
def factors(monkeypatch: pytest.MonkeyPatch) -> list[SingleFactor]:
    """把 nvmath 換成假分解器並記下每一個；顯卡路一定經過這裡，CPU 路一次都不准用。"""
    made: list[SingleFactor] = []

    def factory(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        factor = SingleFactor(a, b)
        made.append(factor)
        return factor

    monkeypatch.setattr(gpu_factor, "nvmath_factor", factory)
    return made


@pytest.mark.parametrize(("env", "hidden"), [({}, False), ({"CUDA_VISIBLE_DEVICES": "0"}, False),
                                             ({"CUDA_VISIBLE_DEVICES": ""}, True),
                                             ({"CUDA_VISIBLE_DEVICES": "-1"}, True),
                                             ({"CUDA_VISIBLE_DEVICES": " -1 "}, True)])
def test_cuda_devices_hidden_reads_the_given_environment(env: dict[str, str], hidden: bool) -> None:
    assert runtime.cuda_devices_hidden(env=env) is hidden


def test_trial_solve_runs_the_gpu_factor_once_and_frees_it(factors: list[SingleFactor]) -> None:
    """試解真的走顯卡分解器那一條（這裡是假分解器真算 complex64），解完一定釋放。"""
    gpu_factor.trial_solve()
    assert len(factors) == 1 and factors[0].freed and factors[0].factorizations == 1


def test_trial_solve_raises_when_the_factor_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
        raise OSError("libcudss.so 找不到")

    monkeypatch.setattr(gpu_factor, "nvmath_factor", broken)
    with pytest.raises(OSError, match="libcudss"):
        gpu_factor.trial_solve()
