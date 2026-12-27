"""cuDSS 單精度分解、CPU 雙精度殘差修正；沿用完整模型組裝與殘差上限（#1030）。"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.physics import gpu_factor
from aosr.physics.fem_reduced import FullOperators, FullSolver
from aosr.physics.fem_reduced_boundary import BoundaryImpedances
# 修正迴圈與單精度分解器的介面搬到 fem_sweep（#1639，低頻有限元素的顯卡那一路共用）；名字照舊從這裡也拿得到。
from aosr.physics.fem_sweep import MAX_REFINEMENT_STEPS as MAX_REFINEMENT_STEPS
from aosr.physics.fem_sweep import FactorFactory as FactorFactory
from aosr.physics.fem_sweep import SinglePrecisionFactor as SinglePrecisionFactor
from aosr.physics.fem_sweep import refine_to_limit
# 工廠的正本在 gpu_factor（#2208，直解與正式重算共用，不帶降階那一串）；這裡是舊讀者的入口。
from aosr.physics.gpu_factor import nvmath_factor as nvmath_factor


def trial_solve() -> None:
    """:func:`aosr.physics.gpu_factor.trial_solve` 的舊入口（建替身的子行程照這個名字叫）；用這一支拿到的那個工廠。"""
    gpu_factor.trial_solve(nvmath_factor)


class GPUFullSolver(FullSolver):
    """沿用 FullSolver.system；每頻一次分解，至少一次雙精度殘差修正、全部喇叭以雙精度殘差通過才交回。"""

    def __init__(self, operators: FullOperators, *, max_relative_residual: float,
                 factor_factory: FactorFactory | None = None) -> None:
        super().__init__(operators, max_relative_residual=max_relative_residual)
        self._factory = nvmath_factor if factor_factory is None else factor_factory
        self._factor: SinglePrecisionFactor | None = None
        self._closed = False
        self.refinement_steps: list[int] = []

    def close(self) -> None:
        """釋放顯卡資源；成功、失敗都由擁有者在區段結束時呼叫。"""
        self._closed = True
        if self._factor is not None:
            factor, self._factor = self._factor, None
            factor.free()

    def _factorized(self, system: csr_matrix[np.complex128],
                    loads: NDArray[np.complex128]) -> SinglePrecisionFactor:
        if self._closed:
            raise RuntimeError("完整解顯卡求解器已關閉")
        if self._anchor is not None and not (
                system.shape == self._anchor.shape
                and np.array_equal(system.indptr, self._anchor.indptr)
                and np.array_equal(system.indices, self._anchor.indices)):
            raise ValueError("有限元素矩陣非零位置與錨定矩陣不同")
        a, b = system.astype(np.complex64), np.asfortranarray(loads.astype(np.complex64))
        if self._factor is None:
            self._anchor = system.copy()
            self._factor = self._factory(a, b)
            try:
                self._factor.plan()
            except BaseException:
                self.close()
                raise
        else:
            self._factor.reset_operands(a=a, b=b)
        self._factor.factorize()
        self.solves += 1
        return self._factor

    def solve(self, frequency_hz: float, walls: BoundaryImpedances) -> NDArray[np.complex128]:
        """回 (喇叭, N) complex128；不收斂或非有限數就失敗，不退回 CPU。"""
        system = self.system(frequency_hz, walls)
        loads = np.asfortranarray(np.asarray(list(self._operators.sources.values()), dtype=np.complex128).T)
        factor = self._factorized(system, loads)
        solution = np.asarray(factor.solve(), dtype=np.complex128)
        solution, steps = refine_to_limit(system, loads, solution, factor, limit=self._limit,
                                          frequency_hz=frequency_hz, names=list(self._operators.sources))
        self.refinement_steps.append(steps)
        return np.asarray(solution.T, dtype=np.complex128)
