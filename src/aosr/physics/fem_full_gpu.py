"""cuDSS 單精度分解、CPU 雙精度殘差修正；沿用完整模型組裝與殘差上限（#1030）。"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.physics.fem_reduced import FullOperators, FullSolver
from aosr.physics.fem_reduced_boundary import BoundaryImpedances
# 修正迴圈與單精度分解器的介面搬到 fem_sweep（#1639，低頻有限元素的顯卡那一路共用）；名字照舊從這裡也拿得到。
from aosr.physics.fem_sweep import MAX_REFINEMENT_STEPS as MAX_REFINEMENT_STEPS
from aosr.physics.fem_sweep import FactorFactory as FactorFactory
from aosr.physics.fem_sweep import SinglePrecisionFactor as SinglePrecisionFactor
from aosr.physics.fem_sweep import refine_to_limit


class NvmathSolverOptions(Protocol):
    """nvmath 1.0.0 選項中本票使用的欄位；上游以整數接收矩陣種類列舉。"""

    sparse_system_type: int


class NvmathMatrixTypes(Protocol):
    """只描述本票使用的複數對稱種類；上游 MatrixType 是 IntEnum。"""

    SYMMETRIC: int


class NvmathAdvanced(Protocol):
    """選用模組的具體介面；只收本票使用的 CPU 單精度運算元與選項。"""

    DirectSolverMatrixType: NvmathMatrixTypes

    def DirectSolver(self, a: csr_matrix[np.complex64], b: NDArray[np.complex64], *,
                     options: NvmathSolverOptions | None = None) -> SinglePrecisionFactor: ...

    # 上游是 dataclass，亦接受位置參數與預設值；此處只開本票使用的具名參數。
    def DirectSolverOptions(self, *, sparse_system_type: int) -> NvmathSolverOptions: ...


def nvmath_factor(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SinglePrecisionFactor:
    """只有選 GPU 並真的解第一題才載入選用依賴；複數對稱不是 Hermitian（共軛對稱）。"""
    if TYPE_CHECKING:
        advanced: NvmathAdvanced
    else:
        import nvmath.sparse.advanced as advanced

    return advanced.DirectSolver(a, b, options=advanced.DirectSolverOptions(
        sparse_system_type=advanced.DirectSolverMatrixType.SYMMETRIC))


def trial_solve() -> None:
    """拿一題 2×2 複數對稱系統真的跑一次顯卡分解器（plan、factorize、solve、free）；解不出有限的數就丟錯。
    建替身 auto 選裝置時在子行程裡叫它（驅動壞掉可能整個行程當掉或卡住，不能在建模行程裡試）。"""
    a = csr_matrix(np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.complex64))
    b = np.asfortranarray(np.ones((2, 1), dtype=np.complex64))
    factor = nvmath_factor(a, b)
    try:
        factor.plan()
        factor.factorize()
        solution = np.asarray(factor.solve())
    finally:
        factor.free()
    if not bool(np.all(np.isfinite(solution))):
        raise RuntimeError("顯卡分解器試解出非有限數")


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
