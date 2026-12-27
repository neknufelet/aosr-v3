"""cuDSS（顯卡稀疏直接解）單精度分解器的工廠、試解與開跑前的純檢核（#2208）。

第四步正式重算、直解搜尋與舊替身建模用同一個工廠。這一支只有工廠：雙精度殘差修正在 :mod:`aosr.physics.fem_sweep`，
顯卡鎖在 :mod:`aosr.reporting.gpu_lease`（由外層拿，這裡不碰鎖也不挑卡）。

nvmath 是選用依賴、雲端不裝：只有真的要解第一題才載入。這一支不准進第四步物理身分的閉包。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.physics.fem_sweep import FactorFactory, SinglePrecisionFactor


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


def trial_solve(factory: FactorFactory | None = None) -> None:
    """拿一題 2×2 複數對稱系統真的跑一次顯卡分解器（plan、factorize、solve、free）；解不出有限的數就丟錯。
    選裝置時在子行程裡叫它（驅動壞掉可能整個行程當掉或卡住，不能在計算行程裡試）；``factory`` 不給就是真的 cuDSS。"""
    a = csr_matrix(np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.complex64))
    b = np.asfortranarray(np.ones((2, 1), dtype=np.complex64))
    factor = (nvmath_factor if factory is None else factory)(a, b)
    try:
        factor.plan()
        factor.factorize()
        solution = np.asarray(factor.solve())
    finally:
        factor.free()
    if not bool(np.all(np.isfinite(solution))):
        raise RuntimeError("顯卡分解器試解出非有限數")


def checked_workers(workers: int) -> int:
    """完整解的工人數必須是正整數；布林也拒收。"""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers 必須是正整數")
    return workers


def checked_device_workers(device: Literal["cpu", "gpu"], workers: int) -> None:
    """單張顯卡只用一個工人；錯誤在開子行程或組裝前拒收。"""
    checked_workers(workers)
    if device not in ("cpu", "gpu"):
        raise ValueError("device 必須是 cpu 或 gpu")
    if device == "gpu" and workers != 1:
        raise ValueError("gpu 完整解的 workers 必須是 1")
