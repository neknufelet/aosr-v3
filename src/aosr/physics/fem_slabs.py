"""固定薄層矩陣的逐頻組裝，以及包在 :mod:`aosr.physics.fem_sweep` 外面的掃頻（#2208 第 2.2 塊）。

**組裝**　非零位置固定，材料只換數值：``A = K − k²M + Σ_k s_k·(c_k − 中性值_k)·S_k``。全部 ``S_k`` 疊成一張
（非零格 × 係數）的稀疏表，每頻乘一次係數列就是要加上去的數值；加起來剛好是零的那一格照留位置。

======================  ==================  ========  ==================================================
種類                    倍率 ``s``          中性值    用在哪
======================  ==================  ========  ==================================================
剛度（無單位）          1                   1         薄層的法向 a、切向 b
質量（無單位）          ``−k²``             1         薄層的 m
導納（1/Z）             ``jωρ``             0         牆面、布與貼材側邊的聲壓差；0 是硬牆或不相通
======================  ==================  ========  ==================================================

中性值就是「這一片是空氣」：剛度、質量係數全是 1、導納是 0 時，矩陣跟沒有薄層逐位相同。

**掃頻**　``fem_sweep`` 在 04 的物理身分裡，改一個字舊結果就全部要重算，所以不動它。它只回解；這裡趁同一個矩陣、每一欄
右側與解都還在，用同一支 :func:`~aosr.physics.fem_sweep.relative_residual` 逐欄量殘差、整份交回，不重解、不只報最大。
任一欄超過上限或不是有限數就停，點名頻率與右側。

只求值跟求值加伴隨的欄數不同。處理器一欄一欄解，同一個分解器撐得住；顯卡分解器換右側時形狀要跟原來相同
（nvmath 1.0.0 的 ``reset_operands`` 會核），所以欄數一變就先放掉舊的、照同一個結構重建。兩種都是每頻只分解一次。

搜尋要在自己的乾淨行程裡跑：卡鎖由外層拿放。這裡直接建 ``GpuSweep``、不走登記入口；行程若已經替 04 登記過顯卡分解器，
再建就會多拿一層內鎖，明拒。選了顯卡就只用顯卡，任何失敗都照實報錯，不換處理器。
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, csr_matrix

from aosr.physics.fem_adjoint import BasisBlock, DirectContractError
from aosr.physics.fem_sweep import (
    CpuSweep, FactorFactory, FemDeviceUnavailable, GpuSweep, gpu_residual_limit, relative_residual,
)


class DirectSolveError(RuntimeError):
    """分解、修正或殘差出事；訊息點名頻率與右側，那個模型的求解資源已經放掉。"""


class BackendUnavailable(DirectSolveError):
    """選的裝置沒有實作、沒接好或用不了；不改用別的裝置。"""


class SolverBackend(StrEnum):
    """用哪一套求解；由呼叫端明選，這一層不猜、不換。"""

    CPU_PYDISO = "cpu_pydiso"
    GPU_CUDSS = "gpu_cudss"
    GPU_FP64_NATIVE = "gpu_fp64_native"
    """手動原生雙精度顯卡（#2205）：只留名字，還沒有實作，選了就拒。"""


@dataclass(frozen=True, kw_only=True)
class BackendSettings:
    """一套求解要的東西，全部由呼叫端明給；缺一格或多給一格都拒，不拿預設值補。

    ``max_relative_residual`` 是收解上限，三套都要。顯卡另外要分解器工廠與修正目標；處理器另外要執行緒數。
    """

    backend: SolverBackend
    max_relative_residual: float
    cpu_threads: int | None = None
    factor_factory: FactorFactory | None = None
    refinement_target: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend, SolverBackend):
            raise DirectContractError(f"求解裝置要用 SolverBackend 的一種，收到 {self.backend!r}")
        if not (math.isfinite(self.max_relative_residual) and self.max_relative_residual > 0.0):
            raise DirectContractError(f"收解上限要是有限正數，收到 {self.max_relative_residual!r}")
        cpu, gpu = self.backend is SolverBackend.CPU_PYDISO, self.backend is SolverBackend.GPU_CUDSS
        threads = self.cpu_threads
        if cpu != (threads is not None) or (threads is not None and (isinstance(threads, bool) or threads < 1)):
            raise DirectContractError(f"執行緒數只有 cpu_pydiso 要給、而且至少 1，收到 {threads!r}")
        if gpu != (self.factor_factory is not None) or gpu != (self.refinement_target is not None):
            raise DirectContractError("分解器工廠與修正目標只有 gpu_cudss 要給，而且兩個都要")
        target = self.refinement_target
        if target is not None and not 0.0 < target <= self.max_relative_residual:
            raise DirectContractError(f"修正目標要大於零、不超過收解上限，收到 {target!r}")


def require_supported(backend: SolverBackend) -> None:
    """還沒有實作的裝置在碰任何資源之前就拒。"""
    if backend is SolverBackend.GPU_FP64_NATIVE:
        raise BackendUnavailable("原生雙精度顯卡求解（gpu_fp64_native）還沒有實作，見 #2205；不會改用別的裝置")


class CoefficientKind(StrEnum):
    """係數乘在固定矩陣上的方式；倍率與中性值見這支檔開頭的表。"""

    STIFFNESS = "stiffness"
    MASS = "mass"
    ADMITTANCE = "admittance"

    @property
    def unit(self) -> str:
        return "m/(Pa*s)" if self is CoefficientKind.ADMITTANCE else "1"

    @property
    def neutral(self) -> float:
        return 0.0 if self is CoefficientKind.ADMITTANCE else 1.0


class SlabSystem:
    """一個固定模型的逐頻矩陣。非零位置只有一份，每頻只填數值。

    ``basis_offsets``／``basis_slots``／``basis_values`` 是全部固定矩陣疊成的稀疏表：第 k 個係數佔
    ``offsets[k]:offsets[k+1]`` 那一段，``slots`` 是它在非零格裡排第幾格。
    """

    def __init__(self, *, indptr: NDArray[np.int32], indices: NDArray[np.int32], stiffness: NDArray[np.float64],
                 mass: NDArray[np.float64], basis_offsets: NDArray[np.int64], basis_slots: NDArray[np.int32],
                 basis_values: NDArray[np.float64], kinds: Sequence[CoefficientKind], sound_speed_m_s: float,
                 density_kg_m3: float) -> None:
        self._indptr, self._indices = indptr, indices
        self._stiffness, self._mass = stiffness, mass
        self._offsets, self._slots, self._values = basis_offsets, basis_slots, basis_values
        self._kinds = tuple(kinds)
        self._neutral = np.array([kind.neutral for kind in self._kinds], dtype=np.float64)
        self._sound_speed, self._density = sound_speed_m_s, density_kg_m3
        self._table = csc_matrix((basis_values, basis_slots, basis_offsets), shape=(len(indices), len(self._kinds)))
        self._blocks: tuple[BasisBlock, ...] | None = None

    def scales(self, frequency_hz: float) -> NDArray[np.complex128]:
        """每個係數的 ``∂A/∂c_k`` 前面那個倍率。"""
        omega = 2.0 * math.pi * frequency_hz
        by_kind = {CoefficientKind.STIFFNESS: 1.0 + 0.0j,
                   CoefficientKind.MASS: complex(-((omega / self._sound_speed) ** 2)),
                   CoefficientKind.ADMITTANCE: 1j * omega * self._density}
        return np.array([by_kind[kind] for kind in self._kinds], dtype=np.complex128)

    def system(self, coefficients: NDArray[np.complex128], frequency_hz: float) -> csr_matrix[np.complex128]:
        """一個頻點的系統矩陣；每次都是新的一份，分解器改到也不會回頭弄髒固定模型。"""
        wave_number = 2.0 * math.pi * frequency_hz / self._sound_speed
        weights = self.scales(frequency_hz) * (coefficients - self._neutral)
        data = np.asarray(self._stiffness - wave_number**2 * self._mass, dtype=np.complex128)
        data.real += self._table @ weights.real
        data.imag += self._table @ weights.imag
        size = len(self._indptr) - 1
        return csr_matrix((data, self._indices.copy(), self._indptr.copy()), shape=(size, size))

    def blocks(self) -> tuple[BasisBlock, ...]:
        """每個係數的小矩陣；第一次要導數時才建，只求值的模型不付這份記憶體。"""
        if self._blocks is None:
            rows = np.repeat(np.arange(len(self._indptr) - 1, dtype=np.int64), np.diff(self._indptr))
            spans = [slice(int(a), int(b)) for a, b in zip(self._offsets[:-1], self._offsets[1:], strict=True)]
            self._blocks = tuple(
                BasisBlock.from_entries(rows[self._slots[span]], self._indices[self._slots[span]].astype(np.int64),
                                        self._values[span]) for span in spans)
        return self._blocks


@dataclass(frozen=True, eq=False)
class SolvedColumns:
    """一個頻點全部右側的解 (自由度, 右側)、逐欄殘差與修正步數（處理器是 0）。"""

    solutions: NDArray[np.complex128]
    residuals: tuple[float, ...]
    refinement_steps: int


# fem_sweep 的修正迴圈報錯時只寫「喇叭 右側 3」；它不能改，名字在這裡對回去。
_COLUMN = re.compile(r"(?:喇叭 )?右側 (\d+)")


def _named(message: str, names: Sequence[str]) -> str:
    return _COLUMN.sub(lambda found: f"右側 {names[int(found[1])]}", message)


class ColumnSweep:
    """一個模型在一套求解上的分解資源：解、逐欄殘差、欄數切換與釋放。解到一半出事就自己放掉、不再收題。"""

    def __init__(self, settings: BackendSettings) -> None:
        require_supported(settings.backend)
        self.settings = settings
        self._sweep: CpuSweep | GpuSweep | None = None
        self._columns = 0
        self._anchor: tuple[NDArray[np.int32], NDArray[np.int32]] | None = None
        self._closed = False

    def solve(self, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]], *,
              names: Sequence[str], frequency_hz: float) -> SolvedColumns:
        """同一個矩陣解好幾個具名右側。非零位置跟第一次不同就拒（還沒碰分解器，資源留著）。"""
        if self._closed:
            raise DirectSolveError("求解資源已關閉")
        if not loads or len(loads) != len(names):
            raise DirectContractError(f"右側 {len(loads)} 個、名字 {len(names)} 個，要一樣多而且不是空的")
        self._check_pattern(system)
        try:
            return self._solve(system, loads, names, frequency_hz)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """放掉分解器；可以重複叫。"""
        self._closed = True
        self._release()

    def _release(self) -> None:
        sweep, self._sweep = self._sweep, None
        if sweep is not None:
            sweep.close()

    def _check_pattern(self, system: csr_matrix[np.complex128]) -> None:
        """自己留第一次的結構來比：pydiso 只比非零格數，顯卡那一支重建之後也不記得前一個。"""
        if self._anchor is None:
            self._anchor = system.indptr.copy(), system.indices.copy()
        elif not (np.array_equal(system.indptr, self._anchor[0]) and np.array_equal(system.indices, self._anchor[1])):
            raise DirectContractError("矩陣的非零位置跟這個模型第一次解的不同")

    def _sweep_for(self, system: csr_matrix[np.complex128], columns: int) -> CpuSweep | GpuSweep:
        settings = self.settings
        if settings.cpu_threads is not None:
            if self._sweep is None:
                self._sweep = CpuSweep(system, threads=settings.cpu_threads)
            return self._sweep
        if gpu_residual_limit() is not None:
            raise BackendUnavailable("這個行程已經替 04 登記過顯卡分解器；直解要在獨立的乾淨行程裡跑，不能兩層拿卡鎖")
        if self._sweep is None or columns != self._columns:
            self._release()  # 先放掉再建，兩份分解不同時佔顯存
            self._sweep = GpuSweep(max_relative_residual=settings.max_relative_residual,
                                   factor_factory=settings.factor_factory, refinement_target=settings.refinement_target)
            self._columns = columns
        return self._sweep

    def _solve(self, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]], names: Sequence[str],
               frequency_hz: float) -> SolvedColumns:
        sweep = self._sweep_for(system, len(loads))
        try:
            columns = sweep.solve(system, loads, frequency_hz)
        except FemDeviceUnavailable as exc:
            raise BackendUnavailable(f"{frequency_hz} Hz：{exc}") from exc
        except Exception as exc:
            detail = _named(str(exc), names)
            raise DirectSolveError(f"直解失敗：{frequency_hz} Hz（{type(exc).__name__}: {detail}）") from exc
        limit = self.settings.max_relative_residual
        residuals = tuple(relative_residual(system, u, b) for u, b in zip(columns, loads, strict=True))
        for name, residual in zip(names, residuals, strict=True):
            if not math.isfinite(residual) or residual > limit:
                raise DirectSolveError(
                    f"直解殘差失常：{frequency_hz} Hz、右側 {name}、相對殘差 {residual}（上限 {limit}）")
        steps = sweep.refinement_steps[-1] if isinstance(sweep, GpuSweep) else 0
        return SolvedColumns(np.stack(columns, axis=1), residuals, steps)
