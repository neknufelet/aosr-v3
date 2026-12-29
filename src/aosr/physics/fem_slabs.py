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

**掃頻**　``fem_sweep`` 在 04 的物理身分裡，改一個字舊結果就全部要重算，所以不動它。處理器那一條照用它的求解，趁同一個矩陣、
每一欄右側與解都還在，用同一支 :func:`~aosr.physics.fem_sweep.relative_residual` 逐欄量殘差、整份交回，不重解、不只報最大。
任一欄超過上限或不是有限數就停，點名頻率與右側。

**顯卡那一條的修正迴圈是這裡自己的一份**（:func:`refine`，2026-12-28 大房實測太慢）。算式、修正目標、至少修一步、
最多幾步、收不收，都跟 ``fem_sweep`` 那一支相同。用它的有兩條：

- 正式的 cuDSS 分解器走 :mod:`aosr.physics.gpu_resident_sweep`：組裝、分解、回代與殘差全部留在顯存（#2221）。接線在公開入口
  ``direct_api``，這一支不認識它，只把兩邊要一樣的東西攤出來共用：:meth:`SlabSystem.numbers`、:meth:`SlabSystem.parts`、
  :func:`refine`、:func:`record_steps`、:func:`named_failure`、:func:`require_within`、:func:`require_unregistered`。
- 其他交進來的分解器走 :class:`_ReusingGpuSweep`：組裝與殘差在處理器，解、步數與殘差跟 ``fem_sweep`` 逐位一樣；只有兩處不同：

- 一間大房每頻要動到幾百 MB 的矩陣與右側。逐頻配置再歸還，系統就一直在找連續的大塊記憶體，光等這個就佔掉大半時間；
  所以一套分解器只配一次（:class:`_ColumnBuffers`、:class:`ReusedSystem`），逐頻原地重寫，分解器放掉時一起放。
- 「量殘差」與「算修正量」要的是同一個 ``b − A u``，每一個解只乘一次：初解一次、每修一步一次。收下的那個解，殘差一定是拿它自己
  重算的，不沿用上一步的。

**直接叫 scipy 底層的只有兩處**（:func:`_product`、:meth:`SlabSystem._weighted`）：原地寫、不另外配置，``@`` 做不到。底層自己什麼都
不核，長短差一點就讀寫到別人的記憶體，輸入輸出是同一塊就默默算成零；所以寫第一格之前全部核完，不合就報錯、一格都不動。每次都核的是
型別、形狀、連續、可不可寫、有沒有疊在一起，都不必看內容；非零位置要從頭看到尾，只在建立時看一次（:class:`_Rows`、:class:`SlabSystem`）。

只求值跟求值加伴隨的欄數不同。處理器一欄一欄解，同一個分解器撐得住；顯卡分解器換右側時形狀要跟原來相同
（nvmath 1.0.0 的 ``reset_operands`` 會核），所以欄數一變就先放掉舊的、照同一個結構重建。兩種都是每頻只分解一次。

搜尋要在自己的乾淨行程裡跑：卡鎖由外層拿放。這裡直接建 ``GpuSweep``、不走登記入口；行程若已經替 04 登記過顯卡分解器，
再建就會多拿一層內鎖，明拒。選了顯卡就只用顯卡，任何失敗都照實報錯，不換處理器。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import _sparsetools, csc_matrix, csr_matrix

from aosr.physics.fem_adjoint import BasisBlock, DirectContractError
from aosr.physics.fem_sweep import (
    MAX_REFINEMENT_STEPS, CpuSweep, FactorFactory, FemDeviceUnavailable, GpuSweep, SinglePrecisionFactor, _GpuFactory, gpu_residual_limit,
    relative_residual,
)

# 比整條非零位置時一次看幾格：一次比完要另配一塊跟非零格一樣多的暫存。
_COMPARED_AT_ONCE = 1 << 20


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


# ---- 進底層之前：先核完，再寫第一格 ----

type _Places = NDArray[np.int32 | np.int64]


def _require(what: str, array: object, dtype: type[np.generic], shape: tuple[int, ...], *, written: bool = False) -> None:
    """型別與形狀剛好、C 連續，要寫的還要可寫；不轉型、不複製、不攤開。"""
    if not isinstance(array, np.ndarray):
        raise DirectContractError(f"{what}要是 numpy 陣列，收到 {type(array).__name__}")
    if array.dtype != dtype or array.shape != shape or not array.flags.c_contiguous or not (array.flags.writeable or not written):
        raise DirectContractError(f"{what}要是 {shape} 的 {dtype.__name__}、C 連續{'、可寫' if written else ''}；收到 {array.shape} 的 "
                                  f"{array.dtype}、{'' if array.flags.c_contiguous else '不'}連續、{'' if array.flags.writeable else '不'}可寫")


def _apart(what: str, out: NDArray[np.generic], *sources: NDArray[np.generic]) -> None:
    """要寫的那一塊不能疊到還要讀的任何一塊。"""
    if any(np.shares_memory(out, source) for source in sources):
        raise DirectContractError(f"{what}跟輸入是同一塊記憶體：一寫就蓋掉還沒讀的輸入")


def _check_places(what: str, bounds: _Places, places: _Places, limit: int) -> None:
    """壓縮稀疏格式的位置從頭看到尾：段界從 0 起、不減、停在總數，位置都在 ``[0, limit)``。"""
    if not bounds.size or bounds[0] != 0 or bounds[-1] != places.size or np.any(bounds[1:] < bounds[:-1]):
        raise DirectContractError(f"{what}的段界要從 0 起、不減、停在總數 {places.size}")
    if places.size and not (places.min() >= 0 and places.max() < limit):
        raise DirectContractError(f"{what}的位置要在 0 到 {limit - 1} 之間")


def _immutable_1d[Scalar: np.generic](what: str, array: NDArray[Scalar], dtype: type[np.generic]) -> NDArray[Scalar]:
    """交來的那一排數字，之後誰都改不到的一份。型別、軸數或排法不對先拒，不順手修好。

    一路往回找，每一層都不可寫、最底下是 ``bytes`` 的（固定模型交來的就是）直接用；其餘一律另存，底下同樣是 ``bytes``。只看手上這
    一把「不可寫」不夠：那只管這一把檢視，同一塊記憶體可能還有別把寫得到；自己配的那種，不可寫的旗標也隨時翻得回來。"""
    _require(what, array, dtype, (np.size(array),))
    owner: object = array
    while isinstance(owner, np.ndarray) and not owner.flags.writeable:
        owner = owner.base
    return array if isinstance(owner, bytes) else np.frombuffer(array.tobytes(), dtype=array.dtype)


def _apart_view[Scalar: np.generic](array: NDArray[Scalar]) -> NDArray[Scalar]:
    """同一塊 ``bytes`` 上另開的一把，不多抄一份。內容改不動的陣列，物件自己的型別與形狀還是改得動；所以自己留的那一把跟別人手上的
    一定是兩個物件，往回也只找得到 ``bytes``，找不到另一把。"""
    owner: object = array
    while isinstance(owner, np.ndarray):
        owner = owner.base
    if not isinstance(owner, bytes):
        raise DirectContractError(f"只有底下是 bytes 的才能另開一把，這一塊底下是 {type(owner).__name__}")
    start = array.ctypes.data - np.frombuffer(owner, dtype=np.uint8).ctypes.data
    return np.frombuffer(owner, dtype=array.dtype, count=array.size, offset=start)


def _index_type(bounds: _Places) -> type[np.int32 | np.int64]:
    return np.int64 if isinstance(bounds, np.ndarray) and bounds.dtype == np.int64 else np.int32


class _Rows:
    """一份核過的非零位置（CSR）。建的時候從頭看一次，之後就不重看；要留著重用的用 :meth:`kept`，自己一份、不可寫，外面改不到。"""

    def __init__(self, indptr: _Places, indices: _Places, shape: tuple[int, int]) -> None:
        _require("矩陣的段界", indptr, _index_type(indptr), (shape[0] + 1,))
        _require("矩陣的欄號", indices, _index_type(indptr), (np.size(indices),))
        _check_places("矩陣", indptr, indices, shape[1])
        self.indptr, self.indices, self.shape = indptr, indices, shape

    @classmethod
    def of(cls, system: csr_matrix[np.complex128]) -> _Rows:
        if not isinstance(system, csr_matrix):
            raise DirectContractError(f"矩陣要是 csr_matrix，收到 {type(system).__name__}")
        return cls(system.indptr, system.indices, system.shape)

    def kept(self) -> _Rows:
        copied = self.indptr.copy(), self.indices.copy()
        for array in copied:
            array.flags.writeable = False
        self.indptr, self.indices = copied
        return self

    def check_values(self, system: csr_matrix[np.complex128]) -> None:
        """矩陣的數值跟這份位置一格對一格。"""
        _require("矩陣的數值", system.data, np.complex128, (self.indices.size,))

    def same_as(self, system: csr_matrix[np.complex128]) -> bool:
        return isinstance(system, csr_matrix) and system.shape == self.shape and _same(system.indptr, self.indptr) and _same(system.indices, self.indices)


class FixedParts(NamedTuple):
    """組裝器自己那一份攤開來，給顯存管線搬上卡用；內容跟 :meth:`SlabSystem.fill` 讀的是同一份。

    ``offsets``／``owners``／``entries`` 是疊表照非零格排：第 t 格要加的是 ``offsets[t]:offsets[t+1]`` 那幾筆，``owners`` 是第幾個
    係數（由小到大，跟 ``fill`` 的累加次序相同）、``entries`` 是固定矩陣的值。"""

    indptr: _Places
    indices: _Places
    stiffness: NDArray[np.float64]
    mass: NDArray[np.float64]
    offsets: _Places
    owners: _Places
    entries: NDArray[np.float64]

    def check(self, coefficients: int) -> None:
        """搬上卡之前從頭核一次：顯卡的程式庫與核心只收裸位址，位置錯了不會講，只會讀寫到別人的記憶體。"""
        held = np.size(self.indices)
        for what, places, count in (("矩陣的段界", self.indptr, np.size(self.indptr)), ("矩陣的欄號", self.indices, held),
                                    ("疊表的段界", self.offsets, held + 1), ("疊表的係數", self.owners, np.size(self.owners))):
            if places.dtype != np.int32:
                raise DirectContractError(f"{what}要是 32 位元整數才能上卡，收到 {places.dtype}")
            _require(what, places, np.int32, (count,))
        for what, values, count in (("剛度", self.stiffness, held), ("質量", self.mass, held), ("疊表的數值", self.entries, np.size(self.owners))):
            _require(what, values, np.float64, (count,))
        _check_places("矩陣", self.indptr, self.indices, len(self.indptr) - 1)
        _check_places("疊表", self.offsets, self.owners, coefficients)


class SlabSystem:
    """一個固定模型的逐頻矩陣。非零位置只有一份，每頻只填數值。

    ``basis_offsets``／``basis_slots``／``basis_values`` 是全部固定矩陣疊成的稀疏表：第 k 個係數佔
    ``offsets[k]:offsets[k+1]`` 那一段，``slots`` 是它在非零格裡排第幾格。

    建立時全部收成改不動的一份（:func:`_immutable_1d`）、另開自己的一把（:func:`_apart_view`）再核；組裝與導數（:meth:`blocks`）讀的
    是同一份，外面之後怎麼改都碰不到。
    """

    def __init__(self, *, indptr: NDArray[np.int32], indices: NDArray[np.int32], stiffness: NDArray[np.float64],
                 mass: NDArray[np.float64], basis_offsets: NDArray[np.int64], basis_slots: NDArray[np.int32],
                 basis_values: NDArray[np.float64], kinds: Sequence[CoefficientKind], sound_speed_m_s: float,
                 density_kg_m3: float) -> None:
        self._indptr = _apart_view(_immutable_1d("矩陣的段界", indptr, _index_type(indptr)))
        self._indices = _apart_view(_immutable_1d("矩陣的欄號", indices, _index_type(indptr)))
        size, held = self._indptr.size - 1, self._indices.size
        _Rows(self._indptr, self._indices, (size, size))  # 只借它從頭核一次；逐頻那一份由掃頻自己留
        self._stiffness = _apart_view(_immutable_1d("剛度", stiffness, np.float64))
        self._mass = _apart_view(_immutable_1d("質量", mass, np.float64))
        for what, values in (("剛度", self._stiffness), ("質量", self._mass)):
            _require(what, values, np.float64, (held,))
        self._kinds = tuple(kinds)
        self._neutral = np.array([kind.neutral for kind in self._kinds], dtype=np.float64)
        self._sound_speed, self._density = sound_speed_m_s, density_kg_m3
        offsets, slots = _immutable_1d("疊表的段界", basis_offsets, np.int64), _immutable_1d("疊表的位置", basis_slots, np.int32)
        entries = _immutable_1d("疊表的數值", basis_values, np.float64)
        _require("疊表的段界", offsets, np.int64, (len(self._kinds) + 1,))
        _require("疊表的數值", entries, np.float64, (slots.size,))
        _check_places("疊表", offsets, slots, held)
        self._table = csc_matrix((entries, slots, offsets), shape=(held, len(self._kinds)), copy=False)
        # 導數讀的就是表裡那三塊；數值與位置 scipy 收進去時自己另開了一把，不多抄。段界一定是另存的：稀疏表的兩排位置要同一種整數，
        # scipy 把它換成 32 位元，所以這裡再鎖一次。
        self._values, self._slots, self._offsets = self._table.data, self._table.indices, self._table.indptr
        for array in (self._values, self._slots, self._offsets):
            array.setflags(write=False)
        self._blocks: tuple[BasisBlock, ...] | None = None

    @property
    def size(self) -> int:
        """自由度數。"""
        return len(self._indptr) - 1

    @property
    def coefficients(self) -> int:
        """係數個數。"""
        return len(self._kinds)

    def scales(self, frequency_hz: float) -> NDArray[np.complex128]:
        """每個係數的 ``∂A/∂c_k`` 前面那個倍率。"""
        omega = 2.0 * math.pi * frequency_hz
        by_kind = {CoefficientKind.STIFFNESS: 1.0 + 0.0j,
                   CoefficientKind.MASS: complex(-((omega / self._sound_speed) ** 2)),
                   CoefficientKind.ADMITTANCE: 1j * omega * self._density}
        return np.array([by_kind[kind] for kind in self._kinds], dtype=np.complex128)

    def numbers(self, coefficients: NDArray[np.complex128], frequency_hz: float) -> tuple[float, NDArray[np.complex128]]:
        """組一頻要的兩樣：``k²``，與每個係數乘在自己那張固定矩陣前面的倍率。處理器與顯存兩條組裝都從這裡拿，才會逐位相同。"""
        _require("係數", coefficients, np.complex128, (len(self._kinds),))
        wave_number = 2.0 * math.pi * frequency_hz / self._sound_speed
        return wave_number**2, np.asarray(self.scales(frequency_hz) * (coefficients - self._neutral), dtype=np.complex128)

    def parts(self) -> FixedParts:
        """固定矩陣與疊表攤開來，交出去之前從頭核過。前四塊另開一把、不多抄；疊表換成照非零格排是現做的一份，搬上卡之後就可以丟。"""
        table, held = self._table, len(self._indices)
        # 換排法的是 scipy 的底層程式：它只照形狀去讀段界與位置，長短、型別、軸數錯了都不會講，所以叫它之前全部先核。
        if table.shape != (held, self.coefficients):
            raise DirectContractError(f"疊表的形狀要是 {(held, self.coefficients)}，收到 {table.shape}")
        _require("疊表的段界", table.indptr, np.int32, (self.coefficients + 1,))
        _require("疊表的位置", table.indices, np.int32, (np.size(table.indices),))
        _require("疊表的數值", table.data, np.float64, (np.size(table.indices),))
        _check_places("疊表", table.indptr, table.indices, held)
        by_place = table.tocsr()
        found = FixedParts(_apart_view(self._indptr), _apart_view(self._indices), _apart_view(self._stiffness), _apart_view(self._mass),
                           by_place.indptr, by_place.indices, by_place.data)
        found.check(self.coefficients)
        return found

    def system(self, coefficients: NDArray[np.complex128], frequency_hz: float) -> csr_matrix[np.complex128]:
        """一個頻點的系統矩陣；每次都是新的一份，分解器改到也不會回頭弄髒固定模型。逐頻掃的走 :class:`ReusedSystem`。"""
        return ReusedSystem(self).at(coefficients, frequency_hz)

    def blank(self) -> csr_matrix[np.complex128]:
        """位置另存一份、數值還沒填的矩陣。"""
        size = len(self._indptr) - 1
        return csr_matrix((np.zeros(len(self._indices), dtype=np.complex128), self._indices.copy(), self._indptr.copy()), shape=(size, size))

    def fill(self, matrix: csr_matrix[np.complex128], scratch: NDArray[np.float64], coefficients: NDArray[np.complex128],
             frequency_hz: float) -> None:
        """把一個頻點的數值原地寫進 ``matrix``；``scratch`` 是跟非零格一樣長的暫存。"""
        _require("係數", coefficients, np.complex128, (len(self._kinds),))
        if not isinstance(matrix, csr_matrix):
            raise DirectContractError(f"矩陣要是 csr_matrix，收到 {type(matrix).__name__}")
        data, needed = matrix.data, (coefficients, matrix.indices, matrix.indptr)
        _require("矩陣的數值", data, np.complex128, (len(self._indices),), written=True)
        self._check_written("矩陣的數值", data, *needed)
        self._check_scratch(scratch, data, *needed)
        wave_number_squared, weights = self.numbers(coefficients, frequency_hz)
        np.multiply(self._mass, wave_number_squared, out=scratch)
        np.subtract(self._stiffness, scratch, out=scratch)
        data[:] = scratch  # 實數寫進複數：虛部一起歸零
        for part, weight in ((data.real, weights.real.copy()), (data.imag, weights.imag.copy())):
            self._weighted(weight, scratch)
            np.add(part, scratch, out=part)

    def _check_scratch(self, scratch: NDArray[np.float64], *sources: NDArray[np.generic]) -> None:
        _require("暫存", scratch, np.float64, (len(self._indices),), written=True)
        self._check_written("暫存", scratch, *sources)

    def _check_written(self, what: str, out: NDArray[np.generic], *sources: NDArray[np.generic]) -> None:
        """要寫的那一塊不能疊到 ``sources``，也不能疊到自己留的固定矩陣與疊表。"""
        _apart(what, out, *sources, self._stiffness, self._mass, self._table.data, self._table.indices, self._table.indptr)

    def _weighted(self, weights: NDArray[np.float64], out: NDArray[np.float64]) -> None:
        """``out = 疊表 @ weights``，原地寫。倍率剛好是零的係數（那一片是空氣，或這一部沒有份）整段跳過：加零不改任何一格，
        其餘的累加次序沒變，所以跟整張表一起乘逐位相同。"""
        _require("倍率", weights, np.float64, (len(self._kinds),))
        self._check_scratch(out, weights)
        table, moving = self._table, np.flatnonzero(weights)
        out.fill(0.0)
        for run in np.split(moving, np.flatnonzero(np.diff(moving) != 1) + 1):
            if run.size:
                first, stop = int(run[0]), int(run[-1]) + 1
                _sparsetools.csc_matvec(len(out), stop - first, table.indptr[first:stop + 1], table.indices, table.data, weights[first:stop], out)

    def blocks(self) -> tuple[BasisBlock, ...]:
        """每個係數的小矩陣；第一次要導數時才建，只求值的模型不付這份記憶體。"""
        if self._blocks is None:
            rows = np.repeat(np.arange(len(self._indptr) - 1, dtype=np.int64), np.diff(self._indptr))
            spans = [slice(int(a), int(b)) for a, b in zip(self._offsets[:-1], self._offsets[1:], strict=True)]
            self._blocks = tuple(
                BasisBlock.from_entries(rows[self._slots[span]], self._indices[self._slots[span]].astype(np.int64),
                                        self._values[span]) for span in spans)
        return self._blocks


class ReusedSystem:
    """一個固定模型的逐頻矩陣，整場只配一次：同一張矩陣、同一條暫存，每頻原地換數值。

    交出去的一直是同一個物件，算下一頻就被蓋掉；要留的人自己複製。"""

    def __init__(self, slabs: SlabSystem) -> None:
        self._slabs, self._matrix = slabs, slabs.blank()
        self._scratch = np.empty(self._matrix.nnz, dtype=np.float64)

    def at(self, coefficients: NDArray[np.complex128], frequency_hz: float) -> csr_matrix[np.complex128]:
        self._slabs.fill(self._matrix, self._scratch, coefficients, frequency_hz)
        return self._matrix


@dataclass(frozen=True, eq=False)
class SolvedColumns:
    """一個頻點全部右側的解 (自由度, 右側)、逐欄殘差與修正步數（處理器是 0）。

    顯卡那一條的 ``solutions`` 是整場重用的那一塊，同一個 :class:`ColumnSweep` 解下一頻就被蓋掉；要留的人自己複製。"""

    solutions: NDArray[np.complex128]
    residuals: tuple[float, ...]
    refinement_steps: int


# ---- 兩條顯卡路共用：修正規則、報錯與最後一關 ----

def refine(measure: Callable[[], tuple[float, ...]], correct: Callable[[], bool], *, names: Sequence[str], frequency_hz: float,
           goal: float, limit: float) -> tuple[tuple[float, ...], int]:
    """單精度初解已經放好，修到每一欄都 ≤ ``goal``；回（收下的那個解的逐欄殘差, 修了幾步）。

    ``measure`` 量目前這個解的逐欄殘差；``correct`` 拿剛量的殘差再解一次、加回去，解沒動就回 False。解一動就重量，所以收下的殘差
    一定是拿收下的那個解算的。

    至少修一步：單精度初解的殘差再小也不收（接近共振時負載的小量被捨掉，殘差很小、座位聲壓卻差好幾倍，同 ``refine_to_limit``）。
    修滿 :data:`~aosr.physics.fem_sweep.MAX_REFINEMENT_STEPS` 步還沒到目標、但每一欄都在收解上限內也收；出現非有限數就報錯。"""
    residuals = measure()
    for steps in range(MAX_REFINEMENT_STEPS + 1):
        for name, residual in zip(names, residuals, strict=True):
            if not math.isfinite(residual) or (steps == MAX_REFINEMENT_STEPS and residual > limit):
                raise RuntimeError(f"完整解殘差失常：{frequency_hz} Hz、右側 {name}、相對殘差 {residual}")
        if steps > 0 and (all(residual <= goal for residual in residuals) or steps == MAX_REFINEMENT_STEPS):
            return residuals, steps
        if correct():
            residuals = measure()
    raise RuntimeError("完整解修正未收斂")


def record_steps(sweep: GpuSweep, steps: int, residuals: Sequence[float], *, goal: float, frequency_hz: float) -> None:
    """記下這一頻修了幾步；修滿步數還帶著沒到目標的欄，就在這一支與整個行程的名單上各記一筆。"""
    sweep.refinement_steps.append(steps)
    if any(residual > goal for residual in residuals):
        sweep.short_of_target.append(frequency_hz)
        _GpuFactory.short_of_target.append(frequency_hz)


@contextmanager
def named_failure(frequency_hz: float) -> Iterator[None]:
    """求解途中的錯一律換成點名頻率的兩種：裝置用不了，或直解失敗。"""
    try:
        yield
    except FemDeviceUnavailable as exc:
        raise BackendUnavailable(f"{frequency_hz} Hz：{exc}") from exc
    except Exception as exc:
        raise DirectSolveError(f"直解失敗：{frequency_hz} Hz（{type(exc).__name__}: {exc}）") from exc


def require_within(solved: SolvedColumns, names: Sequence[str], *, frequency_hz: float, limit: float) -> None:
    """交出去之前的最後一關：任一欄超過收解上限或不是有限數就停，點名頻率與右側。"""
    for name, residual in zip(names, solved.residuals, strict=True):
        if not math.isfinite(residual) or residual > limit:
            raise DirectSolveError(f"直解殘差失常：{frequency_hz} Hz、右側 {name}、相對殘差 {residual}（上限 {limit}）")


def require_unregistered() -> None:
    """直解上卡之前：這個行程不能已經替 04 登記過顯卡分解器。"""
    if gpu_residual_limit() is not None:
        raise BackendUnavailable("這個行程已經替 04 登記過顯卡分解器；直解要在獨立的乾淨行程裡跑，不能兩層拿卡鎖")


# ---- 處理器修正的顯卡路：單精度分解＋雙精度修正，大塊記憶體整場重用 ----

def multiply_into(system: csr_matrix[np.complex128], vectors: NDArray[np.complex128], out: NDArray[np.complex128]) -> None:
    """``out = system @ vectors``，原地寫、不另外配置。兩塊都是 (自由度, 右側)、一列一個自由度地連著放；不是就報錯，不偷偷複製。

    跟 scipy 的 ``@`` 叫同一支內部程式，逐位相同；``@`` 自己每次都要配一塊新的結果。非零位置每叫一次就從頭核一次；逐頻的掃頻
    自己留著核過的那一份，直接走 :func:`_product`。"""
    _product(_Rows.of(system), system, vectors, out)


def _product(rows: _Rows, system: csr_matrix[np.complex128], vectors: NDArray[np.complex128], out: NDArray[np.complex128]) -> None:
    """:func:`multiply_into` 的後半：位置照 ``rows`` 那份核過的，``system`` 只拿數值；其餘的每次都核，全部過了才寫第一格。"""
    rows.check_values(system)
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
        raise DirectContractError("要乘的那一塊要是 (自由度, 右側) 的二維陣列")
    columns = vectors.shape[1]
    _require("要乘的那一塊", vectors, np.complex128, (rows.shape[1], columns))
    _require("乘出來的那一塊", out, np.complex128, (rows.shape[0], columns), written=True)
    _apart("乘出來的那一塊", out, vectors, system.data, rows.indices, rows.indptr)
    out.fill(0.0)
    _sparsetools.csr_matvecs(*rows.shape, columns, rows.indptr, rows.indices, system.data, vectors.reshape(-1, copy=False), out.reshape(-1, copy=False))


class _ColumnBuffers:
    """一套分解器用的大塊記憶體，跟它同生共死。

    單精度的矩陣與右側交給分解器（自己的一份位置，它改到也不會弄髒別人）；雙精度的右側、解、乘積與殘差是修正要的。右側與殘差一欄一欄
    連著放（分解器要的次序，算長度也不必複製），解與乘積一列一列連著放（乘矩陣要的次序）。"""

    def __init__(self, rows: _Rows, system: csr_matrix[np.complex128], columns: int) -> None:
        shape = system.shape[0], columns
        self._rows = rows
        self.single = csr_matrix((np.empty(system.nnz, dtype=np.complex64), system.indices.copy(), system.indptr.copy()), shape=system.shape)
        self.right = np.empty(shape, dtype=np.complex64, order="F")
        self.loads = np.empty(shape, dtype=np.complex128, order="F")
        self.residual = np.empty(shape, dtype=np.complex128, order="F")
        self.solution = np.empty(shape, dtype=np.complex128)
        self.product = np.empty(shape, dtype=np.complex128)
        self._size = np.empty(shape[0], dtype=np.float64)
        self._lengths: list[np.floating] = []

    def take(self, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]]) -> None:
        """這一頻的矩陣與右側；單精度那一份只給分解器用。"""
        for column, load in enumerate(loads):
            self.loads[:, column] = load
        self._lengths = [np.linalg.norm(self.loads[:, column]) for column in range(len(loads))]
        np.copyto(self.single.data, system.data, casting="same_kind")
        np.copyto(self.right, self.loads, casting="same_kind")

    def measure(self, system: csr_matrix[np.complex128]) -> tuple[float, ...]:
        """目前這個解的 ``r = b − A u``（留在 ``residual``）與逐欄 ``‖r‖₂/‖b‖₂``；量法同 ``fem_sweep.relative_residual``。只乘這一次。"""
        _product(self._rows, system, self.solution, self.product)
        np.subtract(self.loads, self.product, out=self.residual)
        return tuple(float(np.linalg.norm(self.residual[:, column]) / length) for column, length in enumerate(self._lengths))

    def correct(self, factor: SinglePrecisionFactor) -> bool:
        """全部欄的殘差除以同一個最大值、轉單精度再解一次，加回目前的解。殘差剛好是零就不解（不除零），回 False：解沒動。"""
        scale = max(float(np.max(np.abs(self.residual[:, column], out=self._size))) for column in range(self.residual.shape[1]))
        if scale <= 0.0:
            return False
        np.divide(self.residual, scale, out=self.residual)
        np.copyto(self.right, self.residual, casting="same_kind")
        factor.reset_operands(b=self.right)
        np.multiply(factor.solve().reshape(self.solution.shape), scale, out=self.product, dtype=np.complex128)
        np.add(self.solution, self.product, out=self.solution)
        return True


class _ReusingGpuSweep(GpuSweep):
    """直解自己的顯卡求解：分解器怎麼開、怎麼放、沒到目標的頻點怎麼記，都是 ``GpuSweep`` 那一份；修正迴圈與記憶體是這裡的。"""

    def __init__(self, rows: _Rows, *, max_relative_residual: float, factor_factory: FactorFactory, refinement_target: float) -> None:
        super().__init__(max_relative_residual=max_relative_residual, factor_factory=factor_factory, refinement_target=refinement_target)
        self._rows, self._make, self._goal = rows, factor_factory, refinement_target
        self._buffers: _ColumnBuffers | None = None

    def solve_columns(self, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]], *, names: Sequence[str],
                      frequency_hz: float) -> SolvedColumns:
        """每一欄的解與它自己的殘差。欄數與非零位置整場固定，由 :class:`ColumnSweep` 保證。"""
        try:
            if self._buffers is None:
                self._buffers = _ColumnBuffers(self._rows, system, len(loads))
            buffers = self._buffers
            buffers.take(system, loads)
            residuals, steps = self._refined(system, self._factorized_from(buffers), buffers, names, frequency_hz)
        except (ValueError, OSError, MemoryError) as exc:
            raise FemDeviceUnavailable(f"顯卡計算失敗：{frequency_hz} Hz（{type(exc).__name__}: {exc}）") from exc
        record_steps(self, steps, residuals, goal=self._goal, frequency_hz=frequency_hz)
        solutions = buffers.solution.view()
        solutions.flags.writeable = False
        return SolvedColumns(solutions, residuals, steps)

    def _factorized_from(self, buffers: _ColumnBuffers) -> SinglePrecisionFactor:
        """第一頻建分解器並排序，之後只換數值；兩種都重新分解一次。"""
        if self._factor is None:
            self._take_card()
            try:
                self._factor = self._make(buffers.single, buffers.right)
                self._factor.plan()
            except FemDeviceUnavailable:
                raise
            except Exception as exc:
                self.close()
                raise FemDeviceUnavailable(f"顯卡不能用：建顯卡分解器失敗（{type(exc).__name__}: {exc}）") from exc
        else:
            self._factor.reset_operands(a=buffers.single, b=buffers.right)
        self._factor.factorize()
        return self._factor

    def _refined(self, system: csr_matrix[np.complex128], factor: SinglePrecisionFactor, buffers: _ColumnBuffers, names: Sequence[str],
                 frequency_hz: float) -> tuple[tuple[float, ...], int]:
        """初解放進 ``buffers``，照 :func:`refine` 修到好。"""
        np.copyto(buffers.solution, factor.solve().reshape(buffers.solution.shape))
        return refine(lambda: buffers.measure(system), lambda: buffers.correct(factor), names=names, frequency_hz=frequency_hz,
                      goal=self._goal, limit=self._limit)

    def close(self) -> None:
        self._buffers = None
        super().close()


# ---- 一個模型的分解資源 ----

class ColumnSweep:
    """一個模型在一套求解上的分解資源：解、逐欄殘差、欄數切換與釋放。解到一半出事就自己放掉、不再收題。"""

    def __init__(self, settings: BackendSettings) -> None:
        require_supported(settings.backend)
        self.settings = settings
        self._sweep: CpuSweep | _ReusingGpuSweep | None = None
        self._columns = 0
        self._rows: _Rows | None = None
        self._closed = False

    def solve(self, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]], *,
              names: Sequence[str], frequency_hz: float) -> SolvedColumns:
        """同一個矩陣解好幾個具名右側。非零位置跟第一次不同就拒（還沒碰分解器，資源留著）。"""
        if self._closed:
            raise DirectSolveError("求解資源已關閉")
        if not loads or len(loads) != len(names):
            raise DirectContractError(f"右側 {len(loads)} 個、名字 {len(names)} 個，要一樣多而且不是空的")
        rows = self._checked_rows(system)
        if any(np.shape(load) != rows.shape[:1] for load in loads):  # 只有一格的右側會被攤成整條一樣
            raise DirectContractError(f"每一個右側都要是 {rows.shape[:1]} 的一條，收到 {[np.shape(load) for load in loads]}")
        try:
            return self._solve(rows, system, loads, names, frequency_hz)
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

    def _checked_rows(self, system: csr_matrix[np.complex128]) -> _Rows:
        """第一次把非零位置從頭核一次、自己留一份，後來每一頻都跟它比：pydiso 只比非零格數，顯卡那一支重建之後也不記得前一個。"""
        rows = self._rows
        if rows is None:
            rows = _Rows.of(system).kept()
        elif not rows.same_as(system):
            raise DirectContractError("矩陣的非零位置跟這個模型第一次解的不同")
        rows.check_values(system)
        self._rows = rows
        return rows

    def _sweep_for(self, rows: _Rows, system: csr_matrix[np.complex128], columns: int) -> CpuSweep | _ReusingGpuSweep:
        settings = self.settings
        if settings.cpu_threads is not None:
            if self._sweep is None:
                self._sweep = CpuSweep(system, threads=settings.cpu_threads)
            return self._sweep
        if settings.factor_factory is None or settings.refinement_target is None:
            raise DirectContractError("顯卡求解要有分解器工廠與修正目標")
        require_unregistered()
        if self._sweep is None or columns != self._columns:
            self._release()  # 先放掉再建，兩份分解不同時佔顯存
            self._sweep = _ReusingGpuSweep(rows, max_relative_residual=settings.max_relative_residual,
                                           factor_factory=settings.factor_factory, refinement_target=settings.refinement_target)
            self._columns = columns
        return self._sweep

    def _solve(self, rows: _Rows, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]], names: Sequence[str],
               frequency_hz: float) -> SolvedColumns:
        sweep = self._sweep_for(rows, system, len(loads))
        with named_failure(frequency_hz):
            found = (sweep.solve_columns(system, loads, names=names, frequency_hz=frequency_hz) if isinstance(sweep, _ReusingGpuSweep)
                     else sweep.solve(system, loads, frequency_hz))
        solved = found if isinstance(found, SolvedColumns) else _measured(system, loads, found)
        require_within(solved, names, frequency_hz=frequency_hz, limit=self.settings.max_relative_residual)
        return solved


def _measured(system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]],
              columns: Sequence[NDArray[np.complex128]]) -> SolvedColumns:
    """處理器的雙精度解：不修正，逐欄量殘差。"""
    residuals = tuple(relative_residual(system, u, b) for u, b in zip(columns, loads, strict=True))
    return SolvedColumns(np.stack(columns, axis=1), residuals, 0)


def _same(one: _Places, other: _Places) -> bool:
    return len(one) == len(other) and all(np.array_equal(one[at:at + _COMPARED_AT_ONCE], other[at:at + _COMPARED_AT_ONCE])
                                          for at in range(0, len(one), _COMPARED_AT_ONCE))
