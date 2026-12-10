"""低頻有限元素「每頻分解一次、一次解好幾個右側」的兩個實作：處理器與顯卡（#1639）。

- 處理器：pydiso（MKL PARDISO）雙精度，同一個物件每頻 ``refactor``，右側逐一一維解——跟改之前同一串呼叫，
  所以單緒時逐位不變；核心數由 :func:`aosr.runtime.fem_compute` 決定（沒設＝舊的單緒）。
- 顯卡：cuDSS 單精度分解（:func:`aosr.physics.fem_full_gpu.nvmath_factor`，第一頻 plan、之後 ``reset_operands``），
  全部右側一次解，再在處理器上用雙精度殘差修正到既有的 ``full_solve_max_relative_residual``（跟建替身同一個上限，
  由入口登記進來；同一個修正迴圈 :func:`refine_to_limit`）；修不到、出現非有限數就報錯。顯卡不能用就丟 :class:`FemDeviceUnavailable`，
  不退回處理器。

組裝矩陣、錨定非零位置、取座位都留在呼叫端；這裡只管「這一頻的矩陣、這幾個右側 → 這幾個解」。
顯卡分解器（nvmath，選用依賴、雲端不裝）由計算入口登記進來（:func:`use_gpu_factory`），這一支不 import 它：
裝置跟執行緒數一樣不進物理身分（不改算式，只改最後幾位；用了哪個裝置另記在分片與結果裡）。
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TextIO

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr import runtime

if TYPE_CHECKING:
    from pydiso.mkl_solver import MKLPardisoSolver

# 2026-11-07：109 房 105,462 自由度實測 1–2 步；沿用實驗的 10 步保護上限。
# 這是失敗截止次數，不是精度門檻；收解仍只看既有 full_solve_max_relative_residual。
MAX_REFINEMENT_STEPS = 10


class SinglePrecisionFactor(Protocol):
    """可替換的單精度分解器；操作順序與 nvmath DirectSolver 相同。"""

    def plan(self) -> None: ...
    def reset_operands(self, *, a: csr_matrix[np.complex64] | None = None,
                       b: NDArray[np.complex64] | None = None) -> None: ...
    def factorize(self) -> None: ...
    def solve(self) -> NDArray[np.complex64]: ...
    def free(self) -> None: ...


FactorFactory = Callable[[csr_matrix[np.complex64], NDArray[np.complex64]], SinglePrecisionFactor]


class FemDeviceUnavailable(RuntimeError):
    """選了顯卡但顯卡（或它的套件）用不了、或算到一半失敗；呼叫端照實報錯，不改用處理器。"""


class _PatternChanged(ValueError):
    """矩陣非零位置跟第一頻不同：是輸入的錯，不是顯卡的錯，照原樣的 ValueError 往外丟。"""


def relative_residual(system: csr_matrix[np.complex128], solution: NDArray[np.complex128],
                      load: NDArray[np.complex128]) -> float:
    """直接形成 ``b − A u`` 再取範數比；跟 :func:`aosr.physics.fem_reduced.relative_residual` 同一條式子。"""
    product = np.asarray(system @ solution, dtype=np.complex128)
    return float(np.linalg.norm(load - product) / np.linalg.norm(load))


def refine_to_limit(system: csr_matrix[np.complex128], loads: NDArray[np.complex128],
                    solution: NDArray[np.complex128], factor: SinglePrecisionFactor, *, limit: float,
                    frequency_hz: float, names: Sequence[str],
                    target: float | None = None) -> tuple[NDArray[np.complex128], int]:
    """單精度解交進來，雙精度殘差修正；回（解, 修了幾步）。

    至少修一步（第 0 步的單精度解再好也不收，3c 1）；每一欄都 ≤ ``target`` 就收（不給 ``target`` 就是 ``limit``，建替身那一路照舊）；修滿 :data:`MAX_REFINEMENT_STEPS`
    步還沒到 ``target``、但每一欄都 ≤ ``limit`` 也收；超過 ``limit`` 或出現非有限數就報錯。
    ``loads``／``solution`` 是 (自由度, 右側數)；``factor`` 已分解好這一頻、第 0 步的解已解過。
    每一步把全部欄的殘差除以同一個最大值、轉單精度再解一次。
    """
    goal = limit if target is None else target
    for steps in range(MAX_REFINEMENT_STEPS + 1):
        residuals = [relative_residual(system, solution[:, i], loads[:, i]) for i in range(loads.shape[1])]
        for name, residual in zip(names, residuals, strict=True):
            if not math.isfinite(residual) or (steps == MAX_REFINEMENT_STEPS and residual > limit):
                raise RuntimeError(f"完整解殘差失常：{frequency_hz} Hz、喇叭 {name}、相對殘差 {residual}")
        # 第一次單精度解殘差已在上限內也不收（3c 1）：接近共振時單精度把負載的小量捨掉，殘差很小、座位聲壓卻差好幾倍；
        # 至少做一次雙精度殘差修正才收。
        if steps > 0 and (all(residual <= goal for residual in residuals) or steps == MAX_REFINEMENT_STEPS):
            return solution, steps
        residual_vector = loads - np.asarray(system @ solution, dtype=np.complex128)
        scale = float(np.max(np.abs(residual_vector)))
        if scale > 0.0:  # 殘差剛好是零（已是精確解）時修正量就是零，不除零
            factor.reset_operands(b=np.asfortranarray((residual_vector / scale).astype(np.complex64)))
            # 對齊成 solution 的形狀：分解器單一右側回一維時，(N, 1) + (N,) 會被廣播成 (N, N)（審查 #1645 agy 中 2）。
            solution = solution + scale * np.asarray(factor.solve(), dtype=np.complex128).reshape(solution.shape)
    raise RuntimeError("完整解修正未收斂")


class FrequencySweep(Protocol):
    """一頻一個矩陣、好幾個一維右側，回同樣次序的一維解（complex128）。"""

    @property
    def device(self) -> runtime.FemDevice: ...
    def solve(self, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]],
              frequency_hz: float) -> list[NDArray[np.complex128]]: ...
    def close(self) -> None: ...


class CpuSweep:
    """pydiso 雙精度：建構時錨定（``factor=False``），每頻 ``refactor``，右側逐一一維解（整塊解會改最後一位）。"""

    device: runtime.FemDevice = "cpu"

    def __init__(self, anchor: csr_matrix[np.complex128], *, threads: int) -> None:
        runtime.preload_mkl()
        runtime.set_pardiso_threads(threads)
        from pydiso.mkl_solver import MKLPardisoSolver as solver_type

        self._solver: MKLPardisoSolver = solver_type(anchor, matrix_type="complex_symmetric", factor=False)

    def solve(self, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]],
              frequency_hz: float) -> list[NDArray[np.complex128]]:
        self._solver.refactor(system)
        return [self._solver.solve(load) for load in loads]

    def close(self) -> None:
        """pydiso 物件由回收器釋放；留這一格讓兩個實作同一個收尾寫法。"""


class _GpuFactory:
    """入口登記的顯卡分解器工廠、收解上限與顯卡鎖檔（:func:`use_gpu_factory`）；沒登記就選了顯卡是接線錯，照實報錯。"""

    factory: FactorFactory | None = None
    max_relative_residual: float | None = None
    refinement_target: float | None = None
    lock_path: Path | None = None
    # 修滿步數只到收解上限、沒到修正目標的頻點（Hz）：照實記下來，由入口寫進分片、結果與 stderr，不默默收。
    short_of_target: list[float] = []


def use_gpu_factory(factory: FactorFactory, *, max_relative_residual: float, refinement_target: float,
                    lock_path: Path) -> None:
    """計算入口（命令列，不在物理身分閉包裡）選了顯卡時登記真的顯卡分解器與修正上限；考卷登記假的。

    上限由入口讀建替身完整解那一格（``fem_reduced.toml`` 的 ``full_solve_max_relative_residual``）交進來，
    這一支不讀設定檔：它在物理與模態身分的閉包裡，多讀一份設定檔就多一個會讓舊結果失效的開關。
    """
    _GpuFactory.factory = factory
    _GpuFactory.max_relative_residual = max_relative_residual
    _GpuFactory.refinement_target = refinement_target
    _GpuFactory.lock_path = lock_path
    _GpuFactory.short_of_target = []


def take_short_of_target() -> tuple[float, ...]:
    """交出這個行程到現在為止「只修到收解上限、沒到修正目標」的頻點並清空（入口在開算前後各叫一次）。"""
    taken = tuple(_GpuFactory.short_of_target)
    _GpuFactory.short_of_target.clear()
    return taken


def gpu_residual_limit() -> float | None:
    """這個行程登記的顯卡收解上限（分片記下來，上限改了舊的顯卡分片就不收）；沒選顯卡是 ``None``。"""
    return _GpuFactory.max_relative_residual


def gpu_refinement_target() -> float | None:
    """這個行程登記的顯卡修正目標（低頻有限元素那把尺定的，比收解上限嚴）；沒選顯卡是 ``None``。"""
    return _GpuFactory.refinement_target


def _registered() -> tuple[FactorFactory, float, float]:
    factory, limit, target = _GpuFactory.factory, _GpuFactory.max_relative_residual, _GpuFactory.refinement_target
    if factory is None or limit is None or target is None:
        raise FemDeviceUnavailable("顯卡不能用：這個入口沒有接上顯卡分解器（選了顯卡卻沒登記，請回報）")
    return factory, limit, target


def _write_lock_wait(target: Path, waiting_since: float, acquired: float | None = None) -> None:
    """等鎖區間一次寫完再原子替換，父行程不會讀到半份 JSON。"""
    record = {"waiting_since": waiting_since}
    if acquired is not None:
        record["acquired"] = acquired
    temporary = target.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(record), encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


class GpuSweep:
    """cuDSS 單精度分解＋處理器雙精度修正；第一頻 plan，之後只換數值。非零位置跟第一頻不同就停。"""

    device: runtime.FemDevice = "gpu"

    def __init__(self, *, max_relative_residual: float, factor_factory: FactorFactory | None = None,
                 refinement_target: float | None = None) -> None:
        self._factory = factor_factory
        self._limit = max_relative_residual
        self._target = refinement_target
        self._factor: SinglePrecisionFactor | None = None
        self._anchor: csr_matrix[np.complex128] | None = None
        self._closed = False
        self._lock: TextIO | None = None
        self.refinement_steps: list[int] = []
        self.short_of_target: list[float] = []

    def _take_card(self) -> None:
        """整台機器的顯卡一次只給一支行程算（規定表：一張卡一次一個工作）：別人在算就照順序等，不報錯、不換處理器。

        鎖檔由入口登記（固定路徑，每支行程都對得上）；沒登記（考卷直接建）就不鎖。收掉時放開。
        """
        path = _GpuFactory.lock_path
        if path is None or self._lock is not None:
            return
        handle = path.open("a", encoding="utf-8")
        try:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                waiting_since = time.monotonic()
                sys.stderr.write("等顯卡：另一件低頻計算正在用，排在它後面\n")
                report = os.getenv("AOSR_FEM_LOCK_WAIT_PATH")
                if report is not None:
                    _write_lock_wait(Path(report), waiting_since)
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                acquired = time.monotonic()
                if report is not None:
                    _write_lock_wait(Path(report), waiting_since, acquired)
        except BaseException:
            handle.close()
            raise
        self._lock = handle

    def _factorized(self, system: csr_matrix[np.complex128], loads: NDArray[np.complex128]) -> SinglePrecisionFactor:
        if self._closed:
            raise RuntimeError("顯卡求解器已關閉")
        a, b = system.astype(np.complex64), np.asfortranarray(loads.astype(np.complex64))
        if self._factor is None:
            factory = self._factory if self._factory is not None else _registered()[0]
            self._take_card()
            try:
                self._factor = factory(a, b)
                self._factor.plan()
            except FemDeviceUnavailable:
                raise
            except Exception as exc:
                self.close()
                raise FemDeviceUnavailable(f"顯卡不能用：建顯卡分解器失敗（{type(exc).__name__}: {exc}）") from exc
            self._anchor = system.copy()
        else:
            anchor = self._anchor
            if anchor is None or not (system.shape == anchor.shape and np.array_equal(system.indptr, anchor.indptr)
                                      and np.array_equal(system.indices, anchor.indices)):
                raise _PatternChanged("有限元素矩陣非零位置與錨定矩陣不同")
            self._factor.reset_operands(a=a, b=b)
        self._factor.factorize()
        return self._factor

    def solve(self, system: csr_matrix[np.complex128], loads: Sequence[NDArray[np.complex128]],
              frequency_hz: float) -> list[NDArray[np.complex128]]:
        if not loads:
            return []
        block = np.asfortranarray(np.stack([np.asarray(load, dtype=np.complex128) for load in loads], axis=1))
        try:
            factor = self._factorized(system, block)
            solution = np.asarray(factor.solve(), dtype=np.complex128).reshape(block.shape)
            solution, steps = refine_to_limit(system, block, solution, factor, limit=self._limit, target=self._target,
                                              frequency_hz=frequency_hz, names=[f"右側 {i}" for i in range(len(loads))])
        except _PatternChanged:
            raise
        except (ValueError, OSError, MemoryError) as exc:
            # 這三種在算這間房存圖那條會被當成「聲壓場沒算成」吞掉、改走一般算法；顯卡的錯要照實報出來。
            raise FemDeviceUnavailable(f"顯卡計算失敗：{frequency_hz} Hz（{type(exc).__name__}: {exc}）") from exc
        self.refinement_steps.append(steps)
        if (self._target is not None and steps == MAX_REFINEMENT_STEPS
                and any(relative_residual(system, solution[:, i], block[:, i]) > self._target for i in range(len(loads)))):
            self.short_of_target.append(frequency_hz)
            _GpuFactory.short_of_target.append(frequency_hz)
        return [np.ascontiguousarray(solution[:, i]) for i in range(len(loads))]

    def close(self) -> None:
        """釋放顯卡資源與顯卡鎖；成功、失敗都由擁有者在區段結束時呼叫。只修到收解上限的頻點在這裡照實寫到 stderr。"""
        if self.short_of_target and not self._closed:
            listed = "、".join(f"{frequency:g}" for frequency in self.short_of_target)
            sys.stderr.write(f"顯卡修正有 {len(self.short_of_target)} 個頻點修滿 {MAX_REFINEMENT_STEPS} 步只到收解上限、"
                             f"沒到修正目標（照收）：{listed} Hz\n")
        self._closed = True
        try:
            if self._factor is not None:
                factor, self._factor = self._factor, None
                factor.free()
        finally:
            if self._lock is not None:
                handle, self._lock = self._lock, None
                handle.close()  # 關檔就放開 flock


def open_sweep(anchor: csr_matrix[np.complex128], *, compute: runtime.FemCompute | None = None,
               factor_factory: FactorFactory | None = None) -> FrequencySweep:
    """照這個行程的裝置設定開一個求解器；``compute`` 不給就讀 :func:`aosr.runtime.fem_compute`。

    處理器那一路用 ``anchor`` 錨定（呼叫端決定錨哪一頻）；顯卡那一路錨第一個真的解的矩陣。
    ``factor_factory`` 只給考卷換掉真的顯卡分解器。
    """
    chosen = runtime.fem_compute() if compute is None else compute
    if chosen.device == "gpu":
        factory, limit, target = _registered()
        return GpuSweep(max_relative_residual=limit, refinement_target=target, factor_factory=factor_factory or factory)
    return CpuSweep(anchor, threads=chosen.cpu_cores)
