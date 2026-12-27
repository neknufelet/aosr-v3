"""低頻有限元素實際怎麼算：每個入口一個呼叫點，跟「各段用顯卡還是處理器」那張規定表對（#1639）。

誰排版誰叫：搜尋那兩段由開分片的父行程（:class:`aosr.search.worker.SubprocessCompute`）叫一次，報它同時開了幾支、
每支幾緒；算這間房、自訂房間、模態檢查是單一行程，在那個行程裡叫。交的是**實際**開的，不是想要的。
比對本身在 :func:`aosr.config.compute_devices.checked_compute`：不合就丟 ``ComputeSpecMismatch``，不改用別的裝置。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TextIO

from aosr import runtime
from aosr.config.compute_devices import ActualCompute, checked_compute, stage_cpu_cores
from aosr.reporting import gpu_lease

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from scipy.sparse import csr_matrix

    from aosr.physics.fem_sweep import FactorFactory, SinglePrecisionFactor

FemStage = Literal["room_search_fem", "placement_search_fem", "room_run_fem", "room_model_fem", "modal_check"]


def checked_fem_compute(stage: FemStage, *, device: runtime.FemDevice, processes: int, threads_per_process: int,
                        chosen_cpu: bool) -> str:
    """跟規定表比；合就回那一行白話並寫到 stderr，不合丟 ``ComputeSpecMismatch``（顯卡段同時兩支以上、處理器一核等）。"""
    line = checked_compute(stage, ActualCompute(device, processes, threads_per_process, chosen_cpu=chosen_cpu))
    sys.stderr.write(f"{stage} {line}\n")
    return line


def fem_cores(stage: FemStage) -> int:
    """這一段用處理器時開幾核：規定表上那一格（處理器段的 cpu_cores、顯卡段准退回的 downgrade_cpu_cores）。"""
    return stage_cpu_cores(stage)


def in_process_fem_compute(stage: FemStage) -> str | None:
    """單一行程的入口：照這個行程拿到的設定報一行；父行程沒寫裝置（考卷、手動命令列）就不報、回 ``None``。"""
    compute = runtime.fem_compute()
    if not compute.explicit:
        return None
    return checked_fem_compute(stage, device=compute.device, processes=1,
                               threads_per_process=1 if compute.device == "gpu" else compute.cpu_cores,
                               chosen_cpu=compute.device == "cpu")


def _refusing(reason: str) -> FactorFactory:
    """真的要解才報錯的工廠：開算前問不到顯卡，不擋「這一跑其實不用解」的入口（低頻分片已經算好那種）。"""
    from aosr.physics.fem_sweep import FemDeviceUnavailable

    def factory(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SinglePrecisionFactor:
        raise FemDeviceUnavailable(f"顯卡不能用：{reason}")

    return factory


def prepare_fem_device(*, gpu_slots: int = 1) -> runtime.FemCompute:
    """計算入口開算前叫一次：選了顯卡就把真的顯卡分解器與那張卡的內鎖登記給 :mod:`aosr.physics.fem_sweep`。

    ``gpu_slots`` 是開分片的父行程在命令列寫的「這一段同時准幾支上卡」（規定表 gpu_processes，#1672）；別的入口一個位子。
    材料搜尋的行程不叫這一支，它用 :func:`aosr.reporting.gpu_lease.whole_card`；拿著外鎖來登記會等到自己，直接拒絕。

    顯卡那一支（:mod:`aosr.physics.gpu_factor`）在這裡才載入：它帶著選用依賴 nvmath，不能進物理身分的閉包。
    """
    compute = runtime.fem_compute()
    if compute.device == "gpu":
        if gpu_lease.holding_whole_card():
            raise RuntimeError("這個行程拿著整張顯卡，不能再登記一般低頻計算的顯卡鎖（會等到自己）；正式重算要開獨立的行程")
        from aosr.physics.fem_sweep import use_gpu_factory
        from aosr.physics.gpu_factor import nvmath_factor
        factory: FactorFactory = nvmath_factor
        try:
            lock_path = gpu_lock_path(slots=gpu_slots)
        except gpu_lease.CardUnknown as error:
            factory, lock_path = _refusing(str(error)), Path(os.devnull)
        use_gpu_factory(factory, max_relative_residual=current_gpu_limit(),
                        refinement_target=current_gpu_target(), lock_path=lock_path)
    return compute


def current_gpu_limit() -> float:
    """顯卡修正的收解上限：完整解共用那一格（``full_solve.toml``），不另立數字。"""
    from aosr.config.full_solve import load_full_solve_settings
    from aosr.config.paths import config_path
    return load_full_solve_settings(config_path("full_solve.toml")).full_solve_max_relative_residual


def current_gpu_target() -> float:
    """顯卡修正的目標：低頻有限元素對 FEniCS 那把尺（2^-30）要的，住精度契約登記簿 ``fem_gpu_refinement_target``。"""
    from aosr.config.precision_contracts import default_precision_contracts_path, load_precision_contracts
    return load_precision_contracts(default_precision_contracts_path())["fem_gpu_refinement_target"].value


# 這支行程佔住的位子（保留鎖開著直到行程結束，別支就挑別的位子）；同一支行程只挑一次。
_RESERVED: list[tuple[TextIO, int]] = []


def gpu_lock_path(*, slots: int = 1, card: str | None = None, directory: Path = gpu_lease.LOCK_DIRECTORY) -> Path:
    """這支行程的內鎖檔：那張實體卡（不給 ``card`` 就問這個行程會用哪一張）的一個工作鎖，檔名照 :mod:`aosr.reporting.gpu_lease`。

    父行程准同時好幾支上卡時（``slots``＞1，分片命令列 ``--gpu-slots``），每支行程開算前先佔一個位子（第 k 個位子的保留鎖，
    不等、佔不到就試下一個），顯卡鎖用那個位子的檔：同時上卡的行程不超過位子數，每個位子仍一次一支。
    只有一個位子的（正式重算、算這間房、建替身）固定用第 0 個，跟找房型第 0 個位子排隊。位子全滿（不該發生）就用第 0 個、照順序等。
    ``directory`` 只給考卷換地方，不碰這台機器真的鎖。
    """
    if slots < 1:
        raise ValueError(f"顯卡位子數至少一個：{slots}")
    chosen = gpu_lease.visible_card() if card is None else card
    slot = 0
    if slots > 1:
        if not _RESERVED:
            reserved = gpu_lease.reserve_slot(chosen, slots, directory=directory)
            if reserved is not None:
                _RESERVED.append(reserved)
        slot = _RESERVED[0][1] if _RESERVED else 0
    return gpu_lease.work_lock(chosen, slot, directory=directory)
