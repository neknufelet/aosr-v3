"""低頻有限元素實際怎麼算：每個入口一個呼叫點，跟「各段用顯卡還是處理器」那張規定表對（#1639）。

誰排版誰叫：搜尋那兩段由開分片的父行程（:class:`aosr.search.worker.SubprocessCompute`）叫一次，報它同時開了幾支、
每支幾緒；算這間房、自訂房間、模態檢查是單一行程，在那個行程裡叫。交的是**實際**開的，不是想要的。
比對本身在 :func:`aosr.config.compute_devices.checked_compute`：不合就丟 ``ComputeSpecMismatch``，不改用別的裝置。
"""
from __future__ import annotations

import fcntl
import os
import sys
from pathlib import Path
from typing import Literal, TextIO

from aosr import runtime
from aosr.config.compute_devices import ActualCompute, checked_compute, stage_cpu_cores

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


def prepare_fem_device() -> runtime.FemCompute:
    """計算入口開算前叫一次：選了顯卡就把真的顯卡分解器登記給 :mod:`aosr.physics.fem_sweep`。

    顯卡那一支（:mod:`aosr.physics.fem_full_gpu`）在這裡才載入：它帶著選用依賴 nvmath，不能進物理身分的閉包。
    """
    compute = runtime.fem_compute()
    if compute.device == "gpu":
        from aosr.physics.fem_full_gpu import nvmath_factor
        from aosr.physics.fem_sweep import use_gpu_factory
        use_gpu_factory(nvmath_factor, max_relative_residual=current_gpu_limit(),
                        refinement_target=current_gpu_target(), lock_path=gpu_lock_path())
    return compute


def current_gpu_limit() -> float:
    """顯卡修正的收解上限：沿用建替身完整解那一格（``fem_reduced.toml``），不另立數字。"""
    from aosr.config.fem_reduced import load_reduced_model_settings
    from aosr.config.paths import config_path
    return load_reduced_model_settings(config_path("fem_reduced.toml")).full_solve_max_relative_residual


def current_gpu_target() -> float:
    """顯卡修正的目標：低頻有限元素對 FEniCS 那把尺（2^-30）要的，住精度契約登記簿 ``fem_gpu_refinement_target``。"""
    from aosr.config.precision_contracts import default_precision_contracts_path, load_precision_contracts
    return load_precision_contracts(default_precision_contracts_path())["fem_gpu_refinement_target"].value


# 開分片的父行程寫給子行程：這一段同時准幾支上卡（規定表 gpu_processes，#1672）。沒寫＝1，跟以前一樣只有一個位子。
GPU_SLOTS_VAR = "AOSR_FEM_GPU_SLOTS"
# 這支行程佔住的位子（保留鎖開著直到行程結束，別支就挑別的位子）；同一支行程只挑一次。
_RESERVED: list[tuple[TextIO, int]] = []


def gpu_lock_path(*, directory: Path = Path("/tmp")) -> Path:
    """整台機器共用的顯卡鎖檔：固定放 /tmp（不跟 TMPDIR 走，網頁、搜尋、命令列開的行程才對得上同一個檔），一個使用者一個。

    父行程准同時好幾支上卡時（環境 ``AOSR_FEM_GPU_SLOTS``＞1），每支行程開算前先佔一個位子（第 k 個位子的保留鎖，
    不等、佔不到就試下一個），顯卡鎖用那個位子的檔：同時上卡的行程不超過位子數，每個位子仍一次一支。
    第 0 個位子就是原本那一個鎖檔，網頁算這間房、建替身這些只有一個位子的照舊跟它排隊。位子全滿（不該發生）就用第 0 個、照順序等。
    ``directory`` 只給考卷換地方，不碰這台機器真的鎖。
    """
    base = f"aosr-fem-gpu-{os.getuid()}"
    slots = os.environ.get(GPU_SLOTS_VAR, "1")
    if not slots.isdigit() or int(slots) < 1:
        raise ValueError(f"顯卡位子數看不懂：{GPU_SLOTS_VAR}={slots!r}")
    if int(slots) > 1:
        slot = _RESERVED[0][1] if _RESERVED else _reserve(directory, base, int(slots))
        if slot:
            return directory / f"{base}-{slot}.lock"
    return directory / f"{base}.lock"


def _reserve(directory: Path, base: str, slots: int) -> int:
    """挑第一個沒人佔的位子並一直佔著（行程結束才放）；全滿回 0。"""
    for slot in range(slots):
        handle = (directory / f"{base}.slot{slot}").open("a", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        _RESERVED.append((handle, slot))
        return slot
    return 0
