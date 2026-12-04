"""低頻有限元素實際怎麼算：每個入口一個呼叫點，跟「各段用顯卡還是處理器」那張規定表對（#1639）。

誰排版誰叫：搜尋那兩段由開分片的父行程（:class:`aosr.search.worker.SubprocessCompute`）叫一次，報它同時開了幾支、
每支幾緒；算這間房、自訂房間、模態檢查是單一行程，在那個行程裡叫。交的是**實際**開的，不是想要的。
比對本身在 :func:`aosr.config.compute_devices.checked_compute`：不合就丟 ``ComputeSpecMismatch``，不改用別的裝置。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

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


def gpu_lock_path() -> Path:
    """整台機器共用的顯卡鎖檔：固定放 /tmp（不跟 TMPDIR 走，網頁、搜尋、命令列開的行程才對得上同一個檔），一個使用者一個。"""
    return Path("/tmp") / f"aosr-fem-gpu-{os.getuid()}.lock"
