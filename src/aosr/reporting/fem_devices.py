"""低頻有限元素實際怎麼算：每個入口一個呼叫點，跟「各段用顯卡還是處理器」那張表對（#1639）。

誰排版誰叫：搜尋那兩段由開分片的父行程（:class:`aosr.search.worker.SubprocessCompute`）叫一次，報它同時開了幾支、
每支幾緒；算這間房、自訂房間、模態檢查是單一行程，在那個行程裡叫。交的是**實際**開的，不是想要的。
表那一支（``aosr.config.compute_devices.checked_compute``）合進主線後接在 :func:`checked_fem_compute` 裡面；
在那之前這裡只組「實際用了什麼」那一行，不擋。
"""
from __future__ import annotations

import sys
from typing import Literal

from aosr import runtime

FemStage = Literal["room_search_fem", "placement_search_fem", "room_run_fem", "room_model_fem", "modal_check"]


def checked_fem_compute(stage: FemStage, *, device: runtime.FemDevice, processes: int, threads_per_process: int,
                        chosen_cpu: bool) -> str:
    """回一行白話「實際：…」並寫到 stderr；表接上後不合就丟錯（顯卡段同時兩支以上、處理器一核等）。"""
    if processes < 1 or threads_per_process < 1:
        raise ValueError(f"{stage}：行程數與每行程緒數都要是正整數")
    if device == "gpu":
        line = f"{stage} 實際：顯卡 1 張（{processes} 行程）"
    else:
        reason = "（使用者選處理器）" if chosen_cpu else ""
        line = (f"{stage} 實際：處理器 {processes * threads_per_process} 核"
                f"（{processes} 行程 × {threads_per_process} 緒）{reason}")
    sys.stderr.write(line + "\n")
    return line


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
        from aosr.config.fem_reduced import load_reduced_model_settings
        from aosr.config.paths import config_path
        from aosr.physics.fem_full_gpu import nvmath_factor
        from aosr.physics.fem_sweep import use_gpu_factory
        # 修正上限沿用建替身完整解那一格，不另立數字。
        limit = load_reduced_model_settings(config_path("fem_reduced.toml")).full_solve_max_relative_residual
        use_gpu_factory(nvmath_factor, max_relative_residual=limit)
    return compute
