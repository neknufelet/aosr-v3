"""#1645 物理核對（老闆 12-04）：低頻有限元素的顯卡路線也要過 FEniCS 凍結答案那把尺。

本機合併前由驗收者跑（要真顯卡；雲端不收 slow_*.py）。尺跟處理器那一題同一把（精度契約 ``fem_vs_fenics_frozen``），
求解走正式入口的顯卡路線：照計算入口那樣登記真的 cuDSS 分解器、收解上限與顯卡鎖（``prepare_fem_device``）。
逐位比對處理器答案的考卷在顯卡上本來就不成立，留在處理器那一邊，這裡不碰。
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from aosr import runtime
from aosr.physics import fem_rigid, fem_sweep
from aosr.reporting.fem_devices import prepare_fem_device
from tests.engine._precision_contracts import contract_value
from tests.engine.test_fem_fenics_answers import ANSWER_PATH, PROBLEM_PATH

TOLERANCE_REL = contract_value("fem_vs_fenics_frozen")


def test_gpu_route_meets_the_fenics_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "fem_compute", lambda **_: runtime.FemCompute("gpu", 6))
    for name in ("factory", "max_relative_residual", "refinement_target", "lock_path"):
        monkeypatch.setattr(fem_sweep._GpuFactory, name, None)
    assert prepare_fem_device().device == "gpu"
    opened: list[fem_sweep.GpuSweep] = []
    real_close = fem_sweep.GpuSweep.close

    def close(self: fem_sweep.GpuSweep) -> None:
        opened.append(self)
        real_close(self)

    monkeypatch.setattr(fem_sweep.GpuSweep, "close", close)
    problem = fem_rigid.load_fenics_problem(PROBLEM_PATH)
    answers = fem_rigid.load_fenics_answers(ANSWER_PATH)
    started = time.perf_counter()
    report = fem_rigid.solve_fenics_contract(problem, answers.pressures, TOLERANCE_REL)
    elapsed = time.perf_counter() - started
    # 真的走了顯卡：每一頻都有修正步數紀錄，不是悄悄用處理器。
    steps = [step for sweep in opened for step in sweep.refinement_steps]
    assert len(steps) == len(report.points) and all(step >= 0 for step in steps)
    message = (f"顯卡最大相對差 {report.max_relative_error:.9g}，用掉 {report.max_contract_fraction * 100.0:.3f}%，"
               f"耗時 {elapsed:.3f} 秒，修正步數 {sorted(set(steps))}")
    assert report.within_contract, message
    assert all(row.within_contract for row in report.points), message


def test_problem_files_are_the_cpu_contract_ones() -> None:
    """跟處理器那一題吃同一份題目與答案：路徑寫錯就等於換了一把尺。"""
    root = Path(__file__).resolve().parents[2]
    assert PROBLEM_PATH == root / "blueprint" / "fem_fenics_problem.json"
    assert ANSWER_PATH == root / "blueprint" / "fem_fenics_answers.json"
