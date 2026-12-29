"""#2208 K2：第四步正式重算的子行程要把真正生效的裝置、卡、核數讀回來對規定表。

JAX 與處理器那半在真的乾淨子行程裡讀；顯卡那半這裡是**模擬**（換掉問卡那一句），真卡在 ``slow_gpu_factor_card.py``。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aosr import runtime
from aosr.config.compute_devices import ComputeSpecMismatch, stage_cpu_cores
from aosr.physics import fem_sweep
from aosr.runtime import FemCompute
from tests.engine._cpu_pins import forward_cpu_pins

CARD, OTHER = "GPU-simulated-a", "GPU-simulated-b"
CHILD = """
import dataclasses, json, sys
from aosr.physics import fem_sweep
from aosr.reporting import fem_devices, gpu_lease
from aosr.config.compute_devices import ComputeSpecMismatch
device, seen = sys.argv[1:]
if device == "gpu":
    gpu_lease.visible_card = lambda **_: seen
try:
    found = fem_devices.prepare_endpoint_compute(device)
except ComputeSpecMismatch as error:
    print(json.dumps({"refused": str(error)}))
else:
    print(json.dumps({**dataclasses.asdict(found), "limit": fem_sweep.gpu_residual_limit(), "target": fem_sweep.gpu_refinement_target()}))
"""


def _run(env: dict[str, str], device: str, seen: str = CARD) -> dict[str, object]:
    done = subprocess.run([sys.executable, "-c", CHILD, device, seen], env=forward_cpu_pins(env), capture_output=True,
                          text=True, check=False)
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout.splitlines()[-1])
    assert isinstance(answer, dict)
    return answer


@pytest.fixture
def gpu_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    from aosr.reporting import fem_devices, gpu_lease

    monkeypatch.setattr(gpu_lease, "physical_card", lambda index: CARD)
    return fem_devices.endpoint_child_env("gpu")


def test_jax_on_cpu_double_and_fem_on_the_card_live_together(gpu_env: dict[str, str]) -> None:
    """JAX 處理器雙精度＋低頻顯卡是合法的正式組合；顯卡的上限與目標照正本登記。"""
    assert gpu_env["CUDA_VISIBLE_DEVICES"] == CARD
    assert _run(gpu_env, "gpu") == {
        "jax_backend": "cpu", "jax_double": True, "fem_device": "gpu", "card": CARD, "processes": 1,
        "threads_per_process": 1, "line": "實際：顯卡 1 張", "limit": 1.0e-9, "target": 2.0 ** -40}


def test_chosen_cpu_runs_many_cores_and_says_so() -> None:
    from aosr.reporting.fem_devices import endpoint_child_env

    cores = stage_cpu_cores("endpoint")
    env = endpoint_child_env("cpu")
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["AOSR_FEM_CPU_CORES"] == str(cores)
    if (os.cpu_count() or 1) < cores or len(os.sched_getaffinity(0)) < cores:
        assert "准用" in str(_run(env, "cpu")["refused"])  # 核數不夠的機器要拒算，不准少開幾核照跑
        return
    assert _run(env, "cpu") == {
        "jax_backend": "cpu", "jax_double": True, "fem_device": "cpu", "card": None, "processes": 1,
        "threads_per_process": cores, "line": f"實際：處理器 {cores} 核（1 行程 × {cores} 緒；人選了退回處理器）",
        "limit": None, "target": None}


def test_child_without_instructions_is_refused_not_run_on_one_thread(gpu_env: dict[str, str]) -> None:
    """抓：啟動時漏傳，低頻默默落到單緒處理器還照算完。"""
    silent = {name: value for name, value in gpu_env.items() if not name.startswith("AOSR_FEM_")}
    assert "單緒處理器" in str(_run(silent, "gpu")["refused"])


def test_child_on_another_card_is_refused(gpu_env: dict[str, str]) -> None:
    refused = str(_run(gpu_env, "gpu", OTHER)["refused"])
    assert CARD in refused and OTHER in refused


@pytest.fixture
def ready(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """在這個行程裡擺好一份全對的狀態，每一題只弄壞一格。"""
    from aosr.reporting import fem_devices, gpu_lease

    for name in ("factory", "max_relative_residual", "refinement_target", "lock_path"):
        monkeypatch.setattr(fem_sweep._GpuFactory, name, None)
    monkeypatch.setattr(runtime, "fem_compute", lambda **_: FemCompute("gpu", stage_cpu_cores("endpoint")))
    monkeypatch.setattr(fem_devices, "_effective_jax", lambda: ("cpu", True))
    monkeypatch.setattr(fem_devices, "allowed_cpu_cores", lambda: 16)
    monkeypatch.setattr(gpu_lease, "visible_card", lambda **_: CARD)
    monkeypatch.setenv(fem_devices.EXPECTED_CARD_VAR, CARD)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PJRT_NPROC"):
        monkeypatch.setenv(name, "1")
    return monkeypatch


@pytest.mark.parametrize("jax", [("cpu", False), ("gpu", True), ("gpu", False)])
def test_wrong_jax_is_refused_even_when_the_card_is_right(ready: pytest.MonkeyPatch, jax: tuple[str, bool]) -> None:
    from aosr.reporting import fem_devices

    assert fem_devices.prepare_endpoint_compute("gpu").card == CARD  # 對照：全對的那一份過得了
    ready.setattr(fem_devices, "_effective_jax", lambda: jax)
    with pytest.raises(ComputeSpecMismatch, match="JAX 要處理器雙精度"):
        fem_devices.prepare_endpoint_compute("gpu")


@pytest.mark.parametrize(("compute", "device", "words"), [
    (FemCompute("cpu", 1, explicit=False), "gpu", "沒收到"),
    (FemCompute("cpu", 1, explicit=False), "cpu", "沒收到"),
    (FemCompute("cpu", 6), "gpu", "要用顯卡，子行程生效的卻是處理器"),
    (FemCompute("gpu", 6), "cpu", "要用處理器，子行程生效的卻是顯卡"),
    (FemCompute("cpu", 1), "cpu", "收到的是 1 核"),
    (FemCompute("cpu", 4), "cpu", "收到的是 4 核"),
    (FemCompute("gpu", 1), "gpu", "收到的是 1 核"),
])
def test_wrong_device_or_cores_is_refused(ready: pytest.MonkeyPatch, compute: FemCompute, device: runtime.FemDevice,
                                          words: str) -> None:
    from aosr.reporting import fem_devices

    ready.setattr(runtime, "fem_compute", lambda **_: compute)
    with pytest.raises(ComputeSpecMismatch, match=words):
        fem_devices.prepare_endpoint_compute(device)
    assert fem_sweep.gpu_residual_limit() is None  # 拒了就不准已經登記


def test_missing_card_or_unanswered_card_is_refused(ready: pytest.MonkeyPatch) -> None:
    from aosr.reporting import fem_devices, gpu_lease

    def silent(**_: object) -> str:
        raise gpu_lease.CardUnknown("cuInit 回 100")

    ready.setattr(gpu_lease, "visible_card", silent)
    with pytest.raises(ComputeSpecMismatch, match="cuInit 回 100"):
        fem_devices.prepare_endpoint_compute("gpu")
    ready.delenv(fem_devices.EXPECTED_CARD_VAR)
    with pytest.raises(ComputeSpecMismatch, match="沒收到要用哪一張顯卡"):
        fem_devices.prepare_endpoint_compute("gpu")


def test_core_layouts_follow_the_table_and_the_machine(ready: pytest.MonkeyPatch) -> None:
    """處理器：一個行程開滿緒、或滿額行程各單緒都行；湊不滿、超過、機器給不夠都拒。顯卡只准一個工作。"""
    from aosr.reporting import fem_devices

    cores = stage_cpu_cores("endpoint")
    ready.setattr(runtime, "fem_compute", lambda **_: FemCompute("cpu", cores))
    for workers, threads in ((1, cores), (cores, 1)):
        found = fem_devices.prepare_endpoint_compute("cpu", workers=workers)
        assert (found.processes, found.threads_per_process, found.card) == (workers, threads, None)
    for workers in (2, cores + 1):
        with pytest.raises(ComputeSpecMismatch, match="規定表是"):
            fem_devices.prepare_endpoint_compute("cpu", workers=workers)
    ready.setattr(fem_devices, "allowed_cpu_cores", lambda: cores - 1)
    with pytest.raises(ComputeSpecMismatch, match=f"准用 {cores - 1} 核"):
        fem_devices.prepare_endpoint_compute("cpu")
    with pytest.raises(ValueError, match="workers 必須是 1"):
        fem_devices.prepare_endpoint_compute("gpu", workers=2)


def test_wrong_reflection_threads_are_refused(ready: pytest.MonkeyPatch) -> None:
    """反射那幾段規定單緒；沒寫緒數（會隨機器開滿）也不准。"""
    from aosr.reporting import fem_devices

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PJRT_NPROC"):
        ready.setenv(name, "2")
    with pytest.raises(ComputeSpecMismatch, match="1 緒"):
        fem_devices.prepare_endpoint_compute("gpu")
    ready.setattr(runtime, "thread_count", lambda **_: None)
    with pytest.raises(ComputeSpecMismatch, match="沒有緒數設定"):
        fem_devices.prepare_endpoint_compute("gpu")


def test_parent_pins_the_asked_card_and_refuses_a_card_for_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """父行程指定幾號就認幾號的實體卡；子行程拿到的遮罩是實體卡本身，不受 CUDA 排序影響。"""
    from aosr.reporting import fem_devices, gpu_lease

    monkeypatch.setattr(gpu_lease, "listed_cards", lambda: {0: CARD, 1: OTHER})
    env = fem_devices.endpoint_child_env("gpu", gpu_index=1, jax_cache_dir=tmp_path)
    assert env["CUDA_VISIBLE_DEVICES"] == env[fem_devices.EXPECTED_CARD_VAR] == OTHER
    assert env["JAX_COMPILATION_CACHE_DIR"] == str(tmp_path) and env["OMP_NUM_THREADS"] == "1"
    with pytest.raises(ValueError, match="不能再指定"):
        fem_devices.endpoint_child_env("cpu", gpu_index=0)
