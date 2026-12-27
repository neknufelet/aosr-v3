"""#2208 K2 真卡短測：實體卡識別、共用工廠、終點子行程回讀，與搜尋留著分解器時正式重算插隊。

本機合併前由驗收者跑（要真顯卡；雲端不收 slow_*.py）。題目很小，整支不到一分鐘；用的是正式那一組鎖檔。
**只有一張卡**：兩張卡的行為在 ``test_gpu_lease.py`` 是模擬，真雙卡另案 #2083。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from aosr import runtime
from aosr.reporting import fem_devices, gpu_lease
from tests.engine._cpu_pins import forward_cpu_pins

REPO = Path(__file__).resolve().parents[2]
SMALL = """
import json, sys
import numpy as np
from scipy.sparse import diags_array, csr_matrix
from aosr.physics import fem_sweep
def system(shift):
    size = 400
    return csr_matrix(diags_array([np.full(size - 1, -1.0), np.full(size, 2.3 + 0.1j + shift), np.full(size - 1, -1.0)],
                                  offsets=[-1, 0, 1]).astype(np.complex128))
def worst(matrix, loads, answers):
    return max(fem_sweep.relative_residual(matrix, found, load) for found, load in zip(answers, loads, strict=True))
loads = [np.eye(400, dtype=np.complex128)[0], np.linspace(0, 1, 400) + 0.5j]
"""
FORMAL = SMALL + """
from aosr.reporting.fem_devices import prepare_endpoint_compute
found = prepare_endpoint_compute("gpu")
print("ready", flush=True)
matrix = system(0.0)
sweep = fem_sweep.open_sweep(matrix)
answers = sweep.solve(matrix, loads, 40.0)
sweep.close()
print(json.dumps({"backend": found.jax_backend, "double": found.jax_double, "fem": found.fem_device, "card": found.card,
                  "sweep": sweep.device, "steps": sweep.refinement_steps, "worst": worst(matrix, loads, answers)}), flush=True)
"""
SEARCH = SMALL + """
import subprocess, time
from aosr.physics.gpu_factor import nvmath_factor, trial_solve
from aosr.reporting import fem_devices
from aosr.reporting.gpu_lease import visible_card, whole_card
card, formal, env = visible_card(), sys.argv[1], json.loads(sys.argv[2])
made = []
def factory(a, b):
    made.append(nvmath_factor(a, b))
    return made[-1]
sweep = fem_sweep.GpuSweep(max_relative_residual=fem_devices.current_gpu_limit(), factor_factory=factory,
                           refinement_target=fem_devices.current_gpu_target())
with whole_card(card):
    trial_solve()
    other = subprocess.Popen([sys.executable, "-c", formal], env=env, stdout=subprocess.PIPE, text=True)
    assert other.stdout.readline().strip() == "ready"
    time.sleep(1.0)
    waited = other.poll() is None
    sweep.solve(system(0.0), loads, 40.0)
rounds, worst_seen = 0, 0.0
while other.poll() is None and rounds < 400:
    rounds += 1
    with whole_card(card):
        matrix = system(rounds * 1e-3)
        worst_seen = max(worst_seen, worst(matrix, loads, sweep.solve(matrix, loads, 40.0 + rounds)))
        time.sleep(0.02)
said = other.communicate()[0]
sweep.close()
print(json.dumps({"card": card, "waited": waited, "rounds": rounds, "factors": len(made), "worst": worst_seen,
                  "formal": json.loads(said), "code": other.returncode}))
"""


def _child(body: str, env: dict[str, str], *arguments: str) -> dict[str, object]:
    done = subprocess.run([sys.executable, "-c", body, *arguments], env=env, cwd=REPO, capture_output=True, text=True,
                          check=False, timeout=300)
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout.splitlines()[-1])
    assert isinstance(answer, dict)
    return answer


def test_same_real_card_however_it_is_asked_for() -> None:
    """沒設遮罩、照插槽順序的 0 號、直接寫 UUID，三種都要認成 ``nvidia-smi -L`` 列的那一張，才會鎖到同一把。"""
    cards = gpu_lease.listed_cards()
    assert cards is not None and len(cards) == 1, "這支短測照單卡機器寫"
    card = cards[0]
    plain = {name: value for name, value in os.environ.items() if name not in (runtime.CUDA_DEVICES_VAR, runtime.CUDA_ORDER_VAR)}
    first = dict(plain)
    runtime.select_gpu(0, env=first)
    asked = [gpu_lease.visible_card(env=env) for env in (plain, first, {**plain, runtime.CUDA_DEVICES_VAR: card})]
    assert asked == [card] * 3


def test_formal_child_reads_back_the_real_card_and_solves_on_it() -> None:
    env = fem_devices.endpoint_child_env("gpu", gpu_index=0)
    found = _child(FORMAL, env)
    worst = found.pop("worst")
    steps = found.pop("steps")
    assert isinstance(worst, float) and worst <= fem_devices.current_gpu_limit()
    assert isinstance(steps, list) and len(steps) == 1 and steps[0] >= 1
    assert found == {"backend": "cpu", "double": True, "fem": "gpu", "sweep": "gpu", "card": env[runtime.CUDA_DEVICES_VAR]}


def test_formal_run_slips_in_while_the_search_keeps_its_real_factor() -> None:
    """搜尋與正式重算各在乾淨行程、真的 cuDSS：搜尋算的時候正式重算在等，放開就插進來，搜尋的分解器不重建。"""
    formal_env = fem_devices.endpoint_child_env("gpu", gpu_index=0)
    env = forward_cpu_pins(runtime.child_process_env(threads=1))
    runtime.select_gpu(0, env=env)
    found = _child(SEARCH, env, FORMAL, json.dumps(formal_env))
    formal = found["formal"]
    assert isinstance(formal, dict) and found["code"] == 0 and found["waited"] is True
    assert formal["card"] == found["card"] and found["factors"] == 1
    limit = fem_devices.current_gpu_limit()
    assert isinstance(found["worst"], float) and found["worst"] <= limit and formal["worst"] <= limit
    assert isinstance(found["rounds"], int) and 1 <= found["rounds"] < 400
