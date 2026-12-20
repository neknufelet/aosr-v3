"""驗證冷探針共用暫存 JAX 編譯快取工具（#2036）：路徑隔離、多行程併發寫入、逐位一致與不吃過期鍵。"""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import pytest

from aosr import runtime
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._probe_jax_cache import CACHE_DIR_NAME, probe_jax_cache_dir

REPO_ROOT = Path(__file__).resolve().parents[2]

CONCURRENT_PROBE = """
import json
import logging
import sys

import jax
import jax.numpy as jnp

logging.basicConfig(level=logging.DEBUG)
logging.getLogger("jax._src.compiler").setLevel(logging.DEBUG)

factor = float(sys.argv[1])

@jax.jit
def kernel(x):
    return jnp.sum(jnp.sin(x * factor) + jnp.cos(x * x))

xs = jnp.linspace(0.25, 4.75, 128, dtype=jnp.float64)
val = kernel(xs).block_until_ready()
assert val.dtype == jnp.float64
print(json.dumps({"hex": float(val).hex(), "value": float(val)}))
"""


def test_probe_cache_dir_follows_xdist_root_and_stays_isolated(
    tmp_path_factory: pytest.TempPathFactory, worker_id: str,
) -> None:
    cache_dir = probe_jax_cache_dir(tmp_path_factory, worker_id)
    expected_base = tmp_path_factory.getbasetemp() if worker_id == "master" else tmp_path_factory.getbasetemp().parent
    assert cache_dir == expected_base / CACHE_DIR_NAME
    assert cache_dir.is_dir()
    assert cache_dir.is_relative_to(expected_base)
    assert not cache_dir.is_relative_to(REPO_ROOT)
    # 傳入子行程的快取環境三格指向這個暫存目錄，不依賴真實家目錄設定。
    child_env = forward_cpu_pins(runtime.child_process_env(threads=1, jax_cache_dir=cache_dir))
    assert Path(child_env[runtime.COMPILATION_CACHE_DIR_VAR]) == cache_dir
    # 不碰 conftest.py 的 isolated_jax_cache：預設快取目錄仍留在工人暫存目錄下（test_gui_repairs.py 的契約）。
    assert runtime.default_jax_cache_dir().is_relative_to(tmp_path_factory.getbasetemp())


def test_probe_cache_dir_handles_concurrent_xdist_worker_layout(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch,
) -> None:
    master_base = tmp_path / "run-master"
    worker_base = tmp_path / "run-xdist" / "gw0"
    worker_base.mkdir(parents=True)
    monkeypatch.setattr(tmp_path_factory, "getbasetemp", lambda: master_base)
    master_dir = probe_jax_cache_dir(tmp_path_factory, "master")
    monkeypatch.setattr(tmp_path_factory, "getbasetemp", lambda: worker_base)
    worker_dir = probe_jax_cache_dir(tmp_path_factory, "gw0")
    assert master_dir == master_base / CACHE_DIR_NAME
    assert worker_dir == worker_base.parent / CACHE_DIR_NAME
    assert master_dir.is_dir() and worker_dir.is_dir()


def _run_concurrent_probe(cache_dir: Path, factor: float) -> tuple[str, str]:
    env = forward_cpu_pins(runtime.child_process_env(threads=1, jax_cache_dir=cache_dir))
    runtime.configure_jax(platforms="cpu", enable_x64=True, env=env)
    done = subprocess.run(
        [sys.executable, "-c", CONCURRENT_PROBE, repr(factor)],
        env=env, capture_output=True, text=True, timeout=120, check=True,
    )
    return done.stdout.strip(), done.stderr


def test_concurrent_cold_writes_and_warm_hits_stay_bitwise_equal(tmp_path: Path) -> None:
    cache_dir = tmp_path / CACHE_DIR_NAME
    cache_dir.mkdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        cold_runs = list(pool.map(lambda _: _run_concurrent_probe(cache_dir, 1.5), range(4)))
    cold_hexes = [json.loads(out)["hex"] for out, _ in cold_runs]
    assert len(set(cold_hexes)) == 1
    assert list(cache_dir.glob("jit_kernel-*-cache"))

    # 暖快取再併發 4 支：必須命中且 float.hex() 逐位一致。
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        warm_runs = list(pool.map(lambda _: _run_concurrent_probe(cache_dir, 1.5), range(4)))
    assert [json.loads(out)["hex"] for out, _ in warm_runs] == cold_hexes
    assert all("Persistent compilation cache hit for 'jit_kernel'" in err for _, err in warm_runs)

    # 參數改變（模擬探針輸入／係數變動）：即使快取是熱的也不可回傳舊答案。
    perturbed_out, _ = _run_concurrent_probe(cache_dir, 1.75)
    assert json.loads(perturbed_out)["hex"] != cold_hexes[0]
