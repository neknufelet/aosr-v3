"""驗證冷探針共用暫存 JAX 編譯快取工具（#2036）：路徑隔離、多行程併發寫入、逐位一致與不吃過期鍵。"""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import pytest

from aosr import runtime
from governance.status.slow_tests import is_gpu_slow_file
from tests.engine import _probe_jax_cache, slow_material_gradient_library_cli, test_material_gradient_cli
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._gradient_probe_env import endpoint_probe_env
from tests.engine._probe_jax_cache import CACHE_DIR_NAME, probe_jax_cache_dir

REPO_ROOT = Path(__file__).resolve().parents[2]

CACHE_VARS = {runtime.COMPILATION_CACHE_DIR_VAR, runtime.PERSISTENT_CACHE_MIN_COMPILE_TIME_VAR,
              runtime.PERSISTENT_CACHE_MIN_ENTRY_SIZE_VAR}
# 不匯入 slow_jax_cache 的慢考卷，各一句為什麼；新的一支不在這裡、也沒匯入就紅。
OWN_CACHE = {
    "slow_fresnel_edge_boundaries.py": "整套在考卷行程裡算，不開子行程",
    "slow_gui_gradient_jobs.py": "照產品走網頁的預設快取，conftest.py 已把它指到本輪暫存",
    "slow_six_category_search.py": "只讀 test_six_category_gpu.py 的 measured 夾具，那裡已經接好",
}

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


def test_slow_exam_helpers_carry_the_run_cache_only_while_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """共用小工具：慢考卷打開時帶同一個目錄，其餘環境一格不變；沒打開（快考卷、顯卡考卷）一格快取設定都沒有（#2151）。"""
    helpers = (test_material_gradient_cli._env, slow_material_gradient_library_cli._web_env, endpoint_probe_env)
    closed = [helper(tmp_path) for helper in helpers]
    assert all(not CACHE_VARS & env.keys() for env in closed)
    monkeypatch.setattr(_probe_jax_cache, "_opened", tmp_path / CACHE_DIR_NAME)
    for helper, before in zip(helpers, closed, strict=True):
        env = helper(tmp_path)
        assert env[runtime.COMPILATION_CACHE_DIR_VAR] == str(tmp_path / CACHE_DIR_NAME)
        assert {name: value for name, value in env.items() if name not in CACHE_VARS} == before


def test_every_cpu_slow_exam_opens_the_run_cache_or_says_why_not() -> None:
    """慢考卷漏匯入不會紅、只會每支子行程重編一次；所以每一支都要表態。"""
    slow = {path.name: path.read_text(encoding="utf-8") for path in Path(__file__).parent.glob("slow_*.py")
            if not is_gpu_slow_file(path.name)}
    opened = {name for name, text in slow.items() if "slow_jax_cache as slow_jax_cache" in text}
    assert opened and slow.keys() - opened == OWN_CACHE.keys()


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
