"""考快取要明確開啟，並用兩個行程證明第二次從磁碟取回同一份編譯結果。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from aosr import runtime
from tests.engine._cpu_pins import forward_cpu_pins

CACHE_SETTINGS = (
    runtime.COMPILATION_CACHE_DIR_VAR,
    runtime.PERSISTENT_CACHE_MIN_COMPILE_TIME_VAR,
    runtime.PERSISTENT_CACHE_MIN_ENTRY_SIZE_VAR,
)

PROBE = """
import logging

import jax
import jax.numpy as jnp

logging.basicConfig()
logging.getLogger("jax._src.compiler").setLevel(logging.DEBUG)

@jax.jit
def reflection_probe(value):
    return jnp.sin(value) + jnp.sqrt(value)

value = reflection_probe(jnp.float64(2.5))
assert value.dtype == jnp.float64
print(float(value).hex())
"""

THREAD_POOL_PROBE = """
import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

@jax.jit
def matmul_probe(matrix):
    return matrix @ matrix

result = matmul_probe(jnp.ones((64, 64), dtype=jnp.float64)).block_until_ready()
assert result.dtype == jnp.float64
eigen_threads = None
if sys.platform.startswith("linux"):
    comms = []
    for task in Path("/proc/self/task").iterdir():
        try:
            comms.append((task / "comm").read_text(encoding="utf-8").strip())
        except OSError:
            pass
    eigen_threads = sum(name == "tf_XLAEigen" for name in comms)
print(json.dumps({"pjrt_nproc": os.environ.get("PJRT_NPROC"), "eigen_threads": eigen_threads}))
"""


def test_cache_settings_only_appear_with_a_directory(tmp_path: Path) -> None:
    inherited = dict.fromkeys(CACHE_SETTINGS, "不可自動繼承")
    manual = forward_cpu_pins(runtime.child_process_env(threads=1, env=inherited))
    assert not set(CACHE_SETTINGS).intersection(manual)
    enabled = forward_cpu_pins(runtime.child_process_env(threads=1, env=inherited, jax_cache_dir=tmp_path))
    assert {name: enabled[name] for name in CACHE_SETTINGS} == dict(
        zip(CACHE_SETTINGS, (str(tmp_path), "0", "-1"), strict=True))
    assert {name: value for name, value in enabled.items() if name not in CACHE_SETTINGS} == manual


def test_cache_directory_uses_xdg_or_home(tmp_path: Path) -> None:
    home, xdg = tmp_path / "home", tmp_path / "xdg"
    assert runtime.default_jax_cache_dir(env={"HOME": str(home)}) == home / ".cache" / "aosr" / "jax-compile"
    assert runtime.default_jax_cache_dir(env={"HOME": str(home), "XDG_CACHE_HOME": str(xdg)}) == xdg / "aosr" / "jax-compile"


def test_persistent_cache_hit_preserves_float_hex(tmp_path: Path) -> None:
    env = forward_cpu_pins(runtime.child_process_env(threads=1, env={}, jax_cache_dir=tmp_path))
    runtime.configure_calculation_jax(env=env)
    argv = [sys.executable, "-c", PROBE]
    cold = subprocess.run(argv, env=env, check=True, capture_output=True, text=True, timeout=60)
    hit = "Persistent compilation cache hit for 'jit_reflection_probe'"
    assert hit not in cold.stderr
    assert list(tmp_path.glob("jit_reflection_probe-*-cache"))
    warm = subprocess.run(argv, env=env, check=True, capture_output=True, text=True, timeout=60)
    assert hit in warm.stderr, warm.stderr
    assert cold.stdout.strip().startswith("0x")
    assert cold.stdout == warm.stdout


def test_child_process_env_pins_xla_thread_pool_to_one() -> None:
    """#1759 第 1 項：計算子行程把 OpenXLA 執行緒池釘成 1（PJRT_NPROC=1），未指定 threads 時不繼承父行程的值。"""
    import json

    inherited = {"PJRT_NPROC": "99"}
    unpinned = forward_cpu_pins(runtime.child_process_env(env=inherited))
    assert "PJRT_NPROC" not in unpinned

    env = forward_cpu_pins(runtime.child_process_env(threads=1, env=inherited))
    assert env.get("PJRT_NPROC") == "1"
    runtime.configure_calculation_jax(env=env)
    completed = subprocess.run([sys.executable, "-c", THREAD_POOL_PROBE],
                               env=env, check=True, capture_output=True, text=True, timeout=60)
    observed = json.loads(completed.stdout.strip())
    assert observed["pjrt_nproc"] == "1"
    if sys.platform.startswith("linux"):
        assert observed["eigen_threads"] == 1
