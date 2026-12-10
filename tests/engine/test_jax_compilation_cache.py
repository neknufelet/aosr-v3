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
