"""用子行程實送訊號，核對在模態閉包外包住切網格後作業系統仍會呼叫原處理器。"""
from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest

from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._modal_cases import scheme

_MESH_PROBE = """
import signal

from aosr.geometry.shoebox import Room
from aosr.geometry.shoebox_mesh import generate_shoebox_mesh

def mesh():
    generate_shoebox_mesh(
        Room(1.0, 1.0, 1.0), max_frequency_hz=100.0,
        elements_per_wavelength=2, sound_speed_m_s=343.0, random_seed=1,
    )
"""

_HANDLER_PROBE = """
import sys

from aosr.geometry.gmsh_signals import keep_signal_handlers

def handle(signum, frame):
    print(signal.Signals(signum).name, flush=True)

termination = signal.Signals[sys.argv[1]]
signal.signal(termination, handle)
with keep_signal_handlers():
    mesh()
    signal.raise_signal(termination)
signal.raise_signal(termination)
"""

_MODAL_PROBE = """
import sys
from tempfile import TemporaryDirectory

from aosr.reporting import modal_lookup, scheme_cli

def calculate(scheme, *, cache_dir):
    with TemporaryDirectory(dir=cache_dir, prefix="modal-write-"):
        mesh()
        print("mesh complete", flush=True)
        signal.raise_signal(signal.SIGTERM)
        raise AssertionError("SIGTERM did not interrupt modal diagnosis")

modal_lookup._calculate = calculate
sys.exit(scheme_cli.main(sys.argv[1:]))
"""

_NESTED_SIGPIPE_PROBE = """
import inspect
import gmsh

from aosr.geometry.gmsh_signals import keep_signal_handlers

def sigpipe_ignored():
    with open("/proc/self/status", encoding="utf-8") as status_file:
        for line in status_file:
            if line.startswith("SigIgn:"):
                return bool(int(line.split()[1], 16) & (1 << (signal.SIGPIPE - 1)))
    raise SystemExit("讀不到 SigIgn")

seen_sigterm = []
signal.signal(signal.SIGPIPE, signal.SIG_IGN)
signal.signal(signal.SIGTERM, lambda s, f: seen_sigterm.append(s))
before_sig = inspect.signature(gmsh.initialize)
with keep_signal_handlers():
    with keep_signal_handlers():
        inside_sig = inspect.signature(gmsh.initialize)
        mesh()
        signal.raise_signal(signal.SIGTERM)
        ignored_inner = sigpipe_ignored()
    mesh()
    signal.raise_signal(signal.SIGTERM)
    ignored_outer = sigpipe_ignored()
after_sig = inspect.signature(gmsh.initialize)
assert len(seen_sigterm) == 2
assert ignored_inner and ignored_outer
assert before_sig == inside_sig == after_sig
print("OK")
"""


@pytest.mark.parametrize("termination", (signal.SIGTERM, signal.SIGINT, signal.SIGHUP))
def test_mesh_preserves_signal_handler(tmp_path: Path, termination: signal.Signals) -> None:
    process = subprocess.run(
        [sys.executable, "-c", _MESH_PROBE + _HANDLER_PROBE, termination.name],
        cwd=tmp_path, env=forward_cpu_pins(child_process_env(threads=1)),
        capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.splitlines() == [termination.name, termination.name]


def test_scheme_modal_unwinds_after_mesh_on_sigterm(tmp_path: Path) -> None:
    source, out, cache = tmp_path / "scheme.json", tmp_path / "diagnosis.json", tmp_path / "cache"
    source.write_text(scheme().model_dump_json(), encoding="utf-8")
    cache.mkdir()
    process = subprocess.run(
        [sys.executable, "-c", _MESH_PROBE + _MODAL_PROBE,
         "modal", str(source), "--out", str(out), "--cache-dir", str(cache)],
        cwd=tmp_path, env=forward_cpu_pins(child_process_env(threads=1)),
        capture_output=True, text=True, timeout=30,
    )
    assert process.stdout.strip() == "mesh complete", process.stderr
    assert process.returncode == 128 + signal.SIGTERM, process.stderr
    assert process.stderr == ""
    assert not tuple(cache.glob("modal-write-*"))
    assert not out.exists()


def test_nested_keep_signal_handlers_keeps_sigpipe_ignored_and_signature(tmp_path: Path) -> None:
    process = subprocess.run(
        [sys.executable, "-c", _MESH_PROBE + _NESTED_SIGPIPE_PROBE],
        cwd=tmp_path, env=forward_cpu_pins(child_process_env(threads=1)),
        capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "OK"
