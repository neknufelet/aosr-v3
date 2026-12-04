"""寫到斷掉的連線不准砍掉考卷工人（tests/conftest.py 的 keep_sigpipe_ignored）。

雲端 11-29 起考卷工人好幾次整個死掉、每次死在不同的介面考卷，#1650 的紀錄印出是訊號 13（SIGPIPE）。原因是網格程式庫
gmsh 第一次啟動時在作業系統層把 SIGPIPE 從「忽略」改回預設；Python 的 ``signal.getsignal`` 看不出來，要看
``/proc/self/status`` 的 SigIgn。第一題在子行程裡把這件事記下來（不動跑考卷的這個工人）；第二題確認 conftest 那一支
真的掛在每一題前、夾具準備好之後與跑完，而且每一支叫了都蓋回去。

第一題記的是 gmsh 現在的行為：換了 gmsh 版本之後這一題紅，意思是「重新評估還要不要這層保護」，不是產品壞了。"""
from __future__ import annotations

import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins

PROBE = """
import signal
import gmsh

def ignored():
    for line in open("/proc/self/status"):
        if line.startswith("SigIgn:"):
            return bool(int(line.split()[1], 16) & (1 << (signal.SIGPIPE - 1)))
    raise SystemExit("讀不到 SigIgn")

seen = [ignored()]
gmsh.initialize(readConfigFiles=False)
gmsh.finalize()
seen.append(ignored())
signal.signal(signal.SIGPIPE, signal.SIG_IGN)
seen.append(ignored())
gmsh.initialize(readConfigFiles=False)
gmsh.finalize()
seen.append(ignored())
print(" ".join(str(value) for value in seen))
"""


def _sigpipe_ignored() -> bool:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("SigIgn:"):
            return bool(int(line.split()[1], 16) & (1 << (signal.SIGPIPE - 1)))
    raise AssertionError("讀不到 /proc/self/status 的 SigIgn")


def test_gmsh_stops_ignoring_sigpipe_only_on_its_first_start() -> None:
    """開機時忽略；gmsh 第一次啟動後不忽略了；設回忽略之後，第二次啟動不再改。"""
    run = subprocess.run([sys.executable, "-B", "-c", PROBE], env=forward_cpu_pins(child_process_env(threads=1)),
                         capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["True", "False", "True", "True"]


def test_the_conftest_puts_sigpipe_back_to_ignored_around_every_test(request: pytest.FixtureRequest) -> None:
    import tests.conftest as conftest

    names = ("pytest_runtest_setup", "pytest_runtest_call", "pytest_runtest_teardown")
    hooked = {impl.function.__name__ for name in names for impl in getattr(request.config.hook, name).get_hookimpls()
              if Path(impl.function.__code__.co_filename).resolve() == Path(conftest.__file__).resolve()}
    assert hooked == set(names)
    calls: tuple[Callable[[], None], ...] = (
        lambda: conftest.pytest_runtest_setup(request.node), lambda: conftest.pytest_runtest_call(request.node),
        lambda: conftest.pytest_runtest_teardown(request.node, None), conftest.keep_sigpipe_ignored)
    try:
        for call in calls:
            signal.signal(signal.SIGPIPE, signal.SIG_DFL)
            assert not _sigpipe_ignored()
            call()
            assert _sigpipe_ignored()
    finally:
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)
