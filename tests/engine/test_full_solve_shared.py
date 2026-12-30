"""#2208 K2：完整解的收解上限只有一份正本，顯卡分解器工廠不帶舊替身。雲端不需顯卡或 nvmath。"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from aosr.config.paths import config_path
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._full_gpu_fake import SingleFactor

KEY = "full_solve_max_relative_residual"
# 老闆核准的上限；抄錯或放寬在這裡紅。
APPROVED = 1.0e-9
RETIRED = ("initial_impedance_count", "initial_frequency_count", "candidates_per_round", "batch", "stop_residual",
           "max_full_solves", "svd_relative_cutoff", "greedy_seed")


def test_every_reader_gets_the_one_limit() -> None:
    """抓：正本跟正式重算入口的上限不同，或別的設定檔裡又留了第二份。"""
    from aosr.config.full_solve import load_full_solve_settings
    from aosr.reporting.fem_devices import current_gpu_limit

    assert load_full_solve_settings(config_path("full_solve.toml")).full_solve_max_relative_residual == APPROVED
    assert current_gpu_limit() == APPROVED
    shared = config_path("full_solve.toml")
    others = [path for path in shared.parent.glob("*.toml") if path != shared]
    assert others and not [path.name for path in others if re.search(rf"^\s*{KEY}\s*=", path.read_text(encoding="utf-8"), re.M)]


def test_shared_file_change_reaches_old_and_new_readers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """抓：入口自己寫死一個 1e-9、沒有真的去讀正本。"""
    from aosr.config import paths

    real = paths.config_path
    other = tmp_path / "full_solve.toml"
    other.write_text(f"[full_solve]\n{KEY} = 2.5e-10\n", encoding="utf-8")

    def swapped(name: str) -> Path:
        return other if name == "full_solve.toml" else real(name)

    monkeypatch.setattr(paths, "config_path", swapped)
    from aosr.reporting.fem_devices import current_gpu_limit

    assert current_gpu_limit() == 2.5e-10


def test_shared_file_holds_nothing_of_the_reduction() -> None:
    """抓：把建模選點的設定一起搬進共用檔。"""
    data = tomllib.loads(config_path("full_solve.toml").read_text(encoding="utf-8"))
    assert data == {"full_solve": {KEY: APPROVED}}


@pytest.mark.parametrize("extra", [*(f"{name} = 1" for name in RETIRED), "[build]\nbatch = 32", "[plan_room]"])
def test_reduction_settings_are_refused_in_the_shared_file(tmp_path: Path, extra: str) -> None:
    from aosr.config.full_solve import load_full_solve_settings

    path = tmp_path / "full_solve.toml"
    path.write_text(f"[full_solve]\n{KEY} = 1.0e-9\n{extra}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_full_solve_settings(path)


@pytest.mark.parametrize("text", ["", "[full_solve]\n", f"[full_solve]\n{KEY} = 0.0\n", f"[full_solve]\n{KEY} = nan\n",
                                  f"[full_solve]\n{KEY} = 1.0\n", f'[full_solve]\n{KEY} = "1e-9"\n'])
def test_missing_or_bad_limit_is_refused(tmp_path: Path, text: str) -> None:
    from aosr.config.full_solve import load_full_solve_settings

    path = tmp_path / "full_solve.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_full_solve_settings(path)


def test_factory_loads_without_the_surrogate_or_nvmath() -> None:
    """抓：工廠那一支又把降階、報表、搜尋帶進來，或一載入就要 nvmath。在乾淨行程裡看真的載入了什麼。"""
    probe = ("import sys\nsys.modules['nvmath'] = None\nimport aosr.physics.gpu_factor\n"
             "print('\\n'.join(sorted(n for n in sys.modules if n.startswith('aosr'))))")
    done = subprocess.run([sys.executable, "-c", probe], env=forward_cpu_pins(child_process_env(threads=1)),
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert set(done.stdout.split()) == {
        "aosr", "aosr.runtime", "aosr.physics", "aosr.physics.fem_sweep", "aosr.physics.gpu_factor"}


def test_trial_solve_uses_the_given_factory_and_always_frees() -> None:
    from aosr.physics.gpu_factor import trial_solve

    made: list[SingleFactor] = []

    class Broken(SingleFactor):
        def factorize(self) -> None:
            raise RuntimeError("分解失敗")

    def factory(kind: type[SingleFactor]) -> Callable[[csr_matrix[np.complex64], NDArray[np.complex64]], SingleFactor]:
        def build(a: csr_matrix[np.complex64], b: NDArray[np.complex64]) -> SingleFactor:
            made.append(kind(a, b))
            return made[-1]
        return build

    trial_solve(factory(SingleFactor))
    with pytest.raises(RuntimeError, match="分解失敗"):
        trial_solve(factory(Broken))
    assert [(item.plans, item.freed) for item in made] == [(1, True), (1, True)] and made[0].factorizations == 1


def test_device_checks_have_one_home() -> None:
    """抓：別的檔又留一份自己的檢核或工廠，兩邊慢慢長得不一樣。"""
    from aosr.physics import gpu_factor

    source = Path(gpu_factor.__file__).resolve().parents[1]
    for name in ("checked_workers", "checked_device_workers", "nvmath_factor"):
        homes = [path.relative_to(source).as_posix() for path in sorted(source.rglob("*.py"))
                 for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(node, ast.FunctionDef) and node.name == name]
        assert homes == [Path(gpu_factor.__file__).relative_to(source).as_posix()], name
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="正整數"):
            gpu_factor.checked_workers(bad)
    with pytest.raises(ValueError, match="gpu.*workers"):
        gpu_factor.checked_device_workers("gpu", 2)
    gpu_factor.checked_device_workers("cpu", 6)


def test_factory_file_does_not_choose_cards_or_take_locks() -> None:
    """抓：求解那一塊自己去拿鎖或挑卡（那是外層的事），搜尋與正式重算就會兩層套取。"""
    from aosr.physics import gpu_factor

    tree = ast.parse(Path(gpu_factor.__file__).read_text(encoding="utf-8"))
    taken = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert taken == {"__future__", "typing", "numpy.typing", "scipy.sparse", "aosr.physics.fem_sweep"}
