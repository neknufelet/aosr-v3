"""掛在舊樹上的考卷真的跑在舊樹上：行程內與子行程都是，凍結的那幾支是原位元組（底座見 _old_base）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import aosr
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._old_base import OLD_TESTS, PACKAGE, REPO, frozen_files

ROOT = Path(str(aosr.__file__)).resolve().parents[2]


def test_the_package_in_this_process_is_the_old_tree() -> None:
    assert Path(__file__).name in OLD_TESTS
    assert ROOT != REPO and not ROOT.is_relative_to(REPO)
    for path, data in frozen_files().items():
        assert (ROOT / path).read_bytes() == data


def test_every_loaded_module_comes_from_the_old_tree() -> None:
    loaded = {name: Path(str(module.__file__)).resolve() for name, module in sys.modules.items()
              if (name == "aosr" or name.startswith("aosr.")) and getattr(module, "__file__", None)}
    assert loaded and [name for name, path in loaded.items() if not path.is_relative_to(ROOT / PACKAGE)] == []


def test_a_child_process_is_on_the_same_tree(tmp_path: Path) -> None:
    done = subprocess.run([sys.executable, "-c", "import aosr.gradient.cli as cli; print(cli.__file__)"], cwd=tmp_path,
                          env=forward_cpu_pins(child_process_env()), capture_output=True, text=True, timeout=120, check=True)
    assert Path(done.stdout.strip()).resolve() == ROOT / PACKAGE / "gradient" / "cli.py"
