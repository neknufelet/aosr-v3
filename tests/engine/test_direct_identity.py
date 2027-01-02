"""第三階段直解的三支新檔：04 的物理身分一個字都不准換，求解那一塊也不准碰到上層與舊替身（#2208）。

兩道門都用產品量身分的同一支掃描器（:func:`aosr.reporting.import_closure.scan_import_closure`）：
函式內、型別、父套件、轉手的檔全部算。禁止清單讀層次卡，不另抄一份。每一道門都植錯證明咬得到。
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.reporting.import_closure import scan_import_closure
from aosr.reporting.physics_identity import PHYSICS_ENTRY_MODULE, PhysicsIdentityParts, physics_identity_parts
from aosr.runtime import child_process_env
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._physics_identity_answers import CLOSURE, CODE_DIGEST

DIRECT_MODULES = ("aosr.physics.direct_api", "aosr.physics.fem_slabs", "aosr.physics.fem_adjoint", "aosr.physics.gpu_resident_sweep")
# 04 的物理閉包：含父套件 117 支，扣掉七個父套件 110 支（#2206 第二批：報表詞彙拆兩支，多一支）。
WITH_PACKAGES, WITHOUT_PACKAGES = 117, 110
SHARED_WITH_04 = {"aosr", "aosr.physics", "aosr.physics.fem_sweep", "aosr.runtime"}
MESHING = {"aosr.config", "aosr.config.room_shell_import", "aosr.physics.fem_helmholtz", "aosr.physics.fem_sheets", "aosr.physics.fem_shell", "aosr.physics.gpu_factor",
           "aosr.geometry", *(f"aosr.geometry.{name}" for name in (
               "patch_keys", "plan_walls", "plan_zones", "room_shell", "room_shell_mesh", "shoebox", "shoebox_mesh", "slab_room_mesh"))}

REPO = Path(__file__).resolve().parents[2]
CARD = tomllib.loads((REPO / "governance/rules/layers-import-downward-only.toml").read_text(encoding="utf-8"))


def _root() -> Path:
    return config_path("capabilities.toml").parents[2]


def _copy(tmp_path: Path) -> Path:
    return Path(shutil.copytree(_root(), tmp_path / "aosr", ignore=shutil.ignore_patterns("__pycache__")))


def _closure(root: Path, entry: str) -> set[str]:
    return set(scan_import_closure(root, entry)[0].modules)


def _stage_four(root: Path) -> PhysicsIdentityParts:
    return physics_identity_parts(
        capabilities=load_capabilities(config_path("capabilities.toml")),
        directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), package_root=root)


def _append(root: Path, module: str, line: str) -> None:
    path = root.joinpath(*module.split(".")[1:]).with_suffix(".py")
    path.write_text(path.read_text(encoding="utf-8") + f"\n{line}\n", encoding="utf-8")


def _forbidden() -> tuple[set[str], tuple[str, ...]]:
    """（逐支列名的, 整個資料夾或同一個開頭的）：共用資料（#2206 搬完歸零，還登記著就照算）、凍結線、舊替身與混合檔、求解那一塊的禁區。"""
    settings = CARD["settings"]
    shared = {entry["target"] for entry in settings["allow"]}
    frozen = {entry["target"] for entry in CARD["by_design"]}
    assert not settings["allow"] and frozen
    mixed = {entry.partition("=")[0] for entry in settings["surrogate_mixed"]}
    core = tuple(settings["core_forbidden"])
    assert {"aosr.reporting", "aosr.scoring", "aosr.gradient", "aosr.search", "aosr.gui",
            "aosr.physics.report_", "aosr.geometry.report_"} <= set(core)
    return shared | frozen | mixed | set(settings["surrogate_modules"]), core


def _trespass(modules: set[str]) -> set[str]:
    named, prefixes = _forbidden()
    return {name for name in modules if name in named or any(
        name.startswith(prefix) if prefix.endswith("_") else name == prefix or name.startswith(f"{prefix}.")
        for prefix in prefixes)}


# ---- 第二道門：04 碰不到直解新檔 ----

def test_stage_four_closure_and_identity_are_untouched() -> None:
    root = _root()
    parts = _stage_four(root)
    packages = {name for name in parts.closure if root.joinpath(*name.split(".")[1:], "__init__.py").is_file()}
    assert (len(parts.closure), len(parts.closure) - len(packages)) == (WITH_PACKAGES, WITHOUT_PACKAGES)
    assert parts.closure == CLOSURE and parts.code_digest == CODE_DIGEST
    assert all(root.joinpath(*name.split(".")[1:]).with_suffix(".py").is_file() for name in DIRECT_MODULES)
    assert set(parts.closure).isdisjoint(DIRECT_MODULES)


def test_adding_the_direct_files_does_not_move_phys_v1(tmp_path: Path) -> None:
    """同一棵樹拿掉三支新檔再量一次：完整 phys-v1（含環境）逐字相同。"""
    root = _copy(tmp_path)
    with_files = _stage_four(root)
    for name in DIRECT_MODULES:
        root.joinpath(*name.split(".")[1:]).with_suffix(".py").unlink()
    without = _stage_four(root)
    assert with_files == without and with_files.identity == _stage_four(_root()).identity
    assert with_files.identity.startswith("phys-v1:")


@pytest.mark.parametrize("line", [
    "from aosr.physics import direct_api",
    "def _late() -> None:\n    from aosr.physics.fem_adjoint import coefficient_sensitivity",
])
def test_stage_four_reaching_a_direct_file_is_red(tmp_path: Path, line: str) -> None:
    """植錯：04 走得到的求解器偷接新檔（直接、或藏在函式裡），閉包變大、身分跟著換。"""
    root = _copy(tmp_path)
    _append(root, "aosr.physics.fem_sweep", line)
    parts = _stage_four(root)
    assert not set(parts.closure).isdisjoint(DIRECT_MODULES)
    assert len(parts.closure) > WITH_PACKAGES and parts.code_digest != CODE_DIGEST


# ---- 第一道門：求解那一塊碰不到上層與舊替身 ----

@pytest.mark.parametrize("module", DIRECT_MODULES)
def test_direct_files_reach_nothing_forbidden(module: str) -> None:
    closure = _closure(_root(), module)
    assert module in closure and _trespass(closure) == set()
    # 04 與直解共用的只有最底層與那一支掃頻：多接一支舊檔要先核再寫進層次卡。公開入口另外接第 2.1 塊的網格與組裝、顯卡分解器的正本。
    assert closure - set(DIRECT_MODULES) <= SHARED_WITH_04 | (MESHING if module == "aosr.physics.direct_api" else set())


@pytest.mark.parametrize(("line", "caught"), [
    ("from aosr.scoring import scheme", "aosr.scoring.scheme"),
    ("def _late() -> None:\n    from aosr.reporting.fem_devices import gpu_lock_path", "aosr.reporting.fem_devices"),
    ("from aosr.geometry.report_plan import *", "aosr.geometry.report_plan"),
    ("from aosr.physics.fem_reduced import FullSolver", "aosr.physics.fem_reduced"),
    ("import aosr.scoring.receiver_set", "aosr.scoring.receiver_set"),
    ("from aosr.gradient import gpu_cards", "aosr.gradient.gpu_cards"),
])
def test_each_forbidden_neighbour_is_red(tmp_path: Path, line: str, caught: str) -> None:
    """植錯：最底下那支新檔偷接一條，從公開入口追下去就看得到。留下來的完整算子那一支（``fem_reduced``）也在內。"""
    root = _copy(tmp_path)
    _append(root, "aosr.physics.fem_adjoint", line)
    assert caught in _trespass(_closure(root, "aosr.physics.direct_api"))


def test_importing_the_public_entry_loads_no_upper_layer_and_no_accelerator_library(tmp_path: Path) -> None:
    """真的載入一次（不是靜態掃）：沒有上層模組，也沒有 JAX、顯卡套件或 MKL 求解器被順手帶進來。"""
    probe = "import sys, aosr.physics.direct_api; print('\\n'.join(sorted(sys.modules)))"
    done = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True, text=True, cwd=tmp_path,
                          env=forward_cpu_pins(child_process_env(threads=1)), timeout=60)
    assert done.returncode == 0, done.stderr
    loaded = set(done.stdout.split())
    assert "aosr.physics.direct_api" in loaded
    assert _trespass({name for name in loaded if name.split(".")[0] == "aosr"}) == set()
    assert {name.split(".")[0] for name in loaded}.isdisjoint({"jax", "jaxlib", "nvmath", "cupy", "pydiso"})
    assert PHYSICS_ENTRY_MODULE not in loaded
