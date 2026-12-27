"""精度契約登記簿的載入、雙格一致與變異考卷接線。"""
from __future__ import annotations

import os
import subprocess
import sys
import inspect
from pathlib import Path

import pytest
from pydantic import ValidationError

from aosr.config.precision_contracts import load_precision_contracts
from tests.conftest import GitSandbox


_REPO = Path(__file__).resolve().parents[2]
_REGISTRY = _REPO / "blueprint" / "precision_contracts.toml"


def _write_registry(path: Path, *, value: str, display: str) -> None:
    path.write_text(
        "[[contract]]\n"
        'name = "example"\n'
        f"value = {value}\n"
        f'display = "{display}"\n'
        'unit = "relative"\n'
        'decision_paper = "example.md"\n'
        'truth = "hand-derived example"\n'
        'mutant_test = "tests/engine/test_late_energy_contract.py::test_mutant_beyond_tolerance_is_red"\n',
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("value", "display"),
    (("9.5367431640625e-07", "2^-20"), ("2.0e-4", "2·1e-4")),
)
def test_display_and_value_are_the_same_number(
    tmp_path: Path,
    value: str,
    display: str,
) -> None:
    path = tmp_path / "contracts.toml"
    _write_registry(path, value=value, display=display)

    assert load_precision_contracts(path)["example"].value == float(value)


def test_display_drift_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "contracts.toml"
    _write_registry(path, value="9.5367431640625e-07", display="2^-19")

    with pytest.raises(ValidationError, match="display.*value"):
        load_precision_contracts(path)


def test_duplicate_contract_name_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "contracts.toml"
    _write_registry(path, value="2.0e-4", display="2·1e-4")
    path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")

    with pytest.raises(ValueError, match="同名.*example"):
        load_precision_contracts(path)


def test_contract_extra_field_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "contracts.toml"
    _write_registry(path, value="2.0e-4", display="2·1e-4")
    path.write_text(path.read_text(encoding="utf-8") + "extra = true\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="extra"):
        load_precision_contracts(path)


def test_registry_path_has_no_default() -> None:
    parameter = inspect.signature(load_precision_contracts).parameters["path"]

    assert parameter.default is inspect.Parameter.empty


def test_default_registry_path_and_furniture_contact_value(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
    from tests.engine._precision_contracts import contract_value

    monkeypatch.chdir(tmp_path)
    path = default_precision_contracts_path()
    assert path == _REGISTRY
    assert furniture_contact_rel(path) == contract_value("furniture_geometry_contact")


def test_furniture_contact_reader_uses_given_registry(tmp_path: Path) -> None:
    from aosr.config.precision_contracts import furniture_contact_rel

    path = tmp_path / "contracts.toml"
    _write_registry(path, value="2.0e-4", display="2·1e-4")
    path.write_text(path.read_text(encoding="utf-8").replace('name = "example"',
                                                          'name = "furniture_geometry_contact"'), encoding="utf-8")
    assert furniture_contact_rel(path) == 2.0e-4


def test_registry_has_the_named_contracts() -> None:
    contracts = load_precision_contracts(_REGISTRY)

    assert set(contracts) == {
        "late_energy_vs_legacy",
        "late_energy_physical_property",
        "late_energy_jax_vs_numpy",
        "air_absorption_vs_iso9613_table",
        "late_decay_t20_vs_legacy",
        "late_decay_t30_property",
        "fem_rigid_modal_vs_analytic",
        "fem_vs_fenics_frozen",
        "fem_gpu_refinement_target",
        "fem_air_gap_vs_extended_room",
        "direct_energy_vs_legacy",
        "reflected_energy_floor",
        "reflection_product_ulp",
        "edge_bounce_continuity",
        "catalog_absorption_property",
        "source_directivity_power_ratio_consistency",
        "placement_standard_boundary",
        "furniture_geometry_contact",
        "modal_rectangle_frequency",
        "modal_rectangle_decay",
        "modal_trapezoid_vs_fenics",
        "fem_reduced_holdout_frequency_db",
        "fem_reduced_holdout_band_db",
        "fem_reduced_holdout_score",
        "fem_reduced_jax_vs_numpy",
        "amplitude_jax_vs_python",
        "geometric_early_jax_vs_python",
        "late_family_jax_vs_python",
        "late_decay_t20_jax_vs_numpy",
        "reverberation_cost_jax_vs_python",
        "reflections_cost_jax_vs_python",
        "reflection_path_energy_jax_vs_python",
        "timbre_cost_jax_vs_python",
        "listening_area_cost_jax_vs_python",
        "channel_matching_cost_jax_vs_python",
        "stage_one_objective_jax_vs_python",
        "rom_search_gpu_single_vs_cpu_double",
        "six_category_search_gpu_single_vs_cpu_double",
        "stage_three_direct_gpu_pressure_vs_cpu",
        "stage_three_direct_gpu_gradient_vs_cpu",
    }


def test_every_registered_mutant_node_collects(git_sandbox: GitSandbox) -> None:
    contracts = load_precision_contracts(_REGISTRY)
    nodes = tuple(contracts[name].mutant_test for name in contracts)
    absolute_nodes = []
    for node in nodes:
        test_path, separator, test_name = node.partition("::")
        assert separator and test_name
        absolute_nodes.append(f"{_REPO / test_path}::{test_name}")
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONPATH": os.pathsep.join((str(_REPO / "src"), str(_REPO))),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            *absolute_nodes,
        ],
        cwd=git_sandbox.root,
        env=env,
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
