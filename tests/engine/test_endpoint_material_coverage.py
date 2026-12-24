"""終點依專案的梯度目標指紋決定是否重核材料訓練涵蓋。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.config.quality_targets import load_quality_targets
from aosr.gradient import endpoint_run, run
from aosr.gradient.surrogate_coverage import COVERAGE_VERSION, SurrogateNotTrainedOn, coverage_for
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path
from aosr.scoring.gradient_objective_settings import legacy_gradient_objective_settings
from tests.engine.test_material_gradient_cli import _schemes
from tests.engine.test_material_gradient_mount import _project


@pytest.fixture
def endpoint_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> run.GradientProject:
    scheme = _schemes()["scheme.json"]
    scheme_path = tmp_path / "scheme.json"
    scheme_path.write_text(scheme.model_dump_json(), encoding="utf-8")
    surrogate = tmp_path / "rom.npz"
    surrogate.touch()
    manifest_path(surrogate).write_text(json.dumps({"manifest_sha256": "b" * 64}), encoding="utf-8")
    receipt = receipt_path(surrogate)
    receipt.touch()
    points = run.scheme_points_hex(scheme)
    project = _project().model_copy(update={
        "scheme_path": str(scheme_path), "scheme_sha256": run.file_sha256(scheme_path),
        "surrogate_path": str(surrogate), "receipt_path": str(receipt), "receipt_sha256": run.file_sha256(receipt),
        "source_points": points.sources, "receiver_points": points.receivers, "purpose": scheme.purpose,
        "settings_path": str(config_path("material_gradient.toml")), "capabilities_path": str(config_path("capabilities.toml")),
        "objective_settings_fingerprint": run.search_objective_settings(scheme.purpose).fingerprint,
    })
    project = project.model_copy(update={"settings_fingerprint": run.project_settings(project).fingerprint})
    training = coverage_for(run.project_materials(project))
    (tmp_path / TRAINING_FILE).write_text(json.dumps({
        "version": COVERAGE_VERSION, "coverage": training.model_dump(mode="json"),
    }), encoding="utf-8")
    monkeypatch.setattr(run, "gated_surrogate", lambda *args, **kwargs: object())
    monkeypatch.setattr(run, "check_surrogate_matches_scheme", lambda *args: None)
    monkeypatch.setattr(run, "check_surrogate_axis_covers_scoring", lambda *args: None)
    return project


def _write_inputs(folder: Path, project: run.GradientProject, *, legacy: bool = False) -> None:
    run.write_json_atomic(folder / run.PROJECT_FILE, project)
    fields: tuple[str, ...] = ("own_line_ripple_rms_db", "seat_robustness_rms_db", "big_peak_proxy_db")
    if not legacy:
        fields = ("low_frequency_axis_low", "low_frequency_axis_mid", "low_frequency_axis_seat",
                  "timbre_cost", "listening_cost", "reflections_cost", "reverberation_cost",
                  "matching_cost", "low_frequency_cost", "objective_total", "product_total")
    result = run.GradientResult.model_validate(dict(
        format_version=run.LOW_FREQUENCY_RESULT_VERSION if legacy else run.RESULT_VERSION,
        gradient_id=project.gradient_id, surfaces=(), variable_names=(), theta_hex=(), value=0.0, screening_total=0.0,
        components=dict.fromkeys(fields, 0.0), round_stop_reason="test", stop_reason="test", evaluations=0,
        rounds=1, template_rounds=1, template_evaluations=0, ledger_sha256="a" * 64, template_ledger_sha256="b" * 64,
    ))
    run.write_json_atomic(folder / run.RESULT_FILE, result)


def test_endpoint_accepts_valid_training_note(tmp_path: Path, endpoint_project: run.GradientProject) -> None:
    _write_inputs(tmp_path, endpoint_project)
    project, _, _, _, digest = endpoint_run._endpoint_inputs(tmp_path, 1, "cpu")
    assert project == endpoint_project
    assert digest == run.file_sha256(tmp_path / run.RESULT_FILE)


def test_endpoint_refuses_renamed_training_family(tmp_path: Path, endpoint_project: run.GradientProject) -> None:
    _write_inputs(tmp_path, endpoint_project)
    path = tmp_path / TRAINING_FILE
    note = json.loads(path.read_text(encoding="utf-8"))
    family = note["coverage"]["families"][0]
    original = family["id"]
    family["id"] = "unrelated_material"
    path.write_text(json.dumps(note), encoding="utf-8")
    with pytest.raises(SurrogateNotTrainedOn, match=f"家族 {original} 沒訓練過"):
        endpoint_run._endpoint_inputs(tmp_path, 1, "cpu")


def test_endpoint_refuses_malformed_training_note(tmp_path: Path, endpoint_project: run.GradientProject) -> None:
    _write_inputs(tmp_path, endpoint_project)
    (tmp_path / TRAINING_FILE).write_text("{", encoding="utf-8")
    with pytest.raises(SurrogateNotTrainedOn, match="訓練說明.*讀不懂"):
        endpoint_run._endpoint_inputs(tmp_path, 1, "cpu")


def test_endpoint_retains_legacy_objective_compatibility(tmp_path: Path, endpoint_project: run.GradientProject) -> None:
    objective = legacy_gradient_objective_settings(load_quality_targets(config_path("quality_targets.toml")), endpoint_project.purpose)
    legacy = endpoint_project.model_copy(update={"objective_settings_fingerprint": objective.fingerprint})
    _write_inputs(tmp_path, legacy, legacy=True)
    (tmp_path / TRAINING_FILE).write_text("{", encoding="utf-8")
    project, _, _, _, _ = endpoint_run._endpoint_inputs(tmp_path, 1, "cpu")
    assert project == legacy
