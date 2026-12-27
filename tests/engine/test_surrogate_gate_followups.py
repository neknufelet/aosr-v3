"""#1117 接續重核替身訓練說明，工作回覆用白話。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import cli, run
from aosr.gradient.surrogate_coverage import COVERAGE_VERSION, NOT_TRAINED_TEXT, SurrogateNotTrainedOn, coverage_for
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.gui.gradient_plan import GradientRequest
from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.physics.fem_reduced_store import manifest_path
from aosr.reporting import physics_identity
from tests.engine.test_gui_gradient_follow import _serve
from tests.engine.test_gui_gradient_jobs import NAME, FakeLauncher, _data, _finish, _jobs
from tests.engine.test_material_gradient_cli import PRESETS, _schemes


def test_resume_checks_training_note_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scheme = _schemes()["scheme.json"]
    scheme_path = tmp_path / "scheme.json"
    scheme_path.write_text(scheme.model_dump_json(), encoding="utf-8")
    surrogate = tmp_path / "rom.npz"
    surrogate.touch()
    manifest_path(surrogate).write_text(json.dumps({"manifest_sha256": "b" * 64}), encoding="utf-8")
    receipt = receipt_path(surrogate)
    receipt.write_text("receipt", encoding="utf-8")
    settings_path = config_path("material_gradient.toml")
    capabilities = config_path("capabilities.toml")
    settings = load_material_gradient_settings(settings_path)
    points = run.scheme_points_hex(scheme)
    project = run.GradientProject(
        format_version=run.PROJECT_VERSION, gradient_id="0" * 32, scheme_path=str(scheme_path),
        scheme_sha256=run.file_sha256(scheme_path), surrogate_path=str(surrogate), surrogate_manifest_sha256="b" * 64,
        receipt_path=str(receipt), receipt_sha256=run.file_sha256(receipt), presets=PRESETS, purpose=scheme.purpose,
        settings_path=str(settings_path), settings_fingerprint=settings.fingerprint, capabilities_path=str(capabilities),
        physics_identity="physics-x", mesh_hash="mesh-x", source_points=points.sources, receiver_points=points.receivers,
        engine_commit="test", started_at="2026-01-01T00:00:00+00:00", device="cpu",
        objective_settings_fingerprint=run.search_objective_settings(scheme.purpose).fingerprint,
        template_settings_fingerprint=settings.full_fingerprint, program_fingerprint=run.search_program_fingerprint(capabilities),
    )
    run.write_json_atomic(tmp_path / run.PROJECT_FILE, project)
    monkeypatch.setattr(physics_identity, "physics_identity", lambda **kwargs: project.physics_identity)
    monkeypatch.setattr(run, "gated_surrogate", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(run, "check_surrogate_matches_scheme", lambda *args: None)
    monkeypatch.setattr(run, "check_surrogate_axis_covers_scoring", lambda *args: None)
    launched: list[str] = []

    def spawn(_folder: Path, mode: str, _descriptor: int, **kwargs: object) -> int:
        launched.append(mode)
        return 0

    monkeypatch.setattr(cli, "_spawn_and_wait", spawn)
    args = argparse.Namespace(folder=tmp_path, compute_check=False)
    training = tmp_path / TRAINING_FILE
    coverage = coverage_for(run.project_materials(project))
    training.write_text(json.dumps({"version": COVERAGE_VERSION, "coverage": coverage.model_dump(mode="json")}),
                        encoding="utf-8")
    assert cli._resume(args) == 0
    reduced = coverage.model_copy(update={"families": tuple(
        family.model_copy(update={"id": f"other_{family.id}"}) for family in coverage.families)})
    training.write_text(json.dumps({"version": COVERAGE_VERSION, "coverage": reduced.model_dump(mode="json")}),
                        encoding="utf-8")
    with pytest.raises(SurrogateNotTrainedOn, match="家族 .* 沒訓練過"):
        cli._resume(args)
    assert launched == ["resume"]


def test_gate_refusal_in_job_response_uses_plain_language(tmp_path: Path) -> None:
    data_dir = _data(tmp_path)
    launcher = FakeLauncher()
    jobs = _jobs(data_dir, launcher)
    started = jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    job_id = str(started["job_id"])
    internal = SurrogateNotTrainedOn.__name__
    reason = f"{NOT_TRAINED_TEXT}：這一場准用的家族沒訓練過"
    log = data_dir / "gradient" / job_id / "steps" / "0.log"
    log.write_text(f"梯度搜尋開始失敗：{internal}：{reason}\n", encoding="utf-8")
    _finish(data_dir, launcher, started, 1)
    async def scenario(client: httpx.AsyncClient) -> None:
        job = await client.get(f"/api/gradient/jobs/{job_id}")
        detail = await client.get(f"/api/gradient/runs/{job_id}/detail")
        assert job.status_code == detail.status_code == 200
        assert job.json()["state"] == "surrogate_refused"
        for response in (job, detail):
            assert reason in response.text
            assert internal not in response.text

    _serve(data_dir, launcher, scenario)
