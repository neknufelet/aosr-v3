"""#995 補齊：同一版程式下，明傳 ``ties=()`` 與不帶 ``ties`` 參數的輸出必須逐位相同。

``test_empty_table_writes_the_same_bytes_as_before`` 改釘 #995 拿掉假步之後的摘要，
這裡用同一版產品程式把「不帶 ``ties``」與「明傳 ``ties=()``」兩條路並排跑一次，
確認整條搜尋路徑（``project.json``、``ledger.jsonl``、``templates.jsonl``、``result.json``）
以及主要搜尋步驟的輸出全部逐位一致。
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from aosr.gradient import material_gradient as search
from aosr.gradient import material_gradient_ledger as ledger
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import run
from aosr.gradient import template_rounds as rounds
from aosr.gradient.boundary import BoundaryKey, named_materials, partition_identity, patch_key
from aosr.gradient.fixed_surfaces import expanded_fixed_surfaces
from aosr.materials.construction_models import SurfaceMaterial
from aosr.runtime import child_process_env, configure_jax
from tests.engine import _material_gradient_ties_probe as probe
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._material_gradient_templates_probe import SYNTHETIC_SCORES
from tests.engine.test_material_gradient_ties import (
    LOPSIDED, Record, _quadratic, _settings, _snapped, _start, plain as plain,
)


def _without_ties_problem(kind: str) -> tuple[str, run.GradientProject, run.GradientProblem]:
    """完全不傳 ``ties``／``tied_cells`` 參數建立搜尋問題，對照組皆走預設值。"""
    made, setting, kept, factory = probe.designs(), probe.settings(), probe.kept_patches(), probe._factory(kind)
    gradient_id = run.gradient_id(
        scheme_sha256="a" * 64, surrogate_manifest_sha256="b" * 64, presets=probe.PRESETS, purpose="music",
        settings_fingerprint=setting.fingerprint, physics_identity="synthetic",
        objective_settings_fingerprint="d" * 64, fixed_surfaces=probe.FIXED,
        patch_keys=tuple(patch_key(name) for name in probe.NAMES))
    project = run.GradientProject(
        format_version=run.PROJECT_VERSION, gradient_id=gradient_id, scheme_path="/s", scheme_sha256="a" * 64,
        surrogate_path="/m", surrogate_manifest_sha256="b" * 64, receipt_path="/r", receipt_sha256="f" * 64,
        presets=probe.PRESETS, purpose="music", settings_path="/t", settings_fingerprint=setting.fingerprint,
        capabilities_path="/c", physics_identity="synthetic", mesh_hash="synthetic", source_points={},
        receiver_points={}, engine_commit=None, started_at="2026-11-17T00:00:00+00:00",
        objective_settings_fingerprint="d" * 64, fixed_surfaces=probe.FIXED)
    header = ledger.MaterialGradientHeader(
        ledger_version=ledger.LEDGER_VERSION, input_hash="synthetic", mesh_hash="synthetic",
        physics_identity="synthetic", surfaces=tuple((design.surface_id, design.preset_id) for design in made),
        variable_names=search.design_names(made), settings_fingerprint=setting.fingerprint,
        objective_fingerprint=hashlib.sha256(b"synthetic").hexdigest(),
        kept_digests=ledger._kept_digests(made), score_constants=SYNTHETIC_SCORES,
        fixed_surfaces={design.surface_id: design.fixed_material_id for design in made
                        if design.fixed_material_id is not None},
        boundary_patches=partition_identity(tuple(patch_key(name) for name in probe.NAMES)))
    context = rounds.TemplateContext(
        setting, run.presets_table(), named_materials(kept), factory,
        fixed_surfaces=expanded_fixed_surfaces(probe.FIXED, probe.NAMES), max_depths={})
    wide: dict[BoundaryKey, SurfaceMaterial] = {key: material for key, material in kept.items()}
    return gradient_id, project, run.GradientProblem(made, setting, factory(made), header, wide, context,
                                                     rebuilt_id=gradient_id)


def _run_omitted_and_empty_searches(directory: Path) -> None:
    """在雙精度 CPU 子行程用同一版程式分別以不帶 ``ties`` 與 ``ties=()`` 跑完 ``zero`` 與 ``bowl``。"""
    for module in (search, loop, rounds, run):
        setattr(module, "time", probe._Clock)
    for kind in ("zero", "bowl"):
        omitted_id, omitted_project, omitted_case = _without_ties_problem(kind)
        empty_id, empty_project, empty_case = probe.identity(()), probe.project(()), probe.problem(kind, ())
        assert omitted_id == empty_id
        assert omitted_project == empty_project

        omitted_dir = directory / f"{kind}-omitted"
        omitted_dir.mkdir(parents=True)
        run.write_json_atomic(omitted_dir / run.PROJECT_FILE, omitted_project)
        ledger.write_ledger(omitted_dir / run.LEDGER_FILE, omitted_case.header, ())
        run._fresh(omitted_case, omitted_dir / run.LEDGER_FILE, None)
        run._template_segment(omitted_case, omitted_dir, None)
        run.write_result(omitted_dir, omitted_case)

        probe._search(directory / f"{kind}-empty", empty_case, ())


def test_empty_ties_matches_omitted_ties_byte_for_byte_on_same_code(
        plain: tuple[Path, Record], tmp_path: Path) -> None:
    """#995：同一版程式下，明傳 ``ties=()`` 與完全不帶 ``ties`` 的資料夾名、四個輸出檔及單步呼叫全部逐位相同。"""
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = ":".join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    done = subprocess.run([sys.executable, "-m", "tests.engine.test_material_gradient_ties_empty_parity",
                           str(tmp_path)], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr

    for kind in ("zero", "bowl"):
        omitted_dir = tmp_path / f"{kind}-omitted"
        empty_dir = tmp_path / f"{kind}-empty"
        for name in probe.FILES:
            assert (omitted_dir / name).read_bytes() == (empty_dir / name).read_bytes()
    for name in probe.FILES:
        assert (tmp_path / "zero-omitted" / name).read_bytes() == (plain[0] / "plain" / name).read_bytes()

    designs, settings, objective = probe.designs(), _settings(), _quadratic(*LOPSIDED, cross=0.0)
    omitted_descent = search.projected_descent(
        objective, _start(), search.design_bounds(designs), settings.descent, limits=search.depth_limits(designs))
    empty_descent = search.projected_descent(
        objective, _start(), search.design_bounds(designs), settings.descent, limits=search.depth_limits(designs),
        tied_cells=())
    assert omitted_descent.theta.tobytes() == empty_descent.theta.tobytes()
    assert omitted_descent.stop_reason == empty_descent.stop_reason

    omitted_snap = search.snap_to_specs(omitted_descent.theta, designs)
    empty_snap = search.snap_to_specs(empty_descent.theta, designs, ())
    assert omitted_snap.theta.tobytes() == empty_snap.theta.tobytes()

    omitted_retune = search.retune_cavities(objective, omitted_snap.theta, designs, settings)
    empty_retune = search.retune_cavities(objective, empty_snap.theta, designs, settings, ties=())
    assert omitted_retune.theta.tobytes() == empty_retune.theta.tobytes()
    assert omitted_retune.stop_reason == empty_retune.stop_reason
    assert len(omitted_retune.steps) == len(empty_retune.steps)

    theta = _snapped()
    slope = np.asarray([-3.0, 0.0, -1.0, 0.0, -5.0, 0.0])
    assert loop.candidates_from_gradient(theta, slope, designs, settings) == loop.candidates_from_gradient(
        theta, slope, designs, settings, ties=())
    assert loop.confirmation_round(objective, theta, designs, settings, budget_left=0) == loop.confirmation_round(
        objective, theta, designs, settings, budget_left=0, ties=())
    surfaces, fixed = rounds.surfaces_of(designs), expanded_fixed_surfaces(probe.FIXED, probe.NAMES)
    assert rounds.alternatives(surfaces, settings, fixed) == rounds.alternatives(surfaces, settings, fixed, ties=())
    assert rounds.next_round_bound(surfaces, settings, fixed) == rounds.next_round_bound(
        surfaces, settings, fixed, ties=())


if __name__ == "__main__":
    _run_omitted_and_empty_searches(Path(sys.argv[1]))
    raise SystemExit(0)
