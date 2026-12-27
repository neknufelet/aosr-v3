"""#1934：替身驗證收據必須綁定固定材料候選的散射係數。

只改固定材料候選（``fixed:<代號>``）的散射係數（阻抗與構造內容逐位不變），同一份完整解／替身聲壓算出來的
留出分數誤差就會跨過精度契約門檻；此時舊替身收據在開跑（``cli._start``）、接續（``run.check_inputs``）、
終點（``endpoint_run._endpoint_inputs``）與網頁預覽（``gradient_jobs._not_trained``，同一支 ``check_covers``）都必須拒收，
而固定材料散射係數未改動時仍應正常放行。前兩題真跑留出評分與入口（子行程，慢）；後面幾題直接考共用閘門（快）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import run
from aosr.gradient.surrogate_coverage import (
    FixedTarget, SurrogateNotTrainedOn, check_covers, fixed_targets, read_coverage,
)
from aosr.gradient.surrogate_files import MODEL_FILE
from aosr.gui.gradient_jobs import _not_trained  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
from aosr.materials.library import FixedEntry
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import SearchMaterials, fixed_candidates, with_user_materials
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._surrogate_coverage import trained_on
from tests.engine.test_material_gradient_library import _fixed

REPO_ROOT = Path(__file__).resolve().parents[2]
_ZONE_WALL = "x0"
_ZONE_ID = "left"
_TARGET_SURFACE = f"{_ZONE_WALL}@{_ZONE_ID}"
_FIXED_ID = "panel_scattered"
_FIXED_TARGET = f"fixed:{_FIXED_ID}"


def _subprocess_env(directory: Path) -> dict[str, str]:
    env = forward_cpu_pins(child_process_env(threads=1)).copy()
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["TMPDIR"] = str(directory)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(REPO_ROOT)))
    return env


def _run_probe(code: str, *, workdir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=workdir,
        env=_subprocess_env(workdir),
        capture_output=True,
        text=True,
        timeout=300,
    )


_SETUP_SCRIPT = f"""
import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from aosr.config.capabilities import load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.fem_reduced import load_reduced_model_settings
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.material_gradient import MOUNT_ON_WALL, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.surrogate_training import load_surrogate_training_settings
from aosr.geometry.shoebox import Point
from aosr.gradient import check_identity, cli, endpoint_six, fixed_candidates, run, surrogate_build
from aosr.gradient.boundary import scheme_patch_keys, surface_ids
from aosr.gradient.holdout_score import holdout_set_score_records
from aosr.gradient.six_category_chain import design_scattering
from aosr.gradient.surrogate_coverage import _bind_training, fixed_targets
from aosr.gradient.surrogate_files import MODEL_FILE, TRAINING_FILE
from aosr.gradient.surrogate_fixed_checks import (
    FIXED_CHECKS_FILE,
    FIXED_CHECKS_VERSION_V2,
    FixedCheckRow,
    FixedChecksRecord,
    axis_hex,
    check_keys,
    configuration_document,
    configuration_sha256,
    impedances_sha256,
    manifest_digest,
    write_record,
)
from aosr.gradient.surrogate_training import TrainingSets
from aosr.materials.library import dump_user_library
from aosr.materials.scattering import MaterialScattering
from aosr.materials.search_library import fixed_candidates as build_fixed_candidates, with_user_materials
from aosr.physics import fem_reduced_check
from aosr.physics.fem_reduced_check import ValidationReport, points_hex
from aosr.physics.fem_reduced_store import computation_digest, manifest_path, matrices_digest, save_reduced
from aosr.runtime import configure_calculation_jax
from aosr.scoring.six_category_jax import six_category_costs
from tests.engine.test_endpoint_input_guards import _model
from tests.engine.test_holdout_score_scattering import _build_scattered_scheme
from tests.engine.test_material_gradient_library import _fixed

TARGET_SURFACE = {_TARGET_SURFACE!r}
FIXED_ID = {_FIXED_ID!r}
FIXED_TARGET = {_FIXED_TARGET!r}
OPERATORS_DIGEST = "4" * 64

scheme = _build_scattered_scheme()
purpose = scheme.purpose
Path("scheme.json").write_text(scheme.model_dump_json(), encoding="utf-8")

caps_path = config_path("capabilities.toml")
caps = load_capabilities(caps_path)
directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
settings = load_material_gradient_settings(config_path("material_gradient.toml"))
sampling = load_surrogate_training_settings(config_path("surrogate_training.toml"))
saved = run.scene_wall_materials(scheme, capabilities=caps, directivity=directivity)
air, ranges = construction_environment(
    density_kg_m3=scheme.scene.density_kg_m3,
    sound_speed_m_s=scheme.scene.sound_speed_m_s,
)
assert scheme.scene.low_frequency_axis is not None
axis = low_frequency_axis_frequencies(scheme.scene.low_frequency_axis)[0]

entry_a = _fixed().model_copy(update={{
    "id": FIXED_ID,
    "scattering": MaterialScattering.model_validate({{"value": 0.1, "source": "合成考卷散射 0.1"}}),
}})
entry_b = _fixed().model_copy(update={{
    "id": FIXED_ID,
    "scattering": MaterialScattering.model_validate({{"value": 0.9, "source": "合成考卷散射 0.9"}}),
}})

names = surface_ids(scheme_patch_keys(scheme))
patch_index = list(names).index(TARGET_SURFACE)
presets_tuple = tuple(None for _ in names)
allowed = {{TARGET_SURFACE: ("glass_wool_48k", FIXED_TARGET, "none")}}

materials_a = with_user_materials(settings, run.presets_table(), (entry_a,))
candidates_a = build_fixed_candidates((FIXED_TARGET,), materials_a.presets, (entry_a,))
fixed_a = fixed_targets(allowed, candidates_a)

materials_b = with_user_materials(settings, run.presets_table(), (entry_b,))
candidates_b = build_fixed_candidates((FIXED_TARGET,), materials_b.presets, (entry_b,))
fixed_b = fixed_targets(allowed, candidates_b)

sets_a = TrainingSets(saved, materials_a.settings, sampling, air=air, ranges=ranges, frequencies_hz=axis, fixed=fixed_a)
sets_b = TrainingSets(saved, materials_b.settings, sampling, air=air, ranges=ranges, frequencies_hz=axis, fixed=fixed_b)

fixed_holdout_a = next(item for item in sets_a.holdout_sets() if any(face.kind == "fixed" for face in item.faces))
fixed_holdout_b = next(item for item in sets_b.holdout_sets() if any(face.kind == "fixed" for face in item.faces))
assert fixed_holdout_a == fixed_holdout_b

model = dataclasses.replace(_model(scheme), training_group_digests=("a" * 64,))
context = endpoint_six.scoring_context(
    scheme, model, purpose, capabilities=caps, directivity=directivity,
    capabilities_path=caps_path, engine_commit="test",
)
designs_a = sets_a.scoring_designs(fixed_holdout_a)
designs_b = sets_b.scoring_designs(fixed_holdout_b)
c_a = design_scattering(designs_a, context.constants, scattering_by_wall=scheme.scene.scattering_by_wall)
c_b = design_scattering(designs_b, context.constants, scattering_by_wall=scheme.scene.scattering_by_wall)
assert float(c_a.scattering_by_patch[patch_index]) == 0.1
assert float(c_b.scattering_by_patch[patch_index]) == 0.9

configure_calculation_jax()
impedances, flags = endpoint_six.baseline_impedances(designs_a, c_a, model=model)
z_cpu = tuple(jnp.asarray(arr, dtype=jnp.complex128) for arr in impedances)
s_a = jnp.asarray(c_a.scattering_by_patch, dtype=jnp.float64)
s_b = jnp.asarray(c_b.scattering_by_patch, dtype=jnp.float64)
p_weights = jnp.asarray([float(c_a.category_weights[idx]) for idx in (0, 1, 4, 5)], dtype=jnp.float64)

@jax.jit
def _pair_terms(pressures_2: jax.Array, s_arr: jax.Array) -> jax.Array:
    c_used = c_a._replace(scattering_by_patch=s_arr)
    def one(p: jax.Array) -> jax.Array:
        costs = six_category_costs(c_used, z_cpu[0], z_cpu[1], z_cpu[2], z_cpu[3], p, flags)
        return jnp.stack((costs.timbre_cost, costs.listening_cost, costs.matching_cost, costs.low_frequency_cost))
    return jax.vmap(one)(pressures_2)

rulers = run.holdout_rulers(purpose)
assert rulers.score is not None
ruler = rulers.score.value

shape = (1, len(model.frequencies_hz), len(model.source_names), len(model.receiver_names))
rng = np.random.default_rng(184107)
full = rng.uniform(0.05, 0.2, shape) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, shape))
noise = rng.normal(0.0, 0.25, shape)

def err_for(scale: float, s_arr: jax.Array) -> float:
    cand_red = full * (1.0 + scale * noise)
    both = jnp.asarray(np.stack((full[0], cand_red[0])).transpose(0, 2, 3, 1), dtype=jnp.complex128)
    vals = np.asarray(_pair_terms(both, s_arr), dtype=np.float64)
    return abs(float(np.sum(np.asarray(p_weights) * (vals[0] - vals[1]))))

# 先看這組聲壓在 0.1 與 0.9 哪邊誤差較小，較小那邊當建替身時的原散射（< 門檻），較大那邊當改後散射（> 門檻）。
probe_a, probe_b = err_for(0.5, s_a), err_for(0.5, s_b)
assert probe_a != probe_b, (probe_a, probe_b)
if probe_a < probe_b:
    entry_old, entry_new = entry_a, entry_b
    materials_old, candidates_old, fixed_old, sets_old, fixed_holdout_old, s_old = (
        materials_a, candidates_a, fixed_a, sets_a, fixed_holdout_a, s_a
    )
    sets_new, fixed_holdout_new, s_new = sets_b, fixed_holdout_b, s_b
else:
    entry_old, entry_new = entry_b, entry_a
    materials_old, candidates_old, fixed_old, sets_old, fixed_holdout_old, s_old = (
        materials_b, candidates_b, fixed_b, sets_b, fixed_holdout_b, s_b
    )
    sets_new, fixed_holdout_new, s_new = sets_a, fixed_holdout_a, s_a

Path("materials_old.json").write_text(dump_user_library((entry_old,)), encoding="utf-8")
Path("materials_new.json").write_text(dump_user_library((entry_new,)), encoding="utf-8")

low_s, high_s = 0.0, 0.5
while err_for(high_s, s_old) <= ruler:
    high_s *= 2.0
for _ in range(40):
    mid = 0.5 * (low_s + high_s)
    if err_for(mid, s_old) < 0.9996 * ruler:
        low_s = mid
    else:
        high_s = mid
reduced = full * (1.0 + low_s * noise)
rec_old, = holdout_set_score_records(context, model, sets_old, [fixed_holdout_old], full, reduced)
rec_new, = holdout_set_score_records(context, model, sets_new, [fixed_holdout_new], full, reduced)
assert rec_old.status == "算得出" and rec_new.status == "算得出"
assert rec_old.error < ruler < rec_new.error, (rec_old, rec_new, ruler)

slot = Path("slot")
slot.mkdir()
npz = slot / MODEL_FILE
save_reduced(model, npz)

receiver_points = {{p.receiver_id: Point(*p.position_m) for p in scheme.receiver_set.points}}
report = ValidationReport(
    frequency_db_by_seat={{name: 0.0 for name in model.receiver_names}},
    band_db_by_seat={{name: 0.0 for name in model.receiver_names}},
    partial_band_db_by_seat={{}},
    bands=(),
    holdout_group_digests=("b" * 64,),
    full_solves=len(model.frequencies_hz),
    full_pressure=full,
    reduced_pressure=reduced,
    model_digest=matrices_digest(model.matrices),
    computation_digest=computation_digest(model),
    source_points=points_hex(scheme.speakers),
    receiver_points=points_hex(receiver_points),
)

dummy_progress = SimpleNamespace(validation=lambda *a, **kw: None)
job = surrogate_build._Run(
    work=Path("work"),
    stage=slot,
    slot=slot,
    replace=None,
    scheme=scheme,
    sampling=sampling,
    settings=load_reduced_model_settings(config_path("fem_reduced.toml")),
    materials=materials_old,
    fixed=fixed_old,
    workers=1,
    dense_threads=1,
    progress=dummy_progress,
)
prepared = surrogate_build._Prepared(
    operators=SimpleNamespace(),
    axis=axis,
    sets=sets_old,
    training_sets=sets_old.training_sets(),
    holdout_sets=[fixed_holdout_old],
    training=[],
    holdout=[sets_old.impedances(fixed_holdout_old)],
)
surrogate_build._write_training(job, sets_old, sets_old.training_sets(), [fixed_holdout_old])
_bind_training(slot, npz)

with patch.object(fem_reduced_check, "validate_reduced", return_value=report):
    _, _, _, within = surrogate_build._validate(job, prepared, model, npz, caps_path)
assert within is True

# 寫一份跟開跑配置完全一致的 v2 fixed_checks.json，確認只改散射不會被固定材料核對擋掉。
table_old = (*materials_old.presets, *candidates_old)
designs_start, expanded = cli.start_designs(
    scheme, materials_old.settings, table_old, presets_tuple, mount=MOUNT_ON_WALL,
    fixed={{}}, caps={{}}, allowed=allowed, capabilities=caps, directivity=directivity,
)
configurations = fixed_candidates.candidate_configurations(
    designs_start, expanded, table_old, axis,
    density_kg_m3=scheme.scene.density_kg_m3, sound_speed_m_s=scheme.scene.sound_speed_m_s,
)
config_doc = configuration_document(
    presets=presets_tuple, mount=MOUNT_ON_WALL, fixed_surfaces={{}}, max_depths={{}},
    allowed=allowed, scene_json=scheme.scene.model_dump_json(), ranges={{}},
)
freq_ruler, band_ruler = fixed_candidates.holdout_ruler_values()
rows = tuple(
    FixedCheckRow(
        target=target,
        material_sha256=fixed_old[0].coverage().material_sha256,
        frequency_db=0.0,
        band_db=0.0,
        frequency_ruler=freq_ruler,
        band_ruler=band_ruler,
        passed=True,
        surfaces=unit,
        material_digest=fixed_candidates.candidate_material_digest(target, table_old),
        full_solves=len(axis),
        impedances_sha256=impedances_sha256(configurations[key]),
    )
    for key, target, unit in check_keys(expanded)
)
write_record(
    slot / FIXED_CHECKS_FILE,
    FixedChecksRecord(
        schema_version=FIXED_CHECKS_VERSION_V2,
        configuration_sha256=configuration_sha256(config_doc),
        configuration=config_doc,
        manifest_sha256=manifest_digest(manifest_path(npz)),
        frequencies_hz=axis_hex(axis),
        operators_digest=OPERATORS_DIGEST,
        code_identity=check_identity.check_code_identity(),
        checks=rows,
    ),
)

Path("meta.json").write_text(json.dumps({{
    "purpose": purpose,
    "mesh_hash": model.mesh_hash,
    "physics_identity": model.physics_identity,
    "old_error": rec_old.error,
    "new_error": rec_new.error,
    "ruler": ruler,
    "presets": list(presets_tuple),
    "operators_digest": OPERATORS_DIGEST,
}}), encoding="utf-8")
"""


@pytest.fixture(scope="module")
def built_fixed_scattering_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    workdir = tmp_path_factory.mktemp("receipt-fixed-scattering")
    done = _run_probe(_SETUP_SCRIPT, workdir=workdir)
    assert done.returncode == 0, done.stdout + done.stderr
    return workdir


_START_PROBE = f"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import contextlib
import io

from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point
from aosr.gradient import cli
from aosr.gradient.surrogate_files import MODEL_FILE
from aosr.physics import fem_reduced
from aosr.reporting import fem_reduced_scheme
from aosr.reporting.scheme import load_scheme

meta = json.loads(Path("meta.json").read_text(encoding="utf-8"))
scheme = load_scheme(Path("scheme.json"))
stub_operators = SimpleNamespace(
    physics_identity=meta["physics_identity"],
    mesh_hash=meta["mesh_hash"],
    source_points=scheme.speakers,
    receiver_points={{p.receiver_id: Point(*p.position_m) for p in scheme.receiver_set.points}},
)
presets_arg = ",".join("none" if item is None else item for item in meta["presets"])
base_args = [
    "start",
    "--scheme", str(Path("scheme.json").resolve()),
    "--surrogate", str((Path("slot") / MODEL_FILE).resolve()),
    "--presets", presets_arg,
    "--purpose", meta["purpose"],
    "--mount", "on_wall",
    "--capabilities", str(config_path("capabilities.toml")),
    "--allowed", "{_TARGET_SURFACE}=glass_wool_48k,{_FIXED_TARGET},none",
]

spawned = []
with (
    patch.object(fem_reduced_scheme, "export_operators", return_value=stub_operators),
    patch.object(fem_reduced, "operators_digest", return_value=meta["operators_digest"]),
    patch.object(cli, "_spawn_and_wait", side_effect=lambda *a, **kw: (spawned.append(a), 0)[1]),
):
    # 控制組：建替身時的原散射（materials_old.json）必須放行
    code_old = cli.main([*base_args, "--root", str(Path("root_old").resolve()),
                         "--materials", str(Path("materials_old.json").resolve())])
    assert code_old == 0 and len(spawned) == 1, (code_old, spawned)

    # 實驗組：只改散射（materials_new.json，留出誤差跨過門檻），必須拒收、講散射，且不可起跑
    errors = io.StringIO()
    with contextlib.redirect_stderr(errors):
        code_new = cli.main([*base_args, "--root", str(Path("root_new").resolve()),
                             "--materials", str(Path("materials_new.json").resolve())])
    assert code_new != 0 and len(spawned) == 1, f"只改固定材料散射係數後 cli.start 仍放行舊收據：code={{code_new}}, spawned={{len(spawned)}}"
    assert "散射係數跟建替身時不同" in errors.getvalue(), errors.getvalue()
    assert not list(Path("root_new").glob("*")) if Path("root_new").exists() else True
"""


def test_cli_start_rejects_stale_receipt_when_fixed_material_scattering_changes(
    built_fixed_scattering_case: Path,
) -> None:
    """開跑入口（cli._start）：只改固定材料散射係數時必須拒收舊收據，未改散射時應正常通過開跑前閘門。"""
    done = _run_probe(_START_PROBE, workdir=built_fixed_scattering_case)
    assert done.returncode == 0, done.stdout + done.stderr


_RESUME_PROBE = f"""
import hashlib
import json
from pathlib import Path

import pytest

from aosr.config.paths import config_path
from aosr.gradient import endpoint_run, fixed_candidates, run
from aosr.gradient.surrogate_files import MODEL_FILE
from aosr.materials.library import load_user_library
from aosr.materials.search_library import SNAPSHOT_FILE, fixed_candidates as build_fixed_candidates, snapshot_bytes
from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated, receipt_path
from aosr.reporting.scheme import load_scheme

meta = json.loads(Path("meta.json").read_text(encoding="utf-8"))
scheme_path = Path("scheme.json").resolve()
scheme = load_scheme(scheme_path)
surrogate = (Path("slot") / MODEL_FILE).resolve()
settings_path = config_path("material_gradient.toml")
caps_path = config_path("capabilities.toml")
settings = run.load_material_gradient_settings(settings_path)
points = run.scheme_points_hex(scheme)
objective = run.search_objective_settings(meta["purpose"])
program_fp = run.search_program_fingerprint(caps_path)
allowed = {{"{_TARGET_SURFACE}": ("glass_wool_48k", "{_FIXED_TARGET}", "none")}}
freq_ruler, band_ruler = fixed_candidates.holdout_ruler_values()

def make_folder(name: str, materials_file: Path) -> tuple[Path, run.GradientProject]:
    folder = Path(name).resolve()
    folder.mkdir(exist_ok=True)
    entries = load_user_library(materials_file)
    fixed_entries = tuple(entries)
    snap_bytes = snapshot_bytes((), fixed_entries)
    snap_path = folder / SNAPSHOT_FILE
    snap_path.write_bytes(snap_bytes)
    snap_sha = hashlib.sha256(snap_bytes).hexdigest()
    candidates = build_fixed_candidates(("{_FIXED_TARGET}",), run.presets_table(), fixed_entries)
    check = fixed_candidates.FixedCandidateCheck(
        target="{_FIXED_TARGET}",
        surfaces=("{_TARGET_SURFACE}",),
        frequency_db=0.0,
        band_db=0.0,
        frequency_ruler=freq_ruler,
        band_ruler=band_ruler,
        full_solves=1,
        seconds=0.0,
        material_digest=fixed_candidates.candidate_material_digest("{_FIXED_TARGET}", candidates),
        reused=True,
    )
    gid = run.gradient_id(
        scheme_sha256=run.file_sha256(scheme_path),
        surrogate_manifest_sha256=run.manifest_sha256(surrogate),
        presets=tuple(meta["presets"]),
        purpose=meta["purpose"],
        settings_fingerprint=settings.fingerprint,
        physics_identity=meta["physics_identity"],
        template_settings_fingerprint=settings.full_fingerprint,
        program_fingerprint=program_fp,
        objective_settings_fingerprint=objective.fingerprint,
        mount="on_wall",
        patch_keys=run.scheme_patch_keys(scheme),
        materials_sha256=snap_sha,
        allowed_targets=allowed,
    )
    project = run.GradientProject(
        format_version=run.PROJECT_VERSION,
        gradient_id=gid,
        scheme_path=str(scheme_path),
        scheme_sha256=run.file_sha256(scheme_path),
        surrogate_path=str(surrogate),
        surrogate_manifest_sha256=run.manifest_sha256(surrogate),
        receipt_path=str(receipt_path(surrogate)),
        receipt_sha256=run.file_sha256(receipt_path(surrogate)),
        presets=tuple(meta["presets"]),
        purpose=meta["purpose"],
        settings_path=str(settings_path),
        settings_fingerprint=settings.fingerprint,
        template_settings_fingerprint=settings.full_fingerprint,
        program_fingerprint=program_fp,
        capabilities_path=str(caps_path),
        physics_identity=meta["physics_identity"],
        mesh_hash=meta["mesh_hash"],
        source_points=points.sources,
        receiver_points=points.receivers,
        engine_commit="test",
        started_at=run.now_text(),
        objective_settings_fingerprint=objective.fingerprint,
        mount="on_wall",
        materials_path=str(snap_path),
        materials_sha256=snap_sha,
        allowed_targets=allowed,
        fixed_candidate_checks=(check,),
    )
    run.write_json_atomic(folder / run.PROJECT_FILE, project)
    # 放入結構合法的 v9 result.json 供終點入口走到 _endpoint_inputs 的 check_inputs。
    result = run.GradientResult(
        format_version=run.MOUNTED_RESULT_VERSION,
        gradient_id=gid,
        surfaces=tuple(
            run.SurfaceSpec(surface_id=sid, preset_id=None, thickness_m=None, cavity_m=None,
                            material_digest=None, mount="on_wall")
            for sid in run.surface_ids(run.scheme_patch_keys(scheme))
        ),
        variable_names=(),
        theta_hex=(),
        value=0.0,
        screening_total=0.0,
        components=run.Components(
            low_frequency_axis_low=0.0, low_frequency_axis_mid=0.0, low_frequency_axis_seat=0.0,
            timbre_cost=0.0, listening_cost=0.0, reflections_cost=0.0, reverberation_cost=0.0,
            matching_cost=0.0, low_frequency_cost=0.0, objective_total=0.0, product_total=0.0,
        ),
        round_stop_reason="converged",
        stop_reason="converged",
        evaluations=1,
        rounds=1,
        template_rounds=1,
        template_evaluations=0,
        ledger_sha256="1" * 64,
        template_ledger_sha256="2" * 64,
    )
    run.write_json_atomic(folder / run.RESULT_FILE, result)
    return folder, project

folder_old, project_old = make_folder("folder_old", Path("materials_old.json"))
folder_new, project_new = make_folder("folder_new", Path("materials_new.json"))

# 控制組（建替身時的原散射，materials_old.json）：接續與終點輸入閘門皆應通過
assert run.check_inputs(project_old)[1].mesh_hash == meta["mesh_hash"]
assert endpoint_run._endpoint_inputs(folder_old, workers=1, device="cpu")[2].mesh_hash == meta["mesh_hash"]

# 實驗組（只改散射，materials_new.json）：接續與終點各自都必須拒收、講散射（分開記，前一個沒擋也看得到後一個）
outcomes = {{}}
for name, call in (("resume", lambda: run.check_inputs(project_new)),
                   ("endpoint", lambda: endpoint_run._endpoint_inputs(folder_new, workers=1, device="cpu"))):
    try:
        call()
    except ReducedModelNotValidated as error:
        outcomes[name] = str(error)
    else:
        outcomes[name] = None
assert all(text is not None and "散射係數跟建替身時不同" in text for text in outcomes.values()), outcomes
"""


def test_resume_and_endpoint_reject_stale_receipt_when_fixed_material_scattering_changes(
    built_fixed_scattering_case: Path,
) -> None:
    """接續入口（run.check_inputs）與終點入口（endpoint_run._endpoint_inputs）：只改固定材料散射時皆必須拒收舊收據。"""
    done = _run_probe(_RESUME_PROBE, workdir=built_fixed_scattering_case)
    assert done.returncode == 0, done.stdout + done.stderr


# ---- 共用閘門（開跑、接續、終點、網頁預覽都走 check_covers）：快題 ----

_ALLOWED = {_TARGET_SURFACE: ("glass_wool_48k", _FIXED_TARGET, "none")}


def _entry(scattering: Mapping[str, object] | None) -> FixedEntry:
    update: dict[str, object] = {"id": _FIXED_ID}
    update["scattering"] = None if scattering is None else MaterialScattering.model_validate(scattering)
    return _fixed().model_copy(update=update)


def _gate_inputs(entry: FixedEntry) -> tuple[SearchMaterials, tuple[FixedTarget, ...]]:
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    materials = with_user_materials(settings, run.presets_table(), (entry,))
    candidates = fixed_candidates((_FIXED_TARGET,), materials.presets, (entry,))
    return materials, fixed_targets(_ALLOWED, candidates)


def _trained_with(tmp_path: Path, entry: FixedEntry) -> Path:
    materials, fixed = _gate_inputs(entry)
    trained_on(tmp_path / MODEL_FILE, materials, fixed)
    return tmp_path / MODEL_FILE


def _gate_problem(surrogate: Path, entry: FixedEntry) -> str | None:
    """命令列（開跑、接續、終點共用的 check_covers）與網頁預覽各核一次；兩邊結論要一致，回拒收原因（放行是 None）。"""
    materials, fixed = _gate_inputs(entry)
    try:
        check_covers(surrogate.parent / "training.json", materials, fixed, reachable=frozenset())
    except SurrogateNotTrainedOn as error:
        cli_problem: str | None = str(error)
    else:
        cli_problem = None
    gui_problem = _not_trained(surrogate, materials, fixed, frozenset())
    assert (cli_problem is None) == (gui_problem is None), (cli_problem, gui_problem)
    return cli_problem


_LOW: dict[str, object] = {"value": 0.1, "source": "合成考卷散射 0.1"}
_HIGH: dict[str, object] = {"value": 0.9, "source": "合成考卷散射 0.9"}
_BANDS: dict[str, object] = {"bands": [{"frequency_hz": 100.0, "value": 0.1}, {"frequency_hz": 1000.0, "value": 0.9}], "source": "逐頻帶"}


def test_gate_rejects_fixed_material_scattering_change(tmp_path: Path) -> None:
    """建替身時散射 0.1，這一場改 0.9、改成逐頻帶、或拿掉散射：命令列與網頁都拒收、講散射；同散射放行。"""
    surrogate = _trained_with(tmp_path, _entry(_LOW))
    assert _gate_problem(surrogate, _entry(_LOW)) is None
    for changed in (_HIGH, _BANDS, None):
        problem = _gate_problem(surrogate, _entry(changed))
        assert problem is not None and "散射係數跟建替身時不同" in problem, (changed, problem)


def test_gate_ignores_scattering_source_text(tmp_path: Path) -> None:
    """只改散射的出處文字（數值逐位相同）不影響分數，照舊放行。"""
    surrogate = _trained_with(tmp_path, _entry(_LOW))
    assert _gate_problem(surrogate, _entry({"value": 0.1, "source": "改過的出處"})) is None


def test_gate_treats_signed_zero_as_same_scattering(tmp_path: Path) -> None:
    """散射 0 與 -0 評分相同（審查 r1 建議）：只差零的符號不必重建。"""
    surrogate = _trained_with(tmp_path, _entry({"value": 0.0, "source": "零"}))
    assert _gate_problem(surrogate, _entry({"value": -0.0, "source": "負零"})) is None
    bands = {"bands": [{"frequency_hz": 100.0, "value": 0.0}, {"frequency_hz": 1000.0, "value": 0.5}], "source": "逐頻帶"}
    surrogate = _trained_with(tmp_path, _entry(bands))
    negative = {"bands": [{"frequency_hz": 100.0, "value": -0.0}, {"frequency_hz": 1000.0, "value": 0.5}], "source": "逐頻帶"}
    assert _gate_problem(surrogate, _entry(negative)) is None


def test_gate_legacy_record_without_scattering(tmp_path: Path) -> None:
    """修前建的替身（涵蓋紀錄沒有散射那一格）：這一場的固定材料帶散射就拒收、要重建；沒帶散射照舊放行。
    沒帶散射的固定材料寫出來的紀錄沒有這一格（跟修前逐位相同）。"""
    surrogate = _trained_with(tmp_path, _entry(None))
    training = surrogate.parent / "training.json"
    document = json.loads(training.read_text(encoding="utf-8"))
    assert "scattering_sha256" not in document["coverage"]["fixed"][0]
    assert _gate_problem(surrogate, _entry(None)) is None

    surrogate = _trained_with(tmp_path, _entry(_LOW))
    document = json.loads(training.read_text(encoding="utf-8"))
    document["coverage"]["fixed"][0].pop("scattering_sha256", None)
    training.write_text(json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8")
    coverage = read_coverage(training)
    assert coverage is not None and len(coverage.fixed) == 1
    problem = _gate_problem(surrogate, _entry(_LOW))
    assert problem is not None and "散射係數跟建替身時不同" in problem
