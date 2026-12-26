"""#1841 第一條：替身收據必須綁定完整評分身分（類內參數、階段設定與評分公式）。

只改同用途底下的類內參數（例如把低頻兩分項與大峰代理的 ``worse_reference`` 合法地一起從 1.0 改成 0.5，
用途字串與六類外層權重都不變），或只改六類評分公式（例如 ``six_category_jax``），同一組聲壓算出來的分數誤差
會翻過 0.025 門檻；准用閘門（``gated_surrogate``）必須拒收未修改的舊 v5 收據，也不能放行缺少完整評分身分的舊版 v5 收據。
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aosr.physics.fem_reduced_receipt import receipt_path
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._probe_jax_cache import probe_jax_cache_dir
from tests.engine._scheme_cache import shared_json

REPO_ROOT = Path(__file__).resolve().parents[2]
PURPOSE = "dedicated_two_channel_listening_room"


def _subprocess_env(
    directory: Path, *, python_src: Path | None = None, jax_cache_dir: Path | None = None
) -> dict[str, str]:
    env = forward_cpu_pins(child_process_env(threads=1, jax_cache_dir=jax_cache_dir)).copy()
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["TMPDIR"] = str(directory)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    paths = [str(REPO_ROOT)] if python_src is None else [str(python_src), str(REPO_ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _run_probe(
    code: str, *, workdir: Path, python_src: Path | None = None, jax_cache_dir: Path | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=workdir,
        env=_subprocess_env(workdir, python_src=python_src, jax_cache_dir=jax_cache_dir),
        capture_output=True,
        text=True,
        timeout=300,
    )


def _copy_aosr_source(destination: Path) -> Path:
    src_root = destination / "src"
    shutil.copytree(
        REPO_ROOT / "src" / "aosr",
        src_root / "aosr",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (destination / "blueprint").mkdir(exist_ok=True)
    shutil.copy2(REPO_ROOT / "blueprint" / "precision_contracts.toml", destination / "blueprint" / "precision_contracts.toml")
    return src_root


def _mutate_worse_reference(quality_targets: Path) -> None:
    """只把第一個 [[stage_one]]（dedicated_two_channel_listening_room）裡三項低頻尺（#2142 起搜尋讀這一把）的 worse_reference
    從 1.0 改成 0.5；用途、六類外層權重與舊低頻分項的三處一個字都不動。"""
    text = quality_targets.read_text(encoding="utf-8")
    marker = "\n[[purpose]]\n"
    head, tail = text.split(marker, 1)
    old, three_axis_marker, read = head.partition('\n[[stage_one.setting]]\nkey = "low_frequency_three_axis.')
    assert three_axis_marker and "stage_one_low_frequency." not in read and 'key = "stage_three_gradient.' not in read
    assert old.count("worse_reference = 1.0") == 3 and read.count("worse_reference = 1.0") == 7
    updated = old + three_axis_marker + read.replace("worse_reference = 1.0", "worse_reference = 0.5") + marker + tail
    quality_targets.write_text(updated, encoding="utf-8")


def _mutate_scoring_formula(six_category_file: Path) -> None:
    """只改評分公式本身（quality_targets.toml 不動）。"""
    text = six_category_file.read_text(encoding="utf-8")
    target = "jnp.where(jnp.all(valid), jnp.sum(weights*safe), jnp.nan)"
    replacement = "jnp.where(jnp.all(valid), jnp.sum(weights*safe)+weights[-1]*safe[-1], jnp.nan)"
    assert text.count(target) == 1
    six_category_file.write_text(text.replace(target, replacement, 1), encoding="utf-8")


def _mutate_builtin_swap_flag(surrogate_training_file: Path) -> None:
    """只改 TrainingSets.scoring_designs 內建家族的換材標記（從 True 改成 False），其餘檔案與門檻都不動。"""
    text = surrogate_training_file.read_text(encoding="utf-8")
    target = (
        '            elif face.kind == "mounted":\n'
        '                preset_id = None\n'
        '                scattering = design.scattering\n'
        '                replaced = True\n'
    )
    replacement = (
        '            elif face.kind == "mounted":\n'
        '                preset_id = None\n'
        '                scattering = design.scattering\n'
        '                replaced = False\n'
    )
    assert text.count(target) == 1
    surrogate_training_file.write_text(text.replace(target, replacement, 1), encoding="utf-8")


_BUILD_SURROGATE_TEMPLATE = """
import dataclasses
import json
from pathlib import Path
import numpy as np
from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import endpoint_six, run
from aosr.gradient.holdout_score import holdout_score_records
from aosr.physics.fem_reduced_check import ValidationReport, points_hex
from aosr.physics.fem_reduced_receipt import save_validation_receipt
from aosr.physics.fem_reduced_store import computation_digest, matrices_digest, save_reduced
from aosr.runtime import configure_calculation_jax
from aosr.scoring.six_category_jax import six_category_costs
import jax
import jax.numpy as jnp
from tests.engine._material_gradient_zones_case import scheme as build_scheme
from tests.engine.test_endpoint_input_guards import _model

purpose = __PURPOSE__
scheme = build_scheme().model_copy(update={"purpose": purpose})
model = dataclasses.replace(_model(scheme), training_group_digests=("a" * 64,))
caps = load_capabilities(config_path("capabilities.toml"))
directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
context = endpoint_six.scoring_context(
    scheme, model, purpose, capabilities=caps, directivity=directivity,
    capabilities_path=config_path("capabilities.toml"), engine_commit="test",
)
kept = run.scene_wall_materials(scheme, capabilities=caps, directivity=directivity)
designs = run.designs_for(
    (None,) * len(model.patch_keys),
    load_material_gradient_settings(config_path("material_gradient.toml")),
    kept=kept,
)
rng = np.random.default_rng(1841)
shape = (1, len(model.frequencies_hz), len(model.source_names), len(model.receiver_names))
full = rng.uniform(0.05, 0.2, shape) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, shape))
noise = rng.normal(0.0, 0.25, shape)

configure_calculation_jax()
c = context.constants
impedances, flags = endpoint_six.baseline_impedances(designs, c, model=model)
z_cpu = tuple(jnp.asarray(arr, dtype=jnp.complex128) for arr in impedances)
p_weights = jnp.asarray([float(c.category_weights[idx]) for idx in (0, 1, 4, 5)], dtype=jnp.float64)

@jax.jit
def _pair_terms(pressures_2: jax.Array) -> jax.Array:
    def one(p: jax.Array) -> jax.Array:
        costs = six_category_costs(c, z_cpu[0], z_cpu[1], z_cpu[2], z_cpu[3], p, flags)
        return jnp.stack((costs.timbre_cost, costs.listening_cost, costs.matching_cost, costs.low_frequency_cost))
    return jax.vmap(one)(pressures_2)

def error_for(scale: float) -> float:
    reduced_cand = full * (1.0 + scale * noise)
    both = jnp.asarray(np.stack((full[0], reduced_cand[0])).transpose(0, 2, 3, 1), dtype=jnp.complex128)
    vals = np.asarray(_pair_terms(both), dtype=np.float64)
    return abs(float(np.sum(np.asarray(p_weights) * (vals[0] - vals[1]))))

rulers = run.holdout_rulers(purpose)
assert rulers.score is not None
ruler = rulers.score.value
low_s, high_s = 0.0, 0.5
while error_for(high_s) <= ruler:
    high_s *= 2.0
for _ in range(40):
    mid = 0.5 * (low_s + high_s)
    if error_for(mid) < 0.85 * ruler:
        low_s = mid
    else:
        high_s = mid
reduced = full * (1.0 + low_s * noise)
records = holdout_score_records(context, model, [designs], full, reduced)
assert records[0].status == "算得出" and records[0].error < ruler, records

report = ValidationReport(
    frequency_db_by_seat={name: 0.0 for name in model.receiver_names},
    band_db_by_seat={name: 0.0 for name in model.receiver_names},
    partial_band_db_by_seat={},
    bands=(),
    holdout_group_digests=("b" * 64,),
    full_solves=len(model.frequencies_hz),
    full_pressure=full,
    reduced_pressure=reduced,
    model_digest="",
    computation_digest="",
    source_points=points_hex(scheme.speakers),
    receiver_points=points_hex(
        {p.receiver_id: dataclasses.replace(list(scheme.speakers.values())[0], x=p.position_m[0], y=p.position_m[1], z=p.position_m[2])
         for p in scheme.receiver_set.points}
    ),
)
report = dataclasses.replace(report, model_digest=matrices_digest(model.matrices), computation_digest=computation_digest(model))

rom_path = Path("rom.npz")
save_reduced(model, rom_path)
save_validation_receipt(rom_path, report, rulers=rulers, seconds=1.0, score_records=records)
points = run.scheme_points_hex(scheme)
loaded = run.gated_surrogate(rom_path, mesh_hash=model.mesh_hash, physics_identity=model.physics_identity,
                             points=points, purpose=purpose)
assert loaded.input_hash == model.input_hash
np.savez("pressures.npz", full=full, reduced=reduced)
Path("meta.json").write_text(json.dumps({
    "mesh_hash": model.mesh_hash,
    "physics_identity": model.physics_identity,
    "objective_fingerprint": run.search_objective_settings(purpose).fingerprint,
    "category_weights": list(rulers.score_basis.category_weights),
    "initial_error": records[0].error,
    "ruler": ruler,
}), encoding="utf-8")
"""


def _build_validated_surrogate(workdir: Path, *, jax_cache_dir: Path | None = None) -> None:
    """在雙精度子行程建合成 v5 通過替身，並找出一組「原設定 < 0.025、改 worse_reference=0.5 後 > 0.025」的聲壓。"""
    code = _BUILD_SURROGATE_TEMPLATE.replace("__PURPOSE__", repr(PURPOSE))
    done = _run_probe(code, workdir=workdir, jax_cache_dir=jax_cache_dir)
    assert done.returncode == 0, done.stdout + done.stderr


def _check_mutated_gate(
    workdir: Path, python_src: Path, *, check_threshold_flip: bool, jax_cache_dir: Path | None = None
) -> None:
    code = f"""
import json
from pathlib import Path
import numpy as np
import pytest
import aosr
from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import endpoint_six, run
from aosr.gradient.holdout_score import holdout_score_records, score_basis
from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated, receipt_path
from aosr.physics.fem_reduced_store import load_reduced
from tests.engine._material_gradient_zones_case import scheme as build_scheme

assert str(Path(aosr.__file__).resolve()).startswith({str(python_src.resolve())!r}), aosr.__file__
purpose = {PURPOSE!r}
meta = json.loads(Path("meta.json").read_text(encoding="utf-8"))
before_receipt = receipt_path(Path("rom.npz")).read_bytes()

if {check_threshold_flip!r}:
    new_basis = score_basis(purpose)
    assert new_basis.purpose == purpose
    assert list(new_basis.category_weights) == meta["category_weights"]
    assert run.search_objective_settings(purpose).fingerprint != meta["objective_fingerprint"]

    scheme = build_scheme().model_copy(update={{"purpose": purpose}})
    model = load_reduced(Path("rom.npz"))
    caps = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    context = endpoint_six.scoring_context(
        scheme, model, purpose, capabilities=caps, directivity=directivity,
        capabilities_path=config_path("capabilities.toml"), engine_commit="test",
    )
    kept = run.scene_wall_materials(scheme, capabilities=caps, directivity=directivity)
    designs = run.designs_for(
        (None,) * len(model.patch_keys),
        load_material_gradient_settings(config_path("material_gradient.toml")),
        kept=kept,
    )
    arrays = np.load("pressures.npz")
    recomputed, = holdout_score_records(context, model, [designs], arrays["full"], arrays["reduced"])
    assert meta["initial_error"] < meta["ruler"] < recomputed.error, (meta, recomputed)

scheme = build_scheme().model_copy(update={{"purpose": purpose}})
points = run.scheme_points_hex(scheme)
with pytest.raises(ReducedModelNotValidated):
    run.gated_surrogate(
        Path("rom.npz"),
        mesh_hash=meta["mesh_hash"],
        physics_identity=meta["physics_identity"],
        points=points,
        purpose=purpose,
    )
assert receipt_path(Path("rom.npz")).read_bytes() == before_receipt
"""
    done = _run_probe(code, workdir=workdir, python_src=python_src, jax_cache_dir=jax_cache_dir)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.fixture(scope="module")
def built_surrogate(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Path:
    root = tmp_path_factory.getbasetemp() if worker_id == "master" else tmp_path_factory.getbasetemp().parent
    workdir = root / "surrogate-receipt-identity-v1"
    cache_dir = probe_jax_cache_dir(tmp_path_factory, worker_id)

    def produce() -> str:
        workdir.mkdir(parents=True, exist_ok=True)
        _build_validated_surrogate(workdir, jax_cache_dir=cache_dir)
        return json.dumps({"workdir": str(workdir)})

    payload = json.loads(shared_json(tmp_path_factory, worker_id, "surrogate-receipt-identity-v1", produce))
    return Path(str(payload["workdir"]))


def test_stale_v5_receipt_is_rejected_when_intra_category_parameters_change(
    built_surrogate: Path, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> None:
    """worse_reference 從 1.0 改 0.5（同用途與六類外層權重不變、分數誤差跨過 0.025）：未改動的舊收據必須被閘門拒收。"""
    work = shutil.copytree(built_surrogate, tmp_path / "surrogate")
    python_src = _copy_aosr_source(tmp_path)
    _mutate_worse_reference(python_src / "aosr" / "config" / "data" / "quality_targets.toml")
    _check_mutated_gate(work, python_src, check_threshold_flip=True,
                        jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id))


def test_stale_v5_receipt_is_rejected_when_scoring_formula_changes(
    built_surrogate: Path, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> None:
    """品質登記簿不動、只改六類評分公式（six_category_jax.py）：未改動的舊收據必須被閘門拒收。"""
    work = shutil.copytree(built_surrogate, tmp_path / "surrogate")
    python_src = _copy_aosr_source(tmp_path)
    _mutate_scoring_formula(python_src / "aosr" / "scoring" / "six_category_jax.py")
    _check_mutated_gate(work, python_src, check_threshold_flip=False,
                        jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id))


def test_pre_fix_v5_receipt_without_full_scoring_identity_is_rejected(
    built_surrogate: Path, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> None:
    """修補前寫出的 v5 收據（score.basis 只記 purpose 與 category_weights）在新搜尋閘門下必須被拒收。"""
    work = tmp_path / "legacy-v5"
    work.mkdir()
    for name in ("rom.npz", "rom.manifest.json", "rom.validation.json"):
        shutil.copy2(built_surrogate / name, work / name)
    receipt = receipt_path(work / "rom.npz")
    document = json.loads(receipt.read_text(encoding="utf-8"))
    basis = document["score"]["basis"]
    document["score"]["basis"] = {
        "purpose": basis["purpose"],
        "category_weights": basis["category_weights"],
    }
    receipt.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")

    code = f"""
import json
from pathlib import Path
import pytest
from aosr.gradient import run
from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated
from tests.engine._material_gradient_zones_case import scheme as build_scheme

meta = json.loads(Path({str(built_surrogate / 'meta.json')!r}).read_text(encoding="utf-8"))
scheme = build_scheme().model_copy(update={{"purpose": {PURPOSE!r}}})
points = run.scheme_points_hex(scheme)
with pytest.raises(ReducedModelNotValidated):
    run.gated_surrogate(
        Path("rom.npz"),
        mesh_hash=meta["mesh_hash"],
        physics_identity=meta["physics_identity"],
        points=points,
        purpose={PURPOSE!r},
    )
"""
    done = _run_probe(code, workdir=work, jax_cache_dir=probe_jax_cache_dir(tmp_path_factory, worker_id))
    assert done.returncode == 0, done.stdout + done.stderr


_BUILD_SCATTERING_SURROGATE_TEMPLATE = """
import dataclasses
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from aosr.config.capabilities import load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.material_gradient import MOUNT_ON_WALL, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.surrogate_training import load_surrogate_training_settings
from aosr.gradient import endpoint_six, run
from aosr.gradient.holdout_score import holdout_score_records
from aosr.gradient.six_category_chain import design_scattering
from aosr.gradient.surrogate_training import SAVED, FaceSpec, MaterialSet, TrainingSets
from aosr.physics.fem_reduced_check import ValidationReport, points_hex
from aosr.physics.fem_reduced_receipt import save_validation_receipt
from aosr.physics.fem_reduced_store import computation_digest, matrices_digest, save_reduced
from aosr.runtime import configure_calculation_jax
from aosr.scoring.six_category_jax import six_category_costs
from tests.engine.test_endpoint_input_guards import _model
from tests.engine.test_holdout_score_scattering import _build_scattered_scheme

scheme = _build_scattered_scheme()
purpose = scheme.purpose
model = dataclasses.replace(_model(scheme), training_group_digests=("a" * 64,))
caps = load_capabilities(config_path("capabilities.toml"))
directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
context = endpoint_six.scoring_context(
    scheme, model, purpose, capabilities=caps, directivity=directivity,
    capabilities_path=config_path("capabilities.toml"), engine_commit="test",
)
saved = run.scene_wall_materials(scheme, capabilities=caps, directivity=directivity)
settings = load_material_gradient_settings(config_path("material_gradient.toml"))
sampling = load_surrogate_training_settings(config_path("surrogate_training.toml"))
air, ranges = construction_environment(
    density_kg_m3=scheme.scene.density_kg_m3,
    sound_speed_m_s=scheme.scene.sound_speed_m_s,
)
assert scheme.scene.low_frequency_axis is not None
axis = low_frequency_axis_frequencies(scheme.scene.low_frequency_axis)[0]
sets = TrainingSets(saved, settings, sampling, air=air, ranges=ranges, frequencies_hz=axis)
patch_index = [str(item) for item in context.constants.patch_ids].index("x0@left")
holdout_item = MaterialSet(
    "builtin-swap",
    MOUNT_ON_WALL,
    tuple(FaceSpec("mounted", "glass_wool_48k", 0.05, 0.05) if idx == patch_index else SAVED for idx in range(len(sets.keys))),
)
designs = sets.scoring_designs(holdout_item)
c_new = design_scattering(designs, context.constants, scattering_by_wall=scheme.scene.scattering_by_wall)

rng = np.random.default_rng(184107)
shape = (1, len(model.frequencies_hz), len(model.source_names), len(model.receiver_names))
full = rng.uniform(0.05, 0.2, shape) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, shape))
noise = rng.normal(0.0, 0.25, shape)

configure_calculation_jax()
impedances, flags = endpoint_six.baseline_impedances(designs, c_new, model=model)
z_cpu = tuple(jnp.asarray(arr, dtype=jnp.complex128) for arr in impedances)
s_new = jnp.asarray(c_new.scattering_by_patch, dtype=jnp.float64)
p_weights = jnp.asarray([float(c_new.category_weights[idx]) for idx in (0, 1, 4, 5)], dtype=jnp.float64)

@jax.jit
def _pair_terms(pressures_2: jax.Array, s_arr: jax.Array) -> jax.Array:
    c_used = c_new._replace(scattering_by_patch=s_arr)
    def one(p: jax.Array) -> jax.Array:
        costs = six_category_costs(c_used, z_cpu[0], z_cpu[1], z_cpu[2], z_cpu[3], p, flags)
        return jnp.stack((costs.timbre_cost, costs.listening_cost, costs.matching_cost, costs.low_frequency_cost))
    return jax.vmap(one)(pressures_2)

def error_for(scale: float) -> float:
    reduced_cand = full * (1.0 + scale * noise)
    both = jnp.asarray(np.stack((full[0], reduced_cand[0])).transpose(0, 2, 3, 1), dtype=jnp.complex128)
    vals = np.asarray(_pair_terms(both, s_new), dtype=np.float64)
    return abs(float(np.sum(np.asarray(p_weights) * (vals[0] - vals[1]))))

rulers = run.holdout_rulers(purpose)
assert rulers.score is not None
ruler = rulers.score.value
low_s, high_s = 0.0, 0.5
while error_for(high_s) <= ruler:
    high_s *= 2.0
for _ in range(40):
    mid = 0.5 * (low_s + high_s)
    # 起點只離線百萬分之二點五：左右差改成先平滑再相減之後（#2161），下面那個換材標記只把誤差推動百萬分之七
    # （之前是百萬分之十五），原本的 0.9996 推不過線。線（ruler）本身沒動。
    if error_for(mid) < 0.9999 * ruler:
        low_s = mid
    else:
        high_s = mid
reduced = full * (1.0 + low_s * noise)
records = holdout_score_records(context, model, [designs], full, reduced)
assert records[0].status == "算得出" and records[0].error < ruler, records

report = ValidationReport(
    frequency_db_by_seat={name: 0.0 for name in model.receiver_names},
    band_db_by_seat={name: 0.0 for name in model.receiver_names},
    partial_band_db_by_seat={},
    bands=(),
    holdout_group_digests=("b" * 64,),
    full_solves=len(model.frequencies_hz),
    full_pressure=full,
    reduced_pressure=reduced,
    model_digest="",
    computation_digest="",
    source_points=points_hex(scheme.speakers),
    receiver_points=points_hex(
        {p.receiver_id: dataclasses.replace(list(scheme.speakers.values())[0], x=p.position_m[0], y=p.position_m[1], z=p.position_m[2])
         for p in scheme.receiver_set.points}
    ),
)
report = dataclasses.replace(report, model_digest=matrices_digest(model.matrices), computation_digest=computation_digest(model))

rom_path = Path("rom.npz")
save_reduced(model, rom_path)
save_validation_receipt(rom_path, report, rulers=rulers, seconds=1.0, score_records=records)
points = run.scheme_points_hex(scheme)
loaded = run.gated_surrogate(rom_path, mesh_hash=model.mesh_hash, physics_identity=model.physics_identity,
                             points=points, purpose=purpose)
assert loaded.input_hash == model.input_hash
np.savez("pressures.npz", full=full, reduced=reduced)
Path("meta.json").write_text(json.dumps({
    "mesh_hash": model.mesh_hash,
    "physics_identity": model.physics_identity,
    "initial_error": records[0].error,
    "ruler": ruler,
}), encoding="utf-8")
"""


_CHECK_SCATTERING_TEMPLATE = """
import json
from pathlib import Path
import numpy as np
import pytest
import aosr
from aosr.config.capabilities import load_capabilities
from aosr.config.construction_environment import construction_environment
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.material_gradient import MOUNT_ON_WALL, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.surrogate_training import load_surrogate_training_settings
from aosr.gradient import endpoint_six, run
from aosr.gradient.holdout_score import holdout_score_records
from aosr.gradient.surrogate_training import SAVED, FaceSpec, MaterialSet, TrainingSets
from aosr.physics.fem_reduced_receipt import ReducedModelNotValidated, receipt_path
from aosr.physics.fem_reduced_store import load_reduced
from tests.engine.test_holdout_score_scattering import _build_scattered_scheme

assert str(Path(aosr.__file__).resolve()).startswith(__PYTHON_SRC__), aosr.__file__
meta = json.loads(Path("meta.json").read_text(encoding="utf-8"))
before_receipt = receipt_path(Path("rom.npz")).read_bytes()

scheme = _build_scattered_scheme()
model = load_reduced(Path("rom.npz"))
caps = load_capabilities(config_path("capabilities.toml"))
directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
context = endpoint_six.scoring_context(
    scheme, model, scheme.purpose, capabilities=caps, directivity=directivity,
    capabilities_path=config_path("capabilities.toml"), engine_commit="test",
)
saved = run.scene_wall_materials(scheme, capabilities=caps, directivity=directivity)
settings = load_material_gradient_settings(config_path("material_gradient.toml"))
sampling = load_surrogate_training_settings(config_path("surrogate_training.toml"))
air, ranges = construction_environment(
    density_kg_m3=scheme.scene.density_kg_m3,
    sound_speed_m_s=scheme.scene.sound_speed_m_s,
)
assert scheme.scene.low_frequency_axis is not None
axis = low_frequency_axis_frequencies(scheme.scene.low_frequency_axis)[0]
sets = TrainingSets(saved, settings, sampling, air=air, ranges=ranges, frequencies_hz=axis)
patch_index = [str(item) for item in context.constants.patch_ids].index("x0@left")
holdout_item = MaterialSet(
    "builtin-swap",
    MOUNT_ON_WALL,
    tuple(FaceSpec("mounted", "glass_wool_48k", 0.05, 0.05) if idx == patch_index else SAVED for idx in range(len(sets.keys))),
)
designs = sets.scoring_designs(holdout_item)
arrays = np.load("pressures.npz")
recomputed, = holdout_score_records(context, model, [designs], arrays["full"], arrays["reduced"])
assert meta["initial_error"] < meta["ruler"] < recomputed.error, (meta, recomputed)

points = run.scheme_points_hex(scheme)
with pytest.raises(ReducedModelNotValidated):
    run.gated_surrogate(
        Path("rom.npz"),
        mesh_hash=meta["mesh_hash"],
        physics_identity=meta["physics_identity"],
        points=points,
        purpose=scheme.purpose,
    )
assert receipt_path(Path("rom.npz")).read_bytes() == before_receipt
"""


def test_stale_v5_receipt_is_rejected_when_holdout_scattering_assembly_changes(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> None:
    """只改 TrainingSets.scoring_designs 內建家族換材標記使重算跨過 0.025：同一份未改動舊收據必須被准用閘門拒收。"""
    cache_dir = probe_jax_cache_dir(tmp_path_factory, worker_id)
    workdir = tmp_path / "scattering-receipt"
    workdir.mkdir()
    built = _run_probe(_BUILD_SCATTERING_SURROGATE_TEMPLATE, workdir=workdir, jax_cache_dir=cache_dir)
    assert built.returncode == 0, built.stdout + built.stderr

    python_src = _copy_aosr_source(tmp_path)
    _mutate_builtin_swap_flag(python_src / "aosr" / "gradient" / "surrogate_training.py")
    check_code = _CHECK_SCATTERING_TEMPLATE.replace("__PYTHON_SRC__", repr(str(python_src.resolve())))
    done = _run_probe(check_code, workdir=workdir, python_src=python_src, jax_cache_dir=cache_dir)
    assert done.returncode == 0, done.stdout + done.stderr
