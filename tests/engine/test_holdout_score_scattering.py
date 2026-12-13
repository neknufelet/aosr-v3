"""#1841 第二條：留出驗收（holdout_score_records）必須套用跟正式搜尋（design_scattering）同一套換材料後的散射。

原區散射 0.9、牆未填散射（正式搜尋退回產品預設 0.1）時：
- 留出組把那一區換成未指定散射的家族或固定候選，留出驗收的分數誤差必須等於正式搜尋 0.1 散射下的分數差，不能繼續用 0.9；
- 換上自帶散射（含單值或逐頻帶）的使用者可最佳化／固定材料候選時，必須改用該材料的散射；
- 保留原方案材料（``saved``／``original``）的片必須照原方案散射（0.9）。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray

    from aosr.gradient.boundary import BoundaryKey
    from aosr.gradient.endpoint_six import ScoringContext
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.gradient.surrogate_training import TrainingSets
    from aosr.materials.construction_models import SurfaceMaterial
    from aosr.materials.search_library import PresetMaterial, SearchMaterials
    from aosr.physics.fem_reduced import ReducedModel
    from aosr.reporting.scheme import Scheme
    from aosr.scoring.six_category_jax import SixCategoryConstants

REPO_ROOT = Path(__file__).resolve().parents[2]
_ZONE_WALL = "x0"
_ZONE_ID = "left"
_TARGET_SURFACE = f"{_ZONE_WALL}@{_ZONE_ID}"


def _build_scattered_scheme() -> Scheme:
    """建立 x0@left 原區散射 0.9、且未填 scattering_by_wall 的方案。"""
    from aosr.reporting.scheme import Scheme
    from tests.engine._material_gradient_zones_case import scheme as build_scheme

    raw = build_scheme().model_dump(mode="json")
    for cell in raw["scene"]["surface_zones_by_wall"][_ZONE_WALL]:
        if cell.get("id") == _ZONE_ID:
            cell["scattering"] = {"value": 0.9, "source": "合成考卷：原區 0.9"}
    raw["scene"].pop("scattering_by_wall", None)
    return Scheme.model_validate(raw)


def _build_training_sets(
    scheme: Scheme, context: ScoringContext,
) -> tuple[TrainingSets, SearchMaterials, list[tuple[SurfaceDesign, ...]]]:
    """建立包含產品家族、逐頻帶使用者材料與兩種固定候選的留出材料群組工具，並用正式搜尋入口組出對照設計。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.construction_environment import construction_environment
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.frequency_axis import low_frequency_axis_frequencies
    from aosr.config.material_gradient import MOUNT_ON_WALL, load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.config.surrogate_training import load_surrogate_training_settings
    from aosr.gradient import run
    from aosr.gradient.surrogate_coverage import fixed_targets
    from aosr.gradient.surrogate_training import TrainingSets
    from aosr.materials.scattering import MaterialScattering
    from aosr.materials.search_library import fixed_candidates, with_user_materials
    from tests.engine.test_material_gradient_library import _fixed, _optimizable

    caps = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    saved = run.scene_wall_materials(scheme, capabilities=caps, directivity=directivity)
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    sampling = load_surrogate_training_settings(config_path("surrogate_training.toml"))
    air, ranges = construction_environment(
        density_kg_m3=scheme.scene.density_kg_m3,
        sound_speed_m_s=scheme.scene.sound_speed_m_s,
    )
    assert scheme.scene.low_frequency_axis is not None
    axis = low_frequency_axis_frequencies(scheme.scene.low_frequency_axis)[0]
    user_opt = _optimizable().model_copy(update={
        "id": "user_band_wool",
        "scattering": MaterialScattering.model_validate({
            "source": "合成逐頻帶散射",
            "bands": [{"frequency_hz": 250.0, "value": 0.25}, {"frequency_hz": 4000.0, "value": 0.75}],
        }),
    })
    fixed_plain = _fixed().model_copy(update={"id": "panel_plain"})
    fixed_scattered = _fixed().model_copy(update={
        "id": "panel_scattered",
        "scattering": MaterialScattering.model_validate({"value": 0.85, "source": "合成固定材料 0.85"}),
    })
    materials = with_user_materials(settings, run.presets_table(), (user_opt,))
    candidates = fixed_candidates(
        ("fixed:panel_plain", "fixed:panel_scattered"),
        materials.presets,
        (fixed_plain, fixed_scattered),
    )
    fixed_list = fixed_targets(
        {_TARGET_SURFACE: ("glass_wool_48k", "user_band_wool", "fixed:panel_plain", "fixed:panel_scattered")},
        candidates,
    )
    sets = TrainingSets(
        saved, materials.settings, sampling, air=air, ranges=ranges, frequencies_hz=axis,
        presets=materials.presets, user_families=("user_band_wool",), fixed=fixed_list,
    )
    patch_index = [str(item) for item in context.constants.patch_ids].index(_TARGET_SURFACE)
    formal_designs = _formal_designs_for_cases(saved, materials, candidates, patch_index, len(sets.keys))
    return sets, materials, formal_designs


def _formal_designs_for_cases(
    saved: Mapping[BoundaryKey, SurfaceMaterial],
    materials: SearchMaterials,
    candidates: Sequence[PresetMaterial],
    patch_index: int,
    patch_count: int,
) -> list[tuple[SurfaceDesign, ...]]:
    from aosr.config.material_gradient import MOUNT_ON_WALL
    from aosr.gradient import run

    targets = (
        materials.settings.family_by_id("glass_wool_48k").template_preset,
        materials.settings.family_by_id("user_band_wool").template_preset,
        "fixed:panel_plain",
        "fixed:panel_scattered",
        None,
    )
    table = (*materials.presets, *candidates)
    return [
        run.designs_for(
            tuple(target if idx == patch_index else None for idx in range(patch_count)),
            materials.settings, kept=saved, mount=MOUNT_ON_WALL, table=table,
        )
        for target in targets
    ]


def _expected_formal_constants(
    scheme: Scheme,
    context: ScoringContext,
    formal_designs: list[tuple[SurfaceDesign, ...]],
    patch_index: int,
) -> list[SixCategoryConstants]:
    from aosr.gradient.six_category_chain import design_scattering
    from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S

    walls = scheme.scene.scattering_by_wall
    expected = [design_scattering(designs, context.constants, scattering_by_wall=walls) for designs in formal_designs]
    assert float(expected[0].scattering_by_patch[patch_index]) == MATERIAL_SCATTERING_DEFAULT_S == 0.1
    assert expected[1].scattering_by_patch.ndim == 2
    assert float(expected[2].scattering_by_patch[patch_index]) == MATERIAL_SCATTERING_DEFAULT_S == 0.1
    assert float(expected[3].scattering_by_patch[patch_index]) == 0.85
    assert float(expected[4].scattering_by_patch[patch_index]) == 0.9
    return expected


def _make_formal_error_evaluator(
    context: ScoringContext, model: ReducedModel,
) -> Callable[[SixCategoryConstants, tuple[SurfaceDesign, ...], NDArray[np.complex128], NDArray[np.complex128]], float]:
    import jax
    import jax.numpy as jnp

    from aosr.gradient import endpoint_six
    from aosr.runtime import configure_calculation_jax
    from aosr.scoring.six_category_jax import SixCategoryConstants, six_category_costs

    configure_calculation_jax()

    def _pair_total(s_arr: jax.Array, z0: jax.Array, z1: jax.Array, z2: jax.Array, z3: jax.Array,
                    flags: jax.Array, f_arr: jax.Array, r_arr: jax.Array) -> jax.Array:
        base_c = context.constants._replace(scattering_by_patch=cast("NDArray[np.float64]", s_arr))
        weights = jnp.asarray([base_c.category_weights[idx] for idx in (0, 1, 4, 5)], dtype=jnp.float64)
        cf = six_category_costs(base_c, z0, z1, z2, z3, f_arr, flags)
        cr = six_category_costs(base_c, z0, z1, z2, z3, r_arr, flags)
        t_full = jnp.sum(weights * jnp.stack((cf.timbre_cost, cf.listening_cost, cf.matching_cost, cf.low_frequency_objective)))
        t_red = jnp.sum(weights * jnp.stack((cr.timbre_cost, cr.listening_cost, cr.matching_cost, cr.low_frequency_objective)))
        return jnp.abs(t_full - t_red)

    pair_total_jit = jax.jit(_pair_total)

    def formal_error(c_expected: SixCategoryConstants, designs: tuple[SurfaceDesign, ...],
                     f_p: NDArray[np.complex128], r_p: NDArray[np.complex128]) -> float:
        impedances, flags = endpoint_six.baseline_impedances(designs, c_expected, model=model)
        z = [jnp.asarray(arr, dtype=jnp.complex128) for arr in impedances]
        s_arr = jnp.asarray(c_expected.scattering_by_patch, dtype=jnp.float64)
        f_arr = jnp.asarray(f_p.transpose(1, 2, 0), dtype=jnp.complex128)
        r_arr = jnp.asarray(r_p.transpose(1, 2, 0), dtype=jnp.complex128)
        return float(pair_total_jit(s_arr, z[0], z[1], z[2], z[3], jnp.asarray(flags), f_arr, r_arr))

    return formal_error


def _check_holdout_scattering_parity() -> None:
    """在雙精度子行程用真方案、真六類常數與真 ``holdout_score_records`` 對照正式搜尋 ``design_scattering``。"""
    import math

    import numpy as np

    from aosr.config.capabilities import load_capabilities
    from aosr.config.directivity_defaults import load_directivity_defaults
    from aosr.config.material_gradient import MOUNT_ON_WALL
    from aosr.config.paths import config_path
    from aosr.gradient import endpoint_six
    from aosr.gradient.holdout_score import holdout_score_records
    from aosr.gradient.surrogate_training import SAVED, FaceSpec, MaterialSet
    from tests.engine.test_endpoint_input_guards import _model

    scheme = _build_scattered_scheme()
    model = _model(scheme)
    caps = load_capabilities(config_path("capabilities.toml"))
    directivity = load_directivity_defaults(config_path("directivity_defaults.toml"))
    context = endpoint_six.scoring_context(
        scheme, model, scheme.purpose, capabilities=caps, directivity=directivity,
        capabilities_path=config_path("capabilities.toml"), engine_commit="test",
    )
    patch_index = [str(item) for item in context.constants.patch_ids].index(_TARGET_SURFACE)
    assert float(context.constants.scattering_by_patch[patch_index]) == 0.9

    sets, _, formal_designs = _build_training_sets(scheme, context)
    expected_cs = _expected_formal_constants(scheme, context, formal_designs, patch_index)
    faces = (
        (FaceSpec("mounted", "glass_wool_48k", 0.05, 0.05), "builtin-swap"),
        (FaceSpec("mounted", "user_band_wool", 0.05, 0.05), "band-swap"),
        (FaceSpec("fixed", target="fixed:panel_plain"), "fixed-none"),
        (FaceSpec("fixed", target="fixed:panel_scattered"), "fixed-val"),
        (SAVED, "kept-saved"),
    )
    holdout_cases = [
        MaterialSet(label, MOUNT_ON_WALL, tuple(face if idx == patch_index else SAVED for idx in range(len(sets.keys))))
        for face, label in faces
    ]
    holdout_designs = [sets.scoring_designs(item) for item in holdout_cases]
    rng = np.random.default_rng(184102)
    shape = (len(holdout_cases), len(model.frequencies_hz), len(model.source_names), len(model.receiver_names))
    full = rng.uniform(0.05, 0.2, shape) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, shape))
    reduced = full * 10.0 ** (rng.uniform(-0.8, 0.8, shape) / 20.0)
    records = holdout_score_records(context, model, holdout_designs, full, reduced)
    formal_error = _make_formal_error_evaluator(context, model)

    for idx, (item, designs, expected_c, record) in enumerate(zip(
        holdout_cases, holdout_designs, expected_cs, records, strict=True
    )):
        assert record.status == "算得出", (item.label, record)
        expected_err = formal_error(expected_c, designs, full[idx], reduced[idx])
        assert math.isfinite(expected_err), (item.label, expected_err)
        assert math.isclose(record.error, expected_err, rel_tol=1e-9, abs_tol=1e-12), (
            item.label, record.error, expected_err
        )

    stale_0_9_err = formal_error(context.constants, holdout_designs[0], full[0], reduced[0])
    assert not math.isclose(records[0].error, stale_0_9_err, rel_tol=0.0, abs_tol=1e-9), (
        records[0].error, stale_0_9_err
    )


def test_holdout_score_uses_formal_search_material_scattering(tmp_path: Path) -> None:
    """留出分數誤差在換上無散射家族、逐頻帶使用者材料、固定候選與保留原區時，都必須套用與正式搜尋一致的散射。"""
    env = forward_cpu_pins(child_process_env(threads=1)).copy()
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["TMPDIR"] = str(tmp_path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(REPO_ROOT)))
    source = "from tests.engine.test_holdout_score_scattering import _check_holdout_scattering_parity; _check_holdout_scattering_parity()"
    done = subprocess.run([sys.executable, "-c", source], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
