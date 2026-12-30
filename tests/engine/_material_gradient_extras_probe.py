"""#1564 的雙精度子行程：投影下降真的動板厚、停在下限；板重跟著板厚的可微樣板對產品入口。父考卷只讀結果。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from aosr.runtime import configure_calculation_jax

configure_calculation_jax()

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import TypeAdapter

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.physics_constants import load_physics_constants
from aosr.config.porous_model_ranges import load_porous_model_ranges
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_diff import build_template, surface_impedance_from_parameters
from aosr.materials.construction_models import Assembly, SurfaceMaterial
from aosr.materials.search_library import LibraryPreset
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays

FREQUENCIES = np.geomspace(20.0, 2000.0, 31)
STEP = 1e-5  # 中央差分相對步長，同 _construction_diff_probe。


def _aux(value: jax.Array) -> GradientObjectiveArrays:
    return GradientObjectiveArrays(value[None], value[None], value, value, value, value, value, value)


def _descend(designs: tuple[surface_design.SurfaceDesign, ...], weights: list[float], settings: MaterialGradientSettings) -> list[float]:
    weight = jnp.asarray(weights)

    def objective(theta: jax.Array) -> tuple[jax.Array, GradientObjectiveArrays]:
        value = jnp.sum(weight * theta)
        return value, _aux(value)

    start = descent.baseline_theta(designs)
    result = descent.projected_descent(objective, start, descent.design_bounds(designs), settings.descent,
                                      limits=descent.depth_limits(designs))
    return [float(value) for value in result.theta]


def main(setup_path: Path, output: Path) -> None:
    setup = json.loads(setup_path.read_text())
    base = load_material_gradient_settings(config_path("material_gradient.toml")).model_dump(mode="python")
    base["family"] = [*base["family"], setup["plate"], setup["slot"]]
    settings = MaterialGradientSettings.model_validate(base)
    presets = tuple(LibraryPreset(id=name, material=material) for name, material in setup["presets"].items())
    plate = surface_design.wall_designs_from_presets(("plate_wool_gap", None, None, None, None, None), settings, presets)
    slot = surface_design.wall_designs_from_presets(("slot_wool_gap", None, None, None, None, None), settings, presets)

    air = load_physics_constants(config_path("physics_constants.toml"))
    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    material = adapter.validate_python(setup["presets"]["plate_wool_gap"])
    assert isinstance(material, Assembly)
    axis = jnp.asarray(FREQUENCIES)
    template = build_template(material, axis, air=air, ranges=ranges, variables=("layer1.thickness_m",),
                              linked_mass=True)

    def template_z(thickness: float | jax.Array) -> jax.Array:
        return surface_impedance_from_parameters(template, {"layer1.thickness_m": jnp.asarray(thickness)}, axis, air=air)

    def product_z(thickness: float) -> np.ndarray:
        board = material.layers[0].model_copy(update={"thickness_m": thickness, "surface_mass_kg_m2": thickness * (7.85 / 0.001)})
        values, _ = surface_impedance(Assembly(layers=(board, *material.layers[1:]), backing="rigid"), axis, air=air,
                                      ranges=ranges)
        return np.asarray(values)

    tuned = np.asarray(template_z(0.002))
    expected = product_z(0.002)
    impedance_rel = float(np.max(np.abs(tuned - expected) / np.abs(expected)))

    def energy(thickness: jax.Array) -> jax.Array:
        return jnp.sum(jnp.abs(template_z(thickness)) ** 2)

    gradient = float(jax.grad(energy)(jnp.asarray(0.002)))
    step = 0.002 * STEP
    difference = (float(np.sum(np.abs(product_z(0.002 + step)) ** 2))
                  - float(np.sum(np.abs(product_z(0.002 - step)) ** 2))) / (2 * step)
    result = {
        "thinner": _descend(plate, [1.0, 1.0, 100.0], settings),
        "thicker": _descend(plate, [-1.0, -1.0, -100.0], settings),
        "slot_thinner": _descend(slot, [1.0, 1.0, 100.0, 100.0, 100.0], settings),
        "impedance_rel": impedance_rel,
        "gradient_rel": abs(gradient - difference) / abs(difference),
        "mass_changes_impedance": bool(np.any(np.asarray(template_z(0.001)) != tuned)),
    }
    output.write_text(json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
