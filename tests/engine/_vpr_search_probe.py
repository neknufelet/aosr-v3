"""#1564 第 3 支的雙精度子行程：可調 VPR 接成家族之後，投影下降真的動鋼板板厚與背襯、停在下限；
板重跟著板厚、背襯骨架彈簧跟著背襯厚度的可微樣板對產品入口。父考卷只讀結果。"""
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

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.physics_constants import load_physics_constants
from aosr.config.porous_model_ranges import load_porous_model_ranges
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.materials import library, search_library
from aosr.materials.construction import surface_impedance
from aosr.materials.construction_diff import build_template, surface_impedance_from_parameters
from aosr.materials.construction_models import Assembly, SurfaceMaterial
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays

FREQUENCIES = np.geomspace(20.0, 2000.0, 31)
STEP = 1e-5  # 中央差分相對步長，同 _construction_diff_probe。
PLATE, BACKING = "layer3.thickness_m", "layer4.thickness_m"
DENSITY = 7850.0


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
    adapter: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
    entry = adapter.validate_python(setup["entry"])
    materials = search_library.with_user_materials(load_material_gradient_settings(config_path("material_gradient.toml")),
                                                   load_construction_presets(config_path("construction_presets.toml")), (entry,))
    designs = surface_design.wall_designs_from_presets((entry.id, None, None, None, None, None), materials.settings, materials.presets)

    air = load_physics_constants(config_path("physics_constants.toml"))
    ranges = load_porous_model_ranges(config_path("porous_model_ranges.toml"))
    surface: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    material = surface.validate_python(materials.presets[-1].material)
    assert isinstance(material, Assembly)
    axis = jnp.asarray(FREQUENCIES)
    template = build_template(material, axis, air=air, ranges=ranges, variables=(BACKING, PLATE), linked_mass=True)

    def template_z(backing: float | jax.Array, plate: float | jax.Array) -> jax.Array:
        return surface_impedance_from_parameters(template, {BACKING: jnp.asarray(backing), PLATE: jnp.asarray(plate)}, axis, air=air)

    def product_z(backing: float, plate: float) -> np.ndarray:
        layers = list(material.layers)
        layers[2] = layers[2].model_copy(update={"thickness_m": plate, "surface_mass_kg_m2": plate * DENSITY})
        layers[3] = layers[3].model_copy(update={"thickness_m": backing})
        values, _ = surface_impedance(Assembly(layers=tuple(layers), backing="rigid"), axis, air=air, ranges=ranges)
        return np.asarray(values)

    point = (0.1, 0.0025)
    tuned = np.asarray(template_z(*point))
    expected = product_z(*point)
    impedance_rel = float(np.max(np.abs(tuned - expected) / np.abs(expected)))

    def energy(backing: jax.Array, plate: jax.Array) -> jax.Array:
        return jnp.sum(jnp.abs(template_z(backing, plate)) ** 2)

    gradient = jax.grad(energy, argnums=(0, 1))(jnp.asarray(point[0]), jnp.asarray(point[1]))
    relative = []
    for index, value in enumerate(point):
        step = value * STEP
        up, down = list(point), list(point)
        up[index], down[index] = value + step, value - step
        difference = (float(np.sum(np.abs(product_z(*up)) ** 2)) - float(np.sum(np.abs(product_z(*down)) ** 2))) / (2 * step)
        relative.append(abs(float(gradient[index]) - difference) / abs(difference))
    result = {
        "variables": list(designs[0].variables),
        "thinner": _descend(designs, [1.0, 100.0], materials.settings),
        "thicker": _descend(designs, [-1.0, -100.0], materials.settings),
        "impedance_rel": impedance_rel,
        "gradient_rel": relative,
        "plate_changes_impedance": bool(np.any(np.asarray(template_z(0.1, 0.001)) != tuned)),
        "backing_changes_impedance": bool(np.any(np.asarray(template_z(0.06, 0.0025)) != tuned)),
    }
    output.write_text(json.dumps(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
