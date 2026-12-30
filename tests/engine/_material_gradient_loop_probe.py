"""總深度投影「空腔切到下界」那個角的雙精度子行程（#561 審查 B1）；只叫公開入口、存原始數值，比對與判決在父行程。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import cast

import jax
import numpy as np

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.scoring.gradient_objective_jax import GradientObjectiveArrays
from aosr.gradient import descent


Record = dict[str, object]


def _hex(values: object) -> list[str]:
    return [float(value).hex() for value in np.asarray(values).ravel()]


def single_thickness_settings(base: MaterialGradientSettings) -> MaterialGradientSettings:
    """沒有候選的合成題明給單厚度家族；正式三族現在皆可加厚。"""
    document = base.model_dump()
    for family in document["family"]:
        family["thicknesses_m"] = (0.05,)
    return MaterialGradientSettings.model_validate(document)


def _edge(problem: Record, base: MaterialGradientSettings) -> Record:
    """審查 B1 的重現參數：空腔切到下界那個角。投影後在那裡量投影梯度範數（下降 0 步那一列記的），
    再用線性目標 −2t−c 下降，看停在哪一個原因、走了幾步。"""
    case = cast(Record, problem["edge"])
    top = float.fromhex(cast(str, case["top"]))
    lower = np.asarray([float.fromhex(value) for value in cast(list[str], case["lower"])])
    upper = np.asarray([top, top])
    limits = (descent.DepthLimit(0, 1, top),)
    theta = descent.project_to_limits(np.asarray([1.0, -1.0]), lower, upper, limits)
    settings = base.descent.model_copy(update={"max_steps": 3, "gradient_norm_stop": 0.1})
    rows: Record = {"theta": _hex(theta)}
    for name, weights in (("flat", (1.0, 1.0)), ("linear", (2.0, 1.0))):
        def objective(values: jax.Array, weights: tuple[float, float] = weights) -> tuple[
                jax.Array, GradientObjectiveArrays]:
            value = -weights[0] * values[0] - weights[1] * values[1]
            return value, GradientObjectiveArrays(value[None], value[None], value, value, value, value * 0.0, value, value * 0.0)
        result = descent.projected_descent(objective, theta, (lower, upper), settings, limits=limits)
        rows[name] = {"stop_reason": result.stop_reason, "steps": len(result.steps) - 1,
                      "norms": [step.gradient_norm.hex() for step in result.steps]}
    return rows


def main(directory: Path) -> None:
    problem = cast(Record, json.loads((directory / "problem.json").read_text(encoding="utf-8")))
    base = load_material_gradient_settings(config_path("material_gradient.toml"))
    (directory / "output.json").write_text(json.dumps({"edge": _edge(problem, base)}), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
