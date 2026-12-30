"""替-01 的冷子行程實量（六類常數要雙精度，同程式考卷的 JAX 沒開）：切角房斜牆繼承側牆散射時，搜尋那一份散射與匯出方案
重建的六類常數各是多少；印成 JSON 給 test_plan_corner_scattering_search 比。房間是六類考卷那一間小房，不是老闆的房間。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np

from aosr.runtime import configure_calculation_jax

configure_calculation_jax()

from aosr.geometry.shoebox import Wall
from aosr.reporting.scheme_coordinates import scene_with_materials
from aosr.gradient.impedance_angles import design_scattering
from aosr.gradient.surface_design import SurfaceDesign
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.scattering import MaterialScattering
from aosr.reporting.scheme import Scheme
from tests.engine._six_category_plan_probe import constants, plan_case

NEW = MaterialScattering(value=.9, source="考卷自填，不是真材料的數字")
OWN = {"value": .3, "source": "考卷自填，不是真材料的數字"}


def _rows(rows: object) -> list[float]:
    array = np.asarray(rows, dtype=np.float64)
    return [float(row) for row in array.reshape(len(array), -1)[:, 0]]


def measure(own: bool) -> dict[str, object]:
    hard = ConstantImpedance(impedance_pa_s_m=1300.)
    corners: dict[str, object] = {name: {"material": hard.model_dump()} for name in ("back_left", "back_right")}
    if own:
        corners["back_left"] = {"material": hard.model_dump(), "scattering": OWN}
    scheme = plan_case("whole", corners=corners)
    c = constants(scheme)
    plan = scheme.scene.plan
    assert plan is not None
    side = plan.frame(scheme.scene.room_m).box_wall("back_left")
    designs = [SimpleNamespace(scattering=NEW if str(patch) == side else None) for patch in c.patch_ids]
    exported = Scheme.model_validate(scheme.model_dump(mode="json") | {"scene": scene_with_materials(
        scheme.scene, dict.fromkeys(Wall.all(), hard), scattering={side: NEW}).model_dump(mode="json")})
    return {"searched": _rows(design_scattering(cast(list[SurfaceDesign], designs), c,
                                              scattering_by_wall=scheme.scene.scattering_by_wall).scattering_by_patch),
            "exported": _rows(constants(exported).scattering_by_patch),
            "slanted": len(c.patch_ids) + [str(name) for name in c.fixed_patch_ids].index("back_left")}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps({"inherited": measure(False), "own": measure(True)}), encoding="utf-8")
