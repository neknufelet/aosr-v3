"""e4：合成方案（考卷參考方案 6×4×3、前牆 x0 分 2×2 矩形區、後兩角各切 0.8/0.8），斜牆照網頁開跑那一刻補齊。"""
import json
import sys
from pathlib import Path

from aosr.config.capabilities import load_capabilities
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.frequency_axis import LowFrequencyAxis
from aosr.config.paths import config_path
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.stage_three_plan import pinned_corner_materials
from tests.engine._furniture_cases import reference_document
from tests.engine._surface_zone_cases import rectangle_scene

NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
BACK_CUT = {"along_end_m": 0.8, "along_side_m": 0.8}

out = Path(sys.argv[1])
document = reference_document() | {"scene": rectangle_scene(only_wall="x0")}
document["scheme_id"] = "e4"
scheme = Scheme.model_validate(document)
plan = RoomPlan.model_validate({
    "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
    "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
    "front_left": NO_CUT, "front_right": NO_CUT, "back_left": BACK_CUT, "back_right": BACK_CUT})
document = scheme.model_dump(mode="json")
document["scene"]["plan"] = plan.model_dump(mode="json")
scheme = Scheme.model_validate(document)
if scheme.scene.low_frequency_axis is None:
    scheme = scheme.model_copy(update={"scene": scheme.scene.model_copy(update={"low_frequency_axis": LowFrequencyAxis.SEARCH_48})})
pinned = pinned_corner_materials(scheme, capabilities=load_capabilities(config_path("capabilities.toml")),
                                 directivity=load_directivity_defaults(config_path("directivity_defaults.toml")))
out.write_text(pinned.model_dump_json(indent=1), encoding="utf-8")
print("axis", pinned.scene.low_frequency_axis, "corners", sorted((pinned.scene.plan.corner_materials or {})))
print("zones", {w: [getattr(z, "id", "whole") for z in zs] for w, zs in (pinned.scene.surface_zones_by_wall or {}).items()})
