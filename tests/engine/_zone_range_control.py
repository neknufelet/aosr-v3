"""#1199 控制組：沒寫範圍時，計畫回覆、起跑設計、帳本身分的位元組。

只用改動前主線（46b1ea3d）就有的介面，主線與分支跑同一支：尺是在主線跑這一支量的，釘在 ``test_zone_range.py``。
房間與設計設定全是考卷自己編的（``_zone_symmetry_room`` 與 ``test_gui_gradient_jobs`` 的假房間）。
"""
from __future__ import annotations

import hashlib
import json
from typing import cast


from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.gradient_plan import GradientRequest, SearchPlan, configuration_arguments, plan_search, start_arguments
from aosr.gui.zone_design import DesignSettings
from aosr.reporting.scheme import Scheme
from tests.engine._zone_symmetry_room import searching, symmetry_document

SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
CUTS = {"x0": [("b", (0.4, 1.5), (0.3, 2.4)), ("a", (2.5, 3.6), (0.3, 2.4))], "y0": [("s", (1.0, 3.0), (0.5, 2.2))],
        "yL": [("s", (1.0, 3.0), (0.5, 2.2))], "ceiling": [("c", (2.0, 3.5), (1.2, 2.8))]}
ZONES = {"x0": ["b", "a"], "y0": ["s"], "yL": ["s"], "ceiling": ["c"]}
WOOL = "glass_wool_48k"


def control_design() -> dict[str, object]:
    """左右對稱兩對（前牆 b、a；左右牆 s）、准用清單、每一區深度上限、天花一區只准 48K 與不貼。數字是編的。"""
    document = searching(ZONES)
    zones = cast(dict[str, dict[str, dict[str, object]]], document["zones"])
    for wall, zone in (("x0", "b"), ("x0", "a")):
        zones[wall][zone].update({"allowed": [WOOL, "glass_wool_24k", "none"], "max_depth_m": 0.25})
    for wall in ("y0", "yL"):
        zones[wall]["s"].update({"max_depth_m": 0.2})
    zones["ceiling"]["c"].update({"allowed": [WOOL, "none"]})
    return document


def control_scheme() -> Scheme:
    return Scheme.model_validate(symmetry_document(CUTS))


def control_plan(design: dict[str, object] | None = None) -> SearchPlan:
    return plan_search(control_scheme(), DesignSettings.model_validate(design or control_design()), GradientRequest(max_steps=5),
                       SETTINGS)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def plan_bytes(plan: SearchPlan) -> bytes:
    """計畫存檔、開跑參數、建替身核固定材料那一份參數，接成一份。"""
    return json.dumps([plan.model_dump_json(), start_arguments(plan), configuration_arguments(plan)],
                      ensure_ascii=False).encode()


def limits_bytes() -> bytes:
    """分區頁的限制檢查回覆（``zone_limits``，判准用材料組放不放得下用內建材料組）。"""
    from aosr.gui.gradient_plan import builtin_depth_targets
    from aosr.gui.zone_limits import zone_limits

    reply = zone_limits(control_scheme().model_dump(mode="json"), control_design(),
                        depth_targets=lambda: builtin_depth_targets(SETTINGS))
    return json.dumps(reply, ensure_ascii=False, sort_keys=True).encode()
