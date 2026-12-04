"""指定材料的區選了型錄表面（只有吸音數字、底構造是補值用的 1 mm 空氣），有深度上限時看不出施工多厚（逐塊審主線第五步 Astra 5-02）。

修前照 1 mm 量，雙層石膏板隔間牆過得了 2 cm 上限、開跑照放；應該跟背後那一條路（第二步高 2-05）一樣標紅、開跑擋。
沒設上限的照舊不擋。房間與方案是 ``test_gui_zone_limits`` 那間（x0 左下 z1 固定成材料庫這一筆）。
"""
from __future__ import annotations

import pytest

from aosr.gui.gradient_plan import GradientRequest, PlanRefused, plan_search
from aosr.gui.zone_limits import zone_limits
from aosr.materials.library import catalog_entries
from tests.engine.test_gui_zone_limits import SETTINGS, _codes, _design, _library_targets, _picked, _scheme

ENTRY = next(item for item in catalog_entries() if item.id == "gypsum_double_13mm_stud")


def _setting(cap: float | None) -> dict[str, object]:
    fixed: dict[str, object] = {"mode": "fixed", "replaced_entry": ENTRY.id}
    if cap is not None:
        fixed["max_depth_m"] = cap
    return {"x0": {"z1": fixed, "auto1": {"mode": "search"}}}


def test_a_catalog_surface_under_a_depth_cap_is_red_and_refused() -> None:
    document, targets = _picked(ENTRY), _library_targets(ENTRY)
    design = _design(zones=_setting(0.02))
    result = zone_limits(document, design.model_dump(), depth_targets=lambda: targets)
    assert "depth_unknown" in _codes(result, "x0", "z1"), result
    with pytest.raises(PlanRefused):
        plan_search(_scheme(document), design, GradientRequest(), SETTINGS, frozenset(targets.fixed), depth_targets=targets, pair=False)


def test_without_a_cap_it_is_not_red() -> None:
    document, targets = _picked(ENTRY), _library_targets(ENTRY)
    result = zone_limits(document, _design(zones=_setting(None)).model_dump(), depth_targets=lambda: targets)
    assert "depth_unknown" not in _codes(result, "x0", "z1"), result
