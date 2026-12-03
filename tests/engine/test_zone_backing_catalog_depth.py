"""逐塊審主線第二步「構造與實測輸入」高 2-05（Astra）：型錄表面（例如「石膏板牆（雙層 13 mm、輕鋼架、50 mm 礦棉）」）
只有吸音數字，底構造是表外補值用的 1 mm 空氣層。03 把它選成搜尋區的固定背後、最深 60 mm：修前只扣 1 mm，前面還准放 59 mm；
修後看不出多深，分區檢查與開跑都照「不知道施工多厚」擋下（同背後薄板沒填板厚那一條）。分層的背後（VPR）照舊扣它的總深。"""
from __future__ import annotations

from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import backing_problems, front_cap
from aosr.materials.library import builtin_entries, catalog_entries, catalog_stand_in, fixed_surface
from tests.engine._construction_preset_answers import FITTED_VPR_IDS

GYPSUM = "gypsum_double_13mm_stud"


def _design(entry_id: str, depth_m: float = 0.06) -> DesignSettings:
    return DesignSettings.model_validate({"scheme_id": "demo", "zones": {"x0": {"whole_wall": {
        "mode": "search", "max_depth_m": depth_m, "backing_entry": entry_id,
        "backing_wall": {"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}}}}})


def test_a_catalog_surface_behind_a_search_zone_has_no_known_depth() -> None:
    entry, = [item for item in catalog_entries() if item.id == GYPSUM]
    material = entry.surface_material()
    assert catalog_stand_in(material) and catalog_stand_in(entry.material)
    assert front_cap(_design(GYPSUM), "x0", "whole_wall", material) is None
    problems = backing_problems(_design(GYPSUM), "x0", "whole_wall", material, lambda code: entry.label, list)
    assert [problem.code for problem in problems] == ["depth_unknown"], problems
    assert "型錄表面" in problems[0].text and "不知道施工多厚" in problems[0].text


def test_a_layered_backing_still_counts_its_depth() -> None:
    vpr_id, = FITTED_VPR_IDS
    entry, = [item for item in builtin_entries() if item.id == vpr_id]
    material = fixed_surface(entry)
    assert material is not None and not catalog_stand_in(material)
    cap = front_cap(_design(vpr_id, 0.25), "x0", "whole_wall", material)
    assert cap is not None and cap.backing_m > 0.05 and abs(cap.value_m + cap.backing_m - 0.25) < 1e-12
