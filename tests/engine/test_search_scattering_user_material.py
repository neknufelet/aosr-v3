"""逐塊審主線第二步「構造與實測輸入」高 2-04（Astra）：材料庫裡使用者可最佳化材料自己帶的散射係數（例如實測 0.8），
第三階段搜尋放上它的那一片要用它評分、匯出；修前轉成搜尋樣板時只帶構造，評分照方案原牆那一區的散射（0.1）。
內建家族沒帶散射：設計那一格照舊是空的（評分照方案場景原本的散射，快照逐位不變）。"""
from __future__ import annotations

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient.surface_design import designs_from_presets
from aosr.materials.library import OptimizableEntry
from aosr.materials.search_library import library_preset, with_user_materials
from tests.engine.test_material_library import _optimizable

SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
PRESETS = load_construction_presets(config_path("construction_presets.toml"))


def test_a_user_tunable_material_brings_its_own_scattering_into_the_search() -> None:
    entry = OptimizableEntry.model_validate(_optimizable(id="mine", scattering={"value": 0.8, "source": "考卷自填"}))
    merged = with_user_materials(SETTINGS, PRESETS, (entry,))
    design, = designs_from_presets([("x0", entry.id)], merged.settings, merged.presets)
    assert design.scattering is not None and design.scattering.value == 0.8


def test_without_its_own_scattering_nothing_changes() -> None:
    entry = OptimizableEntry.model_validate(_optimizable(id="plain"))
    assert entry.scattering is None
    assert "scattering" not in library_preset(entry).model_dump()  # 沒帶散射的快照逐位不變
    merged = with_user_materials(SETTINGS, PRESETS, (entry,))
    design, = designs_from_presets([("x0", entry.id)], merged.settings, merged.presets)
    assert design.scattering is None
    builtin, = designs_from_presets([("x0", SETTINGS.family[0].presets[0])], SETTINGS, merged.presets)
    assert builtin.scattering is None
