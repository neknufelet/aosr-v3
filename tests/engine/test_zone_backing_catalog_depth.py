"""逐塊審主線第二步「構造與實測輸入」高 2-05（Astra）：型錄表面（例如「石膏板牆（雙層 13 mm、輕鋼架、50 mm 礦棉）」）
只有吸音數字，底構造是表外補值用的 1 mm 空氣層。03 把它選成搜尋區的固定背後、最深 60 mm：修前只扣 1 mm，前面還准放 59 mm；
修後看不出多深，分區檢查與開跑都照「不知道施工多厚」擋下（同背後薄板沒填板厚那一條）。分層的背後（VPR）照舊扣它的總深。"""
from __future__ import annotations

from typing import cast

import pytest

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


def _search_design() -> DesignSettings:
    """x0 整面交給搜尋、背後換成材料庫一筆（固定阻抗）、最深 8 cm、只准 48K 玻璃棉。"""
    return DesignSettings.model_validate({"scheme_id": "room109", "zones": {"x0": {"whole_wall": {
        "mode": "search", "max_depth_m": 0.08, "backing_entry": "my_surface", "allowed": ["glass_wool_48k"],
        "backing_wall": {"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}}}}})


def _constant_impedance_document() -> dict[str, object]:
    from tests.engine._surface_zone_cases import NEW, zone_document
    # 地板放一份多層構造：六面都是固定阻抗時方案會存成六個數字、沒有分區，背後就換不了。
    document = zone_document(mixed=True) | {"scheme_id": "room109"}
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    zones["x0"] = [{"area": "whole_wall", "material": {"kind": "constant_impedance", "impedance_pa_s_m": 3499.0}}]
    return document


def test_a_constant_impedance_backing_has_no_known_depth() -> None:
    """逐塊審主線第五步 Astra 5b 5-07：背後換成只有阻抗、沒有厚度的材料（固定阻抗），修前背後深度被當成 0，
    整個 8 cm 上限都留給前面那幾層；修後跟型錄表面同一類：看不出多深，分區頁標紅。"""
    from aosr.gui.zone_limits import zone_limits
    document = _constant_impedance_document()
    design = _search_design()
    from pydantic import TypeAdapter
    from aosr.materials.construction_models import SurfaceMaterial
    material: SurfaceMaterial = TypeAdapter(SurfaceMaterial).validate_python(_zones_of(document)["x0"][0]["material"])
    assert front_cap(design, "x0", "whole_wall", material) is None, "修前前面那幾層還有 0.08 公尺可用"
    result = zone_limits(document, design.model_dump(mode="json"))
    lines = cast(dict[str, dict[str, list[dict[str, str]]]], result["zones"]).get("x0", {}).get("whole_wall", [])
    assert [line["code"] for line in lines if line["level"] == "red"] == ["depth_unknown"], lines


def _zones_of(document: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    from tests.engine._surface_zone_cases import NEW
    return cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])


def test_a_search_over_a_constant_impedance_backing_is_refused() -> None:
    """同一條的開跑那一半：分區頁標紅之外，開跑計畫也要擋（修前計畫把 0.08 公尺整個留給前面那幾層）。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.gui.gradient_plan import GradientRequest, PlanRefused, plan_search
    from aosr.reporting.scheme import Scheme
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    scheme = Scheme.model_validate(_constant_impedance_document())
    with pytest.raises(PlanRefused):
        plan_search(scheme, _search_design(), GradientRequest(), settings, pair=False)


@pytest.mark.parametrize("entrance", ["zone_limits", "plan_search", "request_depth"])
def test_an_all_constant_impedance_room_search_backing_has_no_known_depth(entrance: str) -> None:
    """5-07：六面整面固定阻抗折成數字後，分區頁與開跑仍要認得背材沒有厚度。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.gui.gradient_plan import GradientRequest, PlanRefused, plan_search
    from aosr.gui.zone_limits import zone_limits
    from aosr.reporting.scheme import Scheme
    from tests.engine._surface_zone_cases import zone_document

    scheme = Scheme.model_validate(zone_document() | {"scheme_id": "room109"})
    assert scheme.scene.surface_zones_by_wall is None
    assert scheme.scene.impedance_pa_s_per_m_by_wall is not None
    design = _search_design()
    if entrance == "zone_limits":
        result = zone_limits(scheme.model_dump(mode="json"), design.model_dump(mode="json"))
        lines = cast(dict[str, dict[str, list[dict[str, str]]]], result["zones"]).get("x0", {}).get("whole_wall", [])
        assert [line["code"] for line in lines if line["level"] == "red"] == ["depth_unknown"], lines
    else:
        request = GradientRequest()
        if entrance == "request_depth":
            item = design.zones["x0"]["whole_wall"].model_copy(update={"max_depth_m": None})
            design = design.model_copy(update={"zones": {"x0": {"whole_wall": item}}})
            request = GradientRequest(max_depths={"x0": {"whole_wall": 0.08}})
        settings = load_material_gradient_settings(config_path("material_gradient.toml"))
        refusal = None
        try:
            plan_search(scheme, design, request, settings, pair=False)
        except PlanRefused as error:
            refusal = error
        assert refusal is not None, "固定阻抗背材沒有厚度，開跑卻把整個上限留給前層"


def test_a_folded_room_that_fails_its_own_checks_is_refused_in_plain_words() -> None:
    """六面數字還原失敗應說這份方案的原因，不能冒充原方案問題或漏出另一種例外。"""
    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.gui.gradient_plan import GradientRequest, PlanRefused, plan_search
    from aosr.reporting.scheme import Scheme
    from tests.engine._surface_zone_cases import OLD, zone_document

    document = Scheme.model_validate(zone_document() | {"scheme_id": "room109"}).model_dump(mode="json")
    scene = cast(dict[str, object], document["scene"])
    scene["scattering_by_wall"] = dict.fromkeys(cast(dict[str, float], scene[OLD]), 0.2) | {"x0": 1.2}
    scheme = Scheme.model_validate(document)
    assert scheme.scene.surface_zones_by_wall is None
    assert scheme.scene.impedance_pa_s_per_m_by_wall is not None
    design = _search_design()
    assert design.original_scheme_id is None
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))

    refusal = None
    try:
        plan_search(scheme, design, GradientRequest(), settings, pair=False)
    except ValueError as error:
        refusal = error

    assert isinstance(refusal, PlanRefused), str(refusal)
    assert "原方案" not in str(refusal)
    assert str(refusal).startswith("這份方案的牆面材料還原不出來：")
    assert "scene.scattering_by_wall.x0" in str(refusal)
    assert "必須落在 [0,1]（散射係數）" in str(refusal)


def test_a_layered_backing_still_counts_its_depth() -> None:
    vpr_id, = FITTED_VPR_IDS
    entry, = [item for item in builtin_entries() if item.id == vpr_id]
    material = fixed_surface(entry)
    assert material is not None and not catalog_stand_in(material)
    cap = front_cap(_design(vpr_id, 0.25), "x0", "whole_wall", material)
    assert cap is not None and cap.backing_m > 0.05 and abs(cap.value_m + cap.backing_m - 0.25) < 1e-12
