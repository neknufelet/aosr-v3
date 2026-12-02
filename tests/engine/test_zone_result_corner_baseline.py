"""切角房的原牆基準要把斜牆也換回原方案的（Astra 補審第十二批 #1096 第 7 條）。

修前基準沿用設計那一份的平面：原方案斜牆 2100、設計改成 480，基準的斜牆還是 480，判成「每一區都跟原牆一樣」。
數字是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.gui.zone_result import Baseline, BaselineRefused, derive_baseline, original_walls
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.scattering import MaterialScattering
from aosr.reporting.scheme import RoomPlan, Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._zone_result_cases import mounted, original_x0
from tests.engine._zoned_report_cases import small_scheme

CAPABILITIES = load_capabilities(config_path("capabilities.toml"))
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
CUT = {"along_end_m": 0.6, "along_side_m": 0.6}
S = MaterialScattering(value=0.4, source="考卷自填")


def _corner(material: object, scattering: MaterialScattering | None = None) -> dict[str, object]:
    document: dict[str, object] = {"material": material}
    if scattering is not None:
        document["scattering"] = scattering.model_dump(mode="json")
    return document


def _planned(scheme_id: str, corners: dict[str, dict[str, object]] | None, *, back_left: dict[str, float] = CUT,
             base: Scheme | None = None) -> Scheme:
    plan = RoomPlan.model_validate({
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": back_left, "back_right": NO_CUT,
        "corner_materials": corners})
    document = (base or small_scheme(zoned=True)).model_dump(mode="json")
    document["scene"]["plan"] = plan.model_dump(mode="json")
    return Scheme.model_validate(document | {"scheme_id": scheme_id})


def _constant(value: float) -> dict[str, object]:
    return ConstantImpedance(impedance_pa_s_m=value).model_dump(mode="json")


def _pointed(design: Scheme, original: Scheme) -> Baseline:
    return derive_baseline(design, original_walls(original, design, capabilities=CAPABILITIES, directivity=DIRECTIVITY))


def test_the_baseline_takes_the_slanted_wall_from_the_original_scheme() -> None:
    """抓基準沿用設計的斜牆：只改了斜牆（2100→480），基準要換回 2100、算動過。"""
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))})
    design = _planned("design", {"back_left": _corner(_constant(480.0))})
    baseline = _pointed(design, original)
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=2100.0)
    assert baseline.changed


def test_only_the_slanted_walls_scattering_differing_still_counts_as_changed() -> None:
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))})
    design = _planned("design", {"back_left": _corner(_constant(2100.0), S)})
    baseline = _pointed(design, original)
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].scattering is None and baseline.changed
    assert not _pointed(original, original).changed


def test_a_different_plan_is_refused_by_name() -> None:
    """平面（推牆、切角）對不上就不比：斜牆對不到原方案哪一面。"""
    original = _planned("orig", {"back_left": _corner(_constant(2100.0))}, back_left={"along_end_m": 0.7, "along_side_m": 0.7})
    design = _planned("design", {"back_left": _corner(_constant(480.0))})
    with pytest.raises(BaselineRefused, match="平面"):
        _pointed(design, original)
    with pytest.raises(BaselineRefused, match="平面"):
        _pointed(design, small_scheme(zoned=True))


def test_without_an_original_a_mounted_slanted_wall_is_unwrapped_like_the_zones() -> None:
    """沒指原方案：斜牆是貼在原牆上的構造就拆回原牆（散射不帶，同逐區）；不是構造就照舊。"""
    wall = original_x0()
    design = _planned("design", {"back_left": _corner(mounted(wall).model_dump(mode="json"), S)})
    plan = derive_baseline(design).scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].material == wall and plan.corner_materials["back_left"].scattering is None
    assert derive_baseline(design).changed
    kept = _planned("design", {"back_left": _corner(_constant(480.0))})
    assert not derive_baseline(kept).changed
