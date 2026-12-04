"""准用清單裡有材料庫找不到的代號（逐塊審主線第五步 agy 5B-04）：那一筆標紅，其餘合法的照常判深度。

修前 ``zone_targets`` 碰到一個不認識的代號整區回 None，深度上限、收窄範圍放不下、超深候選排除全部跳過，分區頁綠燈，
到開跑才被拒。房間是左右對稱考卷那間自編房（``_zone_symmetry_room``），前牆切兩塊，a 那一塊交給搜尋。
"""
from __future__ import annotations

from typing import cast

import pytest

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets, plan_search
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import CandidateSelection, effective_candidates, zone_limits
from aosr.reporting.scheme import Scheme
from tests.engine._zone_symmetry_room import FRONT_PAIR, NAME, symmetry_document

SETTINGS = load_material_gradient_settings(config_path("material_gradient.toml"))
TARGETS = library_depth_targets(SETTINGS, ())
GONE = "deleted_custom_material"
WOOL = "glass_wool_48k"


def _design(allowed: list[str], **fields: object) -> dict[str, object]:
    return {"schema_version": "aosr.zone_design.v1", "scheme_id": NAME, "left_right_symmetry": "off",
            "zones": {"x0": {"a": {"mode": "search", "allowed": allowed, **fields}}}}


def _limits(allowed: list[str], **fields: object) -> dict[str, object]:
    return zone_limits(symmetry_document({"x0": FRONT_PAIR}), _design(allowed, **fields), depth_targets=lambda: TARGETS)


def _texts(result: dict[str, object]) -> list[str]:
    zones = cast(dict[str, dict[str, list[dict[str, str]]]], result["zones"])
    return [item["text"] for item in zones.get("x0", {}).get("a", []) if item["level"] == "red"]


def test_an_unknown_code_in_the_list_is_red_and_named() -> None:
    result = _limits([WOOL, GONE, "none"])
    texts = _texts(result)
    assert any(GONE in text and "找不到" in text for text in texts), texts
    assert cast(int, result["red"]) >= 1


def test_the_other_candidates_are_still_judged_against_the_depth() -> None:
    """上限 1 毫米、清單裡有一筆找不到的：棉那一組照樣判「放不下」，不因為那一筆整區跳過。"""
    with_gone = _texts(_limits([WOOL, GONE, "none"], max_depth_m=0.001))
    without = _texts(_limits([WOOL, "none"], max_depth_m=0.001))
    assert without, "對照組：不含那一筆時 1 毫米本來就要紅"
    assert all(text in with_gone for text in without), (with_gone, without)


def test_the_plan_refuses_with_the_same_sentence() -> None:
    scheme = Scheme.model_validate(symmetry_document({"x0": FRONT_PAIR}))
    design = DesignSettings.model_validate(_design([WOOL, GONE, "none"]))
    with pytest.raises(PlanRefused, match=f"「{GONE}」材料庫裡找不到"):
        plan_search(scheme, design, GradientRequest(), SETTINGS, frozenset(TARGETS.fixed), depth_targets=TARGETS)


def test_effective_candidates_still_drop_what_does_not_fit() -> None:
    """超深候選排除照常：找不到的那一筆留在清單（紅字擋著開跑），放不下的固定成品照樣拿掉。"""
    deep = next(key for key, material in TARGETS.fixed.items() if key != WOOL)
    selection = CandidateSelection(allowed=(WOOL, deep, GONE, "none"), cap=0.001)
    kept = effective_candidates(selection, TARGETS).allowed
    assert deep not in kept and GONE in kept
