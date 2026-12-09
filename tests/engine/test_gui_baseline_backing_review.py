"""#1141 修補審查一輪補的幾格（Astra 補審第十二批 #1141 r1-1／r2-A 的延伸）。

- 切角房的斜牆被第三階段寫死成當下側牆的材料：側牆背後換過，寫死的就是新換的那一面，沒指原方案時基準要跟側牆一起換回
  設計設定記的換之前那一面，不然斜牆算成沒動。
- 開跑前那一句「准用清單有固定材料」只講搜尋真的會跑的固定目標：被家族涵蓋或放不進上限的（計畫已拿掉）、背後記了
  換之前那一面的區（基準推得回來）、固定材料就是那一區現在的牆、方案沒有分區，都不講。
數字是考卷自填的，不是哪一種真材料。
"""
from __future__ import annotations

import pytest

from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.gui.zone_result import BaselineRefused, baseline_warning, candidate_unseen, derive_baseline, replaced_unseen
from aosr.materials.construction_models import ConstantImpedance
from aosr.materials.library import FixedEntry, builtin_entries
from aosr.reporting.scheme import Scheme
from tests.engine._zone_result_cases import lab_entry, original_x0
from tests.engine._zoned_report_cases import small_scheme, split_x0, with_x0
from tests.engine.test_zone_result_corner_baseline import _constant, _corner, _planned

OLD, NEW = 2100.0, 480.0
CANDIDATE = next(entry for entry in builtin_entries() if isinstance(entry, FixedEntry) and entry.id == "glass_wool_24k_50mm")
LIBRARY = builtin_entries()


@pytest.mark.parametrize("field", ["replaced_entry", "picked_entry"])
@pytest.mark.parametrize("library_state", ["deleted", "changed", "present"])
def test_a_replaced_entry_that_was_deleted_is_still_reported(field: str, library_state: str) -> None:
    panel = lab_entry().model_copy(update={"id": "my_panel"})
    a, b = split_x0(panel.surface_material(), original_x0())
    scheme = with_x0((a.model_copy(update={"id": "z1"}), b))
    setting = ZoneDesign.model_validate({"mode": "fixed", field: "my_panel"})
    settings = DesignSettings(scheme_id=scheme.scheme_id, zones={"x0": {"z1": setting}})
    library = () if library_state == "deleted" else (panel.model_copy(update={"material": original_x0()})
                                                     if library_state == "changed" else panel,)
    reported = tuple(row for row in replaced_unseen(scheme, settings, library) if "前牆 z1「" in row)
    assert len(reported) == 1, reported
    assert "my_panel" in reported[0] or panel.label in reported[0]
    pointed = settings.model_copy(update={"original_scheme_id": "original"})
    assert replaced_unseen(scheme, pointed, library) == ()
    assert replaced_unseen(scheme, None, ()) == ()


def _side_swapped() -> Scheme:
    """back_left 切角、斜牆寫死成 480；它那一側的側牆 y0（整面一區）背後已經換成 480。"""
    document = _planned("design", {"back_left": _corner(_constant(NEW))}).model_dump(mode="json")
    document["scene"]["surface_zones_by_wall"]["y0"][0]["material"] = _constant(NEW)
    return Scheme.model_validate(document)


def _backed(wall: str, zone: str) -> DesignSettings:
    item = ZoneDesign.model_validate({"mode": "search", "backing_entry": "brick_painted", "backing_wall": _constant(OLD)})
    # 此案例是第三階段自動寫死的角，並非 01 自選（#1750 審查第 1 條）。
    return DesignSettings(scheme_id="design", zones={wall: {zone: item}}, picked_corners=())


def test_a_pinned_slanted_wall_follows_its_side_wall_back_to_the_wall_before_the_swap() -> None:
    baseline = derive_baseline(_side_swapped(), settings=_backed("y0", "whole_wall"))
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].material == ConstantImpedance(impedance_pa_s_m=OLD)
    side = next(row for row in baseline.zones if row.wall == "y0")
    assert side.baseline == ConstantImpedance(impedance_pa_s_m=OLD) and baseline.corner_changed


def test_a_pinned_slanted_wall_that_is_not_the_side_walls_material_is_left_alone() -> None:
    """對照：斜牆寫死的不是側牆現在那一面（使用者另外指定的）、或側牆沒記換之前那一面，都照舊。"""
    document = _side_swapped().model_dump(mode="json")
    document["scene"]["plan"]["corner_materials"]["back_left"]["material"] = _constant(900.0)
    other = Scheme.model_validate(document)
    for scheme, settings in ((other, _backed("y0", "whole_wall")), (_side_swapped(), None)):
        plan = derive_baseline(scheme, settings=settings).scheme.scene.plan
        assert plan is not None and plan.corner_materials is not None
        assert plan.corner_materials["back_left"].material != ConstantImpedance(impedance_pa_s_m=OLD)


def test_a_side_wall_whose_wall_before_the_swap_is_a_measured_table_restores_the_corner() -> None:
    """原 #1445 斜牆不收實測表時此處會丟 BaselineRefused；#1446 第 1 條已解鎖斜牆使用實測表，
    換之前那一面是材料庫上漆磚牆（MeasuredImpedance）時，基準應跟著側牆一起還原斜牆與側牆為該實測表。"""
    brick = next(entry for entry in LIBRARY if isinstance(entry, FixedEntry) and entry.id == "brick_painted")
    expected = brick.surface_material()
    item = ZoneDesign.model_validate({"mode": "search", "backing_entry": "brick_painted",
                                      "backing_wall": expected.model_dump(mode="json")})
    settings = DesignSettings(scheme_id="design", zones={"y0": {"whole_wall": item}}, picked_corners=())
    baseline = derive_baseline(_side_swapped(), settings=settings)
    plan = baseline.scheme.scene.plan
    assert plan is not None and plan.corner_materials is not None
    assert plan.corner_materials["back_left"].material == expected
    side = next(row for row in baseline.zones if row.wall == "y0")
    assert side.baseline == expected and baseline.corner_changed
    assert replaced_unseen(_side_swapped(), settings, LIBRARY) == ()  # 第三階段頁那一句不跟著壞


def _search(allowed: tuple[str, ...], **extra: object) -> DesignSettings:
    a = ZoneDesign.model_validate({"mode": "search", "allowed": list(allowed), **extra})
    return DesignSettings(scheme_id="plain", zones={"x0": {"a": a, "b": ZoneDesign(mode="fixed")}})


def test_the_fixed_candidate_warning_only_names_targets_the_run_will_really_try() -> None:
    scheme = with_x0(split_x0(original_x0(), original_x0()))
    design = _search(("none", CANDIDATE.id))
    assert candidate_unseen(scheme, design, LIBRARY, planned={"x0@a": ("none", f"fixed:{CANDIDATE.id}")}) != ()
    # 計畫把它拿掉了（被家族涵蓋或放不進上限）、或已經存成方案（計畫給空的）：不講。
    for planned in ({"x0@a": ("none", "glass_wool_24k")}, {}):
        assert candidate_unseen(scheme, design, LIBRARY, planned=planned) == ()
        assert baseline_warning(scheme, design, rigid=False, library=LIBRARY, planned=planned) is None
    # 背後記了換之前那一面：基準推得回來。
    backed = _search(("none", CANDIDATE.id), backing_entry="brick_painted", backing_wall=_constant(OLD))
    assert candidate_unseen(scheme, backed, LIBRARY) == ()


def test_a_candidate_equal_to_the_current_wall_or_an_unzoned_scheme_stays_quiet() -> None:
    wall = CANDIDATE.surface_material()
    scheme = with_x0(split_x0(wall, original_x0()))
    assert candidate_unseen(scheme, _search(("none", CANDIDATE.id)), LIBRARY) == ()
    six_numbers = small_scheme(zoned=False)
    assert six_numbers.scene.surface_zones_by_wall is None
    assert candidate_unseen(six_numbers, _search(("none", CANDIDATE.id)), LIBRARY) == ()
