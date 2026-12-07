"""切角房的殼算不出來時，未知面積不能冒充框面積或被拿去配對。"""
from __future__ import annotations

from typing import cast

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui import zone_areas as area_module
from aosr.gui.build_list import build_list
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets, plan_search
from aosr.gui.reference_only import scheme_walls
from aosr.gui.room_words import treated_words
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_areas import draft_zone_areas, zone_areas
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import zone_limit_routes, zone_limits
from aosr.gui.zone_result import derive_baseline, zone_rows
from aosr.gui.zone_symmetry import pair_zones
from aosr.materials.construction_models import Assembly
from aosr.reporting.scheme import Scheme
from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine._zone_result_cases import design_scheme, original_x0
from tests.engine._zone_symmetry_room import FRONT_PAIR, searching, symmetry_document
from tests.engine._zoned_report_cases import split_x0, with_x0
from tests.engine.test_zone_result_corner_baseline import _planned, _pointed


def _unreadable_shell(scheme: Scheme) -> dict[tuple[str, str], float]:
    raise ValueError("考卷刻意讓殼建不起來")


def test_a_failed_plan_area_is_reported_as_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    scheme = _planned("design", None)
    areas = zone_areas(scheme)
    assert not getattr(areas, "known", True), areas


def test_unknown_plan_areas_do_not_bind_a_symmetric_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    scheme = _planned("sym-sample", None, base=Scheme.model_validate(symmetry_document({"x0": FRONT_PAIR})))
    design = DesignSettings.model_validate(searching({"x0": ["a", "b"]}))
    result = pair_zones(scheme, design, lambda first, second: None)
    assert result.pairs == ()
    assert any("面積算不出來" in missed.reason for missed in result.missed)


def test_unknown_areas_are_written_in_plain_words(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    scheme = _planned("design", None, base=design_scheme())
    baseline = derive_baseline(scheme)
    assert {row.area for row in zone_rows(baseline, None, scheme)} == {"面積算不出來"}
    assert draft_zone_areas(scheme.model_dump(mode="json"))["x0"]["a"] is None
    assert "面積算不出來" in treated_words(scheme)
    built = build_list(baseline, scheme, ())
    assert built is not None and built.rows
    assert {row.area_text for row in built.rows} == {"面積算不出來"}
    assert "面積算不出來" in built.lead_text


def test_a_rectangular_room_does_not_need_plan_areas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    assert zone_areas(design_scheme())[("x0", "a")] == pytest.approx(1.0)


def test_the_zone_page_receives_unknown_area_from_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    scheme = _planned("design", None)
    app = Starlette(routes=zone_limit_routes(None))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/zone-limits", json={"scheme": scheme.model_dump(mode="json"), "design": None})
    assert response.status_code == 200, response.text
    assert response.json()["areas"]["x0"]["a"] is None, response.json()


def test_unknown_area_zone_is_still_checked_by_limits_and_search_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """算不出面積的區照常做分區頁限制檢查與開跑檢查，不丟 TypeError 也不當成面積 0 略過。"""
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    scheme = _planned("design", None)
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    targets = library_depth_targets(settings, [])
    design = DesignSettings.model_validate({"scheme_id": "design", "zones": {
        "x0": {"a": {"mode": "search", "allowed": ["none", "gypsum_double_13mm_stud"]}}}})
    limits = zone_limits(scheme.model_dump(mode="json"), design.model_dump(mode="json"), None, lambda: targets)
    refusals = cast(list[str], limits["refusals"])
    assert any("型錄表面" in text for text in refusals), limits
    with pytest.raises(PlanRefused, match="型錄表面"):
        plan_search(scheme, design, GradientRequest(), settings, frozenset(targets.fixed), depth_targets=targets, pair=False)


def test_unknown_area_zone_still_compares_against_original_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    """有原方案時，算不出面積的區照樣跟原方案比，不能被當成面積 0 默默略過。"""
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    original = _planned("orig", None)
    design = _planned("design", None, base=design_scheme())
    baseline = _pointed(design, original)
    zone_a = next(row for row in baseline.zones if (row.wall, row.zone_id) == ("x0", "a"))
    assert zone_a.source == "original_scheme"
    assert not zone_a.area_known
    assert all(row.source == "original_scheme" for row in baseline.zones)


def test_unknown_area_vpr_zone_is_still_marked_reference_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """算不出面積的區若貼了鋼板直接貼在棉上的構造，提醒照樣列出那一面。"""
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    base = with_x0(split_x0(Assembly.model_validate(BONDED_VPR), original_x0()))
    scheme = _planned("vpr-unknown", None, base=base)
    assert scheme_walls(scheme) == [wall_words(scheme)["x0"]]
