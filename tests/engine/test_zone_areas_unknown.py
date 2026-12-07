"""切角房的殼算不出來時，未知面積不能冒充框面積或被拿去配對。"""
from __future__ import annotations

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.gui import zone_areas as area_module
from aosr.gui.build_list import build_list
from aosr.gui.room_words import treated_words
from aosr.gui.zone_areas import draft_zone_areas, zone_areas
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import zone_limit_routes
from aosr.gui.zone_result import derive_baseline, zone_rows
from aosr.gui.zone_symmetry import pair_zones
from aosr.reporting.scheme import Scheme
from tests.engine._zone_result_cases import design_scheme
from tests.engine._zone_symmetry_room import FRONT_PAIR, searching, symmetry_document
from tests.engine.test_zone_result_corner_baseline import _planned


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
