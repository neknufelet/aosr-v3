"""切角房的殼算不出來時，未知面積不能冒充框面積或被拿去配對。"""
from __future__ import annotations

from typing import cast

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gui import build_list as build_list_module
from aosr.gui import zone_areas as area_module
from aosr.gui.build_list import _clipped_polygon, build_list
from aosr.gui.gradient_plan import GradientRequest, PlanRefused, library_depth_targets, plan_search
from aosr.gui.reference_only import scheme_walls
from aosr.gui.room_words import treated_words
from aosr.gui.wall_words import wall_words
from aosr.gui.zone_areas import draft_zone_areas, zone_areas
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_limits import zone_limit_routes, zone_limits
from aosr.gui.zone_result import Baseline, BaselineZone, derive_baseline, zone_rows
from aosr.gui.zone_symmetry import pair_zones
from aosr.materials.construction_models import Assembly
from aosr.geometry.report_plan import RoomPlan
from aosr.scoring.scheme import Scheme
from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine._zone_result_cases import design_scheme, mounted, original_x0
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


def test_clipped_polygon_rejects_degenerate_u_or_v_bounds() -> None:
    """退化區間（u1<=u0 或 v1<=v0）在長方形與切角房都應回傳空多邊形 ()，不可回退畫出退化四點假牆。"""
    rect = design_scheme()
    cut = _planned("degenerate-uv", None, base=rect)
    assert _clipped_polygon(cut, "x0", (0.0, 1.0), (1.0, 1.0)) == ()
    assert _clipped_polygon(cut, "x0", (0.5, 0.5), (0.0, 1.0)) == ()
    assert _clipped_polygon(rect, "x0", (1.0, 1.0), (0.0, 1.5)) == ()


def test_derive_baseline_propagates_unknown_area_to_build_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """經由真實 derive_baseline 流程讓 _plan_areas 失敗（驗證實際呼叫次數 > 0），確認 area_known=False 傳進 build_list。"""
    calls = 0

    def _counting_unreadable(scheme: Scheme) -> dict[tuple[str, str], float]:
        nonlocal calls
        calls += 1
        raise ValueError("考卷刻意讓殼建不起來")

    monkeypatch.setattr(area_module, "_plan_areas", _counting_unreadable)
    scheme = _planned("derive-unknown", None, base=design_scheme())
    baseline = derive_baseline(scheme)
    assert calls > 0
    assert all(not zone.area_known for zone in baseline.zones)
    built = build_list(baseline, scheme, ())
    assert built is not None and built.rows
    assert {row.area_text for row in built.rows} == {"面積算不出來"}
    assert "面積算不出來" in built.lead_text

    # 前牆實際只剩 y=0.6..1.4，而 y=0..0.4 的區被切角裁空且 area_known=False：polygon_m 應為 ()（不回退畫假牆）。
    doc = scheme.model_dump(mode="json")
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    cut = {"along_end_m": 0.6, "along_side_m": 0.6}
    doc["scene"]["plan"] = {
        "front_wall": "x0",
        "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": cut, "front_right": cut, "back_left": none, "back_right": none,
    }
    doc["scene"]["surface_zones_by_wall"]["x0"] = [
        {"area": "rectangle", "id": "a", "u_m": [0.0, 0.4], "v_m": [0.0, 1.5],
         "material": mounted(original_x0()).model_dump(mode="json")},
        {"area": "rectangle", "id": "b", "u_m": [0.4, 2.0], "v_m": [0.0, 1.5],
         "material": original_x0().model_dump(mode="json")},
    ]
    front_cut = Scheme.model_validate(doc)
    calls_before = calls
    front_baseline = derive_baseline(front_cut)
    assert calls > calls_before
    front_built = build_list(front_baseline, front_cut, ())
    assert front_built is not None and len(front_built.rows) == 1
    assert front_built.rows[0].patches[0].polygon_m == ()


def test_plan_limits_value_error_is_not_swallowed_by_clipped_polygon(monkeypatch: pytest.MonkeyPatch) -> None:
    """plan_limits() 拋出設定 ValueError 時不可被 _clipped_polygon 靜默吞掉。"""
    def _broken_limits() -> object:
        raise ValueError("plan_limits 設定檔無效")

    monkeypatch.setattr(build_list_module, "plan_limits", _broken_limits)
    cut = _planned("broken-limits", None, base=design_scheme())
    with pytest.raises(ValueError, match="plan_limits 設定檔無效"):
        _clipped_polygon(cut, "x0", (0.0, 1.0), (0.0, 1.5))


def test_build_list_handles_unknown_area_with_polygon_m(monkeypatch: pytest.MonkeyPatch) -> None:
    """area_known=False 時，2D 幾何可算與不可算下的 polygon_m 行為（不可算時回 () 而不畫假牆）。"""
    monkeypatch.setattr(area_module, "_plan_areas", _unreadable_shell)
    cut_scheme = _planned("cut-unknown", None, base=design_scheme())
    cut_baseline = Baseline(
        cut_scheme,
        (
            BaselineZone("y0", "clipped", (2.45, 3.0), (0.0, 1.5), mounted(original_x0()), original_x0(),
                         "unwrapped", area_m2=0.0, area_known=False),
            BaselineZone("y0", "partial", (2.0, 3.0), (0.0, 1.5), mounted(original_x0()), original_x0(),
                         "unwrapped", area_m2=0.0, area_known=False),
            BaselineZone("floor", "whole_wall", (0.0, 3.0), (0.0, 2.0), mounted(original_x0()), original_x0(),
                         "unwrapped", area_m2=0.0, area_known=False),
        ),
        None,
    )
    built_cut = build_list(cut_baseline, cut_scheme, ())
    assert built_cut is not None and len(built_cut.rows) == 1
    assert built_cut.rows[0].area_text == "面積算不出來"
    assert "面積算不出來" in built_cut.lead_text
    patches = built_cut.rows[0].patches
    assert len(patches) == 3
    assert patches[0].polygon_m == ()
    partial_poly = patches[1].polygon_m
    assert partial_poly is not None and len(partial_poly) == 4
    assert {(round(p[0], 3), round(p[1], 3)) for p in partial_poly} == {(2.0, 0.0), (2.4, 0.0)}
    floor_poly = patches[2].polygon_m
    assert floor_poly is not None and len(floor_poly) == 5

    def _broken_plan_walls(self: RoomPlan, room: object) -> object:
        raise ValueError("幾何邊線算不出")

    monkeypatch.setattr(RoomPlan, "plan_walls", _broken_plan_walls)
    bad_baseline = Baseline(
        cut_scheme,
        (BaselineZone("x0", "a", (0.0, 2.0 / 3.0), (0.0, 1.5), mounted(original_x0()), original_x0(),
                      "unwrapped", area_m2=0.0, area_known=False),),
        None,
    )
    built_bad = build_list(bad_baseline, cut_scheme, ())
    assert built_bad is not None and len(built_bad.rows) == 1
    assert built_bad.rows[0].area_text == "面積算不出來"
    assert "面積算不出來" in built_bad.lead_text
    assert built_bad.rows[0].patches[0].polygon_m == ()
    assert built_bad.model_dump(mode="json")["rows"][0]["patches"][0]["polygon_m"] == []
