"""H7 第四輪總考卷：「長方形 R」與「R 加上沒切角＋挑了斜牆材料的全零平面 Z」在每個入口都一樣。"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import cast

import pytest

from aosr.config import fem_reduced
from aosr.config.capabilities import load_capabilities
from aosr.config.paths import config_path
from aosr.config.precision_contracts import default_precision_contracts_path
from aosr.gradient.surrogate_build import build_settings
from aosr.gui import reference_only, surrogate_builds, surrogate_slots, zone_areas
from aosr.gui.gradient_jobs import GradientJobs
from aosr.gui.surrogate_builds import SurrogateBuilds, SurrogateRequest
from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
from aosr.physics import report_io
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.search import report_comparison, stage_one_post_check
from aosr.search.run import CandidateJob, SearchStatus
from aosr.search.stage_one_refine_record import StageOneRefineStatus, read_stage_one_refined_result
from aosr.search.store import SearchStore
from tests.engine._bonded_backing_cases import BONDED_VPR
from tests.engine._directivity import DIRECTIVITY
from tests.engine._material_gradient_zones_case import scheme as zoned_scheme
from tests.engine._search_run_cases import make_store
from tests.engine._stage_one_post_check_cases import prepared
from tests.engine.test_gui_gradient_jobs import FakeLauncher
from tests.engine.test_gui_surrogate_builds import NAME
from tests.engine.test_search_report import _ResultCompute

BASE_MAT: dict[str, object] = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
ZERO_SIDE: dict[str, float] = {"front_inset_m": 0.0, "back_inset_m": 0.0}
ZERO_CORNER: dict[str, float] = {"along_end_m": 0.0, "along_side_m": 0.0}


def _zero_plan_with_pick(front_wall: str, corner_material: dict[str, object]) -> dict[str, object]:
    """全零平面（沒切角、沒內推）加上先挑好的前左斜牆材料。"""
    return {
        "front_wall": front_wall,
        "left": dict(ZERO_SIDE),
        "right": dict(ZERO_SIDE),
        "front_left": dict(ZERO_CORNER),
        "front_right": dict(ZERO_CORNER),
        "back_left": dict(ZERO_CORNER),
        "back_right": dict(ZERO_CORNER),
        "corner_materials": {"front_left": {"material": corner_material}},
    }


def _pair_rect_and_zero(
    corner_material: dict[str, object] | None = None,
) -> tuple[Scheme, Scheme]:
    """同一份帶矩形分區的長方形方案 R，與 R 加上全零平面＋挑了斜牆材料的 Z。"""
    rect = zoned_scheme()
    assert rect.scene.plan is None
    doc = rect.model_dump(mode="json")
    doc["scene"]["plan"] = _zero_plan_with_pick("x0", corner_material or BONDED_VPR)
    zero = Scheme.model_validate(doc)
    assert zero.scene.plan is not None and zero.scene.plan.corner_materials is not None
    return rect, zero


def _preview_defaults(root: Path, case: Scheme) -> dict[str, object]:
    data_dir = root / "data"
    (data_dir / "schemes").mkdir(parents=True)
    (data_dir / "designs").mkdir()
    (data_dir / "schemes" / f"{NAME}.json").write_text(case.model_dump_json(), encoding="utf-8")
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones={"x0": {"right": ZoneDesign(mode="search")}}), case)
    jobs = GradientJobs(
        data_dir,
        launcher=FakeLauncher(),
        engine_commit="c" * 40,
        capabilities=config_path("capabilities.toml"),
        scheme_lock=threading.RLock(),
    )
    view = SurrogateBuilds(jobs).preview(NAME, SurrogateRequest())
    return cast(dict[str, object], view["defaults"])


def _baseline_result(store: SearchStore) -> None:
    compute = _ResultCompute(store)
    tuple(compute((CandidateJob(None, store.project, store.baseline_path),), 1))


def _read_result(path: Path) -> SchemeResult | None:
    return SchemeResult.model_validate_json(path.read_bytes()) if path.exists() else None


def test_scene_fingerprint_matches_rectangle() -> None:
    """1. 場景指紋（report_io.scene_fingerprint）：R 與 Z 逐字相同。"""
    rect, zero = _pair_rect_and_zero()
    capabilities = load_capabilities(config_path("capabilities.toml"))
    _, rect_docs = checked_scheme_inputs(rect, capabilities=capabilities, directivity=DIRECTIVITY)
    _, zero_docs = checked_scheme_inputs(zero, capabilities=capabilities, directivity=DIRECTIVITY)
    assert set(rect_docs) == set(zero_docs)
    for pair_id in rect_docs:
        assert report_io.scene_fingerprint(zero_docs[pair_id][1]) == report_io.scene_fingerprint(rect_docs[pair_id][1])


def test_surrogate_slot_matches_rectangle() -> None:
    """2. 替身格子代號（surrogate_slots）：R 與 Z 完全相同。"""
    rect, zero = _pair_rect_and_zero()
    assert surrogate_slots.slot_document(zero) == surrogate_slots.slot_document(rect)
    assert surrogate_slots.slot_key(zero) == surrogate_slots.slot_key(rect)


def test_reduced_model_settings_match_rectangle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """3. 降階模型設定（surrogate_build.build_settings 與 surrogate_builds.preview）：R 與 Z 的 plan_room 判斷皆為 False。"""
    rect, zero = _pair_rect_and_zero()
    real_load = fem_reduced.load_reduced_model_settings
    seen_build: list[bool] = []
    seen_preview: list[bool] = []

    def record_build(path: Path, *, plan_room: bool = False) -> fem_reduced.ReducedModelSettings:
        seen_build.append(plan_room)
        return real_load(path, plan_room=plan_room)

    def record_preview(path: Path, *, plan_room: bool = False) -> fem_reduced.ReducedModelSettings:
        seen_preview.append(plan_room)
        return real_load(path, plan_room=plan_room)

    monkeypatch.setattr(fem_reduced, "load_reduced_model_settings", record_build)
    monkeypatch.setattr(surrogate_builds, "load_reduced_model_settings", record_preview)

    assert build_settings(zero, max_full_solves=None, stop_residual=None) == build_settings(
        rect, max_full_solves=None, stop_residual=None,
    )
    assert seen_build == [False, False]
    assert _preview_defaults(tmp_path / "zero", zero) == _preview_defaults(tmp_path / "rect", rect)
    assert seen_preview == [False, False]


def test_stage_one_post_check_modal_skip_matches_rectangle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """4. 第一階段入選後檢查模態診斷要不要跳過（stage_one_post_check）：R 與 Z 都不跳過且摘要一致。"""
    store_rect = prepared(tmp_path / "rect", monkeypatch)
    refined_rect = StageOneRefineStatus.model_validate_json((store_rect.path / "stage_one_refine.json").read_bytes())
    seats_rect, schemes_rect = stage_one_post_check._seat_inputs(store_rect, refined_rect)

    store_zero = prepared(tmp_path / "zero", monkeypatch)
    refined_zero = StageOneRefineStatus.model_validate_json((store_zero.path / "stage_one_refine.json").read_bytes())
    real_read = read_stage_one_refined_result
    by_trial: dict[int, Scheme] = {}
    for selected in refined_zero.selection.candidates:
        number = selected.trial_number
        scheme_path = store_zero.scheme_path_for(store_zero.refine_result_path(number))
        item_doc = Scheme.model_validate_json(scheme_path.read_text(encoding="utf-8")).model_dump(mode="json")
        item_doc["scene"]["plan"] = _zero_plan_with_pick(store_zero.settings.layout.front_wall, BASE_MAT)
        zero_item = Scheme.model_validate(item_doc)
        scheme_path.write_text(zero_item.model_dump_json(), encoding="utf-8")
        by_trial[number] = zero_item

    monkeypatch.setattr(
        stage_one_post_check,
        "read_stage_one_refined_result",
        lambda store, number: real_read(store, number).model_copy(update={"scheme": by_trial[number]}),
    )
    seats_zero, schemes_zero = stage_one_post_check._seat_inputs(store_zero, refined_zero)

    assert len(seats_zero) == len(seats_rect) and len(schemes_zero) == len(schemes_rect)
    for rect_seat, zero_seat in zip(seats_rect, seats_zero, strict=True):
        assert zero_seat.state == rect_seat.state
        assert zero_seat.reason_text == rect_seat.reason_text
        assert zero_seat.placement_digest == rect_seat.placement_digest


def test_report_comparison_plan_limits_matches_rectangle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5. 擺位報告界線（report_comparison）：Z 跟 R 一樣不讀平面界線、照長方形算，表逐項相同。"""
    store_rect, _ = make_store(tmp_path / "rect")
    _baseline_result(store_rect)
    store_zero, _ = make_store(
        tmp_path / "zero",
        scene_changes={"plan": _zero_plan_with_pick("x0", BASE_MAT)},
    )
    _baseline_result(store_zero)
    status = SearchStatus(baseline_outcome="scored")

    def forbid_plan_limits(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("全零平面帶斜牆材料應當長方形，不應讀平面界線")

    monkeypatch.setattr(report_comparison, "plan_limits", forbid_plan_limits)
    contracts = default_precision_contracts_path()
    report_rect = report_comparison.placement_report(store_rect, status, (), _read_result, contracts)
    report_zero = report_comparison.placement_report(store_zero, status, (), _read_result, contracts)
    assert report_rect.original is not None
    assert report_zero.original == report_rect.original
    assert report_zero.original_note == report_rect.original_note


def test_reference_only_ignores_uncut_corner_pick() -> None:
    """6. 只能參考提示（reference_only.scheme_walls）：沒切角挑的 VPR 材料不准算進去。"""
    rect, zero = _pair_rect_and_zero(corner_material=BONDED_VPR)
    assert reference_only.scheme_walls(rect) == []
    assert reference_only.scheme_walls(zero) == []


def test_zone_areas_match_rectangle() -> None:
    """7. 分區面積（zone_areas.zone_areas）：R 與 Z 算出的每一區面積相同。"""
    rect, zero = _pair_rect_and_zero()
    assert zone_areas.zone_areas(zero) == zone_areas.zone_areas(rect)



def test_furniture_check_treats_flat_plan_with_picks_as_the_rectangle(monkeypatch: pytest.MonkeyPatch) -> None:
    """H7 sol 審第 3 條：家具驗證也照計算用的有效平面。Z 不准再拿平面幾何多驗一次（浮點邊界上會被平面那一道拒、
    拿掉平面就過）；驗出來跟 R 一樣。"""
    from aosr.geometry.plan_walls import PlanWalls
    from aosr.reporting.furniture_layout import furniture_boxes
    from tests.engine._furniture_cases import cloud_item, document

    rect_doc = document(cloud_item())
    rect = Scheme.model_validate(rect_doc)
    zero_doc = rect.model_dump(mode="json")
    zero_doc["scene"]["plan"] = _zero_plan_with_pick("x0", BASE_MAT)
    zero = Scheme.model_validate(zero_doc)
    expected = furniture_boxes(rect, contact_rel=1e-6)

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("全零平面＋斜牆材料不准走平面幾何那一道")

    monkeypatch.setattr(PlanWalls, "inside_distance", refuse)
    assert furniture_boxes(zero, contact_rel=1e-6) == expected
