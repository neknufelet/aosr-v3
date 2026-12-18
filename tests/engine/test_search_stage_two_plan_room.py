"""第二階段搜擺位收非長方形房間（票 #1403 第四刀 c）：房型固定，照專案平面擺喇叭與座位、每個候選走房間殼那一路。

只替換有限元素（替身照外框算、乘面積比）與聲源模型控制組；擺位、方案、報表、評估、排名與帳本走真的。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.frequency_axis import LowFrequencyAxis, low_frequency_axis_frequencies
from aosr.geometry.plan_walls import PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.physics import three_lane_report_plan
from aosr.physics.report_plan import plan_limits
from aosr.reporting.pipeline import run_scheme
from aosr.reporting.result import SchemeResult, save_result
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.search.standards_check import _listener_walls, _measurements, _nearest
from aosr.search.store import SearchIdentity, SearchStore
from aosr.search.run import SearchStatus
from tests.engine._directivity import DIRECTIVITY
from tests.engine._scoring_source_model_control import STAND_INS
from tests.engine._search_run_cases import ENGINE, RUN_DATE, make_store, rows
from tests.engine._search_store_cases import reference_project
from tests.engine._source_model_control import fake_fem_energy
from aosr.reporting.validation import furniture_gate

NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
BACK_CUT = {"along_end_m": 0.8, "along_side_m": 0.8}
CUT_PLAN: dict[str, object] = {"front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
            "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
            "front_left": NO_CUT, "front_right": NO_CUT, "back_left": BACK_CUT, "back_right": BACK_CUT}


CUT_AREA_M2 = 6.0 * 4.0 - 2 * 0.5 * 0.8 * 0.8  # 外框 6 × 4 m，後兩角各切 0.8 m
SOFT_CORNER: dict[str, object] = {"back_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}}}


def _energy(area_m2: float, source: Point, receiver: Point, frequencies_hz: tuple[float, ...]) -> tuple[float, ...]:
    """替身能量：控制組能量乘平面面積比（分數才分得出平面），再乘一個跟聲源與座位位置有關的數（分片取值認錯人就對不上）。"""
    weight = (area_m2 / 24.0) * (1.0 + 0.01 * source.x + 0.003 * source.y + 0.002 * receiver.x + 0.001 * receiver.y)
    return tuple(weight * value for value in fake_fem_energy(
        room=Room(6.0, 4.0, 3.0), source=source, receiver=receiver, wall_impedances={}, frequencies_hz=frequencies_hz,
        density_kg_m3=1.2, sound_speed_m_s=343.0))


def _shard_fem(seen: list[dict[str, object]]) -> Callable[..., dict[str, dict[tuple[str, str], tuple[float, ...]]]]:
    """有限元素分片最底下那一支的替身（見 :func:`_energy`）；記下每次收到的平面面積、斜牆阻抗與候選。"""
    def solve(*, plan: PlanWalls, frame: PlanFrame, limits: PlanLimits,
              candidates: Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]],
              wall_impedances: object, frequencies_hz: Sequence[float], density_kg_m3: float, sound_speed_m_s: float,
              frequency_indices: Sequence[int] | None = None, layer_impedances: object = None, zones: object = None,
              zone_impedances: object = None) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
        assert zones is None and zone_impedances is None and wall_impedances
        assert (frame.room.Lx, frame.room.Ly) == (6.0, 4.0)
        area = plan.area_m2(limits)
        seen.append({"area": area, "layers": layer_impedances, "candidates": sorted(candidates)})
        indices = range(len(frequencies_hz)) if frequency_indices is None else frequency_indices
        axis = tuple(frequencies_hz[index] for index in indices)
        return {name: {(speaker, receiver): _energy(area, source, point, axis)
                       for speaker, source in sources.items() for receiver, point in receivers.items()}
                for name, (sources, receivers) in candidates.items()}
    return solve


def _no_direct_fem(**kwargs: object) -> object:
    raise AssertionError("分片注入了能量，單一方案那一路不准自己解有限元素")


@dataclass
class _Run:
    store: SearchStore
    status: SearchStatus
    plan: RoomPlan
    submitted: list[int | None]
    seen: list[dict[str, object]]


def _formal_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan_document: dict[str, object],
                   layout_changes: dict[str, object] | None = None) -> _Run:
    """建第二階段目錄跑一場兩題的搜尋；有限元素走正式的分片（產生、存檔、讀回、注入），只換掉最底下那一支求解。"""
    from aosr.reporting import fem_slices, scheme_cli
    from aosr.reporting.fem_identity import fem_identity
    from aosr.search.run import CandidateJob, ComputedCandidate, start_search

    store, registry = make_store(tmp_path, budget=2, batch=1, layout_changes=layout_changes, scene_changes={
        "reflection_order_k": 1, "low_frequency_axis": LowFrequencyAxis.SEARCH, "plan": plan_document})
    plan = RoomPlan.model_validate(plan_document)
    assert store.project.scene.plan == plan and store.settings.stage is None
    source = next((Path(__file__).resolve().parents[2] / "src" / "aosr" / "config" / "data").glob("capabilities.*"))
    capabilities_path = tmp_path / "capabilities"
    capabilities_path.write_bytes(source.read_bytes())
    capabilities = load_capabilities(capabilities_path)
    for module, name, stand_in in STAND_INS:
        monkeypatch.setattr(module, name, stand_in)
    seen: list[dict[str, object]] = []
    monkeypatch.setattr(fem_slices, "solve_plan_fem_energies_many", _shard_fem(seen))
    monkeypatch.setattr(three_lane_report_plan, "solve_plan_fem_energies_many", _no_direct_fem)
    identity, fem = store.identity.physics_identity, fem_identity()
    axis = low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH)[0]
    parts = tmp_path / "parts"
    submitted: list[int | None] = []

    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[ComputedCandidate]:
        # 跟正式工作一樣：同一場景的候選一批切分片、存成分片檔、讀回，再注入每一個候選的那一跑。
        groups: dict[str, list[CandidateJob]] = {}
        for job in jobs:
            assert job.scheme.scene.plan == plan
            groups.setdefault(job.scheme.scene.model_dump_json(), []).append(job)
        for group in groups.values():
            shard = fem_slices.solve_slice([job.scheme for job in group], capabilities=capabilities,
                                           furniture_gate=furniture_gate, directivity=DIRECTIVITY, slices=1, slice_index=0,
                                           physics_identity=identity, fem_identity=fem)
            part = parts / f"part-{len(seen)}.json"
            scheme_cli._write_fem_part(shard, part, 0.0)
            shards = scheme_cli._read_fem_parts([part])
            for job in group:
                submitted.append(job.trial_number)
                energies = fem_slices.energies_from_shards(shards, scheme=job.scheme, capabilities=capabilities,
                                                           furniture_gate=furniture_gate, directivity=DIRECTIVITY, physics_identity=identity,
                                                           fem_identity=fem)
                # 每個候選拿到的是照它自己的喇叭與座位位置算的那一份。
                seats = {point.receiver_id: Point(*point.position_m) for point in job.scheme.receiver_set.points}
                assert energies == {(speaker, seat): _energy(CUT_AREA_M2, point, seats[seat], axis)
                                    for speaker, point in job.scheme.speakers.items() for seat in seats}
                result = run_scheme(job.scheme, capabilities=capabilities, directivity=DIRECTIVITY,
                                    quality_targets_path=registry, engine_commit="fixture",
                                    program_fingerprint=ENGINE, physics_identity=identity,
                                    run_date=RUN_DATE, fem_energies=energies)
                save_result(result, job.result_path)
                found = SearchIdentity(result.physics_identity, result.program_fingerprint, result.purpose_settings)
                yield ComputedCandidate(job, result.candidate, result.timings.total_s, found)

    status = start_search(store, compute=compute, probe=lambda: store.identity,
                          registry_path=registry, run_date=RUN_DATE, engine_version=ENGINE)
    return _Run(store, status, plan, submitted, seen)


@pytest.mark.parametrize("corners", [None, SOFT_CORNER], ids=["same-as-side", "own-corner"])
def test_stage_two_search_runs_in_a_cut_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            corners: dict[str, object] | None) -> None:
    """後兩角各切 0.8 m 的房間：原方案與每個候選都帶同一個平面，有限元素走正式的分片（產生、存檔、讀回、注入），
    報表照平面算、帳本照常記分。斜牆自己給材質時（第四刀 c2），候選的分片照斜牆阻抗解。

    抓（#1449、#1453 回頭審）：以前這題自己呼叫 run_scheme、在單一方案那一路換掉有限元素，分片那一路丟錯、
    低頻用完整外框（24 m² 而不是 23.36 m²）照樣全綠；斜牆材質那題只建目錄、一個候選都沒算。
    """
    run = _formal_search(tmp_path, monkeypatch, CUT_PLAN if corners is None else CUT_PLAN | {"corner_materials": corners})
    store, submitted, seen = run.store, run.submitted, run.seen
    assert run.status.baseline_outcome == "scored" and run.status.state == "budget_exhausted"
    assert submitted[0] is None and any(number is not None for number in submitted)
    scored = {row.trial_number for row in rows(store) if row.outcome == "scored"}
    assert scored & {number for number in submitted if number is not None}, "沒有一個候選算完記分"
    # 分片照平面解：面積是切過的 23.36 m²，斜牆自己給材質時每一批（含候選那幾批）都帶它的阻抗。
    assert seen and all(item["area"] == pytest.approx(CUT_AREA_M2, rel=1e-12) for item in seen)
    count = len(low_frequency_axis_frequencies(LowFrequencyAxis.SEARCH)[0])
    expected = None if corners is None else {"back_left": (1200.0,) * count}
    assert all(item["layers"] == expected for item in seen)
    assert any(name != "baseline" for item in seen for name in cast(list[str], item["candidates"]))
    for number in submitted:
        result = SchemeResult.model_validate_json(
            (store.baseline_path if number is None else store.candidate_path(number)).read_bytes())
        assert result.scheme.scene.plan == run.plan and result.pairs
        # 報表照平面算：體積少兩個三角柱（外框 6 × 4 × 3 m）。
        assert all(pair.report.top.room_volume_m3 == pytest.approx(CUT_AREA_M2 * 3.0, rel=1e-12)
                   for pair in result.pairs)


def test_stage_two_search_skips_seats_on_the_ceiling_and_keeps_going(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """耳高 2.9 m、up 測點高 0.1 m：每個候選的 up 測點都貼在 3 m 的天花上。預篩記成不合法（座位出房），
    搜尋照常跑完，不交給求解（#1449 回頭審：以前預篩收下、求解丟錯，整場記成失敗、不合法數零）。"""
    run = _formal_search(tmp_path, monkeypatch, CUT_PLAN, layout_changes={"ear_height_m": 2.9})
    assert run.status.baseline_outcome == "scored" and run.status.state == "budget_exhausted"
    assert run.submitted == [None]
    candidates = [row for row in rows(run.store) if row.trial_number is not None]
    assert candidates and all(row.outcome == "illegal" and row.reason == "seat_outside_room" for row in candidates)


def _with_plan(project: Scheme, plan: dict[str, object]) -> Scheme:
    document = project.model_dump(mode="json")
    document["scene"]["plan"] = plan
    return Scheme.model_validate(document)


def test_standards_checklist_measures_the_plan_walls(tmp_path: Path) -> None:
    """擺位標準表的離牆距離量平面上的牆：零切角跟長方體一樣；左牆推進 0.5 m 就量推進來的那面；前左角切 1 m 量斜牆。"""
    project = reference_project(tmp_path)  # 6 × 4 × 3 m，前牆 x0；左喇叭 (1.0, 1.3, 1.2)，主位 (3.2, 1.9, 1.2)
    box = _measurements(project, "x0", plan_limits=plan_limits())
    flat = _measurements(_with_plan(project, CUT_PLAN | {"back_left": NO_CUT, "back_right": NO_CUT}), "x0",
                         plan_limits=plan_limits())
    assert flat.keys() == box.keys()
    for name, values in box.items():
        assert [(item.label, item.closest_surface) for item in values] == [
            (item.label, item.closest_surface) for item in flat[name]]
        assert [item.value for item in flat[name]] == pytest.approx([item.value for item in values], abs=1e-12)
    pushed = _measurements(_with_plan(project, CUT_PLAN | {"left": {"front_inset_m": 0.5, "back_inset_m": 0.5}}), "x0",
                           plan_limits=plan_limits())
    left = pushed["speaker_walls"][0]
    assert left.closest_surface == "y0" and left.value == pytest.approx(0.8, abs=1e-12)
    assert box["speaker_walls"][0].closest_surface == "x0" and box["speaker_walls"][0].value == pytest.approx(1.0)
    cut = _measurements(_with_plan(project, CUT_PLAN | {"front_left": {"along_end_m": 1.0, "along_side_m": 1.0}}), "x0",
                        plan_limits=plan_limits())
    for name in ("speaker_walls", "speaker_surfaces"):
        nearest = cut[name][0]
        assert nearest.closest_surface == "front_left" and nearest.value == pytest.approx(1.3 / math.sqrt(2.0), abs=1e-12)
    assert cut["listener_walls"][0].closest_surface == box["listener_walls"][0].closest_surface == "y0"


def test_listener_wall_distance_stops_at_the_slanted_wall(tmp_path: Path) -> None:
    """主位那一組不含前牆：前斜牆量到牆段為止，不量到前牆外面的延長線（8 × 10 m、前左角切 1 m、主位貼近前牆）。"""
    plan = RoomPlan.model_validate(CUT_PLAN | {"front_left": {"along_end_m": 1.0, "along_side_m": 1.0},
                                               "back_left": NO_CUT, "back_right": NO_CUT})
    nearest = _nearest(Point(0.8, 5.0, 1.2), Room(8.0, 10.0, 3.0), _listener_walls("x0"), "主位", plan,
                       plan_limits=plan_limits())
    # 斜牆段的端點 (0, 1) 最近：延長線只有 (0.8 + 5 − 1)／√2 ≈ 3.39 m，那一點在前牆外。
    assert nearest.closest_surface == "front_left" and nearest.value == pytest.approx(math.hypot(0.8, 4.0), abs=1e-12)


def test_zero_cut_plan_ties_resolve_to_surface_order(tmp_path: Path) -> None:
    """零切角、零內推的平面跟長方體列同一面最近牆：喇叭離 x0、y0 都 0.9 m，座標轉換把 y0 算成
    0.8999999999999999，也要照 _SURFACE_ORDER 選排在前面的 x0 而不是改列 y0（#1449-3）。"""
    plan = RoomPlan.model_validate({
        "front_wall": "xL",
        "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT,
    })
    point, room, walls = Point(0.9, 0.9, 1.5), Room(6.0, 4.0, 3.0), Wall.all()
    box = _nearest(point, room, walls, "左喇叭", plan_limits=None)
    flat = _nearest(point, room, walls, "左喇叭", plan, plan_limits=plan_limits())
    assert box.closest_surface == flat.closest_surface == "x0"
    assert box.value == pytest.approx(0.9, abs=1e-12)
    assert flat.value == pytest.approx(0.9, abs=1e-12)


def test_furniture_in_a_cut_corner_is_measured_not_crashed(tmp_path: Path) -> None:
    """跟著主位走的沙發被擺進切掉的角：預篩回「家具擺放不合法」和伸出去的公尺數，不讓整輪搜尋丟錯。"""
    from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
    from aosr.reporting.scheme import absolute_furniture
    from aosr.geometry.furniture import FurnitureBox
    from aosr.search import constraints, furniture_prefilter, layout
    from aosr.search.constraints import Reason
    from aosr.search.layout import LayoutParams

    sofa = {"furniture_id": "sofa", "kind": "sofa", "material": "fabric", "width_m": 0.6, "depth_m": 0.4,
            "height_m": 0.8, "placement": {"forward_m": -1.5, "left_m": 1.5, "bottom_height_m": 0.0, "yaw_deg": 0}}
    store, _ = make_store(tmp_path, budget=2, batch=1, scene_changes={"plan": CUT_PLAN}, furniture=[sofa])
    settings = store.settings.layout
    placed = layout.place(store.project, settings, LayoutParams(1.0, 1.2, 3.0))
    assert constraints.check(store.project, settings, placed) == ()  # 喇叭與主位都在平面裡
    scheme = layout.to_scheme(store.project, placed, "t1")
    violations = furniture_prefilter.check(scheme, contact_rel=furniture_contact_rel(default_precision_contracts_path()))
    items = absolute_furniture(scheme)
    assert items is not None
    box = FurnitureBox(kind=items[0].kind, width_m=items[0].width_m, depth_m=items[0].depth_m,
                       height_m=items[0].height_m, bottom_center_m=items[0].bottom_center_m,
                       yaw_deg=items[0].yaw_deg, tilt_deg=items[0].tilt_deg, margin_m=0.0)
    # 後左角（x 6、y 0；前牆 x0 時 y0 是左牆）切 0.8 m：斜牆是 x − y = 5.2，伸出去的量＝最遠那一角到斜牆的垂直距離。
    expected = max((x - y - 5.2) / math.sqrt(2.0) for x, y, _ in box.corners_m)
    assert expected > 0.05
    assert [item.reason for item in violations] == [Reason.FURNITURE_PLACEMENT_INVALID]
    assert violations[0].amount_m == pytest.approx(expected, abs=1e-12)
