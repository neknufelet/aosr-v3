"""第一階段搜尋把房型（票 #1403，每面牆可推可轉、左右對稱）當成可搜的量；期待值都是手算的。"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from aosr.geometry.plan_walls import PlanFrame, PlanLimits, PlanWalls
from aosr.geometry.shoebox import Point, Wall
from aosr.geometry.report_plan import RoomPlan
from aosr.scoring.scheme import Scheme
from aosr.search import ledger
from aosr.search.constraints import Reason, check
from aosr.search.labels import COUNT_REASONS, PARAM_LABELS
from aosr.search.layout import (
    PLAN_QUANTITIES, LayoutParams, meter_quantities_for, place, plan_from_unit, project_in, room_start, space_for,
)
from aosr.search.layout_settings import LayoutSettings, RoomRange
from aosr.search.run import CandidateJob
from aosr.search.sampler import Proposal, SamplerAdapter
from aosr.search.stage_one_worker import StageOneComputed
from tests.engine import _search_stage_one_cases as search, _stage_one_cases as stage
from tests.engine._search_room_loop_cases import layout_for
from aosr.reporting import _fem_slices_core  # 求解器住低頻核心（#2000），替身裝在那一支


NO = {"along_end_m": 0.0, "along_side_m": 0.0}
PLACEMENT = ("front_distance", "spacing", "listening_distance")
ROOM_KEYS = ("room_Lx", "room_Ly", "room_Lz")


def plan_document(*, side: tuple[float, float] = (0.0, 0.0), front: Mapping[str, float] = NO,
                  back: Mapping[str, float] = NO, right: tuple[float, float] | None = None,
                  front_wall: str = "x0") -> dict[str, object]:
    left_side = {"front_inset_m": side[0], "back_inset_m": side[1]}
    other = left_side if right is None else {"front_inset_m": right[0], "back_inset_m": right[1]}
    return {"front_wall": front_wall, "left": left_side, "right": other, "front_left": front,
            "front_right": front, "back_left": back, "back_right": back}


def with_plan(document: dict[str, object]) -> Scheme:
    """六點與房間照第一階段案例（6.3×4.1×2.9），只加平面。"""
    item = stage.scheme().model_dump(mode="json")
    item["scene"]["plan"] = document
    return Scheme.model_validate(item)


def plan_layout(plan: dict[str, object], **fields: object) -> LayoutSettings:
    return layout_for(room_range={"plan": plan}, **fields)


def test_room_range_may_search_only_the_plan() -> None:
    chosen = RoomRange.model_validate({"plan": {"side_back_inset_m": {"low": 0.0, "high": 1.0}}})
    assert chosen.Lx is None and chosen.plan is not None
    # 沒設房型範圍的外框存檔不多一格：舊的搜尋資料夾指紋不變。
    assert "plan" not in RoomRange.model_validate({"Lx": {"low": 5.0, "high": 8.0}}).model_dump()


@pytest.mark.parametrize("document,message", [
    ({}, "至少一邊或一格房型可調"),
    ({"plan": {}}, "room_range.plan 至少一格可調"),
    ({"plan": {"side_front_inset_m": {"low": -0.1, "high": 1.0}}}, "不可小於 0"),
])
def test_plan_range_rejects_empty_or_negative(document: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        RoomRange.model_validate(document)


def test_space_and_meters_add_plan_quantities_in_order() -> None:
    chosen = plan_layout({"back_corner_side_m": {"low": 0.0, "high": 1.0},
                          "side_front_inset_m": {"low": 0.0, "high": 0.5}})
    assert tuple(space_for(chosen)) == (*PLACEMENT, "plan_side_front_inset", "plan_back_corner_side")
    assert meter_quantities_for(chosen) == (*PLACEMENT, *ROOM_KEYS, *PLAN_QUANTITIES)
    assert all(name in PARAM_LABELS for name in PLAN_QUANTITIES)


def test_plan_from_unit_is_symmetric_and_keeps_unsearched_cells() -> None:
    project = with_plan(plan_document(side=(0.3, 0.0), back={"along_end_m": 0.4, "along_side_m": 0.6}))
    chosen = plan_layout({"side_back_inset_m": {"low": 0.0, "high": 1.0},
                          "front_corner_end_m": {"low": 0.25, "high": 1.25}})
    unit = {"front_distance": 0.5, "spacing": 0.5, "listening_distance": 0.5,
            "plan_side_back_inset": 0.25, "plan_front_corner_end": 0.5}
    plan = plan_from_unit(unit, chosen, project)
    assert plan is not None and plan.front_wall == "x0"
    assert (plan.left.front_inset_m, plan.left.back_inset_m) == (0.3, 0.25)  # 前端內推抄專案，後端 0+0.25×1
    assert (plan.front_left.along_end_m, plan.front_left.along_side_m) == (0.75, 0.0)  # 0.25+0.5×1；沿側牆抄專案的 0
    assert (plan.back_left.along_end_m, plan.back_left.along_side_m) == (0.4, 0.6)
    assert (plan.right, plan.front_right, plan.back_right) == (plan.left, plan.front_left, plan.back_left)


def test_all_zero_plan_is_the_rectangle() -> None:
    chosen = plan_layout({"side_back_inset_m": {"low": 0.0, "high": 1.0}})
    unit = {"front_distance": 0.5, "spacing": 0.5, "listening_distance": 0.5, "plan_side_back_inset": 0.0}
    assert plan_from_unit(unit, chosen, stage.scheme()) is None


def _candidate(document: dict[str, object] | None) -> tuple[Scheme, LayoutSettings]:
    # 主位推到離後牆 0.3 m、往左（y 小）偏 1.2 m，座位才會碰到切掉的後左角。
    chosen = plan_layout({"side_back_inset_m": {"low": 0.0, "high": 1.0}}, axis_offset_m=-1.2,
                         listening_distance_m={"low": 0.5, "high": 6.0})
    project = stage.scheme()
    plan = None if document is None else RoomPlan.model_validate(document)
    return project_in(project, project.scene.room_m, plan, replace_plan=True), chosen


def test_seat_in_cut_back_corner_is_outside_the_room() -> None:
    # 主位 (6.0, 0.85)，左邊座位轉到 (6.0, 0.75)、後面 (6.1, 0.85)；後兩角沿兩邊各切 1.2 m，
    # 斜牆是 y = x − 5.1，兩個座位都在牆外 0.15/√2 m（主位在牆外 0.05/√2 m）。
    params = LayoutParams(1.0, 1.2, 5.0)
    rectangle, chosen = _candidate(None)
    assert check(rectangle, chosen, place(rectangle, chosen, params)) == ()
    cut, chosen = _candidate(plan_document(back={"along_end_m": 1.2, "along_side_m": 1.2}))
    violations = check(cut, chosen, place(cut, chosen, params))
    assert [item.reason for item in violations] == [Reason.SEAT_OUTSIDE_ROOM]
    assert violations[0].amount_m == pytest.approx(0.15 / math.sqrt(2.0), rel=1e-12)


def test_pushed_side_wall_catches_the_cabinet() -> None:
    # 左喇叭聲學中心 (1.0, 0.25)，箱寬 0.25：箱子最左到 y≈0.125。側牆前端推 0.4 m、後端不推，
    # 牆線過 (0, 0.4) 與 (6.3, 0)：在 x≈1 那裡牆在 y≈0.337，箱子整個角都在牆外。
    params = LayoutParams(1.0, 1.2, 2.0)
    cut, chosen = _candidate(plan_document(side=(0.4, 0.0)))
    reasons = {item.reason for item in check(cut, chosen, place(cut, chosen, params))}
    assert Reason.CABINET_OUTSIDE_ROOM in reasons


def test_short_wall_is_the_only_reason_and_counts_its_shortfall() -> None:
    # 兩面側牆前端各推 2.1 m，前牆剩 4.1 − 4.2 = −0.1 m；最短牆 0.5 m，差 0.6 m。
    cut, chosen = _candidate(plan_document(side=(2.1, 0.0)))
    violations = check(cut, chosen, place(cut, chosen, LayoutParams(1.0, 1.2, 2.0)))
    assert [item.reason for item in violations] == [Reason.PLAN_WALL_TOO_SHORT]
    assert violations[0].amount_m == pytest.approx(0.6, rel=1e-12)
    assert COUNT_REASONS[Reason.PLAN_WALL_TOO_SHORT] == "房型有牆太短"


def test_floor_area_uses_the_plan_area() -> None:
    # 四角各切 0.5×0.5：面積 6.3×4.1 − 4×0.125 = 25.33 m²；最低 25.5 差 0.17，外框兩邊都不可調，取 0.17÷6.3。
    document = plan_document(front={"along_end_m": 0.5, "along_side_m": 0.5},
                             back={"along_end_m": 0.5, "along_side_m": 0.5})
    chosen = layout_for(room_range={"plan": {"side_back_inset_m": {"low": 0.0, "high": 1.0}},
                                    "min_floor_area_m2": 25.5})
    project = stage.scheme()
    cut = project_in(project, project.scene.room_m, RoomPlan.model_validate(document), replace_plan=True)
    floor = [item for item in check(cut, chosen, place(cut, chosen, LayoutParams(1.0, 1.2, 2.0)))
             if item.reason == Reason.FLOOR_AREA_BELOW_MINIMUM]
    assert len(floor) == 1 and floor[0].amount_m == pytest.approx(0.17 / 6.3, rel=1e-9)


@pytest.mark.parametrize("project,layout,message", [
    (lambda: with_plan(plan_document(side=(0.3, 0.0))), lambda: layout_for(front_wall="xL"), "前牆要跟房間平面的前牆一樣"),
    (lambda: with_plan(plan_document(side=(0.3, 0.0), right=(0.0, 0.0))),
     lambda: plan_layout({"side_back_inset_m": {"low": 0.0, "high": 1.0}}), "只做左右對稱"),
])
def test_store_refuses_mismatched_plan(tmp_path: Path, project: Callable[[], Scheme],
                                       layout: Callable[[], LayoutSettings], message: str,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    item = project()
    monkeypatch.setattr(stage, "scheme", lambda: item)
    with pytest.raises(ValueError, match=message):
        search.make_store(tmp_path, layout=layout())
    assert not (tmp_path / "searches").exists()


def _cut_room_with_door(*, door: dict[str, object], fill: dict[str, object],
                        corner: dict[str, object] | None = None, cut: bool = False) -> Scheme:
    """第一階段案例的房間（6.3×4.1×2.9）加 y0 門與補滿區；cut 給後左切角，corner 收斜牆自己的材質。"""
    document = stage.scheme().model_dump(mode="json")
    document["scene"].pop("impedance_pa_s_per_m_by_wall")
    room = stage.scheme().scene.room_m
    base = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
    cells: list[dict[str, object]] = [
        {"area": "rectangle", "id": "door", "u_m": [1.0, 1.9], "v_m": [0.0, 2.1], "material": door}]
    for name, u, v in (("auto1", (0.0, 1.0), (0.0, room.Lz)),
                       ("auto2", (1.0, 1.9), (2.1, room.Lz)),
                       ("auto3", (1.9, room.Lx), (0.0, room.Lz))):
        cells.append({"area": "rectangle", "id": name, "u_m": list(u), "v_m": list(v), "material": fill})
    document["scene"]["surface_zones_by_wall"] = {
        **{wall: [{"area": "whole_wall", "material": base}] for wall in ("floor", "ceiling", "x0", "xL", "yL")},
        "y0": cells}
    plan = plan_document(back={"along_end_m": 0.8, "along_side_m": 0.8}) if cut else plan_document()
    if corner is not None:
        plan = plan | {"corner_materials": {"back_left": {"material": corner}}}
    document["scene"]["plan"] = plan
    return Scheme.model_validate(document)


def test_cut_search_with_side_wall_door_and_own_corner_builds(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """側牆 y0 的實測表門、後左斜牆自己的材質都收：兩道擋拿掉後 cut 搜尋建得起來。"""
    from tests.engine.test_stage_one_own_walls import _door_material

    item = _cut_room_with_door(door=_door_material(),
                               fill={"kind": "constant_impedance", "impedance_pa_s_m": 4000.0},
                               corner={"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}, cut=True)
    monkeypatch.setattr(stage, "scheme", lambda: item)
    assert search.make_store(tmp_path, layout=plan_layout({"back_corner_side_m": {"low": 0.0, "high": 1.0}})) is not None


@pytest.mark.parametrize("mounted_fill", [False, True], ids=["measured", "mounted-on-measured"])
def test_cut_search_takes_measured_fill_on_a_side_wall_with_a_door(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch,
                                                                  mounted_fill: bool) -> None:
    """側牆補滿區是實測表或貼在實測原牆上的構造、又有門窗：斜牆照那一側側牆，建目錄建得起來（#1446 第 1 條）。"""
    from aosr.materials.construction_models import ConstantImpedance
    from tests.engine._zone_result_cases import mounted
    from tests.engine.test_stage_one_own_walls import _door_material

    if mounted_fill:
        # 貼在實測原牆上的構造：貼上去的那一層照 mounted，底下的原牆換成實測表材料。
        layer = mounted(ConstantImpedance(impedance_pa_s_m=4000.0)).model_dump(mode="json")
        fill = dict(layer, wall=_door_material())
    else:
        fill = _door_material()
    item = _cut_room_with_door(door={"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}, fill=fill)
    monkeypatch.setattr(stage, "scheme", lambda: item)
    # H7 #1446：房型範圍允許切後角（兩腿上限皆大於 0）、左側牆初始材質為實測表（含貼在實測原牆上）又沒挑後左斜牆 → 照側牆建目錄。
    assert search.make_store(tmp_path, layout=plan_layout({
        "back_corner_end_m": {"low": 0.0, "high": 1.0},
        "back_corner_side_m": {"low": 0.0, "high": 1.0},
    })) is not None


def test_ledger_accepts_zero_plan_cells_but_not_zero_distances() -> None:
    row = {"batch_index": 0, "trial_number": 0, "unit_params_hex": {"plan_side_back_inset": (0.0).hex()},
           "params_m": {"front_distance": 1.0, "plan_side_back_inset": 0.0}, "outcome": "illegal",
           "score": None, "reason": "plan_wall_too_short", "violation_m": 0.6, "seconds": 0.0, "result_file": None}
    assert ledger.LedgerRowV2.model_validate(row).params_m["plan_side_back_inset"] == 0.0
    with pytest.raises(ValidationError, match="finite positive"):
        ledger.LedgerRowV2.model_validate(row | {"params_m": {"front_distance": 0.0}})


def _plan_slices(*, plan: PlanWalls, frame: PlanFrame, limits: PlanLimits,
                 candidates: Mapping[str, tuple[Mapping[str, Point], Mapping[str, Point]]],
                 wall_impedances: Mapping[Wall, float], frequencies_hz: tuple[float, ...],
                 density_kg_m3: float, sound_speed_m_s: float, frequency_indices: Sequence[int],
                 layer_impedances: object = None, zones: object = None, zone_impedances: object = None,
                 ) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    """平面那一路的替身：照外框算替身能量，再乘上面積比，分數才分得出房型（搜房型不帶斜牆材質，也沒有分區）。"""
    assert layer_impedances is None and zones is None and zone_impedances is None
    room = frame.room
    energies = search.placed_slices(room=room, candidates=candidates, wall_impedances=wall_impedances,
        frequencies_hz=frequencies_hz, density_kg_m3=density_kg_m3, sound_speed_m_s=sound_speed_m_s,
        frequency_indices=frequency_indices)
    ratio = plan.area_m2(limits) / (room.Lx * room.Ly)
    return {name: {pair: tuple(value * ratio for value in values) for pair, values in rows.items()}
            for name, rows in energies.items()}


def test_search_builds_each_candidate_plan_and_never_solves_short_walls(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aosr.reporting import fem_slices

    # 側牆前端 0～2.2 m：推過 1.8 m 前牆就短於 0.5 m，那些題只記原因、不求解。
    chosen = plan_layout({"side_front_inset_m": {"low": 0.0, "high": 2.2},
                          "back_corner_end_m": {"low": 0.0, "high": 1.0},
                          "back_corner_side_m": {"low": 0.0, "high": 1.0}})
    store = search.make_store(tmp_path, budget=24, layout=chosen)
    start = room_start(store.project, store.settings.layout)
    assert start is not None and all(start[name] == 0.0 for name in space_for(chosen) if name.startswith("plan_"))
    fake = search.FakeCompute(store, monkeypatch)
    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", _plan_slices)
    proposed: dict[int, Proposal] = {}
    seen: dict[int, Scheme] = {}
    ask = SamplerAdapter.ask_batch

    def capture(self: SamplerAdapter, size: int) -> tuple[Proposal, ...]:
        batch = ask(self, size)
        proposed.update((proposal.trial_number, proposal) for proposal in batch)
        return batch

    def compute(jobs: Sequence[CandidateJob], workers: int) -> Iterator[StageOneComputed]:
        for job in jobs:
            assert job.trial_number is not None
            assert job.scheme.scene.plan == plan_from_unit(proposed[job.trial_number].params, chosen, store.project)
            seen[job.trial_number] = job.scheme
        yield from fake(jobs, workers)

    monkeypatch.setattr(SamplerAdapter, "ask_batch", capture)
    from aosr.config.paths import config_path
    from aosr.search.stage_one_run import start_stage_one_search
    status = start_stage_one_search(store, compute=compute, probe=lambda: store.identity,
        registry_path=config_path("quality_targets.toml"), run_date=stage.run_kwargs()["run_date"],
        engine_version=store.identity.program_fingerprint)
    assert status.state == "budget_exhausted"
    rows = ledger.read_for(store).rows
    short = [row for row in rows if 4.1 - 2 * row.params_m["plan_side_front_inset"] < 0.5]
    assert short and all(row.outcome == "illegal" and row.reason == "plan_wall_too_short"
                         and row.trial_number not in seen for row in short)
    assert len({scheme.scene.plan for scheme in seen.values()}) > 1
    for row in rows:
        assert tuple(row.params_m) == meter_quantities_for(chosen)
        plan = plan_from_unit(proposed[row.trial_number].params, chosen, store.project)
        values = (0.0,) * 6 if plan is None else (
            plan.left.front_inset_m, plan.left.back_inset_m, plan.front_left.along_end_m,
            plan.front_left.along_side_m, plan.back_left.along_end_m, plan.back_left.along_side_m)
        assert tuple(row.params_m[name] for name in PLAN_QUANTITIES) == values


# ── 審查修補（#1411 codex 審查五條）：搜尋判合法的，算的入口也要收；建目錄前的預檢照平面量。──


def test_seat_on_a_plan_wall_is_legal_for_room_search_only() -> None:
    """兩面側牆前後各推 0.25 m：前面座位轉到 (6.3, 2.05)，剛好貼在後牆上。

    搜房型（第一階段，只有低頻有限元素）收閉區間，跟長方形一樣；第二階段起反射走房間殼，點要離面，預篩跟反射求解
    同一個判定都擋（#1449 回頭審：以前預篩收下、算的時候才丟錯，整場搜尋記成失敗）。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.reporting.validation import SchemeValidationError, check_clear_of_shell, checked_inputs
    from aosr.search.layout import to_scheme
    from tests.engine._directivity import DIRECTIVITY

    project = with_plan(plan_document(side=(0.25, 0.25)))
    chosen = plan_layout({"side_back_inset_m": {"low": 0.0, "high": 1.0}},
                         listening_distance_m={"low": 0.5, "high": 6.0})
    placed = place(project, chosen, LayoutParams(1.2, 1.2, 5.0))
    assert max(seat.x for _, seat in placed.receivers) == pytest.approx(6.3, abs=1e-12)
    assert check(project, chosen, placed, shell_clearance=False) == ()
    scheme = to_scheme(project, placed, "boundary")
    checked_inputs(scheme, capabilities=load_capabilities(
        config_path("capabilities.toml")), directivity=DIRECTIVITY, allow_plan=True)
    assert [item.reason for item in check(project, chosen, placed)] == [Reason.SEAT_OUTSIDE_ROOM]
    with pytest.raises(SchemeValidationError, match="貼在牆、地板或天花上"):
        check_clear_of_shell(scheme)


@pytest.mark.parametrize("endpoint", [0.0, 1.0])
def test_all_zero_plan_still_checks_short_walls(endpoint: float) -> None:
    """外框寬 0.4 m：前後牆都比最短牆 0.5 m 短 0.1 m。六格全零換回長方形，也一樣要記短牆。"""
    from aosr.geometry.shoebox import Room
    from aosr.search.layout import params_from_unit

    original = stage.scheme()
    chosen = layout_for(room_range={"plan": {"front_corner_end_m": {"low": 0.0, "high": 0.1}}},
                        spacing_m={"low": 0.1, "high": 0.2},
                        cabinet={"width_m": 0.05, "depth_m": 0.05, "height_m": 0.1})
    unit = dict.fromkeys(space_for(chosen), 0.5) | {"plan_front_corner_end": endpoint}
    room = Room(original.scene.room_m.Lx, 0.4, original.scene.room_m.Lz)
    candidate = project_in(original, room, plan_from_unit(unit, chosen, original), replace_plan=True)
    placed = place(candidate, chosen, params_from_unit(unit, chosen, project=original))
    violations = check(candidate, chosen, placed)
    assert [item.reason for item in violations] == [Reason.PLAN_WALL_TOO_SHORT]
    assert violations[0].amount_m == pytest.approx(0.1, rel=1e-9)


def test_store_refuses_speaker_outside_a_fixed_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """前左角兩腿各切 2.5 m：左喇叭 (1.15, 0.95) 在切掉的三角形裡。房型不搜，建目錄前就要擋。"""
    document = plan_document()
    document["front_left"] = {"along_end_m": 2.5, "along_side_m": 2.5}
    item = with_plan(document)
    monkeypatch.setattr(stage, "scheme", lambda: item)
    with pytest.raises(ValueError, match="speakers.left"):
        search.make_store(tmp_path, layout=layout_for())
    assert not (tmp_path / "searches").exists()


def test_fixed_floor_area_precheck_uses_the_plan_area() -> None:
    """兩面側牆各推 0.25 m：地板 6.3 × 3.6 = 22.68 m²，只搜房高、下限 24 m²，每一題都會滅，建目錄前就擋。"""
    from aosr.search.seat_lock import check_room_range

    project = with_plan(plan_document(side=(0.25, 0.25)))
    chosen = layout_for(room_range={"Lz": {"low": 2.5, "high": 3.5}, "min_floor_area_m2": 24.0})
    with pytest.raises(ValueError, match=r"專案地板面積 22\.(?:68|679)"):
        check_room_range(project, chosen)


def test_report_text_for_plan_cells() -> None:
    # 帳本沒記房型（只搜長寬高）不多寫；六格全零寫長方形；只列不是零的格，名字跟標籤同一套字。
    from aosr.search.labels import plan_cells_text
    from aosr.search.layout import PLAN_QUANTITIES
    edges = {"room_Lx": 6.0, "room_Ly": 4.0, "room_Lz": 3.0}
    assert plan_cells_text(edges, "x0") == ""
    zeros = edges | dict.fromkeys(PLAN_QUANTITIES, 0.0)
    assert plan_cells_text(zeros, "x0") == "；房型（左右對稱，公尺）：長方形"
    cut = zeros | {"plan_side_front_inset": 0.5, "plan_back_corner_end": 1.0, "plan_back_corner_side": 0.75}
    assert plan_cells_text(cut, "x0") == "；房型（左右對稱，公尺）：側牆前端內推 0.500、後角斜牆沿後牆 1.000、後角斜牆沿側牆 0.750"
    # 審查找到的：前角兩條腿各 0.3，斜牆約 0.424 短於最短牆 0.5，幾何當沒切；報告照實註明，不寫成切了。
    short = zeros | {"plan_front_corner_end": 0.3, "plan_front_corner_side": 0.3}
    assert plan_cells_text(short, "x0") == (
        "；房型（左右對稱，公尺）：前角斜牆沿前牆 0.300、前角斜牆沿側牆 0.300（前角只給一邊或斜牆太短，當沒切）")
    one_leg = cut | {"plan_front_corner_end": 0.8}
    assert plan_cells_text(one_leg, "y0").endswith("後角斜牆沿側牆 0.750（前角只給一邊或斜牆太短，當沒切）")
    assert plan_cells_text(short, None).endswith("前角斜牆沿側牆 0.300")


@pytest.mark.parametrize("whole_wall", [False, True], ids=["partitioned-measured", "whole-measured"])
def test_check_room_plan_measured_side_wall_needs_no_pick_for_cuttable_corner(whole_wall: bool) -> None:
    """H7 搜尋（#1446 第 1 條）：實測側牆＋搜房型範圍允許切某角，那個角挑不挑都不擋；不切角也不擋。"""
    from aosr.search.seat_lock import check_room_plan
    from tests.engine.test_stage_one_own_walls import _door_material

    pick = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
    if whole_wall:
        document = stage.scheme().model_dump(mode="json")
        document["scene"].pop("impedance_pa_s_per_m_by_wall")
        base = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
        document["scene"]["surface_zones_by_wall"] = {
            **{wall: [{"area": "whole_wall", "material": base}] for wall in ("floor", "ceiling", "x0", "xL", "yL")},
            "y0": [{"area": "whole_wall", "material": _door_material()}],
        }
        document["scene"]["plan"] = plan_document()
        unpicked = Scheme.model_validate(document)
        document_picked = unpicked.model_dump(mode="json")
        document_picked["scene"]["plan"]["corner_materials"] = {"front_left": {"material": pick}}
        picked = Scheme.model_validate(document_picked)
    else:
        unpicked = _cut_room_with_door(door={"kind": "constant_impedance", "impedance_pa_s_m": 9000.0},
                                       fill=_door_material(), corner=None, cut=False)
        document_picked = unpicked.model_dump(mode="json")
        document_picked["scene"]["plan"]["corner_materials"] = {"front_left": {"material": pick}}
        picked = Scheme.model_validate(document_picked)

    front_cut_layout = plan_layout({
        "front_corner_end_m": {"low": 0.0, "high": 1.0},
        "front_corner_side_m": {"low": 0.0, "high": 1.0},
    })
    check_room_plan(picked, front_cut_layout, stage_one=True)
    check_room_plan(unpicked, front_cut_layout, stage_one=True)

    # 只推側牆、不切任何角：就算沒挑也不擋。
    inset_only_layout = plan_layout({"side_front_inset_m": {"low": 0.0, "high": 0.5}})
    check_room_plan(unpicked, inset_only_layout, stage_one=True)


def _zero_cut_conflict_setup(tmp_path: Path, scheme_id: str, *, picked: bool) -> tuple[dict[str, object], dict[str, object]]:
    import json
    from typing import cast

    from aosr.gui.zone_design import DesignSettings, ZoneDesign
    from tests.engine.test_gui_plan_corners import (
        BASE, BASE_B, OWN, Doc, _door_material, _partitioned_side_with_door, _plan,
    )

    doc = _partitioned_side_with_door(scheme_id, BASE)
    _plan(doc)["back_left"] = _plan(doc)["back_right"] = {"along_end_m": 0.0, "along_side_m": 0.0}
    if picked:
        _plan(doc)["corner_materials"] = {"back_left": {"material": OWN}}
    room = cast(dict[str, float], cast(Doc, doc["scene"])["room_m"])
    length, height = room["Lx"], room["Lz"]
    cast(dict[str, list[Doc]], cast(Doc, doc["scene"])["surface_zones_by_wall"])["y0"] = [
        {"area": "rectangle", "id": "door", "u_m": [2.0, 3.0], "v_m": [0.0, 2.1], "material": _door_material()},
        {"area": "rectangle", "id": "z1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": BASE},
        {"area": "rectangle", "id": "z2", "u_m": [3.0, length], "v_m": [0.0, height], "material": BASE_B},
        {"area": "rectangle", "id": "auto1", "u_m": [2.0, 3.0], "v_m": [2.1, height], "material": BASE},
    ]
    design = DesignSettings(
        scheme_id=scheme_id,
        zones={"y0": {"z1": ZoneDesign(mode="search"), "z2": ZoneDesign(mode="search")}},
        picked_corners=("back_left",) if picked else (),
    )
    (tmp_path / "schemes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "designs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "schemes" / f"{scheme_id}.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "designs" / f"{scheme_id}.json").write_text(design.model_dump_json(), encoding="utf-8")
    return doc, design.model_dump(mode="json")


def test_zero_plan_search_with_corner_range_refuses_when_side_wall_conflicts_unless_picked(tmp_path: Path) -> None:
    """阻擋 2：側牆兩個 search 區底材衝突、目前切角全零但 room_range.plan 兩腿 0–1 m 會切斜角：
    沒挑該角時 room_search_request／SearchJobs.room_search 應拒絕；挑定該角時可正常建工作。"""
    import datetime
    import threading

    from aosr.config.paths import config_path
    from aosr.gui.room_search import RoomSearchRefused, room_search_request
    from aosr.gui.search_jobs import SearchJobs, SettingsRefused
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.library import builtin_entries
    from tests.engine._fake_launcher import FakeLauncher

    body: dict[str, object] = {"room_range": {"plan": {
        "back_corner_end_m": {"low": 0.0, "high": 1.0},
        "back_corner_side_m": {"low": 0.0, "high": 1.0},
    }}}
    unpicked_id = "zero-conflict-unpicked"
    doc_u, design_u = _zero_cut_conflict_setup(tmp_path, unpicked_id, picked=False)
    scheme_u = Scheme.model_validate(doc_u)
    settings_u = DesignSettings.model_validate(design_u)
    with pytest.raises(RoomSearchRefused, match="後左角斜牆"):
        room_search_request(scheme_u, body, today=datetime.date(2026, 12, 8),
                            library=builtin_entries(), settings=settings_u)
    jobs = SearchJobs(tmp_path, launcher=FakeLauncher(), engine_commit="c" * 40,
                      capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    with pytest.raises(SettingsRefused, match="後左角斜牆"):
        jobs.room_search(unpicked_id, body)
    assert jobs.room_search(unpicked_id, {"room_range": {"Lx": {"low": 6.5, "high": 7.5}}})["job_id"]

    picked_id = "zero-conflict-picked"
    picked_root = tmp_path / "picked"
    _zero_cut_conflict_setup(picked_root, picked_id, picked=True)
    picked_jobs = SearchJobs(picked_root, launcher=FakeLauncher(), engine_commit="c" * 40,
                             capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    assert picked_jobs.room_search(picked_id, body)["job_id"]


def test_zero_plan_search_ignores_tiny_corner_range_below_min_wall_and_blocks_obtuse_tilt(tmp_path: Path) -> None:
    """側牆有衝突且未挑角時，切角範圍永遠短於 min_wall_m (0.5 m) 不誤擋；加傾角或大於 0.5 m 時照擋。"""
    import datetime
    import threading

    from aosr.config.paths import config_path
    from aosr.gui.room_search import RoomSearchRefused, room_search_request
    from aosr.gui.search_jobs import SearchJobs, SettingsRefused
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.library import builtin_entries
    from tests.engine._fake_launcher import FakeLauncher

    doc, design_doc = _zero_cut_conflict_setup(tmp_path / "lx", "tiny-lx", picked=False)
    scheme = Scheme.model_validate(doc)
    settings = DesignSettings.model_validate(design_doc)
    today = datetime.date(2026, 12, 8)
    tiny_lx: dict[str, object] = {"room_range": {"Lx": {"low": 6.5, "high": 7.5}, "plan": {
        "back_corner_end_m": {"low": 0.0, "high": 0.1}, "back_corner_side_m": {"low": 0.0, "high": 0.1}}}}
    tiny_inset: dict[str, object] = {"room_range": {"plan": {
        "side_back_inset_m": {"low": 0.0, "high": 1.0},
        "back_corner_end_m": {"low": 0.0, "high": 0.1}, "back_corner_side_m": {"low": 0.0, "high": 0.1}}}}
    acute_front: dict[str, object] = {"room_range": {"Lx": {"low": 4.0, "high": 7.0}, "plan": {
        "side_back_inset_m": {"low": 0.0, "high": 2.1},
        "front_corner_end_m": {"low": 0.0, "high": 0.3}, "front_corner_side_m": {"low": 0.0, "high": 0.3}}}}

    for label, body in (("tiny-lx", tiny_lx), ("tiny-inset", tiny_inset), ("acute-front", acute_front)):
        root = tmp_path / label
        _zero_cut_conflict_setup(root, label, picked=False)
        jobs = SearchJobs(root, launcher=FakeLauncher(), engine_commit="c" * 40,
                          capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
        view = jobs.room_search(label, body)
        assert (jobs.root / str(view["job_id"]) / "scheme.json").is_file()

    obtuse_back: dict[str, object] = {"room_range": {"Lx": {"low": 4.0, "high": 7.0}, "plan": {
        "side_back_inset_m": {"low": 0.0, "high": 2.1},
        "back_corner_end_m": {"low": 0.0, "high": 0.3}, "back_corner_side_m": {"low": 0.0, "high": 0.3}}}}
    obtuse_front: dict[str, object] = {"room_range": {"Lx": {"low": 4.0, "high": 7.0}, "plan": {
        "side_front_inset_m": {"low": 0.0, "high": 2.1},
        "front_corner_end_m": {"low": 0.0, "high": 0.3}, "front_corner_side_m": {"low": 0.0, "high": 0.3}}}}
    leg_04: dict[str, object] = {"room_range": {"plan": {
        "back_corner_end_m": {"low": 0.0, "high": 0.4}, "back_corner_side_m": {"low": 0.0, "high": 0.4}}}}

    for body, corner_zh in ((obtuse_back, "後左角斜牆"), (leg_04, "後左角斜牆"), (obtuse_front, "前左角斜牆")):
        with pytest.raises(RoomSearchRefused, match=corner_zh):
            room_search_request(scheme, body, today=today, library=builtin_entries(), settings=settings)
    blocked_jobs = SearchJobs(tmp_path / "lx", launcher=FakeLauncher(), engine_commit="c" * 40,
                              capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    with pytest.raises(SettingsRefused, match="後左角斜牆"):
        blocked_jobs.room_search("tiny-lx", obtuse_back)


def _setup_remote_inset(root: Path, scheme_id: str, *, front_inset: float, back_inset: float) -> tuple[dict[str, object], dict[str, object]]:
    import json
    from typing import cast

    from tests.engine.test_gui_plan_corners import Doc, _plan

    doc, design_doc = _zero_cut_conflict_setup(root, scheme_id, picked=False)
    for side in ("left", "right"):
        cast(Doc, _plan(doc)[side])["front_inset_m"] = front_inset
        cast(Doc, _plan(doc)[side])["back_inset_m"] = back_inset
    (root / "schemes" / f"{scheme_id}.json").write_text(json.dumps(doc), encoding="utf-8")
    return doc, design_doc


def test_acute_corner_with_fixed_remote_inset_uses_real_tilt_and_all_leg_endpoints(tmp_path: Path) -> None:
    """恆為銳角時不可誤當直角：兩腿 0–0.36 m、房深 6.5–7.5 m、遠端固定內推 1.0 m 時最大斜邊約 0.474 m（不誤擋）；
    長腿端點 0.6 m 仍達 >= 0.5 m 時照擋。"""
    import datetime
    import threading

    from aosr.config.paths import config_path
    from aosr.gui.room_search import RoomSearchRefused, room_search_request
    from aosr.gui.search_jobs import SearchJobs, SettingsRefused
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.library import builtin_entries
    from tests.engine._fake_launcher import FakeLauncher

    today = datetime.date(2026, 12, 8)
    front_body: dict[str, object] = {"room_range": {"Lx": {"low": 6.5, "high": 7.5}, "plan": {
        "front_corner_end_m": {"low": 0.0, "high": 0.36}, "front_corner_side_m": {"low": 0.0, "high": 0.36}}}}
    back_body: dict[str, object] = {"room_range": {"Lx": {"low": 6.5, "high": 7.5}, "plan": {
        "back_corner_end_m": {"low": 0.0, "high": 0.36}, "back_corner_side_m": {"low": 0.0, "high": 0.36}}}}
    for label, front_in, back_in, body in (
        ("acute-front-036", 0.0, 1.0, front_body),
        ("acute-back-036", 1.0, 0.0, back_body),
    ):
        root = tmp_path / label
        doc, design_doc = _setup_remote_inset(root, label, front_inset=front_in, back_inset=back_in)
        room_search_request(Scheme.model_validate(doc), body, today=today,
                            library=builtin_entries(), settings=DesignSettings.model_validate(design_doc))
        jobs = SearchJobs(root, launcher=FakeLauncher(), engine_commit="c" * 40,
                          capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
        view = jobs.room_search(label, body)
        assert (jobs.root / str(view["job_id"]) / "scheme.json").is_file()

    long_leg_root = tmp_path / "long-leg"
    doc_l, design_l = _setup_remote_inset(long_leg_root, "long-leg", front_inset=0.0, back_inset=1.0)
    long_leg_body: dict[str, object] = {"room_range": {"Lx": {"low": 6.5, "high": 7.5}, "plan": {
        "front_corner_end_m": {"low": 0.0, "high": 0.1}, "front_corner_side_m": {"low": 0.0, "high": 0.6}}}}
    with pytest.raises(RoomSearchRefused, match="前左角斜牆"):
        room_search_request(Scheme.model_validate(doc_l), long_leg_body, today=today,
                            library=builtin_entries(), settings=DesignSettings.model_validate(design_l))
    jobs_l = SearchJobs(long_leg_root, launcher=FakeLauncher(), engine_commit="c" * 40,
                        capabilities=config_path("capabilities.toml"), scheme_lock=threading.Lock(), python="py")
    with pytest.raises(SettingsRefused, match="前左角斜牆"):
        jobs_l.room_search("long-leg", long_leg_body)


def _review1750_table(real: float = 1350.0) -> dict[str, object]:
    return {
        "kind": "measured_impedance", "points": [
            {"frequency_hz": 120.0, "real_pa_s_m": real, "imag_pa_s_m": -210.0},
            {"frequency_hz": 1200.0, "real_pa_s_m": real + 170.0, "imag_pa_s_m": -70.0}],
        "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.12}], "backing": "rigid"},
        "source_and_conditions": "#1750 考卷自編", "fill_rule": "log_linear_table_base_assembly_outside_v1",
    }


def _review1750_mount(wall: dict[str, object]) -> dict[str, object]:
    return {"kind": "mounted_on_wall", "wall": wall, "layers": [
        {"kind": "porous", "material_class": "fibrous", "model": "komatsu",
         "thickness_m": 0.045, "flow_resistivity_pa_s_m2": 14500.0}]}


def _review1750_scheme(*, cut: bool = True, conflict: bool = False) -> Scheme:
    document = stage.scheme().model_dump(mode="json")
    scene = document["scene"]
    scene["room_m"] = {"Lx": 7.0, "Ly": 6.0, "Lz": 3.0}
    scene.pop("impedance_pa_s_per_m_by_wall", None)
    base = _review1750_table(8300.0)
    scene["surface_zones_by_wall"] = {
        wall: [{"area": "whole_wall", "material": base}]
        for wall in ("floor", "ceiling", "x0", "xL", "y0", "yL")}
    if conflict:
        scene["surface_zones_by_wall"]["y0"] = [
            {"area": "rectangle", "id": "z1", "u_m": [0.0, 3.5], "v_m": [0.0, 3.0], "material": base},
            {"area": "rectangle", "id": "z2", "u_m": [3.5, 7.0], "v_m": [0.0, 3.0],
             "material": {"kind": "constant_impedance", "impedance_pa_s_m": 9700.0}}]
    scene["plan"] = plan_document(front={"along_end_m": 0.8, "along_side_m": 0.8} if cut else NO)
    return Scheme.model_validate(document)


@pytest.mark.parametrize("same_side", [True, False], ids=["same-table", "different-table"])
def test_review1750_1_picked_table_survives_side_backing_swap(same_side: bool) -> None:
    """#1750 審查第 1 條：01 自選實測表不被 03 側牆換底材帶走，04 與搜尋都保留。"""
    from aosr.gui.room_search import stage_one_snapshot
    from aosr.gui.zone_design import DesignSettings, ZoneDesign
    from aosr.gui.zone_result import derive_baseline
    from aosr.geometry.report_plan import PlanCornerMaterial

    document = _review1750_scheme().model_dump(mode="json")
    own = PlanCornerMaterial.model_validate({"material": _review1750_table()})
    document["scene"]["plan"]["corner_materials"] = {"front_left": own.model_dump(mode="json")}
    document["scene"]["surface_zones_by_wall"]["y0"][0]["material"] = _review1750_table(1350.0 if same_side else 2100.0)
    user = Scheme.model_validate(document)
    settings = DesignSettings(scheme_id=user.scheme_id, picked_corners=("front_left",), zones={"y0": {
        "whole_wall": ZoneDesign.model_validate({"mode": "search", "backing_entry": "review_old_wall",
                                                "backing_wall": _review1750_table(3200.0)})}})
    for result in (derive_baseline(user, settings=settings).scheme, stage_one_snapshot(user, settings=settings)):
        assert result.scene.plan is not None and result.scene.plan.corner_materials is not None
        assert result.scene.plan.corner_materials["front_left"] == own


def test_review1750_2_whole_mounted_side_matches_scored_corner_on_adoption() -> None:
    """#1750 審查第 2 條：整面側牆有貼層、角未自選，搜尋與採用實際材料逐筆相等。"""
    from aosr.gui.plan_corners import candidate_corner_surface, fill_corner_materials
    from aosr.gui.room_search import adopt_room, stage_one_snapshot
    from aosr.gui.zone_design import DesignSettings

    document = _review1750_scheme().model_dump(mode="json")
    document["scene"]["surface_zones_by_wall"]["y0"][0]["material"] = _review1750_mount(_review1750_table())
    settings = DesignSettings(scheme_id=str(document["scheme_id"]), zones={}, picked_corners=())
    user = Scheme.model_validate(fill_corner_materials(document, settings=settings))
    candidate = stage_one_snapshot(user, settings=settings)
    adopted = adopt_room(user, candidate, settings=settings)
    scored = candidate_corner_surface(candidate, "front_left", "y0")
    actual = candidate_corner_surface(adopted, "front_left", "y0")
    assert scored is not None and actual == scored
    assert adopted.scene.surface_zones_by_wall is not None
    assert adopted.scene.surface_zones_by_wall["y0"][0].material.kind == "mounted_on_wall"


def test_review1750_2_scattering_whole_mounted_side_adopts_without_research(tmp_path: Path) -> None:
    """#1750 審查第 2 條散射：貼層帶 S、原牆沒記散射，存檔／快照／採用都用原牆與預設散射。"""
    import json

    from aosr.gui.plan_corners import candidate_corner_surface, effective_corner_scattering, fill_corner_materials
    from aosr.gui.room_search import adopt_room, stage_one_snapshot
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.scattering import MaterialScattering
    from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S

    document = _review1750_scheme().model_dump(mode="json")
    layer_scattering = {"value": 0.73, "source": "#1750 散射考卷自編貼層"}
    left = document["scene"]["surface_zones_by_wall"]["y0"][0]
    left.update(material=_review1750_mount(_review1750_table()), scattering=layer_scattering)
    document["scene"].pop("scattering_by_wall", None)
    settings = DesignSettings(scheme_id=str(document["scheme_id"]), zones={}, picked_corners=())
    saved_path = tmp_path / "review1750-scattering.json"
    saved_path.write_text(json.dumps(fill_corner_materials(document, settings=settings)), encoding="utf-8")
    saved = Scheme.model_validate_json(saved_path.read_text(encoding="utf-8"))
    candidate = stage_one_snapshot(saved, settings=settings)
    adopted = adopt_room(saved, candidate, settings=settings)

    surfaces = [candidate_corner_surface(item, "front_left", "y0") for item in (saved, candidate, adopted)]
    assert all(surface is not None and not isinstance(surface[0], float)
               and surface[0].model_dump(mode="json") == _review1750_table() for surface in surfaces)
    assert surfaces[0] == surfaces[1] == surfaces[2]
    for item in (saved, candidate, adopted):
        scattering = effective_corner_scattering(item.scene, "front_left", "y0")
        value = scattering.value if isinstance(scattering, MaterialScattering) else scattering
        assert (MATERIAL_SCATTERING_DEFAULT_S if value is None else value) == MATERIAL_SCATTERING_DEFAULT_S
    assert adopted.scene.surface_zones_by_wall is not None
    retained = adopted.scene.surface_zones_by_wall["y0"][0]
    assert retained.material.kind == "mounted_on_wall"
    assert retained.scattering is not None and retained.scattering.model_dump(mode="json") == layer_scattering


@pytest.mark.parametrize("wall_value", [None, 0.29], ids=["default", "wall-setting"])
def test_review1750_2_scattering_whole_swapped_backing_adopts_without_research(
    tmp_path: Path, wall_value: float | None,
) -> None:
    """#1750 審查第 2 條散射（背牆換過）：新材料帶 S、原牆無散射，三處斜牆一致且採用成功。"""
    import json

    from aosr.gui.plan_corners import (
        candidate_corner_surface, effective_corner_scattering, fill_corner_materials, same_corner_surface,
    )
    from aosr.gui.room_search import adopt_room, stage_one_snapshot
    from aosr.gui.zone_design import DesignSettings, ZoneDesign
    from aosr.materials.library import FixedEntry
    from aosr.materials.scattering import MaterialScattering
    from aosr.materials.scattering_defaults import MATERIAL_SCATTERING_DEFAULT_S

    document = _review1750_scheme().model_dump(mode="json")
    original = _review1750_table()
    replacement = FixedEntry.model_validate({
        "id": "review_swapped_backing", "label": "背牆散射考卷表", "kind": "fixed",
        "material": _review1750_table(2450.0), "scattering": {"value": 0.67, "source": "#1750 背牆考卷自編"},
        "provenance": "literature", "source": "考卷自編", "links": [], "notes": [],
    })
    assert replacement.scattering is not None
    document["scene"]["surface_zones_by_wall"]["y0"][0].update(
        material=replacement.material.model_dump(mode="json"),
        scattering=replacement.scattering.model_dump(mode="json"),
    )
    document["scene"].pop("scattering_by_wall", None)
    if wall_value is not None:
        document["scene"]["scattering_by_wall"] = {"y0": wall_value}
    backing = ZoneDesign.model_validate({"mode": "search", "backing_entry": replacement.id, "backing_wall": original})
    assert backing.backing_scattering is None
    settings = DesignSettings(scheme_id=str(document["scheme_id"]), picked_corners=(),
                              zones={"y0": {"whole_wall": backing}})
    saved_path = tmp_path / "review1750-swapped-backing-scattering.json"
    saved_path.write_text(json.dumps(fill_corner_materials(document, library=(replacement,), settings=settings)),
                          encoding="utf-8")
    saved = Scheme.model_validate_json(saved_path.read_text(encoding="utf-8"))
    candidate = stage_one_snapshot(saved, library=(replacement,), settings=settings)
    adopted = adopt_room(saved, candidate, library=(replacement,), settings=settings)

    surfaces = [candidate_corner_surface(item, "front_left", "y0") for item in (saved, candidate, adopted)]
    assert all(surface is not None and not isinstance(surface[0], float)
               and surface[0].model_dump(mode="json") == original for surface in surfaces)
    assert surfaces[0] == surfaces[1] == surfaces[2]
    expected = MATERIAL_SCATTERING_DEFAULT_S if wall_value is None else wall_value
    for item in (saved, candidate, adopted):
        scattering = effective_corner_scattering(item.scene, "front_left", "y0")
        value = scattering.value if isinstance(scattering, MaterialScattering) else scattering
        assert (MATERIAL_SCATTERING_DEFAULT_S if value is None else value) == expected
        assert same_corner_surface(item.scene, candidate, "front_left", "y0")
    assert candidate.scene.surface_zones_by_wall is not None
    baseline = candidate.scene.surface_zones_by_wall["y0"][0]
    assert baseline.material.model_dump(mode="json") == original and baseline.scattering is None
    assert adopted.scene.surface_zones_by_wall is not None
    retained = adopted.scene.surface_zones_by_wall["y0"][0]
    assert retained.material.model_dump(mode="json") == _review1750_table(2450.0)
    assert retained.scattering == replacement.scattering


def test_review1750_3_picked_mounted_corner_survives_snapshot_and_adoption() -> None:
    """#1750 審查第 3 條：明確指定的貼層斜牆沒有改動，搜尋不拆層、採用不要求重搜。"""
    from aosr.gui.room_search import adopt_room, stage_one_snapshot
    from aosr.gui.zone_design import DesignSettings
    from aosr.geometry.report_plan import PlanCornerMaterial

    document = _review1750_scheme().model_dump(mode="json")
    own = PlanCornerMaterial.model_validate({"material": _review1750_mount(_review1750_table())})
    document["scene"]["plan"]["corner_materials"] = {"front_left": own.model_dump(mode="json")}
    user = Scheme.model_validate(document)
    settings = DesignSettings(scheme_id=user.scheme_id, zones={}, picked_corners=("front_left",))
    candidate = stage_one_snapshot(user, settings=settings)
    assert candidate.scene.plan is not None and candidate.scene.plan.corner_materials is not None
    assert candidate.scene.plan.corner_materials["front_left"] == own
    adopted = adopt_room(user, candidate, settings=settings)
    assert adopted.scene.plan is not None and adopted.scene.plan.corner_materials is not None
    assert adopted.scene.plan.corner_materials["front_left"] == own


def test_review1750_4_search_rejects_ceiling_only_backing_as_side_base() -> None:
    """#1750 審查第 4 條：搜尋側牆底材跟存檔／預覽共用挑法，排除只限天花的實測表。"""
    from aosr.gui.plan_corners import fill_corner_materials
    from aosr.gui.room_search import stage_one_snapshot
    from aosr.gui.zone_design import DesignSettings
    from aosr.materials.library import FixedEntry

    ceiling, wall = _review1750_table(1650.0), _review1750_table(2850.0)
    library = tuple(FixedEntry.model_validate({"id": code, "label": label, "kind": "fixed", "material": material,
        "provenance": "literature", "source": "考卷自編", "links": [], "notes": []})
        for code, label, material in (("review_ceiling", "天花考卷表", ceiling), ("review_side", "側牆考卷表", wall)))
    document = _review1750_scheme(cut=False, conflict=True).model_dump(mode="json")
    document["scene"]["plan"] = plan_document(front={"along_end_m": 0.8, "along_side_m": 0.8})
    cells = document["scene"]["surface_zones_by_wall"]["y0"]
    for cell, material, name in zip(cells, (ceiling, wall), ("auto1", "z2"), strict=True):
        cell.update(material=_review1750_mount(material), id=name)
    settings = DesignSettings(scheme_id=str(document["scheme_id"]), zones={}, picked_corners=())
    filled = Scheme.model_validate(fill_corner_materials(document, library=library, settings=settings))
    assert filled.scene.plan is not None and filled.scene.plan.corner_materials is not None
    expected = filled.scene.plan.corner_materials["front_left"].material
    snapshot = stage_one_snapshot(filled, library=library, settings=settings)
    assert snapshot.scene.surface_zones_by_wall is not None
    assert snapshot.scene.surface_zones_by_wall["y0"][0].material == expected


def test_review1750_5_short_remaining_end_wall_does_not_require_corner_material() -> None:
    """#1750 審查第 5 條：剩餘直牆限制下切不出斜牆，不誤擋合法的無切角房。"""
    import datetime
    from aosr.gui.room_search import room_search_request
    from aosr.gui.zone_design import DesignSettings
    from aosr.geometry.report_plan import plan_limits

    user = _review1750_scheme(cut=False, conflict=True)
    body = {"room_range": {"plan": {
        "side_front_inset_m": {"low": 2.499, "high": 2.5},
        "front_corner_end_m": {"low": 0.1, "high": 0.36},
        "front_corner_side_m": {"low": 0.1, "high": 0.34}}}}
    witness = RoomPlan.model_validate(plan_document(side=(2.499, 0.0), front={"along_end_m": 0.1, "along_side_m": 0.1}))
    assert not witness.plan_walls(user.scene.room_m).shortfalls(plan_limits())
    assert not any(edge.wall == "front_left" for edge in witness.plan_walls(user.scene.room_m).edges(plan_limits()))
    room_search_request(user, body, today=datetime.date(2026, 12, 10), library=(),
                        settings=DesignSettings(scheme_id=user.scheme_id, zones={}, picked_corners=()))


def test_review1750_5_legal_cut_still_requires_corner_material() -> None:
    """#1750 審查第 5 條對照：同樣窄前牆但側腿加長，真的能切斜牆時照樣擋。"""
    import datetime
    from aosr.gui.room_search import RoomSearchRefused, room_search_request
    from aosr.gui.zone_design import DesignSettings
    from aosr.geometry.report_plan import plan_limits

    user = _review1750_scheme(cut=False, conflict=True)
    witness = RoomPlan.model_validate(plan_document(side=(2.499, 0.0), front={"along_end_m": 0.2, "along_side_m": 0.7}))
    assert any(edge.wall == "front_left" for edge in witness.plan_walls(user.scene.room_m).edges(plan_limits()))
    body = {"room_range": {"plan": {"side_front_inset_m": {"low": 2.499, "high": 2.5},
        "front_corner_end_m": {"low": 0.1, "high": 0.36}, "front_corner_side_m": {"low": 0.1, "high": 0.7}}}}
    with pytest.raises(RoomSearchRefused, match="前左角斜牆"):
        room_search_request(user, body, today=datetime.date(2026, 12, 10), library=(),
                            settings=DesignSettings(scheme_id=user.scheme_id, zones={}, picked_corners=()))


def test_review1750_6_depth_only_search_checks_newly_effective_fixed_corners() -> None:
    """#1750 審查第 6 條：只搜房深，固定腿在長房變成有效切角，開跑前就白話拒絕。"""
    import datetime
    from aosr.geometry.shoebox import Room
    from aosr.gui.plan_corners import cut_corners
    from aosr.gui.room_search import RoomSearchRefused, room_search_request
    from aosr.gui.zone_design import DesignSettings

    document = _review1750_scheme(cut=False, conflict=True).model_dump(mode="json")
    document["scene"]["plan"] = plan_document(side=(0.0, 2.5), front={"along_end_m": 0.42, "along_side_m": 0.42})
    user = Scheme.model_validate(document)
    assert not cut_corners(user.scene.plan, user.scene.room_m)
    assert "front_left" in cut_corners(user.scene.plan, Room(10.8, 6.0, 3.0))
    with pytest.raises(RoomSearchRefused, match="前左角斜牆"):
        room_search_request(user, {"room_range": {"Lx": {"low": 7.0, "high": 11.0}}},
                            today=datetime.date(2026, 12, 10), library=(),
                            settings=DesignSettings(scheme_id=user.scheme_id, zones={}, picked_corners=()))
