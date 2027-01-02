"""第一階段比較身分與斜牆挑選（#1446）：挑好的斜牆材料整場固定、不論有沒有切到都算進身分。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from aosr.reporting import fem_slices, stage_one_result as s1
from aosr.geometry.report_plan import RoomPlan
from aosr.scoring.scheme import Scheme
from aosr.reporting.stage_one_walls import own_walls_key, refit_walls
from aosr.search.layout import project_in
from tests.engine import _stage_one_cases as cases
from aosr.reporting import _fem_slices_core  # 求解器住低頻核心（#2000），替身裝在那一支

NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
FRONT_CUT = {"along_end_m": 0.8, "along_side_m": 0.8}
BACK_CUT = {"along_end_m": 0.7, "along_side_m": 0.7}
BASE = {"kind": "constant_impedance", "impedance_pa_s_m": 4000.0}
DOOR = {"kind": "constant_impedance", "impedance_pa_s_m": 9000.0}
USER_PICK = {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}
OTHER_PICK = {"kind": "constant_impedance", "impedance_pa_s_m": 2400.0}

# 改動前主線（d4279d06f）own_walls_key 算出的釘值：沒有挑材料的合法輸入，身分一個位元都不准變。
PINNED_PLAIN_SIX = "own-walls:a0153f511f087a5140324e71ebb0404f149a9fb40d38cfa6e0cbcab429740a06"
PINNED_PARTITIONED = "own-walls:4074cd11efb3dd1168092df3d0b5733ca1c58165502f2cb89a4c8937a2bf87aa"


def _fake_plan_slices(
    *, candidates: Mapping[str, tuple[Mapping[str, object], Mapping[str, object]]],
    frequencies_hz: Sequence[float], frequency_indices: Sequence[int] | None = None, **_: object,
) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
    count = len(frequencies_hz) if frequency_indices is None else len(frequency_indices)
    return {name: {(s, r): (1e-3,) * count for s in sources for r in receivers}
            for name, (sources, receivers) in candidates.items()}


def _plan(
    *, front: dict[str, float] = NO_CUT, back: dict[str, float] = NO_CUT,
    corners: dict[str, object] | None = None,
) -> RoomPlan:
    doc: dict[str, object] = {
        "front_wall": "x0",
        "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": front,
        "front_right": front,
        "back_left": back,
        "back_right": back,
    }
    if corners is not None:
        doc["corner_materials"] = corners
    return RoomPlan.model_validate(doc)


def _snapshot(*, wall_style: str, corners: dict[str, object] | None) -> Scheme:
    base_doc = cases.scheme().model_dump(mode="json")
    room = base_doc["scene"]["room_m"]
    length, height = float(room["Lx"]), float(room["Lz"])
    if wall_style != "six-impedances":
        base_doc["scene"].pop("impedance_pa_s_per_m_by_wall")
        zones: dict[str, list[dict[str, object]]] = {
            wall: [{"area": "whole_wall", "material": BASE}]
            for wall in ("x0", "xL", "y0", "yL", "floor", "ceiling")
        }
        if wall_style == "partitioned-wall":
            zones["y0"] = [
                {"area": "rectangle", "id": "door", "u_m": [2.0, 2.9], "v_m": [0.0, 2.1], "material": DOOR},
                {"area": "rectangle", "id": "auto1", "u_m": [0.0, 2.0], "v_m": [0.0, height], "material": BASE},
                {"area": "rectangle", "id": "auto2", "u_m": [2.9, length], "v_m": [0.0, height], "material": BASE},
                {"area": "rectangle", "id": "auto3", "u_m": [2.0, 2.9], "v_m": [2.1, height], "material": BASE},
            ]
        base_doc["scene"]["surface_zones_by_wall"] = zones
    if corners is not None:
        base_doc["scene"]["plan"] = _plan(corners=corners).model_dump(mode="json")
    return Scheme.model_validate(base_doc)


def _candidate(snapshot: Scheme, plan: RoomPlan | None) -> Scheme:
    raw, short = refit_walls(
        project_in(snapshot, snapshot.scene.room_m, plan, replace_plan=True), snapshot, plan_searched=True,
    )
    assert short == 0.0
    return Scheme.model_validate(raw.model_dump(mode="json"))


@pytest.mark.parametrize("wall_style", ["whole-wall", "partitioned-wall", "six-impedances"])
def test_uncut_and_cut_candidates_share_identity_when_corner_materials_are_picked(
    monkeypatch: pytest.MonkeyPatch, wall_style: str,
) -> None:
    """搜房型同一場裡：沒切角、只切前角、前後都切的候選都帶使用者挑的材料，比較身分完全相同；換挑的材料，身分不同。"""
    picks: dict[str, object] = {"front_left": {"material": USER_PICK}, "back_left": {"material": OTHER_PICK}}
    snapshot = _snapshot(wall_style=wall_style, corners=picks)
    uncut = _candidate(snapshot, None)
    front_cut = _candidate(snapshot, _plan(front=FRONT_CUT))
    both_cut = _candidate(snapshot, _plan(front=FRONT_CUT, back=BACK_CUT))
    assert uncut.scene.plan is not None and uncut.scene.plan.corner_materials is not None
    assert set(uncut.scene.plan.corner_materials) == {"front_left", "back_left"}
    assert front_cut.scene.plan is not None and front_cut.scene.plan.corner_materials is not None
    assert "front_left" in front_cut.scene.plan.corner_materials

    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", _fake_plan_slices)
    res_uncut = s1.run_stage_one(
        uncut, shards=cases.shards(monkeypatch, uncut, solver=_fake_plan_slices), **cases.run_kwargs(),
    )
    res_front = s1.run_stage_one(
        front_cut, shards=cases.shards(monkeypatch, front_cut, solver=_fake_plan_slices), **cases.run_kwargs(),
    )
    res_both = s1.run_stage_one(
        both_cut, shards=cases.shards(monkeypatch, both_cut, solver=_fake_plan_slices), **cases.run_kwargs(),
    )

    id_uncut = s1.stage_one_comparison_identity(res_uncut)
    id_front = s1.stage_one_comparison_identity(res_front)
    id_both = s1.stage_one_comparison_identity(res_both)
    assert s1.identity_differences(id_uncut, id_front) == ()
    assert s1.identity_differences(id_uncut, id_both) == ()

    changed_snapshot = _snapshot(wall_style=wall_style, corners={"front_left": {"material": OTHER_PICK}})
    changed_uncut = _candidate(changed_snapshot, None)
    changed_front = _candidate(changed_snapshot, _plan(front=FRONT_CUT))
    res_changed_uncut = s1.run_stage_one(
        changed_uncut, shards=cases.shards(monkeypatch, changed_uncut, solver=_fake_plan_slices), **cases.run_kwargs(),
    )
    res_changed_front = s1.run_stage_one(
        changed_front, shards=cases.shards(monkeypatch, changed_front, solver=_fake_plan_slices), **cases.run_kwargs(),
    )
    id_changed_uncut = s1.stage_one_comparison_identity(res_changed_uncut)
    id_changed_front = s1.stage_one_comparison_identity(res_changed_front)
    assert s1.identity_differences(id_changed_uncut, id_changed_front) == ()
    assert s1.identity_differences(id_uncut, id_changed_uncut) == ("牆面與空氣假設",)
    assert s1.identity_differences(id_front, id_changed_front) == ("牆面與空氣假設",)


def test_unpicked_scheme_identity_matches_pre_change_baseline() -> None:
    """考卷 3 釘值題：沒有挑任何材料的合法輸入，own_walls_key 跟改動前主線（d4279d06f）逐位相同。"""
    assert own_walls_key(cases.scheme()) == PINNED_PLAIN_SIX
    partitioned = _snapshot(wall_style="partitioned-wall", corners=None)
    assert own_walls_key(partitioned) == PINNED_PARTITIONED
    doc = partitioned.model_dump(mode="json")
    doc["scene"]["plan"] = _plan(front=FRONT_CUT, corners={"front_left": {"material": BASE}}).model_dump(mode="json")
    auto_cut = Scheme.model_validate(doc)
    assert own_walls_key(auto_cut) == PINNED_PARTITIONED
