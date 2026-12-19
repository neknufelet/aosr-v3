"""非長方形房間反射時間窗的窗外證明（#2020）：切角、斜側牆的房間要證得出完整，而且一條窗內路徑都不漏。

舊的剪枝只看「鏡像源離接收點多遠」：在前切角、斜側牆之間來回鏡射的鏡像源一直停在上限內，雖然第 5 階以上
已經沒有任何有效路徑，補到支援上限照樣證不出來（``bound_m is None``）。

裁判有兩個，都不經過新剪枝：
- :func:`_reference`：只用距離剪枝的鏡像樹一路追到第 8 階（距離剪枝本身有證明：路徑總長不小於接收點到它
  每一個中間鏡像源的距離），列出每一階上限內的全部有效路徑。
- :func:`~aosr.physics.shell_paths.shell_path_table`：不剪枝的完整路徑表（到第 6 階），驗下界。
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.shell_faces import ShellFaces
from aosr.geometry.shoebox import Point, Room
from aosr.physics import shell_paths
from aosr.physics.room_paths import SUPPORTED_MAX_ORDER, image_source_paths
from aosr.physics.shell_paths import ShellPathTable, shell_path_table, shell_window_paths
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.validation import checked_scheme_inputs
from aosr.scoring import _six_category_plan as stage_three
from aosr.scoring.contract import EvaluationState, QualityCategory, ReflectionsAndEchoPayload
from aosr.scoring.contract_base import MetricState
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import _run, _with_plan

WINDOW_S = 0.020
SOUND_SPEED_M_S = 343.0
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
ISSUE_ROOM = Room(7.1, 5.24, 3.49)
CONTROL_ROOM = Room(6.3, 4.1, 2.9)
# 控制方案（test_scheme_pipeline._scheme）的兩支喇叭與兩個聽位。
LEFT, RIGHT = (1.15, 0.95, 1.2), (0.6, 3.6, 1.25)
MAIN, FRONT = (4.35, 2.05, 1.05), (3.3, 1.6, 1.05)


def _plan(**update: object) -> RoomPlan:
    document: dict[str, object] = {
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT}
    document.update(update)
    return RoomPlan.model_validate(document)


def _side(front: float, back: float) -> dict[str, float]:
    return {"front_inset_m": front, "back_inset_m": back}


def _cut(end: float, side: float) -> dict[str, float]:
    return {"along_end_m": end, "along_side_m": side}


# #2020 那間：前左右切角＋兩面側牆前後推不一樣（微斜）。
ISSUE_PLAN = _plan(left=_side(0.32, 0.20), right=_side(0.32, 0.20),
                   front_left=_cut(0.37, 0.49), front_right=_cut(0.37, 0.49))
SKEW_PLAN = _plan(left=_side(0.4, 0.0), right=_side(0.4, 0.0), front_left=_cut(0.3, 0.5), front_right=_cut(0.3, 0.5))
STEEP_PLAN = _plan(left=_side(0.6, 0.0), right=_side(0.1, 0.3), front_left=_cut(0.5, 0.3))
ONE_SIDE_PLAN = _plan(left=_side(0.25, 0.0), front_left=_cut(0.45, 0.6))
FOUR_PLAN = _plan(front_left=_cut(0.4, 0.3), front_right=_cut(0.4, 0.3), back_left=_cut(0.5, 0.6),
                  back_right=_cut(0.5, 0.6))
FOUR_SKEW_PLAN = _plan(left=_side(0.25, 0.0), right=_side(0.25, 0.0), front_left=_cut(0.4, 0.3),
                       front_right=_cut(0.4, 0.3), back_left=_cut(0.5, 0.6), back_right=_cut(0.5, 0.6))
ONE_BACK_PLAN = _plan(back_right=_cut(0.6, 0.9))
ONE_SKEW_PLAN = _plan(left=_side(0.15, 0.0), right=_side(0.1, 0.2), back_left=_cut(0.5, 0.4))

# 舊剪枝在這幾組補到第 8 階都證不出來（origin/main b1217ea17 實跑）：前切角＋斜側牆、斜側牆、前後四角都切、只切一角。
UNPROVABLE_BEFORE = {
    "issue-left": (ISSUE_PLAN, ISSUE_ROOM, (0.42, 1.46, 0.80), (2.92, 2.62, 1.05), 3),
    "issue-right": (ISSUE_PLAN, ISSUE_ROOM, (0.42, 3.78, 0.80), (2.92, 2.62, 1.05), 3),
    "issue-from-1": (ISSUE_PLAN, ISSUE_ROOM, (0.42, 1.46, 0.80), (2.92, 2.62, 1.05), 1),
    "control-left-main": (ISSUE_PLAN, CONTROL_ROOM, LEFT, MAIN, 3),
    "control-right-main": (ISSUE_PLAN, CONTROL_ROOM, RIGHT, MAIN, 3),
    "control-right-front": (ISSUE_PLAN, CONTROL_ROOM, RIGHT, FRONT, 3),
    "skew-left-main": (SKEW_PLAN, CONTROL_ROOM, LEFT, MAIN, 3),
    "skew-left-front": (SKEW_PLAN, CONTROL_ROOM, LEFT, FRONT, 1),
    "skew-right-front": (SKEW_PLAN, CONTROL_ROOM, RIGHT, FRONT, 3),
    "four-corners": (FOUR_PLAN, CONTROL_ROOM, (0.41, 3.05, 1.3), (3.9, 1.56, 1.01), 3),
    "four-corners-skew": (FOUR_SKEW_PLAN, CONTROL_ROOM, (0.99, 0.51, 1.32), (2.96, 1.47, 1.25), 3),
    "one-back-corner": (ONE_BACK_PLAN, CONTROL_ROOM, (1.61, 0.56, 0.96), (4.63, 3.16, 1.15), 3),
    "one-back-corner-far": (ONE_BACK_PLAN, CONTROL_ROOM, (1.86, 0.68, 1.35), (5.13, 2.37, 1.07), 3),
    "one-corner-skew": (ONE_SKEW_PLAN, CONTROL_ROOM, (0.56, 1.45, 1.39), (5.42, 1.26, 1.19), 3),
}
# 舊剪枝本來就證得出的（四角都切、單邊切角、陡斜牆）：窗內的列一條都不准變。
PROVABLE_BEFORE = {
    "steep-left-main": (STEEP_PLAN, CONTROL_ROOM, LEFT, MAIN, 3),
    "one-side-right-main": (ONE_SIDE_PLAN, CONTROL_ROOM, RIGHT, MAIN, 3),
    "four-corners-provable": (_plan(left=_side(0.2, 0.1), right=_side(0.2, 0.1), front_left=_cut(0.5, 0.5),
                           front_right=_cut(0.5, 0.5), back_left=_cut(0.6, 0.4), back_right=_cut(0.6, 0.4)),
                     CONTROL_ROOM, LEFT, MAIN, 3),
    "one-corner": (_plan(front_left=_cut(0.6, 0.6)), CONTROL_ROOM, LEFT, FRONT, 1),
}
ALL_CASES = {**UNPROVABLE_BEFORE, **PROVABLE_BEFORE}

Row = tuple[int, tuple[int, ...]]


def _limit(source: tuple[float, float, float], receiver: tuple[float, float, float]) -> float:
    """產品那一格的剪枝上限（plan_window_rows、_six_category_plan.plan_pair 同一個算法）。"""
    direct_delay = math.dist(source, receiver) / SOUND_SPEED_M_S
    return (direct_delay + WINDOW_S) * SOUND_SPEED_M_S + SHELL_GEOMETRY_TOL_M


def _rows(table: ShellPathTable, keep: np.ndarray) -> dict[Row, tuple[float, tuple[float, ...], tuple[float, ...]]]:
    """（階數, 平面序列）→（總長, 每次反彈的入射角餘弦, 反射點）；逐位比用。"""
    found: dict[Row, tuple[float, tuple[float, ...], tuple[float, ...]]] = {}
    for index in np.flatnonzero(keep):
        order = int(table.order[index])
        key = (order, tuple(int(p) for p in table.bounce_plane[index, :order]))
        assert key not in found
        found[key] = (float(table.dist_m[index]), tuple(float(c) for c in table.bounce_cos[index, :order]),
                      tuple(float(x) for x in table.bounce_points[index, :order].ravel()))
    return found


def _reference(faces: ShellFaces, source: tuple[float, float, float],
               receiver: tuple[float, float, float], limit: float) -> dict[int, dict[Row, float]]:
    """只用距離剪枝（有證明的那一條）一路追到第 8 階：每一階上限內的全部有效路徑。"""
    src, rcv = np.asarray(source), np.asarray(receiver)
    level = shell_paths._Level(np.zeros((1, 0), dtype=np.int64), src[None, None, :].copy())
    every: dict[int, dict[Row, float]] = {}
    for order in range(1, SUPPORTED_MAX_ORDER + 1):
        mirrored = shell_paths._mirror(level, faces, 10**8)
        assert mirrored is not None
        near = np.linalg.norm(mirrored.images[:, -1, :] - rcv[None, :], axis=1) <= limit
        level = shell_paths._Level(mirrored.chains[near], mirrored.images[near])
        traced = shell_paths._trace(level, rcv, src, faces, SHELL_GEOMETRY_TOL_M)
        keep = shell_paths._distinct(level, traced, SHELL_GEOMETRY_TOL_M)
        every[order] = {(order, tuple(int(p) for p in level.chains[i])):
                        float(np.linalg.norm(rcv - level.images[i, -1, :])) for i in keep}
    return every


@pytest.mark.parametrize(("room", "plan", "source", "receiver"), [
    (Room(4.0, 4.0, 3.0), _plan(), (1.0, 1.0, 1.5), (2.0, 2.0, 1.5)),  # 牆角同一點連撞兩面
    (ISSUE_ROOM, ISSUE_PLAN, (0.42, 1.46, 0.80), (2.92, 2.62, 1.05)),
    (CONTROL_ROOM, FOUR_SKEW_PLAN, (0.99, 0.51, 1.32), (2.96, 1.47, 1.25)),
])
def test_every_valid_reflection_point_lies_in_its_beam_window(room: Room, plan: RoomPlan, source: tuple[float, float, float],
                                                              receiver: tuple[float, float, float]) -> None:
    """抓：光束窗不是有效路徑反射點的超集（剪枝的證明不成立）。不剪枝的完整路徑表到第 4 階，每一條有效路徑、每一個前綴，
    那個前綴的窗都沒被切空，而且第 j 個反射點落在第 j 個窗裡（不另加餘裕；窗自己多讓的容差就是要蓋這個）。"""
    faces = plan_faces(PlanRoom.of(plan, room))
    full = shell_path_table(faces, source, receiver, max_order=4, tol_m=SHELL_GEOMETRY_TOL_M)
    span = float(full.dist_m.max()) + float(np.abs(faces.corners).max()) * 4.0 + float(np.abs(receiver).max())
    hulls = shell_paths._plane_hulls(faces, SHELL_GEOMETRY_TOL_M)
    level = shell_paths._Level(np.zeros((1, 0), dtype=np.int64), np.asarray(source, dtype=np.float64)[None, None, :])
    windows: shell_paths._Windows | None = None
    found: dict[tuple[int, ...], np.ndarray] = {}
    for _order in range(4):
        mirrored = shell_paths._mirror(level, faces, 10**8)
        assert mirrored is not None
        windows = shell_paths._child_windows(mirrored, windows, hulls, faces, tol_m=SHELL_GEOMETRY_TOL_M, span_m=span)
        lit = windows.count > 0
        assert mirrored.parent is not None
        level = shell_paths._Level(mirrored.chains[lit], mirrored.images[lit], mirrored.parent[lit])
        windows = windows.take(lit)
        for chain, points, count in zip(level.chains, windows.points, windows.count, strict=True):
            found[tuple(int(p) for p in chain)] = points[:count]
    checked = 0
    for index in range(1, full.path_count):
        order = int(full.order[index])
        planes = tuple(int(p) for p in full.bounce_plane[index, :order])
        for j in range(1, order + 1):
            polygon = found.get(planes[:j])
            assert polygon is not None, (planes, j)
            normal = faces.plane_normals[planes[j - 1]]
            point = full.bounce_points[index, j - 1]
            turn = np.cross(np.roll(polygon, -1, axis=0) - polygon, point[None, :] - polygon) @ normal
            assert bool((turn >= 0.0).all()), (planes, j, float(turn.min()))
            checked += 1
    assert checked > 100


@pytest.mark.parametrize("name", sorted(UNPROVABLE_BEFORE))
def test_cut_and_skewed_window_is_proved_complete(name: str) -> None:
    """抓：切角、斜側牆的房間第 5 階以上明明沒有有效路徑，時間窗補到第 8 階還是證不出完整（#2020）。"""
    plan, room, source, receiver, k = UNPROVABLE_BEFORE[name]
    limit = _limit(source, receiver)
    found = shell_window_paths(plan_faces(PlanRoom.of(plan, room)), source, receiver, from_order=k, max_length_m=limit,
                               max_order=SUPPORTED_MAX_ORDER, tol_m=SHELL_GEOMETRY_TOL_M)
    assert found.bound_m is not None and found.bound_m > limit, (found.reached_order, found.bound_m)
    assert found.reached_order < SUPPORTED_MAX_ORDER


@pytest.mark.parametrize("name", sorted(ALL_CASES))
def test_window_rows_match_the_distance_only_tree_to_the_supported_order(name: str) -> None:
    """抓：新剪枝剪掉了一條窗內的有效路徑、多收一條，或證完整的那一階以上其實還有窗內路徑。

    裁判是只用距離剪枝的鏡像樹，一路追到第 8 階：補到的那幾階逐條（平面序列、總長、餘弦、反射點）逐位相同，
    補到的階數以上到第 8 階裁判一條都沒有。
    """
    plan, room, source, receiver, k = ALL_CASES[name]
    faces = plan_faces(PlanRoom.of(plan, room))
    limit = _limit(source, receiver)
    found = shell_window_paths(faces, source, receiver, from_order=k, max_length_m=limit,
                               max_order=SUPPORTED_MAX_ORDER, tol_m=SHELL_GEOMETRY_TOL_M)
    reference = _reference(faces, source, receiver, limit)
    assert found.bound_m is not None and found.reached_order < SUPPORTED_MAX_ORDER
    expected = {key: value for order in range(k + 1, found.reached_order + 1) for key, value in reference[order].items()}
    rows = _rows(found.table, found.table.order > 0)
    assert {key: value[0] for key, value in rows.items()} == expected
    for order in range(found.reached_order + 1, SUPPORTED_MAX_ORDER + 1):
        assert not reference[order], (order, sorted(reference[order].items())[:3])


@pytest.mark.parametrize("name", sorted(ALL_CASES))
def test_window_bound_and_rows_hold_against_the_full_path_table(name: str) -> None:
    """抓：下界不是真的下界（比補到的階數高的有效路徑有一條比下界短），或補算列跟不剪枝的完整路徑表不是逐位相同。

    完整路徑表到第 6 階（8～9 個平面第 6 階約十幾萬個鏡像源，再上去會撞保險絲）；第 7、8 階由上一題的裁判守。
    """
    plan, room, source, receiver, k = ALL_CASES[name]
    faces = plan_faces(PlanRoom.of(plan, room))
    limit = _limit(source, receiver)
    found = shell_window_paths(faces, source, receiver, from_order=k, max_length_m=limit,
                               max_order=SUPPORTED_MAX_ORDER, tol_m=SHELL_GEOMETRY_TOL_M)
    assert found.bound_m is not None
    top = min(6, found.reached_order + 2)
    full = shell_path_table(faces, source, receiver, max_order=top, tol_m=SHELL_GEOMETRY_TOL_M)
    inside = (full.order > k) & (full.order <= found.reached_order) & (full.dist_m <= limit)
    assert _rows(found.table, found.table.order > 0) == _rows(full, inside)
    higher = full.dist_m[full.order > found.reached_order]
    if top > found.reached_order:
        assert higher.size and float(higher.min()) >= found.bound_m > limit


def test_path_exactly_on_the_window_edge_is_kept() -> None:
    """抓：剛好在上限上的那一條（總長正好等於上限）被新剪枝剪掉。上限取 #2020 那間 20 ms 窗內第 4 階最長那一條的總長。"""
    plan, room, source, receiver, _k = UNPROVABLE_BEFORE["issue-left"]
    faces = plan_faces(PlanRoom.of(plan, room))
    full = shell_path_table(faces, source, receiver, max_order=4, tol_m=SHELL_GEOMETRY_TOL_M)
    fourth = np.flatnonzero((full.order == 4) & (full.dist_m <= _limit(source, receiver)))
    assert fourth.size
    edge = int(fourth[np.argmax(full.dist_m[fourth])])
    limit = float(full.dist_m[edge])
    found = shell_window_paths(faces, source, receiver, from_order=3, max_length_m=limit,
                               max_order=SUPPORTED_MAX_ORDER, tol_m=SHELL_GEOMETRY_TOL_M)
    expected = _rows(full, (full.order == 4) & (full.dist_m <= limit))
    assert {key: value for key, value in _rows(found.table, found.table.order > 0).items() if key[0] == 4} == expected
    assert (4, tuple(int(p) for p in full.bounce_plane[edge, :4])) in expected
    assert found.bound_m is not None and found.bound_m > limit


@pytest.mark.parametrize(("room", "source", "receiver", "k"), [
    (Room(4.0, 4.0, 3.0), (1.0, 1.0, 1.5), (2.0, 2.0, 1.5), 1),  # 牆角同一點連撞兩面（#305）
    (CONTROL_ROOM, LEFT, MAIN, 3),
    (Room(10.0, 8.0, 6.0), (0.25, 4.0, 3.0), (7.7, 4.0, 3.0), 1),
])
def test_flat_plan_window_matches_the_box_image_sources(room: Room, source: tuple[float, float, float],
                                                        receiver: tuple[float, float, float], k: int) -> None:
    """抓：沒推沒切的平面（長方體）補算列跟長方體鏡像法對不上，或長方體窗外還有路徑卻被當成完整。"""
    faces = plan_faces(PlanRoom.of(_plan(), room))
    limit = _limit(source, receiver)
    found = shell_window_paths(faces, source, receiver, from_order=k, max_length_m=limit,
                               max_order=SUPPORTED_MAX_ORDER, tol_m=SHELL_GEOMETRY_TOL_M)
    assert found.bound_m is not None and found.bound_m > limit
    box = image_source_paths(room, Point(*source), Point(*receiver), SOUND_SPEED_M_S, max_order=SUPPORTED_MAX_ORDER)
    for order in range(k + 1, SUPPORTED_MAX_ORDER + 1):
        shell = np.sort(found.table.dist_m[found.table.order == order])
        expected = np.sort([path.dist_m for path in box if path.order == order and path.dist_m <= limit])
        assert shell.shape == expected.shape and np.allclose(shell, expected, rtol=1e-12, atol=0.0), order
    later = [path.dist_m for path in box if path.order > found.reached_order]
    assert later and min(later) >= found.bound_m * (1.0 - 1e-12)


@pytest.mark.parametrize(("max_order", "extra_m"), [(4, 0.0), (5, 12.0)])
def test_window_that_cannot_be_proved_stays_not_provable(max_order: int, extra_m: float) -> None:
    """抓：證不出來的也被說成完整。上限太低（第 4 階還有窗內路徑），或窗開大到第 5 階還有窗內路徑，都要照實回 None。"""
    plan, room, source, receiver, k = UNPROVABLE_BEFORE["issue-left"]
    faces = plan_faces(PlanRoom.of(plan, room))
    limit = _limit(source, receiver) + extra_m
    found = shell_window_paths(faces, source, receiver, from_order=k, max_length_m=limit, max_order=max_order,
                               tol_m=SHELL_GEOMETRY_TOL_M)
    assert found.bound_m is None and found.reached_order == max_order
    full = shell_path_table(faces, source, receiver, max_order=max_order, tol_m=SHELL_GEOMETRY_TOL_M)
    inside = (full.order > k) & (full.dist_m <= limit)
    assert bool((inside & (full.order == max_order)).any())
    assert _rows(found.table, found.table.order > 0) == _rows(full, inside)


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _issue_scheme() -> Scheme:
    """控制方案配 #2020 那種平面（前左右切角、側牆微斜），斜牆各給一個固定材質（第三階段要）。"""
    corners: Mapping[str, object] = {
        "front_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1300.0}},
        "front_right": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 2100.0}}}
    plan = RoomPlan.model_validate({**ISSUE_PLAN.model_dump(mode="json"), "corner_materials": corners})
    return _with_plan(_scheme("wall-1"), plan)


def test_cut_and_skewed_room_scores_reflections(capabilities: CapabilityTable) -> None:
    """抓：切角＋斜側牆的房間整套跑完，反射那一類因為窗外證不出來變成算不了（#2020 老闆看到的「未提供」）。"""
    result = _run(_issue_scheme(), capabilities)
    reflections = next(item for item in result.candidate.evaluations
                       if item.category is QualityCategory.REFLECTIONS_AND_ECHO)
    assert reflections.state is EvaluationState.MEASURED, reflections.reason_codes
    assert isinstance(reflections.payload, ReflectionsAndEchoPayload)
    assert {channel.coverage for channel in reflections.payload.channels} == {"complete"}
    assert {channel.state for channel in reflections.payload.channels} == {MetricState.MEASURED}


def test_stage_three_plan_pair_proves_the_window(capabilities: CapabilityTable) -> None:
    """抓：第三階段非長方形那一路（_six_category_plan.plan_pair）共用同一支補算，窗外下界照樣是 None。"""
    scheme = _issue_scheme()
    _, pairs = checked_scheme_inputs(scheme, capabilities=capabilities, directivity=DIRECTIVITY)
    item = pairs["left", "main"][1]
    shell = stage_three.plan_shell(item, ("floor", "ceiling", "x0", "xL", "y0", "yL"))
    pair = stage_three.plan_pair(shell, item, (500.0, 1000.0), item.density_kg_m3 * item.sound_speed_m_s, None,
                                 window_s=WINDOW_S)
    assert pair.coverage is not None
    reached, _direct, bound = pair.coverage
    assert bound is not None and bound > WINDOW_S and reached < SUPPORTED_MAX_ORDER
