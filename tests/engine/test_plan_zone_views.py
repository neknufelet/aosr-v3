"""非長方形房間結果頁的反射圖標哪一區，要跟求解實際命中的那一區一樣（#1454、#1458 回頭審）。

結果頁以前自己拿反彈點去分區清單裡重猜：反彈點正好落在兩區的界線上時，牆頂交線的浮點進位讓它猜不到（整頁拋錯），
或猜到隔壁那一區（求解用 a 的材料、頁面標 b）。現在照路徑表那一支命中的圖層帶過去。
"""
from __future__ import annotations

from typing import cast

import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry.plan_zones import plan_wall_of, zone_of
from aosr.physics.shell_paths import shell_path_table
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces, report_wall_name
from aosr.reporting.scheme import Scheme
from tests.engine._surface_zone_cases import NEW, zone_document
from tests.engine.test_run_views_plan import _views
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan

SOURCE = (1.0, 1.0)
SEAT = (1.0, 3.0)


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _scheme(height_m: float, wall: str, zones: list[tuple[str, tuple[float, float], tuple[float, float], float]],
            source: tuple[float, float], seat: tuple[float, float]) -> Scheme:
    """``wall`` 換成給的分區（區名、u、v、阻抗）；左喇叭與主位放在 ``source``、``seat``，同一個高度。"""
    document = zone_document() | {"scheme_id": "zone-boundary"}
    scene = cast(dict[str, object], document["scene"])
    scene_zones = cast(dict[str, object], scene[NEW])
    scene_zones[wall] = [{"area": "rectangle", "id": name, "u_m": list(u), "v_m": list(v),
                          "material": {"kind": "constant_impedance", "impedance_pa_s_m": value}}
                         for name, u, v, value in zones]
    document["speakers"] = {"left": {"x": source[0], "y": source[1], "z": height_m},
                            "right": {"x": 1.0, "y": 3.6, "z": height_m}}
    receiver_set = cast(dict[str, list[dict[str, object]]], document["receiver_set"])
    offsets = {"front": (-0.1, 0, 0), "back": (0.1, 0, 0), "left": (0, -0.1, 0), "right": (0, 0.1, 0),
               "up": (0, 0, 0.1), "down": (0, 0, -0.1)}
    for point in receiver_set["points"]:
        dx, dy, dz = offsets.get(str(point["receiver_id"]), (0.0, 0.0, 0.0))
        point["position_m"] = [seat[0] + dx, seat[1] + dy, height_m + dz]
    return _with_plan(Scheme.model_validate(document), _plan(back_left=BACK_CUT, back_right=BACK_CUT))


def _front(split_m: float) -> list[tuple[str, tuple[float, float], tuple[float, float], float]]:
    """前牆（x0）沿 y=``split_m`` 分 a、b 兩區：左喇叭與主位對稱放在分界兩邊，前牆那條一次反射正好打在分界上。"""
    return [("a", (0.0, split_m), (0.0, 3.0), 900.0), ("b", (split_m, 4.0), (0.0, 3.0), 4000.0)]


# 天花沿 x=5.20005 分 a、b：後兩角切 0.8，切角在側牆上的頂點是 x=5.2，求解把區界貼到 5.2；
# 喇叭與主位都在 x=5.20002，天花那條一次反射打在 5.2 與 5.20005 之間——求解打到 b，照分區清單重猜會猜成 a。
CEILING = [("a", (0.0, 5.20005), (0.0, 4.0), 900.0), ("b", (5.20005, 6.0), (0.0, 4.0), 4000.0)]


@pytest.mark.parametrize(("height_m", "wall", "zones", "source", "seat"), [
    (1.5, "x0", _front(2.0), SOURCE, SEAT),
    (1.2, "x0", _front(2.0), SOURCE, SEAT),
    (1.5, "ceiling", CEILING, (5.20002, 1.5), (5.20002, 2.5)),
], ids=["front-1.5", "front-1.2", "ceiling-near-vertex"])
def test_reflection_map_names_the_zone_the_solver_hit(
        capabilities: CapabilityTable, height_m: float, wall: str,
        zones: list[tuple[str, tuple[float, float], tuple[float, float], float]],
        source: tuple[float, float], seat: tuple[float, float]) -> None:
    """抓：高 1.5 時結果頁整頁拋錯；高 1.2 時求解打到 a、頁面標 b；區界貼到切角頂點時求解打到 b、頁面標 a。"""
    scheme = _scheme(height_m, wall, zones, source, seat)
    views = _views(_run(scheme, capabilities), capabilities)
    pair = next(item for item in views.reflections.pairs if item.speaker_id == "left" and item.receiver_id == "main")
    shown = [path.zones[0] for path in pair.paths if path.order == 1 and path.via == (wall,)]
    plan, room = scheme.scene.plan, scheme.scene.room_m
    assert plan is not None
    shell = PlanRoom.of(plan, room, scheme.scene.surface_zones_by_wall)
    main = next(point.position_m for point in scheme.receiver_set.points if point.receiver_id == "main")
    table = shell_path_table(plan_faces(shell), (source[0], source[1], height_m), main, max_order=1,
                             tol_m=SHELL_GEOMETRY_TOL_M)
    hit = [table.layers[int(table.bounce_layer[index, 0])] for index in range(table.path_count)
           if int(table.order[index]) == 1
           and report_wall_name(shell, table.layers[int(table.bounce_layer[index, 0])]) == wall]
    assert len(hit) == 1
    assert shown == [((wall, zone_of(hit[0])),)]
    if wall == "ceiling":
        assert zone_of(hit[0]) == "b"
