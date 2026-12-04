"""不規則房換尺寸時，門窗被平面裁掉一截就算放不下（逐塊審主線第六步 Astra 高 6b-02）。

修前搜尋只拿外框牆寬判門窗放不放得下：兩側內縮的房間前牆比外框短，2 m² 的窗被裁成 1.2 m² 照樣送進有限元素，
判定的放不下量卻是 0（使用者指定的窗只蓋到一部分，那一題的牆跟原房不是同一間）。
"""
from __future__ import annotations

import pytest

from aosr.geometry.shoebox import Room
from aosr.physics.zone_fill import Box, fill_wall
from aosr.reporting.scheme import Scheme
from aosr.reporting.stage_one_walls import refit_walls
from aosr.search.layout import project_in
from tests.engine.test_stage_one_own_walls import zoned_project

WALL = {"kind": "constant_impedance", "impedance_pa_s_m": 2500.0}
GLASS = {"kind": "constant_impedance", "impedance_pa_s_m": 800.0}
CORNER = {"along_end_m": 0.0, "along_side_m": 0.0}


def _inset_project(inset_m: float) -> Scheme:
    """6×4×3 的房間、前牆 x0（寬 4 m）兩側各內縮 ``inset_m``；前牆中間一扇 2×1 m 的窗（u 1–3、v 1–2），其餘補滿。"""
    document = zoned_project().model_dump(mode="json")
    boxes = fill_wall("x0", 4.0, 3.0, [Box("window", (1.0, 3.0), (1.0, 2.0))], min_side_m=0.001).zones
    walls: dict[str, list[dict[str, object]]] = {
        wall: [{"area": "whole_wall", "material": WALL}] for wall in ("floor", "ceiling", "xL", "y0", "yL")}
    walls["x0"] = [{"area": "rectangle", "id": box.id, "u_m": list(box.u_m), "v_m": list(box.v_m),
                    "material": GLASS if box.id == "window" else WALL} for box in boxes]
    side = {"front_inset_m": inset_m, "back_inset_m": inset_m}
    document["scene"]["surface_zones_by_wall"] = walls
    document["scene"]["plan"] = {"front_wall": "x0", "left": side, "right": side, "front_left": CORNER,
                                 "front_right": CORNER, "back_left": CORNER, "back_right": CORNER}
    return Scheme.model_validate(document)


def test_a_window_cut_by_the_plan_after_shrinking_is_reported_short() -> None:
    project = _inset_project(0.8)
    _, short = refit_walls(project_in(project, Room(6.0, 4.0, 3.0)))
    assert short == 0.0  # 原尺寸：前牆 0.8–3.2 m，窗 1–3 m 整扇在牆上
    _, short = refit_walls(project_in(project, Room(6.0, 3.0, 3.0)))
    # 房寬 3 m：前牆只剩 0.8–2.2 m，窗被裁掉 0.8 m 寬（0.8 m² ÷ 窗高 1 m）。
    assert short == pytest.approx(0.8, abs=1e-9)


def test_a_rectangular_room_is_not_affected() -> None:
    project = _inset_project(0.0)
    _, short = refit_walls(project_in(project, Room(6.0, 3.0, 3.0)))
    assert short == 0.0
