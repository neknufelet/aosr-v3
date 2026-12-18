"""固定側反射板（#2013）第 1 輪審查 F3：非長方形房間也要回報左片離左側牆、右片離右側牆的實際淨距。

以前非長方形房間只回「離最近的牆面」：前後牆更近時兩片都只報後牆距離，核准規格要的左右側牆淨距不見了。
現在側牆淨距一律量到那一側側牆的牆段（板邊或牆段端點最近的那一處），最近牆面另列為補充，兩個都看得到、不混淆。
期望值都用平面座標手算（參考房 6×4×3、前牆 x0，平面框就是房間座標：x 離前牆、y 從左側牆量起）。
"""
from __future__ import annotations

import math

import pytest

from aosr.config.precision_contracts import default_precision_contracts_path, furniture_contact_rel
from aosr.reporting.furniture_display import side_panel_clearance_lines
from aosr.reporting.furniture_layout import furniture_boxes, side_panel_wall_clearances
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import furniture_problems
from tests.engine._side_panel_cases import panel_document, panel_pair

CONTACT_REL = furniture_contact_rel(default_precision_contracts_path())
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
STRAIGHT = {"front_inset_m": 0.0, "back_inset_m": 0.0}


def plan(*, left: dict[str, float] = STRAIGHT, front_left: dict[str, float] = NO_CUT) -> dict[str, object]:
    return {"front_wall": "x0", "left": left, "right": STRAIGHT, "front_left": front_left,
            "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT}


def scheme_in(room_plan: dict[str, object], **pair: object) -> Scheme:
    document = panel_document(panel_pair(**pair))
    scene = document["scene"]
    assert isinstance(scene, dict)
    scene["plan"] = room_plan
    scheme = Scheme.model_validate(document)
    assert furniture_problems(scheme) == ()
    return scheme


def clearances(scheme: Scheme) -> list[tuple[str, str, float, str, float | None]]:
    rows = side_panel_wall_clearances(scheme, furniture_boxes(scheme, contact_rel=CONTACT_REL))
    return [(row.furniture_id, row.side, row.clearance_m, row.nearest_wall, row.nearest_wall_m) for row in rows]


def test_cut_room_reports_each_side_wall_and_the_nearer_back_wall() -> None:
    """F3 反例（審查 wall.py）：只切左前角，板前距 5.47、軸距 1、不轉。左片 y 0.875～0.925、右片 2.875～2.925，
    板的 x 到 5.97、離後牆 0.03。以前兩片都只報後牆 0.030，左右側牆淨距 0.875、1.075 不見了。"""
    scheme = scheme_in(plan(front_left={"along_end_m": 1.8, "along_side_m": 1.8}),
                       distance_from_front_wall_m=5.47, offset_from_axis_m=1.0, yaw_deg=0.0, tilt_deg=0.0)
    rows = clearances(scheme)
    assert [(item, side, nearest) for item, side, _, nearest, _ in rows] == [
        ("sp-left", "left", "nearest_plan_wall"), ("sp-right", "right", "nearest_plan_wall")]
    assert rows[0][2] == pytest.approx(0.875, abs=1e-12)
    assert rows[1][2] == pytest.approx(4.0 - 2.925, abs=1e-12)
    assert rows[0][4] == pytest.approx(6.0 - 5.97, abs=1e-12)
    assert rows[1][4] == pytest.approx(6.0 - 5.97, abs=1e-12)
    assert side_panel_clearance_lines(scheme) == (
        "側板 sp-left（左片）離它那一側側牆淨距 0.875 m；離最近的牆面（含切角斜牆）淨距 0.030 m",
        "側板 sp-right（右片）離它那一側側牆淨距 1.075 m；離最近的牆面（含切角斜牆）淨距 0.030 m")


def test_slanted_side_wall_is_measured_square_to_the_wall() -> None:
    """左側牆後端往內推 0.4：牆是 (0, 0)→(6, 0.4) 的斜線。左片最靠牆的角 (2.5, 0.875) 垂直量到斜牆；
    側牆就是最近的牆，不另列補充。抓：只量 y 方向（會多報）或拿外框的 y＝0 當側牆。"""
    scheme = scheme_in(plan(left={"front_inset_m": 0.0, "back_inset_m": 0.4}),
                       distance_from_front_wall_m=2.0, offset_from_axis_m=1.0, yaw_deg=0.0, tilt_deg=0.0)
    rows = clearances(scheme)
    slanted = (6.0 * 0.875 - 0.4 * 2.5) / math.hypot(6.0, 0.4)
    assert [(item, side, nearest) for item, side, _, nearest, _ in rows] == [
        ("sp-left", "left", "side_wall"), ("sp-right", "right", "side_wall")]
    assert rows[0][2] == pytest.approx(slanted, abs=1e-12)
    assert rows[1][2] == pytest.approx(4.0 - 2.925, abs=1e-12)
    assert rows[0][4] == pytest.approx(slanted, abs=1e-12)
    assert side_panel_clearance_lines(scheme) == (
        f"側板 sp-left（左片）離它那一側側牆淨距 {slanted:.3f} m", "側板 sp-right（右片）離它那一側側牆淨距 1.075 m")


def test_panel_beside_the_cut_measures_to_the_end_of_the_side_wall() -> None:
    """左前角切 1.8×1.8：左側牆段從 (1.8, 0) 起。左片 x 0.7～1.7 整片落在切角旁，離側牆最近的是牆段端點 (1.8, 0)
    到板角 (1.7, 1.275)，不是到側牆延長線的 1.275；最近的牆是切角斜牆 x＋y＝1.8，板角 (0.7, 1.275) 離它最近。
    右片 y 2.475～2.525：右側牆 1.475、前牆 0.7，最近的是前牆。"""
    scheme = scheme_in(plan(front_left={"along_end_m": 1.8, "along_side_m": 1.8}),
                       distance_from_front_wall_m=1.2, offset_from_axis_m=0.6, center_height_m=2.4, height_m=0.8,
                       yaw_deg=0.0, tilt_deg=0.0)
    rows = clearances(scheme)
    assert [(item, side, nearest) for item, side, _, nearest, _ in rows] == [
        ("sp-left", "left", "nearest_plan_wall"), ("sp-right", "right", "nearest_plan_wall")]
    assert rows[0][2] == pytest.approx(math.hypot(1.8 - 1.7, 1.275), abs=1e-12)
    assert rows[0][4] == pytest.approx((0.7 + 1.275 - 1.8) / math.sqrt(2.0), abs=1e-12)
    assert rows[1][2] == pytest.approx(4.0 - 2.525, abs=1e-12)
    assert rows[1][4] == pytest.approx(0.7, abs=1e-12)
