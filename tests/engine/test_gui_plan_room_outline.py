"""房型（#1403）的平面圖：俯視圖照輪廓畫牆、被切掉的角上的點標成房外；長方形的回覆一字不變。"""
from typing import cast

import pytest

from aosr.gui.plan_view import plan_for, plan_outline
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._gui_furniture_drawings import listening_document


def _with_plan(document: dict[str, object], **corners: dict[str, float]) -> dict[str, object]:
    none = {"along_end_m": 0.0, "along_side_m": 0.0}
    scene = cast(dict[str, object], document["scene"])
    scene["plan"] = {"front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                     "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
                     **{name: corners.get(name, none) for name in ("front_left", "front_right", "back_left", "back_right")}}
    return document


def test_rectangle_reply_has_no_outline() -> None:
    plan = plan_for(Scheme.model_validate(listening_document()), DIRECTIVITY)
    assert "outline" not in plan and "outside_keys" not in plan


def test_cut_back_left_corner_outline_by_hand() -> None:
    # 6×4 的房、前牆 x0：左手邊是 y=0。左後角（真轉角在 (6, 0)）沿後牆量 1、沿側牆量 2，
    # 斜牆從 (4, 0) 走到 (6, 1)；逆時針從左前角 (0, 0) 起：(0,0)→(4,0)→(6,1)→(6,4)→(0,4)。
    scheme = Scheme.model_validate(_with_plan(listening_document(), back_left={"along_end_m": 1.0, "along_side_m": 2.0}))
    assert plan_outline(scheme) == [[0.0, 0.0], [4.0, 0.0], [6.0, 1.0], [6.0, 4.0], [0.0, 4.0]]
    plan = plan_for(scheme, DIRECTIVITY)
    assert plan["outline"] == plan_outline(scheme)
    assert plan["room"] == {"Lx": 6.0, "Ly": 4.0, "Lz": 3.0}
    assert "outside_keys" not in plan


def test_seat_in_the_cut_corner_is_marked_outside() -> None:
    # (5.8, 0.3)：斜牆在 x=5.8 處的 y 是 0.9，座位在牆外那一側（被切掉的角上），外框裡卻是合法的。
    document = _with_plan(listening_document(), back_left={"along_end_m": 1.0, "along_side_m": 2.0})
    points = cast(list[dict[str, object]], cast(dict[str, object], document["receiver_set"])["points"])
    points.append({"receiver_id": "corner", "position_m": [5.8, 0.3, 1.2], "role": "other_seat", "importance": 1.0})
    plan = plan_for(Scheme.model_validate(document), DIRECTIVITY)
    assert plan["outside_keys"] == ["receiver:corner"]


def test_reply_only_adds_outline() -> None:
    # 側視圖畫輪廓在 x 方向的投影（plan.js 照 outline 自己算），回覆裡不另給側視圖的輪廓。
    scheme = Scheme.model_validate(_with_plan(listening_document(), front_right={"along_end_m": 0.8, "along_side_m": 0.8}))
    plan = plan_for(scheme, DIRECTIVITY)
    assert len(cast(list[object], plan["outline"])) == 5
    assert set(plan) - set(plan_for(Scheme.model_validate(listening_document()), DIRECTIVITY)) == {"outline"}


def test_seat_on_a_pushed_wall_counts_inside() -> None:
    # 審查找到的：前牆 y0、左側牆前後都內推 0.3 m，牆在 x=5.7；(5.7, 2.0) 換到平面框的帶號距離是 −1.7e-16，
    # 不能因為進位就標成房外。驗證入口與圖同一個容差：貼牆收、再往外 5 cm 擋。
    from aosr.reporting.validation import SchemeValidationError, check_inside_plan
    document = listening_document()
    cast(dict[str, object], document["scene"])["plan"] = {
        "front_wall": "y0", "left": {"front_inset_m": 0.3, "back_inset_m": 0.3},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        **{name: {"along_end_m": 0.0, "along_side_m": 0.0}
           for name in ("front_left", "front_right", "back_left", "back_right")}}
    points = cast(list[dict[str, object]], cast(dict[str, object], document["receiver_set"])["points"])
    points.append({"receiver_id": "wall", "position_m": [5.7, 2.0, 1.2], "role": "other_seat", "importance": 1.0})
    scheme = Scheme.model_validate(document)
    assert plan_outline(scheme) == [[5.7, 0.0], [5.7, 4.0], [0.0, 4.0], [0.0, 0.0]]
    assert "outside_keys" not in plan_for(scheme, DIRECTIVITY)
    check_inside_plan(scheme)
    points[-1]["position_m"] = [5.75, 2.0, 1.2]
    beyond = Scheme.model_validate(document)
    assert plan_for(beyond, DIRECTIVITY)["outside_keys"] == ["receiver:wall"]
    with pytest.raises(SchemeValidationError, match="receiver_set.wall"):
        check_inside_plan(beyond)
