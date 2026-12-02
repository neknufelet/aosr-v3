"""非長方形房間的座位貼在天花或地板上：搜尋預篩與建目錄跟反射求解用同一條離面判定（#1449 回頭審）。

以前預篩只量越界（貼面算在裡面），反射那一路卻要點離每一面超過幾何容差：耳高 2.9 m、up 測點高 0.1 m 時
測點正好在 3 m 的天花上，預篩收下、求解丟錯，整場搜尋記成失敗、不合法數零；原方案的 down 測點貼地時建目錄也放行。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import (SHELL_CLEARANCE_M, SchemeValidationError, check_clear_of_shell,
                                       shell_clearance_m)
from aosr.search import constraints, layout
from aosr.search.constraints import Reason
from aosr.search.layout import LayoutParams
from tests.engine._search_run_cases import make_store
from tests.engine.test_search_stage_two_plan_room import CUT_PLAN

PARAMS = LayoutParams(1.0, 1.2, 3.0)


@pytest.mark.parametrize("ear_height_m", [2.9, 0.1])
def test_prefilter_marks_a_seat_on_the_ceiling_or_floor_illegal(tmp_path: Path, ear_height_m: float) -> None:
    """抓：預篩收下貼天花（up 測點 z=3.0）或貼地（down 測點 z=0）的擺位，求解入口卻拒收。"""
    store, _ = make_store(tmp_path, scene_changes={"plan": CUT_PLAN}, layout_changes={"ear_height_m": ear_height_m})
    settings = store.settings.layout
    placed = layout.place(store.project, settings, PARAMS)
    plan, room = store.project.scene.plan, store.project.scene.room_m
    assert plan is not None
    touching = [name for name, seat in placed.receivers
                if shell_clearance_m(plan, room, seat.as_tuple()) <= SHELL_CLEARANCE_M]
    assert touching == ["up" if ear_height_m > 1.5 else "down"]
    with pytest.raises(SchemeValidationError, match=f"receiver_set.{touching[0]}"):
        check_clear_of_shell(layout.to_scheme(store.project, placed, "t1"))
    assert Reason.SEAT_OUTSIDE_ROOM in [item.reason for item in constraints.check(store.project, settings, placed)]
    # 第一階段只算有限元素、不走房間殼：同一組擺位照舊合法（跟建目錄那一道同一個分界）。
    assert constraints.check(store.project, settings, placed, shell_clearance=False) == ()


def test_prefilter_marks_a_speaker_centre_on_the_ceiling_illegal(tmp_path: Path) -> None:
    """抓：箱體整個在房間裡、聲學中心在箱頂、箱頂貼天花：預篩收下，求解入口照聲學中心拒收。"""
    cabinet = {"width_m": 0.25, "depth_m": 0.25, "height_m": 0.5, "acoustic_center_above_bottom_m": 0.5}
    store, _ = make_store(tmp_path, scene_changes={"plan": CUT_PLAN},
                          layout_changes={"speaker_height_m": 3.0, "cabinet": cabinet})
    settings = store.settings.layout
    placed = layout.place(store.project, settings, PARAMS)
    assert placed.left.z == 3.0
    with pytest.raises(SchemeValidationError, match="speakers.left"):
        check_clear_of_shell(layout.to_scheme(store.project, placed, "t1"))
    assert [item.reason for item in constraints.check(store.project, settings, placed)] == [Reason.CABINET_OUTSIDE_ROOM]


def test_prefilter_keeps_a_seat_clear_of_every_face(tmp_path: Path) -> None:
    """對照：耳高 1.25 m 的同一組擺位預篩、求解入口兩邊都收。"""
    store, _ = make_store(tmp_path, scene_changes={"plan": CUT_PLAN})
    settings = store.settings.layout
    placed = layout.place(store.project, settings, PARAMS)
    check_clear_of_shell(layout.to_scheme(store.project, placed, "t1"))
    assert constraints.check(store.project, settings, placed) == ()


def test_directory_refuses_a_project_seat_on_the_floor(tmp_path: Path) -> None:
    """抓：原方案 down 測點在 z=0（主位高 0.1 m）時建目錄放行，要到算原方案才失敗。"""
    with pytest.raises(SchemeValidationError, match="receiver_set.down"):
        make_store(tmp_path, scene_changes={"plan": CUT_PLAN}, receiver_height_m=0.1)


def test_directory_takes_a_box_project_seat_on_the_floor(tmp_path: Path) -> None:
    """對照：長方形房間不走房間殼，貼地的測點照舊收（鏡像法收閉區間）。"""
    store, _ = make_store(tmp_path, receiver_height_m=0.1)
    assert isinstance(store.project, Scheme)
