"""搜推牆切角時門窗沿剩下的直牆挪、新斜牆照側牆初始材質（老闆 12-04，KKT 12-04／12-05）。

答案照 6×4×3、前牆 x0、左側牆 y0（門窗的 u 沿 x）、右側牆 yL 手算；左右對稱，右側牆也被切但沒有門。
整份驗用 ``Scheme.model_validate``，不拿受測那一支的中間值。
"""
from __future__ import annotations

import pytest

from aosr.geometry.shoebox import Room
from aosr.physics.report_plan import PlanCornerMaterial
from aosr.physics.report_surfaces import RectangleZone
from aosr.reporting.scheme import RoomPlan, Scheme
from aosr.reporting.stage_one_walls import own_walls_key, refit_walls
from aosr.search.layout import project_in
from tests.engine.test_stage_one_own_walls import BASE, _door_material, _with_openings

NO = {"along_end_m": 0.0, "along_side_m": 0.0}


def _plan(*, side: tuple[float, float] = (0.0, 0.0), front: dict[str, float] = NO,
          back: dict[str, float] = NO) -> RoomPlan:
    """前牆 x0：左側牆 y0（u 沿 x，0 在前牆）、右側牆 yL；左右對稱。"""
    inset = {"front_inset_m": side[0], "back_inset_m": side[1]}
    return RoomPlan.model_validate({"front_wall": "x0", "left": inset, "right": inset,
                                    "front_left": front, "front_right": front,
                                    "back_left": back, "back_right": back})


def _zones(project: Scheme, wall: str) -> dict[str, RectangleZone]:
    zones = project.scene.surface_zones_by_wall
    assert zones is not None
    return {zone.id: zone for zone in zones[wall] if isinstance(zone, RectangleZone)}


def _with_plan(snapshot: Scheme, plan: RoomPlan) -> Scheme:
    """把平面接進方案（平面框轉房間座標那一條路），外框尺寸不變。"""
    return snapshot.model_copy(update={"scene": snapshot.scene.model_copy(update={"plan": plan})})


def _refit(snapshot: Scheme, plan: RoomPlan) -> tuple[Scheme, float]:
    """搜房型那一題：候選平面換了形狀（plan_searched）。"""
    return refit_walls(_with_plan(snapshot, plan), snapshot, plan_searched=True)


def test_back_corner_pushes_the_door_forward() -> None:
    # 後角沿後牆 1.0、沿側牆 1.0（只給一邊等於沒切）：左側牆 y0 直牆剩 [0, 5.0]，門 4.5–5.4 往前推到 4.1–5.0。
    snapshot = _with_openings([("door", (4.5, 5.4), (0.0, 2.1))])
    moved, short = _refit(snapshot, _plan(back={"along_end_m": 1.0, "along_side_m": 1.0}))
    assert short == 0.0
    # 整份驗（帶切角平面）：H1 起切角房的分區收實測表門窗，門窗蓋滿、不重疊、斜牆材質都照整份 Scheme 驗。
    checked = Scheme.model_validate(moved.model_dump(mode="json"))
    door = _zones(checked, "y0")["door"]
    assert door.u_m == pytest.approx((4.1, 5.0), abs=1e-12)
    assert door.v_m == (0.0, 2.1)
    assert door.material.model_dump(mode="json") == _door_material()


def test_a_door_that_still_fits_does_not_move() -> None:
    # 前後角沿前後牆各 0.8、沿側牆各 1.5：直牆剩 [1.5, 4.5]，門 2.0–2.9 放得下，不動。
    snapshot = _with_openings([("door", (2.0, 2.9), (0.0, 2.1))])
    corner = {"along_end_m": 0.8, "along_side_m": 1.5}
    moved, short = _refit(snapshot, _plan(front=corner, back=corner))
    assert short == 0.0
    assert _zones(moved, "y0")["door"].u_m == (2.0, 2.9)
    assert _zones(moved, "y0") == _zones(snapshot, "y0")


def test_adjacent_openings_move_together() -> None:
    # 前角沿前牆 0.6、沿側牆 1.0：直牆剩 [1.0, 6.0]；門窗高度重疊，門往前推時窗一起推。
    snapshot = _with_openings([("door", (0.2, 1.1), (0.0, 2.1)), ("window", (1.1, 2.4), (0.9, 2.3))])
    moved, short = _refit(snapshot, _plan(front={"along_end_m": 0.6, "along_side_m": 1.0}))
    assert short == 0.0
    zones = _zones(moved, "y0")
    assert zones["door"].u_m == pytest.approx((1.0, 1.9), abs=1e-12)
    assert zones["window"].u_m == pytest.approx((1.9, 3.2), abs=1e-12)
    Scheme.model_validate(moved.model_dump(mode="json"))  # 整份驗（帶切角平面）


def test_openings_that_cannot_fit_report_the_shortfall() -> None:
    # 兩扇各 1.1 m、同高；前後角沿前後牆各 0.6、沿側牆各 2.0：直牆剩 2.0 m，差 0.2 m。
    snapshot = _with_openings([("door", (1.0, 2.1), (0.0, 2.1)), ("door2", (3.0, 4.1), (0.0, 2.1))])
    corner = {"along_end_m": 0.6, "along_side_m": 2.0}
    moved, short = _refit(snapshot, _plan(front=corner, back=corner))
    assert short == pytest.approx(0.2, abs=1e-12)
    assert _zones(moved, "y0")["door"].u_m == (1.0, 2.1)  # 放不下的那一面原樣交回


def test_new_slanted_wall_takes_the_side_wall_material() -> None:
    # 上面 1 的結果：左側牆 y0 分了區，後左斜牆照它的初始材質；右側牆沒分區就不寫。
    snapshot = _with_openings([("door", (4.5, 5.4), (0.0, 2.1))])
    moved, _ = _refit(snapshot, _plan(back={"along_end_m": 1.0, "along_side_m": 1.0}))
    plan = moved.scene.plan
    assert plan is not None
    assert plan.corner_materials == {"back_left": PlanCornerMaterial(material=BASE)}
    assert own_walls_key(moved) == own_walls_key(snapshot)  # 斜牆併進側牆，身分不變


def test_rectangle_path_is_unchanged() -> None:
    snapshot = _with_openings([("door", (4.5, 5.4), (0.0, 2.1))])
    assert snapshot.scene.plan is None  # 沒有平面＝長方形
    for searched in (False, True):
        moved, short = refit_walls(snapshot, snapshot, plan_searched=searched)
        assert short == 0.0
        assert moved.model_dump(mode="json") == snapshot.model_dump(mode="json")


def test_fixed_cut_room_keeps_the_users_own_slanted_wall_material() -> None:
    """形狀沒搜（固定切角房）與搜房型（plan_searched，H7 #1446）：專案有挑的斜牆材質都保留使用者挑的，
    門窗照樣挪進剩下的直牆；搜房型切到沒挑的新角才用側牆初始材質補。"""
    own = PlanCornerMaterial.model_validate({"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}})
    corner = {"along_end_m": 0.8, "along_side_m": 0.8}
    plan = RoomPlan.model_validate(_plan(back=corner).model_dump(mode="json") | {"corner_materials": {"back_left": own.model_dump(mode="json")}})
    snapshot = _with_plan(_with_openings([("door", (4.5, 5.4), (0.0, 2.1))]), plan)
    room = snapshot.scene.room_m
    longer = project_in(snapshot, Room(Lx=room.Lx + 0.5, Ly=room.Ly, Lz=room.Lz))  # 只搜長寬高：平面照抄
    kept, short = refit_walls(longer, snapshot, plan_searched=False)
    assert short == 0.0
    assert kept.scene.plan is not None and kept.scene.plan.corner_materials == {"back_left": own}
    Scheme.model_validate(kept.model_dump(mode="json"))  # 整份驗（帶切角平面）
    both_cut = project_in(snapshot, Room(Lx=room.Lx + 0.5, Ly=room.Ly, Lz=room.Lz),
                          _plan(front=corner, back=corner), replace_plan=True)
    searched, _ = refit_walls(both_cut, snapshot, plan_searched=True)
    assert searched.scene.plan is not None
    assert searched.scene.plan.corner_materials == {
        "back_left": own,
        "front_left": PlanCornerMaterial(material=BASE),
    }


def test_a_lower_room_that_cannot_hold_the_door_is_short_not_a_crash() -> None:
    """房高縮到 2.0 m（門 2.1 m 高）、後角又要把門往前推：那一題記成放不下（short>0），不能丟錯讓整支搜尋停掉（#1694 審查）。"""
    snapshot = _with_openings([("door", (4.5, 5.4), (0.0, 2.1))])
    room = snapshot.scene.room_m
    lower = project_in(_with_plan(snapshot, _plan(back={"along_end_m": 1.0, "along_side_m": 1.0})),
                       Room(Lx=room.Lx, Ly=room.Ly, Lz=2.0))
    _, short = refit_walls(lower, snapshot, plan_searched=True)
    assert short == pytest.approx(0.1, abs=1e-12)  # 門高 2.1 m、房高 2.0 m


@pytest.mark.parametrize("whole_wall", [False, True], ids=["partitioned-measured", "whole-measured"])
def test_refit_walls_keeps_picked_corner_on_measured_side_wall_and_follows_unpicked(whole_wall: bool) -> None:
    """H7 搜尋候選：實測側牆＋已挑前左斜牆→候選斜牆用挑的材料；沒挑→斜牆照那一側側牆（#1446 第 1 條）。"""
    own = PlanCornerMaterial.model_validate({"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}})
    snapshot = _with_openings([("door", (4.5, 5.4), (0.0, 2.1))])
    doc = snapshot.model_dump(mode="json")
    if whole_wall:
        doc["scene"]["surface_zones_by_wall"]["y0"] = [{"area": "whole_wall", "material": _door_material()}]
    else:
        for cell in doc["scene"]["surface_zones_by_wall"]["y0"]:
            if cell["id"] != "door":
                cell["material"] = _door_material()
            else:
                cell["material"] = BASE
    unpicked_original = Scheme.model_validate(doc)
    doc_picked = unpicked_original.model_dump(mode="json")
    doc_picked["scene"]["plan"] = _plan().model_dump(mode="json") | {
        "corner_materials": {"front_left": own.model_dump(mode="json")},
    }
    picked_original = Scheme.model_validate(doc_picked)

    front_cut = _plan(front={"along_end_m": 0.8, "along_side_m": 0.8})
    moved, short = refit_walls(project_in(picked_original, picked_original.scene.room_m, front_cut, replace_plan=True),
                               picked_original, plan_searched=True)
    assert short == 0.0
    assert moved.scene.plan is not None and moved.scene.plan.corner_materials == {"front_left": own}

    # #1446 第 1 條：沒挑也不再擋——分區側牆把補滿區的實測表寫進斜牆；整面一區的側牆不寫，由引擎照側牆取。
    moved_unpicked, short_unpicked = refit_walls(
        project_in(unpicked_original, unpicked_original.scene.room_m, front_cut, replace_plan=True),
        unpicked_original, plan_searched=True)
    assert short_unpicked == 0.0
    plan = moved_unpicked.scene.plan
    assert plan is not None
    if whole_wall:
        assert not plan.corner_materials
    else:
        assert plan.corner_materials is not None
        assert plan.corner_materials["front_left"].material.model_dump(mode="json") == _door_material()
    Scheme.model_validate(moved_unpicked.model_dump(mode="json"))  # 整份驗（帶切角平面與實測斜牆）
