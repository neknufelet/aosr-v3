"""#2026 第一棒：切角斜牆的矩形分區（``corner_zones``）當固定圖層一路打通。

合成切角房（3.0×2.0×1.5 m，考卷自己編）：方案驗證、房間殼與有限元素逐區切開吃阻抗、替身固定圖層、第三階段面片清單與
左右配對、早反射回報命中的區、晚期吃各區面積與材料、04 逐區列。新功能的符號都在函式裡匯入：改動前的主線上逐題紅。
未切區的舊方案逐位不變另見 ``test_corner_wall_zoning_compat_2026.py``（那一支在主線上就綠）。
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

from aosr.geometry.shoebox import Point, Wall
from aosr.scoring.scheme import Scheme
from aosr.geometry.report_plan import plan_limits
from tests.engine._corner_zoning_cases import (
    BACK_WIDTH_M, FOUR_CUTS, FRONT_CUT, FRONT_WIDTH_M, HEIGHT_M, WHOLE_CORNERS, WIDTHS, cell, constant,
    plan_document, scheme, u_split, v_split, zoned_four_corners,
)
from tests.engine._cross_cpu_tolerance import GEOMETRIC_REL

if TYPE_CHECKING:
    from aosr.physics.room_preparation import PlanSolved
    from aosr.reporting.fem_slices import FemKey

FRONT_ONLY = {"front_left": FRONT_CUT, "front_right": FRONT_CUT}


def _four_zoned(scheme_id: str = "cz-four", *, a: float = 300.0, b: float = 5000.0, at_m: float = 0.2) -> Scheme:
    return scheme(scheme_id, plan_document(cuts=FOUR_CUTS, corner_zones=zoned_four_corners(a=a, b=b, at_m=at_m)))


# ---- a. 方案驗證 -------------------------------------------------------------------------------------------


def test_corner_zones_round_trip_with_their_corner() -> None:
    """四面斜牆各切兩區：照存、照讀回，JSON 裡是 ``corner_zones`` 一格、每一角的區照方案的次序。"""
    item = _four_zoned()
    plan = item.scene.plan
    assert plan is not None and plan.corner_zones is not None
    assert sorted(plan.corner_zones) == sorted(WIDTHS)
    assert [cell.id for cell in plan.corner_zones["back_left"]] == ["a", "b"]
    text = item.model_dump_json()
    assert '"corner_zones"' in text
    assert Scheme.model_validate_json(text) == item


@pytest.mark.parametrize(("zones", "message"), [
    ([cell("a", (0.0, 0.2), (0.0, HEIGHT_M), 300.0), cell("b", (0.2, FRONT_WIDTH_M + 0.01), (0.0, HEIGHT_M), 300.0)],
     "座標超出斜牆範圍"),
    ([cell("a", (0.0, FRONT_WIDTH_M), (0.0, HEIGHT_M + 0.1), 300.0)], "座標超出斜牆範圍"),
    ([cell("a", (0.0, 0.3), (0.0, HEIGHT_M), 300.0), cell("b", (0.2, FRONT_WIDTH_M), (0.0, HEIGHT_M), 300.0)], "矩形重疊"),
    ([cell("a", (0.0, 0.2), (0.0, HEIGHT_M), 300.0), cell("b", (0.3, FRONT_WIDTH_M), (0.0, HEIGHT_M), 300.0)],
     "有留縫，必須蓋滿整面斜牆"),
    ([cell("a", (0.0, FRONT_WIDTH_M - 0.01), (0.0, HEIGHT_M), 300.0)], "外框必須正好蓋滿整面斜牆"),
    # 零面積：貼齊斜牆端點後變成零寬的細條照越界擋；起點等於迄點在矩形那一關就擋。
    ([cell("a", (0.0, 1e-10), (0.0, HEIGHT_M), 300.0), cell("b", (1e-10, FRONT_WIDTH_M), (0.0, HEIGHT_M), 300.0)],
     "不能是零寬或零高"),
    ([cell("a", (0.2, 0.2), (0.0, HEIGHT_M), 300.0), cell("b", (0.0, FRONT_WIDTH_M), (0.0, HEIGHT_M), 300.0)],
     "起點必須小於迄點"),
    ([cell("a", (0.0, 0.2), (0.0, HEIGHT_M), 300.0), cell("a", (0.2, FRONT_WIDTH_M), (0.0, HEIGHT_M), 300.0)],
     "分區代號重複"),
    ([], "分區清單不能是空的"),
], ids=["u-out", "v-out", "overlap", "gap", "short", "sliver", "zero-width", "duplicate-id", "empty"])
def test_corner_zones_reject_bad_partitions(zones: list[dict[str, object]], message: str) -> None:
    """越界、重疊、留縫、零面積、代號重複、空清單都擋在方案驗證，錯誤點名那一面斜牆或那一區。"""
    with pytest.raises(ValueError, match=message):
        scheme("cz-bad", plan_document(cuts=FOUR_CUTS, corner_zones={"front_left": zones}))


def test_corner_zones_need_a_cut_corner_and_no_whole_material() -> None:
    """沒切出來的角不能分區；同一角不能同時給整面材質與分區。"""
    with pytest.raises(ValueError, match="沒有真的切出來.*front_left"):
        scheme("cz-uncut", plan_document(cuts={"back_left": FOUR_CUTS["back_left"]},
                                         corner_zones={"front_left": u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0)}))
    with pytest.raises(ValueError, match="不能同時給整面材質.*front_left"):
        scheme("cz-both", plan_document(cuts=FOUR_CUTS, corner_materials=WHOLE_CORNERS,
                                        corner_zones={"front_left": u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0)}))


def test_corner_zone_edges_snap_to_the_corner_width() -> None:
    """斜牆寬是平面算出來的浮點數：外緣差不到平面長度容差就算貼齊，差得比容差多就擋。"""
    tol = plan_limits().tolerance_m
    near = [cell("a", (0.0, 0.2), (0.0, HEIGHT_M), 300.0), cell("b", (0.2, FRONT_WIDTH_M + 0.5 * tol), (0.0, HEIGHT_M), 1.0)]
    scheme("cz-near", plan_document(cuts=FOUR_CUTS, corner_zones={"front_left": near}))
    far = [cell("a", (0.0, 0.2), (0.0, HEIGHT_M), 300.0), cell("b", (0.2, FRONT_WIDTH_M + 10.0 * tol), (0.0, HEIGHT_M), 1.0)]
    with pytest.raises(ValueError, match="座標超出斜牆範圍"):
        scheme("cz-far", plan_document(cuts=FOUR_CUTS, corner_zones={"front_left": far}))


# ---- b. 房間殼、有限元素與替身 -------------------------------------------------------------------------------


def _projected_spans(item: Scheme) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    """房間殼每個斜牆分區圖層的三角形頂點，投到 04 逐區列給的 u 軸（u=0 那一端指向 u=寬 那一端）與離地高。"""
    from aosr.geometry.plan_zones import zoned_room_shell
    from aosr.physics.three_lane_report_plan import PlanRoom
    from aosr.reporting.corner_zone_rows import corner_surface_rows

    plan = item.scene.plan
    assert plan is not None
    room = PlanRoom.of(plan, item.scene.room_m, item.scene.surface_zones_by_wall)
    shell = zoned_room_shell(room.plan, room.height_m, room.limits, room.frame, room.zone_map(),
                             corner_zones=room.corner_zone_map())
    rows = {row.layer: row for row in corner_surface_rows(plan, item.scene.room_m)}
    spans: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    for layer, row in rows.items():
        (x0, y0), (x1, y1) = row.u0_xy_m, row.u1_xy_m
        ux, uy = (x1 - x0) / row.width_m, (y1 - y0) / row.width_m
        points = [point for triangle in shell.shell if triangle.layer == layer
                  for point in (triangle.a, triangle.b, triangle.c)]
        assert points, f"房間殼裡沒有 {layer}"
        us = [(x - x0) * ux + (y - y0) * uy for x, y, _z in points]
        vs = [z for _x, _y, z in points]
        spans[layer] = ((min(us), max(us)), (min(vs), max(vs)))
    return spans


@pytest.mark.parametrize("front_wall", ["x0", "y0"])
def test_corner_zone_faces_follow_u_from_the_front_or_back_wall(front_wall: str) -> None:
    """四面斜牆都切成「前／後牆那一端窄 0.2 m（a）、側牆那一端寬（b）」：房間殼每一區正好落在自己的 u、v 範圍。

    前左、後右沿牆段起訖、前右、後左反過來（逆時針走向），這一題四角都量；換前牆是另一面時照樣對。"""
    item = scheme(f"cz-u-{front_wall}", plan_document(front_wall=front_wall, cuts=FOUR_CUTS,
                                                       corner_zones=zoned_four_corners()))
    tol = 1e-9
    for (layer, ((u_low, u_high), (v_low, v_high))) in _projected_spans(item).items():
        corner, zone = layer.split(".")
        expected_u = (0.0, 0.2) if zone == "a" else (0.2, WIDTHS[corner])
        assert abs(u_low - expected_u[0]) < tol and abs(u_high - expected_u[1]) < tol, (layer, u_low, u_high)
        assert abs(v_low) < tol and abs(v_high - HEIGHT_M) < tol, (layer, v_low, v_high)


_SEATS = {"c": ({"s": Point(0.5, 0.65, 0.6)}, {"r": Point(1.6, 0.95, 0.6)})}


def _fem(item: Scheme, layers: dict[str, float], *, side: dict[str, float] | None = None) -> float:
    """63 Hz 一個頻率的有限元素能量；斜牆分區每一區的阻抗照子圖層名給，側牆 y0 的分區照外框牆 → 區代號給。"""
    from aosr.physics.fem_batch import solve_plan_fem_energies_many
    from aosr.physics.three_lane_report_plan import PlanRoom

    plan = item.scene.plan
    assert plan is not None
    room = PlanRoom.of(plan, item.scene.room_m, item.scene.surface_zones_by_wall)
    walls = {wall: 2000.0 for wall in Wall.all()}
    zones = {wall: cells for wall, cells in room.zone_map().items() if wall == "y0"}
    return solve_plan_fem_energies_many(
        plan=room.plan, frame=room.frame, limits=room.limits, candidates=_SEATS, wall_impedances=walls,
        frequencies_hz=(63.0,), density_kg_m3=1.2, sound_speed_m_s=343.0, layer_impedances=layers,
        zones=zones or None, zone_impedances={Wall.Y0: side} if side else None,
        corner_zones=room.corner_zone_map() or None)["c"]["s", "r"][0]


def _side_zones() -> list[dict[str, object]]:
    """側牆 y0（外框座標 u 沿 x）切兩區，代號跟斜牆的區一樣（a、b）：撞名題。"""
    return [cell("a", (0.0, 1.5), (0.0, HEIGHT_M), 2000.0), cell("b", (1.5, 3.0), (0.0, HEIGHT_M), 2000.0)]


def test_each_corner_zone_drives_the_fem_field_on_its_own() -> None:
    """前左斜牆兩區、側牆 y0 也切兩區且同代號：換斜牆 a、換斜牆 b、換側牆 a，各自改變聲場，互不冒名。"""
    item = scheme("cz-fem", plan_document(cuts=FRONT_ONLY, corner_zones={
        "front_left": u_split(FRONT_WIDTH_M, 0.2, 2000.0, 2000.0),
        "front_right": u_split(FRONT_WIDTH_M, 0.2, 2000.0, 2000.0)}), side_wall_zones=_side_zones())
    hard = {f"{corner}.{zone}": 2000.0 for corner in ("front_left", "front_right") for zone in "ab"}
    side = {"a": 2000.0, "b": 2000.0}
    base = _fem(item, hard, side=side)
    corner_a = _fem(item, {**hard, "front_left.a": 300.0}, side=side)
    corner_b = _fem(item, {**hard, "front_left.b": 300.0}, side=side)
    side_a = _fem(item, hard, side={**side, "a": 300.0})
    values = [base, corner_a, corner_b, side_a]
    assert len({value.hex() for value in values}) == 4, values
    # 斜牆每一區都要給阻抗，不退回側牆同名那一區的值。
    with pytest.raises(ValueError, match="斜牆分區圖層 front_left.b 沒有阻抗"):
        _fem(item, {key: value for key, value in hard.items() if key != "front_left.b"}, side=side)


def test_same_material_split_matches_the_whole_corner() -> None:
    """同一種材料切兩區跟整面不分：網格多了區界的差，比把一區換成吸音的差小兩個數量級以上（同 test_plan_zones 的比法）。"""
    whole = scheme("cz-whole", plan_document(cuts=FRONT_ONLY))
    split = scheme("cz-split", plan_document(cuts=FRONT_ONLY, corner_zones={
        "front_left": u_split(FRONT_WIDTH_M, 0.2, 2000.0, 2000.0)}))
    plain = _fem(whole, {"front_left": 2000.0, "front_right": 2000.0})
    zoned = _fem(split, {"front_left.a": 2000.0, "front_left.b": 2000.0, "front_right": 2000.0})
    absorbing = _fem(split, {"front_left.a": 300.0, "front_left.b": 2000.0, "front_right": 2000.0})
    assert abs(zoned - plain) < 0.01 * abs(absorbing - plain)


def test_corner_zones_are_fixed_layers_of_the_surrogate() -> None:
    """替身：斜牆每一區是一個子圖層（名字是「角名.區代號」），阻抗是那一區自己的材料；外框牆的可調面片照舊。

    契約更新（#2026 第一棒 → 第二棒，指揮核准）：第一棒時每一區是固定圖層；第二棒起每一區是設計面片
    （鍵 ``(CornerWall(角名), 區代號)``，接在外框牆面片之後），固定圖層只剩整面斜牆（這一份四角都分區，所以沒有）。
    考卷名字沿用第一棒的。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.geometry.patch_keys import CornerWall
    from aosr.reporting.fem_reduced_scheme import export_operators, scheme_corner_rows
    from tests.engine._directivity import DIRECTIVITY

    item = _four_zoned("cz-surrogate", a=300.0, b=5000.0)
    operators = export_operators(item, capabilities=load_capabilities(config_path("capabilities.toml")),
                                 directivity=DIRECTIVITY)
    shell = operators.shell
    assert shell is not None
    corners = ("front_left", "front_right", "back_left", "back_right")
    assert shell.fixed_layers() == ()
    assert operators.patch_keys[-8:] == tuple((CornerWall(corner), zone) for corner in corners for zone in "ab")
    rows = scheme_corner_rows(item)
    for corner in corners:
        for zone in "ab":
            layer = f"{corner}.{zone}"
            assert shell.patch_layers[(CornerWall(corner), zone)] == layer
            expected = 300.0 if zone == "a" else 5000.0
            assert set(rows[layer].values()) == {expected}, layer
    assert all(not name.startswith(corners) for (wall, _zone), name in shell.patch_layers.items()
               if isinstance(wall, Wall))


def test_fem_key_carries_the_corner_partitions() -> None:
    """有限元素分片的鑰匙帶著斜牆分區（換分區就換鑰匙）；阻抗一區一列，整面那一列不准跟分區並存。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.reporting import fem_slices
    from tests.engine._directivity import DIRECTIVITY

    capabilities = load_capabilities(config_path("capabilities.toml"))

    def key(item: Scheme) -> FemKey:
        _checked, inputs = fem_slices._checked_fem_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
        return fem_slices.FemKey.from_inputs(inputs)

    first = key(_four_zoned("cz-key-1", at_m=0.2))
    moved = key(_four_zoned("cz-key-2", at_m=0.25))
    assert first.corner_partition_hex and first.corner_partition_hex != moved.corner_partition_hex
    assert [row[0] for row in first.corner_partition_hex] == [
        corner for corner in ("front_left", "front_right", "back_left", "back_right") for _zone in "ab"]
    assert sorted(first.corner_partitions()) == sorted(WIDTHS)
    assert [name for name, _row in first.corner_impedance_hex] == sorted(
        f"{corner}.{zone}" for corner in WIDTHS for zone in "ab")
    assert fem_slices.FemKey.model_validate(first.model_dump(mode="json")) == first
    whole = first.model_dump(mode="json")
    whole["corner_impedance_hex"] = sorted([*whole["corner_impedance_hex"], ["front_left", whole["corner_impedance_hex"][0][1]]],
                                           key=lambda row: row[0])
    with pytest.raises(ValueError, match="斜牆分了區，不能再有整面那一列阻抗"):
        fem_slices.FemKey.model_validate(whole)
    missing = first.model_dump(mode="json")
    missing["corner_impedance_hex"] = missing["corner_impedance_hex"][1:]
    with pytest.raises(ValueError, match="斜牆分區每一區都要有阻抗"):
        fem_slices.FemKey.model_validate(missing)


# ---- c. 第三階段：可調面片清單與左右配對 ---------------------------------------------------------------------


def test_stage_three_lists_corner_zone_patches_and_mirror_ties() -> None:
    """面片代號「角名@區代號」、照前左、前右、後左、後右排；左右對稱的同代號兩區配成一對（照綁定表的存法排序）。"""
    from aosr.reporting.stage_three_plan import stage_three_corner_plan

    item = _four_zoned("cz-stage3")
    plan = item.scene.plan
    assert plan is not None
    result = stage_three_corner_plan(plan, item.scene.room_m, symmetric=True)
    assert [patch.surface_id for patch in result.patches] == [
        "front_left@a", "front_left@b", "front_right@a", "front_right@b",
        "back_left@a", "back_left@b", "back_right@a", "back_right@b"]
    assert [patch.layer for patch in result.patches][:2] == ["front_left.a", "front_left.b"]
    for patch in result.patches:
        width = WIDTHS[patch.corner]
        expected = (0.2 if patch.zone_id == "a" else width - 0.2) * HEIGHT_M
        assert math.isclose(patch.area_m2, expected, rel_tol=GEOMETRIC_REL), patch
    assert result.ties == (("back_left@a", "back_right@a"), ("back_left@b", "back_right@b"),
                           ("front_left@a", "front_right@a"), ("front_left@b", "front_right@b"))
    assert stage_three_corner_plan(plan, item.scene.room_m, symmetric=False).ties == ()


def _asymmetric(case: str) -> Scheme:
    front = u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0)
    if case == "one-side":
        return scheme("cz-one", plan_document(cuts=FRONT_ONLY, corner_materials={"front_right": {"material": constant(9e2)}},
                                              corner_zones={"front_left": front}))
    if case == "ids":
        other = [{**zone, "id": name} for zone, name in zip(front, ("a", "c"), strict=True)]
        return scheme("cz-ids", plan_document(cuts=FRONT_ONLY, corner_zones={"front_left": front, "front_right": other}))
    if case == "position":
        return scheme("cz-pos", plan_document(cuts=FRONT_ONLY, corner_zones={
            "front_left": front, "front_right": u_split(FRONT_WIDTH_M, 0.25, 300.0, 5000.0)}))
    wide = {"along_end_m": 0.5, "along_side_m": 0.5}
    return scheme("cz-width", plan_document(cuts={"front_left": FRONT_CUT, "front_right": wide}, corner_zones={
        "front_left": front, "front_right": u_split(math.hypot(0.5, 0.5), 0.2, 300.0, 5000.0)}))


@pytest.mark.parametrize(("case", "message"), [
    ("one-side", "只有 front_left 分了區，front_right 沒有分區"),
    ("ids", "分區代號不同"),
    ("position", "分區 a 位置不對稱"),
    ("width", "兩面斜牆寬不同"),
])
def test_asymmetric_corner_zones_stop_the_mirror_ties(case: str, message: str) -> None:
    """左右對稱配對不對稱就停，點名哪一對、哪一項；不對稱的方案本身照樣合法（只是不能配對）。"""
    from aosr.reporting.stage_three_plan import corner_zone_ties, stage_three_corner_plan

    item = _asymmetric(case)
    plan = item.scene.plan
    assert plan is not None
    assert stage_three_corner_plan(plan, item.scene.room_m, symmetric=False).patches
    with pytest.raises(ValueError, match="左右對稱配對 front_left↔front_right：" + message):
        corner_zone_ties(plan, item.scene.room_m)


def test_mirrored_corner_zones_copy_to_the_other_side() -> None:
    """一面斜牆的分區照鏡射抄到對面：抄出來的方案合法、配對得起來；兩面寬不同就拒抄。"""
    from aosr.geometry.report_surfaces import RectangleZone
    from aosr.reporting.stage_three_plan import corner_zone_ties, mirrored_corner_zones

    source = tuple(RectangleZone.model_validate(zone) for zone in u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0))
    copied = mirrored_corner_zones(source, source_width_m=FRONT_WIDTH_M, target_width_m=FRONT_WIDTH_M)
    assert copied == source
    item = scheme("cz-mirror", plan_document(cuts=FRONT_ONLY, corner_zones={
        "front_left": [zone.model_dump(mode="json") for zone in source],
        "front_right": [zone.model_dump(mode="json") for zone in copied]}))
    assert item.scene.plan is not None
    assert corner_zone_ties(item.scene.plan, item.scene.room_m) == (("front_left@a", "front_right@a"),
                                                                  ("front_left@b", "front_right@b"))
    with pytest.raises(ValueError, match="兩面斜牆寬不同"):
        mirrored_corner_zones(source, source_width_m=FRONT_WIDTH_M, target_width_m=BACK_WIDTH_M)


def test_stage_three_corner_rows_cover_each_corner_zone() -> None:
    """第三階段斜牆阻抗一區一列（「角名.區代號」），分了區的角算有材料、不補側牆的；整面那一角照舊一列。"""
    from aosr.reporting.stage_three_plan import corner_rows, corners_without_material

    item = scheme("cz-rows", plan_document(cuts=FOUR_CUTS, corner_materials={"back_left": WHOLE_CORNERS["back_left"],
                                                                            "back_right": WHOLE_CORNERS["back_right"]},
                                           corner_zones={corner: u_split(WIDTHS[corner], 0.2, 300.0, 5000.0)
                                                         for corner in ("front_left", "front_right")}))
    plan = item.scene.plan
    assert plan is not None
    assert corners_without_material(plan, item.scene.room_m) == ()
    rows = corner_rows(plan, item.scene.room_m, (40.0, 80.0), density_kg_m3=1.2, sound_speed_m_s=343.0)
    assert sorted(rows) == ["back_left", "back_right", "front_left.a", "front_left.b", "front_right.a", "front_right.b"]
    assert rows["front_left.a"] == (300.0, 300.0) and rows["front_right.b"] == (5000.0, 5000.0)


# ---- d. 早反射與晚期 --------------------------------------------------------------------------------------


def test_early_reflections_name_the_corner_zone_they_hit() -> None:
    """鏡像法撞到斜牆時回報那一區的代號；每個反彈點真的落在那一區的 u、v 範圍裡（u 照 04 逐區列的兩端量）。"""
    from aosr.reporting.corner_zone_rows import corner_surface_rows
    from aosr.reporting.run_views_plan import plan_path_bounces

    item = _four_zoned("cz-early")
    plan = item.scene.plan
    assert plan is not None
    rows = {(row.corner, row.zone_id): row for row in corner_surface_rows(plan, item.scene.room_m)}
    bounces = plan_path_bounces(plan=plan, room_m=item.scene.room_m, source=Point(0.5, 0.65, 0.6),
                                receiver=Point(1.6, 0.95, 0.6), reflection_order_k=2, furniture=None,
                                zones_by_wall=item.scene.surface_zones_by_wall)
    hits = [(wall, zone, point) for path in bounces for walls, point in path for wall, zone in walls if wall in WIDTHS]
    assert hits
    for wall, zone, (x, y, z) in hits:
        row = rows[(wall, zone)]
        (x0, y0), (x1, y1) = row.u0_xy_m, row.u1_xy_m
        u = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / row.width_m
        assert row.u_m[0] - 1e-9 <= u <= row.u_m[1] + 1e-9, (wall, zone, u, row.u_m)
        assert row.v_m[0] - 1e-9 <= z <= row.v_m[1] + 1e-9, (wall, zone, z, row.v_m)
    assert {zone for _wall, zone, _point in hits} == {"a", "b"}


def _late(item: Scheme) -> PlanSolved:
    from aosr.config.frequency_axis import LowFrequencyAxis
    from aosr.materials.construction_models import ConstantImpedance
    from aosr.geometry.report_plan import PlanCornerMaterial
    from aosr.physics.three_lane_report_plan import PlanRoom, prepare_plan_room

    plan = item.scene.plan
    assert plan is not None
    corners = {name: PlanCornerMaterial.model_validate(value) for name, value in (plan.corner_materials or {}).items()}
    from aosr.physics.room_preparation import PlanSolved

    solved = prepare_plan_room(
        room=PlanRoom.of(plan, item.scene.room_m, None), sound_speed_m_s=343.0, density_kg_m3=1.2,
        materials_by_wall={wall: ConstantImpedance(impedance_pa_s_m=2000.0) for wall in Wall.all()},
        scattering_by_wall=None, reflection_order_k=1, low_frequency_axis=LowFrequencyAxis.SEARCH,
        corner_materials=corners or None, furniture=None).solved
    assert isinstance(solved, PlanSolved)
    return solved


def test_late_reverberation_weighs_each_corner_zone_by_its_area() -> None:
    """晚期吃各區自己的面積與材料：吸音材放在矮的那一區（0.3 m 高）比放在高的那一區（1.2 m 高）殘響長；
    同一種材料切兩區跟整面不分，Eyring 殘響時間只差浮點加總的捨入。"""
    def zoned(scheme_id: str, low: float, high: float) -> Scheme:
        return scheme(scheme_id, plan_document(cuts=FRONT_ONLY, corner_zones={
            corner: v_split(FRONT_WIDTH_M, 0.3, low, high) for corner in ("front_left", "front_right")}))

    from aosr.physics.three_lane_report_plan import PlanRoom

    low = zoned("cz-late-small", 300.0, 5000.0)
    assert low.scene.plan is not None
    areas = PlanRoom.of(low.scene.plan, low.scene.room_m, None).layer_areas_m2()
    assert math.isclose(areas["front_left.a"], FRONT_WIDTH_M * 0.3, rel_tol=GEOMETRIC_REL)
    assert math.isclose(areas["front_left.b"], FRONT_WIDTH_M * 1.2, rel_tol=GEOMETRIC_REL)
    small, large = _late(low), _late(zoned("cz-late-large", 5000.0, 300.0))
    assert {"front_left.a", "front_left.b"} <= set(small.late_geometry.layers)
    assert small.t60 and all(small.t60[band] > large.t60[band] for band in small.t60)
    split = _late(zoned("cz-late-split", 300.0, 300.0))
    whole = _late(scheme("cz-late-whole", plan_document(cuts=FRONT_ONLY, corner_materials={
        corner: {"material": constant(300.0)} for corner in ("front_left", "front_right")})))
    for band, value in whole.t60.items():
        assert math.isclose(split.t60[band], value, rel_tol=GEOMETRIC_REL), (band, split.t60[band], value)


# ---- e. 04 逐區列 ---------------------------------------------------------------------------------------


def test_corner_surface_rows_add_up_to_each_corner() -> None:
    """切出來的每一面斜牆都出列：分了區的一區一列、整面的一列、沒給材質的一列（材料是 None＝跟著側牆）；
    每一面各列面積加總等於斜牆寬×房高。"""
    from aosr.reporting.corner_zone_rows import corner_areas, corner_surface_rows, corner_wall_areas

    item = scheme("cz-04", plan_document(cuts=FOUR_CUTS, corner_materials={"back_left": WHOLE_CORNERS["back_left"]},
                                         corner_zones={"front_left": v_split(FRONT_WIDTH_M, 0.3, 300.0, 5000.0),
                                                       "front_right": v_split(FRONT_WIDTH_M, 0.3, 300.0, 5000.0)}))
    plan = item.scene.plan
    assert plan is not None
    rows = corner_surface_rows(plan, item.scene.room_m)
    assert [(row.corner, row.zone_id, row.layer) for row in rows] == [
        ("front_left", "a", "front_left.a"), ("front_left", "b", "front_left.b"),
        ("front_right", "a", "front_right.a"), ("front_right", "b", "front_right.b"),
        ("back_left", None, "back_left"), ("back_right", None, "back_right")]
    from aosr.materials.construction_models import ConstantImpedance

    by_layer = {row.layer: row for row in rows}
    assert by_layer["front_left.a"].material == ConstantImpedance(impedance_pa_s_m=300.0)
    assert by_layer["front_left.b"].v_m == (0.3, HEIGHT_M)
    back_left = by_layer["back_left"]
    assert back_left.u_m == (0.0, back_left.width_m) and back_left.v_m == (0.0, HEIGHT_M)
    assert math.isclose(back_left.width_m, BACK_WIDTH_M, rel_tol=GEOMETRIC_REL)
    assert by_layer["back_right"].material is None
    totals, walls = corner_areas(rows), corner_wall_areas(rows)
    assert sorted(totals) == sorted(WIDTHS)
    for corner, total in totals.items():
        assert math.isclose(total, WIDTHS[corner] * HEIGHT_M, rel_tol=GEOMETRIC_REL), corner
        assert math.isclose(total, walls[corner], rel_tol=GEOMETRIC_REL), corner


def _on_wall(point: tuple[float, float], wall: str, lx: float, ly: float) -> bool:
    x, y = point
    return math.isclose({"x0": x, "xL": x - lx, "y0": y, "yL": y - ly}[wall], 0.0, abs_tol=1e-12)


@pytest.mark.parametrize("front_wall", ["x0", "xL", "y0", "yL"])
def test_corner_row_ends_sit_on_the_front_back_and_side_walls(front_wall: str) -> None:
    """給畫面的契約：u=0 那一端在前牆（前兩角）或後牆（後兩角）上，u=斜牆寬那一端在那一側的側牆上；換前牆也一樣。"""
    from aosr.reporting.corner_zone_rows import corner_surface_rows

    item = scheme(f"cz-ends-{front_wall}", plan_document(front_wall=front_wall, cuts=FOUR_CUTS))
    plan = item.scene.plan
    assert plan is not None
    frame, room = plan.frame(item.scene.room_m), item.scene.room_m
    back = {"x0": "xL", "xL": "x0", "y0": "yL", "yL": "y0"}[front_wall]
    rows = corner_surface_rows(plan, room)
    assert [row.corner for row in rows] == ["front_left", "front_right", "back_left", "back_right"]
    for row in rows:
        end_wall = front_wall if row.corner.startswith("front") else back
        assert _on_wall(row.u0_xy_m, end_wall, room.Lx, room.Ly), (row.corner, row.u0_xy_m)
        assert _on_wall(row.u1_xy_m, frame.box_wall(row.corner), room.Lx, room.Ly), (row.corner, row.u1_xy_m)
        length = math.dist(row.u0_xy_m, row.u1_xy_m)
        assert math.isclose(length, row.width_m, rel_tol=GEOMETRIC_REL) and math.isclose(
            row.width_m, WIDTHS[row.corner], rel_tol=GEOMETRIC_REL)


# ---- 撞名與第一階段 ------------------------------------------------------------------------------------------


def _collision_scheme(corner_ids: tuple[str, str] = ("a", "b")) -> Scheme:
    corner = [{**zone, "id": name} for zone, name in zip(u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0), corner_ids,
                                                         strict=True)]
    side = [cell("a", (0.0, 1.5), (0.0, HEIGHT_M), 900.0), cell("b", (1.5, 3.0), (0.0, HEIGHT_M), 1100.0)]
    return scheme("cz-collide", plan_document(cuts=FOUR_CUTS, corner_materials={
        name: WHOLE_CORNERS[name] for name in ("front_right", "back_left", "back_right")},
        corner_zones={"front_left": corner}), side_wall_zones=side)


def test_side_wall_zone_with_the_same_id_keeps_its_own_material() -> None:
    """側牆 y0 與它那一側的斜牆都有 a、b 兩區、材料不同：圖層阻抗各歸各的，側牆分區的面積不收斜牆那幾區。"""
    from aosr.physics import reflection_screen
    from aosr.physics.three_lane_report_plan import PlanRoom, layer_impedance_rows, plan_faces
    from aosr.reporting.validation import checked_scheme_inputs
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.materials.construction_models import ConstantImpedance
    from aosr.geometry.report_plan import PlanCornerMaterial
    from tests.engine._directivity import DIRECTIVITY

    item = _collision_scheme()
    plan = item.scene.plan
    assert plan is not None
    room = PlanRoom.of(plan, item.scene.room_m, item.scene.surface_zones_by_wall)
    corners = {name: PlanCornerMaterial.model_validate(value) for name, value in (plan.corner_materials or {}).items()}
    rows = layer_impedance_rows(room, plan_faces(room).layers,
                                {wall: ConstantImpedance(impedance_pa_s_m=2000.0) for wall in Wall.all()},
                                (63.0,), density_kg_m3=1.2, sound_speed_m_s=343.0, corner_materials=corners)
    assert (rows["left.a"], rows["left.b"], rows["front_left.a"], rows["front_left.b"]) == (900.0, 1100.0, 300.0, 5000.0)
    _checked, documents = checked_scheme_inputs(item, capabilities=load_capabilities(config_path("capabilities.toml")),
                                                directivity=DIRECTIVITY)
    inputs = next(iter(documents.values()))[1]
    areas = reflection_screen._plan_zone_areas(inputs)
    left = {layer: area for layer, area in room.layer_areas_m2().items() if layer.startswith("left.")}
    assert areas[("y0", "a")] == left["left.a"] and areas[("y0", "b")] == left["left.b"]


def test_stage_one_wall_cuts_ignore_corner_zones_with_side_wall_ids() -> None:
    """第一階段算門窗被平面裁掉多少：斜牆的 a、b 不併進側牆的 a、b（改斜牆代號答案逐位不變）。"""
    from aosr.reporting.stage_one_walls import _cut_by_plan

    assert _cut_by_plan(_collision_scheme(("a", "b"))) == _cut_by_plan(_collision_scheme(("p", "q")))


def test_stage_one_handles_corner_zones() -> None:
    """第一階段：會換房型的搜尋遇到斜牆分區先擋（重排斜牆分區還沒做）；統一吸音空殼連斜牆分區一起拿掉；
    牆面身分把斜牆分區的材料併進它那一側的側牆。"""
    from aosr.reporting.stage_one_walls import own_walls_key, refit_problem, uniform_absorption_shell_scheme

    item = _four_zoned("cz-stage1", a=300.0, b=5000.0)
    assert refit_problem(item) is not None and "corner_zones" in (refit_problem(item) or "")
    shell = uniform_absorption_shell_scheme(item)
    assert shell.scene.plan is not None and shell.scene.plan.corner_zones is None
    other = _four_zoned("cz-stage1-other", a=300.0, b=4000.0)
    assert own_walls_key(item) != own_walls_key(other)
    moved = _four_zoned("cz-stage1-moved", a=300.0, b=5000.0, at_m=0.25)
    assert own_walls_key(item) == own_walls_key(moved)


_TABLE: dict[str, object] = {"kind": "measured_impedance", "points": [
    {"frequency_hz": 100.0, "real_pa_s_m": 900.0, "imag_pa_s_m": -300.0},
    {"frequency_hz": 1000.0, "real_pa_s_m": 700.0, "imag_pa_s_m": -100.0}],
    "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.1}], "backing": "rigid"},
    "source_and_conditions": "考卷用", "fill_rule": "log_linear_table_base_assembly_outside_v1"}


def test_report_text_names_the_measured_corner_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    """命令列報表：斜牆一區用實測表時，實測段與接縫報告照子圖層名「角名.區代號」列（整面斜牆的實測表照舊用角名）。

    接縫的數字（底構造要雙精度，同程式考卷的 JAX 是預設精度）不在這裡算：只換掉 ``table_seams``，記下交給它的是哪幾張表；
    接縫數學本身沒改，由 test_measured_reporting 照舊守。"""
    from aosr.config.capabilities import load_capabilities
    from aosr.config.paths import config_path
    from aosr.materials.construction_models import MeasuredImpedance
    from aosr.physics import report_measured_text, report_output
    from aosr.reporting.validation import checked_scheme_inputs
    from tests.engine._directivity import DIRECTIVITY

    zones = {corner: u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0) for corner in ("front_left", "front_right")}
    zones["front_left"][0] = {**zones["front_left"][0], "material": _TABLE}
    item = scheme("cz-measured", plan_document(cuts=FRONT_ONLY, corner_zones=zones))
    plan = item.scene.plan
    assert plan is not None
    handed: list[list[str]] = []

    def seams(tables: dict[str, MeasuredImpedance], **_air: float) -> dict[str, tuple[()]]:
        handed.append(sorted(tables))
        return {name: () for name in tables}

    monkeypatch.setattr(report_output, "table_seams", seams)
    monkeypatch.setattr(report_measured_text, "table_seams", seams)
    assert sorted(report_output._corner_seams(plan, density_kg_m3=1.2, sound_speed_m_s=343.0)) == ["front_left.a"]
    _checked, documents = checked_scheme_inputs(item, capabilities=load_capabilities(config_path("capabilities.toml")),
                                                directivity=DIRECTIVITY)
    sections = report_measured_text.measured_text(next(iter(documents.values()))[1])
    assert handed == [["front_left.a"], ["front_left.a"]]
    assert any(section.startswith("front_left.a：實測表涵蓋 100–1000 Hz") for section in sections), sections
    assert any(section.startswith("front_left.a 接縫報告") for section in sections), sections
