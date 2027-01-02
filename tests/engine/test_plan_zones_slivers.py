"""非長方形房間的牆面分區貼著切角或彼此貼很近（#1454、#1458 回頭審）：房間殼不留洞、不留零面積三角形，跟區的順序無關。

三個觸發都是回頭審給的：天花的區界正好過切角線（裁出零面積的細三角，命中判斷挑錯區）、天花區界離切角線跟另一條
區界的交點只差 0.05 mm（細三角被捨掉，殼上留洞）、牆面上 0.05 mm 的窄帶（被捨掉，兩旁不補，殼上留洞）。
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from aosr.config.shell_lane import SHELL_GEOMETRY_TOL_M
from aosr.geometry import plan_zones
from aosr.geometry.plan_zones import ZoneBox, plan_wall_of, zone_of, zoned_room_shell
from aosr.geometry.room_shell import RoomShell, Vec3
from aosr.geometry.shoebox import Room
from aosr.geometry.report_surfaces import RectangleZone, ZonesByWall
from aosr.physics.shell_paths import shell_path_table
from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces
from aosr.geometry.report_plan import RoomPlan
from tests.engine import _box_lining_probe

ROOM = Room(6.0, 4.0, 3.0)
NO_CUT = {"along_end_m": 0.0, "along_side_m": 0.0}
CUT = {"along_end_m": 0.8, "along_side_m": 0.8}
MATERIAL = {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}
WELD_M = 1e-4


def _plan(**corners: object) -> RoomPlan:
    document: dict[str, object] = {
        "front_wall": "x0", "left": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "right": {"front_inset_m": 0.0, "back_inset_m": 0.0},
        "front_left": NO_CUT, "front_right": NO_CUT, "back_left": NO_CUT, "back_right": NO_CUT}
    return RoomPlan.model_validate(document | corners)


def _zone(name: str, u: tuple[float, float], v: tuple[float, float]) -> RectangleZone:
    return RectangleZone.model_validate({"area": "rectangle", "id": name, "u_m": list(u), "v_m": list(v),
                                         "material": MATERIAL})


def _grid(xs: tuple[float, ...], ys: tuple[float, ...]) -> tuple[RectangleZone, ...]:
    return tuple(_zone(f"r{row}c{col}", (xs[col], xs[col + 1]), (ys[row], ys[row + 1]))
                 for row in range(len(ys) - 1) for col in range(len(xs) - 1))


CASES: dict[str, tuple[RoomPlan, ZonesByWall]] = {
    # 天花沿 x=5.7、y=0.5 分四區，後左切 0.8：(5.7, 0.5) 正好在切角線上。
    "on-the-cut": (_plan(back_left=CUT), {"ceiling": _grid((0.0, 5.7, 6.0), (0.0, 0.5, 4.0))}),
    # 後兩角切 0.8，天花沿 x=5.6、y=0.40005 分四區：切角線在 x=5.6 是 y=0.4。
    "near-the-cut": (_plan(back_left=CUT, back_right=CUT), {"ceiling": _grid((0.0, 5.6, 6.0), (0.0, 0.40005, 4.0))}),
    # 前牆 y=1 到 1.00005 一條窄帶。
    "narrow-band": (_plan(back_left=CUT), {"x0": (_zone("a", (0.0, 1.0), (0.0, 3.0)),
                                                  _zone("b", (1.0, 1.00005), (0.0, 3.0)),
                                                  _zone("c", (1.00005, 4.0), (0.0, 3.0)))}),
}


def _shell(plan: RoomPlan, zones: ZonesByWall) -> tuple[PlanRoom, RoomShell]:
    room = PlanRoom.of(plan, ROOM, zones)
    return room, zoned_room_shell(room.plan, room.height_m, room.limits, room.frame, room.zone_map(), snap_m=WELD_M)


def _reversed(zones: ZonesByWall) -> ZonesByWall:
    return {wall: tuple(reversed(cells)) for wall, cells in zones.items()}


@pytest.mark.parametrize("name", CASES)
def test_shell_has_no_hole_and_no_zero_area_triangle(name: str) -> None:
    """抓：裁切留下的細三角（寬只剩捨入）、捨掉的細條在殼上留下的洞。每條邊恰好兩個三角形反向共用，每個三角形都有寬度。"""
    plan, zones = CASES[name]
    _, shell = _shell(plan, zones)
    edges: dict[tuple[tuple[float, ...], tuple[float, ...]], int] = {}
    for triangle in shell.shell:
        points = (triangle.a, triangle.b, triangle.c)
        for index in range(3):
            key = (tuple(points[index]), tuple(points[(index + 1) % 3]))
            edges[key] = edges.get(key, 0) + 1
        longest = max(math.dist(points[k - 1], points[k]) for k in range(3))
        assert 2.0 * _triangle_area(*points) / longest > WELD_M, (triangle.layer, points)
    assert all(count == 1 for count in edges.values())
    assert all(edges.get((b, a)) == 1 for a, b in edges), "殼上有洞：有邊只被一個三角形用"


@pytest.mark.parametrize("name", CASES)
def test_zone_order_does_not_change_the_shell(name: str) -> None:
    """守門（修前也綠，留著擋以後改壞）：只把同一面的區反過來排，各區面積不准變。回頭審那條「區序一反、命中的區就變」
    的症狀由 :func:`test_ceiling_reflection_lands_in_one_zone_whatever_the_order` 抓（修前紅）。"""
    plan, zones = CASES[name]
    first = _layer_areas(_shell(plan, zones)[1])
    second = _layer_areas(_shell(plan, _reversed(zones))[1])
    assert first.keys() == second.keys()
    assert all(math.isclose(first[layer], second[layer], rel_tol=1e-12, abs_tol=1e-12) for layer in first)


@pytest.mark.parametrize(("name", "source", "receiver", "layer"), [
    ("on-the-cut", (5.74, 1.53, 1.5), (5.74, 2.33, 1.5), "ceiling.r1c1"),
    ("near-the-cut", (5.60001, 0.40003, 1.0), (5.60001, 0.40003, 1.6), "ceiling.r1c1"),
])
def test_ceiling_reflection_lands_in_one_zone_whatever_the_order(name: str, source: tuple[float, float, float],
                                                                 receiver: tuple[float, float, float], layer: str) -> None:
    """抓：天花那一條一次反射在一種區序下打到零面積的細三角、另一種打到真的區，或者整條漏掉（殼上有洞）。"""
    plan, zones = CASES[name]
    found = []
    for order in (zones, _reversed(zones)):
        room, _ = _shell(plan, order)
        paths = shell_path_table(plan_faces(room), source, receiver, max_order=1, tol_m=SHELL_GEOMETRY_TOL_M)
        hits = [paths.layers[int(paths.bounce_layer[index, 0])] for index in range(paths.path_count)
                if int(paths.order[index]) == 1 and plan_wall_of(paths.layers[int(paths.bounce_layer[index, 0])]) == "ceiling"]
        found.append(hits)
    assert found[0] == found[1] == [layer]


def test_narrow_band_closes_up_on_the_wall() -> None:
    """窄帶兩旁的區接在同一條線上：前牆只剩 a、c 兩區，面積加起來等於整面（窄帶本身零寬不留）。"""
    plan, zones = CASES["narrow-band"]
    areas = _layer_areas(_shell(plan, zones)[1])
    front = {layer: area for layer, area in areas.items() if plan_wall_of(layer) == "front"}
    assert {zone_of(layer) for layer in front} == {"a", "c"}
    assert math.isclose(sum(front.values()), ROOM.Ly * ROOM.Lz, rel_tol=1e-12)


def _layer_areas(shell: RoomShell) -> dict[str, float]:
    areas: dict[str, float] = {}
    for triangle in shell.shell:
        areas[triangle.layer] = areas.get(triangle.layer, 0.0) + _triangle_area(triangle.a, triangle.b, triangle.c)
    return areas


def _triangle_area(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    cross = ((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
             (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
             (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return math.hypot(*cross) / 2.0


# 後左切角陡（沿端 0.8、沿側 0.4），天花 y 界線 0.79985 跨過切角線的地方在 x=5.99993，離外緣 6 不到焊接距離：
# 外緣 6 是平面頂點，不准被拉進去貼那個交點（回頭審的審查抓到的洞：天花 x 5.99993–6 那一條沒有區蓋到）。
STEEP_CUT: tuple[RoomPlan, ZonesByWall] = (_plan(back_left={"along_end_m": 0.8, "along_side_m": 0.4}),
             {"ceiling": _grid((0.0, 3.0, 6.0), (0.0, 0.79985, 4.0))})
# 前牆 y0，前左切 0.55、後右沿側 0.6，天花 x 0.28、y 0.55 與 3.999 分六區：裁出來的區頂點彼此只差捨入，
# 不焊在一起，相鄰兩區的共用邊就對不上（fuzz 找到的形狀，拿掉焊接殼上就有開口邊）。
WELDED: tuple[RoomPlan, ZonesByWall] = (RoomPlan.model_validate({
    "front_wall": "y0", "left": {"front_inset_m": 0.2, "back_inset_m": 0.0},
    "right": {"front_inset_m": 0.2, "back_inset_m": 0.0},
    "front_left": {"along_end_m": 0.55, "along_side_m": 0.55}, "front_right": NO_CUT, "back_left": NO_CUT,
    "back_right": {"along_end_m": 0.0, "along_side_m": 0.6}}),
    {"ceiling": _grid((0.0, 0.28, 6.0), (0.0, 0.55, 3.999, 4.0))})


@pytest.mark.parametrize("case", [STEEP_CUT, WELDED], ids=["steep-cut", "welded"])
def test_shell_is_closed_and_each_face_fully_covered(case: tuple[RoomPlan, ZonesByWall]) -> None:
    """抓：外緣被拉進去留下的細條洞、沒焊的開口邊。每條邊恰好兩個三角形反向共用，天花各區面積加起來等於沒分區的天花。"""
    plan, zones = case
    room, shell = _shell(plan, zones)
    edges: dict[tuple[tuple[float, ...], tuple[float, ...]], int] = {}
    for triangle in shell.shell:
        points = (triangle.a, triangle.b, triangle.c)
        for index in range(3):
            key = (tuple(points[index]), tuple(points[(index + 1) % 3]))
            edges[key] = edges.get(key, 0) + 1
    assert all(count == 1 and edges.get((b, a)) == 1 for (a, b), count in edges.items()), "殼上有開口邊"
    whole = _layer_areas(room.plan.room_shell(room.height_m, room.limits, frame=room.frame))
    zoned = sum(area for layer, area in _layer_areas(shell).items() if plan_wall_of(layer) == "ceiling")
    assert math.isclose(zoned, whole["ceiling"], rel_tol=1e-12)


def test_reflection_next_to_the_outer_edge_hits_the_ceiling() -> None:
    """抓：外緣那一條細條沒有區，x=5.99996 往上的一次反射直接穿過天花（審查的重現：命中清單是空的）。"""
    plan, zones = STEEP_CUT
    room, _ = _shell(plan, zones)
    paths = shell_path_table(plan_faces(room), (5.99996, 2.0, 1.0), (5.99996, 2.0, 1.6), max_order=1,
                             tol_m=SHELL_GEOMETRY_TOL_M)
    hits = [paths.layers[int(paths.bounce_layer[index, 0])] for index in range(paths.path_count)
            if int(paths.order[index]) == 1]
    assert "ceiling.r1c1" in hits


def test_zones_that_leave_part_of_a_face_uncovered_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """抓：併線哪天又把外緣往內拉，殼上的洞不會無聲留著——各區面積加起來不等於整面就擋下來。"""
    real = plan_zones._flat_lines

    def pulled_in(polygon: Sequence[Vec3], cells: Sequence[ZoneBox], tol_m: float,
                  ) -> tuple[dict[float, float], dict[float, float]]:
        xs, ys = real(polygon, cells, tol_m)
        return {value: (5.9 if target == 6.0 else target) for value, target in xs.items()}, ys

    monkeypatch.setattr(plan_zones, "_flat_lines", pulled_in)
    plan, zones = STEEP_CUT
    with pytest.raises(ValueError, match="ceiling 的分區沒有剛好蓋滿整面"):
        _shell(plan, zones)


def test_zone_bounds_that_never_touch_are_not_dragged_along_a_chain() -> None:
    """Astra 再審 #1470 r1-2：天花七條橫帶，第 0、2、4、6 條各在 x=3、3.00009、3.00018、3.00027 分左右（彼此不相接）。
    第一版把相距不到焊接距離的界線連鎖成一串、整串貼到 3，最遠的那條移了 0.27 mm（焊接距離 0.1 mm）：
    x=3.00013 的反射點照分區清單在 L6，殼上卻換到 R6，能量差 4.77 倍。每條界線最多移兩個焊接距離。"""
    cells = []
    for row, split in enumerate((3.0, None, 3.00009, None, 3.00018, None, 3.00027)):
        v = (row / 2, (row + 1) / 2 if row < 6 else 4.0)
        parts = [("W", (0.0, 6.0))] if split is None else [("L", (0.0, split)), ("R", (split, 6.0))]
        cells += [_zone(f"{name}{row}", u, v) for name, u in parts]
    room, shell = _shell(_plan(), {"ceiling": tuple(cells)})
    table = shell_path_table(plan_faces(room), (3.00013, 3.5, 1.0), (3.00013, 3.5, 1.6), max_order=1,
                             tol_m=SHELL_GEOMETRY_TOL_M)
    ceiling = [table.layers[int(layer)] for layer in table.bounce_layer[table.order == 1, 0]
               if table.layers[int(layer)].startswith("ceiling.")]
    assert ceiling == ["ceiling.L6"]
    for name, split in (("L0", 3.0), ("L2", 3.00009), ("L4", 3.00018), ("L6", 3.00027)):
        xs = [point[0] for triangle in shell.shell if triangle.layer == f"ceiling.{name}"
              for point in (triangle.a, triangle.b, triangle.c)]
        assert abs(max(xs) - split) <= 2 * WELD_M, name


def test_corner_zone_welded_away_in_the_mesh_does_not_refuse_the_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Astra 再審 #1470 r1-3：三個角切得不一樣，天花 r0c1 那一區裁完只剩比焊接距離還小的三角形；反射那一路的房間殼
    留著它（照它算阻抗），有限元素網格焊接後它整區不見。第一版說「layer_impedances 有網格裡沒有的圖層」，整個方案在
    求解前被拒。網格上沒有面積的圖層不算錯，照常往下解。"""
    from aosr.geometry.shoebox import Point, Wall
    from aosr.physics import fem_batch

    def cut(end: float, side: float) -> dict[str, float]:
        return {"along_end_m": end, "along_side_m": side}

    plan = _plan(back_left=cut(0.8, 0.8), back_right=cut(0.8, 0.4), front_left=cut(0.40005, 0.8))
    room, shell = _shell(plan, {"ceiling": _grid((0.0, 5.6, 6.0), (0.0, 0.40005, 4.0))})
    own = {triangle.layer: 2000.0 for triangle in shell.shell if triangle.layer.startswith("ceiling.")}
    assert "ceiling.r0c1" in own

    class Reached(Exception):
        pass

    def solve(*_args: object, **_kwargs: object) -> object:
        raise Reached

    monkeypatch.setattr(fem_batch, "FEM_GEOMETRIC_CROSSOVER_CAP_HZ", 10.0)
    monkeypatch.setattr(fem_batch, "assemble_shell_operators", lambda mesh: None)
    monkeypatch.setattr(fem_batch, "solve_shell_responses_many", solve)
    with pytest.raises(Reached):
        fem_batch.solve_plan_fem_energies_many(
            plan=room.plan, frame=room.frame, limits=room.limits, zones=room.zone_map(), layer_impedances=own,
            wall_impedances=dict.fromkeys(Wall.all(), 2000.0), frequencies_hz=(10.0,), density_kg_m3=1.2,
            sound_speed_m_s=343.0, candidates={"c": ({"s": Point(1.0, 2.0, 1.0)}, {"r": Point(3.0, 2.0, 1.0)})})
    with pytest.raises(ValueError, match="房間殼裡沒有的圖層"):
        fem_batch.solve_plan_fem_energies_many(
            plan=room.plan, frame=room.frame, limits=room.limits, zones=room.zone_map(),
            layer_impedances=own | {"ceiling.nowhere": 2000.0},
            wall_impedances=dict.fromkeys(Wall.all(), 2000.0), frequencies_hz=(10.0,), density_kg_m3=1.2,
            sound_speed_m_s=343.0, candidates={"c": ({"s": Point(1.0, 2.0, 1.0)}, {"r": Point(3.0, 2.0, 1.0)})})


@pytest.mark.parametrize(("corners", "wall", "zones"), [
    ({}, "ceiling", _grid((0.0, 3.0, 3.00006, 3.00012, 6.0), (0.0, 2.0, 2.00006, 2.00012, 4.0))),
    ({"front_left": {"along_end_m": 0.4, "along_side_m": 1.6}}, "floor",
     _grid((0.0, 0.39985, 0.4, 6.0), (0.0, 0.4001, 0.40011, 4.0))),
], ids=["ceiling-grid", "floor-near-cut"])
def test_zone_cells_thinner_than_a_weld_still_mesh(corners: dict[str, object], wall: str,
                                                    zones: tuple[RectangleZone, ...]) -> None:
    """Fable 審 #1470 再審修補第 1 點：界線只貼最近的一條、最多貼一個焊接距離時，一串相隔 0.06 mm 的界線
    (焊接距離 0.1 mm) 會各自留下比焊接距離還窄的格子，有限元素網格焊接後邊界不再是一張乾淨的面，gmsh 拒絕
    （PLC 自交）。界線改成可貼到兩個焊接距離內的錨點：窄格整格貼掉，網格照常建得出來。"""
    from aosr.geometry.room_shell_mesh import generate_room_shell_mesh

    room, shell = _shell(_plan(**corners), {wall: zones})
    mesh = generate_room_shell_mesh(shell, weld_m=WELD_M, max_frequency_hz=60.0, elements_per_wavelength=6,
                                    sound_speed_m_s=343.0, random_seed=1)
    whole = _layer_areas(room.plan.room_shell(room.height_m, room.limits, frame=room.frame))
    wide = {cell.id for cell in zones
            if cell.u_m[1] - cell.u_m[0] > 2 * WELD_M and cell.v_m[1] - cell.v_m[0] > 2 * WELD_M}
    wall_layers = [layer for layer in mesh.layer_names if plan_wall_of(layer) == wall]
    assert len(mesh.tetrahedra) > 0
    assert {zone_of(layer) for layer in wall_layers} == wide
    assert math.isclose(mesh.volume_m3(), whole["floor"] * room.height_m, rel_tol=1e-12)
    assert math.isclose(sum(mesh.layer_area_m2(layer) for layer in wall_layers), whole[wall], rel_tol=1e-12)


def test_exact_one_centimetre_gaps_in_a_box_are_judged_alike_on_both_sides(tmp_path: Path) -> None:
    """左右各留剛好 1 公分的分區棉：鏡像的兩側同一個判定，長方形房跟零切角平面房也同一個。縫裡放行，棉邊與棉裡都擋。"""
    found = _box_lining_probe.measure(tmp_path, "box_edges_on_both_sides")["box_edges_on_both_sides"]
    assert "error" not in found, found
    for name, row in found.items():
        answers = cast(list[str], row)
        if name.startswith("strip"):
            assert [float(value) for value in answers] == pytest.approx([1.48 * 0.10 * 1.2] * 4, rel=1e-6), (name, found)
        else:
            who = "喇叭 main" if name.endswith("speaker") else "座位 main"
            assert all(who in text and "貼材裡" in text for text in answers), (name, found)


@pytest.fixture(scope="module")
def sealed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    """挖掉的板相碰、重疊或頂到對牆，與 0.2 毫米臨界寬的貼材（#2168 第一輪審查），同一支子行程量一次。"""
    return _box_lining_probe.measure(
        tmp_path_factory.mktemp("sealed"), "box_scheme_field_with_sealed_panels", "box_narrow_room_field_with_sealed_panels",
        "box_critical_width_mirrors", "box_narrow_end_strip_is_mirrored", "box_field_points_outside_or_all_sealed")


@pytest.mark.parametrize(("probe", "name", "pairs"), [
    *(("box_scheme_field_with_sealed_panels", name, 14) for name in ("touching", "overlapping", "to_the_wall", "past_the_wall", "gap")),
    *(("box_narrow_room_field_with_sealed_panels", name, 1) for name in ("24", "22", "12", "11", "25"))])
def test_field_survives_panels_that_leave_no_air(sealed: dict[str, dict[str, object]], probe: str, name: str, pairs: int) -> None:
    """抓：相對的圓孔板相碰、重疊或單獨一塊頂到、超過對牆時，被封死的取樣點推到網格外，整張聲壓場跟著不見。

    封死的點能量剛好是 0、存檔落在最暗那一級，其餘每一點都有限且大於零；塞滿的那一段就是把房間切短、切口換成硬牆，座位與
    其餘取樣點都跟那間沒有貼材的房間同一個答案。``gap`` 與 25 公分那間還留 1 公分縫，一點都不准標成封死。"""
    found = cast(dict[str, object], sealed[probe][name])
    assert "error" not in found, found
    assert found["pairs"] == pairs and found["all_finite"] and found["silent_exactly_where_sealed"] and found["sealed_is_darkest"], found
    if name in ("gap", "25"):
        assert found["sealed"] == 0, found
    else:
        assert 0 < cast(int, found["sealed"]) < cast(int, found["points"]) and cast(int, found["compared"]) > 50, found
        assert cast(float, found["field"]) < 0.02 and cast(float, found["seats"]) < 0.02, found


@pytest.mark.parametrize("name", ["floor, 1 cm past y0", "floor, 1 cm past x0", "floor, 3 cm past y0", "past, above the ceiling",
                                  "touching, air sealed and outside"])
def test_field_points_outside_the_room_still_stop(sealed: dict[str, dict[str, object]], name: str) -> None:
    """抓：牆角的貼材往牆外多長 2 公分供裁切，本來就在房間外的取樣點落進那一截，被當成封死、無聲記成 0。同一次給的還有
    有空氣的點與真的封死的點，也不准把它蓋過去。"""
    assert sealed["box_field_points_outside_or_all_sealed"][name] == "Point is outside of the mesh."


@pytest.mark.parametrize(("name", "silent"), [
    ("floor, inside", [False, False, False]), ("past, inside", [False, True]), ("touching, air and sealed", [False, True, True]),
    ("touching, all sealed", [True, True])])
def test_field_points_inside_the_room_are_silent_only_where_sealed(sealed: dict[str, dict[str, object]], name: str, silent: list[bool]) -> None:
    """房裡的點（含剛好在牆面上的）：封死的每一頻都剛好是 0，其餘都不是；全部封死也照回，座位能量跟沒取樣時同一個。"""
    assert sealed["box_field_points_outside_or_all_sealed"][name] == [silent, silent]


def test_a_plane_with_no_air_at_all_is_stored_as_the_darkest_level(sealed: dict[str, dict[str, object]]) -> None:
    """抓：整片取樣面都封死時求解拋錯，或全零的場存成最亮那一級。"""
    assert sealed["box_field_points_outside_or_all_sealed"]["plane"] == {"energy": [[0.0] * 4] * 2, "stored": [255] * 8, "seat": True}


@pytest.mark.parametrize("name", ["middle", "middle far", "beside a narrower one", "end perforated", "end cotton", "ceiling", "v"])
def test_lining_at_the_welding_limit_is_judged_alike_on_both_sides(sealed: dict[str, dict[str, object]], name: str) -> None:
    """抓：剛好 0.2 毫米寬的貼材，一側被併掉、喇叭在 12 公分板裡照樣放行，鏡像那一側卻擋下。宣告了貼材卻撐不起體積就明講是哪一區
    太窄，兩側（與零切角平面房）同一句話，不准無聲當成裸牆。"""
    answers = cast(list[str], sealed["box_critical_width_mirrors"][name])
    assert len(set(answers)) == 1, answers
    assert ("ceiling.b" if name == "ceiling" else "x0.b") in answers[0] and "太窄" in answers[0], answers


def test_strips_beside_the_welding_limit_keep_their_old_answer(sealed: dict[str, dict[str, object]]) -> None:
    """對照：寬一點的 0.3 毫米貼材照貼，裡面的喇叭兩側都擋，外面的聲壓左右同一組；窄帶自己沒有貼材時照舊併進旁邊，不拒收。"""
    found = sealed["box_critical_width_mirrors"]
    assert "error" not in found, found
    assert all("喇叭 main" in text and "貼材裡" in text for text in cast(list[str], found["wider"])), found["wider"]
    volumes = [cast(dict[str, float], json.loads(text)) for text in cast(list[str], found["bare strip"])]
    assert len(volumes) == 2 and all(set(row) == {"front.a 0", "front.c 0"} for row in volumes), volumes
    for row in volumes:
        assert sum(row.values()) == pytest.approx(0.06 * 2.0 * 1.5, rel=1e-6), volumes  # 窄帶併掉之後兩塊棉接滿整面牆
    for name in ("perforated", "cotton"):
        assert cast(dict[str, float], sealed["box_narrow_end_strip_is_mirrored"][name])["relative"] < 0.02, sealed
