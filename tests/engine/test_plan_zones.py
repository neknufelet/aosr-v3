"""非長方形房間牆面上的矩形分區（票 #1403 第四刀 d1）：房間殼照分區切成子圖層，單一方案整套跑得完。

最重的一題拿「沒推沒切的平面」跟長方體那一路逐項比，兩邊用同一組分區（每區阻抗、散射都不同）：
直達、反射、干涉要對得上，晚期因為分格不同只守百分之二。有限元素一律注入同一份能量。
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from typing import cast

import numpy as np
import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point, Room, Wall
from aosr.materials.construction_models import ConstructionNote
from aosr.physics import plan_corner_impedances, plan_layer_materials
from aosr.physics.fem_batch import solve_plan_fem_energies_many
from aosr.physics.report_plan import plan_limits
from aosr.materials.construction_models import MeasuredImpedance
from aosr.physics.report_surfaces import RectangleZone, ZonesByWall
from aosr.geometry.plan_zones import plan_wall_of, zone_layer, zone_of, zoned_room_shell
from aosr.physics.three_lane_report_plan import PlanRoom
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import RoomPlan, Scheme
from tests.engine._surface_zone_cases import NEW, zone_document
from tests.engine.test_run_views_plan import _by_route, _views
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _relative, _run, _with_plan

# 外框每一面（兩軸長度）；切線放在 0.43／0.57，不落在喇叭與座位的對稱線上，反彈點不會剛好打在區界。
SIZES = {"ceiling": (6.0, 4.0), "x0": (4.0, 3.0), "xL": (4.0, 3.0), "y0": (6.0, 3.0), "yL": (6.0, 3.0)}
SPLIT_U, SPLIT_V = 0.43, 0.57


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _zoned_document() -> dict[str, object]:
    """6×4×3 參考房，五面各 2×2、地板整面；每區阻抗與散射都不同（相同就看不出圖層有沒有對錯）。

    反彈點剛好打在兩區的界線上時，長方體那一路照「左閉右開」取區、房間殼照三角形的搜尋順序取，兩邊可能不同
    （都說得通，量測為零）；所以切線不放在半中間。
    """
    document = zone_document() | {"scheme_id": "plan-zones"}
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    count = 0
    for wall, (width, height) in SIZES.items():
        cuts_u, cuts_v = (0.0, SPLIT_U * width, width), (0.0, SPLIT_V * height, height)
        cells: list[dict[str, object]] = []
        for row in range(2):
            for col in range(2):
                count += 1
                cells.append({"area": "rectangle", "id": f"r{row}_c{col}", "u_m": [cuts_u[col], cuts_u[col + 1]],
                              "v_m": [cuts_v[row], cuts_v[row + 1]],
                              "material": {"kind": "constant_impedance", "impedance_pa_s_m": 500.0 + 211.0 * count},
                              "scattering": {"value": round(0.05 + 0.03 * (count % 7), 2), "source": "考卷用"}})
        zones[wall] = cells
    return document


def _zoned_scheme() -> Scheme:
    return Scheme.model_validate(_zoned_document())


def _corner_materials(*corners: str) -> dict[str, object]:
    return {corner: {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 900.0 + 100.0 * index}}
            for index, corner in enumerate(corners)}


@pytest.fixture(scope="module")
def box_and_flat(capabilities: CapabilityTable) -> Iterator[tuple[SchemeResult, SchemeResult]]:
    base = _zoned_scheme()
    yield _run(base, capabilities), _run(_with_plan(base, _plan()), capabilities)


def test_zone_layer_names_round_trip() -> None:
    assert zone_layer("back_left", "r0_c1") == "back_left.r0_c1"
    assert plan_wall_of("back_left.r0_c1") == "back_left" and zone_of("back_left.r0_c1") == "r0_c1"
    assert plan_wall_of("floor") == "floor" and zone_of("floor") is None
    with pytest.raises(ValueError, match="句點"):
        zone_layer("x0", "a.b")


def test_zoned_shell_is_closed_and_conforming() -> None:
    """後兩角切 0.8 m、五面各 2×2：每條邊恰好兩個三角形用（反向），體積與各面面積對得上平面。

    逐位比邊只在側牆沒內推時成立；側牆內推（斜的側牆）時天花裁切與牆面切點會差一個進位，有限元素網格照焊接距離
    （0.1 mm）接起來，那一種由 test_fem_splits_the_zoned_ceiling 與房間殼檢查守。"""
    item = _with_plan(_zoned_scheme(), _plan(back_left=BACK_CUT, back_right=BACK_CUT,
                                             corner_materials=_corner_materials("back_left", "back_right")))
    plan, room = item.scene.plan, item.scene.room_m
    assert plan is not None
    zoned = PlanRoom.of(plan, room, item.scene.surface_zones_by_wall)
    shell = zoned_room_shell(zoned.plan, zoned.height_m, zoned.limits, zoned.frame, zoned.zone_map())
    edges: dict[tuple[tuple[float, ...], tuple[float, ...]], int] = {}
    volume = 0.0
    areas: dict[str, float] = {}
    for triangle in shell.shell:
        points = (triangle.a, triangle.b, triangle.c)
        for index in range(3):
            key = (tuple(points[index]), tuple(points[(index + 1) % 3]))
            edges[key] = edges.get(key, 0) + 1
        a, b, c = points
        volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                   + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        cross = ((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
                 (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
                 (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        areas[triangle.layer] = areas.get(triangle.layer, 0.0) + math.hypot(*cross) / 2.0
    assert all(count == 1 for count in edges.values())
    assert all(edges.get((b, a)) == 1 for a, b in edges)
    floor_area = room.Lx * room.Ly - 2 * 0.5 * 0.8 * 0.8
    assert math.isclose(abs(volume), floor_area * room.Lz, rel_tol=1e-12)
    assert {plan_wall_of(layer) for layer in areas if zone_of(layer) is not None} == {
        "front", "back", "left", "right", "ceiling"}
    assert {layer for layer in areas if plan_wall_of(layer) in ("back_left", "back_right", "floor")} == {
        "back_left", "back_right", "floor"}
    assert len(areas) == 4 * 5 + 3
    assert math.isclose(areas["back_left"], 0.8 * math.sqrt(2.0) * room.Lz, rel_tol=1e-12)
    assert math.isclose(sum(value for layer, value in areas.items() if plan_wall_of(layer) == "ceiling"),
                        floor_area, rel_tol=1e-12)


@pytest.mark.parametrize("front_wall", ["x0", "xL", "y0", "yL"])
def test_zone_edges_typed_at_the_cut_leave_no_sliver(front_wall: str) -> None:
    """四角各切 0.9 m，每面直立牆的區界正好寫在切角那裡（0.9 與牆長減 0.9）：平面的牆端是算出來的、差一個進位，
    不貼過去就會留下寬 1e-16 m 的假圖層、甚至頂點重複而爆掉（#1454 審查）。兩端那兩區整個在平面外面，一塊都不留。"""
    room = Room(5.3, 4.1, 2.7)
    cut = {"along_end_m": 0.9, "along_side_m": 0.9}
    plan = RoomPlan.model_validate(_plan(front_left=cut, front_right=cut, back_left=cut, back_right=cut).model_dump(
        mode="json") | {"front_wall": front_wall})
    material = {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}

    def cells(length: float) -> tuple[RectangleZone, ...]:
        edges = (0.0, 0.9, round(length - 0.9, 10), length)
        return tuple(RectangleZone.model_validate({"area": "rectangle", "id": name, "u_m": [edges[k], edges[k + 1]],
                                                   "v_m": [0.0, room.Lz], "material": material})
                     for k, name in enumerate("abc"))

    zones: ZonesByWall = {"x0": cells(room.Ly), "xL": cells(room.Ly), "y0": cells(room.Lx), "yL": cells(room.Lx)}
    zoned = PlanRoom.of(plan, room, zones)
    shell = zoned_room_shell(zoned.plan, zoned.height_m, zoned.limits, zoned.frame, zoned.zone_map())
    layers = {triangle.layer for triangle in shell.shell}
    assert {zone_of(layer) for layer in layers if zone_of(layer) is not None} == {"b"}
    assert {plan_wall_of(layer) for layer in layers if zone_of(layer) == "b"} == {"front", "back", "left", "right"}
    areas = zoned.layer_areas_m2()
    assert min(areas.values()) > 0.1


def test_unzoned_shell_is_the_plain_shell() -> None:
    """沒有分區時沿用平面原本的房間殼，逐位不變。"""
    item = _with_plan(_zoned_scheme(), _plan(back_left=BACK_CUT, corner_materials=_corner_materials("back_left")))
    plan, room = item.scene.plan, item.scene.room_m
    assert plan is not None
    plain = PlanRoom.of(plan, room)
    assert not plain.zones
    assert zoned_room_shell(plain.plan, plain.height_m, plain.limits, plain.frame, {}).shell == plain.plan.room_shell(
        plain.height_m, plain.limits, frame=plain.frame).shell


def test_flat_zoned_plan_matches_the_zoned_box(box_and_flat: tuple[SchemeResult, SchemeResult]) -> None:
    """同一組分區：直達、反射、干涉逐帶相對差 1e-10 以內；晚期與 T20 只准差在 2% 以內（分格不同）。"""
    box, flat = box_and_flat
    for pair_box, pair_flat in zip(box.pairs, flat.pairs, strict=True):
        for a, b in zip(pair_box.report.bands, pair_flat.report.bands, strict=True):
            for name in ("direct_energy", "reflected_energy", "interference_energy"):
                assert _relative(getattr(a, name), getattr(b, name)) < 1e-10, name
            assert _relative(a.late_energy, b.late_energy) < 0.02
            assert a.t20_s is not None and b.t20_s is not None
            assert _relative(a.t20_s, b.t20_s) < 0.02
        assert pair_box.report.top.eyring_t60_by_band_s == pytest.approx(
            pair_flat.report.top.eyring_t60_by_band_s, rel=1e-12)


def test_flat_zoned_plan_path_table_matches(box_and_flat: tuple[SchemeResult, SchemeResult]) -> None:
    """路徑表每一列的牆名只寫牆（不帶區代號），距離與逐頻能量對得上長方體那一路。"""
    box, flat = box_and_flat
    for pair_box, pair_flat in zip(box.pairs, flat.pairs, strict=True):
        table_box, table_flat = pair_box.report.path_table, pair_flat.report.path_table
        assert table_box is not None and table_flat is not None
        rows_box = {(row.order, row.wall_sequence): row for row in table_box.rows}
        rows_flat = {(row.order, row.wall_sequence): row for row in table_flat.rows}
        assert set(rows_box) == set(rows_flat)
        assert not any("." in wall for key in rows_flat for wall in key[1])
        for key, row in rows_box.items():
            other = rows_flat[key]
            assert math.isclose(row.distance_m, other.distance_m, rel_tol=1e-12)
            assert other.relative_direct_energy == pytest.approx(row.relative_direct_energy, rel=1e-10, abs=0.0)


def test_flat_zoned_plan_scores_like_the_box(box_and_flat: tuple[SchemeResult, SchemeResult]) -> None:
    box, flat = box_and_flat
    states = [(item.category, item.state) for item in box.candidate.evaluations]
    assert states == [(item.category, item.state) for item in flat.candidate.evaluations]


def test_flat_zoned_plan_views_match_the_box(box_and_flat: tuple[SchemeResult, SchemeResult],
                                             capabilities: CapabilityTable) -> None:
    """結果頁反射圖：每條路徑的牆名、每個反彈點落在哪一區都跟長方體那一路一樣；折線、到達時間與大小照
    test_run_views_plan 同一組容差（結果頁存的座標捨到 0.1 mm）。"""
    box, flat = (_views(item, capabilities) for item in box_and_flat)
    touched = 0
    for pair_box, pair_flat in zip(box.reflections.pairs, flat.reflections.pairs, strict=True):
        routes_box, routes_flat = _by_route(pair_box.paths), _by_route(pair_flat.paths)
        assert set(routes_box) == set(routes_flat)
        for key, path in routes_box.items():
            other = routes_flat[key]
            assert other.zones == path.zones, key
            assert np.allclose(other.points, path.points, rtol=0.0, atol=2e-4), key
            assert math.isclose(path.t_ms, other.t_ms, abs_tol=2e-3) and math.isclose(path.db, other.db, abs_tol=0.02), key
            touched += any(zone is not None for hit in other.zones for _wall, zone in hit)
    assert touched


def test_cut_zoned_room_runs_and_zones_matter(capabilities: CapabilityTable) -> None:
    """後兩角切 0.8 m、側牆分區、斜牆自己給材質：整套跑得完；把一區換成很吸音，反射能量要變。"""
    plan = _plan(back_left=BACK_CUT, back_right=BACK_CUT,
                 corner_materials=_corner_materials("back_left", "back_right"))
    document = _zoned_document()
    base = _with_plan(Scheme.model_validate(document), plan)
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    for zone in zones["y0"]:
        zone["material"] = {"kind": "constant_impedance", "impedance_pa_s_m": 420.0}
    changed = _with_plan(Scheme.model_validate(document), plan)
    first, second = _run(base, capabilities), _run(changed, capabilities)
    assert first.pairs[0].report.path_table is not None
    reflected = [band.reflected_energy for band in first.pairs[0].report.bands]
    other = [band.reflected_energy for band in second.pairs[0].report.bands]
    assert all(math.isfinite(value) and value > 0.0 for value in reflected)
    assert max(_relative(a, b) for a, b in zip(reflected, other, strict=True)) > 1e-3


def test_zoned_side_wall_needs_its_own_slanted_wall_material() -> None:
    """側牆分了區，斜牆就沒有「跟側牆一樣」那一種材料可以跟：切出來的每一面斜牆都要自己給。"""
    with pytest.raises(ValueError, match="corner_materials"):
        _with_plan(_zoned_scheme(), _plan(back_left=BACK_CUT, back_right=BACK_CUT,
                                          corner_materials=_corner_materials("back_left")))


def test_measured_zone_on_a_plan_is_accepted() -> None:
    """非長方形房間的分區收實測表（H1）：原本拒收，現在驗得過；斜牆照舊不收（見 test_plan_corner_materials）。"""
    document = _zoned_document()
    zones = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    zones["x0"][0]["material"] = {"kind": "measured_impedance", "points": [
        {"frequency_hz": 100.0, "real_pa_s_m": 900.0, "imag_pa_s_m": -300.0},
        {"frequency_hz": 1000.0, "real_pa_s_m": 700.0, "imag_pa_s_m": -100.0}],
        "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.1}], "backing": "rigid"},
        "source_and_conditions": "考卷用", "fill_rule": "log_linear_table_base_assembly_outside_v1"}
    planned = _with_plan(Scheme.model_validate(document), _plan())
    planned_zones = planned.scene.surface_zones_by_wall
    assert planned.scene.plan is not None and planned_zones is not None
    assert isinstance(cast(RectangleZone, planned_zones["x0"][0]).material, MeasuredImpedance)


def test_fem_splits_the_zoned_ceiling() -> None:
    """有限元素照分區切網格、逐區吃阻抗（單一方案給子圖層名、分片給外框牆與區代號，兩種給法逐位相同）：明寫跟外框一樣逐位相同；網格多了區界只差千分之一左右（63 Hz 量到 0.08%），
    比把一區換成吸音的差（約八成）小兩個數量級以上。"""
    room = _scheme("wall-1").scene.room_m
    plan = _plan(back_left=BACK_CUT, back_right=BACK_CUT)
    walls = {wall: 2000.0 for wall in Wall.all()}
    candidates = {"c": ({"s": Point(1.15, 0.95, 1.2)}, {"r": Point(4.35, 2.05, 1.05)})}
    material = {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}
    cells = tuple(RectangleZone.model_validate({"area": "rectangle", "id": name, "u_m": u, "v_m": [0.0, room.Ly],
                                                "material": material})
                  for name, u in (("a", [0.0, 2.3]), ("b", [2.3, room.Lx])))

    def solve(zones: dict[str, tuple[RectangleZone, ...]] | None, layers: dict[str, float] | None,
              rows: dict[Wall, dict[str, float]] | None = None) -> float:
        return solve_plan_fem_energies_many(
            plan=plan.plan_walls(room), frame=plan.frame(room), limits=plan_limits(), candidates=candidates,
            wall_impedances=walls, frequencies_hz=(63.0,), density_kg_m3=1.2, sound_speed_m_s=343.0,
            layer_impedances=layers, zones=zones, zone_impedances=rows)["c"]["s", "r"][0]

    plain = solve(None, None)
    zoned = solve({"ceiling": cells}, None)
    assert solve({"ceiling": cells}, {"ceiling.b": 2000.0}) == zoned
    absorbing = solve({"ceiling": cells}, {"ceiling.a": 600.0})
    assert abs(zoned - plain) < 0.01 * abs(absorbing - plain)
    # 有限元素分片那一路（#1455）照「外框牆 → 區代號 → 阻抗」給，逐位同一個答案。
    walls[Wall.CEILING] = math.nan  # 分了區的那一面整面格不准被取用
    assert solve({"ceiling": cells}, None, {Wall.CEILING: {"a": 600.0, "b": 2000.0}}) == absorbing
    with pytest.raises(ValueError, match="房間殼裡沒有的圖層"):
        solve({"ceiling": cells}, {"ceiling": 600.0})


def test_zone_construction_notes_fold_into_the_box_wall(monkeypatch: pytest.MonkeyPatch) -> None:
    """分區的構造註記併回外框那一面（同長方體那一路；報表的註記只收六面與角名），錯誤訊息寫成「牆 分區 代號」。

    構造求值要雙精度子行程，這裡替換求值那一支，只看註記記在誰名下。"""
    room = _scheme("wall-1").scene.room_m
    frame = _plan().frame(room)
    note = ConstructionNote(code="komatsu_frequency_extrapolation", layer_index=1, frequencies_hz=(20.0,),
                            material_class="fibrous", message="考卷用")
    material = {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}
    cells = tuple(RectangleZone.model_validate({"area": "rectangle", "id": name, "u_m": u, "v_m": [0.0, room.Ly],
                                                "material": material})
                  for name, u in (("a", [0.0, 2.3]), ("b", [2.3, room.Lx])))
    materials = plan_layer_materials.PlanLayerMaterials.of(frame, ["front", "ceiling.a", "ceiling.b"], None,
                                                           {"ceiling": cells})

    def fake(materials_by_wall: object, frequencies_hz: tuple[float, ...], *, density_kg_m3: float,
             sound_speed_m_s: float, notes_by_wall: dict[Wall, tuple[ConstructionNote, ...]]) -> dict[Wall, float]:
        notes_by_wall[Wall.X0] = (note,)
        return {Wall.X0: 2000.0}

    monkeypatch.setattr(plan_corner_impedances, "wall_normal_impedances", fake)
    notes: dict[str, tuple[ConstructionNote, ...]] = {}
    rows = materials.own_normal_impedances((20.0,), density_kg_m3=1.2, sound_speed_m_s=343.0, notes=notes)
    assert set(rows) == {"ceiling.a", "ceiling.b"} and notes == {"ceiling": (note,)}

    def broken(*_args: object, **_kwargs: object) -> dict[Wall, float]:
        raise ValueError("x0：第 1 層：壞了")

    monkeypatch.setattr(plan_corner_impedances, "wall_normal_impedances", broken)
    with pytest.raises(ValueError, match="^ceiling 分區 a：第 1 層：壞了$"):
        materials.own_normal_impedances((20.0,), density_kg_m3=1.2, sound_speed_m_s=343.0)
