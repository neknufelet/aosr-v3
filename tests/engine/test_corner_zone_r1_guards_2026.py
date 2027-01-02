"""#2026 R1 第 2～5 項：斜牆分區在兩條真解路、窄區、左右貼齊與外來鑰匙上的守門（審查 R1 反例 2～4 與兩處衛生）。

* 第 2 項：有限元素分片（``solve_slice``）與未注入能量的報表分支，真的把斜牆分區交給求解器；沒分區時照舊不傳這一格。
* 第 3 項：比網格焊接距離兩倍還窄、造殼時會被併掉的斜牆分區，方案驗證就擋（跟造殼同一支併線判定、同一個焊接距離），
  造殼本身也不再默默丟掉；寬一點的（0.21 mm）方案、04、殼與固定列四處都留著它。
* 第 4 項：左右成對的斜牆分區外緣跟房高差不到平面長度容差時，先貼齊再比；內部界線真的不同照舊拒絕。
* 第 5 項：手填空的 ``corner_zones`` 等於沒給；外來分片鑰匙的斜牆分區列要同角連在一起、區代號照矩形分區的字元。
* R2：轉了向的房間，造殼的併線也照平面邊長；剛好寬過焊接距離兩倍的尾區，四個朝向每一路都留著。

合成切角房（3.0×2.0×1.5 m，考卷自己編，不是客戶資料）；R2 那兩題用 6×4×3 m 的合成參考房。新功能的符號都在函式裡匯入。
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import date
from typing import TYPE_CHECKING, cast

import pytest

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.scoring.scheme import Scheme
from aosr.geometry.report_plan import plan_limits
from tests.engine._corner_zoning_cases import (
    FRONT_CUT, FRONT_WIDTH_M, HEIGHT_M, cell, plan_document, scheme, u_split, v_split,
)
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import fingerprint

if TYPE_CHECKING:
    from aosr.geometry.plan_zones import ZoneBox
    from aosr.geometry.report_plan import RoomPlan
    from aosr.reporting.fem_slices import FemShard

FRONT_ONLY = {"front_left": FRONT_CUT, "front_right": FRONT_CUT}
IDENTITY = "phys-v1:" + "0" * 64
Kwargs = dict[str, object]


RIGHT_WHOLE = {"front_right": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1100.0}}}


def _front_left(cells: list[dict[str, object]], scheme_id: str = "cz-r1") -> Scheme:
    """前左斜牆照 ``cells`` 分區，前右斜牆整面自己給材料（替身固定列要每面切出來的斜牆都自己給）。"""
    return scheme(scheme_id, plan_document(cuts=FRONT_ONLY, corner_materials=RIGHT_WHOLE,
                                           corner_zones={"front_left": cells}))


def _capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _shard(item: Scheme) -> FemShard:
    """有限元素分片真解一片（軸中間那一頻）。"""
    from aosr.reporting.fem_slices import solve_slice

    assert item.scene.low_frequency_axis is not None
    count = len(low_frequency_axis_frequencies(item.scene.low_frequency_axis)[0])
    return solve_slice([item], slices=count, slice_index=count // 2, physics_identity=IDENTITY,
                       capabilities=_capabilities(), directivity=DIRECTIVITY)


# ---- 第 2 項：兩條真解路都把斜牆分區交給求解器 ------------------------------------------------------------------


def test_fem_slice_solves_with_the_corner_zones() -> None:
    """分片真解：斜牆分區要交到造殼（漏傳就因「房間殼裡沒有的圖層」停），而且 a 區換阻抗聲場就變。"""
    soft = _shard(_front_left(u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0)))
    hard = _shard(_front_left(u_split(FRONT_WIDTH_M, 0.2, 5000.0, 5000.0)))
    assert soft.indices == hard.indices and len(soft.indices) == 1
    assert soft.candidates != hard.candidates


def _one_frequency(calls: list[Kwargs], real: Callable[..., object]) -> Callable[..., object]:
    """包住真的求解器：記下呼叫的參數照原樣真解；呼叫端沒指定頻率（報表那一路要整條軸）時只真解軸中間那一頻、
    再鋪滿整條軸交回。"""
    from aosr.physics.fem_batch import FemEnergyValues

    def spy(**kwargs: object) -> object:
        calls.append(kwargs)
        if kwargs.get("frequency_indices") is not None:
            return real(**kwargs)
        count = len(cast("tuple[float, ...]", kwargs["frequencies_hz"]))
        solved = cast("dict[str, dict[tuple[str, str], FemEnergyValues]]",
                      real(**{**kwargs, "frequency_indices": (count // 2,)}))
        return {name: {key: FemEnergyValues(values * count, values.pressures * count) for key, values in rows.items()}
                for name, rows in solved.items()}

    return spy


def _report_without_energies(item: Scheme, monkeypatch: pytest.MonkeyPatch) -> list[Kwargs]:
    """整條管線不注入低頻能量：報表那一路自己呼叫求解器（只真解一頻，見 :func:`_one_frequency`）。"""
    from aosr.physics import fem_batch, three_lane_report_plan
    from aosr.reporting import pipeline

    calls: list[Kwargs] = []
    monkeypatch.setattr(three_lane_report_plan, "solve_plan_fem_energies_many",
                        _one_frequency(calls, fem_batch.solve_plan_fem_energies_many))
    result = pipeline.run_scheme(
        item, capabilities=_capabilities(), directivity=DIRECTIVITY,
        quality_targets_path=config_path("quality_targets.toml"), engine_commit="0" * 40,
        program_fingerprint="calc-v1:" + "0" * 64, physics_identity=IDENTITY, run_date=date(2026, 12, 20))
    assert result.pairs
    return calls


def test_report_branch_without_energies_hands_over_the_corner_zones(monkeypatch: pytest.MonkeyPatch) -> None:
    """未注入能量的報表分支：交給求解器的斜牆分區就是方案那兩區（代號與範圍），真解那一頻跑得完。"""
    item = _front_left(u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0))
    calls = _report_without_energies(item, monkeypatch)
    assert len(calls) == 1
    zones = cast("dict[str, tuple[ZoneBox, ...]]", calls[0]["corner_zones"])
    assert list(zones) == ["front_left"]
    assert [(cell.id, cell.u_m, cell.v_m) for cell in zones["front_left"]] == [
        ("a", (0.0, 0.2), (0.0, HEIGHT_M)), ("b", (0.2, FRONT_WIDTH_M), (0.0, HEIGHT_M))]


def test_no_corner_zones_keeps_the_old_call_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """沒有斜牆分區（整面斜牆材料）：報表分支與分片都照舊不傳 ``corner_zones`` 這一格。"""
    from aosr.physics import fem_batch
    from aosr.reporting import _fem_slices_core

    item = scheme("cz-r1-whole", plan_document(cuts=FRONT_ONLY, corner_materials={
        "front_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 900.0}}}))
    calls = _report_without_energies(item, monkeypatch)
    shards: list[Kwargs] = []
    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many",
                        _one_frequency(shards, fem_batch.solve_plan_fem_energies_many))
    _shard(item)
    assert len(calls) == 1 and len(shards) == 1
    assert "corner_zones" not in calls[0] and "corner_zones" not in shards[0]


# ---- 第 3 項：會被造殼併掉的窄區，方案驗證就擋 -----------------------------------------------------------------


def _with_strip(width_m: float, where: str) -> list[dict[str, object]]:
    """前左斜牆三區：a、細條 thin、b；細條在內部（u 0.2 起）、u 尾端（貼斜牆寬那一端）或 v 方向（0.75 m 高起）。"""
    if where == "v":
        return [cell("a", (0.0, FRONT_WIDTH_M), (0.0, 0.75), 300.0),
                cell("thin", (0.0, FRONT_WIDTH_M), (0.75, 0.75 + width_m), 1200.0),
                cell("b", (0.0, FRONT_WIDTH_M), (0.75 + width_m, HEIGHT_M), 5000.0)]
    at = 0.2 if where == "inside" else FRONT_WIDTH_M - width_m
    cells = [cell("a", (0.0, at), (0.0, HEIGHT_M), 300.0), cell("thin", (at, at + width_m), (0.0, HEIGHT_M), 1200.0)]
    if where == "inside":
        cells.append(cell("b", (at + width_m, FRONT_WIDTH_M), (0.0, HEIGHT_M), 5000.0))
    return cells


@pytest.mark.parametrize("where", ("inside", "end", "v"))
def test_corner_zone_narrower_than_the_weld_is_refused(where: str) -> None:
    """0.15 mm 的細條（焊接距離 0.1 mm 的兩倍以內）造殼時會併進隔壁區：方案驗證就擋，點名那一區與焊接距離。"""
    with pytest.raises(ValueError, match=r"front_left.*thin.*焊接距離"):
        _front_left(_with_strip(0.00015, where))


def _span(value: object) -> tuple[float, float]:
    low, high = cast("list[float]", value)
    return low, high


@pytest.mark.parametrize("where", ("inside", "end", "v"))
def test_zoned_shell_does_not_drop_a_narrow_corner_zone(where: str) -> None:
    """直接叫造殼（跳過方案驗證）也不默默丟掉：會被併掉的斜牆分區照實報錯。"""
    from aosr.config.room_shell_import import load_room_shell_import_settings
    from aosr.geometry.plan_zones import ZoneCell, zoned_room_shell
    from aosr.geometry.report_plan import RoomPlan
    from aosr.geometry.shoebox import Room

    plan = RoomPlan.model_validate(plan_document(cuts=FRONT_ONLY))
    room = Room(3.0, 2.0, HEIGHT_M)
    cells = [ZoneCell(str(item["id"]), _span(item["u_m"]), _span(item["v_m"])) for item in _with_strip(0.00015, where)]
    weld = load_room_shell_import_settings(config_path("room_shell_import.toml")).weld_m
    with pytest.raises(ValueError, match=r"front_left.*thin"):
        zoned_room_shell(plan.plan_walls(room), HEIGHT_M, plan_limits(), plan.frame(room), {}, snap_m=weld,
                         corner_zones={"front_left": cells})


def test_corner_zone_just_wider_than_twice_the_weld_stays_everywhere() -> None:
    """0.21 mm（比焊接距離兩倍寬）：方案收、04 列、房間殼、替身固定列都有 thin，分片真解跑得完。"""
    from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces
    from aosr.reporting.corner_zone_rows import corner_surface_rows
    from aosr.reporting.fem_reduced_scheme import scheme_corner_rows

    item = _front_left(_with_strip(0.00021, "inside"))
    plan = item.scene.plan
    assert plan is not None
    assert "front_left.thin" in {row.layer for row in corner_surface_rows(plan, item.scene.room_m)}
    room = PlanRoom.of(plan, item.scene.room_m, item.scene.surface_zones_by_wall)
    assert "front_left.thin" in plan_faces(room).layers
    assert "front_left.thin" in scheme_corner_rows(item)
    _shard(item)


# 審查 R2 的兩組臨界方案：前左角兩腿、a／b 分界、斜牆寬（平面算的那一個）。尾區 b 只比網格焊接距離的兩倍多一個末位級的量。
CRITICAL: dict[str, tuple[dict[str, float], float, float]] = {
    "simple": ({"along_end_m": 0.48, "along_side_m": 0.64}, 0.7998, 0.8),
    "threshold": ({"along_end_m": 0.6, "along_side_m": 0.6}, 0.8483281374238569, 0.848528137423857),
}
FACINGS = ("x0", "xL", "y0", "yL")


def _critical(case: str, facing: str, at_m: float | None = None) -> Scheme:
    """6×4×3 m 參考房（blueprint 的合成參考方案）只切前左角，斜牆 a、b 兩區都整面高，b 是貼側牆那一端的尾區。"""
    from tests.engine._furniture_cases import reference_document

    legs, at, width = CRITICAL[case]
    at = at if at_m is None else at_m
    document = reference_document()
    scene = cast("dict[str, object]", document["scene"])
    scene["low_frequency_axis"] = "search_octave_24"
    scene["plan"] = plan_document(front_wall=facing, cuts={"front_left": legs}, corner_zones={"front_left": [
        cell("a", (0.0, at), (0.0, 3.0), 550.0), cell("b", (at, width), (0.0, 3.0), 3600.0)]})
    receivers = cast("dict[str, list[object]]", document["receiver_set"])
    receivers["points"] = receivers["points"][:2]
    document["source_model"] = "omnidirectional"
    document["scheme_id"] = f"cz-r2-{case}-{facing}"
    return Scheme.model_validate(document)


@pytest.mark.parametrize("facing", FACINGS)
@pytest.mark.parametrize("case", sorted(CRITICAL))
def test_critical_tail_zone_is_kept_on_every_path_in_every_facing(case: str, facing: str) -> None:
    """審查 R2 反例：尾區剛好寬過焊接距離兩倍。方案收下，04 列、替身固定列、分片鑰匙、房間殼、分片真解與替身匯出都有 b，
    四個朝向都一樣（造殼改在房間座標重算斜邊長的話，xL、y0 差一個末位就跨過臨界，方案收了造殼卻拒）。"""
    from aosr.geometry.report_plan import corner_widths, shell_snap_m
    from aosr.physics.three_lane_report_plan import PlanRoom, plan_faces
    from aosr.reporting.corner_zone_rows import corner_surface_rows
    from aosr.reporting.fem_reduced_scheme import export_operators, scheme_corner_rows
    from aosr.reporting.fem_slices import FemKey, _checked_fem_inputs

    item = _critical(case, facing)
    plan, room = item.scene.plan, item.scene.room_m
    assert plan is not None
    _legs, at, width = CRITICAL[case]
    # 樣本還站在臨界上（漂走了這一題就沒在考臨界）：平面斜牆寬就是寫的那個，尾區比兩個焊接距離多不到 1e-15 m。
    assert corner_widths(plan, room) == {"front_left": width}
    assert 0.0 < (width - at) - 2.0 * shell_snap_m() < 1e-15
    layers = ["front_left.a", "front_left.b"]
    assert [row.layer for row in corner_surface_rows(plan, room)] == layers
    assert sorted(scheme_corner_rows(item)) == layers
    key = FemKey.from_inputs(_checked_fem_inputs(item, capabilities=_capabilities(), directivity=DIRECTIVITY)[1])
    assert FemKey.model_validate_json(key.model_dump_json()) == key
    assert [row[1] for row in key.corner_partition_hex] == ["a", "b"]
    assert set(layers) <= set(plan_faces(PlanRoom.of(plan, room, item.scene.surface_zones_by_wall)).layers)
    assert len(_shard(item).indices) == 1
    shell = export_operators(item, capabilities=_capabilities(), directivity=DIRECTIVITY).shell
    # 契約更新（#2026 第一棒 → 第二棒，指揮核准）：斜牆分區從固定圖層改成設計面片，尾區 b 照樣在替身裡。
    assert shell is not None and set(layers) <= set(shell.patch_layers.values())
    assert shell.layer_mass["front_left.b"].nnz > 0


@pytest.mark.parametrize("facing", FACINGS)
def test_critical_tail_narrower_than_twice_the_weld_is_still_refused(facing: str) -> None:
    """對照組（改動前就綠）：同一間房尾區改成 0.15 mm，四個朝向方案驗證照舊擋，沒有因為改用平面邊長而放寬。"""
    with pytest.raises(ValueError, match=r"front_left.*b.*焊接距離"):
        _critical("simple", facing, at_m=0.8 - 0.00015)


def test_foreign_fem_key_with_a_narrow_corner_zone_is_refused() -> None:
    """外來分片鑰匙同一條：把 0.21 mm 的細條改成 0.15 mm 就不收。"""
    from aosr.reporting.fem_slices import FemKey, _checked_fem_inputs

    item = _front_left(_with_strip(0.00021, "inside"))
    key = FemKey.from_inputs(_checked_fem_inputs(item, capabilities=_capabilities(),
                                                 directivity=DIRECTIVITY)[1]).model_dump(mode="json")
    rows = cast("list[list[str]]", key["corner_partition_hex"])
    thin, after = rows[1], rows[2]
    assert thin[1] == "thin" and after[1] == "b"
    edge = (0.2 + 0.00015).hex()
    thin[3], after[2] = edge, edge
    with pytest.raises(ValueError, match=r"front_left.*thin.*焊接距離"):
        FemKey.model_validate(key)


# ---- 第 4 項：左右成對的外緣差不到容差，先貼齊再比 ------------------------------------------------------------------


def _paired(top_left: float, top_right: float, split_right: float = 0.6) -> RoomPlan:
    from aosr.geometry.report_plan import RoomPlan

    zones = {"front_left": v_split(FRONT_WIDTH_M, 0.6, 300.0, 5000.0),
             "front_right": v_split(FRONT_WIDTH_M, split_right, 300.0, 5000.0)}
    zones["front_left"][1]["v_m"] = [0.6, top_left]
    zones["front_right"][1]["v_m"] = [split_right, top_right]
    return RoomPlan.model_validate(plan_document(cuts=FRONT_ONLY, corner_zones=zones))


def test_mirror_ties_snap_the_heights_before_comparing() -> None:
    """一邊外緣比房高多 0.75 個容差、另一邊少 0.75 個（各自都貼得齊房高）：配得成對。"""
    from aosr.geometry.shoebox import Room
    from aosr.reporting.stage_three_plan import corner_zone_ties

    tol = plan_limits().tolerance_m
    ties = corner_zone_ties(_paired(HEIGHT_M + 0.75 * tol, HEIGHT_M - 0.75 * tol), Room(3.0, 2.0, HEIGHT_M))
    assert ties == (("front_left@a", "front_right@a"), ("front_left@b", "front_right@b"))


def test_mirror_ties_still_refuse_a_different_inner_line() -> None:
    """對照組（改動前就紅在同一句）：內部界線真的不同（0.6 對 0.6 加兩個容差）照舊拒絕。"""
    from aosr.geometry.shoebox import Room
    from aosr.reporting.stage_three_plan import corner_zone_ties

    tol = plan_limits().tolerance_m
    with pytest.raises(ValueError, match="位置不對稱"):
        corner_zone_ties(_paired(HEIGHT_M, HEIGHT_M, 0.6 + 2 * tol), Room(3.0, 2.0, HEIGHT_M))


# ---- 第 5 項：空的分區等於沒給；外來鑰匙的分區列 ----------------------------------------------------------------------


def test_empty_corner_zones_is_the_same_as_none() -> None:
    """手填 ``corner_zones={}``：跟沒給同一個平面、JSON 不留這一格、場景指紋不換。"""
    from aosr.geometry.report_plan import RoomPlan

    whole = {"front_left": {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 900.0}}}
    bare = plan_document(cuts=FRONT_ONLY, corner_materials=whole)
    empty = plan_document(cuts=FRONT_ONLY, corner_materials=whole, corner_zones={})
    assert RoomPlan.model_validate(empty) == RoomPlan.model_validate(bare)
    assert RoomPlan.model_validate(empty).corner_zones is None
    assert "corner_zones" not in RoomPlan.model_validate(empty).model_dump(mode="json")
    assert fingerprint(scheme("cz-r1-e", empty)) == fingerprint(scheme("cz-r1-e", bare))
    assert scheme("cz-r1-e", empty) == scheme("cz-r1-e", bare)


def _two_corner_key() -> dict[str, object]:
    from aosr.reporting.fem_slices import FemKey, _checked_fem_inputs

    zones = {corner: u_split(FRONT_WIDTH_M, 0.2, 300.0, 5000.0) for corner in FRONT_ONLY}
    item = scheme("cz-r1-key", plan_document(cuts=FRONT_ONLY, corner_zones=zones))
    return FemKey.from_inputs(_checked_fem_inputs(item, capabilities=_capabilities(),
                                                  directivity=DIRECTIVITY)[1]).model_dump(mode="json")


def test_foreign_fem_key_rows_stay_grouped_by_corner() -> None:
    """分區列照角名次序、同角連在一起：前左 a、前右 a、前左 b、前右 b 交錯排的不收（首見次序對也不行）。"""
    from aosr.reporting.fem_slices import FemKey

    key = _two_corner_key()
    FemKey.model_validate(copy.deepcopy(key))  # 原樣收
    rows = cast("list[list[str]]", key["corner_partition_hex"])
    assert [row[:2] for row in rows] == [["front_left", "a"], ["front_left", "b"], ["front_right", "a"],
                                         ["front_right", "b"]]
    rows[1], rows[2] = rows[2], rows[1]
    with pytest.raises(ValueError, match="同一角連在一起"):
        FemKey.model_validate(key)


@pytest.mark.parametrize("zone", ("@", "a.b", "a b", "a\n", ""))
def test_foreign_fem_key_zone_ids_follow_the_rectangle_rule(zone: str) -> None:
    """區代號照矩形分區的字元（英數、底線、連字號）：含 @、句點、空白、結尾換行或空的都不收；方案那一端同一條。"""
    from aosr.geometry.report_surfaces import RectangleZone
    from aosr.reporting.fem_slices import FemKey

    with pytest.raises(ValueError):
        RectangleZone.model_validate({**cell(zone, (0.0, 1.0), (0.0, 1.0), 300.0)})
    key = _two_corner_key()
    rows = cast("list[list[str]]", key["corner_partition_hex"])
    names = cast("list[list[object]]", key["corner_impedance_hex"])
    rows[0][1] = zone
    names[0][0] = f"front_left.{zone}"
    names.sort(key=lambda row: str(row[0]))
    with pytest.raises(ValueError):
        FemKey.model_validate(key)
