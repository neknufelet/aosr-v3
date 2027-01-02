"""非長方形房間斜牆自己的材質（票 #1403 第四刀 a2，``scene.plan.corner_materials``）。

KKT 11-30 選「01 頁每面斜牆自己選，預設跟側牆一樣」：沒給的角跟它那一側的側牆同一種材質，所以給了一樣的材質要逐位
不變；換成吸音的材質時只有撞到那面斜牆的路徑變、晚期變短。
"""
from __future__ import annotations

import json
import math

import pytest
from pydantic import ValidationError

from aosr.config.capabilities import CapabilityTable, load_capabilities
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Point, Wall
from aosr.materials.construction_models import Assembly, ConstantImpedance
from aosr.physics.fem_batch import solve_plan_fem_energies_many
from aosr.physics.plan_report_paths import plan_path_table
from aosr.physics.report_output import report_capability
from aosr.geometry.report_plan import PlanCornerMaterial, RoomPlan, plan_limits
from aosr.geometry.report_source import SourceModelKind, SourceModelSpec
from aosr.physics.three_lane_report_plan import plan_unchecked_capability
from aosr.reporting.fem_slices import solve_slice
from aosr.reporting.result import SchemeResult
from aosr.scoring.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._scheme_cache import bitwise_equal, shared_json
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan
from aosr.reporting import _fem_slices_core  # 求解器住低頻核心（#2000），替身裝在那一支

SOFT: dict[str, object] = {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 1200.0}}


@pytest.fixture(scope="module")
def capabilities() -> CapabilityTable:
    return load_capabilities(config_path("capabilities.toml"))


def _cut(**corners: dict[str, object]) -> RoomPlan:
    plan = _plan(back_left=BACK_CUT, back_right=BACK_CUT)
    if not corners:
        return plan
    return RoomPlan.model_validate(plan.model_dump(mode="json") | {"corner_materials": corners})


def _side_wall_material(item: Scheme, plan: RoomPlan, corner: str) -> dict[str, object]:
    wall = plan.frame(item.scene.room_m).box_wall(corner)
    walls = item.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None
    return {"material": {"kind": "constant_impedance", "impedance_pa_s_m": walls[wall]}}


def _table_rows(item: Scheme, plan: RoomPlan) -> dict[tuple[int, tuple[str, ...]], tuple[float, ...]]:
    walls = item.scene.impedance_pa_s_per_m_by_wall
    assert walls is not None
    table = plan_path_table(
        plan=plan, room_m=item.scene.room_m, source=Point(1.15, 0.95, 1.2), receiver=Point(4.35, 2.05, 1.05),
        sound_speed_m_s=343.0, density_kg_m3=1.2,
        materials_by_wall={wall: ConstantImpedance(impedance_pa_s_m=walls[wall.wall_name()]) for wall in Wall.all()},
        frequencies_hz=(250.0, 1000.0), scattering_coefficient=(0.1, 0.1), reflection_order_k=3,
        source_model=SourceModelSpec(SourceModelKind.OMNIDIRECTIONAL))
    return {(row.order, row.wall_sequence): row.relative_direct_energy for row in table.rows}


def test_corner_material_equal_to_side_wall_changes_nothing() -> None:
    """斜牆給的材質跟它那一側的側牆一樣：路徑表每一列逐位相同。"""
    item = _scheme("wall-1")
    base = _cut()
    same = _cut(back_left=_side_wall_material(item, base, "back_left"))
    assert _table_rows(item, same) == _table_rows(item, base)


def test_soft_corner_changes_only_paths_on_that_wall() -> None:
    """後左斜牆換成吸音的：撞到 back_left 的列能量變小，其餘每一列逐位不變。

    散射係數在這裡固定（``_table_rows`` 給 0.1）；正式報表的房間合成散射照阻抗加權面積重算，那時沒撞到斜牆的列
    也會差一點點，這一題只證明「材料只進撞到它的那幾列」。"""
    item = _scheme("wall-1")
    base, soft = _table_rows(item, _cut()), _table_rows(item, _cut(back_left=SOFT))
    assert set(base) == set(soft)
    touched = {key for key in base if "back_left" in key[1]}
    assert touched
    for key, values in base.items():
        if key in touched:
            assert all(after < before for before, after in zip(values, soft[key], strict=True)), key
        else:
            assert soft[key] == values, key


@pytest.fixture(scope="module")
def runs(
    capabilities: CapabilityTable, tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> tuple[SchemeResult, SchemeResult]:
    """沒給斜牆材質與兩面斜牆都吸音的兩份整套結果（有限元素能量注入）。"""
    def produce() -> str:
        item = _scheme("wall-1")
        base = _run(_with_plan(item, _cut()), capabilities)
        soft = _run(_with_plan(item, _cut(back_left=SOFT, back_right=SOFT)), capabilities)
        base_json, soft_json = base.model_dump_json(), soft.model_dump_json()
        # 先核剛算的物件跟存成 JSON 再讀回的逐位相等，存讀一致才不會因為共用而沒人考。
        assert bitwise_equal(SchemeResult.model_validate_json(base_json), base)
        assert bitwise_equal(SchemeResult.model_validate_json(soft_json), soft)
        return json.dumps({"base": base_json, "soft": soft_json})

    payload = json.loads(shared_json(tmp_path_factory, worker_id, "plan-corner-materials-v1", produce))
    return (SchemeResult.model_validate_json(str(payload["base"])),
            SchemeResult.model_validate_json(str(payload["soft"])))


def test_soft_corners_shorten_the_late_decay(runs: tuple[SchemeResult, SchemeResult]) -> None:
    """兩面斜牆都換成吸音的：整套跑得完，晚期 T20 每一帶都變短。"""
    base, soft = runs
    for pair_base, pair_soft in zip(base.pairs, soft.pairs, strict=True):
        for before, after in zip(pair_base.report.bands, pair_soft.report.bands, strict=True):
            assert before.t20_s is not None and after.t20_s is not None
            assert after.t20_s < before.t20_s
    assert base.candidate.scene_fingerprint != soft.candidate.scene_fingerprint
    _assert_reflections_measured(soft)


def _assert_reflections_measured(result: SchemeResult) -> None:
    states = [item.state.value for item in result.candidate.evaluations if item.category.value == "reflections_and_echo"]
    assert states and all(state == "measured" for state in states)


def test_uncut_corner_may_carry_a_material_and_is_ignored_in_paths() -> None:
    """沒切的角可以預先帶材質（H7 #1446）：方案保留它，計算路徑表時略過不用，與不帶時逐位相同。"""
    item = _scheme("wall-1")
    kept = _with_plan(item, _cut(front_left=SOFT))
    assert kept.scene.plan is not None and kept.scene.plan.corner_materials is not None
    assert "front_left" in kept.scene.plan.corner_materials
    assert _table_rows(item, kept.scene.plan) == _table_rows(item, _cut())


def test_fem_slices_carry_corner_impedance(capabilities: CapabilityTable, monkeypatch: pytest.MonkeyPatch) -> None:
    """有限元素分片的鑰匙帶斜牆阻抗（第四刀 c2）：分片照斜牆自己的阻抗解，換了斜牆材質舊分片不收；沒給斜牆材質時鑰匙逐字不變。"""
    from aosr.reporting import fem_slices

    seen: list[object] = []

    def record(**kwargs: object) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
        seen.append(kwargs["layer_impedances"])
        candidates = kwargs["candidates"]
        frequencies = kwargs["frequency_indices"]
        assert isinstance(candidates, dict) and isinstance(frequencies, tuple)
        return {name: {(s, r): (1.0,) * len(frequencies) for s in sources for r in receivers}
                for name, (sources, receivers) in candidates.items()}

    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", record)
    base = _with_plan(_scheme("wall-1"), _cut())
    soft = _with_plan(_scheme("wall-1"), _cut(back_left=SOFT))
    same = _with_plan(_scheme("wall-1"), _cut(back_left=_side_wall_material(base, _cut(), "back_left")))
    identity = "phys-v1:" + "0" * 64

    def shard(item: Scheme) -> fem_slices.FemShard:
        return solve_slice([item], capabilities=capabilities, directivity=DIRECTIVITY, slices=1, slice_index=0,
                           physics_identity=identity)

    plain, own, explicit = shard(base), shard(soft), shard(same)
    assert seen[0] is None and isinstance(seen[1], dict) and isinstance(seen[2], dict)
    n = len(own.fem_key.frequency_hex)
    assert seen[1] == {"back_left": (1200.0,) * n}
    assert "corner_impedance_hex" not in plain.fem_key.model_dump()  # 沒給斜牆材質：舊鑰匙逐字不變
    assert [name for name, _row in own.fem_key.corner_impedance_hex] == ["back_left"]
    assert fem_slices.FemKey.model_validate_json(own.fem_key.model_dump_json()) == own.fem_key
    assert len({plain.fem_key, own.fem_key, explicit.fem_key}) == 3
    energies = fem_slices.energies_from_shards([own], scheme=soft, capabilities=capabilities, directivity=DIRECTIVITY,
                                               physics_identity=identity)
    assert energies and all(values == (1.0,) * n for values in energies.values())
    for item, other in ((soft, plain), (soft, explicit), (base, own)):
        with pytest.raises(ValueError, match="鑰匙與方案不同"):
            fem_slices.energies_from_shards([other], scheme=item, capabilities=capabilities, directivity=DIRECTIVITY,
                                            physics_identity=identity)


def test_fem_key_checks_corner_impedances(capabilities: CapabilityTable, monkeypatch: pytest.MonkeyPatch) -> None:
    """鑰匙讀回時核斜牆那一格：沒切的角、不是角的牆名、沒有平面、角名亂序或重複、列長跟頻率軸不同都擋。"""
    from aosr.reporting import fem_slices

    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", lambda **kwargs: {
        name: {(s, r): (1.0,) * len(kwargs["frequency_indices"]) for s in sources for r in receivers}
        for name, (sources, receivers) in kwargs["candidates"].items()})
    item = _with_plan(_scheme("wall-1"), _cut(back_left=SOFT, back_right=SOFT))
    key = solve_slice([item], capabilities=capabilities, directivity=DIRECTIVITY, slices=1, slice_index=0,
                      physics_identity="phys-v1:" + "0" * 64).fem_key.model_dump(mode="json")
    rows = key["corner_impedance_hex"]
    assert [row[0] for row in rows] == ["back_left", "back_right"]
    for broken, text in (
            ({"corner_impedance_hex": [["front_left", rows[0][1]]]}, "沒切的角"),
            ({"corner_impedance_hex": [["left", rows[0][1]]]}, "沒切的角"),  # 一般牆不是角
            ({"corner_impedance_hex": [rows[1], rows[0]]}, "字母序"),
            ({"corner_impedance_hex": [rows[0], rows[0]]}, "字母序"),
            ({"corner_impedance_hex": [["back_left", rows[0][1][:-1]]]}, "長度"),
            ({"plan_hex": []}, "只跟著平面")):
        with pytest.raises(ValidationError, match=text):
            fem_slices.FemKey.model_validate(key | broken)


def test_capability_counts_corner_materials(capabilities: CapabilityTable) -> None:
    """六面固定、斜牆是構造：能力表那一列照構造分類。"""
    walls = {wall: ConstantImpedance(impedance_pa_s_m=2000.0) for wall in Wall.all()}
    board = Assembly.model_validate({"kind": "assembly", "layers": [
        {"kind": "board", "surface_mass_kg_m2": 0.15, "resistance_pa_s_m": 80.0},
        {"kind": "air", "thickness_m": 0.43}], "backing": "rigid"})
    assert report_capability(capabilities, walls, plan=True).materials == "real_frequency_independent_impedance"
    assert report_capability(capabilities, walls, plan=True, corner_materials=(board,)).materials == "assembly_by_wall"
    assert PlanCornerMaterial.model_validate({"material": board.model_dump(mode="json")}).scattering is None
    assert math.isfinite(walls[Wall.X0].impedance_pa_s_m)


def test_fem_uses_the_corner_impedance() -> None:
    """有限元素真的吃斜牆阻抗（端到端那題注入能量、繞過有限元素）：明寫跟側牆一樣逐位相同，換成吸音的就變。"""
    item = _scheme("wall-1")
    room = item.scene.room_m
    plan = _cut()
    walls = {wall: 2000.0 for wall in Wall.all()}
    candidates = {"c": ({"s": Point(1.15, 0.95, 1.2)}, {"r": Point(4.35, 2.05, 1.05)})}

    def solve(layers: dict[str, float] | None) -> tuple[float, ...]:
        return solve_plan_fem_energies_many(
            plan=plan.plan_walls(room), frame=plan.frame(room), limits=plan_limits(), candidates=candidates,
            wall_impedances=walls, frequencies_hz=(125.0,), density_kg_m3=1.2, sound_speed_m_s=343.0,
            layer_impedances=layers)["c"]["s", "r"]

    inherited = solve(None)
    assert solve({"back_left": 2000.0}) == inherited
    assert solve({"back_left": 1200.0}) != inherited
    with pytest.raises(ValueError, match="房間殼裡沒有的圖層"):
        solve({"front_left": 1200.0})


def test_corner_takes_a_measured_table() -> None:
    """斜牆自己給的材料收實測表（#1446 第 1 條）：接縫報告、結果頁實測段與命令列實測文字都收角名之後才開放。"""
    table = {"kind": "measured_impedance", "points": [
        {"frequency_hz": 100.0, "real_pa_s_m": 900.0, "imag_pa_s_m": -300.0},
        {"frequency_hz": 1000.0, "real_pa_s_m": 700.0, "imag_pa_s_m": -100.0}],
        "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.1}], "backing": "rigid"},
        "source_and_conditions": "考卷用", "fill_rule": "log_linear_table_base_assembly_outside_v1"}
    own = PlanCornerMaterial.model_validate({"material": table})
    assert own.material.kind == "measured_impedance"
    assert PlanCornerMaterial.model_validate_json(own.model_dump_json()) == own


def test_result_page_reads_corner_notes_and_reference_only(runs: tuple[SchemeResult, SchemeResult]) -> None:
    """結果頁：斜牆名下的構造註記照常列出（不再當成未知牆名），鋼板貼棉的斜牆算進「只能參考」那幾面。"""
    from aosr.gui import reference_only
    from aosr.gui.construction_notes_view import construction_notes as _construction_notes
    from aosr.materials.construction_models import ConstructionNote
    from tests.engine._bonded_backing_cases import BONDED_VPR
    from tests.engine.test_construction_report_notes import note

    _, soft = runs
    extra: ConstructionNote = note((20.0,))
    pairs = tuple(pair.model_copy(update={"report": pair.report.model_copy(update={
        "construction_notes_by_wall": {"back_left": (extra,)}})}) for pair in soft.pairs)
    lines = _construction_notes(soft.model_copy(update={"pairs": pairs}))
    assert lines == ("左後斜牆第 1 層：20 Hz 超出材料模型原研究的量測範圍，仍以外推照算",)
    bonded = _with_plan(_scheme("wall-1"), _cut(back_right={"material": BONDED_VPR}))
    assert reference_only.scheme_walls(bonded) == ["右後斜牆"]
    assert reference_only.scheme_walls(soft.scheme) == []


def test_unchecked_capability_counts_corner_materials() -> None:
    """沒查能力表的那一路也把斜牆的材料一起分類。"""
    walls = {wall: ConstantImpedance(impedance_pa_s_m=2000.0) for wall in Wall.all()}
    board = Assembly.model_validate({"kind": "assembly", "layers": [
        {"kind": "board", "surface_mass_kg_m2": 0.15, "resistance_pa_s_m": 80.0},
        {"kind": "air", "thickness_m": 0.43}], "backing": "rigid"})
    assert plan_unchecked_capability(walls).materials == "real_frequency_independent_impedance"
    assert plan_unchecked_capability(walls, (board,)).materials == "assembly_by_wall"


def test_unchecked_capability_counts_every_zone_material() -> None:
    """抓（#1454 回頭審）：沒查能力表時只看每面牆一種材料，左牆第二區是構造也標成固定實數阻抗。"""
    from aosr.geometry.shoebox import Room
    from aosr.geometry.report_surfaces import RectangleZone
    from aosr.physics.three_lane_report_plan import PlanRoom
    walls = {wall: ConstantImpedance(impedance_pa_s_m=2000.0) for wall in Wall.all()}
    board = {"kind": "assembly", "layers": [{"kind": "board", "surface_mass_kg_m2": 0.15, "resistance_pa_s_m": 80.0},
                                            {"kind": "air", "thickness_m": 0.43}], "backing": "rigid"}
    cells = tuple(RectangleZone.model_validate({"area": "rectangle", "id": name, "u_m": u, "v_m": [0.0, 3.0],
                                                "material": material})
                  for name, u, material in (("a", [0.0, 3.0], {"kind": "constant_impedance", "impedance_pa_s_m": 2000.0}),
                                            ("b", [3.0, 6.0], board)))
    room = PlanRoom.of(_cut(), Room(6.0, 4.0, 3.0), {"y0": cells})
    assert plan_unchecked_capability(walls, (), room).materials == "assembly_by_wall"
    assert plan_unchecked_capability(walls, (), PlanRoom.of(_cut(), Room(6.0, 4.0, 3.0))).materials == (
        "real_frequency_independent_impedance")


def test_all_zero_plan_with_corner_materials_matches_no_plan_inputs(capabilities: CapabilityTable) -> None:
    """H7 引擎：全零平面帶 corner_materials，送進計算的輸入、場景指紋與有限元素鑰匙跟沒有平面逐位相同；存著的方案保留。"""
    from aosr.physics import report_io
    from aosr.reporting import fem_slices
    from aosr.reporting.validation import checked_scheme_inputs

    base = _scheme("wall-1")
    zero_plan = RoomPlan.model_validate(_plan().model_dump(mode="json") | {
        "corner_materials": {"front_left": SOFT, "back_right": SOFT},
    })
    picked = _with_plan(base, zero_plan)
    assert picked.scene.plan is not None and picked.scene.plan.corner_materials is not None
    assert set(picked.scene.plan.corner_materials) == {"front_left", "back_right"}

    _, box_docs = checked_scheme_inputs(base, capabilities=capabilities, directivity=DIRECTIVITY)
    _, zero_docs = checked_scheme_inputs(picked, capabilities=capabilities, directivity=DIRECTIVITY)
    assert set(box_docs) == set(zero_docs)
    for pair_id in box_docs:
        box_doc, box_in = box_docs[pair_id]
        zero_doc, zero_in = zero_docs[pair_id]
        assert zero_doc == box_doc
        assert zero_in == box_in
        assert report_io.solver_inputs(zero_in) == report_io.solver_inputs(box_in)
        assert report_io.scene_fingerprint(zero_in) == report_io.scene_fingerprint(box_in)

    _, box_fem = fem_slices._checked_fem_inputs(base, capabilities=capabilities, directivity=DIRECTIVITY)
    _, zero_fem = fem_slices._checked_fem_inputs(picked, capabilities=capabilities, directivity=DIRECTIVITY)
    assert fem_slices.FemKey.from_inputs(zero_fem) == fem_slices.FemKey.from_inputs(box_fem)


def test_uncut_back_corner_material_on_front_cut_plan_is_ignored(capabilities: CapabilityTable) -> None:
    """H7 引擎：切了前角的平面多帶一個沒切的後角材質，不再被拒，計算輸入、指紋與路徑表與不帶時逐位相同。"""
    from aosr.physics import report_io
    from aosr.reporting.validation import checked_scheme_inputs

    base = _scheme("wall-1")
    front_only = RoomPlan.model_validate(_plan(front_left=BACK_CUT, front_right=BACK_CUT).model_dump(mode="json") | {
        "corner_materials": {"front_left": SOFT},
    })
    extra = {"material": {"kind": "constant_impedance", "impedance_pa_s_m": 900.0}}
    with_uncut_back = RoomPlan.model_validate(front_only.model_dump(mode="json") | {
        "corner_materials": {"front_left": SOFT, "back_left": extra},
    })
    plain_scheme = _with_plan(base, front_only)
    extra_scheme = _with_plan(base, with_uncut_back)
    assert extra_scheme.scene.plan is not None and extra_scheme.scene.plan.corner_materials is not None
    assert "back_left" in extra_scheme.scene.plan.corner_materials

    _, plain_docs = checked_scheme_inputs(plain_scheme, capabilities=capabilities, directivity=DIRECTIVITY)
    _, extra_docs = checked_scheme_inputs(extra_scheme, capabilities=capabilities, directivity=DIRECTIVITY)
    for pair_id in plain_docs:
        plain_doc, plain_in = plain_docs[pair_id]
        extra_doc, extra_in = extra_docs[pair_id]
        assert extra_doc == plain_doc
        assert extra_in == plain_in
        assert report_io.solver_inputs(extra_in) == report_io.solver_inputs(plain_in)
        assert report_io.scene_fingerprint(extra_in) == report_io.scene_fingerprint(plain_in)

    assert _table_rows(base, with_uncut_back) == _table_rows(base, front_only)


def test_uncut_corner_material_not_counted_in_paths_and_report_output(capabilities: CapabilityTable) -> None:
    """H7 補讀三處（1–2）：沒切的角帶構造材質不會讓 plan_report_paths 與 report_output 出錯或被算進去。"""
    from aosr.physics.plan_report_paths import plan_path_table, plan_window_rows
    from aosr.geometry.report_source import SourceModelKind, SourceModelSpec

    base = _scheme("wall-1")
    board = {"material": {"kind": "assembly", "layers": [
        {"kind": "board", "surface_mass_kg_m2": 0.15, "resistance_pa_s_m": 80.0},
        {"kind": "air", "thickness_m": 0.43}], "backing": "rigid"}}
    front_only = RoomPlan.model_validate(_plan(front_left=BACK_CUT, front_right=BACK_CUT).model_dump(mode="json") | {
        "corner_materials": {"front_left": SOFT},
    })
    front_with_uncut_board = RoomPlan.model_validate(front_only.model_dump(mode="json") | {
        "corner_materials": {"front_left": SOFT, "back_left": board},
    })
    walls = {wall: ConstantImpedance(impedance_pa_s_m=2000.0) for wall in Wall.all()}
    src, rcv = Point(1.15, 0.95, 1.2), Point(4.35, 2.05, 1.05)
    source_model = SourceModelSpec(SourceModelKind.OMNIDIRECTIONAL)
    assert plan_path_table(
        plan=front_with_uncut_board, room_m=base.scene.room_m, source=src, receiver=rcv,
        sound_speed_m_s=343.0, density_kg_m3=1.2, materials_by_wall=walls, frequencies_hz=(1000.0,),
        scattering_coefficient=(0.1,), reflection_order_k=1, source_model=source_model,
    ) == plan_path_table(
        plan=front_only, room_m=base.scene.room_m, source=src, receiver=rcv,
        sound_speed_m_s=343.0, density_kg_m3=1.2, materials_by_wall=walls, frequencies_hz=(1000.0,),
        scattering_coefficient=(0.1,), reflection_order_k=1, source_model=source_model,
    )
    assert plan_window_rows(
        plan=front_with_uncut_board, room_m=base.scene.room_m, source=src, receiver=rcv,
        sound_speed_m_s=343.0, density_kg_m3=1.2, materials_by_wall=walls, frequencies_hz=(1000.0,),
        scattering_coefficient=(0.1,), reflection_order_k=1, source_model=source_model, window_s=0.02,
    ) == plan_window_rows(
        plan=front_only, room_m=base.scene.room_m, source=src, receiver=rcv,
        sound_speed_m_s=343.0, density_kg_m3=1.2, materials_by_wall=walls, frequencies_hz=(1000.0,),
        scattering_coefficient=(0.1,), reflection_order_k=1, source_model=source_model, window_s=0.02,
    )
    run_plain = _run(_with_plan(base, front_only), capabilities)
    run_extra = _run(_with_plan(base, front_with_uncut_board), capabilities)
    assert run_extra.pairs[0].report.capability == run_plain.pairs[0].report.capability
    assert run_extra.pairs[0].report == run_plain.pairs[0].report


def test_uncut_corner_material_not_counted_in_stage_one_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """H7 第三輪規則 B：挑的斜牆材料整場固定、不論有沒有切到都算進比較身分與 own_walls_key（不再跟沒挑材料的方案同表）。"""
    from collections.abc import Mapping, Sequence

    from aosr.reporting import fem_slices, stage_one_result as s1
    from aosr.reporting.stage_one_walls import own_walls_key
    from tests.engine import _stage_one_cases as cases

    def fake_plan_slices(
        *, candidates: Mapping[str, tuple[Mapping[str, object], Mapping[str, object]]],
        frequencies_hz: Sequence[float], frequency_indices: Sequence[int] | None = None, **_: object,
    ) -> dict[str, dict[tuple[str, str], tuple[float, ...]]]:
        count = len(frequencies_hz) if frequency_indices is None else len(frequency_indices)
        return {name: {(s, r): (1e-3,) * count for s in sources for r in receivers}
                for name, (sources, receivers) in candidates.items()}

    board = {"material": {"kind": "assembly", "layers": [
        {"kind": "board", "surface_mass_kg_m2": 0.15, "resistance_pa_s_m": 80.0},
        {"kind": "air", "thickness_m": 0.43}], "backing": "rigid"}}
    s1_base = cases.scheme()
    zero_picked = RoomPlan.model_validate(_plan().model_dump(mode="json") | {"corner_materials": {"front_left": SOFT}})
    s1_zero_picked = _with_plan(s1_base, zero_picked)
    assert s1.uniform_walls(s1_zero_picked) is False
    assert own_walls_key(s1_zero_picked) != own_walls_key(s1_base)

    monkeypatch.setattr(_fem_slices_core, "solve_plan_fem_energies_many", fake_plan_slices)
    res_base = s1.run_stage_one(s1_base, shards=cases.shards(monkeypatch, s1_base), **cases.run_kwargs())
    res_zero_picked = s1.run_stage_one(s1_zero_picked, shards=cases.shards(monkeypatch, s1_zero_picked), **cases.run_kwargs())
    assert s1.identity_differences(
        s1.stage_one_comparison_identity(res_base), s1.stage_one_comparison_identity(res_zero_picked),
    ) == ("牆面與空氣假設",)

    cut_only = _with_plan(s1_base, _plan(front_left=BACK_CUT, front_right=BACK_CUT))
    cut_uncut_back = _with_plan(s1_base, RoomPlan.model_validate(
        _plan(front_left=BACK_CUT, front_right=BACK_CUT).model_dump(mode="json") | {"corner_materials": {"back_left": board}},
    ))
    zero_back = _with_plan(s1_base, RoomPlan.model_validate(
        _plan().model_dump(mode="json") | {"corner_materials": {"back_left": board}},
    ))
    assert s1.uniform_walls(cut_uncut_back) is False
    assert own_walls_key(cut_uncut_back) != own_walls_key(cut_only)
    assert own_walls_key(cut_uncut_back) == own_walls_key(zero_back)
    res_cut_only = s1.run_stage_one(cut_only, shards=cases.shards(monkeypatch, cut_only), **cases.run_kwargs())
    res_cut_uncut = s1.run_stage_one(cut_uncut_back, shards=cases.shards(monkeypatch, cut_uncut_back), **cases.run_kwargs())
    res_zero_back = s1.run_stage_one(zero_back, shards=cases.shards(monkeypatch, zero_back), **cases.run_kwargs())
    assert s1.identity_differences(
        s1.stage_one_comparison_identity(res_cut_only), s1.stage_one_comparison_identity(res_cut_uncut),
    ) == ("牆面與空氣假設",)
    assert s1.identity_differences(
        s1.stage_one_comparison_identity(res_cut_uncut), s1.stage_one_comparison_identity(res_zero_back),
    ) == ()
