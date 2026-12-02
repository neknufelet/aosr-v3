"""非長方形房間斜牆自己的材質（票 #1403 第四刀 a2，``scene.plan.corner_materials``）。

KKT 11-30 選「01 頁每面斜牆自己選，預設跟側牆一樣」：沒給的角跟它那一側的側牆同一種材質，所以給了一樣的材質要逐位
不變；換成吸音的材質時只有撞到那面斜牆的路徑變、晚期變短。
"""
from __future__ import annotations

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
from aosr.physics.report_plan import PlanCornerMaterial, RoomPlan, plan_limits
from aosr.physics.report_source import SourceModelKind, SourceModelSpec
from aosr.physics.three_lane_report_plan import plan_unchecked_capability
from aosr.reporting.fem_slices import solve_slice
from aosr.reporting.result import SchemeResult
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine.test_scheme_pipeline import _scheme
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _run, _with_plan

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
def runs(capabilities: CapabilityTable) -> tuple[SchemeResult, SchemeResult]:
    """沒給斜牆材質與兩面斜牆都吸音的兩份整套結果（有限元素能量注入）。"""
    item = _scheme("wall-1")
    return (_run(_with_plan(item, _cut()), capabilities),
            _run(_with_plan(item, _cut(back_left=SOFT, back_right=SOFT)), capabilities))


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


def test_uncut_corner_cannot_carry_a_material() -> None:
    """沒切的角給材質就擋（方案那一層）。"""
    item = _scheme("wall-1")
    with pytest.raises(ValidationError, match="沒有切"):
        _with_plan(item, _cut(front_left=SOFT))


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

    monkeypatch.setattr(fem_slices, "solve_plan_fem_energies_many", record)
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

    monkeypatch.setattr(fem_slices, "solve_plan_fem_energies_many", lambda **kwargs: {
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


def test_corner_refuses_a_measured_table() -> None:
    """實測表的接縫與結果頁的實測段還只認六面：斜牆先不收實測表（#1445 審查）。"""
    table = {"kind": "measured_impedance", "points": [
        {"frequency_hz": 100.0, "real_pa_s_m": 900.0, "imag_pa_s_m": -300.0},
        {"frequency_hz": 1000.0, "real_pa_s_m": 700.0, "imag_pa_s_m": -100.0}],
        "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.1}], "backing": "rigid"},
        "source_and_conditions": "考卷用", "fill_rule": "log_linear_table_base_assembly_outside_v1"}
    with pytest.raises(ValidationError, match="斜牆還不收實測表"):
        PlanCornerMaterial.model_validate({"material": table})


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
    from aosr.physics.report_surfaces import RectangleZone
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
