"""#562 分區報表的有限元素接線；沿用 #1017 同網格獨立整面組裝的尺。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from aosr.config.fem_lane import FEM_ELEMENTS_PER_WAVELENGTH, FEM_MESH_RANDOM_SEED
from aosr.config.frequency_axis import FEM_GEOMETRIC_CROSSOVER_CAP_HZ
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.geometry.shoebox_mesh import generate_shoebox_mesh
from aosr.physics import fem_batch, fem_helmholtz as fem, fem_sweep_systems, report_io
from aosr.physics.report_surfaces import mesh_partitions
from aosr.reporting import fem_slices, scheme_cli
from aosr.reporting.fem_slices import FemKey
from tests.engine import _plan_lining_probe
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES, pair
from tests.engine._precision_contracts import contract_value
from tests.engine._zoned_report_cases import small_scheme


# 掃描迴圈兩支：原本的 fem_helmholtz 與照抄、只換組矩陣的 fem_sweep_systems（#1672）。
SWEEPS = ("fem_helmholtz", "fem_sweep_systems")


@pytest.mark.parametrize("sweep", SWEEPS)
def test_distinct_frequency_dependent_zones_match_direct_assembly(
    record_property: Callable[[str, object], None], sweep: str,
) -> None:
    """兩種材料各有不同的複數 Z(f)：抓第二區套首區，或逐頻取錯阻抗。"""
    scheme = small_scheme(zoned=True)
    solved = report_io.solver_inputs(report_io.load_input_document(pair(scheme), CAPABILITIES, DIRECTIVITY))
    mesh = generate_shoebox_mesh(solved.room, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
        elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH, sound_speed_m_s=solved.sound_speed_m_s,
        random_seed=FEM_MESH_RANDOM_SEED, partitions=mesh_partitions(solved.room, scheme.scene.surface_zones_by_wall or {}))
    operators = fem.assemble_p2_operators(mesh)
    frequencies = (37.0, 73.0)
    # 直接給兩種材料的逐頻阻抗表；參考組不經 _frequency_system 的列與頻率索引。
    material_a = (600.0-320.0j, 1100.0+180.0j)
    material_b = (2100.0+460.0j, 800.0-240.0j)
    walls: dict[Wall, float] = {wall: 1646.4 for wall in Wall.all() if wall != Wall.X0}
    load = fem.point_source_load(operators, solved.source)
    reference = []
    for frequency, a, b in zip(frequencies, material_a, material_b, strict=True):
        system = fem.assemble_zoned_helmholtz_system(operators, frequency_hz=frequency,
            wall_impedances=walls, zone_impedances={Wall.X0: {"a": a, "b": b}},
            density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s)
        reference.append(fem.interpolate_pressure(operators, solved.receiver, spsolve(system, load)))
    many = fem.solve_frequency_responses_many if sweep == "fem_helmholtz" else fem_sweep_systems.solve_frequency_responses_many
    actual = many(operators, right_hand_sides={"source": load},
        receivers={"receiver": solved.receiver}, frequencies_hz=frequencies,
        wall_impedances=walls | {Wall.X0: None}, zone_impedances={Wall.X0: {"a": material_a, "b": material_b}},
        density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s)["source", "receiver"]
    difference = float(np.max(abs(actual-np.asarray(reference))/abs(np.asarray(reference))))
    assert difference <= contract_value("fem_vs_fenics_frozen")
    record_property("distinct_zones_pressure_max_relative_difference", difference)


@pytest.mark.parametrize("sweep", SWEEPS)
def test_two_identical_zones_equal_independent_whole_fem(record_property: Callable[[str, object], None],
                                                         sweep: str) -> None:
    """真正多右側求解、逐區阻抗與分界網格；不靠粗細不同的網格另訂誤差。"""
    scheme = small_scheme(zoned=True)
    solved = report_io.solver_inputs(report_io.load_input_document(pair(scheme), CAPABILITIES, DIRECTIVITY))
    inputs = fem_slices.fem_inputs(scheme, solved, materials_by_wall=solved.materials_by_wall)
    mesh = generate_shoebox_mesh(solved.room, max_frequency_hz=FEM_GEOMETRIC_CROSSOVER_CAP_HZ,
        elements_per_wavelength=FEM_ELEMENTS_PER_WAVELENGTH, sound_speed_m_s=solved.sound_speed_m_s,
        random_seed=FEM_MESH_RANDOM_SEED, partitions=mesh_partitions(solved.room, scheme.scene.surface_zones_by_wall or {}))
    operators = fem.assemble_p2_operators(replace(mesh, boundary_zone_ids=None))
    source, receiver = inputs.sources["left"], inputs.receivers["main"]
    system = fem.assemble_helmholtz_system(operators, frequency_hz=37.0,
        wall_impedances=dict.fromkeys(Wall.all(), 1646.4), density_kg_m3=inputs.density_kg_m3,
        sound_speed_m_s=inputs.sound_speed_m_s)
    reference = fem.interpolate_pressure(operators, receiver, spsolve(system, fem.point_source_load(operators, source)))
    zone_rows = {wall: {name: (row[0],) if isinstance(row, tuple) else row for name, row in rows.items()}
                 for wall, rows in inputs.zone_impedances.items()}
    zoned_operators = fem.assemble_p2_operators(mesh)
    many = fem.solve_frequency_responses_many if sweep == "fem_helmholtz" else fem_sweep_systems.solve_frequency_responses_many
    observed = many(zoned_operators,
        right_hand_sides={"left": fem.point_source_load(zoned_operators, source)}, receivers={"main": receiver},
        wall_impedances=inputs.wall_impedances, zone_impedances=zone_rows, frequencies_hz=(37.0,),
        density_kg_m3=inputs.density_kg_m3, sound_speed_m_s=inputs.sound_speed_m_s)["left", "main"][0]
    difference = abs(observed-reference)/abs(reference)
    assert difference <= contract_value("fem_vs_fenics_frozen")
    record_property("fem_pressure_max_relative_difference", float(difference))
    actual = fem_batch.solve_fem_energies_many(room=inputs.room, candidates={"case": ({"left": source}, {"main": receiver})},
        wall_impedances=inputs.wall_impedances, zone_impedances=zone_rows,
        partitions=inputs.partitions, frequencies_hz=(37.0,), density_kg_m3=inputs.density_kg_m3,
        sound_speed_m_s=inputs.sound_speed_m_s)["case"]["left", "main"][0]
    assert actual == float(abs(observed)**2)


def test_fem_key_tracks_every_zone_material_and_boundary() -> None:
    """抓分片鑰匙漏第二區、幾何或代號，防止取錯矩陣的既存答案。"""
    scheme = small_scheme(zoned=True)
    solved = report_io.solver_inputs(report_io.load_input_document(pair(scheme), CAPABILITIES, DIRECTIVITY))
    inputs = fem_slices.fem_inputs(scheme, solved, materials_by_wall=solved.materials_by_wall)
    original = FemKey.from_inputs(inputs)
    with pytest.raises(ValueError, match="分界"):
        FemKey.from_inputs(replace(inputs, partitions={}))
    rows = {wall: dict(values) for wall, values in inputs.zone_impedances.items()}
    rows[Wall.X0]["b"] = 950.0
    assert original != FemKey.from_inputs(replace(inputs, zone_impedances=rows))


def test_zoned_fem_slice_cli_roundtrip_and_material_mismatch(tmp_path: Path) -> None:
    """命令列真算一片，完整回讀；改第二區的材料就不能沿用。"""
    scheme = small_scheme(zoned=True)
    source, out = tmp_path / "scheme.json", tmp_path / "part.json"
    source.write_text(scheme.model_dump_json())
    assert scheme_cli.main(["fem-slice", str(source), "--slice", "0", "--slices", "4", "--out", str(out),
        "--engine-commit", "control", "--capabilities", str(config_path("capabilities.toml"))]) == 0
    shard, = scheme_cli._read_fem_parts([out])
    assert all(np.isfinite(float.fromhex(v)) for c in shard.candidates.values() for p in c.energies for v in p.energy_hex)
    with pytest.raises(ValueError, match="鑰匙"):
        fem_slices.energies_from_shards([shard], scheme=small_scheme(zoned=True, changed=True), capabilities=CAPABILITIES,
            directivity=DIRECTIVITY, physics_identity=shard.physics_identity)


# ---- 長方形房間的貼材佔真的體積（#2168）：每個入口同一個答案 ----
# 題目、參考答案與門檻都是非長方形房那一套（#2167），做法寫在 ``_plan_lining_probe`` 同名函式；這裡全部走長方形房
# 自己的入口，所以改動前的主線也跑得起來、只是數字不對。

@pytest.fixture(scope="module")
def box_lining(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    """全部在同一支子行程量一次。"""
    return _plan_lining_probe.measure(
        tmp_path_factory.mktemp("lining"), "box_equals_zero_cut_plan", "box_is_reciprocal",
        "box_without_volume_is_untouched", "box_scheme_refusals", "box_edges_on_both_sides", "box_slice_key_and_entries",
        "box_field_planes_see_the_lining")


def test_box_equals_a_zero_cut_plan_with_the_same_linings(box_lining: dict[str, dict[str, object]]) -> None:
    """同一間房、同一組貼材（包布棉加空腔、挖掉的圓孔板、天花半面棉）：長方形房與零切角平面房同一個答案。前牆同一面時是
    同一張網格，只准差捨入；換一面當前牆是另一張網格，用離散誤差的尺。一次一對的入口跟整批的只准差捨入。"""
    found = box_lining["box_equals_zero_cut_plan"]
    assert "error" not in found, found
    batch, single, turned = (cast(dict[str, float], found[name]) for name in ("batch", "one_by_one", "other_front_wall"))
    assert batch["pointwise"] < 1e-9 and single["pointwise"] < 1e-9, found
    assert turned["relative"] < 0.02, found
    _plan_lining_probe.assert_pointwise(turned)


def test_swapping_speaker_and_seat_in_a_lined_box_changes_nothing(box_lining: dict[str, dict[str, object]]) -> None:
    found = box_lining["box_is_reciprocal"]
    assert "error" not in found, found
    assert cast(float, found["pointwise"]) < 1e-9, found


def test_a_box_without_lining_volume_is_bit_for_bit_the_old_answer(box_lining: dict[str, dict[str, object]]) -> None:
    """固定阻抗、多層原牆、只有布的貼材與它們的分區：跟長方形房原本那張網格、原本那支組裝逐位相同。"""
    assert box_lining["box_without_volume_is_untouched"] == dict.fromkeys(("plain", "layered", "fabric", "zones"), True)


def test_whole_box_schemes_refuse_what_the_volume_cannot_solve(box_lining: dict[str, dict[str, object]]) -> None:
    """整份方案走分片：棉裡的喇叭、座位與三木高流阻都停，三木點名層、模型、頻率與建議；棉外 1 公分與小松放行。
    低頻能量由外面給的方案只用表面阻抗，三木不該擋它。"""
    found = {name: str(text) for name, text in box_lining["box_scheme_refusals"].items()}
    assert {name for name, text in found.items() if text} == {"speaker", "seat", "miki"}, found
    assert "喇叭 left" in found["speaker"] and "座位 main" in found["seat"] and "floor" in found["seat"]
    for words in ("floor", "第 1 層", "Miki", "負耗散", "72900", "Komatsu"):
        assert words in found["miki"], (words, found)


def test_exact_one_centimetre_gaps_in_a_box_are_judged_alike_on_both_sides(box_lining: dict[str, dict[str, object]]) -> None:
    """左右各留剛好 1 公分的分區棉：鏡像的兩側同一個判定，長方形房跟零切角平面房也同一個。縫裡放行，棉邊與棉裡都擋。"""
    found = box_lining["box_edges_on_both_sides"]
    assert "error" not in found, found
    for name, row in found.items():
        answers = cast(list[str], row)
        if name.startswith("strip"):
            assert [float(value) for value in answers] == pytest.approx([1.48 * 0.10 * 1.2] * 4, rel=1e-6), (name, found)
        else:
            who = "喇叭 main" if name.endswith("speaker") else "座位 main"
            assert all(who in text and "貼材裡" in text for text in answers), (name, found)


def test_box_slice_key_and_every_entry_carry_the_lining(box_lining: dict[str, dict[str, object]]) -> None:
    """分片鑰匙帶貼材、讀得回來、厚度不同就不同把；沒貼材的方案鑰匙與送出的引數都沒有這一格。分片與結果頁聲壓場逐位相同。"""
    found = dict(box_lining["box_slice_key_and_entries"])
    assert cast(float, found.pop("report_against_slice")) < 1e-9, found
    assert found == {"addresses": {"bare": [], "thin": ["floor"], "thick": ["floor"], "mixed": ["ceiling.r", "floor"]}, "bare_key_has_no_lining": True,
                     "round_trip": True, "thickness_differs": True, "solver_gets_linings": [True, False],
                     "field_equals_slice": True}


def test_box_field_planes_show_the_pressure_inside_and_in_front_of_linings(box_lining: dict[str, dict[str, object]]) -> None:
    """結果頁的聲壓場：座位那一點等於座位能量；近乎不存在的布後面的空腔跟空房同一點一樣；挖掉的那面牆取前表面的聲壓；
    近乎實牆的布兩側各取自己那一側。"""
    found = box_lining["box_field_planes_see_the_lining"]
    assert "error" not in found, found
    assert cast(float, found["seat"]) < 1e-9 and cast(float, found["cavity"]) < 0.02 and cast(float, found["carved"]) < 1e-9, found
    assert cast(float, found["solid_front"]) < 1e-9 and cast(float, found["solid_behind"]) < 1e-6, found
