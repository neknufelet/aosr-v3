"""H1 切角房實測表門窗的雙精度子行程探針；不在父行程改 JAX 全域設定（底構造求值只收雙精度，#309）。

``shard``：有限元素分片收到的 y0 實測那一區逐位等於長方體逐區函式的那一列，而且逐頻不同；
``lanes``：窄表（表外補底構造）與貼在實測原牆上的構造，鏡像法、晚期、有限元素三路的逐圖層列都逐位等於長方體逐區函式，
表外逐位等於底構造的垂直入射阻抗；
``pipeline``：切角房整套真的算：數字有限、逐區接縫寫進結果、結果頁實測段有那一區、補值註記、反射跟全固定阻抗那版不同；
``box``：零切角平面對長方體、y0 放內建實測木門：直達、反射、干涉逐帶 1e-10 以內（同 test_plan_zones 的零切角對照）。
"""
from __future__ import annotations

import copy
import math
import sys
from typing import cast

from aosr.runtime import configure_calculation_jax
configure_calculation_jax()

from aosr.config.capabilities import load_capabilities
from aosr.config.frequency_axis import low_frequency_axis_frequencies
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.materials import library
from aosr.materials.construction_models import MeasuredImpedance
from aosr.physics import report_io
from aosr.physics.plan_corner_impedances import own_normal_impedance
from aosr.physics.plan_layer_materials import PlanLayerMaterials, plan_wall_materials
from aosr.physics.three_lane_report_plan import PlanRoom, layer_impedance_rows, plan_faces
from aosr.physics.wall_surfaces import zoned_wall_normal_impedances, zoned_wall_surface_response
from aosr.reporting import fem_slices
from aosr.reporting.fem_slices import fem_inputs
from aosr.reporting.scheme import Scheme
from aosr.reporting.validation import checked_scheme_inputs
from tests.engine._directivity import DIRECTIVITY
from tests.engine._surface_zone_cases import NEW
from tests.engine.test_plan_zones import _corner_materials, _zoned_document
from tests.engine.test_plan_zones_fem import _cut_zoned, _recording, _shard
from tests.engine.test_stage_two_plan_room import BACK_CUT, _plan, _relative, _run, _with_plan
from aosr.reporting import _fem_slices_core  # 求解器住低頻核心（#2000），替身裝在那一支

BASE: dict[str, object] = {"kind": "assembly", "layers": [
    {"kind": "porous", "material_class": "fibrous", "model": "komatsu", "thickness_m": .05,
     "flow_resistivity_pa_s_m2": 16000.0},
    {"kind": "air", "thickness_m": .05}], "backing": "rigid"}
# 只蓋 100–1000 Hz 的窄表：表外照填補規則補底構造。
NARROW: dict[str, object] = {"kind": "measured_impedance", "points": [
    {"frequency_hz": 100.0, "real_pa_s_m": 900.0, "imag_pa_s_m": -300.0},
    {"frequency_hz": 1000.0, "real_pa_s_m": 700.0, "imag_pa_s_m": -100.0}],
    "base_assembly": BASE, "source_and_conditions": "考卷用", "fill_rule": "log_linear_table_base_assembly_outside_v1"}
# 被拿掉的拒收也擋這一種：貼在實測原牆上的構造。
MOUNTED: dict[str, object] = {"kind": "mounted_on_wall", "layers": [{"kind": "porous", "material_class": "fibrous", "model": "komatsu",
    "thickness_m": .04, "flow_resistivity_pa_s_m2": 12000.0}], "wall": NARROW}
CUT = _plan(back_left=BACK_CUT, back_right=BACK_CUT, corner_materials=_corner_materials("back_left", "back_right"))
MIXED: dict[tuple[str, int], dict[str, object]] = {("y0", 0): NARROW, ("yL", 1): MOUNTED}


def _door() -> dict[str, object]:
    door = library.fixed_surface(next(entry for entry in library.builtin_entries() if entry.id == "door_wood_solid"))
    assert door is not None
    return door.model_dump(mode="json")


def _scheme(materials: dict[tuple[str, int], dict[str, object]]) -> Scheme:
    document = _zoned_document()
    cells = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    for (wall, index), material in materials.items():
        cells[wall][index]["material"] = copy.deepcopy(material)
    return Scheme.model_validate(document)


def shard_contract() -> None:
    """分片收到的 y0 實測那一區逐位等於長方體逐區函式那一列（不是別區、不是底構造），而且逐頻不同。"""
    seen: list[dict[str, object]] = []
    setattr(_fem_slices_core, "solve_plan_fem_energies_many", _recording(seen))
    capabilities = load_capabilities(config_path("capabilities.toml"))
    document = _zoned_document()
    cells = cast(dict[str, list[dict[str, object]]], cast(dict[str, object], document["scene"])[NEW])
    cells["y0"][0]["material"] = _door()
    item = _cut_zoned(document)
    _shard(item, capabilities)
    assert seen, "分片沒有呼叫有限元素"
    _, docs = checked_scheme_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
    solved = report_io.solver_inputs(next(iter(docs.values()))[1])
    zones = solved.surface_zones_by_wall
    assert zones is not None
    fem_hz, _ = low_frequency_axis_frequencies(solved.low_frequency_axis)
    _, expected = zoned_wall_normal_impedances(solved.room, zones, fem_hz,
                                               density_kg_m3=solved.density_kg_m3, sound_speed_m_s=solved.sound_speed_m_s)
    row = cast(dict[Wall, dict[str, object]], seen[0]["zone_impedances"])[Wall.Y0]["r0_c0"]
    assert row == expected[Wall.Y0]["r0_c0"], "分片那一列要逐位等於長方體逐區函式算的 y0 r0_c0"
    assert isinstance(row, tuple) and len(set(row)) > 1, "實測表那一區要逐頻不同"


def lanes_contract() -> None:
    """切角房、y0 窄表、yL 貼在實測原牆上的構造：鏡像法、晚期、有限元素三路逐圖層列都逐位等於長方體逐區函式；表外補底構造。"""
    capabilities = load_capabilities(config_path("capabilities.toml"))
    item = _with_plan(_scheme(MIXED), CUT)
    plan = item.scene.plan
    assert plan is not None
    _, docs = checked_scheme_inputs(item, capabilities=capabilities, directivity=DIRECTIVITY)
    solved = report_io.solver_inputs(next(iter(docs.values()))[1])
    zones = solved.surface_zones_by_wall
    assert zones is not None
    room = PlanRoom.of(plan, solved.room, zones)
    faces = plan_faces(room)
    materials = plan_wall_materials(solved.materials_by_wall, solved.surface_zones_by_wall)
    fem_hz, report_hz = low_frequency_axis_frequencies(solved.low_frequency_axis)
    rho, c = solved.density_kg_m3, solved.sound_speed_m_s
    bands = tuple(sorted(set(report_hz) | {63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0}))
    mirror = layer_impedance_rows(room, faces.layers, materials, report_hz, density_kg_m3=rho, sound_speed_m_s=c,
                                  corner_materials=plan.corner_materials)
    _, box_mirror = zoned_wall_normal_impedances(solved.room, zones, report_hz,
                                                 density_kg_m3=rho, sound_speed_m_s=c)
    layer_materials = PlanLayerMaterials.of(room.frame, faces.layers, plan.corner_materials, room.zone_map())
    late = layer_materials.random_absorption(materials, bands, density_kg_m3=rho, sound_speed_m_s=c)
    box_late = zoned_wall_surface_response(solved.room, zones, bands,
                                           density_kg_m3=rho, sound_speed_m_s=c).absorption_by_zone
    shard = fem_inputs(item, solved, materials_by_wall=solved.materials_by_wall)
    single = layer_materials.own_normal_impedances(fem_hz, density_kg_m3=rho, sound_speed_m_s=c)
    base, _ = own_normal_impedance(MeasuredImpedance.model_validate(NARROW).base_assembly, report_hz,
                                   density_kg_m3=rho, sound_speed_m_s=c, label="底構造")
    for wall, zone in (("y0", "r0_c0"), ("yL", "r0_c1")):
        layers = [name for name in faces.layers
                  if name.endswith("." + zone) and room.frame.box_wall(name.split(".")[0]) == wall]
        assert layers, f"{wall} {zone} 沒有子圖層"
        for name in layers:
            assert mirror[name] == box_mirror[Wall.from_name(wall)][zone], f"鏡像法 {name}"
            assert len(set(cast(tuple[complex, ...], mirror[name]))) > 1, f"鏡像法 {name} 要逐頻不同"
            expected_late = next(row for row in box_late[wall] if row.zone.id == zone).absorption
            assert late[name] == tuple(expected_late), f"晚期 {name}"
            assert single[name] == shard.zone_impedances[Wall.from_name(wall)][zone], f"有限元素 {name}"
    row = cast(tuple[complex, ...], mirror[next(name for name in faces.layers if name.endswith(".r0_c0")
                                                and room.frame.box_wall(name.split(".")[0]) == "y0")])
    outside = [index for index, hz in enumerate(report_hz) if hz < 100.0 or hz > 1000.0]
    inside = [index for index, hz in enumerate(report_hz) if 100.0 <= hz <= 1000.0]
    assert outside and inside
    assert isinstance(row, tuple) and isinstance(base, tuple)
    assert all(row[index] == base[index] for index in outside), "表外要逐位等於底構造的垂直入射阻抗"
    assert all(row[index] != base[index] for index in inside), "表內要是表值，不是底構造"


def pipeline_contract() -> None:
    """切角房整套真的算（y0 窄表、yL 貼在實測原牆上的構造）：數字有限、逐區接縫寫進結果、結果頁實測段有那一區、
    兩面都有構造註記、反射跟全固定阻抗那版至少差 1%（實測區真的進了算式）。"""
    from aosr.gui.measured_view import build_measured_view

    capabilities = load_capabilities(config_path("capabilities.toml"))
    result = _run(_with_plan(_scheme(MIXED), CUT), capabilities)
    plain = _run(_with_plan(_scheme({}), CUT), capabilities)
    bands = result.pairs[0].report.bands
    assert all(math.isfinite(band.reflected_energy) and math.isfinite(band.late_energy) for band in bands)
    seams = result.pairs[0].measured_seams_by_zone
    assert seams is not None and list(seams) == ["y0"] and list(seams["y0"]) == ["r0_c0"], seams
    notes = result.pairs[0].report.construction_notes_by_wall or {}
    assert {"y0", "yL"} <= set(notes), sorted(notes)
    view = build_measured_view(result)
    assert view is not None and any("r0_c0" in line for section in view for line in section.header_lines), view
    moved = max(_relative(a.reflected_energy, b.reflected_energy)
                for a, b in zip(bands, plain.pairs[0].report.bands, strict=True))
    assert moved > 0.01, f"實測區換回原牆反射幾乎沒變（{moved:.2e}），實測表可能沒進算式"


def box_contract() -> None:
    """零切角平面對長方體、y0 第一區放內建實測木門（表蓋住整條頻率軸）：直達、反射、干涉逐帶相對差 1e-10 以內，
    晚期與 T20 2% 以內（分格不同），Eyring 1e-12；跟 test_plan_zones 的零切角對照同一套容差。"""
    capabilities = load_capabilities(config_path("capabilities.toml"))
    base = _scheme({("y0", 0): _door()})
    box, flat = _run(base, capabilities), _run(_with_plan(base, _plan()), capabilities)
    for pair_box, pair_flat in zip(box.pairs, flat.pairs, strict=True):
        for a, b in zip(pair_box.report.bands, pair_flat.report.bands, strict=True):
            for name in ("direct_energy", "reflected_energy", "interference_energy"):
                assert _relative(getattr(a, name), getattr(b, name)) < 1e-10, name
            assert _relative(a.late_energy, b.late_energy) < 0.02
            assert a.t20_s is not None and b.t20_s is not None
            assert _relative(a.t20_s, b.t20_s) < 0.02
        top_box, top_flat = pair_box.report.top.eyring_t60_by_band_s, pair_flat.report.top.eyring_t60_by_band_s
        assert all(_relative(float(top_box[band]), float(top_flat[band])) < 1e-12 for band in top_box)


if __name__ == "__main__":
    {"shard": shard_contract, "lanes": lanes_contract, "pipeline": pipeline_contract, "box": box_contract}[sys.argv[1]]()
