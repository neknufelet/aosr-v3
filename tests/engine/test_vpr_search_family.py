"""可調 VPR 接成梯度搜尋的家族（#1564 第 3 支，老闆 12-03「每個參數都要能搜」）。

材料庫的可調 VPR（鋼板＋整面黏住的背襯，可有不調的前層）一筆一個家族：背襯厚度是棉厚那一格（合法厚度＝背襯產品規格），
鋼板板重換成板厚（除以鋼板密度）當其他可調參數，下限不准到零；樣板的鋼板寫上板厚，搜尋時板重跟著板厚等比例走。
不調的前層（含前面的薄棉）與板重不調時的鋼板算進不調的層深度，跟材料庫算總深同一個加法順序。

這一支在父行程、不求值；要雙精度求值的（下降停在下限、可微樣板對產品入口與中央差分）在 ``_vpr_search_probe.py`` 子行程。
數字全部自編（同 ``test_material_library_vpr``），不是任何真房間或文獻的值。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pydantic import TypeAdapter
from starlette.testclient import TestClient

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import material_gradient as search
from aosr.gradient.endpoint import materials_from_surfaces
from aosr.gradient.surface_design import SurfaceDesign
from aosr.gui.app import GuiSettings, create_app
from aosr.gui.gradient_plan import GradientRequest
from aosr.gui.material_editor import user_library_path
from aosr.gui.zone_design import DesignSettings, ZoneDesign
from aosr.materials import library, search_library
from aosr.materials.construction_models import AirLayer, Assembly, BoardLayer, PorousLayer
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine.test_gui_gradient_jobs import _scheme
from tests.engine.test_gui_zone_limits import PRESET, _cut
from tests.engine.test_material_library_vpr import VPR, _faced, _jobs, _mass, _plan_design, _thickness, _vpr, _write_library

Doc = dict[str, object]
PROBE = Path(__file__).with_name("_vpr_search_probe.py")
_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)


def _load(document: Doc) -> library.TunableLayersEntry:
    return cast(library.TunableLayersEntry, _ENTRY.validate_python(document))


def _materials(*entries: library.LibraryEntry) -> search_library.SearchMaterials:
    return search_library.with_user_materials(load_material_gradient_settings(config_path("material_gradient.toml")),
                                              load_construction_presets(config_path("construction_presets.toml")), entries)


def _designs(materials: search_library.SearchMaterials) -> tuple[SurfaceDesign, ...]:
    return search.wall_designs_from_presets((VPR, None, None, None, None, None), materials.settings, materials.presets)


# ---- 接成家族 ----

def test_a_tunable_vpr_becomes_a_search_family_with_the_plate_as_an_extra() -> None:
    """背襯厚度＝棉厚那一格（產品規格）、沒有空腔；鋼板板重 7.85～23.55 kg/m² → 板厚 1～3 mm（密度 7850），下限大於 0；
    樣板是鋼板寫上板厚 1.5 mm 的初值排法；設定檔的家族原樣在前、這一族接在後。"""
    materials = _materials(_load(_vpr()))
    base = load_material_gradient_settings(config_path("material_gradient.toml"))
    assert materials.settings.family[:-1] == base.family and [entry.id for entry in materials.entries] == [VPR]
    assert materials.settings.family[-1].model_dump(mode="json") == {
        "id": VPR, "presets": [VPR], "thicknesses_m": [0.06, 0.08, 0.1], "cavity_range_m": [0.0, 0.0],
        "max_total_depth_m": 0.12, "template_preset": VPR, "initial_thickness_m": 0.08, "initial_cavity_m": None,
        "extra": [{"layer": 1, "field": "thickness_m", "range_m": [0.001, 0.003], "choices_m": None, "initial_m": 0.0015}]}
    template = Assembly.model_validate(materials.presets[-1].material)
    plate, backing = template.layers
    assert isinstance(plate, BoardLayer) and (plate.thickness_m, plate.surface_mass_kg_m2) == (0.0015, 11.775)
    assert isinstance(backing, PorousLayer) and backing.bonded() and backing.thickness_m == 0.08
    assert materials.settings.family[-1].extra[0].range_m[0] > 0.0


def test_mass_specs_become_plate_thickness_specs_and_untuned_cells_stay_put() -> None:
    """板重給規格 → 板厚規格（各除以密度）；只調背襯時鋼板不是變數、它的板厚記成不調的層深度；
    只調板重時背襯合法厚度只有初值那一個。"""
    stocked = _materials(_load(_vpr(variables=[_mass(range=[7.85, 15.7], choices=[7.85, 11.775, 15.7]), _thickness()])))
    assert stocked.settings.family[-1].extra[0].choices_m == (0.001, 0.0015, 0.002)
    backing_only = _materials(_load(_vpr(variables=[_thickness()]))).settings.family[-1]
    assert backing_only.extra == () and backing_only.fixed_depth_m == 0.0015
    plate_only = _materials(_load(_vpr(variables=[_mass()]))).settings.family[-1]
    assert plate_only.thicknesses_m == (0.08,) and plate_only.fixed_depth_m == 0.0


def test_fixed_front_layers_and_the_thin_front_wool_count_as_fixed_depth() -> None:
    """前面多一片長縫板（1.2 cm）與一層薄棉（1 cm）：調厚度的是最後一層（背襯），薄棉不調、算進不調的層深度；
    搜尋的變數是背襯厚度與鋼板板厚，層號跟著走。"""
    materials = _materials(_load(_faced()))
    family = materials.settings.family[-1]
    assert family.fixed_depth_m == pytest.approx(0.022, abs=1e-15) and family.extra[0].layer == 3
    design = _designs(materials)[0]
    assert design.variables == ("layer4.thickness_m", "layer3.thickness_m") and design.cavity_variable is None
    assert design.lower == (0.06, 0.001) and design.upper == (0.1, 0.003)


def test_library_depth_and_search_depth_agree_at_the_cap() -> None:
    """材料自己的上限剛好等於最深排法（前層＋3 mm 板＋10 cm 背襯）：材料庫收、搜尋判放得下、取規格不動它
    （兩邊同一個加法順序，差一個捨入就會一邊收一邊拒）。"""
    loose = _load(_faced(max_total_depth_m=None))
    deepest = loose.depth_bounds()[1]
    entry = _load(_faced(max_total_depth_m=deepest))
    designs = _designs(_materials(entry))
    theta = np.asarray([0.1, 0.003])
    assert search.is_feasible(theta, designs)
    assert search.snap_to_specs(theta, designs).theta.tolist() == theta.tolist()
    assert entry.initial_depth_m() == pytest.approx(0.022 + 0.0015 + 0.08, abs=1e-15)


# ---- 組設計與匯出 ----

def test_the_wool_variable_must_be_the_last_porous_layer() -> None:
    """設計的厚度變數點到前面那層薄棉（不是背襯）就拒收：匯出只換最後一層棉的厚度，兩邊要指同一層。"""
    design = _designs(_materials(_load(_faced())))[0]
    with pytest.raises(ValueError, match="最後一層多孔層的厚度"):
        SurfaceDesign(**{**design.__dict__, "thickness_variable": "layer2.thickness_m",
                         "variables": ("layer2.thickness_m", "layer3.thickness_m")})


def test_exported_material_carries_the_searched_plate_and_backing() -> None:
    """匯出：背襯換成搜到的厚度、鋼板換成搜到的板厚且板重跟著走（2 mm → 15.7 kg/m²）；前面的薄棉與長縫板原樣。"""
    materials = _materials(_load(_faced()))
    designs = _designs(materials)
    theta = np.zeros(sum(len(design.variables) for design in designs))
    theta[:2] = (0.06, 0.002)
    exported = materials_from_surfaces(designs, theta, materials.settings)
    material = next(item for item in exported.values() if item is not None)
    assert isinstance(material, Assembly)
    slotted, front_wool, plate, backing = material.layers
    original = Assembly.model_validate(materials.presets[-1].material).layers
    assert (slotted, front_wool) == original[:2]
    assert isinstance(plate, BoardLayer) and plate.thickness_m == 0.002
    assert plate.surface_mass_kg_m2 == pytest.approx(15.7, rel=1e-14)
    assert isinstance(backing, PorousLayer) and backing.thickness_m == 0.06 and backing.bonded()


# ---- 快照、計畫、網頁 ----

def test_the_snapshot_round_trips_a_tunable_vpr(tmp_path: Path) -> None:
    """搜尋資料夾的材料快照帶得出可調 VPR、讀得回同一筆（接續、報告、終點都讀它）。"""
    import hashlib

    entry = _load(_vpr())
    content = search_library.snapshot_bytes((entry,))
    path = tmp_path / search_library.SNAPSHOT_FILE
    path.write_bytes(content)
    assert search_library.read_snapshot_entries(path, hashlib.sha256(content).hexdigest()).materials == (entry,)
    assert search_library.with_user_presets((), (entry,))[0].material == _materials(entry).presets[-1].material


def test_plan_takes_a_tunable_vpr_in_an_allowed_list_and_as_the_family(tmp_path: Path) -> None:
    """准用清單點名可調 VPR、或選它當起跑家族：計畫照收，家族清單有它（以前白話拒收）。"""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_library(user_library_path(data_dir), with_vpr=True)
    design = DesignSettings(scheme_id="zoned", zones={
        "x0": {"r0_c0": ZoneDesign(mode="search", allowed=("glass_wool_48k", VPR, "none")), "r1_c1": ZoneDesign(mode="search")}})
    for zones, request in ((design, GradientRequest()), (_plan_design(), GradientRequest(family=VPR))):
        plan, materials, _ = _jobs(data_dir).plan(_scheme(), zones, request)
        assert plan is not None and VPR in {family.id for family in materials.settings.family}


def test_a_zone_still_cannot_be_pinned_to_a_tunable_vpr(tmp_path: Path) -> None:
    """分區「指定貼一種」點到可調 VPR：照講它只能交給搜尋調，不是 500、也不說還沒接上。"""
    _write_library(user_library_path(tmp_path), with_vpr=True)
    client = TestClient(create_app(GuiSettings(engine_commit="a" * 40, data_dir=tmp_path)), base_url="http://127.0.0.1")
    reply = client.post("/api/zone-material", json={"scheme": _cut(PRESET), "wall": "x0", "zone": "z1", "choice": "fixed",
                                                    "material_id": VPR})
    assert reply.status_code == 400, reply.text
    assert reply.json()["error"] == "「鋼板 VPR（自編）」是可調 VPR：只能交給搜尋調，不能指定成固定材料；要整塊貼請另存成固定材料的多層構造"


# ---- 替身 ----

def test_surrogate_samples_the_plate_and_the_backing_specs() -> None:
    """替身抽樣：這一族每一片都帶板厚、在 1～3 mm 裡、背襯＋板不超過 12 cm；板厚兩端都抽到；訓練說明寫得出來。"""
    from aosr.gradient.surrogate_coverage import coverage_for
    from tests.engine.test_surrogate_training import _user_sets

    sets, materials = _user_sets(_load(_vpr()))
    training, holdout = sets.training_sets(), sets.holdout_sets()
    faces = [face for item in training + holdout for face in item.faces if face.family == VPR]
    assert faces and all(face.extras is not None and 0.001 <= face.extras[0] <= 0.003 for face in faces)
    plates = {cast(tuple[float, ...], face.extras)[0] for face in faces}
    assert min(plates) == 0.001 and max(plates) == pytest.approx(0.003, abs=1e-15)
    for face in faces:
        assert face.thickness_m is not None and face.cavity_m is None
        assert face.thickness_m + cast(tuple[float, ...], face.extras)[0] <= 0.12
    for item in training + holdout:
        sets.materials(item)
    assert sets.document(training, holdout, coverage_for(materials))


# ---- 雙精度子行程 ----

def _probe(tmp_path: Path) -> dict[str, object]:
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(tmp_path)
    output, setup = tmp_path / "result.json", tmp_path / "setup.json"
    setup.write_text(json.dumps({"entry": _faced(max_total_depth_m=0.12)}))
    process = subprocess.run([sys.executable, str(PROBE), str(setup), str(output)], cwd=tmp_path, env=env,
                             capture_output=True, text=True, timeout=600)
    assert process.returncode == 0, process.stdout + process.stderr
    return cast(dict[str, object], json.loads(output.read_text()))


def test_descent_moves_plate_and_backing_and_stops_at_the_floors(tmp_path: Path) -> None:
    """雙精度下降（子行程）：往薄推，背襯停在 6 cm、鋼板停在 1 mm（不到零）；往厚推，總深守在 12 cm 內、板真的變厚；
    可微樣板（板重跟著板厚、背襯骨架彈簧跟著背襯厚度）跟產品入口同一個阻抗，兩格梯度都對中央差分。"""
    result = _probe(tmp_path)
    assert result["variables"] == ["layer4.thickness_m", "layer3.thickness_m"]
    assert cast(list[float], result["thinner"]) == [0.06, 0.001]
    thicker = cast(list[float], result["thicker"])
    assert 0.022 + sum(thicker) <= 0.12 and thicker[1] > 0.0015
    assert cast(float, result["impedance_rel"]) < 1e-12
    assert all(value < 1e-5 for value in cast(list[float], result["gradient_rel"]))
    assert result["plate_changes_impedance"] and result["backing_changes_impedance"]


def test_old_settings_are_untouched_without_a_tunable_vpr() -> None:
    """材料庫沒有可調 VPR：設定、清單原樣（逐位守在 ``test_material_library_vpr`` 的釘值）。"""
    base = load_material_gradient_settings(config_path("material_gradient.toml"))
    materials = _materials()
    assert isinstance(materials.settings, MaterialGradientSettings) and materials.settings == base and materials.entries == ()


# ---- 審查補的（Fable，#1564 第 3 支）：棉前面的空隙、固定面涵蓋 ----

_GAPPED: list[Doc] = [{"kind": "slotted", "thickness_m": 0.012, "slot_width_m": 0.004, "open_area": 0.2},
                      {"kind": "air", "thickness_m": 0.02}]


def test_an_air_gap_in_front_of_the_plate_is_fixed_depth_not_a_cavity() -> None:
    """長縫板後面隔 2 cm 空氣再接鋼板＋背襯：那道空隙算進總深與不調的層深度，不變成空腔變數；
    起跑初值放得下、匯出原樣留著它（以前空隙不算深度、還被當成範圍 0～0 的空腔，起跑就超出盒界）。"""
    entry = _load(_vpr(layers=[*_GAPPED, {"kind": "board", "surface_mass_kg_m2": 11.775, "resistance_pa_s_m": 0.0},
                               cast(list[Doc], _vpr()["layers"])[1]],
                       variables=[_mass(layer=2), _thickness(layer=3)], max_total_depth_m=0.2))
    assert entry.initial_depth_m() == pytest.approx(0.032 + 0.0015 + 0.08, abs=1e-15)
    materials = _materials(entry)
    assert materials.settings.family[-1].fixed_depth_m == pytest.approx(0.032, abs=1e-15)
    designs = _designs(materials)
    assert designs[0].variables == ("layer4.thickness_m", "layer3.thickness_m") and designs[0].cavity_variable is None
    theta = search.baseline_theta(designs)
    assert search.is_feasible(theta, designs)
    material = next(item for item in materials_from_surfaces(designs, theta, materials.settings).values() if item is not None)
    assert isinstance(material, Assembly) and [layer.kind for layer in material.layers] == ["slotted", "air", "board", "porous"]
    assert material.layers[1] == AirLayer(thickness_m=0.02)


def test_fixed_surface_coverage_checks_only_the_backing_not_the_front_wool() -> None:
    """固定面放可調 VPR 的樣板：涵蓋檢查只拿背襯（調厚度的那一層）對訓練過的厚度，前面 1 cm 的薄棉不算棉厚。"""
    from aosr.gradient import surrogate_coverage

    materials = _materials(_load(_faced()))
    trained = surrogate_coverage.family_coverage(materials.settings, materials.presets)
    assert surrogate_coverage._fixed_preset_problems(materials.settings, materials.presets, [VPR], trained) == []
