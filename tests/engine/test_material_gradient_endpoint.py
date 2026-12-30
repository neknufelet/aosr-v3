"""梯度搜尋終點（#561 辛二）：空腔匯出規則、空腔 0 的替身鏈對「拿掉空氣層」、完整模型重算對替身、
完整解路徑逐位、大峰走第一階段評分程式、方案牆面來回；修補一加：門檻讀設定檔、材料只從設計來、面序與空氣核對、
分數差上界含目標的均方根地板。

替身用 ``test_material_gradient`` 的衍生替身（小房間 fixture、七個座位列是三個真座位列的線性組合、
頻率軸是整條正式有限元素軸）；完整模型的座位列用同一組線性組合從三個真座位列做出來（投影是線性的，
完整解乘組合列就是替身那幾列對應的完整模型值）。材料求阻抗與替身鏈要雙精度 JAX，所以在子行程跑、
只交原始數值；比對與判決在父行程。尺：替身對完整模型用精度契約登記簿的留出尺；阻抗用傳遞矩陣考卷那一份。
"""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
from pydantic import TypeAdapter

from aosr.config.material_gradient import ExportSettings, MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient.boundary import BoundaryKey
from aosr.geometry.shoebox import Wall
from aosr.gradient import export_materials
from aosr.reporting import scheme_coordinates
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.materials.construction_models import AirLayer, Assembly, ConstantImpedance, PorousLayer, SurfaceMaterial
from aosr.reporting.scheme import Scheme
from tests.engine._material_gradient_cases import CASES, _presets, _settings
from tests.engine.test_scheme_model import _document


# 終點那一組：兩面剛性；第一面 48K 棉板 100 mm＋空腔 0.5 mm（小於 1 mm，匯出拿掉空氣層），第三面 50 mm＋40 mm 空腔。
ENDPOINT_PRESETS = CASES["two_rigid"]
ENDPOINT_THETA = (0.1, 0.0005, 0.05, 0.04, 0.05, 0.05)
# 不貼（#561 辛三）：終點那一組的兩個 None 面改成保留原牆，一面固定阻抗、一面拿 96K 棉板 preset 的構造當原牆
# （隨頻率變），兩種原牆都走到。數值只是一面牆，不是產品設定。
KEPT_CONSTANT_PA_S_M = 1646.4
KEPT_ASSEMBLY_PRESET = "glass_wool_96k_50mm"


def _minimum() -> float:
    """設定檔讀到的最小空腔（不從產品程式的常數取）。"""
    return load_material_gradient_settings(config_path("material_gradient.toml")).export.min_cavity_m


def _kept() -> dict[str, SurfaceMaterial]:
    """終點那一組 None 面的原牆：第一面固定阻抗、第二面 96K 棉板構造（照構造預設清單那一份）。"""
    constant_face, assembly_face = (
        wall.wall_name() for wall, preset in zip(Wall.all(), ENDPOINT_PRESETS, strict=True) if preset is None)
    adapter: TypeAdapter[SurfaceMaterial] = TypeAdapter(SurfaceMaterial)
    by_id = {preset.id: preset for preset in _presets()}
    return {constant_face: ConstantImpedance(impedance_pa_s_m=KEPT_CONSTANT_PA_S_M),
            assembly_face: adapter.validate_python(by_id[KEPT_ASSEMBLY_PRESET].material)}


# ---- 空腔匯出規則 ----

def _one_face(cavity: float, settings: MaterialGradientSettings | None = None) -> list[tuple[str, float]]:
    """第一面 48K 棉板 50 mm＋給定空腔，其餘五面剛性；回第一面匯出構造的（層種類, 厚度）清單，房間側起。"""
    designs = surface_design.wall_designs_from_presets(
        ("glass_wool_48k_50mm_gap50", *(None,) * (len(Wall.all()) - 1)), _settings(), _presets())
    materials = export_materials.materials_from_surfaces(designs, np.asarray([0.05, cavity]), settings or _settings())
    material = materials[Wall.all()[0]]
    assert isinstance(material, Assembly) and material.backing == "rigid"
    assert all(materials[wall] is None for wall in Wall.all()[1:])
    layers: list[tuple[str, float]] = []
    for layer in material.layers:
        assert isinstance(layer, PorousLayer | AirLayer), layer
        layers.append((layer.kind, layer.thickness_m))
    return layers


def test_zero_cavity_exports_no_air_layer() -> None:
    """抓空腔 0 仍放空氣層（構造格式的空氣層厚度必須大於 0，放了就是壞構造）：只剩棉板一層，厚度是規格厚度。"""
    assert _one_face(0.0) == [("porous", 0.05)]


def test_cavity_of_one_step_keeps_air_layer() -> None:
    """抓門檻往上偏（等於一格也被拿掉）：空腔恰好等於設定檔的最小空腔時放 ``AirLayer``、厚度原值。"""
    assert _one_face(_minimum()) == [("porous", 0.05), ("air", _minimum())]


def test_cavity_below_one_step_drops_air_layer() -> None:
    """抓只拿掉恰好 0、不管小於一格的正空腔：設定檔最小空腔的一半不放空氣層；而 40 mm 照放原值。"""
    assert _one_face(_minimum() / 2) == [("porous", 0.05)]
    assert _one_face(0.04) == [("porous", 0.05), ("air", 0.04)]


def test_cavity_rule_follows_settings_not_a_constant() -> None:
    """抓規則沒跟著設定檔走（程式裡另寫一個數）：自訂設定的最小空腔改成 2 mm，1.5 mm 拿掉、2 mm 留下；
    匯出 θ 走同一條規則。"""
    custom = _settings().model_copy(update={"export": ExportSettings(min_cavity_m=0.002)})
    assert _one_face(0.0015, custom) == [("porous", 0.05)]
    assert _one_face(0.002, custom) == [("porous", 0.05), ("air", 0.002)]
    assert _one_face(0.0015) == [("porous", 0.05), ("air", 0.0015)]
    designs = surface_design.wall_designs_from_presets(ENDPOINT_PRESETS, _settings(), _presets())
    theta = np.asarray([0.1, 0.0015, 0.05, 0.04, 0.05, 0.05])
    assert export_materials.exported_theta(designs, theta, custom)[1] == 0.0
    assert export_materials.exported_theta(designs, theta, _settings())[1] == 0.0015


def test_min_cavity_setting_is_within_family_cavity_ranges() -> None:
    """抓設定檔的最小空腔填成不合理的值：要是正數，而且不超過每個家族的空腔上限（不然空腔永遠放不進去）；
    非有限的空腔一律拒收。"""
    minimum = _minimum()
    assert 0.0 < minimum <= min(family.cavity_range_m[1] for family in _settings().family)
    for bad in (math.inf, math.nan, -minimum):
        with pytest.raises(ValueError, match="非負有限數"):
            export_materials.kept_cavity(bad, minimum)


# ---- 材料來源、面序、空氣 ----

def _doubled_designs() -> list[surface_design.SurfaceDesign]:
    """審查重現：第一面樣板的棉板流阻乘二、preset id 不動，其餘照終點那一組。"""
    designs = list(surface_design.wall_designs_from_presets(ENDPOINT_PRESETS, _settings(), _presets()))
    first = designs[0]
    assert first.material is not None
    porous = first.material.layers[0]
    assert isinstance(porous, PorousLayer)
    doubled = porous.model_copy(update={"flow_resistivity_pa_s_m2": 2.0 * porous.flow_resistivity_pa_s_m2})
    designs[0] = dataclasses.replace(first, material=first.material.model_copy(
        update={"layers": (doubled, *first.material.layers[1:])}))
    return designs


def test_exported_material_comes_from_design_material() -> None:
    """抓匯出材料拿 preset id 去另一份清單重查：``materials_from_surfaces`` 只照 ``design.material``（替身鏈用的那一份）
    走——樣板流阻乘二、preset 不動時，匯出的流阻是乘二後的值（身分核對在終點入口，見下一題）。"""
    designs = _doubled_designs()
    template = designs[0].material
    assert template is not None and isinstance(template.layers[0], PorousLayer)
    materials = export_materials.materials_from_surfaces(designs, np.asarray(ENDPOINT_THETA), _settings())
    exported = materials[Wall.all()[0]]
    assert isinstance(exported, Assembly) and isinstance(exported.layers[0], PorousLayer)
    assert exported.layers[0].flow_resistivity_pa_s_m2 == template.layers[0].flow_resistivity_pa_s_m2


# ---- 方案牆面 ----

def _lined_materials() -> dict[BoundaryKey, SurfaceMaterial | None]:
    designs = surface_design.wall_designs_from_presets(CASES["all_lined"], _settings(), _presets())
    theta = descent.snap_to_specs(descent.baseline_theta(designs), designs).theta
    return export_materials.materials_from_surfaces(designs, theta, _settings())


def test_scene_with_materials_round_trip() -> None:
    """抓寫錯牆、丟了層或留著舊的固定阻抗欄：寫進方案、存成 JSON、``Scheme.model_validate`` 讀回，
    六面每一面的構造等於寫進去的；舊欄拿掉；房間與空氣不動。"""
    scheme = Scheme.model_validate(_document())
    assert scheme.scene.impedance_pa_s_per_m_by_wall is not None
    materials = _lined_materials()
    scene = scheme_coordinates.scene_with_materials(scheme.scene, materials)
    document = scheme.model_dump(mode="json")
    document["scene"] = scene.model_dump(mode="json")
    loaded = Scheme.model_validate(json.loads(json.dumps(document)))
    zones = loaded.scene.surface_zones_by_wall
    assert zones is not None and loaded.scene.impedance_pa_s_per_m_by_wall is None
    assert {name: zone[0].material for name, zone in zones.items()} == {
        wall.wall_name(): materials[wall] for wall in Wall.all()}
    assert all(zone[0].area == "whole_wall" for zone in zones.values())
    original = scheme.scene
    assert (loaded.scene.room_m, loaded.scene.sound_speed_m_s, loaded.scene.density_kg_m3) == (
        original.room_m, original.sound_speed_m_s, original.density_kg_m3)


def test_scene_with_materials_rejects_rigid_wall() -> None:
    """抓剛性面被靜默寫成別的材料（方案格式沒有剛性的寫法）：任一面是 None 就拒收、訊息點名那一面。"""
    scheme = Scheme.model_validate(_document())
    materials = _lined_materials()
    rigid = Wall.all()[-1]
    with pytest.raises(ValueError, match=rigid.wall_name()):
        scheme_coordinates.scene_with_materials(scheme.scene, {**materials, rigid: None})


# ---- 不貼：保留方案原本的牆（#561 辛三） ----


def test_scene_with_materials_writes_kept_walls_back() -> None:
    """抓不貼的面匯出時寫成別的材料（或被當剛性拒收）：兩面帶原牆的設計匯出、寫進方案、存成 JSON 讀回，不貼的兩面
    材料等於原牆那一份（固定阻抗與構造各一），有樣板的面等於 ``materials_from_surfaces`` 那一面。"""
    scheme = Scheme.model_validate(_document())
    designs = surface_design.wall_designs_from_presets(ENDPOINT_PRESETS, _settings(), _presets(), kept=_kept())
    materials = export_materials.materials_from_surfaces(designs, np.asarray(ENDPOINT_THETA), _settings())
    document = scheme.model_dump(mode="json")
    document["scene"] = scheme_coordinates.scene_with_materials(scheme.scene, materials).model_dump(mode="json")
    zones = Scheme.model_validate(json.loads(json.dumps(document))).scene.surface_zones_by_wall
    assert zones is not None
    kept = _kept()
    for wall, preset in zip(Wall.all(), ENDPOINT_PRESETS, strict=True):
        name = wall.wall_name()
        assert zones[name][0].material == (kept[name] if preset is None else materials[wall]), name
