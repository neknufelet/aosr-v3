"""命令列固定面放了不屬於任何家族的構造，也要替身真的訓練過（Astra 補審第十一批 #1113 r2-A）。

修前 ``--fixed-surface floor=mpp_t1mm_d0p5_gap50``（微孔板，不在任何家族）涵蓋閘門放行：閘門只核固定面構造的家族，不屬家族的
那一份沒人核；同一塊板寫成准用清單 ``fixed:mpp_t1mm_d0p5_gap50`` 卻會拒收（沒訓練過）。替身訓練只放原牆、方案存檔、家族樣板與
准用清單的固定材料候選，固定面那一份構造從沒放上去過。修後跟准用清單的固定材料同一條：同內容、訓練放過那幾片才收。
方案自己的材料（保留字，網頁的固定面一律是它）照舊不核。期望值手寫。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from aosr.config.material_gradient import SCHEME_MATERIAL, MaterialGradientSettings
from aosr.gradient import surrogate_build as build
from aosr.gradient.surrogate_coverage import (
    COVERAGE_VERSION, FamilyCoverage, SurrogateNotTrainedOn, _preset_problems, _same_family, check_covers, coverage_for,
    reachable_families,
)
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.materials.search_library import LibraryPreset, SearchMaterials
from tests.engine.test_surrogate_coverage import BASE, ZONE, _fixed_targets, _legacy, _materials, _written

MPP = "mpp_t1mm_d0p5_gap50"


def _covers(training: Path, fixed_surfaces: dict[str, str]) -> None:
    check_covers(training, _materials(), reachable=reachable_families(BASE, [], {}, fixed_surfaces.values()),
                 fixed_surfaces=fixed_surfaces)


def test_a_fixed_surface_outside_every_family_needs_a_surrogate_trained_with_it(tmp_path: Path) -> None:
    """抓 r2-A：固定面放微孔板（不屬任何家族），替身沒訓練過它照樣放行——有涵蓋紀錄的、舊替身、沒有訓練說明的都要拒收。"""
    assert BASE.family_of(MPP) is None
    trained = _written(tmp_path / "trained", _fixed_targets({"x0@r1_c1": ("glass_wool_48k", "fixed:glass_wool_24k_50mm")}))
    for training in (trained, _legacy(tmp_path), tmp_path / "absent" / TRAINING_FILE):
        with pytest.raises(SurrogateNotTrainedOn, match=f"固定面 \\['{ZONE}'\\] 放的 {MPP} 不屬於任何家族，替身沒在這幾片訓練過它"):
            _covers(training, {ZONE: MPP})


def test_a_fixed_surface_trained_as_a_fixed_candidate_on_those_patches_passes(tmp_path: Path) -> None:
    """對照：建替身時把同一份構造當准用清單的固定材料放在同一片訓練過，就收；換一片沒放過的照樣拒收；方案自己的材料不核。"""
    training = _written(tmp_path, _fixed_targets({ZONE: ("glass_wool_48k", f"fixed:{MPP}")}))
    _covers(training, {ZONE: MPP})
    with pytest.raises(SurrogateNotTrainedOn, match=f"固定面 \\['x0@r1_c1'\\] 放的 {MPP}"):
        _covers(training, {"x0@r1_c1": MPP})
    _covers(training, {"x0@r1_c1": SCHEME_MATERIAL})


PLATE = {"kind": "board", "thickness_m": 0.001, "surface_mass_kg_m2": 7.85, "resistance_pa_s_m": 0.0}
HEAVY = {**PLATE, "surface_mass_kg_m2": 15.7}
WOOL = {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}


def _panel_materials() -> SearchMaterials:
    """板厚可調的家族（#1564）：換樣板是 1 mm、面密度 7.85 kg/m² 的板加 5 cm 棉（板厚 1～1.5 mm 可調）。"""
    raw = BASE.model_dump(mode="json")
    raw["family"] = [{"id": "panel_family", "presets": ["panel_1mm"], "thicknesses_m": [0.05],
                      "cavity_range_m": [0.0, 0.0], "max_total_depth_m": 0.2, "template_preset": "panel_1mm",
                      "initial_thickness_m": 0.05,
                      "extra": [{"layer": 1, "field": "thickness_m", "range_m": [0.001, 0.0015], "choices_m": None,
                                 "initial_m": 0.001}]}]
    table = (LibraryPreset(id="panel_1mm", material={"kind": "assembly", "backing": "rigid", "layers": [PLATE, WOOL]}),)
    return SearchMaterials(MaterialGradientSettings.model_validate(raw), table, ())


def test_a_panel_with_the_same_thickness_but_a_different_mass_is_not_the_trained_family() -> None:
    """3a 替-03／替-07：板厚可調時認家族把板厚與板重整格刪掉，只核板厚；方案存的構造板厚一樣、板重卻是兩倍（其餘層相同），
    修前當成已訓練的同家族放行。板重要照「板重隨板厚等比例」核（同一種板，面密度 ÷ 板厚要一樣）：板厚與板重一起變、
    比例一樣的仍是同一種板，比例不同的不是。"""
    materials = _panel_materials()
    family = materials.settings.family[0]
    template = materials.presets[0].material

    def stored(plate: dict[str, object]) -> dict[str, object]:
        return {"kind": "assembly", "backing": "rigid", "layers": [plate, WOOL]}

    assert _same_family(stored(HEAVY), template, family) is False
    assert _same_family(stored({**PLATE, "thickness_m": 0.0015, "surface_mass_kg_m2": 0.0015 * (7.85 / 0.001)}),
                        template, family) is True


def _recorded(directory: Path, materials: SearchMaterials) -> Path:
    """照這一份材料（家族設定換過，一定寫涵蓋）建模會寫的訓練說明。"""
    coverage = coverage_for(materials)
    assert coverage is not None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / TRAINING_FILE
    path.write_text(json.dumps({"version": COVERAGE_VERSION, "coverage": coverage.model_dump(mode="json")}), encoding="utf-8")
    return path


def test_a_fixed_construction_keeps_a_cavity_the_export_rule_would_drop(tmp_path: Path) -> None:
    """3a 替-06：匯出最小空腔調到 0.1 m，替身登記的空腔從 0.1 m 起；固定面放 48K 50 mm＋5 cm 空腔的成品，搜尋每一步都算
    完整成品（含那 5 cm 空氣），修前涵蓋檢查先把比匯出下限淺的空腔刪掉、按裸棉放行。成品的空腔照實核，要拒收、點名 0.05 m。"""
    raw = BASE.model_dump(mode="json")
    raw["export"]["min_cavity_m"] = 0.1
    materials = _materials(settings=MaterialGradientSettings.model_validate(raw))
    training = _recorded(tmp_path, materials)
    with pytest.raises(SurrogateNotTrainedOn, match="glass_wool_48k_50mm_gap50 的空腔 0.05 m"):
        check_covers(training, materials, fixed_surfaces={"floor": "glass_wool_48k_50mm_gap50"})


def test_a_member_with_a_panel_in_front_of_the_same_wool_is_not_covered_by_the_bare_template(tmp_path: Path) -> None:
    """3a 替-07：自訂搜尋設定把穿孔板覆 24K 棉列進 24K 裸棉家族，固定面放它；修前只比棉層（身分、棉厚、空腔）就放行，
    房間側那片穿孔板替身從沒見過（實際阻抗不同）。成員除了棉厚與空腔以外的層要跟換樣板相同，不同就拒收、點名那一份。"""
    panel = "perforated_0p8mm_d10_gw24k_50mm"
    raw = BASE.model_dump(mode="json")
    next(family for family in raw["family"] if family["template_preset"] == "glass_wool_24k_50mm")["presets"].append(panel)
    settings = MaterialGradientSettings.model_validate(raw)
    materials = _materials(settings=settings)
    training = _recorded(tmp_path, materials)
    with pytest.raises(SurrogateNotTrainedOn, match=panel):
        check_covers(training, materials, reachable=reachable_families(settings, [], {}, (panel,)),
                     fixed_surfaces={"floor": panel})


def test_the_build_refuses_a_fixed_surface_it_will_never_train_before_the_long_run(tmp_path: Path) -> None:
    """3a 替-19：建替身收了 ``--fixed-surface floor=微孔板``、准用清單沒列它的固定材料候選，修前不存、不核，整場建完裝進格子，
    開跑才拒收（那一份構造不屬於任何家族，訓練從沒放上去）。開頭就要拒收、講是哪一份。"""
    from tests.engine._material_gradient_zones_case import scheme

    path = tmp_path / "scheme.json"
    path.write_text(scheme().model_dump_json(), encoding="utf-8")
    args = build._parser().parse_args(["--scheme", str(path), "--work", str(tmp_path / "work"), "--slot", str(tmp_path / "slot"),
                                       "--capabilities", str(tmp_path / "capabilities.toml"), "--device", "cpu",
                                       "--fixed-surface", f"floor={MPP}"])
    with pytest.raises(ValueError, match=MPP):
        build._open(args, code_identity="x")


def _seen(**update: object) -> FamilyCoverage:
    """可調板厚家族訓練過的盒子（考卷自填）：板厚 1～1.5 mm、棉 5～10 cm、空腔 2～10 cm、總深上限 0.2 m。"""
    fields: dict[str, object] = {"id": "vpr_family", "template_preset": "vpr_1mm", "template_sha256": "a" * 64,
                                 "thickness_m": (0.05, 0.1), "cavity_m": (0.02, 0.1), "max_total_depth_m": 0.2, "bare": False,
                                 "extras": {"layer1.thickness_m": (0.001, 0.0015)}}
    return FamilyCoverage.model_validate({**fields, **update})


def test_a_fixed_family_member_outside_the_trained_extras_or_total_depth_is_refused() -> None:
    """3a agy 新-04（第二輪未驗）：固定面放家族成員時，修前只核棉厚、空腔與「棉＋空腔」：板厚 5 cm（訓練只到 1.5 mm）照收；
    板 1.2 mm＋棉 10 cm＋空腔 10 cm 合計 0.2012 m 超過訓練上限 0.2 m（棉＋空腔剛好 0.2）也照收。兩種都要點名拒收。"""
    plate = {"kind": "plate", "thickness_m": 0.05}
    wool, air = {"kind": "porous", "thickness_m": 0.1}, {"kind": "air", "thickness_m": 0.1}
    assert _preset_problems("vpr_thick_plate", [plate, wool, air], _seen(), 0.001)
    assert _preset_problems("vpr_deep", [{**plate, "thickness_m": 0.0012}, wool, air], _seen(), 0.001)
    assert _preset_problems("vpr_inside", [{**plate, "thickness_m": 0.0012}, wool, {**air, "thickness_m": 0.05}], _seen(),
                            0.001) == []
