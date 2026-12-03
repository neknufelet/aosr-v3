"""可最佳化材料前面可以疊板，板的參數可以給程式調（#1564 第 2 支）。

材料庫的可最佳化材料多兩格：``front``（棉前面的層，從房間側起：布、薄板、開縫板、圓孔板、微孔板）與
``front_variables``（前面那幾層哪一格給程式調：板厚、縫寬、縫距、孔徑、孔距；每格下限都要大於 0、不准到零）。
接成搜尋家族時，列了的格子變成家族的其他可調參數（第 1 支的 ``FamilySettings.extra``），不調的層的深度記在
``fixed_depth_m``；沒填這兩格的材料存檔、家族與指紋一個位元都不動。

數字全部自編（1 mm 鋼板、12 mm 開縫板），不是任何真房間或文獻的值。
"""
from __future__ import annotations

import copy
from typing import cast

import pytest
from pydantic import TypeAdapter, ValidationError

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import material_gradient as search
from aosr.materials import library, search_library
from aosr.materials.construction_models import BoardLayer, SlottedLayer

Doc = dict[str, object]
_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
ID = "plate_wool"

_PLATE: Doc = {"kind": "board", "surface_mass_kg_m2": 7.85, "resistance_pa_s_m": 0.0, "thickness_m": 0.001}
_SLOT: Doc = {"kind": "slotted", "thickness_m": 0.012, "slot_width_m": 0.005, "slot_spacing_m": 0.03}
_PLATE_THICKNESS: Doc = {"layer": 0, "field": "thickness_m", "range": [0.0005, 0.003], "choices": [0.0005, 0.001, 0.002, 0.003],
                         "initial": 0.001}


def _entry(**changes: object) -> Doc:
    """1 mm 鋼板＋5 cm 棉（5／7.5／10 cm）＋空腔 0～10 cm（初值 5 cm），鋼板板厚給程式調 0.5～3 mm。"""
    entry: Doc = {
        "kind": "optimizable", "id": ID, "label": "鋼板加棉（自編）", "provenance": "model", "source": "考卷自編",
        "front": [copy.deepcopy(_PLATE)], "front_variables": [copy.deepcopy(_PLATE_THICKNESS)],
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.05},
        "max_total_depth_m": 0.2}
    entry.update(changes)
    return entry


def _slot_entry(variables: list[Doc]) -> Doc:
    return _entry(id="slot_wool", label="開縫板加棉（自編）", front=[copy.deepcopy(_SLOT)], front_variables=variables)


def _load(doc: Doc) -> library.OptimizableEntry:
    entry = _ENTRY.validate_python(doc)
    assert isinstance(entry, library.OptimizableEntry)
    return entry


def _refusal(doc: Doc) -> str:
    with pytest.raises(ValidationError) as caught:
        _ENTRY.validate_python(doc)
    return str(caught.value)


def _materials(*entries: library.OptimizableEntry) -> search_library.SearchMaterials:
    presets = load_construction_presets(config_path("construction_presets.toml"))
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    return search_library.with_user_materials(settings, presets, entries)


def test_entry_without_front_layers_dumps_exactly_as_before() -> None:
    """沒填前面的層：存出來不多任何一格（舊材料庫、快照、指紋逐位不變靠這個）。"""
    doc = _entry()
    del doc["front"], doc["front_variables"]
    dumped = _load(doc).model_dump(mode="json")
    assert "front" not in dumped and "front_variables" not in dumped


def test_plate_in_front_loads_and_counts_its_depth() -> None:
    entry = _load(_entry())
    assert isinstance(entry.front[0], BoardLayer)
    low, high = entry.depth_bounds()
    assert low == pytest.approx(0.0005 + 0.05 + 0.0)
    assert high == pytest.approx(0.003 + 0.1 + 0.1)
    assembly = library.template_assembly(entry)
    assert [layer.kind for layer in assembly.layers] == ["board", "porous", "air"]
    assert _load(cast(Doc, entry.model_dump(mode="json"))) == entry


@pytest.mark.parametrize("low", [0.0, -0.001])
def test_a_front_variable_cannot_reach_zero(low: float) -> None:
    variable = _PLATE_THICKNESS | {"range": [low, 0.003], "choices": None}
    assert "0 < 下限" in _refusal(_entry(front_variables=[variable]))


@pytest.mark.parametrize(("changes", "message"), [
    ({"front": [{"kind": "porous", "thickness_m": 0.02, "flow_resistivity_pa_s_m2": 9000.0, "material_class": "fibrous"}],
      "front_variables": []}, "前面第 1 層是棉"),
    ({"front": [{"kind": "air", "thickness_m": 0.02}], "front_variables": []}, "前面第 1 層是空氣"),
    ({"front_variables": [_PLATE_THICKNESS | {"layer": 1}]}, "前面第 2 層的 thickness_m不存在"),
    ({"front_variables": [_PLATE_THICKNESS | {"field": "surface_mass_kg_m2", "range": [4.0, 20.0], "choices": None,
                                              "initial": 7.85}]}, "能給程式調的只有"),
    ({"front_variables": [_PLATE_THICKNESS | {"initial": 0.002}]}, "要等於這個變數的初值"),
    ({"front_variables": [_PLATE_THICKNESS, _PLATE_THICKNESS]}, "列了兩次"),
    ({"front": [_PLATE | {"thickness_m": None}], "front_variables": []}, "薄板要寫板厚"),
    ({"front": [{key: value for key, value in _SLOT.items() if key != "slot_spacing_m"} | {"open_area": 0.15}],
      "front_variables": [{"layer": 0, "field": "slot_spacing_m", "range": [0.02, 0.05], "initial": 0.03}]}, "沒寫值"),
])
def test_every_front_refusal(changes: Doc, message: str) -> None:
    assert message in _refusal(_entry(**changes))


def test_slot_ranges_must_be_buildable_at_every_corner() -> None:
    """縫寬可以調到 2.5 cm、縫距可以調到 2 cm：那個角縫比縫距寬，做不出來，存不進來。"""
    width = {"layer": 0, "field": "slot_width_m", "range": [0.003, 0.025], "initial": 0.005}
    spacing = {"layer": 0, "field": "slot_spacing_m", "range": [0.02, 0.05], "initial": 0.03}
    assert "在範圍的角上不合法" in _refusal(_slot_entry([width, spacing]))
    entry = _load(_slot_entry([width | {"range": [0.003, 0.01]}, spacing]))
    assert isinstance(entry.front[0], SlottedLayer)


def test_only_front_variables_adjustable_is_enough() -> None:
    """棉厚不調、沒有空腔，只有前面的板厚能調：還是可最佳化材料。"""
    entry = _load(_entry(porous_thickness={"adjustable": False, "range_m": [0.05, 0.05], "initial_m": 0.05}, cavity=None))
    assert entry.front_variables
    message = _refusal(_entry(porous_thickness={"adjustable": False, "range_m": [0.05, 0.05], "initial_m": 0.05},
                              cavity=None, front_variables=[]))
    assert "至少要有一格能調" in message


def test_material_cap_counts_the_initial_plate() -> None:
    assert "初值總深" in _refusal(_entry(max_total_depth_m=0.1005))
    assert _load(_entry(max_total_depth_m=0.101)).max_total_depth_m == 0.101


def test_front_variables_become_family_extras() -> None:
    """接成家族：前面第 0 層的板厚＝樣板第 1 層的板厚；板厚調了，不調的層深度是 0。"""
    materials = _materials(_load(_entry()))
    family = next(item for item in materials.settings.family if item.id == ID)
    assert [(item.layer, item.field, item.range_m, item.choices_m, item.initial_m) for item in family.extra] == [
        (1, "thickness_m", (0.0005, 0.003), (0.0005, 0.001, 0.002, 0.003), 0.001)]
    assert family.fixed_depth_m == 0.0
    preset = next(item for item in materials.presets if item.id == ID)
    assert cast(dict[str, list[Doc]], preset.material)["layers"][0]["kind"] == "board"


def test_untuned_slot_depth_is_fixed_depth() -> None:
    """開縫板只調縫寬、縫距，板厚不調：那 12 mm 記成家族的固定深度。"""
    width = {"layer": 0, "field": "slot_width_m", "range": [0.003, 0.01], "initial": 0.005}
    spacing = {"layer": 0, "field": "slot_spacing_m", "range": [0.02, 0.05], "initial": 0.03}
    materials = _materials(_load(_slot_entry([width, spacing])))
    family = next(item for item in materials.settings.family if item.id == "slot_wool")
    assert family.fixed_depth_m == 0.012
    assert [item.field for item in family.extra] == ["slot_width_m", "slot_spacing_m"]


def test_old_user_entry_family_is_unchanged() -> None:
    doc = _entry()
    del doc["front"], doc["front_variables"]
    materials = _materials(_load(doc))
    family = next(item for item in materials.settings.family if item.id == ID)
    assert family.extra == () and family.fixed_depth_m == 0.0
    assert "extra" not in family.model_dump(mode="json") and "fixed_depth_m" not in family.model_dump(mode="json")


def test_search_designs_from_the_library_family_tune_the_plate() -> None:
    """材料庫那一筆一路到搜尋設計：變數是棉厚、空腔、第 1 層板厚，板厚下限 0.5 mm。"""
    materials = _materials(_load(_entry()))
    designs = search.wall_designs_from_presets((ID, None, None, None, None, None), materials.settings, materials.presets)
    design = designs[0]
    assert design.variables == ("layer2.thickness_m", "layer3.thickness_m", "layer1.thickness_m")
    assert design.lower == (0.05, 0.0, 0.0005) and design.upper == (0.1, 0.1, 0.003)
    assert search.baseline_theta(designs).tolist() == [0.05, 0.05, 0.001]


def test_surrogate_samples_the_plate_inside_its_range_and_records_it() -> None:
    """替身抽樣：這一族每一片都帶板厚、都在 0.5～3 mm 裡、棉＋空腔＋板不超過上限；板厚取上限的角點有抽到；
    訓練說明記下板厚範圍，開跑時板厚範圍比訓練過的寬就點名。"""
    from aosr.gradient.surrogate_coverage import Coverage, FamilyCoverage, _problems, coverage_for
    from tests.engine.test_surrogate_training import _user_sets

    sets, materials = _user_sets(_load(_entry()))
    every = sets.training_sets() + sets.holdout_sets()
    faces = [face for item in every for face in item.faces if face.family == ID]
    assert faces and all(face.extras is not None and 0.0005 <= face.extras[0] <= 0.003 for face in faces)
    assert any(face.extras == (0.003,) for face in faces) and any(face.extras == (0.0005,) for face in faces)
    for face in faces:
        assert face.thickness_m is not None and face.cavity_m is not None
        assert face.thickness_m + face.cavity_m + cast(tuple[float, ...], face.extras)[0] <= 0.2
    for item in every:
        sets.materials(item)  # 產品的盒界與總深度檢查（含板厚）再核一次
    coverage = coverage_for(materials)
    assert isinstance(coverage, Coverage)
    row = next(item for item in coverage.families if item.id == ID)
    assert row.extras == {"layer1.thickness_m": (0.0005, 0.003)}
    wider = row.model_copy(update={"extras": {"layer1.thickness_m": (0.0005, 0.004)}})
    narrower = row.model_copy(update={"extras": None})
    assert any("超出訓練過" in problem for problem in _problems([wider], [row], 0.0))
    assert any("沒訓練過" in problem for problem in _problems([row], [narrower], 0.0))
    assert isinstance(row, FamilyCoverage)


def test_surrogate_document_accepts_a_family_with_an_untuned_plate() -> None:
    """開縫板只調縫寬縫距、板厚不調（家族有固定深度）：建替身寫訓練說明不准拒收（盒界記的是家族的總深度上限）。"""
    from aosr.gradient.surrogate_coverage import coverage_for
    from tests.engine.test_surrogate_training import _user_sets

    width = {"layer": 0, "field": "slot_width_m", "range": [0.003, 0.01], "initial": 0.005}
    spacing = {"layer": 0, "field": "slot_spacing_m", "range": [0.02, 0.05], "initial": 0.03}
    sets, materials = _user_sets(_load(_slot_entry([width, spacing])))
    training, holdout = sets.training_sets(), sets.holdout_sets()
    document = sets.document(training, holdout, coverage_for(materials))
    assert document
    for item in training + holdout:
        sets.materials(item)


def test_a_stack_exactly_at_its_cap_is_feasible_in_the_search() -> None:
    """2.5 cm 棉（不調）＋1.8 cm 圓孔板（板厚不調、孔徑調）、沒寫上限：材料自己的排法剛好 4.3 cm，
    搜尋要認得它放得下（直接相減 0.043 − 0.018 會少一個捨入，把它判成放不下）。"""
    perforated = {"kind": "perforated", "thickness_m": 0.018, "hole_diameter_m": 0.006, "hole_spacing_m": 0.03,
                  "hole_pattern": "square"}
    hole = {"layer": 0, "field": "hole_diameter_m", "range": [0.003, 0.01], "initial": 0.006}
    entry = _load(_entry(front=[perforated], front_variables=[hole], cavity=None, max_total_depth_m=None,
                         porous={"kind": "porous", "thickness_m": 0.025, "flow_resistivity_pa_s_m2": 19100.0,
                                 "material_class": "fibrous"},
                         porous_thickness={"adjustable": False, "range_m": [0.025, 0.025], "initial_m": 0.025}))
    materials = _materials(entry)
    designs = search.wall_designs_from_presets((ID, None, None, None, None, None), materials.settings, materials.presets)
    theta = search.baseline_theta(designs)
    assert search.is_feasible(theta, designs)
    assert search.snap_to_specs(theta, designs).theta.tolist() == theta.tolist()


def test_surrogate_samples_the_plate_up_to_the_edge_that_fits() -> None:
    """最薄棉加最厚的板放不下時，板退到剛好塞滿的那一格（不是一路退到下限），那一條邊替身也要見過。"""
    from tests.engine.test_surrogate_training import _user_sets

    sets, _ = _user_sets(_load(_entry(cavity=None, max_total_depth_m=0.0512,
                                      porous_thickness={"adjustable": False, "range_m": [0.05, 0.05], "initial_m": 0.05})))
    plates = {cast(tuple[float, ...], face.extras)[0] for item in sets.training_sets() + sets.holdout_sets()
              for face in item.faces if face.family == ID}
    assert max(plates) == pytest.approx(0.0012, abs=1e-12) and max(plates) + 0.05 <= 0.0512
