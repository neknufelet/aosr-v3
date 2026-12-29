"""#1243：e0cda0de 上錄製的舊三種條目基準；數字與材料均為考卷自編。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from starlette.applications import Starlette
from starlette.testclient import TestClient

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient.surrogate_coverage import family_coverage
from aosr.gui.gradient_plan import GradientRequest, plan_search
from aosr.gui.material_editor import material_routes, user_library_path
from aosr.gui.material_surfaces import placement
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_modes import Origin, zone_material
from aosr.materials import library, search_library
from aosr.materials.construction_models import Assembly, ConstantImpedance, MountedOnWall
from aosr.reporting.scheme import Scheme

from tests.engine._construction_preset_answers import FITTED_VPR_IDS, NEW_ROWS
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._material_gradient_legacy import before_150mm_settings
from tests.engine._start_designs import start_designs
from tests.engine._zone_symmetry_room import NAME, symmetry_document
from tests.engine.test_gui_app import _app

ANSWER = Path(__file__).parent / "data" / "material_construction_baseline.json"


def legacy_entries() -> tuple[library.LibraryEntry, ...]:
    """剛背、空氣背、固定阻抗、兩種實測表、兩種家族與可調 VPR。"""
    common: dict[str, object] = {"provenance": "model", "source": "考卷自編，非實物"}
    wool = {"kind": "porous", "thickness_m": 0.04, "flow_resistivity_pa_s_m2": 17000.0, "material_class": "fibrous"}
    docs: list[dict[str, object]] = []
    for backing in ("rigid", "air"):
        docs.append(common | {"kind": "fixed", "id": f"pin_{backing}", "label": f"自編層 {backing}",
                              "material": {"kind": "assembly", "layers": [wool, {"kind": "air", "thickness_m": 0.06}],
                                           "backing": backing}})
    docs.append(common | {"kind": "fixed", "id": "pin_impedance", "label": "自編阻抗",
                          "material": {"kind": "constant_impedance", "impedance_pa_s_m": 4321.0}})
    for imaginary in (False, True):
        points = [{"frequency_hz": f, "real_pa_s_m": r, **({"imag_pa_s_m": -125.0} if imaginary else {})}
                  for f, r in ((110.0, 830.0), (440.0, 610.0))]
        docs.append(common | {"kind": "fixed", "id": f"pin_table_{str(imaginary).lower()}", "label": f"自編表 {imaginary}",
                              "material": {"kind": "measured_impedance", "points": points, "source_and_conditions": "自編",
                                           "base_assembly": {"kind": "assembly", "layers": [wool], "backing": "rigid"}}})
    for cavity in (False, True):
        docs.append(common | {"kind": "optimizable", "id": f"pin_family_{str(cavity).lower()}", "label": f"自編家族 {cavity}",
                              "porous": wool, "porous_thickness": {"adjustable": True, "range_m": [0.02, 0.08],
                              "choices_m": [0.02, 0.04, 0.08], "initial_m": 0.04},
                              "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.03} if cavity else None})
    docs.append(common | {"kind": "tunable_layers", "id": "pin_vpr", "label": "自編可調板", "structure": "vpr",
                          "layers": [{"kind": "board", "surface_mass_kg_m2": 9.0, "resistance_pa_s_m": 0.0},
                                     wool | {"frame_compression_modulus_pa": 51000.0, "frame_loss_factor": 0.12}],
                          "plate_density_kg_m3": 7500.0,
                          "variables": [{"layer": 0, "field": "surface_mass_kg_m2", "range": [6.0, 12.0], "initial": 9.0}]})
    adapter: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
    return tuple(adapter.validate_python(doc) for doc in docs)


def _warm_start_off(settings: MaterialGradientSettings) -> MaterialGradientSettings:
    return settings.model_copy(update={"descent": settings.descent.model_copy(update={"warm_start": False})})


def artifacts(directory: Path) -> dict[str, object]:
    entries = legacy_entries()
    user_library_path(directory).write_text(library.dump_user_library(entries), encoding="utf-8")
    presets = load_construction_presets(config_path("construction_presets.toml"))
    # 這份答案錄在 #2162 多 150 mm 合法厚度之前，指紋與涵蓋照沒有那一格的設定比。
    settings = before_150mm_settings(load_material_gradient_settings(config_path("material_gradient.toml")))
    # #1564 第 3 支起可調 VPR 也接成搜尋家族（它自己的考卷在 test_vpr_search_family）；這份答案錄在那之前、守的是舊三種條目，
    # 所以接家族、快照、涵蓋、指紋這幾樣拿掉它再比，其餘（清單、擺放、標語）照舊含它。
    joined = search_library.with_user_materials(
        settings, presets, tuple(entry for entry in entries if not isinstance(entry, library.TunableLayersEntry)))
    fixed = tuple(entry for entry in entries if isinstance(entry, library.FixedEntry))
    targets = [f"fixed:{entry.id}" for entry in fixed]
    base = ConstantImpedance(impedance_pa_s_m=7654.0)
    with TestClient(Starlette(routes=material_routes(directory))) as client:
        listing = client.get("/api/materials").json()
    return {
        "snapshot_family_sha256": hashlib.sha256(search_library.snapshot_bytes(joined.entries)).hexdigest(),
        "snapshot_fixed_sha256": hashlib.sha256(search_library.snapshot_bytes(joined.entries, fixed)).hexdigest(),
        "coverage": [row.model_dump(mode="json") for row in family_coverage(joined.settings, joined.presets)],
        # #1050：這份答案錄在搜尋設定加 descent.warm_start 之前；暖啟動關著的指紋跟那時逐位相同，所以這裡比關著的，
        # 開著會讓指紋變（由 test_material_gradient_warm_start 守）。
        "fingerprint": _warm_start_off(joined.settings).fingerprint,
        "candidates": [row.model_dump(mode="json") for row in search_library.fixed_candidates(targets, presets, fixed)],
        "listing": listing,
        "zones": {entry.id: {"material": change.material.model_dump(mode="json"), "note": change.note,
                               "same_as_original": change.same_as_original}
                  for entry in fixed for change in [zone_material(base, Origin(base, "current"), entry)]},
        "placement": {entry.id: placement(entry).to_json() for entry in entries},
        "basis": {entry.id: library.impedance_basis(entry) for entry in entries},
    }


def test_legacy_materials_match_pre_construction_main(tmp_path: Path) -> None:
    expected = json.loads(ANSWER.read_text(encoding="utf-8"))
    actual = artifacts(tmp_path)
    # #1323 只在內建清單裡多了文獻硬面那幾行（門、窗、木地板…）；拿掉它們，其餘每一行仍逐值相同、順序不變。
    listing = actual.pop("listing")
    catalog = {entry.id for entry in library.catalog_entries()}
    assert isinstance(listing, dict) and isinstance(listing["materials"], list)
    listing["materials"] = [row for row in listing["materials"] if row["entry"]["id"] not in catalog | set(FITTED_VPR_IDS)]
    # #2162 三個內建玻璃棉家族多 150 mm 一格合法厚度：剛好這三族有，拿掉那一格，其餘逐鍵逐值照舊比。
    thicknesses = {row["entry"]["id"]: row["entry"]["porous_thickness"]["choices_m"] for row in listing["materials"]
                   if row["entry"]["id"] in {"glass_wool_48k", "glass_wool_24k", "glass_wool_96k"}}
    assert list(thicknesses.values()) == [[0.05, 0.1, 0.15, 0.2]] * 3
    for choices in thicknesses.values():
        choices.remove(0.15)
    # 舊材料條目（每一列的 entry）逐鍵逐值比對，多一鍵少一鍵都紅（#1247-h）；清單回覆的其他部分（材料表單、
    # 種類標籤、列的版本與擺放分類、參考用途提示…）之後會一直長新格子（例：#1535 的板厚），只要求舊的每一格
    # 都在、值不變，新格子不擋（#1523 跟 #1535 交會才紅過一次）。
    old_listing = expected.pop("listing")
    assert [row["entry"] for row in listing["materials"]] == [row["entry"] for row in old_listing["materials"]]
    assert_old_fields(listing, old_listing)
    assert actual == expected


# 以代號為鍵的標籤表（#1523 交會修補複查留下）：多一個代號（新條目種類、新來源、新分組）不是長新格子，是舊的那一份變了，
# 鍵要剛好等於錄的加上這裡點名的新成員；點名之外再多一個就紅。材料表單的欄位照舊可長（例：#1535 的板厚）。
CODE_TABLES: dict[str, frozenset[str]] = {
    "entry_kind_labels": frozenset({"construction"}),  # #1243／#1247 新條目「構造」
    "provenance_labels": frozenset(),
    "surface_groups": frozenset(),
    "surface_group_short": frozenset(),
}


def assert_old_fields(actual: object, expected: object) -> None:
    """舊的每一格都在、值逐位相同；多出來的鍵不管。清單長度要一樣（列不准多也不准少）。
    錄的是空表（``{}``，例如自由填的欄位沒有選項）就要原樣是空表，不然迴圈不跑、什麼都放行（#1523 交會修補複查留下）。"""
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        if not expected:
            assert actual == {}, actual
        for key, value in expected.items():
            assert key in actual, key
            if key in CODE_TABLES:
                assert isinstance(value, dict) and isinstance(actual[key], dict), key
                assert set(actual[key]) == set(value) | CODE_TABLES[key], (key, sorted(actual[key]))
            assert_old_fields(actual[key], value)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_old_fields(left, right)
    else:
        assert actual == expected


def test_old_fields_refuse_options_on_a_field_that_had_none() -> None:
    """抓答案檔裡空的 ``{}``（自由填的欄位沒有選項，約 30 格 ``material_form.*.fields.*.options``）：比對的迴圈不跑，
    那一格長出選項也照過（#1523 交會修補複查留下）。空表要原樣是空表。"""
    with pytest.raises(AssertionError):
        assert_old_fields({"options": {"fibrous": "纖維類"}}, {"options": {}})
    assert_old_fields({"options": {}, "unit": "m"}, {"options": {}})


def test_old_fields_refuse_a_new_code_in_a_code_keyed_table() -> None:
    """抓 ``provenance_labels`` 這種以代號為鍵的表多一個代號照過（上一版多出來的鍵一律不管，#1523 交會修補複查留下）；
    點名過的新成員（``entry_kind_labels`` 的構造）照收。"""
    with pytest.raises(AssertionError):
        assert_old_fields({"provenance_labels": {"model": "模型", "guess": "猜的"}}, {"provenance_labels": {"model": "模型"}})
    assert_old_fields({"entry_kind_labels": {"fixed": "固定材料", "construction": "構造"}},
                      {"entry_kind_labels": {"fixed": "固定材料"}})


def test_fitted_vpr_library_rows_apply_as_fixed_materials(tmp_path: Path) -> None:
    with TestClient(Starlette(routes=material_routes(tmp_path))) as client:
        response = client.get("/api/materials")
    assert response.status_code == 200
    rows = {row["entry"]["id"]: row["entry"] for row in response.json()["materials"]}
    wall = ConstantImpedance(impedance_pa_s_m=7654.)
    for key in FITTED_VPR_IDS:
        entry = library.FixedEntry.model_validate(rows[key])
        assert isinstance(entry.material, Assembly)
        applied = zone_material(wall, Origin(wall, "current"), entry, "x0")
        assert isinstance(applied.material, MountedOnWall)
        assert applied.material.layers == entry.material.layers and applied.material.wall == wall


def test_whole_wall_fitted_vpr_backs_only_the_searchable_front_layers(tmp_path: Path) -> None:
    """自編房間前牆由輸入頁設原牆，再交給程式挑玻璃棉或不貼。只建候選配置。"""
    from aosr.gradient.boundary import named_materials
    from aosr.gradient.material_gradient import baseline_theta, design_names
    from aosr.gradient.start_config import presets_table, scene_wall_materials
    from aosr.gradient.surface_design import design_template_material
    from aosr.gradient.template_rounds import TemplateContext, swap

    key, = FITTED_VPR_IDS
    expected = Assembly.model_validate({"kind": "assembly", "backing": "rigid", "layers": NEW_ROWS[key][1]})
    with _app(tmp_path) as client:
        edited = client.post("/api/input-edit", json={"scheme": symmetry_document(), "action": "wall_preset",
                                                      "wall": "x0", "value": key})
        assert edited.status_code == 200, edited.text
        document = edited.json()["scheme"]
        original = client.post("/api/zone-material", json={"scheme": document, "wall": "x0", "zone": "whole_wall",
                                                            "choice": "original"})
        assert original.status_code == 200, original.text
        document["scene"]["surface_zones_by_wall"]["x0"][0]["material"] = original.json()["material"]

    scheme = Scheme.model_validate(document)
    choice = {"mode": "search", "allowed": ["glass_wool_48k", "none"]}
    design = DesignSettings.model_validate({"schema_version": "aosr.zone_design.v1", "scheme_id": NAME,
                                            "zones": {"x0": {"whole_wall": choice}}})
    settings = load_material_gradient_settings(config_path("material_gradient.toml"))
    table = presets_table()
    plan = plan_search(scheme, design, GradientRequest(), settings)
    start, allowed = start_designs(scheme, settings, table, plan.presets, mount=plan.request.mount, fixed=plan.fixed_surfaces,
                                   caps=plan.max_depths, allowed=plan.allowed, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    front = next(item for item in start if item.surface_id == "x0")
    assert allowed["x0"] == ("glass_wool_48k", "none") and front.family_id == "glass_wool_48k"
    mounted = design_template_material(front)
    assert isinstance(mounted, MountedOnWall) and mounted.wall == expected
    assert [layer.kind for layer in mounted.layers] == ["porous", "air"]
    assert design_names(start) == ("x0.layer1.thickness_m", "x0.layer2.thickness_m")

    walls = scene_wall_materials(scheme, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    context = TemplateContext(settings, table, named_materials(walls),
                              lambda _: pytest.fail("建立候選配置不應計分"), mount=plan.request.mount,
                              fixed_surfaces=plan.fixed_surfaces, allowed=allowed)
    bare, _ = swap(start, baseline_theta(start), "x0", "none", context)
    kept = next(item for item in bare if item.surface_id == "x0")
    assert kept.material is None and kept.kept_material == expected and design_names(bare) == ()

def test_wall_porous_bytes_match_main() -> None:
    base = ConstantImpedance(impedance_pa_s_m=7654.0)
    entry = next(item for item in legacy_entries() if item.id == "pin_rigid")
    change = zone_material(base, Origin(base, "current"), entry, "yL")
    actual = {"material": change.material.model_dump(mode="json"), "note": change.note, "same_as_original": change.same_as_original}
    assert json.dumps(actual, ensure_ascii=False, separators=(",", ":")).encode() == ANSWER.with_name("zone_porous_main.json").read_bytes()


def test_legacy_door_and_ceiling_replace_the_zone() -> None:
    base = ConstantImpedance(impedance_pa_s_m=7654.0)
    for identifier, wall, face in (("pin_air", "yL", "牆面"), ("pin_rigid", "ceiling", "天花")):
        entry = next(item for item in legacy_entries() if item.id == identifier)
        if wall == "ceiling":
            entry = entry.model_copy(update={"id": "exam_ceiling"})
        change = zone_material(base, Origin(base, "original_scheme"), entry, wall)
        assert change.material == library.fixed_surface(entry)
        assert change.note == f"記成選上去的「{entry.label}」，整塊構造直接取代這一區的{face}。"
        assert change.same_as_original is False
