"""Astra 補審第十二批 #1100（#2）：替身格子代號不算材料（同一份切法換材料共用一份替身），可是替身是照建模那一刻的原牆訓練的。
只改方案原牆（內建家族、沒有固定材料候選、物理版本相同）開跑不重驗：Astra 重現七面片、原牆 1e7 換成一片 0.1，
完整解最大差 2.856 dB（尺 0.224 dB）。修：開跑與網頁預覽拿這一次方案的原牆，跟替身訓練說明裡「全部原牆」那一組逐片比，
換過就照「替身沒用這些材料訓練過，要重建」拒收、點名哪幾片。沒有訓練說明、讀不懂、或沒有全部原牆那一組（不是這條路建的）
照舊放行（舊替身不猜）。
審查補：原牆沒換、只換了固定區貼的構造（固定在方案材料的片開跑每一步都放存的那一份），跟訓練說明的「方案存檔」比，換過也要重建。"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

import numpy as np

from aosr.config.material_gradient import MOUNT_ON_WALL, SCHEME_MATERIAL, MaterialGradientSettings
from aosr.gradient import run
from aosr.gradient.endpoint import materials_from_surfaces
from aosr.gradient.surrogate_files import TRAINING_FILE
from aosr.gradient.surrogate_coverage import (
    COVERAGE_VERSION, Coverage, FamilyCoverage, SurrogateNotTrainedOn, changed_held_walls, changed_original_walls,
    check_original_walls, coverage_for, held_walls, kept_problems, original_walls_of, scheme_original_walls, scheme_saved_walls,
    template_sha256,
)
from aosr.materials.construction_models import Assembly, ConstantImpedance, MountedOnWall, SurfaceMaterial
from aosr.materials.search_library import LibraryPreset, PresetMaterial, SearchMaterials
from aosr.reporting.scheme import Scheme
from tests.engine._directivity import DIRECTIVITY
from tests.engine._furniture_cases import CAPABILITIES
from tests.engine._material_gradient_zones_case import scheme
from tests.engine.test_surrogate_training import SEARCH, _mounted_scheme, _sets


def _trained(tmp_path: Path, case: Scheme) -> Path:
    """照 ``case`` 建模那一刻寫的訓練說明（v1，跟建替身同一支 ``TrainingSets.document``）。"""
    sets = _sets(case)
    path = tmp_path / "training.json"
    path.write_text(json.dumps(sets.document(sets.training_sets(), sets.holdout_sets())), encoding="utf-8")
    return path


def _originals(case: Scheme) -> dict[str, SurfaceMaterial]:
    return scheme_original_walls(case, capabilities=CAPABILITIES, directivity=DIRECTIVITY)


def _saved(case: Scheme) -> dict[str, SurfaceMaterial | MountedOnWall]:
    return scheme_saved_walls(case, capabilities=CAPABILITIES, directivity=DIRECTIVITY)


RIGHT = "x0@right"
OTHER = (0.08, 0.02)  # 固定區換成同家族另一組厚度與空腔（棉厚、空腔，公尺）


def _with_wall(case: Scheme, wall: str, impedance: float) -> Scheme:
    """``wall`` 那面整面（每一區）的原牆換成固定阻抗。"""
    document = case.model_dump(mode="json")
    material = ConstantImpedance(impedance_pa_s_m=impedance).model_dump(mode="json")
    zones = (document["scene"].get("surface_zones_by_wall") or {}).get(wall)
    if zones:
        for zone in zones:
            zone["material"] = material
    else:
        document["scene"]["materials"][wall] = material
    return Scheme.model_validate(document)


def test_start_refuses_a_surrogate_trained_on_other_original_walls(tmp_path: Path) -> None:
    """抓只換原牆還沿用舊替身：同一份方案照收；天花原牆換成另一個阻抗就拒收、點名天花；換回來又照收。"""
    base = scheme()
    path = _trained(tmp_path, base)
    check_original_walls(path, _originals(base))
    changed = _with_wall(base, "ceiling", 1.0e7)
    found = changed_original_walls(path, _originals(changed))
    assert found and all(name.partition("@")[0] == "ceiling" for name in found), found
    with pytest.raises(SurrogateNotTrainedOn, match="原牆換過") as refused:
        check_original_walls(path, _originals(changed))
    assert "要重建" in str(refused.value) and found[0] in str(refused.value)


def test_a_mounted_construction_on_the_same_wall_is_not_a_new_original_wall(tmp_path: Path) -> None:
    """抓把「原牆上貼了一組構造」當成換了原牆（存檔那一份跟原牆不同時建模本來就會訓練那一份）：貼在原牆上的構造照它記的原牆比。"""
    base = scheme()
    path = _trained(tmp_path, base)
    assert changed_original_walls(path, _originals(_mounted_scheme())) == ()


def test_old_or_unreadable_training_notes_keep_the_old_behaviour(tmp_path: Path) -> None:
    """沒有訓練說明、讀不懂、或沒有全部原牆那一組：不猜，照舊放行（之後的閘門照舊各自核）。"""
    changed = _originals(_with_wall(scheme(), "ceiling", 1.0e7))
    assert changed_original_walls(tmp_path / "missing.json", changed) == ()
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert changed_original_walls(broken, changed) == ()
    path = _trained(tmp_path, scheme())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["training"] = [entry for entry in document["training"]
                            if any(face.get("kind") != "original" for face in entry["faces"].values())]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert changed_original_walls(path, changed) == ()


def _slot_with_training(data_dir: Path, snapshot: Scheme, trained_on: Scheme) -> Path:
    """格子裡放三件（模型與說明檔內容不讀；收據的評分依據照現在的設定寫）跟照 ``trained_on`` 寫的訓練說明。"""
    from aosr.gradient.surrogate_files import TRAINING_FILE
    from aosr.gui.surrogate_slots import surrogate_path
    from aosr.physics.fem_reduced_receipt import receipt_path
    from aosr.physics.fem_reduced_store import manifest_path
    from tests.engine.test_surrogate_purpose_gate import receipt_text

    path = surrogate_path(data_dir, snapshot)
    path.parent.mkdir(parents=True)
    for part in (path, manifest_path(path)):
        part.write_text("x", encoding="utf-8")
    receipt_path(path).write_text(receipt_text(snapshot.purpose), encoding="utf-8")
    _trained(path.parent, trained_on).rename(path.parent / TRAINING_FILE)
    return path


def test_web_preview_and_start_say_rebuild_when_only_the_original_walls_changed(tmp_path: Path) -> None:
    """抓網頁只核家族與固定材料、原牆換了照說「替身在、可以開」：預覽照「要重建」講、按開跑也不開（同一支核原牆）。"""
    from aosr.gui.gradient_jobs import NeedsSurrogate
    from aosr.gui.gradient_plan import GradientRequest
    from tests.engine.test_gui_gradient_jobs import FakeLauncher
    from aosr.gui.zone_design import DesignSettings, ZoneDesign, write_design
    from tests.engine.test_gui_surrogate_builds import NAME, _data, _managers

    base = scheme()
    data_dir = _data(tmp_path, base)
    jobs, _ = _managers(data_dir, FakeLauncher())
    _slot_with_training(data_dir, jobs.inputs(NAME)[1], base)

    def surrogate() -> dict[str, object]:
        found = jobs.preview(NAME, GradientRequest())["surrogate"]  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        assert isinstance(found, dict)
        return found

    assert surrogate()["found"] is True
    (data_dir / "schemes" / f"{NAME}.json").write_text(_with_wall(base, "ceiling", 1.0e7).model_dump_json(), encoding="utf-8")
    changed = surrogate()
    assert changed["found"] is False and "原牆換過" in str(changed["message"]), changed
    with pytest.raises(NeedsSurrogate, match="原牆換過"):
        jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    mounted = _mounted_scheme()
    (data_dir / "schemes" / f"{NAME}.json").write_text(mounted.model_dump_json(), encoding="utf-8")
    # 右區交給搜尋（``_data`` 的設計，沒寫准用清單＝走得到不貼）：選到不貼保留存的構造，那是 48K 家族換樣板的層、厚度與空腔
    # 在訓練盒內（替身在那一片訓練過），照收（3a 替-03 判法，協調方 12-04）
    assert surrogate()["found"] is True
    write_design(data_dir, DesignSettings(scheme_id=NAME, zones={
        "x0": {"right": ZoneDesign(mode="fixed"), "left": ZoneDesign(mode="search")}}), mounted)
    held = surrogate()
    assert held["found"] is False and "固定的片存的材料換過" in str(held["message"]), held
    with pytest.raises(NeedsSurrogate, match="固定的片存的材料換過"):
        jobs.start(NAME, GradientRequest())  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_command_line_start_refuses_a_surrogate_trained_on_other_original_walls(tmp_path: Path) -> None:
    """抓命令列開跑（網頁背景那一步、也是直接跑命令列的人走的）只核家族：原牆換過照樣拒收、講要重建。"""
    from types import SimpleNamespace
    from typing import cast

    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.gradient import cli, run
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.gradient.surrogate_files import MODEL_FILE, TRAINING_FILE
    from aosr.materials.search_library import with_user_materials
    from aosr.physics.fem_reduced import ReducedModel

    base = scheme()
    _trained(tmp_path, base).rename(tmp_path / TRAINING_FILE)
    materials = with_user_materials(load_material_gradient_settings(config_path("material_gradient.toml")),
                                    run.presets_table(), ())
    designs = cast(tuple[SurfaceDesign, ...], tuple(SimpleNamespace(surface_id=name) for name in _originals(base)))
    model = cast(ReducedModel, SimpleNamespace(frequencies_hz=(50.0,)))

    def check(case: Scheme, fixed: dict[str, str] | None = None, allowed: dict[str, tuple[str, ...]] | None = None) -> None:
        cli._check_start_materials(materials, model, case, tmp_path / MODEL_FILE, allowed or {}, designs,  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                                   fixed or {}, CAPABILITIES, DIRECTIVITY)

    check(base)
    with pytest.raises(SurrogateNotTrainedOn, match="原牆換過"):
        check(_with_wall(base, "ceiling", 1.0e7))
    check(_mounted_scheme())  # 那一片交給搜尋：存的是家族構造、在訓練盒內，選到不貼也照收（3a 替-03 判法）
    with pytest.raises(SurrogateNotTrainedOn, match="固定的片存的材料換過"):
        check(_mounted_scheme(), {RIGHT: SCHEME_MATERIAL})


def test_a_changed_construction_on_a_held_patch_needs_a_rebuild(tmp_path: Path) -> None:
    """抓原牆沒換、固定區貼的構造換了照收（替身每一步都算那一片放新的，訓練只見過舊的；審查 #1100 補）：
    固定在方案材料的那一片照訓練說明的「方案存檔」比；交給搜尋的片存什麼不管（搜尋自己換）。"""
    mounted = _mounted_scheme()
    assert RIGHT in _saved(mounted)
    path = _trained(tmp_path, mounted)
    held = {RIGHT: SCHEME_MATERIAL}
    check_original_walls(path, _originals(mounted), held_walls(_saved(mounted), held))
    other = _saved(_mounted_scheme(OTHER))
    assert changed_held_walls(path, held_walls(other, held)) == (RIGHT,)
    with pytest.raises(SurrogateNotTrainedOn, match="固定的片存的材料換過") as refused:
        check_original_walls(path, original_walls_of(other), held_walls(other, held))
    assert "要重建" in str(refused.value) and "原牆換過" not in str(refused.value)
    check_original_walls(path, original_walls_of(other), held_walls(other, {RIGHT: "glass_wool_48k_50mm_gap50"}))
    check_original_walls(path, original_walls_of(other), held_walls(other, {}))


def test_a_held_patch_is_compared_with_the_original_walls_when_nothing_was_mounted_at_build_time(tmp_path: Path) -> None:
    """建模那一刻存檔跟原牆一樣（訓練說明沒有「方案存檔」那一組）：固定區後來貼了構造，照全部原牆那一組比，也要重建。"""
    path = _trained(tmp_path, scheme())
    held = {RIGHT: SCHEME_MATERIAL}
    check_original_walls(path, _originals(scheme()), held_walls(_saved(scheme()), held))
    assert changed_held_walls(path, held_walls(_saved(_mounted_scheme()), held)) == (RIGHT,)


def _with_right(material: MountedOnWall) -> Scheme:
    """x0 右區（``RIGHT``）存成 ``material``，其餘照 ``scheme()``。"""
    document = scheme().model_dump(mode="json")
    document["scene"]["surface_zones_by_wall"]["x0"][0]["material"] = material.model_dump(mode="json")
    return Scheme.model_validate(document)


def _layers_of(preset_id: str, **thickness: float) -> MountedOnWall:
    """產品構造 ``preset_id`` 的層（``thickness`` 照層的種類換厚度，例如 ``porous=0.25``）貼在右區原牆上。"""
    from aosr.gradient import run

    material = next(preset.material for preset in run.presets_table() if preset.id == preset_id)
    layers = [{**layer, "thickness_m": thickness.get(str(layer["kind"]), layer["thickness_m"])}
              for layer in cast(list[dict[str, object]], material["layers"])]
    return MountedOnWall.model_validate({"layers": layers, "wall": _saved(scheme())[RIGHT].model_dump(mode="json")})


def _search_check(tmp_path: Path) -> Callable[[Scheme, dict[str, tuple[str, ...]]], None]:
    """照裸牆的 ``scheme()`` 建模寫的訓練說明，回一支用命令列開跑那一道（``_check_start_materials``）核方案的函式。"""
    from types import SimpleNamespace

    from aosr.config.material_gradient import load_material_gradient_settings
    from aosr.config.paths import config_path
    from aosr.gradient import cli, run
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.gradient.surrogate_files import MODEL_FILE, TRAINING_FILE
    from aosr.materials.search_library import with_user_materials
    from aosr.physics.fem_reduced import ReducedModel

    base = scheme()
    tmp_path.mkdir(parents=True, exist_ok=True)
    _trained(tmp_path, base).rename(tmp_path / TRAINING_FILE)
    materials = with_user_materials(load_material_gradient_settings(config_path("material_gradient.toml")),
                                    run.presets_table(), ())
    designs = cast(tuple[SurfaceDesign, ...], tuple(SimpleNamespace(surface_id=name) for name in _originals(base)))
    model = cast(ReducedModel, SimpleNamespace(frequencies_hz=(50.0,)))

    def check(case: Scheme, allowed: dict[str, tuple[str, ...]]) -> None:
        cli._check_start_materials(materials, model, case, tmp_path / MODEL_FILE, allowed, designs, {},  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                                   CAPABILITIES, DIRECTIVITY)
    return check


NONE_ON_RIGHT: dict[str, tuple[str, ...]] = {RIGHT: ("glass_wool_48k", "none")}


def test_an_adopted_family_construction_on_a_search_patch_is_covered_without_a_rebuild(tmp_path: Path) -> None:
    """3a 替-03（協調方 12-04 定的判法）：採用第三階段結果之後，搜尋區存的是終點匯出那種「家族換樣板的層貼在原牆上」
    （``materials_from_surfaces``，48K 棉 8 cm＋空腔 2 cm），厚度與空腔都在訓練盒內、背後原牆沒換——替身在那一片訓練過
    這個家族，選到不貼也照收，不必重建。"""
    check = _search_check(tmp_path)
    check(_mounted_scheme(OTHER), NONE_ON_RIGHT)
    check(_mounted_scheme(OTHER), {})


def _web_refusal(tmp_path: Path, case: Scheme) -> str:
    """照裸牆的 ``scheme()`` 建好格子與訓練說明，方案存成 ``case``，回網頁預覽的替身那一句（右區交給搜尋、沒寫准用清單＝走得到
    不貼，``_data`` 的設計）；照收就回空字串。"""
    from aosr.gui.gradient_plan import GradientRequest
    from tests.engine.test_gui_gradient_jobs import FakeLauncher
    from tests.engine.test_gui_surrogate_builds import NAME, _data, _managers

    base = scheme()
    data_dir = _data(tmp_path, base)
    jobs, _ = _managers(data_dir, FakeLauncher())
    _slot_with_training(data_dir, jobs.inputs(NAME)[1], base)
    (data_dir / "schemes" / f"{NAME}.json").write_text(case.model_dump_json(), encoding="utf-8")
    found = jobs.preview(NAME, GradientRequest())["surrogate"]  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    assert isinstance(found, dict)
    return "" if found["found"] is True else str(found["message"])


# 畫面上的叫法：牆名照分區頁（``wall_words``，這間的 x 起點牆是前牆）、區名照逐區表（畫的框寫它的代號）、材料照材料庫顯示名。
RIGHT_WORDS = "前牆「right」"
CODES = ("x0", "@", "glass_wool", "mpp_", "_gap")


def _plain(message: str, sentence: str) -> None:
    assert message == f"替身沒用這些材料訓練過，要重建：{sentence}", message
    assert not any(code in message for code in CODES), message


def test_a_search_patch_that_may_keep_its_saved_construction_needs_a_surrogate_trained_on_it(tmp_path: Path) -> None:
    """逐塊審主線第三步 3a 替-03：交給搜尋的片准用清單有「不貼」時，選到不貼搜尋就保留方案存的整份貼面構造（替身每一步算它），
    修前開跑只核拆掉面層後的原牆，替身照裸牆方案建、後來右區才貼上的構造沒訓練過也照收。存的構造認不出是哪一個家族
    （手填的微孔板）就要重建；拒收句上網頁，用畫面上的牆名、區名白話講，不露面片與材料代號（協調方 12-04）。
    清單沒有不貼（搜尋一定換掉存的）照舊不管（命令列那一道）。"""
    board = _with_right(_layers_of("mpp_t1mm_d0p5_gap50"))
    _plain(_web_refusal(tmp_path, board),
           f"{RIGHT_WORDS}現在貼的構造（選到不貼會保留它）認不出是材料庫哪一種可調材料（例如手填的別種板），"
           "替身沒在這一區訓練過它")
    _search_check(tmp_path / "cli")(board, {RIGHT: ("glass_wool_48k",)})


TEMPLATE_48K = "glass_wool_48k_50mm_gap50"


def _flow_table(flow: float) -> tuple[PresetMaterial, ...]:
    """產品構造清單裡 48K 換樣板的流阻換成 ``flow``（代號、層序不變），其餘照產品清單。"""
    table = []
    for preset in run.presets_table():
        material = json.loads(json.dumps(preset.material))
        if preset.id == TEMPLATE_48K:
            material["layers"][0]["flow_resistivity_pa_s_m2"] = flow
        table.append(preset.model_copy(update={"material": material}))
    return tuple(table)


def _kept_from(table: tuple[PresetMaterial, ...], preset_id: str) -> MountedOnWall:
    """構造清單 ``table`` 裡 ``preset_id`` 的層，貼在右區原牆上（照現在存的）。"""
    material = next(preset.material for preset in table if preset.id == preset_id)
    return MountedOnWall.model_validate({"layers": [dict(layer) for layer in cast(list[dict[str, object]], material["layers"])],
                                         "wall": _saved(scheme())[RIGHT].model_dump(mode="json")})


def test_a_kept_family_whose_template_changed_under_the_same_id_needs_a_rebuild(tmp_path: Path) -> None:
    """3a 替-03／替-08：替身記的是流阻 19100 的 48K 家族，之後同代號的構造改成 30000、搜尋區存的也是新版；這一區准用只有
    「不貼」（48K 不在走得到的家族裡，前面的涵蓋檢查略過它），保留構造這一條只認家族代號與訓練盒、沒比訓練時的材料內容，
    就放行了沒訓練過的新材料。要拒收、講是材料內容換過（不露代號）。"""
    old, new = _flow_table(19100.0), _flow_table(30000.0)
    path = _trained(tmp_path, scheme())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["version"] = COVERAGE_VERSION
    document["coverage"] = coverage_for(SearchMaterials(SEARCH, old, ())).model_dump(mode="json")
    path.write_text(json.dumps(document), encoding="utf-8")
    kept = {RIGHT: _kept_from(new, TEMPLATE_48K)}
    assert kept_problems(path, kept, SearchMaterials(SEARCH, new, ()), names={RIGHT: RIGHT_WORDS}) == [
        f"{RIGHT_WORDS}現在貼的 48K 玻璃棉（可調厚度與空腔）構造（選到不貼會保留它）："
        "材料內容跟替身訓練時不同（同一種材料換過內容），替身沒在這一區訓練過這個版本"]


def _two_families() -> MaterialGradientSettings:
    """同一種 48K、兩組家族設定（層序與流阻相同，換樣板一個 5 cm 空腔、一個 10 cm 空腔），照產品設定檔的其餘欄位。"""
    raw = SEARCH.model_dump(mode="json")
    first = dict(raw["family"][0])
    raw["family"] = [{**first, "id": "glass_wool_48k", "presets": [TEMPLATE_48K], "template_preset": TEMPLATE_48K},
                     {**first, "id": "glass_wool_48k_wide", "presets": ["glass_wool_48k_50mm_gap100"],
                      "template_preset": "glass_wool_48k_50mm_gap100"}]
    return MaterialGradientSettings.model_validate(raw)


def _trained_family(family_id: str, template: str, thickest: float) -> FamilyCoverage:
    """考卷自填的訓練盒：棉 5 公分到 ``thickest``、空腔 0～10 公分、總深上限 0.3 m（樣板內容摘要照現在的構造清單）。"""
    material = next(preset.material for preset in run.presets_table() if preset.id == template)
    return FamilyCoverage(id=family_id, template_preset=template, template_sha256=template_sha256(material),
                          thickness_m=(0.05, thickest), cavity_m=(0.0, 0.1), max_total_depth_m=0.3, bare=True)


def test_a_kept_construction_matching_two_trained_families_is_covered_by_either(tmp_path: Path) -> None:
    """3a 替-03：材料庫 A、B 同流阻、同層序，A 訓練棉厚 5～10 公分、B 5～20 公分，兩個都訓練過；採用 B 的 15 公分構造後再搜尋，
    修前只取第一個相符的家族（A）就以超過 10 公分要求重建，沒有再試 B。所有相符且訓練過的家族都要試，任一個完整涵蓋就收。"""
    materials = SearchMaterials(_two_families(), tuple(run.presets_table()), ())
    path = _trained(tmp_path, scheme())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["version"] = COVERAGE_VERSION
    document["coverage"] = Coverage(families=(_trained_family("glass_wool_48k", TEMPLATE_48K, 0.10),
                                              _trained_family("glass_wool_48k_wide", "glass_wool_48k_50mm_gap100", 0.20)),
                                    settings_fingerprint=materials.settings.fingerprint,
                                    materials_sha256=None).model_dump(mode="json")
    path.write_text(json.dumps(document), encoding="utf-8")
    kept = {RIGHT: _layers_of(TEMPLATE_48K, porous=0.15)}
    assert kept_problems(path, kept, materials, names={RIGHT: RIGHT_WORDS}) == []


PANEL = {"kind": "board", "thickness_m": 0.001, "surface_mass_kg_m2": 6.144, "resistance_pa_s_m": 0.0}
PANEL_WOOL = {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 19100.0, "material_class": "fibrous"}
TRAINED_PLATE = 0.00078125


def _panel_materials() -> SearchMaterials:
    """板厚可調的家族：換樣板是 1 mm、面密度 6.144 kg/m² 的板加 5 cm 棉，板厚可調範圍含 0.00078125 m。"""
    raw = SEARCH.model_dump(mode="json")
    raw["family"] = [{"id": "panel_family", "presets": ["panel_1mm"], "thicknesses_m": [0.05],
                      "cavity_range_m": [0.0, 0.0], "max_total_depth_m": 0.2, "template_preset": "panel_1mm",
                      "initial_thickness_m": 0.05,
                      "extra": [{"layer": 1, "field": "thickness_m", "range_m": [TRAINED_PLATE, 0.001],
                                 "choices_m": None, "initial_m": 0.001}]}]
    material = Assembly.model_validate({"kind": "assembly", "backing": "rigid", "layers": [PANEL, PANEL_WOOL]})
    table = (LibraryPreset(id="panel_1mm", material=material.model_dump(mode="json")),)
    return SearchMaterials(MaterialGradientSettings.model_validate(raw), table, ())


def _panel_scheme(materials: SearchMaterials) -> Scheme:
    """右區存這個家族在訓練範圍內的板厚（0.00078125 m）：板重照產品匯出（materials_from_surfaces）算出來。"""
    base = _sets(scheme())
    designs = run.designs_for(["panel_1mm" if index == 2 else None for index in range(len(base.keys))],
                              materials.settings, kept=base.originals, mount=MOUNT_ON_WALL, table=materials.presets)
    mounted = materials_from_surfaces(designs, np.asarray([0.05, TRAINED_PLATE]), materials.settings)[base.keys[2]]
    assert isinstance(mounted, MountedOnWall)
    document = scheme().model_dump(mode="json")
    document["scene"]["surface_zones_by_wall"]["x0"][0]["material"] = mounted.model_dump(mode="json")
    return Scheme.model_validate(document)


def _panel_note(tmp_path: Path, materials: SearchMaterials) -> Path:
    """照這一場的材料寫的訓練說明：全部原牆那一組（各片存原牆）＋涵蓋。"""
    saved = _saved(scheme())
    path = tmp_path / TRAINING_FILE
    path.write_text(json.dumps({"version": COVERAGE_VERSION,
                                "coverage": coverage_for(materials).model_dump(mode="json"),
                                "training": [{"label": "全部原牆", "mount": "on_wall",
                                              "faces": {name: {"kind": "original"} for name in saved},
                                              "materials": {name: material.model_dump(mode="json")
                                                            for name, material in saved.items()}}]}),
                    encoding="utf-8")
    return path


def test_a_family_panel_exported_at_a_trained_thickness_is_still_the_same_family(tmp_path: Path) -> None:
    """第 4 條補：匯出先乘板厚、核對再除回板厚，浮點捨入後不保證逐位相等——樣板 1 mm、6.144 kg/m²，訓練範圍含
    0.00078125 m，正式匯出得 4.800000000000001，除回得 6144.000000000001，被判成不同家族；採用結果後再搜尋就要求重建。
    走「正式匯出 → 存進方案 → 開跑檢查」：同一種板、厚度在訓練盒內，不該要求重建。"""
    from types import SimpleNamespace

    from aosr.gradient import cli
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.physics.fem_reduced import ReducedModel

    materials = _panel_materials()
    case = _panel_scheme(materials)
    training = _panel_note(tmp_path, materials)
    designs = cast(tuple[SurfaceDesign, ...], tuple(SimpleNamespace(surface_id=name) for name in _saved(case)))
    model = cast(ReducedModel, SimpleNamespace(frequencies_hz=(50.0,)))
    refused = None
    try:
        cli._check_start_materials(materials, model, case, training.parent / "surrogate.npz",  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
                                   {RIGHT: ("panel_family", "none")}, designs, {}, CAPABILITIES, DIRECTIVITY)
    except SurrogateNotTrainedOn as error:
        refused = str(error)
    assert refused is None, refused


def test_a_kept_family_construction_thicker_than_the_training_box_needs_a_rebuild(tmp_path: Path) -> None:
    """3a 替-03（協調方 12-04 定的判法）：存的是 48K 家族的層，可是棉 25 公分超出訓練盒（最厚 20 公分）：替身沒在那個厚度訓練過，
    要重建；拒收句點名那一區、那一種材料、棉厚與訓練過的範圍，用公分白話講、不露代號。"""
    _plain(_web_refusal(tmp_path, _with_right(_layers_of("glass_wool_48k_50mm_gap50", porous=0.25))),
           f"{RIGHT_WORDS}現在貼的 48K 玻璃棉構造（選到不貼會保留它）：棉厚 25 公分，超出替身訓練過的 5～20 公分")
