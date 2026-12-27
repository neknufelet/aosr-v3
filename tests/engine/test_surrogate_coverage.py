"""#1082 段 2-3c 替身涵蓋閘門：這一場的家族要在替身訓練過的範圍裡，不然拒收、要重建（不只警告）。

純設定與檔案，不載入 JAX、不建替身；真的建模把涵蓋寫進訓練說明、開跑閘門收下，在 ``test_gui_surrogate_builds.py`` 真跑。
- 只有產品設定檔那幾個家族：不寫涵蓋（訓練說明逐位照舊）、舊替身（沒有訓練說明、或 #1098 那一版）照舊放行。
- 有使用者家族：舊替身拒收；有涵蓋紀錄的照家族代號、構造內容、厚度、空腔、總深度逐格核，哪一格超出就點名哪一格。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import run
from aosr.gradient.surrogate_coverage import (
    COVERAGE_VERSION, NOT_TRAINED_TEXT, TRAINING_VERSION, FixedTarget, SurrogateNotTrainedOn, check_covers, coverage_for,
    fixed_targets, only_product_families, reachable_families,
)
from aosr.gradient.surrogate_files import MODEL_FILE, TRAINING_FILE
from aosr.materials import library
from aosr.materials.search_library import SearchMaterials, fixed_candidates, with_user_materials
from aosr.physics.fem_reduced_store import manifest_path
from tests.engine._surrogate_coverage import trained_on
from tests.engine.test_material_gradient_library import _ENTRY, USER, _fixed, _optimizable

BASE = load_material_gradient_settings(config_path("material_gradient.toml"))


def _materials(*entries: library.LibraryEntry, settings: MaterialGradientSettings = BASE) -> SearchMaterials:
    return with_user_materials(settings, run.presets_table(), entries)


def _legacy(directory: Path) -> Path:
    """#1098 那一版的訓練說明：沒有 coverage 這一節。"""
    path = directory / TRAINING_FILE
    path.write_text(json.dumps({"version": TRAINING_VERSION, "families": [family.id for family in BASE.family]}) + "\n",
                    encoding="utf-8")
    return path


def _refused(training: Path, materials: SearchMaterials, *words: str) -> None:
    with pytest.raises(SurrogateNotTrainedOn) as caught:
        check_covers(training, materials)
    message = str(caught.value)
    assert message.startswith(f"{NOT_TRAINED_TEXT}："), message
    assert all(word in message for word in words), message


def test_product_families_record_their_templates_and_old_surrogates_still_pass(tmp_path: Path) -> None:
    """抓舊替身——旁邊沒有訓練說明、或 #1098 那一版——在只有產品家族的一場被拒收（舊替身行為要照舊）。
    3a 替-08 起材料庫空的（或只有固定材料）也寫涵蓋（記下每個換樣板的內容摘要；修前這一格是「不寫、訓練說明逐位照舊」）。"""
    for materials in (_materials(), _materials(_fixed())):
        coverage = coverage_for(materials)
        assert only_product_families(materials) and [family.id for family in coverage.families] == [
            family.id for family in BASE.family]
        check_covers(tmp_path / "absent" / TRAINING_FILE, materials)
        check_covers(_legacy(tmp_path), materials)


def test_old_surrogate_is_refused_once_the_library_adds_a_family(tmp_path: Path) -> None:
    """抓材料庫有可最佳化材料、替身卻是舊的（沒記訓練過什麼）時照樣放行——2-3c 要修的就是這一格。"""
    materials = _materials(_fixed(), _optimizable())
    assert not only_product_families(materials)
    _refused(tmp_path / "absent" / TRAINING_FILE, materials, "家族 rock_wool_60k 沒訓練過")
    _refused(_legacy(tmp_path), materials, "家族 rock_wool_60k 沒訓練過")


def test_old_surrogate_is_refused_when_a_product_family_is_widened(tmp_path: Path) -> None:
    """抓換了一份家族範圍比產品寬的搜尋設定、舊替身照樣放行（它只用產品那份範圍訓練過）。"""
    wide = BASE.model_copy(update={"family": (BASE.family[0].model_copy(update={"max_total_depth_m": 0.4}),
                                              *BASE.family[1:])})
    _refused(_legacy(tmp_path), _materials(settings=wide), "glass_wool_48k 的總深度上限 0.4 m 比訓練過的 0.3 m 大")


def test_old_surrogate_still_passes_when_product_families_are_only_narrowed(tmp_path: Path) -> None:
    """抓搜尋設定只留產品家族的其中一個、或把範圍收窄，舊替身（沒有訓練說明、#1098 那一版）就被拒收
    （它用產品那幾個家族訓練過，收窄的一場還在裡面；slow_material_gradient_templates_cli 的設定只留第一個家族）。"""
    first = BASE.family[0]
    narrowed = (BASE.model_copy(update={"family": (first,)}),
                BASE.model_copy(update={"family": (first.model_copy(update={"max_total_depth_m": first.max_total_depth_m / 2}),
                                                   *BASE.family[1:])}))
    for settings in narrowed:
        materials = _materials(settings=settings)
        assert not only_product_families(materials)
        check_covers(tmp_path / "absent" / TRAINING_FILE, materials)
        check_covers(_legacy(tmp_path), materials)


@pytest.mark.parametrize("change", ["flow", "air"])
def test_old_surrogate_refuses_a_narrowed_run_whose_template_content_changed(tmp_path: Path, change: str) -> None:
    """抓舊替身那一支拿這一場自己的構造清單當訓練基準：只留 24K（唯一成員就是樣板）、再把樣板換流阻或多一層空氣層，
    兩邊一起變就比不出來、被收窄那條放行（審查第三輪重現）。"""
    settings = BASE.model_copy(update={"family": (BASE.family[1],)})
    template = settings.family[0].template_preset
    table = []
    for preset in run.presets_table():
        material = json.loads(json.dumps(preset.material))
        if preset.id == template:
            if change == "flow":
                material["layers"][0]["flow_resistivity_pa_s_m2"] = 30000.0
            else:
                material["layers"].append({"kind": "air", "thickness_m": 0.05})
        table.append(preset.model_copy(update={"material": material}))
    check_covers(_legacy(tmp_path), SearchMaterials(settings, tuple(run.presets_table()), ()))
    _refused(_legacy(tmp_path), SearchMaterials(settings, tuple(table), ()), f"家族 {settings.family[0].id}")


def test_recorded_coverage_accepts_the_same_or_narrower_families(tmp_path: Path) -> None:
    """抓同一份材料、或只把範圍收窄、或材料庫多了一筆固定材料（固定材料不接成家族）也被拒收（會白白逼人重建）。"""
    training = trained_on(tmp_path / "surrogate.npz", _materials(_optimizable()))
    check_covers(training, _materials(_optimizable()))
    check_covers(training, _materials(_fixed(), _optimizable()))
    check_covers(training, _materials())
    narrow = _optimizable(porous_thickness={"adjustable": True, "range_m": [0.05, 0.075], "choices_m": [0.05, 0.075],
                                            "initial_m": 0.05},
                          cavity={"adjustable": True, "range_m": [0.0, 0.05], "initial_m": 0.04}, max_total_depth_m=0.1)
    check_covers(training, _materials(narrow))
    document = json.loads(training.read_text(encoding="utf-8"))
    assert document["version"] == COVERAGE_VERSION
    assert [family["id"] for family in document["coverage"]["families"]] == [*(family.id for family in BASE.family),
                                                                              "rock_wool_60k"]


@pytest.mark.parametrize(("changes", "words"), [
    ({"porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 30000.0, "material_class": "fibrous"}},
     ("rock_wool_60k 的材料內容跟訓練時不同",)),
    ({"porous_thickness": {"adjustable": True, "range_m": [0.05, 0.2], "choices_m": [0.05, 0.1, 0.2], "initial_m": 0.05},
      "max_total_depth_m": 0.3},
     ("rock_wool_60k 的厚度範圍 [0.05, 0.2] 超出訓練過的 [0.05, 0.1]", "總深度上限 0.3 m 比訓練過的 0.15 m 大")),
    ({"cavity": {"adjustable": True, "range_m": [0.0, 0.12], "initial_m": 0.04}},
     ("rock_wool_60k 的空腔範圍 [0.001, 0.12] 超出訓練過的 [0.001, 0.1]",)),
])
def test_recorded_coverage_names_what_went_outside(tmp_path: Path, changes: dict[str, object],
                                                   words: tuple[str, ...]) -> None:
    """抓材料內容（流阻）換了、代號沒變就放行，或厚度、空腔、總深度超出訓練過的範圍沒擋、擋了沒講是哪一格。"""
    training = trained_on(tmp_path / "surrogate.npz", _materials(_optimizable()))
    _refused(training, _materials(_optimizable(**changes)), *words)


def test_a_family_the_surrogate_never_saw_and_a_broken_note_are_refused(tmp_path: Path) -> None:
    """抓訓練說明裡沒有的家族被放行、或訓練說明壞掉時當成舊替身（只有產品家族的一場也要講清楚、拒收）。"""
    training = trained_on(tmp_path / "surrogate.npz", _materials(_optimizable()))
    other = _optimizable(id="rock_wool_100k", label="100K 岩棉（自填）")
    _refused(training, _materials(_optimizable(), other), "家族 rock_wool_100k 沒訓練過")
    training.write_text("{", encoding="utf-8")
    _refused(training, _materials(), "讀不懂")


def test_template_without_cavity_does_not_cover_members_with_cavity(tmp_path: Path) -> None:
    """抓換樣板沒有空氣層（訓練一個空腔都沒抽）、家族裡別的構造卻有空腔（起跑選它就會調空腔）時，
    涵蓋照設定檔記了空腔範圍、開跑閘門放行（#1107 唯讀審查重現的漏洞）。期望值手寫，不由 ``coverage_for`` 生成。"""
    raw = BASE.model_dump(mode="json")
    raw["family"][0].update(template_preset="glass_wool_48k_50mm", initial_cavity_m=None)
    settings = MaterialGradientSettings.model_validate(raw)
    assert settings.family[0].presets.count("glass_wool_48k_50mm_gap50") == 1
    materials = _materials(settings=settings)
    coverage = coverage_for(materials)
    assert coverage is not None and coverage.families[0].id == "glass_wool_48k" and coverage.families[0].cavity_m is None
    training = tmp_path / TRAINING_FILE
    training.write_text(json.dumps({"version": COVERAGE_VERSION, "coverage": coverage.model_dump(mode="json")}),
                        encoding="utf-8")
    _refused(training, materials, "家族 glass_wool_48k 的空腔沒訓練過")


def test_a_member_with_another_porous_layer_is_not_covered_by_its_template(tmp_path: Path) -> None:
    """抓家族成員的多孔層（流阻）跟換樣板不同、替身只用換樣板訓練過，開跑照樣放行；產品設定檔的家族不准中這一條
    （中了就是每一場預設搜尋都被拒）。"""
    training = trained_on(tmp_path / "surrogate.npz", _materials(_optimizable()))
    check_covers(training, _materials(_optimizable()))
    joined = _materials(_optimizable())
    # 設定檔驗證不准一個構造掛兩個家族；這裡繞過驗證直接塞，只考閘門自己擋不擋得住
    mixed = joined.settings.model_copy(update={"family": (joined.settings.family[0].model_copy(
        update={"presets": (*joined.settings.family[0].presets, "glass_wool_24k_50mm")}), *joined.settings.family[1:])})
    _refused(training, joined._replace(settings=mixed),
             "家族 glass_wool_48k 的構造 glass_wool_24k_50mm 的多孔層跟換樣板 glass_wool_48k_50mm_gap50 不同")


# ---- 每區准用清單的固定材料候選（主對話 11-12 加進涵蓋）----

ZONE = "x0@r0_c0"


def _fixed_targets(allowed: dict[str, tuple[str, ...]], *entries: library.FixedEntry) -> tuple[FixedTarget, ...]:
    targets = sorted({target for listed in allowed.values() for target in listed if target.startswith("fixed:")})
    return fixed_targets(allowed, fixed_candidates(targets, run.presets_table(), entries))


def _refused_fixed(training: Path, fixed: tuple[FixedTarget, ...], words: str) -> None:
    with pytest.raises(SurrogateNotTrainedOn, match=words) as caught:
        check_covers(training, _materials(), fixed)
    assert str(caught.value).startswith(f"{NOT_TRAINED_TEXT}：")


def _written(directory: Path, fixed: tuple[FixedTarget, ...]) -> Path:
    coverage = coverage_for(_materials(), fixed)
    assert coverage is not None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / TRAINING_FILE
    path.write_text(json.dumps({"version": COVERAGE_VERSION, "coverage": coverage.model_dump(mode="json")}),
                    encoding="utf-8")
    return path


def test_fixed_candidates_need_a_surrogate_trained_with_them(tmp_path: Path) -> None:
    """抓准用清單有固定材料、替身卻沒訓練過它（舊替身：沒有訓練說明或 #1098 那一版）時照樣放行；
    只有產品家族加固定材料時沒寫涵蓋（建了也核不出來）。"""
    fixed = _fixed_targets({ZONE: ("glass_wool_48k", "fixed:panel_fixed")}, _fixed())
    assert fixed[0].surfaces == (ZONE,) and fixed[0].material == {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}
    _refused_fixed(_legacy(tmp_path), fixed, "固定材料 fixed:panel_fixed 沒訓練過")
    _refused_fixed(tmp_path / "absent" / TRAINING_FILE, fixed, "固定材料 fixed:panel_fixed 沒訓練過")
    coverage = coverage_for(_materials(), fixed)
    assert coverage is not None and coverage.fixed == (fixed[0].coverage(),)
    training = _written(tmp_path / "trained", fixed)
    check_covers(training, _materials(), fixed)
    check_covers(training, _materials())


def test_fixed_candidate_content_and_surfaces_must_match_what_was_trained(tmp_path: Path) -> None:
    """抓固定材料換了內容（阻抗）、或准用到訓練沒放過的面片、或多了一個沒訓練過的候選時照樣放行。"""
    training = _written(tmp_path, _fixed_targets({ZONE: ("glass_wool_48k", "fixed:panel_fixed")}, _fixed()))
    changed = cast(library.FixedEntry, _ENTRY.validate_python(
        {**_fixed().model_dump(mode="json"), "material": {"kind": "constant_impedance", "impedance_pa_s_m": 6000.0}}))
    _refused_fixed(training, _fixed_targets({ZONE: ("fixed:panel_fixed",)}, changed),
                   "固定材料 fixed:panel_fixed 的內容跟訓練時不同")
    _refused_fixed(training, _fixed_targets({ZONE: ("fixed:panel_fixed",), "x0@r1_c1": ("fixed:panel_fixed",)}, _fixed()),
                   r"固定材料 fixed:panel_fixed 准用在 \['x0@r1_c1'\]，訓練只放過 \['x0@r0_c0'\]")
    _refused_fixed(training, _fixed_targets({ZONE: ("fixed:panel_fixed", "fixed:glass_wool_24k_50mm")}, _fixed()),
                   "固定材料 fixed:glass_wool_24k_50mm 沒訓練過")


def test_fixed_candidate_on_fewer_patches_than_trained_still_passes(tmp_path: Path) -> None:
    """抓候選訓練時放過兩片、這一場只准用其中一片（准用面片是訓練過的子集）也被拒收（會白白逼人重建）。"""
    both: dict[str, tuple[str, ...]] = {ZONE: ("glass_wool_48k", "fixed:panel_fixed"), "x0@r1_c1": ("glass_wool_48k", "fixed:panel_fixed")}
    training = _written(tmp_path, _fixed_targets(both, _fixed()))
    check_covers(training, _materials(), _fixed_targets({ZONE: ("glass_wool_48k", "fixed:panel_fixed")}, _fixed()))
    check_covers(training, _materials(), _fixed_targets({"x0@r1_c1": ("fixed:panel_fixed",)}, _fixed()))


def test_measured_fixed_candidate_runs_only_when_the_surrogate_was_trained_with_it(tmp_path: Path) -> None:
    """抓實測阻抗表當固定材料（#1082 段 2-3d 接上六類評分之後）繞過涵蓋閘門：替身訓練過它開得了跑，沒訓練過、
    或表的內容跟訓練時不同（換了一列實部）都拒收、點名那張表。"""
    from tests.engine.test_material_gradient_allowed import MEASURED, _measured

    table = _measured(imaginary=False)
    fixed = _fixed_targets({ZONE: ("glass_wool_48k", "fixed:" + MEASURED)}, table)
    assert fixed[0].material["kind"] == "measured_impedance"
    _refused_fixed(_legacy(tmp_path), fixed, f"固定材料 fixed:{MEASURED} 沒訓練過")
    training = _written(tmp_path / "trained", fixed)
    check_covers(training, _materials(), fixed)
    dumped = table.model_dump(mode="json")
    rows = [dict(row) for row in dumped["material"]["points"]]
    rows[0]["real_pa_s_m"] = float(rows[0]["real_pa_s_m"]) * 1.5
    changed = cast(library.FixedEntry, _ENTRY.validate_python({**dumped, "material": {**dumped["material"], "points": rows}}))
    _refused_fixed(training, _fixed_targets({ZONE: ("fixed:" + MEASURED,)}, changed), f"固定材料 fixed:{MEASURED} 的內容跟訓練時不同")


# ---- 只核搜尋走得到的家族（#1082 段 2-7）----

LISTS: dict[str, tuple[str, ...]] = {ZONE: ("glass_wool_48k", "none"), "x0@r1_c1": ("glass_wool_24k", "fixed:panel_fixed")}


def test_reachable_families_are_the_union_of_lists_and_an_unlisted_patch_reaches_all() -> None:
    """抓走得到的家族沒取准用清單的聯集（漏一片、把不貼或固定材料當家族），或沒寫清單的面片沒算成全部家族
    （換樣板 ``alternatives`` 在那一片會換到每一個家族）。"""
    settings = _materials(_optimizable()).settings
    assert reachable_families(settings, LISTS, LISTS) == {"glass_wool_48k", "glass_wool_24k"}
    assert reachable_families(settings, [*LISTS, "y0"], LISTS) == {family.id for family in settings.family}
    assert USER in reachable_families(settings, ["y0"], {})
    assert reachable_families(settings, [ZONE], {ZONE: ("none", "fixed:panel_fixed")}) == frozenset()
    # 固定面固定成某個家族的構造：替身每一步都算它，那個家族照樣要核；方案自己的材料不是家族
    assert reachable_families(settings, LISTS, LISTS, ("glass_wool_96k_50mm", "scheme-material")) == {
        "glass_wool_48k", "glass_wool_24k", "glass_wool_96k"}


def test_a_library_family_no_search_patch_may_use_needs_no_rebuild(tmp_path: Path) -> None:
    """抓材料庫多一組可最佳化材料、每一片的准用清單都不准用它，替身（舊的、或有涵蓋紀錄卻沒訓練過它）照樣被說要重建
    （2-6a 示範在 109 的副本重現過）；有一片沒寫清單就照舊拒收。"""
    materials = _materials(_optimizable())
    narrow = reachable_families(materials.settings, LISTS, LISTS)
    every = reachable_families(materials.settings, [*LISTS, "y0"], LISTS)
    for training in (tmp_path / "absent" / TRAINING_FILE, _legacy(tmp_path)):
        check_covers(training, materials, reachable=narrow)
        with pytest.raises(SurrogateNotTrainedOn, match=f"家族 {USER} 沒訓練過"):
            check_covers(training, materials, reachable=every)
    fixed = _fixed_targets({ZONE: ("glass_wool_48k", "fixed:panel_fixed")}, _fixed())
    recorded = _written(tmp_path / "recorded", fixed)
    check_covers(recorded, materials, fixed, reachable=narrow)
    with pytest.raises(SurrogateNotTrainedOn, match=f"家族 {USER} 沒訓練過"):
        check_covers(recorded, materials, fixed, reachable=every)
    with pytest.raises(SurrogateNotTrainedOn, match=f"家族 {USER} 沒訓練過"):
        check_covers(recorded, materials, fixed)


def test_member_checks_follow_the_reachable_families_too(tmp_path: Path) -> None:
    """抓家族成員那一條沒跟著走得到的家族濾：清單不准用的家族成員跟樣板不同，也逼人重建。"""
    training = trained_on(tmp_path / "surrogate.npz", _materials(_optimizable()))
    joined = _materials(_optimizable())
    mixed = joined.settings.model_copy(update={"family": (joined.settings.family[0].model_copy(
        update={"presets": (*joined.settings.family[0].presets, "glass_wool_24k_50mm")}), *joined.settings.family[1:])})
    check_covers(training, joined._replace(settings=mixed), reachable={"glass_wool_24k", USER})
    with pytest.raises(SurrogateNotTrainedOn, match="家族 glass_wool_48k 的構造 glass_wool_24k_50mm"):
        check_covers(training, joined._replace(settings=mixed), reachable={"glass_wool_48k"})


def test_a_fixed_surface_construction_outside_the_trained_ranges_is_refused(tmp_path: Path) -> None:
    """Astra 補審第十批 #1123 r1-2：命令列固定面只交構造代號，閘門只核它的家族（家族設定的範圍），不核那份構造本身：
    替身只訓練過空腔 0～0.061 m、棉 5 cm，固定面放 10 cm 空腔或 10 cm 棉的成員照樣放行，替身每一步都在沒驗過的地方算。
    構造本身的棉厚與空腔也要在訓練過的範圍裡；在範圍裡的成員照舊放行。"""
    family = BASE.family[0]
    assert family.id == "glass_wool_48k"
    narrow = BASE.model_copy(update={"family": (family.model_copy(update={"thicknesses_m": (0.05,), "cavity_range_m": (0.0, 0.061)}),
                                                *BASE.family[1:])})
    materials = _materials(settings=narrow)
    training = trained_on(tmp_path / "surrogate.npz", materials)
    for preset, refused in (("glass_wool_48k_50mm", None), ("glass_wool_48k_50mm_gap100", "空腔"), ("glass_wool_48k_100mm", "棉")):
        reachable = reachable_families(narrow, [], {}, (preset,))
        if refused is None:
            check_covers(training, materials, reachable=reachable, fixed_surfaces={ZONE: preset})
            continue
        with pytest.raises(SurrogateNotTrainedOn, match=f"固定面的構造 {preset}.*{refused}"):
            check_covers(training, materials, reachable=reachable, fixed_surfaces={ZONE: preset})


def test_a_fixed_surface_construction_outside_the_trained_box_is_refused(tmp_path: Path) -> None:
    """Fable 審第二包 B1、B2：只核每一層會漏兩種——沒有空氣層的成員（空腔 0）在訓練空腔從 2 cm 起跳時照樣放行；
    棉 5 cm＋空腔 10 cm 各自都在範圍裡，加起來 15 cm 超過訓練時的總深度上限 12 cm，替身一樣沒看過。"""
    family = BASE.family[0]
    for update, preset, refused in (({"cavity_range_m": (0.02, 0.061)}, "glass_wool_48k_50mm", "空腔 0 m"),
                                    ({"thicknesses_m": (0.05, 0.1), "cavity_range_m": (0.0, 0.1), "max_total_depth_m": 0.12},
                                     "glass_wool_48k_50mm_gap100", "總深 0.15 m")):
        narrow = BASE.model_copy(update={"family": (family.model_copy(update=update), *BASE.family[1:])})
        narrow = type(BASE).model_validate(narrow.model_dump())
        materials = _materials(settings=narrow)
        training = trained_on(tmp_path / f"{preset}.npz", materials)
        with pytest.raises(SurrogateNotTrainedOn, match=f"固定面的構造 {preset}.*{refused}"):
            check_covers(training, materials, reachable=reachable_families(narrow, [], {}, (preset,)), fixed_surfaces={ZONE: preset})


def test_a_v2_note_without_its_coverage_section_is_refused(tmp_path: Path) -> None:
    """Astra 補審第十批 #1123 r2-N1：訓練說明寫著 v2（有涵蓋紀錄的那一版）卻缺 ``coverage`` 那一節，被當成舊替身
    （照產品家族放行），只訓練過一部分範圍的替身就在沒驗過的範圍評分。v2 缺這一節是壞掉的說明，拒收。"""
    path = tmp_path / TRAINING_FILE
    path.write_text(json.dumps({"version": COVERAGE_VERSION, "families": [family.id for family in BASE.family]}) + "\n",
                    encoding="utf-8")
    _refused(path, _materials(), "讀不懂")


def test_a_built_in_template_whose_content_changed_under_the_same_id_is_refused(tmp_path: Path) -> None:
    """3a 替-08：只用產品家族建的替身修前不寫涵蓋（訓練說明沒記樣板內容），產品構造表之後把 48K 樣板的流阻從 19100 改成
    30000、代號不變，開跑照舊放行。建模要記下訓練時樣板的內容摘要，開跑拿現在的構造表比，內容不同就拒收、點名那個家族；
    同一份構造表照收。訓練說明照建模那一支寫（``coverage_for`` 給什麼就寫什麼）。"""
    old = _materials()
    template = BASE.family[0].template_preset
    table = []
    for preset in run.presets_table():
        material = json.loads(json.dumps(preset.material))
        if preset.id == template:
            material["layers"][0]["flow_resistivity_pa_s_m2"] = 30000.0
        table.append(preset.model_copy(update={"material": material}))
    coverage = coverage_for(old)
    document = ({"version": TRAINING_VERSION} if coverage is None
                else {"version": COVERAGE_VERSION, "coverage": coverage.model_dump(mode="json")})
    training = tmp_path / TRAINING_FILE
    training.write_text(json.dumps(document), encoding="utf-8")
    check_covers(training, old, reachable={BASE.family[0].id})
    with pytest.raises(SurrogateNotTrainedOn, match=f"家族 {BASE.family[0].id} 的材料內容跟訓練時不同"):
        check_covers(training, old._replace(presets=tuple(table)), reachable={BASE.family[0].id})


def test_an_old_training_note_restored_into_a_new_model_is_refused(tmp_path: Path) -> None:
    """3a 替-10：相容判斷修前完全由被換進來的檔案決定——新模型 A 沒訓練使用者家族，把修補前模型 B 的合法 v2 訓練說明還原進 A，
    B 涵蓋該家族卻沒有 model_manifest_sha256，就直接放行。要由模型那一側判：新模型（manifest 帶 training_note_binding=required）
    一定核訓練說明的綁定，沒有綁定就拒收；真正的舊模型（manifest 沒有那一格）照舊相容。"""
    materials = _materials(_optimizable())
    surrogate = tmp_path / MODEL_FILE
    training = trained_on(surrogate, materials)
    manifest = manifest_path(surrogate)
    manifest.write_text(json.dumps({"format_version": 2, "training_note_binding": "required"}), encoding="utf-8")
    refused = None
    try:
        check_covers(training, materials)
    except SurrogateNotTrainedOn as error:
        refused = str(error)
    assert refused is not None and "沒有記它是哪一份模型的" in refused, refused
    document = json.loads(training.read_text(encoding="utf-8"))
    document["model_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    training.write_text(json.dumps(document), encoding="utf-8")
    check_covers(training, materials)
    legacy = tmp_path / "old" / MODEL_FILE
    legacy.parent.mkdir(parents=True)
    manifest_path(legacy).write_text(json.dumps({"format_version": 1}), encoding="utf-8")
    check_covers(trained_on(legacy, materials), materials)


def test_a_training_note_is_checked_against_the_model_file_actually_loaded(tmp_path: Path) -> None:
    """第 6 條補：命令列合法指定 --surrogate <格子>/rom.npz 時，模型閘門讀的是 rom.manifest.json；綁定檢查若固定找
    surrogate.manifest.json，找不到就放行——旁邊還原別份模型的 training.json 就繞過了，連「摘要對不上就拒收」也跳過。
    走開跑入口（命令列那一道 _check_start_materials），兩種都要拒收：沒記綁定的、記了別份模型的摘要的。"""
    from types import SimpleNamespace

    from aosr.gradient import cli
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.gradient.surrogate_coverage import scheme_saved_walls
    from aosr.physics.fem_reduced import ReducedModel
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine._furniture_cases import CAPABILITIES
    from tests.engine._material_gradient_zones_case import scheme

    materials = _materials()
    case = scheme()
    surrogate = tmp_path / "rom.npz"
    manifest = manifest_path(surrogate)
    manifest.write_text(json.dumps({"format_version": 2, "training_note_binding": "required"}), encoding="utf-8")
    training = trained_on(surrogate, materials)
    saved = scheme_saved_walls(case, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    designs = cast(tuple[SurfaceDesign, ...], tuple(SimpleNamespace(surface_id=name) for name in saved))
    model = cast(ReducedModel, SimpleNamespace(frequencies_hz=(50.0,)))
    document = json.loads(training.read_text(encoding="utf-8"))

    def refused() -> str | None:
        try:
            cli._check_start_materials(materials, model, case, surrogate, {}, designs, {}, CAPABILITIES, DIRECTIVITY)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
        except SurrogateNotTrainedOn as error:
            return str(error)
        return None

    # 沒記綁定：旁邊是新的模型，一定要核。
    assert refused() is not None and "沒有記它是哪一份模型的" in str(refused()), refused()
    # 記了別份模型的摘要：跟實際載入的 rom.manifest.json 對不上。
    document["model_manifest_sha256"] = hashlib.sha256(b"model B manifest").hexdigest()
    training.write_text(json.dumps(document), encoding="utf-8")
    assert refused() is not None and "訓練說明不是這一份替身的" in str(refused()), refused()


def test_a_new_model_without_its_training_note_is_refused(tmp_path: Path) -> None:
    """第 6 條補：訓練說明整份不在時（局部還原只放回模型、manifest、驗證收據），read_coverage 修前直接回 None、完全不看
    實際載入的模型要不要求綁定——manifest 帶 training_note_binding 的新模型就這樣被當成舊替身放行。走開跑入口同一道。"""
    from types import SimpleNamespace

    from aosr.gradient import cli
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.gradient.surrogate_coverage import scheme_saved_walls
    from aosr.physics.fem_reduced import ReducedModel
    from aosr.physics.fem_reduced_store import TRAINING_BINDING_FIELD, TRAINING_BINDING_REQUIRED
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine._furniture_cases import CAPABILITIES
    from tests.engine._material_gradient_zones_case import scheme

    materials = _materials()
    case = scheme()
    surrogate = tmp_path / "rom.npz"
    manifest_path(surrogate).write_text(
        json.dumps({"format_version": 2, TRAINING_BINDING_FIELD: TRAINING_BINDING_REQUIRED}), encoding="utf-8")
    assert not (surrogate.parent / TRAINING_FILE).exists(), "這一題考的就是訓練說明整份不在"
    saved = scheme_saved_walls(case, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    designs = cast(tuple[SurfaceDesign, ...], tuple(SimpleNamespace(surface_id=name) for name in saved))
    model = cast(ReducedModel, SimpleNamespace(frequencies_hz=(50.0,)))
    refused = None
    try:
        cli._check_start_materials(materials, model, case, surrogate, {}, designs, {}, CAPABILITIES, DIRECTIVITY)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退
    except SurrogateNotTrainedOn as error:
        refused = str(error)
    assert refused is not None and "少了訓練說明" in refused and "要重建" in refused, refused


def test_an_old_model_without_a_training_note_is_still_accepted(tmp_path: Path) -> None:
    """對照：manifest 沒有 training_note_binding 那一格的是真正的舊模型，沒有訓練說明照舊放行（修前修後都綠）。"""
    from types import SimpleNamespace

    from aosr.gradient import cli
    from aosr.gradient.material_gradient import SurfaceDesign
    from aosr.gradient.surrogate_coverage import scheme_saved_walls
    from aosr.physics.fem_reduced import ReducedModel
    from tests.engine._directivity import DIRECTIVITY
    from tests.engine._furniture_cases import CAPABILITIES
    from tests.engine._material_gradient_zones_case import scheme

    materials = _materials()
    case = scheme()
    surrogate = tmp_path / "rom.npz"
    manifest_path(surrogate).write_text(json.dumps({"format_version": 1}), encoding="utf-8")
    assert not (surrogate.parent / TRAINING_FILE).exists(), "這一題考的就是訓練說明整份不在"
    saved = scheme_saved_walls(case, capabilities=CAPABILITIES, directivity=DIRECTIVITY)
    designs = cast(tuple[SurfaceDesign, ...], tuple(SimpleNamespace(surface_id=name) for name in saved))
    model = cast(ReducedModel, SimpleNamespace(frequencies_hz=(50.0,)))
    cli._check_start_materials(materials, model, case, surrogate, {}, designs, {}, CAPABILITIES, DIRECTIVITY)  # type: ignore[attr-defined]  # expires=2027-06-26 reason=舊替身流程的考卷跑在考卷專用的舊程式樹（#2208），這個名字只有那棵樹有；波 3B 跟舊替身一起退


def test_a_training_note_bound_to_another_model_is_refused(tmp_path: Path) -> None:
    """3a 替-10：准用閘門信同資料夾的 ``training.json``，修前模型（manifest、收據）沒綁它：局部還原時模型三件來自 A、訓練說明
    來自 B（B 訓練過這個使用者家族、A 沒有），閘門就照 B 的涵蓋放行。訓練說明記著它是哪一份模型的（manifest 檔的 SHA-256），
    跟旁邊那一份 manifest 對不上就拒收；對得上照收。"""
    materials = _materials(_optimizable())
    surrogate = tmp_path / MODEL_FILE
    manifest_path(surrogate).write_bytes(b"model A manifest")
    training = trained_on(surrogate, materials)
    document = json.loads(training.read_text(encoding="utf-8"))
    for model, refused in ((b"model A manifest", False), (b"model B manifest", True)):
        document["model_manifest_sha256"] = hashlib.sha256(model).hexdigest()
        training.write_text(json.dumps(document), encoding="utf-8")
        if not refused:
            check_covers(training, materials)
            continue
        with pytest.raises(SurrogateNotTrainedOn, match="訓練說明不是這一份替身的"):
            check_covers(training, materials)
