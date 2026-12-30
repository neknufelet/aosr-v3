"""每區准用清單＋固定材料進第三階段搜尋（#1082 段 2-3b）考卷（父行程、不求值的部分）。

- 准用清單：存法跟輸入順序無關、整面展到每一片、空的／重複的／認不得的／同牆混整面與面片都拒收。
- 換樣板候選：有清單的面只換清單裡的（扣掉現在的、照存法順序），沒清單的面照舊全部家族＋不貼；固定材料只從清單進來。
- 起跑前三條拒收：固定面給清單、家族不認識、起點不在清單裡；起跑配置直接寫固定材料也拒收。有深度上限又列固定材料
  放不放得下是段 2-4（``test_depth_fit``）。
- ``fixed:<代號>`` 的設計：整塊用那份材料、沒有變數；不在這一場的清單裡就拒收。材料從使用者固定材料或內建構造預設來，
  指到使用者的可最佳化材料、或不存在都拒收。
- 快照：沒有固定材料照舊寫 v1（逐位跟 2-3a 同一份）、有就寫 v2；2-3a 寫的 v1 讀得回來。
- 身分：沒有清單時 ``project.json``、資料夾名、換樣板帳本標頭逐位不動；有清單就進資料夾名與標頭（含固定材料摘要）。
- 網頁：設計設定的准用清單只給交給搜尋的區；轉成 ``--allowed``、起點照規則挑；沒有清單時參數逐位照舊。

真的跑搜尋的那幾題（換樣板接受固定材料再換走、接續、匯出、搜尋與匯出同一份表）在 ``test_direct_allowed_and_library``。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
from pydantic import TypeAdapter, ValidationError

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.gradient import start_config
from aosr.gradient import template_rounds as rounds
from aosr.gradient.fixed_surfaces import (
    check_allowed_against_start, checked_allowed_targets, expanded_allowed_targets, fixed_targets_of, parse_allowed_targets,
)
from aosr.gui.zone_design import ZoneDesign
from aosr.materials import library
from aosr.materials import search_library as materials
from aosr.materials.construction_models import ConstantImpedance
from tests.engine._material_gradient_templates_probe import kept_walls

GAP50 = "glass_wool_48k_50mm_gap50"
MEASURED = "panel_measured"
BUILT = "panel_built"
CARPET = "carpet_on_concrete"
_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)
KEPT = [20000.0, 21000.0, 22000.0, 23000.0, 24000.0, 25000.0]


def _settings() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def _measured(*, imaginary: bool = True) -> library.FixedEntry:
    rows = [{"frequency_hz": frequency, "real_pa_s_m": 1200.0 + frequency,
             **({"imag_pa_s_m": -40000.0 / frequency} if imaginary else {})} for frequency in (50.0, 100.0, 200.0, 400.0)]
    return cast(library.FixedEntry, _ENTRY.validate_python({
        "kind": "fixed", "id": MEASURED, "label": "實測吸音板（自填）", "provenance": "measured", "source": "阻抗管實測",
        "material": {"kind": "measured_impedance", "points": rows, "source_and_conditions": "阻抗管，背 5 cm 空腔",
                     "base_assembly": {"kind": "assembly", "layers": [{"kind": "air", "thickness_m": 0.05}],
                                       "backing": "rigid"}}}))


def _built() -> library.FixedEntry:
    """使用者的構造型固定材料（多層構造、不是實測表）：第三階段六類評分收得了。"""
    return cast(library.FixedEntry, _ENTRY.validate_python({
        "kind": "fixed", "id": BUILT, "label": "自組吸音板（自填）", "provenance": "model", "source": "自填構造",
        "material": {"kind": "assembly", "layers": [
            {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 15000.0, "material_class": "fibrous"},
            {"kind": "air", "thickness_m": 0.05}], "backing": "rigid"}}))


def _optimizable() -> library.OptimizableEntry:
    return cast(library.OptimizableEntry, _ENTRY.validate_python({
        "kind": "optimizable", "id": "rock_wool_60k", "label": "60K 岩棉（自填）", "provenance": "model", "source": "自填",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15}))


def _table() -> tuple[materials.PresetMaterial, ...]:
    targets = ("fixed:" + CARPET, "fixed:" + MEASURED)
    return (*start_config.presets_table(), *materials.fixed_candidates(targets, start_config.presets_table(), (_measured(),)))


def _context(allowed: dict[str, tuple[str, ...]] | None) -> rounds.TemplateContext:
    def never(_: tuple[surface_design.SurfaceDesign, ...]) -> descent.ChainObjective:
        raise AssertionError("這一題不該建目標")
    return rounds.TemplateContext(_settings(), _table(), kept_walls(KEPT), never, allowed=allowed)


# ---- 准用清單本身 ----

def test_allowed_lists_store_in_a_fixed_order_and_expand_to_patches() -> None:
    """抓存法跟著輸入順序走（同一份清單換順序就換資料夾）、整面沒展到每一片。"""
    first = parse_allowed_targets(["x0=none,fixed:b,glass_wool_96k,fixed:a,glass_wool_24k", "ceiling=none"])
    second = checked_allowed_targets({"ceiling": ["none"], "x0": ["fixed:a", "glass_wool_24k", "none", "fixed:b",
                                                                   "glass_wool_96k"]})
    assert first == second == {"ceiling": ("none",),
                               "x0": ("glass_wool_24k", "glass_wool_96k", "fixed:a", "fixed:b", "none")}
    assert list(first) == ["ceiling", "x0"]
    assert expanded_allowed_targets({"x0": ("none",)}, ["x0@a", "x0@b", "y0"]) == {"x0@a": ("none",), "x0@b": ("none",)}
    assert fixed_targets_of(first) == ("fixed:a", "fixed:b")
    with pytest.raises(ValueError, match="不在搜尋面片清單"):
        expanded_allowed_targets({"x0@zz": ("none",)}, ["x0@a"])


@pytest.mark.parametrize(("given", "words"), [
    ({"x0": []}, "是空的"), ({"x0": ["none", "none"]}, "有重複"), ({"x0": ["Fixed:A"]}, "認不得"),
    ({"x0": ["fixed:"]}, "認不得"), ({"x0": ["none"], "x0@a": ["none"]}, "同時給牆名與面片代號")])
def test_allowed_lists_refuse_empty_duplicate_unknown_and_mixed(given: dict[str, list[str]], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        checked_allowed_targets(given)


def test_allowed_flag_refuses_bad_shape_and_repeats() -> None:
    with pytest.raises(ValueError, match="要寫成"):
        parse_allowed_targets(["x0"])
    with pytest.raises(ValueError, match="給了兩次"):
        parse_allowed_targets(["x0=none", "x0=glass_wool_24k"])


# ---- 換樣板候選 ----

def test_listed_surfaces_swap_only_to_their_list_and_others_keep_every_family() -> None:
    """抓清單被忽略（固定材料進不來、或不准用的家族照樣換）、扣錯現在的目標、沒清單的面被改動。"""
    settings = _settings()
    surfaces = (("floor", None), ("ceiling", GAP50), ("x0", "fixed:" + MEASURED), ("xL", GAP50), ("y0", None), ("yL", None))
    allowed = {"x0": ("glass_wool_24k", "fixed:" + CARPET, "fixed:" + MEASURED, "none"),
               "xL": ("glass_wool_48k", "fixed:" + MEASURED)}
    found = rounds.alternatives(surfaces, settings, None, allowed)
    assert [item for item in found if item[0] in ("x0", "xL")] == [
        ("x0", "glass_wool_24k"), ("x0", "fixed:" + CARPET), ("x0", "none"), ("xL", "fixed:" + MEASURED)]
    assert [item for item in found if item[0] not in ("x0", "xL")] == [
        item for item in rounds.alternatives(surfaces, settings) if item[0] not in ("x0", "xL")]
    assert rounds.next_round_bound(surfaces, settings, None, allowed) < rounds.next_round_bound(surfaces, settings)
    assert rounds.target_of("fixed:" + MEASURED, settings) == "fixed:" + MEASURED
    assert rounds.preset_for_target("fixed:" + MEASURED, settings) == "fixed:" + MEASURED


def test_next_round_bound_counts_only_listed_candidates() -> None:
    """抓開下一輪的最壞求值數不看清單（照全部家族＋不貼算）：清單讓候選變少，上限一算多了就該開的輪不開。"""
    settings = _settings()
    surfaces = (("floor", GAP50), ("ceiling", None), ("x0", GAP50), ("xL", GAP50), ("y0", None), ("yL", None))
    allowed = {"floor": ("glass_wool_48k",), "ceiling": ("none", "fixed:" + CARPET), "x0": ("glass_wool_48k", "none"),
               "xL": ("glass_wool_48k",), "y0": ("none",), "yL": ("none",)}
    listed = rounds.next_round_bound(surfaces, settings, None, allowed)
    count = len(rounds.alternatives(surfaces, settings, None, allowed))
    assert count == 2
    assert listed == rounds.template_round_bound(settings, count, rounds.retune_count(settings, count))
    assert listed < rounds.next_round_bound(surfaces, settings, None, None)


def test_swap_to_a_fixed_material_has_no_variables_and_refuses_unlisted_targets() -> None:
    """抓換成固定材料時變數沒拿掉、別面的 θ 被動到、材料不是清單那一份、清單外的目標照樣換。"""
    context = _context({"x0": ("glass_wool_48k", "fixed:" + MEASURED)})
    designs = rounds.designs_for_surfaces(tuple(zip(surface_design.wall_surface_ids(), (None, GAP50, GAP50, GAP50, None, None),
                                                    strict=True)), context)
    theta = descent.snap_to_specs(descent.baseline_theta(designs), designs).theta
    swapped, new_theta = rounds.swap(designs, theta, "x0", "fixed:" + MEASURED, context)
    x0 = swapped[2]
    assert (x0.preset_id, x0.variables, x0.material) == ("fixed:" + MEASURED, (), None)
    assert x0.kept_material == _measured().surface_material()
    assert list(new_theta) == [*theta[:2], *theta[4:]]
    assert rounds.surfaces_of(swapped)[2] == ("x0", "fixed:" + MEASURED)
    with pytest.raises(ValueError, match="准用清單"):
        rounds.swap(designs, theta, "x0", "glass_wool_24k", context)
    back, back_theta = rounds.swap(swapped, new_theta, "x0", "glass_wool_48k", context)
    assert back == designs and len(back_theta) == len(theta)


def test_fixed_target_designs_need_the_material_in_this_search_table() -> None:
    with pytest.raises(ValueError, match="不在這一場的固定材料清單"):
        surface_design.designs_from_presets((("x0", "fixed:" + MEASURED),), _settings(), start_config.presets_table(),
                                    kept={"x0": ConstantImpedance(impedance_pa_s_m=9000.0)})
    with pytest.raises(ValueError, match="要帶那份材料"):
        surface_design.SurfaceDesign("x0", "fixed:x", None, None, (), (), (), None, None, (), None)


# ---- 起跑前的拒收 ----

def _start(allowed: dict[str, tuple[str, ...]], *, fixed: dict[str, str] | None = None,
           caps: dict[str, float] | None = None, x0: str | None = GAP50) -> None:
    surfaces = (("floor", None), ("ceiling", GAP50), ("x0", x0), ("xL", GAP50), ("y0", None), ("yL", None))
    check_allowed_against_start(allowed, surfaces, _settings(), fixed_surfaces=fixed or {}, max_depths=caps or {})


@pytest.mark.parametrize(("allowed", "fixed", "caps", "x0", "words"), [
    ({"floor": ("none",)}, {"floor": "scheme-material"}, {}, GAP50, "是固定面"),
    ({"x0": ("glass_wool_48k", "rock_wool_60k")}, {}, {}, GAP50, "不認識的家族"),
    ({"x0": ("glass_wool_24k", "none")}, {}, {}, GAP50, "起跑是 glass_wool_48k"),
    ({"floor": ("glass_wool_24k",)}, {}, {}, GAP50, "起跑是 none"),
    ({"x0": ("glass_wool_48k",)}, {}, {}, "fixed:" + CARPET, "不能直接寫固定材料")])
def test_start_refuses_lists_that_break_the_start_configuration(
        allowed: dict[str, tuple[str, ...]], fixed: dict[str, str], caps: dict[str, float], x0: str, words: str) -> None:
    with pytest.raises(ValueError, match=words):
        _start(allowed, fixed=fixed, caps=caps, x0=x0)


def test_start_accepts_a_list_that_contains_the_start_target() -> None:
    _start({"x0": ("glass_wool_48k", "fixed:" + CARPET), "floor": ("none", "fixed:" + MEASURED), "xL": ("glass_wool_48k",)},
           caps={"ceiling": 0.15})


# ---- 固定材料從哪來、快照 ----

def test_fixed_candidates_resolve_user_then_builtin_and_refuse_the_rest() -> None:
    """抓使用者的與內建的取錯、可最佳化材料被當成固定材料、不存在的悄悄略過。"""
    table = materials.with_user_presets(start_config.presets_table(), (_optimizable(),))
    found = materials.fixed_candidates(("fixed:" + MEASURED, "fixed:" + CARPET), table, (_measured(),))
    assert [item.id for item in found] == ["fixed:" + CARPET, "fixed:" + MEASURED]
    carpet = next(preset for preset in start_config.presets_table() if preset.id == CARPET)
    assert found[0].material == carpet.material
    assert found[1].material == _measured().surface_material().model_dump(mode="json")
    for target in ("fixed:rock_wool_60k", "fixed:no_such_panel"):
        with pytest.raises(materials.MaterialsRefused, match="不在材料庫"):
            materials.fixed_candidates((target,), table, (_measured(),))


def test_factory_takes_measured_tables_and_notes_the_ones_without_imaginary_parts() -> None:
    """抓六類工廠仍拒收實測阻抗表當固定材料（#1082 段 2-3d 起照收），或沒有虛部的那一筆沒標「近似」、有虛部的也標了。"""
    from aosr.gradient.impedance_angles import design_materials

    table: tuple[materials.PresetMaterial, ...] = (*start_config.presets_table(), *materials.fixed_candidates(
        ("fixed:" + MEASURED,), start_config.presets_table(), (_measured(),)))
    (material,) = design_materials((surface_design.fixed_candidate_design("x0", "fixed:" + MEASURED, {p.id: p for p in table}, "rigid"),))
    assert material == _measured().surface_material()
    assert materials.approximate_notes((_measured(), _built())) == ()
    (note,) = materials.approximate_notes((_measured(imaginary=False), _built()))
    assert MEASURED in note and "沒有虛部" in note and "純實數" in note and note.endswith("近似")


def test_snapshot_without_fixed_materials_stays_v1_and_v2_round_trips(tmp_path: Path) -> None:
    """抓沒有固定材料也升 v2（2-3a 的資料夾名就變了）、v2 讀不回固定材料、2-3a 寫的 v1 讀不回來。"""
    v1 = materials.snapshot_bytes((_optimizable(),))
    assert json.loads(v1)["format_version"] == "aosr.material_gradient_materials.v1" and "fixed" not in json.loads(v1)
    legacy = materials.MaterialsSnapshot(format_version="aosr.material_gradient_materials.v1", materials=(_optimizable(),))
    assert v1 == (json.dumps(legacy.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    path = tmp_path / "materials.json"
    path.write_bytes(v1)
    assert materials.read_snapshot_entries(path, hashlib.sha256(v1).hexdigest()) == materials.Snapshot((_optimizable(),), ())
    v2 = materials.snapshot_bytes((), (_measured(),))
    path.write_bytes(v2)
    assert json.loads(v2)["format_version"] == "aosr.material_gradient_materials.v2"
    assert materials.read_snapshot_entries(path, hashlib.sha256(v2).hexdigest()) == materials.Snapshot((), (_measured(),))
    assert materials.user_fixed_entries([MEASURED, CARPET], (_optimizable(), _measured())) == (_measured(),)


# ---- 網頁 ----

def test_zone_design_lists_only_for_search_zones_and_old_files_keep_their_bytes() -> None:
    assert ZoneDesign(mode="search").model_dump_json() == '{"mode":"search"}'
    with pytest.raises(ValidationError, match="只給交給搜尋的區"):
        ZoneDesign(mode="fixed", allowed=("none",))
    with pytest.raises(ValidationError, match="有重複"):
        ZoneDesign(mode="search", allowed=("none", "none"))
