"""第三階段搜尋吃材料庫（#1082 段 2-3a）考卷。

- 沒有使用者可最佳化材料：設定、構造清單、指紋、資料夾名、``project.json`` 一個位元都不動（資料夾名釘主線 b4358482 算的值）。
- 使用者可最佳化材料一筆一個家族接在設定檔家族後面：起跑、換樣板、結果重建、終點核身分都走同一份構造清單；
  不給那份清單（只拿產品構造預設）就重建不出來——考的就是每一個讀的人都接上了資料夾裡的快照。
- 快照：開跑寫進資料夾、進資料夾名；之後改網頁的材料庫不影響這一場；快照被改過就拒收。
- 開跑前拒收：固定材料當家族、掛構造預設（不存在的與存在的各講各的）、材料庫讀不進來、物理拒算的流阻（雙精度子行程）。
- 網頁：選使用者家族、固定材料拒收、讀不進來拒收；有使用者材料才帶 ``--materials``（工作資料夾裡一份複本）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from pydantic import TypeAdapter

from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.config.product_air import product_air_environment
from aosr.geometry.shoebox import Wall
from aosr.gradient import material_checks
from aosr.gradient import start_config
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.gradient import template_rounds as rounds
from aosr.materials import library
from aosr.materials import search_library as materials
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins

USER = "rock_wool_60k"
FIXED = "panel_fixed"
PROBE = Path(__file__).with_name("_material_gradient_library_probe.py")
_ENTRY: TypeAdapter[library.LibraryEntry] = TypeAdapter(library.LibraryEntry)


def _optimizable(**changes: object) -> library.OptimizableEntry:
    document: dict[str, object] = {
        "kind": "optimizable", "id": USER, "label": "60K 岩棉（自填）", "provenance": "model", "source": "使用者自填流阻",
        "porous": {"kind": "porous", "thickness_m": 0.05, "flow_resistivity_pa_s_m2": 20000.0, "material_class": "fibrous"},
        "porous_thickness": {"adjustable": True, "range_m": [0.05, 0.1], "choices_m": [0.05, 0.075, 0.1], "initial_m": 0.05},
        "cavity": {"adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.04}, "max_total_depth_m": 0.15}
    document.update(changes)
    return cast(library.OptimizableEntry, _ENTRY.validate_python(document))


def _fixed() -> library.FixedEntry:
    return cast(library.FixedEntry, _ENTRY.validate_python({
        "kind": "fixed", "id": FIXED, "label": "固定吸音板（自填）", "provenance": "model", "source": "自填",
        "material": {"kind": "constant_impedance", "impedance_pa_s_m": 5000.0}}))


def _base() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def _kept() -> dict[Wall, SurfaceMaterial]:
    return {wall: ConstantImpedance(impedance_pa_s_m=12348.0) for wall in Wall.all()}


# ---- 使用者可最佳化材料 → 家族 ----

def test_user_material_becomes_one_appended_family_with_its_own_template() -> None:
    """抓家族換掉設定檔的、厚度空腔上限對錯欄、或樣板不是初值排法。"""
    base, entry = _base(), _optimizable()
    chosen = materials.with_user_materials(base, start_config.presets_table(), (_fixed(), entry))
    assert chosen.settings.family[:-1] == base.family and chosen.entries == (entry,)
    family = chosen.settings.family[-1]
    assert family.model_dump() == {"id": USER, "presets": (USER,), "thicknesses_m": (0.05, 0.075, 0.1),
                                   "cavity_range_m": (0.0, 0.1), "max_total_depth_m": 0.15, "template_preset": USER,
                                   "initial_thickness_m": 0.05, "initial_cavity_m": 0.04}
    assert chosen.presets[:-1] == start_config.presets_table() and chosen.presets[-1].id == USER
    assert chosen.presets[-1].material == library.template_assembly(entry).model_dump(mode="json")
    assert chosen.settings.fingerprint != base.fingerprint
    assert (chosen.settings.descent, chosen.settings.templates) == (base.descent, base.templates)


def test_user_family_defaults_cap_fixed_thickness_and_untuned_cavity() -> None:
    """總深沒寫取層排得出的最深；厚度不能調只有初值一個；空腔初值空白就沒有空腔變數、照實寫一行。"""
    entry = _optimizable(max_total_depth_m=None, cavity={"adjustable": True, "range_m": [0.0, 0.2], "initial_m": None},
                         porous_thickness={"adjustable": False, "range_m": [0.05, 0.05], "initial_m": 0.05})
    chosen = materials.with_user_materials(_base(), start_config.presets_table(), (entry,))
    family = chosen.settings.family[-1]
    assert family.max_total_depth_m == 0.25 and family.thicknesses_m == (0.05,) and family.initial_cavity_m is None
    design, = surface_design.designs_from_presets((("x0", USER),), chosen.settings, chosen.presets)
    assert design.cavity_variable is None and design.lower == design.upper == (0.05,)
    note, = materials.cavity_notes(chosen)
    assert USER in note and "不調它的空腔" in note
    zero = materials.with_user_materials(_base(), start_config.presets_table(), (_optimizable(cavity={
        "adjustable": True, "range_m": [0.0, 0.1], "initial_m": 0.0}),))
    assert zero.settings.family[-1].initial_cavity_m is None and len(materials.cavity_notes(zero)) == 1


def test_user_family_starts_swaps_and_needs_the_folder_table() -> None:
    """抓換樣板沒把使用者家族列進候選、換過去用錯構造，或讀的人只拿產品構造預設。"""
    chosen = materials.with_user_materials(_base(), start_config.presets_table(), (_optimizable(),))
    kept = _kept()
    designs = start_config.designs_for((USER,) * 6, chosen.settings, kept=kept, table=chosen.presets)
    assert all(design.family_id == USER for design in designs)
    with pytest.raises(ValueError, match=f"preset id 不認識：{USER}"):
        start_config.designs_for((USER,) * 6, chosen.settings, kept=kept)
    start = start_config.designs_for(("glass_wool_48k_50mm_gap50",) * 6, chosen.settings, kept=kept, table=chosen.presets)
    assert (start[0].surface_id, USER) in rounds.alternatives(rounds.surfaces_of(start), chosen.settings)
    context = rounds.TemplateContext(chosen.settings, chosen.presets, {w.wall_name(): m for w, m in kept.items()},
                                     lambda designs: pytest.fail("不應求值"))
    swapped, theta = rounds.swap(start, descent.baseline_theta(start), start[0].surface_id, USER, context)
    assert swapped[0].preset_id == USER and swapped[0].material == library.template_assembly(_optimizable())
    assert tuple(float(x) for x in theta[:2]) == (0.05, 0.04)


# ---- 開跑前拒收 ----

@pytest.mark.parametrize(("changes", "message"), [
    ({"preset_members": ["nope_50mm"]}, rf"{USER}.*preset_members.*不存在.*nope_50mm"),
    ({"preset_members": ["glass_wool_48k_50mm"], "template_preset": "glass_wool_48k_50mm"},
     rf"{USER}.*preset_members.*有填.*不能掛構造預設"),
])
def test_user_material_cannot_hang_on_construction_presets(changes: dict[str, object], message: str) -> None:
    with pytest.raises(materials.MaterialsRefused, match=message):
        materials.with_user_materials(_base(), start_config.presets_table(), (_optimizable(**changes),))


def test_fixed_material_is_never_a_family_and_unreadable_library_is_refused(tmp_path: Path) -> None:
    with pytest.raises(materials.MaterialsRefused, match=rf"{FIXED}.*固定材料.*整塊選或不選、不能微調"):
        materials.refuse_fixed_as_family((None, FIXED), (_fixed(),))
    materials.refuse_fixed_as_family((None, USER), (_fixed(), _optimizable()))
    broken = tmp_path / "materials.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(materials.MaterialsRefused, match="使用者材料庫 .* 讀不進來"):
        materials.read_user_entries(broken)
    assert materials.read_user_entries(tmp_path / "absent.json") == ()


def _probe(tmp_path: Path, entries: list[library.LibraryEntry]) -> dict[str, object]:
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(Path(__file__).resolve().parents[2])))
    env["TMPDIR"] = str(tmp_path)
    output = tmp_path / "probe.json"
    request = {"entries": [entry.model_dump(mode="json") for entry in entries], "frequencies_hz": [31.5, 63.0, 125.0]}
    done = subprocess.run([sys.executable, str(PROBE), str(output)], cwd=tmp_path, env=env, capture_output=True, text=True,
                          input=json.dumps(request), timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    return cast(dict[str, object], json.loads(output.read_text(encoding="utf-8")))


def test_physics_refusal_names_the_material_before_the_search_starts(tmp_path: Path) -> None:
    """抓流阻出了小松模型手動試算範圍（3000、80000）存得進材料庫、卻在搜尋半路才壞；好的那筆照常過。"""
    porous = _optimizable().porous.model_dump(mode="json")
    assert _probe(tmp_path, [_optimizable()]) == {"ok": True}
    for flow in (3000.0, 80000.0):
        bad = _optimizable(porous={**porous, "flow_resistivity_pa_s_m2": flow})
        result = _probe(tmp_path, [_fixed(), bad])
        assert result.get("type") == "MaterialsRefused", result
        refused = str(result["refused"])
        assert f"（{USER}）的多孔層（porous）參數物理拒算" in refused and f"{flow:g}" in refused and "流阻" in refused


# ---- 網頁 ----


def test_physics_check_never_blames_the_material_for_missing_double_precision() -> None:
    """pytest 行程刻意不開雙精度：物理檢查要講明是行程設定，不准回「材料參數物理拒算」。"""
    import jax.numpy as jnp

    assert jnp.asarray(0.0).dtype != jnp.float64
    chosen = materials.with_user_materials(_base(), start_config.presets_table(), (_optimizable(),))
    with pytest.raises(RuntimeError, match="沒有開雙精度.*不是材料參數的問題"):
        air, _ = product_air_environment()
        material_checks.check_user_families(chosen, (63.0,), density_kg_m3=air.air_density_kg_m3, sound_speed_m_s=air.sound_speed_m_s)
