"""最佳化材料除了棉厚與空腔，其他可調參數也接進梯度搜尋（#1564，老闆 12-03「靠，居然不會最佳化」）。

先接板厚（薄板、開縫板、圓孔板的板厚），同一套也接槽寬、槽距、孔徑、孔距；每個參數都有下限、**不准到零**，
梯度走到下限就停（跟棉厚、空腔一樣）。板厚算進總深度；板重跟著板厚走（同一種板，密度不變）。
舊家族（只有棉厚與空腔）的設定指紋、設計與匯出逐位不變。

這一支在父行程、不求值（numpy 的投影、取規格、匯出）；要雙精度求值的（下降停在下限、板重跟著板厚的可微樣板）
在 ``_material_gradient_extras_probe.py`` 子行程。
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np
import pytest
from pydantic import ValidationError

from aosr.config.construction_presets import load_construction_presets
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings
from aosr.config.paths import config_path
from aosr.gradient import material_gradient as search
from aosr.gradient import run
from aosr.gradient.depth_fit import ZoneRange, family_fit, family_shallowest_m
from aosr.gradient.endpoint import materials_from_surfaces
from aosr.gradient.fixed_surfaces import designs_with_ranges
from aosr.materials.construction_models import Assembly, BoardLayer, PorousLayer, SlottedLayer
from aosr.materials.search_library import LibraryPreset
from aosr.runtime import child_process_env, configure_jax
from tests.engine._cpu_pins import forward_cpu_pins
from tests.engine._material_gradient_legacy import before_150mm_settings

PROBE = Path(__file__).with_name("_material_gradient_extras_probe.py")
PLATE = "plate_wool_gap"
SLOT = "slot_wool_gap"
# 改動前（主線 5e97569）正式設定的兩個指紋：舊家族多了「其他可調參數」這一格的寫法，指紋一個位元都不准動。
FINGERPRINT = "31205e0e4a0799088f0ec74a8355d4d5849c7f7ee6b878f23116cef626b998d8"
FULL_FINGERPRINT = "de57fa278ceba971b74d964a4f220665271babcab3ecfe2a0c1d9410b990bbe9"

_WOOL = {"kind": "porous", "model": "komatsu", "material_class": "fibrous", "thickness_m": 0.05,
         "flow_resistivity_pa_s_m2": 19100.0}
PRESETS: dict[str, dict[str, object]] = {
    # 1 mm 鋼板（面密度 7.85）＋5 cm 棉＋5 cm 空腔：板厚是第一層的 thickness_m。
    PLATE: {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "board", "surface_mass_kg_m2": 7.85, "resistance_pa_s_m": 0.0, "thickness_m": 0.001},
        _WOOL, {"kind": "air", "thickness_m": 0.05}]},
    # 12 mm 開縫板（縫寬 5 mm、縫距 30 mm）＋5 cm 棉＋5 cm 空腔。
    SLOT: {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "slotted", "thickness_m": 0.012, "slot_width_m": 0.005, "slot_spacing_m": 0.03},
        _WOOL, {"kind": "air", "thickness_m": 0.05}]},
}
PLATE_EXTRA = {"layer": 1, "field": "thickness_m", "range_m": [0.0005, 0.003],
               "choices_m": [0.0005, 0.001, 0.002, 0.003], "initial_m": 0.001}
SLOT_EXTRAS = [
    {"layer": 1, "field": "thickness_m", "range_m": [0.009, 0.018], "choices_m": [0.009, 0.012, 0.018], "initial_m": 0.012},
    {"layer": 1, "field": "slot_width_m", "range_m": [0.003, 0.01], "initial_m": 0.005},
    {"layer": 1, "field": "slot_spacing_m", "range_m": [0.02, 0.05], "initial_m": 0.03},
]


def _family(preset: str, extras: list[dict[str, object]], *, max_total: float = 0.2) -> dict[str, object]:
    fixed = 0.012 if preset == SLOT and not any(item["field"] == "thickness_m" for item in extras) else 0.0
    return {"id": preset.removesuffix("_gap"), "presets": [preset], "thicknesses_m": [0.05, 0.1], "fixed_depth_m": fixed,
            "cavity_range_m": [0.0, 0.15], "max_total_depth_m": max_total, "template_preset": preset,
            "initial_thickness_m": 0.05, "initial_cavity_m": 0.05, "extra": extras}


def _base() -> MaterialGradientSettings:
    return load_material_gradient_settings(config_path("material_gradient.toml"))


def _settings(*families: dict[str, object]) -> MaterialGradientSettings:
    content = _base().model_dump(mode="python")
    content["family"] = [*content["family"], *families]
    return MaterialGradientSettings.model_validate(content)


def _presets() -> tuple[LibraryPreset, ...]:
    return tuple(LibraryPreset(id=name, material=material) for name, material in PRESETS.items())


def _designs(settings: MaterialGradientSettings, preset: str) -> tuple[search.SurfaceDesign, ...]:
    """六面：第一面貼 ``preset``，其餘剛性（合成題，不求值）。"""
    return search.wall_designs_from_presets((preset, None, None, None, None, None), settings, _presets())


def test_old_settings_fingerprints_do_not_move() -> None:
    """舊家族沒有其他可調參數：寫出來沒有這一格，兩個指紋逐位等於改動前。#2162 起正式設定多了 150 mm 這一格合法厚度，
    指紋本來就要變；把那一格拿掉重算仍等於改動前——變的只有它（施工清單寫字用的疊層登記不進指紋）。"""
    settings = _base()
    before = before_150mm_settings(settings)
    assert settings.stacked and before.fingerprint == FINGERPRINT and before.full_fingerprint == FULL_FINGERPRINT
    assert settings.fingerprint != FINGERPRINT and settings.full_fingerprint != FULL_FINGERPRINT
    assert all("extra" not in family for family in settings.model_dump(mode="json")["family"])


@pytest.mark.parametrize("low", [0.0, -0.001])
def test_every_extra_parameter_has_a_floor_above_zero(low: float) -> None:
    """老闆 12-03：每個參數都有下限，不准到零。下限寫 0 或負的，設定就拒收。"""
    extra = {**PLATE_EXTRA, "range_m": [low, 0.003], "choices_m": None}
    with pytest.raises(ValidationError, match="不准到零"):
        _settings(_family(PLATE, [extra]))


def test_extra_parameter_must_be_one_the_search_knows() -> None:
    """只收板厚、槽寬、槽距、孔徑、孔距；棉厚與空腔本來就是那兩格，不准再列一次。"""
    with pytest.raises(ValidationError, match="flow_resistivity_pa_s_m2"):
        _settings(_family(PLATE, [{**PLATE_EXTRA, "field": "flow_resistivity_pa_s_m2"}]))


def test_plate_thickness_is_a_design_variable_after_wool_and_cavity() -> None:
    """板厚接在棉厚、空腔之後，盒界就是那一格的範圍（下限 0.5 mm，不是 0）。"""
    design = _designs(_settings(_family(PLATE, [PLATE_EXTRA])), PLATE)[0]
    assert design.variables == ("layer2.thickness_m", "layer3.thickness_m", "layer1.thickness_m")
    assert design.lower == (0.05, 0.0, 0.0005)
    assert design.upper == (0.1, 0.15, 0.003)
    assert search.design_names(_designs(_settings(_family(PLATE, [PLATE_EXTRA])), PLATE)) == (
        "floor.layer2.thickness_m", "floor.layer3.thickness_m", "floor.layer1.thickness_m")
    theta = search.baseline_theta((design,))
    assert theta.tolist() == [0.05, 0.05, 0.001]


def test_old_family_design_is_unchanged() -> None:
    """舊家族的設計只有棉厚與空腔兩格，沒有其他參數。"""
    design = search.wall_designs_from_presets(("glass_wool_48k_50mm_gap50", None, None, None, None, None), _base(),
                                              load_construction_presets(config_path("construction_presets.toml")))[0]
    assert design.variables == ("layer1.thickness_m", "layer2.thickness_m")
    assert design.extras == ()
    assert search.depth_limits((design,))[0].max_total_m == 0.3


def test_slot_corners_must_all_be_legal() -> None:
    """槽寬的上限碰到槽距的下限（範圍角上槽比縫距寬）就拒收，講白話；不會讓搜尋走進不合法的板。"""
    bad = [SLOT_EXTRAS[0], {**SLOT_EXTRAS[1], "range_m": [0.003, 0.025]}, SLOT_EXTRAS[2]]
    with pytest.raises(ValueError, match="範圍的角上"):
        _designs(_settings(_family(SLOT, bad)), SLOT)


def test_slot_parameters_are_design_variables() -> None:
    design = _designs(_settings(_family(SLOT, SLOT_EXTRAS)), SLOT)[0]
    assert design.variables == ("layer2.thickness_m", "layer3.thickness_m", "layer1.thickness_m",
                                "layer1.slot_width_m", "layer1.slot_spacing_m")
    assert design.lower[2:] == (0.009, 0.003, 0.02)
    # 板厚算進總深度，槽寬與槽距不算。
    assert [extra.depth for extra in design.extras] == [True, False, False]


def test_fixed_plate_depth_counts_toward_the_total() -> None:
    """板厚不調時，那一片板的厚度照樣佔總深度：棉＋空腔只剩上限減板厚。"""
    design = _designs(_settings(_family(SLOT, SLOT_EXTRAS[1:])), SLOT)[0]
    limit = search.depth_limits((design,))[0]
    assert limit.max_total_m == pytest.approx(0.2 - 0.012, abs=1e-15)
    assert limit.max_total_m <= 0.2 - 0.012


def test_projection_keeps_plate_inside_its_floor_and_the_total_depth() -> None:
    """投影：板、棉、空腔一起往外推，投回來總深不超過上限、板不低於下限。"""
    designs = _designs(_settings(_family(PLATE, [PLATE_EXTRA], max_total=0.12)), PLATE)
    lower, upper = search.design_bounds(designs)
    moved = np.asarray([0.2, 0.2, -0.01])
    projected = search.project_to_limits(moved, lower, upper, search.depth_limits(designs))
    assert projected[2] >= 0.0005
    assert projected[0] + projected[1] + projected[2] <= 0.12
    assert np.all(projected >= lower) and np.all(projected <= upper)
    # 往裡推的點不動。
    inside = np.asarray([0.06, 0.03, 0.002])
    assert search.project_to_limits(inside, lower, upper, search.depth_limits(designs)).tolist() == inside.tolist()


def _exact_projection(moved: np.ndarray, lower: np.ndarray, upper: np.ndarray, top: float) -> list[Fraction]:
    """參考答案：盒界 ∩「加起來 ≤ 上限」的最近點，用分數精確算。x(λ)＝clip(y − λ, 下, 上) 的加總是分段直線，
    在轉折點之間解「加總＝上限」那一段。"""
    y, low, high = ([Fraction(float(value)) for value in array] for array in (moved, lower, upper))
    target = Fraction(top)

    def point(step: Fraction) -> list[Fraction]:
        return [min(max(value - step, a), b) for value, a, b in zip(y, low, high, strict=True)]

    if sum(point(Fraction(0))) <= target:
        return point(Fraction(0))
    breaks = sorted({value - bound for value, a, b in zip(y, low, high, strict=True) for bound in (a, b)} | {Fraction(0)})
    for left, right in itertools.pairwise(breaks):
        if right < 0:
            continue
        left = max(left, Fraction(0))
        upper_sum, lower_sum = sum(point(left)), sum(point(right))
        if lower_sum <= target <= upper_sum:
            step = left if upper_sum == lower_sum else left + (upper_sum - target) * (right - left) / (upper_sum - lower_sum)
            return point(step)
    raise AssertionError("找不到投影")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_projection_is_the_nearest_point(dtype: type[np.floating]) -> None:
    """投影是盒界 ∩ 總深度的最近點：跟分數精確算的參考答案差不到幾個捨入（點推得再遠也一樣，單雙精度都考）。"""
    designs = _designs(_settings(_family(PLATE, [PLATE_EXTRA], max_total=0.12)), PLATE)
    lower, upper = (bound.astype(dtype) for bound in search.design_bounds(designs))
    limits = search.depth_limits(designs)
    top = float(dtype(0.12))
    rng = np.random.default_rng(1564)
    for reach in (0.05, 1.0, 10.0):
        for _ in range(200):
            moved = rng.uniform(lower - reach, upper + reach).astype(dtype)
            projected = search.project_to_limits(moved, lower, upper, limits)
            exact = _exact_projection(moved, lower, upper, top)
            gap = max(abs(Fraction(float(value)) - want) for value, want in zip(projected, exact, strict=True))
            assert gap <= 8 * Fraction(float(np.spacing(dtype(0.12)))), (reach, moved.tolist(), projected.tolist())
            assert search.limit_total(projected, limits[0]) <= dtype(0.12)


def test_two_plate_thicknesses_on_the_depth_edge_snap_and_retune() -> None:
    """兩片板的板厚都給程式調、棉加兩片板剛好塞滿上限：取規格與重調都要算得完（空腔往下退不准一個捨入一個捨入地走）。"""
    two: dict[str, object] = {"kind": "assembly", "backing": "rigid", "layers": [
        {"kind": "slotted", "thickness_m": 0.0085, "slot_width_m": 0.005, "slot_spacing_m": 0.03},
        {"kind": "board", "surface_mass_kg_m2": 7.85, "resistance_pa_s_m": 0.0, "thickness_m": 0.018},
        _WOOL | {"thickness_m": 0.075}, {"kind": "air", "thickness_m": 0.05}]}
    extras = [{"layer": 1, "field": "thickness_m", "range_m": [0.004, 0.02], "initial_m": 0.0085},
              {"layer": 2, "field": "thickness_m", "range_m": [0.004, 0.02], "initial_m": 0.018}]
    family = _family("two", extras, max_total=0.1015) | {"id": "two_plates", "thicknesses_m": [0.05, 0.075],
                                                         "initial_thickness_m": 0.075, "initial_cavity_m": 0.0}
    settings = _settings(family)
    designs = search.wall_designs_from_presets(("two", None, None, None, None, None), settings,
                                               (*_presets(), LibraryPreset(id="two", material=two)))
    theta = np.asarray([0.075, 0.0, 0.0085, 0.018])
    assert search.is_feasible(theta, designs)
    lower, upper = search.retune_bounds(theta, designs)
    assert lower[1] == 0.0 and search.limit_total(np.asarray([0.075, upper[1], 0.0085, 0.018]),
                                                  search.depth_limits(designs)[0]) <= 0.1015
    snapped = search.snap_to_specs(np.asarray([0.075, 0.001, 0.0085, 0.018]), designs)
    assert search.is_feasible(snapped.theta, designs)
    for dtype in (np.float64, np.float32):
        for value in np.linspace(0.004, 0.02, 33):
            room = dtype(0.1015) - dtype(0.075) - dtype(value)
            if not search.fits_with(dtype(0.1015), dtype(0.075), dtype(0.0), [dtype(value), dtype(room)]):
                continue
            cavity = search.cavity_with(dtype(0.1015), dtype(0.075), dtype(0.15), dtype(0.0), [dtype(value), dtype(room)])
            assert dtype(0.075) + cavity + dtype(value) + dtype(room) <= dtype(0.1015)


def test_zone_range_keeps_the_plate_bounds() -> None:
    """分區頁收窄棉厚、空腔時，板厚的盒界照家族的（不准被丟掉）。"""
    settings = _settings(_family(PLATE, [PLATE_EXTRA]))
    designs = _designs(settings, PLATE)
    narrowed = designs_with_ranges(designs, settings, {designs[0].surface_id: {"plate_wool": ZoneRange(porous_m=(0.05, 0.05))}})
    assert narrowed[0].lower == (0.05, 0.0, 0.0005) and narrowed[0].upper == (0.05, 0.15, 0.003)
    assert narrowed[0].extras == designs[0].extras


def test_snap_takes_plate_specs_and_keeps_the_total() -> None:
    """取規格：板厚取最近的產品規格，棉取合法厚度，空腔切到上限減板與棉。"""
    designs = _designs(_settings(_family(PLATE, [PLATE_EXTRA], max_total=0.12)), PLATE)
    snapped = search.snap_to_specs(np.asarray([0.07, 0.04, 0.0013]), designs)
    assert snapped.theta[2] == 0.001
    assert snapped.theta[0] == 0.05
    assert snapped.theta[1] == 0.04
    assert search.is_feasible(snapped.theta, designs)
    # 板厚不是規格值就不可行。
    assert not search.is_feasible(np.asarray([0.05, 0.04, 0.0013]), designs)
    # 推到上限：板、棉、空腔加起來不超過 0.12。
    full = search.snap_to_specs(np.asarray([0.1, 0.0, 0.003]), designs)
    assert full.theta.sum() <= 0.12
    assert search.is_feasible(full.theta, designs)


def test_retune_keeps_spec_parameters_and_frees_continuous_ones() -> None:
    """重調：有規格的（板厚、棉厚）釘住；連續的（空腔、槽寬、槽距）可以動，空腔上界收在總深度裡。"""
    designs = _designs(_settings(_family(SLOT, SLOT_EXTRAS, max_total=0.15)), SLOT)
    theta = search.snap_to_specs(np.asarray([0.05, 0.08, 0.012, 0.006, 0.03]), designs).theta
    lower, upper = search.retune_bounds(theta, designs)
    assert (lower[0], upper[0]) == (theta[0], theta[0])
    assert (lower[2], upper[2]) == (theta[2], theta[2])
    assert (lower[3], upper[3]) == (0.003, 0.01)
    assert (lower[4], upper[4]) == (0.02, 0.05)
    assert upper[1] <= 0.15 - theta[0] - theta[2]


def test_exported_material_carries_the_searched_plate() -> None:
    """匯出：板厚換成搜到的值，板重跟著板厚等比例走（同一種板）；開縫板的槽寬與槽距也換。"""
    settings = _settings(_family(PLATE, [PLATE_EXTRA]), _family(SLOT, SLOT_EXTRAS))
    plate = _designs(settings, PLATE)
    theta = np.asarray([0.1, 0.05, 0.002])
    material = cast(Assembly, next(iter(materials_from_surfaces(plate, theta, settings).values())))
    board = material.layers[0]
    assert isinstance(board, BoardLayer)
    assert board.thickness_m == 0.002
    assert board.surface_mass_kg_m2 == pytest.approx(15.7, rel=1e-12)
    assert isinstance(material.layers[1], PorousLayer) and material.layers[1].thickness_m == 0.1
    slot = _designs(settings, SLOT)
    material = cast(Assembly, next(iter(materials_from_surfaces(
        slot, np.asarray([0.05, 0.05, 0.018, 0.004, 0.025]), settings).values())))
    panel = material.layers[0]
    assert isinstance(panel, SlottedLayer)
    assert (panel.thickness_m, panel.slot_width_m, panel.slot_spacing_m) == (0.018, 0.004, 0.025)


def _probe(tmp_path: Path) -> dict[str, object]:
    env = forward_cpu_pins(child_process_env(threads=1))
    configure_jax(platforms="cpu", enable_x64=True, env=env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = str(tmp_path)
    output, setup = tmp_path / "result.json", tmp_path / "setup.json"
    setup.write_text(json.dumps({"presets": PRESETS, "plate": _family(PLATE, [PLATE_EXTRA], max_total=0.12),
                                 "slot": _family(SLOT, SLOT_EXTRAS)}))
    process = subprocess.run([sys.executable, str(PROBE), str(setup), str(output)], cwd=tmp_path, env=env,
                             capture_output=True, text=True, timeout=600)
    assert process.returncode == 0, process.stdout + process.stderr
    return cast(dict[str, object], json.loads(output.read_text()))


def test_descent_moves_the_plate_and_stops_at_its_floor(tmp_path: Path) -> None:
    """雙精度下降（子行程）：目標往薄推，板厚停在下限 0.5 mm、不到零；往厚推，總深度守在上限內；
    板重跟著板厚的可微樣板跟產品入口同一個阻抗、梯度對中央差分。"""
    result = _probe(tmp_path)
    thinner = cast(list[float], result["thinner"])
    assert thinner[2] == 0.0005 and thinner[2] > 0.0
    assert thinner[0] == 0.05 and thinner[1] == 0.0
    thicker = cast(list[float], result["thicker"])
    assert sum(thicker) <= 0.12
    assert thicker[2] > 0.001, "往厚推，板厚要真的動"
    slot = cast(list[float], result["slot_thinner"])
    assert slot[2:] == [0.009, 0.003, 0.02]
    assert cast(float, result["impedance_rel"]) < 1e-12
    assert cast(float, result["gradient_rel"]) < 1e-5
    assert cast(bool, result["mass_changes_impedance"])


def test_zone_cap_counts_the_thinnest_plate() -> None:
    """分區頁的深度上限判「放不放得下」時，最薄的板（板厚下限）與不調的板也算進最淺排法。"""
    settings = _settings(_family(PLATE, [PLATE_EXTRA]), _family(SLOT, SLOT_EXTRAS[1:]))
    plate, slot = settings.family_by_id("plate_wool"), settings.family_by_id("slot_wool")
    assert family_shallowest_m(plate) == pytest.approx(0.05 + 0.0 + 0.0005)
    assert family_shallowest_m(slot) == pytest.approx(0.05 + 0.0 + 0.012)
    assert not family_fit(plate, 0.0502).usable
    assert family_fit(plate, 0.0505).usable
    assert not family_fit(slot, 0.061).usable


class _Layout(NamedTuple):
    surfaces: tuple[tuple[str, str | None], ...]
    variable_names: tuple[str, ...]


def test_result_lists_the_searched_plate_and_slots() -> None:
    """結果檔每面多記搜到的其他參數（變數名 → 值）；舊家族沒有這一格、寫出時也不寫。"""
    settings = _settings(_family(SLOT, SLOT_EXTRAS))
    designs = _designs(settings, SLOT)
    layout = _Layout(tuple((design.surface_id, design.preset_id) for design in designs), search.design_names(designs))
    specs = run.surface_specs(layout, [0.05, 0.05, 0.018, 0.004, 0.025], settings=settings)
    assert specs[0].extras == {"layer1.thickness_m": 0.018, "layer1.slot_width_m": 0.004, "layer1.slot_spacing_m": 0.025}
    assert (specs[0].thickness_m, specs[0].cavity_m) == (0.05, 0.05)
    assert "extras" not in specs[1].model_dump()


def test_endpoint_report_writes_extras_only_when_there_are_some() -> None:
    """終點報告的每面：舊家族照舊五格（報告位元組不變），有板厚的面多第六格、讀回相同。"""
    from aosr.gradient.endpoint_run import EndpointRecord
    from tests.engine._endpoint_v4_snapshot import SNAPSHOT_JSON

    document = cast(dict[str, dict[str, list[list[object]]]], json.loads(SNAPSHOT_JSON)["record"])
    assert EndpointRecord.model_validate(document).model_dump(mode="json")["report"]["surfaces"] == document["report"]["surfaces"]
    document["report"]["surfaces"][0] = [*document["report"]["surfaces"][0], [["layer1.thickness_m", 0.002]]]
    record = EndpointRecord.model_validate(document)
    assert record.report.surfaces[0].extras == (("layer1.thickness_m", 0.002),)
    assert record.model_dump(mode="json")["report"]["surfaces"] == document["report"]["surfaces"]


def test_five_variable_slotted_family_writes_and_reads_template_ledger(tmp_path: Path) -> None:
    """3a 替-16：開縫板（棉＋空腔＋板厚＋縫寬＋縫距，一面五個變數）的快速評分與候選重調要能寫進並讀回換樣板帳本。"""
    from aosr.gradient import template_ledger as tl
    from aosr.gradient import template_rounds as tr
    from tests.engine._material_gradient_templates_probe import kept_walls, synthetic_header
    from tests.engine._six_search_helpers import expand_components

    settings = _settings(_family(SLOT, SLOT_EXTRAS))
    designs = _designs(settings, SLOT)
    surfaces = tuple((design.surface_id, design.preset_id) for design in designs)
    names = search.design_names(designs)
    assert len(names) == 5
    theta = np.asarray([0.05, 0.05, 0.012, 0.005, 0.03], dtype=np.float64)
    components = expand_components(2.0, 2.0, (2.0, 1.0, 0.25))
    score = tr.QuickScore("floor", "slot_wool", surfaces, names, theta, 2.0, 2.0, components, 0.1)
    qrow = tl.quick_row(0, 0, score)
    assert qrow.variable_names == names and qrow.swapped_retunable is True
    start_surfaces = (("floor", None), *surfaces[1:])
    header = synthetic_header(settings, start_surfaces, kept_walls([20000.0] * 6))
    origin = tl.TemplateStart(start_surfaces, (), 4.0, 4.0, expand_components(4.0, 4.0, (4.0, 2.0, 0.5)))
    baseline = search.DescentResult(
        np.asarray([], dtype=np.float64),
        (search.DescentStep(0, (), 4.0, 4.0, origin.components, 0.0, 0.0, 0.05),),
        search.STOP_STEP, 0.0, 1)
    cand = search.DescentResult(
        theta,
        (search.DescentStep(0, tuple(float(v) for v in theta), 2.0, 2.0, components, 0.0, 0.0, 0.05),),
        search.STOP_STEP, 0.0, 1)
    path = tmp_path / "templates.jsonl"
    tl.create_template_ledger(path, header)
    rows = (qrow, *tl.segment_rows(baseline, "baseline_retune", 1, round=0, surfaces=start_surfaces, variable_names=()),
            *tl.segment_rows(cand, "candidate_retune", 2, round=0, surfaces=surfaces, variable_names=names,
                             candidate=score.candidate_id))
    tl.append_template_rows(path, header, rows, start=origin)
    _, loaded = tl.read_template_ledger(path, expected_header=header, start=origin)
    assert loaded[2].phase == "candidate_retune" and loaded[2].variable_names == names


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("over", [0.0, 0.02])
def test_wool_upper_bound_counts_the_layers_in_front(fixed: bool, over: float) -> None:
    """#2162：棉前面有開縫板的家族，扣完板厚再判最厚合法規格。板厚可調（最薄 9 mm）與不調（12 mm）兩種都核：
    上限剛好等於「100 mm 棉＋板」時停在 100 mm，再多 20 mm 也不走到買不到的厚度；少 1 mm 就退到 50 mm。
    只拿棉厚比上限會讓少 1 mm 那一組照樣走到 100 mm。"""
    from aosr.gradient.fixed_surfaces import designs_with_max_depths

    extras = SLOT_EXTRAS[1:] if fixed else SLOT_EXTRAS
    plate = 0.012 if fixed else 0.009
    settings = _settings(_family(SLOT, extras) | {"thicknesses_m": [0.05, 0.1, 0.15]})
    designs = _designs(settings, SLOT)
    roomy = designs_with_max_depths(designs, settings, {"floor": round(0.1 + plate + over, 6)})[0]
    assert roomy.upper[0] == 0.1 and roomy.legal_thicknesses_m == (0.05, 0.1)
    assert roomy.lower[1:] == designs[0].lower[1:] and roomy.upper[1:] == designs[0].upper[1:]
    tight = designs_with_max_depths(designs, settings, {"floor": round(0.1 + plate - 0.001, 6)})[0]
    assert tight.upper[0] == 0.05 and tight.legal_thicknesses_m == (0.05,)
