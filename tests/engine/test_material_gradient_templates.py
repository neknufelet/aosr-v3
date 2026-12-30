"""換樣板的候選確認迴圈（#561 庚三）：可換的目標、換一面、快速評分與取前幾名、一輪的接受規則、最壞求值數、
五種停止原因、換樣板帳本的寫讀與拒收、每一個列界的接續、重跑逐位相同。

合成目標（探針裡定義：每面加權二次式＋「哪一面換成哪個目標」的偏移表）求值便宜，給列界接續、停止原因、門檻邊界、
求值次數與停止查詢次數用；小房間替身照 ``test_material_gradient`` 衍生的那一份（六面 two_rigid、從預設樣板取規格起跑），
雙精度子行程裡對每個配置重建 ``chain_objective`` 跑整段。雙精度的計算與帳本在子行程（只叫公開入口）；比對與判決在父行程。
可換目標、換一面、最壞求值數、「沒有可換的樣板」與帳本竄改不必求值，父行程直接跑。
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NoReturn, cast

import numpy as np
import pytest

from tests.engine._six_search_helpers import expand_components

from aosr.config.construction_presets import ConstructionPreset
from aosr.config.material_gradient import MaterialGradientSettings, load_material_gradient_settings, target_order
from aosr.config.paths import config_path
from aosr.gradient import descent as descent_rules
from aosr.gradient import surface_design
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import template_ledger as templates
from aosr.gradient import template_rounds as rounds
from aosr.gradient.export_materials import material_digest
from tests.engine._full_operator_cases import operators as operators
from tests.engine._material_gradient_templates_probe import kept_walls
from tests.engine.test_material_gradient import _presets, _settings


GAP50, MM50 = "glass_wool_48k_50mm_gap50", "glass_wool_48k_50mm"
# 六面照 Wall.all()（floor、ceiling、x0、xL、y0、yL）：地板不貼、其他五面 48K 棉板＋5 cm 空腔。
START: list[list[str | None]] = [["floor", None], ["ceiling", GAP50], ["x0", GAP50], ["xL", GAP50], ["y0", GAP50],
                                 ["yL", GAP50]]
KEPT = [20000.0, 21000.0, 22000.0, 23000.0, 24000.0, 25000.0]


def _trials(settings: MaterialGradientSettings) -> int:
    descent = settings.descent
    return sum(1 for power in range(200) if descent.initial_step * descent.backtrack_ratio ** power >= descent.min_step)


def _hand_bound(settings: MaterialGradientSettings, quick: int) -> int:
    """考卷自己數的一輪最壞求值次數：快速評分每個一次；基準與前 min(N, 快速評分數) 個候選各一段重調，
    每段起點 1 次＋K 步 × 每步最多試探數。"""
    if quick == 0:
        return 0
    return quick + (min(settings.templates.max_per_round, quick) + 1) * (1 + settings.retune.steps * _trials(settings))


def _surfaces(value: object) -> rounds.Surfaces:
    return tuple((str(item[0]), item[1]) for item in cast(list[list[str | None]], value))


def _context(settings: MaterialGradientSettings | None = None) -> rounds.TemplateContext:
    """不求值的題用：目標建得出來（整段開頭會為起點配置建一份），一叫就失敗。"""
    def never(_: tuple[surface_design.SurfaceDesign, ...]) -> descent_rules.ChainObjective:
        def objective(theta: object) -> NoReturn:
            raise AssertionError("這一題不該求值")
        return objective
    return rounds.TemplateContext(settings or _settings(), _presets(), kept_walls(KEPT), never)


# ---- 可換的目標、換一面、最壞求值數（不求值，父行程） ----


def test_alternatives_are_other_families_then_none_in_surface_order() -> None:
    """抓漏了「不貼」、沒扣掉自己的家族、不貼的面還換不貼、順序不照面序再目標序（家族照設定檔、不貼最後）。"""
    settings = _settings()
    families = [family.id for family in settings.family]
    assert families == ["glass_wool_48k", "glass_wool_24k", "glass_wool_96k"]
    surfaces = (("floor", None), ("ceiling", GAP50), ("x0", "glass_wool_24k_50mm"), ("xL", "glass_wool_96k_50mm"),
                ("y0", MM50), ("yL", None))
    expected = [("floor", "glass_wool_48k"), ("floor", "glass_wool_24k"), ("floor", "glass_wool_96k"),
                ("ceiling", "glass_wool_24k"), ("ceiling", "glass_wool_96k"), ("ceiling", "none"),
                ("x0", "glass_wool_48k"), ("x0", "glass_wool_96k"), ("x0", "none"),
                ("xL", "glass_wool_48k"), ("xL", "glass_wool_24k"), ("xL", "none"),
                ("y0", "glass_wool_24k"), ("y0", "glass_wool_96k"), ("y0", "none"),
                ("yL", "glass_wool_48k"), ("yL", "glass_wool_24k"), ("yL", "glass_wool_96k")]
    assert list(rounds.alternatives(surfaces, settings)) == expected


def test_family_id_none_is_reserved_for_keeping_the_wall() -> None:
    """抓家族叫 none 也收下（「不貼」的代號被家族佔走：可換目標漏掉那個家族也漏掉不貼、換過去變成不貼）：
    正式設定把第一個家族改名 none，重新驗證就拒收、訊息講明是保留代號。"""
    document = _settings().model_dump()
    document["family"][0]["id"] = "none"
    with pytest.raises(ValueError, match="保留"):
        MaterialGradientSettings.model_validate(document)


def test_target_order_has_no_duplicate_ids() -> None:
    """抓目標代號重複（家族代號撞「不貼」或彼此相撞）：正式設定的目標順序每個代號只出現一次、不貼在最後。"""
    order = target_order(_settings())
    assert len(set(order)) == len(order) and order[-1] == "none"


def _swap_start() -> tuple[tuple[surface_design.SurfaceDesign, ...], np.ndarray]:
    context = _context()
    designs = rounds.designs_for_surfaces(_surfaces(START), context)
    theta = descent_rules.snap_to_specs(descent_rules.baseline_theta(designs), designs).theta
    return designs, np.asarray(theta, dtype=np.float64)


def _values(designs: Sequence[surface_design.SurfaceDesign], theta: np.ndarray) -> dict[str, float]:
    return dict(zip(descent_rules.design_names(designs), (float(value) for value in theta), strict=True))


def test_swap_to_24k_has_no_cavity_and_copies_other_faces_bitwise() -> None:
    """抓換過去沒用家族的樣板與初值、24K 還帶空腔變數、其他面的值沒有逐位照搬、新點不可行。"""
    settings, context = _settings(), _context()
    designs, theta = _swap_start()
    family = settings.family_by_id("glass_wool_24k")
    new_designs, new_theta = rounds.swap(designs, theta, "x0", "glass_wool_24k", context)
    swapped = next(design for design in new_designs if design.surface_id == "x0")
    assert swapped.preset_id == family.template_preset and swapped.cavity_variable is None
    assert len(swapped.variables) == 1 and family.initial_cavity_m is None
    before, after = _values(designs, theta), _values(new_designs, new_theta)
    assert after.pop(f"x0.{swapped.variables[0]}") == family.initial_thickness_m
    assert after == {name: value for name, value in before.items() if not name.startswith("x0.")}
    assert descent_rules.is_feasible(new_theta, new_designs) and new_theta.dtype == theta.dtype


def test_swap_to_none_keeps_scheme_wall_and_none_to_family_uses_initial_values() -> None:
    """抓「不貼」被當成剛性（沒帶方案原本那面的牆）、不貼的面換回家族沒用家族的空腔初值、換成自己沒拒收。"""
    settings, context = _settings(), _context()
    designs, theta = _swap_start()
    to_none, none_theta = rounds.swap(designs, theta, "ceiling", "none", context)
    ceiling = next(design for design in to_none if design.surface_id == "ceiling")
    assert ceiling.preset_id is None and not ceiling.variables
    assert ceiling.kept_material is not None
    assert material_digest(ceiling.kept_material) == material_digest(kept_walls(KEPT)["ceiling"])
    assert len(none_theta) == len(theta) - 2
    family = settings.family_by_id("glass_wool_48k")
    to_48k, theta_48k = rounds.swap(designs, theta, "floor", "glass_wool_48k", context)
    floor = next(design for design in to_48k if design.surface_id == "floor")
    assert floor.preset_id == family.template_preset and floor.cavity_variable is not None
    assert [value for name, value in _values(to_48k, theta_48k).items() if name.startswith("floor.")] == [
        family.initial_thickness_m, family.initial_cavity_m]
    with pytest.raises(ValueError, match="換成自己不是替換"):
        rounds.swap(designs, theta, "x0", "glass_wool_48k", context)


def test_round_bound_matches_hand_count_and_shares_retune_bound() -> None:
    """抓最壞求值數少算基準那一段、進重調數沒跟快速評分數取小、跟庚二各算各的每段重調最壞值。"""
    settings = _settings()
    per_retune = 1 + settings.retune.steps * _trials(settings)
    assert loop.retune_evaluation_bound(settings) == per_retune
    assert loop.round_evaluation_bound(settings, 3) == 1 + 4 * per_retune
    for quick in (0, 1, 2, 3, 18):
        assert rounds.template_round_bound(settings, quick, rounds.retune_count(settings, quick)) == _hand_bound(
            settings, quick)
    assert rounds.next_round_bound(_surfaces(START), settings) == _hand_bound(settings, 18)
    for quick, count in ((3, 0), (3, 4), (0, 1)):
        with pytest.raises(ValueError):
            rounds.template_round_bound(settings, quick, count)


# ---- 小房間替身（雙精度子行程） ----


def _preset_ids(presets: Sequence[ConstructionPreset]) -> set[str]:
    return {preset.id for preset in presets}


def test_family_templates_exist_in_presets() -> None:
    """抓家族的樣板 preset 不在構造預設清單（換過去建不出設計）。"""
    assert {family.template_preset for family in _settings().family} <= _preset_ids(_presets())


def test_family_initial_cavity_outside_its_cavity_range_is_refused_at_settings() -> None:
    """抓 #1468 第三步 3b 14：家族空腔範圍 0～15 cm、換樣板空腔初值 20 cm（棉厚加空腔仍在總深上限內），設定驗證照收，
    要等搜尋後段第一次換到這一族才因「θ 超出盒界」整場失敗。修後建設定那一刻就拒收，句子點名家族。"""
    raw = load_material_gradient_settings(config_path("material_gradient.toml")).model_dump()
    family = next(item for item in raw["family"] if item["id"] == "glass_wool_48k")
    family["cavity_range_m"], family["initial_cavity_m"] = (0.0, 0.15), 0.20
    assert family["initial_thickness_m"] + family["initial_cavity_m"] <= family["max_total_depth_m"]
    with pytest.raises(ValueError, match="glass_wool_48k.*空腔範圍"):
        MaterialGradientSettings.model_validate(raw)


def test_three_variable_plate_wool_cavity_row_passes_template_validation() -> None:
    """3b 03：棉＋空腔＋可調板厚（三格變數）的快速評分列要被換樣板帳本收下，不能被「1～2 格」擋下。"""
    from tests.engine.test_material_gradient_extras import PLATE, PLATE_EXTRA, _designs as _extra_designs
    from tests.engine.test_material_gradient_extras import _family as _extra_family, _settings as _extra_settings

    settings = _extra_settings(_extra_family(PLATE, [PLATE_EXTRA]))
    designs = _extra_designs(settings, PLATE)
    names = descent_rules.design_names(designs)
    assert len(names) == 3
    theta = (0.05, 0.05, 0.001)
    row = templates.TemplateRow.model_validate({
        "step": 0, "phase": "quick_score", "round": 0, "candidate": "floor->plate_wool",
        "surfaces": [(design.surface_id, design.preset_id) for design in designs],
        "variable_names": list(names), "theta_hex": [value.hex() for value in theta],
        "value": 2.0, "screening_total": 2.0, "components": list(expand_components(2.0, 2.0, (1.0, 1.0, 0.0))),
        "gradient_norm": None, "step_size": None, "seconds": 0.1, "stop_reason": None,
        "final_trial_step": None, "evaluations": None, "decision": None, "swapped_retunable": True})
    assert row.variable_names == names and row.swapped_retunable is True
