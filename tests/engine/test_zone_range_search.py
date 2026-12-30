"""每一區自己的可調範圍走進第三階段搜尋（#1199 範圍第 1 支，第 2 單元）：計畫與開跑參數、命令列、起跑的界、
換樣板換進去與換回來、綁定。

數字全是考卷自己編的：材料是內建家族（設定檔 ``material_gradient.toml``：48K、24K、96K 產品厚度都是 0.05／0.1／0.15／0.2，
空腔 0～0.25、總深 0.3；48K 樣板起跑值 0.05／0.05，24K、96K 不調空腔）；房間是 ``_zone_symmetry_room`` 與
``test_gui_gradient_jobs`` 的假房間。"""
from __future__ import annotations

import json
import math
from typing import cast

import numpy as np
import pytest

from aosr.config.capabilities import load_capabilities
from aosr.config.material_gradient import MaterialGradientSettings, target_order
from aosr.config.directivity_defaults import load_directivity_defaults
from aosr.config.paths import config_path
from aosr.geometry.shoebox import Wall
from aosr.gradient import search_steps
from aosr.gradient import start_config
from aosr.gradient import fixed_surfaces as faces
from aosr.gradient import descent
from aosr.gradient import surface_design
from aosr.gradient import material_gradient_loop as loop
from aosr.gradient import template_rounds as rounds
from aosr.gradient.depth_fit import ZoneRange
from aosr.gradient.ties import TieRefused
from aosr.gui import gradient_plan
from aosr.gui.gradient_plan import (
    GradientRequest, PlanRefused, SearchPlan, configuration_arguments, plan_search, plan_symmetry, start_arguments,
    used_ranges,
)
from aosr.gui.zone_design import DesignSettings
from aosr.gui.zone_symmetry import SettingsCheck, symmetry_on
from aosr.materials.construction_models import ConstantImpedance, SurfaceMaterial
from aosr.materials.search_library import PresetMaterial
from aosr.reporting.scheme import Scheme
from tests.engine import _start_designs
from tests.engine._zone_range_control import SETTINGS, WOOL, control_design, control_plan, control_scheme
from tests.engine.test_zone_range import _ranged

PRESET = "glass_wool_48k_50mm_gap50"
DEEP = "demo_wool_48k_200mm_gap250"
WOOL24 = "glass_wool_24k"
FRONT = ("x0@b", "x0@a")
SIDES = ("y0@s", "yL@s")
Record = dict[str, object]


def start_designs(plan: SearchPlan) -> tuple[tuple[surface_design.SurfaceDesign, ...], dict[str, tuple[str, ...]]]:
    """命令列開跑那一組起跑配置（``_start_designs``），計畫的可調範圍一起交進去（控制組那一支只用主線就有的參數）。"""
    return _start_designs.start_designs(control_scheme(), SETTINGS, start_config.presets_table(), plan.presets, mount=plan.request.mount,
                             fixed=dict(plan.fixed_surfaces), caps=dict(plan.max_depths), allowed=dict(plan.allowed),
                             capabilities=load_capabilities(config_path("capabilities.toml")),
                             directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), ties=plan.ties,
                             ranges=plan.ranges)


def _kept() -> dict[Wall, SurfaceMaterial]:
    return {wall: ConstantImpedance(impedance_pa_s_m=12348.0) for wall in Wall.all()}


def _never(_: tuple[surface_design.SurfaceDesign, ...]) -> descent.ChainObjective:
    raise AssertionError("這一題不該建目標")


def _context(ranges: dict[str, dict[str, ZoneRange]], *, caps: dict[str, float] | None = None) -> rounds.TemplateContext:
    names = tuple(wall.wall_name() for wall in Wall.all())
    return rounds.TemplateContext(SETTINGS, start_config.presets_table(), {wall.wall_name(): material for wall, material in _kept().items()},
                                  _never, max_depths=caps, ranges=faces.expanded_ranges(ranges, names) or None)


def _box(design: surface_design.SurfaceDesign) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    return design.lower, design.upper, design.legal_thicknesses_m


def _x0(theta: descent.FloatVector, designs: tuple[surface_design.SurfaceDesign, ...]) -> list[float]:
    offset = sum(len(design.variables) for design in designs[:2])
    return [float(value) for value in theta[offset:offset + len(designs[2].variables)]]


# ---- 起跑：界就是範圍、合法厚度跟著切 ----

def test_zone_range_search_start_bounds_and_legal_thicknesses_are_the_range() -> None:
    """抓起跑設計沒收窄（或只改界沒切合法厚度）：x0 那一面 48K 收窄到棉 0.05～0.1、空腔 0.02～0.08；其他面逐位照舊。"""
    ranges = {"x0": {WOOL: ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.02, 0.08))}}
    designs = start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept(), ranges=ranges)
    plain = start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept())
    assert _box(designs[2]) == ((0.05, 0.02), (0.1, 0.08), (0.05, 0.1))
    assert _box(plain[2]) == ((0.05, 0.0), (0.2, 0.25), (0.05, 0.1, 0.15, 0.2))
    assert designs[:2] + designs[3:] == plain[:2] + plain[3:]
    assert _x0(descent.baseline_theta(designs), designs) == [0.05, 0.05]
    capped = start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept(), ranges=ranges, max_depths={"x0": 0.12})
    # 起跑那一族收窄後最淺 0.05＋0.05 放不進 0.08（沒收窄的最淺 0.05 放得進）：接續重建問題也只走這一支，照收窄後的判拒收。
    with pytest.raises(ValueError, match="面 x0 的深度上限 0.08 m 放不下家族 glass_wool_48k 最淺排法 0.1 m"):
        start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept(), max_depths={"x0": 0.08},
                        ranges={"x0": {WOOL: ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.05, 0.1))}})
    assert _box(capped[2]) == _box(designs[2]) and capped[2].max_total_depth_m == 0.12
    bounds = descent.design_bounds(designs)
    assert bounds[0][4:6].tolist() == [0.05, 0.02] and bounds[1][4:6].tolist() == [0.1, 0.08]


def test_zone_range_search_zoned_plan_carries_the_range_to_the_start_designs() -> None:
    """網頁那條路：設計設定的範圍進計畫（面片代號 → 家族 → 範圍）、開跑參數多一個 ``--range``，命令列開跑那一組
    起跑配置照它收窄；建替身核固定材料那一份參數跟沒寫範圍一樣。"""
    given = {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.08]}
    plan = control_plan(_ranged({"ceiling@c": {"ranges": {WOOL: given}}}))
    assert plan.ranges == {"ceiling@c": {WOOL: ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.08))}}
    arguments = start_arguments(plan)
    assert arguments[arguments.index("--range") + 1] == "ceiling@c=glass_wool_48k:0.05,0.1:0.0,0.08"
    assert arguments.count("--range") == 1 and arguments.index("--range") < arguments.index("--tie")
    assert configuration_arguments(plan) == configuration_arguments(control_plan())
    designs, _ = start_designs(plan)
    ceiling = next(design for design in designs if design.surface_id == "ceiling@c")
    assert _box(ceiling) == ((0.05, 0.0), (0.1, 0.08), (0.05, 0.1))
    assert SearchPlan.model_validate_json(plan.model_dump_json()) == plan
    # 開跑計畫照分區頁標紅那一把擋（同一句、點名哪一區哪一種材料）。
    with pytest.raises(PlanRefused, match="立面圖上標紅.*天花「c」：48K 玻璃棉.*的可調範圍：棉厚 5～40 cm 超出材料頁的範圍.*要放寬請到材料頁改那份材料"):
        control_plan(_ranged({"ceiling@c": {"ranges": {WOOL: {"porous_m": [0.05, 0.4]}}}}))
    with pytest.raises(PlanRefused, match="立面圖上標紅.*左牆「s」：可調範圍的材料 demo_unknown_wool 材料庫裡沒有"):
        control_plan(_ranged({"y0@s": {"ranges": {"demo_unknown_wool": {"porous_m": [0.05, 0.1]}}}}))


def _deep_start() -> tuple[MaterialGradientSettings, tuple[PresetMaterial, ...]]:
    """自編一份 48K 起跑構造「棉 0.2＋空腔 0.25」（總深 0.45，比材料自己的總深 0.3 深；只在這幾題用，不進產品設定）。"""
    table = start_config.presets_table()
    base = next(preset for preset in table if preset.id == PRESET)
    material = cast(dict[str, list[dict[str, object]]], json.loads(json.dumps(base.material)))
    material["layers"][0]["thickness_m"], material["layers"][1]["thickness_m"] = 0.2, 0.25
    family = tuple(item.model_copy(update={"presets": (*item.presets, DEEP)}) if item.id == WOOL else item for item in SETTINGS.family)
    return SETTINGS.model_copy(update={"family": family}), (*table, base.model_copy(update={"id": DEEP, "material": material}))


def test_zone_range_search_start_value_outside_the_range_is_projected_into_it() -> None:
    """抓起跑值在範圍外照樣板值起跑（或拒收）、投影不取規格、投影不管總深：起點照換樣板那一把（盒界 ∩ 總深，再取規格）
    投影進範圍開跑。x0 起跑的 48K（樣板 0.05／0.05）：棉收到 0.1～0.2 → 0.1／0.05；空腔收到 0～0.03 → 0.05／0.03；
    棉 0.1～0.2、空腔 0.08～0.2 → 0.1／0.08。自編的深樣板（0.2／0.25，總深 0.3）棉收到 0.1～0.2 → 先投到斜邊（0.125／0.175）
    再取規格成 0.1、空腔照總深留 0.175（沒範圍的同一面照主線只投斜邊、不取規格）。其他面逐位等於樣板；網頁開跑計畫照收。
    範圍本身不合、固定面給範圍照舊拒收（接續與終點重建問題只走 designs_for）。"""
    for given, expected in ((ZoneRange(porous_m=(0.1, 0.2)), [0.1, 0.05]),
                            (ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.0, 0.03)), [0.05, 0.03]),
                            (ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.08, 0.2)), [0.1, 0.08])):
        ranges = {"x0": {WOOL: given}}
        designs = start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept(), ranges=ranges)
        theta = descent.baseline_theta(designs, faces.ranged_starts(designs, ranges))
        assert faces.ranged_starts(designs, ranges) == {"x0"} and _x0(theta, designs) == expected, given
        assert descent.is_feasible(theta, designs) and sum(expected) <= cast(float, designs[2].max_total_depth_m)
        template = descent.baseline_theta(start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept()))
        assert [value.hex() for index, value in enumerate(theta.tolist()) if index not in (4, 5)] == [
            value.hex() for index, value in enumerate(template.tolist()) if index not in (4, 5)]
        with pytest.raises(ValueError, match="超出盒界"):  # 不投影就是盒界外
            descent.baseline_theta(designs)
    settings, table = _deep_start()
    presets = (PRESET, PRESET, DEEP, PRESET, PRESET, PRESET)
    ranges = {"x0": {WOOL: ZoneRange(porous_m=(0.1, 0.2))}}
    designs = start_config.designs_for(presets, settings, kept=_kept(), table=table, ranges=ranges)
    theta = descent.baseline_theta(designs, faces.ranged_starts(designs, ranges))
    assert _x0(theta, designs) == [0.1, 0.175] and descent.is_feasible(theta, designs)
    plain = start_config.designs_for(presets, settings, kept=_kept(), table=table)
    lower, upper = descent.design_bounds(plain)
    edge = descent.project_to_limits(descent.baseline_theta(plain), lower, upper, descent.depth_limits(plain))
    assert _x0(descent.baseline_theta(plain), plain) == [0.2, 0.25] and _x0(edge, plain) == [0.125, 0.175]
    plan = control_plan(_ranged({"ceiling@c": {"ranges": {WOOL: {"porous_m": [0.1, 0.2]}}}}))
    assert plan.ranges == {"ceiling@c": {WOOL: ZoneRange(porous_m=(0.1, 0.2))}}
    with pytest.raises(ValueError, match="面 x0 的 glass_wool_48k：.*要放寬請到材料頁改那份材料"):
        start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept(), ranges={"x0": {WOOL: ZoneRange(porous_m=(0.05, 0.4))}})
    with pytest.raises(ValueError, match="面 x0 是固定面（不換樣板），不能再給可調範圍"):
        start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept(), fixed_surfaces={"x0": "glass_wool_24k_50mm"},
                        ranges={"x0": {WOOL: ZoneRange(porous_m=(0.05, 0.1))}})


def test_zone_range_search_start_already_inside_the_range_stays_the_template_bit_for_bit() -> None:
    """抓樣板本來就在範圍裡還被動到：x0 的 48K 收窄到棉 0.05～0.1、空腔 0.02～0.08（樣板 0.05／0.05 在裡面），
    加個案上限 0.12（放得下）也一樣：起點逐位等於不寫範圍的樣板起點。只給別一族（24K）範圍的面不投影。"""
    plain = descent.baseline_theta(start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept()))
    inside = {"x0": {WOOL: ZoneRange(porous_m=(0.05, 0.1), cavity_m=(0.02, 0.08))}, "y0": {WOOL24: ZoneRange(porous_m=(0.1, 0.2))}}
    for caps in ({}, {"x0": 0.12}):
        designs = start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept(), ranges=inside, max_depths=caps)
        assert faces.ranged_starts(designs, inside) == {"x0"}
        theta = descent.baseline_theta(designs, faces.ranged_starts(designs, inside))
        assert theta.tobytes() == plain.tobytes() and _x0(theta, designs) == [0.05, 0.05], caps
    assert faces.ranged_starts(start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept()), None) == frozenset()


# ---- 換樣板：換進去、換回來都照範圍 ----

def test_zone_range_search_swap_in_and_back_stay_inside_the_range() -> None:
    """抓換樣板沒套範圍：x0 起跑不貼，換到 48K（範圍棉 0.1～0.2、空腔 0～0.03）家族初值 0.05／0.05 投影進範圍成
    0.1／0.03；換到 24K（範圍棉 0.1～0.2）成 0.1；再換回 48K、換成不貼再換回 48K 都回到同一組界與值。沒寫範圍的 96K 照家族。"""
    ranges = {"x0": {WOOL: ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.0, 0.03)), WOOL24: ZoneRange(porous_m=(0.1, 0.2))}}
    context = _context(ranges)
    designs = start_config.designs_for((PRESET, PRESET, None, PRESET, PRESET, PRESET), SETTINGS, kept=_kept(), ranges=ranges)
    theta = descent.baseline_theta(designs)
    wool, wool_theta = rounds.swap(designs, theta, "x0", WOOL, context)
    assert _box(wool[2]) == ((0.1, 0.0), (0.2, 0.03), (0.1, 0.15, 0.2)) and _x0(wool_theta, wool) == [0.1, 0.03]
    light, light_theta = rounds.swap(wool, wool_theta, "x0", WOOL24, context)
    assert _box(light[2]) == ((0.1,), (0.2,), (0.1, 0.15, 0.2)) and _x0(light_theta, light) == [0.1]
    back, back_theta = rounds.swap(light, light_theta, "x0", WOOL, context)
    assert back == wool and _x0(back_theta, back) == [0.1, 0.03]
    bare, bare_theta = rounds.swap(back, back_theta, "x0", "none", context)
    again, again_theta = rounds.swap(bare, bare_theta, "x0", WOOL, context)
    assert again == wool and np.array_equal(again_theta, wool_theta)
    heavy, heavy_theta = rounds.swap(wool, wool_theta, "x0", "glass_wool_96k", context)
    assert _box(heavy[2]) == ((0.05,), (0.2,), (0.05, 0.1, 0.15, 0.2)) and _x0(heavy_theta, heavy) == [0.05]
    assert search_steps.final_designs(rounds.surfaces_of(back), SETTINGS, _kept(), ranges=ranges) == back
    untouched = [index for index in range(len(theta)) if index < 4] + [index + 2 for index in range(4, len(theta))]
    assert [float(wool_theta[index]) for index in untouched] == [float(value) for value in theta]
    plain, plain_theta = rounds.swap(designs, theta, "x0", WOOL, _context({}))
    assert _box(plain[2]) == ((0.05, 0.0), (0.2, 0.25), (0.05, 0.1, 0.15, 0.2)) and _x0(plain_theta, plain) == [0.05, 0.05]


def test_zone_range_search_swap_projects_into_the_range_and_the_cap_together() -> None:
    """範圍與個案上限一起：48K 範圍棉 0.1～0.2、空腔 0～0.03，上限 0.12：初值投影進「盒界 ∩ 總深」再取規格。"""
    ranges = {"x0": {WOOL: ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.0, 0.03))}}
    context = _context(ranges, caps={"x0": 0.12})
    designs = start_config.designs_for((PRESET, PRESET, None, PRESET, PRESET, PRESET), SETTINGS, kept=_kept(), ranges=ranges,
                              max_depths={"x0": 0.12})
    swapped, theta = rounds.swap(designs, descent.baseline_theta(designs), "x0", WOOL, context)
    assert _box(swapped[2]) == ((0.1, 0.0), (0.1, 0.03), (0.1,)) and swapped[2].max_total_depth_m == 0.12
    assert _x0(theta, swapped) == [0.1, 0.12 - 0.1]  # 棉在範圍下界 0.1，空腔切到「上限減棉」
    assert descent.is_feasible(theta, swapped)
    # 收窄後最淺 0.1 放不進 0.08（沒收窄的最淺 0.05 放得進）：換過去照收窄後的判拒收、句子是收窄後的最淺。
    tight = _context(ranges, caps={"x0": 0.08})
    start = start_config.designs_for((PRESET, PRESET, None, PRESET, PRESET, PRESET), SETTINGS, kept=_kept(), max_depths={"x0": 0.08})
    with pytest.raises(ValueError, match="面 x0 的深度上限 0.08 m 放不下家族 glass_wool_48k 最淺排法 0.1 m"):
        rounds.swap(start, descent.baseline_theta(start), "x0", WOOL, tight)


def test_zone_range_search_candidates_only_step_to_the_cut_thicknesses() -> None:
    """取規格與跳點只到切過的合法厚度：x0 收窄到 48K 棉 0.1～0.2，在 0.1 時只剩往厚一格（0.15）的候選，
    沒有往薄跳到 0.05 那一個；沒寫範圍時兩個都有。取規格把連續的 0.12 吸到 0.1、0.14 吸到 0.15、0.18 吸到 0.2。"""
    ranges = {"x0": {WOOL: ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.0, 0.1))}}
    bare = start_config.designs_for((None,) * 6, SETTINGS, kept=_kept(), ranges=ranges)
    narrowed, start = rounds.swap(bare, descent.baseline_theta(bare), "x0", WOOL, _context(ranges))
    full, _ = rounds.swap(bare, descent.baseline_theta(bare), "x0", WOOL, _context({}))
    theta, slope = np.asarray([0.1, 0.03]), np.asarray([1.0, 1.0])
    assert start.tolist() == [0.1, 0.05]
    found = loop.candidates_from_gradient(theta, slope, narrowed, SETTINGS)
    assert [(item.direction, item.thickness_m) for item in found] == [("thicker", 0.15)]
    every = loop.candidates_from_gradient(theta, slope, full, SETTINGS)
    assert sorted((item.direction, item.thickness_m) for item in every) == [("thicker", 0.15), ("thinner", 0.05)]
    for wool, spec in ((0.12, 0.1), (0.14, 0.15), (0.18, 0.2)):
        assert descent.snap_to_specs(np.asarray([wool, 0.03]), narrowed).theta.tolist() == [spec, 0.03]
    with pytest.raises(ValueError, match="超出盒界"):
        descent.snap_to_specs(np.asarray([0.05, 0.03]), narrowed)


# ---- 左右對稱：成對兩區的範圍要完全相同 ----

def test_zone_range_search_tied_zones_with_different_ranges_are_refused() -> None:
    """抓綁定只比 θ 上下界：前牆兩區起跑那一族（48K）範圍相同、只有 24K 的範圍不同，θ 上下界一樣、照樣拒收（「可調範圍」）；
    48K 的空腔不同時 θ 上下界那一條先擋。網頁配對那一對算沒配成、原因是白話。"""
    same = {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.08]}
    document = _ranged({"x0@b": {"ranges": {WOOL: same, WOOL24: {"porous_m": [0.05, 0.1]}}},
                        "x0@a": {"ranges": {WOOL: same, WOOL24: {"porous_m": [0.05, 0.2]}}}})
    plan = control_plan(document)
    assert plan.ties == (SIDES,)
    with pytest.raises(TieRefused, match="可調範圍不同") as refused:
        start_designs(plan.model_copy(update={"ties": (FRONT, SIDES)}))
    assert refused.value.what == "可調範圍"
    found = plan_symmetry(control_scheme(), DesignSettings.model_validate(document), plan, SETTINGS)
    missed = [item for item in found.missed if (item.first, item.second) == FRONT]
    assert len(missed) == 1 and "兩區可調的範圍不一樣" in missed[0].reason
    bounds = _ranged({"x0@b": {"ranges": {WOOL: same}}, "x0@a": {"ranges": {WOOL: {**same, "cavity_m": [0.0, 0.06]}}}})
    with pytest.raises(TieRefused) as earlier:
        start_designs(control_plan(bounds).model_copy(update={"ties": (FRONT, SIDES)}))
    assert earlier.value.what == "θ 上下界"
    paired = _ranged({"x0@b": {"ranges": {WOOL: same}}, "x0@a": {"ranges": {WOOL: same}}})
    assert control_plan(paired).ties == (FRONT, SIDES)


# ---- 控制組：沒寫範圍的網頁預覽回覆沒有這一格 ----

def test_zone_range_search_plan_without_ranges_has_no_ranges_anywhere() -> None:
    """沒寫範圍：計畫沒有這一格、開跑參數沒有 ``--range``、起跑設計跟不給範圍逐位相同（位元組控制組在 ``test_zone_range``）。"""
    plan = control_plan()
    assert plan.ranges == {} and "ranges" not in plan.model_dump_json() and "--range" not in start_arguments(plan)
    assert repr(start_designs(plan)) == repr(_start_designs.start_designs(
        control_scheme(), SETTINGS, start_config.presets_table(), plan.presets, mount=plan.request.mount, fixed=dict(plan.fixed_surfaces),
        caps=dict(plan.max_depths), allowed=dict(plan.allowed), capabilities=load_capabilities(config_path("capabilities.toml")),
        directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), ties=plan.ties))


# ---- 深度：分區頁標紅與命令列開跑同一把 ----

@pytest.mark.parametrize("listed", [True, False], ids=["allowed-list", "no-list"])
def test_zone_range_search_zone_page_red_and_engine_refuse_the_same_depth_case(listed: bool) -> None:
    """抓兩邊判法分家：左牆 s 的 48K 收窄到棉 0.1～0.2、空腔 0.05 起，最淺 0.1＋0.05。分區頁標紅（點名哪一種材料）與命令列
    開跑核可選目標（``check_depth_targets``，點名面與材料）在同一個邊上一起紅、一起不紅；有准用清單與沒有清單（可選的是全部家族）
    都一樣。邊照搜尋那一把共用比法（``exceeds_depth_cap``，#1202-1：只放過上限往上的下一個浮點數）：0.1+0.05 得
    0.15000000000000002，恰是 0.15 往上那一格，上限 0.15 收（舊期望「0.15 紅」是搜尋還嚴格比時的邊）；0.14 明顯放不下、紅；
    控制組上限 0.15 往下一個浮點數（最淺排法多兩格浮點，共用比法還一定要拒的最小那一格）紅。"""
    from tests.engine.test_zone_range import _limits, _red

    given = ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.05, 0.2))
    zone: Record = {"ranges": {WOOL: given.model_dump(mode="json")}, **({"allowed": [WOOL, "none"]} if listed else {})}
    allowed = {"y0": (WOOL, "none")} if listed else {}
    for cap, red in ((0.15, False), (0.14, True), (math.nextafter(0.15, 0.0), True)):
        page = _red(_limits(_ranged({"y0@s": {**zone, "max_depth_m": cap}})), "y0", "s")
        try:
            faces.check_depth_targets([("y0", None)], SETTINGS, fixed_surfaces={}, max_depths={"y0": cap},
                                      allowed=allowed, fixed_materials={}, ranges={"y0": {WOOL: given}})
        except ValueError as error:
            engine: str | None = str(error)
        else:
            engine = None
        assert bool(page) is red and (engine is not None) is red, (cap, page, engine)
        if red:
            ranged = [line for line in page if line["code"] == "range_depth"]
            assert len(ranged) == 1 and "48K 玻璃棉" in str(ranged[0]["text"]) and "收窄" in str(ranged[0]["text"])
            assert engine is not None and engine.startswith("面 y0 照這一面的可調範圍收窄後：") and WOOL in engine


# ---- 第三階段頁另填的上限：收窄後放不下，網頁先擋（修補 2，審查第 1 條） ----

REQUEST_WORDS = ("天花「c」：48K 玻璃棉（可調厚度與空腔）：不可用——深度上限 14 cm（這一跑另填的上限）比這一組最淺排法 15 cm 還淺"
                 "（個案上限擋住）；這是照這一區的可調範圍收窄後的最淺排法（最薄棉加空腔下界），請調小範圍的下限或放寬上限")


@pytest.mark.parametrize("case", ["start-family", "other-family"])
def test_zone_range_search_request_cap_too_shallow_for_the_range_is_refused_by_the_page_and_the_engine(case: str) -> None:
    """抓第三階段頁另填的上限（``GradientRequest.max_depths``，分區頁看不到）收窄後放不下時網頁照收、背景才被引擎擋：
    天花 c 寫 48K 範圍棉 0.1～0.2、空腔 0.05 起（最淺 0.1＋0.05）。A 從 48K 起跑（範圍寫在起跑那一族）；B 准用 24K、48K，
    從 24K 起跑（範圍寫在准用的另一族）。網頁開跑計畫與命令列開跑核可選目標（``check_depth_targets``）在同一個邊上一起拒收、
    一起照收；網頁那一句同分區頁、0.14 那一格寫死。邊照搜尋那一把共用比法（``exceeds_depth_cap``，#1202-1）：這一跑另填天花 c
    上限 0.15 收（0.1+0.05 只多一格浮點；舊期望「0.15 拒」是搜尋還嚴格比時的邊）、0.14 明顯放不下拒、控制組 0.15 往下一個浮點數
    （多兩格）拒。"""
    given = ZoneRange(porous_m=(0.1, 0.2), cavity_m=(0.05, 0.2))
    allowed = (WOOL, "none") if case == "start-family" else (WOOL24, WOOL, "none")
    document = _ranged({"ceiling@c": {"allowed": list(allowed), "ranges": {WOOL: given.model_dump(mode="json")}}})
    for cap, red in ((0.15, False), (0.14, True), (math.nextafter(0.15, 0.0), True)):
        request = GradientRequest(max_steps=5, max_depths={"ceiling": {"c": cap}}, family=None if case == "start-family" else WOOL24)
        try:
            plan = plan_search(control_scheme(), DesignSettings.model_validate(document), request, SETTINGS)
        except PlanRefused as error:
            page: str | None = str(error)
        else:
            page = None
            assert plan.ranges == {"ceiling@c": {WOOL: given}} and plan.ties == (FRONT, SIDES)
            assert all(line.usable for line in plan.depth_targets["ceiling@c"]) and plan.allowed["ceiling@c"] == allowed
            start_designs(plan)  # 命令列開跑那一組起跑配置照收
        try:
            faces.check_depth_targets([("ceiling", None)], SETTINGS, fixed_surfaces={}, max_depths={"ceiling": cap},
                                      allowed={"ceiling": allowed}, fixed_materials={}, ranges={"ceiling": {WOOL: given}})
        except ValueError as error:
            engine: str | None = str(error)
        else:
            engine = None
        assert (page is not None) is red and (engine is not None) is red, (cap, page, engine)
        if red:
            if cap == 0.14:
                assert page == REQUEST_WORDS
            assert page is not None and page.startswith("天花「c」：48K 玻璃棉") and "收窄" in page
            assert engine is not None and engine.startswith("面 ceiling 照這一面的可調範圍收窄後：") and WOOL in engine


def test_zone_range_search_request_cap_refusal_comes_before_the_symmetry_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """抓「建不出起跑配置、悄悄不綁」：左右對稱開著（控制組：前牆兩區、左右牆兩區成對），天花 c 寫 48K 範圍棉 0.05～0.1、
    空腔 0.05～0.1（起跑值在範圍裡），第三階段頁另填天花 c 上限 0.08（收窄後最淺 0.1，沒收窄的 0.05 放得進）：開跑計畫
    拒收、點名天花 c，左右對稱那一段（建起跑配置核綁定）一次都沒走到；上限給 0.1 照收、兩對照綁。"""
    design = DesignSettings.model_validate(_ranged({"ceiling@c": {"ranges": {WOOL: {"porous_m": [0.05, 0.1], "cavity_m": [0.05, 0.1]}}}}))
    assert symmetry_on(design)
    asked: list[object] = []
    real = gradient_plan._engine_check

    def engine_check(scheme: Scheme, plan: SearchPlan, settings: MaterialGradientSettings,
                     inputs: gradient_plan.TieInputs) -> SettingsCheck:
        asked.append(plan)
        return real(scheme, plan, settings, inputs)

    monkeypatch.setattr(gradient_plan, "_engine_check", engine_check)
    with pytest.raises(PlanRefused, match="^天花「c」：48K 玻璃棉（可調厚度與空腔）：不可用——深度上限 8 cm（這一跑另填的上限）比這一組最淺排法 10 cm 還淺"):
        plan_search(control_scheme(), design, GradientRequest(max_steps=5, max_depths={"ceiling": {"c": 0.08}}), SETTINGS)
    assert asked == []
    plan = plan_search(control_scheme(), design, GradientRequest(max_steps=5, max_depths={"ceiling": {"c": 0.1}}), SETTINGS)
    assert plan.ties == (FRONT, SIDES) and len(asked) == 1


def test_zone_range_search_range_argument_of_the_wrong_shape_is_named_in_plain_words() -> None:
    """抓 ``--range`` 外形那一關拿掉（缺「=」、缺面、缺家族、段數不對變成 ``IndexError`` 或照收）：每一種都是同一句白話。"""
    for value in ("x0glass_wool_48k:0.05,0.1", "=glass_wool_48k:0.05,0.1", "x0=:0.05,0.1", "x0=glass_wool_48k",
                  "x0=glass_wool_48k:0.05,0.1:0.0,0.1:0.0,0.2"):
        with pytest.raises(ValueError) as refused:
            faces.parse_ranges([value])
        assert str(refused.value) == f"--range 要寫成 面=家族:棉下,棉上[:空腔下,空腔上]（公尺），收到 {value!r}"


def test_zone_range_search_preview_ranges_leave_the_cavity_out_for_materials_without_one() -> None:
    """抓預覽給第 2 支畫的範圍把不調空腔的材料也帶上空腔範圍：天花 c 准用 48K 與 24K，兩族都寫範圍；48K 帶空腔下上，
    24K（樣板沒有空氣層）的空腔是 None。"""
    plan = control_plan(_ranged({"ceiling@c": {"allowed": [WOOL, WOOL24, "none"], "ranges": {
        WOOL: {"porous_m": [0.05, 0.1], "cavity_m": [0.0, 0.08]}, WOOL24: {"porous_m": [0.1, 0.2]}}}}))
    assert used_ranges(plan, SETTINGS) == {"ceiling@c": {
        WOOL: {"porous_m": [0.05, 0.1], "thicknesses_m": [0.05, 0.1], "cavity_m": [0.0, 0.08]},
        WOOL24: {"porous_m": [0.1, 0.2], "thicknesses_m": [0.1, 0.15, 0.2], "cavity_m": None}}}


def test_zone_range_search_cap_refusal_names_the_narrowed_thinnest_wool() -> None:
    """抓起跑那一族收窄後放不進上限時，句子括號裡印的是沒收窄的最薄棉：48K 收到棉 0.1～0.2、上限 0.08，
    最淺 0.1 是收窄後的最薄棉 0.1 加空腔下界 0（不是 0.05）。"""
    with pytest.raises(ValueError) as refused:
        start_config.designs_for((PRESET,) * 6, SETTINGS, kept=_kept(), max_depths={"x0": 0.08}, ranges={"x0": {WOOL: ZoneRange(porous_m=(0.1, 0.2))}})
    assert str(refused.value) == ("面 x0 的深度上限 0.08 m 放不下家族 glass_wool_48k 最淺排法 0.1 m（最薄棉 0.1 m 加空腔下界）："
                                  "這一組在這一面不可用，起跑換一組或不貼")


@pytest.mark.parametrize(("cavity", "refused"), [((0.001, 0.002), True), ((0.0, 0.002), False)])
def test_positive_cavity_floor_on_a_start_template_without_an_air_gap_is_refused(
        cavity: tuple[float, float], refused: bool) -> None:
    """抓起跑樣板沒有空氣層（48K 50 mm）、範圍卻要空腔正下限時照樣開跑：收窄沒處放空腔界，終點交出空腔 0，
    違反範圍下限（#1237 審查）。下限是 0 照收（空腔 0 本來就在範圍裡）。不綁定的天花那一區，免得綁定先拒收。"""
    plan = control_plan()
    index = plan.surfaces.index("ceiling@c")
    presets = tuple("glass_wool_48k_50mm" if k == index else preset for k, preset in enumerate(plan.presets))
    plan = plan.model_copy(update={"presets": presets,
                                   "ranges": {"ceiling@c": {WOOL: ZoneRange(porous_m=(0.05, 0.1), cavity_m=cavity)}}})
    if refused:
        with pytest.raises(ValueError, match="ceiling@c 的起跑樣板 glass_wool_48k_50mm 沒有空氣層"):
            start_designs(plan)
        return
    design = next(design for design in start_designs(plan)[0] if design.surface_id == "ceiling@c")
    assert design.cavity_variable is None and design.legal_thicknesses_m == (0.05, 0.1)


def _start_whole_wall_cut(plan: SearchPlan, scheme: Scheme) -> tuple[surface_design.SurfaceDesign, ...]:
    return _start_designs.start_designs(scheme, SETTINGS, start_config.presets_table(), plan.presets, mount=plan.request.mount,
                             fixed=dict(plan.fixed_surfaces), caps=dict(plan.max_depths), allowed=dict(plan.allowed),
                             capabilities=load_capabilities(config_path("capabilities.toml")),
                             directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), ties=plan.ties,
                             ranges=plan.ranges)[0]


def test_a_rectangle_named_whole_wall_keeps_its_range_on_its_own_patch() -> None:
    """抓前牆切成 whole_wall 與 b 兩塊矩形、只給 whole_wall 棉厚 10 cm：計畫把範圍寫成整面的牆名 ``--range x0=…``，
    命令列展開到整面牆，b 也只剩 10 cm（#1224 審查）。範圍要寫在方案實際的面片 x0@whole_wall 上，只收窄那一塊。"""
    from tests.engine._zone_symmetry_room import searching, symmetry_document

    cuts = {"x0": [("whole_wall", (0.4, 1.5), (0.3, 2.4)), ("b", (2.5, 3.6), (0.3, 2.4))]}
    scheme = Scheme.model_validate(symmetry_document(cuts))
    design = searching({"x0": ["whole_wall", "b"]})
    zones = cast(dict[str, dict[str, dict[str, object]]], design["zones"])
    zones["x0"]["whole_wall"]["ranges"] = {WOOL: {"porous_m": [0.1, 0.1]}}
    plan = plan_search(scheme, DesignSettings.model_validate(design), GradientRequest(), SETTINGS)
    assert plan.ranges == {"x0@whole_wall": {WOOL: ZoneRange(porous_m=(0.1, 0.1))}}
    legal = {item.surface_id: item.legal_thicknesses_m for item in _start_whole_wall_cut(plan, scheme)}
    assert legal["x0@whole_wall"] == (0.1,) and legal["x0@b"] != (0.1,)
    # 開跑預覽的房間圖跟計畫同一次算：也要照計畫的面片對回去，不准猜成整面牆名而丟 KeyError。
    from aosr.gui.zone_map import zone_map

    walls = cast(dict[str, list[dict[str, object]]], zone_map(scheme, DesignSettings.model_validate(design), plan, (),
                                                              frozenset(), {})["walls"])
    assert [row["key"] for row in walls["x0"]][:2] == ["whole_wall", "b"]


def test_a_fixed_rectangle_named_whole_wall_does_not_stop_a_search_elsewhere() -> None:
    """抓前牆兩塊（whole_wall、b）都固定、只搜天花、不給範圍：主線照開，不能因為區名撞到保留代號就整場拒收
    （#1224 補審再審：那一版的修法拒收太寬）。"""
    from tests.engine._zone_symmetry_room import searching, symmetry_document

    cuts = {"x0": [("whole_wall", (0.4, 1.5), (0.3, 2.4)), ("b", (2.5, 3.6), (0.3, 2.4))]}
    scheme = Scheme.model_validate(symmetry_document(cuts))
    plan = plan_search(scheme, DesignSettings.model_validate(searching({"ceiling": ["whole_wall"]})), GradientRequest(), SETTINGS)
    modes = dict(zip(plan.surfaces, plan.modes, strict=True))
    assert modes["ceiling"] == "search" and modes["x0@whole_wall"] == "fixed" and modes["x0@b"] == "fixed"
    _start_whole_wall_cut(plan, scheme)


@pytest.mark.parametrize(("listed", "paired"), [(None, True), (["glass_wool_48k", "none"], False)])
def test_a_pair_with_one_list_omitted_ties_the_same_as_after_saving_it(listed: list[str] | None, paired: bool) -> None:
    """抓鏡像兩區 b 明列准用清單（等於全部可調材料與不貼）、a 省略：有效選擇一樣，分區頁卻說兩區材料不一樣、
    計畫沒綁；存檔替 a 補上同一份清單後計畫多了 --tie，使用者沒改候選、搜尋自由度卻變了（#1213 審查）。
    存檔前後的綁定要相同；b 只列一部分時兩區真的不一樣，照舊不綁。"""
    every = list(target_order(SETTINGS))
    own = every if listed is None else listed

    def ties(a_listed: bool) -> tuple[tuple[str, str], ...]:
        design = control_design()
        zones = cast(dict[str, dict[str, dict[str, object]]], design["zones"])
        zones["x0"]["b"]["allowed"] = own
        if a_listed:
            zones["x0"]["a"]["allowed"] = every
        else:
            zones["x0"]["a"].pop("allowed", None)
        plan = control_plan(design)
        start_designs(plan)  # 命令列開跑那一道也要收同一份綁定（不只預覽）：省略那一側照有效清單比
        return plan.ties

    before = ties(False)
    assert (FRONT in before) is paired
    if listed is None:
        assert before == ties(True)


def test_a_cavity_floor_inherited_from_the_family_is_refused_on_a_start_template_without_an_air_gap() -> None:
    """抓 48K 家族自己的空腔下限是 1 mm、範圍只寫棉厚不寫空腔、起跑樣板 48K 50 mm 沒有空氣層：開跑照收，
    終點交出空腔 0（#1237 補審再審：上一版只核範圍寫出來的空腔下限）。下限從家族繼承來的也要點名拒收。"""
    family = SETTINGS.family_by_id(WOOL).model_copy(update={"cavity_range_m": (0.001, 0.25)})
    settings = SETTINGS.model_copy(update={"family": tuple(family if item.id == WOOL else item for item in SETTINGS.family)})
    plan = control_plan()
    index = plan.surfaces.index("ceiling@c")
    presets = tuple("glass_wool_48k_50mm" if k == index else preset for k, preset in enumerate(plan.presets))
    with pytest.raises(ValueError, match="ceiling@c 的起跑樣板 glass_wool_48k_50mm 沒有空氣層，可調範圍卻要空腔至少 0.001 m"):
        _start_designs.start_designs(control_scheme(), settings, start_config.presets_table(), presets, mount=plan.request.mount,
                          fixed=dict(plan.fixed_surfaces), caps=dict(plan.max_depths), allowed=dict(plan.allowed),
                          capabilities=load_capabilities(config_path("capabilities.toml")),
                          directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), ties=plan.ties,
                          ranges={"ceiling@c": {WOOL: ZoneRange(porous_m=(0.05, 0.1))}})


@pytest.mark.parametrize("ranges", [None, {face: {WOOL: ZoneRange(porous_m=(0.05, 0.1))} for face in ("x0@a", "x0@b")}],
                         ids=["no-ranges", "other-face"])
def test_a_family_cavity_floor_is_refused_on_a_template_without_an_air_gap_even_without_a_range(
        ranges: dict[str, dict[str, ZoneRange]] | None) -> None:
    """抓 48K 家族自己的空腔下限是 1 mm、起跑樣板 48K 50 mm 沒有空氣層、那一面沒給可調範圍（整場沒給、或只給別面）：
    上一版只在有範圍時核，開跑照收、終點交出空腔 0（#1489 再審）。提示不准叫人「把空腔下限改成 0」——沒有範圍可改，
    下限是材料自己的。"""
    family = SETTINGS.family_by_id(WOOL).model_copy(update={"cavity_range_m": (0.001, 0.25)})
    settings = SETTINGS.model_copy(update={"family": tuple(family if item.id == WOOL else item for item in SETTINGS.family)})
    plan = control_plan()
    index = plan.surfaces.index("ceiling@c")
    presets = tuple("glass_wool_48k_50mm" if k == index else preset for k, preset in enumerate(plan.presets))
    with pytest.raises(ValueError, match="ceiling@c 的起跑樣板 glass_wool_48k_50mm 沒有空氣層") as refused:
        _start_designs.start_designs(control_scheme(), settings, start_config.presets_table(), presets, mount=plan.request.mount,
                          fixed=dict(plan.fixed_surfaces), caps=dict(plan.max_depths), allowed=dict(plan.allowed),
                          capabilities=load_capabilities(config_path("capabilities.toml")),
                          directivity=load_directivity_defaults(config_path("directivity_defaults.toml")), ties=plan.ties,
                          ranges=ranges)
    assert "材料自己的空腔下限" in str(refused.value) and "把空腔下限改成 0" not in str(refused.value)


@pytest.mark.parametrize(("b_listed", "tied"), [(("glass_wool_48k", "glass_wool_24k", "glass_wool_96k", "none"), True),
                                                (("glass_wool_48k", "none"), False)])
def test_a_pair_with_one_list_omitted_compares_what_fits_under_the_cap(b_listed: tuple[str, ...], tied: bool) -> None:
    """抓多一族最薄 20 cm 的 deep_wool、鏡像兩區都限深 10 cm：b 明列（網頁存檔照上限篩過，沒有 deep_wool）、a 省略，
    兩區實際都換不到 deep_wool，開跑卻拿沒篩過的整份順序比 a，判成准用清單不同；存檔替 a 補上清單後綁定才收（#1213 補審再審）。
    兩邊都照上限篩過再比；b 真的只列一部分時照舊拒收。"""
    deep = SETTINGS.family_by_id("glass_wool_24k").model_copy(update={"id": "deep_wool", "thicknesses_m": (0.2,),
                                                                       "initial_thickness_m": 0.2})
    settings = SETTINGS.model_copy(update={"family": (*SETTINGS.family, deep)})
    plan = control_plan()
    allowed = {key: value for key, value in plan.allowed.items() if key != "x0@a"} | {"x0@b": b_listed}
    caps = dict(plan.max_depths) | {"x0@a": 0.1, "x0@b": 0.1}

    def start() -> object:
        return _start_designs.start_designs(control_scheme(), settings, start_config.presets_table(), plan.presets, mount=plan.request.mount,
                                 fixed=dict(plan.fixed_surfaces), caps=caps, allowed=allowed,
                                 capabilities=load_capabilities(config_path("capabilities.toml")),
                                 directivity=load_directivity_defaults(config_path("directivity_defaults.toml")),
                                 ties=(FRONT,), ranges=plan.ranges)

    if tied:
        start()
        return
    with pytest.raises(TieRefused, match="准用清單不同"):
        start()
